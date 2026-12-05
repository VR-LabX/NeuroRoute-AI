"""Optional Hugging Face adapter — never the orchestrator, always swappable.

Uses Hugging Face Inference Providers OpenAI-compatible Chat Completions API
(https://router.huggingface.co/v1/chat/completions) with HF_TOKEN stored
strictly in backend environment variables.

Supports:
- HF_ENDPOINT: full URL (defaults to https://router.huggingface.co/v1/chat/completions)
- HF_LIGHTWEIGHT_MODEL / HF_STRONGER_MODEL / HF_MODEL: Hugging Face model IDs
- LIGHTWEIGHT_MODEL_ENDPOINT / STRONGER_MODEL_ENDPOINT: may hold either a full
  endpoint URL (http/https) OR a model ID for backward compatibility.
"""

import os
import time
from typing import Any, Dict, List, Optional

import httpx

from api.app.adapters.base import (
    AdapterResult,
    ComponentSpec,
    ModelAdapter,
    redact_secret,
    registry as _registry,
)
from api.app.adapters.pricing import compute_live_call_cost
from packages.shared_schemas.schemas import NodeResult


def _unavailable_usage() -> Dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "usage_basis": "unavailable",
    }


def _is_url(value: Optional[str]) -> bool:
    return bool(value and (value.startswith("http://") or value.startswith("https://")))


def _configured_rate_per_1m(tier: str) -> Optional[float]:
    """Read optional configured USD price per 1M tokens for the HF model tier."""
    env_names = (
        ("HF_LIGHTWEIGHT_COST_PER_1M_TOKENS", "HF_COST_PER_1M_TOKENS")
        if tier == "lightweight"
        else ("HF_STRONGER_COST_PER_1M_TOKENS", "HF_COST_PER_1M_TOKENS")
    )
    return resolve_configured_token_rate(env_names)


def _classify_http_error(status_code: int, body_text: str, model_name: str) -> tuple[str, str, bool]:
    """Return (message, corrective_action, retryable) for HF HTTP errors."""
    snippet = body_text[:200].strip()
    if status_code in (401, 403):
        return (
            f"Hugging Face authentication failed (HTTP {status_code}).",
            "Verify HF_TOKEN in backend .env is valid and has Inference Providers permission.",
            False,
        )
    if status_code == 402:
        return (
            f"Hugging Face Inference Providers returned HTTP 402 for '{model_name}': account credits exhausted or PRO subscription required.",
            "Add Inference Providers credits or subscribe to HF PRO on your Hugging Face account, or set USE_LIVE_HF=false to run in Demo/Mock mode.",
            False,
        )
    if status_code == 429:
        return (
            f"Hugging Face rate limit reached (HTTP 429) for '{model_name}'.",
            "Wait briefly and retry, or switch to a different model tier.",
            True,
        )
    if status_code in (400, 404, 422):
        return (
            f"Hugging Face model '{model_name}' unavailable or rejected request (HTTP {status_code}): {snippet}",
            "Verify the model ID is supported on https://router.huggingface.co/v1/models and enabled for your providers.",
            True,
        )
    return (
        f"Hugging Face provider error (HTTP {status_code}) for '{model_name}': {snippet}",
        "Check provider status or retry.",
        True,
    )


class HuggingFaceAdapter(ModelAdapter):
    """Optional Hugging Face Inference Providers adapter."""

    DEFAULT_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"

    def __init__(
        self,
        name: str = "hf-model",
        tier: str = "stronger",
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, tier=tier)
        tier_ep_env = (
            os.environ.get("LIGHTWEIGHT_MODEL_ENDPOINT")
            if tier == "lightweight"
            else os.environ.get("STRONGER_MODEL_ENDPOINT")
        )
        tier_model_env = (
            os.environ.get("HF_LIGHTWEIGHT_MODEL")
            if tier == "lightweight"
            else os.environ.get("HF_STRONGER_MODEL")
        )
        base_ep_env = os.environ.get("HF_ENDPOINT")
        base_model_env = os.environ.get("HF_MODEL")

        resolved_endpoint = endpoint
        resolved_model = model

        if resolved_endpoint is None:
            if _is_url(tier_ep_env):
                resolved_endpoint = tier_ep_env
            elif _is_url(base_ep_env):
                resolved_endpoint = base_ep_env

        if resolved_model is None:
            if tier_model_env:
                resolved_model = tier_model_env
            elif tier_ep_env and not _is_url(tier_ep_env):
                resolved_model = tier_ep_env
            elif base_model_env:
                resolved_model = base_model_env

        self.endpoint = resolved_endpoint
        self.model = resolved_model
        self.token = os.environ.get("HF_TOKEN")
        self._available = bool(self.endpoint or self.model) and bool(self.token)
        _registry.register(name, self)

    def health_check(self) -> bool:
        """HF is configured only if token + endpoint or model are present."""
        return self._available

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="model",
            capabilities=["chat_completions", "evidence_grounded_synthesis"],
            input_schema={"prompt": "str", "passages": "list[dict]"},
            output_schema={"text": "str", "usage": "dict"},
            provider="huggingface",
            model=self.model or "unconfigured",
            tier=self.tier,
            available=self.health_check(),
            is_mock=False,
            timeout_ms=25000,
            max_retries=1,
            estimated_cost_usd=0.008 if self.tier == "stronger" else 0.001,
            estimated_latency_ms=1100 if self.tier == "stronger" else 350,
        )

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Generate via HF Inference Providers Chat Completions API."""
        start = time.monotonic()
        prompt = request.get("prompt", "") or request.get("query", "")
        model_id = self.model or model_config.get("model") or "unconfigured"

        if not self._available:
            return AdapterResult(
                output=(
                    "[HF adapter not configured — set HF_TOKEN and HF_LIGHTWEIGHT_MODEL/HF_STRONGER_MODEL "
                    "in backend .env to enable live HF inference.]"
                ),
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=int((time.monotonic() - start) * 1000),
                metadata={
                    "configured": False,
                    "provider_error": True,
                    "retryable": False,
                    "corrective_action": "Set HF_TOKEN and model IDs in backend .env.",
                },
            )

        if not self.model:
            return AdapterResult(
                output=f"HF model ID missing for '{self.name}'. Configure HF_LIGHTWEIGHT_MODEL / HF_STRONGER_MODEL.",
                provider="huggingface",
                model="unconfigured",
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=int((time.monotonic() - start) * 1000),
                metadata={
                    "configured": False,
                    "provider_error": True,
                    "retryable": False,
                    "corrective_action": "Set HF_LIGHTWEIGHT_MODEL and HF_STRONGER_MODEL in backend .env.",
                },
            )

        url = self.endpoint if _is_url(self.endpoint) else self.DEFAULT_ROUTER_URL
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        messages = self._build_messages(request, prompt)
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": int(model_config.get("max_tokens", 512)),
        }

        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException:
            duration_ms = int((time.monotonic() - start) * 1000)
            return AdapterResult(
                output=f"Hugging Face request timed out for '{model_id}'.",
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "configured": True,
                    "reachable": False,
                    "error_type": "TimeoutException",
                    "provider_error": True,
                    "retryable": True,
                    "corrective_action": "Retry or increase node timeout.",
                },
            )
        except httpx.HTTPError as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            return AdapterResult(
                output=f"Hugging Face endpoint unreachable ({type(exc).__name__}) for '{model_id}'.",
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "configured": True,
                    "reachable": False,
                    "error_type": type(exc).__name__,
                    "provider_error": True,
                    "retryable": True,
                    "corrective_action": "Check network connectivity and HF_ENDPOINT URL.",
                },
            )

        if resp.status_code >= 400:
            duration_ms = int((time.monotonic() - start) * 1000)
            msg, action, retryable = _classify_http_error(resp.status_code, resp.text, model_id)
            return AdapterResult(
                output=redact_secret(msg, self.token),
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "configured": True,
                    "reachable": True,
                    "http_status": resp.status_code,
                    "provider_error": True,
                    "retryable": retryable,
                    "corrective_action": action,
                },
            )

        try:
            data = resp.json()
        except ValueError:
            duration_ms = int((time.monotonic() - start) * 1000)
            return AdapterResult(
                output=f"Invalid JSON response from Hugging Face provider for '{model_id}'.",
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "configured": True,
                    "reachable": True,
                    "provider_error": True,
                    "retryable": True,
                    "corrective_action": "Verify HF_ENDPOINT points to an OpenAI-compatible Chat Completions URL.",
                },
            )

        choices = data.get("choices") or []
        text = ""
        if choices and isinstance(choices[0], dict):
            text = (
                choices[0].get("message", {}).get("content")
                or choices[0].get("text")
                or ""
            )
        elif isinstance(data.get("generated_text"), str):
            text = data["generated_text"]

        if not text.strip():
            duration_ms = int((time.monotonic() - start) * 1000)
            return AdapterResult(
                output=f"Hugging Face provider returned an empty response for '{model_id}'.",
                provider="huggingface",
                model=model_id,
                tier=self.tier,
                usage=_unavailable_usage(),
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "configured": True,
                    "reachable": True,
                    "provider_error": True,
                    "retryable": True,
                    "corrective_action": "Retry or select a different model.",
                },
            )

        raw_usage = data.get("usage")
        cached_tokens = 0
        reasoning_tokens = 0
        if isinstance(raw_usage, dict) and (
            raw_usage.get("prompt_tokens") is not None
            or raw_usage.get("completion_tokens") is not None
        ):
            prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
            completion_tokens = int(raw_usage.get("completion_tokens") or 0)
            pt_details = raw_usage.get("prompt_tokens_details") or {}
            ct_details = raw_usage.get("completion_tokens_details") or {}
            if isinstance(pt_details, dict):
                cached_tokens = int(pt_details.get("cached_tokens") or raw_usage.get("cached_tokens") or 0)
            else:
                cached_tokens = int(raw_usage.get("cached_tokens") or 0)
            if isinstance(ct_details, dict):
                reasoning_tokens = int(ct_details.get("reasoning_tokens") or 0)
            total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            usage_metered = True
        else:
            prompt_tokens = len(prompt.split())
            completion_tokens = len(text.split())
            total_tokens = prompt_tokens + completion_tokens
            usage_metered = False

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "usage_basis": "provider_reported" if usage_metered else "estimated",
        }
        duration_ms = int((time.monotonic() - start) * 1000)

        reported_model = data.get("model") or model_id
        pricing_info = compute_live_call_cost(
            provider="huggingface",
            tier=self.tier,
            requested_model=model_id,
            reported_model=data.get("model"),
            usage_metered=usage_metered,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        cost_usd: Optional[float] = pricing_info["cost_usd"]
        cost_basis = pricing_info["cost_basis"]
        meta: Dict[str, Any] = {
            "role": "solver",
            "configured": True,
            "model": reported_model,
            "usage_metered": usage_metered,
            "pricing_source": pricing_info["pricing_source"],
            "pricing_reference": pricing_info["pricing_reference"],
            "cost_calculation_method": pricing_info["cost_calculation_method"],
            "actual_billed_cost_usd": pricing_info["actual_billed_cost_usd"],
            "actual_billing_verified": pricing_info["actual_billing_verified"],
            **({"cost_breakdown": pricing_info["cost_breakdown"]} if pricing_info["cost_breakdown"] else {}),
            "context_sources_count": len(request.get("sources") or []),
            "research_coverage": request.get("research_coverage"),
        }
        if request.get("passages"):
            meta["passages"] = request["passages"]
        if request.get("sources"):
            meta["sources"] = request["sources"]

        return AdapterResult(
            output=text.strip(),
            provider="huggingface",
            model=data.get("model") or model_id,
            tier=self.tier,
            usage=usage,
            cost_usd=cost_usd,
            cost_basis=cost_basis,
            duration_ms=duration_ms,
            metadata=meta,
        )

    async def probe_provider(self) -> Dict[str, Any]:
        """Run a minimal live check to verify auth, model reachability, and billing credits."""
        if not self._available or not self.model:
            return {
                "configured": self._available,
                "reachable": False,
                "ok": False,
                "error": "HF_TOKEN or model ID missing",
            }
        res = await self.generate({"prompt": "ping"}, {"max_tokens": 1})
        meta = res.metadata or {}
        if meta.get("provider_error"):
            return {
                "configured": True,
                "reachable": bool(meta.get("reachable", False)),
                "ok": False,
                "http_status": meta.get("http_status"),
                "error": str(res.output),
                "corrective_action": meta.get("corrective_action"),
            }
        return {
            "configured": True,
            "reachable": True,
            "ok": True,
            "http_status": 200,
            "model": res.model,
        }

    def _build_messages(self, request: Dict[str, Any], prompt: str) -> List[Dict[str, str]]:
        passages = request.get("passages") or []
        mm_ctx = request.get("multimodal_context")
        research_cov = request.get("research_coverage")
        task_type = request.get("task_type")
        recovery_fb = request.get("recovery_feedback")

        context_parts: List[str] = []
        if passages:
            lines = []
            for p in passages[:4]:
                ref_parts = [str(p.get("filename") or p.get("source_title") or "Source")]
                if isinstance(p.get("page_number"), int) and p["page_number"] > 0:
                    ref_parts.append(f"p.{p['page_number']}")
                if p.get("chunk_id"):
                    ref_parts.append(str(p["chunk_id"]))
                lines.append(f"- [{' | '.join(ref_parts)}]: {p.get('snippet', '')}")
            context_parts.append(f"Retrieved evidence:\n{'\n'.join(lines)}")
        elif research_cov == "empty" and task_type in ("document_qa", "technical_diagnosis", "current_facts"):
            context_parts.append(
                "Evidence status: empty (no supporting sources were retrieved for this request)."
            )
        if mm_ctx:
            context_parts.append(f"Multimodal context: {mm_ctx.get('summary', '')}")
        if request.get("clarification_needed"):
            context_parts.append(
                "Input ambiguity is high. Ask 1-2 concise clarifying questions instead of guessing missing context."
            )
        if isinstance(recovery_fb, dict):
            failed = recovery_fb.get("failed_checks") or []
            uncert = recovery_fb.get("unresolved_uncertainty") or []
            feedback_items = [str(x) for x in [*failed, *uncert] if x]
            if feedback_items:
                context_parts.append(
                    f"Recovery feedback (address these issues): {'; '.join(feedback_items)}"
                )

        has_evidence_scope = bool(
            passages
            or mm_ctx
            or (
                research_cov == "empty"
                and task_type in ("document_qa", "technical_diagnosis", "current_facts")
            )
            or task_type in ("document_qa", "technical_diagnosis", "current_facts")
        )
        sys_msg = (
            "You are the NeuroRoute Solver. Answer clearly using ONLY the retrieved evidence and explicit "
            "context passed to you. Cite sources by document name (and page/chunk when provided), distinguish claims "
            "supported by retrieved passages from derived inferences, and explicitly note information not found in "
            "retrieved evidence. Do not fabricate citations, pages, or claim external sources when context is empty."
            if has_evidence_scope
            else "You are the NeuroRoute Solver. Answer the user's question clearly, accurately, and concisely. "
            "Do not fabricate citations or claim external documents were read when none were provided."
        )

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": sys_msg,
            }
        ]
        user_content = f"{'\n\n'.join(context_parts)}\n\nQuestion: {prompt}" if context_parts else prompt
        messages.append({"role": "user", "content": user_content})
        return messages


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)

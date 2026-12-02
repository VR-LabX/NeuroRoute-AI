"""Google Gemini Developer API adapter — swappable live LLM provider.

Uses the documented Gemini REST API (`models/{model}:generateContent`) via
``httpx`` with ``GEMINI_API_KEY`` passed strictly in the ``x-goog-api-key``
backend request header (never in URLs, frontend payloads, logs, or receipts).
"""

from __future__ import annotations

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
    resolve_configured_token_rate,
)

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_LIGHTWEIGHT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_STRONGER_MODEL = "gemini-3.1-flash-lite"


def _classify_gemini_http_error(
    status_code: int, body_text: str, model_id: str, api_key: Optional[str]
) -> tuple[str, str, bool]:
    """Return (message, corrective_action, retryable) for Gemini HTTP errors."""
    safe_snippet = redact_secret(body_text[:220].strip(), api_key)
    lower_body = safe_snippet.lower()

    if status_code in (401, 403):
        return (
            f"Gemini authentication/permission failed (HTTP {status_code}).",
            "Verify GEMINI_API_KEY in backend .env is valid and authorized for Gemini API.",
            False,
        )
    if status_code == 402 or (
        status_code == 429
        and any(tok in lower_body for tok in ("quota", "billing", "exceeded your current quota"))
    ):
        return (
            f"Gemini quota or billing limit exceeded (HTTP {status_code}) for '{model_id}'.",
            "Check Gemini API quota/billing in Google AI Studio or set USE_LIVE_GEMINI=false for Demo/Mock mode.",
            False,
        )
    if status_code == 429:
        return (
            f"Gemini rate limit reached (HTTP 429) for '{model_id}'.",
            "Retry shortly or route to a lower-rate model tier.",
            True,
        )
    if status_code in (400, 404, 422):
        return (
            f"Gemini model '{model_id}' unavailable or rejected request (HTTP {status_code}): {safe_snippet}",
            "Verify GEMINI_LIGHTWEIGHT_MODEL / GEMINI_STRONGER_MODEL names and payload limits.",
            False,
        )
    return (
        f"Gemini provider error (HTTP {status_code}) for '{model_id}': {safe_snippet}",
        "Check Gemini API service status or retry.",
        True,
    )


class GeminiAdapter(ModelAdapter):
    """Official REST adapter for Google Gemini Developer API."""

    def __init__(
        self,
        name: str = "gemini-model",
        tier: str = "stronger",
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, tier=tier)
        self.api_key = os.environ.get("GEMINI_API_KEY") or None
        self.base_url = (
            base_url
            or os.environ.get("GEMINI_ENDPOINT")
            or DEFAULT_GEMINI_BASE_URL
        ).rstrip("/")

        if model:
            self.model = model
        elif tier == "lightweight":
            self.model = os.environ.get("GEMINI_LIGHTWEIGHT_MODEL") or DEFAULT_LIGHTWEIGHT_MODEL
        else:
            self.model = os.environ.get("GEMINI_STRONGER_MODEL") or DEFAULT_STRONGER_MODEL

        raw_timeout = os.environ.get("GEMINI_TIMEOUT_S", "25")
        try:
            self.timeout_s = max(1.0, float(raw_timeout))
        except ValueError:
            self.timeout_s = 25.0

        self._available = bool(self.api_key and self.model)
        _registry.register(name, self)

    def health_check(self) -> bool:
        """Configured when backend GEMINI_API_KEY and model ID are set."""
        return self._available

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="model",
            capabilities=["chat_completions", "evidence_grounded_synthesis"],
            input_schema={"prompt": "str", "passages": "list[dict]", "sources": "list[dict]"},
            output_schema={"text": "str", "usage": "dict"},
            provider="gemini",
            model=self.model,
            tier=self.tier,
            available=self.health_check(),
            is_mock=False,
            timeout_ms=int(self.timeout_s * 1000),
            max_retries=1,
            estimated_cost_usd=0.008 if self.tier == "stronger" else 0.001,
            estimated_latency_ms=1200 if self.tier == "stronger" else 350,
        )

    def _error_result(
        self,
        *,
        message: str,
        model_id: str,
        duration_ms: int,
        prompt: str,
        retryable: bool,
        corrective_action: str,
        reachable: bool,
        http_status: Optional[int] = None,
        error_type: Optional[str] = None,
    ) -> AdapterResult:
        meta: Dict[str, Any] = {
            "configured": self._available,
            "reachable": reachable,
            "provider_error": True,
            "retryable": retryable,
            "corrective_action": corrective_action,
        }
        if http_status is not None:
            meta["http_status"] = http_status
        if error_type is not None:
            meta["error_type"] = error_type

        return AdapterResult(
            output=redact_secret(message, self.api_key),
            provider="gemini",
            model=model_id,
            tier=self.tier,
            usage={"prompt_tokens": len(prompt.split()), "completion_tokens": 0},
            cost_usd=None,
            cost_basis="unavailable",
            duration_ms=duration_ms,
            metadata=meta,
        )

    def _build_payload(
        self, request: Dict[str, Any], prompt: str, model_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        passages = request.get("passages") or []
        mm_ctx = request.get("multimodal_context")
        context_parts: List[str] = []
        if passages:
            formatted = "\n".join(
                f"- [{p.get('source_title', 'Source')}]: {p.get('snippet', '')}"
                for p in passages[:4]
            )
            context_parts.append(f"Retrieved evidence:\n{formatted}")
        if mm_ctx:
            context_parts.append(f"Multimodal context: {mm_ctx.get('summary', '')}")

        user_text = (
            f"{'\n\n'.join(context_parts)}\n\nQuestion: {prompt}"
            if context_parts
            else prompt
        )
        return {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are NeuroRoute. Answer clearly and concisely. When retrieved evidence is "
                            "provided, ground your answer strictly in that evidence and cite sources."
                        )
                    }
                ]
            },
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "maxOutputTokens": int(model_config.get("max_tokens", 512)),
            },
        }

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Invoke Gemini REST `generateContent` endpoint safely."""
        start = time.monotonic()
        prompt = str(request.get("prompt", "") or request.get("query", "")).strip()
        model_id = str(model_config.get("model_id") or self.model)

        if not self._available or not self.api_key:
            return self._error_result(
                message="[Gemini adapter not configured — set GEMINI_API_KEY in backend .env to enable live Gemini inference.]",
                model_id=model_id,
                duration_ms=int((time.monotonic() - start) * 1000),
                prompt=prompt,
                retryable=False,
                corrective_action="Set GEMINI_API_KEY and USE_LIVE_GEMINI=true in backend .env.",
                reachable=False,
            )

        url = f"{self.base_url}/models/{model_id}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = self._build_payload(request, prompt, model_config)

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException:
            return self._error_result(
                message=f"Gemini request timed out for '{model_id}'.",
                model_id=model_id,
                duration_ms=int((time.monotonic() - start) * 1000),
                prompt=prompt,
                retryable=True,
                corrective_action="Retry or increase GEMINI_TIMEOUT_S / node timeout.",
                reachable=False,
                error_type="TimeoutException",
            )
        except httpx.HTTPError as exc:
            return self._error_result(
                message=f"Gemini endpoint unreachable ({type(exc).__name__}) for '{model_id}'.",
                model_id=model_id,
                duration_ms=int((time.monotonic() - start) * 1000),
                prompt=prompt,
                retryable=True,
                corrective_action="Check network connectivity and GEMINI_ENDPOINT.",
                reachable=False,
                error_type=type(exc).__name__,
            )

        duration_ms = int((time.monotonic() - start) * 1000)

        if resp.status_code >= 400:
            msg, action, retryable = _classify_gemini_http_error(
                resp.status_code, resp.text, model_id, self.api_key
            )
            return self._error_result(
                message=msg,
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=retryable,
                corrective_action=action,
                reachable=True,
                http_status=resp.status_code,
            )

        try:
            data = resp.json()
        except ValueError:
            return self._error_result(
                message=f"Invalid JSON response from Gemini provider for '{model_id}'.",
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=True,
                corrective_action="Verify GEMINI_ENDPOINT points to the Gemini Developer API v1beta endpoint.",
                reachable=True,
            )

        if not isinstance(data, dict):
            return self._error_result(
                message=f"Malformed response object from Gemini provider for '{model_id}'.",
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=True,
                corrective_action="Inspect Gemini response structure.",
                reachable=True,
            )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return self._error_result(
                message=f"Gemini provider returned no candidates for '{model_id}'.",
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=True,
                corrective_action="Retry or adjust prompt/safety constraints.",
                reachable=True,
            )

        first = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = (first.get("content") or {}).get("parts") or []
        text = "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and p.get("text")
        ).strip()

        if not text:
            return self._error_result(
                message=f"Gemini provider returned an empty response for '{model_id}'.",
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=True,
                corrective_action="Retry or select a different Gemini model.",
                reachable=True,
            )

        raw_usage = data.get("usageMetadata")
        if isinstance(raw_usage, dict) and (
            raw_usage.get("promptTokenCount") is not None
            or raw_usage.get("candidatesTokenCount") is not None
        ):
            prompt_tokens = int(raw_usage.get("promptTokenCount") or 0)
            completion_tokens = int(raw_usage.get("candidatesTokenCount") or 0)
            total_tokens = int(raw_usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))
            usage_metered = True
        else:
            prompt_tokens = len(prompt.split())
            completion_tokens = len(text.split())
            total_tokens = prompt_tokens + completion_tokens
            usage_metered = False

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

        rate_keys = (
            ("GEMINI_LIGHTWEIGHT_COST_PER_1M_TOKENS", "GEMINI_COST_PER_1M_TOKENS")
            if self.tier == "lightweight"
            else ("GEMINI_STRONGER_COST_PER_1M_TOKENS", "GEMINI_COST_PER_1M_TOKENS")
        )
        rate = resolve_configured_token_rate(rate_keys)
        cost_usd: Optional[float] = None
        cost_basis = "unavailable"
        meta: Dict[str, Any] = {
            "configured": True,
            "model": data.get("modelVersion") or model_id,
            "usage_metered": usage_metered,
        }
        if usage_metered and rate is not None:
            cost_usd = round((total_tokens / 1_000_000.0) * rate, 6)
            cost_basis = "estimated"
            meta["pricing_source"] = "configured_env_rate"

        if request.get("passages"):
            meta["passages"] = request["passages"]
        if request.get("sources"):
            meta["sources"] = request["sources"]

        return AdapterResult(
            output=text,
            provider="gemini",
            model=str(data.get("modelVersion") or model_id),
            tier=self.tier,
            usage=usage,
            cost_usd=cost_usd,
            cost_basis=cost_basis,  # type: ignore[arg-type]
            duration_ms=duration_ms,
            metadata=meta,
        )

    async def probe_provider(self) -> Dict[str, Any]:
        """Run a minimal live check verifying GEMINI_API_KEY, reachability, and quota."""
        if not self._available:
            return {
                "configured": False,
                "reachable": False,
                "ok": False,
                "error": "GEMINI_API_KEY missing",
            }
        res = await self.generate({"prompt": "Reply with OK."}, {"max_tokens": 64})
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

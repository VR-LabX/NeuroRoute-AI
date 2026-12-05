"""Google Gemini Developer API adapter — swappable live LLM provider.

Uses the documented Gemini REST API (`models/{model}:generateContent`) via
``httpx`` with ``GEMINI_API_KEY`` passed strictly in the ``x-goog-api-key``
backend request header (never in URLs, frontend payloads, logs, or receipts).

Supports text, retrieved evidence passages, and validated image/audio uploads
sent via Gemini `inlineData` parts without ever logging raw media bytes.
"""

from __future__ import annotations

import base64
import binascii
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
from api.app.gateway import MAX_FILE_SIZE_BYTES, canonical_mime_type

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_LIGHTWEIGHT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_STRONGER_MODEL = "gemini-3.1-flash-lite"

SUPPORTED_GEMINI_INLINE_MIMES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "audio/wav",
    "audio/mp3",
    "audio/mpeg",
    "audio/mp4",
    "audio/aac",
    "audio/ogg",
    "audio/flac",
}


class MediaValidationError(ValueError):
    """Raised when an attached media payload cannot be safely transmitted."""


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


def _extract_gemini_media_parts(
    request: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Build sanitized Gemini `inlineData` parts (plus decoded SVG text contexts).

    Raises MediaValidationError rather than silently dropping corrupted or
    unsupported binary media attachments.
    """
    candidates = request.get("media_attachments")
    if candidates is None:
        candidates = [
            f
            for f in (request.get("files") or [])
            if isinstance(f, dict)
            and (
                str(f.get("mime_type") or "").lower().startswith("image/")
                or str(f.get("mime_type") or "").lower().startswith("audio/")
            )
        ]

    inline_parts: List[Dict[str, Any]] = []
    svg_notes: List[str] = []
    sent_mimes: List[str] = []

    for item in candidates or []:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or "attachment")
        raw_mime = str(item.get("canonical_mime_type") or item.get("mime_type") or "").lower().split(";")[0].strip()
        mime = canonical_mime_type(raw_mime, filename)
        b64 = item.get("base64_content")

        if not (mime.startswith("image/") or mime.startswith("audio/")):
            continue

        if not isinstance(b64, str) or not b64.strip():
            # Attachment metadata exists without media bytes: do not fabricate semantic analysis
            if item.get("has_bytes") is False or "size" in item:
                raise MediaValidationError(
                    f"Media attachment '{filename}' ({mime}) contains no image/audio byte payload."
                )
            continue

        stripped = b64.strip()
        if stripped.startswith("data:"):
            if "," not in stripped:
                raise MediaValidationError(f"Malformed media data URI for '{filename}'.")
            stripped = stripped.split(",", 1)[1]
        compact = "".join(stripped.split())

        try:
            raw_bytes = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise MediaValidationError(
                f"Invalid base64 encoding for media attachment '{filename}'."
            ) from exc

        if not raw_bytes:
            raise MediaValidationError(f"Media attachment '{filename}' decoded to 0 bytes.")
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            raise MediaValidationError(
                f"Media attachment '{filename}' exceeds max size limit ({MAX_FILE_SIZE_BYTES} bytes)."
            )

        if mime == "image/svg+xml":
            svg_text = raw_bytes.decode("utf-8", errors="ignore").strip()[:8000]
            if not svg_text:
                raise MediaValidationError(f"Empty SVG document '{filename}'.")
            svg_notes.append(
                f"SVG XML text/structure (not raster-rendered) [{filename}]:\n{svg_text}"
            )
            continue

        if mime not in SUPPORTED_GEMINI_INLINE_MIMES:
            raise MediaValidationError(
                f"Unsupported media MIME type '{mime}' for Gemini inlineData ('{filename}')."
            )

        clean_b64 = base64.b64encode(raw_bytes).decode("ascii")
        inline_parts.append(
            {
                "inlineData": {
                    "mimeType": mime,
                    "data": clean_b64,
                }
            }
        )
        sent_mimes.append(mime)

    return inline_parts, svg_notes, sent_mimes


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
        self.api_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or None
        self.base_url = (
            base_url
            or os.environ.get("GEMINI_ENDPOINT")
            or DEFAULT_GEMINI_BASE_URL
        ).strip().rstrip("/")

        if model:
            self.model = model.strip()
        elif tier == "lightweight":
            self.model = (os.environ.get("GEMINI_LIGHTWEIGHT_MODEL") or DEFAULT_LIGHTWEIGHT_MODEL).strip()
        else:
            self.model = (os.environ.get("GEMINI_STRONGER_MODEL") or DEFAULT_STRONGER_MODEL).strip()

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
            capabilities=[
                "chat_completions",
                "evidence_grounded_synthesis",
                "multimodal_inline_media",
            ],
            input_schema={
                "prompt": "str",
                "passages": "list[dict]",
                "sources": "list[dict]",
                "media_attachments": "list[dict]",
            },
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
        error_category: Optional[str] = None,
    ) -> AdapterResult:
        meta: Dict[str, Any] = {
            "configured": self._available,
            "reachable": reachable,
            "provider_error": True,
            "retryable": retryable,
            "corrective_action": corrective_action,
            "pricing_source": "unavailable",
            "actual_billed_cost_usd": None,
            "actual_billing_verified": False,
        }
        if http_status is not None:
            meta["http_status"] = http_status
        if error_type is not None:
            meta["error_type"] = error_type
        if error_category is not None:
            meta["error_category"] = error_category

        return AdapterResult(
            output=redact_secret(message, self.api_key),
            provider="gemini",
            model=model_id,
            tier=self.tier,
            usage={
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "usage_basis": "unavailable",
            },
            cost_usd=None,
            cost_basis="unavailable",
            duration_ms=duration_ms,
            metadata=meta,
        )

    def _build_payload(
        self, request: Dict[str, Any], prompt: str, model_config: Dict[str, Any]
    ) -> tuple[Dict[str, Any], List[str], bool]:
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
                "Evidence status: empty (no retrieved passages or live search results matched this request)."
            )
        if mm_ctx:
            context_parts.append(f"Attached media metadata: {mm_ctx.get('summary', '')}")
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
                    f"Recovery feedback (address these specific issues): {'; '.join(feedback_items)}"
                )

        inline_parts, svg_notes, sent_mimes = _extract_gemini_media_parts(request)
        if svg_notes:
            context_parts.extend(svg_notes)

        user_text = (
            f"{'\n\n'.join(context_parts)}\n\nQuestion: {prompt}"
            if context_parts
            else prompt
        )
        content_parts: List[Dict[str, Any]] = [{"text": user_text}, *inline_parts]

        has_evidence_scope = bool(
            passages
            or inline_parts
            or svg_notes
            or (
                research_cov == "empty"
                and task_type in ("document_qa", "technical_diagnosis", "current_facts")
            )
            or task_type in ("document_qa", "technical_diagnosis", "current_facts")
        )
        system_instruction = (
            "You are the NeuroRoute Solver. Answer clearly using ONLY the retrieved evidence, "
            "attached media, and explicit context provided here. Cite sources by document name (and page/chunk when provided), "
            "distinguish claims directly supported by retrieved passages from derived inferences, and explicitly note "
            "any requested information not found in the retrieved evidence. Do not invent citations, page numbers, or claim "
            "missing sources were verified. If evidence status is empty for a document/source question, "
            "explicitly disclose that no supporting sources were provided."
            if has_evidence_scope
            else "You are the NeuroRoute Solver. Answer the user's question clearly, accurately, and concisely. "
            "Do not invent citations, fake URLs, or pretend unprovided files were inspected."
        )

        payload = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": system_instruction
                    }
                ]
            },
            "contents": [{"role": "user", "parts": content_parts}],
            "generationConfig": {
                "maxOutputTokens": int(model_config.get("max_tokens", 512)),
            },
        }
        return payload, sent_mimes, bool(svg_notes)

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
                error_category="not_configured",
            )

        try:
            payload, sent_mimes, svg_text_inspected = self._build_payload(
                request, prompt, model_config
            )
        except MediaValidationError as exc:
            return self._error_result(
                message=str(exc),
                model_id=model_id,
                duration_ms=int((time.monotonic() - start) * 1000),
                prompt=prompt,
                retryable=False,
                corrective_action="Upload a valid PNG, JPEG, WEBP, GIF, SVG, WAV, MP3, or M4A attachment within size limits.",
                reachable=False,
                error_type="UnsupportedMedia",
                error_category="unsupported_media",
            )

        url = f"{self.base_url}/models/{model_id}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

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
                error_category="provider_timeout",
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
                error_category="provider_unreachable",
            )

        duration_ms = int((time.monotonic() - start) * 1000)

        if resp.status_code >= 400:
            msg, action, retryable = _classify_gemini_http_error(
                resp.status_code, resp.text, model_id, self.api_key
            )
            if resp.status_code in (401, 403):
                cat = "auth_failed"
            elif resp.status_code == 402 or (resp.status_code == 429 and not retryable):
                cat = "quota_exhausted"
            elif resp.status_code == 429:
                cat = "rate_limit"
            elif resp.status_code in (400, 404, 422):
                cat = "bad_request"
            else:
                cat = "transient_http"
            return self._error_result(
                message=msg,
                model_id=model_id,
                duration_ms=duration_ms,
                prompt=prompt,
                retryable=retryable,
                corrective_action=action,
                reachable=True,
                http_status=resp.status_code,
                error_category=cat,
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
                error_category="malformed_response",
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
                error_category="malformed_response",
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
                error_category="empty_response",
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
                error_category="empty_response",
            )

        raw_usage = data.get("usageMetadata")
        cached_tokens = 0
        reasoning_tokens = 0
        audio_input_tokens = 0
        if isinstance(raw_usage, dict) and (
            raw_usage.get("promptTokenCount") is not None
            or raw_usage.get("candidatesTokenCount") is not None
        ):
            prompt_tokens = int(raw_usage.get("promptTokenCount") or 0)
            completion_tokens = int(raw_usage.get("candidatesTokenCount") or 0)
            cached_tokens = int(raw_usage.get("cachedContentTokenCount") or 0)
            reasoning_tokens = int(raw_usage.get("thoughtsTokenCount") or 0)
            prompt_details = raw_usage.get("promptTokensDetails")
            if isinstance(prompt_details, list):
                for item in prompt_details:
                    if isinstance(item, dict) and str(item.get("modality") or "").upper() == "AUDIO":
                        audio_input_tokens += int(item.get("tokenCount") or 0)
            total_tokens = int(
                raw_usage.get("totalTokenCount")
                or (prompt_tokens + completion_tokens + reasoning_tokens)
            )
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
            "audio_input_tokens": audio_input_tokens,
            "total_tokens": total_tokens,
            "usage_basis": "provider_reported" if usage_metered else "estimated",
        }

        reported_model = str(data.get("modelVersion") or model_id)
        pricing_info = compute_live_call_cost(
            provider="gemini",
            tier=self.tier,
            requested_model=model_id,
            reported_model=data.get("modelVersion"),
            usage_metered=usage_metered,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            audio_input_tokens=audio_input_tokens,
            has_audio_media=any(m.startswith("audio/") for m in sent_mimes),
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
        if sent_mimes:
            meta["semantic_media_analyzed"] = True
            meta["media_parts_sent"] = len(sent_mimes)
            meta["media_mime_types"] = sent_mimes
        if svg_text_inspected:
            meta["svg_text_structure_inspected"] = True

        if request.get("passages"):
            meta["passages"] = request["passages"]
        if request.get("sources"):
            meta["sources"] = request["sources"]
        if isinstance(request.get("evidence_assessment"), dict):
            meta["evidence_assessment"] = request["evidence_assessment"]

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

"""Fixed pipeline baseline for NeuroRoute evaluation.

The baseline represents a traditional fixed model architecture:
Input -> Stronger Model -> Output

It does NOT use adaptive routing, external retrieval, verification, or bounded
escalation. However, it receives the same permitted user attachments as the
adaptive system for a fair comparison on identical inputs.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any, Optional

from api.app.adapters.base import registry as adapter_registry
from api.app.config import redact_secrets
from api.app.gateway import validate_and_process_files

BASELINE_VERSION = "fixed-stronger-v1"


class LiveBenchmarkConfigurationError(RuntimeError):
    """Raised when live benchmark mode is requested without valid live provider config."""


def resolve_live_provider_preference() -> Optional[str]:
    """Return configured live provider ('gemini' | 'huggingface' | None) if healthy."""
    from api.app.config import get_settings

    cfg = get_settings()
    explicit = os.environ.get("LIVE_PROVIDER", "").strip().lower()
    candidates = [explicit] if explicit in ("gemini", "huggingface") else ["gemini", "huggingface"]
    for prov in candidates:
        if prov == "gemini" and cfg.use_live_gemini:
            return "gemini"
        if prov == "huggingface" and cfg.use_live_hf:
            return "huggingface"
    # Allow explicit test-registered healthy adapters when env flags were mutated dynamically
    g = adapter_registry.get("gemini-model")
    if g is not None and g.health_check():
        return "gemini"
    hf = adapter_registry.get("hf-model")
    if hf is not None and hf.health_check():
        return "huggingface"
    return None


class FixedBaselinePipeline:
    """Fixed pipeline: every request routes to the stronger model only."""

    def __init__(
        self,
        prefer_live: Optional[bool] = None,
        *,
        strict_live: bool = False,
        max_retries: int = 2,
        timeout_s: float = 45.0,
    ) -> None:
        self.strict_live = bool(strict_live)
        self.max_retries = max(0, int(max_retries))
        self.timeout_s = max(1.0, float(timeout_s))
        if self.strict_live:
            self.prefer_live = True
        elif prefer_live is None:
            from api.app.config import get_settings

            cfg = get_settings()
            self.prefer_live = (
                (cfg.use_live_gemini or cfg.use_live_hf)
                and (cfg.app_env == "production" or not os.environ.get("PYTEST_CURRENT_TEST"))
            )
        else:
            self.prefer_live = prefer_live
        self.adapter = self._resolve_adapter(self.prefer_live, strict_live=self.strict_live)

    @staticmethod
    def _resolve_adapter(prefer_live: bool, *, strict_live: bool = False):
        if prefer_live:
            from api.app.config import get_settings

            cfg = get_settings()
            allow_live_creation = strict_live or not os.environ.get("PYTEST_CURRENT_TEST")
            explicit_prov = os.environ.get("LIVE_PROVIDER", "").strip().lower()
            order = [explicit_prov] if explicit_prov in ("gemini", "huggingface") else ["gemini", "huggingface"]

            for prov in order:
                if prov == "gemini":
                    g = adapter_registry.get("gemini-model")
                    if g is None and allow_live_creation and cfg.use_live_gemini:
                        from api.app.adapters.gemini import GeminiAdapter

                        GeminiAdapter(name="gemini-model-light", tier="lightweight")
                        g = GeminiAdapter(name="gemini-model", tier="stronger")
                    if g is not None and g.health_check() and (strict_live or cfg.use_live_gemini or not os.environ.get("PYTEST_CURRENT_TEST")):
                        return g
                if prov == "huggingface":
                    hf = adapter_registry.get("hf-model")
                    if hf is None and allow_live_creation and cfg.use_live_hf:
                        from api.app.adapters.hf import HuggingFaceAdapter

                        HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
                        hf = HuggingFaceAdapter(name="hf-model", tier="stronger")
                    if hf is not None and hf.health_check() and (strict_live or cfg.use_live_hf or not os.environ.get("PYTEST_CURRENT_TEST")):
                        return hf

            if strict_live:
                reasons = []
                if not cfg.use_live_gemini and not cfg.use_live_hf:
                    reasons.append("neither USE_LIVE_GEMINI=true nor USE_LIVE_HF=true is enabled")
                if cfg.use_live_gemini and not cfg.gemini_api_key_configured:
                    reasons.append("GEMINI_API_KEY is missing")
                if cfg.use_live_hf and not cfg.hf_token_configured:
                    reasons.append("HF_TOKEN is missing")
                detail = "; ".join(reasons) or "no healthy live stronger-tier model adapter is available"
                raise LiveBenchmarkConfigurationError(
                    f"Live benchmark mode cannot start baseline without live provider credentials: {detail}."
                )

        adapter = adapter_registry.get("mock-model-stronger")
        if adapter is None:
            from api.app.adapters.stronger import StrongerMockModelAdapter

            adapter = StrongerMockModelAdapter()
        return adapter

    async def run(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Run the fixed baseline pipeline on a single query + permitted attachments."""
        start = time.monotonic()
        req: dict[str, Any] = {"prompt": query}
        extracted_docs: list[dict[str, Any]] = []

        # Give baseline identical access to permitted uploaded attachments (fairness)
        if files:
            _, extracted_docs = validate_and_process_files(files)
            if extracted_docs:
                req["passages"] = [
                    {
                        "source_id": d["document_id"],
                        "source_title": d["title"],
                        "filename": d.get("filename") or d["title"],
                        "source_url": d.get("url"),
                        "snippet": d["content"],
                    }
                    for d in extracted_docs
                ]
            req["files"] = files

        retries_used = 0
        total_pt = 0
        total_ct = 0
        total_cached = 0
        total_reasoning = 0
        provider_reported_tokens = 0
        estimated_tokens = 0
        simulated_tokens = 0
        attempt_costs: list[float] = []
        unpriced_executed_attempt = False
        model_attempts = 0
        component_executions: list[dict[str, Any]] = []
        try:
            adapter_result = None
            attempts = (self.max_retries + 1) if self.prefer_live else 1
            for attempt in range(attempts):
                adapter_result = await asyncio.wait_for(
                    self.adapter.generate(
                        req,
                        {"model": self.adapter.name, "tier": "stronger"},
                    ),
                    timeout=self.timeout_s,
                )
                meta_chk = adapter_result.metadata or {}
                usage_chk = adapter_result.usage if isinstance(adapter_result.usage, dict) else {}
                apt = int(usage_chk.get("prompt_tokens") or 0)
                act = int(usage_chk.get("completion_tokens") or 0)
                acached = int(usage_chk.get("cached_tokens") or 0)
                areasoning = int(usage_chk.get("reasoning_tokens") or 0)
                att = int(usage_chk.get("total_tokens") or (apt + act + areasoning))
                ubasis = str(
                    usage_chk.get("usage_basis")
                    or ("simulated" if adapter_result.provider == "mock" else "unavailable")
                )
                total_pt += apt
                total_ct += act
                total_cached += acached
                total_reasoning += areasoning
                if ubasis == "provider_reported":
                    provider_reported_tokens += att
                elif ubasis == "simulated" or adapter_result.provider == "mock":
                    simulated_tokens += att
                elif att > 0:
                    estimated_tokens += att

                is_provider_error = bool(meta_chk.get("provider_error"))
                http_happened = (not is_provider_error) or (meta_chk.get("http_status") is not None) or ubasis == "provider_reported"
                if http_happened:
                    model_attempts += 1
                    if adapter_result.cost_usd is not None:
                        attempt_costs.append(float(adapter_result.cost_usd))
                    elif (not is_provider_error) or (ubasis == "provider_reported" and att > 0):
                        unpriced_executed_attempt = True

                component_executions.append(
                    {
                        "node_id": f"baseline_{attempt + 1}",
                        "attempt": attempt + 1,
                        "component": self.adapter.name,
                        "component_type": "model",
                        "provider": adapter_result.provider,
                        "model": adapter_result.model,
                        "status": "failed" if is_provider_error else "completed",
                        "duration_ms": adapter_result.duration_ms,
                        "cost_usd": adapter_result.cost_usd,
                        "cost_basis": str(getattr(adapter_result.cost_basis, "value", adapter_result.cost_basis)),
                        "prompt_tokens": apt,
                        "completion_tokens": act,
                        "cached_tokens": acached,
                        "reasoning_tokens": areasoning,
                        "total_tokens": att,
                        "token_usage_basis": ubasis,
                        "error": redact_secrets(str(adapter_result.output)) if is_provider_error else None,
                    }
                )

                if not meta_chk.get("provider_error") or not meta_chk.get("retryable") or attempt >= attempts - 1:
                    break
                retries_used += 1
                backoff_s = min(6.0, 0.4 * (2**attempt) + random.uniform(0.0, 0.25))
                await asyncio.sleep(backoff_s)

            assert adapter_result is not None
            elapsed_ms = int((time.monotonic() - start) * 1000)
            metadata = adapter_result.metadata or {}
            failed = bool(metadata.get("provider_error"))
            is_mock = adapter_result.provider == "mock"
            if self.strict_live and is_mock:
                raise LiveBenchmarkConfigurationError(
                    "Strict live baseline attempted to use a mock adapter; aborting to prevent silent mock fallback."
                )
            output_text = None if failed else adapter_result.output
            unconfigured_or_mock_msg = bool(
                output_text and "live llm inference is not active" in str(output_text).lower()
            )
            attached_sources = (
                [
                    {
                        "source_id": d["document_id"],
                        "title": d["title"],
                        "filename": d.get("filename") or d["title"],
                        "url": d.get("url"),
                    }
                    for d in extracted_docs
                ]
                if (extracted_docs and not failed and not unconfigured_or_mock_msg)
                else []
            )
            tt = total_pt + total_ct + total_reasoning
            if tt == 0:
                usage_basis = "unavailable"
            elif provider_reported_tokens > 0 and simulated_tokens == 0 and estimated_tokens == 0:
                usage_basis = "provider_reported"
            elif simulated_tokens > 0 and provider_reported_tokens == 0:
                usage_basis = "simulated"
            else:
                usage_basis = "estimated"

            if unpriced_executed_attempt or not attempt_costs:
                total_cost_usd: Optional[float] = None
                final_cost_basis = "unavailable"
            else:
                total_cost_usd = round(sum(attempt_costs), 8)
                final_cost_basis = str(getattr(adapter_result.cost_basis, "value", adapter_result.cost_basis))
                if final_cost_basis == "unavailable":
                    final_cost_basis = "estimated"

            cost_method = (
                str(metadata.get("cost_calculation_method"))
                if metadata.get("cost_calculation_method") and (total_cost_usd is not None or failed)
                else (
                    "simulated_tier_rate_estimate"
                    if (is_mock and total_cost_usd is not None)
                    else (
                        "provider_reported_tokens_x_documented_rate"
                        if (total_cost_usd is not None and metadata.get("pricing_source") == "documented_catalog_rate")
                        else (
                            "provider_reported_tokens_x_env_rate"
                            if total_cost_usd is not None
                            else (
                                "unavailable_missing_provider_usage"
                                if (not failed and provider_reported_tokens == 0 and not is_mock)
                                else "unavailable_missing_provider_rate"
                            )
                        )
                    )
                )
            )
            is_timeout = failed and metadata.get("error_category") == "provider_timeout"
            final_status = "timed_out" if is_timeout else ("failed" if failed else "completed")
            final_exec_mode = "timed_out" if is_timeout else ("failed" if failed else ("mock" if is_mock else "live"))
            return {
                "baseline_version": BASELINE_VERSION,
                "output": output_text,
                "error": redact_secrets(str(adapter_result.output)) if failed else None,
                "error_category": metadata.get("error_category"),
                "http_status": metadata.get("http_status"),
                "elapsed_ms": elapsed_ms,
                "cost_usd": total_cost_usd,
                "cost_basis": final_cost_basis,
                "cost_calculation_method": cost_method,
                "pricing_source": metadata.get("pricing_source", "simulated_tier" if is_mock else "unavailable"),
                "actual_billed_cost_usd": None,
                "actual_billing_verified": False,
                "prompt_tokens": total_pt,
                "completion_tokens": total_ct,
                "cached_tokens": total_cached,
                "reasoning_tokens": total_reasoning,
                "total_tokens": tt,
                "provider_reported_tokens": provider_reported_tokens,
                "token_usage_basis": usage_basis,
                "retrieval_queries": 0,
                "retrieval_attempts": 0,
                "retrieved_source_ids": [],
                "model_calls": 0 if failed else 1,
                "model_attempts": model_attempts,
                "live_model_calls": 0 if (failed or is_mock) else 1,
                "simulated_model_calls": 1 if (not failed and is_mock) else 0,
                "tool_executions": 0,
                "retries": retries_used,
                "components_used": [self.adapter.name],
                "component_executions": component_executions,
                "component_execution_count": len(component_executions),
                "sources": attached_sources,
                "escalated": False,
                "abstained": False,
                "verification_passed": None,  # No verification in baseline
                "provider": adapter_result.provider,
                "model": adapter_result.model,
                "stop_reason": "provider_timeout" if is_timeout else (metadata.get("error_category") or "provider_error" if failed else "completed"),
                "execution_mode": final_exec_mode,
                "status": final_status,
            }
        except LiveBenchmarkConfigurationError:
            raise
        except asyncio.TimeoutError:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return {
                "baseline_version": BASELINE_VERSION,
                "output": None,
                "error": f"Baseline provider request timed out after {self.timeout_s:.1f}s.",
                "error_category": "provider_timeout",
                "elapsed_ms": elapsed_ms,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "cost_calculation_method": "unavailable_execution_error",
                "actual_billed_cost_usd": None,
                "actual_billing_verified": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "provider_reported_tokens": 0,
                "token_usage_basis": "unavailable",
                "retrieval_queries": 0,
                "retrieval_attempts": 0,
                "retrieved_source_ids": [],
                "model_calls": 0,
                "model_attempts": model_attempts,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": retries_used,
                "components_used": [self.adapter.name],
                "component_executions": component_executions,
                "component_execution_count": len(component_executions),
                "sources": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "provider": self.adapter.describe().provider if self.adapter is not None else "error",
                "model": getattr(self.adapter, "model", self.adapter.name),
                "execution_mode": "timed_out",
                "stop_reason": "global_timeout",
                "status": "timed_out",
            }
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return {
                "baseline_version": BASELINE_VERSION,
                "output": None,
                "error": redact_secrets(str(exc)),
                "elapsed_ms": elapsed_ms,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "cost_calculation_method": "unavailable_execution_error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "provider_reported_tokens": 0,
                "token_usage_basis": "unavailable",
                "model_calls": 0,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": retries_used,
                "components_used": [self.adapter.name],
                "sources": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "provider": "error",
                "model": self.adapter.name,
                "execution_mode": "failed",
                "status": "failed",
            }

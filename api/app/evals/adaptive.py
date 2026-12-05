"""Adaptive pipeline runner for NeuroRoute evaluation.

Runs queries through the full NeuroRoute adaptive pipeline using the
existing planner and executor directly (same process, no HTTP needed).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from api.app.config import get_settings, redact_secrets
from api.app.db import RunStore
from api.app.evals.baseline import LiveBenchmarkConfigurationError
from api.app.events import event_bus
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Event, EventType, Run, RunRequest


class AdaptivePipelineRunner:
    """Runs queries through the NeuroRoute adaptive pipeline."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000",
        db_path: Optional[str] = None,
        prefer_live: Optional[bool] = None,
        strict_live: bool = False,
        per_case_timeout_s: float = 45.0,
    ) -> None:
        self.api_base = api_base
        resolved_db = db_path or get_settings().eval_db_path
        self._store = RunStore(db_path=resolved_db)
        self.strict_live = bool(strict_live)
        self.prefer_live = True if self.strict_live else prefer_live
        self.per_case_timeout_s = max(1.0, float(per_case_timeout_s))
        self._ensure_adapters(prefer_live=self.prefer_live, strict_live=self.strict_live)

    @staticmethod
    def _ensure_adapters(prefer_live: Optional[bool] = None, *, strict_live: bool = False) -> None:
        import os
        from api.app.adapters.base import registry as adapter_registry

        if adapter_registry.get("mock-model") is None:
            from api.app.adapters.mock import MockModelAdapter
            from api.app.adapters.multimodal import MultimodalAdapter
            from api.app.adapters.retrieval import RetrievalAdapter
            from api.app.adapters.stronger import StrongerMockModelAdapter
            from api.app.adapters.verifier import VerifierAdapter

            MockModelAdapter()
            StrongerMockModelAdapter()
            RetrievalAdapter()
            VerifierAdapter()
            MultimodalAdapter()

        if prefer_live is False:
            return

        cfg = get_settings()
        allow_live_creation = strict_live or not os.environ.get("PYTEST_CURRENT_TEST")
        if cfg.use_live_gemini and allow_live_creation and adapter_registry.get("gemini-model") is None:
            from api.app.adapters.gemini import GeminiAdapter

            GeminiAdapter(name="gemini-model-light", tier="lightweight")
            GeminiAdapter(name="gemini-model", tier="stronger")
        if cfg.use_live_hf and allow_live_creation and adapter_registry.get("hf-model") is None:
            from api.app.adapters.hf import HuggingFaceAdapter

            HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
            HuggingFaceAdapter(name="hf-model", tier="stronger")

        if strict_live:
            live_candidates = [
                adapter_registry.get(n)
                for n in ("gemini-model", "gemini-model-light", "hf-model", "hf-model-light")
            ]
            healthy = [a for a in live_candidates if a is not None and a.health_check()]
            if not healthy:
                reasons = []
                if not cfg.use_live_gemini and not cfg.use_live_hf:
                    reasons.append("neither USE_LIVE_GEMINI=true nor USE_LIVE_HF=true is enabled")
                if cfg.use_live_gemini and not cfg.gemini_api_key_configured:
                    reasons.append("GEMINI_API_KEY is missing")
                if cfg.use_live_hf and not cfg.hf_token_configured:
                    reasons.append("HF_TOKEN is missing")
                detail = "; ".join(reasons) or "no healthy live LLM adapter is registered"
                raise LiveBenchmarkConfigurationError(
                    f"Live benchmark mode cannot start adaptive pipeline without live provider credentials: {detail}."
                )

    async def run(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[list[dict[str, Any]]] = None,
        bypass_active_policy: bool = False,
    ) -> dict[str, Any]:
        """Run a query through the NeuroRoute adaptive pipeline."""
        start = time.monotonic()
        run_id = f"eval_{int(time.time() * 1000000)}"
        file_list = files or []
        request = RunRequest(query=query, mode=mode, files=file_list)  # type: ignore[arg-type]
        run = Run(run_id=run_id, status="created", mode=mode)  # type: ignore[arg-type]
        executor: Optional[BoundedExecutor] = None

        try:
            saved_adapters: dict[str, Any] = {}
            from api.app.adapters.base import registry as adapter_registry

            if self.prefer_live is False:
                for live_name in ("gemini-model", "gemini-model-light", "hf-model", "hf-model-light"):
                    if live_name in adapter_registry._adapters:
                        saved_adapters[live_name] = adapter_registry._adapters.pop(live_name)
            elif self.strict_live:
                # Never silently fall back to mock LLM adapters during strict live benchmarking
                for mock_name in ("mock-model", "mock-model-stronger"):
                    if mock_name in adapter_registry._adapters:
                        saved_adapters[mock_name] = adapter_registry._adapters.pop(mock_name)

            try:
                plan = plan_run(
                    request,
                    run_id,
                    files=file_list,
                    bypass_active_policy=bypass_active_policy,
                )
                run.plan = plan
                self._store.create_run(run)

                await event_bus.publish(
                    Event(run_id=run_id, event_type=EventType.RUN_CREATED, status="created")
                )
                await event_bus.publish(
                    Event(
                        run_id=run_id,
                        event_type=EventType.PLAN_CREATED,
                        status="created",
                        payload={"nodes": [n.node_id for n in plan.nodes], "route": plan.route},
                    )
                )

                executor = BoundedExecutor(run, plan, store=self._store)
                results = await asyncio.wait_for(executor.execute(), timeout=self.per_case_timeout_s)
            finally:
                if saved_adapters:
                    adapter_registry._adapters.update(saved_adapters)
            run.results = results

            answer = extract_clean_answer(plan, results)
            receipt = executor.build_receipt(answer=answer)
            run.receipt = receipt

            if (
                receipt.validation_status == "timeout"
                or receipt.stop_reason == "global_timeout"
                or receipt.verification_outcome == "timeout"
            ):
                final_status = "timed_out"
            elif receipt.validation_status == "failed" or receipt.verification_outcome == "failed":
                final_status = "failed"
            elif receipt.validation_status == "abstained":
                final_status = "abstained"
            else:
                final_status = "completed"
            run.status = final_status
            self._store.save_receipt(run.run_id, receipt)
            self._store.update_run_status(run.run_id, final_status)

            await event_bus.publish(
                Event(
                    run_id=run.run_id,
                    event_type=EventType.RUN_COMPLETED,
                    status=final_status,
                    payload={"stop_reason": receipt.stop_reason, "elapsed_ms": receipt.elapsed_ms},
                )
            )

            ev0 = receipt.evidence[0] if receipt.evidence else {}
            live_provider = next(
                (
                    r.provider
                    for r in results.values()
                    if r.status == "completed" and r.provider in ("huggingface", "gemini")
                ),
                None,
            )
            if self.strict_live and receipt.simulated_model_calls > 0:
                raise LiveBenchmarkConfigurationError(
                    "Strict live adaptive run executed a simulated mock model; aborting to preserve live provenance."
                )

            if final_status == "timed_out":
                case_exec_mode = "timed_out"
            elif final_status == "failed":
                case_exec_mode = "failed"
            elif receipt.live_model_calls > 0 and receipt.simulated_model_calls == 0:
                case_exec_mode = "live"
            elif receipt.live_model_calls > 0 and receipt.simulated_model_calls > 0:
                case_exec_mode = "mixed"
            elif receipt.live_model_calls == 0 and receipt.simulated_model_calls == 0 and receipt.tool_executions > 0:
                case_exec_mode = "deterministic"
            else:
                case_exec_mode = "mock"

            usage = receipt.usage_summary if isinstance(receipt.usage_summary, dict) else {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            cached_t = int(usage.get("cached_tokens") or 0)
            reasoning_t = int(usage.get("reasoning_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct + reasoning_t))
            token_basis = str(usage.get("token_usage_basis") or "unavailable")
            cost_basis_val = str(getattr(receipt.cost_basis, "value", receipt.cost_basis))
            if cost_basis_val == "metered":
                cost_method = "provider_metered_sum"
            elif receipt.cost_usd is not None and case_exec_mode == "deterministic":
                cost_method = "deterministic_zero_llm_cost"
            elif receipt.cost_usd is not None and receipt.live_model_calls > 0:
                cost_method = "provider_reported_tokens_x_documented_or_env_rate"
            elif receipt.cost_usd is not None:
                cost_method = "adapter_tier_estimate_sum"
            elif int(usage.get("provider_reported_tokens") or 0) == 0 and receipt.live_model_calls > 0:
                cost_method = "unavailable_missing_provider_usage"
            else:
                cost_method = "unavailable_missing_provider_rate"

            comp_execs = list(usage.get("component_executions") or [])
            retrieval_attempts = sum(1 for rec in comp_execs if rec.get("component_type") == "retrieval")

            return {
                "run_id": run_id,
                "output": receipt.answer,
                "error": run.error,
                "elapsed_ms": receipt.elapsed_ms,
                "cost_usd": receipt.cost_usd,
                "cost_basis": cost_basis_val,
                "cost_calculation_method": cost_method,
                "actual_billed_cost_usd": None,
                "actual_billing_verified": False,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached_t,
                "reasoning_tokens": reasoning_t,
                "total_tokens": tt,
                "provider_reported_tokens": int(usage.get("provider_reported_tokens") or 0),
                "token_usage_basis": token_basis,
                "retrieval_queries": int(usage.get("retrieval_queries") or 0),
                "retrieval_attempts": retrieval_attempts,
                "retrieved_source_ids": list(usage.get("retrieved_source_ids") or []),
                "model_calls": receipt.model_calls,
                "model_attempts": int(usage.get("model_attempts") or receipt.model_calls),
                "live_model_calls": receipt.live_model_calls,
                "simulated_model_calls": receipt.simulated_model_calls,
                "tool_executions": receipt.tool_executions,
                "retries": receipt.retry_count,
                "components_used": receipt.executed_components or receipt.route,
                "component_executions": comp_execs,
                "component_execution_count": len(comp_execs),
                "escalated": ev0.get("escalation_action", "") == "escalate" or bool(receipt.escalation_history),
                "abstained": receipt.validation_status == "abstained",
                "verification_passed": receipt.validation_status == "passed",
                "verification_outcome": receipt.verification_outcome,
                "stop_reason": receipt.stop_reason,
                "confidence_level": ev0.get("confidence_level"),
                "confidence_score": ev0.get("confidence_score"),
                "sources": receipt.citations,
                "provider": live_provider or ("deterministic" if case_exec_mode == "deterministic" else "mock"),
                "model": ", ".join(receipt.models_used) if receipt.models_used else "adaptive",
                "execution_mode": case_exec_mode,
                "budget_consumption": receipt.budget_consumption,
                "simulated_multimodal": any(
                    isinstance(r.output, dict) and r.output.get("simulated_multimodal") is True
                    for r in results.values()
                ),
                "status": final_status,
            }
        except asyncio.TimeoutError:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            bc_sum = executor.budget.summary(elapsed_ms) if executor is not None else None
            return {
                "run_id": run_id,
                "output": None,
                "error": f"Adaptive run timed out after {self.per_case_timeout_s:.1f}s.",
                "elapsed_ms": elapsed_ms,
                "cost_usd": bc_sum.get("cost_used_usd") if (bc_sum and bc_sum.get("unpriced_model_attempts", 0) == 0 and bc_sum.get("cost_used_usd")) else None,
                "cost_basis": "unavailable",
                "cost_calculation_method": "unavailable_execution_error",
                "prompt_tokens": executor.budget.prompt_tokens_used if executor is not None else 0,
                "completion_tokens": executor.budget.completion_tokens_used if executor is not None else 0,
                "total_tokens": bc_sum.get("tokens_used", 0) if bc_sum else 0,
                "provider_reported_tokens": executor.budget.provider_reported_tokens_used if executor is not None else 0,
                "token_usage_basis": bc_sum.get("token_usage_basis", "unavailable") if bc_sum else "unavailable",
                "retrieval_queries": 0,
                "retrieved_source_ids": [],
                "model_calls": bc_sum.get("model_calls_used", 0) if bc_sum else 0,
                "model_attempts": bc_sum.get("model_attempts_used", 0) if bc_sum else 0,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": executor._retry_count if executor is not None else 0,
                "components_used": [],
                "component_executions": list(executor.budget.execution_records) if executor is not None else [],
                "component_execution_count": len(executor.budget.execution_records) if executor is not None else 0,
                "retrieval_attempts": 0,
                "escalated": False,
                "abstained": False,
                "verification_passed": False,
                "verification_outcome": "timeout",
                "stop_reason": "global_timeout",
                "confidence_level": None,
                "confidence_score": None,
                "sources": [],
                "provider": "error",
                "model": "adaptive",
                "execution_mode": "timed_out",
                "budget_consumption": bc_sum,
                "status": "timed_out",
            }
        except LiveBenchmarkConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return {
                "run_id": run_id,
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
                "retrieval_queries": 0,
                "retrieved_source_ids": [],
                "model_calls": 0,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": False,
                "verification_outcome": "failed",
                "stop_reason": "evaluation_exception",
                "confidence_level": None,
                "confidence_score": None,
                "sources": [],
                "provider": "error",
                "model": "adaptive",
                "execution_mode": "failed",
                "status": "failed",
            }

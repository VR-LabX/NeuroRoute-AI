"""Controlled fixed-model strategy for NeuroRoute isolated routing evaluation.

Executes a static, non-adaptive workflow (fixed vector retrieval -> fixed
stronger model) using the exact same AdapterRegistry, ChromaDB corpus + upload
ingestion, BoundedExecutor constraints, solver prompts, and scoring rules as the
adaptive pipeline — without calling the adaptive planner (`plan_run` /
`EnhancedAnalyzer`), without switching models, and without dynamic escalation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from api.app.adapters.base import registry as adapter_registry
from api.app.config import get_settings, redact_secrets
from api.app.db import RunStore
from api.app.evals.baseline import FixedBaselinePipeline, LiveBenchmarkConfigurationError
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.gateway import extract_media_payloads, store_run_media, validate_and_process_files
from api.app.planner import DEFAULT_MAX_DEPTH, DEFAULT_MAX_NODES
from packages.shared_schemas.schemas import AgentRole, Node, Plan, Run

CONTROLLED_BASELINE_VERSION = "fixed-stronger-controlled-v1"


class FixedControlledPipeline:
    """Static fixed-model strategy sharing adapter_registry & vector retrieval."""

    def __init__(
        self,
        prefer_live: Optional[bool] = None,
        *,
        strict_live: bool = False,
        max_retries: int = 2,
        per_case_timeout_s: float = 45.0,
        db_path: Optional[str] = None,
    ) -> None:
        self.strict_live = bool(strict_live)
        self.max_retries = max(0, int(max_retries))
        self.per_case_timeout_s = max(1.0, float(per_case_timeout_s))
        self.prefer_live = True if self.strict_live else prefer_live
        resolved_db = db_path or get_settings().eval_db_path
        self._store = RunStore(db_path=resolved_db)
        self.adapter = FixedBaselinePipeline._resolve_adapter(
            self.prefer_live if self.prefer_live is not None else False,
            strict_live=self.strict_live,
        )
        self._ensure_retrieval_adapter()

    @staticmethod
    def _ensure_retrieval_adapter() -> None:
        if adapter_registry.get("vector-retrieval") is None:
            from api.app.adapters.retrieval import RetrievalAdapter

            RetrievalAdapter()

    async def run(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Run the fixed retrieval -> fixed stronger model static workflow."""
        start = time.monotonic()
        run_id = f"ctrl_{int(time.time() * 1000000)}"
        file_list = files or []
        run = Run(run_id=run_id, status="created", mode=mode)  # type: ignore[arg-type]

        saved_adapters: dict[str, Any] = {}
        executor: Optional[BoundedExecutor] = None
        try:
            if self.strict_live:
                for mock_name in ("mock-model", "mock-model-stronger"):
                    if mock_name in adapter_registry._adapters:
                        saved_adapters[mock_name] = adapter_registry._adapters.pop(mock_name)

            sanitized_files, extracted_docs = validate_and_process_files(file_list)
            media_payloads = extract_media_payloads(file_list)
            store_run_media(run_id, media_payloads)

            mode_timeouts = {"fast": 10000, "balanced": 20000, "high_assurance": 30000}
            effective_timeout = min(
                mode_timeouts.get(mode, 20000),
                int(self.per_case_timeout_s * 1000),
            )

            ret_node = Node(
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": query,
                    "uploaded_docs": extracted_docs,
                },
                depends_on=[],
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
            model_node = Node(
                component_type="model",
                component=self.adapter.name,
                agent_role=AgentRole.SOLVER,
                input={
                    "prompt": query,
                    "sources": [],
                    "task_type": "general",
                    "files": sanitized_files,
                },
                depends_on=[ret_node.node_id],
                timeout_ms=effective_timeout,
                max_retries=min(2, self.max_retries),
                validators=["schema_check"],
            )
            plan = Plan(
                run_id=run_id,
                nodes=[ret_node, model_node],
                max_depth=DEFAULT_MAX_DEPTH,
                max_nodes=DEFAULT_MAX_NODES,
                max_model_calls=5,
                timeout_ms=effective_timeout,
                max_retries=0,
                route=[ret_node.component, model_node.component],
                dependencies={
                    "task_type": "general",
                    "mode": mode,
                    "query": query,
                    "uploaded_docs": extracted_docs,
                    "disable_adaptive_escalation": True,
                    "disable_verifier": True,
                    "controlled_fixed_workflow": True,
                },
            )
            run.plan = plan
            self._store.create_run(run)

            executor = BoundedExecutor(run, plan, store=self._store)
            try:
                results = await asyncio.wait_for(
                    executor.execute(),
                    timeout=self.per_case_timeout_s,
                )
            finally:
                if saved_adapters:
                    adapter_registry._adapters.update(saved_adapters)

            run.results = results
            model_res = results.get(model_node.node_id)
            ret_res = results.get(ret_node.node_id)
            answer = extract_clean_answer(plan, results)
            receipt = executor.build_receipt(answer=answer)
            run.receipt = receipt

            node_failed = (model_res is not None and model_res.status != "completed") or (
                ret_res is not None and ret_res.status == "failed"
            )
            model_err_cat = (
                model_res.output.get("error_category")
                if (model_res and isinstance(model_res.output, dict))
                else None
            )
            is_timeout = (
                receipt.validation_status == "timeout"
                or receipt.stop_reason == "global_timeout"
                or model_err_cat == "provider_timeout"
            )
            if is_timeout:
                final_status = "timed_out"
            elif receipt.validation_status == "failed" or node_failed:
                final_status = "failed"
            else:
                final_status = "completed"
            run.status = final_status
            self._store.save_receipt(run.run_id, receipt)
            self._store.update_run_status(run.run_id, final_status)

            if self.strict_live and receipt.simulated_model_calls > 0:
                raise LiveBenchmarkConfigurationError(
                    "Strict live controlled pipeline executed a simulated mock model; aborting to preserve live provenance."
                )

            if final_status == "timed_out":
                case_exec_mode = "timed_out"
            elif final_status == "failed":
                case_exec_mode = "failed"
            elif receipt.live_model_calls > 0 and receipt.simulated_model_calls == 0:
                case_exec_mode = "live"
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
            elif receipt.cost_usd is not None and receipt.live_model_calls > 0:
                cost_method = "provider_reported_tokens_x_documented_or_env_rate"
            elif receipt.cost_usd is not None:
                cost_method = "adapter_tier_estimate_sum"
            elif int(usage.get("provider_reported_tokens") or 0) == 0 and receipt.live_model_calls > 0:
                cost_method = "unavailable_missing_provider_usage"
            else:
                cost_method = "unavailable_missing_provider_rate"

            err_text: Optional[str] = None
            err_cat: Optional[str] = None
            http_status: Optional[int] = None
            for res_item in (model_res, ret_res):
                if res_item is not None and res_item.status != "completed":
                    err_text = redact_secrets(str(res_item.error or "")) or None
                    if isinstance(res_item.output, dict):
                        err_cat = res_item.output.get("error_category") or err_cat
                        http_status = res_item.output.get("http_status") or http_status
                    break
            if is_timeout and not err_cat:
                err_cat = "global_timeout"

            adapter_spec = self.adapter.describe()
            model_id = (
                (model_res.output.get("model") if model_res and isinstance(model_res.output, dict) else None)
                or getattr(self.adapter, "model", None)
                or adapter_spec.model
                or self.adapter.name
            )
            provider_id = (
                model_res.provider
                if (model_res and model_res.provider)
                else adapter_spec.provider
            )

            comp_execs = list(usage.get("component_executions") or [])
            retrieval_attempts = sum(1 for rec in comp_execs if rec.get("component_type") == "retrieval")

            return {
                "run_id": run_id,
                "baseline_version": CONTROLLED_BASELINE_VERSION,
                "output": None if final_status in ("failed", "timed_out") else receipt.answer,
                "error": err_text,
                "error_category": err_cat,
                "http_status": http_status,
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
                "sources": receipt.citations,
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "verification_outcome": "unverified",
                "stop_reason": (
                    "global_timeout"
                    if is_timeout
                    else (
                        "node_failure"
                        if (final_status == "failed" and receipt.stop_reason == "completed")
                        else receipt.stop_reason
                    )
                ),
                "provider": provider_id,
                "model": str(model_id),
                "execution_mode": case_exec_mode,
                "budget_consumption": receipt.budget_consumption,
                "status": final_status,
            }
        except LiveBenchmarkConfigurationError:
            raise
        except asyncio.TimeoutError:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            adapter_spec = self.adapter.describe()
            bc_sum = executor.budget.summary(elapsed_ms) if executor is not None else None
            return {
                "run_id": run_id,
                "baseline_version": CONTROLLED_BASELINE_VERSION,
                "output": None,
                "error": f"Controlled pipeline exceeded timeout ({self.per_case_timeout_s:.1f}s).",
                "error_category": "global_timeout",
                "http_status": None,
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
                "components_used": ["vector-retrieval", self.adapter.name],
                "component_executions": list(executor.budget.execution_records) if executor is not None else [],
                "component_execution_count": len(executor.budget.execution_records) if executor is not None else 0,
                "retrieval_attempts": 0,
                "sources": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "verification_outcome": "timeout",
                "stop_reason": "global_timeout",
                "provider": adapter_spec.provider,
                "model": getattr(self.adapter, "model", None) or adapter_spec.model or self.adapter.name,
                "execution_mode": "timed_out",
                "budget_consumption": bc_sum,
                "status": "timed_out",
            }
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - start) * 1000)
            adapter_spec = self.adapter.describe() if self.adapter else None
            return {
                "run_id": run_id,
                "baseline_version": CONTROLLED_BASELINE_VERSION,
                "output": None,
                "error": redact_secrets(str(exc)),
                "error_category": type(exc).__name__,
                "http_status": None,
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
                "components_used": ["vector-retrieval", self.adapter.name if self.adapter else "unknown"],
                "sources": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "verification_outcome": "failed",
                "stop_reason": "execution_error",
                "provider": adapter_spec.provider if adapter_spec else "error",
                "model": (getattr(self.adapter, "model", None) or (adapter_spec.model if adapter_spec else "error")),
                "execution_mode": "failed",
                "status": "failed",
            }
        finally:
            if saved_adapters:
                adapter_registry._adapters.update(saved_adapters)

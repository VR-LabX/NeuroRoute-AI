"""Adaptive pipeline runner for NeuroRoute evaluation.

Runs queries through the full NeuroRoute adaptive pipeline using the
existing planner and executor directly (same process, no HTTP needed).
"""

from __future__ import annotations

import time
from typing import Any, Optional

from api.app.config import get_settings
from api.app.db import RunStore
from api.app.events import event_bus
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Event, EventType, Run, RunRequest


class AdaptivePipelineRunner:
    """Runs queries through the NeuroRoute adaptive pipeline."""

    def __init__(self, api_base: str = "http://localhost:8000", db_path: Optional[str] = None) -> None:
        self.api_base = api_base
        resolved_db = db_path or get_settings().eval_db_path
        self._store = RunStore(db_path=resolved_db)
        self._ensure_adapters()

    @staticmethod
    def _ensure_adapters() -> None:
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

        cfg = get_settings()
        if (
            cfg.use_live_gemini
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and adapter_registry.get("gemini-model") is None
        ):
            from api.app.adapters.gemini import GeminiAdapter

            GeminiAdapter(name="gemini-model-light", tier="lightweight")
            GeminiAdapter(name="gemini-model", tier="stronger")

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
            results = await executor.execute()
            run.results = results

            answer = extract_clean_answer(plan, results)
            receipt = executor.build_receipt(answer=answer)
            run.receipt = receipt

            if receipt.validation_status == "failed" or receipt.verification_outcome == "failed":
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
            if final_status == "failed":
                case_exec_mode = "failed"
            elif receipt.live_model_calls > 0 and receipt.simulated_model_calls == 0:
                case_exec_mode = "live"
            elif receipt.live_model_calls > 0 and receipt.simulated_model_calls > 0:
                case_exec_mode = "mixed"
            elif receipt.live_model_calls == 0 and receipt.simulated_model_calls == 0 and receipt.tool_executions > 0:
                case_exec_mode = "deterministic"
            else:
                case_exec_mode = "mock"

            return {
                "run_id": run_id,
                "output": receipt.answer,
                "error": run.error,
                "elapsed_ms": receipt.elapsed_ms,
                "cost_usd": receipt.cost_usd,
                "cost_basis": str(getattr(receipt.cost_basis, "value", receipt.cost_basis)),
                "model_calls": receipt.model_calls,
                "live_model_calls": receipt.live_model_calls,
                "simulated_model_calls": receipt.simulated_model_calls,
                "tool_executions": receipt.tool_executions,
                "retries": receipt.retry_count,
                "components_used": receipt.executed_components or receipt.route,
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
                "simulated_multimodal": any(
                    isinstance(r.output, dict) and r.output.get("simulated_multimodal") is True
                    for r in results.values()
                ),
                "status": final_status,
            }
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return {
                "run_id": run_id,
                "output": None,
                "error": str(exc),
                "elapsed_ms": elapsed_ms,
                "cost_usd": None,
                "cost_basis": "unavailable",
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

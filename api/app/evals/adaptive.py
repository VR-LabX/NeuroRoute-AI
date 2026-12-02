"""Adaptive pipeline runner for NeuroRoute evaluation.

Runs queries through the full NeuroRoute adaptive pipeline using the
existing planner and executor directly (same process, no HTTP needed).
"""

from __future__ import annotations

import time
from typing import Any, Optional

from api.app.db import RunStore
from api.app.events import event_bus
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Event, EventType, Run, RunRequest


class AdaptivePipelineRunner:
    """Runs queries through the NeuroRoute adaptive pipeline."""

    def __init__(self, api_base: str = "http://localhost:8000") -> None:
        self.api_base = api_base
        self._store = RunStore(db_path="neuroroute_eval.db")
        self._ensure_adapters()

    @staticmethod
    def _ensure_adapters() -> None:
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

    async def run(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[list[dict[str, Any]]] = None,
        bypass_active_policy: bool = False,
    ) -> dict[str, Any]:
        """Run a query through the NeuroRoute adaptive pipeline."""
        run_id = f"eval_{int(time.time() * 1000000)}"
        file_list = files or []
        request = RunRequest(query=query, mode=mode, files=file_list)  # type: ignore[arg-type]
        run = Run(run_id=run_id, status="created", mode=mode)  # type: ignore[arg-type]

        plan = plan_run(request, run_id, files=file_list, bypass_active_policy=bypass_active_policy)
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
        run.status = "completed"

        answer = extract_clean_answer(plan, results)
        receipt = executor.build_receipt(answer=answer)
        run.receipt = receipt
        self._store.save_receipt(run.run_id, receipt)
        self._store.update_run_status(run.run_id, "completed")

        await event_bus.publish(
            Event(
                run_id=run.run_id,
                event_type=EventType.RUN_COMPLETED,
                status="completed",
                payload={"stop_reason": receipt.stop_reason, "elapsed_ms": receipt.elapsed_ms},
            )
        )

        model_calls = sum(
            1
            for n in plan.nodes
            if n.component_type == "model"
            and results.get(n.node_id)
            and results[n.node_id].status == "completed"
        )

        ev0 = receipt.evidence[0] if receipt.evidence else {}
        return {
            "run_id": run_id,
            "output": receipt.answer,
            "elapsed_ms": receipt.elapsed_ms,
            "cost_usd": receipt.cost_usd if receipt.cost_usd is not None else 0.0,
            "cost_basis": str(getattr(receipt.cost_basis, "value", receipt.cost_basis)),
            "model_calls": model_calls,
            "components_used": receipt.route,
            "escalated": ev0.get("escalation_action", "") == "escalate",
            "abstained": receipt.validation_status == "abstained",
            "verification_passed": receipt.validation_status == "passed",
            "stop_reason": receipt.stop_reason,
            "confidence_level": ev0.get("confidence_level"),
            "confidence_score": ev0.get("confidence_score"),
            "provider": "mock",
            "model": "adaptive",
            "status": run.status,
        }

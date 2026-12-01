"""Adaptive pipeline runner for NeuroRoute evaluation.

Runs queries through the full NeuroRoute adaptive pipeline using the
existing planner and executor directly (same process, no HTTP needed).
"""

from __future__ import annotations

import time
from typing import Any

from api.app.db import RunStore
from api.app.events import event_bus
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Run, RunRequest


class AdaptivePipelineRunner:
    """Runs queries through the NeuroRoute adaptive pipeline via the
    planner and executor directly (same process)."""

    def __init__(self, api_base: str = "http://localhost:8000") -> None:
        self.api_base = api_base
        self._store = RunStore(db_path="neuroroute_eval.db")

    async def run(self, query: str, mode: str = "balanced") -> dict[str, Any]:
        """Run a query through the NeuroRoute adaptive pipeline.

        Creates a run, plans the graph, executes it, and returns
        structured results.
        """
        run_id = f"eval_{int(time.time() * 1000000)}"
        request = RunRequest(query=query, mode=mode)  # type: ignore[arg-type]
        run = Run(run_id=run_id, status="created", mode=mode)  # type: ignore[arg-type]

        # Plan the graph
        plan = plan_run(request, run_id)
        run.plan = plan
        self._store.create_run(run)

        # Emit events
        from packages.shared_schemas.schemas import Event, EventType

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

        # Execute
        executor = BoundedExecutor(run, plan, store=self._store)
        results = await executor.execute()
        run.results = results
        run.status = "completed"

        # Build answer from results
        answer = None
        for nid, res in results.items():
            if res.status == "completed" and res.output:
                answer = str(res.output)
                break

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

        # Count model calls from node results
        model_calls = sum(
            1 for r in results.values() if r.provider == "mock"
        )

        return {
            "run_id": run_id,
            "output": receipt.answer,
            "elapsed_ms": receipt.elapsed_ms,
            "cost_usd": receipt.cost_usd,
            "cost_basis": receipt.cost_basis,
            "model_calls": model_calls,
            "components_used": receipt.route,
            "escalated": receipt.evidence[0].get("escalation_action", "") in ("escalate",) if receipt.evidence else False,
            "abstained": receipt.validation_status == "abstained",
            "verification_passed": receipt.validation_status == "passed",
            "stop_reason": receipt.stop_reason,
            "confidence_level": receipt.evidence[0].get("confidence_level") if receipt.evidence else None,
            "confidence_score": receipt.evidence[0].get("confidence_score") if receipt.evidence else None,
            "provider": "mock",
            "model": "adaptive",
            "status": run.status,
        }

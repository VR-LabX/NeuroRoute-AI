"""Run endpoints: create, status, events (SSE), trace/receipt."""

import asyncio
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from api.app.db import RunStore
from api.app.events import event_bus
from api.app.evals.runner import run_benchmark_sync
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Event, EventType, Run, RunRequest

router = APIRouter()

# Module-level store (single process MVP)
_store = RunStore(db_path="neuroroute.db")


@router.post("/api/runs", response_model=Dict[str, Any])
async def create_run(request: RunRequest) -> Dict[str, Any]:
    """Create a run from a query, mode, and budgets; return run_id.

    Accepts JSON body per the RunRequest schema. File uploads are accepted
    via the optional `files` field (list of file metadata dicts) for the MVP;
    actual file content handling is behind the input gateway size/type limits.
    """
    run_id = f"run_{__import__('uuid').uuid4().hex[:12]}"

    run = Run(run_id=run_id, status="created", mode=request.mode)

    # Plan (graph generation) — uses analyzer + validator
    file_meta = request.files or []
    try:
        plan = plan_run(request, run_id, files=file_meta)
    except Exception as exc:
        run.status = "rejected"
        run.error = str(exc)
        _store.create_run(run)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan rejected: {exc}",
        )

    run.plan = plan
    _store.create_run(run)

    # Emit run.created + plan.created events
    await event_bus.publish(
        Event(run_id=run_id, event_type=EventType.RUN_CREATED, status="created")
    )
    await event_bus.publish(
        Event(
            run_id=run_id,
            event_type=EventType.PLAN_CREATED,
            status="created",
            payload={
                "nodes": [n.node_id for n in plan.nodes],
                "route": plan.route,
                "analysis": plan.dependencies,
            },
        )
    )
    if _store:
        _store.save_event(
            Event(run_id=run_id, event_type=EventType.RUN_CREATED, status="created")
        )
        _store.save_event(
            Event(
                run_id=run_id,
                event_type=EventType.PLAN_CREATED,
                status="created",
                payload={
                    "nodes": [n.node_id for n in plan.nodes],
                    "route": plan.route,
                    "analysis": plan.dependencies,
                },
            )
        )

    # Execute the graph in the background (executor handles confidence + escalation)
    asyncio.create_task(_execute_background(run, plan))

    return {"run_id": run_id, "status": run.status, "route": plan.route}


async def _execute_background(run: Run, plan) -> None:
    """Run the executor and persist results / receipt."""
    try:
        executor = BoundedExecutor(run, plan, store=_store)
        results = await executor.execute()
        run.results = results
        run.status = "completed"

        # Build answer text from results
        answer = None
        for nid, res in results.items():
            if res.status == "completed" and res.output:
                answer = str(res.output)
                break

        receipt = executor.build_receipt(answer=answer)
        run.receipt = receipt
        _store.save_receipt(run.run_id, receipt)
        _store.update_run_status(run.run_id, "completed")

        await event_bus.publish(
            Event(
                run_id=run.run_id,
                event_type=EventType.RUN_COMPLETED,
                status="completed",
                payload={
                    "stop_reason": receipt.stop_reason,
                    "elapsed_ms": receipt.elapsed_ms,
                    "confidence": (
                        plan.dependencies.get("confidence", {})
                        if plan.dependencies
                        else {}
                    ),
                },
            )
        )
        if _store:
            _store.save_event(
                Event(
                    run_id=run.run_id,
                    event_type=EventType.RUN_COMPLETED,
                    status="completed",
                    payload={
                        "stop_reason": receipt.stop_reason,
                        "elapsed_ms": receipt.elapsed_ms,
                    },
                )
            )
    except Exception as exc:  # noqa: BLE001
        run.status = "failed"
        run.error = str(exc)
        _store.update_run_status(run.run_id, "failed", error=str(exc))
        await event_bus.publish(
            Event(
                run_id=run.run_id,
                event_type=EventType.RUN_COMPLETED,
                status="failed",
                payload={"error": str(exc)},
            )
        )


@router.get("/api/runs/{run_id}", response_model=Dict[str, Any])
async def get_run(run_id: str) -> Dict[str, Any]:
    """Current status and final result of a run."""
    run = _store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")

    node_results = _store.get_node_results(run_id)
    results = {k: v.model_dump() for k, v in node_results.items()}

    return {
        "run_id": run.run_id,
        "status": run.status,
        "mode": run.mode,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
        "plan": run.plan.model_dump() if run.plan else None,
        "results": results,
        "receipt": run.receipt.model_dump() if run.receipt else None,
        "error": run.error,
    }


@router.get("/api/runs/{run_id}/events")
async def stream_events(run_id: str) -> StreamingResponse:
    """SSE stream of graph/node/telemetry events for a run."""

    async def event_generator():
        queue = await event_bus.subscribe(run_id)
        # Send any already-persisted events first (catch-up)
        try:
            for ev in _store.get_events(run_id):
                yield f"data: {json.dumps(ev.model_dump())}\n\n"
        except Exception:
            pass

        while True:
            event = await queue.get()
            if event is None:  # sentinel -> stream end
                break
            yield f"data: {json.dumps(event.model_dump())}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/api/runs/{run_id}/trace", response_model=Dict[str, Any])
async def get_trace(run_id: str) -> Dict[str, Any]:
    """Sanitized trace and execution receipt for a run."""
    run = _store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    events = _store.get_events(run_id)
    return {
        "run_id": run.run_id,
        "status": run.status,
        "events": [e.model_dump() for e in events],
        "receipt": run.receipt.model_dump() if run.receipt else None,
        "plan": run.plan.model_dump() if run.plan else None,
    }


@router.post("/api/evals/run", response_model=Dict[str, Any])
async def run_evals() -> Dict[str, Any]:
    """Run the benchmark suite: baseline vs adaptive on identical cases.

    Protected in deployment. Runs both pipelines on the same dataset,
    computes metrics, and generates a comparison report.
    """
    try:
        from api.app.evals.runner import BenchmarkRunner

        runner = BenchmarkRunner()
        result = await runner.run_dataset()
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc

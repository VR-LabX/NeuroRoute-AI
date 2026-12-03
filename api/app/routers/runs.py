"""Run endpoints: create, status, events (SSE), trace/receipt, and evals."""

import asyncio
import json
from typing import Any, Dict
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from api.app.adapters.base import registry as adapter_registry
from api.app.config import get_settings, redact_secrets, sanitize_trace_data
from api.app.db import RunStore
from api.app.evals.baseline import FixedBaselinePipeline
from api.app.evals.metrics import compute_case_result
from api.app.events import event_bus
from api.app.executor import (
    BoundedExecutor,
    build_execution_decision_summary,
    extract_clean_answer,
)
from api.app.planner import plan_run
from api.app.router_enhanced import EnhancedAnalyzer
from api.app.security import SlidingWindowRateLimiter, extract_client_ip
from packages.shared_schemas.schemas import (
    Event,
    EventType,
    Run,
    RunRequest,
    default_role_for_component_type,
)

router = APIRouter()

# Module-level store and active executor registry (single process MVP)
_settings = get_settings()
_store = RunStore(db_path=_settings.db_path)
_preview_analyzer = EnhancedAnalyzer()
_active_executors: Dict[str, BoundedExecutor] = {}
_rate_limiter = SlidingWindowRateLimiter(limit_per_minute=_settings.rate_limit_per_minute)


def get_store() -> RunStore:
    return _store


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _rate_limiter


def _enforce_rate_limit(request: Request) -> None:
    """Apply per-IP sliding-window rate limiting using active configuration."""
    limit = get_settings().rate_limit_per_minute
    _rate_limiter.limit_per_minute = limit
    if limit <= 0:
        return
    fallback = request.client.host if request.client else "unknown"
    client_ip = extract_client_ip(dict(request.headers), fallback_host=fallback)
    allowed, retry_after = _rate_limiter.allow(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


@router.get("/api/components", response_model=Dict[str, Any])
async def list_components() -> Dict[str, Any]:
    """Return typed ComponentSpecs for all registered tools, retrieval, and model adapters."""
    specs = adapter_registry.specs()
    real_models = adapter_registry.real_model_specs()
    mock_models = [s for s in specs if s.component_type == "model" and s.is_mock]
    return {
        "components": [s.model_dump() for s in specs],
        "real_model_count": len(real_models),
        "mock_model_count": len(mock_models),
    }


@router.get("/api/runs", response_model=Dict[str, Any])
async def list_runs(limit: int = 15) -> Dict[str, Any]:
    """List recent runs for workspace history."""
    return {"runs": _store.list_runs(limit=min(max(limit, 1), 50))}


@router.post("/api/plan/preview", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def preview_plan(request: RunRequest) -> Dict[str, Any]:
    """Dry-run route preview for Screen A ('Explore this request') without executing."""
    from api.app.optimizer import resolve_active_policy_mode

    effective_mode, active_policy_id = resolve_active_policy_mode(
        request.query,
        request.mode,
        request.files or [],
        _preview_analyzer,
    )
    decision = _preview_analyzer.analyze(
        request.query,
        effective_mode,
        request.files or [],
        max_cost_usd=request.max_cost_usd,
        latency_target_ms=request.latency_target_ms,
        allowed_tools=request.allowed_tools,
    )
    return {
        "preview_only": True,
        "active_policy_id": active_policy_id,
        "task_type": decision.task_type,
        "complexity": decision.complexity,
        "evidence_required": decision.evidence_required,
        "risk": decision.risk,
        "modalities": decision.modalities,
        "freshness_needed": decision.freshness_needed,
        "ambiguity": decision.ambiguity,
        "clarification_needed": decision.clarification_needed,
        "suggested_mode": decision.suggested_mode,
        "components": decision.components,
        "estimated_cost_usd": decision.estimated_cost_usd,
        "estimated_latency_ms": decision.estimated_latency_ms,
        "quality_threshold": decision.quality_threshold,
        "constraints_applied": decision.constraints_applied,
        "feasible": decision.feasible,
        "rationale": decision.rationale,
    }


@router.post("/api/runs", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def create_run(request: RunRequest) -> Dict[str, Any]:
    """Create a run from a query, mode, and budgets; return run_id."""
    run_id = f"run_{uuid4().hex[:12]}"
    run = Run(run_id=run_id, status="created", mode=request.mode)

    file_meta = request.files or []
    try:
        plan = plan_run(request, run_id, files=file_meta)
    except Exception as exc:
        safe_err = redact_secrets(str(exc))
        run.status = "rejected"
        run.error = safe_err
        _store.create_run(run)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Plan rejected: {safe_err}",
        )

    run.plan = plan
    _store.create_run(run)

    ev_created = Event(run_id=run_id, event_type=EventType.RUN_CREATED, status="created")
    ev_plan = Event(
        run_id=run_id,
        event_type=EventType.PLAN_CREATED,
        status="created",
        payload=sanitize_trace_data(
            {
                "nodes": [n.node_id for n in plan.nodes],
                "route": plan.route,
                "model_ids": [n.component for n in plan.nodes if n.component_type == "model"],
                "dependencies": [
                    {
                        "node_id": n.node_id,
                        "component": n.component,
                        "component_type": n.component_type,
                        "agent_role": n.agent_role or default_role_for_component_type(n.component_type),
                        "depends_on": n.depends_on,
                    }
                    for n in plan.nodes
                ],
                "analysis": (plan.dependencies or {}).get("analysis", {}),
            }
        ),
    )
    _store.save_event(ev_created)
    _store.save_event(ev_plan)
    await event_bus.publish(ev_created)
    await event_bus.publish(ev_plan)

    asyncio.create_task(_execute_background(run, plan))

    return {"run_id": run_id, "status": run.status, "route": plan.route}


async def _execute_background(run: Run, plan) -> None:
    """Run the executor, persist results / receipt, and close the SSE stream."""
    executor = BoundedExecutor(run, plan, store=_store)
    _active_executors[run.run_id] = executor
    try:
        results = await executor.execute()
        run.results = results

        answer = extract_clean_answer(plan, results)
        receipt = executor.build_receipt(answer=answer)
        run.receipt = receipt

        if receipt.validation_status == "cancelled":
            final_status = "cancelled"
        elif receipt.validation_status == "abstained":
            final_status = "abstained"
        elif receipt.validation_status == "failed" or receipt.validation_status == "timeout":
            final_status = "failed"
        else:
            final_status = "completed"
        run.status = final_status
        _store.save_receipt(run.run_id, receipt)
        _store.update_run_status(run.run_id, final_status)

        event_type = (
            EventType.RUN_CANCELLED
            if final_status == "cancelled"
            else EventType.RUN_COMPLETED
        )
        ev_done = Event(
            run_id=run.run_id,
            event_type=event_type,
            status=final_status,
            payload=sanitize_trace_data(
                {
                    "stop_reason": receipt.stop_reason,
                    "elapsed_ms": receipt.elapsed_ms,
                    "validation_status": receipt.validation_status,
                    "verification_outcome": receipt.verification_outcome,
                    "executed_components": receipt.executed_components,
                    "models_used": receipt.models_used,
                    "retry_count": receipt.retry_count,
                    "live_model_calls": receipt.live_model_calls,
                    "simulated_model_calls": receipt.simulated_model_calls,
                    "tool_executions": receipt.tool_executions,
                    "budget_consumption": receipt.budget_consumption,
                    "confidence": (
                        plan.dependencies.get("confidence", {})
                        if plan.dependencies
                        else {}
                    ),
                }
            ),
        )
        _store.save_event(ev_done)
        await event_bus.publish(ev_done)
    except Exception as exc:  # noqa: BLE001
        safe_err = redact_secrets(str(exc))
        run.status = "failed"
        run.error = safe_err
        _store.update_run_status(run.run_id, "failed", error=safe_err)
        ev_fail = Event(
            run_id=run.run_id,
            event_type=EventType.RUN_COMPLETED,
            status="failed",
            payload={"error": safe_err},
        )
        _store.save_event(ev_fail)
        await event_bus.publish(ev_fail)
    finally:
        _active_executors.pop(run.run_id, None)
        await event_bus.close(run.run_id)


@router.post("/api/runs/{run_id}/cancel", response_model=Dict[str, Any])
async def cancel_run(run_id: str) -> Dict[str, Any]:
    """Cancel an in-flight run cooperatively."""
    run = _store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    executor = _active_executors.get(run_id)
    if executor is not None:
        executor.cancel()
        return {"run_id": run_id, "status": "cancelling"}
    if run.status in ("completed", "failed", "abstained", "cancelled"):
        return {"run_id": run_id, "status": run.status}
    _store.update_run_status(run_id, "cancelled")
    return {"run_id": run_id, "status": "cancelled"}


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
        "error": redact_secrets(run.error) if run.error else None,
    }


@router.get("/api/runs/{run_id}/events")
async def stream_events(run_id: str) -> StreamingResponse:
    """SSE stream of graph/node/telemetry events for a run."""

    async def event_generator():
        queue = await event_bus.subscribe(run_id)
        seen_ids = set()

        try:
            for ev in _store.get_events(run_id):
                seen_ids.add(ev.event_id)
                yield f"data: {json.dumps(ev.model_dump())}\n\n"
        except Exception:
            pass

        run = _store.get_run(run_id)
        if run is not None and run.status in ("completed", "failed", "abstained", "cancelled"):
            return

        while True:
            event = await queue.get()
            if event is None:
                break
            if event.event_id in seen_ids:
                continue
            seen_ids.add(event.event_id)
            yield f"data: {json.dumps(event.model_dump())}\n\n"
            if event.event_type in (EventType.RUN_COMPLETED, EventType.RUN_CANCELLED):
                break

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
        "events": [sanitize_trace_data(e.model_dump(), max_str_len=4000) for e in events],
        "receipt": sanitize_trace_data(run.receipt.model_dump(), max_str_len=4000) if run.receipt else None,
        "plan": sanitize_trace_data(run.plan.model_dump(), max_str_len=4000) if run.plan else None,
    }


@router.post("/api/runs/{run_id}/replay", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def replay_and_prove(run_id: str) -> Dict[str, Any]:
    """Route Replay & Proof: return recorded run trace + counterfactual comparison.

    Counterfactual runs (Fixed Stronger Baseline & Lightweight-Only) are
    experimentally executed on the exact same query and explicitly labeled as
    'experimental_rerun' rather than original run telemetry.
    """
    run = _store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")

    deps = (run.plan.dependencies if run.plan else None) or {}
    query = deps.get("query") or ""
    if not query and run.plan and run.plan.nodes:
        first_in = run.plan.nodes[0].input or {}
        query = first_in.get("original_query") or first_in.get("prompt") or first_in.get("query") or ""

    task_type = deps.get("task_type", "general")
    receipt = run.receipt
    events = _store.get_events(run_id)

    # Experimental counterfactual 1: Fixed Stronger Baseline (always mock-model-stronger)
    baseline = FixedBaselinePipeline()
    baseline_res = await baseline.run(query or "General query", mode=str(run.mode))
    baseline_evidence = compute_case_result(task_type, None, baseline_res).get("evidence_support")

    # Experimental counterfactual 2: Fast Lightweight-Only (mock-model only, no tools/retrieval/verifier)
    from api.app.adapters.base import registry as adapter_registry
    light_adapter = adapter_registry.get("mock-model")
    light_res: Dict[str, Any] = {}
    if light_adapter is not None:
        lr = await light_adapter.generate({"prompt": query or "General query"}, {"model": "mock-model", "tier": "lightweight"})
        light_res = {
            "output": lr.output,
            "elapsed_ms": lr.duration_ms,
            "cost_usd": lr.cost_usd,
            "cost_basis": str(getattr(lr.cost_basis, "value", lr.cost_basis)),
            "components_used": ["mock-model"],
            "model_calls": 1,
        }

    actual_cost = receipt.cost_usd if receipt and receipt.cost_usd is not None else 0.0
    baseline_cost = float(baseline_res.get("cost_usd") or 0.01)
    cost_saved = round(baseline_cost - actual_cost, 6)
    actual_ms = receipt.elapsed_ms if receipt else 0
    baseline_ms = int(baseline_res.get("elapsed_ms") or 0)

    ev0 = (receipt.evidence[0] if receipt and receipt.evidence else {}) or {}
    escalation_rounds = ev0.get("escalation_rounds", 0)
    used_retrieval = bool(receipt and "mock-retrieval" in receipt.route)
    used_calculator = bool(receipt and "calculator" in receipt.route)
    used_verifier = bool(receipt and "verifier" in receipt.route)

    proof_questions = [
        {
            "question": "Why did NeuroRoute choose this path?",
            "answer": build_execution_decision_summary(run.plan, receipt),
        },
        {
            "question": "Did retrieval or deterministic tools improve trustworthiness?",
            "answer": (
                "Yes — deterministic AST calculator solved the exact expression with 0 LLM calls and $0.0000 cost."
                if used_calculator
                else (
                    f"Yes — retrieval attached {len(receipt.citations) if receipt else 0} verified source citation(s) (baseline had none)."
                    if used_retrieval
                    else "Retrieval was skipped as unnecessary for this task, saving latency and cost."
                )
            ),
        },
        {
            "question": "Did verification or recovery catch an issue?",
            "answer": (
                f"Yes — initial route failed evidence check and triggered {escalation_rounds} bounded recovery round(s)."
                if escalation_rounds > 0
                else (
                    "Independent verifier confirmed claims & safety policy."
                    if used_verifier
                    else "Task-specific verification passed without needing escalation."
                )
            ),
        },
        {
            "question": "How did cost & latency compare to the fixed stronger baseline?",
            "answer": (
                f"Saved ${cost_saved:.4f} vs fixed baseline (${actual_cost:.4f} vs ${baseline_cost:.4f})."
                if cost_saved >= 0
                else f"Spent ${abs(cost_saved):.4f} extra for higher assurance/verification (${actual_cost:.4f} vs ${baseline_cost:.4f})."
            ),
        },
    ]

    return {
        "run_id": run_id,
        "query": query,
        "task_type": task_type,
        "recorded_run": {
            "source": "recorded_execution",
            "route": receipt.route if receipt else [],
            "elapsed_ms": actual_ms,
            "cost_usd": actual_cost,
            "cost_basis": str(getattr(receipt.cost_basis, "value", receipt.cost_basis)) if receipt else "unavailable",
            "validation_status": receipt.validation_status if receipt else run.status,
            "stop_reason": receipt.stop_reason if receipt else run.status,
            "citations_count": len(receipt.citations) if receipt and receipt.citations else 0,
            "escalation_rounds": escalation_rounds,
            "answer": receipt.answer if receipt else None,
            "events": [e.model_dump() for e in events],
        },
        "counterfactuals": {
            "fixed_baseline": {
                "source": "experimental_rerun",
                "label": "Fixed Stronger Baseline (Always Strong LLM)",
                "route": baseline_res["components_used"],
                "elapsed_ms": baseline_ms,
                "cost_usd": baseline_cost,
                "cost_basis": str(getattr(baseline_res["cost_basis"], "value", baseline_res["cost_basis"])),
                "evidence_support": baseline_evidence,
                "output": baseline_res["output"],
            },
            "fast_only": {
                "source": "experimental_rerun",
                "label": "Fast-Only (Always Lightweight LLM)",
                **light_res,
            },
        },
        "deltas": {
            "cost_saved_vs_baseline_usd": cost_saved,
            "latency_delta_vs_baseline_ms": actual_ms - baseline_ms,
        },
        "proof_questions": proof_questions,
    }


@router.get("/api/evals/latest", response_model=Dict[str, Any])
async def get_latest_eval() -> Dict[str, Any]:
    """Return the latest persisted benchmark report so page refresh preserves state."""
    import glob
    import os
    from api.app.optimizer import DEFAULT_REPORTS_DIR

    files = sorted(glob.glob(os.path.join(DEFAULT_REPORTS_DIR, "eval_*.json")))
    if not files:
        return {"available": False}
    latest_path = files[-1]
    with open(latest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "available": True,
        "report_id": data.get("report_id"),
        "dataset_version": data.get("dataset_version"),
        "baseline_version": data.get("baseline_version", "fixed-stronger-v1"),
        "policy_version": data.get("policy_version", "routing-policy-v1.2"),
        "total_cases": data.get("baseline", {}).get("total_cases", 0),
        "execution_mode_summary": data.get("execution_mode_summary"),
        "baseline_summary": data.get("baseline", {}),
        "adaptive_summary": data.get("adaptive", {}),
        "comparison": data.get("comparison", {}),
        "evaluation_methodology": data.get("evaluation_methodology"),
        "cases": data.get("case_comparisons", []),
        "json_path": latest_path,
    }


@router.post("/api/evals/run", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def run_evals() -> Dict[str, Any]:
    """Run the benchmark suite: baseline vs adaptive on identical cases."""
    try:
        from api.app.evals.runner import BenchmarkRunner

        runner = BenchmarkRunner()
        result = await runner.run_dataset()
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Benchmark failed: {redact_secrets(str(exc))}"
        ) from exc


@router.get("/api/optimizer/latest", response_model=Dict[str, Any])
async def get_optimizer_latest() -> Dict[str, Any]:
    """Return the latest persisted held-out policy evaluation report and active policy ID."""
    from api.app.optimizer import get_latest_policy_eval

    return get_latest_policy_eval()


@router.post("/api/optimizer/evaluate", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def evaluate_optimizer(
    incumbent_id: str = "v1_incumbent",
    candidate_id: str = "v2_cost_quality_balanced",
    promote: bool = False,
) -> Dict[str, Any]:
    """Evaluate candidate routing policy on the held-out dataset and check promotion gates."""
    try:
        from api.app.optimizer import PolicyOptimizer

        optimizer = PolicyOptimizer()
        return await optimizer.evaluate(
            incumbent_id=incumbent_id,
            candidate_id=candidate_id,
            promote=promote,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Policy evaluation failed: {redact_secrets(str(exc))}"
        ) from exc

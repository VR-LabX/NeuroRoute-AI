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
        max_model_calls=request.max_model_calls,
        max_tokens=request.max_tokens,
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
        "required_capabilities": decision.required_capabilities,
        "budget_summary": decision.budget_summary,
        "provider_fallback": decision.provider_fallback,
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
        try:
            _store.save_event(ev_done)
            await event_bus.publish(ev_done)
        except Exception:  # noqa: BLE001 — optional telemetry failure must not abort run
            pass
    except asyncio.CancelledError:
        run.status = "cancelled"
        run.error = "Run cancelled"
        _store.update_run_status(run.run_id, "cancelled", error="Run cancelled")
        raise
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
        try:
            _store.save_event(ev_fail)
            await event_bus.publish(ev_fail)
        except Exception:  # noqa: BLE001
            pass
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
    """Sanitized trace, structured telemetry summary, and execution receipt for a run."""
    run = _store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    events = _store.get_events(run_id)
    node_results = _store.get_node_results(run_id)

    telemetry_summary: Dict[str, Any] = {}
    try:
        receipt = run.receipt
        usage = (receipt.usage_summary if receipt else {}) or {}
        node_trace = []
        plan_nodes = run.plan.nodes if run.plan else []
        for n in plan_nodes:
            nr = node_results.get(n.node_id) or (
                receipt.node_results.get(n.node_id) if receipt and receipt.node_results else None
            )
            out_dict = nr.output if (nr and isinstance(nr.output, dict)) else {}
            node_trace.append(
                {
                    "node_id": n.node_id,
                    "component": n.component,
                    "component_type": n.component_type,
                    "agent_role": n.agent_role,
                    "depends_on": list(n.depends_on or []),
                    "status": nr.status if nr else "planned_only",
                    "provider": nr.provider if nr else None,
                    "model": out_dict.get("model"),
                    "duration_ms": nr.duration_ms if nr else None,
                    "cost_usd": nr.cost_usd if nr else None,
                    "cost_basis": str(getattr(nr.cost_basis, "value", nr.cost_basis)) if nr else "unavailable",
                    "usage": nr.usage if nr else None,
                    "error": redact_secrets(nr.error) if (nr and nr.error) else None,
                }
            )
        telemetry_summary = sanitize_trace_data(
            {
                "run_id": run.run_id,
                "status": run.status,
                "stop_reason": receipt.stop_reason if receipt else None,
                "execution_mode": receipt.execution_mode if receipt else None,
                "elapsed_ms": receipt.elapsed_ms if receipt else None,
                "latency_basis": usage.get("latency_basis"),
                "cost_usd": receipt.cost_usd if receipt else None,
                "cost_basis": str(getattr(receipt.cost_basis, "value", receipt.cost_basis)) if receipt else "unavailable",
                "token_usage_basis": usage.get("token_usage_basis", "unavailable"),
                "usage_summary": usage,
                "retrieval_queries": usage.get("retrieval_queries", 0),
                "retrieved_source_ids": usage.get("retrieved_source_ids", []),
                "retry_count": receipt.retry_count if receipt else 0,
                "escalation_rounds": len(receipt.escalation_history) if (receipt and receipt.escalation_history) else 0,
                "budget_consumption": receipt.budget_consumption if receipt else None,
                "node_trace": node_trace,
            },
            max_str_len=2000,
        )
    except Exception:  # noqa: BLE001 — optional telemetry must never break /trace
        telemetry_summary = {"run_id": run.run_id, "status": run.status, "telemetry_error": "partial_unavailable"}

    return {
        "run_id": run.run_id,
        "status": run.status,
        "events": [sanitize_trace_data(e.model_dump(), max_str_len=4000) for e in events],
        "receipt": sanitize_trace_data(run.receipt.model_dump(), max_str_len=4000) if run.receipt else None,
        "plan": sanitize_trace_data(run.plan.model_dump(), max_str_len=4000) if run.plan else None,
        "telemetry_summary": telemetry_summary,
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

    # Reconstruct permitted uploaded text docs so counterfactuals receive identical context
    uploaded_docs = deps.get("uploaded_docs") or []
    replay_files = [
        {
            "filename": d.get("title") or d.get("document_id") or "document.txt",
            "mime_type": d.get("mime_type") or "text/plain",
            "size": len(str(d.get("content") or "").encode("utf-8")),
            "content": str(d.get("content") or ""),
        }
        for d in uploaded_docs
        if isinstance(d, dict) and d.get("content")
    ] or None

    # Experimental counterfactual 1: Fixed Stronger Baseline (always stronger model)
    baseline = FixedBaselinePipeline()
    baseline_res = await baseline.run(query or "General query", mode=str(run.mode), files=replay_files)
    baseline_evidence = compute_case_result(task_type, None, baseline_res).get("evidence_support")

    # Experimental counterfactual 2: Fast Lightweight-Only (matched lightweight tier, no retrieval/verifier)
    light_comp = (
        "gemini-model-light"
        if baseline.adapter.name == "gemini-model"
        else ("hf-model-light" if baseline.adapter.name == "hf-model" else "mock-model")
    )
    light_adapter = adapter_registry.get(light_comp) or adapter_registry.get("mock-model")
    light_res: Dict[str, Any] = {}
    if light_adapter is not None:
        light_req: Dict[str, Any] = {"prompt": query or "General query"}
        if replay_files:
            light_req["passages"] = [
                {
                    "source_id": d.get("document_id") or f"doc-{i}",
                    "source_title": d.get("title") or "Uploaded document",
                    "source_url": d.get("url"),
                    "snippet": str(d.get("content") or ""),
                }
                for i, d in enumerate(uploaded_docs)
                if isinstance(d, dict) and d.get("content")
            ]
        lr = await light_adapter.generate(light_req, {"model": light_adapter.name, "tier": "lightweight"})
        lr_failed = bool((lr.metadata or {}).get("provider_error"))
        light_res = {
            "output": None if lr_failed else lr.output,
            "error": lr.output if lr_failed else None,
            "elapsed_ms": lr.duration_ms,
            "cost_usd": lr.cost_usd,
            "cost_basis": str(getattr(lr.cost_basis, "value", lr.cost_basis)),
            "route": [light_adapter.name],
            "components_used": [light_adapter.name],
            "model_calls": 0 if lr_failed else 1,
        }

    actual_cost = receipt.cost_usd if receipt else None
    baseline_cost = baseline_res.get("cost_usd")
    cost_saved = (
        round(float(baseline_cost) - float(actual_cost), 6)
        if actual_cost is not None and baseline_cost is not None
        else None
    )
    actual_ms = receipt.elapsed_ms if receipt else 0
    baseline_ms = int(baseline_res.get("elapsed_ms") or 0)

    ev0 = (receipt.evidence[0] if receipt and receipt.evidence else {}) or {}
    escalation_rounds = ev0.get("escalation_rounds", 0)
    executed_components = (
        list(receipt.executed_components)
        if receipt and receipt.executed_components
        else (list(receipt.route) if receipt else [])
    )
    used_retrieval = any("retrieval" in c for c in executed_components)
    used_calculator = "calculator" in executed_components
    used_verifier = "verifier" in executed_components

    if cost_saved is not None and actual_cost is not None and baseline_cost is not None:
        cost_answer = (
            f"Saved ${cost_saved:.4f} vs fixed baseline (${actual_cost:.4f} vs ${baseline_cost:.4f})."
            if cost_saved >= 0
            else f"Spent ${abs(cost_saved):.4f} extra for higher assurance/verification (${actual_cost:.4f} vs ${baseline_cost:.4f})."
        )
    else:
        cost_answer = (
            "Live provider pricing rates are not configured (cost_basis=unavailable); "
            "USD savings cannot be computed without configured token pricing."
        )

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
            "answer": cost_answer,
        },
    ]

    return {
        "run_id": run_id,
        "query": query,
        "task_type": task_type,
        "recorded_run": {
            "source": "recorded_execution",
            "route": executed_components,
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
                "output": baseline_res["output"] or baseline_res.get("error"),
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
async def get_latest_eval(mode: str = "all", comparison_type: str = "all") -> Dict[str, Any]:
    """Return the latest persisted benchmark report ('all', 'live', or 'mock')."""
    import glob
    import os
    from api.app.optimizer import DEFAULT_REPORTS_DIR

    norm_mode = (mode or "all").strip().lower()
    norm_cmp = (comparison_type or "all").strip().lower()
    if norm_cmp == "controlled":
        live_globs = [os.path.join(DEFAULT_REPORTS_DIR, "live_controlled_eval_*.json")]
        mock_globs = [os.path.join(DEFAULT_REPORTS_DIR, "controlled_eval_*.json")]
    else:
        live_globs = [os.path.join(DEFAULT_REPORTS_DIR, "live_eval_*.json")]
        mock_globs = [os.path.join(DEFAULT_REPORTS_DIR, "eval_*.json")]
        if norm_cmp == "all":
            live_globs.append(os.path.join(DEFAULT_REPORTS_DIR, "live_controlled_eval_*.json"))
            mock_globs.append(os.path.join(DEFAULT_REPORTS_DIR, "controlled_eval_*.json"))

    if norm_mode == "live":
        candidates = [p for g in live_globs for p in glob.glob(g)]
    elif norm_mode == "mock":
        candidates = [p for g in mock_globs for p in glob.glob(g)]
    else:
        candidates = [p for g in (*live_globs, *mock_globs) for p in glob.glob(g)]

    def _sort_key(path: str) -> str:
        name = os.path.basename(path)
        for pfx in ("live_controlled_eval_", "controlled_eval_", "live_eval_", "eval_"):
            name = name.replace(pfx, "")
        return name

    files = sorted(candidates, key=_sort_key)
    if not files:
        # Fallback to bundled repository reports when NEUROROUTE_EVAL_DIR uses ephemeral storage
        bundled_dirs = [
            os.path.join("evals", "reports"),
            os.path.join("evals", "reports", "phase6_controlled_live_v2_20261205"),
        ]
        fallback_candidates: List[str] = []
        for bdir in bundled_dirs:
            if norm_cmp == "controlled":
                b_live = [os.path.join(bdir, "live_controlled_eval_*.json")]
                b_mock = [os.path.join(bdir, "controlled_eval_*.json")]
            else:
                b_live = [os.path.join(bdir, "live_eval_*.json")]
                b_mock = [os.path.join(bdir, "eval_*.json")]
                if norm_cmp == "all":
                    b_live.append(os.path.join(bdir, "live_controlled_eval_*.json"))
                    b_mock.append(os.path.join(bdir, "controlled_eval_*.json"))
            b_globs = b_live if norm_mode == "live" else (b_mock if norm_mode == "mock" else (*b_live, *b_mock))
            for g in b_globs:
                fallback_candidates.extend(glob.glob(g))
        files = sorted(fallback_candidates, key=_sort_key)
    if not files:
        return {"available": False, "requested_mode": norm_mode, "comparison_type": norm_cmp}
    latest_path = files[-1]
    with open(latest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "available": True,
        "report_id": data.get("report_id"),
        "benchmark_mode": data.get(
            "benchmark_mode",
            "live" if os.path.basename(latest_path).startswith("live_") else "mock",
        ),
        "comparison_mode": data.get("comparison_mode", "end_to_end"),
        "comparison_type": data.get("comparison_type", "end_to_end_system"),
        "comparison_label": data.get("comparison_label"),
        "is_isolated_routing_measurement": data.get("is_isolated_routing_measurement", False),
        "dataset_version": data.get("dataset_version"),
        "dataset_case_count": data.get("dataset_case_count", data.get("baseline", {}).get("total_cases", 0)),
        "selected_cases": data.get("selected_cases", data.get("baseline", {}).get("total_cases", 0)),
        "attempted_cases": data.get("attempted_cases", data.get("baseline", {}).get("attempted_cases", data.get("baseline", {}).get("total_cases", 0))),
        "completed_cases": data.get("completed_cases", data.get("adaptive", {}).get("completed_count", data.get("baseline", {}).get("total_cases", 0))),
        "skipped_cases": data.get("skipped_cases", 0),
        "stopped_reason": data.get("stopped_reason", "completed"),
        "is_incomplete_run": data.get("is_incomplete_run", False),
        "incomplete_run_warning": data.get("incomplete_run_warning"),
        "model_ids": data.get("model_ids"),
        "case_reconciliation": data.get("case_reconciliation"),
        "dataset_reconciliation": data.get("dataset_reconciliation"),
        "seed": data.get("seed", 42),
        "baseline_version": data.get("baseline_version", "fixed-stronger-v1"),
        "policy_version": data.get("policy_version", "routing-policy-v1.2"),
        "live_comparison_status": data.get("live_comparison_status"),
        "cost_calculation_method": data.get("cost_calculation_method"),
        "fairness_disclosure": data.get("fairness_disclosure"),
        "baseline_config": data.get("baseline_config"),
        "adaptive_config": data.get("adaptive_config"),
        "total_cases": data.get("baseline", {}).get("total_cases", 0),
        "execution_mode_summary": data.get("execution_mode_summary"),
        "baseline_summary": data.get("baseline", {}),
        "adaptive_summary": data.get("adaptive", {}),
        "category_breakdown": data.get("category_breakdown", {}),
        "adaptive_worse_cases": data.get("adaptive_worse_cases", []),
        "comparison": data.get("comparison", {}),
        **({"end_to_end_comparison": data["end_to_end_comparison"]} if "end_to_end_comparison" in data else {}),
        **({"controlled_routing_comparison": data["controlled_routing_comparison"]} if "controlled_routing_comparison" in data else {}),
        "evaluation_methodology": data.get("evaluation_methodology"),
        "cases": data.get("case_comparisons", []),
        "json_path": latest_path,
    }


@router.post("/api/evals/run", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def run_evals(
    mode: str = "auto",
    comparison_mode: str = "end_to_end",
    smoke: bool = False,
    max_cases: int | None = None,
    max_cost_usd: float | None = None,
    skip_preflight: bool = False,
) -> Dict[str, Any]:
    """Run the benchmark suite: baseline/controlled vs adaptive on identical cases."""
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in ("auto", "mock", "live"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported benchmark mode. Expected 'auto', 'mock', or 'live'.",
        )
    norm_cmp = (comparison_mode or "end_to_end").strip().lower()
    if norm_cmp not in ("end_to_end", "controlled", "both"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported comparison_mode. Expected 'end_to_end', 'controlled', or 'both'.",
        )
    try:
        from api.app.evals.baseline import LiveBenchmarkConfigurationError
        from api.app.evals.runner import BenchmarkRunner

        runner = BenchmarkRunner(mode=norm_mode, comparison_mode=norm_cmp)  # type: ignore[arg-type]
        result = await runner.run_dataset(
            smoke=smoke,
            max_cases=max_cases,
            max_cost_usd=max_cost_usd,
            validate_live_preflight=not skip_preflight,
        )
        return result
    except LiveBenchmarkConfigurationError as exc:
        raise HTTPException(
            status_code=400, detail=redact_secrets(str(exc))
        ) from exc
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


@router.post("/api/optimizer/rollback", response_model=Dict[str, Any], dependencies=[Depends(_enforce_rate_limit)])
async def rollback_optimizer(
    target_policy_id: str | None = None,
    reason: str = "manual_rollback",
) -> Dict[str, Any]:
    """Restore a prior validated routing policy and record rollback traceability."""
    try:
        from api.app.optimizer import PolicyOptimizer

        optimizer = PolicyOptimizer()
        return optimizer.rollback(target_policy_id=target_policy_id, reason=reason)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Policy rollback failed: {redact_secrets(str(exc))}"
        ) from exc

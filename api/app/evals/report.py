"""Benchmark report generation for NeuroRoute.

Generates a comparison report between fixed baseline and adaptive pipeline
results, saved as JSON and markdown.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from .metrics import EVALUATOR_VERSION, aggregate, compute_paired_comparison, compute_subset_comparison_views


def _collect_model_ids(results: list[dict[str, Any]]) -> list[str]:
    """Collect unique non-placeholder model IDs executed across an arm."""
    seen: list[str] = []
    for row in results:
        if row.get("status") == "skipped":
            continue
        raw_model = row.get("model")
        if raw_model and str(raw_model) not in ("adaptive", "none", "error"):
            for part in str(raw_model).split(","):
                m = part.strip()
                if m and m not in seen:
                    seen.append(m)
        for comp in row.get("component_executions") or []:
            if isinstance(comp, dict) and comp.get("component_type") == "model":
                cm = comp.get("model")
                if cm and str(cm) not in seen:
                    seen.append(str(cm))
    return seen


def _delta(a_val: Any, b_val: Any) -> float | None:
    if a_val is None or b_val is None:
        return None
    return float(a_val) - float(b_val)


def _build_worse_cases(
    case_comparisons: list[dict[str, Any]],
    paired: dict[str, Any],
    *,
    left_key: str = "baseline",
    right_key: str = "adaptive",
) -> list[dict[str, Any]]:
    cat_by_case_id = {
        str(c.get("case_id")): str(c.get("category"))
        for c in case_comparisons
        if c.get("case_id")
    }
    worse_cases: list[dict[str, Any]] = []
    for item in paired.get("adaptive_accuracy_regressions") or []:
        cid = str(item.get("case_id") or "")
        worse_cases.append({**item, "category": cat_by_case_id.get(cid, "unknown")})
    for row in case_comparisons:
        b_side = row.get(left_key) or {}
        a_side = row.get(right_key) or {}
        if b_side.get("correctness") == a_side.get("correctness") and b_side.get("correctness") == "correct":
            a_cost = a_side.get("cost_usd")
            b_cost = b_side.get("cost_usd")
            a_ms = a_side.get("elapsed_ms")
            b_ms = b_side.get("elapsed_ms")
            reasons = []
            if a_cost is not None and b_cost is not None and float(a_cost) > float(b_cost) + 1e-6:
                reasons.append("higher_cost")
            if a_ms is not None and b_ms is not None and float(a_ms) > float(b_ms) + 100.0:
                reasons.append("higher_latency")
            if reasons:
                worse_cases.append(
                    {
                        "case_id": row.get("case_id"),
                        "category": row.get("category"),
                        "reason": "+".join(reasons),
                        "baseline_correctness": b_side.get("correctness"),
                        "adaptive_correctness": a_side.get("correctness"),
                        "baseline_ms": b_ms,
                        "adaptive_ms": a_ms,
                        "baseline_cost_usd": b_cost,
                        "adaptive_cost_usd": a_cost,
                    }
                )
    return worse_cases


def _build_paired_section(
    baseline_results: list[dict[str, Any]],
    adaptive_results: list[dict[str, Any]],
    case_comparisons: list[dict[str, Any]],
    *,
    left_key: str = "baseline",
    right_key: str = "adaptive",
    comparison_type: str,
    comparison_label: str,
    is_isolated_routing_measurement: bool,
    baseline_version: str,
    policy_version: str,
    fairness_disclosure: dict[str, Any],
    expected_case_ids: list[str] | None = None,
    budget_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute one self-contained paired comparison block."""
    baseline_agg = aggregate(baseline_results, expected_case_ids=expected_case_ids)
    adaptive_agg = aggregate(adaptive_results, expected_case_ids=expected_case_ids)
    paired = compute_paired_comparison(baseline_results, adaptive_results)
    p50_delta = _delta(adaptive_agg.get("p50_latency_ms"), baseline_agg.get("p50_latency_ms"))
    p95_adequate = bool(adaptive_agg.get("p95_sample_adequate")) and bool(
        baseline_agg.get("p95_sample_adequate")
    )
    p95_delta = (
        _delta(adaptive_agg.get("p95_latency_ms"), baseline_agg.get("p95_latency_ms"))
        if p95_adequate
        else None
    )
    category_breakdown = _compute_category_breakdown(
        case_comparisons, left_key=left_key, right_key=right_key
    )
    comparison_views = compute_subset_comparison_views(
        baseline_results, adaptive_results, case_comparisons
    )
    worse_cases = _build_worse_cases(
        case_comparisons, paired, left_key=left_key, right_key=right_key
    )
    comparison = {
        "accuracy_delta": _delta(adaptive_agg.get("accuracy"), baseline_agg.get("accuracy")),
        "latency_delta_ms": _delta(adaptive_agg.get("mean_latency_ms"), baseline_agg.get("mean_latency_ms")),
        "p50_latency_delta_ms": p50_delta,
        "p95_latency_delta_ms": p95_delta,
        "cost_delta_usd": _delta(adaptive_agg.get("mean_cost_usd"), baseline_agg.get("mean_cost_usd")),
        "total_cost_delta_usd": _delta(adaptive_agg.get("total_cost_usd"), baseline_agg.get("total_cost_usd")),
        "model_calls_delta": _delta(adaptive_agg.get("mean_model_calls"), baseline_agg.get("mean_model_calls")),
        "escalation_rate_delta": _delta(adaptive_agg.get("escalation_rate"), baseline_agg.get("escalation_rate")),
        "abstention_rate_delta": _delta(adaptive_agg.get("abstention_rate"), baseline_agg.get("abstention_rate")),
        **paired,
    }
    return {
        "comparison_type": comparison_type,
        "comparison_label": comparison_label,
        "is_isolated_routing_measurement": is_isolated_routing_measurement,
        "baseline_version": baseline_version,
        "policy_version": policy_version,
        "evaluator_version": EVALUATOR_VERSION,
        "budget_policy": budget_policy or {
            "benchmark_max_cost_usd": None,
            "per_run_default_max_cost_usd": 1.0,
            "per_run_default_max_model_calls": 5,
            "per_case_timeout_s": None,
        },
        "fairness_disclosure": fairness_disclosure,
        "baseline": baseline_agg,
        "adaptive": adaptive_agg,
        "category_breakdown": category_breakdown,
        "comparison_views": comparison_views,
        "adaptive_worse_cases": worse_cases,
        "comparison": comparison,
    }


def generate_report(
    dataset_version: str,
    baseline_results: list[dict[str, Any]],
    adaptive_results: list[dict[str, Any]],
    output_dir: str = "evals/reports",
    case_comparisons: list[dict[str, Any]] | None = None,
    policy_version: str = "routing-policy-v1.2",
    baseline_version: str = "fixed-stronger-v1",
    dataset_reconciliation: dict[str, Any] | None = None,
    seed: int = 42,
    benchmark_mode: str = "auto",
    attempted_cases: int | None = None,
    completed_cases: int | None = None,
    stopped_reason: str = "completed",
    fairness_disclosure: dict[str, Any] | None = None,
    report_prefix: str | None = None,
    comparison_mode: str = "end_to_end",
    controlled_results: list[dict[str, Any]] | None = None,
    controlled_version: str = "fixed-stronger-controlled-v1",
    controlled_fairness_disclosure: dict[str, Any] | None = None,
    expected_case_ids: list[str] | None = None,
    budget_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate comparison report(s) separating end-to-end vs controlled routing."""
    resolved_expected_ids: list[str] | None = None
    if expected_case_ids is not None:
        resolved_expected_ids = [str(cid) for cid in expected_case_ids]
    else:
        # Derive canonical ID universe across all supplied arms when caller omits explicit selected IDs
        # so arm length/ID mismatches are caught rather than masked by per-arm len(results).
        seen_union: set[str] = set()
        union_ids: list[str] = []
        for arm_list in (baseline_results, adaptive_results, controlled_results or []):
            for row in arm_list:
                raw_cid = row.get("case_id")
                cid = str(raw_cid).strip() if raw_cid is not None else ""
                if cid and cid not in seen_union:
                    seen_union.add(cid)
                    union_ids.append(cid)
        if union_ids:
            resolved_expected_ids = union_ids

    is_controlled_only = comparison_mode == "controlled"
    primary_type = (
        "controlled_routing"
        if is_controlled_only
        else ("end_to_end_and_controlled" if comparison_mode == "both" else "end_to_end_system")
    )
    primary_label = (
        "Controlled Routing Comparison (Fixed Stronger Model + Shared Vector Retrieval vs. Adaptive Routing)"
        if is_controlled_only
        else (
            "Dual Comparison: End-to-End System (Comparison A) + Controlled Routing (Comparison B)"
            if comparison_mode == "both"
            else "End-to-End System Comparison (Complete Adaptive System vs. Unassisted Baseline — NOT isolated routing)"
        )
    )
    default_primary_fairness = fairness_disclosure or {
        "comparison_scope": (
            "Controlled routing comparison sharing vector-retrieval corpus/uploads, solver prompts, and BoundedExecutor constraints."
            if is_controlled_only
            else "End-to-end complete-system comparison (NOT an isolated measurement of model routing alone)."
        ),
        "baseline": {
            "version": baseline_version,
            "provider": baseline_results[0].get("provider", "mock") if baseline_results else "none",
            "model": baseline_results[0].get("model", "mock-model-stronger") if baseline_results else "none",
            "tool_access": (
                "vector-retrieval (shared ChromaDB corpus + uploaded docs via BoundedExecutor)"
                if is_controlled_only
                else "none (receives user-attached inline file passages identically to adaptive)"
            ),
            "retrieval_access": (
                "ChromaDB + all-MiniLM-L6-v2 persistent store (unified collection query)"
                if is_controlled_only
                else "none (no external ChromaDB corpus retrieval)"
            ),
            "retry_policy": "bounded exponential backoff on retryable HTTP 429/5xx/timeout",
        },
        "adaptive": {
            "policy_version": policy_version,
            "components": ["calculator", "vector-retrieval", "multimodal-processor", "model-tiers", "verifier"],
            "tool_access": "calculator (AST math), vector-retrieval (ChromaDB corpus + uploads), multimodal-processor, verifier",
            "retrieval_access": "ChromaDB + all-MiniLM-L6-v2 persistent store",
            "retry_policy": "per-node retry backoff + bounded recovery/escalation controller",
        },
        "audit_notes": (
            "Strict arithmetic accuracy (arithmetic_strict_accuracy) requires a clean bare numeric output matching expected_val "
            "(rel_tol=1e-9). Semantic arithmetic accuracy (arithmetic_semantic_accuracy) extracts the final stated numerical "
            "value from prose responses (including comma-separated thousands like 1,024). Both are reported side-by-side. "
            "Evidence support credits baseline on user-attached inline files when cited/used, while corpus-only RAG cases "
            "remain unsupported on unassisted baseline due to architectural absence of external retrieval."
        ),
    }

    primary_section = _build_paired_section(
        baseline_results,
        adaptive_results,
        case_comparisons or [],
        left_key="baseline",
        right_key="adaptive",
        comparison_type="controlled_routing" if is_controlled_only else "end_to_end_system",
        comparison_label=(
            "Controlled Routing Comparison (Fixed Stronger Model + Shared Vector Retrieval vs. Adaptive Routing)"
            if is_controlled_only
            else "End-to-End System Comparison (Complete Adaptive System vs. Unassisted Baseline — NOT isolated routing)"
        ),
        is_isolated_routing_measurement=is_controlled_only,
        baseline_version=baseline_version,
        policy_version=policy_version,
        fairness_disclosure=default_primary_fairness,
        expected_case_ids=resolved_expected_ids,
        budget_policy=budget_policy,
    )
    baseline_agg = primary_section["baseline"]
    adaptive_agg = primary_section["adaptive"]
    category_breakdown = primary_section["category_breakdown"]
    worse_cases = primary_section["adaptive_worse_cases"]
    paired_comparison = primary_section["comparison"]

    controlled_section: dict[str, Any] | None = None
    if is_controlled_only:
        controlled_section = dict(primary_section)
    elif comparison_mode == "both" and controlled_results is not None:
        default_ctrl_fairness = controlled_fairness_disclosure or {
            "comparison_scope": "Controlled routing comparison with equalized vector retrieval, ChromaDB corpus, solver prompts, and BoundedExecutor constraints.",
            "baseline": {
                "version": controlled_version,
                "provider": controlled_results[0].get("provider", "mock") if controlled_results else "none",
                "model": controlled_results[0].get("model", "mock-model-stronger") if controlled_results else "none",
                "tool_access": "vector-retrieval (same ChromaDB corpus + uploaded docs, NO dynamic planner, NO model switching)",
                "retrieval_access": "ChromaDB + all-MiniLM-L6-v2 persistent store",
                "retry_policy": "bounded node HTTP/transport retries only; adaptive escalation disabled",
            },
            "adaptive": default_primary_fairness.get("adaptive", {}),
            "unavoidable_differences": [
                "Deterministic AST calculator offloading requires EnhancedAnalyzer/planner; model adapters do not implement multi-turn LLM function-calling tool loops.",
                "Independent verifier node and multi-round recovery/escalation controller belong to the adaptive pipeline and are disabled in the fixed controlled arm.",
                "Adaptive issues parallel logs+docs ChromaDB queries on technical_diagnosis, whereas controlled runs a single unified ChromaDB query per case.",
            ],
            "audit_notes": default_primary_fairness.get("audit_notes", ""),
        }
        controlled_section = _build_paired_section(
            controlled_results,
            adaptive_results,
            case_comparisons or [],
            left_key="controlled_baseline",
            right_key="adaptive",
            comparison_type="controlled_routing",
            comparison_label="Controlled Routing Comparison (Fixed Stronger Model + Shared Vector Retrieval vs. Adaptive Routing)",
            is_isolated_routing_measurement=True,
            baseline_version=controlled_version,
            policy_version=policy_version,
            fairness_disclosure=default_ctrl_fairness,
            expected_case_ids=resolved_expected_ids,
            budget_policy=budget_policy,
        )

    adaptive_live = adaptive_agg.get("live_case_count", 0)
    adaptive_mock = adaptive_agg.get("mock_case_count", 0)
    adaptive_det = adaptive_agg.get("deterministic_case_count", 0)
    baseline_live = baseline_agg.get("live_case_count", 0)
    baseline_mock = baseline_agg.get("mock_case_count", 0)

    arm_recs: dict[str, dict[str, Any]] = {
        "baseline": baseline_agg.get("case_reconciliation") or {},
        "adaptive": adaptive_agg.get("case_reconciliation") or {},
    }
    if controlled_section and comparison_mode == "both":
        arm_recs["controlled_baseline"] = (controlled_section.get("baseline") or {}).get("case_reconciliation") or {}

    all_diagnostics: list[str] = []
    for arm_name, rec in arm_recs.items():
        for msg in rec.get("diagnostics") or []:
            all_diagnostics.append(f"[{arm_name}] {msg}")

    if case_comparisons and resolved_expected_ids is not None:
        comp_ids = [str(r.get("case_id") or "") for r in case_comparisons]
        if len(comp_ids) != len(resolved_expected_ids) or set(comp_ids) != set(resolved_expected_ids):
            all_diagnostics.append(
                f"[case_comparisons] Paired rows ({len(comp_ids)}) do not match expected case IDs ({len(resolved_expected_ids)})."
            )

    all_arms_reconcile = bool(arm_recs) and all(bool(rec.get("reconciles")) for rec in arm_recs.values()) and not all_diagnostics

    total_n = len(resolved_expected_ids) if resolved_expected_ids is not None else max(len(baseline_results), len(adaptive_results))
    small_sample = bool(paired_comparison.get("small_sample", total_n < 10))
    sample_size_warning = (
        f"Small sample size (n={total_n}): insufficient for strong statistical conclusions."
        if small_sample
        else None
    )
    p95_adequate = bool(adaptive_agg.get("p95_sample_adequate")) and bool(
        baseline_agg.get("p95_sample_adequate")
    )

    n_selected = total_n
    n_attempted = attempted_cases if attempted_cases is not None else adaptive_agg.get("attempted_cases", total_n)
    n_completed = completed_cases if completed_cases is not None else adaptive_agg.get("completed_count", total_n)
    any_skipped = (
        baseline_agg.get("skipped_count", 0) > 0
        or adaptive_agg.get("skipped_count", 0) > 0
        or (
            controlled_section is not None
            and (controlled_section.get("baseline") or {}).get("skipped_count", 0) > 0
        )
    )
    is_incomplete_run = (
        stopped_reason != "completed"
        or n_attempted < n_selected
        or any_skipped
        or not all_arms_reconcile
    )
    if benchmark_mode == "live":
        if not all_arms_reconcile:
            live_status = "partial_or_interrupted"
        elif adaptive_live > 0 or baseline_live > 0:
            live_status = "executed" if (stopped_reason == "completed" and not is_incomplete_run) else "partial_or_interrupted"
        else:
            live_status = "failed_provider_unavailable"
    else:
        live_status = "executed" if (adaptive_live > 0 or baseline_live > 0) else "pending_unavailable_credentials"

    warning_parts: list[str] = []
    if stopped_reason != "completed" or n_attempted < n_selected or any_skipped:
        warning_parts.append(
            f"Incomplete benchmark run ({stopped_reason}): only {n_attempted} of {n_selected} selected cases were attempted "
            f"({max(0, n_selected - n_attempted)} skipped). Do not extrapolate metrics to omitted cases."
        )
    if not all_arms_reconcile:
        diag_preview = "; ".join(all_diagnostics[:4]) if all_diagnostics else "arm terminal records failed reconciliation"
        warning_parts.append(f"Case reconciliation failed ({diag_preview}).")
    incomplete_warning = " ".join(warning_parts) if warning_parts else None

    baseline_model_name = baseline_results[0].get("model", "mock-model-stronger") if baseline_results else "none"
    baseline_provider_name = baseline_results[0].get("provider", "mock") if baseline_results else "none"
    cost_calc_method = (
        "Calculated USD estimates = provider-reported tokens (input, cached input, output + reasoning) multiplied by "
        "documented model catalog rates (ai.google.dev) or explicit env overrides (cost_basis='estimated', "
        "actual_billing_verified=False; missing usage or uncataloged models retain cost_usd=None / unavailable). "
        "Mock steps use local tier-rate estimates ($0.0000-$0.0020/call); 0-LLM deterministic calculator steps are $0.0000."
    )
    resolved_fairness = default_primary_fairness

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "benchmark_mode": benchmark_mode,
        "comparison_mode": comparison_mode,
        "comparison_type": primary_type,
        "comparison_label": primary_label,
        "is_isolated_routing_measurement": is_controlled_only,
        "dataset_version": dataset_version,
        "dataset_case_count": n_selected,
        "selected_cases": n_selected,
        "attempted_cases": n_attempted,
        "completed_cases": n_completed,
        "skipped_cases": max(0, n_selected - n_attempted),
        "is_incomplete_run": is_incomplete_run,
        "incomplete_run_warning": incomplete_warning,
        "model_ids": {
            "baseline": _collect_model_ids(baseline_results),
            **(
                {"controlled_baseline": _collect_model_ids(controlled_results)}
                if controlled_results is not None
                else {}
            ),
            "adaptive": _collect_model_ids(adaptive_results),
        },
        "case_reconciliation": {
            "reconciles": all_arms_reconcile,
            "selected_cases": n_selected,
            "diagnostics": all_diagnostics,
            "baseline": arm_recs["baseline"],
            "adaptive": arm_recs["adaptive"],
            **(
                {"controlled_baseline": arm_recs["controlled_baseline"]}
                if "controlled_baseline" in arm_recs
                else {}
            ),
            "cases_vs_component_executions_note": (
                "Case counts partition selected benchmark rows exclusively across mutually exclusive terminal statuses "
                "(completed + timed_out + failed + abstained + skipped == selected_cases). "
                "Component execution counts sum individual node/tool/model attempts (one case may execute multiple components)."
            ),
        },
        "stopped_reason": stopped_reason,
        "dataset_reconciliation": dataset_reconciliation
        or {
            "actual_case_count": len(baseline_results),
            "expected_case_count": len(baseline_results),
            "counts_match": len(baseline_results) == len(adaptive_results),
        },
        "seed": seed,
        "baseline_version": baseline_version,
        "policy_version": policy_version,
        "evaluator_version": EVALUATOR_VERSION,
        "budget_policy": budget_policy or {
            "benchmark_max_cost_usd": None,
            "per_run_default_max_cost_usd": 1.0,
            "per_run_default_max_model_calls": 5,
            "per_case_timeout_s": None,
        },
        "live_comparison_status": live_status,
        "cost_calculation_method": cost_calc_method,
        "fairness_disclosure": resolved_fairness,
        "baseline_config": {
            "version": baseline_version,
            "provider": baseline_provider_name,
            "model": baseline_model_name,
            "tier": "stronger",
            "routing": (
                "fixed_vector_retrieval_then_stronger_model_no_planner"
                if is_controlled_only
                else "fixed_single_model_no_rag_no_verifier"
            ),
        },
        "adaptive_config": {
            "policy_version": policy_version,
            "components": ["calculator", "vector-retrieval", "multimodal-processor", "model-tiers", "verifier"],
            "retrieval_backend": "chromadb_all_minilm_l6_v2",
            "bounded_escalation": True,
        },
        "model_config": {
            "baseline": f"{baseline_version} ({baseline_model_name})",
            "adaptive": "calculator + vector-retrieval + multimodal-processor + active model tiers + verifier",
        },
        "execution_mode_summary": {
            "live_cases": adaptive_live,
            "mock_cases": adaptive_mock,
            "deterministic_cases": adaptive_det,
            "timed_out_cases": adaptive_agg.get("timed_out_case_count", 0),
            "failed_cases": adaptive_agg.get("failed_case_count", 0),
            "skipped_cases": adaptive_agg.get("skipped_case_count", 0),
            "provenance_sum": (
                adaptive_live
                + adaptive_mock
                + adaptive_det
                + adaptive_agg.get("timed_out_case_count", 0)
                + adaptive_agg.get("failed_case_count", 0)
                + adaptive_agg.get("skipped_case_count", 0)
            ),
            "baseline_live_cases": baseline_live,
            "baseline_mock_cases": baseline_mock,
            "baseline_timed_out_cases": baseline_agg.get("timed_out_case_count", 0),
            "baseline_failed_cases": baseline_agg.get("failed_case_count", 0),
            "baseline_skipped_cases": baseline_agg.get("skipped_case_count", 0),
            "live_inference_available": adaptive_live > 0 or baseline_live > 0,
            "small_sample": small_sample,
            "p95_sample_adequate": p95_adequate,
            "sample_size_warning": sample_size_warning,
            "limitation_note": (
                "Live LLM inference ran for live cases (provider-metered only when usage/pricing is known); mock/estimated costs are simulated estimates, not actual provider billing."
                if (adaptive_live > 0 or baseline_live > 0)
                else "Mock/local evaluation only: no live external LLM inference ran, and estimated mock costs do not represent actual provider billing."
            ),
        },
        "evaluation_methodology": (
            "Paired evaluation on identical cases and case IDs with identical permitted attachments and zero ground-truth leakage. "
            "Arithmetic uses exact numeric comparison; open-ended/document answers use disclosed lexical heuristics (normalized substring, "
            "accepted aliases, multi-part required_elements, numeric+unit extraction, and clause-local negation guards) — a deterministic "
            "heuristic, NOT semantic or expert human evaluation. Ungradable cases are excluded from the accuracy denominator and reported separately. "
            "Confidence intervals use paired Student-t / paired bootstrap (95%); accuracy percentages across different dataset versions (e.g., v1.0.0 vs v2.0.0) are not directly comparable without the case migration manifest."
        ),
        "baseline": baseline_agg,
        "adaptive": adaptive_agg,
        "category_breakdown": category_breakdown,
        "comparison_views": primary_section.get("comparison_views") or {},
        "adaptive_worse_cases": worse_cases,
        "comparison": paired_comparison,
        **({"end_to_end_comparison": primary_section} if not is_controlled_only else {}),
        **({"controlled_routing_comparison": controlled_section} if controlled_section is not None else {}),
        "case_comparisons": case_comparisons or [],
        "cases": {
            "baseline": baseline_results,
            **({"controlled_baseline": controlled_results} if (comparison_mode == "both" and controlled_results is not None) else {}),
            "adaptive": adaptive_results,
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if report_prefix:
        prefix = report_prefix
    elif is_controlled_only:
        prefix = "live_controlled_eval" if benchmark_mode == "live" else "controlled_eval"
    else:
        prefix = "live_eval" if benchmark_mode == "live" else "eval"
    report_id = f"{prefix}_{timestamp}"

    report["report_id"] = report_id

    # Write JSON report
    json_path = os.path.join(output_dir, f"{report_id}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write markdown summary
    md_path = os.path.join(output_dir, f"{report_id}.md")
    _write_markdown(report, md_path)

    report["json_path"] = json_path
    report["markdown_path"] = md_path

    return report


def _compute_category_breakdown(
    case_comparisons: list[dict[str, Any]],
    *,
    left_key: str = "baseline",
    right_key: str = "adaptive",
) -> dict[str, Any]:
    """Summarize paired baseline/controlled vs adaptive performance by category."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in case_comparisons:
        cat = str(row.get("category") or "unknown")
        grouped.setdefault(cat, []).append(row)

    breakdown: dict[str, Any] = {}
    for cat, rows in sorted(grouped.items()):
        b_rows = [r[left_key] for r in rows if isinstance(r.get(left_key), dict) and r[left_key].get("status") != "skipped"]
        a_rows = [r[right_key] for r in rows if isinstance(r.get(right_key), dict) and r[right_key].get("status") != "skipped"]
        b_eval = [r for r in b_rows if r.get("correctness") in ("correct", "incorrect")]
        a_eval = [r for r in a_rows if r.get("correctness") in ("correct", "incorrect")]
        b_ev_sup = [r for r in b_rows if r.get("evidence_support") is not None]
        a_ev_sup = [r for r in a_rows if r.get("evidence_support") is not None]
        b_costs = [float(r["cost_usd"]) for r in b_rows if r.get("cost_usd") is not None]
        a_costs = [float(r["cost_usd"]) for r in a_rows if r.get("cost_usd") is not None]
        b_all_cost = len(b_costs) == len(b_rows) and len(b_costs) > 0
        a_all_cost = len(a_costs) == len(a_rows) and len(a_costs) > 0
        b_sup_n = sum(1 for r in b_ev_sup if r.get("evidence_support") == "supported")
        a_sup_n = sum(1 for r in a_ev_sup if r.get("evidence_support") == "supported")
        breakdown[cat] = {
            "count": len(rows),
            "attempted_count": len(a_rows),
            "baseline_correct": sum(1 for r in b_eval if r.get("correctness") == "correct"),
            "baseline_eval_count": len(b_eval),
            "adaptive_correct": sum(1 for r in a_eval if r.get("correctness") == "correct"),
            "adaptive_eval_count": len(a_eval),
            "baseline_accuracy": (sum(1 for r in b_eval if r.get("correctness") == "correct") / len(b_eval)) if b_eval else None,
            "adaptive_accuracy": (sum(1 for r in a_eval if r.get("correctness") == "correct") / len(a_eval)) if a_eval else None,
            "baseline_mean_cost_usd": round(sum(b_costs) / len(b_costs), 6) if b_all_cost else None,
            "adaptive_mean_cost_usd": round(sum(a_costs) / len(a_costs), 6) if a_all_cost else None,
            "baseline_evidence_supported_count": b_sup_n,
            "baseline_evidence_total_count": len(b_ev_sup),
            "adaptive_evidence_supported_count": a_sup_n,
            "adaptive_evidence_total_count": len(a_ev_sup),
            "baseline_evidence_support_rate": (b_sup_n / len(b_ev_sup)) if b_ev_sup else None,
            "adaptive_evidence_support_rate": (a_sup_n / len(a_ev_sup)) if a_ev_sup else None,
            "adaptive_abstention_count": sum(1 for r in a_rows if r.get("abstained")),
            "adaptive_escalation_count": sum(1 for r in a_rows if r.get("escalated")),
        }
    return breakdown


def _fmt_rate_ratio(rate: float | None, num: Any, den: Any) -> str:
    if rate is None or not den:
        return "N/A"
    return f"{rate:.1%} ({int(num or 0)}/{int(den)})"


def _fmt_cost_with_provenance(agg: dict[str, Any], *, is_total: bool = False) -> str:
    val = agg.get("total_cost_usd") if is_total else agg.get("mean_cost_usd")
    if val is not None:
        return f"${float(val):.4f}"
    known_val = agg.get("known_cost_total_usd") if is_total else agg.get("known_cost_mean_usd")
    known_n = int(agg.get("known_cost_case_count") or 0)
    attempted_n = int(agg.get("attempted_cases") or agg.get("total_cases") or 0)
    if known_val is not None and known_n > 0:
        return f"N/A ({known_n}/{attempted_n} priced: ${float(known_val):.4f})"
    return "N/A"


def _render_paired_stats_lines(c: dict[str, Any], heading: str) -> list[str]:
    boot_ci = c.get("accuracy_delta_bootstrap_ci95")
    t_ci = c.get("accuracy_delta_ci95")
    boot_str = f"[{boot_ci[0]:+.1%}, {boot_ci[1]:+.1%}]" if isinstance(boot_ci, list) and len(boot_ci) == 2 else "N/A (n<10)"
    t_str = f"[{t_ci[0]:+.1%}, {t_ci[1]:+.1%}]" if isinstance(t_ci, list) and len(t_ci) == 2 else "N/A"
    p_val = c.get("mcnemar_p_value")
    p_str = f"{float(p_val):.4g}" if p_val is not None else "N/A"
    sig = bool(c.get("statistically_significant"))
    return [
        f"### {heading}",
        "",
        f"- **Evaluated Pairs / Missing or Unpaired:** {c.get('evaluated_pairs', 0)} / {c.get('missing_or_failed_pairs', 0)}",
        f"- **Wins / Losses / Ties (Disagreements):** wins={c.get('adaptive_wins', 0)}, losses={c.get('losses', 0)}, ties={c.get('ties', 0)} (disagreements={c.get('disagreements', 0)}, both_correct={c.get('both_correct', 0)}, both_incorrect={c.get('both_incorrect', 0)})",
        f"- **Paired Accuracy Bootstrap 95% CI:** {boot_str} (`{c.get('bootstrap_ci_method', 'N/A')}`, resamples={c.get('bootstrap_resamples', 0)})",
        f"- **Paired Student-t 95% CI:** {t_str} (`{c.get('ci_method', 'paired_student_t_95')}`)",
        f"- **McNemar Exact Two-Sided p-value:** {p_str}",
        f"- **Statistically Significant (n>=10, McNemar p<0.05, Bootstrap CI excludes 0):** {sig}",
        f"- **Note:** {c.get('sample_size_note', '')}",
    ]


def _render_summary_table_lines(
    b: dict[str, Any],
    a: dict[str, Any],
    c: dict[str, Any],
    *,
    heading: str,
    left_label: str = "Baseline",
) -> list[str]:
    p95_b = _fmt_ms(b.get("p95_latency_ms")) if b.get("p95_sample_adequate") else "N/A (n<20)"
    p95_a = _fmt_ms(a.get("p95_latency_ms")) if a.get("p95_sample_adequate") else "N/A (n<20)"
    b_ev = _fmt_rate_ratio(b.get("evidence_support_rate"), b.get("evidence_support_supported_count"), b.get("evidence_support_total_count"))
    a_ev = _fmt_rate_ratio(a.get("evidence_support_rate"), a.get("evidence_support_supported_count"), a.get("evidence_support_total_count"))
    b_hit = _fmt_rate_ratio(b.get("relevant_source_hit_rate"), b.get("relevant_source_hit_count"), b.get("relevant_source_hit_total_count"))
    a_hit = _fmt_rate_ratio(a.get("relevant_source_hit_rate"), a.get("relevant_source_hit_count"), a.get("relevant_source_hit_total_count"))
    return [
        f"## {heading}",
        "",
        f"| Metric | {left_label} | Adaptive | Delta |",
        "|--------|----------|----------|-------|",
        f"| Attempted / Completed / Skipped / Ungradable Cases | {b.get('attempted_cases', b.get('total_cases', 0))} / {b.get('completed_count', 0)} / {b.get('skipped_count', 0)} / {b.get('ungradable_count', 0)} | {a.get('attempted_cases', a.get('total_cases', 0))} / {a.get('completed_count', 0)} / {a.get('skipped_count', 0)} / {a.get('ungradable_count', 0)} | — |",
        f"| Accuracy | {_fmt_pct(b.get('accuracy'))} ({b.get('accuracy_correct_count', 0)}/{b.get('accuracy_eval_count', 0)}) | {_fmt_pct(a.get('accuracy'))} ({a.get('accuracy_correct_count', 0)}/{a.get('accuracy_eval_count', 0)}) | {_fmt_delta(c.get('accuracy_delta'))} |",
        f"| Non-Simulated Accuracy | {_fmt_pct(b.get('non_simulated_accuracy'))} | {_fmt_pct(a.get('non_simulated_accuracy'))} | — |",
        f"| Arithmetic Strict / Prose Equiv | {_fmt_pct(b.get('arithmetic_strict_accuracy'))} / {_fmt_pct(b.get('arithmetic_semantic_accuracy'))} | {_fmt_pct(a.get('arithmetic_strict_accuracy'))} / {_fmt_pct(a.get('arithmetic_semantic_accuracy'))} | — |",
        f"| Simulated Plumbing Cases | {b.get('simulated_plumbing_count', 0)} | {a.get('simulated_plumbing_count', 0)} | — |",
        f"| Evidence Support Rate | {b_ev} | {a_ev} | — |",
        f"| Relevant Source Hit Rate | {b_hit} | {a_hit} | — |",
        f"| Mean Latency (ms) | {_fmt_ms(b.get('mean_latency_ms'))} | {_fmt_ms(a.get('mean_latency_ms'))} | {_fmt_delta_ms(c.get('latency_delta_ms'))} |",
        f"| p50 Latency (ms) | {_fmt_ms(b.get('p50_latency_ms'))} | {_fmt_ms(a.get('p50_latency_ms'))} | {_fmt_delta_ms(c.get('p50_latency_delta_ms'))} |",
        f"| p95 Latency (ms) | {p95_b} | {p95_a} | {_fmt_delta_ms(c.get('p95_latency_delta_ms'))} |",
        f"| Mean Cost (USD) | {_fmt_cost_with_provenance(b, is_total=False)} | {_fmt_cost_with_provenance(a, is_total=False)} | {_fmt_delta_usd(c.get('cost_delta_usd'))} |",
        f"| Total Cost (USD) | {_fmt_cost_with_provenance(b, is_total=True)} | {_fmt_cost_with_provenance(a, is_total=True)} | {_fmt_delta_usd(c.get('total_cost_delta_usd'))} |",
        f"| Cost Provenance / Actual Billing Verified | {b.get('cost_basis_distribution', {})} (billed={b.get('actual_billing_verified', False)}) | {a.get('cost_basis_distribution', {})} (billed={a.get('actual_billing_verified', False)}) | — |",
        f"| Tokens (Total / Reported / Cached / Reasoning) | {b.get('total_tokens', 0)} / {b.get('provider_reported_tokens', 0)} / {b.get('total_cached_tokens', 0)} / {b.get('total_reasoning_tokens', 0)} | {a.get('total_tokens', 0)} / {a.get('provider_reported_tokens', 0)} / {a.get('total_cached_tokens', 0)} / {a.get('total_reasoning_tokens', 0)} | — |",
        f"| Token Usage Provenance | {b.get('token_usage_basis_distribution', {})} | {a.get('token_usage_basis_distribution', {})} | — |",
        f"| Model Calls (Mean / Completed / Attempts) | {_fmt_float(b.get('mean_model_calls'), 2)} ({b.get('total_model_calls', 0)}/{b.get('total_model_attempts', 0)}) | {_fmt_float(a.get('mean_model_calls'), 2)} ({a.get('total_model_calls', 0)}/{a.get('total_model_attempts', 0)}) | {_fmt_float_delta(c.get('model_calls_delta'), 2)} |",
        f"| Component Executions / Tools / Retries | {b.get('total_component_executions', 0)} / {b.get('total_tool_executions', 0)} / {b.get('total_retries', 0)} | {a.get('total_component_executions', 0)} / {a.get('total_tool_executions', 0)} / {a.get('total_retries', 0)} | — |",
        f"| Escalation Rate | {_fmt_pct(b.get('escalation_rate'))} | {_fmt_pct(a.get('escalation_rate'))} | {_fmt_delta(c.get('escalation_rate_delta'))} |",
        f"| Abstention Rate | {_fmt_pct(b.get('abstention_rate'))} | {_fmt_pct(a.get('abstention_rate'))} | {_fmt_delta(c.get('abstention_rate_delta'))} |",
        f"| Timeout / Failure Counts | {b.get('timed_out_count', 0)} ({_fmt_pct(b.get('timeout_rate'))}) / {b.get('failure_count', 0)} ({_fmt_pct(b.get('failure_rate'))}) | {a.get('timed_out_count', 0)} ({_fmt_pct(a.get('timeout_rate'))}) / {a.get('failure_count', 0)} ({_fmt_pct(a.get('failure_rate'))}) | — |",
        f"| Budget Violations | {b.get('budget_violation_count', 0)} | {a.get('budget_violation_count', 0)} | — |",
    ]


def _render_category_lines(
    cat_breakdown: dict[str, Any],
    *,
    heading: str,
    left_label: str = "Baseline",
) -> list[str]:
    if not cat_breakdown:
        return []
    out = [
        "",
        f"## {heading}",
        "",
        f"| Category | n | {left_label} Acc | Adaptive Acc | {left_label} Mean Cost | Adaptive Mean Cost |",
        "|----------|---|--------------|--------------|--------------------|--------------------|",
    ]
    for cat, stats in cat_breakdown.items():
        out.append(
            f"| {cat} | {stats['count']} | {_fmt_pct(stats.get('baseline_accuracy'))} | "
            f"{_fmt_pct(stats.get('adaptive_accuracy'))} | {_fmt_usd(stats.get('baseline_mean_cost_usd'))} | "
            f"{_fmt_usd(stats.get('adaptive_mean_cost_usd'))} |"
        )
    return out


def _render_comparison_views_lines(
    views: dict[str, Any],
    *,
    heading: str = "Comparison Views (Operational vs. Completed vs. Domain Split)",
    left_label: str = "Baseline",
) -> list[str]:
    if not views:
        return []
    ordered_keys = [
        ("all_attempted", "All Attempted (Operational)"),
        ("both_completed", "Both Completed"),
        ("paired_valid_gradeable", "Paired Valid & Gradeable"),
        ("non_arithmetic", "Non-Arithmetic (All Attempted)"),
        ("non_arithmetic_valid_gradeable", "Non-Arithmetic (Valid & Gradeable)"),
        ("arithmetic", "Arithmetic"),
    ]
    out = [
        "",
        f"## {heading}",
        "",
        f"| View | Pairs (n) | {left_label} Acc | Adaptive Acc | Delta | Wins/Losses/Ties | McNemar p | HTTP 429 ({left_label}/Adaptive) |",
        "|------|-----------|--------------|--------------|-------|------------------|-----------|-----------------------------------|",
    ]
    for key, label in ordered_keys:
        s = views.get(key)
        if not isinstance(s, dict):
            continue
        p_val = s.get("mcnemar_p_value")
        p_str = f"{float(p_val):.4g}" if p_val is not None else "N/A"
        wlt = f"{s.get('adaptive_wins', 0)}/{s.get('losses', 0)}/{s.get('ties', 0)}"
        h429 = f"{s.get('baseline_http_429_count', 0)}/{s.get('adaptive_http_429_count', 0)}"
        out.append(
            f"| {label} | {s.get('pair_count', 0)} | {_fmt_pct(s.get('baseline_accuracy'))} | "
            f"{_fmt_pct(s.get('adaptive_accuracy'))} | {_fmt_delta(s.get('accuracy_delta'))} | "
            f"{wlt} | {p_str} | {h429} |"
        )
    out.append("")
    for key, label in ordered_keys:
        s = views.get(key)
        if isinstance(s, dict) and s.get("denominator_rationale"):
            out.append(f"- **{label}:** {s['denominator_rationale']}")
    return out


def _write_markdown(report: dict[str, Any], path: str) -> None:
    """Write a human-readable markdown summary of the report."""
    b = report["baseline"]
    a = report["adaptive"]
    c = report["comparison"]

    exec_summary = report.get("execution_mode_summary", {})
    is_ctrl_only = report.get("comparison_mode") == "controlled"
    left_label = "Controlled Baseline" if is_ctrl_only else "Baseline"
    summary_heading = (
        "Summary — Controlled Routing Comparison"
        if is_ctrl_only
        else "Summary — End-to-End System Comparison"
    )
    a_rec = a.get("case_reconciliation") or {}
    b_rec = b.get("case_reconciliation") or {}
    top_rec = report.get("case_reconciliation") or {}
    ctrl_rec = top_rec.get("controlled_baseline") or {}
    ctrl_arm_line = (
        [
            f"**Status Reconciliation (Controlled Baseline n={ctrl_rec.get('selected_cases', 0)}):** "
            f"completed={ctrl_rec.get('completed_cases', 0)}, timed_out={ctrl_rec.get('timed_out_cases', 0)}, "
            f"failed={ctrl_rec.get('failed_cases', 0)}, abstained={ctrl_rec.get('abstained_cases', 0)}, "
            f"skipped={ctrl_rec.get('skipped_cases', 0)} (reconciles={bool(ctrl_rec.get('reconciles', False))})"
        ]
        if ctrl_rec
        else []
    )
    rec_diagnostics = top_rec.get("diagnostics") or []
    lines = [
        "# NeuroRoute Benchmark Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Benchmark Mode:** {report.get('benchmark_mode', 'auto')}",
        f"**Comparison Type:** {report.get('comparison_label', report.get('comparison_type', 'end_to_end_system'))}",
        f"**Isolated Routing Measurement:** {bool(report.get('is_isolated_routing_measurement', False))}",
        f"**Model IDs:** baseline=`{(report.get('model_ids') or {}).get('baseline', [])}`, adaptive=`{(report.get('model_ids') or {}).get('adaptive', [])}`"
        + (f", controlled=`{(report.get('model_ids') or {}).get('controlled_baseline', [])}`" if (report.get("model_ids") or {}).get("controlled_baseline") else ""),
        f"**Dataset:** {report['dataset_version']} (selected={report.get('selected_cases', b.get('total_cases', 0))}, attempted={report.get('attempted_cases', b.get('attempted_cases', 0))}, adaptive_completed={report.get('completed_cases', a.get('completed_count', 0))}, skipped={report.get('skipped_cases', 0)}, seed={report.get('seed', 42)})",
        f"**Report ID:** {report['report_id']}",
        f"**Evaluator Version:** {report.get('evaluator_version', EVALUATOR_VERSION)}",
        f"**Budget Policy (Benchmark vs. Per-Run):** benchmark_max_cost_usd={((report.get('budget_policy') or {}).get('benchmark_max_cost_usd'))}, per_run_default_max_cost_usd={((report.get('budget_policy') or {}).get('per_run_default_max_cost_usd', 1.0))}, per_run_default_max_model_calls={((report.get('budget_policy') or {}).get('per_run_default_max_model_calls', 5))}, per_case_timeout_s={((report.get('budget_policy') or {}).get('per_case_timeout_s'))}",
        f"**Latency Population:** {a.get('latency_population', 'all_attempted_with_elapsed_ms')} (adaptive completed-only p50={_fmt_ms(a.get('completed_only_p50_latency_ms'))}ms over n={a.get('completed_latency_sample_count', 0)})",
        f"**Stopped Reason:** {report.get('stopped_reason', 'completed')}",
        f"**Live Comparison Status:** {report.get('live_comparison_status', 'unknown')}",
        f"**Status Reconciliation (Adaptive n={a_rec.get('selected_cases', a.get('total_cases', 0))}):** completed={a_rec.get('completed_cases', a.get('completed_count', 0))}, timed_out={a_rec.get('timed_out_cases', a.get('timed_out_count', 0))}, failed={a_rec.get('failed_cases', a.get('failure_count', 0))}, abstained={a_rec.get('abstained_cases', a.get('abstained_count', 0))}, skipped={a_rec.get('skipped_cases', a.get('skipped_count', 0))} (reconciles={bool(a_rec.get('reconciles', False))})",
        f"**Status Reconciliation ({left_label} n={b_rec.get('selected_cases', b.get('total_cases', 0))}):** completed={b_rec.get('completed_cases', b.get('completed_count', 0))}, timed_out={b_rec.get('timed_out_cases', b.get('timed_out_count', 0))}, failed={b_rec.get('failed_cases', b.get('failure_count', 0))}, abstained={b_rec.get('abstained_cases', b.get('abstained_count', 0))}, skipped={b_rec.get('skipped_cases', b.get('skipped_count', 0))} (reconciles={bool(b_rec.get('reconciles', False))})",
        *ctrl_arm_line,
        f"**Execution Provenance (Adaptive sum={exec_summary.get('provenance_sum', 0)}/{a_rec.get('selected_cases', a.get('total_cases', 0))}):** live={exec_summary.get('live_cases', 0)}, deterministic={exec_summary.get('deterministic_cases', 0)}, mock={exec_summary.get('mock_cases', 0)}, timed_out={exec_summary.get('timed_out_cases', 0)}, failed={exec_summary.get('failed_cases', 0)}, skipped={exec_summary.get('skipped_cases', 0)}",
        f"**Component Executions vs. Cases:** {left_label}={b.get('total_component_executions', 0)} component executions ({b.get('total_model_calls', 0)} completed model calls / {b.get('total_model_attempts', 0)} attempts), Adaptive={a.get('total_component_executions', 0)} component executions ({a.get('total_model_calls', 0)} completed model calls / {a.get('total_model_attempts', 0)} attempts, {a.get('total_tool_executions', 0)} tools)",
        f"**Cost Calculation Method:** {report.get('cost_calculation_method', 'N/A')}",
        *(
            ["", f"> **RECONCILIATION ERROR:** {'; '.join(str(x) for x in rec_diagnostics)}"]
            if rec_diagnostics
            else []
        ),
        *(
            ["", f"> **INCOMPLETE RUN NOTICE:** {report['incomplete_run_warning']}"]
            if report.get("is_incomplete_run") and report.get("incomplete_run_warning")
            else []
        ),
        "",
        *_render_summary_table_lines(b, a, c, heading=summary_heading, left_label=left_label),
        "",
        *_render_paired_stats_lines(c, heading="Paired Outcomes & Statistical Significance"),
        *_render_comparison_views_lines(report.get("comparison_views") or {}, left_label=left_label),
    ]

    cat_breakdown = report.get("category_breakdown") or {}
    lines.extend(_render_category_lines(cat_breakdown, heading="Category Breakdown", left_label=left_label))

    if report.get("comparison_mode") == "both" and isinstance(report.get("controlled_routing_comparison"), dict):
        ctrl = report["controlled_routing_comparison"]
        cb = ctrl.get("baseline") or {}
        ca = ctrl.get("adaptive") or {}
        cc = ctrl.get("comparison") or {}
        lines.extend([
            "",
            *_render_summary_table_lines(
                cb,
                ca,
                cc,
                heading="Controlled Routing Comparison (Comparison B: Fixed Stronger + Vector Retrieval vs. Adaptive)",
                left_label="Controlled Baseline",
            ),
            "",
            *_render_paired_stats_lines(cc, heading="Controlled Routing Paired Outcomes & Statistical Significance"),
            *_render_category_lines(
                ctrl.get("category_breakdown") or {},
                heading="Controlled Routing Category Breakdown",
                left_label="Controlled Baseline",
            ),
        ])
        ctrl_fairness = ctrl.get("fairness_disclosure") or {}
        unavoidable = ctrl_fairness.get("unavoidable_differences") or []
        if unavoidable:
            lines.extend(["", "### Controlled Comparison Unavoidable Architectural Differences", ""])
            for diff_note in unavoidable:
                lines.append(f"- {diff_note}")

    worse = report.get("adaptive_worse_cases") or []
    lines.extend([
        "",
        "## Cases Where Adaptive Was Worse",
        "",
    ])
    if worse:
        lines.append("| Case ID | Category | Reason | Baseline | Adaptive |")
        lines.append("|---------|----------|--------|----------|----------|")
        for w in worse[:20]:
            lines.append(
                f"| {w.get('case_id')} | {w.get('category')} | {w.get('reason')} | "
                f"{w.get('baseline_correctness')} ({_fmt_ms(w.get('baseline_ms'))}ms) | "
                f"{w.get('adaptive_correctness')} ({_fmt_ms(w.get('adaptive_ms'))}ms) |"
            )
    else:
        lines.append("0 paired accuracy or efficiency regressions observed in this run.")

    fairness = report.get("fairness_disclosure") or {}
    if fairness:
        fb = fairness.get("baseline") or {}
        fa = fairness.get("adaptive") or {}
        lines.extend([
            "",
            "## Fairness & Methodology Disclosure",
            "",
            f"- **Scope:** {fairness.get('comparison_scope', report.get('comparison_label', ''))}",
            f"- **Baseline:** model=`{fb.get('model')}`, provider=`{fb.get('provider')}`, tools=`{fb.get('tool_access')}`, retrieval=`{fb.get('retrieval_access')}`, retries=`{fb.get('retry_policy')}`",
            f"- **Adaptive:** policy=`{fa.get('policy_version')}`, components=`{fa.get('components')}`, retrieval=`{fa.get('retrieval_access')}`, retries=`{fa.get('retry_policy')}`",
        ])
        cap_diffs = fairness.get("capability_differences")
        if isinstance(cap_diffs, dict) and cap_diffs:
            lines.append("- **Capability Differences (End-to-End System Comparison):**")
            for dim_k, dim_v in cap_diffs.items():
                lines.append(f"  - `{dim_k}`: {dim_v}")
        unav = fairness.get("unavoidable_differences")
        if isinstance(unav, list) and unav:
            lines.append("- **Unavoidable Differences:**")
            for u_note in unav:
                lines.append(f"  - {u_note}")
        lines.append(f"- **Evaluator Audit Note:** {fairness.get('audit_notes', '')}")

    lines.extend([
        "",
        "## Notes",
        "",
        "- Fixed seed controls local evaluation ordering/sampling only; external LLM outputs remain non-deterministic.",
        f"- {exec_summary.get('limitation_note', 'No live billing claimed for mock runs.')}",
        *(
            [f"- **Sample size notice:** {exec_summary['sample_size_warning']}"]
            if exec_summary.get("sample_size_warning")
            else []
        ),
        "- Baseline = fixed pipeline (stronger model only, no routing/adaptation)",
        "- Adaptive = NeuroRoute dynamic routing with verification and bounded execution",
        "- Automated correctness uses exact numeric/unit checks for quantitative answers and disclosed lexical heuristics (substring/alias/required-element overlap with negation guards) for text — NOT expert/semantic grading; see `correctness_method` per case and do not compare raw accuracy across different dataset versions without consulting the migration manifest.",
        "- Estimated mock costs never represent actual provider billing; unavailable values are shown as N/A",
        "",
    ])

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v:.1%}"


def _fmt_delta(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.1%}"


def _fmt_ms(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v:.1f}"


def _fmt_delta_ms(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.1f}"


def _fmt_float(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{digits}f}"


def _fmt_float_delta(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}"


def _fmt_usd(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"${v:.4f}"


def _fmt_delta_usd(v: float | None) -> str:
    if v is None:
        return "—"
    return f"${v:+.4f}"

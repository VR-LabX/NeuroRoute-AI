"""Benchmark report generation for NeuroRoute.

Generates a comparison report between fixed baseline and adaptive pipeline
results, saved as JSON and markdown.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from .metrics import aggregate, compute_paired_comparison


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
) -> dict[str, Any]:
    """Generate a comparison report between baseline and adaptive results."""
    baseline_agg = aggregate(baseline_results)
    adaptive_agg = aggregate(adaptive_results)
    paired = compute_paired_comparison(baseline_results, adaptive_results)

    adaptive_live = adaptive_agg.get("live_case_count", 0)
    adaptive_mock = adaptive_agg.get("mock_case_count", 0)
    adaptive_det = adaptive_agg.get("deterministic_case_count", 0)
    baseline_live = baseline_agg.get("live_case_count", 0)
    baseline_mock = baseline_agg.get("mock_case_count", 0)

    def _delta(a_val: Any, b_val: Any) -> float | None:
        if a_val is None or b_val is None:
            return None
        return float(a_val) - float(b_val)

    total_n = max(len(baseline_results), len(adaptive_results))
    small_sample = bool(paired.get("small_sample", total_n < 10))
    sample_size_warning = (
        f"Small sample size (n={total_n}): insufficient for strong statistical conclusions."
        if small_sample
        else None
    )

    p50_delta = _delta(adaptive_agg.get("p50_latency_ms"), baseline_agg.get("p50_latency_ms"))
    p95_adequate = bool(adaptive_agg.get("p95_sample_adequate")) and bool(
        baseline_agg.get("p95_sample_adequate")
    )
    p95_delta = (
        _delta(adaptive_agg.get("p95_latency_ms"), baseline_agg.get("p95_latency_ms"))
        if p95_adequate
        else None
    )

    category_breakdown = _compute_category_breakdown(case_comparisons or [])
    cat_by_case_id = {
        str(c.get("case_id")): str(c.get("category"))
        for c in (case_comparisons or [])
        if c.get("case_id")
    }
    worse_cases: list[dict[str, Any]] = []
    for item in paired.get("adaptive_accuracy_regressions") or []:
        cid = str(item.get("case_id") or "")
        worse_cases.append({**item, "category": cat_by_case_id.get(cid, "unknown")})
    # Also surface any efficiency regressions (cases where correctness tied/improved? Only where tied & strictly slower/pricier)
    if case_comparisons:
        for row in case_comparisons:
            b_side = row.get("baseline") or {}
            a_side = row.get("adaptive") or {}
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

    n_attempted = attempted_cases if attempted_cases is not None else total_n
    n_completed = completed_cases if completed_cases is not None else total_n
    if benchmark_mode == "live":
        if adaptive_live > 0 or baseline_live > 0:
            live_status = "executed" if stopped_reason == "completed" else "partial_or_interrupted"
        else:
            live_status = "failed_provider_unavailable"
    else:
        live_status = "executed" if (adaptive_live > 0 or baseline_live > 0) else "pending_unavailable_credentials"

    baseline_model_name = baseline_results[0].get("model", "mock-model-stronger") if baseline_results else "none"
    baseline_provider_name = baseline_results[0].get("provider", "mock") if baseline_results else "none"
    cost_calc_method = (
        "Live provider-reported token usage multiplied by configured per-model pricing when metered "
        "(missing pricing leaves cost_usd=None / unavailable); "
        "local tier-rate estimates for mock steps ($0.0000-$0.0020/call); $0.0000 for 0-LLM deterministic calculator steps."
    )
    resolved_fairness = fairness_disclosure or {
        "baseline": {
            "version": baseline_version,
            "provider": baseline_provider_name,
            "model": baseline_model_name,
            "tool_access": "none (receives user-attached inline file passages identically to adaptive)",
            "retrieval_access": "none (no external ChromaDB corpus retrieval)",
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
            "Arithmetic strict accuracy enforces single numeric token output (0-LLM calculator matches exact float; "
            "live LLM prose math is reported separately under arithmetic_semantic_accuracy). "
            "Evidence support credits baseline on user-attached inline files when cited/used, while corpus-only RAG cases "
            "remain unsupported on baseline due to architectural absence of external retrieval."
        ),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "benchmark_mode": benchmark_mode,
        "dataset_version": dataset_version,
        "dataset_case_count": len(baseline_results),
        "attempted_cases": n_attempted,
        "completed_cases": n_completed,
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
        "live_comparison_status": live_status,
        "cost_calculation_method": cost_calc_method,
        "fairness_disclosure": resolved_fairness,
        "baseline_config": {
            "version": baseline_version,
            "provider": baseline_provider_name,
            "model": baseline_model_name,
            "tier": "stronger",
            "routing": "fixed_single_model_no_rag_no_verifier",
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
            "baseline_live_cases": baseline_live,
            "baseline_mock_cases": baseline_mock,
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
            "Arithmetic uses exact numeric comparison; open-ended/document answers use normalized substring/token-overlap checks "
            "with negation-conflict guards (a heuristic substitute for human/LLM grading, whose limitations are preserved in the report). "
            "Confidence intervals use paired Student-t (95%); live metered, estimated mock, and deterministic 0-LLM executions are separated."
        ),
        "baseline": baseline_agg,
        "adaptive": adaptive_agg,
        "category_breakdown": category_breakdown,
        "adaptive_worse_cases": worse_cases,
        "comparison": {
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
        },
        "case_comparisons": case_comparisons or [],
        "cases": {
            "baseline": baseline_results,
            "adaptive": adaptive_results,
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = report_prefix or ("live_eval" if benchmark_mode == "live" else "eval")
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


def _compute_category_breakdown(case_comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize baseline vs adaptive performance by benchmark category."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in case_comparisons:
        cat = str(row.get("category") or "unknown")
        grouped.setdefault(cat, []).append(row)

    breakdown: dict[str, Any] = {}
    for cat, rows in sorted(grouped.items()):
        b_rows = [r["baseline"] for r in rows if isinstance(r.get("baseline"), dict)]
        a_rows = [r["adaptive"] for r in rows if isinstance(r.get("adaptive"), dict)]
        b_eval = [r for r in b_rows if r.get("correctness") in ("correct", "incorrect")]
        a_eval = [r for r in a_rows if r.get("correctness") in ("correct", "incorrect")]
        b_ev_sup = [r for r in b_rows if r.get("evidence_support") is not None]
        a_ev_sup = [r for r in a_rows if r.get("evidence_support") is not None]
        b_costs = [float(r["cost_usd"]) for r in b_rows if r.get("cost_usd") is not None]
        a_costs = [float(r["cost_usd"]) for r in a_rows if r.get("cost_usd") is not None]
        b_all_cost = len(b_costs) == len(b_rows) and len(b_costs) > 0
        a_all_cost = len(a_costs) == len(a_rows) and len(a_costs) > 0
        breakdown[cat] = {
            "count": len(rows),
            "baseline_correct": sum(1 for r in b_eval if r.get("correctness") == "correct"),
            "adaptive_correct": sum(1 for r in a_eval if r.get("correctness") == "correct"),
            "baseline_accuracy": (sum(1 for r in b_eval if r.get("correctness") == "correct") / len(b_eval)) if b_eval else None,
            "adaptive_accuracy": (sum(1 for r in a_eval if r.get("correctness") == "correct") / len(a_eval)) if a_eval else None,
            "baseline_mean_cost_usd": round(sum(b_costs) / len(b_costs), 6) if b_all_cost else None,
            "adaptive_mean_cost_usd": round(sum(a_costs) / len(a_costs), 6) if a_all_cost else None,
            "baseline_evidence_support_rate": (sum(1 for r in b_ev_sup if r.get("evidence_support") == "supported") / len(b_ev_sup)) if b_ev_sup else None,
            "adaptive_evidence_support_rate": (sum(1 for r in a_ev_sup if r.get("evidence_support") == "supported") / len(a_ev_sup)) if a_ev_sup else None,
            "adaptive_abstention_count": sum(1 for r in a_rows if r.get("abstained")),
            "adaptive_escalation_count": sum(1 for r in a_rows if r.get("escalated")),
        }
    return breakdown


def _write_markdown(report: dict[str, Any], path: str) -> None:
    """Write a human-readable markdown summary of the report."""
    b = report["baseline"]
    a = report["adaptive"]
    c = report["comparison"]

    exec_summary = report.get("execution_mode_summary", {})
    p95_b = _fmt_ms(b.get("p95_latency_ms")) if b.get("p95_sample_adequate") else "N/A (n<20)"
    p95_a = _fmt_ms(a.get("p95_latency_ms")) if a.get("p95_sample_adequate") else "N/A (n<20)"
    lines = [
        "# NeuroRoute Benchmark Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Benchmark Mode:** {report.get('benchmark_mode', 'auto')}",
        f"**Dataset:** {report['dataset_version']} (attempted={report.get('attempted_cases', b.get('total_cases', 0))}, completed={report.get('completed_cases', b.get('total_cases', 0))}, seed={report.get('seed', 42)})",
        f"**Report ID:** {report['report_id']}",
        f"**Stopped Reason:** {report.get('stopped_reason', 'completed')}",
        f"**Live Comparison Status:** {report.get('live_comparison_status', 'unknown')}",
        f"**Execution Provenance:** live={exec_summary.get('live_cases', 0)}, deterministic={exec_summary.get('deterministic_cases', 0)}, mock={exec_summary.get('mock_cases', 0)}",
        f"**Cost Calculation Method:** {report.get('cost_calculation_method', 'N/A')}",
        "",
        "## Summary",
        "",
        "| Metric | Baseline | Adaptive | Delta |",
        "|--------|----------|----------|-------|",
        f"| Accuracy | {_fmt_pct(b.get('accuracy'))} | {_fmt_pct(a.get('accuracy'))} | {_fmt_delta(c.get('accuracy_delta'))} |",
        f"| Non-Simulated Accuracy | {_fmt_pct(b.get('non_simulated_accuracy'))} | {_fmt_pct(a.get('non_simulated_accuracy'))} | — |",
        f"| Arithmetic Strict / Prose Equiv | {_fmt_pct(b.get('arithmetic_strict_accuracy'))} / {_fmt_pct(b.get('arithmetic_semantic_accuracy'))} | {_fmt_pct(a.get('arithmetic_strict_accuracy'))} / {_fmt_pct(a.get('arithmetic_semantic_accuracy'))} | — |",
        f"| Simulated Plumbing Cases | {b.get('simulated_plumbing_count', 0)} | {a.get('simulated_plumbing_count', 0)} | — |",
        f"| Evidence Support Rate | {_fmt_pct(b.get('evidence_support_rate'))} | {_fmt_pct(a.get('evidence_support_rate'))} | — |",
        f"| Mean Latency (ms) | {_fmt_ms(b.get('mean_latency_ms'))} | {_fmt_ms(a.get('mean_latency_ms'))} | {_fmt_delta_ms(c.get('latency_delta_ms'))} |",
        f"| p50 Latency (ms) | {_fmt_ms(b.get('p50_latency_ms'))} | {_fmt_ms(a.get('p50_latency_ms'))} | {_fmt_delta_ms(c.get('p50_latency_delta_ms'))} |",
        f"| p95 Latency (ms) | {p95_b} | {p95_a} | {_fmt_delta_ms(c.get('p95_latency_delta_ms'))} |",
        f"| Mean Cost (USD) | {_fmt_usd(b.get('mean_cost_usd'))} | {_fmt_usd(a.get('mean_cost_usd'))} | {_fmt_delta_usd(c.get('cost_delta_usd'))} |",
        f"| Total Cost (USD) | {_fmt_usd(b.get('total_cost_usd'))} | {_fmt_usd(a.get('total_cost_usd'))} | {_fmt_delta_usd(c.get('total_cost_delta_usd'))} |",
        f"| Mean Model Calls | {_fmt_float(b.get('mean_model_calls'), 2)} | {_fmt_float(a.get('mean_model_calls'), 2)} | {_fmt_float_delta(c.get('model_calls_delta'), 2)} |",
        f"| Total Tokens (reported/est) | {b.get('total_tokens', 0)} | {a.get('total_tokens', 0)} | — |",
        f"| Relevant Source Hit Rate | {_fmt_pct(b.get('relevant_source_hit_rate'))} | {_fmt_pct(a.get('relevant_source_hit_rate'))} | — |",
        f"| Total Tool Executions | {b.get('total_tool_executions', 0)} | {a.get('total_tool_executions', 0)} | — |",
        f"| Escalation Rate | {_fmt_pct(b.get('escalation_rate'))} | {_fmt_pct(a.get('escalation_rate'))} | {_fmt_delta(c.get('escalation_rate_delta'))} |",
        f"| Abstention Rate | {_fmt_pct(b.get('abstention_rate'))} | {_fmt_pct(a.get('abstention_rate'))} | {_fmt_delta(c.get('abstention_rate_delta'))} |",
        f"| Timeout Rate | {_fmt_pct(b.get('timeout_rate'))} | {_fmt_pct(a.get('timeout_rate'))} | — |",
        f"| Failure Rate | {_fmt_pct(b.get('failure_rate'))} | {_fmt_pct(a.get('failure_rate'))} | — |",
        f"| Budget Violations | {b.get('budget_violation_count', 0)} | {a.get('budget_violation_count', 0)} | — |",
    ]

    cat_breakdown = report.get("category_breakdown") or {}
    if cat_breakdown:
        lines.extend([
            "",
            "## Category Breakdown",
            "",
            "| Category | n | Baseline Acc | Adaptive Acc | Baseline Mean Cost | Adaptive Mean Cost |",
            "|----------|---|--------------|--------------|--------------------|--------------------|",
        ])
        for cat, stats in cat_breakdown.items():
            lines.append(
                f"| {cat} | {stats['count']} | {_fmt_pct(stats.get('baseline_accuracy'))} | "
                f"{_fmt_pct(stats.get('adaptive_accuracy'))} | {_fmt_usd(stats.get('baseline_mean_cost_usd'))} | "
                f"{_fmt_usd(stats.get('adaptive_mean_cost_usd'))} |"
            )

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
            f"- **Baseline:** model=`{fb.get('model')}`, provider=`{fb.get('provider')}`, tools=`{fb.get('tool_access')}`, retrieval=`{fb.get('retrieval_access')}`, retries=`{fb.get('retry_policy')}`",
            f"- **Adaptive:** policy=`{fa.get('policy_version')}`, components=`{fa.get('components')}`, retrieval=`{fa.get('retrieval_access')}`, retries=`{fa.get('retry_policy')}`",
            f"- **Evaluator Audit Note:** {fairness.get('audit_notes', '')}",
        ])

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
        "- Automated correctness uses exact numeric checks for arithmetic and heuristic normalized-substring / token-overlap checks with negation guards for text; see `correctness_method` per case for limitations.",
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

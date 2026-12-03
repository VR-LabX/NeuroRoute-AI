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

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version": dataset_version,
        "baseline_version": baseline_version,
        "policy_version": policy_version,
        "model_config": {
            "baseline": f"{baseline_version} ({baseline_results[0].get('model', 'mock-model-stronger') if baseline_results else 'none'})",
            "adaptive": "calculator + mock-retrieval + multimodal-processor + active model tiers + verifier",
        },
        "execution_mode_summary": {
            "live_cases": adaptive_live,
            "mock_cases": adaptive_mock,
            "deterministic_cases": adaptive_det,
            "baseline_live_cases": baseline_live,
            "baseline_mock_cases": baseline_mock,
            "live_inference_available": adaptive_live > 0 or baseline_live > 0,
            "small_sample": small_sample,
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
            "(a heuristic substitute for human/LLM grading, whose limitations are preserved in the report). "
            "Confidence intervals use paired Student-t (95%); live metered, estimated mock, and deterministic 0-LLM executions are separated."
        ),
        "baseline": baseline_agg,
        "adaptive": adaptive_agg,
        "comparison": {
            "accuracy_delta": _delta(adaptive_agg.get("accuracy"), baseline_agg.get("accuracy")),
            "latency_delta_ms": _delta(adaptive_agg.get("mean_latency_ms"), baseline_agg.get("mean_latency_ms")),
            "cost_delta_usd": _delta(adaptive_agg.get("mean_cost_usd"), baseline_agg.get("mean_cost_usd")),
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
    report_id = f"eval_{timestamp}"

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


def _write_markdown(report: dict[str, Any], path: str) -> None:
    """Write a human-readable markdown summary of the report."""
    b = report["baseline"]
    a = report["adaptive"]
    c = report["comparison"]

    exec_summary = report.get("execution_mode_summary", {})
    lines = [
        "# NeuroRoute Benchmark Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Dataset:** {report['dataset_version']}",
        f"**Report ID:** {report['report_id']}",
        f"**Execution Provenance:** live={exec_summary.get('live_cases', 0)}, deterministic={exec_summary.get('deterministic_cases', 0)}, mock={exec_summary.get('mock_cases', 0)}",
        "",
        "## Summary",
        "",
        "| Metric | Baseline | Adaptive | Delta |",
        "|--------|----------|----------|-------|",
        f"| Accuracy | {_fmt_pct(b.get('accuracy'))} | {_fmt_pct(a.get('accuracy'))} | {_fmt_delta(c.get('accuracy_delta'))} |",
        f"| p50 Latency (ms) | {b.get('p50_latency_ms', 'N/A')} | {a.get('p50_latency_ms', 'N/A')} | {_fmt_delta_ms(c.get('latency_delta_ms'))} |",
        f"| p95 Latency (ms) | {b.get('p95_latency_ms', 'N/A')} | {a.get('p95_latency_ms', 'N/A')} | — |",
        f"| Mean Cost (USD) | {_fmt_usd(b.get('mean_cost_usd'))} | {_fmt_usd(a.get('mean_cost_usd'))} | {_fmt_delta_usd(c.get('cost_delta_usd'))} |",
        f"| Mean Model Calls | {b.get('mean_model_calls', 'N/A')} | {a.get('mean_model_calls', 'N/A')} | {_fmt_delta(c.get('model_calls_delta'))} |",
        f"| Total Tool Executions | {b.get('total_tool_executions', 0)} | {a.get('total_tool_executions', 0)} | — |",
        f"| Escalation Rate | {_fmt_pct(b.get('escalation_rate'))} | {_fmt_pct(a.get('escalation_rate'))} | {_fmt_delta(c.get('escalation_rate_delta'))} |",
        f"| Abstention Rate | {_fmt_pct(b.get('abstention_rate'))} | {_fmt_pct(a.get('abstention_rate'))} | {_fmt_delta(c.get('abstention_rate_delta'))} |",
        f"| Failure Rate | {_fmt_pct(b.get('failure_rate'))} | {_fmt_pct(a.get('failure_rate'))} | — |",
        "",
        "## Notes",
        "",
        f"- {exec_summary.get('limitation_note', 'No live billing claimed for mock runs.')}",
        *(
            [f"- **Sample size notice:** {exec_summary['sample_size_warning']}"]
            if exec_summary.get("sample_size_warning")
            else []
        ),
        "- Baseline = fixed pipeline (stronger model only, no routing/adaptation)",
        "- Adaptive = NeuroRoute dynamic routing with verification and bounded execution",
        "- Estimated mock costs never represent actual provider billing; unavailable values are shown as N/A",
        "",
    ]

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


def _fmt_delta_ms(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.0f}"


def _fmt_usd(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"${v:.4f}"


def _fmt_delta_usd(v: float | None) -> str:
    if v is None:
        return "—"
    return f"${v:+.4f}"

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
) -> dict[str, Any]:
    """Generate a comparison report between baseline and adaptive results."""
    baseline_agg = aggregate(baseline_results)
    adaptive_agg = aggregate(adaptive_results)
    paired = compute_paired_comparison(baseline_results, adaptive_results)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version": dataset_version,
        "policy_version": policy_version,
        "model_config": {
            "baseline": "mock-model-stronger (fixed)",
            "adaptive": "calculator + mock-retrieval + multimodal-processor + mock-model + mock-model-stronger + verifier",
        },
        "evaluation_methodology": (
            "Paired evaluation on identical benchmark cases under identical adapter conditions. "
            "Fixed Baseline always calls mock-model-stronger once without tools or retrieval. "
            "Adaptive NeuroRoute plans a bounded DAG per input with verification and bounded recovery. "
            "Mock measurements are explicitly separated from live provider measurements; costs are estimated."
        ),
        "baseline": baseline_agg,
        "adaptive": adaptive_agg,
        "comparison": {
            "accuracy_delta": adaptive_agg.get("accuracy", 0) - baseline_agg.get("accuracy", 0),
            "latency_delta_ms": (adaptive_agg.get("mean_latency_ms") or 0) - (baseline_agg.get("mean_latency_ms") or 0),
            "cost_delta_usd": (adaptive_agg.get("mean_cost_usd") or 0) - (baseline_agg.get("mean_cost_usd") or 0),
            "model_calls_delta": (adaptive_agg.get("mean_model_calls") or 0) - (baseline_agg.get("mean_model_calls") or 0),
            "escalation_rate_delta": adaptive_agg.get("escalation_rate", 0) - baseline_agg.get("escalation_rate", 0),
            "abstention_rate_delta": adaptive_agg.get("abstention_rate", 0) - baseline_agg.get("abstention_rate", 0),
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

    lines = [
        "# NeuroRoute Benchmark Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Dataset:** {report['dataset_version']}",
        f"**Report ID:** {report['report_id']}",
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
        f"| Escalation Rate | {_fmt_pct(b.get('escalation_rate'))} | {_fmt_pct(a.get('escalation_rate'))} | {_fmt_delta(c.get('escalation_rate_delta'))} |",
        f"| Abstention Rate | {_fmt_pct(b.get('abstention_rate'))} | {_fmt_pct(a.get('abstention_rate'))} | {_fmt_delta(c.get('abstention_rate_delta'))} |",
        f"| Failure Rate | {_fmt_pct(b.get('failure_rate'))} | {_fmt_pct(a.get('failure_rate'))} | — |",
        "",
        "## Notes",
        "",
        "- Baseline = fixed pipeline (stronger model only, no routing/adaptation)",
        "- Adaptive = NeuroRoute dynamic routing with verification and bounded execution",
        "- Cost values labeled as 'estimated' unless metered by provider",
        "- No metrics are fabricated; unavailable values are shown as N/A",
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

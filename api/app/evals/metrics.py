"""Metrics computation for NeuroRoute evaluation.

Computes correctness, evidence support, p50/p95 latency, cost, model calls,
escalation rate, failure rate, and abstention quality for baseline vs
adaptive comparison.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "for",
    "on", "with", "and", "or", "by", "that", "this", "it", "how", "what",
    "please", "about", "from", "into", "called",
}


def percentile(sorted_values: list[float], p: float) -> float | None:
    """Compute the p-th percentile from a sorted list of values."""
    if not sorted_values:
        return None
    if len(values := sorted_values) == 1:
        return values[0]
    k = (p / 100) * (len(values) - 1)
    f = int(k)
    c = f + 1
    if c >= len(values):
        return values[-1]
    d = k - f
    return values[f] * (1 - d) + values[c] * d


def compute_case_result(
    case_category: str,
    case_expected: str | None,
    pipeline_output: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-case metrics comparing output to expected answer."""
    output = pipeline_output.get("output")
    correctness = _check_correctness(case_category, case_expected, output)
    evidence_support = _check_evidence_support(case_category, pipeline_output)

    basis = pipeline_output.get("cost_basis", "unavailable")
    basis_str = str(getattr(basis, "value", basis))

    return {
        "correctness": correctness,
        "evidence_support": evidence_support,
        "elapsed_ms": pipeline_output.get("elapsed_ms"),
        "cost_usd": pipeline_output.get("cost_usd"),
        "cost_basis": basis_str,
        "model_calls": pipeline_output.get("model_calls", 0),
        "escalated": pipeline_output.get("escalated", False),
        "abstained": pipeline_output.get("abstained", False),
        "verification_passed": pipeline_output.get("verification_passed"),
        "stop_reason": pipeline_output.get("stop_reason"),
        "status": pipeline_output.get("status"),
        "confidence_level": pipeline_output.get("confidence_level"),
    }


def _check_correctness(
    category: str, expected: str | None, output: str | None
) -> str | None:
    """Deterministic correctness check applied identically to baseline & adaptive."""
    if expected is None or output is None:
        return None

    expected_clean = expected.strip().lower()
    output_clean = output.strip().lower()

    if category == "arithmetic":
        try:
            expected_val = float(expected_clean)
            output_val = float(output_clean)
            return "correct" if expected_val == output_val else "incorrect"
        except (ValueError, TypeError):
            return "correct" if expected_clean == output_clean else "incorrect"

    if expected_clean in output_clean:
        return "correct"

    # Key-content token recall for paraphrased / refusal answers
    exp_tokens = [
        t for t in re.findall(r"\b\w+\b", expected_clean)
        if len(t) > 2 and t not in _STOPWORDS
    ]
    out_tokens = set(re.findall(r"\b\w+\b", output_clean))
    if exp_tokens:
        overlap = sum(1 for t in exp_tokens if t in out_tokens) / len(exp_tokens)
        if overlap >= 0.65:
            return "correct"

    return "incorrect"


def _check_evidence_support(category: str, output: dict[str, Any]) -> str | None:
    """Check whether sources were cited for evidence-requiring tasks."""
    if category not in ("document_qa", "current_facts", "technical_diagnosis"):
        return None

    components = output.get("components_used", [])
    if "mock-retrieval" in components:
        return "supported"
    return "unsupported"


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case results into summary metrics."""
    if not results:
        return {}

    latencies = sorted(
        [r["elapsed_ms"] for r in results if r["elapsed_ms"] is not None]
    )
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    model_calls = [r["model_calls"] for r in results if r["model_calls"] is not None]

    correctness_vals = [r["correctness"] for r in results if r["correctness"] is not None]
    evidence_vals = [r["evidence_support"] for r in results if r["evidence_support"] is not None]

    total = len(results)
    correct_count = sum(1 for v in correctness_vals if v == "correct")
    incorrect_count = sum(1 for v in correctness_vals if v == "incorrect")
    abstained_count = sum(1 for r in results if r["abstained"])
    escalated_count = sum(1 for r in results if r["escalated"])
    failed_count = sum(1 for r in results if r["status"] == "failed")
    verification_passed_count = sum(
        1 for r in results if r["verification_passed"] is True
    )
    verification_total = sum(
        1 for r in results if r["verification_passed"] is not None
    )

    return {
        "total_cases": total,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "accuracy": correct_count / total if total else 0.0,
        "abstention_rate": abstained_count / total if total else 0.0,
        "escalation_rate": escalated_count / total if total else 0.0,
        "failure_rate": failed_count / total if total else 0.0,
        "verification_pass_rate": (
            verification_passed_count / verification_total
            if verification_total
            else None
        ),
        "p50_latency_ms": percentile(latencies, 50) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95) if latencies else None,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "mean_cost_usd": statistics.mean(costs) if costs else None,
        "mean_model_calls": statistics.mean(model_calls) if model_calls else None,
        "cost_basis_distribution": _distribution(
            [str(getattr(r["cost_basis"], "value", r["cost_basis"])) for r in results]
        ),
        "evidence_support_rate": _rate(evidence_vals, "supported"),
    }


def _distribution(values: list[Any]) -> dict[str, int]:
    """Count distribution of values."""
    dist: dict[str, int] = {}
    for v in values:
        key = str(v)
        dist[key] = dist.get(key, 0) + 1
    return dist


def _rate(values: list[str | None], target: str) -> float | None:
    """Compute the rate of a target value among non-None values."""
    filtered = [v for v in values if v is not None]
    if not filtered:
        return None
    return sum(1 for v in filtered if v == target) / len(filtered)

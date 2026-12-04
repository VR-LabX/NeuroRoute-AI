"""Metrics computation and paired statistical comparison for NeuroRoute evaluation."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "for",
    "on", "with", "and", "or", "by", "that", "this", "it", "how", "what",
    "please", "about", "from", "into", "called",
}

# Two-sided Student-t critical values for alpha = 0.05 (95% CI) by degrees of freedom
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def _t_critical_95(df: int) -> float:
    if df <= 1:
        return 12.706
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    for k in sorted(_T_CRIT_95.keys()):
        if df < k:
            return _T_CRIT_95[k]
    return 1.960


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


_NEGATION_WORDS = {
    "not", "never", "no", "without", "neither", "nor",
    "isn't", "wasn't", "aren't", "weren't", "doesn't", "didn't",
    "don't", "cannot", "can't", "won't", "wouldn't", "shouldn't",
}
_NEGATED_SPAN_RE = re.compile(
    r"\b(?:not|never|no|without|neither|nor|isn't|wasn't|aren't|weren't|doesn't|didn't|don't|cannot|can't|won't|wouldn't|shouldn't)\b"
)


def _has_negation_conflict(expected_clean: str, output_clean: str) -> bool:
    """Detect when output negates an expected affirmative substring."""
    if _NEGATED_SPAN_RE.search(expected_clean):
        return False
    idx = 0
    matched_any = False
    while True:
        pos = output_clean.find(expected_clean, idx)
        if pos == -1:
            break
        matched_any = True
        prefix = output_clean[max(0, pos - 40) : pos]
        # Split on clause punctuation so negation in a previous sentence does not carry over
        clause_prefix = re.split(r"[.!?;:\n]", prefix)[-1]
        prefix_words = re.findall(r"[a-z0-9']+", clause_prefix)[-5:]
        if not any(w in _NEGATION_WORDS for w in prefix_words):
            return False
        idx = pos + len(expected_clean)
    return matched_any


_ARITH_PROSE_CONCLUSION_RE = re.compile(
    r"(?:(?:final\s+)?answer|result|total|value)\s*(?:is|=|:)\s*\*{0,2}(-?\d+(?:\.\d+)?)\*{0,2}"
    r"|(?:=\s*\*{0,2}(-?\d+(?:\.\d+)?)\*{0,2})(?:[.,;\s\n]|$)",
    re.IGNORECASE,
)


def _check_arithmetic_prose_match(
    category: str, expected: str | None, output: str | None
) -> bool | None:
    """Check whether prose output contains the matching numerical arithmetic conclusion."""
    if category != "arithmetic" or expected is None:
        return None
    if not output or not str(output).strip():
        return False
    try:
        expected_val = float(expected.strip())
    except (ValueError, TypeError):
        return None
    out_str = str(output).strip()
    try:
        return math.isclose(expected_val, float(out_str), rel_tol=1e-9, abs_tol=1e-9)
    except (ValueError, TypeError):
        pass
    matches = _ARITH_PROSE_CONCLUSION_RE.findall(out_str)
    extracted = [g1 or g2 for g1, g2 in matches if (g1 or g2)]
    if extracted:
        try:
            return math.isclose(expected_val, float(extracted[-1]), rel_tol=1e-9, abs_tol=1e-9)
        except (ValueError, TypeError):
            return False
    return False


def compute_case_result(
    case_category: str,
    case_expected: str | None,
    pipeline_output: dict[str, Any],
    expected_aliases: list[str] | None = None,
    expected_sources: list[str] | None = None,
) -> dict[str, Any]:
    """Compute per-case metrics comparing output to expected answer honestly."""
    output = pipeline_output.get("output")
    status = pipeline_output.get("status", "completed")
    out_lower = str(output).strip().lower() if output is not None else ""
    is_simulated_multimodal = bool(pipeline_output.get("simulated_multimodal")) or (
        "[simulated multimodal analysis" in out_lower
    )
    if status == "failed" and case_expected is not None:
        correctness: str | None = "incorrect"
        correctness_method = "execution_failed"
    elif (pipeline_output.get("abstained") or status == "abstained") and case_expected is not None:
        correctness = "incorrect"
        correctness_method = "abstained"
    elif is_simulated_multimodal and case_expected is not None:
        correctness = "incorrect"
        correctness_method = "simulated_plumbing_only"
    else:
        correctness, correctness_method = _check_correctness_with_method(
            case_category, case_expected, output, expected_aliases=expected_aliases
        )
    relevant_source_hit = _check_relevant_source_hit(pipeline_output, expected_sources)
    evidence_support = _check_evidence_support(
        case_category, pipeline_output, expected_sources=expected_sources
    )
    arith_semantic_match = _check_arithmetic_prose_match(case_category, case_expected, output)

    basis = pipeline_output.get("cost_basis", "unavailable")
    basis_str = str(getattr(basis, "value", basis))
    stop_reason = pipeline_output.get("stop_reason")
    budget_violation = stop_reason in ("budget_exhausted", "max_escalations_reached")
    provider = pipeline_output.get("provider", "mock")
    exec_mode = pipeline_output.get("execution_mode")
    if not exec_mode:
        if status == "failed":
            exec_mode = "failed"
        elif provider == "mock":
            exec_mode = "mock"
        elif provider == "deterministic":
            exec_mode = "deterministic"
        else:
            exec_mode = "live"

    from api.app.config import redact_secrets

    raw_preview = redact_secrets(str(output)) if output is not None else None
    output_preview = (
        (raw_preview[:397] + "...") if (raw_preview and len(raw_preview) > 400) else raw_preview
    )

    return {
        "correctness": correctness,
        "correctness_method": correctness_method,
        "simulated_plumbing_only": is_simulated_multimodal,
        "arithmetic_semantic_correct": arith_semantic_match,
        "evidence_support": evidence_support,
        "relevant_source_hit": relevant_source_hit,
        "elapsed_ms": pipeline_output.get("elapsed_ms"),
        "cost_usd": pipeline_output.get("cost_usd"),
        "cost_basis": basis_str,
        "cost_calculation_method": pipeline_output.get("cost_calculation_method"),
        "prompt_tokens": int(pipeline_output.get("prompt_tokens") or 0),
        "completion_tokens": int(pipeline_output.get("completion_tokens") or 0),
        "total_tokens": int(pipeline_output.get("total_tokens") or 0),
        "provider_reported_tokens": int(pipeline_output.get("provider_reported_tokens") or 0),
        "token_usage_basis": pipeline_output.get("token_usage_basis", "unavailable"),
        "retrieval_queries": int(pipeline_output.get("retrieval_queries") or 0),
        "retrieved_source_ids": list(pipeline_output.get("retrieved_source_ids") or []),
        "model_calls": pipeline_output.get("model_calls", 0),
        "live_model_calls": pipeline_output.get("live_model_calls", 0),
        "simulated_model_calls": pipeline_output.get("simulated_model_calls", 0),
        "tool_executions": pipeline_output.get("tool_executions", 0),
        "retries": pipeline_output.get("retries", 0),
        "escalated": pipeline_output.get("escalated", False),
        "abstained": pipeline_output.get("abstained", False),
        "verification_passed": pipeline_output.get("verification_passed"),
        "stop_reason": stop_reason,
        "status": status,
        "error": pipeline_output.get("error"),
        "error_category": pipeline_output.get("error_category"),
        "http_status": pipeline_output.get("http_status"),
        "output_preview": output_preview,
        "confidence_level": pipeline_output.get("confidence_level"),
        "confidence_score": pipeline_output.get("confidence_score"),
        "provider": provider,
        "model": pipeline_output.get("model"),
        "execution_mode": exec_mode,
        "budget_violation": budget_violation,
    }


def _check_correctness_with_method(
    category: str,
    expected: str | None,
    output: str | None,
    expected_aliases: list[str] | None = None,
) -> tuple[str | None, str]:
    """Deterministic correctness check + recorded evaluation method."""
    if expected is None:
        return None, "not_applicable"
    if output is None:
        return "incorrect", "missing_output"

    expected_clean = expected.strip().lower()
    output_clean = output.strip().lower()

    if not output_clean:
        return "incorrect", "missing_output"
    if "[simulated multimodal analysis" in output_clean:
        return "incorrect", "simulated_plumbing_only"
    if output_clean.startswith("provider error") or (
        "live llm inference is not active" in output_clean
    ):
        return "incorrect", "ungrounded_fallback_or_error"

    if category == "arithmetic":
        try:
            expected_val = float(expected_clean)
            output_val = float(output_clean)
            return ("correct" if math.isclose(expected_val, output_val, rel_tol=1e-9, abs_tol=1e-9) else "incorrect"), "exact_numeric"
        except (ValueError, TypeError):
            return ("correct" if expected_clean == output_clean else "incorrect"), "exact_string"

    candidates = [expected_clean] + [
        a.strip().lower() for a in (expected_aliases or []) if str(a).strip()
    ]
    out_tokens = set(re.findall(r"\b\w+\b", output_clean))
    saw_negation = False

    for idx, cand in enumerate(candidates):
        if cand in output_clean:
            if _has_negation_conflict(cand, output_clean):
                saw_negation = True
                continue
            return "correct", "normalized_substring" if idx == 0 else "alias_substring"

        exp_tokens = [
            t for t in re.findall(r"\b\w+\b", cand)
            if len(t) > 2 and t not in _STOPWORDS
        ]
        if exp_tokens:
            overlap = sum(1 for t in exp_tokens if t in out_tokens) / len(exp_tokens)
            if overlap >= 0.65:
                exp_has_neg = bool(_NEGATED_SPAN_RE.search(cand))
                out_has_neg = bool(_NEGATED_SPAN_RE.search(output_clean))
                if not exp_has_neg and out_has_neg and len(output_clean.split()) <= 25:
                    saw_negation = True
                    continue
                return "correct", "token_overlap_heuristic" if idx == 0 else "alias_token_overlap"

    if saw_negation:
        return "incorrect", "negation_mismatch"
    return "incorrect", "token_overlap_heuristic"


def _check_correctness(
    category: str, expected: str | None, output: str | None
) -> str | None:
    """Backwards-compatible wrapper returning correctness label only."""
    label, _ = _check_correctness_with_method(category, expected, output)
    return label


def _check_relevant_source_hit(
    output: dict[str, Any],
    expected_sources: list[str] | None = None,
) -> bool | None:
    """Check whether at least one cited/retrieved source matches expected source identifiers."""
    if not expected_sources:
        return None
    if output.get("status") == "failed" or output.get("abstained"):
        return False
    raw_sources = output.get("sources") or output.get("citations") or []
    retrieved_ids = output.get("retrieved_source_ids") or []
    candidates: list[str] = [str(sid).lower() for sid in retrieved_ids if sid]
    for src in raw_sources:
        if isinstance(src, dict):
            for key in ("source_id", "title", "filename", "url"):
                val = src.get(key)
                if val:
                    candidates.append(str(val).lower())
        elif src:
            candidates.append(str(src).lower())
    if not candidates:
        return False
    def _norm(val: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", val.strip().lower()).strip("_")

    norm_candidates = [_norm(c) for c in candidates if _norm(c)]
    for exp in expected_sources:
        exp_l = str(exp).strip().lower()
        exp_n = _norm(str(exp))
        if any(exp_l in cand or cand in exp_l for cand in candidates) or (
            exp_n and any(exp_n in nc or nc in exp_n for nc in norm_candidates)
        ):
            return True
    return False


def _check_evidence_support(
    category: str,
    output: dict[str, Any],
    expected_sources: list[str] | None = None,
) -> str | None:
    """Check whether retrieved/cited sources actually supported evidence-requiring tasks."""
    if category not in ("document_qa", "current_facts", "technical_diagnosis"):
        return None

    if output.get("verification_passed") is False or output.get("status") == "failed":
        return "unsupported"

    has_sources = bool(output.get("sources") or output.get("citations"))
    if has_sources:
        if expected_sources and _check_relevant_source_hit(output, expected_sources) is False:
            return "unsupported"
        return "supported"

    # When sources/citations keys were explicitly supplied as empty, retrieval produced no grounding
    if "sources" in output or "citations" in output:
        return "unsupported"

    components = output.get("components_used", [])
    has_retrieval = any("retrieval" in str(c).lower() for c in components)
    return "supported" if has_retrieval else "unsupported"


def _paired_ci95(diffs: list[float]) -> list[float] | None:
    """Compute paired 95% Student-t confidence interval [low, high] for paired differences."""
    n = len(diffs)
    if n < 2:
        return None
    mean_d = statistics.mean(diffs)
    stdev_d = statistics.stdev(diffs)
    t_crit = _t_critical_95(n - 1)
    margin = t_crit * (stdev_d / math.sqrt(n))
    return [round(mean_d - margin, 6), round(mean_d + margin, 6)]


def compute_paired_comparison(
    baseline_results: list[dict[str, Any]],
    adaptive_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired win/tie/loss counts and Student-t 95% confidence intervals."""
    acc_diffs: list[float] = []
    cost_diffs: list[float] = []
    latency_diffs: list[float] = []
    wins = 0
    ties = 0
    losses = 0
    missing_or_failed = 0
    accuracy_regressions: list[dict[str, Any]] = []
    efficiency_regressions_count = 0

    for idx, (b, a) in enumerate(zip(baseline_results, adaptive_results)):
        b_corr = b.get("correctness")
        a_corr = a.get("correctness")
        if b_corr not in ("correct", "incorrect") or a_corr not in ("correct", "incorrect"):
            missing_or_failed += 1
            continue

        b_ok = 1.0 if b_corr == "correct" else 0.0
        a_ok = 1.0 if a_corr == "correct" else 0.0
        diff = a_ok - b_ok
        acc_diffs.append(diff)
        case_id = a.get("case_id") or b.get("case_id") or f"case_{idx}"
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
            accuracy_regressions.append(
                {
                    "case_id": case_id,
                    "reason": "adaptive_incorrect_where_baseline_correct",
                    "baseline_correctness": b_corr,
                    "adaptive_correctness": a_corr,
                    "baseline_ms": b.get("elapsed_ms"),
                    "adaptive_ms": a.get("elapsed_ms"),
                    "baseline_cost_usd": b.get("cost_usd"),
                    "adaptive_cost_usd": a.get("cost_usd"),
                }
            )
        else:
            ties += 1
            a_cost = a.get("cost_usd")
            b_cost = b.get("cost_usd")
            a_ms = a.get("elapsed_ms")
            b_ms = b.get("elapsed_ms")
            if (
                (a_cost is not None and b_cost is not None and float(a_cost) > float(b_cost) + 1e-6)
                or (a_ms is not None and b_ms is not None and float(a_ms) > float(b_ms) + 100.0)
            ):
                efficiency_regressions_count += 1

        if b.get("cost_usd") is not None and a.get("cost_usd") is not None:
            cost_diffs.append(float(a["cost_usd"]) - float(b["cost_usd"]))
        if b.get("elapsed_ms") is not None and a.get("elapsed_ms") is not None:
            latency_diffs.append(float(a["elapsed_ms"]) - float(b["elapsed_ms"]))

    acc_ci = _paired_ci95(acc_diffs)
    evaluated_pairs = len(acc_diffs)
    statistically_significant = bool(
        acc_ci is not None
        and evaluated_pairs >= 10
        and (acc_ci[0] > 0 or acc_ci[1] < 0)
    )
    small_sample = evaluated_pairs < 10
    sample_size_note = (
        f"Small sample size (n={evaluated_pairs} < 10): results are preliminary and not sufficient for strong statistical claims."
        if small_sample
        else f"Evaluated on n={evaluated_pairs} paired benchmark cases using paired Student-t (95%)."
    )

    return {
        "sample_size": len(baseline_results),
        "evaluated_pairs": evaluated_pairs,
        "missing_or_failed_pairs": missing_or_failed,
        "adaptive_wins": wins,
        "ties": ties,
        "losses": losses,
        "adaptive_accuracy_regressions": accuracy_regressions,
        "efficiency_regressions_count": efficiency_regressions_count,
        "accuracy_delta_ci95": acc_ci,
        "cost_delta_ci95": _paired_ci95(cost_diffs),
        "latency_delta_ci95_ms": _paired_ci95(latency_diffs),
        "ci_method": "paired_student_t_95",
        "statistically_significant": statistically_significant,
        "small_sample": small_sample,
        "sample_size_note": sample_size_note,
        "assumptions": (
            "Paired Student-t 95% confidence interval assumes independent benchmark items; "
            "statistical significance is only flagged when evaluated_pairs >= 10 and the 95% CI excludes 0."
        ),
    }


def _mode_bucket_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {
            "count": 0,
            "accuracy": None,
            "mean_latency_ms": None,
            "metered_mean_cost_usd": None,
            "estimated_mean_cost_usd": None,
        }
    corr = [r["correctness"] for r in rows if r.get("correctness") in ("correct", "incorrect")]
    lats = [r["elapsed_ms"] for r in rows if r.get("elapsed_ms") is not None]
    metered_costs = [
        float(r["cost_usd"])
        for r in rows
        if r.get("cost_usd") is not None and r.get("cost_basis") == "metered"
    ]
    estimated_costs = [
        float(r["cost_usd"])
        for r in rows
        if r.get("cost_usd") is not None and r.get("cost_basis") != "metered"
    ]
    return {
        "count": count,
        "accuracy": (sum(1 for c in corr if c == "correct") / len(corr)) if corr else None,
        "mean_latency_ms": round(statistics.mean(lats), 2) if lats else None,
        "metered_mean_cost_usd": round(statistics.mean(metered_costs), 6) if metered_costs else None,
        "estimated_mean_cost_usd": round(statistics.mean(estimated_costs), 6) if estimated_costs else None,
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case results into summary metrics with strict live vs mock separation."""
    if not results:
        return {}

    latencies = sorted(
        [r["elapsed_ms"] for r in results if r["elapsed_ms"] is not None]
    )
    costs = [r["cost_usd"] for r in results if r.get("cost_usd") is not None]
    all_costs_known = len(costs) == len(results) and len(costs) > 0
    model_calls = [r["model_calls"] for r in results if r["model_calls"] is not None]
    retries = [int(r.get("retries") or 0) for r in results]
    tool_execs = [int(r.get("tool_executions") or 0) for r in results]

    correctness_vals = [r["correctness"] for r in results if r["correctness"] is not None]
    evidence_vals = [r["evidence_support"] for r in results if r["evidence_support"] is not None]

    total = len(results)
    correct_count = sum(1 for v in correctness_vals if v == "correct")
    incorrect_count = sum(1 for v in correctness_vals if v == "incorrect")
    missing_correctness = total - len(correctness_vals)
    abstained_count = sum(1 for r in results if r.get("abstained"))
    escalated_count = sum(1 for r in results if r.get("escalated"))
    failed_count = sum(1 for r in results if r.get("status") == "failed")
    timeout_count = sum(1 for r in results if r.get("stop_reason") == "global_timeout")
    budget_violations = sum(1 for r in results if r.get("budget_violation"))
    verification_passed_count = sum(
        1 for r in results if r.get("verification_passed") is True
    )
    verification_total = sum(
        1 for r in results if r.get("verification_passed") is not None
    )

    live_rows = [r for r in results if r.get("execution_mode") in ("live", "mixed")]
    det_rows = [r for r in results if r.get("execution_mode") == "deterministic"]
    mock_rows = [
        r
        for r in results
        if r.get("execution_mode") not in ("live", "mixed", "deterministic", "failed")
        and r.get("provider", "mock") == "mock"
    ]
    # Also include mock-provider deterministic/fallback rows cleanly if execution_mode missing
    mock_cases = len(mock_rows)
    live_cases = len(live_rows)
    det_cases = len(det_rows)

    conf_correct = [
        r["confidence_score"]
        for r in results
        if r.get("correctness") == "correct" and r.get("confidence_score") is not None
    ]
    conf_incorrect = [
        r["confidence_score"]
        for r in results
        if r.get("correctness") == "incorrect" and r.get("confidence_score") is not None
    ]

    arith_rows = [r for r in results if r.get("arithmetic_semantic_correct") is not None]
    arith_strict_acc = (
        sum(1 for r in arith_rows if r.get("correctness") == "correct") / len(arith_rows)
        if arith_rows
        else None
    )
    arith_semantic_acc = (
        sum(1 for r in arith_rows if r.get("arithmetic_semantic_correct") is True) / len(arith_rows)
        if arith_rows
        else None
    )

    plumbing_rows = [
        r
        for r in results
        if r.get("simulated_plumbing_only") or r.get("correctness_method") == "simulated_plumbing_only"
    ]
    non_sim_corr = [
        r["correctness"]
        for r in results
        if r.get("correctness") in ("correct", "incorrect")
        and not (r.get("simulated_plumbing_only") or r.get("correctness_method") == "simulated_plumbing_only")
    ]
    non_sim_acc = (
        sum(1 for c in non_sim_corr if c == "correct") / len(non_sim_corr)
        if non_sim_corr
        else None
    )

    return {
        "total_cases": total,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "missing_correctness_count": missing_correctness,
        "failure_count": failed_count,
        "accuracy": correct_count / len(correctness_vals) if correctness_vals else 0.0,
        "non_simulated_accuracy": non_sim_acc,
        "simulated_plumbing_count": len(plumbing_rows),
        "arithmetic_strict_accuracy": arith_strict_acc,
        "arithmetic_semantic_accuracy": arith_semantic_acc,
        "abstention_rate": abstained_count / total if total else 0.0,
        "escalation_rate": escalated_count / total if total else 0.0,
        "failure_rate": failed_count / total if total else 0.0,
        "timeout_rate": timeout_count / total if total else 0.0,
        "budget_violation_count": budget_violations,
        "total_retries": sum(retries),
        "mean_retries": round(statistics.mean(retries), 3) if retries else 0.0,
        "total_tool_executions": sum(tool_execs),
        "mean_tool_executions": round(statistics.mean(tool_execs), 3) if results else 0.0,
        "verification_pass_rate": (
            verification_passed_count / verification_total
            if verification_total
            else None
        ),
        "p50_latency_ms": percentile(latencies, 50) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95) if latencies else None,
        "p95_sample_adequate": len(latencies) >= 20,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "mean_cost_usd": statistics.mean(costs) if all_costs_known else None,
        "total_cost_usd": round(sum(costs), 6) if all_costs_known else None,
        "known_cost_case_count": len(costs),
        "missing_cost_case_count": total - len(costs),
        "mean_model_calls": statistics.mean(model_calls) if model_calls else None,
        "cost_basis_distribution": _distribution(
            [str(getattr(r["cost_basis"], "value", r["cost_basis"])) for r in results]
        ),
        "execution_mode_distribution": _distribution(
            [str(r.get("execution_mode", "unknown")) for r in results]
        ),
        "mock_case_count": mock_cases,
        "live_case_count": live_cases,
        "deterministic_case_count": det_cases,
        "live_summary": _mode_bucket_summary(live_rows),
        "mock_summary": _mode_bucket_summary(mock_rows),
        "deterministic_summary": _mode_bucket_summary(det_rows),
        "mean_confidence_correct": round(statistics.mean(conf_correct), 3) if conf_correct else None,
        "mean_confidence_incorrect": round(statistics.mean(conf_incorrect), 3) if conf_incorrect else None,
        "evidence_support_rate": _rate(evidence_vals, "supported"),
        "relevant_source_hit_rate": (
            sum(1 for r in results if r.get("relevant_source_hit") is True)
            / sum(1 for r in results if r.get("relevant_source_hit") is not None)
            if any(r.get("relevant_source_hit") is not None for r in results)
            else None
        ),
        "total_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in results),
        "total_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in results),
        "total_tokens": sum(int(r.get("total_tokens") or 0) for r in results),
        "provider_reported_tokens": sum(int(r.get("provider_reported_tokens") or 0) for r in results),
        "mean_tokens": round(
            statistics.mean([int(r.get("total_tokens") or 0) for r in results]), 2
        )
        if results
        else None,
        "token_usage_basis_distribution": _distribution(
            [str(r.get("token_usage_basis") or "unavailable") for r in results]
        ),
        "cost_calculation_methods": _distribution(
            [str(r.get("cost_calculation_method") or "unspecified") for r in results]
        ),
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

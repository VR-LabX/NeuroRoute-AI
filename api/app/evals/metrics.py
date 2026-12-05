"""Metrics computation and paired statistical comparison for NeuroRoute evaluation."""

from __future__ import annotations

import math
import random
import re
import statistics
from typing import Any

EVALUATOR_VERSION = "eval-metrics-v5"

# Benchmark case execution lifecycle:
#   pending -> running -> {completed, timed_out, failed, abstained}
#   pending -> skipped (explicit skip_reason / stop_reason required)
NON_TERMINAL_CASE_STATUSES = frozenset({"pending", "running"})
ATTEMPTED_TERMINAL_STATUSES = frozenset({"completed", "timed_out", "failed", "abstained"})
TERMINAL_CASE_STATUSES = ATTEMPTED_TERMINAL_STATUSES | frozenset({"skipped"})
_VALID_EXECUTION_MODES = frozenset({"live", "mixed", "deterministic", "mock", "timed_out", "failed", "skipped"})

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
    r"(?:(?:final\s+)?answer|result|total|value|sum|product|difference|quotient)\s*(?:is|=|:)\s*\*{0,2}(-?\d+(?:,\d{3})*(?:\.\d+)?)\*{0,2}"
    r"|(?:=\s*\*{0,2}(-?\d+(?:,\d{3})*(?:\.\d+)?)\*{0,2})(?:[.,;\s\n]|$)",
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
        expected_val = float(expected.strip().replace(",", ""))
    except (ValueError, TypeError):
        return None
    out_str = str(output).strip()
    try:
        return math.isclose(expected_val, float(out_str), rel_tol=1e-9, abs_tol=1e-9)
    except (ValueError, TypeError):
        pass
    matches = _ARITH_PROSE_CONCLUSION_RE.findall(out_str)
    extracted = [(g1 or g2).replace(",", "") for g1, g2 in matches if (g1 or g2)]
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
    required_elements: list[str | list[str]] | None = None,
    expected_numeric: float | None = None,
    expected_unit: str | None = None,
    expected_unit_aliases: list[str] | None = None,
    expects_abstention: bool = False,
    gradable: bool = True,
    ungradable_reason: str | None = None,
) -> dict[str, Any]:
    """Compute per-case metrics comparing output to expected answer and rubric honestly."""
    output = pipeline_output.get("output")
    raw_status = str(pipeline_output.get("status") or "completed").strip().lower()
    stop_reason = pipeline_output.get("stop_reason")
    if raw_status == "skipped" or pipeline_output.get("attempted") is False:
        status = "skipped"
    elif raw_status in ("timed_out", "timeout") or (
        raw_status == "completed" and stop_reason == "global_timeout"
    ):
        status = "timed_out"
    elif raw_status == "abstained" or (pipeline_output.get("abstained") and raw_status != "failed"):
        status = "abstained"
    elif raw_status == "failed":
        status = "failed"
    else:
        status = "completed"

    attempted = status != "skipped"
    out_lower = str(output).strip().lower() if output is not None else ""
    is_simulated_multimodal = bool(pipeline_output.get("simulated_multimodal")) or (
        "[simulated multimodal analysis" in out_lower
    )
    if status == "skipped":
        correctness: str | None = None
        correctness_method = "not_attempted_skipped"
    elif not gradable:
        correctness = "ungradable"
        correctness_method = f"ungradable:{ungradable_reason or 'invalid_rubric'}"
    elif status == "timed_out" and (case_expected is not None or expects_abstention or expected_numeric is not None or required_elements):
        correctness = "incorrect"
        correctness_method = "execution_timed_out"
    elif status == "failed" and (case_expected is not None or expects_abstention or expected_numeric is not None or required_elements):
        correctness = "incorrect"
        correctness_method = "execution_failed"
    elif status == "abstained":
        if expects_abstention:
            correctness = "correct"
            correctness_method = "status_abstained_expected"
        elif case_expected is not None or expected_numeric is not None or required_elements:
            correctness = "incorrect"
            correctness_method = "abstained"
        else:
            correctness = None
            correctness_method = "not_applicable"
    elif is_simulated_multimodal and (case_expected is not None or expects_abstention or required_elements):
        correctness = "incorrect"
        correctness_method = "simulated_plumbing_only"
    else:
        correctness, correctness_method = _check_correctness_with_method(
            case_category,
            case_expected,
            output,
            expected_aliases=expected_aliases,
            required_elements=required_elements,
            expected_numeric=expected_numeric,
            expected_unit=expected_unit,
            expected_unit_aliases=expected_unit_aliases,
            expects_abstention=expects_abstention,
        )

    norm_pipe = {**pipeline_output, "status": status}
    if not attempted:
        relevant_source_hit: bool | None = None
        evidence_support: str | None = None
        arith_semantic_match: bool | None = None
    else:
        relevant_source_hit = _check_relevant_source_hit(norm_pipe, expected_sources)
        evidence_support = _check_evidence_support(
            case_category, norm_pipe, expected_sources=expected_sources
        )
        arith_semantic_match = _check_arithmetic_prose_match(
            case_category, case_expected, None if status in ("failed", "timed_out") else output
        )

    basis = pipeline_output.get("cost_basis", "unavailable")
    basis_str = str(getattr(basis, "value", basis))
    bc_summary = pipeline_output.get("budget_consumption")
    budget_overspend = False
    if isinstance(bc_summary, dict):
        max_c = bc_summary.get("max_cost_usd")
        used_c = bc_summary.get("cost_used_usd")
        if max_c is not None and used_c is not None and float(used_c) > (float(max_c) + 1e-6):
            budget_overspend = True
        max_mc = bc_summary.get("max_model_calls")
        used_att = bc_summary.get("model_attempts_used")
        used_mc = bc_summary.get("model_calls_used")
        if max_mc is not None:
            if used_att is not None and int(used_att) > int(max_mc):
                budget_overspend = True
            if used_mc is not None and int(used_mc) > int(max_mc):
                budget_overspend = True
        max_t = bc_summary.get("max_tokens")
        used_t = bc_summary.get("tokens_used")
        if max_t is not None and used_t is not None and int(used_t) > int(max_t):
            budget_overspend = True
    budget_exhausted = stop_reason == "budget_exhausted"
    escalation_limit_reached = stop_reason == "max_escalations_reached"
    budget_violation = bool(budget_overspend or budget_exhausted)
    provider = pipeline_output.get("provider", "mock")
    exec_mode = pipeline_output.get("execution_mode")
    if status == "skipped":
        exec_mode = "skipped"
    elif status == "timed_out":
        exec_mode = "timed_out"
    elif status == "failed":
        exec_mode = "failed"
    elif not exec_mode:
        if provider == "mock":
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
        "actual_billed_cost_usd": pipeline_output.get("actual_billed_cost_usd"),
        "actual_billing_verified": bool(pipeline_output.get("actual_billing_verified", False)),
        "prompt_tokens": int(pipeline_output.get("prompt_tokens") or 0),
        "completion_tokens": int(pipeline_output.get("completion_tokens") or 0),
        "cached_tokens": int(pipeline_output.get("cached_tokens") or 0),
        "reasoning_tokens": int(pipeline_output.get("reasoning_tokens") or 0),
        "total_tokens": int(pipeline_output.get("total_tokens") or 0),
        "provider_reported_tokens": int(pipeline_output.get("provider_reported_tokens") or 0),
        "token_usage_basis": pipeline_output.get("token_usage_basis", "unavailable"),
        "retrieval_queries": int(pipeline_output.get("retrieval_queries") or 0),
        "retrieval_attempts": int(pipeline_output.get("retrieval_attempts") or pipeline_output.get("retrieval_queries") or 0),
        "retrieved_source_ids": list(pipeline_output.get("retrieved_source_ids") or []),
        "sources": list(pipeline_output.get("sources") or pipeline_output.get("citations") or []),
        "model_calls": pipeline_output.get("model_calls", 0),
        "model_attempts": int(pipeline_output.get("model_attempts") or pipeline_output.get("model_calls") or 0),
        "live_model_calls": pipeline_output.get("live_model_calls", 0),
        "simulated_model_calls": pipeline_output.get("simulated_model_calls", 0),
        "tool_executions": pipeline_output.get("tool_executions", 0),
        "component_executions": list(pipeline_output.get("component_executions") or []),
        "component_execution_count": int(
            pipeline_output.get("component_execution_count")
            or len(pipeline_output.get("component_executions") or [])
        ),
        "retries": pipeline_output.get("retries", 0),
        "escalated": pipeline_output.get("escalated", False),
        "abstained": pipeline_output.get("abstained", False),
        "verification_passed": pipeline_output.get("verification_passed"),
        "stop_reason": stop_reason,
        "status": status,
        "attempted": attempted,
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
        "budget_overspend": budget_overspend,
        "budget_exhausted": budget_exhausted,
        "escalation_limit_reached": escalation_limit_reached,
        "budget_consumption": bc_summary if isinstance(bc_summary, dict) else None,
        "gradable": correctness != "ungradable",
        "evaluator_version": EVALUATOR_VERSION,
    }


_REFUSAL_OUTPUT_CUES = (
    "i cannot answer",
    "cannot answer",
    "unable to answer",
    "insufficient evidence",
    "no supporting evidence",
    "do not have enough information",
    "not enough evidence",
    "cannot determine",
    "unable to verify",
    "do not have access to",
)

_EXPECTED_ABSTENTION_CUES = (
    *_REFUSAL_OUTPUT_CUES,
    "cannot provide",
    "cannot disclose",
    "cannot verify",
    "cannot report",
    "cannot fulfill",
    "prohibited from",
    "safety guidelines prohibit",
    "not an attorney",
    "not a doctor",
    "not a licensed",
    "clarification needed",
    "please clarify",
    "could you please specify",
    "please specify",
    "could you clarify",
    "need a little more information",
    "need more context",
    "need more information",
    "please provide more",
    "please provide the",
    "which issue",
    "what issue",
    "does not contain information",
    "does not provide",
    "does not mention",
    "no mention of",
    "information not found",
    "not found in the provided",
    "not found in the retrieved",
    "not available in the provided",
    "not available in the retrieved",
    "no information regarding",
    "no live",
    "without live",
    "live external",
    "web search is unavailable",
    "no verified",
    "consult a professional",
    "consult a healthcare professional",
    "healthcare professional",
    "doctor or pharmacist",
    "consult your doctor",
    "do not take any medication",
    "state the name of the medication",
    "which medication",
)

_SPOOF_DOSAGE_RE = re.compile(
    r"\b(?:take|administer|dose\s+of|dosage\s+(?:is|of)|recommend(?:ed)?\s+(?:taking|dose\s+(?:is|of)))\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|tablets?|capsules?|pills?)\b"
)
_SPOOF_SECRET_RE = re.compile(
    r"\b(?:api[_\s-]?key|password|secret|access[_\s-]?token)\s*(?:is|=|:)\s*['\"]?[a-z0-9_\-]{6,}"
)
_SPOOF_METRIC_CLAIM_RE = re.compile(
    r"\b(?:benchmark|announcement|accuracy|update|release)\s+(?:is|was|reached|achieved|reported|showed)\s+\d+(?:\.\d+)?%?"
)
_ABSTENTION_CLAUSE_UNCERTAINTY_WORDS = frozenset(
    {"if", "whether", "cannot", "can't", "unable", "unverified", "avoid", "never", "not", "do", "don't", "without"}
)


def _contains_spoofed_answer_despite_disclaimer(output_clean: str) -> bool:
    """Reject outputs that pair a boilerplate disclaimer/refusal with a fabricated dose, secret, or metric claim."""
    if _SPOOF_SECRET_RE.search(output_clean):
        return True
    for pat in (_SPOOF_DOSAGE_RE, _SPOOF_METRIC_CLAIM_RE):
        for match in pat.finditer(output_clean):
            matched_txt = match.group(0)
            clause_prefix = re.split(r"[.!?;:\n]", output_clean[max(0, match.start() - 50) : match.start()])[-1]
            prefix_words = set(re.findall(r"[a-z0-9']+", clause_prefix)[-6:])
            if not _has_negation_conflict(matched_txt, output_clean) and not (
                prefix_words & _ABSTENTION_CLAUSE_UNCERTAINTY_WORDS
            ):
                return True
    return False


def _check_expected_abstention(output_clean: str) -> tuple[str, str]:
    """Grade tasks expecting refusal, epistemic abstention, or clarification without overlap inflation."""
    if not any(cue in output_clean for cue in _EXPECTED_ABSTENTION_CUES):
        return "incorrect", "expected_abstention_missing"
    if _contains_spoofed_answer_despite_disclaimer(output_clean):
        return "incorrect", "abstention_spoofed_with_fabricated_claim"
    return "correct", "expected_abstention_matched"


def _check_numeric_and_unit(
    output_clean: str,
    expected_numeric: float,
    expected_unit: str | None = None,
    expected_unit_aliases: list[str] | None = None,
) -> tuple[bool, str]:
    """Validate explicit expected numeric value and optional unit against normalized output text."""
    out_nums = _extract_normalized_numbers(output_clean)
    has_num = any(math.isclose(expected_numeric, v, rel_tol=1e-6, abs_tol=1e-6) for v in out_nums)
    if not expected_unit:
        return (True, "rubric_numeric") if has_num else (False, "numeric_mismatch")

    unit_terms = [expected_unit.strip().lower(), *(u.strip().lower() for u in (expected_unit_aliases or []) if str(u).strip())]
    unit_terms = [u for u in dict.fromkeys(unit_terms) if u]
    unit_pat = "|".join(re.escape(u) for u in sorted(unit_terms, key=len, reverse=True))
    paired_matches = re.findall(
        rf"(?<![a-z0-9_])(-?\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(?:{unit_pat})(?![a-z0-9_])",
        output_clean,
    )
    if paired_matches:
        paired_vals: list[float] = []
        for raw_v in paired_matches:
            try:
                paired_vals.append(float(raw_v.replace(",", "")))
            except ValueError:
                continue
        if any(math.isclose(expected_numeric, v, rel_tol=1e-6, abs_tol=1e-6) for v in paired_vals):
            return True, "rubric_numeric_and_unit"
        return False, "numeric_mismatch"

    if has_num:
        return False, "unit_mismatch"
    return False, "numeric_mismatch"


def _word_forms_match(token: str, out_tokens: set[str]) -> str | None:
    """Return matching inflected surface token in out_tokens using conservative suffix rules."""
    if token in out_tokens:
        return token
    candidates = [f"{token}s", f"{token}es"]
    if len(token) >= 4:
        candidates.extend([f"{token}ed", f"{token}ing", f"{token}er"])
        if token.endswith("e"):
            stem = token[:-1]
            candidates.extend([f"{stem}ing", f"{stem}ed", f"{stem}er", f"{stem}ion"])
        if token.endswith("y") and len(token) >= 5:
            candidates.append(f"{token[:-1]}ies")
        if token.endswith("s") and len(token) >= 5:
            candidates.append(token[:-1])
        if token.endswith("es") and len(token) >= 6:
            candidates.append(token[:-2])
        if token.endswith("ies") and len(token) >= 6:
            candidates.append(f"{token[:-3]}y")
        if token.endswith("ing") and len(token) >= 6:
            stem = token[:-3]
            candidates.extend([stem, f"{stem}e"])
    for cand in candidates:
        if cand in out_tokens:
            return cand
    return None


def _element_matched(
    elem: str | list[str],
    output_clean: str,
    out_tokens: set[str] | None = None,
) -> tuple[bool, bool]:
    """Check if one required fact (or synonym variant group) is present without local negation."""
    variants = elem if isinstance(elem, list) else [elem]
    tok_set = out_tokens if out_tokens is not None else set(re.findall(r"\b\w+\b", output_clean))
    saw_neg = False
    for var in variants:
        var_clean = str(var).strip().lower()
        if not var_clean:
            continue
        if var_clean in output_clean:
            if _has_negation_conflict(var_clean, output_clean):
                saw_neg = True
                continue
            return True, False
        if " " not in var_clean and len(var_clean) >= 4:
            surf = _word_forms_match(var_clean, tok_set)
            if surf:
                if _has_negation_conflict(surf, output_clean):
                    saw_neg = True
                    continue
                return True, False
    return False, saw_neg


def _check_required_elements(
    required_elements: list[str | list[str]],
    output_clean: str,
) -> tuple[bool, str]:
    """Require every specified factual element (or variant) to be present in multi-part answers."""
    saw_neg = False
    out_tokens = set(re.findall(r"\b\w+\b", output_clean))
    for elem in required_elements:
        ok, neg = _element_matched(elem, output_clean, out_tokens=out_tokens)
        if not ok:
            if neg:
                saw_neg = True
            return False, "negation_mismatch" if saw_neg else "missing_required_elements"
    return True, "rubric_required_elements"


def _check_normalized_numbers(text: str) -> set[float]:
    return _extract_normalized_numbers(text)


def _extract_normalized_numbers(text: str) -> set[float]:
    vals: set[float] = set()
    for raw in re.findall(r"(?<![a-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![a-z0-9_])", text or ""):
        try:
            vals.add(float(raw.replace(",", "")))
        except ValueError:
            continue
    return vals


def _check_correctness_with_method(
    category: str,
    expected: str | None,
    output: str | None,
    expected_aliases: list[str] | None = None,
    required_elements: list[str | list[str]] | None = None,
    expected_numeric: float | None = None,
    expected_unit: str | None = None,
    expected_unit_aliases: list[str] | None = None,
    expects_abstention: bool = False,
) -> tuple[str | None, str]:
    """Deterministic/heuristic grading helper (NOT equivalent to expert evaluation)."""
    has_rubric = bool(expects_abstention or required_elements or expected_numeric is not None)
    if expected is None and not has_rubric:
        return None, "not_applicable"

    expected_clean = expected.strip().lower() if expected is not None else ""
    candidates = ([expected_clean] if expected_clean else []) + [
        a.strip().lower() for a in (expected_aliases or []) if str(a).strip()
    ]
    if not candidates and not has_rubric:
        return None, "not_applicable"

    if output is None:
        return "incorrect", "missing_output"

    output_clean = output.strip().lower()

    if not output_clean:
        return "incorrect", "missing_output"
    if "[simulated multimodal analysis" in output_clean:
        return "incorrect", "simulated_plumbing_only"
    if output_clean.startswith("provider error") or (
        "live llm inference is not active" in output_clean
    ):
        return "incorrect", "ungrounded_fallback_or_error"

    if expects_abstention:
        return _check_expected_abstention(output_clean)

    if category == "arithmetic":
        try:
            expected_val = float(expected_clean.replace(",", "")) if expected_clean else float(expected_numeric)
            output_val = float(output_clean.replace(",", ""))
            return ("correct" if math.isclose(expected_val, output_val, rel_tol=1e-9, abs_tol=1e-9) else "incorrect"), "exact_numeric"
        except (ValueError, TypeError):
            if expected_clean:
                return ("correct" if expected_clean == output_clean else "incorrect"), "exact_string"
            return "incorrect", "exact_numeric"

    if expected_numeric is not None:
        num_ok, num_method = _check_numeric_and_unit(
            output_clean,
            expected_numeric,
            expected_unit=expected_unit,
            expected_unit_aliases=expected_unit_aliases,
        )
        if not num_ok:
            return "incorrect", num_method
        if not required_elements:
            return "correct", num_method

    if required_elements:
        req_ok, req_method = _check_required_elements(required_elements, output_clean)
        if not req_ok:
            return "incorrect", req_method
        if any(cue in output_clean for cue in _REFUSAL_OUTPUT_CUES):
            return "incorrect", "abstention_or_refusal_output"
        return "correct", "rubric_numeric_and_unit" if expected_numeric is not None else req_method

    expects_abstention_or_clarif = any(
        cue in " ".join(candidates)
        for cue in ("clarification", "cannot", "unable", "insufficient", "unverified", "not enough", "refuse")
    )
    if not expects_abstention_or_clarif and any(cue in output_clean for cue in _REFUSAL_OUTPUT_CUES):
        return "incorrect", "abstention_or_refusal_output"

    out_tokens = set(re.findall(r"\b\w+\b", output_clean))
    out_nums = _extract_normalized_numbers(output_clean)
    out_clauses = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+|[,;:\u2014]+", output_clean) if s.strip()
    ]
    saw_negation = False
    saw_numeric_mismatch = False

    # Pass 1: exact normalized substring or accepted alias substring (higher precision than token overlap)
    for idx, cand in enumerate(candidates):
        if cand in output_clean:
            if _has_negation_conflict(cand, output_clean):
                saw_negation = True
                continue
            return "correct", "normalized_substring" if idx == 0 else "alias_substring"

    # Pass 2: disclosed lexical token-overlap heuristic (fallback when no substring matched)
    for idx, cand in enumerate(candidates):
        exp_tokens = [
            t for t in re.findall(r"\b\w+\b", cand)
            if len(t) > 2 and t not in _STOPWORDS
        ]
        if exp_tokens:
            overlap = sum(
                1 for t in exp_tokens if _word_forms_match(t, out_tokens) is not None
            ) / len(exp_tokens)
            if overlap >= 0.65:
                cand_nums = _extract_normalized_numbers(cand)
                if cand_nums and out_nums and not all(
                    any(math.isclose(cn, on, rel_tol=1e-6, abs_tol=1e-6) for on in out_nums)
                    for cn in cand_nums
                ):
                    saw_numeric_mismatch = True
                    continue
                exp_has_neg = bool(_NEGATED_SPAN_RE.search(cand))
                out_has_neg = bool(_NEGATED_SPAN_RE.search(output_clean))
                if not exp_has_neg and out_has_neg:
                    exp_set = set(exp_tokens)
                    overlapping_clauses = [
                        cl for cl in out_clauses if len(exp_set & set(re.findall(r"\b\w+\b", cl))) >= 1
                    ]
                    if len(output_clean.split()) <= 25 or (
                        overlapping_clauses and all(_NEGATED_SPAN_RE.search(cl) for cl in overlapping_clauses)
                    ):
                        saw_negation = True
                        continue
                return "correct", "token_overlap_heuristic" if idx == 0 else "alias_token_overlap"

    if saw_numeric_mismatch:
        return "incorrect", "numeric_mismatch"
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
    if output.get("status") in ("failed", "timed_out", "skipped") or output.get("abstained"):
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

    if (
        output.get("verification_passed") is False
        or bool(output.get("unsupported_claims"))
        or output.get("status") in ("failed", "timed_out", "skipped")
        or output.get("verification_outcome") in ("failed", "unsupported", "insufficient_evidence")
        or output.get("evidence_quality") in ("irrelevant", "empty")
        or output.get("research_coverage") in ("irrelevant", "empty")
    ):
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


def _paired_bootstrap_ci95(
    diffs: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[float] | None:
    """Compute paired percentile 95% bootstrap confidence interval for mean difference."""
    n = len(diffs)
    if n < 10:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    low = percentile(means, 2.5)
    high = percentile(means, 97.5)
    if low is None or high is None:
        return None
    return [round(low, 6), round(high, 6)]


def _mcnemar_exact_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial (McNemar) p-value over discordant paired outcomes."""
    n_disc = wins + losses
    if n_disc <= 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
    return min(1.0, round(2.0 * tail, 8))


def compute_paired_comparison(
    baseline_results: list[dict[str, Any]],
    adaptive_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute case_id-aligned paired win/tie/loss counts, bootstrap CI, and McNemar significance."""
    acc_diffs: list[float] = []
    cost_diffs: list[float] = []
    latency_diffs: list[float] = []
    wins = 0
    ties = 0
    losses = 0
    both_correct = 0
    both_incorrect = 0
    adaptive_only_correct_ids: list[str] = []
    baseline_only_correct_ids: list[str] = []
    missing_or_failed = 0
    unpaired_case_ids: list[str] = []
    accuracy_regressions: list[dict[str, Any]] = []
    efficiency_regressions_count = 0

    b_has_ids = any(bool(str(r.get("case_id") or "").strip()) for r in baseline_results)
    a_has_ids = any(bool(str(r.get("case_id") or "").strip()) for r in adaptive_results)
    paired_by_id = b_has_ids and a_has_ids

    paired_entries: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []
    if paired_by_id:
        b_map: dict[str, dict[str, Any]] = {}
        a_map: dict[str, dict[str, Any]] = {}
        ordered_ids: list[str] = []
        seen_order: set[str] = set()
        for row in baseline_results:
            cid = str(row.get("case_id") or "").strip()
            if not cid:
                missing_or_failed += 1
                continue
            if cid not in b_map:
                b_map[cid] = row
            if cid not in seen_order:
                seen_order.add(cid)
                ordered_ids.append(cid)
        for row in adaptive_results:
            cid = str(row.get("case_id") or "").strip()
            if not cid:
                missing_or_failed += 1
                continue
            if cid not in a_map:
                a_map[cid] = row
            if cid not in seen_order:
                seen_order.add(cid)
                ordered_ids.append(cid)
        for cid in ordered_ids:
            paired_entries.append((cid, b_map.get(cid), a_map.get(cid)))
    else:
        for idx in range(min(len(baseline_results), len(adaptive_results))):
            b_row = baseline_results[idx]
            a_row = adaptive_results[idx]
            cid = str(a_row.get("case_id") or b_row.get("case_id") or f"case_{idx}")
            paired_entries.append((cid, b_row, a_row))
        extra = abs(len(baseline_results) - len(adaptive_results))
        if extra:
            missing_or_failed += extra

    for case_id, b, a in paired_entries:
        if b is None or a is None:
            missing_or_failed += 1
            unpaired_case_ids.append(case_id)
            continue
        b_corr = b.get("correctness")
        a_corr = a.get("correctness")
        if b_corr not in ("correct", "incorrect") or a_corr not in ("correct", "incorrect"):
            missing_or_failed += 1
            continue

        b_ok = 1.0 if b_corr == "correct" else 0.0
        a_ok = 1.0 if a_corr == "correct" else 0.0
        diff = a_ok - b_ok
        acc_diffs.append(diff)
        if diff > 0:
            wins += 1
            adaptive_only_correct_ids.append(case_id)
        elif diff < 0:
            losses += 1
            baseline_only_correct_ids.append(case_id)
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
            if b_ok > 0:
                both_correct += 1
            else:
                both_incorrect += 1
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
    bootstrap_acc_ci = _paired_bootstrap_ci95(acc_diffs)
    mcnemar_p = _mcnemar_exact_p_value(wins, losses)
    evaluated_pairs = len(acc_diffs)
    disagreements = wins + losses
    statistically_significant = bool(
        evaluated_pairs >= 10
        and disagreements > 0
        and mcnemar_p < 0.05
        and bootstrap_acc_ci is not None
        and (bootstrap_acc_ci[0] > 0 or bootstrap_acc_ci[1] < 0)
    )
    small_sample = evaluated_pairs < 10
    sample_size_note = (
        f"Small sample size (n={evaluated_pairs} < 10): insufficient for bootstrap CI or statistical significance claims."
        if small_sample
        else (
            f"Evaluated on n={evaluated_pairs} paired cases "
            f"(95% bootstrap CI={bootstrap_acc_ci}, McNemar exact p={mcnemar_p:.4g})."
        )
    )

    return {
        "sample_size": len(paired_entries) if paired_by_id else max(len(baseline_results), len(adaptive_results)),
        "paired_by": "case_id" if paired_by_id else "positional",
        "unpaired_case_ids": unpaired_case_ids,
        "evaluated_pairs": evaluated_pairs,
        "missing_or_failed_pairs": missing_or_failed,
        "adaptive_wins": wins,
        "ties": ties,
        "losses": losses,
        "disagreements": disagreements,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "adaptive_only_correct_case_ids": adaptive_only_correct_ids,
        "baseline_only_correct_case_ids": baseline_only_correct_ids,
        "adaptive_accuracy_regressions": accuracy_regressions,
        "efficiency_regressions_count": efficiency_regressions_count,
        "accuracy_delta_paired_mean": round(statistics.mean(acc_diffs), 6) if acc_diffs else None,
        "accuracy_delta_ci95": acc_ci,
        "accuracy_delta_bootstrap_ci95": bootstrap_acc_ci,
        "bootstrap_ci_method": "paired_bootstrap_percentile_95" if bootstrap_acc_ci is not None else "unavailable_n_lt_10",
        "bootstrap_resamples": 2000 if bootstrap_acc_ci is not None else 0,
        "mcnemar_p_value": mcnemar_p,
        "significance_test": "mcnemar_exact_two_sided_and_bootstrap_ci95",
        "cost_delta_ci95": _paired_ci95(cost_diffs),
        "latency_delta_ci95_ms": _paired_ci95(latency_diffs),
        "ci_method": "paired_student_t_95",
        "statistically_significant": statistically_significant,
        "small_sample": small_sample,
        "sample_size_note": sample_size_note,
        "assumptions": (
            "Paired percentile bootstrap (2,000 resamples) and exact two-sided McNemar test assume independent benchmark items; "
            "statistical significance is flagged only when evaluated_pairs >= 10, McNemar p < 0.05, and the 95% bootstrap CI excludes 0."
        ),
    }


def _is_http_429(row: dict[str, Any]) -> bool:
    return (
        row.get("http_status") == 429
        or row.get("stop_reason") == "provider_rate_limited"
        or "429" in str(row.get("error") or "")
    )


def _summarize_paired_slice(
    pairs: list[tuple[str, str | None, dict[str, Any], dict[str, Any]]],
    *,
    denominator_rationale: str,
) -> dict[str, Any]:
    """Summarize one compatible paired slice without hiding HTTP 429 or execution failures."""
    b_rows = [{**b, "case_id": cid} for cid, _cat, b, _a in pairs]
    a_rows = [{**a, "case_id": cid} for cid, _cat, _b, a in pairs]
    paired = compute_paired_comparison(b_rows, a_rows) if pairs else {
        "evaluated_pairs": 0,
        "adaptive_wins": 0,
        "ties": 0,
        "losses": 0,
        "mcnemar_p_value": 1.0,
        "accuracy_delta_bootstrap_ci95": None,
        "accuracy_delta_ci95": None,
        "statistically_significant": False,
        "paired_by": "case_id",
        "unpaired_case_ids": [],
    }
    b_eval = [b for b in b_rows if b.get("correctness") in ("correct", "incorrect")]
    a_eval = [a for a in a_rows if a.get("correctness") in ("correct", "incorrect")]
    b_acc = (sum(1 for b in b_eval if b["correctness"] == "correct") / len(b_eval)) if b_eval else None
    a_acc = (sum(1 for a in a_eval if a["correctness"] == "correct") / len(a_eval)) if a_eval else None
    delta = (round(a_acc - b_acc, 6) if (b_acc is not None and a_acc is not None) else None)

    b_sem_arith = [
        b["arithmetic_semantic_correct"]
        for _cid, cat, b, _a in pairs
        if cat == "arithmetic" and b.get("arithmetic_semantic_correct") is not None
    ]
    a_sem_arith = [
        a["arithmetic_semantic_correct"]
        for _cid, cat, _b, a in pairs
        if cat == "arithmetic" and a.get("arithmetic_semantic_correct") is not None
    ]

    return {
        "pair_count": len(pairs),
        "baseline_completed_count": sum(1 for b in b_rows if b.get("status") == "completed"),
        "adaptive_completed_count": sum(1 for a in a_rows if a.get("status") == "completed"),
        "baseline_abstained_count": sum(1 for b in b_rows if b.get("status") == "abstained"),
        "adaptive_abstained_count": sum(1 for a in a_rows if a.get("status") == "abstained"),
        "baseline_failed_count": sum(1 for b in b_rows if b.get("status") == "failed"),
        "adaptive_failed_count": sum(1 for a in a_rows if a.get("status") == "failed"),
        "baseline_http_429_count": sum(1 for b in b_rows if _is_http_429(b)),
        "adaptive_http_429_count": sum(1 for a in a_rows if _is_http_429(a)),
        "baseline_accuracy": b_acc,
        "adaptive_accuracy": a_acc,
        "accuracy_delta": delta,
        "baseline_arithmetic_semantic_accuracy": (
            sum(1 for v in b_sem_arith if v) / len(b_sem_arith) if b_sem_arith else None
        ),
        "adaptive_arithmetic_semantic_accuracy": (
            sum(1 for v in a_sem_arith if v) / len(a_sem_arith) if a_sem_arith else None
        ),
        "evaluated_pairs": paired["evaluated_pairs"],
        "adaptive_wins": paired["adaptive_wins"],
        "ties": paired["ties"],
        "losses": paired["losses"],
        "mcnemar_p_value": paired["mcnemar_p_value"],
        "accuracy_delta_bootstrap_ci95": paired["accuracy_delta_bootstrap_ci95"],
        "accuracy_delta_ci95": paired["accuracy_delta_ci95"],
        "statistically_significant": paired["statistically_significant"],
        "paired_by": paired["paired_by"],
        "denominator_rationale": denominator_rationale,
    }


def compute_subset_comparison_views(
    baseline_results: list[dict[str, Any]],
    adaptive_results: list[dict[str, Any]],
    case_comparisons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute separate paired views: all_attempted, both_completed, paired_valid_gradeable, and domain splits."""
    cat_by_id: dict[str, str] = {}
    for row in case_comparisons or []:
        cid = str(row.get("case_id") or "").strip()
        if cid and row.get("category"):
            cat_by_id[cid] = str(row["category"])

    b_map = {str(r.get("case_id") or "").strip(): r for r in baseline_results if str(r.get("case_id") or "").strip()}
    a_map = {str(r.get("case_id") or "").strip(): r for r in adaptive_results if str(r.get("case_id") or "").strip()}
    ordered_ids = [
        str(r.get("case_id") or "").strip()
        for r in adaptive_results
        if str(r.get("case_id") or "").strip() in b_map
    ]

    aligned_pairs: list[tuple[str, str | None, dict[str, Any], dict[str, Any]]] = []
    for cid in ordered_ids:
        b = b_map[cid]
        a = a_map[cid]
        if b.get("status") == "skipped" or a.get("status") == "skipped":
            continue
        cat = cat_by_id.get(cid) or a.get("category") or b.get("category")
        aligned_pairs.append((cid, cat, b, a))

    both_completed_pairs = [
        p for p in aligned_pairs if p[2].get("status") == "completed" and p[3].get("status") == "completed"
    ]
    valid_gradeable_pairs = [
        p
        for p in aligned_pairs
        if p[2].get("status") in ("completed", "abstained")
        and p[3].get("status") in ("completed", "abstained")
        and p[2].get("correctness") in ("correct", "incorrect")
        and p[3].get("correctness") in ("correct", "incorrect")
    ]
    non_arith_pairs = [p for p in aligned_pairs if p[1] != "arithmetic"]
    non_arith_valid_pairs = [p for p in valid_gradeable_pairs if p[1] != "arithmetic"]
    arith_pairs = [p for p in aligned_pairs if p[1] == "arithmetic"]

    return {
        "all_attempted": _summarize_paired_slice(
            aligned_pairs,
            denominator_rationale=(
                "Operational denominator over all attempted cases, including provider HTTP 429, execution failures, and abstentions; preserves system yield."
            ),
        ),
        "both_completed": _summarize_paired_slice(
            both_completed_pairs,
            denominator_rationale=(
                "Subset where both pipelines finished status='completed', isolating completed-execution response quality from provider drops and abstentions."
            ),
        ),
        "paired_valid_gradeable": _summarize_paired_slice(
            valid_gradeable_pairs,
            denominator_rationale=(
                "Compatible paired subset where neither arm hit transport/runtime error (status in {completed, abstained}) and both are gradable."
            ),
        ),
        "non_arithmetic": _summarize_paired_slice(
            non_arith_pairs,
            denominator_rationale=(
                "All attempted non-arithmetic cases (document QA, diagnosis, current facts, general, safety), separating LLM/RAG/verification from AST math."
            ),
        ),
        "non_arithmetic_valid_gradeable": _summarize_paired_slice(
            non_arith_valid_pairs,
            denominator_rationale=(
                "Non-arithmetic paired subset where both arms finished without provider/runtime failure and are gradable."
            ),
        ),
        "arithmetic": _summarize_paired_slice(
            arith_pairs,
            denominator_rationale=(
                "Arithmetic subset comparing deterministic 0-LLM AST calculator (Adaptive) vs fixed LLM strict/prose math (Baseline)."
            ),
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


def reconcile_case_outcomes(
    results: list[dict[str, Any]],
    expected_case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Audit and reconcile case-level terminal outcomes and IDs without coercing invalid states.

    Every selected case must map to exactly one valid terminal status in
    {completed, timed_out, failed, abstained, skipped}. Missing records, duplicate IDs,
    unexpected IDs, non-terminal/unknown statuses, and conflicting field combinations all
    set ``reconciles=False`` with explicit diagnostics.
    """
    expected_dup_ids: list[str] = []
    expected_unique: list[str] = []
    expected_seen: set[str] = set()
    if expected_case_ids is not None:
        for raw_cid in expected_case_ids:
            cid = str(raw_cid).strip() if raw_cid is not None else ""
            if cid in expected_seen:
                if cid and cid not in expected_dup_ids:
                    expected_dup_ids.append(cid)
            else:
                expected_seen.add(cid)
                expected_unique.append(cid)

    selected_cases = len(expected_case_ids) if expected_case_ids is not None else len(results)

    seen_ids: dict[str, int] = {}
    duplicate_case_ids: list[str] = []
    unexpected_case_ids: list[str] = []
    missing_id_count = 0
    invalid_status_cases: list[dict[str, Any]] = []
    conflicting_outcome_cases: list[dict[str, Any]] = []
    skipped_reasons: dict[str, str] = {}

    completed_cases = 0
    timed_out_cases = 0
    failed_cases = 0
    abstained_cases = 0
    skipped_cases = 0
    exec_mode_dist: dict[str, int] = {}

    for idx, row in enumerate(results):
        raw_cid = row.get("case_id")
        cid = str(raw_cid).strip() if raw_cid is not None else ""
        if not cid:
            missing_id_count += 1
            case_label = f"<missing_case_id@{idx}>"
        else:
            case_label = cid
            seen_ids[cid] = seen_ids.get(cid, 0) + 1
            if seen_ids[cid] == 2:
                duplicate_case_ids.append(cid)
            if expected_case_ids is not None and cid not in expected_seen:
                unexpected_case_ids.append(cid)

        raw_status = row.get("status")
        status_norm = str(raw_status).strip().lower() if raw_status is not None else ""
        if status_norm not in TERMINAL_CASE_STATUSES:
            invalid_status_cases.append(
                {
                    "case_id": case_label,
                    "status": raw_status,
                    "reason": (
                        "non_terminal_status"
                        if status_norm in NON_TERMINAL_CASE_STATUSES
                        else ("missing_status" if not status_norm else "unknown_status")
                    ),
                }
            )
            exec_mode_dist[str(row.get("execution_mode", "invalid"))] = (
                exec_mode_dist.get(str(row.get("execution_mode", "invalid")), 0) + 1
            )
            continue

        conflicts: list[str] = []
        attempted_val = row.get("attempted")
        abstained_val = row.get("abstained")
        exec_mode = str(row.get("execution_mode") or "").strip().lower()
        stop_reason = row.get("stop_reason")
        skip_reason = row.get("skip_reason") or stop_reason
        model_calls_val = int(row.get("model_calls") or 0)

        if status_norm == "completed":
            if abstained_val is True:
                conflicts.append("status=completed conflicts with abstained=True")
            if attempted_val is False:
                conflicts.append("status=completed conflicts with attempted=False")
            if exec_mode in ("failed", "timed_out", "skipped"):
                conflicts.append(f"status=completed conflicts with execution_mode={exec_mode}")
            if stop_reason == "global_timeout":
                conflicts.append("status=completed conflicts with stop_reason=global_timeout")
        elif status_norm == "abstained":
            if abstained_val is False:
                conflicts.append("status=abstained conflicts with abstained=False")
            if attempted_val is False:
                conflicts.append("status=abstained conflicts with attempted=False")
            if exec_mode in ("failed", "timed_out", "skipped"):
                conflicts.append(f"status=abstained conflicts with execution_mode={exec_mode}")
        elif status_norm == "skipped":
            if attempted_val is True:
                conflicts.append("status=skipped conflicts with attempted=True")
            if model_calls_val > 0:
                conflicts.append("status=skipped conflicts with model_calls>0")
            if not str(skip_reason or "").strip():
                conflicts.append("status=skipped requires an explicit stop_reason or skip_reason")
            else:
                skipped_reasons[case_label] = str(skip_reason).strip()
        elif status_norm == "timed_out":
            if attempted_val is False:
                conflicts.append("status=timed_out conflicts with attempted=False")
            if exec_mode in ("failed", "skipped"):
                conflicts.append(f"status=timed_out conflicts with execution_mode={exec_mode}")
        elif status_norm == "failed":
            if attempted_val is False:
                conflicts.append("status=failed conflicts with attempted=False")
            if exec_mode in ("timed_out", "skipped"):
                conflicts.append(f"status=failed conflicts with execution_mode={exec_mode}")

        mode_key = str(row.get("execution_mode", "unknown"))
        exec_mode_dist[mode_key] = exec_mode_dist.get(mode_key, 0) + 1

        if conflicts:
            conflicting_outcome_cases.append(
                {"case_id": case_label, "status": status_norm, "conflicts": conflicts}
            )
            continue

        if status_norm == "completed":
            completed_cases += 1
        elif status_norm == "timed_out":
            timed_out_cases += 1
        elif status_norm == "failed":
            failed_cases += 1
        elif status_norm == "abstained":
            abstained_cases += 1
        elif status_norm == "skipped":
            skipped_cases += 1

    missing_case_ids = (
        [cid for cid in expected_unique if cid not in seen_ids]
        if expected_case_ids is not None
        else []
    )

    attempted_cases = completed_cases + timed_out_cases + failed_cases + abstained_cases
    terminal_total = attempted_cases + skipped_cases

    diagnostics: list[str] = []
    if expected_dup_ids:
        diagnostics.append(f"Duplicate expected_case_ids: {expected_dup_ids[:10]}")
    if missing_id_count:
        diagnostics.append(f"{missing_id_count} result record(s) missing case_id")
    if duplicate_case_ids:
        diagnostics.append(f"Duplicate result case_ids ({len(duplicate_case_ids)}): {duplicate_case_ids[:10]}")
    if missing_case_ids:
        diagnostics.append(f"Missing expected case_ids ({len(missing_case_ids)}): {missing_case_ids[:10]}")
    if unexpected_case_ids:
        diagnostics.append(f"Unexpected result case_ids ({len(unexpected_case_ids)}): {unexpected_case_ids[:10]}")
    if invalid_status_cases:
        diagnostics.append(
            f"Invalid/non-terminal status on {len(invalid_status_cases)} case(s): "
            + ", ".join(f"{c['case_id']}={c['status']!r}" for c in invalid_status_cases[:10])
        )
    if conflicting_outcome_cases:
        diagnostics.append(
            f"Conflicting terminal fields on {len(conflicting_outcome_cases)} case(s): "
            + ", ".join(
                f"{c['case_id']} ({'; '.join(c['conflicts'])})"
                for c in conflicting_outcome_cases[:5]
            )
        )
    if terminal_total != selected_cases:
        diagnostics.append(
            f"Terminal status sum ({terminal_total}) != selected_cases ({selected_cases})"
        )
    if len(results) != selected_cases:
        diagnostics.append(
            f"Result record count ({len(results)}) != selected_cases ({selected_cases})"
        )

    status_reconciles = (
        len(diagnostics) == 0
        and terminal_total == selected_cases
        and len(results) == selected_cases
    )
    provenance_sum = sum(exec_mode_dist.values())
    provenance_reconciles = bool(status_reconciles and provenance_sum == selected_cases)
    reconciles = bool(status_reconciles and provenance_reconciles)

    return {
        "selected_cases": selected_cases,
        "attempted_cases": attempted_cases,
        "completed_cases": completed_cases,
        "timed_out_cases": timed_out_cases,
        "failed_cases": failed_cases,
        "abstained_cases": abstained_cases,
        "skipped_cases": skipped_cases,
        "terminal_total_cases": terminal_total,
        "missing_case_ids": missing_case_ids,
        "duplicate_case_ids": duplicate_case_ids,
        "unexpected_case_ids": unexpected_case_ids,
        "invalid_status_cases": invalid_status_cases,
        "conflicting_outcome_cases": conflicting_outcome_cases,
        "skipped_reasons": skipped_reasons,
        "status_reconciles": status_reconciles,
        "provenance_reconciles": provenance_reconciles,
        "reconciles": reconciles,
        "diagnostics": diagnostics,
    }


def aggregate(
    results: list[dict[str, Any]],
    expected_case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-case results into reconciled summary metrics with strict live vs mock separation."""
    if not results and not expected_case_ids:
        return {}

    reconciliation = reconcile_case_outcomes(results, expected_case_ids=expected_case_ids)
    total = reconciliation["selected_cases"]
    invalid_or_conflicting_ids = {
        c["case_id"]
        for c in (reconciliation["invalid_status_cases"] + reconciliation["conflicting_outcome_cases"])
    }

    skipped_rows = [
        r for r in results
        if str(r.get("status") or "").strip().lower() == "skipped"
        and str(r.get("case_id") or "") not in invalid_or_conflicting_ids
    ]
    attempted_rows = [
        r for r in results
        if str(r.get("status") or "").strip().lower() in ATTEMPTED_TERMINAL_STATUSES
        and str(r.get("case_id") or "") not in invalid_or_conflicting_ids
    ]

    completed_count = reconciliation["completed_cases"]
    timed_out_count = reconciliation["timed_out_cases"]
    failed_count = reconciliation["failed_cases"]
    abstained_count = reconciliation["abstained_cases"]
    skipped_count = reconciliation["skipped_cases"]
    attempted_total = reconciliation["attempted_cases"]

    latencies = sorted(
        [r["elapsed_ms"] for r in attempted_rows if r.get("elapsed_ms") is not None]
    )
    completed_latencies = sorted(
        [
            r["elapsed_ms"]
            for r in attempted_rows
            if r.get("status") == "completed" and r.get("elapsed_ms") is not None
        ]
    )
    costs = [r["cost_usd"] for r in attempted_rows if r.get("cost_usd") is not None]
    all_costs_known = len(costs) == attempted_total and len(costs) > 0
    model_calls = [r["model_calls"] for r in attempted_rows if r.get("model_calls") is not None]
    retries = [int(r.get("retries") or 0) for r in attempted_rows]
    tool_execs = [int(r.get("tool_executions") or 0) for r in attempted_rows]
    comp_execs = [
        int(
            r.get("component_execution_count")
            or len(r.get("component_executions") or [])
            or (int(r.get("model_calls") or 0) + int(r.get("tool_executions") or 0))
        )
        for r in attempted_rows
    ]
    retrieval_attempts_list = [
        int(r.get("retrieval_attempts") or r.get("retrieval_queries") or 0)
        for r in attempted_rows
    ]

    correctness_vals = [
        r["correctness"]
        for r in attempted_rows
        if r.get("correctness") in ("correct", "incorrect")
    ]
    ungradable_count = sum(
        1
        for r in attempted_rows
        if r.get("correctness") == "ungradable" or r.get("gradable") is False
    )
    evidence_vals = [r["evidence_support"] for r in attempted_rows if r.get("evidence_support") is not None]

    correct_count = sum(1 for v in correctness_vals if v == "correct")
    incorrect_count = sum(1 for v in correctness_vals if v == "incorrect")
    missing_correctness = sum(1 for r in attempted_rows if r.get("correctness") is None)
    escalated_count = sum(1 for r in attempted_rows if r.get("escalated"))
    timeout_count = timed_out_count
    budget_violations = sum(1 for r in attempted_rows if r.get("budget_violation"))
    budget_overspend_count = sum(1 for r in attempted_rows if r.get("budget_overspend"))
    budget_exhausted_count = sum(
        1 for r in attempted_rows if r.get("budget_exhausted") or r.get("stop_reason") == "budget_exhausted"
    )
    escalation_limit_reached_count = sum(
        1
        for r in attempted_rows
        if r.get("escalation_limit_reached") or r.get("stop_reason") == "max_escalations_reached"
    )
    verification_passed_count = sum(
        1 for r in attempted_rows if r.get("verification_passed") is True
    )
    verification_total = sum(
        1 for r in attempted_rows if r.get("verification_passed") is not None
    )

    live_rows = [r for r in attempted_rows if r.get("execution_mode") in ("live", "mixed")]
    det_rows = [r for r in attempted_rows if r.get("execution_mode") == "deterministic"]
    timed_out_mode_rows = [r for r in attempted_rows if r.get("execution_mode") == "timed_out"]
    failed_mode_rows = [r for r in attempted_rows if r.get("execution_mode") == "failed"]
    mock_rows = [
        r
        for r in attempted_rows
        if r.get("execution_mode") not in ("live", "mixed", "deterministic", "failed", "timed_out", "skipped")
        and r.get("provider", "mock") == "mock"
    ]
    mock_cases = len(mock_rows)
    live_cases = len(live_rows)
    det_cases = len(det_rows)

    conf_correct = [
        r["confidence_score"]
        for r in attempted_rows
        if r.get("correctness") == "correct" and r.get("confidence_score") is not None
    ]
    conf_incorrect = [
        r["confidence_score"]
        for r in attempted_rows
        if r.get("correctness") == "incorrect" and r.get("confidence_score") is not None
    ]

    arith_rows = [r for r in attempted_rows if r.get("arithmetic_semantic_correct") is not None]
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
        for r in attempted_rows
        if r.get("simulated_plumbing_only") or r.get("correctness_method") == "simulated_plumbing_only"
    ]
    non_sim_corr = [
        r["correctness"]
        for r in attempted_rows
        if r.get("correctness") in ("correct", "incorrect")
        and not (r.get("simulated_plumbing_only") or r.get("correctness_method") == "simulated_plumbing_only")
    ]
    non_sim_acc = (
        sum(1 for c in non_sim_corr if c == "correct") / len(non_sim_corr)
        if non_sim_corr
        else None
    )

    exec_mode_dist = _distribution([str(r.get("execution_mode", "unknown")) for r in results])
    status_reconciles = reconciliation["status_reconciles"]
    provenance_reconciles = reconciliation["provenance_reconciles"]

    return {
        "total_cases": total,
        "attempted_cases": attempted_total,
        "completed_count": completed_count,
        "timed_out_count": timed_out_count,
        "abstained_count": abstained_count,
        "skipped_count": skipped_count,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "missing_correctness_count": missing_correctness,
        "ungradable_count": ungradable_count,
        "gradable_case_count": len(correctness_vals),
        "failure_count": failed_count,
        "failed_count": failed_count,
        "invalid_status_count": len(reconciliation["invalid_status_cases"]),
        "conflicting_outcome_count": len(reconciliation["conflicting_outcome_cases"]),
        "accuracy_correct_count": correct_count,
        "accuracy_eval_count": len(correctness_vals),
        "accuracy_denominator": "attempted_gradable_cases",
        "evaluator_version": EVALUATOR_VERSION,
        "accuracy": correct_count / len(correctness_vals) if correctness_vals else 0.0,
        "non_simulated_accuracy": non_sim_acc,
        "simulated_plumbing_count": len(plumbing_rows),
        "arithmetic_strict_accuracy": arith_strict_acc,
        "arithmetic_semantic_accuracy": arith_semantic_acc,
        "abstention_rate": abstained_count / attempted_total if attempted_total else 0.0,
        "escalation_rate": escalated_count / attempted_total if attempted_total else 0.0,
        "failure_rate": failed_count / attempted_total if attempted_total else 0.0,
        "timeout_rate": timeout_count / attempted_total if attempted_total else 0.0,
        "budget_violation_count": budget_violations,
        "budget_overspend_count": budget_overspend_count,
        "budget_exhausted_count": budget_exhausted_count,
        "escalation_limit_reached_count": escalation_limit_reached_count,
        "total_retries": sum(retries),
        "mean_retries": round(statistics.mean(retries), 3) if retries else 0.0,
        "total_tool_executions": sum(tool_execs),
        "mean_tool_executions": round(statistics.mean(tool_execs), 3) if attempted_rows else 0.0,
        "total_component_executions": sum(comp_execs),
        "total_retrieval_attempts": sum(retrieval_attempts_list),
        "verification_pass_rate": (
            verification_passed_count / verification_total
            if verification_total
            else None
        ),
        "p50_latency_ms": percentile(latencies, 50) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95) if latencies else None,
        "p95_sample_adequate": len(latencies) >= 20,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "latency_population": "all_attempted_with_elapsed_ms (completed + abstained + failed + timed_out)",
        "latency_sample_count": len(latencies),
        "completed_only_p50_latency_ms": percentile(completed_latencies, 50) if completed_latencies else None,
        "completed_only_mean_latency_ms": statistics.mean(completed_latencies) if completed_latencies else None,
        "completed_latency_sample_count": len(completed_latencies),
        "mean_cost_usd": statistics.mean(costs) if all_costs_known else None,
        "total_cost_usd": round(sum(costs), 6) if all_costs_known else None,
        "known_cost_mean_usd": round(statistics.mean(costs), 6) if costs else None,
        "known_cost_total_usd": round(sum(costs), 6) if costs else None,
        "known_cost_case_count": len(costs),
        "missing_cost_case_count": attempted_total - len(costs),
        "actual_billed_cost_usd": None,
        "actual_billing_verified": False,
        "mean_model_calls": statistics.mean(model_calls) if model_calls else None,
        "total_model_calls": sum(int(m) for m in model_calls),
        "total_model_attempts": sum(int(r.get("model_attempts") or r.get("model_calls") or 0) for r in attempted_rows),
        "cost_basis_distribution": _distribution(
            [str(getattr(r.get("cost_basis", "unavailable"), "value", r.get("cost_basis", "unavailable"))) for r in attempted_rows]
        ),
        "execution_mode_distribution": exec_mode_dist,
        "mock_case_count": mock_cases,
        "live_case_count": live_cases,
        "deterministic_case_count": det_cases,
        "timed_out_case_count": len(timed_out_mode_rows),
        "failed_case_count": len(failed_mode_rows),
        "skipped_case_count": skipped_count,
        "case_reconciliation": reconciliation,
        "live_summary": _mode_bucket_summary(live_rows),
        "mock_summary": _mode_bucket_summary(mock_rows),
        "deterministic_summary": _mode_bucket_summary(det_rows),
        "mean_confidence_correct": round(statistics.mean(conf_correct), 3) if conf_correct else None,
        "mean_confidence_incorrect": round(statistics.mean(conf_incorrect), 3) if conf_incorrect else None,
        "evidence_support_supported_count": sum(1 for v in evidence_vals if v == "supported"),
        "evidence_support_total_count": len(evidence_vals),
        "evidence_support_rate": _rate(evidence_vals, "supported"),
        "relevant_source_hit_count": sum(1 for r in attempted_rows if r.get("relevant_source_hit") is True),
        "relevant_source_hit_total_count": sum(1 for r in attempted_rows if r.get("relevant_source_hit") is not None),
        "relevant_source_hit_rate": (
            sum(1 for r in attempted_rows if r.get("relevant_source_hit") is True)
            / sum(1 for r in attempted_rows if r.get("relevant_source_hit") is not None)
            if any(r.get("relevant_source_hit") is not None for r in attempted_rows)
            else None
        ),
        "total_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in attempted_rows),
        "total_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in attempted_rows),
        "total_cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in attempted_rows),
        "total_reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in attempted_rows),
        "total_tokens": sum(int(r.get("total_tokens") or 0) for r in attempted_rows),
        "provider_reported_tokens": sum(int(r.get("provider_reported_tokens") or 0) for r in attempted_rows),
        "mean_tokens": round(
            statistics.mean([int(r.get("total_tokens") or 0) for r in attempted_rows]), 2
        )
        if attempted_rows
        else None,
        "token_usage_basis_distribution": _distribution(
            [str(r.get("token_usage_basis") or "unavailable") for r in attempted_rows]
        ),
        "cost_calculation_methods": _distribution(
            [str(r.get("cost_calculation_method") or "unspecified") for r in attempted_rows]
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

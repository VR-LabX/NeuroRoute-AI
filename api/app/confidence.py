"""Confidence Check (Stage 5 of the pipeline).

Evidence-based confidence — a model's self-reported score is never treated as
ground truth (skills.md rule #5). Confidence is derived from observable
evidence: exact computation results, source provenance, and actual verification
statuses (passed / failed / inconclusive / unsupported).
"""

from typing import Any, Dict, List, Optional

Mode = str  # "fast" | "balanced" | "high_assurance"
ConfidenceLevel = str  # "high" | "medium" | "low" | "insufficient"


CONFIDENCE_THRESHOLDS = {
    "fast": {"high": 0.8, "medium": 0.5, "low": 0.2},
    "balanced": {"high": 0.85, "medium": 0.55, "low": 0.3},
    "high_assurance": {"high": 0.9, "medium": 0.65, "low": 0.4},
}


class ConfidenceChecker:
    """Computes evidence-based confidence from node results and verification state."""

    def __init__(self, mode: Mode = "balanced") -> None:
        self.mode = mode
        self.thresholds = CONFIDENCE_THRESHOLDS.get(mode, CONFIDENCE_THRESHOLDS["balanced"])

    def check(
        self,
        task_type: str,
        results: Dict[str, Any],
        validation_passed: bool,
        sources: Optional[List[Dict[str, Any]]] = None,
        verification_results: Optional[List[Any]] = None,
        *,
        evidence_required: Optional[bool] = None,
        risk: str = "low",
    ) -> Dict[str, Any]:
        """Compute confidence level and score from observable evidence."""
        evidence: List[str] = []
        score = 0.0

        # Base prior from task type (never award deterministic prior unless calculator result exists)
        has_deterministic_calc = any(
            r.get("status") == "completed"
            and isinstance(r.get("output"), dict)
            and "result" in r["output"]
            and r.get("provider") in (None, "", "deterministic")
            for r in results.values()
        )
        if task_type == "arithmetic" and has_deterministic_calc:
            score = 0.9
            evidence.append("deterministic arithmetic computation")
        elif task_type == "arithmetic":
            score = 0.4
            evidence.append("arithmetic task without deterministic tool result")
        elif task_type == "technical_diagnosis":
            score = 0.55
            evidence.append("technical diagnosis grounded in logs and docs")
        elif task_type == "document_qa":
            score = 0.5
            evidence.append("document-grounded task")
        elif task_type == "current_facts":
            score = 0.45
            evidence.append("current-facts task requiring retrieval")
        else:
            score = 0.4
            evidence.append("general knowledge task")

        # Adjust based on node execution results & provider health
        any_failed = any(r.get("status") == "failed" for r in results.values())
        any_completed = any(r.get("status") == "completed" for r in results.values())
        any_provider_error = any(
            isinstance(r.get("output"), dict) and r["output"].get("provider_error")
            for r in results.values()
        )
        any_empty_model = any(
            r.get("status") == "completed"
            and r.get("provider") in ("mock", "huggingface", "gemini")
            and isinstance(r.get("output"), dict)
            and "passages_retrieved" not in r["output"]
            and not str(r["output"].get("text") or "").strip()
            for r in results.values()
        )

        if any_failed and not any_completed:
            score = 0.0
            evidence.append("all nodes failed")
        elif any_provider_error:
            score = 0.0
            evidence.append("provider error encountered")
        elif any_failed:
            score *= 0.5
            evidence.append("some nodes failed")
        elif not any_completed:
            score = 0.1
            evidence.append("no nodes completed")

        # Inspect detailed check statuses (failed / inconclusive / unsupported)
        has_inconclusive = False
        any_unsupported_grounding = False
        has_failed_check = False
        grounding_passed = False
        factual_support_passed = False
        factual_support_status = "not_applicable"
        relevance_passed = False
        source_support_passed = False
        arithmetic_check_status = "not_applicable"
        consistency_status = "single_output"
        has_partial_evidence = any(
            isinstance(r.get("output"), dict)
            and isinstance(r["output"].get("evidence_assessment"), dict)
            and (
                r["output"]["evidence_assessment"].get("quality") == "partial"
                or bool(r["output"]["evidence_assessment"].get("missing_dimensions"))
                or bool(r["output"]["evidence_assessment"].get("freshness_stale"))
            )
            for r in results.values()
        )
        for vr in verification_results or []:
            checks = getattr(vr, "checks", None) or (
                vr.get("checks", []) if isinstance(vr, dict) else []
            )
            for c in checks:
                c_name = getattr(c, "name", None) or (c.get("name") if isinstance(c, dict) else "")
                c_status = getattr(c, "status", None) or (c.get("status") if isinstance(c, dict) else "")
                c_passed = getattr(c, "passed", True) if not isinstance(c, dict) else c.get("passed", True)
                c_ev = getattr(c, "evidence", None) if not isinstance(c, dict) else c.get("evidence")
                if c_name == "evidence_relevance" and isinstance(c_ev, dict):
                    if c_ev.get("quality") == "partial" or c_ev.get("missing_dimensions"):
                        has_partial_evidence = True
                if not c_passed or c_status == "failed":
                    has_failed_check = True
                elif c_status == "inconclusive":
                    has_inconclusive = True
                elif c_status in ("unsupported", "insufficient_evidence") and c_name in (
                    "document_grounding",
                    "source_support",
                    "evidence_relevance",
                    "factual_support",
                ):
                    any_unsupported_grounding = True
                if c_name == "document_grounding" and c_status == "passed" and c_passed:
                    grounding_passed = True
                if c_name == "factual_support":
                    factual_support_status = str(c_status)
                    if c_status == "passed" and c_passed:
                        factual_support_passed = True
                if c_name == "source_support" and c_status == "passed" and c_passed:
                    source_support_passed = True
                if c_name == "evidence_relevance" and c_status == "passed" and c_passed:
                    # Retrieval relevance alone must never stand in for factual claim grounding.
                    relevance_passed = True
                if c_name == "arithmetic":
                    arithmetic_check_status = "passed" if (c_passed and c_status == "passed") else "failed"
                if c_name == "consistency":
                    if c_status == "failed" or not c_passed:
                        consistency_status = "contradiction"
                    elif c_status == "inconclusive":
                        consistency_status = "inconclusive"
                    elif c_status == "passed":
                        reason_txt = getattr(c, "reason", None) or (c.get("reason") if isinstance(c, dict) else "") or ""
                        if "consistent across" in str(reason_txt):
                            consistency_status = "consistent"

        # Source support boosts confidence ONLY when valid sources exist AND claims are grounded/supported
        valid_sources = [
            s
            for s in (sources or [])
            if isinstance(s, dict) and s.get("source_id") and s.get("title")
        ]
        # Parallel retrieval may include an empty secondary branch alongside grounded primary passages
        has_unsupported_grounding = any_unsupported_grounding and not (
            (grounding_passed or factual_support_passed) and source_support_passed and bool(valid_sources)
        )
        if (
            valid_sources
            and not has_failed_check
            and not has_unsupported_grounding
            and factual_support_status not in ("insufficient_evidence", "unsupported", "failed")
        ):
            score = min(0.95, score + 0.25)
            evidence.append(f"{len(valid_sources)} source(s) with provenance")

        if task_type == "arithmetic" and arithmetic_check_status == "not_applicable":
            if any(
                r.get("provider") == "deterministic"
                and r.get("status") == "completed"
                and isinstance(r.get("output"), dict)
                and "result" in r["output"]
                for r in results.values()
            ):
                arithmetic_check_status = "passed"

        # Independent verifier node boosts observable confidence ONLY when its verdict passed
        verifier_passed = any(
            r.get("provider") == "verifier"
            and r.get("status") == "completed"
            and isinstance(r.get("output"), dict)
            and r.get("output", {}).get("verified") is True
            for r in results.values()
        )
        if verifier_passed:
            score = min(0.96, score + 0.15)
            evidence.append("independent verifier node passed")

        effective_validation_passed = (
            validation_passed
            and not has_failed_check
            and not any_provider_error
            and not any_empty_model
        )

        if effective_validation_passed:
            score = min(0.98, score + 0.15)
            evidence.append("validation passed")
        else:
            score *= 0.6
            evidence.append("validation not passed")

        if has_inconclusive:
            score = min(score, 0.78)
            evidence.append("consistency check inconclusive (paraphrased outputs)")

        if has_partial_evidence:
            score = min(score, 0.78)
            evidence.append("evidence only partially covers requested scope")

        if has_failed_check:
            score = min(score, 0.45)

        clarification_requested = any(
            r.get("status") == "completed"
            and isinstance(r.get("output"), dict)
            and r.get("output", {}).get("clarification_requested") is True
            for r in results.values()
        )
        evidence_needy = bool(evidence_required) or task_type in (
            "document_qa",
            "current_facts",
            "technical_diagnosis",
        )
        if has_unsupported_grounding and evidence_needy:
            score = min(score, 0.45)
            evidence.append("evidence grounding unsupported (no retrieved passages)")

        unverified_high_risk = (
            str(risk).lower() == "high"
            and task_type != "arithmetic"
            and not verifier_passed
            and not valid_sources
            and not clarification_requested
        )
        if unverified_high_risk:
            score = min(score, 0.48)
            evidence.append("high-risk request lacks retrieved sources and completed independent verifier")

        if clarification_requested and effective_validation_passed and not any_failed:
            score = max(score, self.thresholds["medium"])
            evidence.append("clarification requested cleanly instead of guessing")

        score = max(0.0, min(1.0, score))

        if score >= self.thresholds["high"]:
            level = "high"
        elif score >= self.thresholds["medium"]:
            level = "medium"
        elif score >= self.thresholds["low"]:
            level = "low"
        else:
            level = "insufficient"

        passes_threshold = (
            level in ("high", "medium")
            and not has_failed_check
            and not any_provider_error
            and not any_empty_model
            and not unverified_high_risk
            and not (evidence_needy and has_unsupported_grounding)
        )

        # Separated observable dimensions (distinct from calibrated probability)
        if evidence_needy:
            if valid_sources and (grounding_passed or factual_support_passed) and source_support_passed:
                evidence_quality = "strong"
            elif valid_sources or relevance_passed:
                evidence_quality = "partial"
            else:
                evidence_quality = "unsupported"
        else:
            evidence_quality = "strong" if (valid_sources and source_support_passed) else "not_required"

        has_nonempty_output = any(
            r.get("status") == "completed"
            and isinstance(r.get("output"), dict)
            and (bool(str(r["output"].get("text", "")).strip()) or "result" in r["output"])
            for r in results.values()
        )
        if clarification_requested:
            completeness = "clarification_requested"
        elif has_nonempty_output and not any_failed and not any_provider_error and not any_empty_model:
            completeness = "complete"
        else:
            completeness = "incomplete_or_empty"

        provider_health = (
            "failed"
            if ((any_failed and not any_completed) or any_provider_error)
            else ("degraded" if any_failed else "healthy")
        )

        dimensions = {
            "answer_confidence": {
                "score": round(score, 2),
                "level": level,
                "calibrated": False,
                "method": "heuristic_rubric",
            },
            "evidence_quality": evidence_quality,
            "deterministic_correctness": arithmetic_check_status,
            "cross_result_agreement": consistency_status,
            "response_completeness": completeness,
            "provider_health": provider_health,
        }

        return {
            "level": level,
            "score": round(score, 2),
            "calibrated": False,
            "score_definition": (
                "Heuristic evidence rubric in [0.0, 1.0] (not statistically calibrated against "
                "labeled ground truth). Combines deterministic checks, source provenance, "
                "independent verifier status, cross-output agreement, completeness, and provider "
                "health; HTTP 200, fluent text, matching outputs, or non-empty sources are not proof of truth."
            ),
            "dimensions": dimensions,
            "evidence": evidence,
            "passes_threshold": passes_threshold,
            "has_inconclusive": has_inconclusive,
            "has_unsupported_grounding": has_unsupported_grounding,
            "mode": self.mode,
        }

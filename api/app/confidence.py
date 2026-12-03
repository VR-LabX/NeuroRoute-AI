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
    ) -> Dict[str, Any]:
        """Compute confidence level and score from observable evidence."""
        evidence: List[str] = []
        score = 0.0

        # Base prior from task type
        if task_type == "arithmetic":
            score = 0.9
            evidence.append("deterministic arithmetic computation")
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

        # Adjust based on node execution results
        any_failed = any(r.get("status") == "failed" for r in results.values())
        any_completed = any(r.get("status") == "completed" for r in results.values())

        if any_failed and not any_completed:
            score = 0.0
            evidence.append("all nodes failed")
        elif any_failed:
            score *= 0.5
            evidence.append("some nodes failed")
        elif not any_completed:
            score = 0.1
            evidence.append("no nodes completed")

        # Source support boosts confidence for retrieval-backed tasks
        if sources and len(sources) > 0:
            score = min(0.95, score + 0.25)
            evidence.append(f"{len(sources)} source(s) with provenance")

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

        # Inspect detailed check statuses (failed / inconclusive / unsupported)
        has_inconclusive = False
        has_unsupported_grounding = False
        has_failed_check = False
        for vr in verification_results or []:
            checks = getattr(vr, "checks", None) or (
                vr.get("checks", []) if isinstance(vr, dict) else []
            )
            for c in checks:
                c_name = getattr(c, "name", None) or (c.get("name") if isinstance(c, dict) else "")
                c_status = getattr(c, "status", None) or (c.get("status") if isinstance(c, dict) else "")
                c_passed = getattr(c, "passed", True) if not isinstance(c, dict) else c.get("passed", True)
                if not c_passed or c_status == "failed":
                    has_failed_check = True
                elif c_status == "inconclusive":
                    has_inconclusive = True
                elif c_status == "unsupported" and c_name in ("document_grounding", "source_support"):
                    has_unsupported_grounding = True

        effective_validation_passed = validation_passed and not has_failed_check

        if effective_validation_passed:
            score = min(0.98, score + 0.15)
            evidence.append("validation passed")
        else:
            score *= 0.6
            evidence.append("validation not passed")

        if has_inconclusive:
            score = min(score, 0.78)
            evidence.append("consistency check inconclusive (paraphrased outputs)")

        if has_unsupported_grounding and task_type in ("document_qa", "current_facts", "technical_diagnosis"):
            score = min(score, 0.45)
            evidence.append("evidence grounding unsupported (no retrieved passages)")

        score = max(0.0, min(1.0, score))

        if score >= self.thresholds["high"]:
            level = "high"
        elif score >= self.thresholds["medium"]:
            level = "medium"
        elif score >= self.thresholds["low"]:
            level = "low"
        else:
            level = "insufficient"

        passes_threshold = level in ("high", "medium") and not has_failed_check

        return {
            "level": level,
            "score": round(score, 2),
            "score_definition": (
                "Deterministic evidence rubric in [0.0, 1.0] combining task prior, "
                "source provenance, independent verifier verdict, and validation outcome "
                "(not a calibrated probability)."
            ),
            "evidence": evidence,
            "passes_threshold": passes_threshold,
            "has_inconclusive": has_inconclusive,
            "has_unsupported_grounding": has_unsupported_grounding,
            "mode": self.mode,
        }

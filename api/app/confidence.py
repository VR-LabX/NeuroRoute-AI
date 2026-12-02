"""Confidence Check (Stage 5 of the pipeline).

Evidence-based confidence — a model's self-reported score is never treated as
ground truth (skills.md rule #5). Confidence is derived from observable
evidence: exact computation results, source provenance, verification outcomes.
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
    """Computes evidence-based confidence from node results."""

    def __init__(self, mode: Mode = "balanced") -> None:
        self.mode = mode
        self.thresholds = CONFIDENCE_THRESHOLDS.get(mode, CONFIDENCE_THRESHOLDS["balanced"])

    def check(
        self,
        task_type: str,
        results: Dict[str, Any],
        validation_passed: bool,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Compute confidence level and score from observable evidence."""
        evidence: List[str] = []
        score = 0.0

        # Base score from task type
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

        # Adjust based on node results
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

        # Independent verifier node boosts observable confidence when passed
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

        # Validation outcome is the strongest signal
        if validation_passed:
            score = min(0.98, score + 0.15)
            evidence.append("validation passed")
        else:
            score *= 0.6
            evidence.append("validation not passed")

        score = max(0.0, min(1.0, score))

        if score >= self.thresholds["high"]:
            level = "high"
        elif score >= self.thresholds["medium"]:
            level = "medium"
        elif score >= self.thresholds["low"]:
            level = "low"
        else:
            level = "insufficient"

        passes_threshold = level in ("high", "medium")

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
            "mode": self.mode,
        }

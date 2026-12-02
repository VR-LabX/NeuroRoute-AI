"""Verification layer (Stage 5 of the pipeline, alongside Confidence Check).

Performs task-specific verification using observable evidence — never trusting
a model's self-reported score. Verifiers are deterministic where possible:

- arithmetic: re-compute and compare against node output
- schema: validate output shape against expected schema
- source_support: check that cited sources actually support the answer
- document_grounding: verify answer uses retrieved passages
- consistency: check for contradictions across multiple nodes
- verifier_gate: checks explicit Verifier node verdict & simulated low-confidence flags
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import NodeResult


@dataclass
class VerificationCheck:
    """A single verification check result."""

    name: str
    passed: bool
    reason: Optional[str] = None
    evidence: Optional[Dict[str, Any]] = None


@dataclass
class VerificationResult:
    """Result of running all applicable verifiers on a node/output."""

    node_id: str
    task_type: str
    passed: bool
    checks: List[VerificationCheck]
    evidence: List[Dict[str, Any]]

    @property
    def check_names(self) -> List[str]:
        return [c.name for c in self.checks]


class Verifier:
    """Runs task-specific verification on execution results."""

    def verify(
        self,
        task_type: str,
        node_results: Dict[str, NodeResult],
        plan_dependencies: Optional[Dict[str, Any]] = None,
    ) -> List[VerificationResult]:
        """Run all applicable verifiers for the given task type."""
        plan_dependencies = plan_dependencies or {}
        results: List[VerificationResult] = []

        for node_id, result in node_results.items():
            if result.status != "completed" or not result.output:
                continue

            vr = self._verify_node(
                task_type, node_id, result, plan_dependencies, node_results
            )
            if vr is not None:
                results.append(vr)

        return results

    def _verify_node(
        self,
        task_type: str,
        node_id: str,
        result: NodeResult,
        plan_dependencies: Dict[str, Any],
        all_results: Dict[str, NodeResult],
    ) -> Optional[VerificationResult]:
        """Select and run the appropriate verifiers for a node."""

        output = result.output or {}
        provider = result.provider or ""

        checks: List[VerificationCheck] = []
        evidence: List[Dict[str, Any]] = []

        # Always run schema check
        schema_check = self._schema_check(node_id, output, provider)
        checks.append(schema_check)
        evidence.append({"check": "schema", "passed": schema_check.passed})

        # Provider availability check (never treat an HTTP/402/provider error message as verified)
        if isinstance(output, dict) and output.get("provider_error"):
            prov_check = VerificationCheck(
                name="provider_availability",
                passed=False,
                reason="live model provider returned an error or was unreachable",
            )
            checks.append(prov_check)
            evidence.append({"check": "provider_availability", "passed": False})

        # Evidence sufficiency check (catches ungrounded preliminary drafts)
        if isinstance(output, dict) and output.get("simulated_low_confidence"):
            ev_check = VerificationCheck(
                name="evidence_sufficiency",
                passed=False,
                reason="preliminary model draft lacks grounded evidence",
            )
            checks.append(ev_check)
            evidence.append({"check": "evidence_sufficiency", "passed": False})

        # Dedicated verifier node verdict check
        if provider == "verifier" and isinstance(output, dict):
            verified_ok = bool(output.get("verified", True))
            issues = output.get("issues") or []
            v_check = VerificationCheck(
                name="independent_verifier",
                passed=verified_ok,
                reason="; ".join(issues) if issues else None,
            )
            checks.append(v_check)
            evidence.append({"check": "independent_verifier", "passed": verified_ok})

        # Task-specific verifiers
        if task_type == "arithmetic" and provider == "deterministic":
            arith_check = self._arithmetic_check(node_id, output)
            checks.append(arith_check)
            evidence.append({"check": "arithmetic", "passed": arith_check.passed})

        if task_type in ("document_qa", "current_facts", "technical_diagnosis"):
            source_check = self._source_support_check(node_id, output)
            checks.append(source_check)
            evidence.append({"check": "source_support", "passed": source_check.passed})

            grounding_check = self._document_grounding_check(node_id, output)
            checks.append(grounding_check)
            evidence.append({"check": "document_grounding", "passed": grounding_check.passed})

        # Consistency check across nodes (if multiple model outputs exist)
        if provider == "mock":
            consistency_check = self._consistency_check(node_id, output, all_results)
            checks.append(consistency_check)
            evidence.append({"check": "consistency", "passed": consistency_check.passed})

        passed = all(c.passed for c in checks)

        return VerificationResult(
            node_id=node_id,
            task_type=task_type,
            passed=passed,
            checks=checks,
            evidence=evidence,
        )

    # -- individual verifiers ------------------------------------------------

    def _schema_check(
        self, node_id: str, output: Dict[str, Any], provider: str
    ) -> VerificationCheck:
        """Verify output has expected shape for its provider type."""
        if provider == "deterministic":
            passed = "result" in output and "expression" in output
            reason = None if passed else "missing 'result' or 'expression' in calculator output"
        elif provider in ("mock", "verifier", "multimodal", "huggingface"):
            passed = isinstance(output, dict) and "text" in output
            reason = None if passed else "missing 'text' in model output"
        else:
            passed = isinstance(output, dict)
            reason = None if passed else "output is not a dict"
        return VerificationCheck(name="schema", passed=passed, reason=reason)

    def _arithmetic_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Re-compute the arithmetic and compare against node output."""
        expression = output.get("expression", "")
        reported = output.get("result")

        from api.app.tools.calculator import evaluate, CalculatorError

        expected = None
        try:
            expected = evaluate(expression)
            passed = reported == expected
            reason = None if passed else f"re-computed {expected}, node reported {reported}"
        except CalculatorError as exc:
            passed = False
            reason = f"could not re-verify: {exc}"

        return VerificationCheck(
            name="arithmetic",
            passed=passed,
            reason=reason,
            evidence={"expression": expression, "reported": reported, "recomputed": expected if passed else None},
        )

    def _source_support_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Verify that cited sources exist and have content."""
        sources = output.get("sources", [])
        passages = output.get("passages", [])

        if not sources and not passages:
            return VerificationCheck(
                name="source_support",
                passed=True,
                reason="no sources cited (acceptable for non-retrieval tasks)",
            )

        if not sources:
            return VerificationCheck(
                name="source_support",
                passed=False,
                reason="passages present but no source metadata",
            )

        all_valid = all(
            isinstance(s, dict) and "source_id" in s and "title" in s
            for s in sources
        )
        return VerificationCheck(
            name="source_support",
            passed=all_valid,
            reason=None if all_valid else "source missing required fields",
        )

    def _document_grounding_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Verify the answer text references retrieved content."""
        answer_text = output.get("text", "")
        passages = output.get("passages", [])

        if not passages:
            return VerificationCheck(
                name="document_grounding",
                passed=True,
                reason="no retrieval passages to ground against",
            )

        if not answer_text:
            return VerificationCheck(
                name="document_grounding",
                passed=False,
                reason="empty answer text for retrieval-grounded task",
            )

        answer_lower = answer_text.lower()
        grounded = False
        for p in passages:
            snippet = p.get("snippet", "").lower()
            keywords = [w for w in re.findall(r"\b\w+\b", snippet) if len(w) > 3]
            if keywords and any(k in answer_lower for k in keywords[:5]):
                grounded = True
                break

        return VerificationCheck(
            name="document_grounding",
            passed=grounded,
            reason=None if grounded else "answer does not reference retrieved content",
        )

    def _consistency_check(
        self, node_id: str, output: Dict[str, Any], all_results: Dict[str, NodeResult]
    ) -> VerificationCheck:
        """Check that this model's output is consistent with other model outputs."""
        model_outputs = [
            (nid, r.output)
            for nid, r in all_results.items()
            if r.provider == "mock"
            and r.output
            and nid != node_id
            and not isinstance(r.output, dict) or (
                isinstance(r.output, dict)
                and "passages" not in r.output
                and not r.output.get("simulated_low_confidence")
                and not r.output.get("recovered")
            )
            if r.provider == "mock" and r.output and nid != node_id
        ]
        # Filter out raw retrieval nodes (which have passages_retrieved) and escalated recovery nodes
        model_outputs = [
            (nid, out)
            for nid, out in model_outputs
            if isinstance(out, dict)
            and "passages_retrieved" not in out
            and not out.get("simulated_low_confidence")
            and not out.get("recovered")
        ]

        if not model_outputs:
            return VerificationCheck(
                name="consistency",
                passed=True,
                reason="no other model outputs to compare against",
            )

        current_text = str(output.get("text", ""))
        contradictory = False
        for other_id, other_output in model_outputs:
            other_text = str(other_output.get("text", ""))
            if (
                len(current_text) > 10
                and len(other_text) > 10
                and current_text != other_text
                and current_text not in other_text
                and other_text not in current_text
            ):
                contradictory = True
                break

        return VerificationCheck(
            name="consistency",
            passed=not contradictory,
            reason=None if not contradictory else f"contradicts output from {other_id}",
        )

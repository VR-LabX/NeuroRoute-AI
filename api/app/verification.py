"""Verification layer (Stage 5 of the pipeline, alongside Confidence Check).

Performs task-specific verification using observable evidence — never trusting
a model's self-reported score. Separates deterministic checks, heuristic
checks, and provider-dependent checks truthfully, distinguishing:
- passed
- failed
- inconclusive (e.g. paraphrased model outputs without objective contradiction)
- unsupported (e.g. missing moderation classifier or missing retrieved passages)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from packages.shared_schemas.schemas import NodeResult

_STOPWORDS = {
    "about", "after", "again", "against", "between", "could", "does", "each",
    "from", "have", "into", "more", "most", "other", "over", "said", "should",
    "some", "such", "than", "that", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "under", "very", "what", "when", "where",
    "which", "while", "will", "with", "would", "your",
}

_NEGATION_TOKENS = {
    "not", "never", "no", "cannot", "can't", "cant", "won't", "wont",
    "doesn't", "doesnt", "isn't", "isnt", "aren't", "arent", "false",
    "incorrect", "disabled", "unsupported", "impossible", "unable",
}

_CONFLICT_CUES = {
    "disagrees", "disagree", "contradicts", "contradict", "opposite", "wrong",
}

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_WORD_RE = re.compile(r"\b[a-z0-9_]+\b")


def _content_tokens(text: str) -> Set[str]:
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if len(tok) > 2 and tok not in _STOPWORDS and tok not in _NEGATION_TOKENS
    }


def _extract_numbers(text: str) -> Set[str]:
    return set(_NUMBER_RE.findall(text.lower()))


@dataclass
class VerificationCheck:
    """A single verification check result with explicit status and method."""

    name: str
    passed: bool
    reason: Optional[str] = None
    evidence: Optional[Dict[str, Any]] = None
    status: str = ""  # "passed" | "failed" | "inconclusive" | "unsupported"
    method: str = "deterministic"  # "deterministic" | "heuristic" | "provider"

    def __post_init__(self) -> None:
        if not self.status:
            self.status = "passed" if self.passed else "failed"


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

    @property
    def has_inconclusive(self) -> bool:
        return any(c.status == "inconclusive" for c in self.checks)

    @property
    def has_unsupported(self) -> bool:
        return any(c.status == "unsupported" for c in self.checks)

    @property
    def unsupported_checks(self) -> List[str]:
        return [c.name for c in self.checks if c.status == "unsupported"]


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

        def _add(chk: VerificationCheck) -> None:
            checks.append(chk)
            evidence.append(
                {
                    "check": chk.name,
                    "passed": chk.passed,
                    "status": chk.status,
                    "method": chk.method,
                    **({"reason": chk.reason} if chk.reason else {}),
                }
            )

        _add(self._schema_check(node_id, output, provider))

        # Provider availability check (never treat an HTTP/402/provider error message as verified)
        if isinstance(output, dict) and output.get("provider_error"):
            _add(
                VerificationCheck(
                    name="provider_availability",
                    passed=False,
                    status="failed",
                    method="deterministic",
                    reason="live model provider returned an error or was unreachable",
                )
            )

        # Evidence sufficiency check (catches ungrounded preliminary drafts)
        if isinstance(output, dict) and output.get("simulated_low_confidence"):
            _add(
                VerificationCheck(
                    name="evidence_sufficiency",
                    passed=False,
                    status="failed",
                    method="deterministic",
                    reason="preliminary model draft lacks grounded evidence",
                )
            )

        # Dedicated verifier node verdict check
        if provider == "verifier" and isinstance(output, dict):
            verified_ok = bool(output.get("verified", True))
            issues = output.get("issues") or []
            _add(
                VerificationCheck(
                    name="independent_verifier",
                    passed=verified_ok,
                    status="passed" if verified_ok else "failed",
                    method="heuristic",
                    reason="; ".join(issues) if issues else None,
                )
            )
            for unsupported_name in output.get("unsupported_checks") or []:
                _add(
                    VerificationCheck(
                        name=str(unsupported_name),
                        passed=True,
                        status="unsupported",
                        method="provider",
                        reason="Check requires an external safety/semantic classifier not configured locally.",
                    )
                )

        # Task-specific verifiers
        if task_type == "arithmetic" and provider == "deterministic":
            _add(self._arithmetic_check(node_id, output))

        if task_type in ("document_qa", "current_facts", "technical_diagnosis") and provider != "multimodal":
            _add(self._source_support_check(node_id, output))
            _add(self._document_grounding_check(node_id, output))

        # Consistency check across model outputs (never treat raw retrieval passages as conflicting answers)
        is_retrieval_node = isinstance(output, dict) and "passages_retrieved" in output
        if provider in ("mock", "huggingface", "gemini") and not is_retrieval_node:
            _add(self._consistency_check(node_id, output, all_results))

        passed = all(c.passed and c.status != "failed" for c in checks)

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
        """Verify output has expected non-empty shape for its provider type."""
        if provider == "deterministic":
            passed = "result" in output and "expression" in output
            reason = None if passed else "missing 'result' or 'expression' in calculator output"
        elif provider in ("mock", "verifier", "multimodal", "huggingface", "gemini"):
            text_val = output.get("text") if isinstance(output, dict) else None
            passed = isinstance(text_val, str) and bool(text_val.strip())
            reason = None if passed else "missing or empty 'text' in model output"
        else:
            passed = isinstance(output, dict)
            reason = None if passed else "output is not a dict"
        return VerificationCheck(
            name="schema",
            passed=passed,
            status="passed" if passed else "failed",
            method="deterministic",
            reason=reason,
        )

    def _arithmetic_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Re-compute arithmetic with AST evaluator and compare against node output."""
        expression = output.get("expression", "")
        reported = output.get("result")

        from api.app.tools.calculator import CalculatorError, evaluate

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
            status="passed" if passed else "failed",
            method="deterministic",
            reason=reason,
            evidence={"expression": expression, "reported": reported, "recomputed": expected if passed else None},
        )

    def _source_support_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Verify cited sources exist and carry required provenance metadata."""
        sources = output.get("sources", [])
        passages = output.get("passages", [])

        if not sources and not passages:
            if "sources" in output or "passages" in output:
                return VerificationCheck(
                    name="source_support",
                    passed=True,
                    status="unsupported",
                    method="deterministic",
                    reason="no sources or passages were attached to check provenance against",
                )
            return VerificationCheck(
                name="source_support",
                passed=True,
                status="unsupported",
                method="deterministic",
                reason="no sources cited",
            )

        if not sources:
            return VerificationCheck(
                name="source_support",
                passed=False,
                status="failed",
                method="deterministic",
                reason="passages present but no source metadata",
            )

        all_valid = all(
            isinstance(s, dict) and bool(s.get("source_id")) and bool(s.get("title"))
            for s in sources
        )
        return VerificationCheck(
            name="source_support",
            passed=all_valid,
            status="passed" if all_valid else "failed",
            method="deterministic",
            reason=None if all_valid else "source missing required fields",
        )

    def _document_grounding_check(
        self, node_id: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Check whether answer claims align with retrieved passages (heuristic check)."""
        answer_text = str(output.get("text", "") or "")
        passages = output.get("passages", [])

        if not passages:
            return VerificationCheck(
                name="document_grounding",
                passed=True,
                status="unsupported",
                method="heuristic",
                reason="no retrieved passages available to ground claims",
            )

        if not answer_text.strip():
            return VerificationCheck(
                name="document_grounding",
                passed=False,
                status="failed",
                method="deterministic",
                reason="empty answer text for retrieval-grounded task",
            )

        answer_tokens = _content_tokens(answer_text)
        answer_numbers = _extract_numbers(answer_text)
        grounded = False

        for p in passages:
            snippet = str(p.get("snippet", "") or "")
            passage_tokens = _content_tokens(snippet)
            if not passage_tokens:
                continue
            overlap = answer_tokens & passage_tokens
            min_required = 2 if len(passage_tokens) >= 4 else 1
            if len(overlap) >= min_required:
                # If both passage and answer state explicit numeric values, flag mismatch if completely disjoint
                passage_numbers = _extract_numbers(snippet)
                if passage_numbers and answer_numbers and answer_numbers.isdisjoint(passage_numbers):
                    continue
                grounded = True
                break

        return VerificationCheck(
            name="document_grounding",
            passed=grounded,
            status="passed" if grounded else "failed",
            method="heuristic",
            reason=(
                None
                if grounded
                else "answer lacks multi-term or numeric alignment with retrieved passages"
            ),
        )

    def _consistency_check(
        self, node_id: str, output: Dict[str, Any], all_results: Dict[str, NodeResult]
    ) -> VerificationCheck:
        """Compare model output with peers, separating paraphrase uncertainty from contradiction."""
        model_outputs = [
            (nid, r.output)
            for nid, r in all_results.items()
            if r.provider in ("mock", "huggingface", "gemini")
            and r.output
            and nid != node_id
            and isinstance(r.output, dict)
            and "passages_retrieved" not in r.output
            and not r.output.get("simulated_low_confidence")
            and not r.output.get("recovered")
        ]

        if not model_outputs:
            return VerificationCheck(
                name="consistency",
                passed=True,
                status="passed",
                method="deterministic",
                reason="no other model outputs to compare against",
            )

        current_text = str(output.get("text", "") or "").strip()
        cur_norm = " ".join(current_text.lower().split())
        cur_tokens = _content_tokens(current_text)
        cur_nums = _extract_numbers(current_text)
        cur_negs = set(_WORD_RE.findall(current_text.lower())) & _NEGATION_TOKENS

        any_inconclusive = False
        inconclusive_reasons: List[str] = []

        for other_id, other_output in model_outputs:
            other_text = str(other_output.get("text", "") or "").strip()
            oth_norm = " ".join(other_text.lower().split())

            # 1. Exact or strict normalized substring match -> deterministic agreement
            if cur_norm == oth_norm or (
                len(cur_norm) > 10 and (cur_norm in oth_norm or oth_norm in cur_norm)
            ):
                continue

            oth_tokens = _content_tokens(other_text)
            oth_nums = _extract_numbers(other_text)
            oth_words = set(_WORD_RE.findall(other_text.lower()))
            cur_words = set(_WORD_RE.findall(current_text.lower()))
            oth_negs = oth_words & _NEGATION_TOKENS

            # 2. Objective numeric conflict
            if cur_nums and oth_nums and cur_nums != oth_nums and (cur_tokens & oth_tokens):
                return VerificationCheck(
                    name="consistency",
                    passed=False,
                    status="failed",
                    method="deterministic",
                    reason=f"numeric conflict with {other_id} ({sorted(cur_nums)} vs {sorted(oth_nums)})",
                )

            # 3. Negation polarity reversal or explicit disagreement markers on shared topic
            has_polarity_flip = bool(cur_negs) != bool(oth_negs) and len(cur_tokens & oth_tokens) >= 1
            has_explicit_disagreement = bool((cur_words | oth_words) & _CONFLICT_CUES)
            if has_polarity_flip or has_explicit_disagreement:
                return VerificationCheck(
                    name="consistency",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason=f"polarity or claim conflict with {other_id}",
                )

            # 4. Single-slot entity contradiction (e.g. "capital of France is Paris" vs "London")
            cur_raw_words = _WORD_RE.findall(cur_norm)
            oth_raw_words = _WORD_RE.findall(oth_norm)
            prefix_len = 0
            for w1, w2 in zip(cur_raw_words, oth_raw_words):
                if w1 == w2:
                    prefix_len += 1
                else:
                    break
            if (
                prefix_len >= 3
                and len(cur_raw_words) <= 12
                and len(oth_raw_words) <= 12
                and set(cur_raw_words[prefix_len:]) != set(oth_raw_words[prefix_len:])
            ):
                return VerificationCheck(
                    name="consistency",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason=f"contradicting answer entity vs {other_id}",
                )

            # 5. Completely divergent tokens -> conflict; shared topic with paraphrasing -> inconclusive
            union_size = len(cur_tokens | oth_tokens) or 1
            jaccard = len(cur_tokens & oth_tokens) / union_size
            if len(cur_tokens) >= 4 and len(oth_tokens) >= 4 and jaccard < 0.15:
                return VerificationCheck(
                    name="consistency",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason=f"divergent claims vs {other_id} (low token overlap)",
                )

            any_inconclusive = True
            inconclusive_reasons.append(
                f"paraphrased wording vs {other_id} without objective contradiction"
            )

        if any_inconclusive:
            return VerificationCheck(
                name="consistency",
                passed=True,
                status="inconclusive",
                method="heuristic",
                reason="; ".join(inconclusive_reasons)
                + "; semantic equivalence unconfirmed without an external judge",
            )

        return VerificationCheck(
            name="consistency",
            passed=True,
            status="passed",
            method="deterministic",
            reason="consistent across model outputs",
        )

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

from api.app.retrieval.evidence_gate import (
    _dimension_matched,
    assess_evidence_quality,
    extract_required_dimensions,
    extract_target_entities,
)
from packages.shared_schemas.schemas import NodeResult

_STOPWORDS = {
    "about", "after", "again", "against", "all", "and", "any", "are", "between",
    "but", "can", "could", "does", "each", "few", "for", "from", "had", "has",
    "have", "her", "him", "his", "how", "into", "its", "may", "more", "most",
    "nor", "off", "one", "other", "our", "out", "over", "own", "per", "said",
    "she", "should", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "too", "two",
    "under", "use", "used", "uses", "very", "via", "was", "were", "what", "when",
    "where", "which", "while", "who", "why", "will", "with", "would", "yet",
    "you", "your",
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


_DISCLOSURE_CUES = (
    "cannot",
    "unverified",
    "not supported",
    "not mentioned",
    "not provided",
    "not present",
    "not found in retrieved",
    "not found in the retrieved",
    "not found in the provided",
    "missing from the provided",
    "not in the provided",
    "unsupported dimensions",
    "no supporting",
    "no information",
    "insufficient evidence",
    "insufficient information",
    "does not contain",
    "does not mention",
    "does not provide",
    "no mention of",
    "unable to verify",
    "covers only",
    "only define",
    "only describes",
    "only provides",
    "only states",
    "based strictly on",
    "is a markdown file",
    "is a text file",
    "not a pdf",
    "instead of a pdf",
    "markdown format",
    "no other documents",
    "no other sources",
    "other provided",
    "remaining documents",
)


def is_honest_disclosure(text: str) -> bool:
    """Return True when a sentence/answer explicitly discloses missing or unsupported evidence."""
    low = (text or "").lower()
    return any(cue in low for cue in _DISCLOSURE_CUES)


def has_clause_polarity_conflict(snippet: str, answer_text: str) -> bool:
    """Return True only when an overlapping clause reverses negation polarity vs snippet.

    Compares aligned answer sentences/clauses against matching snippet clauses rather than
    XOR-ing unrelated negation words across an entire multi-sentence answer.
    """
    ans_clauses = [
        c.strip()
        for c in re.split(r"(?<=[.!?])\s+|\n+|;\s*", answer_text or "")
        if c.strip() and not is_honest_disclosure(c)
    ]
    snip_clauses = [
        c.strip()
        for c in re.split(r"(?<=[.!?])\s+|\n+|;\s*", snippet or "")
        if c.strip()
    ]
    if not ans_clauses or not snip_clauses:
        return False

    best_same_polarity = False
    saw_conflict = False
    for ac in ans_clauses:
        ac_toks = _content_tokens(ac)
        if not ac_toks:
            continue
        ac_negs = set(_WORD_RE.findall(ac.lower())) & _NEGATION_TOKENS
        for sc in snip_clauses:
            sc_toks = _content_tokens(sc)
            if not sc_toks:
                continue
            shared = ac_toks & sc_toks
            req = 2 if (len(ac_toks) >= 4 and len(sc_toks) >= 4) else 1
            if len(shared) < req:
                continue
            sc_negs = set(_WORD_RE.findall(sc.lower())) & _NEGATION_TOKENS
            if bool(ac_negs) == bool(sc_negs):
                best_same_polarity = True
            else:
                saw_conflict = True

    return saw_conflict and not best_same_polarity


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
    status: str = ""  # "passed" | "failed" | "insufficient_evidence" | "inconclusive" | "unsupported" | "not_applicable" | "not_run"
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
    outcome: str = "passed"  # passed | failed | insufficient_evidence | inconclusive | not_applicable | not_run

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

        analysis = plan_dependencies.get("analysis") if isinstance(plan_dependencies, dict) else {}
        analysis = analysis if isinstance(analysis, dict) else {}
        query = str(plan_dependencies.get("query") or "")
        is_comparison = bool(analysis.get("is_comparison"))
        target_entities = list(analysis.get("target_entities") or (extract_target_entities(query) if query else []))
        required_dimensions = list(
            analysis.get("required_dimensions")
            or (extract_required_dimensions(query, is_comparison=is_comparison) if query else [])
        )
        freshness_needed = bool(analysis.get("freshness_needed") or False)
        is_retrieval_node = isinstance(output, dict) and "passages_retrieved" in output
        is_clarification = isinstance(output, dict) and bool(output.get("clarification_requested"))

        # Task-specific verifiers
        if task_type == "arithmetic":
            if provider == "deterministic":
                _add(self._arithmetic_check(node_id, output))
            elif provider in ("mock", "huggingface", "gemini") and not is_retrieval_node:
                _add(self._arithmetic_text_check(query, output))

        if task_type in ("document_qa", "current_facts", "technical_diagnosis") and provider != "multimodal":
            _add(self._source_support_check(node_id, output))
            _add(self._document_grounding_check(node_id, output))

        # Independent semantic & provenance checks on non-retrieval answer/verifier nodes
        if provider in ("mock", "huggingface", "gemini", "verifier") and not is_retrieval_node and not is_clarification:
            has_attached_evidence = bool(output.get("passages") or output.get("sources")) if isinstance(output, dict) else False
            evidence_assessment = output.get("evidence_assessment") if isinstance(output, dict) else None

            # Also run on comparison / evidence-needy tasks even if task_type == "general"
            if (has_attached_evidence or evidence_assessment or (is_comparison and required_dimensions)) and query:
                _add(
                    self._evidence_relevance_check(
                        query=query,
                        output=output,
                        target_entities=target_entities,
                        required_dimensions=required_dimensions,
                        freshness_needed=freshness_needed,
                        uploaded_docs=plan_dependencies.get("uploaded_docs"),
                    )
                )
            if has_attached_evidence:
                _add(self._citation_correctness_check(output))
                _add(self._factual_support_check(output, query=query))
                _add(
                    self._conflict_resolution_check(
                        output=output,
                        evidence_assessment=evidence_assessment if isinstance(evidence_assessment, dict) else None,
                    )
                )
            if required_dimensions and len(required_dimensions) >= 2:
                _add(self._request_coverage_check(output, required_dimensions, target_entities))

        # Consistency check across model outputs (never treat raw retrieval passages as conflicting answers)
        if provider in ("mock", "huggingface", "gemini") and not is_retrieval_node:
            _add(self._consistency_check(node_id, output, all_results))

        has_failed = any((not c.passed) or c.status == "failed" for c in checks)
        has_insufficient = any(c.status in ("insufficient_evidence", "unsupported") and c.name in ("evidence_relevance", "document_grounding", "source_support") for c in checks)
        has_inconc = any(c.status == "inconclusive" for c in checks)
        passed = not has_failed
        if has_failed:
            outcome = "failed"
        elif has_insufficient and task_type in ("document_qa", "current_facts", "technical_diagnosis"):
            outcome = "insufficient_evidence"
        elif has_inconc:
            outcome = "inconclusive"
        else:
            outcome = "passed"

        return VerificationResult(
            node_id=node_id,
            task_type=task_type,
            passed=passed,
            checks=checks,
            evidence=evidence,
            outcome=outcome,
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

    def _arithmetic_text_check(
        self, query: str, output: Dict[str, Any]
    ) -> VerificationCheck:
        """Check whether an LLM output on an arithmetic query matches deterministic AST evaluation."""
        from api.app.analyzer import extract_arithmetic_expression
        from api.app.tools.calculator import CalculatorError, evaluate

        expr = extract_arithmetic_expression(query or "")
        text = str((output or {}).get("text") or "").strip()
        if not expr:
            return VerificationCheck(
                name="arithmetic",
                passed=True,
                status="unsupported",
                method="deterministic",
                reason="could not extract arithmetic expression from query",
            )
        try:
            expected = evaluate(expr)
        except CalculatorError as exc:
            return VerificationCheck(
                name="arithmetic",
                passed=False,
                status="failed",
                method="deterministic",
                reason=f"could not re-verify: {exc}",
            )

        nums = _extract_numbers(text)
        expected_str = str(expected)
        matched = False
        for n in nums:
            try:
                if float(n) == float(expected):
                    matched = True
                    break
            except ValueError:
                continue
        return VerificationCheck(
            name="arithmetic",
            passed=matched,
            status="passed" if matched else "failed",
            method="deterministic",
            reason=None if matched else f"model response does not contain exact arithmetic value {expected_str}",
            evidence={"expression": expr, "expected": expected},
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
        polarity_contradiction = False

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
                if has_clause_polarity_conflict(snippet, answer_text):
                    polarity_contradiction = True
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
                else (
                    "answer polarity contradicts retrieved passage"
                    if polarity_contradiction
                    else "answer lacks multi-term or numeric alignment with retrieved passages"
                )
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

    def _evidence_relevance_check(
        self,
        *,
        query: str,
        output: Dict[str, Any],
        target_entities: List[str],
        required_dimensions: List[str],
        freshness_needed: bool,
        uploaded_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> VerificationCheck:
        """Check whether attached passages/sources actually align with request entities & dimensions."""
        passages = list(output.get("passages") or [])
        sources = list(output.get("sources") or [])
        ea = output.get("evidence_assessment") if isinstance(output.get("evidence_assessment"), dict) else None
        if ea and ea.get("quality") == "irrelevant" and not passages:
            return VerificationCheck(
                name="evidence_relevance",
                passed=False,
                status="failed",
                method="deterministic",
                reason="retrieved evidence was rejected as irrelevant to the request entities",
                evidence={"rejected_source_ids": ea.get("rejected_source_ids", []), "missing_entities": ea.get("missing_entities", [])},
            )
        if not passages and not sources:
            return VerificationCheck(
                name="evidence_relevance",
                passed=True,
                status="insufficient_evidence",
                method="deterministic",
                reason="no relevant evidence passages attached",
            )
        eval_res = assess_evidence_quality(
            query=query,
            passages=passages,
            sources=sources,
            target_entities=target_entities,
            required_dimensions=required_dimensions,
            freshness_needed=freshness_needed,
            uploaded_docs=uploaded_docs,
        )
        if eval_res["quality"] == "irrelevant":
            return VerificationCheck(
                name="evidence_relevance",
                passed=False,
                status="failed",
                method="deterministic",
                reason=(
                    f"attached passages/sources do not align with request entities ({', '.join(eval_res['missing_entities'][:4])})"
                ),
                evidence={
                    "rejected_source_ids": [s.get("source_id") for s in eval_res["rejected_sources"] if isinstance(s, dict)],
                    "missing_entities": eval_res["missing_entities"],
                },
            )
        if eval_res["freshness_stale"]:
            ans_lower = str(output.get("text") or "").lower()
            discloses_stale = is_honest_disclosure(ans_lower) or any(
                c in ans_lower for c in ("stale", "outdated", "older", "as of 202", "not current", "limited")
            )
            if not discloses_stale:
                return VerificationCheck(
                    name="evidence_relevance",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason="; ".join(eval_res["freshness_notes"]),
                    evidence={"freshness_stale": True},
                )
        return VerificationCheck(
            name="evidence_relevance",
            passed=True,
            status="passed",
            method="deterministic",
            reason=f"evidence aligned with {len(eval_res['matched_entities'])} target entity term(s)",
            evidence={
                "quality": eval_res["quality"],
                "matched_entities": eval_res["matched_entities"],
                "missing_dimensions": eval_res["missing_dimensions"],
            },
        )

    def _request_coverage_check(
        self,
        output: Dict[str, Any],
        required_dimensions: List[str],
        target_entities: List[str],
    ) -> VerificationCheck:
        """Check whether the answer addresses all requested dimensions and target entities."""
        text = str(output.get("text") or "").strip()
        if not text:
            return VerificationCheck(
                name="request_coverage",
                passed=False,
                status="failed",
                method="deterministic",
                reason="empty answer cannot satisfy required coverage",
            )
        t_low = text.lower()
        t_toks = _content_tokens(text)
        missing_dims = [d for d in required_dimensions if not _dimension_matched(d, t_low, t_toks)]

        missing_ents = [
            e
            for e in target_entities[:4]
            if len(e) >= 3 and e.lower() not in t_toks and not re.search(rf"\b{re.escape(e.lower())}\b", t_low)
        ]
        # Allow abstention / explicit unavailability disclosure if no passages existed
        is_limitation = any(
            cue in t_low
            for cue in ("insufficient evidence", "no supporting evidence", "cannot compare", "not enough evidence", "unverified")
        )
        if missing_dims and not is_limitation:
            return VerificationCheck(
                name="request_coverage",
                passed=False,
                status="failed",
                method="heuristic",
                reason=f"answer omitted required dimension(s): {', '.join(missing_dims)}",
                evidence={"missing_dimensions": missing_dims, "missing_entities": missing_ents},
            )
        if len(target_entities) >= 2 and len(missing_ents) >= len(target_entities[:4]) and not is_limitation:
            return VerificationCheck(
                name="request_coverage",
                passed=False,
                status="failed",
                method="heuristic",
                reason=f"answer does not address target subject(s): {', '.join(missing_ents)}",
                evidence={"missing_entities": missing_ents},
            )
        return VerificationCheck(
            name="request_coverage",
            passed=True,
            status="passed",
            method="heuristic",
            reason=f"addressed {len(required_dimensions)} requested dimension(s)",
        )

    def _citation_correctness_check(self, output: Dict[str, Any]) -> VerificationCheck:
        """Validate inline citations map to retrieved sources and match their cited content."""
        text = str(output.get("text") or "").strip()
        sources = list(output.get("sources") or [])
        passages = list(output.get("passages") or [])
        if not text:
            return VerificationCheck(
                name="citation_correctness",
                passed=True,
                status="not_applicable",
                method="deterministic",
            )

        by_key: Dict[str, Dict[str, Any]] = {}
        by_key_snippets: Dict[str, str] = {}
        for s in sources:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("source_id") or "").strip().lower()
            title = str(s.get("title") or "").strip().lower()
            if sid:
                by_key[sid] = s
            if title:
                by_key[title] = s
        for p in passages:
            if not isinstance(p, dict):
                continue
            sid = str(p.get("source_id") or "").strip().lower()
            title = str(p.get("source_title") or "").strip().lower()
            snip = str(p.get("snippet") or "")
            if sid:
                by_key_snippets[sid] = (by_key_snippets.get(sid, "") + " " + snip).strip()
            if title:
                by_key_snippets[title] = (by_key_snippets.get(title, "") + " " + snip).strip()

        # Find explicit [Bracket] citations excluding system banners like [Demo Fixture]
        cited_labels = [
            m.strip()
            for m in re.findall(r"\[([^\[\]\n]{2,80})\]", text)
            if not m.strip().lower().startswith(("demo fixture", "simulated", "unverified", "note"))
        ]
        if not cited_labels:
            return VerificationCheck(
                name="citation_correctness",
                passed=True,
                status="passed",
                method="deterministic",
                reason="no inline source labels requiring claim-to-citation binding",
            )

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        for lbl in cited_labels:
            lbl_low = lbl.lower()
            # Ignore Markdown link labels like [text](url)
            if re.search(rf"\[{re.escape(lbl)}\]\(https?://", text):
                continue

            sub_labels = [p.strip() for p in re.split(r"\s*[,;]\s*", lbl_low) if p.strip()]
            matched_keys: List[str] = []
            for part in sub_labels or [lbl_low]:
                m_idx = re.match(r"^(?:sources?\s*)(\d+)$", part)
                if m_idx:
                    idx = int(m_idx.group(1))
                    if 1 <= idx <= len(sources) and isinstance(sources[idx - 1], dict):
                        src_key = str(
                            sources[idx - 1].get("source_id")
                            or sources[idx - 1].get("title")
                            or ""
                        ).strip().lower()
                        if src_key:
                            matched_keys.append(src_key)
                            continue
                    if by_key:
                        return VerificationCheck(
                            name="citation_correctness",
                            passed=False,
                            status="failed",
                            method="deterministic",
                            reason=f"cited source '[{lbl}]' index is out of range for retrieved sources",
                        )
                mk = next((k for k in by_key if k == part or k in part or part in k), None)
                if not mk and by_key:
                    return VerificationCheck(
                        name="citation_correctness",
                        passed=False,
                        status="failed",
                        method="deterministic",
                        reason=f"cited source '[{lbl}]' not found in retrieved sources",
                    )
                if mk:
                    matched_keys.append(mk)

            snip_parts = [by_key_snippets[k] for k in matched_keys if k in by_key_snippets]
            if snip_parts:
                snip_text = " ".join(snip_parts)
                snip_tokens = _content_tokens(snip_text)
                snip_nums = _extract_numbers(snip_text)
                for sent in sentences:
                    if f"[{lbl}]" not in sent:
                        continue
                    cleaned_sent = sent.replace(f"[{lbl}]", "")
                    sent_tokens = _content_tokens(cleaned_sent) - {"according", "additional", "context", "source", "sources"}
                    if len(sent_tokens) >= 3 and snip_tokens:
                        if not (sent_tokens & snip_tokens):
                            return VerificationCheck(
                                name="citation_correctness",
                                passed=False,
                                status="failed",
                                method="heuristic",
                                reason=f"citation '[{lbl}]' does not support the claim in that sentence",
                            )
                        sent_nums = _extract_numbers(cleaned_sent)
                        if snip_nums and sent_nums and sent_nums.isdisjoint(snip_nums):
                            return VerificationCheck(
                                name="citation_correctness",
                                passed=False,
                                status="failed",
                                method="heuristic",
                                reason=f"numeric claim next to '[{lbl}]' mismatches source values",
                            )
        return VerificationCheck(
            name="citation_correctness",
            passed=True,
            status="passed",
            method="heuristic",
            reason="inline citations align with retrieved sources",
        )

    def _factual_support_check(
        self, output: Dict[str, Any], *, query: str = ""
    ) -> VerificationCheck:
        """Detect material numeric/factual claims in answer sentences absent from retrieved passages."""
        passages = list(output.get("passages") or [])
        text = str(output.get("text") or "").strip()
        if not passages or not text:
            return VerificationCheck(
                name="factual_support",
                passed=True,
                status="insufficient_evidence" if not passages else "not_applicable",
                method="deterministic",
            )
        all_snip_text = " ".join(str(p.get("snippet") or "") for p in passages)
        all_snip_tokens = _content_tokens(all_snip_text)
        all_snip_nums = _extract_numbers(all_snip_text)
        query_tokens = _content_tokens(query) if query else set()
        evidence_only_tokens = all_snip_tokens - query_tokens
        provenance_meta = " ".join(
            f"{p.get('source_title') or ''} {p.get('filename') or ''} "
            f"{p.get('page_number') or ''} {p.get('chunk_id') or ''} {p.get('timestamp') or ''}"
            for p in passages
        ) + " " + " ".join(
            f"{s.get('title') or ''} {s.get('filename') or ''} {s.get('timestamp') or ''}"
            for s in (output.get("sources") or [])
            if isinstance(s, dict)
        )
        allowed_nums = all_snip_nums | _extract_numbers(provenance_meta) | _extract_numbers(query)

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        for sent in sentences:
            if sent.startswith("#") or sent.endswith(":"):
                continue
            low = sent.lower()
            s_nums = _extract_numbers(sent)
            # Catch fabricated numeric metrics/SLAs/prices BEFORE exempting honest disclosure cues
            # so disclaimer+hallucination traps cannot bypass factual support checks.
            if s_nums and not s_nums.issubset(allowed_nums) and not any(
                any(num in str(pn) or str(pn) in num for pn in allowed_nums) for num in s_nums
            ):
                return VerificationCheck(
                    name="factual_support",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason=f"answer includes numeric metric(s) {sorted(s_nums - allowed_nums)} unsupported by retrieved passages",
                )
            if is_honest_disclosure(sent) or any(
                cue in low
                for cue in (
                    "verified synthesis across",
                    "missing dimensions",
                    "conflicting evidence",
                    "supported by retrieved",
                    "inference derived",
                    "not found in retrieved",
                )
            ):
                continue
            s_toks = _content_tokens(sent) - {"according", "additional", "context", "source", "sources"}
            # Catch substantive declarative sentence with zero overlap or borrowing ONLY query keywords without evidence terms
            if len(s_toks) >= 6 and len(s_toks & all_snip_tokens) == 0:
                return VerificationCheck(
                    name="factual_support",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason="answer contains a substantive factual claim ungrounded in retrieved passages",
                )
            non_query_claim_toks = s_toks - query_tokens
            if (
                query_tokens
                and len(evidence_only_tokens) >= 3
                and len(s_toks) >= 6
                and len(non_query_claim_toks) >= 4
                and len(non_query_claim_toks & evidence_only_tokens) == 0
                and not (s_nums and s_nums.issubset(allowed_nums))
            ):
                return VerificationCheck(
                    name="factual_support",
                    passed=False,
                    status="failed",
                    method="heuristic",
                    reason="answer overlaps query terms but asserts factual claims absent from retrieved passage evidence",
                )
        return VerificationCheck(
            name="factual_support",
            passed=True,
            status="passed",
            method="heuristic",
            reason="material claims and numbers trace to retrieved passages",
        )

    def _conflict_resolution_check(
        self,
        *,
        output: Dict[str, Any],
        evidence_assessment: Optional[Dict[str, Any]],
    ) -> VerificationCheck:
        """Ensure conflicting retrieved sources are acknowledged rather than silenced."""
        conflicts = list((evidence_assessment or {}).get("conflicts") or [])
        if not conflicts:
            return VerificationCheck(
                name="conflict_resolution",
                passed=True,
                status="not_applicable",
                method="deterministic",
            )
        text_low = str(output.get("text") or "").lower()
        acknowledges = any(
            cue in text_low
            for cue in (
                "conflict",
                "disagree",
                "differ",
                "however",
                "versus",
                "while ",
                "uncertain",
                "inconsistent",
                "contradict",
                "whereas",
                "newer",
                "older",
            )
        )
        if not acknowledges:
            return VerificationCheck(
                name="conflict_resolution",
                passed=False,
                status="failed",
                method="deterministic",
                reason="retrieved sources conflict, but answer presented a single claim without noting disagreement",
                evidence={"conflicts": conflicts[:3]},
            )
        return VerificationCheck(
            name="conflict_resolution",
            passed=True,
            status="passed",
            method="deterministic",
            reason="answer explicitly surfaced conflicting evidence/uncertainty",
        )

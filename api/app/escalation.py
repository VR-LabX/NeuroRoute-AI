"""Escalation / Termination Controller (Stage 6 of the pipeline).

On failed verification, transient node failure, or low confidence, performs
targeted, bounded recovery (adding missing retrieval, switching to a healthy
alternative model adapter, upgrading tier, or adding independent verification)
ONLY while budgets and round limits allow. Otherwise abstains or terminates
transparently. All bounds are enforced outside any LLM.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional, Set

from api.app.adapters.base import registry as adapter_registry
from api.app.analyzer import extract_arithmetic_expression, is_evidence_required
from api.app.retrieval.evidence_gate import rewrite_retrieval_query
from api.app.verification import is_honest_disclosure
from packages.shared_schemas.schemas import AgentRole, Node, Plan, RecoveryFeedback


def _as_dict(entry: Any) -> Dict[str, Any]:
    if isinstance(entry, dict):
        return entry
    return {
        "node_id": getattr(entry, "node_id", None),
        "task_type": getattr(entry, "task_type", None),
        "passed": getattr(entry, "passed", True),
        "checks": [
            {
                "name": getattr(c, "name", ""),
                "passed": getattr(c, "passed", True),
                "status": getattr(c, "status", "passed" if getattr(c, "passed", True) else "failed"),
                "reason": getattr(c, "reason", None),
            }
            for c in (getattr(entry, "checks", None) or [])
        ],
    }


class EscalationController:
    """Decides whether to escalate, recover, terminate, or abstain."""

    def __init__(
        self,
        max_retries: int = 2,
        max_cost_usd: float = 1.00,
        current_cost_usd: float = 0.0,
    ) -> None:
        self.max_retries = max_retries
        self.max_cost_usd = max_cost_usd
        self.current_cost_usd = current_cost_usd
        self.escalation_count = 0
        self.attempted_strategies: Set[str] = set()
        self.attempted_components: Set[str] = set()
        self.seen_failure_signatures: Set[tuple] = set()

    @staticmethod
    def classify_failure(
        *,
        verif_dicts: List[Dict[str, Any]],
        results: Dict[str, Any],
        task_type: str,
        evidence_required: bool,
    ) -> tuple[str, List[str]]:
        """Classify failure into a structured taxonomy with exact failed check/node names."""
        failed_names: List[str] = []
        unsupported_names: List[str] = []
        inconclusive = False

        for v in verif_dicts:
            for c in (v.get("checks") or []):
                cname = str(c.get("name") or "")
                cstatus = str(c.get("status") or "")
                cpassed = bool(c.get("passed", True))
                if not cpassed or cstatus == "failed":
                    failed_names.append(cname)
                elif cstatus == "inconclusive":
                    inconclusive = True
                elif cstatus in ("unsupported", "insufficient_evidence"):
                    unsupported_names.append(cname)

        failed_set = set(failed_names)
        if "evidence_relevance" in failed_set:
            return "retrieval_irrelevant", failed_names
        if "conflict_resolution" in failed_set:
            return "evidence_conflict", failed_names
        if "citation_correctness" in failed_set or "source_support" in failed_set:
            return "citation_invalid", failed_names
        if "request_coverage" in failed_set:
            return "missing_required_coverage", failed_names
        if any(x in failed_set for x in ("factual_support", "document_grounding", "evidence_sufficiency")):
            return "unsupported_claim", failed_names
        if "schema" in failed_set:
            return "schema_invalid", failed_names

        # Check active node failures
        for nid, r in results.items():
            if r.get("status") == "failed":
                provider = r.get("provider")
                out = r.get("output") if isinstance(r.get("output"), dict) else {}
                if provider == "deterministic" or "passages_retrieved" in out or r.get("component_type") == "retrieval":
                    failed_names.append(nid)
                    return "tool_failure", failed_names
                failed_names.append(nid)
                return "model_failure", failed_names

        # Check research coverage / insufficient evidence
        for r in results.values():
            out = r.get("output") if isinstance(r.get("output"), dict) else {}
            cov = out.get("research_coverage") or out.get("evidence_quality")
            if cov == "irrelevant":
                return "retrieval_irrelevant", failed_names or ["evidence_relevance"]
            if cov == "conflicting":
                return "evidence_conflict", failed_names or ["conflict_resolution"]
            if cov == "partial":
                ea = out.get("evidence_assessment") if isinstance(out.get("evidence_assessment"), dict) else {}
                if ea.get("missing_dimensions"):
                    return "missing_required_coverage", failed_names or ["request_coverage"]

        if (
            evidence_required or task_type in ("document_qa", "current_facts", "technical_diagnosis")
        ) and any(n in unsupported_names for n in ("document_grounding", "source_support", "evidence_relevance")):
            return "evidence_insufficient", unsupported_names

        if inconclusive:
            return "verification_inconclusive", ["consistency"]
        return "low_confidence", failed_names or unsupported_names

    def decide(
        self,
        confidence: Dict[str, Any],
        results: Dict[str, Any],
        plan: Plan,
        task_type: str,
        verification_results: Optional[Iterable[Any]] = None,
    ) -> Dict[str, Any]:
        """Return a structured recovery, termination, or abstention decision."""
        verif_dicts = [_as_dict(v) for v in (verification_results or [])]
        verif_failed = any(not v.get("passed", True) for v in verif_dicts)
        verif_inconclusive = any(
            c.get("status") == "inconclusive"
            for v in verif_dicts
            for c in (v.get("checks") or [])
        )
        any_failed = any(r.get("status") == "failed" for r in results.values())
        rejected_actions: List[Dict[str, str]] = []

        # 1. Terminate if confidence met (or clarification intentionally requested), no failures, no failed verification
        deps = plan.dependencies or {}
        clarification_mode = bool(deps.get("analysis", {}).get("clarification_needed"))
        if (
            (confidence.get("passes_threshold", False) or (clarification_mode and any(r.get("status") == "completed" for r in results.values())))
            and not any_failed
            and not verif_failed
        ):
            return {
                "action": "terminate",
                "trigger": "none",
                "selected_action": "terminate",
                "rejected_actions": rejected_actions,
                "reason": (
                    "clarification requested cleanly for ambiguous input"
                    if clarification_mode and not confidence.get("passes_threshold", False)
                    else "confidence threshold met and verification passed with no failures"
                ),
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": "completed",
            }

        # Determine trigger clearly for trace/auditability
        if any_failed:
            trigger = "node_failure"
        elif verif_failed:
            trigger = "verification_failed"
        elif verif_inconclusive:
            trigger = "verification_inconclusive"
        else:
            trigger = "confidence_below_threshold"

        # 2. Check non-retryable permanent provider error before spending extra budget
        non_retryable_provider_err = next(
            (
                r
                for r in results.values()
                if r.get("provider") in ("huggingface", "gemini")
                and r.get("status") == "failed"
                and isinstance(r.get("output"), dict)
                and r.get("output", {}).get("retryable") is False
            ),
            None,
        )
        if non_retryable_provider_err is not None:
            http_status = non_retryable_provider_err.get("output", {}).get("http_status")
            error_type = non_retryable_provider_err.get("output", {}).get("error_type")
            stop = (
                "provider_credits_exhausted"
                if http_status == 402
                else (
                    "provider_rate_limited"
                    if http_status == 429
                    else (
                        "provider_auth_failed"
                        if http_status in (401, 403)
                        else (
                            "unsupported_media"
                            if error_type == "UnsupportedMedia"
                            else "provider_unavailable"
                        )
                    )
                )
            )
            rejected_actions.append(
                {
                    "action": "retry_or_escalate_provider",
                    "reason": f"non-retryable provider error ({stop}); must not loop or fall back to fake answer",
                }
            )
            return {
                "action": "abstain",
                "trigger": trigger,
                "selected_action": "abstain_permanent_provider_error",
                "rejected_actions": rejected_actions,
                "reason": non_retryable_provider_err.get("error")
                or "Provider authentication, billing, or media validation error",
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": stop,
            }

        # 3. Budget exhausted check (including legacy test max_cost_usd == 0.0 -> abstain)
        if self.current_cost_usd >= self.max_cost_usd:
            rejected_actions.append(
                {
                    "action": "escalate",
                    "reason": f"cost budget reached (${self.current_cost_usd:.4f} >= ${self.max_cost_usd:.4f})",
                }
            )
            return {
                "action": "abstain",
                "trigger": trigger,
                "selected_action": "abstain_budget_exhausted",
                "rejected_actions": rejected_actions,
                "reason": "budget exhausted before confidence threshold",
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": "budget_exhausted",
            }

        # 3b. Valid epistemic abstention when live search is unavailable and
        # the completed model response already disclosed the evidence gap cleanly.
        constraints_lower = [str(c).lower() for c in (deps.get("constraints_applied") or [])]
        analysis_meta = deps.get("analysis", {}) if isinstance(deps.get("analysis"), dict) else {}
        live_unavailable = (
            task_type == "current_facts"
            and (
                any("live_web_search" in c for c in constraints_lower)
                or bool(analysis_meta.get("freshness_needed"))
            )
        )
        completed_texts = [
            str((results.get(n.node_id) or {}).get("output", {}).get("text") or "").strip()
            for n in plan.nodes
            if n.component_type == "model"
            and results.get(n.node_id, {}).get("status") == "completed"
            and isinstance(results.get(n.node_id, {}).get("output"), dict)
            and results.get(n.node_id, {}).get("output", {}).get("text")
        ]
        if (
            live_unavailable
            and not any_failed
            and not verif_failed
            and completed_texts
            and is_honest_disclosure(completed_texts[-1])
        ):
            rejected_actions.append(
                {
                    "action": "escalate",
                    "reason": "live external search unavailable and model already provided an honest epistemic disclosure",
                }
            )
            return {
                "action": "abstain",
                "trigger": "epistemic_unavailable",
                "selected_action": "abstain_epistemic_unavailable",
                "rejected_actions": rejected_actions,
                "reason": "required live external evidence is unavailable; returning honest epistemic abstention without extra escalation",
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": "abstained_insufficient_evidence",
            }

        # 4. Max escalation rounds check
        if self.escalation_count >= self.max_retries:
            rejected_actions.append(
                {
                    "action": "escalate",
                    "reason": f"max escalation rounds reached ({self.escalation_count} >= {self.max_retries})",
                }
            )
            return {
                "action": "abstain",
                "trigger": trigger,
                "selected_action": "abstain_max_escalations",
                "rejected_actions": rejected_actions,
                "reason": "maximum escalation attempts reached",
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": (
                    "escalation_incomplete"
                    if (any_failed or (verif_failed and self.escalation_count > 0))
                    else "max_escalations_reached"
                ),
            }

        # 5. Deterministic arithmetic failures never fall back to an LLM
        if any_failed and task_type == "arithmetic":
            rejected_actions.append(
                {
                    "action": "llm_fallback",
                    "reason": "deterministic arithmetic failed and cannot be solved reliably by LLM fallback",
                }
            )
            return {
                "action": "abstain",
                "trigger": trigger,
                "selected_action": "abstain_computation_failed",
                "rejected_actions": rejected_actions,
                "reason": "deterministic calculation failed and cannot be recovered by model",
                "additional_nodes": [],
                "superseded_node_ids": [],
                "stop_reason": "computation_failed",
            }

        deps = plan.dependencies or {}
        query = deps.get("query", "")
        analysis = deps.get("analysis", {}) if isinstance(deps.get("analysis"), dict) else {}
        uploaded_docs = deps.get("uploaded_docs", [])
        allowed_tools = deps.get("allowed_tools")
        evidence_required = is_evidence_required(
            analysis.get("evidence_required"),
            task_type,
        )
        failure_reason, failed_check_names = self.classify_failure(
            verif_dicts=verif_dicts,
            results=results,
            task_type=task_type,
            evidence_required=evidence_required,
        )
        failure_sig = (failure_reason, tuple(sorted(set(failed_check_names))))
        no_progress_repeated = failure_sig in self.seen_failure_signatures
        if no_progress_repeated:
            rejected_actions.append(
                {
                    "action": "repeat_previous_recovery",
                    "reason": f"identical failure signature '{failure_reason}' recurred with no progress; switching strategy or stopping",
                }
            )
        recovery_feedback = self.build_recovery_feedback(
            round_num=self.escalation_count + 1,
            trigger=trigger,
            verif_dicts=verif_dicts,
            results=results,
            confidence=confidence,
            plan=plan,
            failure_reason=failure_reason,
        )

        failed_node_ids = [
            n.node_id
            for n in plan.nodes
            if results.get(n.node_id, {}).get("status") == "failed"
        ]
        failed_model_components = {
            n.component
            for n in plan.nodes
            if n.component_type == "model"
            and results.get(n.node_id, {}).get("status") == "failed"
        }

        completed_model_nodes = [
            n
            for n in plan.nodes
            if n.component_type == "model"
            and results.get(n.node_id, {}).get("status") == "completed"
            and isinstance(results.get(n.node_id, {}).get("output"), dict)
            and results.get(n.node_id, {}).get("output", {}).get("text")
        ]
        has_model = len(completed_model_nodes) > 0
        latest_model_ids = (
            [completed_model_nodes[-1].node_id]
            if completed_model_nodes
            else list(failed_node_ids)
        )

        completed_retrieval_ids = [
            n.node_id
            for n in plan.nodes
            if n.component_type == "retrieval"
            and results.get(n.node_id, {}).get("status") == "completed"
        ]
        has_retrieval = len(completed_retrieval_ids) > 0 or any(
            isinstance(r.get("output"), dict) and "passages" in r.get("output", {})
            for r in results.values()
        )

        strong_comp = self._strong_model_component(
            plan,
            allowed_tools=allowed_tools,
            exclude_components=failed_model_components | self.attempted_components,
        )
        fallback_model_comp = strong_comp or self._alternative_model_component(
            plan,
            allowed_tools=allowed_tools,
            exclude_components=failed_model_components,
        ) or next(
            (n.component for n in plan.nodes if n.component_type == "model" and self._is_component_allowed(n.component, allowed_tools)),
            None,
        )

        # Strategy A0: Deterministic arithmetic tool recovery when an LLM answered an arithmetic query without calculator
        extracted_expr = extract_arithmetic_expression(query)
        has_calc_completed = any(
            n.component == "calculator"
            and results.get(n.node_id, {}).get("status") == "completed"
            for n in plan.nodes
        )
        if (
            extracted_expr is not None
            and not has_calc_completed
            and "run_deterministic_tool" not in self.attempted_strategies
            and not no_progress_repeated
        ):
            if not self._is_component_allowed("calculator", allowed_tools):
                rejected_actions.append(
                    {
                        "action": "run_deterministic_tool",
                        "reason": "calculator excluded by allowed_tools",
                    }
                )
            else:
                self.escalation_count += 1
                self.attempted_strategies.add("run_deterministic_tool")
                self.attempted_components.add("calculator")
                self.seen_failure_signatures.add(failure_sig)
                existing_ids = {n.node_id for n in plan.nodes}
                calc_id = self._unique_id("calculator-esc", self.escalation_count, existing_ids)
                calc_node = Node(
                    node_id=calc_id,
                    component_type="calculator",
                    component="calculator",
                    agent_role=AgentRole.TOOL,
                    input={
                        "expression": extracted_expr,
                        "original_query": query,
                        "node_id": calc_id,
                    },
                    depends_on=list(latest_model_ids),
                    timeout_ms=5000,
                    max_retries=1,
                    validators=["arithmetic_schema"],
                )
                return {
                    "action": "escalate",
                    "trigger": trigger,
                    "failure_reason": failure_reason,
                    "failed_checks": failed_check_names,
                    "selected_action": "run_deterministic_tool",
                    "rejected_actions": rejected_actions,
                    "reason": (
                        f"arithmetic expression '{extracted_expr}' detected after {failure_reason}; "
                        "routing recovery to deterministic AST calculator ($0.00)"
                    ),
                    "additional_nodes": [calc_node],
                    "superseded_node_ids": [n.node_id for n in completed_model_nodes],
                    "stop_reason": "escalation_tool",
                }

        # Strategy A: Evidence-needy request executed without retrieval -> add retrieval + strong model
        if task_type in ("document_qa", "current_facts", "technical_diagnosis") and not has_retrieval:
            if "add_retrieval" in self.attempted_strategies:
                rejected_actions.append(
                    {"action": "add_retrieval", "reason": "retrieval recovery already attempted"}
                )
            elif allowed_tools and (
                "vector-retrieval" not in allowed_tools or not fallback_model_comp or fallback_model_comp not in allowed_tools
            ):
                rejected_actions.append(
                    {"action": "add_retrieval", "reason": "required retrieval or model blocked by allowed_tools"}
                )
            elif fallback_model_comp:
                self.escalation_count += 1
                self.attempted_strategies.add("add_retrieval")
                self.attempted_components.add("vector-retrieval")
                self.attempted_components.add(fallback_model_comp)
                self.seen_failure_signatures.add(failure_sig)
                added = self._build_retrieval_model_nodes(
                    plan,
                    query=query,
                    uploaded_docs=uploaded_docs,
                    strong_component=fallback_model_comp,
                    source_node_ids=latest_model_ids,
                    task_type=task_type,
                    evidence_required=evidence_required,
                    recovery_feedback=recovery_feedback,
                )
                return {
                    "action": "escalate",
                    "trigger": trigger,
                    "failure_reason": failure_reason,
                    "failed_checks": failed_check_names,
                    "selected_action": "add_retrieval",
                    "rejected_actions": rejected_actions,
                    "reason": f"{task_type} lacked retrieval provenance; adding retrieval + {fallback_model_comp}",
                    "additional_nodes": added,
                    "superseded_node_ids": [n.node_id for n in completed_model_nodes],
                    "stop_reason": "escalation_retrieval",
                }

        # Strategy A2: Targeted retrieval recovery on irrelevant/insufficient/missing-dimension/conflicting evidence
        if (
            failure_reason in ("retrieval_irrelevant", "evidence_insufficient", "missing_required_coverage", "evidence_conflict")
            and not no_progress_repeated
            and "rewrite_and_reretrieve" not in self.attempted_strategies
            and self._is_component_allowed("vector-retrieval", allowed_tools)
            and fallback_model_comp
        ):
            target_entities = list(analysis.get("target_entities") or [])
            req_dims = list(analysis.get("required_dimensions") or [])
            missing_dims = []
            missing_ents = []
            for r in results.values():
                out = r.get("output") if isinstance(r.get("output"), dict) else {}
                ea = out.get("evidence_assessment") if isinstance(out.get("evidence_assessment"), dict) else {}
                missing_dims.extend(ea.get("missing_dimensions") or [])
                missing_ents.extend(ea.get("missing_entities") or [])
            rewrite_strategy = (
                "dimension_targeted"
                if failure_reason == "missing_required_coverage" or missing_dims
                else "entity_focused"
            )
            rewritten_q = rewrite_retrieval_query(
                original_query=query,
                target_entities=target_entities,
                missing_entities=missing_ents,
                missing_dimensions=missing_dims or req_dims,
                strategy=rewrite_strategy,
            )
            self.escalation_count += 1
            self.attempted_strategies.add("rewrite_and_reretrieve")
            self.attempted_components.add(fallback_model_comp)
            self.seen_failure_signatures.add(failure_sig)
            added = self._build_targeted_retrieval_nodes(
                plan,
                original_query=query,
                rewritten_query=rewritten_q,
                uploaded_docs=uploaded_docs,
                model_component=fallback_model_comp,
                include_verifier=not allowed_tools or "verifier" in allowed_tools,
                task_type=task_type,
                evidence_required=evidence_required,
                target_entities=target_entities,
                required_dimensions=req_dims,
                recovery_feedback=recovery_feedback,
                source_node_ids=latest_model_ids,
            )
            return {
                "action": "escalate",
                "trigger": trigger,
                "failure_reason": failure_reason,
                "failed_checks": failed_check_names,
                "selected_action": "targeted_retrieval_recovery",
                "rejected_actions": rejected_actions,
                "reason": (
                    f"{failure_reason} detected ({', '.join(failed_check_names[:3])}); "
                    f"retrying with {rewrite_strategy} query rewrite '{rewritten_q[:60]}' and clean filter"
                ),
                "additional_nodes": added,
                "superseded_node_ids": [n.node_id for n in completed_model_nodes],
                "stop_reason": "escalation_retrieval",
            }
        elif failure_reason in ("retrieval_irrelevant", "evidence_insufficient", "missing_required_coverage", "evidence_conflict"):
            rejected_actions.append(
                {
                    "action": "targeted_retrieval_recovery",
                    "reason": "rewritten retrieval already attempted or blocked; avoiding identical retry",
                }
            )

        # Strategy B: Initial model failed transiently -> switch to an alternative healthy model adapter
        if not has_model and not no_progress_repeated:
            alt_comp = self._alternative_model_component(
                plan,
                allowed_tools=allowed_tools,
                exclude_components=failed_model_components | self.attempted_components,
            )
            if not alt_comp:
                rejected_actions.append(
                    {
                        "action": "switch_model_adapter",
                        "reason": "no healthy alternative model adapter available inside allowlist",
                    }
                )
            elif "switch_model_adapter" in self.attempted_strategies and alt_comp in self.attempted_components:
                rejected_actions.append(
                    {
                        "action": "switch_model_adapter",
                        "reason": f"alternative adapter {alt_comp} already attempted",
                    }
                )
            else:
                self.escalation_count += 1
                self.attempted_strategies.add("switch_model_adapter")
                self.attempted_components.add(alt_comp)
                self.seen_failure_signatures.add(failure_sig)
                added = self._build_stronger_model_node(
                    plan,
                    query=query,
                    component=alt_comp,
                    source_node_ids=failed_node_ids,
                    task_type=task_type,
                    evidence_required=evidence_required,
                    recovery_feedback=recovery_feedback,
                )
                return {
                    "action": "escalate",
                    "trigger": trigger,
                    "failure_reason": failure_reason,
                    "failed_checks": failed_check_names,
                    "selected_action": "switch_model_adapter",
                    "rejected_actions": rejected_actions,
                    "reason": f"initial model step failed; switching to alternative adapter {alt_comp}",
                    "additional_nodes": added,
                    "superseded_node_ids": list(failed_node_ids),
                    "stop_reason": "escalation_stronger_model",
                }

        # Strategy C / D: Model produced output, but verification failed / inconclusive or confidence low
        needs_stronger_or_verify = (
            verif_failed
            or verif_inconclusive
            or confidence.get("level") in ("low", "insufficient")
            or not confidence.get("passes_threshold", False)
        )
        if has_model and needs_stronger_or_verify:
            # Never escalate blindly to stronger LLM without passages if retrieval was already rejected as irrelevant/empty
            retrieval_already_blocked = failure_reason == "retrieval_irrelevant" and "rewrite_and_reretrieve" in self.attempted_strategies
            already_stronger = any(
                n.component in ("mock-model-stronger", "hf-model", "gemini-model")
                for n in plan.nodes
            )
            already_verifier = any(
                n.component == "verifier"
                and results.get(n.node_id, {}).get("status") == "completed"
                for n in plan.nodes
            )
            include_verifier = not allowed_tools or "verifier" in allowed_tools

            shares_underlying_model = bool(
                strong_comp and self._shares_underlying_model_id(plan, results, strong_comp)
            )
            if (
                not no_progress_repeated
                and not retrieval_already_blocked
                and not already_stronger
                and strong_comp
                and not shares_underlying_model
                and strong_comp not in self.attempted_components
            ):
                if allowed_tools and strong_comp not in allowed_tools:
                    rejected_actions.append(
                        {
                            "action": "escalate_stronger_model",
                            "reason": f"{strong_comp} excluded by allowed_tools",
                        }
                    )
                else:
                    self.escalation_count += 1
                    self.attempted_strategies.add("escalate_stronger_model")
                    self.attempted_components.add(strong_comp)
                    self.seen_failure_signatures.add(failure_sig)
                    added = self._build_stronger_and_verifier_nodes(
                        plan,
                        query=query,
                        include_verifier=include_verifier and not already_verifier,
                        strong_component=strong_comp,
                        source_node_ids=latest_model_ids,
                        task_type=task_type,
                        evidence_required=evidence_required,
                        recovery_feedback=recovery_feedback,
                    )
                    return {
                        "action": "escalate",
                        "trigger": trigger,
                        "failure_reason": failure_reason,
                        "failed_checks": failed_check_names,
                        "selected_action": "escalate_stronger_model",
                        "rejected_actions": rejected_actions,
                        "reason": (
                            f"{failure_reason} triggered bounded escalation to {strong_comp}"
                            + (" + verifier" if include_verifier and not already_verifier else "")
                        ),
                        "additional_nodes": added,
                        "superseded_node_ids": [n.node_id for n in completed_model_nodes],
                        "stop_reason": (
                            "escalation_verification_failure"
                            if verif_failed
                            else "escalation_stronger_model"
                        ),
                    }
            else:
                if already_stronger:
                    rejected_actions.append(
                        {
                            "action": "escalate_stronger_model",
                            "reason": "stronger model tier already executed in this run",
                        }
                    )
                elif shares_underlying_model:
                    rejected_actions.append(
                        {
                            "action": "escalate_stronger_model",
                            "reason": f"{strong_comp} shares underlying model ID with executed model",
                        }
                    )

            if (
                not verif_failed
                and not retrieval_already_blocked
                and not already_verifier
                and "add_verifier" not in self.attempted_strategies
            ):
                if not include_verifier:
                    rejected_actions.append(
                        {
                            "action": "add_verifier",
                            "reason": "verifier excluded by allowed_tools",
                        }
                    )
                else:
                    self.escalation_count += 1
                    self.attempted_strategies.add("add_verifier")
                    self.seen_failure_signatures.add(failure_sig)
                    added = self._build_verification_node(
                        plan,
                        query=query,
                        source_node_ids=latest_model_ids,
                        task_type=task_type,
                        evidence_required=evidence_required,
                    )
                    return {
                        "action": "escalate",
                        "trigger": trigger,
                        "failure_reason": failure_reason,
                        "failed_checks": failed_check_names,
                        "selected_action": "add_verifier",
                        "rejected_actions": rejected_actions,
                        "reason": "adding independent verification node for low/inconclusive result",
                        "additional_nodes": added,
                        "superseded_node_ids": [],
                        "stop_reason": "escalation_verification",
                    }
            elif verif_failed and not already_verifier:
                rejected_actions.append(
                    {
                        "action": "add_verifier",
                        "reason": "independent verifier cannot repair an already-failed verification check without regenerated evidence",
                    }
                )
            elif already_verifier:
                rejected_actions.append(
                    {
                        "action": "add_verifier",
                        "reason": "independent verifier already executed",
                    }
                )

        # 6. No safe non-duplicate recovery action remains
        return {
            "action": "abstain",
            "trigger": trigger,
            "failure_reason": failure_reason,
            "failed_checks": failed_check_names,
            "selected_action": "abstain_no_safe_path",
            "rejected_actions": rejected_actions,
            "reason": f"{failure_reason}: insufficient evidence or failed verification with no safe non-duplicate recovery path remaining",
            "additional_nodes": [],
            "superseded_node_ids": [],
            "stop_reason": (
                "escalation_incomplete"
                if ((any_failed or verif_failed) and self.escalation_count > 0)
                else "abstained_insufficient_evidence"
            ),
        }

    @staticmethod
    def build_recovery_feedback(
        *,
        round_num: int,
        trigger: str,
        verif_dicts: List[Dict[str, Any]],
        results: Dict[str, Any],
        confidence: Dict[str, Any],
        plan: Plan,
        failure_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build structured failure/uncertainty feedback passed into a repair Solver."""
        failed_checks: List[str] = []
        unresolved_uncertainty: List[str] = []
        if failure_reason:
            failed_checks.append(f"failure_class={failure_reason}")

        for v in verif_dicts:
            for c in (v.get("checks") or []):
                name = c.get("name") or "verification_check"
                reason = c.get("reason")
                status = c.get("status")
                passed = c.get("passed", True)
                if status == "failed" or not passed:
                    failed_checks.append(f"{name}: {reason}" if reason else name)
                elif status in ("inconclusive", "unsupported"):
                    unresolved_uncertainty.append(
                        f"{name} ({status}): {reason}" if reason else f"{name} ({status})"
                    )

        for nid, r in results.items():
            if r.get("status") == "failed":
                err = r.get("error") or "node execution failed"
                failed_checks.append(f"{nid}: {err}")

        conf_level = confidence.get("level")
        if conf_level in ("low", "insufficient"):
            unresolved_uncertainty.append(f"confidence={conf_level}")

        prior_node_ids = [n.node_id for n in plan.nodes if n.node_id in results]
        return RecoveryFeedback(
            round=round_num,
            trigger=trigger,
            failed_checks=failed_checks[:6],
            unresolved_uncertainty=unresolved_uncertainty[:6],
            prior_node_ids=prior_node_ids,
        ).model_dump()

    @staticmethod
    def _shares_underlying_model_id(
        plan: Plan,
        results: Dict[str, Any],
        strong_component: str,
    ) -> bool:
        """Return True when strong_component resolves to the exact same model ID as an executed model node."""
        strong_ad = adapter_registry.get(strong_component)
        strong_model_id = getattr(strong_ad, "model", None) if strong_ad else None
        if not isinstance(strong_model_id, str) or not strong_model_id.strip():
            return False
        for node in plan.nodes:
            if node.component_type != "model" or node.component == strong_component:
                continue
            res = results.get(node.node_id) or {}
            if res.get("status") != "completed":
                continue
            prior_model_id = None
            out = res.get("output")
            if isinstance(out, dict):
                prior_model_id = out.get("model")
            if not prior_model_id:
                prior_ad = adapter_registry.get(node.component)
                prior_model_id = getattr(prior_ad, "model", None) if prior_ad else None
            if (
                isinstance(prior_model_id, str)
                and prior_model_id.strip()
                and prior_model_id.strip() == strong_model_id.strip()
            ):
                return True
        return False

    @staticmethod
    def _is_component_allowed(
        comp: str, allowed_tools: Optional[List[str]]
    ) -> bool:
        return not allowed_tools or comp in allowed_tools

    @staticmethod
    def _strong_model_component(
        plan: Plan,
        *,
        allowed_tools: Optional[List[str]] = None,
        exclude_components: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Resolve an eligible stronger model component respecting provider mode and exclusions."""
        excluded = exclude_components or set()

        # Respect explicit provider family already chosen for the plan first
        candidates: List[str] = []
        if any(n.component.startswith("gemini-model") for n in plan.nodes):
            candidates.extend(["gemini-model", "hf-model"])
        elif any(n.component.startswith("hf-model") for n in plan.nodes):
            candidates.extend(["hf-model", "gemini-model"])
        else:
            from api.app.config import get_settings

            cfg = get_settings()
            if cfg.app_env == "production" or not os.environ.get("PYTEST_CURRENT_TEST"):
                if cfg.use_live_gemini:
                    candidates.append("gemini-model")
                if cfg.use_live_hf:
                    candidates.append("hf-model")
            if not candidates:
                candidates.append("mock-model-stronger")

        for comp in candidates:
            if comp in excluded:
                continue
            if not EscalationController._is_component_allowed(comp, allowed_tools):
                continue
            if comp in ("gemini-model", "hf-model"):
                ad = adapter_registry.get(comp)
                if ad and ad.health_check():
                    return comp
            else:
                return comp

        if "mock-model-stronger" not in excluded and EscalationController._is_component_allowed(
            "mock-model-stronger", allowed_tools
        ):
            # Never fall back from an explicitly configured live provider error to mock-model-stronger
            used_live = any(
                n.component.startswith(("gemini-", "hf-")) for n in plan.nodes
            )
            if not used_live:
                return "mock-model-stronger"
        return None

    @staticmethod
    def _alternative_model_component(
        plan: Plan,
        *,
        allowed_tools: Optional[List[str]] = None,
        exclude_components: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Pick an alternative healthy model adapter after a transient failure (cross-provider first)."""
        excluded = exclude_components or set()
        used_live = any(n.component.startswith(("gemini-", "hf-")) for n in plan.nodes)
        failed_gemini = any(c.startswith("gemini-") for c in excluded)
        failed_hf = any(c.startswith("hf-") for c in excluded)

        if failed_gemini and not failed_hf:
            live_candidates = ["hf-model", "hf-model-light", "gemini-model", "gemini-model-light"]
        elif failed_hf and not failed_gemini:
            live_candidates = ["gemini-model", "gemini-model-light", "hf-model", "hf-model-light"]
        else:
            live_candidates = ["gemini-model", "hf-model", "gemini-model-light", "hf-model-light"]

        for comp in live_candidates:
            if comp in excluded:
                continue
            if not EscalationController._is_component_allowed(comp, allowed_tools):
                continue
            ad = adapter_registry.get(comp)
            if ad and ad.health_check():
                return comp

        if not used_live:
            for comp in ("mock-model-stronger", "mock-model"):
                if comp not in excluded and EscalationController._is_component_allowed(
                    comp, allowed_tools
                ):
                    return comp
        return None

    @staticmethod
    def _unique_id(prefix: str, round_num: int, existing_ids: Set[str]) -> str:
        candidate = f"{prefix}-{round_num}"
        idx = 1
        while candidate in existing_ids:
            candidate = f"{prefix}-{round_num}-{idx}"
            idx += 1
        existing_ids.add(candidate)
        return candidate

    def _build_targeted_retrieval_nodes(
        self,
        plan: Plan,
        *,
        original_query: str,
        rewritten_query: str,
        uploaded_docs: Optional[List[Dict[str, Any]]] = None,
        model_component: str = "mock-model-stronger",
        include_verifier: bool = True,
        task_type: str = "",
        evidence_required: bool = False,
        target_entities: Optional[List[str]] = None,
        required_dimensions: Optional[List[str]] = None,
        recovery_feedback: Optional[Dict[str, Any]] = None,
        source_node_ids: Optional[List[str]] = None,
    ) -> List[Node]:
        """Build a rewritten-query retrieval -> repair solver (-> verifier) recovery subgraph."""
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []

        ret_id = self._unique_id("retrieval-rewrite-esc", self.escalation_count, existing_ids)
        ret_deps = [nid for nid in (source_node_ids or []) if nid in existing_ids]
        new_nodes.append(
            Node(
                node_id=ret_id,
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": rewritten_query,
                    "original_query": original_query,
                    "collection": None,
                    "uploaded_docs": uploaded_docs or [],
                    "target_entities": target_entities or [],
                    "required_dimensions": required_dimensions or [],
                    "recovery_strategy": "rewrite_and_reretrieve",
                    "node_id": ret_id,
                },
                depends_on=ret_deps,
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
        )

        upstream_mm = [n.node_id for n in plan.nodes if n.component_type == "multimodal"]
        model_id = self._unique_id("model-repair-esc", self.escalation_count, existing_ids)
        solver_input: Dict[str, Any] = {
            "prompt": original_query,
            "sources": [],
            "node_id": model_id,
            "task_type": task_type,
            "evidence_required": evidence_required,
            "target_entities": target_entities or [],
            "required_dimensions": required_dimensions or [],
        }
        if recovery_feedback is not None:
            solver_input["recovery_feedback"] = recovery_feedback
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component=model_component,
                agent_role=AgentRole.SOLVER,
                input=solver_input,
                depends_on=[ret_id] + upstream_mm,
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )

        if include_verifier:
            ver_id = self._unique_id("verifier-esc", self.escalation_count, existing_ids)
            new_nodes.append(
                Node(
                    node_id=ver_id,
                    component_type="verifier",
                    component="verifier",
                    agent_role=AgentRole.VERIFIER,
                    input={
                        "prompt": original_query,
                        "sources": [],
                        "node_id": ver_id,
                        "task_type": task_type,
                        "evidence_required": evidence_required,
                        "target_entities": target_entities or [],
                        "required_dimensions": required_dimensions or [],
                    },
                    depends_on=[model_id, ret_id],
                    timeout_ms=6000,
                    max_retries=1,
                    validators=["verification_check"],
                )
            )
        return new_nodes

    def _build_retrieval_model_nodes(
        self,
        plan: Plan,
        query: str = "",
        uploaded_docs: Optional[List[Dict[str, Any]]] = None,
        strong_component: str = "mock-model-stronger",
        source_node_ids: Optional[List[str]] = None,
        task_type: str = "",
        evidence_required: bool = False,
        recovery_feedback: Optional[Dict[str, Any]] = None,
    ) -> List[Node]:
        """Build retrieval + stronger model nodes with provenance from prior nodes."""
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []

        ret_deps = [nid for nid in (source_node_ids or []) if nid in existing_ids]
        retrieval_id = self._unique_id("retrieval-esc", self.escalation_count, existing_ids)
        new_nodes.append(
            Node(
                node_id=retrieval_id,
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": query,
                    "uploaded_docs": uploaded_docs or [],
                    "node_id": retrieval_id,
                },
                depends_on=ret_deps,
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
        )

        upstream_mm = [
            n.node_id for n in plan.nodes if n.component_type == "multimodal"
        ]
        model_id = self._unique_id("model-stronger-esc", self.escalation_count, existing_ids)
        solver_input: Dict[str, Any] = {
            "prompt": query,
            "sources": [],
            "node_id": model_id,
            "task_type": task_type,
            "evidence_required": evidence_required,
        }
        if recovery_feedback is not None:
            solver_input["recovery_feedback"] = recovery_feedback
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component=strong_component,
                agent_role=AgentRole.SOLVER,
                input=solver_input,
                depends_on=[retrieval_id] + upstream_mm,
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )
        return new_nodes

    def _build_stronger_model_node(
        self,
        plan: Plan,
        query: str = "",
        component: str = "mock-model-stronger",
        source_node_ids: Optional[List[str]] = None,
        task_type: str = "",
        evidence_required: bool = False,
        recovery_feedback: Optional[Dict[str, Any]] = None,
    ) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        upstream_evidence = [
            n.node_id
            for n in plan.nodes
            if n.component_type in ("retrieval", "multimodal")
        ]
        provenance = [
            nid
            for nid in (source_node_ids or [])
            if nid in existing_ids and nid not in upstream_evidence
        ]
        model_id = self._unique_id("model-stronger-esc", self.escalation_count, existing_ids)
        solver_input: Dict[str, Any] = {
            "prompt": query,
            "sources": [],
            "node_id": model_id,
            "task_type": task_type,
            "evidence_required": evidence_required,
        }
        if recovery_feedback is not None:
            solver_input["recovery_feedback"] = recovery_feedback
        return [
            Node(
                node_id=model_id,
                component_type="model",
                component=component,
                agent_role=AgentRole.SOLVER,
                input=solver_input,
                depends_on=upstream_evidence + provenance,
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        ]

    def _build_stronger_and_verifier_nodes(
        self,
        plan: Plan,
        query: str = "",
        include_verifier: bool = True,
        strong_component: Optional[str] = None,
        source_node_ids: Optional[List[str]] = None,
        task_type: str = "",
        evidence_required: bool = False,
        recovery_feedback: Optional[Dict[str, Any]] = None,
    ) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []
        chosen_strong = strong_component or self._strong_model_component(plan) or "mock-model-stronger"

        upstream_evidence = [
            n.node_id
            for n in plan.nodes
            if n.component_type in ("retrieval", "multimodal")
        ]
        provenance = [
            nid
            for nid in (source_node_ids or [])
            if nid in existing_ids and nid not in upstream_evidence
        ]

        model_id = self._unique_id("model-stronger-esc", self.escalation_count, existing_ids)
        solver_input: Dict[str, Any] = {
            "prompt": query,
            "sources": [],
            "node_id": model_id,
            "task_type": task_type,
            "evidence_required": evidence_required,
        }
        if recovery_feedback is not None:
            solver_input["recovery_feedback"] = recovery_feedback
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component=chosen_strong,
                agent_role=AgentRole.SOLVER,
                input=solver_input,
                depends_on=upstream_evidence + provenance,
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )

        if include_verifier:
            ver_id = self._unique_id("verifier-esc", self.escalation_count, existing_ids)
            new_nodes.append(
                Node(
                    node_id=ver_id,
                    component_type="verifier",
                    component="verifier",
                    agent_role=AgentRole.VERIFIER,
                    input={
                        "prompt": query,
                        "sources": [],
                        "node_id": ver_id,
                        "task_type": task_type,
                        "evidence_required": evidence_required,
                    },
                    depends_on=[model_id] + upstream_evidence,
                    timeout_ms=6000,
                    max_retries=1,
                    validators=["verification_check"],
                )
            )
        return new_nodes

    def _build_verification_node(
        self,
        plan: Plan,
        query: str = "",
        source_node_ids: Optional[List[str]] = None,
        task_type: str = "",
        evidence_required: bool = False,
    ) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        verifier_id = self._unique_id("verifier-esc", self.escalation_count, existing_ids)

        evidence_deps = [
            n.node_id
            for n in plan.nodes
            if n.component_type in ("retrieval", "multimodal")
        ]
        model_deps = [
            nid for nid in (source_node_ids or []) if nid in existing_ids
        ] or [n.node_id for n in plan.nodes if n.component_type == "model"][-1:]
        return [
            Node(
                node_id=verifier_id,
                component_type="verifier",
                component="verifier",
                agent_role=AgentRole.VERIFIER,
                input={
                    "prompt": query,
                    "sources": [],
                    "node_id": verifier_id,
                    "task_type": task_type,
                    "evidence_required": evidence_required,
                },
                depends_on=model_deps + evidence_deps,
                timeout_ms=6000,
                max_retries=1,
                validators=["verification_check"],
            )
        ]

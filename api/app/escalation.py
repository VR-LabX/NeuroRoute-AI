"""Escalation / Termination Controller (Stage 6 of the pipeline).

On failed validation or low confidence, performs targeted repair (stronger
model, added retrieval, added verification) ONLY if budget remains. Otherwise
abstains or returns a qualified partial result. All bounds enforced outside
the model.
"""

from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import Node, NodeResult, Plan


class EscalationController:
    """Decides whether to escalate, repair, or terminate a run."""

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

    def decide(
        self,
        confidence: Dict[str, Any],
        results: Dict[str, Any],
        plan: Plan,
        task_type: str,
    ) -> Dict[str, Any]:
        """Return an escalation decision.

        Returns: {
            "action": "terminate" | "escalate" | "abstain",
            "reason": str,
            "additional_nodes": list[Node],  # nodes to add if escalating
            "stop_reason": str,
        }
        """
        # 1. If confidence is sufficient, terminate
        if confidence.get("passes_threshold", False) and not any(
            r.get("status") == "failed" for r in results.values()
        ):
            return {
                "action": "terminate",
                "reason": "confidence threshold met and no failures",
                "additional_nodes": [],
                "stop_reason": "completed",
            }

        # 2. If budget exhausted, abort
        if self.current_cost_usd >= self.max_cost_usd:
            return {
                "action": "abstain",
                "reason": "budget exhausted before confidence threshold",
                "additional_nodes": [],
                "stop_reason": "budget_exhausted",
            }

        # 3. If max escalations reached, abort
        if self.escalation_count >= self.max_retries:
            return {
                "action": "abstain",
                "reason": "maximum escalation attempts reached",
                "additional_nodes": [],
                "stop_reason": "max_escalations_reached",
            }

        # 4. Determine escalation strategy based on task type and failures
        any_failed = any(r.get("status") == "failed" for r in results.values())
        has_model = any(
            r.get("provider") == "mock" and r.get("output", {}).get("text")
            for r in results.values()
        )
        has_calculator = any(
            r.get("provider") == "deterministic" for r in results.values()
        )
        has_retrieval = any(
            "passages" in (r.get("output") or {}) for r in results.values()
        )

        if any_failed and task_type == "arithmetic":
            # Calculator failed -> try once more (bounded retry already in executor)
            # No point escalating arithmetic to a model; abstain
            return {
                "action": "abstain",
                "reason": "deterministic calculation failed and cannot be recovered by model",
                "additional_nodes": [],
                "stop_reason": "computation_failed",
            }

        if task_type == "document_qa" and not has_retrieval:
            # Document question without retrieval -> add retrieval + stronger model
            self.escalation_count += 1
            return {
                "action": "escalate",
                "reason": "document question lacks retrieval; adding retrieval + stronger model",
                "additional_nodes": self._build_retrieval_model_nodes(plan),
                "stop_reason": "escalation_retrieval",
            }

        if task_type in ("general", "current_facts") and not has_model:
            # No model output -> add stronger model
            self.escalation_count += 1
            return {
                "action": "escalate",
                "reason": "no model output generated; adding stronger model",
                "additional_nodes": self._build_stronger_model_node(plan),
                "stop_reason": "escalation_stronger_model",
            }

        if confidence.get("level") in ("low", "insufficient") and has_model:
            # Model output but low confidence -> add verification (stronger model review)
            self.escalation_count += 1
            return {
                "action": "escalate",
                "reason": "low confidence; adding independent verification",
                "additional_nodes": self._build_verification_node(plan),
                "stop_reason": "escalation_verification",
            }

        # 5. Default: abstain transparently
        return {
            "action": "abstain",
            "reason": "insufficient evidence and no safe escalation path remains",
            "additional_nodes": [],
            "stop_reason": "abstained_insufficient_evidence",
        }

    def _build_retrieval_model_nodes(self, plan: Plan) -> List[Node]:
        """Build retrieval + stronger model nodes for escalation."""
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []

        retrieval_id = f"retrieval-esc-{self.escalation_count}"
        while retrieval_id in existing_ids:
            retrieval_id = f"retrieval-esc-{self.escalation_count}-{len(new_nodes)}"
        new_nodes.append(
            Node(
                node_id=retrieval_id,
                component_type="retrieval",
                component="mock-retrieval",
                input={"query": "", "node_id": retrieval_id},
                depends_on=[],
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
        )

        model_id = f"model-stronger-esc-{self.escalation_count}"
        while model_id in existing_ids:
            model_id = f"model-stronger-esc-{self.escalation_count}-{len(new_nodes)}"
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component="mock-model-stronger",
                input={"prompt": "", "sources": [], "node_id": model_id},
                depends_on=[retrieval_id],
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )
        return new_nodes

    def _build_stronger_model_node(self, plan: Plan) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []
        model_id = f"model-stronger-esc-{self.escalation_count}"
        while model_id in existing_ids:
            model_id = f"model-stronger-esc-{self.escalation_count}-{len(new_nodes)}"
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component="mock-model-stronger",
                input={"prompt": "", "sources": [], "node_id": model_id},
                depends_on=[],
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )
        return new_nodes

    def _build_verification_node(self, plan: Plan) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []
        verifier_id = f"verifier-esc-{self.escalation_count}"
        while verifier_id in existing_ids:
            verifier_id = f"verifier-esc-{self.escalation_count}-{len(new_nodes)}"
        new_nodes.append(
            Node(
                node_id=verifier_id,
                component_type="model",
                component="mock-model-stronger",
                input={"prompt": "", "sources": [], "node_id": verifier_id},
                depends_on=[],
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )
        return new_nodes

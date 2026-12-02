"""Escalation / Termination Controller (Stage 6 of the pipeline).

On failed validation or low confidence, performs targeted repair (stronger
model, added retrieval, added verification) ONLY if budget remains. Otherwise
abstains or returns a qualified partial result. All bounds enforced outside
the model.
"""

from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import Node, Plan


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
        """Return an escalation decision."""
        # 1. If confidence is sufficient and no failures, terminate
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
            stop = (
                "provider_credits_exhausted"
                if http_status == 402
                else (
                    "provider_rate_limited"
                    if http_status == 429
                    else ("provider_auth_failed" if http_status in (401, 403) else "provider_unavailable")
                )
            )
            return {
                "action": "abstain",
                "reason": non_retryable_provider_err.get("error") or "Provider authentication or billing error",
                "additional_nodes": [],
                "stop_reason": stop,
            }

        has_model = any(
            r.get("provider") in ("mock", "huggingface", "gemini")
            and r.get("status") == "completed"
            and isinstance(r.get("output"), dict)
            and r.get("output", {}).get("text")
            for r in results.values()
        )
        has_retrieval = any(
            isinstance(r.get("output"), dict) and "passages" in r.get("output", {})
            for r in results.values()
        )

        deps = plan.dependencies or {}
        query = deps.get("query", "")
        uploaded_docs = deps.get("uploaded_docs", [])
        allowed_tools = deps.get("allowed_tools")
        strong_comp = self._strong_model_component(plan)

        if any_failed and task_type == "arithmetic":
            return {
                "action": "abstain",
                "reason": "deterministic calculation failed and cannot be recovered by model",
                "additional_nodes": [],
                "stop_reason": "computation_failed",
            }

        if task_type == "document_qa" and not has_retrieval:
            if not allowed_tools or ("mock-retrieval" in allowed_tools and strong_comp in allowed_tools):
                self.escalation_count += 1
                return {
                    "action": "escalate",
                    "reason": f"document question lacks retrieval; adding retrieval + {strong_comp}",
                    "additional_nodes": self._build_retrieval_model_nodes(
                        plan, query=query, uploaded_docs=uploaded_docs, strong_component=strong_comp
                    ),
                    "stop_reason": "escalation_retrieval",
                }

        if task_type in ("general", "current_facts") and not has_model:
            if not allowed_tools or strong_comp in allowed_tools:
                self.escalation_count += 1
                return {
                    "action": "escalate",
                    "reason": f"initial model step produced no valid output; escalating to {strong_comp}",
                    "additional_nodes": self._build_stronger_model_node(plan, query=query, component=strong_comp),
                    "stop_reason": "escalation_stronger_model",
                }

        if confidence.get("level") in ("low", "insufficient") and has_model:
            # Escalate to stronger model + verifier if stronger hasn't run yet, else verifier
            already_stronger = any(
                n.component in ("mock-model-stronger", "hf-model", "gemini-model") for n in plan.nodes
            )
            already_verifier = any(
                n.component == "verifier" for n in plan.nodes
            )
            if not already_stronger and (not allowed_tools or strong_comp in allowed_tools):
                self.escalation_count += 1
                return {
                    "action": "escalate",
                    "reason": f"low confidence or failed evidence check; escalating to {strong_comp} + verifier",
                    "additional_nodes": self._build_stronger_and_verifier_nodes(
                        plan,
                        query=query,
                        include_verifier=(not allowed_tools or "verifier" in allowed_tools),
                        strong_component=strong_comp,
                    ),
                    "stop_reason": "escalation_stronger_model",
                }
            if not already_verifier and (not allowed_tools or "verifier" in allowed_tools):
                self.escalation_count += 1
                return {
                    "action": "escalate",
                    "reason": "low confidence; adding independent verification",
                    "additional_nodes": self._build_verification_node(plan, query=query),
                    "stop_reason": "escalation_verification",
                }

        # 5. Default: abstain transparently
        return {
            "action": "abstain",
            "reason": "insufficient evidence and no safe escalation path remains",
            "additional_nodes": [],
            "stop_reason": "abstained_insufficient_evidence",
        }

    @staticmethod
    def _strong_model_component(plan: Plan) -> str:
        """Use active live stronger model for escalation when HF or Gemini is enabled."""
        import os

        if any(n.component.startswith("gemini-model") for n in plan.nodes):
            return "gemini-model"
        if any(n.component.startswith("hf-model") for n in plan.nodes):
            return "hf-model"
        from api.app.config import get_settings

        cfg = get_settings()
        if cfg.app_env == "production" or not os.environ.get("PYTEST_CURRENT_TEST"):
            from api.app.adapters.base import registry as adapter_registry

            if cfg.use_live_gemini:
                g_strong = adapter_registry.get("gemini-model")
                if g_strong and g_strong.health_check():
                    return "gemini-model"
            if cfg.use_live_hf:
                hf_strong = adapter_registry.get("hf-model")
                if hf_strong and hf_strong.health_check():
                    return "hf-model"
        return "mock-model-stronger"

    def _build_retrieval_model_nodes(
        self,
        plan: Plan,
        query: str = "",
        uploaded_docs: Optional[List[Dict[str, Any]]] = None,
        strong_component: str = "mock-model-stronger",
    ) -> List[Node]:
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
                input={"query": query, "uploaded_docs": uploaded_docs or [], "node_id": retrieval_id},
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
                component=strong_component,
                input={"prompt": query, "sources": [], "node_id": model_id},
                depends_on=[retrieval_id],
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )
        return new_nodes

    def _build_stronger_model_node(
        self, plan: Plan, query: str = "", component: str = "mock-model-stronger"
    ) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        model_id = f"model-stronger-esc-{self.escalation_count}"
        while model_id in existing_ids:
            model_id = f"model-stronger-esc-{self.escalation_count}-1"
        return [
            Node(
                node_id=model_id,
                component_type="model",
                component=component,
                input={"prompt": query, "sources": [], "node_id": model_id},
                depends_on=[],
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
    ) -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        new_nodes: List[Node] = []
        chosen_strong = strong_component or self._strong_model_component(plan)

        # Link to existing retrieval/multimodal nodes if present so evidence is preserved
        upstream_deps = [
            n.node_id for n in plan.nodes
            if n.component_type in ("retrieval", "multimodal")
        ]

        model_id = f"model-stronger-esc-{self.escalation_count}"
        while model_id in existing_ids:
            model_id = f"model-stronger-esc-{self.escalation_count}-{len(new_nodes)}"
        new_nodes.append(
            Node(
                node_id=model_id,
                component_type="model",
                component=chosen_strong,
                input={"prompt": query, "sources": [], "node_id": model_id},
                depends_on=upstream_deps,
                timeout_ms=10000,
                max_retries=1,
                validators=["schema_check"],
            )
        )

        if include_verifier:
            ver_id = f"verifier-esc-{self.escalation_count}"
            while ver_id in existing_ids:
                ver_id = f"verifier-esc-{self.escalation_count}-{len(new_nodes)}"
            new_nodes.append(
                Node(
                    node_id=ver_id,
                    component_type="verifier",
                    component="verifier",
                    input={"prompt": query, "sources": [], "node_id": ver_id},
                    depends_on=[model_id] + upstream_deps,
                    timeout_ms=6000,
                    max_retries=1,
                    validators=["verification_check"],
                )
            )
        return new_nodes

    def _build_verification_node(self, plan: Plan, query: str = "") -> List[Node]:
        existing_ids = {n.node_id for n in plan.nodes}
        verifier_id = f"verifier-esc-{self.escalation_count}"
        while verifier_id in existing_ids:
            verifier_id = f"verifier-esc-{self.escalation_count}-1"

        deps = [
            n.node_id for n in plan.nodes
            if n.component_type in ("model", "retrieval")
        ]
        return [
            Node(
                node_id=verifier_id,
                component_type="verifier",
                component="verifier",
                input={"prompt": query, "sources": [], "node_id": verifier_id},
                depends_on=deps,
                timeout_ms=6000,
                max_retries=1,
                validators=["verification_check"],
            )
        ]

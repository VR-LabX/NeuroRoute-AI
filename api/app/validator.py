"""Graph Validator (Stage 3 of the pipeline).

Validates a proposed execution plan against a strict schema, the tool
allowlist, permissions, and hard budgets BEFORE execution. Rejection happens
outside the LLM and cannot be overridden by model output.
"""

from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import Plan


class ValidationError(Exception):
    """Raised when a plan fails validation."""


class GraphValidator:
    """Strict pre-execution plan validator."""

    # Registered, allowlisted components
    ALLOWLISTED_COMPONENTS = {
        "calculator": "calculator",
        "mock-model": "model",
        "mock-model-stronger": "model",
        "mock-retrieval": "retrieval",
        "verifier": "verifier",
        "multimodal-processor": "multimodal",
        "hf-model": "model",
        "hf-model-light": "model",
    }

    # Component -> required validators
    COMPONENT_VALIDATORS = {
        "calculator": ["arithmetic_schema"],
        "mock-model": ["schema_check"],
        "mock-model-stronger": ["schema_check"],
        "mock-retrieval": ["source_provenance"],
        "verifier": ["verification_check", "schema_check"],
        "multimodal-processor": ["multimodal_check", "schema_check"],
        "hf-model": ["schema_check"],
        "hf-model-light": ["schema_check"],
    }

    # Hard bounds (enforced outside the model)
    MAX_NODES = 10
    MAX_DEPTH = 5
    MAX_TIMEOUT_MS = 30000
    MAX_RETRIES = 2
    MAX_COST_USD = 1.00

    def validate(
        self,
        plan: Plan,
        allowed_tools: Optional[List[str]] = None,
        max_cost_usd: Optional[float] = None,
    ) -> None:
        """Validate a plan. Raises ValidationError on any violation."""

        # 1. Schema / structure checks
        if not plan.run_id:
            raise ValidationError("run_id is required")
        if len(plan.nodes) == 0:
            raise ValidationError("Plan must contain at least one node")
        if len(plan.nodes) > self.MAX_NODES:
            raise ValidationError(
                f"Plan has {len(plan.nodes)} nodes > max_nodes {self.MAX_NODES}"
            )
        if plan.max_depth > self.MAX_DEPTH:
            raise ValidationError(
                f"Plan max_depth {plan.max_depth} > limit {self.MAX_DEPTH}"
            )
        if plan.timeout_ms > self.MAX_TIMEOUT_MS:
            raise ValidationError(
                f"Plan timeout {plan.timeout_ms}ms > limit {self.MAX_TIMEOUT_MS}ms"
            )
        if plan.max_retries > self.MAX_RETRIES:
            raise ValidationError(
                f"Plan max_retries {plan.max_retries} > limit {self.MAX_RETRIES}"
            )

        # 2. Tool allowlist + permissions
        effective_tools = set(allowed_tools or [])
        if not effective_tools:
            effective_tools = set(self.ALLOWLISTED_COMPONENTS.keys())

        for node in plan.nodes:
            if node.component not in self.ALLOWLISTED_COMPONENTS:
                raise ValidationError(
                    f"Component '{node.component}' is not allowlisted"
                )
            if node.component not in effective_tools:
                raise ValidationError(
                    f"Component '{node.component}' not in allowed_tools"
                )

            # 3. Per-node validator check
            for v in node.validators:
                if v not in self.COMPONENT_VALIDATORS.get(node.component, []):
                    raise ValidationError(
                        f"Validator '{v}' not valid for component '{node.component}'"
                    )

            # 4. Per-node bounds
            if node.timeout_ms > self.MAX_TIMEOUT_MS:
                raise ValidationError(
                    f"Node {node.node_id} timeout exceeds global limit"
                )
            if node.max_retries > self.MAX_RETRIES:
                raise ValidationError(
                    f"Node {node.node_id} retries exceed global limit"
                )

        # 5. Dependency DAG check (no cycles, all deps exist)
        node_ids = {n.node_id for n in plan.nodes}
        for node in plan.nodes:
            for dep in node.depends_on:
                if dep not in node_ids:
                    raise ValidationError(
                        f"Node {node.node_id} depends on unknown node {dep}"
                    )
        self._check_no_cycles(plan.nodes)

        # 6. Budget check
        effective_max_cost = max_cost_usd if max_cost_usd is not None else self.MAX_COST_USD
        if effective_max_cost > self.MAX_COST_USD:
            raise ValidationError(
                f"Requested max_cost_usd {effective_max_cost} > hard cap {self.MAX_COST_USD}"
            )

    def _check_no_cycles(self, nodes: List[Any]) -> None:
        """Detect cycles in the dependency graph using DFS."""
        node_map = {n.node_id: n for n in nodes}
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n.node_id: WHITE for n in nodes}

        def dfs(nid: str) -> bool:
            color[nid] = GRAY
            for dep in node_map[nid].depends_on:
                if dep not in node_map:
                    continue
                if color[dep] == GRAY:
                    return True
                if color[dep] == WHITE and dfs(dep):
                    return True
            color[nid] = BLACK
            return False

        for nid in node_map:
            if color[nid] == WHITE:
                if dfs(nid):
                    raise ValidationError("Plan contains a dependency cycle")

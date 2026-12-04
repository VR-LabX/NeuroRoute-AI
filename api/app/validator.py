"""Graph Validator (Stage 3 of the pipeline).

Validates a proposed execution plan against a strict schema, the tool
allowlist, permissions, and hard budgets BEFORE execution. Rejection happens
outside the LLM and cannot be overridden by model output.
"""

from typing import Any, Dict, List, Optional

from api.app.adapters.base import registry as adapter_registry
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
        "vector-retrieval": "retrieval",
        "verifier": "verifier",
        "multimodal-processor": "multimodal",
        "hf-model": "model",
        "hf-model-light": "model",
        "gemini-model": "model",
        "gemini-model-light": "model",
    }

    # Component -> required validators
    COMPONENT_VALIDATORS = {
        "calculator": ["arithmetic_schema"],
        "mock-model": ["schema_check"],
        "mock-model-stronger": ["schema_check"],
        "vector-retrieval": ["source_provenance"],
        "verifier": ["verification_check", "schema_check"],
        "multimodal-processor": ["multimodal_check", "schema_check"],
        "hf-model": ["schema_check"],
        "hf-model-light": ["schema_check"],
        "gemini-model": ["schema_check"],
        "gemini-model-light": ["schema_check"],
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

        # 2. Duplicate node_id & tool allowlist + permissions
        seen_ids: set[str] = set()
        for node in plan.nodes:
            if node.node_id in seen_ids:
                raise ValidationError(f"Duplicate node_id '{node.node_id}' in plan")
            seen_ids.add(node.node_id)

        effective_tools = set(allowed_tools or [])
        if not effective_tools:
            effective_tools = set(self.ALLOWLISTED_COMPONENTS.keys())

        for node in plan.nodes:
            if node.component not in self.ALLOWLISTED_COMPONENTS:
                raise ValidationError(
                    f"Component '{node.component}' is not allowlisted"
                )
            expected_type = self.ALLOWLISTED_COMPONENTS[node.component]
            if node.component_type != expected_type:
                raise ValidationError(
                    f"Component '{node.component}' requires component_type '{expected_type}', got '{node.component_type}'"
                )
            if node.component not in effective_tools:
                raise ValidationError(
                    f"Component '{node.component}' not in allowed_tools"
                )

            spec = adapter_registry.get_spec(node.component)
            if spec is not None and not spec.available:
                raise ValidationError(
                    f"Component '{node.component}' is currently unavailable"
                )

            if not isinstance(node.input, dict):
                raise ValidationError(
                    f"Node {node.node_id} input must match dict schema"
                )
            if (
                node.component == "calculator"
                and "expression" in node.input
                and not isinstance(node.input["expression"], str)
            ):
                raise ValidationError("calculator input['expression'] must be a string")
            if (
                node.component_type == "retrieval"
                and "uploaded_docs" in node.input
                and not isinstance(node.input["uploaded_docs"], list)
            ):
                raise ValidationError("retrieval input['uploaded_docs'] must be a list")

            # 3. Per-node validator check
            for v in node.validators:
                if v not in self.COMPONENT_VALIDATORS.get(node.component, []):
                    raise ValidationError(
                        f"Validator '{v}' not valid for component '{node.component}'"
                    )

            # 4. Per-node bounds
            if node.timeout_ms < 50 or node.timeout_ms > self.MAX_TIMEOUT_MS:
                raise ValidationError(
                    f"Node {node.node_id} timeout ({node.timeout_ms}ms) outside allowed bounds [50, {self.MAX_TIMEOUT_MS}]"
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
        actual_depth = self._compute_dag_depth(plan.nodes)
        effective_max_depth = min(plan.max_depth, self.MAX_DEPTH)
        if actual_depth > effective_max_depth:
            raise ValidationError(
                f"Plan execution depth {actual_depth} > limit {effective_max_depth}"
            )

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

    def _compute_dag_depth(self, nodes: List[Any]) -> int:
        """Compute longest dependency chain length in an acyclic plan."""
        if not nodes:
            return 0
        node_map = {n.node_id: n for n in nodes}
        memo: Dict[str, int] = {}

        def depth(nid: str) -> int:
            if nid in memo:
                return memo[nid]
            deps = [d for d in node_map[nid].depends_on if d in node_map]
            d_val = 1 + (max((depth(d) for d in deps), default=0))
            memo[nid] = d_val
            return d_val

        return max(depth(n.node_id) for n in nodes)

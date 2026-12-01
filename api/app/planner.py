"""Minimal request planner for M1.

Classifies the incoming request and builds a bounded execution graph from
registered, allowlisted components. In M1 the only real component is the
calculator; everything else yields a qualified / abstained response.
"""

import re
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    ComponentType,
    Mode,
    Node,
    Plan,
    RunRequest,
)

# Registered, allowlisted components (the planner may only select these)
ALLOWLISTED_COMPONENTS = {
    "calculator": "calculator",
    "mock-model": "model",
}

# Hard bounds enforced outside the LLM
DEFAULT_MAX_DEPTH = 5
DEFAULT_MAX_NODES = 10
DEFAULT_TIMEOUT_MS = 30000
DEFAULT_MAX_RETRIES = 2

_ARITHMETIC_RE = re.compile(r"^[\d\s\+\-\*\/\%\*\*\(\)\.]+$")


def _looks_like_arithmetic(query: str) -> bool:
    stripped = query.strip()
    return bool(_ARITHMETIC_RE.match(stripped)) and any(
        ch in stripped for ch in "+-*/%()"
    )


def plan_run(request: RunRequest, run_id: str) -> Plan:
    """Build a Plan from a RunRequest.

    Rules (deterministic — no LLM controls permissions or budgets):
    - arithmetic query  -> calculator node
    - anything else     -> empty plan (abstain / qualified response in M1)

    The plan is validated against hard bounds before it can be executed.
    """
    nodes: List[Node] = []
    route: List[str] = []

    query = request.query.strip()

    if _looks_like_arithmetic(query):
        nodes.append(
            Node(
                component_type="calculator",
                component="calculator",
                input={"expression": query, "node_id": "calc-1"},
                depends_on=[],
                timeout_ms=5000,
                max_retries=2,
                validators=["arithmetic_schema"],
            )
        )
        route = ["calculator"]

    plan = Plan(
        run_id=run_id,
        nodes=nodes,
        max_depth=DEFAULT_MAX_DEPTH,
        max_nodes=DEFAULT_MAX_NODES,
        timeout_ms=DEFAULT_TIMEOUT_MS,
        max_retries=DEFAULT_MAX_RETRIES,
        route=route,
    )

    # Hard bounds: reject plans that exceed limits
    if len(plan.nodes) > plan.max_nodes:
        raise ValueError(f"Plan exceeds max_nodes={plan.max_nodes}")
    if plan.max_depth > DEFAULT_MAX_DEPTH:
        raise ValueError(f"Plan exceeds max_depth={DEFAULT_MAX_DEPTH}")

    return Plan(
        run_id=run_id,
        nodes=nodes,
        max_depth=min(plan.max_depth, DEFAULT_MAX_DEPTH),
        max_nodes=min(plan.max_nodes, DEFAULT_MAX_NODES),
        timeout_ms=min(plan.timeout_ms, DEFAULT_TIMEOUT_MS),
        max_retries=min(plan.max_retries, DEFAULT_MAX_RETRIES),
        route=route,
    )

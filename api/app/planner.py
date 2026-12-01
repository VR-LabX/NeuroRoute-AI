"""Request Planner / Graph Generation (Stage 3 of the pipeline).

Uses the Request Analyzer to classify the request, then builds a bounded
execution graph from registered, allowlisted components. The plan is validated
by the GraphValidator before it can be executed.

All routing rules are deterministic — no LLM controls permissions or budgets.
"""

from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    ComponentType,
    Mode,
    Node,
    Plan,
    RunRequest,
)
from api.app.analyzer import RequestAnalyzer
from api.app.validator import GraphValidator

# Hard bounds enforced outside the LLM
DEFAULT_MAX_DEPTH = 5
DEFAULT_MAX_NODES = 10
DEFAULT_TIMEOUT_MS = 30000
DEFAULT_MAX_RETRIES = 2

_analyzer = RequestAnalyzer()
_validator = GraphValidator()


def plan_run(
    request: RunRequest,
    run_id: str,
    files: Optional[List[Dict[str, Any]]] = None,
) -> Plan:
    """Build a Plan from a RunRequest.

    Pipeline:
    1. Analyze request (task type, complexity, risk, modalities)
    2. Generate graph from allowlisted components based on classification
    3. Validate plan against schema, allowlist, permissions, hard budgets

    Returns a validated Plan ready for execution.
    """
    files = files or []

    # Stage 2: Analyze the request
    analysis = _analyzer.analyze(request.query, request.mode, files)
    mode = analysis["suggested_mode"]
    task_type = analysis["task_type"]
    complexity = analysis["complexity"]
    risk = analysis["risk"]
    modalities = analysis["modalities"]

    # Stage 3: Generate graph from allowlisted components
    nodes: List[Node] = []
    route: List[str] = []

    if task_type == "arithmetic":
        # Easy request -> small model / deterministic calculator
        nodes.append(
            Node(
                component_type="calculator",
                component="calculator",
                input={"expression": request.query, "node_id": "calc-1"},
                depends_on=[],
                timeout_ms=5000,
                max_retries=2,
                validators=["arithmetic_schema"],
            )
        )
        route = ["calculator"]

    elif task_type == "document_qa":
        # Moderate request -> retrieval + model (stronger if high_assurance/high risk)
        model_component = (
            "mock-model-stronger" if mode == "high_assurance" or risk == "high"
            else "mock-model"
        )
        retrieval_node = Node(
            component_type="retrieval",
            component="mock-retrieval",
            input={"query": request.query},
            depends_on=[],
            timeout_ms=8000,
            max_retries=1,
            validators=["source_provenance"],
        )
        retrieval_id = retrieval_node.node_id
        nodes.append(retrieval_node)
        model_node = Node(
            component_type="model",
            component=model_component,
            input={
                "prompt": request.query,
                "sources": [],
                "retrieval_node_id": retrieval_id,
            },
            depends_on=[retrieval_id],
            timeout_ms=10000,
            max_retries=1,
            validators=["schema_check"],
        )
        nodes.append(model_node)
        route = ["mock-retrieval", model_component]

    elif task_type == "current_facts":
        # Current facts -> retrieval + model
        retrieval_node = Node(
            component_type="retrieval",
            component="mock-retrieval",
            input={"query": request.query},
            depends_on=[],
            timeout_ms=8000,
            max_retries=1,
            validators=["source_provenance"],
        )
        retrieval_id = retrieval_node.node_id
        nodes.append(retrieval_node)
        model_component = "mock-model-stronger" if risk == "high" else "mock-model"
        model_node = Node(
            component_type="model",
            component=model_component,
            input={
                "prompt": request.query,
                "sources": [],
                "retrieval_node_id": retrieval_id,
            },
            depends_on=[retrieval_id],
            timeout_ms=10000,
            max_retries=1,
            validators=["schema_check"],
        )
        nodes.append(model_node)
        route = ["mock-retrieval", model_component]

    else:
        # General -> single model (stronger if high_assurance/high risk/high complexity)
        model_component = (
            "mock-model-stronger"
            if mode == "high_assurance" or risk == "high" or complexity == "high"
            else "mock-model"
        )
        nodes.append(
            Node(
                component_type="model",
                component=model_component,
                input={
                    "prompt": request.query,
                    "sources": [],
                },
                depends_on=[],
                timeout_ms=10000,
                max_retries=2,
                validators=["schema_check"],
            )
        )
        route = [model_component]

    # Handle multimodal inputs (vision/audio flagged but not yet processed in M2)
    # In M2 we record the modality in the plan but route through text path.
    # Future: add vision/audio processing nodes here.

    plan = Plan(
        run_id=run_id,
        nodes=nodes,
        max_depth=DEFAULT_MAX_DEPTH,
        max_nodes=DEFAULT_MAX_NODES,
        timeout_ms=DEFAULT_TIMEOUT_MS,
        max_retries=DEFAULT_MAX_RETRIES,
        route=route,
    )

    # Stage 3 (continued): Validate plan against schema, allowlist, permissions, budgets
    _validator.validate(
        plan,
        allowed_tools=request.allowed_tools,
        max_cost_usd=request.max_cost_usd,
    )

    # Attach analysis metadata to the plan for downstream stages
    plan.dependencies = {
        "analysis": analysis,
        "task_type": task_type,
        "complexity": complexity,
        "risk": risk,
        "modalities": modalities,
        "mode": mode,
    }

    return plan

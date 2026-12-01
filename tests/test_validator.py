"""Tests for the Graph Validator (Stage 3 pre-execution validation)."""

import pytest

from packages.shared_schemas.schemas import Node, Plan
from api.app.validator import GraphValidator, ValidationError


def _node(node_id: str, component: str = "calculator", depends_on=None):
    return Node(
        node_id=node_id,
        component_type="calculator" if component == "calculator" else "model",
        component=component,
        input={},
        depends_on=depends_on or [],
    )


def test_valid_plan_passes():
    v = GraphValidator()
    plan = Plan(run_id="run_1", nodes=[_node("n1")], route=["calculator"])
    v.validate(plan)  # should not raise


def test_rejects_unallowlisted_component():
    v = GraphValidator()
    plan = Plan(
        run_id="run_1",
        nodes=[Node(node_id="n1", component_type="model", component="evil-tool", input={})],
        route=["evil-tool"],
    )
    with pytest.raises(ValidationError):
        v.validate(plan)


def test_rejects_too_many_nodes():
    v = GraphValidator()
    nodes = [_node(f"n{i}") for i in range(11)]
    plan = Plan(run_id="run_1", nodes=nodes, route=["calculator"] * 11)
    with pytest.raises(ValidationError):
        v.validate(plan)


def test_rejects_dependency_cycle():
    v = GraphValidator()
    plan = Plan(
        run_id="run_1",
        nodes=[
            Node(node_id="a", component_type="calculator", component="calculator",
                 input={}, depends_on=["b"]),
            Node(node_id="b", component_type="calculator", component="calculator",
                 input={}, depends_on=["a"]),
        ],
        route=["calculator", "calculator"],
    )
    with pytest.raises(ValidationError):
        v.validate(plan)


def test_rejects_unknown_dependency():
    v = GraphValidator()
    plan = Plan(
        run_id="run_1",
        nodes=[
            Node(node_id="a", component_type="calculator", component="calculator",
                 input={}, depends_on=["nonexistent"]),
        ],
        route=["calculator"],
    )
    with pytest.raises(ValidationError):
        v.validate(plan)


def test_enforces_cost_cap():
    v = GraphValidator()
    plan = Plan(run_id="run_1", nodes=[_node("n1")], route=["calculator"])
    with pytest.raises(ValidationError):
        v.validate(plan, max_cost_usd=2.00)  # exceeds hard cap of 1.00


def test_allowed_tools_restricts():
    v = GraphValidator()
    plan = Plan(
        run_id="run_1",
        nodes=[_node("n1", component="mock-model")],
        route=["mock-model"],
    )
    # mock-model not in allowed_tools -> rejected
    with pytest.raises(ValidationError):
        v.validate(plan, allowed_tools=["calculator"])

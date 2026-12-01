"""Tests for the minimal planner."""

from packages.shared_schemas.schemas import RunRequest
from api.app.planner import plan_run


def test_arithmetic_routes_to_calculator():
    plan = plan_run(RunRequest(query="2 + 2 * 3"), run_id="run_1")
    assert len(plan.nodes) == 1
    assert plan.nodes[0].component == "calculator"
    assert plan.route == ["calculator"]
    assert plan.nodes[0].input["expression"] == "2 + 2 * 3"


def test_non_arithmetic_routes_to_model():
    """M2: general queries route to a model node (not empty plan)."""
    plan = plan_run(RunRequest(query="Explain quantum physics"), run_id="run_2")
    assert len(plan.nodes) == 1
    assert plan.nodes[0].component_type == "model"
    assert len(plan.route) == 1


def test_plan_respects_bounds():
    plan = plan_run(RunRequest(query="1 + 1"), run_id="run_3")
    assert plan.max_nodes <= 10
    assert plan.max_depth <= 5
    assert plan.timeout_ms <= 30000

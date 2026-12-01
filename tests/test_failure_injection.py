"""Failure injection tests — demonstrate controlled failures triggering recovery.

These tests verify that when a node fails, the system either:
- Escalates (bounded repair/retrieval/stronger model) when budget allows, or
- Abstains transparently when budget/escalation limits are exhausted.
"""

import asyncio
import pytest

from packages.shared_schemas.schemas import Node, Plan, Run
from api.app.executor import run_plan
from api.app.escalation import EscalationController


def _failing_calculator_node(node_id: str, expression: str, depends_on=None):
    return Node(
        node_id=node_id,
        component_type="calculator",
        component="calculator",
        input={"expression": expression, "node_id": node_id},
        depends_on=depends_on or [],
        timeout_ms=5000,
        max_retries=0,  # no retries to force failure quickly
    )


@pytest.mark.asyncio
async def test_arithmetic_failure_triggers_abstention():
    """A failed deterministic calculation cannot be recovered by a model;
    the system should abstain transparently."""
    plan = Plan(
        run_id="run_fail_1",
        nodes=[_failing_calculator_node("n1", "invalid expression !!")],
        route=["calculator"],
    )
    plan.dependencies = {"task_type": "arithmetic"}  # needed for escalation logic
    run = Run(run_id="run_fail_1", mode="balanced")
    results = await run_plan(run, plan)

    assert results["n1"].status == "failed"
    # Escalation controller should abstain for arithmetic failures
    decision = plan.dependencies.get("escalation_decision", {})
    assert decision.get("action") == "abstain"
    assert decision.get("stop_reason") == "computation_failed"

    # Verification should reflect the failure
    verification = plan.dependencies.get("verification", [])
    # Calculator output is {"result": None, ...} from the failed result
    # No verification runs on failed nodes
    assert verification == []


@pytest.mark.asyncio
async def test_failed_node_dependents_are_skipped():
    """When a node fails, its dependents should be skipped, not executed."""
    plan = Plan(
        run_id="run_fail_2",
        nodes=[
            _failing_calculator_node("n1", "invalid expression !!"),
            Node(
                node_id="n2",
                component_type="calculator",
                component="calculator",
                input={"expression": "1 + 1", "node_id": "n2"},
                depends_on=["n1"],
                timeout_ms=5000,
                max_retries=0,
            ),
        ],
        route=["calculator", "calculator"],
    )
    run = Run(run_id="run_fail_2", mode="balanced")
    results = await run_plan(run, plan)

    assert results["n1"].status == "failed"
    assert results["n2"].status == "skipped"
    assert results["n2"].error == "Dependency n1 failed"


@pytest.mark.asyncio
async def test_budget_exhaustion_triggers_abstention():
    """When the cost budget is exhausted, the system abstains rather than
    continuing to spend."""
    controller = EscalationController(
        max_retries=2, max_cost_usd=0.0, current_cost_usd=0.0
    )
    plan = Plan(run_id="run_fail_3", nodes=[], route=[])
    decision = controller.decide(
        confidence={"passes_threshold": False, "level": "insufficient"},
        results={"n1": {"status": "completed"}},
        plan=plan,
        task_type="general",
    )
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "budget_exhausted"


@pytest.mark.asyncio
async def test_max_escalations_reached_triggers_abstention():
    """When max escalation attempts are reached, the system abstains."""
    controller = EscalationController(
        max_retries=0, max_cost_usd=1.00, current_cost_usd=0.0
    )
    plan = Plan(run_id="run_fail_4", nodes=[], route=[])
    decision = controller.decide(
        confidence={"passes_threshold": False, "level": "insufficient"},
        results={"n1": {"status": "completed"}},
        plan=plan,
        task_type="general",
    )
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "max_escalations_reached"


@pytest.mark.asyncio
async def test_confidence_below_threshold_triggers_escalation():
    """When confidence is below threshold and budget remains, escalate."""
    controller = EscalationController(
        max_retries=2, max_cost_usd=1.00, current_cost_usd=0.0
    )
    plan = Plan(
        run_id="run_fail_5",
        nodes=[
            Node(
                node_id="n1",
                component_type="model",
                component="mock-model",
                input={"prompt": "test", "node_id": "n1"},
                depends_on=[],
                timeout_ms=5000,
                max_retries=0,
            ),
        ],
        route=["mock-model"],
    )
    decision = controller.decide(
        confidence={"passes_threshold": False, "level": "low"},
        results={"n1": {"status": "completed", "output": {"text": "answer"}}},
        plan=plan,
        task_type="document_qa",
    )
    assert decision["action"] == "escalate"
    assert len(decision["additional_nodes"]) == 2  # retrieval + stronger model


@pytest.mark.asyncio
async def test_verification_passes_for_valid_arithmetic():
    """A valid arithmetic computation should pass verification."""
    plan = Plan(
        run_id="run_fail_6",
        nodes=[
            Node(
                node_id="n1",
                component_type="calculator",
                component="calculator",
                input={"expression": "2 + 2 * 3", "node_id": "n1"},
                depends_on=[],
                timeout_ms=5000,
                max_retries=0,
            ),
        ],
        route=["calculator"],
    )
    run = Run(run_id="run_fail_6", mode="balanced")
    results = await run_plan(run, plan)

    assert results["n1"].status == "completed"
    verification = plan.dependencies.get("verification", [])
    if verification:
        assert verification[0]["passed"] is True


@pytest.mark.asyncio
async def test_empty_input_abstains():
    """An input with no matching route should abstain cleanly."""
    plan = Plan(run_id="run_fail_7", nodes=[], route=[])
    run = Run(run_id="run_fail_7", mode="balanced")
    results = await run_plan(run, plan)

    assert results == {}
    decision = plan.dependencies.get("escalation_decision", {})
    assert decision.get("action") == "abstain"
    assert decision.get("stop_reason") == "abstained_no_route"

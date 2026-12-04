"""Tests for the Escalation Controller (Stage 6)."""

import pytest

from packages.shared_schemas.schemas import Node, Plan
from api.app.escalation import EscalationController


def _plan(nodes):
    return Plan(run_id="run_1", nodes=nodes, route=[n.component for n in nodes])


def test_terminate_when_confidence_met():
    c = EscalationController(max_retries=2, max_cost_usd=1.00, current_cost_usd=0.0)
    decision = c.decide(
        confidence={"passes_threshold": True, "level": "high"},
        results={"n1": {"status": "completed"}},
        plan=_plan([]),
        task_type="arithmetic",
    )
    assert decision["action"] == "terminate"
    assert decision["stop_reason"] == "completed"


def test_abstain_when_budget_exhausted():
    c = EscalationController(max_retries=2, max_cost_usd=1.00, current_cost_usd=1.00)
    decision = c.decide(
        confidence={"passes_threshold": False, "level": "insufficient"},
        results={"n1": {"status": "completed"}},
        plan=_plan([]),
        task_type="general",
    )
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "budget_exhausted"


def test_abstain_when_max_escalations_reached():
    c = EscalationController(max_retries=0, max_cost_usd=1.00, current_cost_usd=0.0)
    decision = c.decide(
        confidence={"passes_threshold": False, "level": "insufficient"},
        results={"n1": {"status": "completed"}},
        plan=_plan([]),
        task_type="general",
    )
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "max_escalations_reached"


def test_escalate_document_qa_without_retrieval():
    c = EscalationController(max_retries=2, max_cost_usd=1.00, current_cost_usd=0.0)
    plan = _plan([
        Node(node_id="m1", component_type="model", component="mock-model",
             input={}, depends_on=[])
    ])
    decision = c.decide(
        confidence={"passes_threshold": False, "level": "low"},
        results={"m1": {"status": "completed", "output": {"text": "answer"}}},
        plan=plan,
        task_type="document_qa",
    )
    assert decision["action"] == "escalate"
    assert len(decision["additional_nodes"]) == 2  # retrieval + stronger model
    assert any(n.component == "vector-retrieval" for n in decision["additional_nodes"])
    assert any(n.component == "mock-model-stronger" for n in decision["additional_nodes"])


def test_abstain_arithmetic_computation_failed():
    c = EscalationController(max_retries=2, max_cost_usd=1.00, current_cost_usd=0.0)
    decision = c.decide(
        confidence={"passes_threshold": False, "level": "insufficient"},
        results={"n1": {"status": "failed", "error": "bad expression"}},
        plan=_plan([]),
        task_type="arithmetic",
    )
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "computation_failed"

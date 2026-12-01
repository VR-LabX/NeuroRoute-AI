"""Tests for shared Pydantic schemas."""

import pytest

from packages.shared_schemas.schemas import (
    Event,
    EventType,
    Mode,
    Node,
    NodeResult,
    Plan,
    Receipt,
    Run,
    RunRequest,
)


def test_run_request_defaults():
    req = RunRequest(query="What is 2 + 2?")
    assert req.query == "What is 2 + 2?"
    assert req.mode == "balanced"
    assert req.max_cost_usd is None


def test_run_request_mode_validation():
    with pytest.raises(Exception):
        RunRequest(query="hi", mode="invalid")  # type: ignore[arg-type]


def test_plan_bounds_enforced():
    # Pydantic enforces le=20 on max_depth and le=100 on max_nodes
    plan = Plan(run_id="run_1", max_nodes=10, max_depth=5)
    assert plan.max_depth <= 20
    assert plan.max_nodes <= 100

    with pytest.raises(Exception):
        Plan(run_id="run_2", max_depth=50)  # exceeds le=20


def test_node_result_model():
    res = NodeResult(
        node_id="n1",
        status="completed",
        output={"result": 8},
        duration_ms=12,
        provider="deterministic",
        cost_basis="estimated",
        cost_usd=0.0,
    )
    assert res.node_id == "n1"
    assert res.status == "completed"
    assert res.output == {"result": 8}


def test_receipt_model():
    receipt = Receipt(
        run_id="run_1",
        route=["calculator"],
        elapsed_ms=120,
        cost_usd=0.0,
        cost_basis="estimated",
        validation_status="passed",
        stop_reason="completed",
        answer="8",
    )
    assert receipt.route == ["calculator"]
    assert receipt.validation_status == "passed"


def test_event_model():
    ev = Event(
        run_id="run_1",
        event_type=EventType.NODE_COMPLETED,
        status="completed",
        node_id="n1",
    )
    assert ev.event_type == EventType.NODE_COMPLETED
    assert ev.event_id is not None


def test_all_modes_valid():
    for m in ["fast", "balanced", "high_assurance"]:
        req = RunRequest(query="x", mode=m)  # type: ignore[arg-type]
        assert req.mode == m

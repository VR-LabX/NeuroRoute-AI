"""Tests for the M2 planner (multi-component graph generation)."""

import pytest

from packages.shared_schemas.schemas import RunRequest
from api.app.planner import plan_run


def test_arithmetic_routes_to_calculator():
    plan = plan_run(RunRequest(query="2 + 2 * 3"), run_id="run_1")
    assert len(plan.nodes) == 1
    assert plan.nodes[0].component == "calculator"
    assert plan.route == ["calculator"]


def test_document_qa_routes_to_retrieval_plus_model():
    plan = plan_run(
        RunRequest(query="What does the document say about neurons?"),
        run_id="run_2",
        files=[{"filename": "paper.pdf", "mime_type": "application/pdf", "size": 1000}],
    )
    components = [n.component for n in plan.nodes]
    assert "vector-retrieval" in components
    assert any("model" in c for c in components)
    assert len(plan.nodes) == 2
    # Retrieval has no dependencies; model depends on retrieval
    retrieval = [n for n in plan.nodes if n.component == "vector-retrieval"][0]
    model = [n for n in plan.nodes if "model" in n.component][0]
    assert retrieval.depends_on == []
    assert retrieval.node_id in model.depends_on


def test_general_routes_to_single_model():
    plan = plan_run(RunRequest(query="Explain how AI works"), run_id="run_3")
    assert len(plan.nodes) == 1
    assert plan.nodes[0].component_type == "model"


def test_high_assurance_uses_stronger_model():
    plan = plan_run(
        RunRequest(query="Explain how AI works", mode="high_assurance"),
        run_id="run_4",
    )
    assert plan.nodes[0].component == "mock-model-stronger"


def test_plan_is_validated():
    # Non-arithmetic with valid route should still produce a valid plan
    plan = plan_run(RunRequest(query="What is the latest news?"), run_id="run_5")
    assert len(plan.nodes) >= 1
    assert len(plan.route) >= 1


def test_analysis_metadata_attached():
    plan = plan_run(RunRequest(query="2 + 2"), run_id="run_6")
    assert plan.dependencies is not None
    assert "task_type" in plan.dependencies
    assert "complexity" in plan.dependencies
    assert "risk" in plan.dependencies
    assert plan.dependencies["task_type"] == "arithmetic"

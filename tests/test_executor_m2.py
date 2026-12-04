"""Tests for the M2 executor (confidence check + escalation)."""

import asyncio
import pytest

from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run
from api.app.executor import BoundedExecutor, run_plan


def _calculator_node(node_id: str, expression: str, depends_on=None):
    return Node(
        node_id=node_id,
        component_type="calculator",
        component="calculator",
        input={"expression": expression, "node_id": node_id},
        depends_on=depends_on or [],
        timeout_ms=5000,
        max_retries=2,
    )


@pytest.mark.asyncio
async def test_arithmetic_end_to_end():
    plan = Plan(
        run_id="run_e2e_1",
        nodes=[_calculator_node("n1", "2 + 2 * 3")],
        route=["calculator"],
    )
    run = Run(run_id="run_e2e_1", mode="balanced")
    results = await run_plan(run, plan)
    assert results["n1"].status == "completed"
    assert results["n1"].output == {"result": 8, "expression": "2 + 2 * 3"}


@pytest.mark.asyncio
async def test_retrieval_node():
    from api.app.adapters.retrieval import RetrievalAdapter, node_result_from_retrieval
    adapter = RetrievalAdapter()
    result = await adapter.generate({"query": "neurons"}, {"model": "vector-retrieval"})
    node_result = node_result_from_retrieval("r1", result)
    assert node_result.status == "completed"
    assert len(node_result.output["passages"]) > 0
    assert len(node_result.output["sources"]) > 0


@pytest.mark.asyncio
async def test_executor_emits_confidence_event(capfd):
    plan = Plan(
        run_id="run_conf_1",
        nodes=[_calculator_node("n1", "5 + 5")],
        route=["calculator"],
    )
    run = Run(run_id="run_conf_1", mode="balanced")
    results = await run_plan(run, plan)
    assert results["n1"].status == "completed"
    # Confidence check ran internally; receipt will have evidence
    assert plan.dependencies is not None
    assert "confidence" in plan.dependencies

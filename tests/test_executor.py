"""Tests for the bounded executor (mock mode, no API keys)."""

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
async def test_single_calculator_node():
    plan = Plan(
        run_id="run_exec_1",
        nodes=[_calculator_node("n1", "2 + 2 * 3")],
        route=["calculator"],
    )
    run = Run(run_id="run_exec_1", mode="balanced")
    results = await run_plan(run, plan)
    assert "n1" in results
    assert results["n1"].status == "completed"
    assert results["n1"].output == {"result": 8, "expression": "2 + 2 * 3"}


@pytest.mark.asyncio
async def test_dependency_order():
    plan = Plan(
        run_id="run_exec_2",
        nodes=[
            _calculator_node("n1", "2 + 2"),
            _calculator_node("n2", "3 * 3", depends_on=["n1"]),
        ],
        route=["calculator", "calculator"],
    )
    run = Run(run_id="run_exec_2", mode="balanced")
    results = await run_plan(run, plan)
    assert results["n1"].status == "completed"
    assert results["n2"].status == "completed"


@pytest.mark.asyncio
async def test_failed_dependent_skipped():
    plan = Plan(
        run_id="run_exec_3",
        nodes=[
            _calculator_node("n1", "invalid expression !!"),
            _calculator_node("n2", "1 + 1", depends_on=["n1"]),
        ],
        route=["calculator", "calculator"],
    )
    run = Run(run_id="run_exec_3", mode="balanced")
    results = await run_plan(run, plan)
    assert results["n1"].status == "failed"
    assert results["n2"].status == "skipped"


@pytest.mark.asyncio
async def test_empty_plan_abstains():
    plan = Plan(run_id="run_exec_4", nodes=[], route=[])
    run = Run(run_id="run_exec_4", mode="balanced")
    results = await run_plan(run, plan)
    assert results == {}

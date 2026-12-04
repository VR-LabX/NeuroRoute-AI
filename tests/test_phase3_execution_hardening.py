"""Phase 3 tests: DAG validity, transitive skip, concurrency budgets, retries, cancellation, and cost basis."""

from __future__ import annotations

import asyncio
import time

import pytest

import api.app.main  # noqa: F401
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.executor import BoundedExecutor
from api.app.validator import GraphValidator, ValidationError
from packages.shared_schemas.schemas import Node, Plan, Run


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def test_validator_rejects_duplicate_node_ids_and_excessive_dag_depth():
    v = GraphValidator()

    dup_plan = Plan(
        run_id="p3-dup",
        nodes=[
            Node(node_id="dup", component_type="calculator", component="calculator", input={"expression": "1+1"}),
            Node(node_id="dup", component_type="calculator", component="calculator", input={"expression": "2+2"}),
        ],
        route=["calculator", "calculator"],
    )
    with pytest.raises(ValidationError, match="Duplicate node_id"):
        v.validate(dup_plan)

    # 6-node linear chain -> depth 6 > max_depth 5 -> rejected
    deep_nodes = []
    for i in range(6):
        deep_nodes.append(
            Node(
                node_id=f"n{i}",
                component_type="calculator",
                component="calculator",
                input={"expression": "1+1"},
                depends_on=[f"n{i-1}"] if i > 0 else [],
            )
        )
    deep_plan = Plan(
        run_id="p3-deep",
        nodes=deep_nodes,
        route=["calculator"] * 6,
        max_depth=5,
    )
    with pytest.raises(ValidationError, match="execution depth 6 > limit 5"):
        v.validate(deep_plan)

    # Wide parallel DAG with 6 nodes (depth 2) -> valid
    wide_nodes = [
        Node(node_id=f"r{i}", component_type="calculator", component="calculator", input={"expression": "1+1"})
        for i in range(5)
    ] + [
        Node(
            node_id="agg",
            component_type="model",
            component="mock-model",
            input={"prompt": "sum"},
            depends_on=[f"r{i}" for i in range(5)],
        )
    ]
    wide_plan = Plan(run_id="p3-wide", nodes=wide_nodes, route=["calculator"] * 5 + ["mock-model"], max_depth=5)
    v.validate(wide_plan)


@pytest.mark.asyncio
async def test_transitive_dependency_skip_on_failure():
    """In A -> B -> C, if A fails, BOTH B and C must be skipped (C must never execute)."""
    executed = []

    class _TrackerAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            executed.append(request.get("node_id"))
            return AdapterResult(
                output="should not run",
                provider="mock",
                model="mock-model",
                tier="lightweight",
                cost_usd=0.0008,
                cost_basis="estimated",
            )

    _TrackerAdapter()
    n_a = Node(
        node_id="a",
        component_type="calculator",
        component="calculator",
        input={"expression": "invalid !!!", "node_id": "a"},
        max_retries=0,
    )
    n_b = Node(
        node_id="b",
        component_type="calculator",
        component="calculator",
        input={"expression": "2 + 2", "node_id": "b"},
        depends_on=["a"],
        max_retries=0,
    )
    n_c = Node(
        node_id="c",
        component_type="model",
        component="mock-model",
        input={"prompt": "final step", "node_id": "c"},
        depends_on=["b"],
        max_retries=0,
    )
    plan = Plan(
        run_id="p3-trans-skip",
        nodes=[n_a, n_b, n_c],
        route=["calculator", "calculator", "mock-model"],
        dependencies={"task_type": "arithmetic", "mode": "fast"},
    )
    ex = BoundedExecutor(Run(run_id="p3-trans-skip", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert results["a"].status == "failed"
    assert results["b"].status == "skipped"
    assert results["c"].status == "skipped"
    assert executed == []
    assert receipt.executed_components == []


@pytest.mark.asyncio
async def test_concurrent_model_nodes_respect_max_model_calls_admission_limit():
    """Two parallel ready model nodes with max_model_calls=1 must not launch both."""
    calls = 0

    class _ConcurrentSpy(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            return AdapterResult(
                output="ok",
                provider="mock",
                model="mock-model",
                tier="lightweight",
                usage={"prompt_tokens": 2, "completion_tokens": 1},
                cost_usd=0.0008,
                cost_basis="estimated",
            )

    _ConcurrentSpy()
    n1 = Node(node_id="m1", component_type="model", component="mock-model", input={"prompt": "a"})
    n2 = Node(node_id="m2", component_type="model", component="mock-model", input={"prompt": "b"})
    plan = Plan(
        run_id="p3-conc",
        nodes=[n1, n2],
        route=["mock-model", "mock-model"],
        max_model_calls=1,
        dependencies={"task_type": "general", "mode": "fast", "max_model_calls": 1},
    )
    ex = BoundedExecutor(Run(run_id="p3-conc", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert calls == 1
    assert receipt.model_calls == 1
    statuses = sorted([results["m1"].status, results["m2"].status])
    assert statuses == ["completed", "skipped"]


@pytest.mark.asyncio
async def test_retry_stops_immediately_when_token_budget_exhausted_and_non_retryable_never_retries():
    attempts = 0

    class _FailingCostlyAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            nonlocal attempts
            attempts += 1
            return AdapterResult(
                output="transient failure",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                tier="lightweight",
                usage={"prompt_tokens": 50, "completion_tokens": 0},
                cost_usd=None,
                cost_basis="unavailable",
                metadata={"provider_error": True, "retryable": True},
            )

    _FailingCostlyAdapter()
    n1 = Node(
        node_id="m1",
        component_type="model",
        component="mock-model",
        input={"prompt": "hello"},
        max_retries=2,
    )
    plan = Plan(
        run_id="p3-retry-budget",
        nodes=[n1],
        route=["mock-model"],
        max_retries=0,
        dependencies={"task_type": "general", "mode": "fast", "max_tokens": 20},
    )
    ex = BoundedExecutor(Run(run_id="p3-retry-budget", mode="fast", plan=plan), plan)
    results = await ex.execute()

    assert attempts == 1  # Attempt 2 blocked by max_tokens=20 before retry
    assert results["m1"].status == "failed"
    assert "Budget limit before retry" in (results["m1"].error or "")


@pytest.mark.asyncio
async def test_mid_dag_cancellation_prevents_downstream_execution():
    started = asyncio.Event()
    downstream_ran = False

    class _CancellableAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            nonlocal downstream_ran
            if request.get("node_id") == "m2":
                downstream_ran = True
                return AdapterResult(output="m2", provider="mock", model="mock-model")
            started.set()
            await asyncio.sleep(2.0)
            return AdapterResult(output="m1", provider="mock", model="mock-model")

    _CancellableAdapter()
    n1 = Node(
        node_id="m1",
        component_type="model",
        component="mock-model",
        input={"prompt": "step 1", "node_id": "m1"},
        timeout_ms=5000,
    )
    n2 = Node(
        node_id="m2",
        component_type="model",
        component="mock-model",
        input={"prompt": "step 2", "node_id": "m2"},
        depends_on=["m1"],
        timeout_ms=5000,
    )
    plan = Plan(run_id="p3-cancel", nodes=[n1, n2], route=["mock-model", "mock-model"])
    ex = BoundedExecutor(Run(run_id="p3-cancel", mode="fast", plan=plan), plan)

    task = asyncio.create_task(ex.execute())
    await started.wait()
    ex.cancel()
    results = await task
    receipt = ex.build_receipt()

    assert downstream_ran is False
    assert results["m1"].status == "cancelled"
    assert results["m2"].status == "cancelled"
    assert receipt.validation_status == "cancelled"
    assert receipt.stop_reason == "cancelled_by_user"


@pytest.mark.asyncio
async def test_per_node_timeout_and_retry_exhaustion():
    attempts = 0

    class _TimeoutAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            nonlocal attempts
            attempts += 1
            await asyncio.sleep(0.3)
            return AdapterResult(output="late", provider="mock", model="mock-model")

    _TimeoutAdapter()
    n1 = Node(
        node_id="m1",
        component_type="model",
        component="mock-model",
        input={"prompt": "slow"},
        timeout_ms=60,
        max_retries=1,
    )
    n2 = Node(
        node_id="v1",
        component_type="verifier",
        component="verifier",
        input={"prompt": "slow"},
        depends_on=["m1"],
    )
    plan = Plan(run_id="p3-node-to", nodes=[n1, n2], route=["mock-model", "verifier"], max_retries=0)
    ex = BoundedExecutor(Run(run_id="p3-node-to", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert attempts == 2
    assert results["m1"].status == "failed"
    assert "timed out" in (results["m1"].error or "")
    assert results["v1"].status == "skipped"
    assert receipt.retry_count == 1
    assert receipt.validation_status in ("failed", "abstained")


@pytest.mark.asyncio
async def test_unpriced_completed_model_keeps_receipt_cost_unavailable():
    class _UnpricedLiveLikeAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="gemini-model-light", tier="lightweight")
            adapter_registry.register("gemini-model-light", self)

        async def generate(self, request, model_config):
            return AdapterResult(
                output="Neurons communicate at synapses via neurotransmitters.",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                tier="lightweight",
                usage={"prompt_tokens": 20, "completion_tokens": 10},
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=10,
                metadata={
                    "model": "gemini-3.5-flash-lite",
                    "sources": request.get("sources") or [],
                    "passages": request.get("passages") or [],
                },
            )

    _UnpricedLiveLikeAdapter()
    r_node = Node(
        node_id="r1",
        component_type="retrieval",
        component="vector-retrieval",
        input={"query": "neurons synapses"},
    )
    m_node = Node(
        node_id="m1",
        component_type="model",
        component="gemini-model-light",
        input={"prompt": "How do neurons communicate?"},
        depends_on=["r1"],
    )
    plan = Plan(
        run_id="p3-unpriced",
        nodes=[r_node, m_node],
        route=["vector-retrieval", "gemini-model-light"],
        dependencies={"task_type": "document_qa", "mode": "balanced"},
    )
    ex = BoundedExecutor(Run(run_id="p3-unpriced", mode="balanced", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.cost_basis == "unavailable"
    assert receipt.cost_usd is None
    assert any("token pricing is not configured" in lim.lower() for lim in receipt.limitations)
    assert ex._max_escalation_rounds <= GraphValidator.MAX_RETRIES

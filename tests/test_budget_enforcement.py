"""Phase 2 runtime budget enforcement and execution reliability tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import pytest

from api.app.adapters.base import (
    AdapterResult,
    ComponentSpec,
    CostBasis,
    ModelAdapter,
    registry as adapter_registry,
)
from api.app.evals.metrics import aggregate, compute_case_result
from api.app.evals.runner import BenchmarkRunner
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from packages.shared_schemas.schemas import AgentRole, Node, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_adapter_registry():
    snapshot = dict(adapter_registry._adapters)
    try:
        yield
    finally:
        adapter_registry._adapters.clear()
        adapter_registry._adapters.update(snapshot)


class _SpyAdapter(ModelAdapter):
    """Deterministic fake adapter with configurable cost, pricing, latency, and failures."""

    def __init__(
        self,
        name: str = "spy-model",
        *,
        tier: str = "lightweight",
        estimated_cost_usd: Optional[float] = 0.002,
        actual_cost_usd: Optional[float] = 0.002,
        cost_basis: CostBasis = CostBasis.ESTIMATED,
        usage: Optional[Dict[str, Any]] = None,
        delay_s: float = 0.0,
        fail_sequence: Optional[list[str]] = None,
        low_confidence_output: bool = False,
        started_event: Optional[asyncio.Event] = None,
        gate_event: Optional[asyncio.Event] = None,
    ) -> None:
        super().__init__(name=name, tier=tier)
        self.estimated_cost_usd = estimated_cost_usd
        self.actual_cost_usd = actual_cost_usd
        self.cost_basis = cost_basis
        self.usage_template = usage or {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "usage_basis": "provider_reported",
        }
        self.delay_s = delay_s
        self.fail_sequence = list(fail_sequence or [])
        self.low_confidence_output = low_confidence_output
        self.started_event = started_event
        self.gate_event = gate_event
        self.calls = 0
        self.prompts: list[str] = []
        adapter_registry.register(name, self)

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="model",
            capabilities=["text_generation"],
            input_schema={"prompt": "str"},
            output_schema={"text": "str"},
            provider="custom",
            model=self.name,
            tier=self.tier,
            available=True,
            is_mock=False,
            timeout_ms=5000,
            max_retries=2,
            estimated_cost_usd=self.estimated_cost_usd,
            estimated_latency_ms=20,
        )

    async def generate(self, request: Dict[str, Any], model_config: Dict[str, Any]) -> AdapterResult:
        self.calls += 1
        self.prompts.append(str(request.get("prompt") or ""))
        if self.started_event is not None:
            self.started_event.set()
        if self.gate_event is not None:
            await self.gate_event.wait()
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)

        mode = self.fail_sequence.pop(0) if self.fail_sequence else "ok"
        if mode == "exception":
            raise RuntimeError("boom during provider call")
        if mode == "timeout":
            await asyncio.sleep(5.0)
        if mode == "provider_error_with_usage":
            return AdapterResult(
                output="transient 503 with billed usage",
                provider="custom",
                model=self.name,
                tier=self.tier,
                usage=dict(self.usage_template),
                cost_usd=self.actual_cost_usd,
                cost_basis=self.cost_basis,
                duration_ms=5,
                metadata={"provider_error": True, "retryable": True, "http_status": 503},
            )
        if mode == "provider_error_no_cost":
            return AdapterResult(
                output="transient 503 unbilled",
                provider="custom",
                model=self.name,
                tier=self.tier,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_basis": "unavailable"},
                cost_usd=None,
                cost_basis=CostBasis.UNAVAILABLE,
                duration_ms=5,
                metadata={"provider_error": True, "retryable": True, "http_status": 503},
            )

        meta: Dict[str, Any] = {"model": self.name}
        if self.low_confidence_output:
            meta["simulated_low_confidence"] = True
        return AdapterResult(
            output="Quantum states encode information in qubits.",
            provider="custom",
            model=self.name,
            tier=self.tier,
            usage=dict(self.usage_template),
            cost_usd=self.actual_cost_usd,
            cost_basis=self.cost_basis,
            duration_ms=5,
            metadata=meta,
        )


@pytest.mark.asyncio
async def test_1_estimated_cost_exceeding_budget_blocks_before_launch():
    spy = _SpyAdapter("spy-expensive", estimated_cost_usd=0.01, actual_cost_usd=0.01)
    plan = Plan(
        run_id="b-est-exceed",
        nodes=[Node(node_id="m1", component_type="model", component="spy-expensive", input={"prompt": "hi"})],
        route=["spy-expensive"],
        dependencies={"max_cost_usd": 0.005, "mode": "balanced", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-est-exceed", mode="balanced", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert spy.calls == 0
    assert results["m1"].status == "skipped"
    assert "Budget limit:" in (results["m1"].error or "")
    assert receipt.stop_reason == "budget_exhausted"
    assert receipt.validation_status == "abstained"
    assert (receipt.cost_usd or 0.0) == 0.0


@pytest.mark.asyncio
async def test_2_retry_exceeding_cost_or_call_budget_stops_before_second_attempt():
    # Case A: cost budget exhausted after 1st attempt with billable usage
    spy_cost = _SpyAdapter(
        "spy-retry-cost",
        estimated_cost_usd=0.003,
        actual_cost_usd=0.003,
        fail_sequence=["provider_error_with_usage", "ok"],
    )
    plan_cost = Plan(
        run_id="b-retry-cost",
        max_retries=0,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="spy-retry-cost",
                input={"prompt": "retry cost"},
                max_retries=2,
            )
        ],
        route=["spy-retry-cost"],
        dependencies={"max_cost_usd": 0.005, "mode": "fast", "task_type": "general"},
    )
    ex_cost = BoundedExecutor(Run(run_id="b-retry-cost", mode="fast", plan=plan_cost), plan_cost)
    res_cost = await ex_cost.execute()
    rec_cost = ex_cost.build_receipt()

    assert spy_cost.calls == 1
    assert res_cost["m1"].status == "failed"
    assert "Budget limit before retry:" in (res_cost["m1"].error or "")
    assert rec_cost.cost_usd == pytest.approx(0.003)
    assert rec_cost.budget_consumption["model_attempts_used"] == 1
    assert rec_cost.stop_reason == "budget_exhausted"

    # Case B: max_model_calls counts failed attempts and stops retry 2
    spy_calls = _SpyAdapter(
        "spy-retry-calls",
        estimated_cost_usd=0.001,
        actual_cost_usd=None,
        cost_basis=CostBasis.UNAVAILABLE,
        fail_sequence=["provider_error_no_cost", "provider_error_no_cost", "ok"],
    )
    plan_calls = Plan(
        run_id="b-retry-calls",
        max_retries=0,
        max_model_calls=2,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="spy-retry-calls",
                input={"prompt": "retry calls"},
                max_retries=3,
            )
        ],
        route=["spy-retry-calls"],
        dependencies={"max_model_calls": 2, "mode": "fast", "task_type": "general"},
    )
    ex_calls = BoundedExecutor(Run(run_id="b-retry-calls", mode="fast", plan=plan_calls), plan_calls)
    res_calls = await ex_calls.execute()
    rec_calls = ex_calls.build_receipt()

    assert spy_calls.calls == 2
    assert res_calls["m1"].status == "failed"
    assert "Budget limit before retry:" in (res_calls["m1"].error or "")
    assert rec_calls.budget_consumption["model_attempts_used"] == 2
    assert rec_calls.model_calls == 0
    assert rec_calls.stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_3_verification_exceeding_budget_skips_verifier_and_preserves_completed_node():
    spy = _SpyAdapter("spy-model-v", estimated_cost_usd=0.001, actual_cost_usd=0.001)
    plan = Plan(
        run_id="b-verif-skip",
        max_retries=0,
        nodes=[
            Node(node_id="m1", component_type="model", component="spy-model-v", input={"prompt": "Explain qubits"}),
            Node(
                node_id="v1",
                component_type="verifier",
                component="verifier",
                input={"prompt": "Explain qubits"},
                depends_on=["m1"],
            ),
        ],
        route=["spy-model-v", "verifier"],
        dependencies={"max_cost_usd": 0.0015, "mode": "balanced", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-verif-skip", mode="balanced", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert spy.calls == 1
    assert results["m1"].status == "completed"
    assert "qubits" in results["m1"].output["text"]
    assert results["v1"].status == "skipped"
    assert "Budget limit:" in (results["v1"].error or "")
    assert receipt.cost_usd == pytest.approx(0.001)
    assert receipt.stop_reason == "budget_exhausted"
    assert receipt.node_results["m1"].status == "completed"


@pytest.mark.asyncio
async def test_4_escalation_exceeding_budget_is_blocked_without_calling_stronger_model():
    light = _SpyAdapter("mock-model", tier="lightweight", estimated_cost_usd=0.0008, actual_cost_usd=0.0008, low_confidence_output=True)
    strong = _SpyAdapter("mock-model-stronger", tier="stronger", estimated_cost_usd=0.01, actual_cost_usd=0.01)

    plan = Plan(
        run_id="b-esc-block",
        max_retries=2,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role=AgentRole.SOLVER,
                input={"prompt": "[trigger-recovery] deep check"},
            )
        ],
        route=["mock-model"],
        dependencies={
            "max_cost_usd": 0.002,
            "query": "[trigger-recovery] deep check",
            "mode": "balanced",
            "task_type": "general",
        },
    )
    ex = BoundedExecutor(Run(run_id="b-esc-block", mode="balanced", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert light.calls == 1
    assert strong.calls == 0
    assert receipt.cost_usd == pytest.approx(0.0008)
    assert receipt.stop_reason == "budget_exhausted"
    assert receipt.validation_status == "abstained"
    rejected = plan.dependencies["escalation_decision"]["rejected_actions"]
    assert any("cost budget" in r["reason"].lower() for r in rejected)


@pytest.mark.asyncio
async def test_5_concurrent_nodes_cannot_overspend_remaining_budget_via_race():
    spy = _SpyAdapter("spy-race", estimated_cost_usd=0.001, actual_cost_usd=0.001, delay_s=0.03)
    nodes = [
        Node(node_id=f"p{i}", component_type="model", component="spy-race", input={"prompt": f"q{i}"})
        for i in range(4)
    ]
    plan = Plan(
        run_id="b-race",
        max_retries=0,
        max_model_calls=5,
        nodes=nodes,
        route=["spy-race"] * 4,
        dependencies={"max_cost_usd": 0.002, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-race", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    completed = [r for r in results.values() if r.status == "completed"]
    skipped = [r for r in results.values() if r.status == "skipped"]
    assert spy.calls == 2
    assert len(completed) == 2
    assert len(skipped) == 2
    assert receipt.cost_usd == pytest.approx(0.002)
    assert receipt.budget_consumption["reserved_cost_usd"] == 0.0
    assert receipt.budget_consumption["reserved_model_attempts"] == 0
    assert receipt.stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_6_provider_timeout_reconciles_reservation_and_counts_attempt():
    spy = _SpyAdapter(
        "spy-timeout",
        estimated_cost_usd=0.003,
        actual_cost_usd=0.003,
        fail_sequence=["timeout", "ok"],
    )
    plan = Plan(
        run_id="b-timeout",
        max_retries=0,
        max_model_calls=2,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="spy-timeout",
                input={"prompt": "slow"},
                timeout_ms=50,
                max_retries=1,
            )
        ],
        route=["spy-timeout"],
        dependencies={"max_cost_usd": 0.004, "max_model_calls": 2, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-timeout", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    # Timed-out attempt charged $0.003 floor + 1 model_attempt -> retry costing $0.003 exceeds $0.004 budget
    assert spy.calls == 1
    assert results["m1"].status == "failed"
    assert "Budget limit before retry:" in (results["m1"].error or "")
    assert receipt.budget_consumption["model_attempts_used"] == 1
    assert receipt.budget_consumption["unknown_cost_floor_usd"] == pytest.approx(0.003)
    assert receipt.budget_consumption["reserved_cost_usd"] == 0.0
    assert receipt.budget_consumption["reserved_model_attempts"] == 0


@pytest.mark.asyncio
async def test_7_failed_provider_attempt_with_billable_usage_deducts_budget():
    spy = _SpyAdapter(
        "spy-billable-fail",
        estimated_cost_usd=0.002,
        actual_cost_usd=0.004,
        usage={"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75, "usage_basis": "provider_reported"},
        fail_sequence=["provider_error_with_usage", "ok"],
    )
    plan = Plan(
        run_id="b-billable-fail",
        max_retries=0,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="spy-billable-fail",
                input={"prompt": "q"},
                max_retries=1,
            )
        ],
        route=["spy-billable-fail"],
        dependencies={"max_cost_usd": 0.005, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-billable-fail", mode="fast", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert spy.calls == 1
    assert receipt.cost_usd == pytest.approx(0.004)
    assert receipt.usage_summary["total_tokens"] == 75
    assert receipt.budget_consumption["model_attempts_used"] == 1
    assert receipt.stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_8_missing_pricing_and_usage_applies_strict_safe_policy():
    spy = _SpyAdapter(
        "spy-unpriced-unknown",
        estimated_cost_usd=None,
        actual_cost_usd=None,
        cost_basis=CostBasis.UNAVAILABLE,
        usage={"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35, "usage_basis": "estimated"},
    )
    n1 = Node(node_id="m1", component_type="model", component="spy-unpriced-unknown", input={"prompt": "q1"})
    n2 = Node(
        node_id="m2",
        component_type="model",
        component="spy-unpriced-unknown",
        input={"prompt": "q2"},
        depends_on=["m1"],
    )
    plan = Plan(
        run_id="b-unpriced",
        max_retries=0,
        nodes=[n1, n2],
        route=["spy-unpriced-unknown", "spy-unpriced-unknown"],
        dependencies={"max_cost_usd": 0.05, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-unpriced", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    # Unknown model does NOT default to $0.00 and strict_cost_budget blocks chained unpriced call after 1st unpriced execution
    assert spy.calls == 1
    assert results["m1"].status == "completed"
    assert results["m2"].status == "skipped"
    assert "unknown model cost" in (results["m2"].error or "").lower()
    assert receipt.cost_usd is None
    assert receipt.cost_basis == "unavailable"
    assert receipt.budget_consumption["unknown_cost_floor_usd"] >= 0.005
    assert receipt.budget_consumption["unpriced_model_attempts"] == 1


@pytest.mark.asyncio
async def test_9_reservation_reconciliation_releases_excess_estimate_on_success():
    # Node 1 estimates $0.004 but only costs $0.001, allowing Node 2 ($0.004 est) inside $0.005 cap
    spy = _SpyAdapter("spy-reconcile", estimated_cost_usd=0.004, actual_cost_usd=0.001)
    n1 = Node(node_id="m1", component_type="model", component="spy-reconcile", input={"prompt": "step1"})
    n2 = Node(node_id="m2", component_type="model", component="spy-reconcile", input={"prompt": "step2"}, depends_on=["m1"])
    plan = Plan(
        run_id="b-reconcile",
        max_retries=0,
        nodes=[n1, n2],
        route=["spy-reconcile", "spy-reconcile"],
        dependencies={"max_cost_usd": 0.005, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-reconcile", mode="fast", plan=plan), plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert spy.calls == 2
    assert results["m1"].status == "completed"
    assert results["m2"].status == "completed"
    assert receipt.cost_usd == pytest.approx(0.002)
    assert receipt.budget_consumption["reserved_cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_10_reservation_cleanup_after_exception_and_cancellation():
    # Part A: Exception during _execute_once releases reservation & records failed attempt
    spy_err = _SpyAdapter(
        "spy-exc",
        estimated_cost_usd=0.002,
        actual_cost_usd=0.002,
        fail_sequence=["exception", "ok"],
    )
    plan_err = Plan(
        run_id="b-exc",
        max_retries=0,
        max_model_calls=2,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="spy-exc",
                input={"prompt": "boom"},
                max_retries=1,
            )
        ],
        route=["spy-exc"],
        dependencies={"max_cost_usd": 0.01, "max_model_calls": 2, "mode": "fast", "task_type": "general"},
    )
    ex_err = BoundedExecutor(Run(run_id="b-exc", mode="fast", plan=plan_err), plan_err)
    res_err = await ex_err.execute()
    rec_err = ex_err.build_receipt()

    assert spy_err.calls == 2
    assert res_err["m1"].status == "completed"
    assert rec_err.budget_consumption["reserved_cost_usd"] == 0.0
    assert rec_err.budget_consumption["reserved_model_attempts"] == 0
    assert rec_err.budget_consumption["model_attempts_used"] == 2

    # Part B: Mid-flight cancellation releases reservation cleanly
    started = asyncio.Event()
    gate = asyncio.Event()
    spy_cancel = _SpyAdapter(
        "spy-cancel",
        estimated_cost_usd=0.003,
        actual_cost_usd=0.003,
        started_event=started,
        gate_event=gate,
    )
    plan_cancel = Plan(
        run_id="b-cancel",
        nodes=[Node(node_id="m1", component_type="model", component="spy-cancel", input={"prompt": "wait"})],
        route=["spy-cancel"],
        dependencies={"max_cost_usd": 0.01, "mode": "fast", "task_type": "general"},
    )
    ex_cancel = BoundedExecutor(Run(run_id="b-cancel", mode="fast", plan=plan_cancel), plan_cancel)
    task = asyncio.create_task(ex_cancel.execute())
    await started.wait()
    ex_cancel.cancel()
    res_cancel = await task
    rec_cancel = ex_cancel.build_receipt()

    assert spy_cancel.calls == 1
    assert res_cancel["m1"].status == "cancelled"
    assert rec_cancel.budget_consumption["reserved_cost_usd"] == 0.0
    assert rec_cancel.budget_consumption["reserved_model_attempts"] == 0
    assert rec_cancel.stop_reason == "cancelled_by_user"


@pytest.mark.asyncio
async def test_11_budget_exhaustion_with_already_running_task_preserves_running_result():
    started = asyncio.Event()
    gate = asyncio.Event()
    spy_slow = _SpyAdapter(
        "spy-running",
        estimated_cost_usd=0.001,
        actual_cost_usd=0.001,
        started_event=started,
        gate_event=gate,
    )
    spy_fast = _SpyAdapter("spy-other", estimated_cost_usd=0.001, actual_cost_usd=0.001)
    plan = Plan(
        run_id="b-already-running",
        max_retries=0,
        nodes=[
            Node(node_id="a1", component_type="model", component="spy-running", input={"prompt": "running"}),
            Node(node_id="b1", component_type="model", component="spy-other", input={"prompt": "too expensive"}),
        ],
        route=["spy-running", "spy-other"],
        dependencies={"max_cost_usd": 0.0015, "mode": "fast", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="b-already-running", mode="fast", plan=plan), plan)
    task = asyncio.create_task(ex.execute())
    await started.wait()
    gate.set()
    results = await task
    receipt = ex.build_receipt()

    assert spy_slow.calls == 1
    assert spy_fast.calls == 0
    assert results["a1"].status == "completed"
    assert results["b1"].status == "skipped"
    assert receipt.cost_usd == pytest.approx(0.001)
    assert receipt.stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_12_checkpoint_resume_without_double_counting(tmp_path):
    ds_path = tmp_path / "mini_budget.jsonl"
    rows = [
        {"__meta__": True, "version": "budget-test-1", "expected_case_count": 3},
        {"case_id": "c1", "category": "general", "query": "Explain qubits", "expected_answer": "qubits", "mode": "fast"},
        {"case_id": "c2", "category": "general", "query": "Explain qubits again", "expected_answer": "qubits", "mode": "fast"},
        {"case_id": "c3", "category": "arithmetic", "query": "What is 3 + 4?", "expected_answer": "7", "mode": "fast"},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ckpt_path = str(tmp_path / "ckpt.json")

    runner = BenchmarkRunner(mode="mock", comparison_mode="controlled", rate_limit_delay_ms=0, max_retries=0)
    run_case_calls: list[str] = []
    orig_run_case = runner.run_case

    async def tracked_run_case(case):
        run_case_calls.append(case.case_id)
        return await orig_run_case(case)

    runner.run_case = tracked_run_case  # type: ignore[method-assign]

    # c1 costs $0.0113 ($0.0105 controlled + $0.0008 adaptive). Without double-counting baseline+controlled_baseline,
    # c1 ($0.0113 < $0.012) runs, c2 pushes cumulative to $0.0226 >= $0.012, and c3 is skipped cleanly.
    part = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        max_cost_usd=0.012,
        checkpoint_path=ckpt_path,
    )
    assert part["stopped_reason"] == "benchmark_cost_limit_reached"
    assert part["attempted_cases"] == 2
    assert part["skipped_cases"] == 1
    assert run_case_calls == ["c1", "c2"]

    resumed = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        max_cost_usd=1.0,
        resume_from=ckpt_path,
    )
    assert resumed["stopped_reason"] == "completed"
    assert resumed["completed_cases"] == 3
    assert run_case_calls == ["c1", "c2", "c3"]  # Completed checkpointed cases never re-run
    assert resumed["case_reconciliation"]["reconciles"] is True
    assert resumed["adaptive_summary"]["total_cases"] == 3
    assert resumed["baseline_summary"]["total_cases"] == 3
    assert resumed["adaptive_summary"]["total_cost_usd"] == pytest.approx(
        sum(c["adaptive"]["cost_usd"] for c in resumed["cases"] if c["adaptive"]["cost_usd"] is not None)
    )
    assert len({c["case_id"] for c in resumed["cases"]}) == 3


@pytest.mark.asyncio
async def test_13_zero_and_near_zero_budget_enforces_paid_block_and_free_calc():
    # Zero budget lets $0.00 calculator succeed cleanly
    calc_plan = plan_run(RunRequest(query="What is 9 * 9?", mode="fast", max_cost_usd=0.0), run_id="b-zero-calc")
    ex_calc = BoundedExecutor(Run(run_id="b-zero-calc", mode="fast", plan=calc_plan), calc_plan)
    await ex_calc.execute()
    rec_calc = ex_calc.build_receipt()
    assert rec_calc.answer == "81"
    assert rec_calc.cost_usd == 0.0
    assert rec_calc.validation_status == "passed"

    # Zero budget blocks paid model cleanly
    spy = _SpyAdapter("spy-zero", estimated_cost_usd=0.0008, actual_cost_usd=0.0008)
    zero_plan = Plan(
        run_id="b-zero-paid",
        nodes=[Node(node_id="m1", component_type="model", component="spy-zero", input={"prompt": "hi"})],
        route=["spy-zero"],
        dependencies={"max_cost_usd": 0.0, "mode": "fast", "task_type": "general"},
    )
    ex_zero = BoundedExecutor(Run(run_id="b-zero-paid", mode="fast", plan=zero_plan), zero_plan)
    await ex_zero.execute()
    rec_zero = ex_zero.build_receipt()
    assert spy.calls == 0
    assert rec_zero.stop_reason == "budget_exhausted"

    # Near-zero ($0.0001) also blocks paid model cleanly
    near_plan = Plan(
        run_id="b-near-zero",
        nodes=[Node(node_id="m1", component_type="model", component="spy-zero", input={"prompt": "hi"})],
        route=["spy-zero"],
        dependencies={"max_cost_usd": 0.0001, "mode": "fast", "task_type": "general"},
    )
    ex_near = BoundedExecutor(Run(run_id="b-near-zero", mode="fast", plan=near_plan), near_plan)
    await ex_near.execute()
    assert spy.calls == 0
    assert ex_near.build_receipt().stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_14_exact_boundary_remaining_eq_vs_lt_estimated_cost():
    spy = _SpyAdapter("spy-edge", estimated_cost_usd=0.0008, actual_cost_usd=0.0008)

    # Exact fit: 0.0008 + 0.0008 == 0.0016 -> both execute
    n1 = Node(node_id="m1", component_type="model", component="spy-edge", input={"prompt": "a"})
    n2 = Node(node_id="m2", component_type="model", component="spy-edge", input={"prompt": "b"}, depends_on=["m1"])
    fit_plan = Plan(
        run_id="b-exact-fit",
        max_retries=0,
        nodes=[n1, n2],
        route=["spy-edge", "spy-edge"],
        dependencies={"max_cost_usd": 0.0016, "mode": "fast", "task_type": "general"},
    )
    ex_fit = BoundedExecutor(Run(run_id="b-exact-fit", mode="fast", plan=fit_plan), fit_plan)
    res_fit = await ex_fit.execute()
    assert spy.calls == 2
    assert res_fit["m1"].status == "completed"
    assert res_fit["m2"].status == "completed"
    assert ex_fit.build_receipt().cost_usd == pytest.approx(0.0016)

    # Slightly short: 0.0008 + 0.0008 = 0.0016 > 0.0015 -> only m1 runs, m2 blocked
    spy.calls = 0
    n1b = Node(node_id="m1", component_type="model", component="spy-edge", input={"prompt": "a"})
    n2b = Node(node_id="m2", component_type="model", component="spy-edge", input={"prompt": "b"}, depends_on=["m1"])
    short_plan = Plan(
        run_id="b-exact-short",
        max_retries=0,
        nodes=[n1b, n2b],
        route=["spy-edge", "spy-edge"],
        dependencies={"max_cost_usd": 0.0015, "mode": "fast", "task_type": "general"},
    )
    ex_short = BoundedExecutor(Run(run_id="b-exact-short", mode="fast", plan=short_plan), short_plan)
    res_short = await ex_short.execute()
    assert spy.calls == 1
    assert res_short["m1"].status == "completed"
    assert res_short["m2"].status == "skipped"
    rec_short = ex_short.build_receipt()
    assert rec_short.cost_usd == pytest.approx(0.0008)
    assert rec_short.stop_reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_15_complete_execution_within_budget_and_historical_metric_distinction():
    plan = plan_run(
        RunRequest(query="Explain what a load balancer does.", mode="balanced", max_cost_usd=0.05, max_model_calls=3),
        run_id="b-complete-ok",
    )
    ex = BoundedExecutor(Run(run_id="b-complete-ok", mode="balanced", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.validation_status == "passed"
    assert receipt.stop_reason == "completed"
    assert (receipt.cost_usd or 0.0) <= 0.05
    assert receipt.budget_consumption["model_attempts_used"] <= 3
    assert receipt.budget_consumption["reserved_cost_usd"] == 0.0

    # Verify metrics distinction: max_escalations_reached under budget is NOT counted as a budget_violation
    case_esc = compute_case_result(
        "technical_diagnosis",
        "Check logs",
        {
            "output": None,
            "status": "abstained",
            "elapsed_ms": 4000,
            "cost_usd": 0.005675,
            "cost_basis": "estimated",
            "model_calls": 2,
            "model_attempts": 2,
            "escalated": True,
            "abstained": True,
            "verification_passed": False,
            "provider": "gemini",
            "stop_reason": "max_escalations_reached",
            "budget_consumption": {
                "cost_used_usd": 0.005675,
                "max_cost_usd": 1.0,
                "model_calls_used": 2,
                "model_attempts_used": 2,
                "max_model_calls": 5,
            },
        },
    )
    assert case_esc["budget_violation"] is False
    assert case_esc["budget_overspend"] is False
    assert case_esc["escalation_limit_reached"] is True

    agg = aggregate([case_esc])
    assert agg["budget_violation_count"] == 0
    assert agg["budget_overspend_count"] == 0
    assert agg["escalation_limit_reached_count"] == 1

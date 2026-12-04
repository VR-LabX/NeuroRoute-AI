"""Phase 3 tests: dynamic spec-driven routing, verification-driven adaptation, budgets, and backoff."""

from __future__ import annotations

import pytest

import api.app.main  # noqa: F401
from api.app.adapters.base import (
    AdapterResult,
    ComponentSpec,
    ModelAdapter,
    registry as adapter_registry,
)
from api.app.budget import BudgetController
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.router_enhanced import EnhancedAnalyzer
from api.app.validator import GraphValidator, ValidationError
from packages.shared_schemas.schemas import AgentRole, Node, Plan, Run


def test_dynamic_spec_driven_routing_uses_live_registry_specs(monkeypatch):
    """EnhancedAnalyzer reads live ComponentSpecs for cost/latency/capabilities instead of static lookups."""
    analyzer = EnhancedAnalyzer()
    orig_retrieval = adapter_registry.get("vector-retrieval")
    assert orig_retrieval is not None

    class _CustomRetrieval(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="custom-semantic-ret", tier="lightweight")

        def describe(self) -> ComponentSpec:
            return ComponentSpec(
                component_id=self.name,
                component_type="retrieval",
                capabilities=["semantic_vector_retrieval"],
                input_schema={"query": "str"},
                output_schema={"text": "str"},
                provider="chromadb",
                model="custom-embed-v1",
                tier="lightweight",
                available=True,
                is_mock=False,
                timeout_ms=5000,
                max_retries=1,
                estimated_cost_usd=0.0042,
                estimated_latency_ms=420,
            )

        async def generate(self, request, model_config):
            return AdapterResult(output="ok", provider="chromadb", model="custom-embed-v1", tier="lightweight")

    # Mark default vector-retrieval temporarily unavailable inside scoped monkeypatch context
    orig_describe = orig_retrieval.describe
    custom = _CustomRetrieval()
    with monkeypatch.context() as mp:
        mp.setattr(
            orig_retrieval,
            "describe",
            lambda: orig_describe().model_copy(update={"available": False}),
        )
        adapter_registry.register(custom.name, custom)
        try:
            dec = analyzer.analyze("What does the document say about neurons?", mode="balanced")
            assert "custom-semantic-ret" in dec.components
            assert "vector-retrieval" not in dec.components
            selected_ids = {s["component_id"]: s for s in dec.budget_summary["selected_specs"]}
            assert selected_ids["custom-semantic-ret"]["estimated_cost_usd"] == pytest.approx(0.0042)
            assert selected_ids["custom-semantic-ret"]["estimated_latency_ms"] == 420
        finally:
            adapter_registry._adapters.pop(custom.name, None)

    # Current facts explicitly notes absence of live_web_search adapter
    cf_dec = analyzer.analyze("What is the current weather in Tokyo today?", mode="balanced")
    assert "vector-retrieval" in cf_dec.components
    assert any("live_web_search" in c for c in cf_dec.constraints_applied)


@pytest.mark.asyncio
async def test_verification_failure_triggers_deterministic_tool_recovery_and_verifies():
    """Phase 3 Acceptance: Initial execution fails verification -> recovery changes path -> verified deterministic result."""
    query = "Calculate (18 + 22) * 3"
    plan = Plan(
        run_id="p3_det_tool_rec",
        max_retries=2,
        nodes=[
            Node(
                node_id="llm_draft",
                component_type="model",
                component="mock-model",
                agent_role=AgentRole.SOLVER,
                input={"prompt": query},
                depends_on=[],
                max_retries=0,
            )
        ],
        route=["mock-model"],
        dependencies={
            "task_type": "arithmetic",
            "mode": "balanced",
            "query": query,
            "analysis": {"task_type": "arithmetic", "evidence_required": "low"},
        },
    )
    ex = BoundedExecutor(Run(run_id="p3_det_tool_rec", mode="balanced", plan=plan), plan)
    results = await ex.execute()
    rec = ex.build_receipt(answer=extract_clean_answer(plan, results))

    assert any(h.get("selected_action") == "run_deterministic_tool" for h in rec.escalation_history)
    assert "calculator" in (rec.executed_components or [])
    assert rec.answer == "120"
    assert rec.validation_status == "passed"
    assert rec.stop_reason == "completed_after_escalation"


@pytest.mark.asyncio
async def test_verification_failure_when_recovery_impossible_ends_truthfully():
    """When recovery path still cannot ground claims, system ends with truthful non-passing outcome."""
    plan = Plan(
        run_id="p3_fail_truthful",
        max_retries=1,
        nodes=[
            Node(
                node_id="m_fail",
                component_type="model",
                component="mock-model",
                agent_role=AgentRole.SOLVER,
                input={"prompt": "What does unindexed_zz_file_404 say?"},
                depends_on=[],
                max_retries=0,
            )
        ],
        route=["mock-model"],
        dependencies={
            "task_type": "document_qa",
            "mode": "high_assurance",
            "query": "What does unindexed_zz_file_404 say?",
            "uploaded_docs": [],
        },
    )
    ex = BoundedExecutor(Run(run_id="p3_fail_truthful", mode="high_assurance", plan=plan), plan)
    await ex.execute()
    rec = ex.build_receipt()

    assert len(rec.escalation_history) >= 1
    assert rec.validation_status in ("failed", "abstained")
    assert rec.verification_outcome in ("failed", "abstained")
    assert rec.evidence[0]["task_outcome"] != "verified_success"


@pytest.mark.asyncio
async def test_exhausted_budget_prevents_subsequent_node_and_records_budget_exhausted():
    """Phase 3 Acceptance: Projected cost & exhausted token budgets prevent further execution cleanly."""
    # 1. BudgetController blocks projected over-budget node before launching
    bc = BudgetController(max_cost_usd=0.005, max_model_calls=5, timeout_ms=10000)
    bc.cost_used_usd = 0.001
    violation = bc.check_with_reserved("model", elapsed_ms=10, next_node_cost_usd=0.01)
    assert violation is not None
    assert "exceed budget" in violation

    # 2. Mid-DAG max_tokens exhaustion skips downstream model node cleanly & stops with budget_exhausted
    plan = Plan(
        run_id="p3_mid_dag_budget",
        max_retries=0,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role=AgentRole.SOLVER,
                input={"prompt": "Explain AI inference briefly"},
                depends_on=[],
                max_retries=0,
            ),
            Node(
                node_id="m2",
                component_type="model",
                component="mock-model-stronger",
                agent_role=AgentRole.SOLVER,
                input={"prompt": "Refine AI inference explanation"},
                depends_on=["m1"],
                max_retries=0,
            ),
        ],
        route=["mock-model", "mock-model-stronger"],
        dependencies={
            "task_type": "general",
            "mode": "balanced",
            "max_tokens": 5,
            "max_cost_usd": 1.0,
            "query": "Explain AI inference",
        },
    )
    ex = BoundedExecutor(Run(run_id="p3_mid_dag_budget", mode="balanced", plan=plan), plan)
    results = await ex.execute()
    rec = ex.build_receipt()

    assert results["m1"].status == "completed"
    assert results["m2"].status == "skipped"
    assert "Budget limit:" in (results["m2"].error or "")
    assert rec.stop_reason == "budget_exhausted"
    assert rec.validation_status == "abstained"


@pytest.mark.asyncio
async def test_retry_backoff_and_validator_cycle_rejection():
    """Transient retryable node failure uses bounded exponential backoff; cycles are rejected."""
    attempts = {"n": 0}

    class _FlakyAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="flaky-test-model", tier="lightweight")

        async def generate(self, request, model_config):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return AdapterResult(
                    output="Transient rate limit",
                    provider="mock",
                    model=self.name,
                    tier="lightweight",
                    metadata={"provider_error": True, "retryable": True},
                )
            return AdapterResult(
                output="AI inference routes inputs adaptively.",
                provider="mock",
                model=self.name,
                tier="lightweight",
            )

    flaky = _FlakyAdapter()
    adapter_registry.register(flaky.name, flaky)
    try:
        plan = Plan(
            run_id="p3_retry_backoff",
            max_retries=1,
            nodes=[
                Node(
                    node_id="f1",
                    component_type="model",
                    component="flaky-test-model",
                    agent_role=AgentRole.SOLVER,
                    input={"prompt": "Explain AI inference"},
                    depends_on=[],
                    max_retries=1,
                )
            ],
            route=["flaky-test-model"],
            dependencies={"task_type": "general", "mode": "fast", "query": "Explain AI inference"},
        )
        ex = BoundedExecutor(Run(run_id="p3_retry_backoff", mode="fast", plan=plan), plan)
        res = await ex.execute()
        rec = ex.build_receipt()
        assert attempts["n"] == 2
        assert res["f1"].status == "completed"
        assert rec.retry_count == 1
    finally:
        adapter_registry._adapters.pop(flaky.name, None)

    # GraphValidator rejects cyclic plans cleanly
    validator = GraphValidator()
    cyclic_plan = Plan(
        run_id="p3_cycle",
        nodes=[
            Node(node_id="a", component_type="model", component="mock-model", depends_on=["b"]),
            Node(node_id="b", component_type="model", component="mock-model", depends_on=["a"]),
        ],
        route=["mock-model", "mock-model"],
    )
    with pytest.raises(ValidationError, match="cycle"):
        validator.validate(cyclic_plan)

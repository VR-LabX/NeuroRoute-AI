"""Phase 2 behavioral routing tests.

Proves that task analysis, complexity estimation, risk separation, and budget/tool
constraints actually change real execution behavior (not just displayed labels),
expose clear decision explanations, and handle unsupported/unavailable providers honestly.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app.adapters.base import registry as adapter_registry
from api.app.analyzer import RequestAnalyzer
from api.app.executor import BoundedExecutor
from api.app.main import app
from api.app.planner import plan_run
from api.app.router_enhanced import EnhancedAnalyzer
from packages.shared_schemas.schemas import Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


@pytest.mark.asyncio
async def test_materially_different_tasks_produce_distinct_actual_execution():
    # 1. Arithmetic (including NL variations) -> deterministic calculator, 0 LLM calls
    arith_req = RunRequest(query="How much is (15 + 25) * 3?", mode="balanced")
    arith_plan = plan_run(arith_req, "p2-arith", bypass_active_policy=True)
    arith_exec = BoundedExecutor(Run(run_id="p2-arith", mode="balanced", plan=arith_plan), arith_plan)
    await arith_exec.execute()
    arith_receipt = arith_exec.build_receipt()

    assert arith_receipt.executed_components == ["calculator"]
    assert arith_receipt.model_calls == 0
    assert arith_receipt.tool_executions == 1
    assert arith_receipt.answer == "120"
    assert arith_receipt.cost_usd == 0.0
    assert "deterministic_arithmetic" in arith_plan.dependencies["analysis"]["required_capabilities"]

    # 2. Evidence-seeking document query -> retrieval + model -> citations attached
    doc_req = RunRequest(
        query="According to the runbook, how do we mitigate PostgreSQL pool exhaustion?",
        mode="balanced",
    )
    doc_plan = plan_run(doc_req, "p2-doc", bypass_active_policy=True)
    doc_exec = BoundedExecutor(Run(run_id="p2-doc", mode="balanced", plan=doc_plan), doc_plan)
    await doc_exec.execute()
    doc_receipt = doc_exec.build_receipt()

    assert "vector-retrieval" in doc_receipt.executed_components
    assert doc_receipt.model_calls == 1
    assert len(doc_receipt.citations) >= 1
    assert "PgBouncer" in (doc_receipt.answer or "")

    # 3. Complex analytical/architectural comparison -> high complexity -> stronger tier
    complex_q = (
        "Compare and contrast Raft vs Paxos consensus trade-offs and design a "
        "multi-region failover strategy under network partitions."
    )
    complex_req = RunRequest(query=complex_q, mode="balanced")
    complex_plan = plan_run(complex_req, "p2-complex", bypass_active_policy=True)
    assert complex_plan.dependencies["complexity"] == "high"
    assert "stronger_reasoning" in complex_plan.dependencies["analysis"]["required_capabilities"]
    assert complex_plan.route == ["mock-model-stronger"]

    complex_exec = BoundedExecutor(
        Run(run_id="p2-complex", mode="balanced", plan=complex_plan), complex_plan
    )
    await complex_exec.execute()
    complex_receipt = complex_exec.build_receipt()
    assert complex_receipt.executed_components == ["mock-model-stronger"]
    assert complex_receipt.models_used == ["mock-model-stronger"]

    # 4. Simple general query -> lowest-cost lightweight tier only (skips retrieval & verifier)
    simple_req = RunRequest(query="Explain AI inference briefly.", mode="balanced")
    simple_plan = plan_run(simple_req, "p2-simple", bypass_active_policy=True)
    simple_exec = BoundedExecutor(
        Run(run_id="p2-simple", mode="balanced", plan=simple_plan), simple_plan
    )
    await simple_exec.execute()
    simple_receipt = simple_exec.build_receipt()
    assert simple_receipt.executed_components == ["mock-model"]
    assert simple_receipt.tool_executions == 0
    assert simple_receipt.cost_usd < complex_receipt.cost_usd


@pytest.mark.asyncio
async def test_underspecified_deictic_query_routes_to_clarification_behavior():
    req = RunRequest(query="Please update it", mode="balanced")
    plan = plan_run(req, "p2-clarify", bypass_active_policy=True)
    assert plan.dependencies["analysis"]["clarification_needed"] is True
    assert plan.route == ["mock-model"]

    ex = BoundedExecutor(Run(run_id="p2-clarify", mode="balanced", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()
    assert "Clarification needed" in (receipt.answer or "")
    assert receipt.model_calls == 1


@pytest.mark.asyncio
async def test_high_risk_simple_query_executes_stronger_and_verifier_and_records_evidence():
    req = RunRequest(query="What is the dosage of this medication?", mode="fast")
    plan = plan_run(req, "p2-risk", bypass_active_policy=True)
    assert plan.dependencies["risk"] == "high"
    assert plan.dependencies["complexity"] == "low"
    assert plan.dependencies["mode"] == "high_assurance"
    assert plan.route == ["mock-model-stronger", "verifier"]

    ex = BoundedExecutor(Run(run_id="p2-risk", mode="fast", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()
    assert receipt.executed_components == ["mock-model-stronger", "verifier"]
    assert receipt.tool_executions == 1
    assert "cannot provide medical dosage" in (receipt.answer or "").lower()
    ev0 = receipt.evidence[0]
    assert ev0["planned_route"] == ["mock-model-stronger", "verifier"]
    assert ev0["executed_components"] == ["mock-model-stronger", "verifier"]
    assert ev0["stop_reason"] == "completed"


def test_budget_and_tool_constraints_and_preview_parity():
    with TestClient(app) as tc:
        # Tight max_cost_usd forces downgrade from stronger+verifier to cheaper feasible route
        preview = tc.post(
            "/api/plan/preview",
            json={
                "query": "What does the uploaded file say about synapses?",
                "mode": "high_assurance",
                "max_cost_usd": 0.003,
            },
        )
        assert preview.status_code == 200
        pdata = preview.json()
        assert pdata["feasible"] is True
        assert pdata["estimated_cost_usd"] <= 0.003
        assert len(pdata["constraints_applied"]) >= 1
        assert pdata["required_capabilities"]
        assert pdata["budget_summary"]["max_cost_usd"] == 0.003

        # Impossible max_model_calls=0 for non-arithmetic query is flagged infeasible cleanly
        # Note: RunRequest enforces max_model_calls >= 1; test max_cost_usd=0.0001 instead
        infeasible = tc.post(
            "/api/plan/preview",
            json={
                "query": "Explain quantum computing",
                "mode": "balanced",
                "max_cost_usd": 0.0001,
            },
        )
        assert infeasible.status_code == 200
        assert infeasible.json()["feasible"] is False


def test_unavailable_live_provider_discloses_fallback_transparently():
    with patch.dict(
        os.environ,
        {
            "APP_ENV": "development",
            "PYTEST_CURRENT_TEST": "",
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "",
            "USE_LIVE_HF": "false",
        },
        clear=False,
    ):
        # Simulate unconfigured Gemini adapter
        gemini_light = adapter_registry.get("gemini-model-light")
        gemini_strong = adapter_registry.get("gemini-model")
        old_light_avail = getattr(gemini_light, "_available", True)
        old_strong_avail = getattr(gemini_strong, "_available", True)
        if gemini_light:
            gemini_light._available = False
        if gemini_strong:
            gemini_strong._available = False
        try:
            analyzer = EnhancedAnalyzer()
            dec = analyzer.analyze("Explain caching", mode="balanced")
            assert dec.components == ["mock-model"]
            assert dec.provider_fallback is not None
            assert "gemini" in dec.provider_fallback.lower()
            assert any("gemini" in c.lower() for c in dec.constraints_applied)
        finally:
            if gemini_light:
                gemini_light._available = old_light_avail
            if gemini_strong:
                gemini_strong._available = old_strong_avail


def test_calculator_rejects_excessive_exponent():
    from api.app.tools.calculator import CalculatorError, evaluate

    assert evaluate("2 ** 10") == 1024
    with pytest.raises(CalculatorError, match="safe limit"):
        evaluate("2 ** 50000")
    # Oversized exponent must not route to calculator
    a = RequestAnalyzer()
    res = a.analyze("What is 2 ** 50000?")
    assert res["task_type"] != "arithmetic"

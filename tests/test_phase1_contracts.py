"""Phase 1 contract & end-to-end integration tests.

Verifies that:
- evidence_required levels ('low' | 'moderate' | 'high') are never truthy-coerced to True
- RunRequest.max_tokens forwards into adapter model_config
- VerifierAdapter never verifies raw user prompt when candidate_answer is empty/missing
- extract_clean_answer skips simulated_low_confidence drafts and verifier echoes
- Global timeout marks incomplete nodes cleanly instead of leaving stale pending states
- /api/runs/{run_id}/replay forwards uploaded docs and avoids fabricating unavailable costs
- End-to-end successful, rejected, and cancelled API flows work cleanly
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.verifier import VerifierAdapter
from api.app.analyzer import is_evidence_required
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.main import app
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def test_evidence_required_helper_and_enrichment():
    assert is_evidence_required("low", "general") is False
    assert is_evidence_required("moderate", "general") is True
    assert is_evidence_required("high", "general") is True
    assert is_evidence_required(False, "document_qa") is False
    assert is_evidence_required(True, "general") is True
    assert is_evidence_required(None, "document_qa") is True
    assert is_evidence_required(None, "general") is False

    req = RunRequest(query="Explain how TCP congestion control works", mode="balanced")
    plan = plan_run(req, "run-p1-ev")
    solver = next(n for n in plan.nodes if n.component_type == "model")
    ex = BoundedExecutor(Run(run_id="run-p1-ev", mode="balanced", plan=plan), plan)
    enriched = ex._enrich_node_input(solver, {})
    assert enriched["evidence_required"] == "low"


@pytest.mark.asyncio
async def test_max_tokens_forwarded_to_model_adapter():
    seen_configs = []

    class _SpyAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            seen_configs.append(dict(model_config))
            return AdapterResult(
                output="Concise TCP explanation.",
                provider="mock",
                model="mock-model",
                tier="lightweight",
                usage={"prompt_tokens": 5, "completion_tokens": 3},
                cost_usd=0.0008,
                cost_basis="estimated",
                duration_ms=2,
            )

    _SpyAdapter()
    req = RunRequest(query="Explain TCP vs UDP", mode="fast", max_tokens=128)
    plan = plan_run(req, "run-p1-maxtok", bypass_active_policy=True)
    run = Run(run_id="run-p1-maxtok", mode="fast", plan=plan)
    ex = BoundedExecutor(run, plan)
    await ex.execute()

    assert seen_configs
    assert seen_configs[0].get("max_tokens") == 128


@pytest.mark.asyncio
async def test_verifier_never_verifies_raw_prompt_when_candidate_missing_or_empty():
    adapter = VerifierAdapter(name="verifier-p1-test")
    res_empty = await adapter.generate(
        {"prompt": "What is the capital of France?", "candidate_answer": ""},
        {},
    )
    assert res_empty.metadata["verified"] is False
    assert any(
        c["name"] == "non_empty_output" and c["status"] == "failed"
        for c in res_empty.metadata["check_results"]
    )

    # DAG enrichment sets candidate_answer="" when upstream solver returned empty text
    m_node = Node(
        node_id="m1",
        component_type="model",
        component="mock-model",
        input={"prompt": "User question"},
    )
    v_node = Node(
        node_id="v1",
        component_type="verifier",
        component="verifier",
        input={"prompt": "User question", "risk": "low"},
        depends_on=["m1"],
    )
    plan = Plan(run_id="run-p1-vempty", nodes=[m_node, v_node], route=["mock-model", "verifier"])
    ex = BoundedExecutor(Run(run_id="run-p1-vempty", mode="balanced", plan=plan), plan)
    enriched = ex._enrich_node_input(
        v_node,
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="mock",
                output={"text": ""},
            )
        },
    )
    assert enriched["candidate_answer"] == ""


@pytest.mark.asyncio
async def test_extract_clean_answer_skips_verifier_and_unverified_drafts():
    req = RunRequest(
        query="[trigger-recovery] Verify abstention omits simulated draft",
        mode="balanced",
        max_model_calls=1,
    )
    plan = plan_run(req, "run-p1-abs", bypass_active_policy=True)
    run = Run(run_id="run-p1-abs", mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.validation_status == "abstained"
    assert receipt.stop_reason == "budget_exhausted"
    assert extract_clean_answer(plan, results) is None
    assert receipt.answer is None


@pytest.mark.asyncio
async def test_global_timeout_marks_uncompleted_nodes_skipped():
    class _SlowAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            await asyncio.sleep(0.5)
            return AdapterResult(
                output="late",
                provider="mock",
                model="mock-model",
                tier="lightweight",
                cost_usd=0.0008,
                cost_basis="estimated",
            )

    _SlowAdapter()
    n1 = Node(
        node_id="m1",
        component_type="model",
        component="mock-model",
        input={"prompt": "Hello"},
        timeout_ms=5000,
        max_retries=0,
    )
    n2 = Node(
        node_id="v1",
        component_type="verifier",
        component="verifier",
        input={"prompt": "Hello"},
        depends_on=["m1"],
        timeout_ms=5000,
        max_retries=0,
    )
    plan = Plan(
        run_id="run-p1-timeout",
        nodes=[n1, n2],
        route=["mock-model", "verifier"],
        timeout_ms=1000,
    )
    ex = BoundedExecutor(Run(run_id="run-p1-timeout", mode="fast", plan=plan), plan)
    # Start near the 1000ms deadline so the 500ms slow adapter is interrupted mid-flight
    ex._started = time.monotonic() - 0.90
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.stop_reason == "global_timeout"
    assert receipt.validation_status == "timeout"
    assert results["m1"].status == "skipped"
    assert results["v1"].status == "skipped"


def test_replay_forwards_uploaded_docs_and_avoids_fabricating_unavailable_costs():
    doc_payload = {
        "filename": "sla_spec.txt",
        "mime_type": "text/plain",
        "size": 52,
        "content": "NeuroRoute target SLA is 250ms p95 response latency.",
    }
    with TestClient(app) as tc:
        create_resp = tc.post(
            "/api/runs",
            json={
                "query": "What is the target p95 response latency in the uploaded document?",
                "mode": "balanced",
                "files": [doc_payload],
            },
        )
        assert create_resp.status_code == 200
        run_id = create_resp.json()["run_id"]

        run_data = {}
        for _ in range(40):
            time.sleep(0.05)
            run_data = tc.get(f"/api/runs/{run_id}").json()
            if run_data.get("status") in ("completed", "abstained", "failed"):
                break
        assert run_data["status"] == "completed"

        replay_resp = tc.post(f"/api/runs/{run_id}/replay")
        assert replay_resp.status_code == 200
        rdata = replay_resp.json()
        assert "250ms" in (rdata["counterfactuals"]["fixed_baseline"]["output"] or "")
        assert rdata["deltas"]["cost_saved_vs_baseline_usd"] is not None

        # Verify unavailable cost is NOT fabricated as $0.01 savings
        with patch("api.app.routers.runs.FixedBaselinePipeline.run") as mock_base:
            mock_base.return_value = {
                "output": "Baseline response",
                "elapsed_ms": 20,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "components_used": ["gemini-model"],
            }
            replay_unavail = tc.post(f"/api/runs/{run_id}/replay").json()
        assert replay_unavail["deltas"]["cost_saved_vs_baseline_usd"] is None
        assert "unavailable" in replay_unavail["proof_questions"][3]["answer"].lower()


def test_end_to_end_api_success_rejection_and_cancellation():
    with TestClient(app) as tc:
        # 1. Successful deterministic arithmetic run
        ok_resp = tc.post("/api/runs", json={"query": "What is 6 * 2 + 2?", "mode": "balanced"})
        assert ok_resp.status_code == 200
        ok_id = ok_resp.json()["run_id"]

        ok_run = {}
        for _ in range(40):
            time.sleep(0.05)
            ok_run = tc.get(f"/api/runs/{ok_id}").json()
            if ok_run.get("status") == "completed":
                break
        assert ok_run["status"] == "completed"
        assert ok_run["receipt"]["answer"] == "14"
        assert ok_run["receipt"]["model_calls"] == 0
        assert ok_run["receipt"]["executed_components"] == ["calculator"]

        # 2. Impossible budget rejected cleanly with HTTP 400
        bad_resp = tc.post(
            "/api/runs",
            json={
                "query": "Explain distributed consensus protocols",
                "mode": "high_assurance",
                "max_cost_usd": 0.0001,
            },
        )
        assert bad_resp.status_code == 400
        assert "Plan rejected" in bad_resp.json()["detail"]

        # 3. Cancel endpoint cleanly transitions terminal/in-flight runs
        cancel_resp = tc.post(f"/api/runs/{ok_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "completed"

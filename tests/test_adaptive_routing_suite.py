"""Deterministic offline tests for adaptive routing, verification, escalation, and trace fidelity."""

from __future__ import annotations

import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.executor import BoundedExecutor
from api.app.main import app
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Node, Plan, Run, RunRequest

client = TestClient(app)


@pytest.fixture(autouse=True)
def _restore_registry_and_env(monkeypatch):
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def _enable_mocked_gemini(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("USE_LIVE_HF", "false")
    monkeypatch.setenv("LIVE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-deterministic-test-key")
    monkeypatch.setenv("GEMINI_LIGHTWEIGHT_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_STRONGER_MODEL", "gemini-3.1-flash-lite")
    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    GeminiAdapter(name="gemini-model", tier="stronger")


def _fake_gemini_response(text: str, model_version: str, prompt_tokens: int = 20, completion_tokens: int = 15):
    resp = MagicMock()
    resp.status_code = 200
    resp.text = "{}"
    resp.json.return_value = {
        "modelVersion": model_version,
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": prompt_tokens + completion_tokens,
        },
    }
    return resp


@pytest.mark.asyncio
async def test_minimum_sufficient_distinct_graphs_and_execution(monkeypatch):
    _enable_mocked_gemini(monkeypatch)

    # 1. Arithmetic -> deterministic calculator only (0 LLM HTTP calls)
    arith_plan = plan_run(
        RunRequest(query="What is (144 / 12) * 7 + 25?", mode="balanced"),
        run_id="r_suite_arith",
        bypass_active_policy=True,
    )
    assert arith_plan.route == ["calculator"]

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=AssertionError("Arithmetic must not call LLM HTTP endpoint")
        )
        ex_a = BoundedExecutor(Run(run_id="r_suite_arith", mode="balanced"), arith_plan)
        await ex_a.execute()
        rec_a = ex_a.build_receipt()

    assert float(rec_a.answer) == 109.0
    assert rec_a.model_calls == 0
    assert rec_a.live_model_calls == 0
    assert rec_a.simulated_model_calls == 0
    assert rec_a.tool_executions == 1
    assert rec_a.verification_outcome == "verified"

    # 2. Simple general-knowledge -> lightweight Gemini only (no retrieval, no verifier)
    simple_plan = plan_run(
        RunRequest(query="What is the meaning of life?", mode="balanced"),
        run_id="r_suite_simple",
        bypass_active_policy=True,
    )
    assert simple_plan.route == ["gemini-model-light"]

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response(
                "A philosophical question spanning ethics and personal purpose.",
                "gemini-3.5-flash-lite",
            )
        )
        ex_s = BoundedExecutor(Run(run_id="r_suite_simple", mode="balanced"), simple_plan)
        await ex_s.execute()
        rec_s = ex_s.build_receipt()

    assert rec_s.execution_mode == "live_gemini"
    assert rec_s.live_model_calls == 1
    assert rec_s.simulated_model_calls == 0
    assert rec_s.tool_executions == 0
    assert rec_s.models_used == ["gemini-3.5-flash-lite"]
    # General question without retrieval or independent verifier stays honest as unverified
    assert rec_s.verification_outcome == "unverified"

    # 3. Document-grounded question -> retrieval + lightweight Gemini
    doc_plan = plan_run(
        RunRequest(query="What does the document say about neurons and synapses?", mode="balanced"),
        run_id="r_suite_doc",
        bypass_active_policy=True,
    )
    assert doc_plan.route == ["vector-retrieval", "gemini-model-light"]

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response(
                "Neurons communicate across synapses using action potentials and neurotransmitters.",
                "gemini-3.5-flash-lite",
            )
        )
        ex_d = BoundedExecutor(Run(run_id="r_suite_doc", mode="balanced"), doc_plan)
        await ex_d.execute()
        rec_d = ex_d.build_receipt()

    assert rec_d.execution_mode == "live_gemini"
    assert rec_d.live_model_calls == 1
    assert rec_d.tool_executions == 1
    assert rec_d.verification_outcome == "verified"
    assert len(rec_d.citations) >= 1

    # 4. Complex / high-assurance diagnostic -> parallel retrieval + stronger Gemini + verifier
    complex_plan = plan_run(
        RunRequest(
            query="Analyze this production error: ConnectionTimeoutError after 5000ms on db.pool",
            mode="high_assurance",
        ),
        run_id="r_suite_complex",
        bypass_active_policy=True,
    )
    assert complex_plan.route == [
        "vector-retrieval",
        "vector-retrieval",
        "gemini-model",
        "verifier",
    ]

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response(
                "ConnectionTimeoutError indicates PostgreSQL pool exhaustion (active=50/50); enable PgBouncer pooling.",
                "gemini-3.1-flash-lite",
            )
        )
        ex_c = BoundedExecutor(Run(run_id="r_suite_complex", mode="high_assurance"), complex_plan)
        await ex_c.execute()
        rec_c = ex_c.build_receipt()

    assert rec_c.execution_mode == "live_gemini"
    assert rec_c.live_model_calls == 1
    assert rec_c.simulated_model_calls == 0
    assert rec_c.tool_executions == 3  # 2 parallel retrievals + verifier
    assert "gemini-3.1-flash-lite" in rec_c.models_used
    assert rec_c.verification_outcome == "verified"

    # All four routes are pairwise distinct
    routes = {
        tuple(arith_plan.route),
        tuple(simple_plan.route),
        tuple(doc_plan.route),
        tuple(complex_plan.route),
    }
    assert len(routes) == 4


@pytest.mark.asyncio
async def test_failed_verification_triggers_bounded_recovery_and_strict_gate(monkeypatch):
    _enable_mocked_gemini(monkeypatch)

    # Case A: Initial lightweight answer is ungrounded -> fails document_grounding ->
    # escalates to gemini-model + verifier -> grounded recovery passes -> verified
    doc_plan = plan_run(
        RunRequest(query="What does the document say about neurons and synapses?", mode="balanced"),
        run_id="r_rec_ok",
        bypass_active_policy=True,
    )
    call_seq = iter(
        [
            _fake_gemini_response("Unrelated generic sentence.", "gemini-3.5-flash-lite"),
            _fake_gemini_response(
                "Neurons transmit action potentials across synapses via neurotransmitter release.",
                "gemini-3.1-flash-lite",
            ),
        ]
    )

    async def _post_seq(*args, **kwargs):
        return next(call_seq)

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(side_effect=_post_seq)
        ex = BoundedExecutor(Run(run_id="r_rec_ok", mode="balanced"), doc_plan)
        await ex.execute()
        rec = ex.build_receipt()

    assert len(rec.escalation_history) == 1
    assert rec.escalation_history[0]["added_components"] == ["gemini-model", "verifier"]
    assert rec.stop_reason == "completed_after_escalation"
    assert rec.verification_outcome == "verified"
    assert rec.live_model_calls == 2

    # Case B: Escalated model ALSO fails document grounding -> MUST stay failed, NEVER verified
    doc_plan_fail = plan_run(
        RunRequest(query="What does the document say about neurons and synapses?", mode="balanced"),
        run_id="r_rec_still_bad",
        bypass_active_policy=True,
    )
    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response("Still totally ungrounded text.", "gemini-3.5-flash-lite")
        )
        ex_bad = BoundedExecutor(Run(run_id="r_rec_still_bad", mode="balanced"), doc_plan_fail)
        await ex_bad.execute()
        rec_bad = ex_bad.build_receipt()

    assert rec_bad.verification_outcome == "failed"

    # Case C: Failed verification with max_model_calls=1 cannot escalate -> abstains
    tight_plan = plan_run(
        RunRequest(
            query="What does the document say about neurons and synapses?",
            mode="balanced",
            max_model_calls=1,
        ),
        run_id="r_rec_budget_block",
        bypass_active_policy=True,
    )
    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response("Unrelated generic sentence.", "gemini-3.5-flash-lite")
        )
        ex_tight = BoundedExecutor(Run(run_id="r_rec_budget_block", mode="balanced"), tight_plan)
        await ex_tight.execute()
        rec_tight = ex_tight.build_receipt()

    assert rec_tight.stop_reason == "budget_exhausted"
    assert rec_tight.validation_status == "abstained"
    assert rec_tight.verification_outcome == "abstained"


@pytest.mark.asyncio
async def test_provider_failure_never_produces_fake_answer_and_records_retries(monkeypatch):
    _enable_mocked_gemini(monkeypatch)

    plan = plan_run(
        RunRequest(query="What is the meaning of life?", mode="balanced"),
        run_id="r_prov_fail_suite",
        bypass_active_policy=True,
    )
    transient_429 = MagicMock(status_code=429, text='{"error":{"message":"rate limit"}}')
    auth_403 = MagicMock(status_code=403, text="API key unauthorized")
    seq = iter([transient_429, transient_429, auth_403])

    async def _post_fail(*args, **kwargs):
        return next(seq)

    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(side_effect=_post_fail)
        ex = BoundedExecutor(Run(run_id="r_prov_fail_suite", mode="balanced"), plan)
        await ex.execute()
        rec = ex.build_receipt()

    assert rec.retry_count == 2
    assert rec.live_model_calls == 0
    assert rec.simulated_model_calls == 0
    assert rec.validation_status == "failed"
    assert rec.verification_outcome == "failed"
    assert rec.execution_mode == "live_gemini_error"
    assert "Provider Error" in (rec.answer or "")


def test_api_execution_trace_records_models_dependencies_retries_and_stop_reason(monkeypatch):
    _enable_mocked_gemini(monkeypatch)

    with TestClient(app) as tc, patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=_fake_gemini_response(
                "Neurons signal through synapses via action potentials.",
                "gemini-3.5-flash-lite",
                prompt_tokens=30,
                completion_tokens=10,
            )
        )
        create_resp = tc.post(
            "/api/runs",
            json={"query": "What does the document say about neurons and synapses?", "mode": "balanced"},
        )
        assert create_resp.status_code == 200
        run_id = create_resp.json()["run_id"]

        # Wait briefly for background task completion
        trace_data = {}
        for _ in range(40):
            tr = tc.get(f"/api/runs/{run_id}/trace")
            assert tr.status_code == 200
            trace_data = tr.json()
            if trace_data.get("status") in ("completed", "abstained", "failed"):
                break
            time.sleep(0.05)

    assert trace_data["status"] == "completed"
    events = trace_data["events"]
    plan_ev = next(e for e in events if e["event_type"] == "plan.created")
    assert plan_ev["payload"]["model_ids"] == ["gemini-model-light"]
    assert len(plan_ev["payload"]["dependencies"]) == 2

    node_completed_evs = [e for e in events if e["event_type"] == "node.completed"]
    model_ev = next(e for e in node_completed_evs if e["payload"]["component"] == "gemini-model-light")
    assert model_ev["payload"]["model"] == "gemini-3.5-flash-lite"
    assert model_ev["payload"]["retries"] == 0
    assert len(model_ev["payload"]["depends_on"]) == 1

    done_ev = next(e for e in events if e["event_type"] == "run.completed")
    assert done_ev["payload"]["verification_outcome"] == "verified"
    assert done_ev["payload"]["stop_reason"] == "completed"
    assert done_ev["payload"]["live_model_calls"] == 1
    assert done_ev["payload"]["simulated_model_calls"] == 0
    assert done_ev["payload"]["tool_executions"] == 1
    assert done_ev["payload"]["models_used"] == ["gemini-3.5-flash-lite"]

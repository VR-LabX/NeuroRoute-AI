"""Phase 4 tests: structured cost, latency, token usage, retrieval, budget, and trace observability."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.budget import BudgetController
from api.app.config import redact_secrets, sanitize_trace_data
from api.app.executor import BoundedExecutor
from api.app.main import app
from api.app.routers.runs import get_store
from packages.shared_schemas.schemas import AgentRole, Node, NodeResult, Plan, Run

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_global_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


@pytest.mark.asyncio
async def test_mock_vs_live_provider_telemetry_separation():
    """Simulated mock steps and live provider steps clearly report distinct usage/latency bases."""
    mock_run = Run(run_id="p4_mock_sep", query="What are action potentials?", mode="balanced")
    mock_plan = Plan(
        run_id="p4_mock_sep",
        nodes=[
            Node(
                node_id="mock_gen",
                component_type="model",
                component="mock-model",
                agent_role=AgentRole.SOLVER,
            )
        ],
    )
    mock_exec = BoundedExecutor(mock_run, mock_plan)
    await mock_exec.execute()
    mock_receipt = mock_exec.build_receipt()
    assert mock_receipt.execution_mode == "demo_mock"
    assert mock_receipt.usage_summary["token_usage_basis"] == "simulated"
    assert mock_receipt.usage_summary["latency_basis"] == "simulated_mock"
    assert mock_receipt.usage_summary["provider_reported_tokens"] == 0

    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "modelVersion": "gemini-2.5-flash-lite",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "42 is the exact sum of 20 and 22."}
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 18,
                    "candidatesTokenCount": 12,
                    "totalTokenCount": 30,
                },
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeResp()

    with patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "AIza-phase4-live-test-key-001",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-2.5-flash-lite",
        },
        clear=True,
    ):
        live_adapter = GeminiAdapter(name="gemini-model-light", tier="lightweight")
        adapter_registry.register("gemini-model-light", live_adapter)

        with patch("api.app.adapters.gemini.httpx.AsyncClient", _FakeClient):
            live_run = Run(run_id="p4_live_sep", query="Summarize 20 + 22", mode="balanced")
            live_plan = Plan(
                run_id="p4_live_sep",
                dependencies={"query": "Summarize 20 + 22", "task_type": "deterministic"},
                nodes=[
                    Node(
                        node_id="calc_1",
                        component_type="calculator",
                        component="calculator",
                        input={"expression": "20 + 22"},
                    ),
                    Node(
                        node_id="live_gen",
                        component_type="model",
                        component="gemini-model-light",
                        agent_role=AgentRole.SOLVER,
                        input={"prompt": "Summarize 20 + 22"},
                        depends_on=["calc_1"],
                    ),
                ],
            )
            live_exec = BoundedExecutor(live_run, live_plan)
            await live_exec.execute()
            live_receipt = live_exec.build_receipt()

    assert live_receipt.execution_mode == "live_gemini"
    assert live_receipt.usage_summary["token_usage_basis"] == "provider_reported"
    assert live_receipt.usage_summary["latency_basis"] == "measured_live_provider"
    assert live_receipt.usage_summary["provider_reported_tokens"] == 30
    assert live_receipt.usage_summary["prompt_tokens"] == 18
    assert live_receipt.usage_summary["completion_tokens"] == 12


@pytest.mark.asyncio
async def test_budget_remaining_values_and_mixed_basis_tracking():
    """BudgetController exposes exact remaining budget ceilings and token usage basis."""
    bc = BudgetController(max_cost_usd=0.50, max_model_calls=4, max_tokens=1000, timeout_ms=5000)
    bc.record(
        "model",
        NodeResult(
            node_id="n1",
            status="completed",
            cost_usd=0.01,
            provider="gemini",
            usage={"prompt_tokens": 120, "completion_tokens": 80, "usage_basis": "provider_reported"},
        ),
    )
    assert bc.token_usage_basis == "provider_reported"

    bc.record(
        "model",
        NodeResult(
            node_id="n2",
            status="completed",
            cost_usd=0.0,
            provider="mock",
            usage={"prompt_tokens": 30, "completion_tokens": 20, "usage_basis": "simulated"},
        ),
    )
    assert bc.token_usage_basis == "estimated"

    summary = bc.summary(elapsed_ms=1200)
    assert summary["remaining_cost_usd"] == pytest.approx(0.49)
    assert summary["remaining_model_calls"] == 2
    assert summary["remaining_tokens"] == 750
    assert summary["remaining_ms"] == 3800
    assert summary["token_usage_basis"] == "estimated"


@pytest.mark.asyncio
async def test_telemetry_failure_does_not_break_execution(monkeypatch, tmp_path):
    """If optional telemetry store writes throw errors, execution still succeeds cleanly."""
    from uuid import uuid4
    from api.app.db import RunStore

    store = RunStore(db_path=str(tmp_path / "telemetry_fault.db"))
    rid = f"p4_telemetry_fault_{uuid4().hex[:8]}"
    run = Run(run_id=rid, status="running", mode="balanced")
    store.create_run(run)

    plan = Plan(
        run_id=rid,
        dependencies={"query": "Calculate 15 * 4", "task_type": "deterministic"},
        nodes=[
            Node(
                node_id="calc_fault",
                component_type="calculator",
                component="calculator",
                input={"expression": "15 * 4"},
            )
        ],
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("disk telemetry offline")

    monkeypatch.setattr(store, "save_event", _boom)
    monkeypatch.setattr(store, "save_node_result", _boom)
    monkeypatch.setattr(store, "save_plan", _boom)

    executor = BoundedExecutor(run, plan, store=store)
    results = await executor.execute()
    receipt = executor.build_receipt()
    assert receipt.stop_reason == "completed"
    assert results["calc_fault"].status == "completed"
    assert "60" in str(receipt.answer)
    assert receipt.usage_summary["latency_basis"] == "measured_local_deterministic"


def test_trace_endpoint_returns_sanitized_telemetry_summary_and_retrieval_ids(monkeypatch):
    """GET /api/runs/{run_id}/trace exposes retrieval queries, source IDs, remaining budgets, and node traces."""
    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "modelVersion": "gemini-2.5-flash-lite",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "AWS Lambda bills per millisecond and scales automatically to zero, "
                                        "whereas Amazon EC2 charges for provisioned instances and suits steady workloads."
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 42,
                    "candidatesTokenCount": 24,
                    "totalTokenCount": 66,
                },
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeResp()

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-phase4-trace-test-002")
    monkeypatch.setenv("GEMINI_LIGHTWEIGHT_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("GEMINI_STRONGER_MODEL", "gemini-2.5-flash")
    adapter_registry.register("gemini-model-light", GeminiAdapter(name="gemini-model-light", tier="lightweight"))
    adapter_registry.register("gemini-model", GeminiAdapter(name="gemini-model", tier="stronger"))

    with TestClient(app) as tc, patch("api.app.adapters.gemini.httpx.AsyncClient", _FakeClient):
        resp = tc.post(
            "/api/runs",
            json={
                "query": "What does the uploaded document say about AWS Lambda and EC2 billing?",
                "mode": "balanced",
                "files": [
                    {
                        "filename": "aws_compute.md",
                        "mime_type": "text/markdown",
                        "size": 140,
                        "content": (
                            "AWS Lambda bills per millisecond and scales automatically to zero, "
                            "whereas Amazon EC2 charges for provisioned instances and suits steady workloads."
                        ),
                    }
                ],
            },
        )
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]

        trace_data = {}
        for _ in range(50):
            time.sleep(0.1)
            r = tc.get(f"/api/runs/{run_id}/trace")
            if r.status_code == 200 and r.json().get("receipt") is not None:
                trace_data = r.json()
                break

    assert trace_data.get("receipt") is not None
    ts = trace_data.get("telemetry_summary")
    assert isinstance(ts, dict)
    assert ts["run_id"] == run_id
    assert ts["retrieval_queries"] >= 1
    assert isinstance(ts["retrieved_source_ids"], list)
    assert len(ts["retrieved_source_ids"]) >= 1
    assert "remaining_ms" in ts["budget_consumption"]
    assert "remaining_model_calls" in ts["budget_consumption"]
    assert isinstance(ts["node_trace"], list)
    assert any(n["status"] == "completed" for n in ts["node_trace"])


def test_secret_and_pem_redaction():
    """redact_secrets and sanitize_trace_data strip API keys, bearer tokens, and PEM blocks."""
    raw = (
        "Failed with key AIzaSySecretExample123456 and Bearer tok_abc_123 and "
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg\n-----END PRIVATE KEY-----"
    )
    cleaned = redact_secrets(raw)
    assert "AIzaSySecretExample123456" not in cleaned
    assert "tok_abc_123" not in cleaned
    assert "MIIEvQIBADANBg" not in cleaned
    assert "PRIVATE KEY" not in cleaned
    assert "[REDACTED]" in cleaned

    sanitized = sanitize_trace_data({"nested": {"err": raw}})
    assert "MIIEvQIBADANBg" not in sanitized["nested"]["err"]
    assert "AIzaSySecretExample123456" not in sanitized["nested"]["err"]

"""Tests for the alternative live LLM provider adapter (Google Gemini API)."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.escalation import EscalationController
from api.app.executor import BoundedExecutor
from api.app.main import app
from api.app.router_enhanced import EnhancedAnalyzer
from api.app.validator import GraphValidator, ValidationError
from packages.shared_schemas.schemas import Node, Plan, Run

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_global_registry():
    """Restore global adapter_registry entries after each test."""
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


@pytest.mark.asyncio
async def test_gemini_unconfigured_reports_unavailable_without_fake_answer(monkeypatch):
    with patch.dict(os.environ, {}, clear=True):
        adapter = GeminiAdapter(name="gemini-unconf-test", tier="lightweight")
        assert adapter.health_check() is False
        spec = adapter.describe()
        assert spec.available is False
        assert spec.is_mock is False
        assert spec.provider == "gemini"

        res = await adapter.generate({"prompt": "Explain qubits"}, {})
        assert res.metadata["configured"] is False
        assert res.metadata["provider_error"] is True
        assert res.cost_basis == "unavailable"
        assert res.cost_usd is None
        nr = res.to_node_result("n1")
        assert nr.status == "failed"


@pytest.mark.asyncio
async def test_gemini_mocked_success_and_executor_live_receipt():
    captured: dict = {}

    class FakeResp:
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
                                    "text": "Neurons communicate via action potentials and neurotransmitters at synapses."
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 14,
                    "candidatesTokenCount": 11,
                    "totalTokenCount": 25,
                },
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            captured["json"] = json
            return FakeResp()

    with patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "AIza-secret-test-key-999",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-2.5-flash-lite",
            "GEMINI_TIMEOUT_S": "12",
        },
        clear=True,
    ):
        adapter = GeminiAdapter(name="gemini-model-light", tier="lightweight")
        assert adapter.health_check() is True

        with patch("api.app.adapters.gemini.httpx.AsyncClient", FakeClient):
            plan = Plan(
                run_id="r_gemini_ok",
                nodes=[
                    Node(
                        node_id="ret_1",
                        component_type="retrieval",
                        component="vector-retrieval",
                        input={"query": "neurons synapses"},
                        depends_on=[],
                    ),
                    Node(
                        node_id="gem_1",
                        component_type="model",
                        component="gemini-model-light",
                        input={"prompt": "How do neurons communicate?"},
                        depends_on=["ret_1"],
                    ),
                ],
                route=["vector-retrieval", "gemini-model-light"],
                dependencies={"task_type": "document_qa", "mode": "balanced"},
            )
            run = Run(run_id="r_gemini_ok", mode="balanced")
            ex = BoundedExecutor(run, plan)
            await ex.execute()
            receipt = ex.build_receipt()

    # Credential sent only in header, never URL or receipt output
    assert "AIza-secret-test-key-999" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "AIza-secret-test-key-999"
    assert captured["timeout"] == 12.0
    assert "AIza-secret-test-key-999" not in receipt.model_dump_json()

    assert receipt.execution_mode == "live_gemini"
    assert receipt.verification_outcome == "verified"
    assert receipt.live_model_calls == 1
    assert receipt.simulated_model_calls == 0
    assert receipt.usage_summary["prompt_tokens"] == 14
    assert receipt.usage_summary["completion_tokens"] == 11
    assert receipt.usage_summary["total_tokens"] == 25
    assert receipt.usage_summary["actual_billing_verified"] is False
    # Exact documented catalog rate for gemini-2.5-flash-lite ($0.10/1M in, $0.40/1M out) computes estimated USD
    assert receipt.node_results["gem_1"].cost_basis == "estimated"
    expected_gem_cost = round((14 * 0.10 + 11 * 0.40) / 1_000_000.0, 8)
    assert receipt.node_results["gem_1"].cost_usd == pytest.approx(expected_gem_cost)


@pytest.mark.asyncio
async def test_gemini_configured_token_rate_computes_estimated_cost():
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "modelVersion": "gemini-2.5-pro",
        "candidates": [{"content": {"parts": [{"text": "Verified output"}]}}],
        "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 500, "totalTokenCount": 1000},
    }

    with patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "AIza-rate-key",
            "GEMINI_STRONGER_MODEL": "gemini-2.5-pro",
            "GEMINI_STRONGER_COST_PER_1M_TOKENS": "2.5",
        },
        clear=True,
    ):
        adapter = GeminiAdapter(name="gemini-rate-test", tier="stronger")
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=ok_resp)
            res = await adapter.generate({"prompt": "Explain consensus"}, {})

    assert res.cost_usd == 0.0025
    assert res.cost_basis == "estimated"
    assert res.metadata["pricing_source"] == "configured_env_rate"


@pytest.mark.asyncio
async def test_gemini_http_errors_auth_quota_timeout_and_malformed():
    with patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "secret-gemini-key-abc",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-2.5-flash-lite",
        },
        clear=True,
    ):
        adapter = GeminiAdapter(name="gemini-model-light", tier="lightweight")

        # 1. Auth error (401/403) + secret redaction + executor non-retryable stop
        auth_resp = MagicMock(status_code=403, text="API key invalid: secret-gemini-key-abc")
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=auth_resp)
            res_auth = await adapter.generate({"prompt": "test"}, {})
        assert res_auth.metadata["provider_error"] is True
        assert res_auth.metadata["retryable"] is False
        assert res_auth.cost_basis == "unavailable"
        assert "secret-gemini-key-abc" not in res_auth.output

        # 2. Quota exhausted (429 with quota message) surfaces error without placeholder inside executor
        quota_resp = MagicMock(
            status_code=429,
            text='{"error":{"message":"You exceeded your current quota, please check billing."}}',
        )
        plan = Plan(
            run_id="r_gem_quota",
            nodes=[
                Node(
                    node_id="gem_q",
                    component_type="model",
                    component="gemini-model-light",
                    input={"prompt": "test quota"},
                )
            ],
            route=["gemini-model-light"],
            dependencies={"task_type": "general", "mode": "balanced"},
        )
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=quota_resp)
            ex = BoundedExecutor(Run(run_id="r_gem_quota", mode="balanced"), plan)
            await ex.execute()
            receipt = ex.build_receipt()

        assert receipt.execution_mode == "live_gemini_error"
        assert receipt.validation_status == "failed"
        assert receipt.verification_outcome == "failed"
        assert receipt.stop_reason == "provider_rate_limited"
        assert "Provider Error" in (receipt.answer or "")
        assert "secret-gemini-key-abc" not in (receipt.answer or "")

        # 3. Timeout triggers bounded retry then fails cleanly
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(
                side_effect=httpx.TimeoutException("read timeout")
            )
            res_to = await adapter.generate({"prompt": "test"}, {})
        assert res_to.metadata["error_type"] == "TimeoutException"
        assert res_to.metadata["retryable"] is True
        assert res_to.cost_basis == "unavailable"

        # 4. Malformed JSON & empty candidates fail explicitly
        bad_json = MagicMock(status_code=200, text="<html>not json</html>")
        bad_json.json.side_effect = ValueError("bad json")
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=bad_json)
            res_bad = await adapter.generate({"prompt": "test"}, {})
        assert res_bad.metadata["provider_error"] is True
        assert "Invalid JSON" in res_bad.output

        empty_cand = MagicMock(status_code=200, text="{}")
        empty_cand.json.return_value = {"candidates": []}
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=empty_cand)
            res_empty = await adapter.generate({"prompt": "test"}, {})
        assert res_empty.metadata["provider_error"] is True
        assert "no candidates" in res_empty.output


def test_gemini_components_routing_escalation_and_hf_402_preserved(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-routing-key")
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    monkeypatch.setenv("HF_STRONGER_MODEL", "Qwen/Qwen3.8-27B")

    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    GeminiAdapter(name="gemini-model", tier="stronger")
    HuggingFaceAdapter(name="hf-model", tier="stronger")

    comp_resp = client.get("/api/components")
    assert comp_resp.status_code == 200
    by_id = {c["component_id"]: c for c in comp_resp.json()["components"]}
    assert by_id["gemini-model-light"]["provider"] == "gemini"
    assert by_id["gemini-model-light"]["available"] is True
    assert by_id["gemini-model"]["provider"] == "gemini"
    assert by_id["gemini-model"]["available"] is True

    # EnhancedAnalyzer selects gemini tiers and downgrades under cost constraint
    analyzer = EnhancedAnalyzer()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    high_decision = analyzer.analyze("What is the dosage of this medication?", mode="high_assurance")
    assert "gemini-model" in high_decision.components

    cost_decision = analyzer.analyze(
        "What is the dosage of this medication?",
        mode="high_assurance",
        max_cost_usd=0.004,
    )
    assert cost_decision.feasible is True
    assert "gemini-model-light" in cost_decision.components
    assert "gemini-model" not in cost_decision.components

    # Escalation routes gemini-model-light -> gemini-model
    controller = EscalationController(max_retries=2, max_cost_usd=1.0, current_cost_usd=0.001)
    plan = Plan(
        run_id="r_esc_gem",
        nodes=[
            Node(
                node_id="g_light",
                component_type="model",
                component="gemini-model-light",
                input={"prompt": "Analyze"},
            )
        ],
        route=["gemini-model-light"],
        dependencies={"query": "Analyze"},
    )
    esc = controller.decide(
        confidence={"passes_threshold": False, "level": "low"},
        results={"g_light": {"status": "completed", "provider": "gemini", "output": {"text": "draft"}}},
        plan=plan,
        task_type="general",
    )
    assert esc["action"] == "escalate"
    assert any(n.component == "gemini-model" for n in esc["additional_nodes"])

    # Validator still passes valid gemini plan and blocks unavailable gemini node
    GraphValidator().validate(plan)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    with pytest.raises(ValidationError, match="unavailable"):
        GraphValidator().validate(plan)


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_PROVIDER_TESTS") != "1" or not os.environ.get("GEMINI_API_KEY"),
    reason="Opt-in live test skipped unless RUN_LIVE_PROVIDER_TESTS=1 and GEMINI_API_KEY are set",
)
async def test_gemini_opt_in_live_inference():
    """Runs real adaptive routing + live Gemini requests only when opted in with GEMINI_API_KEY."""
    from api.app.planner import plan_run
    from packages.shared_schemas.schemas import RunRequest

    # 1. Direct lightweight + stronger adapter calls
    light_ad = GeminiAdapter(name="gemini-live-optin-light", tier="lightweight")
    r_light = await light_ad.generate(
        {"prompt": "Reply with the exact word PONG and nothing else."},
        {"max_tokens": 32},
    )
    assert r_light.metadata.get("provider_error") is not True
    assert r_light.provider == "gemini"
    assert len(r_light.output.strip()) > 0
    assert r_light.usage["total_tokens"] > 0

    strong_ad = GeminiAdapter(name="gemini-live-optin-strong", tier="stronger")
    r_strong = await strong_ad.generate(
        {"prompt": "Reply with the exact word OK and nothing else."},
        {"max_tokens": 32},
    )
    assert r_strong.metadata.get("provider_error") is not True
    assert r_strong.provider == "gemini"
    assert r_strong.usage["total_tokens"] > 0

    # 2. Adaptive graph distinction with live Gemini active:
    #    arithmetic -> calculator (0 live calls) vs doc QA -> retrieval + gemini-model-light
    old_pytest_env = os.environ.pop("PYTEST_CURRENT_TEST", None)
    old_live = os.environ.get("USE_LIVE_GEMINI")
    old_prov = os.environ.get("LIVE_PROVIDER")
    try:
        os.environ["USE_LIVE_GEMINI"] = "true"
        os.environ["LIVE_PROVIDER"] = "gemini"
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")

        arith_plan = plan_run(
            RunRequest(query="What is (144 / 12) * 7 + 25?", mode="balanced"),
            run_id="r_live_optin_arith",
            bypass_active_policy=True,
        )
        assert arith_plan.route == ["calculator"]

        doc_plan = plan_run(
            RunRequest(query="What does the document say about neurons and synapses?", mode="balanced"),
            run_id="r_live_optin_doc",
            bypass_active_policy=True,
        )
        assert doc_plan.route == ["vector-retrieval", "gemini-model-light"]

        ex = BoundedExecutor(Run(run_id="r_live_optin_doc", mode="balanced"), doc_plan)
        await ex.execute()
        receipt = ex.build_receipt()
        assert receipt.execution_mode == "live_gemini"
        assert receipt.live_model_calls == 1
        assert receipt.simulated_model_calls == 0
        assert receipt.tool_executions == 1
        assert receipt.verification_outcome == "verified"
    finally:
        if old_pytest_env is not None:
            os.environ["PYTEST_CURRENT_TEST"] = old_pytest_env
        if old_live is None:
            os.environ.pop("USE_LIVE_GEMINI", None)
        else:
            os.environ["USE_LIVE_GEMINI"] = old_live
        if old_prov is None:
            os.environ.pop("LIVE_PROVIDER", None)
        else:
            os.environ["LIVE_PROVIDER"] = old_prov

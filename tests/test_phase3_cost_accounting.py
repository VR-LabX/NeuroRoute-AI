"""Phase 3 regression tests: provider usage fields, catalog pricing, retries, and aggregation."""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.app.adapters.gemini import GeminiAdapter
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.adapters.verifier import VerifierAdapter
from api.app.evals.baseline import FixedBaselinePipeline
from api.app.evals.metrics import aggregate, compute_case_result
from api.app.executor import BoundedExecutor
from packages.shared_schemas.schemas import AgentRole, Node, Plan, Run


@pytest.mark.asyncio
async def test_gemini_captures_cached_and_reasoning_tokens_with_documented_pricing():
    """Exact catalog pricing splits uncached input, cached input, audio input, and output+reasoning tokens."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "modelVersion": "gemini-3.1-flash-lite",
        "candidates": [{"content": {"parts": [{"text": "Cached grounded answer"}]}}],
        "usageMetadata": {
            "promptTokenCount": 1_000_000,
            "cachedContentTokenCount": 400_000,
            "candidatesTokenCount": 100_000,
            "thoughtsTokenCount": 50_000,
            "totalTokenCount": 1_150_000,
        },
    }
    with patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "AIza-phase3-key-1", "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite"},
        clear=True,
    ):
        adapter = GeminiAdapter(name="gem-p3-strong", tier="stronger")
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
            mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=resp)
            res = await adapter.generate({"prompt": "Summarize architecture"}, {})

    assert res.usage["usage_basis"] == "provider_reported"
    assert res.usage["prompt_tokens"] == 1_000_000
    assert res.usage["cached_tokens"] == 400_000
    assert res.usage["completion_tokens"] == 100_000
    assert res.usage["reasoning_tokens"] == 50_000
    assert res.usage["total_tokens"] == 1_150_000

    # 600k uncached * $0.25/1M ($0.15) + 400k cached * $0.025/1M ($0.01) + 150k output/thoughts * $1.50/1M ($0.225) = $0.385
    assert res.cost_usd == pytest.approx(0.385)
    assert res.cost_basis == "estimated"
    assert res.metadata["pricing_source"] == "documented_catalog_rate"
    assert res.metadata["actual_billed_cost_usd"] is None
    assert res.metadata["actual_billing_verified"] is False


@pytest.mark.asyncio
async def test_missing_usage_and_uncataloged_models_retain_unavailable_null():
    """Never invent USD costs when usageMetadata is missing or model pricing is unknown."""
    no_usage_resp = MagicMock()
    no_usage_resp.status_code = 200
    no_usage_resp.json.return_value = {
        "modelVersion": "gemini-3.1-flash-lite",
        "candidates": [{"content": {"parts": [{"text": "Answer without usage block"}]}}],
    }
    unknown_model_resp = MagicMock()
    unknown_model_resp.status_code = 200
    unknown_model_resp.json.return_value = {
        "modelVersion": "gemini-experimental-unknown-99",
        "candidates": [{"content": {"parts": [{"text": "Experimental output"}]}}],
        "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 200, "totalTokenCount": 700},
    }

    with patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "AIza-phase3-key-2", "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite"},
        clear=True,
    ):
        adapter = GeminiAdapter(name="gem-p3-unknown", tier="stronger")
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
            mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=no_usage_resp)
            r_no_usage = await adapter.generate({"prompt": "Hello world"}, {})

        assert r_no_usage.usage["usage_basis"] == "estimated"
        assert r_no_usage.cost_usd is None
        assert r_no_usage.cost_basis == "unavailable"
        assert r_no_usage.metadata["cost_calculation_method"] == "unavailable_missing_provider_usage"

        adapter_unknown = GeminiAdapter(
            name="gem-p3-unmapped", tier="stronger", model="gemini-experimental-unknown-99"
        )
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
            mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=unknown_model_resp)
            r_unknown = await adapter_unknown.generate({"prompt": "Hello world"}, {})

        assert r_unknown.usage["usage_basis"] == "provider_reported"
        assert r_unknown.cost_usd is None
        assert r_unknown.cost_basis == "unavailable"
        assert r_unknown.metadata["pricing_source"] == "unavailable"


@pytest.mark.asyncio
async def test_pre_http_media_error_does_not_fabricate_provider_tokens():
    """Pre-HTTP validation failures report usage_basis='unavailable' and 0 provider_reported_tokens."""
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-phase3-key-3",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model", tier="stronger")
        baseline = FixedBaselinePipeline(prefer_live=True, strict_live=True)
        out = await baseline.run(
            "Inspect chart",
            mode="balanced",
            files=[{"filename": "chart.png", "mime_type": "image/png"}],
        )

    assert out["status"] == "failed"
    assert out["model_calls"] == 0
    assert out["model_attempts"] == 0
    assert out["total_tokens"] == 0
    assert out["provider_reported_tokens"] == 0
    assert out["token_usage_basis"] == "unavailable"
    assert out["cost_usd"] is None
    assert out["cost_basis"] == "unavailable"


@pytest.mark.asyncio
async def test_baseline_and_executor_include_retry_and_multinode_costs_and_tokens():
    """Retries and multiple model/verifier calls sum every attempt's tokens and costs cleanly."""
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-phase3-key-4",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
            "HF_TOKEN": "hf_test_token_1234",
            "HF_STRONGER_MODEL": "Qwen/TestModel",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")
        VerifierAdapter()

        # 1) Baseline: attempt 1 returns 200 but retryable empty-like malformed or transient error with metered usage,
        #    or retryable 500 with metered usage followed by 200 -> accumulate BOTH!
        # Let's simulate attempt 1 returning empty_response (provider returned usageMetadata + cost? Or simulate via HF retry / Gemini retry with mocked generate)
        hf_retry = MagicMock()
        hf_retry.status_code = 500
        hf_retry.text = "Transient error"
        hf_ok = MagicMock()
        hf_ok.status_code = 200
        hf_ok.json.return_value = {
            "model": "Qwen/TestModel",
            "choices": [{"message": {"content": "Final answer"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        }
        with patch.dict(os.environ, {"HF_STRONGER_COST_PER_1M_TOKENS": "10.0"}, clear=False):
            hf_adp = HuggingFaceAdapter(name="hf-test-p3", tier="stronger")
            baseline = FixedBaselinePipeline(prefer_live=True, max_retries=1)
            baseline.adapter = hf_adp
            with patch("api.app.adapters.hf.httpx.AsyncClient") as mc_hf:
                mc_hf.return_value.__aenter__.return_value.post = AsyncMock(
                    side_effect=[hf_retry, hf_ok]
                )
                b_out = await baseline.run("Summarize test", mode="balanced")
            assert b_out["status"] == "completed"
            assert b_out["retries"] == 1
            assert b_out["model_attempts"] == 2
            assert b_out["model_calls"] == 1
            assert b_out["cached_tokens"] == 20
            assert b_out["prompt_tokens"] == 100
            assert b_out["completion_tokens"] == 50
            assert b_out["total_tokens"] == 150
            assert b_out["cost_usd"] == pytest.approx(0.0015)
            assert b_out["actual_billing_verified"] is False

            # Test multiple model calls + verifier inside BoundedExecutor
            g_resp_1 = MagicMock()
            g_resp_1.status_code = 200
            g_resp_1.json.return_value = {
                "modelVersion": "gemini-3.5-flash-lite",
                "candidates": [{"content": {"parts": [{"text": "Attempt 1"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "cachedContentTokenCount": 200,
                    "candidatesTokenCount": 100,
                    "thoughtsTokenCount": 50,
                    "totalTokenCount": 1150,
                },
            }
            g_resp_2 = MagicMock()
            g_resp_2.status_code = 200
            g_resp_2.json.return_value = {
                "modelVersion": "gemini-3.1-flash-lite",
                "candidates": [{"content": {"parts": [{"text": "Stronger answer"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 2000,
                    "candidatesTokenCount": 200,
                    "totalTokenCount": 2200,
                },
            }

            plan = Plan(
                run_id="r_multi_calls",
                nodes=[
                    Node(
                        node_id="m_light",
                        component_type="model",
                        component="gemini-model-light",
                        agent_role=AgentRole.SOLVER,
                        input={"prompt": "Analyze"},
                        depends_on=[],
                    ),
                    Node(
                        node_id="m_strong",
                        component_type="model",
                        component="gemini-model",
                        agent_role=AgentRole.SOLVER,
                        input={"prompt": "Verify synthesis"},
                        depends_on=["m_light"],
                    ),
                    Node(
                        node_id="ver_1",
                        component_type="verifier",
                        component="verifier",
                        agent_role=AgentRole.VERIFIER,
                        input={"prompt": "Analyze"},
                        depends_on=["m_strong"],
                    ),
                ],
                route=["gemini-model-light", "gemini-model", "verifier"],
                dependencies={"task_type": "general", "mode": "balanced"},
            )
            run = Run(run_id="r_multi_calls", mode="balanced")
            with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
                mc.return_value.__aenter__.return_value.post = AsyncMock(
                    side_effect=[g_resp_1, g_resp_2]
                )
                ex = BoundedExecutor(run, plan)
                await ex.execute()
                receipt = ex.build_receipt()

        assert receipt.model_calls == 2
        assert receipt.usage_summary["model_attempts"] == 2
        assert receipt.usage_summary["prompt_tokens"] == 3000
        assert receipt.usage_summary["cached_tokens"] == 200
        assert receipt.usage_summary["completion_tokens"] == 300
        assert receipt.usage_summary["reasoning_tokens"] == 50
        assert receipt.usage_summary["total_tokens"] == 3350
        # 800*0.30 + 200*0.03 + 150*2.50 = 621 / 1e6 = 0.000621
        # + 2000*0.25 + 200*1.50 = 800 / 1e6 = 0.000800
        # + verifier 0.002 = 0.003421
        assert receipt.cost_usd == pytest.approx(0.003421)
        assert receipt.cost_basis == "estimated"
        assert receipt.usage_summary["actual_billing_verified"] is False


def test_metrics_aggregation_keeps_null_when_partial_and_exposes_known_subset():
    """When any case lacks pricing, total_cost_usd remains None while known subset & tokens aggregate accurately."""
    r1 = compute_case_result(
        "general",
        "alpha",
        {
            "output": "alpha",
            "elapsed_ms": 100,
            "cost_usd": 0.002,
            "cost_basis": "estimated",
            "cost_calculation_method": "provider_reported_tokens_x_documented_rate",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cached_tokens": 25,
            "reasoning_tokens": 10,
            "total_tokens": 160,
            "provider_reported_tokens": 160,
            "token_usage_basis": "provider_reported",
            "model_calls": 1,
            "model_attempts": 2,
            "provider": "gemini",
            "execution_mode": "live",
            "status": "completed",
        },
    )
    r2 = compute_case_result(
        "general",
        "beta",
        {
            "output": None,
            "elapsed_ms": 0,
            "cost_usd": None,
            "cost_basis": "unavailable",
            "cost_calculation_method": "unavailable_missing_provider_rate",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "provider_reported_tokens": 0,
            "token_usage_basis": "unavailable",
            "model_calls": 0,
            "model_attempts": 0,
            "provider": "gemini",
            "execution_mode": "failed",
            "status": "failed",
        },
    )
    agg = aggregate([r1, r2])
    assert agg["total_cost_usd"] is None
    assert agg["mean_cost_usd"] is None
    assert agg["known_cost_case_count"] == 1
    assert agg["missing_cost_case_count"] == 1
    assert agg["known_cost_total_usd"] == pytest.approx(0.002)
    assert agg["known_cost_mean_usd"] == pytest.approx(0.002)
    assert agg["total_cached_tokens"] == 25
    assert agg["total_reasoning_tokens"] == 10
    assert agg["total_model_attempts"] == 2
    assert agg["actual_billing_verified"] is False

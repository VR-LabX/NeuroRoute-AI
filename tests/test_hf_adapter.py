"""Tests for the optional Hugging Face adapter."""

import os
from unittest.mock import patch

import pytest

from api.app.adapters.hf import HuggingFaceAdapter


@pytest.mark.asyncio
async def test_hf_adapter_unconfigured_degrades_gracefully():
    """HF adapter without config should not crash — returns unavailable result."""
    with patch.dict(os.environ, {}, clear=True):
        adapter = HuggingFaceAdapter(name="hf-unconfigured", tier="stronger")
        assert adapter.health_check() is False
        assert adapter.token is None
        assert adapter.model is None
        assert adapter.endpoint is None


@pytest.mark.asyncio
async def test_hf_adapter_unconfigured_generate_returns_unavailable():
    with patch.dict(os.environ, {}, clear=True):
        adapter = HuggingFaceAdapter(name="hf-unconfigured", tier="stronger")
        result = await adapter.generate({"prompt": "hello"}, {"model": "hf-model"})
        assert result.cost_basis == "unavailable"
        assert result.cost_usd is None
        assert "not configured" in result.output
        assert result.metadata["configured"] is False


def test_hf_adapter_configured_health_true():
    """HF adapter with env vars should report healthy."""
    with patch.dict(
        os.environ,
        {
            "HF_TOKEN": "test-token",
            "HF_ENDPOINT": "https://api-inference.huggingface.co/models/test",
            "HF_MODEL": "test-model",
        },
        clear=True,
    ):
        adapter = HuggingFaceAdapter(name="hf-test", tier="stronger")
        assert adapter.health_check() is True
        assert adapter.token == "test-token"
        assert adapter.model == "test-model"


@pytest.mark.asyncio
async def test_hf_token_never_leaked_in_output():
    """HF output should never contain the token."""
    with patch.dict(
        os.environ,
        {
            "HF_TOKEN": "secret-token-12345",
            "HF_ENDPOINT": "https://api-inference.huggingface.co/models/test",
            "HF_MODEL": "test-model",
        },
        clear=True,
    ):
        adapter = HuggingFaceAdapter(name="hf-test", tier="stronger")
        result = await adapter.generate({"prompt": "hello"}, {"model": "test-model"})
        assert "secret-token-12345" not in result.output
        assert "secret-token-12345" not in str(result.metadata)


def test_hf_adapter_registers_in_global_registry():
    """HF adapter should self-register on instantiation."""
    from api.app.adapters.base import registry

    before = set(registry.list())
    with patch.dict(
        os.environ,
        {
            "HF_TOKEN": "test-token",
            "HF_MODEL": "test-model",
        },
        clear=True,
    ):
        HuggingFaceAdapter(name="hf-registered-test", tier="stronger")
    after = set(registry.list())
    assert "hf-registered-test" in after


@pytest.mark.asyncio
async def test_hf_mocked_http_success_and_executor_receipt():
    """Verify request construction, auth header, response parsing, and unverified live receipt."""
    import httpx
    from packages.shared_schemas.schemas import Node, Plan, Run
    from api.app.executor import BoundedExecutor

    captured = {}

    class FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "model": "meta-llama/Llama-3.2-3B-Instruct",
                "choices": [
                    {
                        "message": {
                            "content": "- RAM is volatile.\n- ROM is non-volatile.\n- RAM is read-write; ROM is primarily read-only."
                        }
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 22},
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResp()

    with patch.dict(
        os.environ,
        {
            "HF_TOKEN": "hf_test_secret_123",
            "HF_ENDPOINT": "https://router.huggingface.co/v1/chat/completions",
            "LIGHTWEIGHT_MODEL_ENDPOINT": "meta-llama/Llama-3.2-3B-Instruct",
        },
        clear=True,
    ), patch("api.app.adapters.hf.httpx.AsyncClient", FakeClient):
        adapter = HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
        plan = Plan(
            run_id="r_hf_ok",
            nodes=[
                Node(
                    node_id="n1",
                    component_type="model",
                    component="hf-model-light",
                    input={"prompt": "What is the difference between RAM and ROM?"},
                )
            ],
            route=["hf-model-light"],
        )
        plan.dependencies = {"task_type": "general", "mode": "balanced"}
        run = Run(run_id="r_hf_ok", mode="balanced")
        ex = BoundedExecutor(run, plan)
        await ex.execute()
        receipt = ex.build_receipt()

    assert captured["url"] == "https://router.huggingface.co/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer hf_test_secret_123"
    assert captured["json"]["model"] == "meta-llama/Llama-3.2-3B-Instruct"
    assert "RAM is volatile" in (receipt.answer or "")
    assert receipt.execution_mode == "live_hf"
    assert receipt.models_used == ["meta-llama/Llama-3.2-3B-Instruct"]
    assert receipt.live_model_calls == 1
    assert receipt.simulated_model_calls == 0
    assert receipt.cost_basis == "unavailable"
    # General open-ended query without independent verifier must NOT claim verified
    assert receipt.verification_outcome == "unverified"


@pytest.mark.asyncio
async def test_hf_mocked_http_errors_401_402_429_timeout():
    """Verify auth/billing/rate-limit/timeout errors surface honestly without mock fallback."""
    import httpx
    from packages.shared_schemas.schemas import Node, Plan, Run
    from api.app.executor import BoundedExecutor

    def make_client(status=None, exc=None, body=""):
        class ErrResp:
            status_code = status or 500
            text = body

            def json(self):
                return {}

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, headers=None, json=None):
                if exc is not None:
                    raise exc
                return ErrResp()

        return FakeClient

    env = {
        "HF_TOKEN": "hf_test_secret_123",
        "HF_ENDPOINT": "https://router.huggingface.co/v1/chat/completions",
        "HF_LIGHTWEIGHT_MODEL": "meta-llama/Llama-3.2-3B-Instruct",
    }

    # 402 credits exhausted -> non-retryable, clear corrective action, failed status
    with patch.dict(os.environ, env, clear=True), patch(
        "api.app.adapters.hf.httpx.AsyncClient",
        make_client(status=402, body='{"error":"Purchase pre-paid credits"}'),
    ):
        HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
        plan = Plan(
            run_id="r_hf_402",
            nodes=[
                Node(
                    node_id="n1",
                    component_type="model",
                    component="hf-model-light",
                    input={"prompt": "test"},
                )
            ],
            route=["hf-model-light"],
        )
        plan.dependencies = {"task_type": "general", "mode": "balanced"}
        run = Run(run_id="r_hf_402", mode="balanced")
        ex = BoundedExecutor(run, plan)
        await ex.execute()
        receipt = ex.build_receipt()
        assert receipt.execution_mode == "live_hf_error"
        assert receipt.validation_status == "failed"
        assert receipt.stop_reason == "provider_credits_exhausted"
        assert "HTTP 402" in (receipt.answer or "")
        assert "Corrective Action" in (receipt.answer or "")

    # 401 auth error, 429 rate limit, and timeout on adapter
    for status, expected_retry in [(401, False), (429, True)]:
        with patch.dict(os.environ, env, clear=True), patch(
            "api.app.adapters.hf.httpx.AsyncClient",
            make_client(status=status, body="error"),
        ):
            ad = HuggingFaceAdapter(name="hf-err", tier="lightweight")
            res = await ad.generate({"prompt": "hi"}, {})
            assert res.metadata["provider_error"] is True
            assert res.metadata["retryable"] is expected_retry

    with patch.dict(os.environ, env, clear=True), patch(
        "api.app.adapters.hf.httpx.AsyncClient",
        make_client(exc=httpx.TimeoutException("timed out")),
    ):
        ad = HuggingFaceAdapter(name="hf-timeout", tier="lightweight")
        res = await ad.generate({"prompt": "hi"}, {})
        assert res.metadata["provider_error"] is True
        assert res.metadata["error_type"] == "TimeoutException"


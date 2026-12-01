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

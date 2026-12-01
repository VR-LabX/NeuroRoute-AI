"""Tests for the fixed baseline pipeline."""

import asyncio
import pytest

from api.app.evals.baseline import FixedBaselinePipeline


@pytest.mark.asyncio
async def test_baseline_run():
    """Test baseline pipeline runs and returns structured results."""
    pipeline = FixedBaselinePipeline()
    result = await pipeline.run("What is 2 + 2?", mode="balanced")
    assert "output" in result
    assert "elapsed_ms" in result
    assert result["model_calls"] == 1
    assert result["components_used"] == ["mock-model-stronger"]
    assert result["escalated"] is False
    assert result["abstained"] is False
    assert result["verification_passed"] is None  # No verification in baseline
    assert result["provider"] == "mock"

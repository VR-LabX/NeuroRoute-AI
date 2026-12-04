"""Tests for the adapter registry and ModelAdapter interface."""

import pytest

from api.app.adapters.base import AdapterRegistry, AdapterResult, ModelAdapter
from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter


def test_registry_register_and_get():
    reg = AdapterRegistry()
    adapter = MockModelAdapter(name="test-mock")
    reg.register("test-mock", adapter)
    assert reg.get("test-mock") is adapter
    assert "test-mock" in reg
    assert "nonexistent" not in reg


def test_registry_list_sorted():
    reg = AdapterRegistry()
    reg.register("zebra", MockModelAdapter(name="zebra"))
    reg.register("alpha", MockModelAdapter(name="alpha"))
    reg.register("mid", StrongerMockModelAdapter(name="mid"))
    assert reg.list() == ["alpha", "mid", "zebra"]


def test_adapter_result_to_node_result():
    from packages.shared_schemas.schemas import NodeStatus

    result = AdapterResult(
        output="hello world",
        provider="mock",
        model="test-model",
        tier="lightweight",
        usage={"prompt_tokens": 2, "completion_tokens": 2},
        cost_usd=0.0,
        cost_basis="estimated",
        duration_ms=42,
    )
    nr = result.to_node_result("node-1")
    assert nr.node_id == "node-1"
    assert nr.status == NodeStatus.COMPLETED
    assert nr.output == {"text": "hello world"}
    assert nr.provider == "mock"
    assert nr.cost_basis == "estimated"
    assert nr.cost_usd == 0.0


def test_global_registry_has_mock_adapters():
    from api.app.adapters.base import registry

    # Instantiate adapters to trigger self-registration into the global registry
    MockModelAdapter()
    StrongerMockModelAdapter()
    from api.app.adapters.retrieval import RetrievalAdapter

    RetrievalAdapter()
    names = registry.list()
    assert "mock-model" in names
    assert "mock-model-stronger" in names
    assert "vector-retrieval" in names


def test_mock_adapter_interface():
    adapter = MockModelAdapter()
    assert adapter.tier == "lightweight"
    assert adapter.health_check() is True


def test_stronger_adapter_interface():
    adapter = StrongerMockModelAdapter()
    assert adapter.tier == "stronger"
    assert adapter.health_check() is True

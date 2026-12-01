"""Mock model adapter — no network, no API keys.

Implements the ModelAdapter interface. Returns canned, labeled responses so
the product runs end-to-end in demo mode.
"""

import time
from typing import Any, Dict

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from packages.shared_schemas.schemas import NodeResult


class MockModelAdapter(ModelAdapter):
    """Lightweight mock model provider."""

    def __init__(self, name: str = "mock-model") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        prompt = request.get("prompt", "")

        if "2 + 2" in prompt or "arithmetic" in prompt.lower():
            output = "This is an arithmetic question. Use the calculator tool for an exact result."
        elif "pdf" in prompt.lower() or "document" in prompt.lower():
            output = "This appears to be a document question. Retrieval would be needed to answer from the uploaded file."
        elif "current" in prompt.lower() or "news" in prompt.lower() or "today" in prompt.lower():
            output = "This asks for current facts. A search adapter would be required."
        else:
            output = f"Mock {self.tier} response to: {prompt[:80]}..."

        duration_ms = int((time.monotonic() - start) * 1000)
        usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": len(output.split())}
        return AdapterResult(
            output=output,
            provider="mock",
            model=model_config.get("model", self.name),
            tier=self.tier,
            usage=usage,
            cost_usd=0.0,
            cost_basis="estimated",
            duration_ms=duration_ms,
        )


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)

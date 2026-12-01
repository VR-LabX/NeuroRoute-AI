"""Stronger mock model adapter — second model tier.

Implements the ModelAdapter interface. No network, no API keys.
"""

import time
from typing import Any, Dict

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from packages.shared_schemas.schemas import NodeResult


class StrongerMockModelAdapter(ModelAdapter):
    """Stronger mock model provider for escalation / complex tasks."""

    def __init__(self, name: str = "mock-model-stronger") -> None:
        super().__init__(name=name, tier="stronger")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        prompt = request.get("prompt", "")
        sources = request.get("sources", [])

        if sources:
            source_titles = ", ".join(s.get("title", "unknown") for s in sources[:3])
            output = (
                f"Based on the retrieved sources ({source_titles}), "
                f"the answer is synthesized from document-grounded evidence. "
                f"Query addressed: {prompt[:80]}..."
            )
        elif "arithmetic" in prompt.lower() or any(ch in prompt for ch in "+-*/%"):
            output = "This is an arithmetic question. Use the calculator tool for an exact result."
        else:
            output = f"Stronger model response to: {prompt[:80]}..."

        duration_ms = int((time.monotonic() - start) * 1000)
        usage = {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(output.split()),
        }
        return AdapterResult(
            output=output,
            provider="mock",
            model=model_config.get("model", self.name),
            tier=self.tier,
            usage=usage,
            cost_usd=0.01,
            cost_basis="estimated",
            duration_ms=duration_ms,
        )


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)

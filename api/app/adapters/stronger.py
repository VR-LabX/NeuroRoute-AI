"""Stronger mock model adapter — second model tier.

Returns canned, labeled responses. No network, no API keys.
"""

import time
from typing import Any, Dict

from packages.shared_schemas.schemas import NodeResult


class StrongerMockModelAdapter:
    """Stronger mock model provider for escalation / complex tasks."""

    def __init__(self, name: str = "mock-model-stronger"):
        self.name = name

    async def generate(
        self,
        request: Dict[str, Any],
        model_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate a stronger mock response.

        request: {"prompt": str, "sources": list, ...}
        model_config: {"model": str, "tier": "stronger", ...}
        """
        start = time.monotonic()
        prompt = request.get("prompt", "")
        sources = request.get("sources", [])

        # Deterministic response based on prompt content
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
        return {
            "output": output,
            "usage": usage,
            "provider": "mock",
            "model": model_config.get("model", self.name),
            "tier": "stronger",
            "duration_ms": duration_ms,
            "cost_basis": "estimated",
            "cost_usd": 0.01,  # stronger model has non-zero estimated cost
        }


def node_result_from_adapter(node_id: str, adapter_result: Dict[str, Any]) -> NodeResult:
    return NodeResult(
        node_id=node_id,
        status="completed",
        output={"text": adapter_result["output"]},
        duration_ms=adapter_result.get("duration_ms", 0),
        provider=adapter_result.get("provider", "mock"),
        usage=adapter_result.get("usage"),
        cost_basis=adapter_result.get("cost_basis", "estimated"),
        cost_usd=adapter_result.get("cost_usd", 0.0),
    )

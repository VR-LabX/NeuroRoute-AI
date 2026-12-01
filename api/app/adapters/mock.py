"""Mock model adapter — no network, no API keys.

Returns canned, labeled responses so the product runs end-to-end in demo mode.
"""

import time
from typing import Any, Dict

from packages.shared_schemas.schemas import NodeResult


class MockModelAdapter:
    """Lightweight mock model provider.

    generate(request, model_config) -> (output, usage, provider_metadata)
    """

    def __init__(self, name: str = "mock-model"):
        self.name = name

    async def generate(
        self,
        request: Dict[str, Any],
        model_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate a mock response.

        request: {"prompt": str, ...}
        model_config: {"model": str, "tier": "lightweight|stronger", ...}
        Returns a dict with output, usage, provider metadata.
        """
        start = time.monotonic()
        prompt = request.get("prompt", "")
        tier = model_config.get("tier", "lightweight")

        # Deterministic canned response based on prompt content (no randomness)
        if "2 + 2" in prompt or "arithmetic" in prompt.lower():
            output = "This is an arithmetic question. Use the calculator tool for an exact result."
        elif "pdf" in prompt.lower() or "document" in prompt.lower():
            output = "This appears to be a document question. Retrieval would be needed to answer from the uploaded file."
        elif "current" in prompt.lower() or "news" in prompt.lower() or "today" in prompt.lower():
            output = "This asks for current facts. A search adapter would be required."
        else:
            output = f"Mock {tier} response to: {prompt[:80]}..."

        duration_ms = int((time.monotonic() - start) * 1000)
        usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": len(output.split())}
        return {
            "output": output,
            "usage": usage,
            "provider": "mock",
            "model": model_config.get("model", self.name),
            "tier": tier,
            "duration_ms": duration_ms,
            "cost_basis": "estimated",
            "cost_usd": 0.0,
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

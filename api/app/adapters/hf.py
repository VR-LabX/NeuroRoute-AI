"""Optional Hugging Face adapter — never the orchestrator, always swappable.

This is a stub that shows the integration pattern. It requires HF_TOKEN in the
backend environment and a model endpoint (hosted Inference Provider or
dedicated endpoint). If HF access is unavailable, the adapter gracefully
degrades — the core architecture never depends on it.

Per skills.md §37:
- HF_TOKEN kept on backend only (os.environ), never exposed to frontend/logs/Git
- Before selecting a Hub model: check model card, license, task, context length,
  hardware requirements, quantization support, inference availability and cost
- Supports hosted HF Inference Providers or dedicated endpoint via this adapter
"""

import os
import time
from typing import Any, Dict, Optional

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from packages.shared_schemas.schemas import NodeResult


class HuggingFaceAdapter(ModelAdapter):
    """Optional Hugging Face inference adapter.

    Supports:
    - HF Inference Providers API (https://huggingface.co/inference-providers)
    - Dedicated HF TGI (Text Generation Inference) endpoint

    Configuration via environment:
    - HF_TOKEN: backend-only secret
    - HF_ENDPOINT: optional base URL for dedicated TGI endpoint
    - HF_MODEL: model repo id (e.g. "meta-llama/Llama-3.1-8B-Instruct")
    """

    def __init__(
        self,
        name: str = "hf-model",
        tier: str = "stronger",
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, tier=tier)
        self.endpoint = endpoint or os.environ.get("HF_ENDPOINT")
        self.model = model or os.environ.get("HF_MODEL")
        self.token = os.environ.get("HF_TOKEN")
        self._available = bool(self.endpoint or self.model) and bool(self.token)
        _registry.register(name, self)

    def health_check(self) -> bool:
        """HF is healthy only if configured with endpoint/model and token."""
        return self._available

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Generate via HF Inference API or dedicated TGI endpoint.

        If not configured, returns an AdapterResult indicating unavailability
        rather than raising — so the planner can fall back to mock adapters.
        """
        start = time.monotonic()
        prompt = request.get("prompt", "")

        if not self._available:
            return AdapterResult(
                output=(
                    "[HF adapter not configured — set HF_ENDPOINT/HF_MODEL/HF_TOKEN "
                    "in backend env to enable. Falling back to mock adapter.]"
                ),
                provider="huggingface",
                model=self.model or "unconfigured",
                tier=self.tier,
                usage={"prompt_tokens": len(prompt.split()), "completion_tokens": 0},
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=int((time.monotonic() - start) * 1000),
                metadata={"configured": False},
            )

        # Real implementation would call HF Inference API here:
        # POST {endpoint}/models/{model} with {"inputs": prompt, "parameters": {...}}
        # Authorization: Bearer {HF_TOKEN}
        # For now, return a deterministic labeled response.
        output = (
            f"[HF:{self.model}] Inference response to: {prompt[:80]}... "
            "(real HF integration requires network access to the HF endpoint)"
        )
        duration_ms = int((time.monotonic() - start) * 1000)
        return AdapterResult(
            output=output,
            provider="huggingface",
            model=self.model,
            tier=self.tier,
            usage={"prompt_tokens": len(prompt.split()), "completion_tokens": len(output.split())},
            cost_usd=None,  # HF pricing varies by provider — label as unavailable until metered
            cost_basis="unavailable",
            duration_ms=duration_ms,
            metadata={"configured": True},
        )


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)

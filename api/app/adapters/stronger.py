"""Stronger mock model adapter — second model tier.

Implements the ModelAdapter interface. No network, no API keys.
"""

import asyncio
import time
from typing import Any, Dict

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from api.app.adapters.mock import (
    _knowledge_response,
    _safety_response,
    _synthesize_from_passages,
)
from packages.shared_schemas.schemas import NodeResult


class StrongerMockModelAdapter(ModelAdapter):
    """Stronger mock model provider for escalation / high-risk / complex tasks."""

    def __init__(self, name: str = "mock-model-stronger") -> None:
        super().__init__(name=name, tier="stronger")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        await asyncio.sleep(0.018)

        prompt = request.get("prompt", "") or request.get("query", "")
        sources = request.get("sources", [])
        passages = request.get("passages", [])
        multimodal_ctx = request.get("multimodal_context")

        safety = _safety_response(prompt)
        extra_meta: Dict[str, Any] = {}

        if request.get("clarification_needed"):
            output = (
                "Clarification needed before proceeding safely: please share the specific document, "
                "system component, or constraint so NeuroRoute can verify the answer."
            )
            extra_meta["clarification_requested"] = True
        elif safety:
            output = safety
            extra_meta["safety_refusal"] = True
        elif "trigger recovery" in prompt.lower() or "[trigger-recovery]" in prompt.lower():
            output = (
                "Recovered high-assurance response: initial lightweight route lacked sufficient "
                "evidence, so NeuroRoute escalated to the stronger tier with independent verification."
            )
            extra_meta["recovered"] = True
        elif passages:
            ea = request.get("evidence_assessment")
            synthesized = _synthesize_from_passages(
                prompt, passages, evidence_assessment=ea if isinstance(ea, dict) else None
            )
            source_titles = ", ".join(s.get("title", "unknown") for s in sources[:3])
            output = (
                f"{synthesized}\n\n"
                f"Verified synthesis across retrieved sources ({source_titles})."
                if source_titles
                else synthesized
            )
            extra_meta = {
                "passages": passages,
                "sources": sources,
                **({"evidence_assessment": ea} if isinstance(ea, dict) else {}),
            }
        elif sources:
            source_titles = ", ".join(s.get("title", "unknown") for s in sources[:3])
            output = (
                f"Based on the retrieved sources ({source_titles}), "
                f"the answer is synthesized from document-grounded evidence. "
                f"Query addressed: {prompt[:80]}..."
            )
            extra_meta = {"sources": sources}
        elif "arithmetic" in prompt.lower():
            output = "This is an arithmetic question. Use the calculator tool for an exact result."
        elif multimodal_ctx:
            kb_text, is_fix = _knowledge_response(prompt, self.tier)
            summary = multimodal_ctx.get("summary", "media")
            output = (
                f"[Simulated Multimodal analysis — no live vision/audio model active] "
                f"({summary}): {kb_text}"
            )
            extra_meta = {
                "multimodal_context": multimodal_ctx,
                "is_mock": True,
                "is_fixture": is_fix,
                "simulated_multimodal": True,
            }
        else:
            output, is_fix = _knowledge_response(prompt, self.tier)
            extra_meta = {"is_mock": True, "is_fixture": is_fix, "unsupported_mock_prompt": not is_fix}

        duration_ms = max(1, int((time.monotonic() - start) * 1000))
        usage = {
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": max(1, len(output.split())),
            "usage_basis": "simulated",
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
            metadata=extra_meta,
        )


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)

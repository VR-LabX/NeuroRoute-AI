"""Multimodal processor adapter (vision & audio metadata/pre-processing).

Handles requests involving image or audio attachments or modality hints,
producing structured multimodal context for downstream reasoning nodes.
"""

import asyncio
import time
from typing import Any, Dict, List

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry


class MultimodalAdapter(ModelAdapter):
    """Processes image/audio attachments and modality metadata safely."""

    def __init__(self, name: str = "multimodal-processor") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        await asyncio.sleep(0.005)

        files: List[Dict[str, Any]] = request.get("files") or []
        modalities: List[str] = request.get("modalities") or ["text"]
        query = request.get("query", "") or request.get("prompt", "")

        media_items: List[str] = []
        for f in files:
            mime = str(f.get("mime_type", "")).lower()
            name = f.get("filename", "attachment")
            size = f.get("size", 0)
            if mime.startswith("image/"):
                media_items.append(f"image '{name}' ({mime}, {size} bytes)")
            elif mime.startswith("audio/"):
                media_items.append(f"audio '{name}' ({mime}, {size} bytes)")

        if not media_items:
            detected = [m for m in modalities if m in ("vision", "audio")]
            summary = f"modality hint: {', '.join(detected) or 'multimodal'} for query '{query[:60]}'"
        else:
            summary = "; ".join(media_items)

        multimodal_context = {
            "modalities": modalities,
            "media_count": len(media_items),
            "summary": summary,
        }

        duration_ms = max(1, int((time.monotonic() - start) * 1000))
        return AdapterResult(
            output=f"Processed multimodal input ({summary}).",
            provider="multimodal",
            model=model_config.get("model", self.name),
            tier=self.tier,
            usage={"media_items": len(media_items)},
            cost_usd=0.001,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata={"multimodal_context": multimodal_context},
        )

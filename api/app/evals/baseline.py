"""Fixed pipeline baseline for NeuroRoute evaluation.

The baseline represents a traditional fixed model architecture:
Input -> Stronger Model -> Output

It does NOT use adaptive routing, external retrieval, verification, or bounded
escalation. However, it receives the same permitted user attachments as the
adaptive system for a fair comparison on identical inputs.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from api.app.adapters.base import registry as adapter_registry
from api.app.gateway import validate_and_process_files

BASELINE_VERSION = "fixed-stronger-v1"


class FixedBaselinePipeline:
    """Fixed pipeline: every request routes to the stronger model only."""

    def __init__(self, prefer_live: Optional[bool] = None) -> None:
        if prefer_live is None:
            # Mirror AdaptivePipelineRunner: auto-use live stronger tier outside pytest when configured
            from api.app.config import get_settings

            cfg = get_settings()
            self.prefer_live = (
                (cfg.use_live_gemini or cfg.use_live_hf)
                and (cfg.app_env == "production" or not os.environ.get("PYTEST_CURRENT_TEST"))
            )
        else:
            self.prefer_live = prefer_live
        self.adapter = self._resolve_adapter(self.prefer_live)

    @staticmethod
    def _resolve_adapter(prefer_live: bool):
        if prefer_live and not os.environ.get("PYTEST_CURRENT_TEST"):
            from api.app.config import get_settings

            cfg = get_settings()
            if cfg.use_live_gemini:
                g = adapter_registry.get("gemini-model")
                if g is None:
                    from api.app.adapters.gemini import GeminiAdapter

                    GeminiAdapter(name="gemini-model-light", tier="lightweight")
                    g = GeminiAdapter(name="gemini-model", tier="stronger")
                if g and g.health_check():
                    return g
            if cfg.use_live_hf:
                hf = adapter_registry.get("hf-model")
                if hf and hf.health_check():
                    return hf
        adapter = adapter_registry.get("mock-model-stronger")
        if adapter is None:
            from api.app.adapters.stronger import StrongerMockModelAdapter

            adapter = StrongerMockModelAdapter()
        return adapter

    async def run(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Run the fixed baseline pipeline on a single query + permitted attachments."""
        start = time.monotonic()
        req: dict[str, Any] = {"prompt": query}

        # Give baseline identical access to permitted uploaded attachments (fairness)
        if files:
            _, extracted_docs = validate_and_process_files(files)
            if extracted_docs:
                req["passages"] = [
                    {
                        "source_id": d["document_id"],
                        "source_title": d["title"],
                        "source_url": d.get("url"),
                        "snippet": d["content"],
                    }
                    for d in extracted_docs
                ]

        try:
            adapter_result = await self.adapter.generate(
                req,
                {"model": self.adapter.name, "tier": "stronger"},
            )
            elapsed_ms = int((time.monotonic() - start) * 1000)
            metadata = adapter_result.metadata or {}
            failed = bool(metadata.get("provider_error"))
            is_mock = adapter_result.provider == "mock"
            return {
                "baseline_version": BASELINE_VERSION,
                "output": None if failed else adapter_result.output,
                "error": adapter_result.output if failed else None,
                "elapsed_ms": elapsed_ms,
                "cost_usd": adapter_result.cost_usd,
                "cost_basis": adapter_result.cost_basis,
                "model_calls": 0 if failed else 1,
                "live_model_calls": 0 if (failed or is_mock) else 1,
                "simulated_model_calls": 1 if (not failed and is_mock) else 0,
                "tool_executions": 0,
                "retries": 0,
                "components_used": [self.adapter.name],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,  # No verification in baseline
                "provider": adapter_result.provider,
                "model": adapter_result.model,
                "execution_mode": "failed" if failed else ("mock" if is_mock else "live"),
                "status": "failed" if failed else "completed",
            }
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return {
                "baseline_version": BASELINE_VERSION,
                "output": None,
                "error": str(exc),
                "elapsed_ms": elapsed_ms,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": 0,
                "components_used": [self.adapter.name],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "provider": "error",
                "model": self.adapter.name,
                "execution_mode": "failed",
                "status": "failed",
            }

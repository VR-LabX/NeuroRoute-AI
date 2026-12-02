"""Fixed pipeline baseline for NeuroRoute evaluation.

The baseline represents a traditional fixed model architecture:
Input → Stronger Model → Output

It does NOT use adaptive routing, retrieval, verification, or bounded
execution. Every request goes through the stronger model regardless of
complexity, risk, or budget. This is what NeuroRoute is compared against.
"""

from __future__ import annotations

import time
from typing import Any

from api.app.adapters.base import AdapterResult, registry as adapter_registry
from packages.shared_schemas.schemas import NodeResult


class FixedBaselinePipeline:
    """Fixed pipeline: every request routes to the stronger model only.

    No adaptive routing, no retrieval, no verification, no bounded execution.
    """

    def __init__(self) -> None:
        self.adapter = adapter_registry.get("mock-model-stronger")
        if self.adapter is None:
            from api.app.adapters.stronger import StrongerMockModelAdapter

            self.adapter = StrongerMockModelAdapter()

    async def run(self, query: str, mode: str = "balanced") -> dict[str, Any]:
        """Run the fixed baseline pipeline on a single query.

        Returns a dict with output, timing, cost, and metadata.
        """
        start = time.monotonic()

        # Single model call - no routing, no tools, no verification
        adapter_result = await self.adapter.generate(
            {"prompt": query},
            {"model": "mock-model-stronger", "tier": "stronger"},
        )

        elapsed_ms = int((time.monotonic() - start) * 1000)

        return {
            "output": adapter_result.output,
            "elapsed_ms": elapsed_ms,
            "cost_usd": adapter_result.cost_usd,
            "cost_basis": adapter_result.cost_basis,
            "model_calls": 1,
            "components_used": ["mock-model-stronger"],
            "escalated": False,
            "abstained": False,
            "verification_passed": None,  # No verification in baseline
            "provider": adapter_result.provider,
            "model": adapter_result.model,
        }

"""Provider-neutral model adapter interface and registry.

All model adapters implement the same interface:

    generate(request, model_config) -> AdapterResult

where AdapterResult normalizes provider outputs (text, usage, cost, metadata)
so the routing/execution logic never depends on a specific vendor API.

Hugging Face is treated as an optional provider adapter — never the orchestrator.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import CostBasis, NodeResult


class AdapterResult:
    """Normalized output from any model adapter."""

    def __init__(
        self,
        *,
        output: str,
        provider: str,
        model: str,
        tier: str = "lightweight",
        usage: Optional[Dict[str, Any]] = None,
        cost_usd: Optional[float] = None,
        cost_basis: CostBasis = CostBasis.UNAVAILABLE,
        duration_ms: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.output = output
        self.provider = provider
        self.model = model
        self.tier = tier
        self.usage = usage or {}
        self.cost_usd = cost_usd
        self.cost_basis = cost_basis
        self.duration_ms = duration_ms
        self.metadata = metadata or {}

    def to_node_result(self, node_id: str) -> NodeResult:
        output: Dict[str, Any] = {"text": self.output}
        # Include structured metadata (passages, sources, etc.) in output so
        # the UI can display evidence without digging into metadata.
        if self.metadata:
            output.update(self.metadata)
        return NodeResult(
            node_id=node_id,
            status="completed",
            output=output,
            duration_ms=self.duration_ms,
            provider=self.provider,
            usage=self.usage,
            cost_basis=self.cost_basis,
            cost_usd=self.cost_usd,
        )


class ModelAdapter(ABC):
    """Abstract base class for all model providers.

    Subclasses must implement generate(). Providers are responsible for:
    - Normalizing their API response into AdapterResult
    - Recording whether cost is metered, estimated, or unavailable
    - Handling their own auth (HF_TOKEN, API keys) from backend env only
    """

    def __init__(self, name: str, tier: str = "lightweight") -> None:
        self.name = name
        self.tier = tier

    @abstractmethod
    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Generate a completion for the given request."""

    def health_check(self) -> bool:
        """Return True if the provider is reachable/configured."""
        return True


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------


class AdapterRegistry:
    """Maps registered component names to adapter instances.

    The planner/executor consult this registry — it is the single source of
    truth for which components are available. Adding a new provider means
    registering one adapter here; routing logic never changes.
    """

    def __init__(self) -> None:
        self._adapters: Dict[str, ModelAdapter] = {}

    def register(self, component_name: str, adapter: ModelAdapter) -> None:
        self._adapters[component_name] = adapter

    def get(self, component_name: str) -> Optional[ModelAdapter]:
        return self._adapters.get(component_name)

    def list(self) -> List[str]:
        return sorted(self._adapters.keys())

    def __contains__(self, component_name: str) -> bool:
        return component_name in self._adapters


# Global registry — populated at app startup
registry = AdapterRegistry()

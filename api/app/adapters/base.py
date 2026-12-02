"""Provider-neutral model adapter interface and component registry.

All model/tool adapters implement ModelAdapter and declare a typed
ComponentSpec (component ID, capabilities, input/output schemas, provider/model
identity, availability, timeout/retry limits, and estimated resource cost).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from packages.shared_schemas.schemas import CostBasis, NodeResult


class ComponentSpec(BaseModel):
    """Typed declaration for every registered NeuroRoute component."""

    component_id: str
    component_type: str
    capabilities: List[str] = Field(default_factory=list)
    input_schema: Dict[str, str] = Field(default_factory=dict)
    output_schema: Dict[str, str] = Field(default_factory=dict)
    provider: str
    model: Optional[str] = None
    tier: str = "lightweight"
    available: bool = True
    is_mock: bool = False
    dependencies: List[str] = Field(default_factory=list)
    timeout_ms: int = 10000
    max_retries: int = 2
    estimated_cost_usd: Optional[float] = None
    estimated_latency_ms: int = 100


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
        if self.metadata.get("provider_error"):
            return NodeResult(
                node_id=node_id,
                status="failed",
                output={
                    "text": self.output,
                    "model": self.model,
                    **self.metadata,
                },
                error=self.output,
                duration_ms=self.duration_ms,
                provider=self.provider,
                usage=self.usage,
                cost_basis=self.cost_basis,
                cost_usd=self.cost_usd,
            )

        output: Dict[str, Any] = {"text": self.output}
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
    """Abstract base class for all registered adapters."""

    def __init__(self, name: str, tier: str = "lightweight") -> None:
        self.name = name
        self.tier = tier

    @abstractmethod
    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Generate a completion or tool output for the given request."""

    def health_check(self) -> bool:
        """Return True if the provider is reachable/configured."""
        return True

    def describe(self) -> ComponentSpec:
        """Return typed capability and resource metadata for this component."""
        is_mock = "mock" in self.name
        return ComponentSpec(
            component_id=self.name,
            component_type="model",
            capabilities=["text_generation"],
            input_schema={"prompt": "str", "sources": "list[dict]"},
            output_schema={"text": "str"},
            provider="mock" if is_mock else "custom",
            model=self.name,
            tier=self.tier,
            available=self.health_check(),
            is_mock=is_mock,
            timeout_ms=10000,
            max_retries=2,
            estimated_cost_usd=0.01 if self.tier == "stronger" else 0.0008,
            estimated_latency_ms=800 if self.tier == "stronger" else 120,
        )


CALCULATOR_SPEC = ComponentSpec(
    component_id="calculator",
    component_type="calculator",
    capabilities=["deterministic_arithmetic", "ast_safe_eval"],
    input_schema={"expression": "str"},
    output_schema={"result": "number", "expression": "str"},
    provider="deterministic",
    model="ast-evaluator-v1",
    tier="deterministic",
    available=True,
    is_mock=False,
    timeout_ms=5000,
    max_retries=2,
    estimated_cost_usd=0.0,
    estimated_latency_ms=5,
)


class AdapterRegistry:
    """Maps registered component IDs to adapter instances and ComponentSpecs."""

    def __init__(self) -> None:
        self._adapters: Dict[str, ModelAdapter] = {}

    def register(self, component_name: str, adapter: ModelAdapter) -> None:
        self._adapters[component_name] = adapter

    def get(self, component_name: str) -> Optional[ModelAdapter]:
        return self._adapters.get(component_name)

    def list(self) -> List[str]:
        return sorted(self._adapters.keys())

    def specs(self) -> List[ComponentSpec]:
        """Return specs for all registered adapters plus built-in deterministic tools."""
        result = [CALCULATOR_SPEC]
        for name in self.list():
            result.append(self._adapters[name].describe())
        return result

    def get_spec(self, component_id: str) -> Optional[ComponentSpec]:
        """Return typed ComponentSpec for a component ID if registered."""
        if component_id == "calculator":
            return CALCULATOR_SPEC
        adapter = self._adapters.get(component_id)
        return adapter.describe() if adapter is not None else None

    def real_model_specs(self) -> List[ComponentSpec]:
        """Return only non-mock LLM model specs (never count mock adapters as real models)."""
        return [
            s
            for s in self.specs()
            if s.component_type == "model" and not s.is_mock
        ]

    def __contains__(self, component_name: str) -> bool:
        return component_name in self._adapters


registry = AdapterRegistry()


def resolve_configured_token_rate(env_keys: Tuple[str, ...]) -> Optional[float]:
    """Read optional USD-per-1M-tokens price from backend environment variables."""
    for key in env_keys:
        raw = os.environ.get(key)
        if raw:
            try:
                val = float(raw)
                if val >= 0:
                    return val
            except ValueError:
                continue
    return None


def redact_secret(text: str, secret: Optional[str]) -> str:
    """Scrub a backend credential from any outward-facing error or metadata text."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text

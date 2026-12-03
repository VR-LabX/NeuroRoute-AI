"""Budget Controller (Phase 3 #8).

Enforces hard limits for model calls, tokens, cost (USD), and elapsed
execution time outside any LLM. Tracks consumption for the Execution Receipt.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from packages.shared_schemas.schemas import NodeResult


class BudgetExceededError(Exception):
    """Raised when a hard execution budget is exceeded."""


class BudgetController:
    """Tracks and enforces deterministic resource budgets during execution."""

    def __init__(
        self,
        *,
        max_cost_usd: float = 1.00,
        max_model_calls: int = 5,
        max_tokens: Optional[int] = None,
        timeout_ms: int = 30000,
    ) -> None:
        self.max_cost_usd = max_cost_usd
        self.max_model_calls = max_model_calls
        self.max_tokens = max_tokens
        self.timeout_ms = timeout_ms

        self.cost_used_usd: float = 0.0
        self.model_calls_used: int = 0
        self.prompt_tokens_used: int = 0
        self.completion_tokens_used: int = 0

    @property
    def total_tokens_used(self) -> int:
        return self.prompt_tokens_used + self.completion_tokens_used

    def check_with_reserved(
        self,
        component_type: str,
        elapsed_ms: int,
        *,
        in_flight_model_calls: int = 0,
        in_flight_cost_usd: float = 0.0,
    ) -> Optional[str]:
        """Return a violation reason considering both recorded and in-flight usage."""
        if elapsed_ms >= self.timeout_ms:
            return f"global timeout reached ({elapsed_ms}ms >= {self.timeout_ms}ms)"
        projected_cost = self.cost_used_usd + in_flight_cost_usd
        if projected_cost >= self.max_cost_usd and self.max_cost_usd > 0:
            return f"cost budget reached (${projected_cost:.4f} >= ${self.max_cost_usd:.4f})"
        if (
            component_type == "model"
            and (self.model_calls_used + in_flight_model_calls) >= self.max_model_calls
        ):
            return (
                f"max_model_calls reached ({self.model_calls_used + in_flight_model_calls} "
                f">= {self.max_model_calls})"
            )
        if self.max_tokens is not None and self.total_tokens_used >= self.max_tokens:
            return f"max_tokens reached ({self.total_tokens_used} >= {self.max_tokens})"
        return None

    def check_before_node(
        self,
        component_type: str,
        elapsed_ms: int,
    ) -> Optional[str]:
        """Return a violation reason if executing the next node would breach hard limits."""
        return self.check_with_reserved(component_type, elapsed_ms)

    def record(self, component_type: str, result: NodeResult) -> None:
        """Record resource consumption from a completed node."""
        if result.status == "completed" and component_type == "model":
            self.model_calls_used += 1
        if result.cost_usd is not None:
            self.cost_used_usd = round(self.cost_used_usd + result.cost_usd, 6)
        if isinstance(result.usage, dict):
            self.prompt_tokens_used += int(result.usage.get("prompt_tokens") or 0)
            self.completion_tokens_used += int(result.usage.get("completion_tokens") or 0)

    def summary(self, elapsed_ms: int) -> Dict[str, Any]:
        """Return structured budget consumption metrics for the receipt."""
        return {
            "cost_used_usd": round(self.cost_used_usd, 6),
            "max_cost_usd": self.max_cost_usd,
            "model_calls_used": self.model_calls_used,
            "max_model_calls": self.max_model_calls,
            "tokens_used": self.total_tokens_used,
            "max_tokens": self.max_tokens,
            "elapsed_ms": elapsed_ms,
            "timeout_ms": self.timeout_ms,
        }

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
        self.provider_reported_tokens_used: int = 0
        self.estimated_tokens_used: int = 0
        self.simulated_tokens_used: int = 0
        self._saw_provider_reported: bool = False
        self._saw_estimated_tokens: bool = False
        self._saw_simulated_tokens: bool = False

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
        next_node_cost_usd: float = 0.0,
    ) -> Optional[str]:
        """Return a violation reason considering recorded, in-flight, and candidate node usage."""
        if elapsed_ms >= self.timeout_ms:
            return f"global timeout reached ({elapsed_ms}ms >= {self.timeout_ms}ms)"
        projected_cost = self.cost_used_usd + in_flight_cost_usd
        if self.max_cost_usd > 0:
            if projected_cost >= self.max_cost_usd:
                return f"cost budget reached (${projected_cost:.4f} >= ${self.max_cost_usd:.4f})"
            if (
                (self.cost_used_usd > 0 or in_flight_cost_usd > 0)
                and next_node_cost_usd > 0
                and (projected_cost + next_node_cost_usd) > (self.max_cost_usd + 1e-9)
            ):
                return (
                    f"projected cost would exceed budget "
                    f"(${projected_cost + next_node_cost_usd:.4f} > ${self.max_cost_usd:.4f})"
                )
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
            pt = int(result.usage.get("prompt_tokens") or 0)
            ct = int(result.usage.get("completion_tokens") or 0)
            tot = pt + ct
            self.prompt_tokens_used += pt
            self.completion_tokens_used += ct
            basis = str(result.usage.get("usage_basis") or "")
            if basis == "provider_reported":
                self.provider_reported_tokens_used += tot
                self._saw_provider_reported = True
            elif basis == "simulated" or result.provider == "mock":
                self.simulated_tokens_used += tot
                self._saw_simulated_tokens = True
            elif tot > 0:
                self.estimated_tokens_used += tot
                self._saw_estimated_tokens = True

    @property
    def token_usage_basis(self) -> str:
        if self.total_tokens_used == 0:
            return "unavailable"
        if self._saw_provider_reported and not self._saw_simulated_tokens and not self._saw_estimated_tokens:
            return "provider_reported"
        if self._saw_simulated_tokens and not self._saw_provider_reported:
            return "simulated"
        return "estimated"

    def summary(self, elapsed_ms: int) -> Dict[str, Any]:
        """Return structured budget consumption and remaining budget metrics for the receipt."""
        rem_cost = round(max(0.0, float(self.max_cost_usd) - self.cost_used_usd), 6)
        rem_calls = max(0, int(self.max_model_calls) - self.model_calls_used)
        rem_tokens = (
            max(0, int(self.max_tokens) - self.total_tokens_used)
            if self.max_tokens is not None
            else None
        )
        rem_ms = max(0, int(self.timeout_ms) - int(elapsed_ms))
        return {
            "cost_used_usd": round(self.cost_used_usd, 6),
            "max_cost_usd": self.max_cost_usd,
            "remaining_cost_usd": rem_cost,
            "model_calls_used": self.model_calls_used,
            "max_model_calls": self.max_model_calls,
            "remaining_model_calls": rem_calls,
            "tokens_used": self.total_tokens_used,
            "max_tokens": self.max_tokens,
            "remaining_tokens": rem_tokens,
            "token_usage_basis": self.token_usage_basis,
            "elapsed_ms": elapsed_ms,
            "timeout_ms": self.timeout_ms,
            "remaining_ms": rem_ms,
        }

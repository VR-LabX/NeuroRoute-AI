"""Budget Controller (Phase 3 #8; Hardened In-Process Enforcement).

Enforces deterministic runtime limits within a single execution run:
- Scope: Per-request / per-run budget inside ``BoundedExecutor`` (distinct from
  ``BenchmarkRunner(max_cost_usd=...)`` which caps cumulative cost across cases).
- Atomic reservation: Concurrent DAG nodes and retries reserve worst-case
  estimated cost, model attempts, and token floors under an ``asyncio.Lock``
  before invoking adapters, and reconcile on completion, failure, timeout, or
  cancellation.
- Model call accounting: ``max_model_calls`` bounds *all* launched provider
  attempts (completed + failed + retried + timed-out + escalated) via
  ``model_attempts_used + reserved_model_attempts``, while ``model_calls_used``
  tracks completed model calls separately for honest receipts.
- Unknown cost safe policy: When a model/paid call has ``cost_usd=None``
  (``cost_basis="unavailable"``), ``cost_used_usd`` is not fabricated, while a
  conservative floor accrues in ``unknown_cost_floor_usd``
  (``effective_cost_used_usd``). Under an explicit ``max_cost_usd`` budget
  (``strict_cost_budget=True``), further model attempts are blocked fail-closed
  once an unpriced model attempt executes.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, Optional
from uuid import uuid4

from packages.shared_schemas.schemas import NodeResult

DEFAULT_UNKNOWN_MODEL_COST_USD = 0.005
DEFAULT_UNKNOWN_TOOL_COST_USD = 0.002


class BudgetExceededError(Exception):
    """Raised when a hard execution budget is exceeded."""


@dataclass(frozen=True)
class BudgetReservation:
    """Active in-flight budget reservation held until attempt completion or release."""

    reservation_id: str
    node_id: str
    component_type: str
    component: str
    attempt: int
    estimated_cost_usd: float
    estimated_tokens: int
    is_priced: bool = True


class BudgetController:
    """Tracks and enforces deterministic resource budgets during execution."""

    def __init__(
        self,
        *,
        max_cost_usd: float = 1.00,
        max_model_calls: int = 5,
        max_tokens: Optional[int] = None,
        timeout_ms: int = 30000,
        strict_cost_budget: bool = False,
    ) -> None:
        self.max_cost_usd = max(0.0, float(max_cost_usd))
        self.max_model_calls = max(0, int(max_model_calls))
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.timeout_ms = max(1, int(timeout_ms))
        self.strict_cost_budget = bool(strict_cost_budget)

        self.cost_used_usd: float = 0.0
        self.unknown_cost_floor_usd: float = 0.0
        self.model_calls_used: int = 0
        self.model_attempts_used: int = 0
        self.unpriced_model_attempts: int = 0
        self.timeout_attempts_used: int = 0
        self.failed_attempts_used: int = 0
        self.prompt_tokens_used: int = 0
        self.completion_tokens_used: int = 0
        self.cached_tokens_used: int = 0
        self.reasoning_tokens_used: int = 0
        self.provider_reported_tokens_used: int = 0
        self.estimated_tokens_used: int = 0
        self.simulated_tokens_used: int = 0
        self._saw_provider_reported: bool = False
        self._saw_estimated_tokens: bool = False
        self._saw_simulated_tokens: bool = False
        self._saw_metered_cost: bool = False
        self._saw_estimated_cost: bool = False
        self.budget_exhausted_triggered: bool = False
        self.execution_records: list[Dict[str, Any]] = []

        self._lock = asyncio.Lock()
        self._active_reservations: Dict[str, BudgetReservation] = {}

    @property
    def total_tokens_used(self) -> int:
        return self.prompt_tokens_used + self.completion_tokens_used + self.reasoning_tokens_used

    @property
    def effective_cost_used_usd(self) -> float:
        """Committed USD cost plus conservative floors for unpriced executed calls."""
        return round(self.cost_used_usd + self.unknown_cost_floor_usd, 8)

    @property
    def reserved_cost_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self._active_reservations.values()), 8)

    @property
    def reserved_model_attempts(self) -> int:
        return sum(1 for r in self._active_reservations.values() if r.component_type == "model")

    @property
    def reserved_tokens(self) -> int:
        return sum(r.estimated_tokens for r in self._active_reservations.values())

    def check_with_reserved(
        self,
        component_type: str,
        elapsed_ms: int,
        *,
        in_flight_model_calls: Optional[int] = None,
        in_flight_cost_usd: Optional[float] = None,
        in_flight_tokens: Optional[int] = None,
        next_node_cost_usd: float = 0.0,
        next_node_tokens: int = 0,
    ) -> Optional[str]:
        """Return a violation reason considering recorded, reserved/in-flight, and candidate usage."""
        if elapsed_ms >= self.timeout_ms:
            return f"global timeout reached ({elapsed_ms}ms >= {self.timeout_ms}ms)"

        active_cost = (
            float(in_flight_cost_usd)
            if in_flight_cost_usd is not None
            else self.reserved_cost_usd
        )
        active_models = (
            int(in_flight_model_calls)
            if in_flight_model_calls is not None
            else self.reserved_model_attempts
        )
        active_tokens = (
            int(in_flight_tokens)
            if in_flight_tokens is not None
            else self.reserved_tokens
        )

        # Strict unknown-cost fail-closed guard under explicit max_cost_usd budget
        if (
            component_type == "model"
            and self.strict_cost_budget
            and self.unpriced_model_attempts >= 1
        ):
            return (
                "unknown model cost detected under strict max_cost_usd budget; "
                "blocking further model attempts"
            )

        projected_cost = self.effective_cost_used_usd + active_cost
        cand_cost = max(0.0, float(next_node_cost_usd or 0.0))
        if cand_cost > 0:
            if (projected_cost + cand_cost) > (self.max_cost_usd + 1e-9):
                return (
                    f"projected cost would exceed budget "
                    f"(${projected_cost + cand_cost:.4f} > ${self.max_cost_usd:.4f})"
                )
        elif self.max_cost_usd > 0 and projected_cost >= (self.max_cost_usd - 1e-9):
            return f"cost budget reached (${projected_cost:.4f} >= ${self.max_cost_usd:.4f})"
        elif self.max_cost_usd == 0.0 and projected_cost > 1e-9:
            return f"cost budget exceeded (${projected_cost:.4f} > $0.0000)"

        total_model_attempts = self.model_attempts_used + active_models
        if component_type == "model" and total_model_attempts >= self.max_model_calls:
            return (
                f"max_model_calls reached ({total_model_attempts} "
                f">= {self.max_model_calls})"
            )

        if self.max_tokens is not None:
            projected_tokens = self.total_tokens_used + active_tokens
            if projected_tokens >= self.max_tokens:
                return f"max_tokens reached ({projected_tokens} >= {self.max_tokens})"
            if (
                (self.total_tokens_used > 0 or active_tokens > 0)
                and next_node_tokens > 0
                and (projected_tokens + next_node_tokens) > self.max_tokens
            ):
                return (
                    f"projected tokens would exceed max_tokens "
                    f"({projected_tokens + next_node_tokens} > {self.max_tokens})"
                )
        return None

    def check_before_node(
        self,
        component_type: str,
        elapsed_ms: int,
        *,
        next_node_cost_usd: float = 0.0,
        next_node_tokens: int = 0,
    ) -> Optional[str]:
        """Return a violation reason if executing the next node would breach hard limits."""
        return self.check_with_reserved(
            component_type,
            elapsed_ms,
            next_node_cost_usd=next_node_cost_usd,
            next_node_tokens=next_node_tokens,
        )

    async def reserve(
        self,
        *,
        node_id: str,
        component_type: str,
        component: str,
        elapsed_ms: int,
        next_node_cost_usd: float,
        next_node_tokens: int = 0,
        next_is_priced: bool = True,
        attempt: int = 1,
    ) -> tuple[Optional[BudgetReservation], Optional[str]]:
        """Atomically validate limits and reserve budget before launching an attempt."""
        async with self._lock:
            violation = self.check_with_reserved(
                component_type,
                elapsed_ms,
                next_node_cost_usd=next_node_cost_usd,
                next_node_tokens=next_node_tokens,
            )
            if violation is not None:
                self.budget_exhausted_triggered = True
                return None, violation
            res = BudgetReservation(
                reservation_id=uuid4().hex,
                node_id=node_id,
                component_type=component_type,
                component=component,
                attempt=attempt,
                estimated_cost_usd=max(0.0, float(next_node_cost_usd or 0.0)),
                estimated_tokens=max(0, int(next_node_tokens or 0)),
                is_priced=bool(next_is_priced),
            )
            self._active_reservations[res.reservation_id] = res
            return res, None

    async def commit_reservation(
        self,
        reservation_id: Optional[str],
        component_type: str,
        result: NodeResult,
        *,
        component: Optional[str] = None,
        attempt: int = 1,
    ) -> None:
        """Atomically release a reservation and commit actual observed attempt usage."""
        async with self._lock:
            res = (
                self._active_reservations.pop(reservation_id, None)
                if reservation_id
                else None
            )
            reserved_cost = res.estimated_cost_usd if res is not None else 0.0
            self._record_unlocked(
                component_type,
                result,
                component=component or (res.component if res else None),
                attempt=attempt,
                reserved_cost_usd=reserved_cost,
            )

    async def commit_failure_or_timeout(
        self,
        reservation_id: Optional[str],
        *,
        node_id: str,
        component_type: str,
        component: str,
        attempt: int,
        error: str,
        duration_ms: int,
        status: str = "failed",
        is_timeout: bool = False,
    ) -> None:
        """Atomically release a reservation and record a timed-out/failed/cancelled attempt."""
        async with self._lock:
            res = (
                self._active_reservations.pop(reservation_id, None)
                if reservation_id
                else None
            )
            reserved_cost = res.estimated_cost_usd if res is not None else 0.0
            if is_timeout:
                self.timeout_attempts_used += 1
            else:
                self.failed_attempts_used += 1
            synthetic = NodeResult(
                node_id=node_id,
                status="cancelled" if status == "cancelled" else "failed",
                error=error,
                duration_ms=max(0, int(duration_ms)),
                cost_usd=None,
                cost_basis="unavailable",
                output={"provider_error": True, "timeout": is_timeout}
                if component_type == "model"
                else None,
            )
            self._record_unlocked(
                component_type,
                synthetic,
                component=component,
                attempt=attempt,
                reserved_cost_usd=reserved_cost,
                force_executed_attempt=True,
            )

    async def release_reservation(self, reservation_id: Optional[str]) -> None:
        """Release an un-executed reservation (e.g. cancelled before adapter invocation)."""
        if not reservation_id:
            return
        async with self._lock:
            self._active_reservations.pop(reservation_id, None)

    def _record_unlocked(
        self,
        component_type: str,
        result: NodeResult,
        *,
        component: Optional[str] = None,
        attempt: int = 1,
        reserved_cost_usd: float = 0.0,
        force_executed_attempt: bool = False,
    ) -> None:
        if result.status == "completed" and component_type == "model":
            self.model_calls_used += 1

        usage_dict = result.usage if isinstance(result.usage, dict) else {}
        usage_basis = str(usage_dict.get("usage_basis") or "")
        out_dict = result.output if isinstance(result.output, dict) else {}
        budget_blocked = str(result.error or "").startswith("Budget limit")
        executed_provider_attempt = (not budget_blocked) and (
            force_executed_attempt
            or result.status == "completed"
            or usage_basis == "provider_reported"
            or out_dict.get("http_status") is not None
            or out_dict.get("provider_error") is True
            or result.status == "failed"
        )
        cb_str = str(getattr(result.cost_basis, "value", result.cost_basis))
        tot_tokens_row = int(
            usage_dict.get("total_tokens")
            or (int(usage_dict.get("prompt_tokens") or 0) + int(usage_dict.get("completion_tokens") or 0))
        )

        if component_type == "model" and executed_provider_attempt:
            self.model_attempts_used += 1
            needs_price = result.status == "completed" or (
                usage_basis == "provider_reported" and tot_tokens_row > 0
            )
            if needs_price and (result.cost_usd is None or cb_str == "unavailable"):
                self.unpriced_model_attempts += 1

        if result.cost_usd is not None:
            self.cost_used_usd = round(self.cost_used_usd + float(result.cost_usd), 8)
            if cb_str == "metered":
                self._saw_metered_cost = True
            elif cb_str == "estimated":
                self._saw_estimated_cost = True
        elif executed_provider_attempt and reserved_cost_usd > 0 and (
            result.status == "completed"
            or tot_tokens_row > 0
            or bool(out_dict.get("timeout"))
        ):
            # Conservative internal floor for budget gating without fabricating receipt cost_usd
            token_floor = (tot_tokens_row / 1_000_000.0) * 5.0 if tot_tokens_row > 0 else 0.0
            floor_charge = max(float(reserved_cost_usd), token_floor)
            self.unknown_cost_floor_usd = round(self.unknown_cost_floor_usd + floor_charge, 8)

        if usage_dict:
            pt = int(usage_dict.get("prompt_tokens") or 0)
            ct = int(usage_dict.get("completion_tokens") or 0)
            rt = int(usage_dict.get("reasoning_tokens") or 0)
            cached = int(usage_dict.get("cached_tokens") or 0)
            tot = int(usage_dict.get("total_tokens") or (pt + ct + rt))
            self.prompt_tokens_used += pt
            self.completion_tokens_used += ct
            self.cached_tokens_used += cached
            self.reasoning_tokens_used += rt
            if usage_basis == "provider_reported":
                self.provider_reported_tokens_used += tot
                self._saw_provider_reported = True
            elif usage_basis == "simulated" or result.provider == "mock":
                self.simulated_tokens_used += tot
                self._saw_simulated_tokens = True
            elif tot > 0:
                self.estimated_tokens_used += tot
                self._saw_estimated_tokens = True

        self.execution_records.append(
            {
                "node_id": result.node_id,
                "attempt": attempt,
                "component": component or result.node_id,
                "component_type": component_type,
                "provider": result.provider,
                "model": out_dict.get("model") if isinstance(out_dict, dict) else None,
                "status": str(getattr(result.status, "value", result.status)),
                "duration_ms": result.duration_ms,
                "cost_usd": result.cost_usd,
                "cost_basis": cb_str,
                "prompt_tokens": int(usage_dict.get("prompt_tokens") or 0),
                "completion_tokens": int(usage_dict.get("completion_tokens") or 0),
                "cached_tokens": int(usage_dict.get("cached_tokens") or 0),
                "reasoning_tokens": int(usage_dict.get("reasoning_tokens") or 0),
                "total_tokens": int(usage_dict.get("total_tokens") or 0),
                "token_usage_basis": usage_basis or "unavailable",
                "error": result.error,
            }
        )

    def record(
        self,
        component_type: str,
        result: NodeResult,
        *,
        component: Optional[str] = None,
        attempt: int = 1,
        reserved_cost_usd: float = 0.0,
    ) -> None:
        """Record resource consumption from an executed attempt (sync compatibility helper)."""
        self._record_unlocked(
            component_type,
            result,
            component=component,
            attempt=attempt,
            reserved_cost_usd=reserved_cost_usd,
        )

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
        rem_cost = round(max(0.0, float(self.max_cost_usd) - self.effective_cost_used_usd), 6)
        rem_calls = max(0, int(self.max_model_calls) - self.model_attempts_used)
        rem_tokens = (
            max(0, int(self.max_tokens) - self.total_tokens_used)
            if self.max_tokens is not None
            else None
        )
        rem_ms = max(0, int(self.timeout_ms) - int(elapsed_ms))
        return {
            "cost_used_usd": round(self.cost_used_usd, 6),
            "unknown_cost_floor_usd": round(self.unknown_cost_floor_usd, 6),
            "effective_cost_used_usd": round(self.effective_cost_used_usd, 6),
            "max_cost_usd": self.max_cost_usd,
            "strict_cost_budget": self.strict_cost_budget,
            "remaining_cost_usd": rem_cost,
            "model_calls_used": self.model_calls_used,
            "model_attempts_used": self.model_attempts_used,
            "unpriced_model_attempts": self.unpriced_model_attempts,
            "max_model_calls": self.max_model_calls,
            "remaining_model_calls": rem_calls,
            "tokens_used": self.total_tokens_used,
            "max_tokens": self.max_tokens,
            "remaining_tokens": rem_tokens,
            "token_usage_basis": self.token_usage_basis,
            "elapsed_ms": elapsed_ms,
            "timeout_ms": self.timeout_ms,
            "remaining_ms": rem_ms,
            "reserved_cost_usd": round(self.reserved_cost_usd, 6),
            "reserved_model_attempts": self.reserved_model_attempts,
        }

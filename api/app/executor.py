"""Bounded DAG executor with budget controller, cancellation, confidence check, and escalation (Stages 4-6)."""

import asyncio
from collections import deque
from datetime import datetime, timezone
import logging
import time
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    Event,
    EventType,
    Node,
    NodeResult,
    Plan,
    Receipt,
    Run,
    default_role_for_component_type,
)
from api.app.adapters.base import AdapterResult, registry as adapter_registry
from api.app.analyzer import is_evidence_required
from api.app.budget import (
    BudgetController,
    BudgetReservation,
    DEFAULT_UNKNOWN_MODEL_COST_USD,
    DEFAULT_UNKNOWN_TOOL_COST_USD,
)
from api.app.confidence import ConfidenceChecker
from api.app.config import redact_secrets, sanitize_trace_data
from api.app.escalation import EscalationController
from api.app.events import event_bus
from api.app.gateway import clear_run_media, get_run_media
from api.app.router_enhanced import COST_ESTIMATES
from api.app.tools.calculator import run_calculator
from api.app.validator import GraphValidator, ValidationError
from api.app.verification import Verifier


logger = logging.getLogger(__name__)


class ExecutionError(Exception):
    pass


def extract_clean_answer(
    plan: Plan, results: Dict[str, NodeResult]
) -> Optional[str]:
    """Select the final human-readable answer from terminal completed non-verifier nodes."""
    for node in reversed(plan.nodes):
        if node.component_type == "verifier":
            continue
        res = results.get(node.node_id)
        if not res or res.status != "completed" or not res.output:
            continue
        out = res.output
        if isinstance(out, dict):
            if out.get("simulated_low_confidence"):
                continue
            if "result" in out:
                return str(out["result"])
            if "text" in out and out["text"]:
                return str(out["text"])
        return str(out)

    verifier_ids = {n.node_id for n in plan.nodes if n.component_type == "verifier"}
    for nid, res in results.items():
        if nid in verifier_ids:
            continue
        if res.status == "completed" and res.output:
            out = res.output
            if isinstance(out, dict):
                if out.get("simulated_low_confidence"):
                    continue
                if "result" in out:
                    return str(out["result"])
                if "text" in out and out["text"]:
                    return str(out["text"])
            return str(out)
    return None


def build_execution_decision_summary(
    plan: Optional[Plan], receipt: Optional[Receipt]
) -> str:
    """Build a concise, factual explanation grounded strictly in executed components and runtime events."""
    deps = (plan.dependencies or {}) if plan else {}
    analysis = deps.get("analysis") or {}
    raw_rationale = str(analysis.get("rationale") or "").strip()

    executed = list(receipt.executed_components) if receipt and receipt.executed_components else []
    planned = list(receipt.route) if receipt and receipt.route else (list(plan.route) if plan else [])
    effective = executed if executed else planned

    parts: List[str] = []
    # Only reuse pre-execution rationale if it matches the actual route
    contradicts_calc = "calculator" in raw_rationale.lower() and "calculator" not in effective
    contradicts_ret = (
        "retrieval selected" in raw_rationale.lower()
        and not any("retrieval" in c for c in effective)
    )
    if raw_rationale and not contradicts_calc and not contradicts_ret:
        parts.append(raw_rationale)
    elif effective:
        parts.append(f"Selected and executed {' → '.join(effective)} from allowed components.")

    esc_rounds = 0
    if receipt and receipt.escalation_history:
        esc_rounds = len(receipt.escalation_history)
    elif receipt and receipt.evidence:
        esc_rounds = int((receipt.evidence[0] or {}).get("escalation_rounds") or 0)

    stop_reason = receipt.stop_reason if receipt else ""
    verif_outcome = receipt.verification_outcome if receipt else ""

    if esc_rounds > 0:
        if stop_reason == "budget_exhausted" or verif_outcome == "failed":
            parts.append("Verification failed; recovery was attempted within the configured budget.")
        else:
            parts.append("Initial verification flagged issues; recovery succeeded within the configured budget.")

    if stop_reason == "budget_exhausted":
        parts.append("Execution stopped because the remaining budget was insufficient.")
    elif stop_reason == "max_escalations_reached":
        parts.append("Execution stopped after reaching the maximum recovery limit.")
    elif stop_reason == "global_timeout":
        parts.append("Execution stopped because the global timeout limit was reached.")
    elif stop_reason == "cancelled_by_user":
        parts.append("Execution stopped cleanly after user cancellation.")
    elif verif_outcome == "failed" and esc_rounds == 0:
        parts.append("Verification checks flagged failures before completion.")

    return " ".join(parts) if parts else "No routing rationale was recorded."


class BoundedExecutor:
    """Executes a Plan as a bounded DAG with hard budgets, cancellation, and escalation."""

    def __init__(self, run: Run, plan: Plan, store=None) -> None:
        self.run = run
        self.plan = plan
        self.store = store
        self.results: Dict[str, NodeResult] = {}
        self._started = time.monotonic()
        self._stop_reason = "completed"
        self._aborted = False
        self._cancelled = False
        self._cancel_event = asyncio.Event()
        self._escalation_rounds = 0
        raw_retries = plan.max_retries if plan.max_retries is not None else 2
        self._max_escalation_rounds = min(GraphValidator.MAX_RETRIES, max(0, int(raw_retries)))
        self._retry_count = 0
        self._escalation_history: List[Dict[str, Any]] = []
        self._superseded_model_ids: set[str] = set()

        self._budget_exhausted = False
        deps = plan.dependencies or {}
        max_cost = deps.get("max_cost_usd")
        max_calls = deps.get("max_model_calls") or plan.max_model_calls or 5
        max_tokens = deps.get("max_tokens")
        self.budget = BudgetController(
            max_cost_usd=float(max_cost) if max_cost is not None else 1.00,
            max_model_calls=int(max_calls),
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            timeout_ms=plan.timeout_ms,
            strict_cost_budget=(max_cost is not None),
        )

    def _estimate_node_cost(self, node: Node) -> tuple[float, bool]:
        """Return (estimated_cost_usd, is_priced) with conservative non-zero fallback."""
        if node.component == "calculator":
            return 0.0, True
        spec = adapter_registry.get_spec(node.component)
        if spec is not None and spec.estimated_cost_usd is not None:
            return max(0.0, float(spec.estimated_cost_usd)), True
        if node.component in COST_ESTIMATES:
            return max(0.0, float(COST_ESTIMATES[node.component])), True
        if node.component_type == "model":
            return DEFAULT_UNKNOWN_MODEL_COST_USD, False
        return DEFAULT_UNKNOWN_TOOL_COST_USD, False

    @staticmethod
    def _estimate_node_tokens(node: Node) -> int:
        if node.component_type != "model":
            return 0
        prompt = str((node.input or {}).get("prompt") or "")
        return max(1, len(prompt.split()))

    def cancel(self) -> None:
        """Request cooperative cancellation of in-flight execution."""
        self._cancelled = True
        self._stop_reason = "cancelled_by_user"
        self._cancel_event.set()

    # -- lifecycle events -------------------------------------------------

    async def _emit(
        self,
        event_type: EventType,
        status: str,
        node_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            sanitized_payload = sanitize_trace_data(payload) if payload is not None else None
            event = Event(
                run_id=self.run.run_id,
                node_id=node_id,
                event_type=event_type,
                status=status,
                payload=sanitized_payload,
            )
            await event_bus.publish(event)
            if self.store:
                self.store.save_event(event)
        except Exception as exc:  # noqa: BLE001 — optional telemetry must never abort execution
            logger.warning(
                "Optional telemetry emission failed for run_id=%s (%s)",
                self.run.run_id,
                type(exc).__name__,
            )

    def _safe_save_node_result(self, result: NodeResult) -> None:
        if not self.store:
            return
        try:
            self.store.save_node_result(self.run.run_id, result)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Optional node result telemetry save failed for run_id=%s (%s)",
                self.run.run_id,
                type(exc).__name__,
            )

    def _safe_save_plan(self) -> None:
        if not self.store:
            return
        try:
            self.store.save_plan(self.run.run_id, self.plan)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Optional plan trace save failed for run_id=%s (%s)",
                self.run.run_id,
                type(exc).__name__,
            )

    # -- upstream data propagation ---------------------------------------

    def _enrich_node_input(
        self, node: Node, prior_results: Dict[str, NodeResult]
    ) -> Dict[str, Any]:
        """Inject upstream passages, sources, research coverage, multimodal context, and candidate answers."""
        enriched = dict(node.input)
        passages: List[Dict[str, Any]] = list(enriched.get("passages") or [])
        sources: List[Dict[str, Any]] = list(enriched.get("sources") or [])
        multimodal_ctx = enriched.get("multimodal_context")
        candidate_answer = enriched.get("candidate_answer")
        research_findings = enriched.get("research_findings")
        evidence_assessment = enriched.get("evidence_assessment")
        coverage_rank = {"empty": 0, "irrelevant": 0, "partial": 1, "conflicting": 1, "sufficient": 2}
        best_coverage: Optional[str] = enriched.get("research_coverage")

        for dep_id in node.depends_on:
            dep_res = prior_results.get(dep_id)
            if not dep_res or dep_res.status != "completed" or not isinstance(dep_res.output, dict):
                continue
            dep_out = dep_res.output
            if "passages" in dep_out and isinstance(dep_out["passages"], list):
                passages.extend(dep_out["passages"])
            if "sources" in dep_out and isinstance(dep_out["sources"], list):
                existing_ids = {s.get("source_id") for s in sources if isinstance(s, dict)}
                for src in dep_out["sources"]:
                    if isinstance(src, dict) and src.get("source_id") not in existing_ids:
                        sources.append(src)
                        existing_ids.add(src.get("source_id"))
            dep_cov = dep_out.get("research_coverage")
            if dep_cov is None and isinstance(dep_out.get("research_findings"), dict):
                dep_cov = dep_out["research_findings"].get("coverage")
            if dep_cov is None and "passages_retrieved" in dep_out:
                dep_cov = "partial" if int(dep_out.get("passages_retrieved") or 0) > 0 else "empty"
            if dep_cov in coverage_rank:
                if best_coverage is None or coverage_rank[dep_cov] > coverage_rank.get(best_coverage, -1):
                    best_coverage = dep_cov
            if isinstance(dep_out.get("research_findings"), dict) and node.component_type in ("model", "verifier"):
                research_findings = dep_out["research_findings"]
            if isinstance(dep_out.get("evidence_assessment"), dict):
                # Merge evidence assessment safely: retain conflicts, missing dimensions, and rejected sources
                prev_ea = evidence_assessment if isinstance(evidence_assessment, dict) else {}
                cur_ea = dep_out["evidence_assessment"]
                merged_conflicts = list(prev_ea.get("conflicts") or []) + list(cur_ea.get("conflicts") or [])
                merged_rejected = list(
                    dict.fromkeys(
                        list(prev_ea.get("rejected_source_ids") or [])
                        + list(cur_ea.get("rejected_source_ids") or [])
                    )
                )
                merged_matched = list(
                    dict.fromkeys(
                        list(prev_ea.get("matched_entities") or [])
                        + list(cur_ea.get("matched_entities") or [])
                    )
                )
                merged_matched_set = set(merged_matched)
                merged_missing_entities = list(
                    dict.fromkeys(
                        e
                        for e in (
                            list(prev_ea.get("missing_entities") or [])
                            + list(cur_ea.get("missing_entities") or [])
                        )
                        if e not in merged_matched_set
                    )
                )
                merged_covered_dims = list(
                    dict.fromkeys(
                        list(prev_ea.get("covered_dimensions") or [])
                        + list(cur_ea.get("covered_dimensions") or [])
                    )
                )
                merged_covered_dim_set = set(merged_covered_dims)
                merged_missing_dims = list(
                    dict.fromkeys(
                        d
                        for d in (
                            list(prev_ea.get("missing_dimensions") or [])
                            + list(cur_ea.get("missing_dimensions") or [])
                        )
                        if d not in merged_covered_dim_set
                    )
                )
                merged_quality = (
                    cur_ea.get("quality")
                    if coverage_rank.get(str(cur_ea.get("quality")), -1)
                    >= coverage_rank.get(str(prev_ea.get("quality")), -1)
                    else prev_ea.get("quality")
                )
                evidence_assessment = {
                    **cur_ea,
                    "quality": merged_quality or cur_ea.get("quality"),
                    "matched_entities": merged_matched,
                    "missing_entities": merged_missing_entities,
                    "covered_dimensions": merged_covered_dims,
                    "missing_dimensions": merged_missing_dims,
                    "freshness_stale": bool(prev_ea.get("freshness_stale") or cur_ea.get("freshness_stale")),
                    "conflicts": merged_conflicts,
                    "rejected_source_ids": merged_rejected,
                }
            if "multimodal_context" in dep_out and isinstance(dep_out["multimodal_context"], dict):
                incoming_mm = dep_out["multimodal_context"]
                if not isinstance(multimodal_ctx, dict):
                    multimodal_ctx = dict(incoming_mm)
                else:
                    merged_files = list(multimodal_ctx.get("inspected_files") or []) + list(
                        incoming_mm.get("inspected_files") or []
                    )
                    summaries = [s for s in (multimodal_ctx.get("summary"), incoming_mm.get("summary")) if s]
                    multimodal_ctx = {
                        **multimodal_ctx,
                        **incoming_mm,
                        "inspected_files": merged_files,
                        "media_count": len(merged_files),
                        "summary": "; ".join(summaries),
                    }
            if (
                dep_res.provider in ("mock", "huggingface", "gemini")
                and "text" in dep_out
                and "passages_retrieved" not in dep_out
            ):
                candidate_answer = dep_out["text"]
            elif (
                candidate_answer is None
                and dep_res.provider == "deterministic"
                and "result" in dep_out
            ):
                candidate_answer = str(dep_out["result"])

        if passages:
            enriched["passages"] = passages
        if sources:
            enriched["sources"] = sources
        if best_coverage is not None:
            enriched["research_coverage"] = best_coverage
        if research_findings is not None:
            enriched["research_findings"] = research_findings
        if evidence_assessment is not None:
            enriched["evidence_assessment"] = evidence_assessment
        if multimodal_ctx is not None:
            enriched["multimodal_context"] = multimodal_ctx
        if candidate_answer is not None:
            enriched["candidate_answer"] = candidate_answer
        elif node.component_type == "verifier" and "candidate_answer" not in enriched:
            # Never let verifier silently fall back to checking the raw user prompt
            enriched["candidate_answer"] = ""

        analysis = (self.plan.dependencies or {}).get("analysis") or {}
        if "task_type" not in enriched and analysis.get("task_type"):
            enriched["task_type"] = analysis["task_type"]
        if "evidence_required" not in enriched and "evidence_required" in analysis:
            enriched["evidence_required"] = analysis["evidence_required"]
        if "target_entities" not in enriched and analysis.get("target_entities"):
            enriched["target_entities"] = analysis["target_entities"]
        if "required_dimensions" not in enriched and analysis.get("required_dimensions"):
            enriched["required_dimensions"] = analysis["required_dimensions"]
        if "is_comparison" not in enriched and "is_comparison" in analysis:
            enriched["is_comparison"] = analysis["is_comparison"]
        if "freshness_needed" not in enriched and "freshness_needed" in analysis:
            enriched["freshness_needed"] = analysis["freshness_needed"]
        if node.component_type == "retrieval":
            enriched.setdefault("run_id", self.run.run_id)
            if "uploaded_docs" not in enriched:
                dep_docs = (self.plan.dependencies or {}).get("uploaded_docs")
                if dep_docs:
                    enriched["uploaded_docs"] = dep_docs

        if node.component_type in ("multimodal", "model") and "media_attachments" not in enriched:
            media_attachments = get_run_media(self.run.run_id)
            if media_attachments:
                enriched["media_attachments"] = media_attachments

        return enriched

    # -- node execution ---------------------------------------------------

    async def _run_node(
        self,
        node: Node,
        prior_results: Dict[str, NodeResult],
        *,
        initial_reservation: Optional[BudgetReservation] = None,
    ) -> NodeResult:
        if self._cancelled:
            if initial_reservation is not None:
                await self.budget.release_reservation(initial_reservation.reservation_id)
            cancelled = NodeResult(
                node_id=node.node_id,
                status="cancelled",
                error="Run cancelled before node start",
                duration_ms=0,
            )
            self._safe_save_node_result(cancelled)
            return cancelled

        cand_cost, cand_priced = self._estimate_node_cost(node)
        cand_tokens = self._estimate_node_tokens(node)
        elapsed_ms = int((time.monotonic() - self._started) * 1000)

        current_reservation = initial_reservation
        if current_reservation is None:
            current_reservation, violation = await self.budget.reserve(
                node_id=node.node_id,
                component_type=node.component_type,
                component=node.component,
                elapsed_ms=elapsed_ms,
                next_node_cost_usd=cand_cost,
                next_node_tokens=cand_tokens,
                next_is_priced=cand_priced,
                attempt=1,
            )
            if violation is not None:
                self._budget_exhausted = True
                failed = NodeResult(
                    node_id=node.node_id,
                    status="skipped",
                    error=f"Budget limit: {violation}",
                    duration_ms=0,
                )
                await self._emit(
                    EventType.NODE_FAILED,
                    "skipped",
                    node.node_id,
                    {"reason": violation},
                )
                self._safe_save_node_result(failed)
                return failed

        await self._emit(
            EventType.NODE_STARTED,
            "running",
            node.node_id,
            {
                "component": node.component,
                "component_type": node.component_type,
                "agent_role": node.agent_role or default_role_for_component_type(node.component_type),
                "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            },
        )
        node_started_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        last_error: Optional[str] = None
        for attempt in range(node.max_retries + 1):
            if self._cancelled:
                if current_reservation is not None:
                    await self.budget.release_reservation(current_reservation.reservation_id)
                    current_reservation = None
                cancelled = NodeResult(
                    node_id=node.node_id,
                    status="cancelled",
                    error="Run cancelled",
                    duration_ms=0,
                )
                self._safe_save_node_result(cancelled)
                return cancelled

            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if attempt > 0:
                current_reservation, retry_violation = await self.budget.reserve(
                    node_id=node.node_id,
                    component_type=node.component_type,
                    component=node.component,
                    elapsed_ms=elapsed_ms,
                    next_node_cost_usd=cand_cost,
                    next_node_tokens=cand_tokens,
                    next_is_priced=cand_priced,
                    attempt=attempt + 1,
                )
                if retry_violation is not None:
                    self._budget_exhausted = True
                    budget_fail = NodeResult(
                        node_id=node.node_id,
                        status="failed",
                        error=f"Budget limit before retry: {retry_violation}",
                        duration_ms=0,
                    )
                    await self._emit(
                        EventType.NODE_FAILED,
                        "failed",
                        node.node_id,
                        {"error": budget_fail.error, "attempt": attempt + 1, "budget_blocked": True},
                    )
                    self._safe_save_node_result(budget_fail)
                    return budget_fail

            remaining_global_s = max(0.05, (self.plan.timeout_ms - elapsed_ms) / 1000.0)
            attempt_timeout_s = min(node.timeout_ms / 1000.0, remaining_global_s)
            reservation_id = (
                current_reservation.reservation_id if current_reservation is not None else None
            )
            current_reservation = None
            dispatched = False
            committed = False
            attempt_started = time.monotonic()

            try:
                dispatched = True
                result = await asyncio.wait_for(
                    self._execute_once(node, prior_results),
                    timeout=attempt_timeout_s,
                )
                await self.budget.commit_reservation(
                    reservation_id,
                    node.component_type,
                    result,
                    component=node.component,
                    attempt=attempt + 1,
                )
                committed = True
                if result.status == "failed":
                    last_error = result.error or "component execution failed"
                    is_retryable = (
                        isinstance(result.output, dict)
                        and result.output.get("retryable", True) is not False
                    )
                    will_retry = is_retryable and attempt < node.max_retries
                    backoff_s = min(0.25, 0.03 * (2**attempt)) if will_retry else 0.0
                    rem_s = max(0.0, (self.plan.timeout_ms - int((time.monotonic() - self._started) * 1000)) / 1000.0)
                    sleep_s = backoff_s if (will_retry and rem_s > backoff_s + 0.05) else 0.0
                    await self._emit(
                        EventType.NODE_FAILED,
                        "retrying" if will_retry else "failed",
                        node.node_id,
                        {
                            "error": last_error,
                            "attempt": attempt + 1,
                            "provider": result.provider,
                            **({"backoff_ms": int(sleep_s * 1000)} if will_retry else {}),
                        },
                    )
                    if not will_retry:
                        if self.store:
                            self.store.save_node_result(self.run.run_id, result)
                        return result
                    self._retry_count += 1
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)
                    continue
                completed_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                if isinstance(result.usage, dict):
                    result.usage.setdefault("started_at", node_started_iso)
                    result.usage.setdefault("completed_at", completed_iso)
                    result.usage.setdefault("attempt", attempt + 1)
                else:
                    result.usage = {
                        "started_at": node_started_iso,
                        "completed_at": completed_iso,
                        "attempt": attempt + 1,
                    }
                await self._emit(
                    EventType.NODE_COMPLETED,
                    "completed",
                    node.node_id,
                    {
                        "component": node.component,
                        "component_type": node.component_type,
                        "agent_role": node.agent_role or default_role_for_component_type(node.component_type),
                        "model": result.output.get("model") if isinstance(result.output, dict) else None,
                        "depends_on": node.depends_on,
                        "duration_ms": result.duration_ms,
                        "started_at": node_started_iso,
                        "completed_at": completed_iso,
                        "attempt": attempt + 1,
                        "retries": attempt,
                        "cost_usd": result.cost_usd,
                        "cost_basis": str(getattr(result.cost_basis, "value", result.cost_basis)),
                        "usage": result.usage,
                        "provider": result.provider,
                    },
                )
                self._safe_save_node_result(result)
                return result
            except asyncio.CancelledError:
                attempt_ms = int((time.monotonic() - attempt_started) * 1000)
                if not committed:
                    if dispatched and reservation_id:
                        await self.budget.commit_failure_or_timeout(
                            reservation_id,
                            node_id=node.node_id,
                            component_type=node.component_type,
                            component=node.component,
                            attempt=attempt + 1,
                            error="Run cancelled",
                            duration_ms=attempt_ms,
                            status="cancelled",
                        )
                    elif reservation_id:
                        await self.budget.release_reservation(reservation_id)
                    committed = True
                cancelled = NodeResult(
                    node_id=node.node_id,
                    status="cancelled",
                    error="Run cancelled",
                    duration_ms=0,
                )
                self._safe_save_node_result(cancelled)
                return cancelled
            except asyncio.TimeoutError:
                attempt_ms = int((time.monotonic() - attempt_started) * 1000)
                last_error = f"node timed out after {node.timeout_ms}ms"
                if not committed:
                    await self.budget.commit_failure_or_timeout(
                        reservation_id,
                        node_id=node.node_id,
                        component_type=node.component_type,
                        component=node.component,
                        attempt=attempt + 1,
                        error=last_error,
                        duration_ms=attempt_ms,
                        status="failed",
                        is_timeout=True,
                    )
                    committed = True
                will_retry = attempt < node.max_retries
                backoff_s = min(0.25, 0.03 * (2**attempt)) if will_retry else 0.0
                rem_s = max(0.0, (self.plan.timeout_ms - int((time.monotonic() - self._started) * 1000)) / 1000.0)
                sleep_s = backoff_s if (will_retry and rem_s > backoff_s + 0.05) else 0.0
                if will_retry:
                    self._retry_count += 1
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying" if will_retry else "failed",
                    node.node_id,
                    {
                        "error": last_error,
                        "attempt": attempt + 1,
                        **({"backoff_ms": int(sleep_s * 1000)} if will_retry else {}),
                    },
                )
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
            except Exception as exc:  # noqa: BLE001 — boundary
                attempt_ms = int((time.monotonic() - attempt_started) * 1000)
                last_error = str(exc)
                if not committed:
                    await self.budget.commit_failure_or_timeout(
                        reservation_id,
                        node_id=node.node_id,
                        component_type=node.component_type,
                        component=node.component,
                        attempt=attempt + 1,
                        error=last_error,
                        duration_ms=attempt_ms,
                        status="failed",
                        is_timeout=False,
                    )
                    committed = True
                will_retry = attempt < node.max_retries
                backoff_s = min(0.25, 0.03 * (2**attempt)) if will_retry else 0.0
                rem_s = max(0.0, (self.plan.timeout_ms - int((time.monotonic() - self._started) * 1000)) / 1000.0)
                sleep_s = backoff_s if (will_retry and rem_s > backoff_s + 0.05) else 0.0
                if will_retry:
                    self._retry_count += 1
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying" if will_retry else "failed",
                    node.node_id,
                    {
                        "error": last_error,
                        "attempt": attempt + 1,
                        **({"backoff_ms": int(sleep_s * 1000)} if will_retry else {}),
                    },
                )
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
            finally:
                if not committed and reservation_id:
                    await self.budget.release_reservation(reservation_id)

        failed = NodeResult(
            node_id=node.node_id,
            status="failed",
            error=last_error or "unknown error",
            duration_ms=0,
        )
        await self._emit(
            EventType.NODE_FAILED,
            "failed",
            node.node_id,
            {"error": last_error, "retries_exhausted": True},
        )
        self._safe_save_node_result(failed)
        return failed

    async def _execute_once(
        self, node: Node, prior_results: Dict[str, NodeResult]
    ) -> NodeResult:
        comp = node.component
        ctype = node.component_type
        node_input = self._enrich_node_input(node, prior_results)

        if ctype == "calculator" or comp == "calculator":
            res = run_calculator(node_input)
            res.node_id = node.node_id
            return res

        adapter = adapter_registry.get(comp)
        if adapter is None:
            raise ExecutionError(f"Component '{comp}' not registered in adapter registry")

        model_config: Dict[str, Any] = {"model": comp, "tier": adapter.tier}
        max_tokens = (self.plan.dependencies or {}).get("max_tokens")
        if max_tokens is not None and ctype == "model":
            model_config["max_tokens"] = int(max_tokens)
        result: AdapterResult = await adapter.generate(node_input, model_config)
        return result.to_node_result(node.node_id)

    # -- DAG orchestration ------------------------------------------------

    async def _execute_dag(
        self,
        nodes: List[Node],
        existing_results: Optional[Dict[str, NodeResult]] = None,
    ) -> Dict[str, NodeResult]:
        """Execute a list of nodes as a bounded DAG. Returns node_id -> result."""
        results: Dict[str, NodeResult] = dict(existing_results or {})

        node_map: Dict[str, Node] = {n.node_id: n for n in nodes}
        dependents: Dict[str, List[str]] = {n.node_id: [] for n in nodes}
        in_degree: Dict[str, int] = {
            n.node_id: sum(1 for dep in n.depends_on if dep in node_map)
            for n in nodes
        }
        for n in nodes:
            for dep in n.depends_on:
                if dep in node_map:
                    dependents.setdefault(dep, []).append(n.node_id)
                elif dep not in results:
                    raise ExecutionError(
                        f"Node {n.node_id} depends on unknown node {dep}"
                    )

        ready: List[str] = [nid for nid, deg in in_degree.items() if deg == 0]
        running: Dict[str, asyncio.Task] = {}
        running_reservations: Dict[str, str] = {}

        async def _cascade_skip(failed_nid: str, cause_status: str) -> None:
            nonlocal ready
            skip_queue = deque(dependents.get(failed_nid, []))
            while skip_queue:
                dep_nid = skip_queue.popleft()
                if dep_nid in results or dep_nid in running:
                    continue
                reason_msg = (
                    f"Dependency {failed_nid} failed"
                    if cause_status == "failed"
                    else f"Dependency {failed_nid} {cause_status}"
                )
                skipped = NodeResult(
                    node_id=dep_nid,
                    status="skipped",
                    error=reason_msg,
                )
                results[dep_nid] = skipped
                self._safe_save_node_result(skipped)
                await self._emit(
                    EventType.NODE_FAILED,
                    "skipped",
                    dep_nid,
                    {"reason": reason_msg},
                )
                ready = [r for r in ready if r != dep_nid]
                for transitive_nid in dependents.get(dep_nid, []):
                    if transitive_nid not in results and transitive_nid not in running:
                        skip_queue.append(transitive_nid)

        while ready or running:
            if self._cancelled:
                for task in running.values():
                    task.cancel()
                if running:
                    await asyncio.gather(*running.values(), return_exceptions=True)
                for rid in list(running_reservations.values()):
                    await self.budget.release_reservation(rid)
                running_reservations.clear()
                for nid in list(ready) + list(running.keys()) + [n.node_id for n in nodes]:
                    if nid not in results:
                        results[nid] = NodeResult(
                            node_id=nid, status="cancelled", error="Run cancelled"
                        )
                        self._safe_save_node_result(results[nid])
                break

            if self._aborted:
                break

            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if elapsed_ms >= self.plan.timeout_ms:
                self._stop_reason = "global_timeout"
                self._aborted = True
                for task in running.values():
                    task.cancel()
                if running:
                    await asyncio.gather(*running.values(), return_exceptions=True)
                for rid in list(running_reservations.values()):
                    await self.budget.release_reservation(rid)
                running_reservations.clear()
                for nid in list(ready) + list(running.keys()) + [n.node_id for n in nodes]:
                    if nid not in results:
                        results[nid] = NodeResult(
                            node_id=nid,
                            status="skipped",
                            error="Global timeout reached before node completed",
                        )
                        self._safe_save_node_result(results[nid])
                break

            while ready:
                nid = ready.pop(0)
                if nid in results:
                    continue
                node_obj = node_map[nid]
                cur_elapsed = int((time.monotonic() - self._started) * 1000)
                cand_cost, cand_priced = self._estimate_node_cost(node_obj)
                cand_tokens = self._estimate_node_tokens(node_obj)
                reservation, admission_err = await self.budget.reserve(
                    node_id=nid,
                    component_type=node_obj.component_type,
                    component=node_obj.component,
                    elapsed_ms=cur_elapsed,
                    next_node_cost_usd=cand_cost,
                    next_node_tokens=cand_tokens,
                    next_is_priced=cand_priced,
                    attempt=1,
                )
                if admission_err is not None:
                    self._budget_exhausted = True
                    skipped = NodeResult(
                        node_id=nid,
                        status="skipped",
                        error=f"Budget limit: {admission_err}",
                        duration_ms=0,
                    )
                    results[nid] = skipped
                    self._safe_save_node_result(skipped)
                    await self._emit(
                        EventType.NODE_FAILED,
                        "skipped",
                        nid,
                        {"reason": admission_err},
                    )
                    await _cascade_skip(nid, "skipped")
                    continue

                if reservation is not None:
                    running_reservations[nid] = reservation.reservation_id
                task = asyncio.create_task(
                    self._run_node(node_obj, results, initial_reservation=reservation)
                )
                running[nid] = task

            if not running:
                break

            remaining_s = max(0.01, (self.plan.timeout_ms - elapsed_ms) / 1000.0)
            cancel_wait = asyncio.create_task(self._cancel_event.wait())
            done, _ = await asyncio.wait(
                list(running.values()) + [cancel_wait],
                timeout=remaining_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_wait in done:
                continue
            cancel_wait.cancel()

            post_elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if not done or post_elapsed_ms >= self.plan.timeout_ms:
                self._stop_reason = "global_timeout"
                self._aborted = True
                for task in running.values():
                    task.cancel()
                if running:
                    await asyncio.gather(*running.values(), return_exceptions=True)
                for rid in list(running_reservations.values()):
                    await self.budget.release_reservation(rid)
                running_reservations.clear()
                for nid in list(ready) + list(running.keys()) + [n.node_id for n in nodes]:
                    if nid not in results:
                        results[nid] = NodeResult(
                            node_id=nid,
                            status="skipped",
                            error="Global timeout reached before node completed",
                        )
                        self._safe_save_node_result(results[nid])
                break

            for task in done:
                nid = next((k for k, v in running.items() if v is task), None)
                if nid is None:
                    continue
                res_id = running_reservations.pop(nid, None)
                try:
                    result = await task
                except asyncio.CancelledError:
                    await self.budget.release_reservation(res_id)
                    result = NodeResult(node_id=nid, status="cancelled", error="Run cancelled")
                except Exception as exc:  # noqa: BLE001 — safeguard against unexpected task error
                    await self.budget.release_reservation(res_id)
                    result = NodeResult(node_id=nid, status="failed", error=str(exc))
                results[nid] = result
                del running[nid]

                if result.status in ("failed", "skipped", "cancelled"):
                    await _cascade_skip(nid, result.status)
                    continue

                for dep_nid in dependents.get(nid, []):
                    in_degree[dep_nid] -= 1
                    if (
                        in_degree[dep_nid] == 0
                        and dep_nid not in results
                        and dep_nid not in running
                    ):
                        ready.append(dep_nid)

        return results

    # -- confidence + escalation (Stages 5-6) ----------------------------

    def _extract_sources(self, results: Dict[str, NodeResult]) -> List[Dict[str, Any]]:
        sources: List[Dict[str, Any]] = []
        seen = set()
        for nid, r in results.items():
            if nid in self._superseded_model_ids:
                continue
            output = r.output or {}
            if isinstance(output, dict) and "sources" in output:
                for s in output["sources"]:
                    sid = s.get("source_id") if isinstance(s, dict) else None
                    if sid and sid in seen:
                        continue
                    if sid:
                        seen.add(sid)
                    sources.append(s)
        return sources

    async def execute(self) -> Dict[str, NodeResult]:
        if self.store:
            self.store.update_run_status(self.run.run_id, "running")

        if len(self.plan.nodes) > self.plan.max_nodes:
            clear_run_media(self.run.run_id)
            raise ExecutionError(
                f"Plan has {len(self.plan.nodes)} nodes > max_nodes {self.plan.max_nodes}"
            )

        try:
            return await self._execute_internal()
        finally:
            clear_run_media(self.run.run_id)

    async def _execute_internal(self) -> Dict[str, NodeResult]:
        analysis = self.plan.dependencies or {}
        task_type = analysis.get("task_type", "general")
        mode = analysis.get("mode", "balanced")

        if len(self.plan.nodes) == 0:
            self._stop_reason = "abstained_no_route"
            await self._emit(
                EventType.RUN_ABSTAINED,
                "abstained",
                payload={"reason": "no route matches request"},
            )
            self.plan.dependencies["escalation_decision"] = {
                "action": "abstain",
                "trigger": "empty_plan",
                "selected_action": "abstain_no_route",
                "rejected_actions": [],
                "reason": "no route matches request",
                "stop_reason": "abstained_no_route",
            }
            self.plan.dependencies["verification"] = []
            return self.results

        self.results = await self._execute_dag(self.plan.nodes)

        if self._cancelled:
            self._stop_reason = "cancelled_by_user"
            await self._emit(
                EventType.RUN_CANCELLED,
                "cancelled",
                payload={"reason": "cancelled by user"},
            )
            self.plan.dependencies["verification"] = []
            self.plan.dependencies["escalation_decision"] = {
                "action": "abstain",
                "trigger": "cancelled",
                "selected_action": "cancelled_by_user",
                "rejected_actions": [],
                "reason": "cancelled by user",
                "stop_reason": "cancelled_by_user",
            }
            return self.results

        verifier = Verifier()
        checker = ConfidenceChecker(mode=mode)
        validator = GraphValidator()
        plan_deps = self.plan.dependencies or {}
        controller = EscalationController(
            max_retries=self._max_escalation_rounds,
            max_cost_usd=self.budget.max_cost_usd,
            current_cost_usd=self.budget.cost_used_usd,
        )

        verification_results = []
        confidence: Dict[str, Any] = {}
        decision: Dict[str, Any] = {"action": "terminate", "stop_reason": "completed", "rejected_actions": []}
        validation_passed = False
        all_verifications_passed = False

        while True:
            active_results = {
                nid: res
                for nid, res in self.results.items()
                if nid not in self._superseded_model_ids
                and not (isinstance(res.output, dict) and res.output.get("simulated_low_confidence"))
            }
            # Fallback to full results if every node was a simulated draft prior to recovery
            eval_results = active_results if active_results else self.results

            if plan_deps.get("disable_verifier"):
                verification_results = []
            else:
                verification_results = verifier.verify(
                    task_type=task_type,
                    node_results=eval_results,
                    plan_dependencies=plan_deps,
                )

            for vr in verification_results:
                await self._emit(
                    EventType.VALIDATION_COMPLETED,
                    "completed" if vr.passed else "failed",
                    node_id=vr.node_id,
                    payload={
                        "checks": [c.name for c in vr.checks],
                        "all_passed": vr.passed,
                        "evidence": [e for e in vr.evidence],
                        "has_inconclusive": vr.has_inconclusive,
                        "unsupported_checks": vr.unsupported_checks,
                    },
                )

            any_active_failed = any(r.status == "failed" for r in eval_results.values())
            all_verifications_passed = all(vr.passed for vr in verification_results)
            validation_passed = (
                not any_active_failed and len(eval_results) > 0 and all_verifications_passed
            )

            sources = self._extract_sources(eval_results)
            plan_analysis = plan_deps.get("analysis") if isinstance(plan_deps.get("analysis"), dict) else {}
            confidence = checker.check(
                task_type=task_type,
                results={k: v.model_dump() for k, v in eval_results.items()},
                validation_passed=validation_passed,
                sources=sources,
                verification_results=verification_results,
                evidence_required=is_evidence_required(plan_analysis.get("evidence_required"), task_type),
                risk=str(plan_analysis.get("risk") or plan_deps.get("risk") or "low"),
            )

            # Record outcome & resolution of previous recovery round after re-verification
            if self._escalation_history and "resolved" not in self._escalation_history[-1]:
                failed_after = [
                    c.reason or c.name
                    for vr in verification_results
                    for c in vr.checks
                    if (not c.passed or c.status == "failed")
                ]
                self._escalation_history[-1]["resolved"] = bool(validation_passed)
                self._escalation_history[-1]["observed_result"] = (
                    "verification_passed"
                    if validation_passed
                    else f"unresolved ({', '.join(failed_after[:3]) or 'node/verification failed'})"
                )

            confidence["evidence"].extend(
                [
                    f"verification: {vr.node_id} checks={[c.name for c in vr.checks]} passed={vr.passed}"
                    for vr in verification_results
                ]
            )

            await self._emit(
                EventType.VALIDATION_COMPLETED,
                "completed" if validation_passed else "failed",
                payload={
                    "confidence_level": confidence["level"],
                    "confidence_score": confidence["score"],
                    "evidence": confidence["evidence"],
                    "passes_threshold": confidence["passes_threshold"],
                    "verification_results": [
                        {
                            "node_id": vr.node_id,
                            "passed": vr.passed,
                            "checks": [c.name for c in vr.checks],
                        }
                        for vr in verification_results
                    ],
                    **({"escalation_round": self._escalation_rounds} if self._escalation_rounds > 0 else {}),
                },
            )

            if self._cancelled:
                break

            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if self._aborted or elapsed_ms >= self.plan.timeout_ms:
                self._aborted = True
                decision = {
                    "action": "abstain",
                    "trigger": "timeout",
                    "selected_action": "abstain_global_timeout",
                    "rejected_actions": [{"action": "escalate", "reason": "global timeout reached before recovery"}],
                    "reason": f"global timeout ({self.plan.timeout_ms}ms) reached",
                    "additional_nodes": [],
                    "stop_reason": "global_timeout",
                }
                break

            if plan_deps.get("disable_adaptive_escalation"):
                decision = {
                    "action": "terminate",
                    "trigger": "fixed_workflow",
                    "selected_action": "terminate_fixed_workflow",
                    "rejected_actions": [],
                    "reason": "Fixed non-adaptive workflow terminates after single DAG pass without dynamic escalation.",
                    "additional_nodes": [],
                    "stop_reason": "completed",
                }
                break

            if self._budget_exhausted or any(
                r.status in ("skipped", "failed") and str(r.error or "").startswith("Budget limit")
                for r in eval_results.values()
            ):
                self._budget_exhausted = True
                decision = {
                    "action": "abstain",
                    "trigger": "budget",
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": [],
                    "reason": "execution halted cleanly due to budget limit",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
                break

            controller.current_cost_usd = self.budget.effective_cost_used_usd
            decision = controller.decide(
                confidence=confidence,
                results={k: v.model_dump() for k, v in eval_results.items()},
                plan=self.plan,
                task_type=task_type,
                verification_results=verification_results,
            )

            # Never terminate as completed when verification explicitly failed
            if decision["action"] == "terminate" and not all_verifications_passed:
                if controller.escalation_count < controller.max_retries and "escalate_stronger_model" not in controller.attempted_strategies:
                    allowed_tools = plan_deps.get("allowed_tools")
                    include_verifier = not allowed_tools or "verifier" in allowed_tools
                    eval_dicts = {k: v.model_dump() for k, v in eval_results.items()}
                    strong_comp = controller._strong_model_component(
                        self.plan,
                        allowed_tools=allowed_tools,
                        exclude_components=controller.attempted_components,
                    )
                    shares_model = bool(
                        strong_comp and controller._shares_underlying_model_id(self.plan, eval_dicts, strong_comp)
                    )
                    if strong_comp and not shares_model:
                        controller.escalation_count += 1
                        controller.attempted_strategies.add("escalate_stronger_model")
                        controller.attempted_components.add(strong_comp)
                        model_ids = [
                            n.node_id for n in self.plan.nodes
                            if n.component_type == "model" and n.node_id not in self._superseded_model_ids
                        ]
                        verif_dicts = [
                            {
                                "node_id": vr.node_id,
                                "task_type": vr.task_type,
                                "passed": vr.passed,
                                "checks": [
                                    {
                                        "name": c.name,
                                        "passed": c.passed,
                                        "status": c.status,
                                        "reason": c.reason,
                                    }
                                    for c in vr.checks
                                ],
                            }
                            for vr in verification_results
                        ]
                        recovery_feedback = controller.build_recovery_feedback(
                            round_num=controller.escalation_count,
                            trigger="verification_failed",
                            verif_dicts=verif_dicts,
                            results=eval_dicts,
                            confidence=confidence,
                            plan=self.plan,
                        )
                        evidence_required = is_evidence_required(
                            plan_deps.get("analysis", {}).get("evidence_required"),
                            task_type,
                        )
                        decision = {
                            "action": "escalate",
                            "trigger": "verification_failed",
                            "selected_action": "escalate_stronger_model",
                            "rejected_actions": [],
                            "reason": "verification failed — escalating for stronger synthesis & verification",
                            "additional_nodes": controller._build_stronger_and_verifier_nodes(
                                self.plan,
                                query=plan_deps.get("query", ""),
                                include_verifier=include_verifier,
                                strong_component=strong_comp,
                                source_node_ids=model_ids,
                                task_type=task_type,
                                evidence_required=evidence_required,
                                recovery_feedback=recovery_feedback,
                            ),
                            "superseded_node_ids": model_ids,
                            "stop_reason": "escalation_verification_failure",
                        }
                    else:
                        reject_reason = (
                            f"{strong_comp} shares underlying model ID with executed model"
                            if shares_model
                            else "no eligible stronger model available"
                        )
                        decision = {
                            "action": "abstain",
                            "trigger": "verification_failed",
                            "selected_action": "abstain_no_safe_path",
                            "rejected_actions": [{"action": "escalate_stronger_model", "reason": reject_reason}],
                            "reason": "verification failed and no eligible distinct stronger model remains",
                            "additional_nodes": [],
                            "stop_reason": (
                                "escalation_incomplete"
                                if self._escalation_rounds > 0
                                else "abstained_insufficient_evidence"
                            ),
                        }
                else:
                    decision = {
                        "action": "abstain",
                        "trigger": "verification_failed",
                        "selected_action": "abstain_max_escalations",
                        "rejected_actions": [{"action": "escalate", "reason": "max escalation rounds or strategy limit reached"}],
                        "reason": "verification failed after recovery limits were exhausted",
                        "additional_nodes": [],
                        "stop_reason": (
                            "escalation_incomplete"
                            if self._escalation_rounds > 0
                            else "max_escalations_reached"
                        ),
                    }

            if decision["action"] != "escalate" or not decision.get("additional_nodes"):
                break

            new_nodes: List[Node] = list(decision["additional_nodes"])
            rejected_actions = list(decision.get("rejected_actions") or [])

            # Enforce duplicate-node and duplicate-component+dependency protection
            existing_ids = {n.node_id for n in self.plan.nodes}
            existing_sigs = {(n.component, tuple(sorted(n.depends_on))) for n in self.plan.nodes}
            if any(n.node_id in existing_ids for n in new_nodes) or all(
                (n.component, tuple(sorted(n.depends_on))) in existing_sigs for n in new_nodes
            ):
                rejected_actions.append(
                    {"action": decision.get("selected_action", "escalate"), "reason": "duplicate recovery step prevented"}
                )
                any_active_failed = any(
                    r.status == "failed"
                    for nid, r in eval_results.items()
                    if nid not in self._superseded_model_ids
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "duplicate_prevented"),
                    "selected_action": "abstain_duplicate_prevented",
                    "rejected_actions": rejected_actions,
                    "reason": "prevented duplicate recovery action",
                    "additional_nodes": [],
                    "stop_reason": (
                        "escalation_incomplete"
                        if ((any_active_failed or not all_verifications_passed) and self._escalation_rounds > 0)
                        else "abstained_insufficient_evidence"
                    ),
                }
                break

            # Enforce remaining model_calls budget against ALL executed/reserved attempts
            add_models = sum(1 for n in new_nodes if n.component_type == "model")
            if (
                self.budget.model_attempts_used + self.budget.reserved_model_attempts + add_models
                > self.budget.max_model_calls
            ):
                rejected_actions.append(
                    {
                        "action": decision.get("selected_action", "escalate"),
                        "reason": (
                            f"max_model_calls reached ({self.budget.model_attempts_used} "
                            f"+ {add_models} > {self.budget.max_model_calls})"
                        ),
                    }
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "budget"),
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": rejected_actions,
                    "reason": "max_model_calls budget reached before escalation could run",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
                break

            # Enforce remaining token & strict unknown-cost budgets before adding recovery nodes
            if (
                self.budget.max_tokens is not None
                and self.budget.total_tokens_used >= self.budget.max_tokens
            ):
                rejected_actions.append(
                    {
                        "action": decision.get("selected_action", "escalate"),
                        "reason": f"max_tokens reached ({self.budget.total_tokens_used} >= {self.budget.max_tokens})",
                    }
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "budget"),
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": rejected_actions,
                    "reason": "max_tokens budget reached before escalation could run",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
                break

            if (
                add_models > 0
                and self.budget.strict_cost_budget
                and self.budget.unpriced_model_attempts >= 1
            ):
                rejected_actions.append(
                    {
                        "action": decision.get("selected_action", "escalate"),
                        "reason": "unknown model cost under strict max_cost_usd budget",
                    }
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "budget"),
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": rejected_actions,
                    "reason": "unknown model cost blocked recovery under strict max_cost_usd budget",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
                break

            # Enforce remaining cost budget (including $0.00 ceiling & conservative unpriced floors)
            est_add_cost = sum(self._estimate_node_cost(n)[0] for n in new_nodes)
            used_cost = self.budget.effective_cost_used_usd
            if (
                used_cost > (self.budget.max_cost_usd + 1e-9)
                or (
                    self.budget.max_cost_usd > 0
                    and used_cost >= (self.budget.max_cost_usd - 1e-9)
                )
                or (
                    est_add_cost > 0
                    and (used_cost + est_add_cost) > (self.budget.max_cost_usd + 1e-9)
                )
            ):
                rejected_actions.append(
                    {
                        "action": decision.get("selected_action", "escalate"),
                        "reason": f"remaining cost budget insufficient (${used_cost:.4f} + ${est_add_cost:.4f} > ${self.budget.max_cost_usd:.4f})",
                    }
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "budget"),
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": rejected_actions,
                    "reason": "remaining cost budget insufficient for recovery step",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
                break

            # Validate expanded DAG against hard node/depth/tool caps outside the LLM
            combined_nodes = list(self.plan.nodes) + new_nodes
            if len(combined_nodes) > validator.MAX_NODES:
                rejected_actions.append(
                    {
                        "action": decision.get("selected_action", "escalate"),
                        "reason": f"hard graph node cap reached ({len(combined_nodes)} > {validator.MAX_NODES})",
                    }
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "graph_bounds"),
                    "selected_action": "abstain_graph_bounds",
                    "rejected_actions": rejected_actions,
                    "reason": f"adding recovery nodes would exceed hard max_nodes limit ({validator.MAX_NODES})",
                    "additional_nodes": [],
                    "stop_reason": "graph_bounds_reached",
                }
                break

            try:
                candidate_plan = self.plan.model_copy(
                    update={"nodes": combined_nodes, "max_nodes": validator.MAX_NODES}
                )
                validator.validate(
                    candidate_plan,
                    allowed_tools=plan_deps.get("allowed_tools"),
                    max_cost_usd=plan_deps.get("max_cost_usd"),
                )
            except ValidationError as exc:
                rejected_actions.append(
                    {"action": decision.get("selected_action", "escalate"), "reason": str(exc)}
                )
                decision = {
                    "action": "abstain",
                    "trigger": decision.get("trigger", "validation"),
                    "selected_action": "abstain_policy_blocked",
                    "rejected_actions": rejected_actions,
                    "reason": f"recovery blocked by GraphValidator: {exc}",
                    "additional_nodes": [],
                    "stop_reason": "policy_blocked",
                }
                break

            # Commit bounded recovery round
            self._escalation_rounds += 1
            superseded_now = list(decision.get("superseded_node_ids") or [])
            has_replacement_model = any(n.component_type == "model" for n in new_nodes)
            has_replacement_retrieval = any(n.component_type == "retrieval" for n in new_nodes)
            has_replacement_verifier = any(n.component_type == "verifier" for n in new_nodes)
            if not superseded_now and has_replacement_model:
                superseded_now = [
                    n.node_id
                    for n in self.plan.nodes
                    if n.component_type == "model"
                    and self.results.get(n.node_id)
                    and self.results[n.node_id].status in ("completed", "failed")
                ]
            if has_replacement_retrieval:
                superseded_now.extend(
                    n.node_id
                    for n in self.plan.nodes
                    if n.component_type == "retrieval"
                    and n.node_id not in superseded_now
                )
            if has_replacement_verifier or has_replacement_model:
                superseded_now.extend(
                    n.node_id
                    for n in self.plan.nodes
                    if n.component_type == "verifier"
                    and n.node_id not in superseded_now
                )
            self._superseded_model_ids.update(superseded_now)

            round_record = {
                "round": self._escalation_rounds,
                "trigger": decision.get("trigger"),
                "triggering_failure": decision.get("failure_reason") or decision.get("trigger"),
                "failed_component_or_check": decision.get("failed_checks") or [],
                "selected_action": decision.get("selected_action"),
                "planned_action": decision["reason"],
                "reason": decision["reason"],
                "added_components": [n.component for n in new_nodes],
                "added_nodes": [n.node_id for n in new_nodes],
                "execution_performed": [f"{n.component}" for n in new_nodes],
                "superseded_nodes": superseded_now,
                "rejected_actions": rejected_actions,
                "remaining_budget_usd": round(max(0.0, self.budget.max_cost_usd - self.budget.effective_cost_used_usd), 6),
                "remaining_model_calls": max(0, self.budget.max_model_calls - self.budget.model_attempts_used),
            }
            self._escalation_history.append(round_record)
            await self._emit(
                EventType.ESCALATION_TRIGGERED,
                "triggered",
                payload=round_record,
            )

            self.plan.nodes.extend(new_nodes)
            self.plan.route.extend([n.component for n in new_nodes])
            self.plan.max_nodes = min(validator.MAX_NODES, max(self.plan.max_nodes, len(self.plan.nodes)))
            self._safe_save_plan()

            new_results = await self._execute_dag(new_nodes, existing_results=self.results)
            self.results.update(new_results)

            if self._cancelled:
                self._stop_reason = "cancelled_by_user"
                await self._emit(
                    EventType.RUN_CANCELLED,
                    "cancelled",
                    payload={"reason": "cancelled during recovery"},
                )
                self.plan.dependencies["verification"] = []
                self.plan.dependencies["escalation_decision"] = {
                    "action": "abstain",
                    "trigger": "cancelled",
                    "selected_action": "cancelled_by_user",
                    "rejected_actions": [],
                    "reason": "cancelled by user during recovery",
                    "stop_reason": "cancelled_by_user",
                }
                return self.results

        # Determine final stop reason cleanly
        active_final_results = {
            nid: r for nid, r in self.results.items() if nid not in self._superseded_model_ids
        }
        has_budget_skip = self._budget_exhausted or any(
            r.status in ("skipped", "failed") and str(r.error or "").startswith("Budget limit")
            for r in active_final_results.values()
        )
        if self._cancelled:
            self._stop_reason = "cancelled_by_user"
        elif self._aborted:
            self._stop_reason = "global_timeout"
        elif has_budget_skip:
            self._stop_reason = "budget_exhausted"
            if decision.get("action") != "abstain":
                decision = {
                    "action": "abstain",
                    "trigger": "budget",
                    "selected_action": "abstain_budget_exhausted",
                    "rejected_actions": decision.get("rejected_actions", []),
                    "reason": "execution stopped cleanly at budget limit",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }
            await self._emit(
                EventType.RUN_ABSTAINED,
                "abstained",
                payload={
                    "reason": decision.get("reason") or "budget exhausted",
                    "stop_reason": "budget_exhausted",
                    "rejected_actions": decision.get("rejected_actions", []),
                    "budget_consumption": self.budget.summary(
                        int((time.monotonic() - self._started) * 1000)
                    ),
                },
            )
        elif decision["action"] == "terminate":
            self._stop_reason = "completed_after_escalation" if self._escalation_rounds > 0 else "completed"
        elif decision["action"] == "abstain":
            self._stop_reason = decision["stop_reason"]
            if self._stop_reason != "escalation_incomplete":
                await self._emit(
                    EventType.RUN_ABSTAINED,
                    "abstained",
                    payload={
                        "reason": decision["reason"],
                        "stop_reason": self._stop_reason,
                        "rejected_actions": decision.get("rejected_actions", []),
                        "budget_consumption": self.budget.summary(
                            int((time.monotonic() - self._started) * 1000)
                        ),
                    },
                )
        elif decision["action"] == "escalate":
            self._stop_reason = "completed_after_escalation" if validation_passed else "escalation_incomplete"
        elif any(r.status == "failed" for r in active_final_results.values()):
            self._stop_reason = "node_failure"
        elif not self.results and not self.plan.nodes:
            self._stop_reason = "abstained_no_route"

        self.plan.dependencies["confidence"] = confidence
        self.plan.dependencies["verification"] = [
            {
                "node_id": vr.node_id,
                "task_type": vr.task_type,
                "passed": vr.passed,
                "checks": [c.name for c in vr.checks],
                "evidence": vr.evidence,
                "decision": "pass" if vr.passed else ("escalate" if self._escalation_rounds == 0 else "abstain"),
                "failed_checks": [c.reason or c.name for c in vr.checks if c.status == "failed" or not c.passed],
                "supported_claims": [c.name for c in vr.checks if c.status == "passed"],
                "inconclusive_checks": [c.name for c in vr.checks if c.status == "inconclusive"],
                "unsupported_checks": [c.name for c in vr.checks if c.status == "unsupported"],
            }
            for vr in verification_results
        ]
        self.plan.dependencies["escalation_decision"] = decision
        next_step_reasons: Dict[str, str] = {}
        for idx, n in enumerate(self.plan.nodes):
            res = self.results.get(n.node_id)
            if res and res.status == "cancelled":
                next_step_reasons[n.node_id] = "Run cancelled by user."
            elif res and res.status == "failed":
                next_step_reasons[n.node_id] = "Node failed; dependents skipped and recovery evaluated."
            elif n.component_type in ("retrieval", "multimodal"):
                next_step_reasons[n.node_id] = "Passed evidence/context downstream to synthesis."
            elif n.component == "verifier":
                next_step_reasons[n.node_id] = (
                    "Evidence check passed → run terminated."
                    if validation_passed
                    else "Evidence check flagged issues → recovery/abstention applied."
                )
            elif idx == len(self.plan.nodes) - 1:
                next_step_reasons[n.node_id] = f"Terminal step → {self._stop_reason.replace('_', ' ')}."
            else:
                next_step_reasons[n.node_id] = "Passed candidate output to downstream verification."
        self.plan.dependencies["next_step_reasons"] = next_step_reasons
        self._safe_save_plan()

        return self.results

    # -- receipt ----------------------------------------------------------

    def _compute_final_outcomes(
        self,
        *,
        active_results: Dict[str, NodeResult],
        executed_components: List[str],
        verification: List[Dict[str, Any]],
        citations: List[Dict[str, Any]],
        validation_status: str,
        uses_mock: bool,
        task_type: str,
        media_analyzed_live: bool,
        has_unsupported_multimodal: bool,
        has_simulated_multimodal: bool,
        has_inconclusive: bool,
        has_unsupported_grounding: bool,
        any_failed: bool,
    ) -> tuple[str, str, List[str]]:
        """Compute authoritative (verification_outcome, task_outcome, partial_evidence_reasons).

        Distinguishes honest gap disclosure and factual grounding from full task
        completion so partial evidence, missing mandatory verification, or demo
        placeholders never report ``verified_success``.
        """
        analysis = (self.plan.dependencies or {}).get("analysis") or {}
        mode = str((self.plan.dependencies or {}).get("mode") or "balanced")
        risk = str(analysis.get("risk") or "low")
        is_comparison = bool(analysis.get("is_comparison"))
        required_dimensions = list(analysis.get("required_dimensions") or [])
        target_entities = list(analysis.get("target_entities") or [])
        evidence_needed = is_evidence_required(analysis.get("evidence_required"), task_type)

        node_types = {n.node_id: n.component_type for n in self.plan.nodes}
        downstream_assessments: List[Dict[str, Any]] = []
        retrieval_assessments: List[Dict[str, Any]] = []
        for nid, r in active_results.items():
            if r.status == "completed" and isinstance(r.output, dict):
                ea = r.output.get("evidence_assessment")
                if isinstance(ea, dict):
                    if node_types.get(nid) in ("model", "verifier"):
                        downstream_assessments.append(ea)
                    else:
                        retrieval_assessments.append(ea)
        downstream_rel_checks = [
            chk
            for v in verification
            if node_types.get(v.get("node_id", "")) in ("model", "verifier")
            for chk in (v.get("evidence") or [])
            if isinstance(chk, dict) and chk.get("check") == "evidence_relevance"
        ]
        if downstream_assessments:
            active_assessments = downstream_assessments
        elif downstream_rel_checks:
            # Combined downstream evidence_relevance already evaluated merged passages across parallel branches
            active_assessments = []
        else:
            active_assessments = retrieval_assessments

        partial_reasons: List[str] = []
        for ea in active_assessments:
            q = str(ea.get("quality") or "")
            missing_dims = [str(d) for d in (ea.get("missing_dimensions") or []) if d]
            missing_ents = [str(e) for e in (ea.get("missing_entities") or []) if e]
            if missing_dims:
                partial_reasons.append(
                    f"Retrieved evidence did not cover required dimension(s): {', '.join(missing_dims)}."
                )
            elif q == "partial":
                partial_reasons.append("Retrieved evidence only partially covers the requested scope.")
            if len(target_entities) >= 2 and missing_ents and q != "sufficient":
                partial_reasons.append(
                    f"Retrieved evidence omitted target subject(s): {', '.join(missing_ents[:4])}."
                )
            if ea.get("freshness_stale"):
                partial_reasons.append("Retrieved evidence is older and current sources could not be confirmed.")

        for v in verification:
            for chk in v.get("evidence") or []:
                if not isinstance(chk, dict):
                    continue
                if chk.get("check") == "evidence_relevance":
                    if chk.get("status") == "insufficient_evidence" and evidence_needed:
                        partial_reasons.append("No relevant supporting evidence was attached.")
                    ev_data = chk.get("evidence") if isinstance(chk.get("evidence"), dict) else {}
                    if ev_data.get("quality") == "partial":
                        partial_reasons.append("Evidence relevance assessment reported partial coverage.")
                    if ev_data.get("missing_dimensions"):
                        partial_reasons.append(
                            f"Missing evidence coverage for: {', '.join(str(x) for x in ev_data['missing_dimensions'])}."
                        )

        partial_reasons = list(dict.fromkeys(partial_reasons))
        has_partial_evidence = bool(partial_reasons)
        has_empty_or_irrelevant = evidence_needed and (
            any(str(ea.get("quality") or "") in ("empty", "irrelevant") for ea in active_assessments)
            or (task_type in ("document_qa", "current_facts", "technical_diagnosis") and not citations)
        )

        verifier_planned = any(
            n.component_type == "verifier" or n.component == "verifier"
            for n in self.plan.nodes
        )
        verifier_required = (
            verifier_planned
            or mode == "high_assurance"
            or risk == "high"
            or (is_comparison and len(required_dimensions) >= 2 and mode != "fast")
        )
        verifier_executed = "verifier" in executed_components
        has_verif_failed = any(not v.get("passed", True) for v in verification)
        verification_missing = (
            (not verification and task_type != "arithmetic")
            or (verifier_required and not verifier_executed and task_type != "arithmetic")
        )
        has_unsupported_mock = any(
            isinstance(r.output, dict) and r.output.get("unsupported_mock_prompt") is True
            for r in active_results.values()
            if r.status == "completed"
        )

        if self._cancelled:
            verification_outcome = "cancelled"
        elif self._aborted:
            verification_outcome = "timeout"
        elif self._stop_reason == "unsupported_media":
            verification_outcome = "unsupported"
        elif validation_status == "abstained":
            verification_outcome = "abstained"
        elif any_failed or has_verif_failed:
            verification_outcome = "failed"
        elif (has_unsupported_multimodal or has_simulated_multimodal) and not citations:
            verification_outcome = "unsupported"
        elif uses_mock and task_type != "arithmetic":
            verification_outcome = "demo"
        elif verification and all(v.get("passed", False) for v in verification):
            if verification_missing:
                verification_outcome = "unverified"
            elif has_inconclusive or has_unsupported_multimodal or has_unsupported_grounding or has_partial_evidence:
                verification_outcome = "partially_verified"
            elif task_type == "arithmetic":
                verification_outcome = "verified"
            elif task_type in ("document_qa", "current_facts", "technical_diagnosis"):
                verification_outcome = "verified" if citations else "unsupported"
            elif media_analyzed_live:
                verification_outcome = "verified" if verifier_executed else "partially_verified"
            elif verifier_executed:
                verification_outcome = "verified"
            elif mode == "fast":
                verification_outcome = "partially_verified"
            else:
                verification_outcome = "unverified"
        else:
            verification_outcome = "unverified"

        if self._cancelled:
            task_outcome = "cancelled"
        elif self._aborted or self._stop_reason in ("budget_exhausted", "global_timeout"):
            task_outcome = "budget_exhausted"
        elif any_failed or self._stop_reason in (
            "computation_failed",
            "node_failure",
            "provider_auth_failed",
            "provider_unavailable",
            "provider_rate_limited",
            "provider_credits_exhausted",
        ):
            task_outcome = "execution_failed"
        elif has_verif_failed or validation_status == "failed":
            task_outcome = "verification_failed"
        elif validation_status == "abstained":
            task_outcome = "abstained"
        elif verification_missing:
            task_outcome = "success_without_required_verification"
        elif has_partial_evidence:
            task_outcome = "partial_success"
        elif has_empty_or_irrelevant:
            task_outcome = "partial_success"
        elif verification_outcome == "verified":
            task_outcome = "verified_success"
        elif verification_outcome == "demo":
            if has_unsupported_mock or not verifier_executed or (evidence_needed and not citations):
                task_outcome = "partial_success"
            else:
                task_outcome = "verified_success"
        elif verification_outcome == "partially_verified":
            task_outcome = "partial_success"
        else:
            task_outcome = "success_without_required_verification"

        return verification_outcome, task_outcome, partial_reasons

    def build_receipt(self, answer: Optional[str] = None) -> Receipt:
        total_cost = sum(
            (r.cost_usd or 0.0) for r in self.results.values() if r.cost_usd is not None
        )
        active_results = {
            nid: r for nid, r in self.results.items() if nid not in self._superseded_model_ids
        }
        any_failed = any(r.status == "failed" for r in active_results.values())
        confidence = self.plan.dependencies.get("confidence", {})
        escalation = self.plan.dependencies.get("escalation_decision", {})

        validation_status = (
            "failed" if any_failed else ("passed" if self.results else "skipped")
        )
        elapsed_ms = int((time.monotonic() - self._started) * 1000)

        if self._cancelled:
            validation_status = "cancelled"
        elif self._aborted:
            validation_status = "timeout"
        elif self._stop_reason.startswith("abstained") or self._stop_reason in (
            "budget_exhausted",
            "max_escalations_reached",
            "computation_failed",
            "graph_bounds_reached",
            "policy_blocked",
        ):
            validation_status = "abstained"
        elif self._stop_reason in (
            "provider_credits_exhausted",
            "provider_rate_limited",
            "provider_auth_failed",
            "provider_unavailable",
            "unsupported_media",
            "escalation_incomplete",
        ):
            validation_status = "failed"
        elif not self.results and not self.plan.nodes:
            validation_status = "abstained"

        route = [n.component for n in self.plan.nodes]
        executed_components = [
            n.component
            for n in self.plan.nodes
            if self.results.get(n.node_id) and self.results[n.node_id].status == "completed"
        ]
        model_calls = sum(
            1
            for n in self.plan.nodes
            if n.component_type == "model"
            and self.results.get(n.node_id)
            and self.results[n.node_id].status == "completed"
        )
        live_model_calls = sum(
            1
            for n in self.plan.nodes
            if n.component_type == "model"
            and self.results.get(n.node_id)
            and self.results[n.node_id].status == "completed"
            and self.results[n.node_id].provider != "mock"
        )
        simulated_model_calls = model_calls - live_model_calls
        tool_executions = sum(
            1
            for n in self.plan.nodes
            if n.component_type in ("calculator", "retrieval", "multimodal", "verifier")
            and self.results.get(n.node_id)
            and self.results[n.node_id].status == "completed"
        )
        uses_mock = simulated_model_calls > 0 or (
            live_model_calls == 0
            and any(
                r.provider == "mock"
                for r in self.results.values()
                if r.status == "completed"
            )
        )
        verification = self.plan.dependencies.get("verification", [])
        citations = self._extract_sources(self.results)

        media_analyzed_live = any(
            r.status == "completed"
            and r.provider == "gemini"
            and isinstance(r.output, dict)
            and r.output.get("semantic_media_analyzed") is True
            for r in self.results.values()
        )
        has_simulated_multimodal = any(
            r.status == "completed"
            and isinstance(r.output, dict)
            and r.output.get("simulated_multimodal") is True
            for r in self.results.values()
        )
        has_unsupported_multimodal = (
            any(
                isinstance(r.output, dict)
                and isinstance(r.output.get("multimodal_context"), dict)
                and r.output["multimodal_context"].get("semantic_vision_audio_supported") is False
                for r in self.results.values()
                if r.status == "completed"
            )
            and not media_analyzed_live
        )
        has_inconclusive = any(
            isinstance(chk, dict) and chk.get("status") == "inconclusive"
            for v in verification
            for chk in (v.get("evidence") or [])
        )
        has_unsupported_grounding = any(
            isinstance(chk, dict)
            and chk.get("status") == "unsupported"
            and chk.get("check") in ("document_grounding", "source_support")
            for v in verification
            for chk in (v.get("evidence") or [])
        )

        task_type = self.plan.dependencies.get("task_type", "general")
        verification_outcome, task_outcome, partial_evidence_reasons = self._compute_final_outcomes(
            active_results=active_results,
            executed_components=executed_components,
            verification=verification,
            citations=citations,
            validation_status=validation_status,
            uses_mock=uses_mock,
            task_type=task_type,
            media_analyzed_live=media_analyzed_live,
            has_unsupported_multimodal=has_unsupported_multimodal,
            has_simulated_multimodal=has_simulated_multimodal,
            has_inconclusive=has_inconclusive,
            has_unsupported_grounding=has_unsupported_grounding,
            any_failed=any_failed,
        )
        self.plan.dependencies["task_outcome"] = task_outcome

        # Cost basis aggregation across EVERY recorded attempt (retries + initial + escalated/verifier calls)
        total_cost = round(float(self.budget.cost_used_usd), 8)
        completed_model_unpriced = self.budget.unpriced_model_attempts > 0 or any(
            n.component_type == "model"
            and (r := self.results.get(n.node_id)) is not None
            and r.status == "completed"
            and (
                r.cost_usd is None
                or str(getattr(r.cost_basis, "value", r.cost_basis)) == "unavailable"
            )
            for n in self.plan.nodes
        )
        bases = {str(getattr(r.cost_basis, "value", r.cost_basis)) for r in self.results.values()}
        if completed_model_unpriced:
            cost_basis = "unavailable"
            receipt_cost_usd: Optional[float] = None
        elif "metered" in bases and bases == {"metered"}:
            cost_basis = "metered"
            receipt_cost_usd = round(total_cost, 6) if self.results else None
        elif self.budget._saw_estimated_cost or "estimated" in bases:
            cost_basis = "estimated"
            receipt_cost_usd = round(total_cost, 6) if self.results else None
        else:
            cost_basis = "unavailable"
            receipt_cost_usd = None

        limitations: List[str] = []
        if completed_model_unpriced:
            limitations.append(
                "Live model token pricing is not configured; total run USD cost is unavailable."
            )
        if verification_outcome == "demo":
            limitations.append("Executed in DEMO/MOCK mode — no external LLM inference was performed.")
        if has_simulated_multimodal:
            limitations.append("Simulated mock adapter cannot perform live semantic vision/audio analysis; structural metadata only.")
        if verification_outcome == "unverified":
            limitations.append("Schema check passed, but no independent factual verifier ran for this query.")
        if has_inconclusive:
            limitations.append("Cross-model wording differed without objective contradiction; semantic equivalence is inconclusive without an external judge.")
        if not citations and task_type in ("general", "current_facts") and not media_analyzed_live:
            limitations.append("Response synthesized without external live web search.")
        if cost_basis == "estimated":
            limitations.append("Costs are estimated from component tier pricing (demo/mock or configured rate estimate).")
        if self._escalation_rounds > 0:
            limitations.append(
                f"Triggered {self._escalation_rounds} bounded escalation round(s) to satisfy verification."
            )
        for reason in partial_evidence_reasons:
            if reason not in limitations:
                limitations.append(reason)
        if verification_outcome == "partially_verified" and not has_inconclusive and not partial_evidence_reasons:
            limitations.append(
                "Schema/media delivery checks passed cleanly without an independent factual verifier."
                if media_analyzed_live
                else "Fast mode skipped independent verifier; schema checks passed."
            )
        if not media_analyzed_live:
            for res in self.results.values():
                if isinstance(res.output, dict):
                    mm = res.output.get("multimodal_context")
                    if isinstance(mm, dict) and mm.get("unsupported_reason"):
                        reason = str(mm["unsupported_reason"])
                        if reason not in limitations:
                            limitations.append(reason)

        retrieval_queries = sum(
            1
            for n in self.plan.nodes
            if n.component_type == "retrieval"
            and (r := self.results.get(n.node_id)) is not None
            and r.status == "completed"
        )
        retrieved_source_ids = list(
            dict.fromkeys(str(c["source_id"]) for c in citations if isinstance(c, dict) and c.get("source_id"))
        )

        has_live_hf = any(
            r.provider == "huggingface" and r.status == "completed"
            for r in self.results.values()
        )
        has_live_gemini = any(
            r.provider == "gemini" and r.status == "completed"
            for r in self.results.values()
        )
        has_mock_llm = simulated_model_calls > 0
        has_det = any(r.provider == "deterministic" for r in self.results.values())
        if (has_live_gemini or has_live_hf) and has_mock_llm:
            latency_basis = "mixed"
        elif has_live_gemini or has_live_hf:
            latency_basis = "measured_live_provider"
        elif has_mock_llm or any(r.provider == "mock" for r in self.results.values()):
            latency_basis = "simulated_mock"
        else:
            latency_basis = "measured_local_deterministic"

        usage_summary: Dict[str, Any] = {
            "prompt_tokens": self.budget.prompt_tokens_used,
            "completion_tokens": self.budget.completion_tokens_used,
            "cached_tokens": self.budget.cached_tokens_used,
            "reasoning_tokens": self.budget.reasoning_tokens_used,
            "total_tokens": self.budget.total_tokens_used,
            "provider_reported_tokens": self.budget.provider_reported_tokens_used,
            "estimated_tokens": self.budget.estimated_tokens_used,
            "simulated_tokens": self.budget.simulated_tokens_used,
            "token_usage_basis": self.budget.token_usage_basis,
            "model_attempts": self.budget.model_attempts_used,
            "cost_estimate_usd": receipt_cost_usd,
            "actual_billed_cost_usd": None,
            "actual_billing_verified": False,
            "latency_basis": latency_basis,
            "retrieval_queries": retrieval_queries,
            "retrieved_source_ids": retrieved_source_ids,
            "component_executions": list(self.budget.execution_records),
        }
        if media_analyzed_live:
            usage_summary["media_analyzed"] = True
        resolved_answer = (
            None
            if validation_status == "abstained"
            else (answer if answer is not None else extract_clean_answer(self.plan, self.results))
        )

        models_used: List[str] = []
        for n in self.plan.nodes:
            r = self.results.get(n.node_id)
            if not r or r.status != "completed":
                continue
            m: Optional[str] = None
            if isinstance(r.output, dict) and r.output.get("model"):
                m = str(r.output["model"])
            elif n.component_type == "model":
                m = n.component
            if m and m not in models_used:
                models_used.append(m)

        if has_live_gemini and not has_mock_llm:
            execution_mode = "live_gemini_multimodal" if media_analyzed_live else "live_gemini"
        elif has_live_hf and not has_mock_llm:
            execution_mode = "live_hf"
        elif any(r.provider == "gemini" and r.status == "failed" for r in self.results.values()):
            execution_mode = "live_gemini_error"
        elif any(r.provider == "huggingface" and r.status == "failed" for r in self.results.values()):
            execution_mode = "live_hf_error"
        elif has_mock_llm or any(r.provider == "mock" for r in self.results.values()):
            execution_mode = "demo_mock"
        elif has_det:
            execution_mode = "deterministic"
        else:
            execution_mode = "demo_mock"

        # If a provider failed with actionable corrective_action, surface it cleanly in answer & limitations
        failed_provider_res = next(
            (
                r
                for r in active_results.values()
                if r.status == "failed"
                and isinstance(r.output, dict)
                and r.output.get("provider_error")
            ),
            None,
        )
        if failed_provider_res is not None and not answer:
            err_msg = failed_provider_res.error or "Provider inference failed."
            action = failed_provider_res.output.get("corrective_action")
            resolved_answer = (
                f"**Provider Error:** {err_msg}\n\n**Corrective Action:** {action}"
                if action
                else f"**Provider Error:** {err_msg}"
            )
            if action and action not in limitations:
                limitations.append(str(action))

        return Receipt(
            run_id=self.run.run_id,
            route=route,
            executed_components=executed_components,
            models_used=models_used,
            execution_mode=execution_mode,
            elapsed_ms=elapsed_ms,
            cost_usd=receipt_cost_usd,
            cost_basis=cost_basis,  # type: ignore[arg-type]
            model_calls=model_calls,
            live_model_calls=live_model_calls,
            simulated_model_calls=simulated_model_calls,
            tool_executions=tool_executions,
            retry_count=self._retry_count,
            validation_status=validation_status,
            verification_outcome=verification_outcome,
            stop_reason=self._stop_reason,
            answer=resolved_answer,
            citations=citations,
            limitations=limitations,
            usage_summary=usage_summary,
            budget_consumption=self.budget.summary(elapsed_ms),
            escalation_history=self._escalation_history,
            node_results=self.results,
            evidence=[
                {
                    "confidence_level": confidence.get("level"),
                    "confidence_score": confidence.get("score"),
                    "confidence_calibrated": confidence.get("calibrated", False),
                    "confidence_score_definition": confidence.get("score_definition"),
                    "confidence_dimensions": confidence.get("dimensions", {}),
                    "confidence_evidence": confidence.get("evidence", []),
                    "escalation_action": escalation.get("action"),
                    "escalation_reason": escalation.get("reason"),
                    "escalation_rounds": self._escalation_rounds,
                    "escalation_triggers": [
                        h.get("trigger") for h in self._escalation_history if h.get("trigger")
                    ],
                    "planned_route": (self.plan.dependencies or {}).get("planned_route", route),
                    "executed_components": executed_components,
                    "stop_reason": self._stop_reason,
                    "task_outcome": task_outcome,
                    "partial_evidence_reasons": partial_evidence_reasons,
                    "verification": verification,
                }
            ],
        )


async def run_plan(run: Run, plan: Plan, store=None) -> Dict[str, NodeResult]:
    """Convenience: execute a plan and return results."""
    executor = BoundedExecutor(run, plan, store=store)
    return await executor.execute()

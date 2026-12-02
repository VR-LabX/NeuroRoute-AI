"""Bounded DAG executor with budget controller, cancellation, confidence check, and escalation (Stages 4-6)."""

import asyncio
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
)
from api.app.adapters.base import AdapterResult, registry as adapter_registry
from api.app.budget import BudgetController
from api.app.confidence import ConfidenceChecker
from api.app.escalation import EscalationController
from api.app.events import event_bus
from api.app.tools.calculator import run_calculator
from api.app.verification import Verifier


class ExecutionError(Exception):
    pass


def extract_clean_answer(
    plan: Plan, results: Dict[str, NodeResult]
) -> Optional[str]:
    """Select the final human-readable answer from terminal completed nodes."""
    for node in reversed(plan.nodes):
        res = results.get(node.node_id)
        if not res or res.status != "completed" or not res.output:
            continue
        out = res.output
        if isinstance(out, dict):
            if "result" in out:
                return str(out["result"])
            if "text" in out and out["text"]:
                return str(out["text"])
        return str(out)

    for res in results.values():
        if res.status == "completed" and res.output:
            out = res.output
            if isinstance(out, dict):
                if "result" in out:
                    return str(out["result"])
                if "text" in out:
                    return str(out["text"])
            return str(out)
    return None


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
        self._max_escalation_rounds = plan.max_retries or 2
        self._retry_count = 0
        self._escalation_history: List[Dict[str, Any]] = []

        deps = plan.dependencies or {}
        max_cost = deps.get("max_cost_usd")
        max_calls = deps.get("max_model_calls") or plan.max_model_calls or 5
        max_tokens = deps.get("max_tokens")
        self.budget = BudgetController(
            max_cost_usd=float(max_cost) if max_cost is not None else 1.00,
            max_model_calls=int(max_calls),
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            timeout_ms=plan.timeout_ms,
        )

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
        event = Event(
            run_id=self.run.run_id,
            node_id=node_id,
            event_type=event_type,
            status=status,
            payload=payload,
        )
        await event_bus.publish(event)
        if self.store:
            self.store.save_event(event)

    # -- upstream data propagation ---------------------------------------

    def _enrich_node_input(
        self, node: Node, prior_results: Dict[str, NodeResult]
    ) -> Dict[str, Any]:
        """Inject upstream passages, sources, multimodal context, and candidate answers."""
        enriched = dict(node.input)
        passages: List[Dict[str, Any]] = list(enriched.get("passages") or [])
        sources: List[Dict[str, Any]] = list(enriched.get("sources") or [])
        multimodal_ctx = enriched.get("multimodal_context")
        candidate_answer = enriched.get("candidate_answer")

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

        if passages:
            enriched["passages"] = passages
        if sources:
            enriched["sources"] = sources
        if multimodal_ctx is not None:
            enriched["multimodal_context"] = multimodal_ctx
        if candidate_answer is not None:
            enriched["candidate_answer"] = candidate_answer

        return enriched

    # -- node execution ---------------------------------------------------

    async def _run_node(
        self, node: Node, prior_results: Dict[str, NodeResult]
    ) -> NodeResult:
        if self._cancelled:
            cancelled = NodeResult(
                node_id=node.node_id,
                status="cancelled",
                error="Run cancelled before node start",
                duration_ms=0,
            )
            if self.store:
                self.store.save_node_result(self.run.run_id, cancelled)
            return cancelled

        elapsed_ms = int((time.monotonic() - self._started) * 1000)
        violation = self.budget.check_before_node(node.component_type, elapsed_ms)
        if violation is not None:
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
            if self.store:
                self.store.save_node_result(self.run.run_id, failed)
            return failed

        await self._emit(
            EventType.NODE_STARTED,
            "running",
            node.node_id,
            {"component": node.component, "component_type": node.component_type},
        )

        last_error: Optional[str] = None
        for attempt in range(node.max_retries + 1):
            if self._cancelled:
                cancelled = NodeResult(
                    node_id=node.node_id,
                    status="cancelled",
                    error="Run cancelled",
                    duration_ms=0,
                )
                if self.store:
                    self.store.save_node_result(self.run.run_id, cancelled)
                return cancelled

            try:
                result = await asyncio.wait_for(
                    self._execute_once(node, prior_results),
                    timeout=node.timeout_ms / 1000.0,
                )
                self.budget.record(node.component_type, result)
                if result.status == "failed":
                    last_error = result.error or "component execution failed"
                    is_retryable = (
                        isinstance(result.output, dict)
                        and result.output.get("retryable", True) is not False
                    )
                    await self._emit(
                        EventType.NODE_FAILED,
                        "retrying" if (is_retryable and attempt < node.max_retries) else "failed",
                        node.node_id,
                        {"error": last_error, "attempt": attempt + 1, "provider": result.provider},
                    )
                    if not is_retryable or attempt >= node.max_retries:
                        if self.store:
                            self.store.save_node_result(self.run.run_id, result)
                        return result
                    self._retry_count += 1
                    continue
                await self._emit(
                    EventType.NODE_COMPLETED,
                    "completed",
                    node.node_id,
                    {
                        "component": node.component,
                        "component_type": node.component_type,
                        "model": result.output.get("model") if isinstance(result.output, dict) else None,
                        "depends_on": node.depends_on,
                        "duration_ms": result.duration_ms,
                        "attempt": attempt + 1,
                        "retries": attempt,
                        "cost_usd": result.cost_usd,
                        "provider": result.provider,
                    },
                )
                if self.store:
                    self.store.save_node_result(self.run.run_id, result)
                return result
            except asyncio.CancelledError:
                cancelled = NodeResult(
                    node_id=node.node_id,
                    status="cancelled",
                    error="Run cancelled",
                    duration_ms=0,
                )
                if self.store:
                    self.store.save_node_result(self.run.run_id, cancelled)
                return cancelled
            except asyncio.TimeoutError:
                last_error = f"node timed out after {node.timeout_ms}ms"
                if attempt < node.max_retries:
                    self._retry_count += 1
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying" if attempt < node.max_retries else "failed",
                    node.node_id,
                    {"error": last_error, "attempt": attempt + 1},
                )
            except Exception as exc:  # noqa: BLE001 — boundary
                last_error = str(exc)
                if attempt < node.max_retries:
                    self._retry_count += 1
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying" if attempt < node.max_retries else "failed",
                    node.node_id,
                    {"error": last_error, "attempt": attempt + 1},
                )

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
        if self.store:
            self.store.save_node_result(self.run.run_id, failed)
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

        model_config = {"model": comp, "tier": adapter.tier}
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

        while ready or running:
            if self._cancelled:
                for task in running.values():
                    task.cancel()
                for nid in list(ready) + list(running.keys()):
                    if nid not in results:
                        results[nid] = NodeResult(
                            node_id=nid, status="cancelled", error="Run cancelled"
                        )
                        if self.store:
                            self.store.save_node_result(self.run.run_id, results[nid])
                break

            if self._aborted:
                break

            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if elapsed_ms >= self.plan.timeout_ms:
                self._stop_reason = "global_timeout"
                self._aborted = True
                for task in running.values():
                    task.cancel()
                break

            while ready:
                nid = ready.pop(0)
                task = asyncio.create_task(self._run_node(node_map[nid], results))
                running[nid] = task

            if not running:
                break

            cancel_wait = asyncio.create_task(self._cancel_event.wait())
            done, _ = await asyncio.wait(
                list(running.values()) + [cancel_wait],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_wait in done:
                continue
            cancel_wait.cancel()

            for task in done:
                nid = next((k for k, v in running.items() if v is task), None)
                if nid is None:
                    continue
                result = await task
                results[nid] = result
                del running[nid]

                if result.status in ("failed", "skipped"):
                    for dep_nid in dependents.get(nid, []):
                        if dep_nid not in results and dep_nid not in running:
                            skipped = NodeResult(
                                node_id=dep_nid,
                                status="skipped",
                                error=f"Dependency {nid} failed",
                            )
                            results[dep_nid] = skipped
                            await self._emit(
                                EventType.NODE_FAILED,
                                "skipped",
                                dep_nid,
                                {"reason": f"dependency {nid} failed"},
                            )
                            ready = [r for r in ready if r != dep_nid]
                            for dd in dependents.get(dep_nid, []):
                                in_degree[dd] -= 1
                                if in_degree[dd] == 0:
                                    ready.append(dd)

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
        for r in results.values():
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
            raise ExecutionError(
                f"Plan has {len(self.plan.nodes)} nodes > max_nodes {self.plan.max_nodes}"
            )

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
                "reason": "cancelled by user",
                "stop_reason": "cancelled_by_user",
            }
            return self.results

        verifier = Verifier()
        plan_deps = self.plan.dependencies or {}
        verification_results = verifier.verify(
            task_type=task_type,
            node_results=self.results,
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
                },
            )

        any_failed = any(r.status == "failed" for r in self.results.values())
        all_verifications_passed = all(vr.passed for vr in verification_results)
        validation_passed = not any_failed and len(self.results) > 0 and all_verifications_passed

        sources = self._extract_sources(self.results)

        checker = ConfidenceChecker(mode=mode)
        confidence = checker.check(
            task_type=task_type,
            results={k: v.model_dump() for k, v in self.results.items()},
            validation_passed=validation_passed,
            sources=sources,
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
            },
        )

        # Stage 6: Escalation / Termination
        current_cost = self.budget.cost_used_usd
        controller = EscalationController(
            max_retries=self._max_escalation_rounds,
            max_cost_usd=self.budget.max_cost_usd,
            current_cost_usd=current_cost,
        )

        decision = controller.decide(
            confidence=confidence,
            results={k: v.model_dump() for k, v in self.results.items()},
            plan=self.plan,
            task_type=task_type,
        )

        if decision["action"] == "terminate" and not all_verifications_passed:
            controller.escalation_count += 1
            allowed_tools = plan_deps.get("allowed_tools")
            include_verifier = not allowed_tools or "verifier" in allowed_tools
            decision = {
                "action": "escalate",
                "reason": "verification failed — escalating for stronger synthesis & verification",
                "additional_nodes": controller._build_stronger_and_verifier_nodes(
                    self.plan,
                    query=plan_deps.get("query", ""),
                    include_verifier=include_verifier,
                ),
                "stop_reason": "escalation_verification_failure",
            }

        # Enforce remaining model_calls budget before escalating
        if decision["action"] == "escalate" and decision["additional_nodes"]:
            add_models = sum(1 for n in decision["additional_nodes"] if n.component_type == "model")
            if self.budget.model_calls_used + add_models > self.budget.max_model_calls:
                decision = {
                    "action": "abstain",
                    "reason": "max_model_calls budget reached before escalation could run",
                    "additional_nodes": [],
                    "stop_reason": "budget_exhausted",
                }

        if decision["action"] == "escalate" and decision["additional_nodes"]:
            self._escalation_rounds += 1
            self._escalation_history.append(
                {
                    "round": self._escalation_rounds,
                    "reason": decision["reason"],
                    "added_components": [n.component for n in decision["additional_nodes"]],
                    "added_nodes": [n.node_id for n in decision["additional_nodes"]],
                }
            )
            await self._emit(
                EventType.ESCALATION_TRIGGERED,
                "triggered",
                payload={
                    "reason": decision["reason"],
                    "round": self._escalation_rounds,
                    "added_nodes": [n.node_id for n in decision["additional_nodes"]],
                    "added_components": [n.component for n in decision["additional_nodes"]],
                },
            )

            new_nodes = decision["additional_nodes"]
            has_replacement_model = any(n.component_type == "model" for n in new_nodes)
            superseded_model_ids = (
                {
                    n.node_id
                    for n in self.plan.nodes
                    if n.component_type == "model"
                    and self.results.get(n.node_id)
                    and self.results[n.node_id].status == "completed"
                }
                if has_replacement_model
                else set()
            )
            self.plan.nodes.extend(new_nodes)
            self.plan.route.extend([n.component for n in new_nodes])
            self.plan.max_nodes = min(
                self.plan.max_nodes + len(new_nodes), self.plan.max_nodes * 2
            )
            if self.store:
                self.store.save_plan(self.run.run_id, self.plan)

            new_results = await self._execute_dag(new_nodes, existing_results=self.results)
            self.results.update(new_results)

            verification_results = verifier.verify(
                task_type=task_type,
                node_results={
                    nid: res
                    for nid, res in self.results.items()
                    if nid not in superseded_model_ids
                    and not (isinstance(res.output, dict) and res.output.get("simulated_low_confidence"))
                },
                plan_dependencies=plan_deps,
            )
            all_verifications_passed = all(vr.passed for vr in verification_results)
            any_failed = any(r.status == "failed" for r in self.results.values())
            validation_passed = (
                not any_failed and len(self.results) > 0 and all_verifications_passed
            )

            sources = self._extract_sources(self.results)
            confidence = checker.check(
                task_type=task_type,
                results={k: v.model_dump() for k, v in self.results.items()},
                validation_passed=validation_passed,
                sources=sources,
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
                    "escalation_round": self._escalation_rounds,
                },
            )

        # Determine final stop reason
        if self._cancelled:
            self._stop_reason = "cancelled_by_user"
        elif self._aborted:
            self._stop_reason = "global_timeout"
        elif decision["action"] == "abstain":
            self._stop_reason = decision["stop_reason"]
            await self._emit(
                EventType.RUN_ABSTAINED,
                "abstained",
                payload={"reason": decision["reason"], "stop_reason": self._stop_reason},
            )
        elif decision["action"] == "terminate":
            self._stop_reason = "completed"
        elif decision["action"] == "escalate":
            self._stop_reason = "completed_after_escalation" if validation_passed else "escalation_incomplete"
        elif any(r.status == "failed" for r in self.results.values()):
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
                "failed_checks": [c.reason or c.name for c in vr.checks if not c.passed],
                "supported_claims": [c.name for c in vr.checks if c.passed],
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
        if self.store:
            self.store.save_plan(self.run.run_id, self.plan)

        return self.results

    # -- receipt ----------------------------------------------------------

    def build_receipt(self, answer: Optional[str] = None) -> Receipt:
        total_cost = sum(
            (r.cost_usd or 0.0) for r in self.results.values() if r.cost_usd is not None
        )
        any_failed = any(r.status == "failed" for r in self.results.values())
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
        ):
            validation_status = "abstained"
        elif self._stop_reason in (
            "provider_credits_exhausted",
            "provider_rate_limited",
            "provider_auth_failed",
            "provider_unavailable",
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

        has_unsupported_multimodal = any(
            isinstance(r.output, dict)
            and isinstance(r.output.get("multimodal_context"), dict)
            and r.output["multimodal_context"].get("semantic_vision_audio_supported") is False
            for r in self.results.values()
            if r.status == "completed"
        )

        # Distinct verification outcome classification (§5)
        task_type = self.plan.dependencies.get("task_type", "general")
        if self._cancelled:
            verification_outcome = "cancelled"
        elif self._aborted:
            verification_outcome = "timeout"
        elif validation_status == "abstained":
            verification_outcome = "abstained"
        elif any_failed or (verification and any(not v.get("passed", True) for v in verification)):
            verification_outcome = "failed"
        elif has_unsupported_multimodal and not citations:
            verification_outcome = "unsupported"
        elif uses_mock and task_type != "arithmetic":
            # Mock execution never claims real model inference or independent verification
            verification_outcome = "demo"
        elif verification and all(v.get("passed", False) for v in verification):
            if task_type == "arithmetic":
                verification_outcome = "verified"
            elif task_type in ("document_qa", "current_facts", "technical_diagnosis"):
                verification_outcome = "verified" if citations else "unsupported"
            elif "verifier" in executed_components:
                verification_outcome = "verified"
            elif self.plan.dependencies.get("mode") == "fast":
                verification_outcome = "partially_verified"
            else:
                # General open-ended LLM answer with schema check only -> unverified
                verification_outcome = "unverified"
        else:
            verification_outcome = "unverified"

        # Cost basis aggregation
        bases = {str(getattr(r.cost_basis, "value", r.cost_basis)) for r in self.results.values()}
        if "metered" in bases and bases == {"metered"}:
            cost_basis = "metered"
        elif "estimated" in bases:
            cost_basis = "estimated"
        else:
            cost_basis = "unavailable"

        limitations: List[str] = []
        if verification_outcome == "demo":
            limitations.append("Executed in DEMO/MOCK mode — no external LLM inference was performed.")
        if verification_outcome == "unverified":
            limitations.append("Schema check passed, but no independent factual verifier ran for this query.")
        if not citations and task_type in ("general", "current_facts"):
            limitations.append("Response synthesized without external live web search.")
        if cost_basis == "estimated":
            limitations.append("Costs are estimated from component tier pricing (demo/mock mode).")
        if self._escalation_rounds > 0:
            limitations.append(
                f"Triggered {self._escalation_rounds} bounded escalation round(s) to satisfy verification."
            )
        if verification_outcome == "partially_verified":
            limitations.append("Fast mode skipped independent verifier; schema checks passed.")
        for res in self.results.values():
            if isinstance(res.output, dict):
                mm = res.output.get("multimodal_context")
                if isinstance(mm, dict) and mm.get("unsupported_reason"):
                    reason = str(mm["unsupported_reason"])
                    if reason not in limitations:
                        limitations.append(reason)

        usage_summary = {
            "prompt_tokens": self.budget.prompt_tokens_used,
            "completion_tokens": self.budget.completion_tokens_used,
            "total_tokens": self.budget.total_tokens_used,
        }
        resolved_answer = answer if answer is not None else extract_clean_answer(self.plan, self.results)

        models_used: List[str] = []
        for n in self.plan.nodes:
            r = self.results.get(n.node_id)
            if r and isinstance(r.output, dict) and r.output.get("model"):
                m = str(r.output["model"])
                if m not in models_used:
                    models_used.append(m)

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
        if has_live_gemini and not has_mock_llm:
            execution_mode = "live_gemini"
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
                for r in self.results.values()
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
            cost_usd=round(total_cost, 6) if self.results else None,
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
                    "confidence_score_definition": confidence.get("score_definition"),
                    "confidence_evidence": confidence.get("evidence", []),
                    "escalation_action": escalation.get("action"),
                    "escalation_reason": escalation.get("reason"),
                    "escalation_rounds": self._escalation_rounds,
                    "verification": verification,
                }
            ],
        )


async def run_plan(run: Run, plan: Plan, store=None) -> Dict[str, NodeResult]:
    """Convenience: execute a plan and return results."""
    executor = BoundedExecutor(run, plan, store=store)
    return await executor.execute()

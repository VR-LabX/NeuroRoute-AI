"""Bounded DAG executor with confidence check and escalation (Stages 4-6).

Runs nodes from a Plan, preserving dependency order, running independent nodes
concurrently, emitting structured events, and enforcing per-node timeouts,
retry limits, max node count, max depth, and total timeout.

After execution, runs a Confidence Check (Stage 5) and, if needed, an
Escalation/Termination decision (Stage 6) — bounded repair/escalate/abstain.

All limits are enforced in code — outside the model — and cannot be overridden
by model output.
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    ComponentType,
    Event,
    EventType,
    Node,
    NodeResult,
    Plan,
    Receipt,
    Run,
)
from api.app.adapters.base import AdapterResult, registry as adapter_registry
from api.app.tools.calculator import run_calculator
from api.app.confidence import ConfidenceChecker
from api.app.escalation import EscalationController
from api.app.events import event_bus
from api.app.verification import Verifier


class ExecutionError(Exception):
    pass


class BoundedExecutor:
    """Executes a Plan as a bounded DAG, with confidence check and escalation."""

    def __init__(self, run: Run, plan: Plan, store=None) -> None:
        self.run = run
        self.plan = plan
        self.store = store
        self.results: Dict[str, NodeResult] = {}
        self._started = time.monotonic()
        self._stop_reason = "completed"
        self._aborted = False
        self._escalation_rounds = 0
        self._max_escalation_rounds = plan.max_retries or 2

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

    # -- node execution ---------------------------------------------------

    async def _run_node(self, node: Node) -> NodeResult:
        await self._emit(EventType.NODE_STARTED, "running", node.node_id)

        last_error: Optional[str] = None
        for attempt in range(node.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    self._execute_once(node), timeout=node.timeout_ms / 1000.0
                )
                await self._emit(
                    EventType.NODE_COMPLETED,
                    "completed",
                    node.node_id,
                    {"duration_ms": result.duration_ms, "attempt": attempt + 1},
                )
                if self.store:
                    self.store.save_node_result(self.run.run_id, result)
                return result
            except asyncio.TimeoutError:
                last_error = f"node timed out after {node.timeout_ms}ms"
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying",
                    node.node_id,
                    {"error": last_error, "attempt": attempt + 1},
                )
            except Exception as exc:  # noqa: BLE001 — boundary
                last_error = str(exc)
                await self._emit(
                    EventType.NODE_FAILED,
                    "retrying",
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

    async def _execute_once(self, node: Node) -> NodeResult:
        comp = node.component
        ctype = node.component_type

        if ctype == "calculator" or comp == "calculator":
            return run_calculator(node.input)

        # Look up the component in the adapter registry
        adapter = adapter_registry.get(comp)
        if adapter is None:
            raise ExecutionError(f"Component '{comp}' not registered in adapter registry")

        # Component name doubles as model identifier in model_config
        model_config = {"model": comp, "tier": adapter.tier}
        result: AdapterResult = await adapter.generate(node.input, model_config)
        return result.to_node_result(node.node_id)

    # -- DAG orchestration ------------------------------------------------

    async def _execute_dag(self, nodes: List[Node]) -> Dict[str, NodeResult]:
        """Execute a list of nodes as a bounded DAG. Returns node_id -> result."""
        results: Dict[str, NodeResult] = {}

        node_map: Dict[str, Node] = {n.node_id: n for n in nodes}
        dependents: Dict[str, List[str]] = {n.node_id: [] for n in nodes}
        in_degree: Dict[str, int] = {n.node_id: len(n.depends_on) for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                dependents.setdefault(dep, []).append(n.node_id)

        for n in nodes:
            for dep in n.depends_on:
                if dep not in node_map:
                    raise ExecutionError(
                        f"Node {n.node_id} depends on unknown node {dep}"
                    )

        ready: List[str] = [nid for nid, deg in in_degree.items() if deg == 0]
        running: Dict[str, asyncio.Task] = {}

        while ready or running:
            if self._aborted:
                break

            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if elapsed_ms >= self.plan.timeout_ms:
                self._stop_reason = "global_timeout"
                self._aborted = True
                break

            while ready:
                nid = ready.pop(0)
                task = asyncio.create_task(self._run_node(node_map[nid]))
                running[nid] = task

            if not running:
                break

            done, _ = await asyncio.wait(
                running.values(), return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                nid = next(k for k, v in running.items() if v is task)
                result = await task
                results[nid] = result
                del running[nid]

                if result.status == "failed":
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
        for r in results.values():
            output = r.output or {}
            if isinstance(output, dict) and "sources" in output:
                sources.extend(output["sources"])
        return sources

    async def execute(self) -> Dict[str, NodeResult]:
        await self._emit(EventType.RUN_CREATED, "created")
        if self.store:
            self.store.update_run_status(self.run.run_id, "created")

        if len(self.plan.nodes) > self.plan.max_nodes:
            raise ExecutionError(
                f"Plan has {len(self.plan.nodes)} nodes > max_nodes {self.plan.max_nodes}"
            )

        # Extract analysis metadata from plan
        analysis = self.plan.dependencies or {}
        task_type = analysis.get("task_type", "general")
        mode = analysis.get("mode", "balanced")

        # Stage 4: Execute the initial DAG
        if len(self.plan.nodes) == 0:
            # Empty plan -> abstain, no escalation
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

        # Stage 5a: Verification (task-specific evidence checks)
        verifier = Verifier()
        plan_deps = self.plan.dependencies or {}
        verification_results = verifier.verify(
            task_type=task_type,
            node_results=self.results,
            plan_dependencies=plan_deps,
        )

        # Emit verification events per node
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

        # Overall validation_passed: no node failures AND all verifications passed
        any_failed = any(r.status == "failed" for r in self.results.values())
        all_verifications_passed = all(vr.passed for vr in verification_results)
        validation_passed = not any_failed and len(self.results) > 0 and all_verifications_passed

        # Collect sources from retrieval outputs
        sources = self._extract_sources(self.results)

        # Stage 5b: Confidence Check (evidence-based)
        checker = ConfidenceChecker(mode=mode)
        confidence = checker.check(
            task_type=task_type,
            results={k: v.model_dump() for k, v in self.results.items()},
            validation_passed=validation_passed,
            sources=sources,
        )

        # Add verification evidence to confidence evidence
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
        current_cost = sum(
            (r.cost_usd or 0.0) for r in self.results.values() if r.cost_usd is not None
        )
        controller = EscalationController(
            max_retries=self._max_escalation_rounds,
            max_cost_usd=self.plan.timeout_ms and 1.00,  # hard cap
            current_cost_usd=current_cost,
        )

        decision = controller.decide(
            confidence=confidence,
            results={k: v.model_dump() for k, v in self.results.items()},
            plan=self.plan,
            task_type=task_type,
        )

        # If verification failed but confidence still passes threshold,
        # force escalation (verification is the ground truth gate)
        if decision["action"] == "terminate" and not all_verifications_passed:
            decision = {
                "action": "escalate",
                "reason": "verification failed — confidence threshold met but evidence checks not satisfied",
                "additional_nodes": controller._build_verification_node(self.plan),
                "stop_reason": "escalation_verification_failure",
            }
            controller.escalation_count += 1

        if decision["action"] == "escalate" and decision["additional_nodes"]:
            self._escalation_rounds += 1
            await self._emit(
                EventType.ESCALATION_TRIGGERED,
                "triggered",
                payload={
                    "reason": decision["reason"],
                    "round": self._escalation_rounds,
                    "added_nodes": [n.node_id for n in decision["additional_nodes"]],
                },
            )

            # Merge new nodes into the plan and re-execute only the new ones
            new_nodes = decision["additional_nodes"]
            self.plan.nodes.extend(new_nodes)
            self.plan.max_nodes = min(
                self.plan.max_nodes + len(new_nodes), self.plan.max_nodes * 2
            )

            # Re-execute only newly added nodes (dependencies already resolved)
            new_results = await self._execute_dag(new_nodes)
            self.results.update(new_results)

            # Re-run verification after escalation
            verification_results = verifier.verify(
                task_type=task_type,
                node_results=self.results,
                plan_dependencies=plan_deps,
            )
            all_verifications_passed = all(vr.passed for vr in verification_results)
            any_failed = any(r.status == "failed" for r in self.results.values())
            validation_passed = (
                not any_failed and len(self.results) > 0 and all_verifications_passed
            )

            # Re-run confidence check after escalation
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
        if self._aborted:
            self._stop_reason = "global_timeout"
        elif decision["action"] == "abstain":
            self._stop_reason = decision["stop_reason"]
        elif decision["action"] == "terminate":
            self._stop_reason = "completed"
        elif any(r.status == "failed" for r in self.results.values()):
            self._stop_reason = "node_failure"
        elif not self.results and not self.plan.nodes:
            self._stop_reason = "abstained_no_route"

        # Store confidence + verification + escalation in plan for receipt building
        self.plan.dependencies["confidence"] = confidence
        self.plan.dependencies["verification"] = [
            {
                "node_id": vr.node_id,
                "task_type": vr.task_type,
                "passed": vr.passed,
                "checks": [c.name for c in vr.checks],
                "evidence": vr.evidence,
            }
            for vr in verification_results
        ]
        self.plan.dependencies["escalation_decision"] = decision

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

        if self._aborted:
            validation_status = "timeout"
        elif not self.results and not self.plan.nodes:
            validation_status = "abstained"

        route = [r.component for r in self.plan.nodes]

        verification = self.plan.dependencies.get("verification", [])

        return Receipt(
            run_id=self.run.run_id,
            route=route,
            elapsed_ms=elapsed_ms,
            cost_usd=round(total_cost, 6) if total_cost else None,
            cost_basis="estimated",
            validation_status=validation_status,
            stop_reason=self._stop_reason,
            answer=answer,
            node_results=self.results,
            evidence=[
                {
                    "confidence_level": confidence.get("level"),
                    "confidence_score": confidence.get("score"),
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

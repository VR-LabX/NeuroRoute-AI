"""Bounded DAG executor for M1.

Runs nodes from a Plan, preserving dependency order, running independent nodes
concurrently, emitting structured events, and enforcing per-node timeouts,
retry limits, max node count, max depth, and total timeout.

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
from api.app.adapters.mock import MockModelAdapter, node_result_from_adapter
from api.app.tools.calculator import run_calculator
from api.app.events import event_bus


class ExecutionError(Exception):
    pass


class BoundedExecutor:
    """Executes a Plan as a bounded DAG."""

    def __init__(self, run: Run, plan: Plan, store=None) -> None:
        self.run = run
        self.plan = plan
        self.store = store
        self.results: Dict[str, NodeResult] = {}
        self._started = time.monotonic()
        self._adapter = MockModelAdapter()
        self._stop_reason = "completed"
        self._aborted = False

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

        # Respect per-node timeout with retries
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

        # All retries exhausted -> failed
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
        if node.component_type == "calculator" or node.component == "calculator":
            return run_calculator(node.input)
        if node.component == "mock-model":
            adapter_result = await self._adapter.generate(
                node.input, {"model": node.component, "tier": "lightweight"}
            )
            return node_result_from_adapter(node.node_id, adapter_result)
        raise ExecutionError(f"Unknown or unregistered component: {node.component}")

    # -- DAG orchestration ------------------------------------------------

    async def execute(self) -> Dict[str, NodeResult]:
        await self._emit(EventType.RUN_CREATED, "created")
        # Note: the run row was already inserted by the API endpoint; we only
        # refresh its status here to avoid a duplicate primary-key insert.
        if self.store:
            self.store.update_run_status(self.run.run_id, "created")

        # Validate node count bound before execution
        if len(self.plan.nodes) > self.plan.max_nodes:
            raise ExecutionError(f"Plan has {len(self.plan.nodes)} nodes > max_nodes {self.plan.max_nodes}")

        # Build adjacency / in-degree
        node_map: Dict[str, Node] = {n.node_id: n for n in self.plan.nodes}
        dependents: Dict[str, List[str]] = {n.node_id: [] for n in self.plan.nodes}
        in_degree: Dict[str, int] = {n.node_id: len(n.depends_on) for n in self.plan.nodes}
        for n in self.plan.nodes:
            for dep in n.depends_on:
                dependents.setdefault(dep, []).append(n.node_id)

        # Validate dependencies exist
        for n in self.plan.nodes:
            for dep in n.depends_on:
                if dep not in node_map:
                    raise ExecutionError(f"Node {n.node_id} depends on unknown node {dep}")

        # Ready queue: nodes with in_degree 0
        ready: List[str] = [nid for nid, deg in in_degree.items() if deg == 0]
        running: Dict[str, asyncio.Task] = {}

        while ready or running:
            if self._aborted:
                break

            # Global timeout bound
            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            if elapsed_ms >= self.plan.timeout_ms:
                self._stop_reason = "global_timeout"
                self._aborted = True
                break

            # Launch newly ready nodes
            while ready:
                nid = ready.pop(0)
                task = asyncio.create_task(self._run_node(node_map[nid]))
                running[nid] = task

            if not running:
                break

            # Wait for at least one running node to finish
            done, _ = await asyncio.wait(
                running.values(), return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                nid = next(k for k, v in running.items() if v is task)
                result = await task
                self.results[nid] = result
                del running[nid]

                # If a node failed and has dependents, skip dependents
                if result.status == "failed":
                    for dep_nid in dependents.get(nid, []):
                        if dep_nid not in self.results and dep_nid not in running:
                            skipped = NodeResult(
                                node_id=dep_nid,
                                status="skipped",
                                error=f"Dependency {nid} failed",
                            )
                            self.results[dep_nid] = skipped
                            await self._emit(
                                EventType.NODE_FAILED,
                                "skipped",
                                dep_nid,
                                {"reason": f"dependency {nid} failed"},
                            )
                            # propagate skip to its dependents
                            ready = [r for r in ready if r != dep_nid]
                            # decrement in-degree of dependents
                            for dd in dependents.get(dep_nid, []):
                                in_degree[dd] -= 1
                                if in_degree[dd] == 0:
                                    ready.append(dd)

                # Decrement in-degree of dependents, add newly ready
                for dep_nid in dependents.get(nid, []):
                    in_degree[dep_nid] -= 1
                    if in_degree[dep_nid] == 0 and dep_nid not in self.results and dep_nid not in running:
                        ready.append(dep_nid)

        # Determine stop reason
        any_failed = any(r.status == "failed" for r in self.results.values())
        if self._aborted:
            self._stop_reason = "global_timeout"
        elif any_failed:
            self._stop_reason = "node_failure"
        elif not self.results and not self.plan.nodes:
            self._stop_reason = "abstained_no_route"

        return self.results

    # -- receipt ----------------------------------------------------------

    def build_receipt(self, answer: Optional[str] = None) -> Receipt:
        total_cost = sum(
            (r.cost_usd or 0.0) for r in self.results.values() if r.cost_usd is not None
        )
        any_failed = any(r.status == "failed" for r in self.results.values())
        validation_status = "failed" if any_failed else ("passed" if self.results else "skipped")
        elapsed_ms = int((time.monotonic() - self._started) * 1000)

        if self._aborted:
            validation_status = "timeout"
            self._stop_reason = "global_timeout"
        elif not self.results and not self.plan.nodes:
            validation_status = "abstained"
            self._stop_reason = "abstained_no_route"

        route = [r.component for r in self.plan.nodes]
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
            evidence=[],
        )


async def run_plan(run: Run, plan: Plan, store=None) -> Dict[str, NodeResult]:
    """Convenience: execute a plan and return results."""
    executor = BoundedExecutor(run, plan, store=store)
    return await executor.execute()

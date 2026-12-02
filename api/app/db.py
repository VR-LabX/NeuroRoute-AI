"""SQLite persistence for runs, plans, node results, and events.

Uses the Python standard-library sqlite3 module for simplicity in the MVP.
Each run is a row; events and results are stored as JSON.
"""

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    Event,
    NodeResult,
    Plan,
    Receipt,
    Run,
)


class RunStore:
    """Thread-safe file-based SQLite store keyed by run_id."""

    def __init__(self, db_path: str = "neuroroute.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def ping(self) -> bool:
        """Verify SQLite store connectivity."""
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()
            return True

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                plan_json TEXT,
                receipt_json TEXT,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                node_id TEXT,
                event_type TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS node_results (
                run_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                status TEXT NOT NULL,
                output_json TEXT,
                error TEXT,
                duration_ms INTEGER,
                provider TEXT,
                usage_json TEXT,
                cost_basis TEXT,
                cost_usd REAL,
                PRIMARY KEY (run_id, node_id),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
            """
        )

            # Safely migrate older DBs where node_results had node_id as single PK
            cols = self._conn.execute("PRAGMA table_info(node_results)").fetchall()
            pk_cols = [c["name"] for c in cols if c["pk"] > 0]
            if pk_cols == ["node_id"]:
                self._conn.executescript(
                    """
                    ALTER TABLE node_results RENAME TO node_results_old;
                    CREATE TABLE node_results (
                        run_id TEXT NOT NULL,
                        node_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        output_json TEXT,
                        error TEXT,
                        duration_ms INTEGER,
                        provider TEXT,
                        usage_json TEXT,
                        cost_basis TEXT,
                        cost_usd REAL,
                        PRIMARY KEY (run_id, node_id),
                        FOREIGN KEY (run_id) REFERENCES runs(run_id)
                    );
                    INSERT OR IGNORE INTO node_results
                        (run_id, node_id, status, output_json, error, duration_ms, provider, usage_json, cost_basis, cost_usd)
                    SELECT run_id, node_id, status, output_json, error, duration_ms, provider, usage_json, cost_basis, cost_usd
                    FROM node_results_old;
                    DROP TABLE node_results_old;
                    """
                )
            self._conn.commit()

    def create_run(self, run: Run) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, status, mode, created_at, updated_at, plan_json, receipt_json, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.run_id,
                    run.status,
                    run.mode,
                    run.created_at,
                    run.updated_at,
                    run.plan.model_dump_json() if run.plan else None,
                    run.receipt.model_dump_json() if run.receipt else None,
                    run.error,
                ),
            )
            self._conn.commit()

    def get_run(self, run_id: str) -> Optional[Run]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        plan = Plan.model_validate_json(row["plan_json"]) if row["plan_json"] else None
        receipt = Receipt.model_validate_json(row["receipt_json"]) if row["receipt_json"] else None
        return Run(
            run_id=row["run_id"],
            status=row["status"],
            mode=row["mode"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            plan=plan,
            receipt=receipt,
            error=row["error"],
        )

    def list_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent runs for workspace history."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, status, mode, created_at, updated_at, plan_json, receipt_json "
                "FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        items: List[Dict[str, Any]] = []
        for row in rows:
            query = ""
            route: List[str] = []
            task_type = "general"
            if row["plan_json"]:
                try:
                    p = json.loads(row["plan_json"])
                    deps = p.get("dependencies") or {}
                    query = deps.get("query", "")
                    task_type = deps.get("task_type", "general")
                    route = p.get("route", [])
                except Exception:
                    pass
            cost_usd = None
            elapsed_ms = None
            validation_status = None
            if row["receipt_json"]:
                try:
                    r = json.loads(row["receipt_json"])
                    cost_usd = r.get("cost_usd")
                    elapsed_ms = r.get("elapsed_ms")
                    validation_status = r.get("validation_status")
                except Exception:
                    pass
            items.append(
                {
                    "run_id": row["run_id"],
                    "status": row["status"],
                    "mode": row["mode"],
                    "query": query,
                    "task_type": task_type,
                    "route": route,
                    "cost_usd": cost_usd,
                    "elapsed_ms": elapsed_ms,
                    "validation_status": validation_status,
                    "created_at": row["created_at"],
                }
            )
        return items

    def update_run_status(self, run_id: str, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, updated_at = ?, error = ? WHERE run_id = ?",
                (status, _now_iso(), error, run_id),
            )
            self._conn.commit()

    def save_plan(self, run_id: str, plan: Plan) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET plan_json = ?, updated_at = ? WHERE run_id = ?",
                (plan.model_dump_json(), _now_iso(), run_id),
            )
            self._conn.commit()

    def save_receipt(self, run_id: str, receipt: Receipt) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET receipt_json = ?, updated_at = ? WHERE run_id = ?",
                (receipt.model_dump_json(), _now_iso(), run_id),
            )
            self._conn.commit()

    def save_node_result(self, run_id: str, result: NodeResult) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO node_results "
                "(run_id, node_id, status, output_json, error, duration_ms, provider, usage_json, cost_basis, cost_usd) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    result.node_id,
                    result.status,
                    json.dumps(result.output) if result.output is not None else None,
                    result.error,
                    result.duration_ms,
                    result.provider,
                    json.dumps(result.usage) if result.usage else None,
                    result.cost_basis,
                    result.cost_usd,
                ),
            )
            self._conn.commit()

    def get_node_results(self, run_id: str) -> Dict[str, NodeResult]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM node_results WHERE run_id = ?", (run_id,)
            ).fetchall()
        results: Dict[str, NodeResult] = {}
        for row in rows:
            output = None
            if row["output_json"]:
                try:
                    output = json.loads(row["output_json"])
                except (json.JSONDecodeError, TypeError):
                    output = row["output_json"]
            results[row["node_id"]] = NodeResult(
                node_id=row["node_id"],
                status=row["status"],
                output=output,
                error=row["error"],
                duration_ms=row["duration_ms"],
                provider=row["provider"],
                usage=json.loads(row["usage_json"]) if row["usage_json"] else None,
                cost_basis=row["cost_basis"] or "unavailable",
                cost_usd=row["cost_usd"],
            )
        return results

    def save_event(self, event: Event) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO events (event_id, run_id, timestamp, node_id, event_type, status, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    event.run_id,
                    event.timestamp,
                    event.node_id,
                    event.event_type,
                    event.status,
                    json.dumps(event.payload) if event.payload else None,
                ),
            )
            self._conn.commit()

    def get_events(self, run_id: str) -> List[Event]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY rowid ASC", (run_id,)
            ).fetchall()
        events: List[Event] = []
        for row in rows:
            events.append(
                Event(
                    event_id=row["event_id"],
                    run_id=row["run_id"],
                    timestamp=row["timestamp"],
                    node_id=row["node_id"],
                    event_type=row["event_type"],  # type: ignore[arg-type]
                    status=row["status"],
                    payload=json.loads(row["payload_json"]) if row["payload_json"] else None,
                )
            )
        return events

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

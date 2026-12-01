"""SQLite persistence for runs, plans, node results, and events.

Uses the Python standard-library sqlite3 module for simplicity in the MVP.
Each run is a row; events and results are stored as JSON.
"""

import json
import sqlite3
from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    Event,
    NodeResult,
    Plan,
    Receipt,
    Run,
)


class RunStore:
    """File-based SQLite store keyed by run_id."""

    def __init__(self, db_path: str = "neuroroute.db") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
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
                node_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                status TEXT NOT NULL,
                output_json TEXT,
                error TEXT,
                duration_ms INTEGER,
                provider TEXT,
                usage_json TEXT,
                cost_basis TEXT,
                cost_usd REAL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
            """
        )
        self._conn.commit()

    def create_run(self, run: Run) -> None:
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

    def update_run_status(self, run_id: str, status: str, error: Optional[str] = None) -> None:
        self._conn.execute(
            "UPDATE runs SET status = ?, updated_at = ?, error = ? WHERE run_id = ?",
            (status, _now_iso(), error, run_id),
        )
        self._conn.commit()

    def save_plan(self, run_id: str, plan: Plan) -> None:
        self._conn.execute(
            "UPDATE runs SET plan_json = ?, updated_at = ? WHERE run_id = ?",
            (plan.model_dump_json(), _now_iso(), run_id),
        )
        self._conn.commit()

    def save_receipt(self, run_id: str, receipt: Receipt) -> None:
        self._conn.execute(
            "UPDATE runs SET receipt_json = ?, updated_at = ? WHERE run_id = ?",
            (receipt.model_dump_json(), _now_iso(), run_id),
        )
        self._conn.commit()

    def save_node_result(self, run_id: str, result: NodeResult) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO node_results "
            "(node_id, run_id, status, output_json, error, duration_ms, provider, usage_json, cost_basis, cost_usd) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                result.node_id,
                run_id,
                result.status,
                result.model_dump_json() if result.output is not None else None,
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
                cost_basis=row["cost_basis"],
                cost_usd=row["cost_usd"],
            )
        return results

    def save_event(self, event: Event) -> None:
        self._conn.execute(
            "INSERT INTO events (event_id, run_id, timestamp, node_id, event_type, status, payload_json) "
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
        rows = self._conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY timestamp ASC", (run_id,)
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
        self._conn.close()


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

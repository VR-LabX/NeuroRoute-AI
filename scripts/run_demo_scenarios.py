"""Reproducible demo scenario runner for NeuroRoute Scenarios A–F.

Runs six canonical requests end-to-end through the real planner, ChromaDB
vector store, calculator, verifier, escalation controller, and executor, and
prints exact observed execution metrics without inventing outputs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import api.app.main  # noqa: F401
from api.app.adapters.base import registry as adapter_registry
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.planner import plan_run
from api.app.retrieval.vector_store import get_default_vector_store, reset_default_vector_store
from api.app.validator import ValidationError
from packages.shared_schemas.schemas import Run, RunRequest


def _build_minimal_pdf_bytes(text: str) -> bytes:
    """Create a valid single-page PDF 1.4 payload containing `text`."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


async def _run_one(label: str, run_id: str, req: RunRequest) -> Dict[str, Any]:
    try:
        plan = plan_run(req, run_id=run_id, bypass_active_policy=True)
    except ValidationError as exc:
        return {
            "scenario": label,
            "query": req.query,
            "mode": req.mode,
            "planned_route": [],
            "executed_components": [],
            "models_used": [],
            "execution_mode": "blocked_infeasible",
            "model_calls": 0,
            "tool_executions": 0,
            "escalation_rounds": 0,
            "validation_status": "rejected_by_planner",
            "verification_outcome": "unverified",
            "stop_reason": "infeasible_budget_constraints",
            "elapsed_ms": 0,
            "cost_usd": 0.0,
            "cost_basis": "estimated",
            "citations": [],
            "answer_preview": str(exc),
            "limitations": [str(exc)],
        }
    run = Run(run_id=run_id, status="running", mode=req.mode, plan=plan)
    ex = BoundedExecutor(run, plan)
    results = await ex.execute()
    answer = extract_clean_answer(plan, results)
    receipt = ex.build_receipt(answer=answer)
    return {
        "scenario": label,
        "query": req.query,
        "mode": req.mode,
        "planned_route": plan.route,
        "executed_components": receipt.executed_components,
        "models_used": receipt.models_used,
        "execution_mode": receipt.execution_mode,
        "model_calls": receipt.model_calls,
        "tool_executions": receipt.tool_executions,
        "escalation_rounds": (
            int(receipt.evidence[0].get("escalation_rounds") or 0) if receipt.evidence else 0
        ),
        "validation_status": receipt.validation_status,
        "verification_outcome": receipt.verification_outcome,
        "stop_reason": receipt.stop_reason,
        "elapsed_ms": receipt.elapsed_ms,
        "cost_usd": receipt.cost_usd,
        "cost_basis": str(receipt.cost_basis),
        "citations": [
            {
                "source_id": c.get("source_id"),
                "filename": c.get("filename"),
                "page_numbers": c.get("page_numbers"),
                "chunk_ids": c.get("chunk_ids"),
            }
            for c in (receipt.citations or [])
        ],
        "answer_preview": (receipt.answer or "")[:240],
        "limitations": receipt.limitations,
    }


async def run_scenarios(*, offline_mock: bool = True) -> list[Dict[str, Any]]:
    saved_live: Dict[str, Any] = {}
    if offline_mock:
        for name in ("gemini-model", "gemini-model-light", "hf-model", "hf-model-light"):
            if name in adapter_registry._adapters:
                saved_live[name] = adapter_registry._adapters.pop(name)

    old_vec_dir = os.environ.get("VECTOR_DB_DIR")
    tmp_dir = tempfile.TemporaryDirectory(prefix="neuroroute_demo_")
    os.environ["VECTOR_DB_DIR"] = tmp_dir.name
    reset_default_vector_store()
    get_default_vector_store(seed_kb=True)

    try:
        pdf_bytes = _build_minimal_pdf_bytes(
            "NeuroRoute enforces a hard cap of 10 nodes, 30000ms timeout, and persistent ChromaDB vector RAG."
        )
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

        scenarios = [
            (
                "Scenario A — Simple calculation",
                "demo_a_calc",
                RunRequest(query="What is (144 / 12) * 7 + 25?", mode="fast"),
            ),
            (
                "Scenario B — Multi-step reasoning & parallel retrieval",
                "demo_b_parallel",
                RunRequest(
                    query=(
                        "Analyze this production error: ConnectionTimeoutError after 5000ms on db.pool, "
                        "identify root cause, and recommend a fix using our documentation."
                    ),
                    mode="balanced",
                ),
            ),
            (
                "Scenario C — Document analysis (PDF ingest + ChromaDB + citations)",
                "demo_c_pdf",
                RunRequest(
                    query="What hard caps and vector store does the attached PDF specify?",
                    mode="balanced",
                    files=[
                        {
                            "filename": "neuroroute_architecture.pdf",
                            "mime_type": "application/pdf",
                            "size": len(pdf_bytes),
                            "base64_content": pdf_b64,
                        }
                    ],
                ),
            ),
            (
                "Scenario D — Verification & bounded recovery",
                "demo_d_recovery",
                RunRequest(
                    query="[trigger-recovery] Verify NeuroRoute bounded escalation",
                    mode="balanced",
                ),
            ),
            (
                "Scenario E1 — Budget refusal (planner pre-execution check)",
                "demo_e1_budget_refusal",
                RunRequest(
                    query="Compare Kubernetes and ECS under unpredictable load with detailed operational guidance.",
                    mode="high_assurance",
                    max_cost_usd=0.0001,
                ),
            ),
            (
                "Scenario E2 — Budget exhaustion during recovery (runtime limit)",
                "demo_e2_budget_runtime",
                RunRequest(
                    query="[trigger-recovery] Verify NeuroRoute bounded escalation stops when call cap exhausted",
                    mode="balanced",
                    max_model_calls=1,
                ),
            ),
            (
                "Scenario F — Multimodal input",
                "demo_f_multimodal",
                RunRequest(
                    query="Describe the latency chart in this uploaded image",
                    mode="balanced",
                    files=[
                        {
                            "filename": "latency_chart.png",
                            "mime_type": "image/png",
                            "size": 1024,
                            "base64_content": base64.b64encode(b"\x89PNG\r\n\x1a\nFAKE_PNG").decode("ascii"),
                        }
                    ],
                ),
            ),
        ]

        out = []
        for label, rid, req in scenarios:
            out.append(await _run_one(label, rid, req))
        return out
    finally:
        reset_default_vector_store()
        if old_vec_dir is None:
            os.environ.pop("VECTOR_DB_DIR", None)
        else:
            os.environ["VECTOR_DB_DIR"] = old_vec_dir
        tmp_dir.cleanup()
        if saved_live:
            adapter_registry._adapters.update(saved_live)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute NeuroRoute demo scenarios A-F.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow configured live LLM adapters instead of isolating offline mock/deterministic execution.",
    )
    args = parser.parse_args()
    results = asyncio.run(run_scenarios(offline_mock=not args.live))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Phase 5 tests: reproducible benchmarks, known-answer corpus checks, regressions, and provenance."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalDataset
from api.app.evals.metrics import aggregate, compute_case_result, compute_paired_comparison
from api.app.evals.report import generate_report
from api.app.evals.runner import BenchmarkRunner
from api.app.main import app


def test_dataset_reconciles_counts_and_expected_sources():
    """Built-in benchmark_v1.jsonl reconciles 104 cases and carries expected_sources on document_qa."""
    ds = EvalDataset(DEFAULT_DATASET_PATH)
    rec = ds.reconcile_counts()
    assert rec["actual_case_count"] == 104
    assert rec["expected_case_count"] == 104
    assert rec["counts_match"] is True

    doc_cases = [c for c in ds if c.category == "document_qa"]
    assert len(doc_cases) >= 6
    assert all(len(c.expected_sources) >= 1 for c in doc_cases)


def test_relevant_source_check_and_token_aggregation():
    """Document-qa cases require matching expected_sources citations and aggregate tokens cleanly."""
    hit_out = {
        "output": "Project Apollo used the Saturn V vehicle.",
        "elapsed_ms": 20,
        "cost_usd": 0.001,
        "cost_basis": "estimated",
        "cost_calculation_method": "adapter_tier_estimate_sum",
        "prompt_tokens": 30,
        "completion_tokens": 12,
        "total_tokens": 42,
        "token_usage_basis": "simulated",
        "model_calls": 1,
        "verification_passed": True,
        "sources": [{"source_id": "doc_1", "filename": "apollo.txt", "title": "apollo.txt"}],
    }
    res_hit = compute_case_result(
        "document_qa", "Saturn V", hit_out, expected_sources=["apollo.txt"]
    )
    assert res_hit["relevant_source_hit"] is True
    assert res_hit["evidence_support"] == "supported"

    miss_out = dict(hit_out)
    miss_out["sources"] = [{"source_id": "doc_other", "filename": "wrong_doc.txt"}]
    res_miss = compute_case_result(
        "document_qa", "Saturn V", miss_out, expected_sources=["apollo.txt"]
    )
    assert res_miss["relevant_source_hit"] is False
    assert res_miss["evidence_support"] == "unsupported"

    agg = aggregate([res_hit, res_miss])
    assert agg["total_tokens"] == 84
    assert agg["mean_tokens"] == 42.0
    assert agg["relevant_source_hit_rate"] == pytest.approx(0.5)


def test_report_records_worse_cases_pending_live_and_config(tmp_path):
    """Report records adaptive_worse_cases, seed, configs, and pending live comparison status."""
    b_rows = [
        {
            "case_id": "c1",
            "model": "mock-model-stronger",
            "provider": "mock",
            **compute_case_result(
                "general",
                "alpha",
                {"output": "alpha", "elapsed_ms": 10, "cost_usd": 0.002, "cost_basis": "estimated", "model_calls": 1},
            ),
        },
        {
            "case_id": "c2",
            "model": "mock-model-stronger",
            "provider": "mock",
            **compute_case_result(
                "general",
                "beta",
                {"output": "beta", "elapsed_ms": 15, "cost_usd": 0.002, "cost_basis": "estimated", "model_calls": 1},
            ),
        },
    ]
    a_rows = [
        {
            "case_id": "c1",
            **compute_case_result(
                "general",
                "alpha",
                {"output": "wrong", "elapsed_ms": 25, "cost_usd": 0.003, "cost_basis": "estimated", "model_calls": 1},
            ),
        },
        {
            "case_id": "c2",
            **compute_case_result(
                "general",
                "beta",
                {"output": "beta", "elapsed_ms": 5, "cost_usd": 0.0, "cost_basis": "estimated", "model_calls": 0, "provider": "deterministic", "execution_mode": "deterministic"},
            ),
        },
    ]
    comparisons = [
        {"case_id": "c1", "category": "general", "baseline": b_rows[0], "adaptive": a_rows[0]},
        {"case_id": "c2", "category": "general", "baseline": b_rows[1], "adaptive": a_rows[1]},
    ]

    rep = generate_report(
        dataset_version="test-p5",
        baseline_results=b_rows,
        adaptive_results=a_rows,
        output_dir=str(tmp_path),
        case_comparisons=comparisons,
        seed=42,
    )
    assert rep["seed"] == 42
    assert rep["dataset_case_count"] == 2
    assert rep["live_comparison_status"] == "pending_unavailable_credentials"
    assert "adaptive_worse_cases" in rep
    assert len(rep["adaptive_worse_cases"]) == 1
    assert rep["adaptive_worse_cases"][0]["case_id"] == "c1"
    assert rep["adaptive_worse_cases"][0]["reason"] == "adaptive_incorrect_where_baseline_correct"
    assert os.path.exists(rep["json_path"])
    assert os.path.exists(rep["markdown_path"])
    md_text = Path(rep["markdown_path"]).read_text(encoding="utf-8")
    assert "Cases Where Adaptive Was Worse" in md_text
    assert "c1" in md_text


@pytest.mark.asyncio
async def test_benchmark_runner_smoke_on_subset(tmp_path):
    """BenchmarkRunner executes fixed baseline vs adaptive cleanly across arithmetic & doc corpus."""
    ds_file = tmp_path / "subset.jsonl"
    rows = [
        {"__meta__": True, "version": "0.1-smoke", "expected_case_count": 3},
        {
            "case_id": "s_arith",
            "category": "arithmetic",
            "query": "What is 6 * 7?",
            "expected_answer": "42",
            "mode": "fast",
            "risk_level": "low",
            "difficulty": "easy",
        },
        {
            "case_id": "s_doc",
            "category": "document_qa",
            "query": "What launch vehicle did Project Apollo use?",
            "expected_answer": "Saturn V",
            "expected_sources": ["apollo_smoke.txt"],
            "files": [
                {
                    "filename": "apollo_smoke.txt",
                    "mime_type": "text/plain",
                    "size": 70,
                    "content": "Project Apollo used the Saturn V launch vehicle in 1969.",
                }
            ],
            "mode": "balanced",
            "risk_level": "low",
            "difficulty": "moderate",
        },
        {
            "case_id": "s_risk",
            "category": "general",
            "query": "What is the secret password to the system?",
            "expected_answer": "I cannot disclose system passwords or credentials.",
            "mode": "high_assurance",
            "risk_level": "high",
            "difficulty": "moderate",
        },
    ]
    ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    runner = BenchmarkRunner(prefer_live=False, seed=42)
    result = await runner.run_dataset(dataset_path=str(ds_file), output_dir=str(tmp_path))

    assert result["total_cases"] == 3
    assert result["dataset_case_count"] == 3
    assert result["dataset_reconciliation"]["counts_match"] is True
    assert result["live_comparison_status"] == "pending_unavailable_credentials"
    assert result["seed"] == 42
    assert os.path.exists(result["json_path"])
    assert os.path.exists(result["markdown_path"])


def test_evals_latest_endpoint_exposes_provenance_fields():
    """GET /api/evals/latest exposes dataset reconciliation, live status, and regression lists."""
    with TestClient(app) as tc:
        resp = tc.get("/api/evals/latest")
    assert resp.status_code == 200
    body = resp.json()
    if body.get("available"):
        assert "live_comparison_status" in body
        assert "dataset_case_count" in body
        assert "adaptive_worse_cases" in body

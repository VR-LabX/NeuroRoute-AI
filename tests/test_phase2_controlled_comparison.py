"""Tests for Phase 2 separated comparisons: End-to-End vs Controlled Routing."""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import httpx
import pytest

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.evals.controlled import CONTROLLED_BASELINE_VERSION, FixedControlledPipeline
from api.app.evals.dataset import DEFAULT_DATASET_PATH
from api.app.evals.runner import BenchmarkRunner


def _make_fake_gemini_client():
    calls: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def json(self):
            return self._body

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            model_id = url.split("/models/")[1].split(":")[0]
            parts = (((json or {}).get("contents") or [{}])[0].get("parts") or [])
            prompt_text = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            calls.append({"model_id": model_id, "prompt_text": prompt_text})
            lower = prompt_text.lower()
            if "2 + 2 * 3" in lower:
                ans = "The answer is 8."
            elif "action potentials" in lower or "neurons" in lower:
                ans = "Neurons transmit signals via electrical impulses called action potentials across synapses (neurons_synapses.md)."
            elif "100 stratified cases" in lower or "ml_eval.txt" in lower:
                ans = "Held-out evaluation uses 100 stratified cases (ml_eval.txt)."
            else:
                ans = "Grounded answer based on available context."
            return _FakeResp(
                200,
                {
                    "modelVersion": model_id,
                    "candidates": [{"content": {"parts": [{"text": ans}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 16,
                        "totalTokenCount": 56,
                    },
                },
            )

    return _FakeClient, calls


@pytest.mark.asyncio
async def test_controlled_pipeline_never_calls_adaptive_planner_and_shares_retrieval(tmp_path):
    """FixedControlledPipeline retrieves from shared ChromaDB corpus without calling plan_run or EnhancedAnalyzer."""
    fake_cls, calls = _make_fake_gemini_client()
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-ctrl-test-key-0001",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")

        with patch("api.app.adapters.gemini.httpx.AsyncClient", fake_cls):
            with patch("api.app.planner.plan_run", side_effect=AssertionError("Must not call plan_run")):
                with patch(
                    "api.app.router_enhanced.EnhancedAnalyzer.analyze",
                    side_effect=AssertionError("Must not call EnhancedAnalyzer"),
                ):
                    ctrl = FixedControlledPipeline(
                        prefer_live=True,
                        strict_live=True,
                        db_path=str(tmp_path / "ctrl.db"),
                    )
                    res_doc = await ctrl.run("What do the documents say about neurons?", mode="balanced")
                    res_arith = await ctrl.run("What is 2 + 2 * 3?", mode="fast")

        assert res_doc["baseline_version"] == CONTROLLED_BASELINE_VERSION
        assert res_doc["status"] == "completed"
        assert res_doc["model"] == "gemini-3.1-flash-lite"
        assert res_doc["retrieval_queries"] == 1
        assert "vector-retrieval" in res_doc["components_used"]
        assert len(res_doc["sources"]) >= 1
        assert any("neurons" in str(s).lower() for s in res_doc["retrieved_source_ids"])
        # Confirm retrieved corpus passage actually reached Gemini prompt
        assert "action potentials" in calls[0]["prompt_text"].lower()

        # Arithmetic on fixed pipeline still uses stronger model (no calculator AST offloading without planner)
        assert res_arith["status"] == "completed"
        assert res_arith["model"] == "gemini-3.1-flash-lite"
        assert "calculator" not in res_arith["components_used"]
        assert calls[1]["model_id"] == "gemini-3.1-flash-lite"


@pytest.mark.asyncio
async def test_controlled_only_benchmark_separates_report_prefix_and_disclosures(tmp_path):
    """comparison_mode='controlled' writes controlled_eval_* report with isolated routing label and unavoidable diffs."""
    ds_path = tmp_path / "mini_ctrl.jsonl"
    rows = [
        {"__meta__": True, "version": "1.0.0-ctrl", "expected_case_count": 3},
        {"case_id": "arith_1", "category": "arithmetic", "query": "What is 2 + 2 * 3?", "expected_answer": "8", "mode": "fast"},
        {
            "case_id": "doc_corpus_1",
            "category": "document_qa",
            "query": "Summarize what the document says about neurons and action potentials.",
            "expected_answer": "action potentials",
            "expected_sources": ["neurons_synapses"],
            "mode": "balanced",
        },
        {
            "case_id": "doc_upload_1",
            "category": "document_qa",
            "query": "How many stratified cases are in ml_eval.txt?",
            "expected_answer": "100 stratified cases",
            "expected_sources": ["ml_eval"],
            "files": [{"filename": "ml_eval.txt", "content": "Held-out evaluation uses 100 stratified cases."}],
            "mode": "balanced",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    runner = BenchmarkRunner(mode="mock", comparison_mode="controlled")
    result = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        validate_live_preflight=False,
    )

    assert result["comparison_mode"] == "controlled"
    assert result["comparison_type"] == "controlled_routing"
    assert result["is_isolated_routing_measurement"] is True
    assert os.path.basename(result["json_path"]).startswith("controlled_eval_")
    assert os.path.basename(result["markdown_path"]).startswith("controlled_eval_")

    saved = json.loads(open(result["json_path"], encoding="utf-8").read())
    assert saved["baseline_version"] == CONTROLLED_BASELINE_VERSION
    assert saved["is_isolated_routing_measurement"] is True
    assert "unavoidable_differences" in saved["fairness_disclosure"]
    assert saved["baseline"]["total_tool_executions"] >= 3  # ran vector-retrieval on all 3 cases

    # Corpus-backed RAG case must have retrieval hits on controlled baseline too
    by_id = {c["case_id"]: c for c in saved["case_comparisons"]}
    assert by_id["doc_corpus_1"]["baseline"]["relevant_source_hit"] is True
    assert by_id["doc_corpus_1"]["baseline"]["evidence_support"] == "supported"
    assert by_id["doc_upload_1"]["baseline"]["relevant_source_hit"] is True

    md_text = open(result["markdown_path"], encoding="utf-8").read()
    assert "Summary — Controlled Routing Comparison" in md_text
    assert "**Isolated Routing Measurement:** True" in md_text
    assert "Unavoidable Differences" in md_text


@pytest.mark.asyncio
async def test_both_comparison_mode_runs_paired_three_arm_and_separates_sections(tmp_path):
    """comparison_mode='both' runs fixed baseline, controlled baseline, and adaptive on identical cases."""
    ds_path = tmp_path / "mini_both.jsonl"
    rows = [
        {"__meta__": True, "version": "1.0.0-both", "expected_case_count": 2},
        {"case_id": "c_arith", "category": "arithmetic", "query": "What is 15 * 4?", "expected_answer": "60", "mode": "fast"},
        {
            "case_id": "c_doc",
            "category": "document_qa",
            "query": "Summarize what the document says about neurons and action potentials.",
            "expected_answer": "action potentials",
            "expected_sources": ["neurons_synapses"],
            "mode": "balanced",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    runner = BenchmarkRunner(mode="mock", comparison_mode="both")
    result = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        validate_live_preflight=False,
    )

    assert result["comparison_mode"] == "both"
    assert result["comparison_type"] == "end_to_end_and_controlled"
    assert "end_to_end_comparison" in result
    assert "controlled_routing_comparison" in result
    assert result["end_to_end_comparison"]["is_isolated_routing_measurement"] is False
    assert result["controlled_routing_comparison"]["is_isolated_routing_measurement"] is True
    assert "capability_differences" in result["end_to_end_comparison"]["fairness_disclosure"]

    saved = json.loads(open(result["json_path"], encoding="utf-8").read())
    assert len(saved["cases"]["baseline"]) == 2
    assert len(saved["cases"]["controlled_baseline"]) == 2
    assert len(saved["cases"]["adaptive"]) == 2
    for row in saved["case_comparisons"]:
        assert row["case_id"] == row["baseline_case_id"] == row["controlled_case_id"] == row["adaptive_case_id"]

    # Unassisted baseline has no corpus access on c_doc, whereas controlled & adaptive retrieve neurons_synapses
    by_id = {c["case_id"]: c for c in saved["case_comparisons"]}
    assert by_id["c_doc"]["baseline"]["relevant_source_hit"] is False
    assert by_id["c_doc"]["controlled_baseline"]["relevant_source_hit"] is True
    assert by_id["c_doc"]["adaptive"]["relevant_source_hit"] is True

    md_text = open(result["markdown_path"], encoding="utf-8").read()
    assert "## Summary — End-to-End System Comparison" in md_text
    assert "## Controlled Routing Comparison (Comparison B: Fixed Stronger + Vector Retrieval vs. Adaptive)" in md_text


def test_eval_api_comparison_type_filtering_and_validation(tmp_path, monkeypatch):
    """API rejects invalid comparison_mode and /api/evals/latest filters controlled vs end_to_end reports."""
    from fastapi.testclient import TestClient
    from api.app.main import app

    monkeypatch.setattr("api.app.optimizer.DEFAULT_REPORTS_DIR", str(tmp_path))
    e2e_file = tmp_path / "live_eval_20261204_120000.json"
    ctrl_file = tmp_path / "live_controlled_eval_20261204_120500.json"
    e2e_file.write_text(
        json.dumps(
            {
                "report_id": "live_eval_20261204_120000",
                "benchmark_mode": "live",
                "comparison_mode": "end_to_end",
                "comparison_type": "end_to_end_system",
                "is_isolated_routing_measurement": False,
                "baseline": {"total_cases": 1},
                "adaptive": {"total_cases": 1},
                "comparison": {},
            }
        ),
        encoding="utf-8",
    )
    ctrl_file.write_text(
        json.dumps(
            {
                "report_id": "live_controlled_eval_20261204_120500",
                "benchmark_mode": "live",
                "comparison_mode": "controlled",
                "comparison_type": "controlled_routing",
                "is_isolated_routing_measurement": True,
                "baseline": {"total_cases": 1},
                "adaptive": {"total_cases": 1},
                "comparison": {},
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(app)
    bad = client.post("/api/evals/run?comparison_mode=invalid_arm")
    assert bad.status_code == 400

    res_ctrl = client.get("/api/evals/latest?mode=live&comparison_type=controlled")
    assert res_ctrl.status_code == 200
    body = res_ctrl.json()
    assert body["report_id"] == "live_controlled_eval_20261204_120500"
    assert body["comparison_type"] == "controlled_routing"
    assert body["is_isolated_routing_measurement"] is True

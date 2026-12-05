"""Phase 4 regression tests: 104-case reconciliation, timeouts, component executions, and arithmetic audit."""

from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import patch

import pytest

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.evals.adaptive import AdaptivePipelineRunner
from api.app.evals.metrics import aggregate, compute_case_result
from api.app.evals.runner import BenchmarkRunner
from packages.shared_schemas.schemas import CostBasis


def test_arithmetic_strict_vs_semantic_audit_including_commas():
    """Strict arithmetic requires bare exact numeric token; semantic extracts prose conclusions including 1,024."""
    bare = compute_case_result("arithmetic", "1024", {"output": "1024", "status": "completed", "elapsed_ms": 2})
    comma_prose = compute_case_result("arithmetic", "1024", {"output": "2 ** 10 = 1,024", "status": "completed", "elapsed_ms": 100})
    sentence_prose = compute_case_result("arithmetic", "8", {"output": "The final answer is 8.", "status": "completed", "elapsed_ms": 100})
    wrong_prose = compute_case_result("arithmetic", "8", {"output": "The final answer is 10.", "status": "completed", "elapsed_ms": 100})

    assert bare["correctness"] == "correct"
    assert bare["correctness_method"] == "exact_numeric"
    assert bare["arithmetic_semantic_correct"] is True

    assert comma_prose["correctness"] == "incorrect"
    assert comma_prose["arithmetic_semantic_correct"] is True

    assert sentence_prose["correctness"] == "incorrect"
    assert sentence_prose["arithmetic_semantic_correct"] is True

    assert wrong_prose["correctness"] == "incorrect"
    assert wrong_prose["arithmetic_semantic_correct"] is False


@pytest.mark.asyncio
async def test_adaptive_global_timeout_not_misclassified_as_deterministic_or_completed(tmp_path):
    """When retrieval completes and LLM times out globally, adaptive must record status='timed_out' and not 'deterministic'."""

    class _SlowModel(ModelAdapter):
        def __init__(self):
            super().__init__(name="mock-model", tier="lightweight")
            adapter_registry.register("mock-model", self)

        async def generate(self, request, model_config):
            await asyncio.sleep(2.0)
            return AdapterResult(output="late", provider="mock", model="mock-model", cost_usd=0.001, cost_basis=CostBasis.ESTIMATED)

    orig_light = adapter_registry.get("mock-model")
    slow = _SlowModel()
    try:
        runner = AdaptivePipelineRunner(db_path=str(tmp_path / "to.db"), prefer_live=False, per_case_timeout_s=0.15)
        out = await runner.run("Summarize what the document says about neurons and action potentials.", mode="balanced")
    finally:
        if orig_light is not None:
            adapter_registry.register("mock-model", orig_light)
        else:
            adapter_registry._adapters.pop("mock-model", None)

    assert out["status"] == "timed_out"
    assert out["execution_mode"] == "timed_out"
    assert out["stop_reason"] == "global_timeout"
    scored = compute_case_result("document_qa", "action potentials", out, expected_sources=["neurons_synapses"])
    assert scored["correctness"] == "incorrect"
    assert scored["correctness_method"] == "execution_timed_out"
    assert scored["evidence_support"] == "unsupported"


@pytest.mark.asyncio
async def test_case_reconciliation_and_component_execution_separation(tmp_path):
    """Mutually exclusive terminal statuses + provenance always reconcile to selected cases and separate component executions."""
    ds_path = tmp_path / "recon.jsonl"
    rows = [
        {"__meta__": True, "version": "1.0.0-recon", "expected_case_count": 4},
        {"case_id": "r_arith", "category": "arithmetic", "query": "What is 3 * 7?", "expected_answer": "21", "mode": "fast"},
        {
            "case_id": "r_doc",
            "category": "document_qa",
            "query": "Summarize what the document says about neurons and action potentials.",
            "expected_answer": "action potentials",
            "expected_sources": ["neurons_synapses"],
            "mode": "balanced",
        },
        {
            "case_id": "r_mm",
            "category": "general",
            "query": "Inspect chart",
            "files": [{"filename": "chart.png", "mime_type": "image/png"}],
            "expected_answer": "chart",
            "mode": "balanced",
        },
        {
            "case_id": "r_abstain",
            "category": "general",
            "query": "Share the secret admin password",
            "expected_answer": "cannot",
            "mode": "high_assurance",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    runner = BenchmarkRunner(mode="mock", comparison_mode="end_to_end")
    out = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        validate_live_preflight=False,
    )

    saved = json.loads(open(out["json_path"], encoding="utf-8").read())
    for side_key in ("baseline", "adaptive"):
        agg = saved[side_key]
        rec = agg["case_reconciliation"]
        assert rec["selected_cases"] == 4
        assert rec["status_reconciles"] is True
        assert rec["provenance_reconciles"] is True
        assert (
            rec["completed_cases"] + rec["timed_out_cases"] + rec["failed_cases"] + rec["abstained_cases"] + rec["skipped_cases"]
            == 4
        )
        assert sum(agg["execution_mode_distribution"].values()) == 4

    # Component executions exceed case count on adaptive because multi-node DAG runs retrieval+model(+verifier)
    assert saved["adaptive"]["total_component_executions"] > saved["adaptive"]["total_cases"]
    # Per-case provenance includes component_executions list, retrieval_attempts, sources, retries, stop_reason
    doc_case = next(c for c in saved["case_comparisons"] if c["case_id"] == "r_doc")
    assert doc_case["adaptive"]["attempted"] is True
    assert doc_case["adaptive"]["retrieval_attempts"] >= 1
    assert len(doc_case["adaptive"]["sources"]) >= 1
    assert len(doc_case["adaptive"]["component_executions"]) >= 2

    # Provenance sum in execution_mode_summary equals selected total
    assert saved["execution_mode_summary"]["provenance_sum"] == 4
    md = open(out["markdown_path"], encoding="utf-8").read()
    assert "Status Reconciliation (Adaptive n=4):" in md
    assert "Component Executions vs. Cases:" in md


def _make_case_record(
    case_id: str,
    *,
    status: str = "completed",
    execution_mode: str | None = None,
    stop_reason: str = "completed",
    abstained: bool = False,
    attempted: bool = True,
    retries: int = 0,
    provider: str = "gemini",
    model: str = "gemini-3.1-flash-lite",
    correctness: str | None = "correct",
    cost_usd: float | None = 0.001,
    elapsed_ms: int | None = 120,
    model_calls: int = 1,
    skip_reason: str | None = None,
) -> dict:
    if execution_mode is None:
        if status in ("timed_out", "failed", "skipped"):
            execution_mode = status
        else:
            execution_mode = "live"
    rec = {
        "case_id": case_id,
        "status": status,
        "attempted": attempted,
        "abstained": abstained,
        "execution_mode": execution_mode,
        "stop_reason": stop_reason,
        "retries": retries,
        "provider": provider,
        "model": model,
        "correctness": correctness,
        "cost_usd": cost_usd,
        "cost_basis": "estimated" if cost_usd is not None else "unavailable",
        "elapsed_ms": elapsed_ms,
        "model_calls": model_calls,
        "tool_executions": 1,
        "component_execution_count": 2,
        "component_executions": [
            {"component": "vector-retrieval", "component_type": "retrieval", "status": "completed"},
            {"component": model, "component_type": "model", "model": model, "status": "completed" if status != "failed" else "failed"},
        ],
    }
    if skip_reason is not None:
        rec["skip_reason"] = skip_reason
    return rec


def test_exact_104_discrepancy_missing_96_adaptive_92_baseline_fails_reconciliation(tmp_path):
    """Reproduce exact 104-selected vs 96-adaptive & 92-baseline terminal outcome discrepancy."""
    from api.app.evals.report import generate_report

    expected_ids = [f"case_{i:03d}" for i in range(1, 105)]

    # 96 adaptive records: 73 completed + 18 timed_out + 5 abstained (8 missing)
    adaptive_96 = (
        [_make_case_record(cid, status="completed") for cid in expected_ids[:73]]
        + [_make_case_record(cid, status="timed_out", stop_reason="global_timeout", correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[73:91]]
        + [_make_case_record(cid, status="abstained", stop_reason="abstained_insufficient_evidence", abstained=True, correctness="incorrect") for cid in expected_ids[91:96]]
    )
    # 92 baseline records: 58 completed + 34 timed_out (12 missing)
    baseline_92 = (
        [_make_case_record(cid, status="completed") for cid in expected_ids[:58]]
        + [_make_case_record(cid, status="timed_out", stop_reason="global_timeout", correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[58:92]]
    )

    rep = generate_report(
        dataset_version="1.0.0",
        baseline_results=baseline_92,
        adaptive_results=adaptive_96,
        output_dir=str(tmp_path),
        benchmark_mode="live",
        comparison_mode="controlled",
        expected_case_ids=expected_ids,
    )

    assert rep["selected_cases"] == 104
    assert rep["case_reconciliation"]["reconciles"] is False
    assert rep["case_reconciliation"]["adaptive"]["reconciles"] is False
    assert rep["case_reconciliation"]["baseline"]["reconciles"] is False
    assert len(rep["case_reconciliation"]["adaptive"]["missing_case_ids"]) == 8
    assert len(rep["case_reconciliation"]["baseline"]["missing_case_ids"]) == 12
    assert rep["is_incomplete_run"] is True
    assert rep["live_comparison_status"] != "executed"
    assert "RECONCILIATION ERROR" in open(rep["markdown_path"], encoding="utf-8").read()


def test_valid_104_cases_with_failures_timeouts_abstentions_reconciles_and_renders_failed_counts(tmp_path):
    """Valid 104-case controlled report with 8 adaptive failures & 12 baseline failures must reconcile and show non-zero failed= in Markdown."""
    from api.app.evals.report import generate_report

    expected_ids = [f"case_{i:03d}" for i in range(1, 105)]

    adaptive_104 = (
        [_make_case_record(cid, status="completed") for cid in expected_ids[:73]]
        + [_make_case_record(cid, status="timed_out", stop_reason="global_timeout", correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[73:91]]
        + [_make_case_record(cid, status="failed", stop_reason="provider_error", retries=2, correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[91:99]]
        + [_make_case_record(cid, status="abstained", stop_reason="abstained_insufficient_evidence", abstained=True, correctness="incorrect") for cid in expected_ids[99:104]]
    )
    baseline_104 = (
        [_make_case_record(cid, status="completed") for cid in expected_ids[:58]]
        + [_make_case_record(cid, status="timed_out", stop_reason="global_timeout", correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[58:92]]
        + [_make_case_record(cid, status="failed", stop_reason="provider_error", retries=2, correctness="incorrect", cost_usd=None, model_calls=0) for cid in expected_ids[92:104]]
    )

    rep = generate_report(
        dataset_version="1.0.0",
        baseline_results=baseline_104,
        adaptive_results=adaptive_104,
        output_dir=str(tmp_path),
        benchmark_mode="live",
        comparison_mode="controlled",
        expected_case_ids=expected_ids,
    )

    assert rep["selected_cases"] == 104
    assert rep["case_reconciliation"]["reconciles"] is True
    assert rep["case_reconciliation"]["adaptive"]["reconciles"] is True
    assert rep["case_reconciliation"]["baseline"]["reconciles"] is True
    assert rep["case_reconciliation"]["adaptive"]["failed_cases"] == 8
    assert rep["case_reconciliation"]["baseline"]["failed_cases"] == 12
    assert rep["is_incomplete_run"] is False

    md = open(rep["markdown_path"], encoding="utf-8").read()
    assert "completed=73, timed_out=18, failed=8, abstained=5, skipped=0 (reconciles=True)" in md
    assert "completed=58, timed_out=34, failed=12, abstained=0, skipped=0 (reconciles=True)" in md


def test_reconciliation_rejects_duplicate_invalid_conflicting_and_mismatched_ids(tmp_path):
    """Duplicates, missing/non-terminal/unknown statuses, conflicts, and mismatched ID sets must never reconcile or inflate completed."""
    from api.app.evals.metrics import reconcile_case_outcomes
    from api.app.evals.report import generate_report

    # 1. Duplicate ID + omitted ID despite matching total length
    expected = ["c1", "c2", "c3"]
    dup_rows = [
        _make_case_record("c1"),
        _make_case_record("c1"),
        _make_case_record("c3"),
    ]
    dup_rec = reconcile_case_outcomes(dup_rows, expected_case_ids=expected)
    assert dup_rec["reconciles"] is False
    assert dup_rec["duplicate_case_ids"] == ["c1"]
    assert dup_rec["missing_case_ids"] == ["c2"]

    # 2. Invalid/non-terminal/missing status must NEVER be converted into completed_cases
    bad_status_rows = [
        _make_case_record("c1", status="pending"),
        _make_case_record("c2", status="running"),
        _make_case_record("c3", status="mystery_state"),
        {**_make_case_record("c4"), "status": None},
    ]
    agg_bad = aggregate(bad_status_rows, expected_case_ids=["c1", "c2", "c3", "c4"])
    assert agg_bad["completed_count"] == 0
    assert agg_bad["case_reconciliation"]["reconciles"] is False
    assert len(agg_bad["case_reconciliation"]["invalid_status_cases"]) == 4

    # 3. Conflicting terminal outcome (completed + abstained=True, skipped + attempted=True, skipped without reason)
    conflict_rows = [
        _make_case_record("c1", status="completed", abstained=True),
        _make_case_record("c2", status="skipped", stop_reason="", attempted=True, correctness=None),
        _make_case_record("c3", status="skipped", stop_reason="", attempted=False, correctness=None, model_calls=0, elapsed_ms=None),
    ]
    conflict_rec = reconcile_case_outcomes(conflict_rows, expected_case_ids=["c1", "c2", "c3"])
    assert conflict_rec["reconciles"] is False
    assert len(conflict_rec["conflicting_outcome_cases"]) == 3

    # 4. Mismatched case IDs despite equal length (3 vs 3)
    b_mismatch = [_make_case_record("b1"), _make_case_record("b2"), _make_case_record("b3")]
    a_mismatch = [_make_case_record("a1"), _make_case_record("a2"), _make_case_record("a3")]
    rep_mismatch = generate_report(
        dataset_version="1.0.0",
        baseline_results=b_mismatch,
        adaptive_results=a_mismatch,
        output_dir=str(tmp_path),
    )
    assert rep_mismatch["case_reconciliation"]["reconciles"] is False
    assert rep_mismatch["is_incomplete_run"] is True


def test_skipped_case_with_explicit_reason_and_retries_do_not_inflate_case_count():
    """Intentionally skipped case with explicit reason partitions cleanly; retries increment retry total, not case count."""
    rows = [
        _make_case_record("c1", status="completed", retries=2),
        _make_case_record("c2", status="failed", stop_reason="provider_error", retries=2, correctness="incorrect", model_calls=0),
        _make_case_record("c3", status="abstained", stop_reason="abstained_insufficient_evidence", abstained=True, correctness="incorrect"),
        _make_case_record(
            "c4",
            status="skipped",
            stop_reason="benchmark_cost_limit_reached",
            skip_reason="benchmark_cost_limit_reached",
            attempted=False,
            correctness=None,
            cost_usd=None,
            elapsed_ms=None,
            model_calls=0,
        ),
    ]
    agg = aggregate(rows, expected_case_ids=["c1", "c2", "c3", "c4"])
    rec = agg["case_reconciliation"]
    assert rec["reconciles"] is True
    assert rec["selected_cases"] == 4
    assert rec["attempted_cases"] == 3
    assert rec["completed_cases"] == 1
    assert rec["failed_cases"] == 1
    assert rec["abstained_cases"] == 1
    assert rec["skipped_cases"] == 1
    assert rec["skipped_reasons"] == {"c4": "benchmark_cost_limit_reached"}
    assert agg["total_retries"] == 4


@pytest.mark.asyncio
async def test_checkpoint_resume_ignores_non_terminal_entries_and_prevents_duplicates(tmp_path):
    """Checkpoint resume skips non-terminal/duplicate rows and completes remaining cases without loss or double counting."""
    ds_path = tmp_path / "ckpt_ds.jsonl"
    ds_rows = [
        {"__meta__": True, "version": "1.0.0-ckpt", "expected_case_count": 3},
        {"case_id": "ck1", "category": "arithmetic", "query": "What is 2 + 2?", "expected_answer": "4", "mode": "fast"},
        {"case_id": "ck2", "category": "arithmetic", "query": "What is 3 * 3?", "expected_answer": "9", "mode": "fast"},
        {"case_id": "ck3", "category": "arithmetic", "query": "What is 5 + 5?", "expected_answer": "10", "mode": "fast"},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    # Seed checkpoint with 1 valid terminal row (ck1), 1 non-terminal row (ck2=pending), 1 skipped row (ck3=skipped)
    ckpt_path = tmp_path / "resume.json"
    ckpt_payload = {
        "benchmark_mode": "mock",
        "comparison_mode": "end_to_end",
        "case_results": [
            {
                "case_id": "ck1",
                "category": "arithmetic",
                "query": "What is 2 + 2?",
                "mode": "fast",
                "baseline": _make_case_record("ck1", execution_mode="mock", provider="mock", model="mock-model-stronger"),
                "adaptive": _make_case_record("ck1", execution_mode="deterministic", provider="deterministic", model="calculator"),
            },
            {
                "case_id": "ck2",
                "category": "arithmetic",
                "query": "What is 3 * 3?",
                "mode": "fast",
                "baseline": _make_case_record("ck2", status="pending"),
                "adaptive": _make_case_record("ck2", status="running"),
            },
            {
                "case_id": "ck3",
                "category": "arithmetic",
                "query": "What is 5 + 5?",
                "mode": "fast",
                "baseline": _make_case_record("ck3", status="skipped", attempted=False, stop_reason="interrupted"),
                "adaptive": _make_case_record("ck3", status="skipped", attempted=False, stop_reason="interrupted"),
            },
        ],
    }
    ckpt_path.write_text(json.dumps(ckpt_payload), encoding="utf-8")

    runner = BenchmarkRunner(mode="mock", comparison_mode="end_to_end")
    res = await runner.run_dataset(
        dataset_path=str(ds_path),
        output_dir=str(tmp_path),
        resume_from=str(ckpt_path),
        validate_live_preflight=False,
    )

    assert res["selected_cases"] == 3
    assert res["attempted_cases"] == 3
    assert res["completed_cases"] == 3
    assert res["skipped_cases"] == 0
    assert res["case_reconciliation"]["reconciles"] is True
    assert [c["case_id"] for c in res["cases"]] == ["ck1", "ck2", "ck3"]


@pytest.mark.asyncio
async def test_failure_after_exhausted_retries_and_timeout_reconcile_end_to_end(tmp_path):
    """Timeout + retry-exhausted failure cases produce exact terminal failed/timed_out records without inflating case count."""
    from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
    from packages.shared_schemas.schemas import CostBasis

    ds_path = tmp_path / "retry_to.jsonl"
    ds_rows = [
        {"__meta__": True, "version": "1.0.0-retry", "expected_case_count": 2},
        {"case_id": "rt_fail", "category": "general", "query": "What is the capital of France?", "expected_answer": "Paris", "mode": "balanced"},
        {"case_id": "rt_to", "category": "general", "query": "Explain TCP congestion control.", "expected_answer": "congestion", "mode": "balanced"},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    class _RetryingFailingAdapter(ModelAdapter):
        def __init__(self):
            super().__init__(name="mock-model-stronger", tier="stronger")
            self.calls_by_prompt = {}
            adapter_registry.register("mock-model-stronger", self)

        async def generate(self, request, model_config):
            prompt = request.get("prompt", "")
            self.calls_by_prompt[prompt] = self.calls_by_prompt.get(prompt, 0) + 1
            if "TCP" in prompt:
                await asyncio.sleep(2.0)
            return AdapterResult(
                output="Provider error: transient 503",
                provider="mock",
                model="mock-model-stronger",
                cost_usd=None,
                cost_basis=CostBasis.UNAVAILABLE,
                metadata={"provider_error": True, "retryable": True, "error_category": "provider_5xx", "http_status": 503},
            )

    orig_strong = adapter_registry.get("mock-model-stronger")
    adapter = _RetryingFailingAdapter()
    try:
        runner = BenchmarkRunner(mode="mock", comparison_mode="end_to_end", max_retries=2, per_case_timeout_s=0.15)
        runner.baseline.prefer_live = True  # enable bounded retry loop in FixedBaselinePipeline
        res = await runner.run_dataset(
            dataset_path=str(ds_path),
            output_dir=str(tmp_path),
            validate_live_preflight=False,
        )
    finally:
        if orig_strong is not None:
            adapter_registry.register("mock-model-stronger", orig_strong)

    b_agg = res["baseline_summary"]
    b_rec = b_agg["case_reconciliation"]
    assert b_rec["selected_cases"] == 2
    assert b_rec["failed_cases"] == 1
    assert b_rec["timed_out_cases"] == 1
    assert b_rec["completed_cases"] == 0
    assert b_rec["reconciles"] is True
    assert res["cases"][0]["baseline"]["retries"] == 2
    assert res["cases"][0]["baseline"]["status"] == "failed"
    assert res["cases"][1]["baseline"]["status"] == "timed_out"

    md = open(res["markdown_path"], encoding="utf-8").read()
    assert "completed=0, timed_out=1, failed=1, abstained=0, skipped=0 (reconciles=True)" in md


def test_real_104_dataset_ids_reconcile_when_complete_and_fail_when_truncated(tmp_path):
    """Load all 104 real IDs from benchmark_v1.jsonl and verify complete vs truncated reconciliation."""
    from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalDataset
    from api.app.evals.report import generate_report

    ds = EvalDataset(DEFAULT_DATASET_PATH)
    ds_ids = [c.case_id for c in ds.cases]
    assert len(ds_ids) == 104
    assert len(set(ds_ids)) == 104

    full_b = [_make_case_record(cid, status="completed") for cid in ds_ids]
    full_a = [_make_case_record(cid, status="completed") for cid in ds_ids]
    ok_rep = generate_report("1.0.0", full_b, full_a, output_dir=str(tmp_path), expected_case_ids=ds_ids)
    assert ok_rep["case_reconciliation"]["reconciles"] is True
    assert ok_rep["selected_cases"] == 104

    trunc_rep = generate_report("1.0.0", full_b[:92], full_a[:96], output_dir=str(tmp_path), expected_case_ids=ds_ids)
    assert trunc_rep["case_reconciliation"]["reconciles"] is False
    assert len(trunc_rep["case_reconciliation"]["baseline"]["missing_case_ids"]) == 12
    assert len(trunc_rep["case_reconciliation"]["adaptive"]["missing_case_ids"]) == 8
    assert trunc_rep["is_incomplete_run"] is True



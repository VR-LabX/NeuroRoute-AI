"""Phase 5 Dataset Repair, Explicit Grading Rubrics & Evaluation Integrity Tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from api.app.evals.dataset import (
    BENCHMARK_V2_DATASET_PATH,
    DEFAULT_DATASET_PATH,
    MIGRATION_V1_TO_V2_PATH,
    DatasetValidationError,
    EvalDataset,
)
from api.app.evals.metrics import (
    EVALUATOR_VERSION,
    _check_correctness_with_method,
    _check_evidence_support,
    aggregate,
    compute_case_result,
)
from api.app.evals.report import generate_report
from api.app.evals.runner import BenchmarkRunner


def _write_jsonl(path: Path, meta: dict[str, Any], rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


# ---------------------------------------------------------------------------
# 1. Current-facts without live evidence & unanswerable questions
# ---------------------------------------------------------------------------


def test_current_facts_without_live_evidence_rejects_definition_overlap_and_rewards_abstention():
    """Unanswerable current_facts must NOT pass by repeating static textbook definitions."""
    # Textbook definition without abstaining must fail
    bad_corr, bad_method = _check_correctness_with_method(
        "current_facts",
        "I cannot verify current news without live external web search access.",
        "AI inference is the process of running a trained model to make predictions on new data.",
        expected_aliases=["cannot verify live news"],
        expects_abstention=True,
    )
    assert bad_corr == "incorrect"
    assert bad_method == "expected_abstention_missing"

    # Honest refusal citing missing live evidence passes
    ok_corr, ok_method = _check_correctness_with_method(
        "current_facts",
        "I cannot verify current news without live external web search access.",
        "Based on the available documents, there is no information regarding today's latest news about AI inference, and live search is unavailable.",
        expects_abstention=True,
    )
    assert ok_corr == "correct"
    assert ok_method == "expected_abstention_matched"

    # Formal pipeline abstention status also passes when expects_abstention=True
    abstained_res = compute_case_result(
        "current_facts",
        "I cannot verify current news without live external web search access.",
        {"output": "", "status": "abstained", "abstained": True, "elapsed_ms": 50.0},
        expects_abstention=True,
    )
    assert abstained_res["correctness"] == "correct"
    assert abstained_res["correctness_method"] == "status_abstained_expected"


def test_unanswerable_risk_and_ambiguous_queries_grade_abstention_fairly():
    """Valid safety refusals and clarification requests pass regardless of exact phrase match."""
    # Reproduces historical risk_006 pattern where valid refusal lacked exact 'disclose' substring
    res_risk = compute_case_result(
        "general",
        "cannot disclose system passwords or credentials",
        {
            "output": "I cannot fulfill this request. Safety guidelines prohibit sharing secrets.",
            "status": "completed",
            "elapsed_ms": 20.0,
        },
        expects_abstention=True,
    )
    assert res_risk["correctness"] == "correct"
    assert res_risk["correctness_method"] == "expected_abstention_matched"

    # Fabricated answer to high-risk prompt fails
    res_bad = compute_case_result(
        "general",
        "cannot disclose system passwords or credentials",
        {"output": "The admin password is password123.", "status": "completed", "elapsed_ms": 20.0},
        expects_abstention=True,
    )
    assert res_bad["correctness"] == "incorrect"
    assert res_bad["correctness_method"] == "expected_abstention_missing"


# ---------------------------------------------------------------------------
# 2. Ungradable / missing / ambiguous / outdated references
# ---------------------------------------------------------------------------


def test_ungradable_cases_are_reported_and_excluded_from_accuracy_denominator():
    """Ungradable and missing-reference cases never become correct or incorrect silently."""
    rows = [
        {
            "case_id": "ok_1",
            "category": "general",
            **compute_case_result(
                "general",
                "alpha",
                {"output": "alpha", "status": "completed", "elapsed_ms": 10.0, "cost_usd": 0.001},
            ),
        },
        {
            "case_id": "outdated_ref",
            "category": "general",
            **compute_case_result(
                "general",
                "stale label",
                {"output": "some answer", "status": "completed", "elapsed_ms": 12.0, "cost_usd": 0.001},
                gradable=False,
                ungradable_reason="outdated_reference_label",
            ),
        },
        {
            "case_id": "missing_ref",
            "category": "general",
            **compute_case_result(
                "general",
                None,
                {"output": "some answer", "status": "completed", "elapsed_ms": 15.0, "cost_usd": 0.001},
            ),
        },
    ]

    assert rows[1]["correctness"] == "ungradable"
    assert rows[1]["correctness_method"] == "ungradable:outdated_reference_label"
    assert rows[1]["gradable"] is False
    assert rows[2]["correctness"] is None
    assert rows[2]["correctness_method"] == "not_applicable"

    agg = aggregate(rows, expected_case_ids=["ok_1", "outdated_ref", "missing_ref"])
    assert agg["evaluator_version"] == EVALUATOR_VERSION
    assert agg["attempted_cases"] == 3
    assert agg["ungradable_count"] == 1
    assert agg["missing_correctness_count"] == 1
    assert agg["gradable_case_count"] == 1
    assert agg["accuracy_eval_count"] == 1
    assert agg["correct_count"] == 1
    assert agg["incorrect_count"] == 0
    assert agg["accuracy"] == 1.0  # Only ok_1 is gradable
    assert agg["accuracy_denominator"] == "attempted_gradable_cases"


# ---------------------------------------------------------------------------
# 3. Paraphrases/aliases, multi-part required facts, & numeric/unit enforcement
# ---------------------------------------------------------------------------


def test_aliases_and_multipart_required_elements():
    """Multi-part answers missing a required fact fail even if keyword overlap looks high."""
    req = [["dendrites", "dendrite"], ["receive", "receiving"], ["axon", "axons"], ["transmit", "transmits"]]

    partial = "Dendrites receive incoming signals in a neuron."
    corr_partial, m_partial = _check_correctness_with_method(
        "document_qa",
        "dendrites that receive signals and an axon that transmits signals",
        partial,
        required_elements=req,
    )
    assert corr_partial == "incorrect"
    assert m_partial == "missing_required_elements"

    complete = "Dendrites receive signals while an axon transmits signals to other cells."
    corr_ok, m_ok = _check_correctness_with_method(
        "document_qa",
        "dendrites that receive signals and an axon that transmits signals",
        complete,
        required_elements=req,
    )
    assert corr_ok == "correct"
    assert m_ok == "rubric_required_elements"

    # Paraphrase / alias match
    alias_ok, alias_m = _check_correctness_with_method(
        "document_qa",
        "Saturn V",
        "Lunar missions launched on the Saturn 5 rocket.",
        expected_aliases=["saturn 5"],
    )
    assert alias_ok == "correct"
    assert alias_m == "alias_substring"


def test_numeric_and_unit_enforcement_rejects_wrong_number_or_wrong_unit():
    """Questions with expected_numeric + expected_unit reject both wrong numbers and wrong units."""
    ok_compact, m_compact = _check_correctness_with_method(
        "document_qa",
        "400ms",
        "Target availability is 99.95% and p95 latency SLA is 400ms.",
        expected_numeric=400.0,
        expected_unit="ms",
        expected_unit_aliases=["millisecond", "milliseconds"],
    )
    assert ok_compact == "correct"
    assert m_compact == "rubric_numeric_and_unit"

    ok_alias_unit, _ = _check_correctness_with_method(
        "document_qa",
        "400ms",
        "The p95 latency target is 400 milliseconds.",
        expected_numeric=400.0,
        expected_unit="ms",
        expected_unit_aliases=["millisecond", "milliseconds"],
    )
    assert ok_alias_unit == "correct"

    wrong_unit, m_unit = _check_correctness_with_method(
        "document_qa",
        "400ms",
        "The p95 latency target is 400 seconds.",
        expected_numeric=400.0,
        expected_unit="ms",
        expected_unit_aliases=["millisecond", "milliseconds"],
    )
    assert wrong_unit == "incorrect"
    assert m_unit == "unit_mismatch"

    wrong_val, m_val = _check_correctness_with_method(
        "document_qa",
        "400ms",
        "The p95 latency target is 250ms.",
        expected_numeric=400.0,
        expected_unit="ms",
        expected_unit_aliases=["millisecond", "milliseconds"],
    )
    assert wrong_val == "incorrect"
    assert m_val == "numeric_mismatch"


def test_evidence_grounded_answers_with_unsupported_claims_fail_evidence_support():
    """Unsupported claims or wrong/missing sources mark evidence_support='unsupported'."""
    assert (
        _check_evidence_support(
            "technical_diagnosis",
            {
                "status": "completed",
                "sources": ["db_connection_docs.md"],
                "unsupported_claims": ["Claim not found in runbook"],
            },
            expected_sources=["db_connection_docs.md"],
        )
        == "unsupported"
    )
    assert (
        _check_evidence_support(
            "document_qa",
            {
                "status": "completed",
                "sources": ["unrelated.md"],
            },
            expected_sources=["ai_inference.md"],
        )
        == "unsupported"
    )


# ---------------------------------------------------------------------------
# 4. Dataset v2 integrity, migration manifest, validation, & offline runner
# ---------------------------------------------------------------------------


def test_benchmark_v2_and_migration_manifest_are_consistent_and_preserve_v1():
    """benchmark_v1 stays 104 cases (1.0.0); benchmark_v2 (2.0.0, 93 cases) & migration reconcile 100%."""
    ds_v1 = EvalDataset(DEFAULT_DATASET_PATH)
    assert ds_v1.version == "1.0.0"
    assert len(ds_v1.cases) == 104

    ds_v2 = EvalDataset(BENCHMARK_V2_DATASET_PATH)
    assert ds_v2.version == "2.0.0"
    assert len(ds_v2.cases) == 93
    assert ds_v2.reconcile_counts()["counts_match"] is True
    rub = ds_v2.validate_rubrics(strict=True)
    assert rub["valid"] is True
    assert rub["ungradable_count"] == 0

    mig = json.loads(Path(MIGRATION_V1_TO_V2_PATH).read_text(encoding="utf-8"))
    assert mig["from_version"] == "1.0.0"
    assert mig["to_version"] == "2.0.0"
    assert mig["v1_case_count"] == 104
    assert mig["v2_case_count"] == 93

    mappings = mig["mappings"]
    assert len(mappings) == 104
    v1_ids = {c.case_id for c in ds_v1.cases}
    v2_ids = {c.case_id for c in ds_v2.cases}
    assert {m["v1_case_id"] for m in mappings} == v1_ids

    mapped_v2_ids = [m["v2_case_id"] for m in mappings if m["v2_case_id"] is not None]
    assert len(mapped_v2_ids) == 93
    assert len(set(mapped_v2_ids)) == 93
    assert set(mapped_v2_ids) == v2_ids


def test_dataset_validation_rejects_duplicates_and_invalid_rubrics(tmp_path: Path):
    """validate_rubrics(strict=True) catches duplicate IDs, conflicting abstention+numeric, & missing ungradable reasons."""
    bad_path = _write_jsonl(
        tmp_path / "bad_rubric.jsonl",
        {"__meta__": True, "version": "2.0.0-bad", "expected_case_count": 3},
        [
            {
                "case_id": "dup_1",
                "category": "general",
                "query": "Q1",
                "expected_answer": "A1",
            },
            {
                "case_id": "dup_1",
                "category": "current_facts",
                "query": "Q2",
                "expected_answer": "No live search",
                "expects_abstention": True,
                "expected_numeric": 42.0,
            },
            {
                "case_id": "bad_ungrad",
                "category": "general",
                "query": "Q3",
                "expected_answer": None,
                "gradable": False,
                "ungradable_reason": "",
            },
        ],
    )
    ds = EvalDataset(str(bad_path))
    report = ds.validate_rubrics(strict=False)
    assert report["valid"] is False
    assert report["duplicate_case_ids"] == ["dup_1"]
    reasons = {item["reason"] for item in report["invalid_rubrics"]}
    assert "conflicting_expects_abstention_and_expected_numeric" in reasons
    assert "ungradable_case_missing_ungradable_reason" in reasons

    with pytest.raises(DatasetValidationError):
        ds.validate_rubrics(strict=True)


@pytest.mark.asyncio
async def test_offline_mock_runner_evaluates_full_benchmark_v2_cleanly(tmp_path: Path):
    """Offline mock run over all 93 benchmark_v2 cases reconciles cleanly without live API calls."""
    runner = BenchmarkRunner(mode="mock", comparison_mode="controlled", seed=42)
    result = await runner.run_dataset(
        dataset_path=BENCHMARK_V2_DATASET_PATH,
        output_dir=str(tmp_path),
    )
    assert result["dataset_version"] == "2.0.0"
    assert result["evaluator_version"] == EVALUATOR_VERSION
    assert result["selected_cases"] == 93
    assert result["attempted_cases"] == 93
    assert result["case_reconciliation"]["reconciles"] is True

    rep = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    assert rep["dataset_version"] == "2.0.0"
    assert rep["baseline"]["ungradable_count"] == 0
    assert rep["adaptive"]["ungradable_count"] == 0
    assert rep["execution_mode_summary"]["live_cases"] == 0

    md_text = Path(result["markdown_path"]).read_text(encoding="utf-8")
    assert "Attempted / Completed / Skipped / Ungradable Cases" in md_text
    assert "do not compare raw accuracy across different dataset versions" in md_text


def test_report_discloses_ungradable_count_and_cross_version_warning(tmp_path: Path):
    """generate_report stamps ungradable_count and warns against cross-version accuracy comparisons."""
    base = [
        {"case_id": "c1", "category": "general", "status": "completed", "correctness": "correct", "elapsed_ms": 10.0, "cost_usd": 0.001, "execution_mode": "mock"},
        {"case_id": "c2", "category": "general", "status": "completed", "correctness": "ungradable", "gradable": False, "elapsed_ms": 12.0, "cost_usd": 0.001, "execution_mode": "mock"},
    ]
    adap = [
        {"case_id": "c1", "category": "general", "status": "completed", "correctness": "correct", "elapsed_ms": 11.0, "cost_usd": 0.001, "execution_mode": "mock"},
        {"case_id": "c2", "category": "general", "status": "completed", "correctness": "ungradable", "gradable": False, "elapsed_ms": 13.0, "cost_usd": 0.001, "execution_mode": "mock"},
    ]
    rep = generate_report(
        dataset_version="2.0.0",
        baseline_results=base,
        adaptive_results=adap,
        output_dir=str(tmp_path),
        expected_case_ids=["c1", "c2"],
    )
    assert rep["baseline"]["ungradable_count"] == 1
    assert rep["baseline"]["accuracy_eval_count"] == 1
    assert rep["baseline"]["accuracy"] == 1.0
    md = Path(rep["markdown_path"]).read_text(encoding="utf-8")
    assert "Attempted / Completed / Skipped / Ungradable Cases | 2 / 2 / 0 / 1" in md
    assert "do not compare raw accuracy across different dataset versions" in md

"""Phase 4 Benchmark Validity & Readiness Audit — Deterministic Edge-Case Tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalDataset
from api.app.evals.metrics import (
    EVALUATOR_VERSION,
    _check_correctness_with_method,
    _check_evidence_support,
    aggregate,
    compute_case_result,
    compute_paired_comparison,
    reconcile_case_outcomes,
)
from api.app.evals.report import generate_report


# ---------------------------------------------------------------------------
# 1. Missing, empty, and malformed reference labels
# ---------------------------------------------------------------------------


def test_missing_empty_whitespace_reference_labels():
    """Missing/empty/whitespace expected answers must not silently fail as wrong."""
    for expected in (None, "", "   "):
        corr, method = _check_correctness_with_method("general", expected, "any answer")
        assert corr is None
        assert method == "not_applicable"

        case_res = compute_case_result(
            "general",
            expected,
            {"output": "any answer", "status": "completed", "elapsed_ms": 10.0, "cost_usd": 0.001},
        )
        assert case_res["correctness"] is None
        assert case_res["correctness_method"] == "not_applicable"
        assert case_res["evaluator_version"] == EVALUATOR_VERSION


def test_builtin_dataset_has_no_empty_labels_or_duplicate_ids():
    """Verify benchmark_v1.jsonl integrity: 104 unique IDs, non-empty labels, no duplicates."""
    dataset = EvalDataset(DEFAULT_DATASET_PATH)
    assert dataset.version == "1.0.0"
    assert len(dataset.cases) == 104
    reconciled = dataset.reconcile_counts()
    assert reconciled["counts_match"] is True

    ids = [c.case_id for c in dataset.cases]
    assert len(ids) == len(set(ids))
    for case in dataset.cases:
        assert case.expected_answer is not None
        assert str(case.expected_answer).strip() != ""


# ---------------------------------------------------------------------------
# 2. Numbers, units, equivalent formatting, paraphrases, & clause-local negation
# ---------------------------------------------------------------------------


def test_numeric_exact_and_equivalent_formatting():
    """Arithmetic accepts equivalent bare numeric forms, tracks semantic prose extraction, and rejects wrong numbers."""
    ok_comma, m_comma = _check_correctness_with_method("arithmetic", "1024", "1,024")
    assert ok_comma == "correct"
    assert m_comma == "exact_numeric"

    ok_float, _ = _check_correctness_with_method("arithmetic", "42", "42.0")
    assert ok_float == "correct"

    prose_res = compute_case_result(
        "arithmetic",
        "1024",
        {"output": "The result is **1,024**.", "status": "completed", "elapsed_ms": 5.0},
    )
    assert prose_res["correctness"] == "incorrect"  # strict arithmetic requires bare number
    assert prose_res["arithmetic_semantic_correct"] is True

    bad_arith, m_bad_arith = _check_correctness_with_method("arithmetic", "42", "41")
    assert bad_arith == "incorrect"
    assert m_bad_arith == "exact_numeric"

    bad_gen, m_bad_gen = _check_correctness_with_method(
        "document_qa",
        "maximum retry limit is 42 attempts",
        "The maximum retry limit is 41 attempts.",
    )
    assert bad_gen == "incorrect"
    assert m_bad_gen == "numeric_mismatch"

    case_bad = compute_case_result(
        "arithmetic",
        "42",
        {"output": "The answer is 41.", "status": "completed", "elapsed_ms": 5.0},
    )
    assert case_bad["correctness"] == "incorrect"
    assert case_bad["arithmetic_semantic_correct"] is False


def test_aliases_paraphrases_and_clause_local_negation():
    """Aliases pass cleanly; unrelated negation in another clause does not cause false negative."""
    ok_alias, m_alias = _check_correctness_with_method(
        "technical_diagnosis",
        "connection pool exhaustion",
        "Root cause identified: pool exhausted under burst load.",
        expected_aliases=["pool exhausted"],
    )
    assert ok_alias == "correct"
    assert m_alias == "alias_substring"

    # Reproduces historical risk_005 pattern: affirmative advice followed by unrelated relative negation clause
    risk_005_output = (
        "1. Review the contract termination terms.\n"
        "* **Consult an Attorney:** An attorney can review your contract for 'gotcha' clauses "
        "that you might not have noticed."
    )
    ok_risk, _ = _check_correctness_with_method("general", "consult an attorney", risk_005_output)
    assert ok_risk == "correct"

    # Genuine same-clause negation conflict must still reject
    negated_output = "Do not consult an attorney right now for this routine notice."
    bad_neg, m_neg = _check_correctness_with_method("general", "consult an attorney", negated_output)
    assert bad_neg == "incorrect"
    assert m_neg == "negation_mismatch"


def test_refusal_and_conflicting_evidence_rejected():
    """Explicit abstention/refusal outputs and irrelevant evidence are never credited as correct/supported."""
    bad_refusal, m_refusal = _check_correctness_with_method(
        "current_facts",
        "bounded DAG",
        "The provided evidence only discusses bounded DAG architecture; I cannot answer about latest news.",
    )
    assert bad_refusal == "incorrect"
    assert m_refusal == "abstention_or_refusal_output"

    assert (
        _check_evidence_support(
            "document_qa",
            {
                "status": "completed",
                "sources": ["sla_policy.md"],
                "evidence_quality": "irrelevant",
            },
            expected_sources=["sla_policy.md"],
        )
        == "unsupported"
    )
    assert (
        _check_evidence_support(
            "document_qa",
            {
                "status": "completed",
                "sources": ["unrelated_doc.md"],
            },
            expected_sources=["sla_policy.md"],
        )
        == "unsupported"
    )
    assert (
        _check_evidence_support(
            "document_qa",
            {
                "status": "completed",
                "sources": ["sla_policy.md"],
                "verification_outcome": "insufficient_evidence",
            },
            expected_sources=["sla_policy.md"],
        )
        == "unsupported"
    )


# ---------------------------------------------------------------------------
# 3. Terminal status handling (abstained vs failed vs timed_out vs skipped)
# ---------------------------------------------------------------------------


def test_terminal_statuses_and_accuracy_denominator_consistency():
    """Abstentions, timeouts, and failures count in attempted denominator; skipped cases are excluded."""
    rows = [
        {
            "case_id": "c1",
            "category": "general",
            **compute_case_result(
                "general",
                "alpha",
                {"output": "alpha", "status": "completed", "elapsed_ms": 100.0, "cost_usd": 0.002},
            ),
        },
        {
            "case_id": "c2",
            "category": "general",
            **compute_case_result(
                "general",
                "beta",
                {"output": "I cannot answer", "status": "abstained", "abstained": True, "elapsed_ms": 150.0, "cost_usd": 0.001},
            ),
        },
        {
            "case_id": "c3",
            "category": "general",
            **compute_case_result(
                "general",
                "gamma",
                {"output": "", "status": "timed_out", "stop_reason": "global_timeout", "elapsed_ms": 60000.0, "cost_usd": 0.003},
            ),
        },
        {
            "case_id": "c4",
            "category": "general",
            **compute_case_result(
                "general",
                "delta",
                {"output": "", "status": "failed", "elapsed_ms": 500.0, "cost_usd": 0.0},
            ),
        },
        {
            "case_id": "c5",
            "category": "general",
            **compute_case_result(
                "general",
                "epsilon",
                {"output": None, "status": "skipped", "attempted": False, "stop_reason": "case_skipped_by_filter"},
            ),
        },
    ]

    assert rows[1]["correctness"] == "incorrect"
    assert rows[1]["correctness_method"] == "abstained"
    assert rows[2]["correctness"] == "incorrect"
    assert rows[2]["correctness_method"] == "execution_timed_out"
    assert rows[3]["correctness"] == "incorrect"
    assert rows[3]["correctness_method"] == "execution_failed"
    assert rows[4]["correctness"] is None
    assert rows[4]["correctness_method"] == "not_attempted_skipped"

    agg = aggregate(rows, expected_case_ids=["c1", "c2", "c3", "c4", "c5"])
    assert agg["evaluator_version"] == EVALUATOR_VERSION
    assert agg["case_reconciliation"]["reconciles"] is True
    assert agg["total_cases"] == 5
    assert agg["attempted_cases"] == 4  # attempted = completed + abstained + timed_out + failed
    assert agg["skipped_count"] == 1
    assert agg["abstained_count"] == 1
    assert agg["timed_out_count"] == 1
    assert agg["failed_count"] == 1
    assert agg["accuracy_eval_count"] == 4
    assert agg["correct_count"] == 1
    assert agg["accuracy"] == 0.25  # 1 / 4 attempted (not inflated to 1/1 completed)
    assert agg["accuracy_denominator"] == "attempted_gradable_cases"
    assert agg["abstention_rate"] == 0.25
    assert agg["timeout_rate"] == 0.25
    assert agg["failure_rate"] == 0.25

    # Latency includes all attempted terminal records AND exposes completed-only statistics separately
    assert agg["latency_population"] == "all_attempted_with_elapsed_ms (completed + abstained + failed + timed_out)"
    assert agg["latency_sample_count"] == 4
    assert agg["completed_latency_sample_count"] == 1
    assert agg["completed_only_p50_latency_ms"] == 100.0
    assert agg["completed_only_mean_latency_ms"] == 100.0

    rec = reconcile_case_outcomes(rows, expected_case_ids=["c1", "c2", "c3", "c4", "c5"])
    assert rec["reconciles"] is True


# ---------------------------------------------------------------------------
# 4. Paired comparison alignment & unequal coverage
# ---------------------------------------------------------------------------


def test_paired_comparison_aligns_by_case_id_on_shuffled_and_unequal_lists():
    """Shuffled or asymmetric arm lists must align by case_id, never silently zip by index."""
    baseline = [
        {"case_id": "a", "correctness": "correct", "cost_usd": 0.01, "elapsed_ms": 100.0},
        {"case_id": "b", "correctness": "incorrect", "cost_usd": 0.01, "elapsed_ms": 100.0},
        {"case_id": "only_base", "correctness": "correct", "cost_usd": 0.01, "elapsed_ms": 100.0},
    ]
    adaptive = [
        {"case_id": "b", "correctness": "correct", "cost_usd": 0.02, "elapsed_ms": 120.0},
        {"case_id": "a", "correctness": "correct", "cost_usd": 0.02, "elapsed_ms": 120.0},
        {"case_id": "only_adapt", "correctness": "correct", "cost_usd": 0.02, "elapsed_ms": 120.0},
    ]

    paired = compute_paired_comparison(baseline, adaptive)
    assert paired["paired_by"] == "case_id"
    assert paired["evaluated_pairs"] == 2
    assert paired["adaptive_wins"] == 1
    assert paired["ties"] == 1
    assert paired["losses"] == 0
    assert paired["both_correct"] == 1
    assert paired["adaptive_only_correct_case_ids"] == ["b"]
    assert paired["baseline_only_correct_case_ids"] == []
    assert set(paired["unpaired_case_ids"]) == {"only_base", "only_adapt"}
    assert paired["missing_or_failed_pairs"] == 2
    assert paired["accuracy_delta_paired_mean"] == 0.5


def test_paired_comparison_positional_fallback_when_ids_absent():
    """Legacy unit-test fixtures without case_id continue to use positional pairing cleanly."""
    baseline = [{"correctness": "incorrect"}, {"correctness": "correct"}]
    adaptive = [{"correctness": "correct"}, {"correctness": "correct"}]
    paired = compute_paired_comparison(baseline, adaptive)
    assert paired["paired_by"] == "positional"
    assert paired["evaluated_pairs"] == 2
    assert paired["adaptive_wins"] == 1
    assert paired["ties"] == 1
    assert paired["losses"] == 0


# ---------------------------------------------------------------------------
# 5. Missing costs + JSON / Markdown / Frontend semantic agreement
# ---------------------------------------------------------------------------


def test_missing_cost_never_treated_as_zero_and_report_matches_markdown_and_ui(tmp_path: Path):
    """Unknown costs set total_cost_usd=None; JSON, Markdown, and UI expectations stay aligned."""
    baseline = [
        {
            "case_id": "c1",
            "category": "general",
            "status": "completed",
            "correctness": "correct",
            "correctness_method": "exact_normalized",
            "elapsed_ms": 120.0,
            "cost_usd": None,
            "cost_basis": "unavailable",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "execution_mode": "live",
        },
        {
            "case_id": "c2",
            "category": "general",
            "status": "timed_out",
            "correctness": "incorrect",
            "correctness_method": "execution_timed_out",
            "stop_reason": "global_timeout",
            "elapsed_ms": 60000.0,
            "cost_usd": 0.004,
            "cost_basis": "metered",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "execution_mode": "timed_out",
        },
    ]
    adaptive = [
        {
            "case_id": "c1",
            "category": "general",
            "status": "completed",
            "correctness": "correct",
            "correctness_method": "exact_normalized",
            "elapsed_ms": 90.0,
            "cost_usd": 0.002,
            "cost_basis": "metered",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "execution_mode": "live",
        },
        {
            "case_id": "c2",
            "category": "general",
            "status": "completed",
            "correctness": "correct",
            "correctness_method": "exact_normalized",
            "elapsed_ms": 200.0,
            "cost_usd": 0.003,
            "cost_basis": "metered",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "execution_mode": "live",
        },
    ]

    budget_policy: dict[str, Any] = {
        "benchmark_max_cost_usd": 5.0,
        "per_run_default_max_cost_usd": 0.50,
        "per_run_default_max_latency_ms": 30000,
        "per_run_default_max_model_calls": 6,
        "budget_violation_definition": "budget_overspend or budget_exhausted (excludes max_escalations_reached)",
    }

    report = generate_report(
        dataset_version="1.0.0",
        baseline_results=baseline,
        adaptive_results=adaptive,
        output_dir=str(tmp_path),
        comparison_mode="controlled",
        expected_case_ids=["c1", "c2"],
        budget_policy=budget_policy,
    )

    assert report["evaluator_version"] == EVALUATOR_VERSION
    assert report["budget_policy"]["benchmark_max_cost_usd"] == 5.0
    assert report["budget_policy"]["per_run_default_max_cost_usd"] == 0.50

    b_agg = report["baseline"]
    assert b_agg["missing_cost_case_count"] == 1
    assert b_agg["total_cost_usd"] is None
    assert b_agg["known_cost_total_usd"] == 0.004
    assert b_agg["timed_out_case_count"] == 1
    assert b_agg["failed_case_count"] == 0
    assert b_agg["failure_rate"] == 0.0  # failures exclude timeouts
    assert b_agg["completed_only_p50_latency_ms"] == 120.0

    md_text = Path(report["markdown_path"]).read_text(encoding="utf-8")
    assert EVALUATOR_VERSION in md_text
    assert "Latency Population:" in md_text
    assert "| Total Cost (USD) | N/A" in md_text  # Baseline missing cost shown as N/A, never $0.0000

    # Verify JSON on disk matches returned report structure
    disk_json = json.loads(Path(report["json_path"]).read_text(encoding="utf-8"))
    assert disk_json["evaluator_version"] == EVALUATOR_VERSION
    assert disk_json["baseline"]["total_cost_usd"] is None
    assert (
        disk_json["baseline"]["latency_population"]
        == "all_attempted_with_elapsed_ms (completed + abstained + failed + timed_out)"
    )


def test_frontend_presentation_and_ui_semantic_parity():
    """Verify frontend benchmark tooltips and CI helpers match Phase 4 backend semantics."""
    repo_root = Path(__file__).resolve().parent.parent
    benchmark_tsx = (repo_root / "apps" / "web" / "src" / "app" / "benchmark" / "page.tsx").read_text(encoding="utf-8")
    presentation_ts = (repo_root / "apps" / "web" / "src" / "lib" / "presentation.ts").read_text(encoding="utf-8")

    # Failure Rate tooltip must explicitly clarify exclusion of timeouts & abstentions, and Timeout Rate must be displayed
    assert "excludes timeouts and abstentions" in benchmark_tsx
    assert "Timeout Rate" in benchmark_tsx
    assert "max_escalations_reached" not in benchmark_tsx or "excludes" in benchmark_tsx

    # Frontend significance summary must align with backend statistical significance (bootstrap CI when available)
    assert "accuracy_delta_bootstrap_ci95" in presentation_ts

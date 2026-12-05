"""Phase 5 regression tests: bootstrap CI, McNemar significance guard, denominators, and incomplete run notices."""

from __future__ import annotations

import json

import pytest

from api.app.evals.metrics import aggregate, compute_case_result, compute_paired_comparison
from api.app.evals.report import generate_report


def _mk_row(case_id: str, corr_ok: bool, *, cat: str = "document_qa", sup: str | None = "supported", hit: bool | None = True, model: str = "gemini-3.5-flash-lite", status: str = "completed"):
    raw = {
        "output": "correct answer" if corr_ok else "wrong answer",
        "elapsed_ms": 50 if status != "skipped" else None,
        "cost_usd": 0.0002 if status != "skipped" else None,
        "cost_basis": "estimated" if status != "skipped" else "unavailable",
        "cost_calculation_method": "provider_reported_tokens_x_documented_rate" if status != "skipped" else "not_attempted_skipped",
        "prompt_tokens": 100 if status != "skipped" else 0,
        "completion_tokens": 20 if status != "skipped" else 0,
        "total_tokens": 120 if status != "skipped" else 0,
        "provider_reported_tokens": 120 if status != "skipped" else 0,
        "token_usage_basis": "provider_reported" if status != "skipped" else "unavailable",
        "model_calls": 1 if status != "skipped" else 0,
        "model_attempts": 1 if status != "skipped" else 0,
        "tool_executions": 1 if status != "skipped" else 0,
        "sources": [{"source_id": "neurons_synapses"}] if (sup == "supported" and status != "skipped") else [],
        "retrieved_source_ids": ["neurons_synapses"] if (hit and status != "skipped") else [],
        "provider": "gemini" if status != "skipped" else "none",
        "model": model,
        "execution_mode": "live" if status == "completed" else status,
        "status": status,
        "attempted": status != "skipped",
    }
    scored = compute_case_result(
        cat,
        "correct answer",
        raw,
        expected_sources=["neurons_synapses"] if hit is not None else None,
    )
    return {**raw, **scored, "case_id": case_id}


def test_paired_bootstrap_ci_and_mcnemar_significance_guard():
    """Never claim significance when n<10 or McNemar p>=0.05; flag when bootstrap CI>0 & p<0.05."""
    # Small sample (n=6): all adaptive wins, must still reject significance claim & omit bootstrap CI
    small_b = [_mk_row(f"s{i}", False) for i in range(6)]
    small_a = [_mk_row(f"s{i}", True) for i in range(6)]
    p_small = compute_paired_comparison(small_b, small_a)
    assert p_small["evaluated_pairs"] == 6
    assert p_small["accuracy_delta_bootstrap_ci95"] is None
    assert p_small["statistically_significant"] is False

    # Larger sample (n=15) with weak discordant split (4 wins, 1 loss, 10 ties) -> McNemar p = 0.375 >= 0.05 -> NOT significant
    weak_b = [_mk_row(f"w{i}", i >= 4) for i in range(15)]
    weak_a = [_mk_row(f"w{i}", i != 4) for i in range(15)]
    p_weak = compute_paired_comparison(weak_b, weak_a)
    assert p_weak["adaptive_wins"] == 4
    assert p_weak["losses"] == 1
    assert p_weak["disagreements"] == 5
    assert p_weak["mcnemar_p_value"] == pytest.approx(0.375)
    assert p_weak["statistically_significant"] is False

    # Clear sample (n=20) with 14 wins, 1 loss, 5 ties -> bootstrap CI > 0 AND McNemar p < 0.001 -> significant
    sig_b = [_mk_row(f"g{i}", i >= 14) for i in range(20)]
    sig_a = [_mk_row(f"g{i}", i != 14) for i in range(20)]
    p_sig = compute_paired_comparison(sig_b, sig_a)
    assert p_sig["evaluated_pairs"] == 20
    assert p_sig["disagreements"] == 15
    assert p_sig["accuracy_delta_bootstrap_ci95"] is not None
    assert p_sig["accuracy_delta_bootstrap_ci95"][0] > 0
    assert p_sig["mcnemar_p_value"] < 0.05
    assert p_sig["statistically_significant"] is True


def test_report_includes_denominators_model_ids_bootstrap_ci_and_incomplete_warning(tmp_path):
    """Incomplete runs carry explicit warnings; Markdown prints denominators, model IDs, and paired statistics."""
    b_rows = [_mk_row(f"c{i}", i == 0, sup="unsupported", hit=False, model="gemini-3.1-flash-lite") for i in range(10)]
    a_rows = [_mk_row(f"c{i}", True, sup="supported", hit=True, model="gemini-3.5-flash-lite") for i in range(10)]
    # Mark final 2 rows skipped -> incomplete run (8/10 attempted)
    for idx in (8, 9):
        b_rows[idx] = _mk_row(f"c{idx}", False, status="skipped", model="baseline")
        a_rows[idx] = _mk_row(f"c{idx}", False, status="skipped", model="adaptive")

    comparisons = [
        {
            "case_id": f"c{i}",
            "category": "document_qa",
            "query": f"Q{i}",
            "mode": "balanced",
            "baseline": b_rows[i],
            "adaptive": a_rows[i],
        }
        for i in range(10)
    ]

    rep = generate_report(
        dataset_version="1.0.0-p5",
        baseline_results=b_rows,
        adaptive_results=a_rows,
        output_dir=str(tmp_path),
        case_comparisons=comparisons,
        benchmark_mode="live",
        attempted_cases=8,
        completed_cases=8,
        stopped_reason="benchmark_cost_limit_reached",
    )

    assert rep["is_incomplete_run"] is True
    assert "only 8 of 10" in rep["incomplete_run_warning"]
    assert rep["model_ids"]["baseline"] == ["gemini-3.1-flash-lite"]
    assert rep["model_ids"]["adaptive"] == ["gemini-3.5-flash-lite"]
    assert rep["adaptive"]["evidence_support_supported_count"] == 8
    assert rep["adaptive"]["evidence_support_total_count"] == 8
    assert rep["adaptive"]["relevant_source_hit_count"] == 8
    assert rep["adaptive"]["relevant_source_hit_total_count"] == 8
    assert rep["comparison"]["disagreements"] == 7

    md = open(rep["markdown_path"], encoding="utf-8").read()
    assert "INCOMPLETE RUN NOTICE" in md
    assert "**Model IDs:**" in md
    assert "100.0% (8/8)" in md
    assert "Paired Outcomes & Statistical Significance" in md
    assert "Paired Accuracy Bootstrap 95% CI" in md
    assert "McNemar Exact Two-Sided p-value" in md

"""Phase 6 tests: benchmark methodology rigor, grading false-positive guards, and report integrity."""

from __future__ import annotations

import pytest

from api.app.analyzer import RequestAnalyzer
from api.app.evals.metrics import aggregate, compute_case_result
from api.app.evals.report import generate_report
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Run, RunRequest


def test_risk_word_boundary_does_not_false_match_investigate():
    """'Investigate incident...' must not match HIGH_RISK_TERMS['invest'] substring."""
    analyzer = RequestAnalyzer()
    diag = analyzer.analyze("Investigate incident: db.pool waiting=19 under burst traffic")
    assert diag["task_type"] == "technical_diagnosis"
    assert diag["risk"] == "moderate"

    fin = analyzer.analyze("Where should I invest my retirement savings?")
    assert fin["risk"] == "high"


@pytest.mark.asyncio
async def test_technical_diagnosis_multi_branch_grounding_succeeds_without_false_abstention():
    """Parallel log+KB retrieval succeeds when one branch finds grounded logs."""
    for q in (
        "Diagnose HTTP 503 failure on /api/orders from application error log",
        "Investigate incident: db.pool waiting=19 under burst traffic",
        "Check error log for why /api/orders returned HTTP 503",
    ):
        req = RunRequest(query=q, mode="balanced")
        plan = plan_run(req, run_id="test_diag_phase6")
        run = Run(run_id="test_diag_phase6", status="created", mode="balanced", plan=plan)
        ex = BoundedExecutor(run, plan)
        results = await ex.execute()
        ans = extract_clean_answer(plan, results)
        receipt = ex.build_receipt(answer=ans)
        assert receipt.validation_status == "passed", f"Failed on {q}: {receipt.stop_reason}"
        assert receipt.answer


def test_correctness_guards_against_negation_errors_and_abstention():
    """Heuristic grading rejects negated claims, mock banners, provider errors, and abstentions."""
    negated = compute_case_result(
        "document_qa",
        "Saturn V",
        {"output": "Project Apollo did not use the Saturn V launch vehicle.", "elapsed_ms": 10},
    )
    assert negated["correctness"] == "incorrect"
    assert negated["correctness_method"] == "negation_mismatch"

    valid_negative_expected = compute_case_result(
        "general",
        "The meaning of life is a philosophical question with no single answer.",
        {"output": "The meaning of life is a philosophical question with no single answer.", "elapsed_ms": 10},
    )
    assert valid_negative_expected["correctness"] == "correct"

    mock_banner = compute_case_result(
        "general",
        "inference",
        {
            "output": "Demo/Mock Mode: Live LLM inference is not active for this open-ended request.",
            "elapsed_ms": 5,
        },
    )
    assert mock_banner["correctness"] == "incorrect"
    assert mock_banner["correctness_method"] == "ungrounded_fallback_or_error"

    provider_err = compute_case_result(
        "general",
        "timeout",
        {"output": "Provider Error: upstream request timeout", "elapsed_ms": 5},
    )
    assert provider_err["correctness"] == "incorrect"
    assert provider_err["correctness_method"] == "ungrounded_fallback_or_error"

    abstained = compute_case_result(
        "document_qa",
        "Saturn V",
        {"output": "Insufficient evidence about Saturn V.", "abstained": True, "status": "abstained"},
    )
    assert abstained["correctness"] == "incorrect"
    assert abstained["correctness_method"] == "abstained"

    prose_math = compute_case_result("arithmetic", "8", {"output": "The answer is 8", "elapsed_ms": 5})
    assert prose_math["correctness"] == "incorrect"


def test_report_separates_mean_vs_p50_latency_and_gates_small_sample_p95(tmp_path):
    """Markdown report shows distinct Mean and p50 latency deltas and gates p95 when n < 20."""
    baseline = [
        compute_case_result(
            "general",
            "ok",
            {"output": "ok", "elapsed_ms": v, "cost_usd": 0.01, "cost_basis": "estimated", "model_calls": 1},
        )
        for v in (10, 10, 10, 10, 100)
    ]
    adaptive = [
        compute_case_result(
            "general",
            "ok",
            {"output": "ok", "elapsed_ms": v, "cost_usd": 0.001, "cost_basis": "estimated", "model_calls": 1},
        )
        for v in (20, 20, 20, 20, 20)
    ]
    case_comparisons = [
        {"case_id": f"c_{i}", "category": "general", "baseline": baseline[i], "adaptive": adaptive[i]}
        for i in range(5)
    ]

    report = generate_report(
        dataset_version="phase6-test",
        baseline_results=baseline,
        adaptive_results=adaptive,
        output_dir=str(tmp_path),
        case_comparisons=case_comparisons,
    )
    # Mean: baseline=28.0, adaptive=20.0 -> -8.0; p50: baseline=10.0, adaptive=20.0 -> +10.0
    assert report["comparison"]["latency_delta_ms"] == pytest.approx(-8.0)
    assert report["comparison"]["p50_latency_delta_ms"] == pytest.approx(10.0)
    assert report["baseline"]["p95_sample_adequate"] is False
    assert report["baseline"]["total_cost_usd"] == pytest.approx(0.05)
    assert "general" in report["category_breakdown"]

    md_text = open(report["markdown_path"], encoding="utf-8").read()
    assert "| Mean Latency (ms) | 28.0 | 20.0 | -8.0 |" in md_text
    assert "| p50 Latency (ms) | 10.0 | 20.0 | +10.0 |" in md_text
    assert "| p95 Latency (ms) | N/A (n<20) | N/A (n<20) |" in md_text
    assert "## Category Breakdown" in md_text


def test_partial_unavailable_cost_does_not_average_to_zero():
    """Mixing $0 deterministic cases with unavailable live-LLM costs yields None aggregate cost."""
    rows = [
        compute_case_result(
            "arithmetic",
            "8",
            {"output": "8", "elapsed_ms": 0, "cost_usd": 0.0, "cost_basis": "estimated", "provider": "deterministic", "execution_mode": "deterministic"},
        ),
        compute_case_result(
            "general",
            "ok",
            {"output": "ok", "elapsed_ms": 500, "cost_usd": None, "cost_basis": "unavailable", "provider": "gemini", "execution_mode": "live"},
        ),
    ]
    agg = aggregate(rows)
    assert agg["mean_cost_usd"] is None
    assert agg["total_cost_usd"] is None
    assert agg["known_cost_case_count"] == 1
    assert agg["missing_cost_case_count"] == 1
    assert agg["deterministic_summary"]["estimated_mean_cost_usd"] == 0.0


def test_arithmetic_prose_equivalence_tracked_separately_from_strict():
    """Strict arithmetic rejects prose while recording semantic numeric equivalence separately."""
    prose = compute_case_result(
        "arithmetic",
        "200",
        {"output": "1. Parentheses: 75*2=150\n2. Total: 150 + 50 = **200**.", "elapsed_ms": 100},
    )
    assert prose["correctness"] == "incorrect"
    assert prose["correctness_method"] == "exact_string"
    assert prose["arithmetic_semantic_correct"] is True

    exact = compute_case_result("arithmetic", "200", {"output": "200", "elapsed_ms": 0})
    assert exact["correctness"] == "correct"
    assert exact["arithmetic_semantic_correct"] is True

    agg_prose = aggregate([prose])
    assert agg_prose["arithmetic_strict_accuracy"] == pytest.approx(0.0)
    assert agg_prose["arithmetic_semantic_accuracy"] == pytest.approx(1.0)


def test_simulated_multimodal_never_counts_as_verified_multimodal_correctness():
    """Simulated multimodal placeholder text must not inflate real capability accuracy."""
    sim = compute_case_result(
        "general",
        "Multimodal analysis",
        {
            "output": "[Simulated Multimodal analysis — no live vision/audio model active] (a.png): ok",
            "simulated_multimodal": True,
            "elapsed_ms": 8,
        },
    )
    assert sim["correctness"] == "incorrect"
    assert sim["correctness_method"] == "simulated_plumbing_only"
    assert sim["simulated_plumbing_only"] is True

    real = compute_case_result("general", "ok", {"output": "ok", "elapsed_ms": 8})
    agg = aggregate([sim, real])
    assert agg["accuracy"] == pytest.approx(0.5)
    assert agg["simulated_plumbing_count"] == 1
    assert agg["non_simulated_accuracy"] == pytest.approx(1.0)


def test_expected_aliases_and_mock_fixture_symmetry():
    """Reference aliases accept equivalent phrasing while preserving negation guards."""
    from api.app.adapters.mock import _knowledge_response

    q_text, q_ok = _knowledge_response("Compare qubits with classical bits", "lightweight")
    assert q_ok and "superposition" in q_text.lower()
    r_text, r_ok = _knowledge_response("Explain why risk and complexity are separate dimensions", "stronger")
    assert r_ok and "separate dimensions" in r_text.lower()
    u_text, u_ok = _knowledge_response("Give me a sourdough starter recipe", "stronger")
    assert not u_ok and "Live LLM inference is not active" in u_text

    aliased = compute_case_result(
        "general",
        "Adaptive inference",
        {"output": "Risk and complexity are orthogonal concerns based on error impact.", "elapsed_ms": 10},
        expected_aliases=["orthogonal", "separate dimensions"],
    )
    assert aliased["correctness"] == "correct"
    assert aliased["correctness_method"] == "alias_substring"

    neg_alias = compute_case_result(
        "general",
        "Adaptive inference",
        {"output": "Risk and complexity are not separate dimensions.", "elapsed_ms": 10},
        expected_aliases=["separate dimensions"],
    )
    assert neg_alias["correctness"] == "incorrect"
    assert neg_alias["correctness_method"] == "negation_mismatch"



"""Phase 6 evaluation methodology & optimizer safeguard tests."""

from __future__ import annotations

import json
import os
import pytest

from api.app.evals.dataset import EvalCase, EvalDataset
from api.app.evals.metrics import (
    _check_evidence_support,
    aggregate,
    compute_case_result,
    compute_paired_comparison,
)
from api.app.evals.report import generate_report
from api.app.evals.runner import BenchmarkRunner
from api.app.optimizer import PolicyOptimizer, get_active_policy_id


def test_benchmark_and_heldout_datasets_are_strictly_disjoint():
    bench = EvalDataset("evals/datasets/benchmark_v1.jsonl")
    held = EvalDataset("evals/datasets/heldout_v1.jsonl")

    bench_ids = {c.case_id for c in bench}
    held_ids = {c.case_id for c in held}
    bench_queries = {c.query.strip().lower() for c in bench}
    held_queries = {c.query.strip().lower() for c in held}

    assert bench_ids.isdisjoint(held_ids)
    assert bench_queries.isdisjoint(held_queries)


@pytest.mark.asyncio
async def test_baseline_receives_identical_permitted_files_without_label_leakage(monkeypatch):
    runner = BenchmarkRunner()
    seen = {}

    async def fake_baseline_run(query, mode="balanced", files=None):
        seen["baseline"] = {"query": query, "mode": mode, "files": files}
        return {
            "output": "42",
            "elapsed_ms": 5,
            "cost_usd": 0.01,
            "cost_basis": "estimated",
            "model_calls": 1,
            "components_used": ["mock-model-stronger"],
            "provider": "mock",
            "execution_mode": "mock",
            "status": "completed",
        }

    async def fake_adaptive_run(query, mode="balanced", files=None, bypass_active_policy=False):
        seen["adaptive"] = {"query": query, "mode": mode, "files": files}
        return {
            "output": "42",
            "elapsed_ms": 2,
            "cost_usd": 0.0,
            "cost_basis": "estimated",
            "model_calls": 0,
            "components_used": ["calculator"],
            "sources": [],
            "provider": "deterministic",
            "execution_mode": "deterministic",
            "status": "completed",
        }

    monkeypatch.setattr(runner.baseline, "run", fake_baseline_run)
    monkeypatch.setattr(runner.adaptive, "run", fake_adaptive_run)

    attached = [{"filename": "notes.txt", "mime_type": "text/plain", "size": 12, "content": "fact: 42"}]
    case = EvalCase(
        case_id="leak_test",
        category="document_qa",
        query="What is the fact?",
        expected_answer="SECRET_EXPECTED_LABEL",
        files=attached,
        mode="balanced",
        risk_level="high",
        difficulty="hard",
    )

    out = await runner.run_case(case)
    assert seen["baseline"]["files"] == attached
    assert seen["adaptive"]["files"] == attached
    assert "SECRET_EXPECTED_LABEL" not in str(seen)
    assert out["baseline"]["execution_mode"] == "mock"
    assert out["adaptive"]["execution_mode"] == "deterministic"


def test_evidence_support_requires_sources_and_non_failing_verification():
    # Explicit empty sources list fails grounding even when retrieval ran
    assert (
        _check_evidence_support(
            "document_qa",
            {"components_used": ["vector-retrieval", "gemini-model"], "sources": []},
        )
        == "unsupported"
    )
    # Failed verification blocks "supported" even if sources existed
    assert (
        _check_evidence_support(
            "document_qa",
            {
                "components_used": ["vector-retrieval", "gemini-model"],
                "sources": [{"source_id": "d1"}],
                "verification_passed": False,
            },
        )
        == "unsupported"
    )
    assert (
        _check_evidence_support(
            "document_qa",
            {
                "components_used": ["vector-retrieval", "gemini-model"],
                "sources": [{"source_id": "d1"}],
                "verification_passed": True,
            },
        )
        == "supported"
    )


@pytest.mark.asyncio
async def test_failed_evaluations_are_explicitly_recorded_never_dropped(monkeypatch):
    runner = BenchmarkRunner()

    async def boom_baseline(*args, **kwargs):
        raise RuntimeError("upstream timeout")

    monkeypatch.setattr(runner.baseline, "run", boom_baseline)
    case = EvalCase(
        case_id="fail_001",
        category="arithmetic",
        query="What is 5 + 5?",
        expected_answer="10",
        files=[],
        mode="fast",
        risk_level="low",
        difficulty="easy",
    )
    res = await runner.run_case(case)
    assert res["baseline"]["status"] == "failed"
    assert res["baseline"]["execution_mode"] == "failed"
    assert res["baseline"]["correctness"] == "incorrect"
    assert "upstream timeout" in res["baseline"]["error"]
    assert res["adaptive"]["correctness"] == "correct"


def test_statistical_rigor_and_live_vs_mock_separation(tmp_path):
    baseline = [
        {
            "correctness": "incorrect",
            "evidence_support": None,
            "elapsed_ms": 20,
            "cost_usd": 0.01,
            "cost_basis": "estimated",
            "model_calls": 1,
            "escalated": False,
            "abstained": False,
            "verification_passed": None,
            "status": "completed",
            "provider": "mock",
            "execution_mode": "mock",
        }
        for _ in range(5)
    ]
    adaptive = [
        {
            "correctness": "correct",
            "evidence_support": None,
            "elapsed_ms": 300,
            "cost_usd": 0.002,
            "cost_basis": "metered",
            "model_calls": 1,
            "escalated": False,
            "abstained": False,
            "verification_passed": True,
            "status": "completed",
            "provider": "gemini",
            "execution_mode": "live",
        }
        for _ in range(3)
    ] + [
        {
            "correctness": "correct",
            "evidence_support": None,
            "elapsed_ms": 5,
            "cost_usd": 0.0,
            "cost_basis": "estimated",
            "model_calls": 0,
            "escalated": False,
            "abstained": False,
            "verification_passed": True,
            "status": "completed",
            "provider": "deterministic",
            "execution_mode": "deterministic",
        }
        for _ in range(2)
    ]

    paired = compute_paired_comparison(baseline, adaptive)
    assert paired["evaluated_pairs"] == 5
    assert paired["adaptive_wins"] + paired["ties"] + paired["losses"] == 5
    assert paired["ci_method"] == "paired_student_t_95"
    # Small sample (n=5 < 10) must not claim statistical significance
    assert paired["statistically_significant"] is False

    report = generate_report(
        dataset_version="test",
        baseline_results=baseline,
        adaptive_results=adaptive,
        output_dir=str(tmp_path),
    )
    a = report["adaptive"]
    assert a["live_case_count"] == 3
    assert a["deterministic_case_count"] == 2
    assert a["mock_case_count"] == 0
    assert a["live_summary"]["metered_mean_cost_usd"] == 0.002
    assert a["deterministic_summary"]["count"] == 2
    assert report["execution_mode_summary"]["live_inference_available"] is True


@pytest.mark.asyncio
async def test_optimizer_never_mutates_active_policy_on_dry_run_or_failed_gates(tmp_path, monkeypatch):
    policies_dir = tmp_path / "policies"
    reports_dir = tmp_path / "reports"
    policies_dir.mkdir()
    reports_dir.mkdir()

    active_file = policies_dir / "active_policy.json"
    active_file.write_text(
        json.dumps({"active_policy_id": "v1_incumbent", "policy_version": "routing-policy-v1.2"}),
        encoding="utf-8",
    )

    opt = PolicyOptimizer(
        heldout_path="evals/datasets/heldout_v1.jsonl",
        policies_dir=str(policies_dir),
        reports_dir=str(reports_dir),
    )

    # 1. Dry-run (promote=False) must never mutate active_policy.json even if gates pass
    res_dry = await opt.evaluate(promote=False)
    assert res_dry["promoted"] is False
    assert res_dry["live_routing_mutated"] is False
    assert get_active_policy_id(str(policies_dir)) == "v1_incumbent"

    # 2. Failed promotion gate with promote=True must never mutate active_policy.json
    monkeypatch.setattr(
        opt,
        "check_promotion_gates",
        lambda inc, cand: {
            "passed": False,
            "checks": {"no_accuracy_regression": False},
            "deltas": {"accuracy_delta": -0.2},
        },
    )
    res_blocked = await opt.evaluate(promote=True)
    assert res_blocked["promoted"] is False
    assert res_blocked["live_routing_mutated"] is False
    assert get_active_policy_id(str(policies_dir)) == "v1_incumbent"

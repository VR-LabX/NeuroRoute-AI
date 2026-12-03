"""Phase E regression suite covering fast paths, retrieval, dependencies, recovery, budgets, and eval rigor."""

from __future__ import annotations

import json
import os
from unittest.mock import patch
from uuid import uuid4

import pytest

import api.app.main  # noqa: F401
from api.app.adapters.base import registry as adapter_registry
from api.app.evals.dataset import EvalCase, EvalDataset
from api.app.evals.report import generate_report
from api.app.evals.runner import BenchmarkRunner
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


@pytest.mark.asyncio
async def test_calculator_fast_path_zero_model_calls():
    req = RunRequest(query="Evaluate (144 / 12) * 7 + 25", mode="fast")
    plan = plan_run(req, f"reg-calc-{uuid4().hex[:6]}")
    assert [n.component for n in plan.nodes] == ["calculator"]

    run = Run(run_id=plan.run_id, mode="fast", plan=plan)
    ex = BoundedExecutor(run, plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert results[plan.nodes[0].node_id].output["result"] == 109
    assert receipt.model_calls == 0
    assert receipt.live_model_calls == 0
    assert receipt.simulated_model_calls == 0
    assert receipt.tool_executions == 1


@pytest.mark.asyncio
async def test_simple_request_minimal_routing():
    req = RunRequest(query="Explain what HTTP caching headers do in two sentences.", mode="balanced")
    plan = plan_run(req, f"reg-simple-{uuid4().hex[:6]}")
    assert len(plan.nodes) == 1
    assert plan.nodes[0].component_type == "model"
    assert not any(n.component_type in ("retrieval", "verifier") for n in plan.nodes)


@pytest.mark.asyncio
async def test_document_retrieval_with_source_provenance():
    doc_bytes = b"NeuroRoute enforces a hard cap of 10 nodes and 30000ms timeout."
    req = RunRequest(
        query="Verify from uploaded document: what hard cap does NeuroRoute specify?",
        mode="balanced",
        files=[
            {
                "filename": "spec.txt",
                "mime_type": "text/plain",
                "size": len(doc_bytes),
                "content": doc_bytes.decode("utf-8"),
            }
        ],
    )
    plan = plan_run(req, f"reg-doc-{uuid4().hex[:6]}")
    assert any(n.component_type == "retrieval" for n in plan.nodes)
    ret_node = next(n for n in plan.nodes if n.component_type == "retrieval")
    gen_node = next(n for n in plan.nodes if n.component_type == "model")
    assert ret_node.node_id in gen_node.depends_on

    run = Run(run_id=plan.run_id, mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert len(receipt.citations) >= 1
    assert receipt.citations[0]["title"] == "spec.txt"
    assert "10 nodes" in (receipt.answer or "")


@pytest.mark.asyncio
async def test_complex_request_dependencies_and_verification():
    req = RunRequest(
        query="Diagnose production HTTP 503 error log for PostgreSQL pool timeout and recommend fix.",
        mode="high_assurance",
    )
    plan = plan_run(req, f"reg-complex-{uuid4().hex[:6]}")
    roles = [n.agent_role for n in plan.nodes]
    assert roles.count("research") >= 2
    assert "solver" in roles
    assert "verifier" in roles

    research_ids = [n.node_id for n in plan.nodes if n.agent_role == "research"]
    solver = next(n for n in plan.nodes if n.agent_role == "solver")
    verifier = next(n for n in plan.nodes if n.agent_role == "verifier")
    for rid in research_ids:
        assert rid in solver.depends_on
    assert solver.node_id in verifier.depends_on

    run = Run(run_id=plan.run_id, mode="high_assurance", plan=plan)
    ex = BoundedExecutor(run, plan)
    results = await ex.execute()
    receipt = ex.build_receipt()

    assert results[verifier.node_id].status == "completed"
    assert receipt.tool_executions >= 3


@pytest.mark.asyncio
async def test_verification_failure_and_bounded_recovery():
    req = RunRequest(query="Explain CAP theorem consistency tradeoffs.", mode="balanced")
    plan = plan_run(req, f"reg-rec-{uuid4().hex[:6]}")
    plan.max_retries = 1
    solver = next(n for n in plan.nodes if n.component_type == "model")
    solver.component = "mock-model"

    run = Run(run_id=plan.run_id, mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)
    orig_exec = ex._execute_once

    async def fail_first(node, prior_results):
        if node.node_id == solver.node_id:
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                output={"text": "unsure", "simulated_low_confidence": True},
                provider="mock",
                duration_ms=5,
            )
        return await orig_exec(node, prior_results)

    with patch.object(ex, "_execute_once", side_effect=fail_first):
        await ex.execute()
    receipt = ex.build_receipt()

    assert len(receipt.escalation_history) == 1
    assert receipt.stop_reason in ("completed_after_escalation", "escalation_incomplete", "completed")


@pytest.mark.asyncio
async def test_budget_exhaustion_and_abstention():
    plan = Plan(
        run_id=f"reg-budget-{uuid4().hex[:6]}",
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                input={"prompt": "Provide detailed systems analysis."},
            )
        ],
        dependencies={"query": "Provide detailed systems analysis.", "max_cost_usd": 0.0},
        max_retries=2,
        route=["mock-model"],
    )
    run = Run(run_id=plan.run_id, mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)

    async def low_conf(node, prior_results):
        return NodeResult(
            node_id=node.node_id,
            status="completed",
            output={"text": "partial", "simulated_low_confidence": True},
            provider="mock",
            duration_ms=4,
        )

    with patch.object(ex, "_execute_once", side_effect=low_conf):
        await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.stop_reason == "budget_exhausted"
    assert receipt.validation_status == "abstained"


@pytest.mark.asyncio
async def test_eval_matched_case_ids_mock_billing_disclaimer_and_small_sample(tmp_path):
    mini_dataset = tmp_path / "mini.jsonl"
    cases = [
        {
            "__meta__": True,
            "version": "test-mini",
            "name": "Mini Regression Dataset",
        },
        {
            "case_id": "case_calc_1",
            "category": "arithmetic",
            "query": "What is 6 * 7?",
            "expected_answer": "42",
            "files": [],
            "mode": "fast",
            "risk_level": "low",
            "difficulty": "easy",
        },
        {
            "case_id": "case_doc_1",
            "category": "document_qa",
            "query": "Verify from uploaded doc: what port does the service listen on?",
            "expected_answer": "8080",
            "files": [
                {
                    "filename": "cfg.txt",
                    "mime_type": "text/plain",
                    "size": 42,
                    "content": "The HTTP service listens on TCP port 8080.",
                }
            ],
            "mode": "balanced",
            "risk_level": "low",
            "difficulty": "moderate",
        },
    ]
    mini_dataset.write_text("\n".join(json.dumps(row) for row in cases), encoding="utf-8")

    runner = BenchmarkRunner()
    result = await runner.run_dataset(
        str(mini_dataset), output_dir=str(tmp_path / "mini_reports")
    )

    assert result["total_cases"] == 2
    assert [row["case_id"] for row in result["cases"]] == ["case_calc_1", "case_doc_1"]
    for row in result["cases"]:
        assert row["baseline_case_id"] == row["case_id"]
        assert row["adaptive_case_id"] == row["case_id"]
        assert "model_calls" in row["adaptive"]
        assert "tool_executions" in row["adaptive"]

    exec_summary = result["execution_mode_summary"]
    assert exec_summary["live_inference_available"] is False
    assert "not represent actual provider billing" in exec_summary["limitation_note"].lower()
    assert exec_summary["small_sample"] is True
    assert "insufficient for strong statistical conclusions" in exec_summary["sample_size_warning"].lower()
    assert result["comparison"]["statistically_significant"] is False
    assert result["adaptive_summary"]["deterministic_case_count"] == 1
    assert result["adaptive_summary"]["mock_case_count"] == 1

    # Missing metrics in comparison report must remain None rather than zero
    missing_report = generate_report(
        dataset_version="missing-test",
        baseline_results=[
            {
                "correctness": None,
                "evidence_support": None,
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "tool_executions": 0,
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "status": "failed",
                "provider": "error",
                "execution_mode": "failed",
            }
        ],
        adaptive_results=[
            {
                "correctness": "correct",
                "evidence_support": None,
                "elapsed_ms": 5,
                "cost_usd": 0.0,
                "cost_basis": "estimated",
                "model_calls": 0,
                "tool_executions": 1,
                "escalated": False,
                "abstained": False,
                "verification_passed": True,
                "status": "completed",
                "provider": "deterministic",
                "execution_mode": "deterministic",
            }
        ],
        output_dir=str(tmp_path / "reports"),
    )
    assert missing_report["baseline"]["mean_cost_usd"] is None
    assert missing_report["comparison"]["cost_delta_usd"] is None
    assert missing_report["comparison"]["latency_delta_ms"] is None


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_PROVIDER_TESTS") != "1" or not os.environ.get("GEMINI_API_KEY"),
    reason="Opt-in live eval test skipped unless RUN_LIVE_PROVIDER_TESTS=1 and GEMINI_API_KEY are set",
)
@pytest.mark.asyncio
async def test_live_provider_eval_opt_in(tmp_path):
    ds_file = tmp_path / "live_one.jsonl"
    ds_file.write_text(
        json.dumps({"__meta__": True, "version": "live-smoke"})
        + "\n"
        + json.dumps(
            {
                "case_id": "live_gen_1",
                "category": "general",
                "query": "In one short sentence, what does HTTP 429 mean?",
                "expected_answer": "rate limit",
                "files": [],
                "mode": "balanced",
                "risk_level": "low",
                "difficulty": "easy",
            }
        ),
        encoding="utf-8",
    )
    old_pytest_env = os.environ.pop("PYTEST_CURRENT_TEST", None)
    try:
        with patch.dict(os.environ, {"USE_LIVE_GEMINI": "true", "LIVE_PROVIDER": "gemini"}, clear=False):
            from api.app.adapters.gemini import GeminiAdapter
            from api.app.evals.baseline import FixedBaselinePipeline

            GeminiAdapter(name="gemini-model-light", tier="lightweight")
            GeminiAdapter(name="gemini-model", tier="stronger")

            runner = BenchmarkRunner()
            runner.baseline = FixedBaselinePipeline(prefer_live=True)
            out = await runner.run_dataset(str(ds_file))
            assert out["adaptive_summary"]["live_case_count"] == 1
    finally:
        if old_pytest_env is not None:
            os.environ["PYTEST_CURRENT_TEST"] = old_pytest_env

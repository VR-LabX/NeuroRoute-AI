"""Tests covering upgraded routing, gateway, multimodal, recovery, and benchmark."""

import pytest
from fastapi.testclient import TestClient

from api.app.analyzer import RequestAnalyzer
from api.app.evals.runner import BenchmarkRunner
from api.app.executor import BoundedExecutor, run_plan
from api.app.gateway import GatewayError, validate_and_process_files
from api.app.main import app
from api.app.planner import plan_run
from packages.shared_schemas.schemas import Run, RunRequest

client = TestClient(app)


def test_natural_language_arithmetic_routes_to_calculator():
    analyzer = RequestAnalyzer()
    res = analyzer.analyze("What is (144 / 12) * 7 + 25?")
    assert res["task_type"] == "arithmetic"
    assert res["extracted_expression"] == "(144 / 12) * 7 + 25"

    plan = plan_run(RunRequest(query="Calculate (15 + 25) * 3 - 10", mode="fast"), run_id="r_nl_math")
    assert plan.route == ["calculator"]
    assert plan.nodes[0].input["expression"] == "(15 + 25) * 3 - 10"


def test_gateway_rejects_oversized_and_bad_mime():
    with pytest.raises(GatewayError):
        validate_and_process_files([{"filename": "big.txt", "mime_type": "text/plain", "size": 10_000_000}])

    with pytest.raises(GatewayError):
        validate_and_process_files([{"filename": "bad.exe", "mime_type": "application/x-msdownload", "size": 100}])


@pytest.mark.asyncio
async def test_uploaded_document_flows_through_retrieval_to_answer():
    req = RunRequest(
        query="What does the uploaded file say about Project Apollo?",
        mode="balanced",
        files=[
            {
                "filename": "apollo.txt",
                "mime_type": "text/plain",
                "size": 120,
                "content": "Project Apollo achieved lunar landing using the Saturn V launch vehicle in 1969.",
            }
        ],
    )
    plan = plan_run(req, run_id="r_doc_upload")
    assert "mock-retrieval" in plan.route
    run = Run(run_id="r_doc_upload", mode="balanced")
    executor = BoundedExecutor(run, plan)
    await executor.execute()
    receipt = executor.build_receipt()
    assert receipt.validation_status == "passed"
    assert receipt.answer is not None
    assert "Saturn V" in receipt.answer
    assert any(c.get("title") == "apollo.txt" for c in receipt.citations)


@pytest.mark.asyncio
async def test_multimodal_plus_document_runs_parallel_heads():
    req = RunRequest(
        query="Summarize this document and uploaded image diagram",
        mode="balanced",
        files=[
            {"filename": "notes.txt", "mime_type": "text/plain", "size": 50, "content": "NeuroRoute routes tasks dynamically."},
            {"filename": "diagram.png", "mime_type": "image/png", "size": 500},
        ],
    )
    plan = plan_run(req, run_id="r_mm_par")
    assert "multimodal-processor" in plan.route
    assert "mock-retrieval" in plan.route
    # Both multimodal and retrieval should be root nodes (depends_on == [])
    heads = [n for n in plan.nodes if n.depends_on == []]
    assert len(heads) == 2

    run = Run(run_id="r_mm_par", mode="balanced")
    executor = BoundedExecutor(run, plan)
    await executor.execute()
    receipt = executor.build_receipt()
    assert receipt.validation_status == "passed"


def test_cost_constraint_downgrades_route():
    req = RunRequest(
        query="Explain quantum computing in detail",
        mode="high_assurance",
        max_cost_usd=0.003,
    )
    plan = plan_run(req, run_id="r_budget_downgrade")
    assert "mock-model-stronger" not in plan.route
    assert "mock-model" in plan.route
    assert plan.dependencies["analysis"]["estimated_cost_usd"] <= 0.003


@pytest.mark.asyncio
async def test_controlled_failure_triggers_real_escalation_and_recovery():
    req = RunRequest(
        query="[trigger-recovery] Verify NeuroRoute bounded escalation",
        mode="balanced",
    )
    plan = plan_run(req, run_id="r_recovery_e2e")
    assert plan.route == ["mock-model"]
    run = Run(run_id="r_recovery_e2e", mode="balanced")
    executor = BoundedExecutor(run, plan)
    await executor.execute()
    receipt = executor.build_receipt()
    assert receipt.evidence[0]["escalation_rounds"] >= 1
    assert "mock-model-stronger" in receipt.route
    assert receipt.validation_status == "passed"
    assert "Recovered high-assurance response" in (receipt.answer or "")


@pytest.mark.asyncio
async def test_benchmark_adaptive_beats_baseline():
    runner = BenchmarkRunner()
    result = await runner.run_dataset()
    b = result["baseline_summary"]
    a = result["adaptive_summary"]
    assert a["accuracy"] > b["accuracy"]
    assert a["mean_cost_usd"] < b["mean_cost_usd"]
    assert a["evidence_support_rate"] > b["evidence_support_rate"]
    assert a["escalation_rate"] > 0


def test_cors_and_health_adapters():
    resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    adapters = resp.json()["adapters"]
    assert "verifier" in adapters
    assert "multimodal-processor" in adapters
    assert "hf-model" in adapters


@pytest.mark.asyncio
async def test_technical_diagnosis_builds_parallel_logs_and_docs_dag():
    req = RunRequest(
        query="Analyze this production error: ConnectionTimeoutError after 5000ms on db.pool and recommend a fix",
        mode="balanced",
    )
    plan = plan_run(req, run_id="r_diag_parallel")
    assert plan.dependencies["task_type"] == "technical_diagnosis"
    retrieval_nodes = [n for n in plan.nodes if n.component == "mock-retrieval"]
    assert len(retrieval_nodes) == 2
    assert all(n.depends_on == [] for n in retrieval_nodes)
    assert "verifier" in plan.route

    run = Run(run_id="r_diag_parallel", mode="balanced")
    executor = BoundedExecutor(run, plan)
    await executor.execute()
    receipt = executor.build_receipt()
    assert receipt.validation_status == "passed"
    assert receipt.answer is not None
    assert "ConnectionTimeoutError" in receipt.answer
    assert len(receipt.citations) >= 1


def test_plan_preview_and_replay_proof_endpoints():
    # Preview endpoint (dry-run only)
    prev = client.post(
        "/api/plan/preview",
        json={"query": "What is (144 / 12) * 7 + 25?", "mode": "balanced"},
    )
    assert prev.status_code == 200
    pdata = prev.json()
    assert pdata["preview_only"] is True
    assert pdata["components"] == ["calculator"]

    # Create a real run, wait for completion, then test /api/runs and /replay
    create_resp = client.post(
        "/api/runs",
        json={"query": "What is (144 / 12) * 7 + 25?", "mode": "fast"},
    )
    assert create_resp.status_code == 200
    run_id = create_resp.json()["run_id"]

    import time as _time
    for _ in range(30):
        _time.sleep(0.05)
        st = client.get(f"/api/runs/{run_id}").json()
        if st["status"] in ("completed", "abstained", "failed"):
            break

    list_resp = client.get("/api/runs")
    assert list_resp.status_code == 200
    assert any(r["run_id"] == run_id for r in list_resp.json()["runs"])

    replay_resp = client.post(f"/api/runs/{run_id}/replay")
    assert replay_resp.status_code == 200
    rdata = replay_resp.json()
    assert rdata["recorded_run"]["source"] == "recorded_execution"
    assert rdata["counterfactuals"]["fixed_baseline"]["source"] == "experimental_rerun"
    assert rdata["deltas"]["cost_saved_vs_baseline_usd"] > 0
    assert len(rdata["proof_questions"]) == 4


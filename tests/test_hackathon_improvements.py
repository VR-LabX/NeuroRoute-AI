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


def test_fast_balanced_high_assurance_policies():
    query = "Explain how neural networks learn representations"
    p_fast = plan_run(RunRequest(query=query, mode="fast"), run_id="r_pol_fast")
    p_bal = plan_run(RunRequest(query=query, mode="balanced"), run_id="r_pol_bal")
    p_high = plan_run(RunRequest(query=query, mode="high_assurance"), run_id="r_pol_high")

    assert p_fast.timeout_ms < p_high.timeout_ms
    assert p_fast.route == ["mock-model"]
    assert p_bal.route == ["mock-model"]
    assert p_high.route == ["mock-model-stronger", "verifier"]

    # Diagnosis in fast mode skips verifier, whereas balanced/high_assurance include it
    diag_q = "Analyze this production error: ConnectionTimeoutError on db.pool"
    d_fast = plan_run(RunRequest(query=diag_q, mode="fast"), run_id="r_diag_fast")
    d_high = plan_run(RunRequest(query=diag_q, mode="high_assurance"), run_id="r_diag_high")
    assert "verifier" not in d_fast.route
    assert "verifier" in d_high.route


@pytest.mark.asyncio
async def test_budget_controller_enforces_model_calls_and_tokens():
    from api.app.budget import BudgetController
    from packages.shared_schemas.schemas import NodeResult

    bc = BudgetController(max_cost_usd=0.05, max_model_calls=1, max_tokens=20, timeout_ms=5000)
    assert bc.check_before_node("model", elapsed_ms=10) is None
    bc.record(
        "model",
        NodeResult(
            node_id="n1",
            status="completed",
            cost_usd=0.01,
            usage={"prompt_tokens": 10, "completion_tokens": 12},
        ),
    )
    violation = bc.check_before_node("model", elapsed_ms=20)
    assert violation is not None
    assert "max_model_calls" in violation or "max_tokens" in violation


@pytest.mark.asyncio
async def test_unavailable_hf_and_unknown_component(monkeypatch):
    from api.app.adapters.hf import HuggingFaceAdapter

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    monkeypatch.delenv("HF_STRONGER_MODEL", raising=False)
    monkeypatch.delenv("STRONGER_MODEL_ENDPOINT", raising=False)
    hf = HuggingFaceAdapter(name="hf-test-unconf", endpoint=None, model=None)
    assert hf.health_check() is False
    res = await hf.generate({"prompt": "hello"}, {"model": "hf-test-unconf"})
    assert res.cost_basis == "unavailable"
    assert "not configured" in res.output

    bad_resp = client.post(
        "/api/runs",
        json={"query": "hello", "mode": "balanced", "allowed_tools": ["nonexistent-tool"]},
    )
    assert bad_resp.status_code == 400


@pytest.mark.asyncio
async def test_executor_timeout_and_cancellation():
    import asyncio
    from packages.shared_schemas.schemas import Node, Plan

    plan = Plan(
        run_id="r_cancel_1",
        nodes=[
            Node(
                node_id="n1",
                component_type="model",
                component="mock-model-stronger",
                input={"prompt": "Explain quantum computing"},
                depends_on=[],
            )
        ],
        route=["mock-model-stronger"],
    )
    run = Run(run_id="r_cancel_1", mode="balanced")
    ex = BoundedExecutor(run, plan)
    ex.cancel()
    await ex.execute()
    receipt = ex.build_receipt()
    assert receipt.validation_status == "cancelled"
    assert receipt.stop_reason == "cancelled_by_user"
    assert receipt.verification_outcome == "cancelled"

    # Also verify /cancel endpoint on a created run
    cr = client.post("/api/runs", json={"query": "Explain quantum computing", "mode": "high_assurance"})
    assert cr.status_code == 200
    rid = cr.json()["run_id"]
    cancel_resp = client.post(f"/api/runs/{rid}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["run_id"] == rid


@pytest.mark.asyncio
async def test_execution_receipt_accuracy_and_latest_evals():
    req = RunRequest(
        query="Analyze this production error: ConnectionTimeoutError on db.pool",
        mode="high_assurance",
    )
    plan = plan_run(req, run_id="r_receipt_acc")
    run = Run(run_id="r_receipt_acc", mode="high_assurance")
    ex = BoundedExecutor(run, plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.model_calls == 1
    assert receipt.live_model_calls == 0
    assert receipt.simulated_model_calls == 1
    assert receipt.verification_outcome == "demo"
    assert len(receipt.executed_components) == len(plan.nodes)
    assert receipt.budget_consumption["model_calls_used"] == 1
    assert receipt.usage_summary["total_tokens"] > 0

    latest = client.get("/api/evals/latest")
    assert latest.status_code == 200
    assert latest.json()["available"] is True


@pytest.mark.asyncio
async def test_unsupported_mock_prompt_never_claims_verified_or_placeholder():
    req = RunRequest(
        query="What is the difference between RAM and ROM? Explain in 3 bullet points.",
        mode="balanced",
    )
    plan = plan_run(req, run_id="r_honest_mock")
    run = Run(run_id="r_honest_mock", mode="balanced")
    ex = BoundedExecutor(run, plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert "Mock lightweight response" not in (receipt.answer or "")
    assert "Demo/Mock Mode" in (receipt.answer or "")
    assert receipt.verification_outcome == "demo"
    assert receipt.live_model_calls == 0
    assert receipt.simulated_model_calls == 1

    # Deterministic arithmetic still earns verified outcome
    math_req = RunRequest(query="What is 2 + 2 * 3?", mode="fast")
    m_plan = plan_run(math_req, run_id="r_honest_math")
    m_run = Run(run_id="r_honest_math", mode="fast")
    m_ex = BoundedExecutor(m_run, m_plan)
    await m_ex.execute()
    m_receipt = m_ex.build_receipt()
    assert m_receipt.verification_outcome == "verified"
    assert m_receipt.answer == "8"


def test_get_components_endpoint_returns_typed_specs():
    resp = client.get("/api/components")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["components"]) >= 6
    by_id = {c["component_id"]: c for c in body["components"]}
    for required_id in (
        "calculator",
        "mock-model",
        "mock-model-stronger",
        "mock-retrieval",
        "verifier",
        "multimodal-processor",
    ):
        assert required_id in by_id
        spec = by_id[required_id]
        assert spec["component_type"]
        assert isinstance(spec["capabilities"], list) and len(spec["capabilities"]) >= 1
        assert isinstance(spec["input_schema"], dict)
        assert isinstance(spec["output_schema"], dict)
        assert spec["timeout_ms"] > 0


@pytest.mark.asyncio
async def test_multimodal_binary_png_wav_parsing_and_unsupported_limitation():
    import base64
    import struct
    from api.app.adapters.multimodal import MultimodalAdapter, inspect_media_file

    # Minimal valid PNG header with 320x240 dimensions in IHDR chunk
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 320, 240, 8, 2, 0, 0, 0)
        + b"\x00\x00\x00\x00"
    )
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    parsed_png = inspect_media_file(
        {"filename": "chart.png", "mime_type": "image/png", "base64_content": png_b64}
    )
    assert parsed_png["width"] == 320
    assert parsed_png["height"] == 240
    assert parsed_png["binary_parsed"] is True

    # Minimal valid PCM WAV header (1 ch, 16000 Hz, 16-bit, 32000 bytes = 1.0 sec)
    wav_bytes = (
        b"RIFF"
        + struct.pack("<I", 36 + 32000)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", 32000)
    )
    wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
    parsed_wav = inspect_media_file(
        {"filename": "audio.wav", "mime_type": "audio/wav", "base64_content": wav_b64}
    )
    assert parsed_wav["channels"] == 1
    assert parsed_wav["sample_rate_hz"] == 16000
    assert parsed_wav["duration_sec"] == 1.0

    # Adapter + executor surface unsupported semantic vision/audio limitation on receipt
    adapter = MultimodalAdapter()
    res = await adapter.generate(
        {
            "query": "Transcribe this MP3 audio recording",
            "files": [{"filename": "clip.mp3", "mime_type": "audio/mpeg", "size": 5120}],
        },
        {},
    )
    mm_ctx = res.metadata["multimodal_context"]
    assert mm_ctx["semantic_vision_audio_supported"] is False
    assert mm_ctx["unsupported_reason"]

    req = RunRequest(
        query="Transcribe this MP3 audio recording",
        mode="balanced",
        files=[{"filename": "clip.mp3", "mime_type": "audio/mpeg", "size": 5120}],
    )
    plan = plan_run(req, run_id="r_mm_unsupported")
    run = Run(run_id="r_mm_unsupported", mode="balanced")
    ex = BoundedExecutor(run, plan)
    await ex.execute()
    receipt = ex.build_receipt()
    assert any("vision/audio" in lim.lower() or "metadata" in lim.lower() for lim in receipt.limitations)


@pytest.mark.asyncio
async def test_policy_optimizer_heldout_evaluation_and_promotion_gates(tmp_path, monkeypatch):
    import os
    from api.app.optimizer import PolicyOptimizer

    policies_dir = str(tmp_path / "policies")
    optimizer = PolicyOptimizer(policies_dir=policies_dir)
    result = await optimizer.evaluate(
        incumbent_id="v1_incumbent",
        candidate_id="v2_cost_quality_balanced",
        promote=False,
    )

    assert result["heldout_case_count"] >= 12
    assert result["promoted"] is False
    assert result["live_routing_mutated"] is False
    assert "checks" in result["promotion_gates"]
    assert "no_accuracy_regression" in result["promotion_gates"]["checks"]
    assert "no_failure_regression" in result["promotion_gates"]["checks"]
    assert os.path.exists(result["artifact_path"])

    # Also verify HTTP endpoints GET /api/optimizer/latest and POST /api/optimizer/evaluate
    monkeypatch.setattr("api.app.optimizer.DEFAULT_POLICIES_DIR", policies_dir)
    http_resp = client.post("/api/optimizer/evaluate?promote=false")
    assert http_resp.status_code == 200
    http_body = http_resp.json()
    assert http_body["promoted"] is False
    assert "promotion_gates" in http_body

    latest_resp = client.get("/api/optimizer/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["available"] is True
    assert latest_resp.json()["active_policy_id"] == "v1_incumbent"

    # Promoting passing candidate updates active policy and affects live plan/preview
    promo_resp = client.post("/api/optimizer/evaluate?promote=true")
    assert promo_resp.status_code == 200
    assert promo_resp.json()["promoted"] is True
    assert promo_resp.json()["active_policy_after"] == "v2_cost_quality_balanced"

    prev_resp = client.post(
        "/api/plan/preview",
        json={"query": "Briefly summarize quantum superposition", "mode": "high_assurance"},
    )
    assert prev_resp.status_code == 200
    assert prev_resp.json()["active_policy_id"] == "v2_cost_quality_balanced"
    assert prev_resp.json()["suggested_mode"] == "balanced"

    bad_http = client.post("/api/optimizer/evaluate?candidate_id=nonexistent")
    assert bad_http.status_code == 400

    # Promotion gates reject regressing candidate explicitly
    bad_gates = optimizer.check_promotion_gates(
        incumbent={"accuracy": 0.9, "failure_count": 0, "budget_violation_count": 0, "total_cost_usd": 0.05, "p95_latency_ms": 50.0, "utility_score": 0.8},
        candidate={"accuracy": 0.7, "failure_count": 1, "budget_violation_count": 0, "total_cost_usd": 0.06, "p95_latency_ms": 60.0, "utility_score": 0.5},
    )
    assert bad_gates["passed"] is False
    assert bad_gates["checks"]["no_accuracy_regression"] is False
    assert bad_gates["checks"]["no_failure_regression"] is False


def test_paired_benchmark_metrics_and_ci95(tmp_path):
    from api.app.evals.metrics import aggregate, compute_case_result, compute_paired_comparison
    from api.app.evals.report import generate_report

    b_cases = [
        compute_case_result("arithmetic", "8", {"output": "wrong", "elapsed_ms": 20, "cost_usd": 0.01, "cost_basis": "estimated", "model_calls": 1, "escalated": False, "abstained": False, "verification_passed": None, "provider": "mock", "confidence_score": 0.4}),
        compute_case_result("general", "Clarification needed", {"output": "ungrounded", "elapsed_ms": 30, "cost_usd": 0.01, "cost_basis": "estimated", "model_calls": 1, "escalated": False, "abstained": False, "verification_passed": None, "provider": "mock", "confidence_score": 0.5}),
        compute_case_result("arithmetic", "10", {"output": "10", "elapsed_ms": 25, "cost_usd": 0.01, "cost_basis": "estimated", "model_calls": 1, "escalated": False, "abstained": False, "verification_passed": None, "provider": "mock", "confidence_score": 0.9}),
    ]
    a_cases = [
        compute_case_result("arithmetic", "8", {"output": "8", "elapsed_ms": 3, "cost_usd": 0.0, "cost_basis": "estimated", "model_calls": 0, "escalated": False, "abstained": False, "verification_passed": True, "provider": "mock", "confidence_score": 0.99}),
        compute_case_result("general", "Clarification needed", {"output": "Clarification needed: please specify.", "elapsed_ms": 5, "cost_usd": 0.0008, "cost_basis": "estimated", "model_calls": 1, "escalated": False, "abstained": False, "verification_passed": True, "provider": "mock", "confidence_score": 0.85}),
        compute_case_result("arithmetic", "10", {"output": "10", "elapsed_ms": 3, "cost_usd": 0.0, "cost_basis": "estimated", "model_calls": 0, "escalated": False, "abstained": False, "verification_passed": True, "provider": "mock", "stop_reason": "budget_exhausted", "confidence_score": 0.98}),
    ]

    paired = compute_paired_comparison(b_cases, a_cases)
    assert paired["adaptive_wins"] == 2
    assert paired["ties"] == 1
    assert paired["losses"] == 0
    assert isinstance(paired["accuracy_delta_ci95"], list) and len(paired["accuracy_delta_ci95"]) == 2
    assert isinstance(paired["cost_delta_ci95"], list) and len(paired["cost_delta_ci95"]) == 2

    agg_a = aggregate(a_cases)
    assert agg_a["budget_violation_count"] == 1
    assert agg_a["mock_case_count"] == 3
    assert agg_a["live_case_count"] == 0
    assert agg_a["mean_confidence_correct"] is not None

    rep = generate_report("1.0.0", b_cases, a_cases, output_dir=str(tmp_path / "reports"))
    assert rep["policy_version"]
    assert rep["comparison"]["adaptive_wins"] == 2
    assert "accuracy_delta_ci95" in rep["comparison"]




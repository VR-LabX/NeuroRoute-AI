"""Master adversarial & reliability regression suite (Tests A-O)."""

from __future__ import annotations

import tempfile
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.main import app
from api.app.planner import plan_run
from api.app.retrieval.vector_store import VectorDocumentStore, get_default_vector_store
from api.app.verification import Verifier
from packages.shared_schemas.schemas import AgentRole, Node, NodeResult, Plan, Run, RunRequest


def _make_vector_store(tmp_dir: str, docs):
    store = VectorDocumentStore(persist_dir=tmp_dir, min_similarity=0.0, seed_default_kb=False)
    for item in docs:
        if len(item) == 4:
            doc_id, title, body, url = item
            ts = None
        else:
            doc_id, title, body, url, ts = item
        store.ingest_document(
            document_id=doc_id,
            title=title,
            content=body,
            url=url,
            timestamp=ts,
            deduplicate_by_hash=False,
        )
    return store


@pytest.mark.asyncio
async def test_a_irrelevant_retrieval_aws_lambda_vs_ec2_rejects_postgres_logs():
    """Test A: Compare AWS Lambda and EC2 must reject PostgreSQL logs & trigger targeted recovery."""
    query = "Compare AWS Lambda and EC2 for an unpredictable-traffic API"
    req = RunRequest(query=query, mode="balanced")
    plan = plan_run(req, run_id="test_a_lambda_ec2")

    assert "vector-retrieval" in plan.route
    assert "verifier" in plan.route

    run = Run(run_id="test_a_lambda_ec2", mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)
    await ex.execute()
    receipt = ex.build_receipt()

    # Must NEVER cite PostgreSQL logs or DB runbooks or claim verified success on irrelevant corpus
    cited_ids = {c["source_id"] for c in (receipt.citations or [])}
    assert "prod_error_logs" not in cited_ids
    assert "db_connection_docs" not in cited_ids
    assert "neuroroute_architecture" not in cited_ids
    assert receipt.validation_status != "passed" or receipt.evidence[0]["task_outcome"] != "verified_success"
    assert any(h.get("selected_action") == "targeted_retrieval_recovery" for h in receipt.escalation_history)


@pytest.mark.asyncio
async def test_a_and_b_targeted_retrieval_recovery_succeeds_when_rewritten_retriever_finds_relevant_docs(monkeypatch):
    """Test A2/B: When recovery retrieval supplies relevant Lambda/EC2 docs covering all 4 dimensions, verification succeeds."""
    query = "Compare AWS Lambda and EC2 across cost, scaling, operational effort, and selection criteria"
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        partial_store = _make_vector_store(
            d1,
            [
                (
                    "postgres_noise",
                    "PostgreSQL Connection Pool Log",
                    "Upstream /api/orders PostgreSQL pool exhausted.",
                    "https://logs.internal/pg",
                )
            ],
        )
        recovered_store = _make_vector_store(
            d2,
            [
                (
                    "aws_lambda_ec2_guide",
                    "AWS Compute Comparison: Lambda vs EC2",
                    (
                        "AWS Lambda charges per request duration with zero idle cost, auto-scaling per concurrent API spike, "
                        "and minimal serverless operational effort. EC2 charges hourly instance pricing regardless of idle traffic, "
                        "requires Auto Scaling Groups and OS patching (higher operational effort). "
                        "Selection criteria: choose Lambda for bursty unpredictable-traffic APIs and EC2 for steady high-throughput workloads."
                    ),
                    "https://docs.aws.example/lambda-vs-ec2",
                )
            ],
        )

        call_idx = {"n": 0}

        def scripted_resolve(self, *, seed_kb: bool = True):
            call_idx["n"] += 1
            return partial_store if call_idx["n"] == 1 else recovered_store

        monkeypatch.setattr(RetrievalAdapter, "_resolve_store", scripted_resolve)
        req = RunRequest(query=query, mode="balanced")
        plan = plan_run(req, run_id="test_a_rec")
        run = Run(run_id="test_a_rec", mode="balanced", plan=plan)
        ex = BoundedExecutor(run, plan)
        await ex.execute()
        receipt = ex.build_receipt()

        assert call_idx["n"] >= 2
        assert receipt.validation_status == "passed"
        assert receipt.evidence[0]["task_outcome"] == "verified_success"
        assert any(c["source_id"] == "aws_lambda_ec2_guide" for c in (receipt.citations or []))
        assert receipt.escalation_history[0]["resolved"] is True
        partial_store.close()
        recovered_store.close()


@pytest.mark.asyncio
async def test_b_partially_relevant_evidence_flags_missing_dimensions():
    """Test B: Evidence covering only 2 of 4 requested dimensions detects partial coverage & qualifies gap."""
    query = "Compare AWS Lambda and EC2 across cost, scaling, operational effort, and selection criteria"
    with tempfile.TemporaryDirectory() as d:
        store = _make_vector_store(
            d,
            [
                (
                    "aws_partial",
                    "AWS Lambda & EC2 Pricing and Scaling Notes",
                    "AWS Lambda pay-per-request cost and rapid concurrency scaling compare favorably to EC2 hourly cost and instance auto-scaling.",
                    "https://docs.aws.example/partial",
                )
            ],
        )
        adapter = RetrievalAdapter(name="test-ret-partial", vector_store=store)
        try:
            res = await adapter.generate({"query": query}, {"model": "chromadb"})
            ea = res.metadata["evidence_assessment"]
            assert ea["quality"] == "partial"
            assert "cost" in ea["covered_dimensions"]
            assert "scaling" in ea["covered_dimensions"]
            assert set(ea["missing_dimensions"]) >= {"operational effort", "selection criteria"}
        finally:
            adapter_registry._adapters.pop("test-ret-partial", None)
            store.close()


def test_c_relevant_documents_catch_unsupported_material_claims():
    """Test C: Fabricated metrics/claims outside relevant passages fail factual_support."""
    v = Verifier()
    results = {
        "ret1": NodeResult(
            node_id="ret1",
            status="completed",
            provider="mock",
            output={
                "passages": [
                    {
                        "source_id": "sla_doc",
                        "source_title": "SLA Doc",
                        "snippet": "Target availability SLA is 99.95% with p95 latency under 400ms.",
                    }
                ],
                "sources": [{"source_id": "sla_doc", "title": "SLA Doc"}],
                "passages_retrieved": 1,
            },
        ),
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={
                "text": (
                    "Target availability SLA is 99.95% with p95 latency under 400ms. "
                    "Enterprise tier guarantees 99.999% uptime for $12 per month."
                ),
                "passages": [
                    {
                        "source_id": "sla_doc",
                        "source_title": "SLA Doc",
                        "snippet": "Target availability SLA is 99.95% with p95 latency under 400ms.",
                    }
                ],
                "sources": [{"source_id": "sla_doc", "title": "SLA Doc"}],
            },
        ),
    }
    vr_list = v.verify("document_qa", results, plan_dependencies={"query": "What is the SLA?"})
    m1_vr = [vr for vr in vr_list if vr.node_id == "m1"][0]
    assert m1_vr.passed is False
    failed_names = [c.name for c in m1_vr.checks if not c.passed]
    assert "factual_support" in failed_names


def test_d_missing_comparison_dimensions_fail_request_coverage():
    """Test D: Factually reasonable answer omitting requested dimensions fails request_coverage."""
    v = Verifier()
    results = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={
                "text": "AWS Lambda and EC2 differ in pricing and cost: Lambda is pay-per-request while EC2 bills hourly.",
            },
        )
    }
    deps = {
        "query": "Compare AWS Lambda and EC2 across cost, scaling, operational effort, and selection criteria",
        "analysis": {
            "is_comparison": True,
            "target_entities": ["aws", "lambda", "ec2"],
            "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
        },
    }
    vr = v.verify("general", results, plan_dependencies=deps)[0]
    assert vr.passed is False
    assert any(c.name == "request_coverage" and not c.passed for c in vr.checks)


def test_e_citation_mismatch_is_rejected():
    """Test E: Claim cited to an unrelated source fails citation_correctness."""
    v = Verifier()
    results = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={
                "text": "According to [PostgreSQL Runbook]: AWS Lambda bills per millisecond for serverless API spikes.",
                "sources": [
                    {"source_id": "db_connection_docs", "title": "PostgreSQL Runbook"},
                    {"source_id": "aws_doc", "title": "AWS Guide"},
                ],
                "passages": [
                    {
                        "source_id": "db_connection_docs",
                        "source_title": "PostgreSQL Runbook",
                        "snippet": "Root cause for ConnectionTimeoutError is PostgreSQL pool exhaustion.",
                    },
                    {
                        "source_id": "aws_doc",
                        "source_title": "AWS Guide",
                        "snippet": "AWS Lambda bills per millisecond for serverless API spikes.",
                    },
                ],
            },
        )
    }
    vr = v.verify(
        "document_qa",
        results,
        plan_dependencies={"query": "How does AWS Lambda bill?"},
    )[0]
    assert vr.passed is False
    assert any(c.name == "citation_correctness" and not c.passed for c in vr.checks)


@pytest.mark.asyncio
async def test_f_contradictory_evidence_detected_and_qualified():
    """Test F: Conflicting sources fail silent one-sided answers and pass when conflict is disclosed."""
    query = "What is the API gateway timeout limit?"
    with tempfile.TemporaryDirectory() as d:
        store = _make_vector_store(
            d,
            [
                (
                    "api_v1",
                    "API Gateway Guide 2024",
                    "API gateway timeout limit is 5000ms for upstream orders requests.",
                    None,
                    "2024-05-01T00:00:00Z",
                ),
                (
                    "api_v2",
                    "API Gateway Guide 2026",
                    "API gateway timeout limit is 15000ms for upstream orders requests.",
                    None,
                    "2026-01-15T00:00:00Z",
                ),
            ],
        )
        adapter = RetrievalAdapter(name="test-ret-conflict", vector_store=store)
        try:
            res = await adapter.generate({"query": query}, {"model": "chromadb"})
            ea = res.metadata["evidence_assessment"]
            assert ea["quality"] == "conflicting"
            assert len(ea["conflicts"]) >= 1

            v = Verifier()
            # Silent single-sided claim must FAIL conflict_resolution
            bad_res = {
                "m1": NodeResult(
                    node_id="m1",
                    status="completed",
                    provider="mock",
                    output={
                        "text": "The API gateway timeout limit is 5000ms.",
                        "passages": res.metadata["passages"],
                        "sources": res.metadata["sources"],
                        "evidence_assessment": ea,
                    },
                )
            }
            assert v.verify("document_qa", bad_res, plan_dependencies={"query": query})[0].passed is False

            # Qualified conflict-aware claim passes conflict_resolution
            good_res = {
                "m1": NodeResult(
                    node_id="m1",
                    status="completed",
                    provider="mock",
                    output={
                        "text": "Sources conflict on the API gateway timeout limit: 5000ms (2024) versus 15000ms (2026).",
                        "passages": res.metadata["passages"],
                        "sources": res.metadata["sources"],
                        "evidence_assessment": ea,
                    },
                )
            }
            assert v.verify("document_qa", good_res, plan_dependencies={"query": query})[0].passed is True
        finally:
            adapter_registry._adapters.pop("test-ret-conflict", None)
            store.close()


@pytest.mark.asyncio
async def test_g_retrieval_empty_or_error_distinguished_and_never_invents_sources(monkeypatch):
    """Test G: Retrieval timeout/error is recorded as failed retrieval and never fabricates citations."""
    class FailingRetrieval(ModelAdapter):
        def __init__(self):
            super().__init__(name="vector-retrieval", tier="lightweight")

        async def generate(self, request, model_config):
            raise TimeoutError("retrieval backend timed out")

    orig_ret_adapter = adapter_registry.get("vector-retrieval")
    fail_ad = FailingRetrieval()
    monkeypatch.setitem(adapter_registry._adapters, "vector-retrieval", fail_ad)
    try:
        plan = Plan(
            run_id="test_g",
            max_retries=1,
            nodes=[
                Node(node_id="r1", component_type="retrieval", component="vector-retrieval", agent_role=AgentRole.RESEARCH, input={"query": "obscure topic"}, max_retries=0),
                Node(node_id="m1", component_type="model", component="mock-model", agent_role=AgentRole.SOLVER, input={"prompt": "obscure topic"}, depends_on=["r1"], max_retries=0),
            ],
            route=["vector-retrieval", "mock-model"],
            dependencies={"task_type": "document_qa", "query": "obscure topic", "analysis": {"task_type": "document_qa", "evidence_required": "moderate"}},
        )
        ex = BoundedExecutor(Run(run_id="test_g", mode="balanced", plan=plan), plan)
        await ex.execute()
        rec = ex.build_receipt()
        assert ex.results["r1"].status == "failed"
        assert ex.results["m1"].status == "skipped"
        assert rec.citations == []
        assert rec.validation_status != "passed"
    finally:
        if orig_ret_adapter is not None:
            adapter_registry._adapters["vector-retrieval"] = orig_ret_adapter


def test_h_false_positive_llm_verifier_cannot_override_deterministic_defects():
    """Test H: Even when verifier node claims verified=True, deterministic checks fail bad evidence/coverage."""
    v = Verifier()
    results = {
        "ver1": NodeResult(
            node_id="ver1",
            status="completed",
            provider="verifier",
            output={
                "text": "PostgreSQL uses MVCC with pool size 50.",
                "verified": True,
                "passages": [
                    {
                        "source_id": "db_doc",
                        "source_title": "DB Doc",
                        "snippet": "PostgreSQL uses MVCC with pool size 50.",
                    }
                ],
                "sources": [{"source_id": "db_doc", "title": "DB Doc"}],
            },
        )
    }
    deps = {
        "query": "Compare AWS Lambda and EC2 across cost, scaling, operational effort, and selection criteria",
        "analysis": {
            "is_comparison": True,
            "target_entities": ["aws", "lambda", "ec2"],
            "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
        },
    }
    vr = v.verify("general", results, plan_dependencies=deps)[0]
    assert vr.passed is False
    failed = {c.name for c in vr.checks if not c.passed}
    assert "evidence_relevance" in failed
    assert "request_coverage" in failed


@pytest.mark.asyncio
async def test_i_no_progress_recovery_stops_instead_of_repeating_identical_failure():
    """Test I: Repeating identical failure across recovery triggers no-progress abstention cleanly."""
    from api.app.escalation import EscalationController

    plan = Plan(
        run_id="test_i",
        max_retries=4,
        nodes=[
            Node(node_id="ret0", component_type="retrieval", component="vector-retrieval", agent_role=AgentRole.RESEARCH, input={"query": "Compare AWS Lambda and EC2"}),
            Node(node_id="m0", component_type="model", component="mock-model", agent_role=AgentRole.SOLVER, input={"prompt": "Compare AWS Lambda and EC2"}, depends_on=["ret0"]),
        ],
        route=["vector-retrieval", "mock-model"],
        dependencies={
            "query": "Compare AWS Lambda and EC2 across cost and scaling",
            "analysis": {"target_entities": ["aws", "lambda", "ec2"], "required_dimensions": ["cost", "scaling"]},
        },
    )
    ctrl = EscalationController(max_retries=4, max_cost_usd=1.0)
    bad_verif = [{"node_id": "m0", "task_type": "general", "passed": False, "checks": [{"name": "evidence_relevance", "passed": False, "status": "failed"}]}]
    results = {
        "ret0": {"status": "completed", "output": {"research_coverage": "irrelevant", "passages": [], "passages_retrieved": 0}},
        "m0": {"status": "completed", "output": {"text": "No supporting evidence."}},
    }
    low_conf = {"level": "low", "score": 0.3, "passes_threshold": False}

    d1 = ctrl.decide(low_conf, results, plan, "general", verification_results=bad_verif)
    assert d1["action"] == "escalate"
    assert d1["selected_action"] == "targeted_retrieval_recovery"

    # Simulate recovery yielding identical failure signature without progress
    d2 = ctrl.decide(low_conf, results, plan, "general", verification_results=bad_verif)
    assert d2["action"] == "abstain"
    assert any(r["action"] == "repeat_previous_recovery" for r in d2["rejected_actions"])


@pytest.mark.asyncio
async def test_j_budget_exhaustion_stops_safely_with_honest_outcome():
    """Test J: Model-call/cost cap stops recovery safely and never claims verified_success."""
    plan = Plan(
        run_id="test_j",
        max_retries=2,
        max_model_calls=1,
        nodes=[
            Node(node_id="m0", component_type="model", component="mock-model", agent_role=AgentRole.SOLVER, input={"prompt": "[trigger-recovery] verify"}, max_retries=0),
        ],
        route=["mock-model"],
        dependencies={"task_type": "general", "mode": "balanced", "query": "[trigger-recovery] verify", "analysis": {"task_type": "general", "evidence_required": "low"}},
    )
    ex = BoundedExecutor(Run(run_id="test_j", mode="balanced", plan=plan), plan)
    await ex.execute()
    rec = ex.build_receipt()
    assert rec.stop_reason == "budget_exhausted"
    assert rec.validation_status == "abstained"
    assert rec.evidence[0]["task_outcome"] == "budget_exhausted"


@pytest.mark.asyncio
async def test_k_simple_requests_skip_unnecessary_retrieval_and_escalation():
    """Test K: Simple arithmetic & basic fast general prompts avoid retrieval and escalation."""
    for query, expected_comp in [("What is 6 * 7?", "calculator"), ("Explain how AI inference works", "mock-model")]:
        req = RunRequest(query=query, mode="fast")
        plan = plan_run(req, run_id=f"test_k_{expected_comp}")
        assert "vector-retrieval" not in plan.route
        assert plan.route == [expected_comp]
        ex = BoundedExecutor(Run(run_id=plan.run_id, mode="fast", plan=plan), plan)
        await ex.execute()
        rec = ex.build_receipt()
        assert rec.validation_status == "passed"
        assert rec.escalation_history == []


def test_l_freshness_sensitive_question_flags_stale_evidence():
    """Test L: Freshness-sensitive query with only 2021 evidence fails unless staleness is disclosed."""
    v = Verifier()
    stale_passages = [{"source_id": "old_q", "source_title": "Quantum 2021", "snippet": "Qubits reached 127 qubits in 2021."}]
    stale_sources = [{"source_id": "old_q", "title": "Quantum 2021", "timestamp": "2021-06-01T00:00:00Z"}]
    deps = {"query": "What is the latest update on quantum computing qubits?", "analysis": {"freshness_needed": True, "target_entities": ["quantum", "qubits"]}}

    bad = v.verify(
        "current_facts",
        {"m1": NodeResult(node_id="m1", status="completed", provider="mock", output={"text": "Qubits reached 127 qubits.", "passages": stale_passages, "sources": stale_sources})},
        plan_dependencies=deps,
    )[0]
    assert bad.passed is False

    disclosed = v.verify(
        "current_facts",
        {"m1": NodeResult(node_id="m1", status="completed", provider="mock", output={"text": "Note: only older 2021 evidence is available; current live status cannot be confirmed (127 qubits in 2021).", "passages": stale_passages, "sources": stale_sources})},
        plan_dependencies=deps,
    )[0]
    assert disclosed.passed is True


@pytest.mark.asyncio
async def test_m_tool_execution_failure_records_failure_and_never_fabricates_success():
    """Test M: Deterministic calculator error (division by zero) fails/abstains cleanly without LLM fallback."""
    plan = Plan(
        run_id="test_m",
        max_retries=1,
        nodes=[
            Node(node_id="c1", component_type="calculator", component="calculator", agent_role=AgentRole.TOOL, input={"expression": "10 / 0"}, max_retries=0),
        ],
        route=["calculator"],
        dependencies={"task_type": "arithmetic", "query": "10 / 0"},
    )
    ex = BoundedExecutor(Run(run_id="test_m", mode="fast", plan=plan), plan)
    await ex.execute()
    rec = ex.build_receipt()
    assert ex.results["c1"].status == "failed"
    assert rec.validation_status in ("failed", "abstained")
    assert rec.evidence[0]["task_outcome"] != "verified_success"


@pytest.mark.asyncio
async def test_n_multistep_dependency_failure_preserves_independent_branch_and_skips_dependents(monkeypatch):
    """Test N: Failing node A skips dependent C while preserving independent sibling B."""
    class BrokenRet(ModelAdapter):
        def __init__(self):
            super().__init__(name="broken-ret", tier="lightweight")

        async def generate(self, request, model_config):
            raise RuntimeError("branch A failed")

    bad_ad = BrokenRet()
    monkeypatch.setitem(adapter_registry._adapters, "broken-ret", bad_ad)
    try:
        plan = Plan(
            run_id="test_n",
            max_retries=0,
            nodes=[
                Node(node_id="branch_a", component_type="retrieval", component="broken-ret", agent_role=AgentRole.RESEARCH, input={"query": "a"}, max_retries=0),
                Node(node_id="branch_b", component_type="calculator", component="calculator", agent_role=AgentRole.TOOL, input={"expression": "4 + 5"}, max_retries=0),
                Node(node_id="join_c", component_type="model", component="mock-model", agent_role=AgentRole.SOLVER, input={"prompt": "synthesize"}, depends_on=["branch_a"], max_retries=0),
            ],
            route=["broken-ret", "calculator", "mock-model"],
            dependencies={"task_type": "technical_diagnosis", "query": "diagnose"},
        )
        ex = BoundedExecutor(Run(run_id="test_n", mode="balanced", plan=plan), plan)
        await ex.execute()
        rec = ex.build_receipt()
        assert ex.results["branch_a"].status == "failed"
        assert ex.results["branch_b"].status == "completed"
        assert ex.results["branch_b"].output["result"] == 9
        assert ex.results["join_c"].status == "skipped"
        assert rec.evidence[0]["task_outcome"] == "execution_failed"
    finally:
        adapter_registry._adapters.pop("broken-ret", None)


def test_o_api_and_ui_consistency_preserves_failed_and_abstained_states():
    """Test O: FastAPI run store and API serialization expose exact failed/abstained outcome and stop reason."""
    with TestClient(app) as client:
        resp = client.post(
            "/api/runs",
            json={"query": "10 / 0", "mode": "fast"},
        )
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]
        run_res = {}
        for _ in range(40):
            time.sleep(0.05)
            run_res = client.get(f"/api/runs/{run_id}").json()
            if run_res.get("status") in ("failed", "abstained", "completed"):
                break
        assert run_res["status"] in ("failed", "abstained")
        assert run_res["receipt"]["stop_reason"]
        assert run_res["receipt"]["evidence"][0]["task_outcome"] == "execution_failed"


@pytest.mark.asyncio
async def test_p_exact_aws_prompt_rejects_neuroroute_leakage_and_verifies_on_recovery(monkeypatch):
    """Exact Phase 2 regression: 'Cite sources if retrieval is available' must not leak NeuroRoute docs."""
    from unittest.mock import patch

    query = (
        "Compare AWS Lambda and Amazon EC2 for a small API with unpredictable traffic. "
        "Explain cost, scaling, operational effort, and when to choose each. "
        "Cite sources if retrieval is available."
    )
    req = RunRequest(query=query, mode="balanced")
    plan = plan_run(req, run_id="test_p_irrel")
    assert "vector-retrieval" in plan.route
    assert "verifier" in plan.route

    # 1. Irrelevant corpus only: neuroroute_architecture and postgres logs must not be cited
    ex1 = BoundedExecutor(Run(run_id="test_p_irrel", mode="balanced", plan=plan), plan)
    await ex1.execute()
    rec1 = ex1.build_receipt(answer=extract_clean_answer(plan, ex1.results))
    assert rec1.citations == []
    assert rec1.evidence[0]["task_outcome"] != "verified_success"

    # 2. Mixed corpus appearing on recovery: excludes neuroroute_architecture and cites AWS docs cleanly
    with tempfile.TemporaryDirectory() as d:
        mixed_store = _make_vector_store(
            d,
            [
                (
                    "neuroroute_architecture",
                    "NeuroRoute Adaptive Inference Architecture",
                    "NeuroRoute estimates complexity and risk separately.",
                    "https://example.org/neuroroute-architecture",
                ),
                (
                    "aws_lambda_ec2",
                    "AWS Lambda vs Amazon EC2 Serverless API Guide",
                    "AWS Lambda uses pay-per-request and millisecond duration billing, scales automatically to bursty unpredictable traffic, and minimizes operational effort. Amazon EC2 bills hourly, scales via Auto Scaling groups, and requires OS patching operational effort.",
                    "https://docs.aws.example/lambda-ec2",
                ),
                (
                    "aws_selection",
                    "Cloud Compute Selection Guide",
                    "When to choose each: choose AWS Lambda for small intermittent APIs with unpredictable spikes; choose Amazon EC2 for steady workloads or custom runtimes.",
                    "https://docs.aws.example/selection",
                ),
            ],
        )
        calls = {"n": 0}
        default_store = get_default_vector_store(seed_kb=True)

        def pick_store(self, *, seed_kb: bool = True):
            calls["n"] += 1
            return default_store if calls["n"] == 1 else mixed_store

        plan2 = plan_run(req, run_id="test_p_rec")
        ex2 = BoundedExecutor(Run(run_id="test_p_rec", mode="balanced", plan=plan2), plan2)
        with patch.object(RetrievalAdapter, "_resolve_store", pick_store):
            await ex2.execute()
        rec2 = ex2.build_receipt(answer=extract_clean_answer(plan2, ex2.results))
        assert calls["n"] >= 2
        cited_ids = {c["source_id"] for c in rec2.citations}
        assert "neuroroute_architecture" not in cited_ids
        assert cited_ids >= {"aws_lambda_ec2", "aws_selection"}
        assert rec2.validation_status == "passed"
        assert rec2.evidence[0]["task_outcome"] == "verified_success"
        mixed_store.close()


def test_q_partial_disclosures_pass_grounding_and_unsupported_mock_never_verified():
    """Honest missing-dimension disclosures don't trip polarity/factual checks, and unsupported mock != verified_success."""
    v = Verifier()
    res_map = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={
                "text": (
                    "According to [aws_partial.txt]: AWS Lambda bills per millisecond and autoscales dynamically.\n\n"
                    "Unsupported dimensions (not present in retrieved evidence): operational effort, selection criteria."
                ),
                "sources": [{"source_id": "upload_0", "title": "aws_partial.txt"}],
                "passages": [
                    {
                        "source_id": "upload_0",
                        "source_title": "aws_partial.txt",
                        "snippet": "AWS Lambda bills per millisecond and autoscales dynamically.",
                    }
                ],
            },
        )
    }
    vr = v.verify(
        "document_qa",
        res_map,
        plan_dependencies={"query": "Compare AWS Lambda and Amazon EC2 cost and operational effort"},
    )[0]
    by_name = {c.name: c for c in vr.checks}
    assert by_name["document_grounding"].passed is True
    assert by_name["factual_support"].passed is True

    # Independent VerifierAdapter must also pass source_grounding on honest gap disclosure
    ver_vr = v.verify(
        "document_qa",
        {
            "v1": NodeResult(
                node_id="v1",
                status="completed",
                provider="verifier",
                output=vr and {
                    "text": res_map["m1"].output["text"],
                    "passages": res_map["m1"].output["passages"],
                    "sources": res_map["m1"].output["sources"],
                    "verified": False,
                    "issues": [],
                },
            )
        },
    )
    assert ver_vr[0]
    from api.app.adapters.verifier import VerifierAdapter
    import asyncio
    vad = VerifierAdapter(name="test-vad-q")
    try:
        vres = asyncio.run(
            vad.generate(
                {
                    "prompt": "Compare AWS Lambda and Amazon EC2 cost and operational effort",
                    "candidate_answer": res_map["m1"].output["text"],
                    "passages": res_map["m1"].output["passages"],
                    "sources": res_map["m1"].output["sources"],
                },
                {},
            )
        )
        assert not any("polarity contradicts" in iss for iss in vres.metadata.get("issues", []))
    finally:
        adapter_registry._adapters.pop("test-vad-q", None)

    # Unsupported generic mock prompt must not report verified_success
    with TestClient(app) as client:
        r = client.post("/api/runs", json={"query": "Tell me an original joke about distributed tracing.", "mode": "balanced"})
        assert r.status_code == 200
        rid = r.json()["run_id"]
        data = {}
        for _ in range(40):
            time.sleep(0.05)
            data = client.get(f"/api/runs/{rid}").json()
            if data.get("status") in ("completed", "failed", "abstained"):
                break
        assert data["receipt"]["evidence"][0]["task_outcome"] != "verified_success"

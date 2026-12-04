"""Focused regression suite for partial-evidence termination semantics and live adapter stability."""

from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.executor import BoundedExecutor, extract_clean_answer
from api.app.main import app
from api.app.planner import plan_run
from api.app.verification import Verifier
from packages.shared_schemas.schemas import AgentRole, Node, NodeResult, Plan, Run, RunRequest

AWS_QUERY = (
    "Compare AWS Lambda and Amazon EC2 for a small API with unpredictable traffic. "
    "Explain cost, scaling, operational effort, and when to choose each. "
    "Cite sources if retrieval is available."
)


class _FakeLiveAwsModel(ModelAdapter):
    """Simulates a live non-mock model returning cited answers matching attached passages."""

    def __init__(self, name: str = "fake-live-aws", text_override: str | None = None) -> None:
        super().__init__(name=name, tier="lightweight")
        self._text_override = text_override
        adapter_registry.register(name, self)

    async def generate(self, request, model_config):
        passages = request.get("passages") or []
        sources = request.get("sources") or []
        ea = request.get("evidence_assessment") or {}
        if self._text_override is not None:
            txt = self._text_override
        else:
            chunks = [
                f"According to [{p.get('source_title', 'Source')}]: {p.get('snippet', '')}"
                for p in passages
            ]
            if ea.get("missing_dimensions"):
                chunks.append(
                    "Unsupported dimensions (not present in retrieved evidence): "
                    + ", ".join(ea["missing_dimensions"])
                    + "."
                )
            txt = "\n\n".join(chunks)
        return AdapterResult(
            output=txt,
            provider="gemini",
            model="gemini-live-sim",
            tier=self.tier,
            usage={"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            cost_usd=0.0005,
            cost_basis="estimated",
            duration_ms=25,
            metadata={
                "passages": passages,
                "sources": sources,
                **({"evidence_assessment": ea} if ea else {}),
            },
        )


from contextlib import contextmanager
import tempfile

def _patch_ret_docs(docs):
    @contextmanager
    def _ctx():
        from api.app.adapters.retrieval import RetrievalAdapter
        from api.app.retrieval.vector_store import VectorDocumentStore

        with tempfile.TemporaryDirectory() as d:
            store = VectorDocumentStore(persist_dir=d, min_similarity=0.0, seed_default_kb=False)
            for doc_id, title, body in docs:
                store.ingest_document(
                    document_id=doc_id,
                    title=title,
                    content=body,
                    deduplicate_by_hash=False,
                )
            with patch.object(RetrievalAdapter, "_resolve_store", return_value=store):
                yield store
            store.close()

    return _ctx()


@pytest.mark.asyncio
async def test_a_and_g_full_four_dimensions_and_verifier_pass_gives_verified_success():
    """Case A & G: All 4 required dimensions supported + verifier passed -> verified_success."""
    docs = [
        (
            "aws_full",
            "AWS Lambda vs Amazon EC2 Complete Guide",
            "AWS Lambda uses pay-per-request and millisecond billing for zero idle cost, scales automatically for unpredictable traffic, and minimizes operational effort. "
            "Amazon EC2 bills hourly, scales via Auto Scaling groups, and requires OS patching operational effort. "
            "Choose AWS Lambda for spiky APIs and choose Amazon EC2 for steady workloads.",
        )
    ]
    req = RunRequest(query=AWS_QUERY, mode="balanced")
    plan = plan_run(req, run_id="t_partial_a", bypass_active_policy=True)
    assert "verifier" in plan.route

    ex = BoundedExecutor(Run(run_id="t_partial_a", mode="balanced", plan=plan), plan)
    with _patch_ret_docs(docs):
        res = await ex.execute()
    rec = ex.build_receipt(answer=extract_clean_answer(plan, res))
    assert rec.validation_status == "passed"
    assert rec.evidence[0]["task_outcome"] == "verified_success"
    assert len(rec.citations) == 1


@pytest.mark.asyncio
async def test_b_two_of_four_dimensions_honestly_disclosed_gives_partial_success():
    """Case B: Only 2/4 dimensions supported + honest disclosure -> partial_success (never verified_success)."""
    ad = _FakeLiveAwsModel(name="fake-live-partial-b")
    try:
        docs = [
            (
                "aws_partial_2d",
                "AWS Partial Cost & Scaling Note",
                "AWS Lambda bills per millisecond and autoscales dynamically for burst traffic. "
                "Amazon EC2 bills hourly with Auto Scaling groups.",
            )
        ]
        plan = Plan(
            run_id="t_partial_b",
            nodes=[
                Node(
                    node_id="ret1",
                    component_type="retrieval",
                    component="vector-retrieval",
                    agent_role=AgentRole.RESEARCH,
                    input={
                        "query": AWS_QUERY,
                        "target_entities": ["aws", "lambda", "amazon", "ec2"],
                        "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                    },
                ),
                Node(
                    node_id="m1",
                    component_type="model",
                    component="fake-live-partial-b",
                    agent_role=AgentRole.SOLVER,
                    input={
                        "prompt": AWS_QUERY,
                        "task_type": "document_qa",
                        "target_entities": ["aws", "lambda", "amazon", "ec2"],
                        "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                        "is_comparison": True,
                    },
                    depends_on=["ret1"],
                ),
                Node(
                    node_id="ver1",
                    component_type="verifier",
                    component="verifier",
                    agent_role=AgentRole.VERIFIER,
                    input={
                        "prompt": AWS_QUERY,
                        "task_type": "document_qa",
                        "target_entities": ["aws", "lambda", "amazon", "ec2"],
                        "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                        "is_comparison": True,
                    },
                    depends_on=["m1"],
                ),
            ],
            route=["vector-retrieval", "fake-live-partial-b", "verifier"],
            dependencies={
                "task_type": "document_qa",
                "mode": "balanced",
                "query": AWS_QUERY,
                "analysis": {
                    "task_type": "document_qa",
                    "risk": "moderate",
                    "complexity": "moderate",
                    "evidence_required": "moderate",
                    "is_comparison": True,
                    "target_entities": ["aws", "lambda", "amazon", "ec2"],
                    "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                },
            },
        )
        ex = BoundedExecutor(Run(run_id="t_partial_b", mode="balanced", plan=plan), plan)
        with _patch_ret_docs(docs):
            res = await ex.execute()
        rec = ex.build_receipt(answer=extract_clean_answer(plan, res))

        assert rec.verification_outcome == "partially_verified"
        assert rec.evidence[0]["task_outcome"] == "partial_success"
        assert rec.evidence[0]["confidence_score"] <= 0.78
        assert rec.evidence[0]["partial_evidence_reasons"]
        # Honesty/grounding checks themselves passed
        verif_m1 = next(v for v in rec.evidence[0]["verification"] if v["node_id"] == "m1")
        by_chk = {e["check"]: e["status"] for e in verif_m1["evidence"]}
        assert by_chk["document_grounding"] == "passed"
        assert by_chk["factual_support"] == "passed"
        assert by_chk["citation_correctness"] == "passed"
    finally:
        adapter_registry._adapters.pop("fake-live-partial-b", None)


def test_c_partial_aws_doc_with_demo_mock_via_api_never_verified_success():
    """Case C: Partial uploaded AWS file with demo/mock response -> API status completed but task_outcome=partial_success."""
    partial_doc = {
        "filename": "aws_partial.txt",
        "mime_type": "text/plain",
        "size": 120,
        "content": "AWS Lambda bills per millisecond and autoscales dynamically for burst traffic. Amazon EC2 bills hourly with Auto Scaling groups.",
    }
    with TestClient(app) as client:
        resp = client.post(
            "/api/runs",
            json={"query": AWS_QUERY, "mode": "balanced", "files": [partial_doc]},
        )
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]
        run_res = {}
        for _ in range(50):
            time.sleep(0.05)
            run_res = client.get(f"/api/runs/{run_id}").json()
            if run_res.get("status") in ("completed", "failed", "abstained"):
                break
        rec = run_res["receipt"]
        assert rec["verification_outcome"] == "demo"
        assert rec["evidence"][0]["task_outcome"] == "partial_success"
        assert rec["evidence"][0]["task_outcome"] != "verified_success"
        assert rec["evidence"][0]["partial_evidence_reasons"]
        assert len(rec["citations"]) == 1


@pytest.mark.asyncio
async def test_d_no_relevant_evidence_never_verified_success():
    """Case D: No relevant evidence and inadequate answer -> failed or abstained, never verified_success."""
    req = RunRequest(query=AWS_QUERY, mode="balanced")
    plan = plan_run(req, run_id="t_partial_d", bypass_active_policy=True)
    ex = BoundedExecutor(Run(run_id="t_partial_d", mode="balanced", plan=plan), plan)
    res = await ex.execute()
    rec = ex.build_receipt(answer=extract_clean_answer(plan, res))
    assert rec.citations == []
    assert rec.validation_status in ("failed", "abstained")
    assert rec.evidence[0]["task_outcome"] in ("verification_failed", "abstained")


@pytest.mark.asyncio
async def test_e_full_evidence_coverage_with_failed_verifier_gives_verification_failed():
    """Case E: 4/4 dimensions retrieved, yet answer cites wrong metric -> verification_failed."""
    bad_ans = (
        "According to [AWS Complete Guide]: AWS Lambda bills $9.99 per millisecond, scales automatically, "
        "requires zero operational effort, and you should choose Lambda over EC2 for steady loads."
    )
    ad = _FakeLiveAwsModel(name="fake-live-bad-e", text_override=bad_ans)
    try:
        docs = [
            (
                "aws_full",
                "AWS Complete Guide",
                "AWS Lambda uses pay-per-request billing, scales automatically for burst traffic, and avoids server maintenance operational effort. "
                "Amazon EC2 bills hourly with Auto Scaling and requires patching. Choose Lambda for spiky workloads and EC2 for sustained workloads.",
            )
        ]
        plan = Plan(
            run_id="t_partial_e",
            max_retries=1,
            nodes=[
                Node(
                    node_id="ret1",
                    component_type="retrieval",
                    component="vector-retrieval",
                    agent_role=AgentRole.RESEARCH,
                    input={"query": AWS_QUERY},
                ),
                Node(
                    node_id="m1",
                    component_type="model",
                    component="fake-live-bad-e",
                    agent_role=AgentRole.SOLVER,
                    input={"prompt": AWS_QUERY, "task_type": "document_qa", "is_comparison": True},
                    depends_on=["ret1"],
                ),
                Node(
                    node_id="ver1",
                    component_type="verifier",
                    component="verifier",
                    agent_role=AgentRole.VERIFIER,
                    input={"prompt": AWS_QUERY, "task_type": "document_qa", "is_comparison": True},
                    depends_on=["m1"],
                ),
            ],
            route=["vector-retrieval", "fake-live-bad-e", "verifier"],
            dependencies={
                "task_type": "document_qa",
                "mode": "balanced",
                "query": AWS_QUERY,
                "analysis": {
                    "task_type": "document_qa",
                    "risk": "moderate",
                    "complexity": "moderate",
                    "evidence_required": "moderate",
                    "is_comparison": True,
                    "target_entities": ["aws", "lambda", "amazon", "ec2"],
                    "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                },
            },
        )
        ex = BoundedExecutor(Run(run_id="t_partial_e", mode="balanced", plan=plan), plan)
        with _patch_ret_docs(docs):
            await ex.execute()
        rec = ex.build_receipt()
        assert rec.verification_outcome in ("failed", "abstained")
        assert rec.verification_outcome != "verified"
        assert rec.evidence[0]["task_outcome"] == "verification_failed"
    finally:
        adapter_registry._adapters.pop("fake-live-bad-e", None)


@pytest.mark.asyncio
async def test_f_missing_mandatory_verification_never_verified_success():
    """Case F: Plan requiring verification without verifier execution -> success_without_required_verification."""
    ad = _FakeLiveAwsModel(name="fake-live-nover-f")
    try:
        docs = [
            (
                "aws_full",
                "AWS Complete Guide",
                "AWS Lambda bills per millisecond, scales automatically, minimizes operational effort, "
                "and works best for spiky traffic; choose Amazon EC2 for steady predictable loads.",
            )
        ]
        plan = Plan(
            run_id="t_partial_f",
            nodes=[
                Node(
                    node_id="ret1",
                    component_type="retrieval",
                    component="vector-retrieval",
                    agent_role=AgentRole.RESEARCH,
                    input={"query": AWS_QUERY},
                ),
                Node(
                    node_id="m1",
                    component_type="model",
                    component="fake-live-nover-f",
                    agent_role=AgentRole.SOLVER,
                    input={"prompt": AWS_QUERY, "task_type": "document_qa", "is_comparison": True},
                    depends_on=["ret1"],
                ),
            ],
            route=["vector-retrieval", "fake-live-nover-f"],
            dependencies={
                "task_type": "document_qa",
                "mode": "high_assurance",
                "query": AWS_QUERY,
                "analysis": {
                    "task_type": "document_qa",
                    "risk": "high",
                    "complexity": "high",
                    "evidence_required": "high",
                    "is_comparison": True,
                    "target_entities": ["aws", "lambda", "amazon", "ec2"],
                    "required_dimensions": ["cost", "scaling", "operational effort", "selection criteria"],
                },
            },
        )
        ex = BoundedExecutor(Run(run_id="t_partial_f", mode="high_assurance", plan=plan), plan)
        with _patch_ret_docs(docs):
            await ex.execute()
        rec = ex.build_receipt()
        assert rec.verification_outcome == "unverified"
        assert rec.evidence[0]["task_outcome"] == "success_without_required_verification"
        assert rec.evidence[0]["task_outcome"] != "verified_success"
    finally:
        adapter_registry._adapters.pop("fake-live-nover-f", None)


@pytest.mark.asyncio
async def test_gemini_transient_retry_and_error_classification_without_leaking_secrets(monkeypatch):
    """Executor retries GeminiAdapter once on transient timeout, never retries 401, and never leaks keys."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-fake-secret-9876543210-key")
    adapter = GeminiAdapter(name="test-gemini-retry", tier="lightweight")
    try:
        good_resp = MagicMock(spec=httpx.Response)
        good_resp.status_code = 200
        good_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "PONG"}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
        }
        post_mock = AsyncMock(side_effect=[httpx.ReadTimeout("timed out"), good_resp])
        client_cm = MagicMock()
        client_cm.__aenter__ = AsyncMock(return_value=MagicMock(post=post_mock))
        client_cm.__aexit__ = AsyncMock(return_value=None)

        plan = Plan(
            run_id="t_gem_retry",
            nodes=[
                Node(
                    node_id="g1",
                    component_type="model",
                    component="test-gemini-retry",
                    agent_role=AgentRole.SOLVER,
                    input={"prompt": "Reply PONG"},
                    max_retries=1,
                    timeout_ms=10000,
                )
            ],
            route=["test-gemini-retry"],
            dependencies={"task_type": "general", "mode": "balanced"},
        )
        ex = BoundedExecutor(Run(run_id="t_gem_retry", mode="balanced", plan=plan), plan)
        with patch("api.app.adapters.gemini.httpx.AsyncClient", return_value=client_cm):
            await ex.execute()
        rec = ex.build_receipt()
        assert rec.answer == "PONG"
        assert rec.retry_count == 1
        assert post_mock.await_count == 2

        # Non-retryable 401 auth failure stops immediately without retry and redacts key
        auth_resp = MagicMock(spec=httpx.Response)
        auth_resp.status_code = 401
        auth_resp.text = "Invalid key AIza-fake-secret-9876543210-key"
        auth_post = AsyncMock(return_value=auth_resp)
        auth_cm = MagicMock()
        auth_cm.__aenter__ = AsyncMock(return_value=MagicMock(post=auth_post))
        auth_cm.__aexit__ = AsyncMock(return_value=None)

        with patch("api.app.adapters.gemini.httpx.AsyncClient", return_value=auth_cm):
            err_res = await adapter.generate({"prompt": "Reply PONG"}, {})
        assert err_res.metadata["provider_error"] is True
        assert err_res.metadata["retryable"] is False
        assert err_res.metadata["error_category"] == "auth_failed"
        assert "AIza-fake-secret" not in json.dumps(err_res.to_node_result("n").model_dump())
    finally:
        adapter_registry._adapters.pop("test-gemini-retry", None)


def test_citation_correctness_handles_source_index_and_comma_lists_strictly():
    """Citation check supports [Source 1] and [Title A, Title B] while rejecting wrong sources."""
    v = Verifier()
    sources = [
        {"source_id": "s1", "title": "AWS Lambda Guide"},
        {"source_id": "s2", "title": "Amazon EC2 Guide"},
    ]
    passages = [
        {"source_id": "s1", "source_title": "AWS Lambda Guide", "snippet": "AWS Lambda scales automatically with millisecond billing."},
        {"source_id": "s2", "source_title": "Amazon EC2 Guide", "snippet": "Amazon EC2 uses virtual instances billed hourly."},
    ]
    ok = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={
                "text": "AWS Lambda scales automatically [Source 1]. Both services differ in billing model [AWS Lambda Guide, Amazon EC2 Guide].",
                "sources": sources,
                "passages": passages,
            },
        )
    }
    vr_ok = v.verify("document_qa", ok, plan_dependencies={"query": "Compare AWS Lambda and Amazon EC2"})[0]
    assert {c.name: c.passed for c in vr_ok.checks}["citation_correctness"] is True

    bad = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={
                "text": "AWS Lambda scales automatically [Source 9].",
                "sources": sources,
                "passages": passages,
            },
        )
    }
    vr_bad = v.verify("document_qa", bad, plan_dependencies={"query": "Compare AWS Lambda and Amazon EC2"})[0]
    assert {c.name: c.passed for c in vr_bad.checks}["citation_correctness"] is False

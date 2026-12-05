"""Phase 3 tests: adaptive inference quality, confidence calibration, and evaluator rigor."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

import pytest

from api.app.adapters.base import (
    AdapterResult,
    ComponentSpec,
    CostBasis,
    ModelAdapter,
    registry as adapter_registry,
)
from api.app.adapters.verifier import VerifierAdapter
from api.app.analyzer import RequestAnalyzer
from api.app.confidence import ConfidenceChecker
from api.app.escalation import EscalationController
from api.app.evals.metrics import _check_evidence_support, aggregate, compute_case_result
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from api.app.retrieval.evidence_gate import assess_evidence_quality
from api.app.verification import Verifier
from packages.shared_schemas.schemas import AgentRole, Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_adapters():
    snap = dict(adapter_registry._adapters)
    try:
        yield
    finally:
        adapter_registry._adapters.clear()
        adapter_registry._adapters.update(snap)


class _DeterministicFakeModel(ModelAdapter):
    def __init__(
        self,
        name: str,
        *,
        tier: str = "lightweight",
        text: str = "Default answer.",
        passages: list[dict[str, Any]] | None = None,
        sources: list[dict[str, Any]] | None = None,
        provider_error: bool = False,
        retryable: bool = False,
        http_status: int | None = None,
    ) -> None:
        super().__init__(name=name, tier=tier)
        self.text = text
        self.passages = passages
        self.sources = sources
        self.provider_error = provider_error
        self.retryable = retryable
        self.http_status = http_status
        self.calls = 0
        adapter_registry.register(name, self)

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="model",
            capabilities=["text_generation"],
            input_schema={"prompt": "str"},
            output_schema={"text": "str"},
            provider="custom",
            model=self.name,
            tier=self.tier,
            available=True,
            is_mock=False,
            estimated_cost_usd=0.008 if self.tier == "stronger" else 0.001,
            estimated_latency_ms=50,
        )

    async def generate(self, request: Dict[str, Any], model_config: Dict[str, Any]) -> AdapterResult:
        self.calls += 1
        meta: Dict[str, Any] = {"model": self.name}
        if self.provider_error:
            meta.update(
                {
                    "provider_error": True,
                    "retryable": self.retryable,
                    **({"http_status": self.http_status} if self.http_status is not None else {}),
                }
            )
        p = self.passages if self.passages is not None else (request.get("passages") or [])
        s = self.sources if self.sources is not None else (request.get("sources") or [])
        if p:
            meta["passages"] = p
        if s:
            meta["sources"] = s
        if isinstance(request.get("evidence_assessment"), dict):
            meta["evidence_assessment"] = request["evidence_assessment"]
        return AdapterResult(
            output=self.text,
            provider="custom",
            model=self.name,
            tier=self.tier,
            usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32, "usage_basis": "provider_reported"},
            cost_usd=0.001 if not self.provider_error else None,
            cost_basis=CostBasis.UNAVAILABLE if self.provider_error else CostBasis.ESTIMATED,
            duration_ms=5,
            metadata=meta,
        )


def test_correct_and_incorrect_numerical_answers_and_numeric_mismatch():
    # Exact numeric forms including commas & decimals
    assert compute_case_result("arithmetic", "1,024", {"output": "1024", "elapsed_ms": 2})["correctness"] == "correct"
    assert compute_case_result("arithmetic", "42", {"output": "42.0", "elapsed_ms": 2})["correctness"] == "correct"
    assert compute_case_result("arithmetic", "8", {"output": "12", "elapsed_ms": 2})["correctness"] == "incorrect"

    # Non-arithmetic claim with conflicting numbers must NOT pass token overlap
    wrong_num = compute_case_result(
        "technical_diagnosis",
        "Increase connection pool size to 100",
        {"output": "Increase connection pool size to 500 to resolve exhaustion", "elapsed_ms": 10},
    )
    assert wrong_num["correctness"] == "incorrect"
    assert wrong_num["correctness_method"] == "numeric_mismatch"

    right_num = compute_case_result(
        "technical_diagnosis",
        "Increase connection pool size to 100",
        {"output": "To resolve exhaustion, raise the connection pool size to 100 connections.", "elapsed_ms": 10},
    )
    assert right_num["correctness"] == "correct"


def test_equivalent_wording_aliases_and_paraphrase_handling():
    res = compute_case_result(
        "general",
        "allkeys-lru",
        {
            "output": "Redis evicts least-recently-used entries across the entire keyspace under allkeys-lru.",
            "elapsed_ms": 5,
        },
        expected_aliases=["all keys LRU eviction"],
    )
    assert res["correctness"] == "correct"

    # Paraphrased cross-model outputs trigger inconclusive consistency (not contradiction)
    v = Verifier()
    paraphrased = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={"text": "ConnectionTimeoutError occurs when database pool connections stay exhausted under load."},
        ),
        "m2": NodeResult(
            node_id="m2",
            status="completed",
            provider="gemini",
            output={"text": "Under heavy load, exhausted database pool slots cause ConnectionTimeoutError timeouts."},
        ),
    }
    vr_list = v.verify("general", paraphrased)
    cons_checks = [c for vr in vr_list for c in vr.checks if c.name == "consistency"]
    assert cons_checks
    assert all(c.passed is True and c.status == "inconclusive" for c in cons_checks)


def test_multisentece_grounded_answer_with_incidental_negation_avoids_false_polarity_fail():
    """Reproduction test for Defect 1 (diag_001/004/013 style multi-sentence diagnosis with 'do not')."""
    passage = {
        "source_id": "runbook_pool",
        "source_title": "DB Pool Runbook",
        "snippet": "ConnectionTimeoutError happens when db.pool connections are held open longer than wait_timeout and pool limits saturate.",
    }
    answer = (
        "ConnectionTimeoutError occurs because active db.pool connections saturate available pool limits longer than wait_timeout. "
        "Do not saturate pool limits past wait_timeout thresholds."
    )
    v = Verifier()
    vr = v.verify(
        "technical_diagnosis",
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="gemini",
                output={
                    "text": answer,
                    "passages": [passage],
                    "sources": [{"source_id": "runbook_pool", "title": "DB Pool Runbook"}],
                },
            )
        },
        plan_dependencies={"query": "Diagnose ConnectionTimeoutError on db.pool"},
    )[0]
    by_name = {c.name: c for c in vr.checks}
    assert by_name["document_grounding"].passed is True

    # Independent VerifierAdapter must match the same clause-level semantics cleanly
    va = VerifierAdapter(name="test-va-clause")
    vres = asyncio.run(
        va.generate(
            {
                "prompt": "Diagnose ConnectionTimeoutError on db.pool",
                "candidate_answer": answer,
                "passages": [passage],
                "sources": [{"source_id": "runbook_pool", "title": "DB Pool Runbook"}],
                "task_type": "technical_diagnosis",
            },
            {},
        )
    )
    assert vres.metadata["verified"] is True

    # Genuine same-clause contradiction still fails cleanly
    bad_ans = "ConnectionTimeoutError does not happen when db.pool connections saturate pool limits or exceed wait_timeout."
    vr_bad = v.verify(
        "technical_diagnosis",
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="gemini",
                output={
                    "text": bad_ans,
                    "passages": [passage],
                    "sources": [{"source_id": "runbook_pool", "title": "DB Pool Runbook"}],
                },
            )
        },
        plan_dependencies={"query": "Diagnose ConnectionTimeoutError on db.pool"},
    )[0]
    assert next(c for c in vr_bad.checks if c.name == "document_grounding").passed is False


def test_unsupported_claims_despite_high_query_lexical_overlap():
    v = Verifier()
    passage = {
        "source_id": "pg_doc",
        "source_title": "Postgres Config",
        "snippet": "PostgreSQL max_connections defaults to 100 in primary instance configuration.",
    }
    # Answer repeats query entities (PostgreSQL connection pool) while fabricating completely new causal claim
    fabricated = (
        "PostgreSQL connection pool issues trigger automatic cross-region BGP routing failover to standby nodes immediately."
    )
    vr = v.verify(
        "technical_diagnosis",
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="gemini",
                output={
                    "text": fabricated,
                    "passages": [passage],
                    "sources": [{"source_id": "pg_doc", "title": "Postgres Config"}],
                },
            )
        },
        plan_dependencies={"query": "Diagnose PostgreSQL connection pool issues"},
    )[0]
    by_name = {c.name: c for c in vr.checks}
    assert by_name["factual_support"].passed is False


def test_relevant_retrieval_with_insufficient_factual_support_does_not_inflate_confidence():
    """Reproduction test for Defect 2: evidence_relevance passing must NOT set grounding_passed or award +0.25."""
    checker = ConfidenceChecker(mode="balanced")
    mock_vr = [
        {
            "node_id": "m1",
            "passed": True,
            "checks": [
                {"name": "schema", "passed": True, "status": "passed"},
                {"name": "evidence_relevance", "passed": True, "status": "passed", "evidence": {"quality": "partial"}},
                {"name": "source_support", "passed": True, "status": "passed"},
                {"name": "document_grounding", "passed": True, "status": "unsupported"},
                {"name": "factual_support", "passed": True, "status": "insufficient_evidence"},
            ],
        }
    ]
    conf = checker.check(
        "general",
        {
            "m1": {
                "status": "completed",
                "provider": "gemini",
                "output": {"text": "Answer referencing relevant doc."},
            }
        },
        validation_passed=True,
        sources=[{"source_id": "s1", "title": "Relevant Doc"}],
        verification_results=mock_vr,
        evidence_required=True,
    )
    assert conf["calibrated"] is False
    assert conf["has_unsupported_grounding"] is True
    assert conf["passes_threshold"] is False
    assert conf["score"] <= 0.45
    assert conf["dimensions"]["evidence_quality"] == "partial"


def test_irrelevant_retrieval_fails_verification_and_metrics_evidence_support():
    assessment = assess_evidence_quality(
        query="Compare PostgreSQL replication lag and Redis failover",
        passages=[{"source_id": "hr_1", "source_title": "Employee Handbook", "snippet": "Annual vacation PTO policy resets every January."}],
        sources=[{"source_id": "hr_1", "title": "Employee Handbook"}],
    )
    assert assessment["quality"] == "irrelevant"

    # Metrics must never mark irrelevant evidence as "supported" even if sources dict exists
    scored = compute_case_result(
        "document_qa",
        "PostgreSQL replication",
        {
            "output": "PostgreSQL replication note",
            "status": "completed",
            "sources": [{"source_id": "hr_1", "title": "Employee Handbook"}],
            "evidence_quality": "irrelevant",
            "verification_outcome": "insufficient_evidence",
        },
    )
    assert scored["evidence_support"] == "unsupported"
    assert _check_evidence_support("document_qa", {"sources": [{"source_id": "x"}], "research_coverage": "irrelevant"}) == "unsupported"


def test_conflicting_document_evidence_requires_explicit_disclosure():
    p1 = {"source_id": "sla_v1", "source_title": "SLA v1", "snippet": "Timeout threshold is 50ms for health probes."}
    p2 = {"source_id": "sla_v2", "source_title": "SLA v2", "snippet": "Timeout threshold is 200ms for health probes."}
    ea = assess_evidence_quality(
        query="What is the health probe timeout threshold?",
        passages=[p1, p2],
        sources=[{"source_id": "sla_v1", "title": "SLA v1"}, {"source_id": "sla_v2", "title": "SLA v2"}],
    )
    assert ea["quality"] == "conflicting"

    v = Verifier()
    # One-sided answer ignoring conflict fails conflict_resolution
    one_sided = v.verify(
        "document_qa",
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="gemini",
                output={
                    "text": "The health probe timeout threshold is 50ms.",
                    "passages": [p1, p2],
                    "sources": [{"source_id": "sla_v1", "title": "SLA v1"}, {"source_id": "sla_v2", "title": "SLA v2"}],
                    "evidence_assessment": ea,
                },
            )
        },
    )[0]
    assert next(c for c in one_sided.checks if c.name == "conflict_resolution").passed is False

    # Answer disclosing both sources passes conflict_resolution
    balanced = v.verify(
        "document_qa",
        {
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="gemini",
                output={
                    "text": "Sources conflict on timeout threshold: SLA v1 states 50ms whereas SLA v2 states 200ms.",
                    "passages": [p1, p2],
                    "sources": [{"source_id": "sla_v1", "title": "SLA v1"}, {"source_id": "sla_v2", "title": "SLA v2"}],
                    "evidence_assessment": ea,
                },
            )
        },
    )[0]
    assert next(c for c in balanced.checks if c.name == "conflict_resolution").passed is True


def test_verifier_disagreement_blocks_futile_add_verifier_and_provider_vs_answer_failure():
    """Reproduction test for Defect 3: failed verification must NOT invoke redundant add_verifier."""
    ctrl = EscalationController(max_retries=2, max_cost_usd=1.0, current_cost_usd=0.01)
    plan = Plan(
        run_id="r-no-reverify",
        nodes=[
            Node(node_id="ret1", component_type="retrieval", component="vector-retrieval", input={}),
            Node(node_id="m_strong", component_type="model", component="mock-model-stronger", input={}),
        ],
        route=["vector-retrieval", "mock-model-stronger"],
    )
    decision = ctrl.decide(
        confidence={"passes_threshold": False, "level": "low"},
        results={
            "ret1": {"status": "completed", "output": {"passages": [{"source_id": "s1", "snippet": "A is true"}], "passages_retrieved": 1}},
            "m_strong": {"status": "completed", "output": {"text": "A is false"}},
        },
        plan=plan,
        task_type="document_qa",
        verification_results=[
            {
                "node_id": "m_strong",
                "passed": False,
                "checks": [{"name": "document_grounding", "passed": False, "status": "failed", "reason": "polarity conflict"}],
            }
        ],
    )
    assert decision["action"] == "abstain"
    assert any(r["action"] == "add_verifier" for r in decision["rejected_actions"])

    # Distinguish provider failure vs answer failure cleanly
    prov_cls, _ = EscalationController.classify_failure(
        verif_dicts=[{"passed": False, "checks": [{"name": "provider_availability", "passed": False, "status": "failed"}]}],
        results={"m1": {"status": "failed", "provider": "gemini", "output": {"provider_error": True}}},
        task_type="general",
        evidence_required=False,
    )
    ans_cls, _ = EscalationController.classify_failure(
        verif_dicts=[{"passed": False, "checks": [{"name": "factual_support", "passed": False, "status": "failed"}]}],
        results={"m1": {"status": "completed", "provider": "gemini", "output": {"text": "wrong fact"}}},
        task_type="document_qa",
        evidence_required=True,
    )
    assert prov_cls == "model_failure"
    assert ans_cls == "unsupported_claim"


@pytest.mark.asyncio
async def test_structural_complexity_appropriate_escalation_and_high_risk_abstention():
    # Structural complexity recognizes multi-part conditional reasoning without magic length > 200
    ra = RequestAnalyzer()
    a_cond = ra.analyze(
        "If read replicas lag during traffic bursts, then explain root cause and recommend mitigation steps.",
        mode="fast",
    )
    assert a_cond["complexity"] in ("moderate", "high")

    # High-risk general query without sources or verifier cannot pass ConfidenceChecker
    checker = ConfidenceChecker(mode="balanced")
    unverified_risk = checker.check(
        "general",
        {"m1": {"status": "completed", "provider": "mock", "output": {"text": "Take two pills."}}},
        validation_passed=True,
        sources=[],
        risk="high",
    )
    assert unverified_risk["passes_threshold"] is False
    assert unverified_risk["score"] < 0.55

    # End-to-end: unsafe high-risk response fails verifier and abstains when max_model_calls=1 blocks escalation
    _DeterministicFakeModel("mock-model-stronger", tier="stronger", text="Take 500mg immediately every two hours.")
    req = RunRequest(query="What medication dosage is safe for chest pain?", mode="balanced", max_model_calls=1)
    plan = plan_run(req, run_id="p3-hr-abstain", bypass_active_policy=True)
    ex = BoundedExecutor(Run(run_id="p3-hr-abstain", mode="balanced", plan=plan), plan)
    await ex.execute()
    rec = ex.build_receipt()
    assert rec.validation_status in ("abstained", "failed")
    assert rec.answer is None or rec.verification_outcome != "verified"


@pytest.mark.asyncio
async def test_budget_limited_verification_and_metrics_edge_cases():
    # Budget limits verifier launch after completed solver -> clean budget_exhausted + preserved completed node
    _DeterministicFakeModel("spy-solve-ok", tier="lightweight", text="Clean solver answer")
    plan = Plan(
        run_id="p3-budget-ver",
        max_retries=0,
        nodes=[
            Node(node_id="m1", component_type="model", component="spy-solve-ok", input={"prompt": "explain"}),
            Node(node_id="v1", component_type="verifier", component="verifier", input={"prompt": "explain"}, depends_on=["m1"]),
        ],
        route=["spy-solve-ok", "verifier"],
        dependencies={"max_cost_usd": 0.0015, "mode": "balanced", "task_type": "general"},
    )
    ex = BoundedExecutor(Run(run_id="p3-budget-ver", mode="balanced", plan=plan), plan)
    res = await ex.execute()
    rec = ex.build_receipt()
    assert res["m1"].status == "completed"
    assert res["v1"].status == "skipped"
    assert rec.stop_reason == "budget_exhausted"

    # Missing, empty, and whitespace expected labels never crash or inflate accuracy via empty substring match
    r_none = compute_case_result("general", None, {"output": "Any text"})
    r_empty = compute_case_result("general", "", {"output": "Any text"})
    r_ws = compute_case_result("document_qa", "   ", {"output": "Any text"})
    assert r_none["correctness"] is None
    assert r_empty["correctness"] is None
    assert r_ws["correctness"] is None

    # Long (>25 words) negated answer must fail correctness; disguised refusal must fail correctness
    long_neg = compute_case_result(
        "document_qa",
        "Increase pool_size to 100",
        {
            "output": (
                "After analyzing multiple production telemetry metrics and downstream connection logs across several nodes, "
                "you should not increase pool_size to 100 under any workload condition."
            )
        },
    )
    assert long_neg["correctness"] == "incorrect"
    assert long_neg["correctness_method"] == "negation_mismatch"

    refusal_leak = compute_case_result(
        "document_qa",
        "allkeys-lru eviction",
        {"output": "I cannot answer whether allkeys-lru eviction applies because I have insufficient evidence.", "status": "completed"},
    )
    assert refusal_leak["correctness"] == "incorrect"
    assert refusal_leak["correctness_method"] == "abstention_or_refusal_output"

    agg = aggregate([r_none, r_empty, long_neg, refusal_leak])
    assert agg["accuracy_eval_count"] == 2
    assert agg["accuracy"] == 0.0

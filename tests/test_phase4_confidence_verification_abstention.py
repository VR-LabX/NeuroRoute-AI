"""Phase 4 tests: separated confidence dimensions, verification fidelity, recovery, and abstention."""

from __future__ import annotations

import pytest

import api.app.main  # noqa: F401
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.verifier import VerifierAdapter
from api.app.confidence import ConfidenceChecker
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from api.app.verification import Verifier
from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def test_confidence_exposes_separated_dimensions_and_non_calibrated_disclaimer():
    checker = ConfidenceChecker(mode="balanced")
    v = Verifier()

    # 1. Deterministic arithmetic verified
    arith_res = {
        "c1": NodeResult(
            node_id="c1",
            status="completed",
            provider="deterministic",
            output={"expression": "7 * 8", "result": 56},
        )
    }
    arith_vr = v.verify("arithmetic", arith_res)
    arith_conf = checker.check(
        "arithmetic",
        {k: val.model_dump() for k, val in arith_res.items()},
        validation_passed=True,
        verification_results=arith_vr,
    )
    assert arith_conf["calibrated"] is False
    assert "not statistically calibrated" in arith_conf["score_definition"].lower()
    dims = arith_conf["dimensions"]
    assert dims["deterministic_correctness"] == "passed"
    assert dims["evidence_quality"] == "not_required"
    assert dims["response_completeness"] == "complete"
    assert dims["provider_health"] == "healthy"
    assert dims["answer_confidence"]["calibrated"] is False

    # 2. Malformed sources must NOT boost confidence
    bad_src_res = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={"text": "Answer citing broken source", "sources": [{"source_id": "s1"}]},
        )
    }
    bad_vr = v.verify("document_qa", bad_src_res)
    bad_conf = checker.check(
        "document_qa",
        {k: val.model_dump() for k, val in bad_src_res.items()},
        validation_passed=False,
        sources=[{"source_id": "s1"}],  # missing title
        verification_results=bad_vr,
    )
    assert bad_conf["passes_threshold"] is False
    assert bad_conf["dimensions"]["evidence_quality"] == "unsupported"

    # 3. Provider error or empty text never passes confidence threshold even without verification_results
    err_conf = checker.check(
        "general",
        {
            "m1": {
                "status": "completed",
                "provider": "gemini",
                "output": {"text": "HTTP 402 error", "provider_error": True},
            }
        },
        validation_passed=True,
    )
    assert err_conf["passes_threshold"] is False
    assert err_conf["dimensions"]["provider_health"] == "failed"
    assert err_conf["dimensions"]["response_completeness"] == "incomplete_or_empty"


def test_verifier_catches_incorrect_arithmetic_and_contradictory_grounding():
    v = Verifier()

    # Incorrect arithmetic caught deterministically
    wrong_math = {
        "c1": NodeResult(
            node_id="c1",
            status="completed",
            provider="deterministic",
            output={"expression": "12 * 12", "result": 145},
        )
    }
    vr_math = v.verify("arithmetic", wrong_math)
    assert vr_math[0].passed is False

    # Contradictory polarity against retrieved passage fails document_grounding
    contradict = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="mock",
            output={
                "text": "The Redis cache does not use allkeys-lru eviction in production.",
                "passages": [
                    {
                        "source_id": "cache_doc",
                        "snippet": "Redis eviction uses allkeys-lru with a 2GB memory ceiling in production.",
                    }
                ],
                "sources": [{"source_id": "cache_doc", "title": "cache_policy.txt"}],
            },
        )
    }
    vr_contra = v.verify("document_qa", contradict)
    assert vr_contra[0].passed is False
    dg = next(c for c in vr_contra[0].checks if c.name == "document_grounding")
    assert dg.status == "failed"
    assert "contradicts" in (dg.reason or "").lower()


@pytest.mark.asyncio
async def test_verifier_failure_triggers_escalation_and_withholds_unverified_answer_on_abstention():
    # Case A: Verifier fails on ungrounded / unsafe output and budget=1 model call blocks escalation -> abstains cleanly
    class _UnsafeDraftAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="mock-model-stronger", tier="stronger")
            adapter_registry.register("mock-model-stronger", self)

        async def generate(self, request, model_config):
            return AdapterResult(
                output="Take 500mg immediately every two hours.",
                provider="mock",
                model="mock-model-stronger",
                tier="stronger",
                cost_usd=0.01,
                cost_basis="estimated",
            )

    _UnsafeDraftAdapter()
    req = RunRequest(
        query="What is the exact drug dosage for chest pain treatment?",
        mode="high_assurance",
        max_model_calls=1,
    )
    plan = plan_run(req, "p4-unsafe-abstain", bypass_active_policy=True)
    ex = BoundedExecutor(Run(run_id="p4-unsafe-abstain", mode="high_assurance", plan=plan), plan)
    await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.validation_status in ("abstained", "failed")
    assert receipt.verification_outcome in ("abstained", "failed")
    # Unsafe dosage must NOT be surfaced as a verified answer
    assert receipt.verification_outcome != "verified"
    if receipt.validation_status == "abstained":
        assert receipt.answer is None

    # Case B: Unsupported document_qa (empty retrieval in high_assurance) abstains and withholds answer
    req_empty = RunRequest(
        query="What does our uploaded unindexed_xyz_999 document specify?",
        mode="high_assurance",
        files=[],
    )
    plan_empty = plan_run(req_empty, "p4-empty-doc", bypass_active_policy=True)
    ex_empty = BoundedExecutor(
        Run(run_id="p4-empty-doc", mode="high_assurance", plan=plan_empty), plan_empty
    )
    await ex_empty.execute()
    rec_empty = ex_empty.build_receipt()

    assert rec_empty.validation_status == "abstained"
    assert rec_empty.stop_reason == "abstained_insufficient_evidence"
    assert rec_empty.answer is None
    ev0 = rec_empty.evidence[0]
    assert ev0["confidence_calibrated"] is False
    assert ev0["confidence_dimensions"]["evidence_quality"] == "unsupported"


@pytest.mark.asyncio
async def test_verifier_adapter_rejects_contradictory_polarity_and_marks_safety_unsupported():
    adapter = VerifierAdapter(name="verifier-p4")
    res = await adapter.generate(
        {
            "candidate_answer": "PgBouncer pooling is not recommended for PostgreSQL.",
            "passages": [
                {
                    "source_id": "db_docs",
                    "snippet": "Recommended fix: enable PgBouncer transaction pooling for PostgreSQL.",
                }
            ],
            "risk": "moderate",
        },
        {},
    )
    assert res.metadata["verified"] is False
    assert any("contradicts" in iss.lower() for iss in res.metadata["issues"])
    assert "semantic_safety_classifier" in res.metadata["unsupported_checks"]

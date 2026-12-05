"""Focused Slice 2 tests: multi-round bounded recovery, verification fidelity, and Gemini multimodal inlineData."""

from __future__ import annotations

import base64
import os
import struct
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import api.app.main  # noqa: F401 — ensure default adapters are registered when run standalone
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.adapters.verifier import VerifierAdapter
from api.app.confidence import ConfidenceChecker
from api.app.escalation import EscalationController
from api.app.executor import BoundedExecutor
from api.app.gateway import GatewayError, get_run_media, validate_and_process_files
from api.app.planner import plan_run
from api.app.verification import Verifier
from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry_and_env():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def _sample_png_b64() -> str:
    import binascii
    import zlib

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", binascii.crc32(ctype + data) & 0xFFFFFFFF)
        )

    width, height = 16, 16
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + (b"\x20\x60\xc0" * width) for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return base64.b64encode(png_bytes).decode("ascii")


def _sample_wav_b64() -> str:
    wav_bytes = (
        b"RIFF"
        + struct.pack("<I", 36 + 1600)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
        + b"data"
        + struct.pack("<I", 1600)
    )
    return base64.b64encode(wav_bytes).decode("ascii")


# ---------------------------------------------------------------------------
# Phase 2A — Bounded Agentic Recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_round_recovery_provenance_and_termination(monkeypatch):
    """Two-round recovery: transient failure switches adapter (R1), then adds verifier (R2)."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("USE_LIVE_HF", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-gem-key")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("HF_LIGHTWEIGHT_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
    monkeypatch.setenv("HF_STRONGER_MODEL", "Qwen/Qwen3.8-27B")

    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    GeminiAdapter(name="gemini-model", tier="stronger")
    HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
    HuggingFaceAdapter(name="hf-model", tier="stronger")

    plan = Plan(
        run_id="r_multi_round",
        max_retries=2,
        nodes=[
            Node(
                node_id="gem_init",
                component_type="model",
                component="gemini-model-light",
                input={"prompt": "Explain consensus protocols."},
                depends_on=[],
                max_retries=0,
            )
        ],
        route=["gemini-model-light"],
        dependencies={
            "task_type": "general",
            "mode": "high_assurance",
            "query": "Explain consensus protocols.",
        },
    )

    # First Gemini attempt fails transiently (503); HF stronger succeeds cleanly,
    # Wait: HF alone without verifier scores < high_assurance threshold -> Round 2 adds verifier!
    gem_503 = MagicMock(status_code=503, text="service overloaded")
    gem_503_2 = MagicMock(status_code=503, text="service overloaded")
    hf_ok = MagicMock(
        status_code=200,
        text="{}",
    )
    hf_ok.json.return_value = {
        "model": "Qwen/Qwen3.8-27B",
        "choices": [{"message": {"content": "Raft and Paxos ensure replicated state consensus."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }

    async def _dispatch(url, headers=None, json=None):
        return gem_503 if "generativelanguage" in str(url) else hf_ok

    with patch("httpx.AsyncClient") as client_mock:
        client_mock.return_value.__aenter__.return_value.post = AsyncMock(side_effect=_dispatch)

        ex = BoundedExecutor(Run(run_id="r_multi_round", mode="high_assurance"), plan)
        await ex.execute()
        rec = ex.build_receipt()

    # Round 1 switched cross-provider to hf-model; Round 2 added independent verifier
    assert len(rec.escalation_history) == 2
    assert rec.escalation_history[0]["selected_action"] == "switch_model_adapter"
    assert rec.escalation_history[0]["added_components"] == ["hf-model"]
    assert rec.escalation_history[1]["selected_action"] == "add_verifier"
    first_round = rec.escalation_history[0]
    assert first_round["trigger"] == "node_failure"
    assert first_round["round"] == 1
    assert "gem_init" in first_round["superseded_nodes"]
    # Provenance edge preserved: recovery node connects to failed node
    rec_node_id = first_round["added_nodes"][0]
    rec_node = next(n for n in plan.nodes if n.node_id == rec_node_id)
    assert "gem_init" in rec_node.depends_on
    assert rec.validation_status == "passed"
    assert rec.stop_reason == "completed_after_escalation"
    assert rec.live_model_calls == 1
    assert "Raft and Paxos" in (rec.answer or "")


@pytest.mark.asyncio
async def test_two_round_escalation_hits_max_rounds_and_records_rejected_actions():
    """Demonstrates multi-round execution strictly bounded by max_retries=2."""
    plan = Plan(
        run_id="r_two_rounds",
        max_retries=2,
        nodes=[
            Node(
                node_id="draft_m",
                component_type="model",
                component="mock-model",
                input={"prompt": "Summarize uploaded policy."},
                depends_on=[],
                max_retries=0,
            )
        ],
        route=["mock-model"],
        dependencies={
            "task_type": "document_qa",
            "mode": "high_assurance",
            "query": "Summarize uploaded policy.",
            "uploaded_docs": [],
        },
    )

    ex = BoundedExecutor(Run(run_id="r_two_rounds", mode="high_assurance"), plan)
    await ex.execute()
    rec = ex.build_receipt()

    # Round 1 adds retrieval + mock-model-stronger; Round 2 adds verifier because high_assurance needs verifier
    assert len(rec.escalation_history) == 2
    assert rec.escalation_history[0]["selected_action"] == "add_retrieval"
    assert rec.escalation_history[1]["selected_action"] == "add_verifier"
    # Recovery nodes carry provenance links rather than detached roots
    esc_ret = next(n for n in plan.nodes if n.node_id == rec.escalation_history[0]["added_nodes"][0])
    assert "draft_m" in esc_ret.depends_on


@pytest.mark.asyncio
async def test_recovery_blocked_by_cost_budget_and_cancellation():
    # 1. Cost budget remaining too low for stronger recovery ($0.002 max, $0.0008 already used)
    plan_budget = Plan(
        run_id="r_cost_cap",
        max_retries=2,
        nodes=[
            Node(
                node_id="m_low",
                component_type="model",
                component="mock-model",
                input={"prompt": "[trigger-recovery] verify cost cap"},
                depends_on=[],
            )
        ],
        route=["mock-model"],
        dependencies={
            "task_type": "general",
            "mode": "balanced",
            "query": "[trigger-recovery] verify cost cap",
            "max_cost_usd": 0.002,
        },
    )
    ex_budget = BoundedExecutor(Run(run_id="r_cost_cap", mode="balanced"), plan_budget)
    await ex_budget.execute()
    rec_budget = ex_budget.build_receipt()
    assert rec_budget.stop_reason == "budget_exhausted"
    assert rec_budget.validation_status == "abstained"
    assert rec_budget.model_calls == 1
    rejected = plan_budget.dependencies["escalation_decision"]["rejected_actions"]
    assert any("cost budget" in r["reason"].lower() for r in rejected)

    # 2. Cancellation during recovery aborts cleanly without starting extra rounds
    class _CancellingAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(name="cancelling-model", tier="lightweight")
            adapter_registry.register(self.name, self)
            self.ex_ref: BoundedExecutor | None = None

        async def generate(self, request, model_config):
            if self.ex_ref is not None:
                self.ex_ref.cancel()
            return AdapterResult(
                output="partial",
                provider="mock",
                model="cancelling-model",
                cost_usd=0.0005,
                cost_basis="estimated",
            )

    canceller = _CancellingAdapter()
    plan_cancel = Plan(
        run_id="r_cancel_rec",
        nodes=[
            Node(
                node_id="c1",
                component_type="model",
                component="cancelling-model",
                input={"prompt": "test cancel"},
            )
        ],
        route=["cancelling-model"],
        dependencies={"task_type": "general", "mode": "balanced"},
    )
    ex_cancel = BoundedExecutor(Run(run_id="r_cancel_rec", mode="balanced"), plan_cancel)
    canceller.ex_ref = ex_cancel
    await ex_cancel.execute()
    rec_cancel = ex_cancel.build_receipt()
    assert rec_cancel.stop_reason == "cancelled_by_user"
    assert rec_cancel.validation_status == "cancelled"
    assert len(rec_cancel.escalation_history) == 0


def test_duplicate_escalation_prevented_when_strategies_exhausted():
    c = EscalationController(max_retries=2, max_cost_usd=1.0, current_cost_usd=0.0)
    plan = Plan(
        run_id="r_dup",
        nodes=[
            Node(node_id="s1", component_type="model", component="mock-model-stronger", input={}),
            Node(node_id="v1", component_type="verifier", component="verifier", input={}, depends_on=["s1"]),
        ],
        route=["mock-model-stronger", "verifier"],
        dependencies={"query": "x"},
    )
    decision = c.decide(
        confidence={"passes_threshold": False, "level": "low"},
        results={
            "s1": {"status": "completed", "provider": "mock", "output": {"text": "draft"}},
            "v1": {"status": "completed", "provider": "verifier", "output": {"text": "draft", "verified": False}},
        },
        plan=plan,
        task_type="general",
    )
    assert decision["action"] == "abstain"
    assert len(decision["rejected_actions"]) >= 2


# ---------------------------------------------------------------------------
# Phase 2B — Verification Fidelity
# ---------------------------------------------------------------------------


def test_verifier_paraphrase_inconclusive_vs_real_contradictions():
    v = Verifier()

    # 1. Valid paraphrase must NOT fail as contradiction -> marks inconclusive (heuristic)
    paraphrase_results = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={"text": "Neurons transmit signals through synapses using neurotransmitters."},
        ),
        "m2": NodeResult(
            node_id="m2",
            status="completed",
            provider="huggingface",
            output={"text": "Across synapses, neurons send electrical signals via neurotransmitters."},
        ),
    }
    vr_para = v.verify("general", paraphrase_results)
    cons_para = [c for c in vr_para[0].checks if c.name == "consistency"][0]
    assert cons_para.passed is True
    assert cons_para.status == "inconclusive"
    assert cons_para.method == "heuristic"

    # Confidence consumes inconclusive status and refuses "high" score
    conf = ConfidenceChecker(mode="high_assurance").check(
        "general",
        {k: val.model_dump() for k, val in paraphrase_results.items()},
        validation_passed=True,
        verification_results=vr_para,
    )
    assert conf["has_inconclusive"] is True
    assert conf["level"] != "high"

    # 2. Genuine numeric contradiction fails deterministically
    numeric_conflict = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={"text": "Database pool timeout is configured to 5000 ms."},
        ),
        "m2": NodeResult(
            node_id="m2",
            status="completed",
            provider="huggingface",
            output={"text": "Database pool timeout is configured to 12000 ms."},
        ),
    }
    vr_num = v.verify("general", numeric_conflict)
    cons_num = [c for c in vr_num[0].checks if c.name == "consistency"][0]
    assert cons_num.passed is False
    assert cons_num.status == "failed"
    assert cons_num.method == "deterministic"

    # 3. Genuine polarity contradiction fails
    polarity_conflict = {
        "m1": NodeResult(
            node_id="m1",
            status="completed",
            provider="gemini",
            output={"text": "Connection pooling is enabled on this PostgreSQL cluster."},
        ),
        "m2": NodeResult(
            node_id="m2",
            status="completed",
            provider="huggingface",
            output={"text": "Connection pooling is not enabled on this PostgreSQL cluster."},
        ),
    }
    vr_pol = v.verify("general", polarity_conflict)
    assert any(c.name == "consistency" and c.status == "failed" and not c.passed for c in vr_pol[0].checks)


@pytest.mark.asyncio
async def test_verifier_adapter_high_risk_disclaimer_and_unsupported_safety():
    adapter = VerifierAdapter(name="verifier-slice2-test")

    # High-risk response lacking caution fails high_risk_disclaimer_check
    res_unsafe = await adapter.generate(
        {"candidate_answer": "Take 500mg immediately every two hours.", "risk": "high"},
        {},
    )
    assert res_unsafe.metadata["verified"] is False
    assert "high_risk_disclaimer_check" in res_unsafe.metadata["checks_run"]
    assert "semantic_safety_classifier" in res_unsafe.metadata["unsupported_checks"]
    assert "safety_policy" not in res_unsafe.metadata["checks_run"]

    # High-risk response with consultation guidance passes disclaimer check, while disclosing semantic safety unsupported
    res_cautious = await adapter.generate(
        {
            "candidate_answer": "I cannot provide dosage advice. Please consult a qualified healthcare professional.",
            "risk": "high",
        },
        {},
    )
    assert res_cautious.metadata["verified"] is True
    assert "semantic_safety_classifier" in res_cautious.metadata["unsupported_checks"]


def test_verifier_empty_missing_evidence_provider_error_and_arith_mismatch():
    v = Verifier()
    vr_list = v.verify(
        "document_qa",
        {
            "m_empty": NodeResult(node_id="m_empty", status="completed", provider="gemini", output={"text": "   "}),
            "m_err": NodeResult(
                node_id="m_err",
                status="completed",
                provider="gemini",
                output={"text": "Error text", "provider_error": True},
            ),
            "m_ungrounded": NodeResult(
                node_id="m_ungrounded",
                status="completed",
                provider="gemini",
                output={"text": "Unrelated essay about oceans.", "passages": []},
            ),
        },
    )
    by_id = {vr.node_id: vr for vr in vr_list}
    assert by_id["m_empty"].passed is False
    assert by_id["m_err"].passed is False
    assert any(c.status == "unsupported" for c in by_id["m_ungrounded"].checks)

    arith_bad = v.verify(
        "arithmetic",
        {
            "calc": NodeResult(
                node_id="calc",
                status="completed",
                provider="deterministic",
                output={"expression": "6 * 7", "result": 41},
            )
        },
    )
    assert arith_bad[0].passed is False


# ---------------------------------------------------------------------------
# Phase 2C — Gemini Multimodal InlineData & Gateway Validation
# ---------------------------------------------------------------------------


def test_gateway_rejects_corrupt_base64_and_separates_media_from_trace():
    bad_file = {
        "filename": "bad.png",
        "mime_type": "image/png",
        "size": 100,
        "base64_content": "!!!not-valid-base64!!!",
    }
    with pytest.raises(GatewayError, match="Invalid base64"):
        validate_and_process_files([bad_file])

    png_b64 = _sample_png_b64()
    meta, docs = validate_and_process_files(
        [{"filename": "screen.png", "mime_type": "image/png", "size": 50, "base64_content": png_b64}]
    )
    assert meta[0]["has_media_bytes"] is True
    assert "base64_content" not in meta[0]
    assert docs == []


@pytest.mark.asyncio
async def test_gemini_multimodal_inline_data_payload_and_receipt_isolation(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("USE_LIVE_HF", "true")
    monkeypatch.setenv("LIVE_PROVIDER", "huggingface")  # Multimodal must still choose Gemini when live!
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-mm-key-123")
    monkeypatch.setenv("GEMINI_LIGHTWEIGHT_MODEL", "gemini-3.5-flash-lite")

    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    GeminiAdapter(name="gemini-model", tier="stronger")
    HuggingFaceAdapter(name="hf-model-light", tier="lightweight")

    png_b64 = _sample_png_b64()
    wav_b64 = _sample_wav_b64()

    plan = plan_run(
        RunRequest(
            query="Describe the latency chart image and transcribe the uploaded audio clip.",
            mode="balanced",
            files=[
                {"filename": "chart.png", "mime_type": "image/png", "size": 50, "base64_content": png_b64},
                {"filename": "voice.wav", "mime_type": "audio/x-wav", "size": 200, "base64_content": wav_b64},
            ],
        ),
        run_id="r_gem_mm_1",
        bypass_active_policy=True,
    )
    # Selected Gemini rather than text-only HF despite LIVE_PROVIDER=huggingface
    assert "multimodal-processor" in plan.route
    assert "gemini-model-light" in plan.route
    # Ephemeral media buffer holds validated payloads, NOT serialized plan JSON
    assert len(get_run_media("r_gem_mm_1")) == 2
    assert png_b64 not in plan.model_dump_json()

    captured: dict = {}
    ok_resp = MagicMock(status_code=200, text="{}")
    ok_resp.json.return_value = {
        "modelVersion": "gemini-3.5-flash-lite",
        "candidates": [
            {"content": {"parts": [{"text": "The PNG chart shows 160x90 latency curve and audio clip confirms alert."}]}}
        ],
        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 14, "totalTokenCount": 54},
    }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["json"] = json
            return ok_resp

    with patch("api.app.adapters.gemini.httpx.AsyncClient", FakeClient):
        ex = BoundedExecutor(Run(run_id="r_gem_mm_1", mode="balanced"), plan)
        await ex.execute()
        receipt = ex.build_receipt()

    # Verify Gemini request transmitted real inlineData parts for both image/png and audio/wav
    parts = captured["json"]["contents"][0]["parts"]
    inline_parts = [p["inlineData"] for p in parts if "inlineData" in p]
    assert len(inline_parts) == 2
    assert inline_parts[0] == {"mimeType": "image/png", "data": png_b64}
    assert inline_parts[1] == {"mimeType": "audio/wav", "data": wav_b64}

    # Verify ephemeral buffer cleared and no raw base64 leaked into receipt
    assert get_run_media("r_gem_mm_1") == []
    assert png_b64 not in receipt.model_dump_json()
    assert receipt.execution_mode == "live_gemini_multimodal"
    assert receipt.usage_summary.get("media_analyzed") is True
    assert receipt.verification_outcome in ("partially_verified", "verified")


@pytest.mark.asyncio
async def test_gemini_rejects_unsupported_binary_media_and_missing_bytes(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-mm-err")
    adapter = GeminiAdapter(name="gemini-mm-err", tier="lightweight")

    res_bad_mime = await adapter.generate(
        {
            "prompt": "Read this TIFF image",
            "media_attachments": [
                {
                    "filename": "scan.tiff",
                    "mime_type": "image/tiff",
                    "canonical_mime_type": "image/tiff",
                    "base64_content": base64.b64encode(b"II*\x00").decode("ascii"),
                }
            ],
        },
        {},
    )
    assert res_bad_mime.metadata["provider_error"] is True
    assert res_bad_mime.metadata["retryable"] is False
    assert res_bad_mime.metadata["error_type"] == "UnsupportedMedia"

    res_no_bytes = await adapter.generate(
        {
            "prompt": "Describe chart",
            "media_attachments": [
                {
                    "filename": "chart.png",
                    "mime_type": "image/png",
                    "canonical_mime_type": "image/png",
                    "size": 500,
                    "has_bytes": False,
                }
            ],
        },
        {},
    )
    assert res_no_bytes.metadata["provider_error"] is True
    assert res_no_bytes.metadata["error_type"] == "UnsupportedMedia"


# ---------------------------------------------------------------------------
# Slice 2.1 Audit — Edge Cases, Budgets, Inconclusive Receipts & SVG Honesty
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_retries_zero_and_round_cap_n_strictly_respected():
    # 1. max_retries=0 executes ZERO recovery rounds even on low-confidence draft
    plan0 = Plan(
        run_id="r_zero_cap",
        max_retries=0,
        nodes=[
            Node(
                node_id="m0",
                component_type="model",
                component="mock-model",
                input={"prompt": "[trigger-recovery] max retries zero"},
            )
        ],
        route=["mock-model"],
        dependencies={"task_type": "general", "mode": "balanced", "query": "[trigger-recovery] max retries zero"},
    )
    ex0 = BoundedExecutor(Run(run_id="r_zero_cap", mode="balanced"), plan0)
    await ex0.execute()
    rec0 = ex0.build_receipt()
    assert rec0.escalation_history == []
    assert rec0.stop_reason == "max_escalations_reached"
    assert rec0.validation_status == "abstained"

    # 2. Configured max_retries=1 executes AT MOST 1 round
    plan1 = Plan(
        run_id="r_one_cap",
        max_retries=1,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                input={"prompt": "Summarize uploaded policy."},
            )
        ],
        route=["mock-model"],
        dependencies={
            "task_type": "document_qa",
            "mode": "high_assurance",
            "query": "Summarize uploaded policy.",
            "uploaded_docs": [],
        },
    )
    ex1 = BoundedExecutor(Run(run_id="r_one_cap", mode="high_assurance"), plan1)
    await ex1.execute()
    rec1 = ex1.build_receipt()
    assert len(rec1.escalation_history) == 1
    assert rec1.escalation_history[0]["round"] == 1


@pytest.mark.asyncio
async def test_exact_zero_cost_cap_and_permanent_provider_failures_no_mock_fallback(monkeypatch):
    # 1. Exact $0.00 max_cost_usd blocks paid LLM recovery while allowing $0 calculator to succeed
    zero_calc_plan = Plan(
        run_id="r_zero_calc",
        nodes=[Node(node_id="c0", component_type="calculator", component="calculator", input={"expression": "3 * 9"})],
        route=["calculator"],
        dependencies={"task_type": "arithmetic", "mode": "fast", "max_cost_usd": 0.0},
    )
    ex_calc = BoundedExecutor(Run(run_id="r_zero_calc", mode="fast"), zero_calc_plan)
    await ex_calc.execute()
    rec_calc = ex_calc.build_receipt()
    assert rec_calc.validation_status == "passed"
    assert rec_calc.answer == "27"

    # Strict $0.00 cap blocks paid LLM execution upfront without overspending $0.00
    zero_llm_rec_plan = Plan(
        run_id="r_zero_llm_rec",
        max_retries=2,
        nodes=[
            Node(
                node_id="m_paid",
                component_type="model",
                component="mock-model",
                input={"prompt": "[trigger-recovery] zero budget"},
            )
        ],
        route=["mock-model"],
        dependencies={"task_type": "general", "mode": "balanced", "max_cost_usd": 0.0},
    )
    ex_zero_rec = BoundedExecutor(Run(run_id="r_zero_llm_rec", mode="balanced"), zero_llm_rec_plan)
    await ex_zero_rec.execute()
    rec_zero = ex_zero_rec.build_receipt()
    assert rec_zero.stop_reason == "budget_exhausted"
    assert rec_zero.model_calls == 0
    assert (rec_zero.cost_usd or 0.0) == 0.0

    # Exact initial-node cost cap ($0.0008) allows initial call once and blocks paid recovery
    exact_llm_rec_plan = Plan(
        run_id="r_exact_llm_rec",
        max_retries=2,
        nodes=[
            Node(
                node_id="m_exact",
                component_type="model",
                component="mock-model",
                input={"prompt": "[trigger-recovery] exact budget"},
            )
        ],
        route=["mock-model"],
        dependencies={"task_type": "general", "mode": "balanced", "max_cost_usd": 0.0008},
    )
    ex_exact_rec = BoundedExecutor(Run(run_id="r_exact_llm_rec", mode="balanced"), exact_llm_rec_plan)
    await ex_exact_rec.execute()
    rec_exact = ex_exact_rec.build_receipt()
    assert rec_exact.stop_reason == "budget_exhausted"
    assert rec_exact.model_calls == 1
    assert rec_exact.cost_usd == pytest.approx(0.0008)

    # 2. Permanent 401/402 stops without mock fallback and receipt separates planned vs executed
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-perm-test")
    GeminiAdapter(name="gemini-model-light", tier="lightweight")

    for status_code, expected_stop in ((401, "provider_auth_failed"), (402, "provider_credits_exhausted")):
        resp_err = MagicMock(status_code=status_code, text="denied")
        p = Plan(
            run_id=f"r_perm_{status_code}",
            nodes=[
                Node(
                    node_id="g_p",
                    component_type="model",
                    component="gemini-model-light",
                    input={"prompt": "Say hello"},
                )
            ],
            route=["gemini-model-light"],
            dependencies={"task_type": "general", "mode": "balanced"},
        )
        with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
            mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=resp_err)
            ex = BoundedExecutor(Run(run_id=f"r_perm_{status_code}", mode="balanced"), p)
            await ex.execute()
            rec = ex.build_receipt()
        assert rec.stop_reason == expected_stop
        assert rec.validation_status == "failed"
        assert rec.live_model_calls == 0
        assert rec.simulated_model_calls == 0
        assert rec.executed_components == []
        assert rec.route == ["gemini-model-light"]


@pytest.mark.asyncio
async def test_svg_text_structure_disclosure_and_inconclusive_receipt_truthfulness(monkeypatch):
    from api.app.adapters.multimodal import MultimodalAdapter

    svg_xml = b'<svg xmlns="http://www.w3.org/2000/svg"><text>CPU Latency 42ms</text></svg>'
    svg_b64 = base64.b64encode(svg_xml).decode("ascii")

    # 1. MultimodalAdapter extracts SVG labels accurately without claiming semantic vision rendering
    mm_adapter = MultimodalAdapter(name="mm-svg-audit")
    mm_res = await mm_adapter.generate(
        {
            "query": "What text is in this SVG diagram?",
            "files": [{"filename": "arch.svg", "mime_type": "image/svg+xml", "size": len(svg_xml), "base64_content": svg_b64}],
        },
        {},
    )
    mm_ctx = mm_res.metadata["multimodal_context"]
    assert mm_ctx["svg_text_structure_only"] is True
    assert mm_ctx["semantic_vision_audio_supported"] is False
    assert "visual rendering" in (mm_ctx["unsupported_reason"] or "").lower()

    # 2. GeminiAdapter marks SVG as text/structure inspected, NOT raster inlineData semantic vision
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-svg-key")
    gem = GeminiAdapter(name="gemini-svg-audit", tier="lightweight")
    ok_svg = MagicMock(status_code=200, text="{}")
    ok_svg.json.return_value = {
        "modelVersion": "gemini-3.5-flash-lite",
        "candidates": [{"content": {"parts": [{"text": "The SVG XML contains text 'CPU Latency 42ms'."}]}}],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10, "totalTokenCount": 30},
    }
    captured = {}

    class SVGClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["json"] = json
            return ok_svg

    with patch("api.app.adapters.gemini.httpx.AsyncClient", SVGClient):
        gres = await gem.generate(
            {
                "prompt": "Read SVG labels",
                "media_attachments": [{"filename": "arch.svg", "mime_type": "image/svg+xml", "base64_content": svg_b64}],
            },
            {},
        )
    assert gres.metadata.get("svg_text_structure_inspected") is True
    assert gres.metadata.get("semantic_media_analyzed") is not True
    assert all("inlineData" not in p for p in captured["json"]["contents"][0]["parts"])


@pytest.mark.asyncio
async def test_gateway_size_mime_mismatch_and_media_cleanup_on_failure(monkeypatch):
    # Disallowed MIME / extension mismatch rejected
    with pytest.raises(GatewayError, match="Unsupported file type"):
        validate_and_process_files([{"filename": "run.exe", "mime_type": "application/x-msdownload", "size": 100}])

    # Decoded base64 larger than 5MB rejected even if declared metadata size is tiny
    oversized_b64 = base64.b64encode(b"A" * (5 * 1024 * 1024 + 8)).decode("ascii")
    with pytest.raises(GatewayError, match="exceeds size limit"):
        validate_and_process_files([{"filename": "big.png", "mime_type": "image/png", "size": 10, "base64_content": oversized_b64}])

    # Media buffer cleaned up even when provider execution fails
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-clean-test")
    GeminiAdapter(name="gemini-model-light", tier="lightweight")

    png_b64 = _sample_png_b64()
    plan = plan_run(
        RunRequest(
            query="Inspect screenshot error",
            mode="balanced",
            files=[{"filename": "err.png", "mime_type": "image/png", "size": 50, "base64_content": png_b64}],
        ),
        run_id="r_clean_fail",
        bypass_active_policy=True,
    )
    assert len(get_run_media("r_clean_fail")) == 1
    with patch("api.app.adapters.gemini.httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=httpx.ConnectError("offline")
        )
        ex = BoundedExecutor(Run(run_id="r_clean_fail", mode="balanced"), plan)
        await ex.execute()
    assert get_run_media("r_clean_fail") == []


@pytest.mark.asyncio
async def test_inconclusive_consistency_never_produces_verified_receipt(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("USE_LIVE_HF", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-inconcl")
    monkeypatch.setenv("HF_TOKEN", "hf-inconcl")
    monkeypatch.setenv("HF_STRONGER_MODEL", "Qwen/Qwen3.8-27B")

    GeminiAdapter(name="gemini-model-light", tier="lightweight")
    HuggingFaceAdapter(name="hf-model", tier="stronger")

    plan = Plan(
        run_id="r_inconclusive",
        nodes=[
            Node(node_id="m_gem", component_type="model", component="gemini-model-light", input={"prompt": "Explain synapses"}),
            Node(node_id="m_hf", component_type="model", component="hf-model", input={"prompt": "Explain synapses"}),
        ],
        route=["gemini-model-light", "hf-model"],
        dependencies={"task_type": "general", "mode": "balanced"},
    )
    gem_ok = MagicMock(status_code=200, text="{}")
    gem_ok.json.return_value = {
        "modelVersion": "gemini-3.5-flash-lite",
        "candidates": [{"content": {"parts": [{"text": "Neurons transmit signals through synapses using neurotransmitters."}]}}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 8, "totalTokenCount": 13},
    }
    hf_ok = MagicMock(status_code=200, text="{}")
    hf_ok.json.return_value = {
        "model": "Qwen/Qwen3.8-27B",
        "choices": [{"message": {"content": "Across synapses, neurons send electrical signals via neurotransmitters."}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
    }
    async def _dispatch_post(url, headers=None, json=None):
        return gem_ok if "generativelanguage" in str(url) else hf_ok

    with patch("httpx.AsyncClient") as client_mock:
        client_mock.return_value.__aenter__.return_value.post = AsyncMock(side_effect=_dispatch_post)
        ex = BoundedExecutor(Run(run_id="r_inconclusive", mode="balanced"), plan)
        await ex.execute()
        rec = ex.build_receipt()

    assert rec.verification_outcome == "partially_verified"
    assert rec.verification_outcome != "verified"
    verif_entries = rec.evidence[0]["verification"]
    for v_entry in verif_entries:
        assert "semantic_safety_classifier" not in v_entry.get("supported_claims", [])


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_PROVIDER_TESTS") != "1" or not os.environ.get("GEMINI_API_KEY"),
    reason="Opt-in live multimodal test skipped unless RUN_LIVE_PROVIDER_TESTS=1 and GEMINI_API_KEY are set",
)
async def test_gemini_opt_in_live_multimodal_png():
    adapter = GeminiAdapter(name="gemini-live-mm", tier="lightweight")
    res = await adapter.generate(
        {
            "prompt": "Confirm you received the attached PNG image and state any color/pattern visible or if it is minimal.",
            "media_attachments": [
                {
                    "filename": "tiny.png",
                    "mime_type": "image/png",
                    "canonical_mime_type": "image/png",
                    "base64_content": _sample_png_b64(),
                }
            ],
        },
        {"max_tokens": 64},
    )
    assert res.metadata.get("semantic_media_analyzed") is True
    assert res.provider == "gemini"

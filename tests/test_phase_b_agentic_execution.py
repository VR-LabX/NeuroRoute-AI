"""Phase B tests: real bounded agentic execution, typed role handoffs, honest model tiers, and trace redaction."""

from __future__ import annotations

import os
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

import api.app.main  # noqa: F401
from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.config import sanitize_trace_data
from api.app.escalation import EscalationController
from api.app.events import event_bus
from api.app.executor import BoundedExecutor
from api.app.planner import plan_run
from api.app.router_enhanced import EnhancedAnalyzer
from api.app.routers.runs import _store
from packages.shared_schemas.schemas import EventType, Node, NodeResult, Plan, Run, RunRequest


@pytest.fixture(autouse=True)
def _restore_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


@pytest.mark.asyncio
async def test_deterministic_arithmetic_fast_path_preserves_zero_llm_calls():
    req = RunRequest(query="Calculate (48 * 12) + 15", mode="balanced")
    plan = plan_run(req, "run-phaseb-calc")

    assert len(plan.nodes) == 1
    assert plan.nodes[0].component == "calculator"
    assert plan.nodes[0].agent_role == "calculator"

    run = Run(run_id="run-phaseb-calc", mode="balanced", plan=plan)
    executor = BoundedExecutor(run, plan)
    results = await executor.execute()
    receipt = executor.build_receipt(answer="591")

    assert results[plan.nodes[0].node_id].output["result"] == 591
    assert receipt.model_calls == 0
    assert receipt.live_model_calls == 0


@pytest.mark.asyncio
async def test_research_solver_verifier_typed_handoff_and_empty_evidence_disclosure():
    req = RunRequest(
        query="What does our uploaded xyzzy_unindexed_policy_999 document say about zxcvb_quotas?",
        mode="high_assurance",
        files=[],
    )
    plan = plan_run(req, "run-phaseb-empty-ev")
    roles = [n.agent_role for n in plan.nodes]
    assert roles == ["research", "solver", "verifier"]

    run = Run(run_id="run-phaseb-empty-ev", mode="high_assurance", plan=plan)
    executor = BoundedExecutor(run, plan)
    results = await executor.execute()

    research_node = next(n for n in plan.nodes if n.agent_role == "research")
    solver_node = next(n for n in plan.nodes if n.agent_role == "solver")
    verifier_node = next(n for n in plan.nodes if n.agent_role == "verifier")

    research_out = results[research_node.node_id].output
    assert research_out["research_coverage"] == "empty"
    assert research_out["live_web_search_executed"] is False
    assert research_out["research_findings"]["coverage"] == "empty"

    # Enriched Solver input must receive research_coverage="empty" and context-bound disclosure
    enriched_solver = executor._enrich_node_input(solver_node, results)
    assert enriched_solver["research_coverage"] == "empty"
    assert enriched_solver["task_type"] == "document_qa"

    gemini = GeminiAdapter(name="gemini-model-light", tier="lightweight", model="gemini-3.1-flash-lite")
    payload, _, _ = gemini._build_payload(enriched_solver, req.query, {})
    user_text = payload["contents"][0]["parts"][0]["text"]
    sys_text = payload["systemInstruction"]["parts"][0]["text"]
    assert "Evidence status: empty" in user_text
    assert "ONLY the retrieved evidence" in sys_text

    hf = HuggingFaceAdapter(name="hf-model-light", tier="lightweight", model="test/model")
    messages = hf._build_messages(enriched_solver, req.query)
    assert "Evidence status: empty" in messages[1]["content"]
    assert "ONLY the retrieved evidence" in messages[0]["content"]

    # General non-retrieval queries must not force evidence-only refusal when no docs are requested
    gen_payload, _, _ = gemini._build_payload(
        {"prompt": "Explain RAM vs ROM", "task_type": "general"}, "Explain RAM vs ROM", {}
    )
    assert "ONLY the retrieved evidence" not in gen_payload["systemInstruction"]["parts"][0]["text"]

    verifier_out = results[verifier_node.node_id].output
    assert "source_grounding" in verifier_out["unsupported_checks"]
    assert any(
        c["name"] == "source_grounding" and c["status"] == "unsupported"
        for c in verifier_out["check_results"]
    )
    assert any("ungrounded" in u.lower() for u in verifier_out["unresolved_uncertainty"])


@pytest.mark.asyncio
async def test_recovery_feedback_delivered_into_repair_solver_and_events_include_agent_role():
    req = RunRequest(query="Explain what causes intermittent 502 gateway timeouts.", mode="balanced")
    plan = plan_run(req, "run-phaseb-recovery")
    solver_node = next(n for n in plan.nodes if n.component_type == "model")
    solver_node.component = "mock-model"

    run = Run(run_id="run-phaseb-recovery", mode="balanced", plan=plan)
    executor = BoundedExecutor(run, plan)

    emitted_events = []
    orig_publish = event_bus.publish

    async def wrapped_publish(event):
        emitted_events.append(event)
        return await orig_publish(event)

    with patch.object(event_bus, "publish", side_effect=wrapped_publish):
        orig_exec_once = executor._execute_once

        async def fake_exec_once(node, prior_results):
            if node.node_id == solver_node.node_id:
                return NodeResult(
                    node_id=node.node_id,
                    status="completed",
                    output={
                        "text": "I cannot verify without more evidence.",
                        "simulated_low_confidence": True,
                    },
                    provider="mock",
                    duration_ms=5,
                )
            return await orig_exec_once(node, prior_results)

        with patch.object(executor, "_execute_once", side_effect=fake_exec_once):
            await executor.execute()

    started_events = [e for e in emitted_events if e.event_type == EventType.NODE_STARTED]
    completed_events = [e for e in emitted_events if e.event_type == EventType.NODE_COMPLETED]
    assert started_events and all("agent_role" in (e.payload or {}) for e in started_events)
    assert completed_events and all("agent_role" in (e.payload or {}) for e in completed_events)

    esc_solvers = [n for n in plan.nodes if n.node_id.startswith("model-stronger-esc")]
    assert esc_solvers
    rf = esc_solvers[0].input.get("recovery_feedback")
    assert isinstance(rf, dict)
    assert rf["round"] >= 1
    assert rf["trigger"]

    gemini = GeminiAdapter(name="gemini-model", tier="stronger", model="gemini-3.1-flash-lite")
    payload, _, _ = gemini._build_payload(esc_solvers[0].input, req.query, {})
    assert "Recovery feedback" in payload["contents"][0]["parts"][0]["text"]


def test_identical_underlying_gemini_models_disclose_non_distinct_tier():
    with patch.dict(
        os.environ,
        {
            "APP_ENV": "production",
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIzaSyDummyTestKey1234567890123456",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-3.1-flash-lite",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
        },
        clear=False,
    ):
        light = GeminiAdapter(name="gemini-model-light", tier="lightweight", model="gemini-3.1-flash-lite")
        strong = GeminiAdapter(name="gemini-model", tier="stronger", model="gemini-3.1-flash-lite")
        assert light.model == strong.model

        analyzer = EnhancedAnalyzer()
        decision = analyzer.analyze("Explain how TCP congestion control works", mode="high_assurance")
        assert decision.distinct_stronger_available is False
        assert "same underlying model" in decision.rationale.lower() or "shares underlying model id" in decision.rationale.lower()

        plan = Plan(
            run_id="run-same-model",
            nodes=[
                Node(
                    node_id="m1",
                    component_type="model",
                    component="gemini-model-light",
                    agent_role="solver",
                    input={"prompt": "test"},
                )
            ],
            dependencies={"query": "test", "analysis": {"evidence_required": False}},
            route=["gemini-model-light"],
        )
        ctrl = EscalationController(max_retries=2, max_cost_usd=1.0)
        res = {
            "m1": {
                "node_id": "m1",
                "status": "completed",
                "output": {"text": "short draft", "model": "gemini-3.1-flash-lite"},
            }
        }
        esc_decision = ctrl.decide(
            confidence={"level": "low", "score": 0.4, "passes_threshold": False},
            results=res,
            plan=plan,
            task_type="general",
            verification_results=[],
        )
        assert esc_decision["selected_action"] != "escalate_stronger_model"
        assert any(
            "shares underlying model id" in r.get("reason", "").lower()
            for r in esc_decision.get("rejected_actions", [])
        )


@pytest.mark.asyncio
async def test_trace_and_events_redact_secrets_and_media_bytes_and_emit_budget_exhausted():
    secret_payload = {
        "error": "Upstream failed with AIzaSyDummySecret123456789012345 and hf_abcdefghijklmnopqrstuvwxyz1234",
        "detail": "api_key=super_secret_token_999 Authorization: Bearer secret_jwt_token_xyz",
        "base64_content": "AAAA" * 100,
        "uploaded_docs": [{"document_id": "d1", "title": "secret.txt", "mime_type": "text/plain", "content": "CONFIDENTIAL BODY"}],
    }
    cleaned = sanitize_trace_data(secret_payload)
    assert "AIzaSy" not in cleaned["error"]
    assert "hf_abcdef" not in cleaned["error"]
    assert "super_secret_token_999" not in cleaned["detail"]
    assert "secret_jwt_token_xyz" not in cleaned["detail"]
    assert cleaned["base64_content"] == "[OMITTED_MEDIA_BYTES]"
    assert "CONFIDENTIAL BODY" not in str(cleaned["uploaded_docs"])
    assert cleaned["uploaded_docs"][0]["content_chars"] == len("CONFIDENTIAL BODY")

    run_id = f"run-budget-{uuid4().hex[:8]}"
    plan = Plan(
        run_id=run_id,
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                input={"prompt": "Write a comprehensive distributed systems architecture guide."},
            )
        ],
        dependencies={
            "query": "Write a comprehensive distributed systems architecture guide.",
            "max_cost_usd": 0.0,
            "analysis": {"task_type": "general", "evidence_required": False},
        },
        max_retries=2,
        route=["mock-model"],
    )
    run = Run(run_id=run_id, mode="balanced", plan=plan)
    executor = BoundedExecutor(run, plan, store=_store)
    _store.create_run(run)

    emitted = []
    orig_pub = event_bus.publish

    async def capture(ev):
        emitted.append(ev)
        return await orig_pub(ev)

    with patch.object(event_bus, "publish", side_effect=capture):
        async def low_conf(node, prior_results):
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                output={"text": "uncertain", "simulated_low_confidence": True},
                provider="mock",
                duration_ms=4,
            )

        with patch.object(executor, "_execute_once", side_effect=low_conf):
            await executor.execute()

    abstained = [e for e in emitted if e.event_type == EventType.RUN_ABSTAINED]
    assert abstained
    assert abstained[-1].payload["stop_reason"] == "budget_exhausted"
    assert "budget_consumption" in abstained[-1].payload

    client = TestClient(api.app.main.app)
    resp = client.get(f"/api/runs/{run_id}/trace")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == run_id


def test_technical_diagnosis_plan_assigns_roles_and_dependencies():
    req = RunRequest(
        query="Diagnose why the API service is throwing 504 timeout error in production logs",
        mode="high_assurance",
    )
    plan = plan_run(req, "run-phaseb-diag")
    roles = [n.agent_role for n in plan.nodes]
    assert "research" in roles
    assert "solver" in roles
    assert "verifier" in roles

    research_id = next(n.node_id for n in plan.nodes if n.agent_role == "research")
    solver = next(n for n in plan.nodes if n.agent_role == "solver")
    verifier = next(n for n in plan.nodes if n.agent_role == "verifier")
    assert research_id in solver.depends_on
    assert solver.node_id in verifier.depends_on
    assert solver.input["task_type"] == "technical_diagnosis"
    assert verifier.input["task_type"] == "technical_diagnosis"


def test_phase_d_evidence_based_routing_explanations_never_contradict_route():
    from api.app.executor import build_execution_decision_summary
    from packages.shared_schemas.schemas import Receipt

    analyzer = EnhancedAnalyzer()

    calc_dec = analyzer.analyze("Calculate 17 * 23", mode="balanced")
    assert calc_dec.components == ["calculator"]
    assert "deterministic calculator" in calc_dec.rationale.lower()
    assert "avoid an llm call" in calc_dec.rationale.lower()

    # If calculator is disallowed by allowed_tools, rationale must not claim calculator was selected
    no_calc = analyzer.analyze("Calculate 17 * 23", mode="balanced", allowed_tools=["mock-model"])
    assert "calculator" not in no_calc.components
    assert "selected deterministic calculator" not in no_calc.rationale.lower()

    doc_dec = analyzer.analyze(
        "What does our uploaded Q3 policy document say about retention?", mode="high_assurance"
    )
    assert "vector-retrieval" in doc_dec.components
    assert "verifier" in doc_dec.components
    assert "retrieval selected" in doc_dec.rationale.lower()
    assert "high-assurance request; selected verification" in doc_dec.rationale.lower()

    plan = plan_run(RunRequest(query="Explain CAP theorem", mode="balanced"), "run-phased-sum")
    receipt = Receipt(
        run_id="run-phased-sum",
        route=plan.route,
        executed_components=list(plan.route),
        elapsed_ms=25,
        validation_status="abstained",
        verification_outcome="failed",
        stop_reason="budget_exhausted",
        escalation_history=[
            {
                "round": 1,
                "reason": "verification failed",
                "added_components": ["mock-model-stronger"],
                "added_nodes": ["model-stronger-esc-1"],
            }
        ],
    )
    summary = build_execution_decision_summary(plan, receipt)
    assert "recovery was attempted within the configured budget" in summary.lower()
    assert "remaining budget was insufficient" in summary.lower()

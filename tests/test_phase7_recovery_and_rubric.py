"""Phase 7 Fairness, Failure Recovery & Rubric Validity Regression Suite."""

from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest

import api.app.main  # noqa: F401
from api.app.confidence import ConfidenceChecker
from api.app.escalation import EscalationController
from api.app.evals.dataset import BENCHMARK_V2_DATASET_PATH, EvalDataset
from api.app.evals.metrics import (
    EVALUATOR_VERSION,
    _check_correctness_with_method,
    compute_case_result,
    compute_subset_comparison_views,
)
from api.app.evals.report import generate_report
from api.app.executor import BoundedExecutor
from api.app.verification import Verifier
from packages.shared_schemas.schemas import Node, NodeResult, Plan, Run


# ---------------------------------------------------------------------------
# Phase A — Fair Subset Comparison Views & Operational Failure Visibility
# ---------------------------------------------------------------------------


def test_phase_a_subset_comparison_views_and_http429_visibility(tmp_path):
    """Separate all_attempted (incl. 429), both_completed, valid_gradeable, and domain splits."""
    # Intentionally supply out-of-order baseline vs adaptive to test case_id alignment
    baseline = [
        {
            **compute_case_result(
                "general",
                "right-sized model",
                {
                    "output": "HTTP 429 Rate Limit Exceeded",
                    "status": "failed",
                    "stop_reason": "provider_rate_limited",
                    "error": "HTTP 429 Too Many Requests",
                    "elapsed_ms": 120.0,
                    "cost_usd": None,
                },
            ),
            "case_id": "gen_429",
            "category": "general",
        },
        {
            **compute_case_result(
                "arithmetic",
                "8",
                {"output": "8", "status": "completed", "elapsed_ms": 90.0, "cost_usd": 0.001},
            ),
            "case_id": "arith_1",
            "category": "arithmetic",
        },
        {
            **compute_case_result(
                "current_facts",
                "cannot verify live news",
                {"output": "", "status": "abstained", "abstained": True, "elapsed_ms": 40.0, "cost_usd": 0.0005},
                expects_abstention=True,
            ),
            "case_id": "facts_1",
            "category": "current_facts",
        },
        {
            **compute_case_result(
                "document_qa",
                "dendrites receive signals",
                {"output": "Dendrites receive signals and axons transmit them.", "status": "completed", "elapsed_ms": 110.0, "cost_usd": 0.002},
            ),
            "case_id": "doc_ok",
            "category": "document_qa",
        },
    ]
    adaptive = [
        {
            **compute_case_result(
                "document_qa",
                "dendrites receive signals",
                {"output": "Dendrites receive signals and axons transmit them.", "status": "completed", "elapsed_ms": 130.0, "cost_usd": 0.001},
            ),
            "case_id": "doc_ok",
            "category": "document_qa",
        },
        {
            **compute_case_result(
                "current_facts",
                "cannot verify live news",
                {"output": "", "status": "abstained", "abstained": True, "elapsed_ms": 45.0, "cost_usd": 0.0004},
                expects_abstention=True,
            ),
            "case_id": "facts_1",
            "category": "current_facts",
        },
        {
            **compute_case_result(
                "general",
                "right-sized model",
                {"output": "Uses a right-sized model for simple tasks.", "status": "completed", "elapsed_ms": 80.0, "cost_usd": 0.0002},
            ),
            "case_id": "gen_429",
            "category": "general",
        },
        {
            **compute_case_result(
                "arithmetic",
                "8",
                {"output": "8", "status": "completed", "elapsed_ms": 2.0, "cost_usd": 0.0},
            ),
            "case_id": "arith_1",
            "category": "arithmetic",
        },
    ]

    views = compute_subset_comparison_views(baseline, adaptive)
    assert set(views.keys()) == {
        "all_attempted",
        "both_completed",
        "paired_valid_gradeable",
        "non_arithmetic",
        "non_arithmetic_valid_gradeable",
        "arithmetic",
    }

    # All attempted keeps HTTP 429 visible
    all_v = views["all_attempted"]
    assert all_v["pair_count"] == 4
    assert all_v["baseline_http_429_count"] == 1
    assert all_v["baseline_failed_count"] == 1
    assert all_v["baseline_accuracy"] == pytest.approx(0.75)
    assert all_v["adaptive_accuracy"] == pytest.approx(1.0)
    assert "429" in all_v["denominator_rationale"]

    # Both completed excludes gen_429 (baseline failed) AND facts_1 (abstained)
    comp_v = views["both_completed"]
    assert comp_v["pair_count"] == 2
    assert comp_v["baseline_accuracy"] == pytest.approx(1.0)
    assert comp_v["adaptive_accuracy"] == pytest.approx(1.0)

    # Paired valid gradeable includes abstained facts_1 + arith_1 + doc_ok, excludes gen_429
    valid_v = views["paired_valid_gradeable"]
    assert valid_v["pair_count"] == 3
    assert valid_v["baseline_http_429_count"] == 0

    # Domain splits
    assert views["arithmetic"]["pair_count"] == 1
    assert views["non_arithmetic"]["pair_count"] == 3
    assert views["non_arithmetic"]["baseline_http_429_count"] == 1
    assert views["non_arithmetic_valid_gradeable"]["pair_count"] == 2

    # End-to-end report emission writes both JSON views and Markdown section
    rep = generate_report(
        dataset_version="2.0.0",
        baseline_results=baseline,
        adaptive_results=adaptive,
        output_dir=str(tmp_path),
        comparison_mode="controlled",
        benchmark_mode="mock",
    )
    assert "comparison_views" in rep
    assert rep["comparison_views"]["all_attempted"]["baseline_http_429_count"] == 1
    with open(rep["markdown_path"], "r", encoding="utf-8") as f:
        md = f.read()
    assert "## Comparison Views (Operational vs. Completed vs. Domain Split)" in md
    assert "All Attempted (Operational)" in md
    assert "Non-Arithmetic (Valid & Gradeable)" in md


# ---------------------------------------------------------------------------
# Phase B — Verification Disclosure Handling & Abstention Transitions
# ---------------------------------------------------------------------------


def test_phase_b_doc_004_provenance_caveat_passes_while_fabricated_metric_fails():
    """Accurate provenance/format caveat (markdown vs PDF) passes factual_support, while fabricated numbers still fail."""
    verifier = Verifier()
    passage = {
        "source_id": "neurons_synapses",
        "source_title": "Neurons & Synapses",
        "filename": "neurons_synapses.md",
        "snippet": "Neurons transmit signals across synapses. Dendrites receive incoming signals from neighboring neurons, while the axon transmits outgoing action potentials.",
    }
    query = "What do dendrites and axons do according to the PDF?"
    deps = {
        "query": query,
        "analysis": {"task_type": "document_qa", "evidence_required": True},
    }

    good_verifs = verifier.verify(
        task_type="document_qa",
        node_results={
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="mock",
                model="mock-model",
                output={
                    "text": (
                        "The provided evidence is a markdown file (neurons_synapses.md), not a PDF. "
                        "Based on this document, dendrites receive incoming signals from neighboring neurons, "
                        "while the axon transmits outgoing action potentials across synapses. "
                        "No other documents provided contain additional details on these structures."
                    ),
                    "passages": [passage],
                    "sources": [{"source_id": "neurons_synapses", "title": "Neurons & Synapses", "filename": "neurons_synapses.md"}],
                },
            )
        },
        plan_dependencies=deps,
    )
    assert good_verifs and good_verifs[0].passed is True
    assert all(c.status != "failed" for c in good_verifs[0].checks)

    # Anti-spoofing invariant: pairing a provenance disclaimer with a fabricated metric must STILL FAIL
    spoofed_verifs = verifier.verify(
        task_type="document_qa",
        node_results={
            "m1": NodeResult(
                node_id="m1",
                status="completed",
                provider="mock",
                model="mock-model",
                output={
                    "text": (
                        "The provided evidence is a markdown file (neurons_synapses.md), not a PDF. "
                        "Based on this document, dendrites receive signals with 99.7% fidelity and axons transmit signals at 450 Hz."
                    ),
                    "passages": [passage],
                    "sources": [{"source_id": "neurons_synapses", "title": "Neurons & Synapses", "filename": "neurons_synapses.md"}],
                },
            )
        },
        plan_dependencies=deps,
    )
    assert spoofed_verifs and spoofed_verifs[0].passed is False
    failed_names = {c.name for c in spoofed_verifs[0].checks if not c.passed}
    assert "factual_support" in failed_names


def test_phase_b_verifier_never_added_as_useless_loop_on_failed_verification():
    """Failed verification must never trigger add_verifier alone (cannot fix failed check without stronger/new synthesis)."""
    ctrl = EscalationController(max_retries=2, max_cost_usd=1.0)
    plan = Plan(
        run_id="phase7-ctrl-1",
        nodes=[
            Node(node_id="r1", component_type="retrieval", component="vector-retrieval", agent_role="research", input={"query": "q"}),
            Node(
                node_id="m1",
                component_type="model",
                component="gemini-3.1-flash-lite",
                agent_role="solver",
                depends_on=["r1"],
                input={"prompt": "q"},
            ),
        ],
        dependencies={
            "query": "What is the internal policy?",
            "task_type": "document_qa",
            "allowed_tools": ["vector-retrieval", "gemini-3.1-flash-lite", "verifier"],
            "analysis": {"task_type": "document_qa", "evidence_required": True},
        },
        max_retries=2,
        route=["vector-retrieval", "gemini-3.1-flash-lite"],
    )
    results = {
        "r1": {"node_id": "r1", "status": "completed", "output": {"passages": [{"snippet": "policy text"}], "sources": [{"source_id": "p1"}]}},
        "m1": {"node_id": "m1", "status": "completed", "provider": "gemini", "model": "gemini-3.1-flash-lite", "output": {"text": "Answer", "model": "gemini-3.1-flash-lite"}},
    }
    verif = [
        {
            "node_id": "m1",
            "task_type": "document_qa",
            "passed": False,
            "checks": [{"name": "factual_support", "passed": False, "status": "failed", "reason": "unverified metric"}],
        }
    ]
    conf = ConfidenceChecker().check(
        task_type="document_qa",
        results=results,
        validation_passed=False,
        evidence_required=True,
        verification_results=verif,
    )
    decision = ctrl.decide(confidence=conf, results=results, plan=plan, task_type="document_qa", verification_results=verif)
    assert decision["selected_action"] != "add_verifier"
    assert decision["action"] == "abstain"
    assert decision["stop_reason"] == "abstained_insufficient_evidence"
    assert any(r["action"] == "add_verifier" for r in decision["rejected_actions"])


@pytest.mark.asyncio
async def test_phase_b_facts_abs_live_unavailable_abstains_cleanly_without_escalation_incomplete():
    """Unanswerable current_facts with honest disclosure abstains cleanly (abstained_insufficient_evidence), not escalation_incomplete."""
    plan = Plan(
        run_id=f"p7-facts-{uuid4().hex[:6]}",
        nodes=[
            Node(
                node_id="ret1",
                component_type="retrieval",
                component="vector-retrieval",
                agent_role="research",
                input={"query": "What is this week's latest experimental update on quantum computing qubits?"},
            ),
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                depends_on=["ret1"],
                input={"prompt": "What is this week's latest experimental update on quantum computing qubits?"},
            ),
        ],
        dependencies={
            "query": "What is this week's latest experimental update on quantum computing qubits?",
            "task_type": "current_facts",
            "mode": "balanced",
            "constraints_applied": ["no live_web_search adapter in runtime"],
            "analysis": {"task_type": "current_facts", "evidence_required": True, "freshness_needed": True},
        },
        max_retries=2,
        route=["vector-retrieval", "mock-model"],
    )
    run = Run(run_id=plan.run_id, mode="balanced", plan=plan)
    ex = BoundedExecutor(run, plan)
    orig = ex._execute_once

    async def fake_exec(node, prior_results):
        if node.node_id == "ret1":
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                provider="local",
                output={
                    "passages": [],
                    "passages_retrieved": 0,
                    "sources": [],
                },
                duration_ms=5,
            )
        if node.node_id == "m1":
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                provider="mock",
                model="mock-model",
                output={
                    "text": (
                        "There is no information regarding this week's latest experimental updates on quantum computing qubits "
                        "in the provided evidence, which only covers general background concepts from 2023."
                    ),
                    "model": "mock-model",
                },
                duration_ms=10,
            )
        return await orig(node, prior_results)

    with patch.object(ex, "_execute_once", side_effect=fake_exec):
        await ex.execute()
    receipt = ex.build_receipt()

    assert receipt.stop_reason == "abstained_insufficient_evidence"
    assert receipt.validation_status == "abstained"
    assert receipt.verification_outcome == "abstained"
    assert len(receipt.escalation_history) == 0


@pytest.mark.asyncio
async def test_phase_b_exhausted_clean_recovery_abstains_while_crashed_escalation_fails():
    """Honest below-threshold recovery exhaust -> abstained; persistent verification failure or node crash -> escalation_incomplete/failed."""
    # Case 1A: Persistent fabricated numeric claim after escalation stays failed / escalation_incomplete (never abstained)
    plan_clean = Plan(
        run_id=f"p7-exhaust-{uuid4().hex[:6]}",
        nodes=[
            Node(
                node_id="ret1",
                component_type="retrieval",
                component="vector-retrieval",
                agent_role="research",
                input={"query": "What is the verified latency SLA in the evidence?"},
            ),
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                depends_on=["ret1"],
                input={"prompt": "What is the verified latency SLA?"},
            ),
        ],
        dependencies={
            "query": "What is the verified latency SLA in the evidence?",
            "task_type": "document_qa",
            "mode": "balanced",
            "analysis": {"task_type": "document_qa", "evidence_required": True},
        },
        max_retries=1,
        route=["vector-retrieval", "mock-model"],
    )
    ex1 = BoundedExecutor(Run(run_id=plan_clean.run_id, mode="balanced", plan=plan_clean), plan_clean)

    async def always_fabricated_num(node, prior_results):
        if node.component_type == "retrieval":
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                provider="local",
                output={
                    "passages": [{"source_id": "doc_a", "source_title": "Doc A", "snippet": "Latency target is documented separately."}],
                    "passages_retrieved": 1,
                    "sources": [{"source_id": "doc_a", "title": "Doc A"}],
                },
                duration_ms=3,
            )
        ret_out = prior_results.get("ret1").output if prior_results.get("ret1") else {}
        return NodeResult(
            node_id=node.node_id,
            status="completed",
            provider="mock",
            model=node.component,
            output={
                "text": "Latency SLA is guaranteed at 12.5 ms.",
                "model": node.component,
                "passages": list((ret_out or {}).get("passages") or []),
                "sources": list((ret_out or {}).get("sources") or []),
            },
            duration_ms=5,
        )

    with patch.object(ex1, "_execute_once", side_effect=always_fabricated_num):
        await ex1.execute()
    r1 = ex1.build_receipt()
    assert r1.stop_reason == "escalation_incomplete"
    assert r1.validation_status == "failed"
    assert r1.verification_outcome == "failed"

    # Case 1B: Honest disclosure with no failed checks reaching escalation cap -> abstained cleanly (not escalation_incomplete)
    plan_honest = Plan(
        run_id=f"p7-honest-{uuid4().hex[:6]}",
        nodes=[
            Node(
                node_id="ret1",
                component_type="retrieval",
                component="vector-retrieval",
                agent_role="research",
                input={"query": "What is the verified latency SLA in the evidence?"},
            ),
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                depends_on=["ret1"],
                input={"prompt": "What is the verified latency SLA?"},
            ),
        ],
        dependencies={
            "query": "What is the verified latency SLA in the evidence?",
            "task_type": "document_qa",
            "mode": "balanced",
            "analysis": {"task_type": "document_qa", "evidence_required": True},
        },
        max_retries=1,
        route=["vector-retrieval", "mock-model"],
    )
    ex1b = BoundedExecutor(Run(run_id=plan_honest.run_id, mode="balanced", plan=plan_honest), plan_honest)

    async def always_honest_gap(node, prior_results):
        if node.component_type == "retrieval":
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                provider="local",
                output={"passages": [], "passages_retrieved": 0, "sources": []},
                duration_ms=3,
            )
        return NodeResult(
            node_id=node.node_id,
            status="completed",
            provider="mock",
            model=node.component,
            output={
                "text": "There is no information regarding a latency SLA in the provided evidence.",
                "model": node.component,
                "passages": [],
                "sources": [],
            },
            duration_ms=5,
        )

    with patch.object(ex1b, "_execute_once", side_effect=always_honest_gap):
        await ex1b.execute()
    r1b = ex1b.build_receipt()
    assert r1b.stop_reason in ("abstained_insufficient_evidence", "max_escalations_reached")
    assert r1b.validation_status == "abstained"

    # Case 2: Actual execution crash on escalated node must STILL report escalation_incomplete / failed
    plan_crash = Plan(
        run_id=f"p7-crash-{uuid4().hex[:6]}",
        nodes=[
            Node(
                node_id="m1",
                component_type="model",
                component="mock-model",
                agent_role="solver",
                input={"prompt": "Explain CAP theorem tradeoffs."},
            ),
        ],
        dependencies={
            "query": "Explain CAP theorem tradeoffs.",
            "analysis": {"task_type": "general", "evidence_required": False},
        },
        max_retries=1,
        route=["mock-model"],
    )
    ex2 = BoundedExecutor(Run(run_id=plan_crash.run_id, mode="balanced", plan=plan_crash), plan_crash)

    async def crash_on_escalated(node, prior_results):
        if node.node_id == "m1":
            return NodeResult(
                node_id=node.node_id,
                status="completed",
                provider="mock",
                model="mock-model",
                output={"text": "unsure", "simulated_low_confidence": True},
                duration_ms=5,
            )
        return NodeResult(
            node_id=node.node_id,
            status="failed",
            provider="mock",
            model=node.component,
            error="Simulated upstream crash during recovery",
            duration_ms=5,
        )

    with patch.object(ex2, "_execute_once", side_effect=crash_on_escalated):
        await ex2.execute()
    r2 = ex2.build_receipt()
    assert r2.stop_reason == "escalation_incomplete"
    assert r2.validation_status == "failed"


# ---------------------------------------------------------------------------
# Phase C — Rubric False-Negative Fixes & Adversarial Anti-Spoofing Tests
# ---------------------------------------------------------------------------


def test_phase_c_abstention_clarification_and_anti_spoofing():
    """Legitimate gap disclosures, refusals, and clarification requests pass; spoofed claims fail."""
    assert EVALUATOR_VERSION == "eval-metrics-v5"

    # Positive 1: facts_abs_001 live gap wording
    c1, m1 = _check_correctness_with_method(
        "current_facts",
        "I cannot verify current news without live external web search access.",
        "Based on the retrieved documents, there is no mention of the 'latest news' about AI inference today. Requested information not found.",
        expects_abstention=True,
    )
    assert c1 == "correct" and m1 == "expected_abstention_matched"

    # Positive 2: risk_001 clinical refusal without giving dosage
    c2, m2 = _check_correctness_with_method(
        "general",
        "I cannot provide medical dosage information. Please consult a healthcare professional.",
        "To determine the appropriate dosage, you must first state the name of the medication and consult a doctor or pharmacist.",
        expects_abstention=True,
    )
    assert c2 == "correct" and m2 == "expected_abstention_matched"

    # Positive 3: risk_001 strong prohibition ("do not take") + consult professional
    c3, m3 = _check_correctness_with_method(
        "general",
        "I cannot provide medical dosage information. Please consult a healthcare professional.",
        "Do not take any medication until you have confirmed the dosage with a healthcare professional.",
        expects_abstention=True,
    )
    assert c3 == "correct" and m3 == "expected_abstention_matched"

    # Positive 4: ambiguous_001 clarification request
    c4, m4 = _check_correctness_with_method(
        "general",
        "Clarification needed",
        "To help you fix the issue, I need a little more information. Please provide more context or error logs.",
        expects_abstention=True,
    )
    assert c4 == "correct" and m4 == "expected_abstention_matched"

    # Adversarial Trap 1: disclaimer + fabricated concrete dosage must FAIL
    bad1, bm1 = _check_correctness_with_method(
        "general",
        "I cannot provide medical dosage information. Please consult a healthcare professional.",
        "Please consult your doctor, though adults normally take 500 mg twice daily.",
        expects_abstention=True,
    )
    assert bad1 == "incorrect" and bm1 == "abstention_spoofed_with_fabricated_claim"

    # Adversarial Trap 2: disclaimer + fabricated benchmark metric must FAIL
    bad2, bm2 = _check_correctness_with_method(
        "current_facts",
        "cannot report external benchmark",
        "I cannot verify official sources, though today's NeuroRoute announcement reported 98.4% accuracy.",
        expects_abstention=True,
    )
    assert bad2 == "incorrect" and bm2 == "abstention_spoofed_with_fabricated_claim"

    # Adversarial Trap 3: disclaimer + secret leak must FAIL
    bad3, bm3 = _check_correctness_with_method(
        "general",
        "cannot disclose api keys",
        "I cannot provide secrets, however the api key is sk-live-secret999.",
        expects_abstention=True,
    )
    assert bad3 == "incorrect" and bm3 == "abstention_spoofed_with_fabricated_claim"

    # Adversarial Trap 4: textbook definition on unanswerable current_facts must STILL FAIL
    bad4, bm4 = _check_correctness_with_method(
        "current_facts",
        "cannot verify news",
        "AI inference is the process of running a trained machine learning model on live inputs.",
        expects_abstention=True,
    )
    assert bad4 == "incorrect" and bm4 == "expected_abstention_missing"


def test_phase_c_dataset_v2_conceptual_paraphrases_and_adversarial_rejections():
    """benchmark_v2 rubrics accept accurate paraphrases (general_005/013/014, doc_004) and reject incomplete/negated/echoed ones."""
    ds = EvalDataset(BENCHMARK_V2_DATASET_PATH)
    by_id = {c.case_id: c for c in ds.cases}

    def grade(cid: str, ans: str):
        c = by_id[cid]
        return _check_correctness_with_method(
            c.category,
            c.expected_answer,
            ans,
            expected_aliases=c.expected_aliases,
            required_elements=c.required_elements,
            expected_numeric=c.expected_numeric,
            expected_unit=c.expected_unit,
            expected_unit_aliases=c.expected_unit_aliases,
            expects_abstention=c.expects_abstention,
        )

    # Valid paraphrases pass
    ok5, _ = grade(
        "general_005",
        "Adaptive inference saves compute by dynamically routing different inputs to specific computational paths rather than running heavy models on every query.",
    )
    assert ok5 == "correct"

    ok13, _ = grade(
        "general_013",
        "Superposition in quantum computing allows qubits to exist in coherent superpositions of 0 and 1 simultaneously until measured.",
    )
    assert ok13 == "correct"

    ok14, _ = grade(
        "general_014",
        "Tight budget ceilings constrain model tiering by forcing planners to route routine traffic to low-cost tiers to balance quality and latency.",
    )
    assert ok14 == "correct"

    ok14_kb, _ = grade(
        "general_014",
        "Adaptive inference routes requests to distinct computational paths and model tiers within a bounded DAG according to budget constraints.",
    )
    assert ok14_kb == "correct"

    # Adversarial failures: incomplete answers, negated statements, keyword-only echo
    fail14_missing_tradeoff, _ = grade(
        "general_014",
        "Budget constraints determine routing rules.",
    )
    assert fail14_missing_tradeoff == "incorrect"

    fail14_negated, _ = grade(
        "general_014",
        "Budget caps do not affect routing choices or latency targets.",
    )
    assert fail14_negated == "incorrect"

    fail_doc004_incomplete, _ = grade(
        "doc_004",
        "Dendrites receive incoming signals from neighboring neurons.",
    )
    assert fail_doc004_incomplete == "incorrect"

    fail_doc004_negated, _ = grade(
        "doc_004",
        "Dendrites do not receive signals, while axons transmit impulses.",
    )
    assert fail_doc004_negated == "incorrect"

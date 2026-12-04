"""Phase 5 tests: validated self-optimization cycle, safety/budget preservation, rejection, and rollback."""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.main import app
from api.app.optimizer import (
    POLICY_CANDIDATES,
    CandidatePolicy,
    PolicyOptimizer,
    derive_telemetry_guidance,
    get_active_policy_config,
    resolve_mode_for_policy,
)
from api.app.planner import plan_run
from packages.shared_schemas.schemas import RunRequest


@pytest.mark.asyncio
async def test_complete_optimization_cycle_promotion_and_rollback(tmp_path, monkeypatch):
    policies_dir = str(tmp_path / "policies")
    reports_dir = str(tmp_path / "reports")
    os.makedirs(reports_dir, exist_ok=True)

    # Create a tiny test-mini report AND a substantive 12-case report;
    # aggregate_telemetry must prefer the substantive report over test-mini.
    mini_report = {
        "dataset_version": "test-mini",
        "case_comparisons": [
            {"category": "arithmetic", "adaptive": {"components_used": ["calculator"], "correctness": "correct", "cost_usd": 0.0, "elapsed_ms": 2, "status": "completed"}}
        ],
    }
    full_cases = [
        {"category": "general", "adaptive": {"components_used": ["mock-model"], "correctness": "correct", "cost_usd": 0.0008, "elapsed_ms": 5, "status": "completed"}}
        for _ in range(5)
    ] + [
        {"category": "general", "adaptive": {"components_used": ["mock-model-stronger", "verifier"], "correctness": "correct", "cost_usd": 0.012, "elapsed_ms": 25, "status": "completed"}}
        for _ in range(3)
    ] + [
        {"category": "technical_diagnosis", "adaptive": {"components_used": ["vector-retrieval", "vector-retrieval", "mock-model-stronger", "verifier"], "correctness": "correct", "cost_usd": 0.015, "elapsed_ms": 30, "status": "completed"}}
        for _ in range(4)
    ]
    with open(os.path.join(reports_dir, "eval_20261201_000001.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_version": "1.0.0", "case_comparisons": full_cases}, f)
    with open(os.path.join(reports_dir, "eval_20261201_000002.json"), "w", encoding="utf-8") as f:
        json.dump(mini_report, f)

    monkeypatch.setattr("api.app.optimizer.DEFAULT_POLICIES_DIR", policies_dir)
    monkeypatch.setattr("api.app.optimizer.DEFAULT_REPORTS_DIR", reports_dir)

    optimizer = PolicyOptimizer(policies_dir=policies_dir, reports_dir=reports_dir)

    # 1. Observe telemetry -> general is downgrade-eligible, technical_diagnosis is protected
    telemetry = optimizer.aggregate_telemetry()
    guidance = derive_telemetry_guidance(telemetry)
    assert "general" in guidance["downgrade_eligible_task_types"]
    assert "technical_diagnosis" in guidance["protected_task_types"]

    # 2. Dry-run evaluation (promote=False) never mutates live policy
    dry = await optimizer.evaluate(
        incumbent_id="v1_incumbent",
        candidate_id="v2_cost_quality_balanced",
        promote=False,
    )
    assert dry["promoted"] is False
    assert dry["active_policy_after"] == "v1_incumbent"
    assert dry["promotion_gates"]["passed"] is True
    assert "no_verification_regression" in dry["promotion_gates"]["checks"]
    assert "no_abstention_spike" in dry["promotion_gates"]["checks"]

    # 3. Validated promotion updates active policy with traceable history
    promo = await optimizer.evaluate(
        incumbent_id="v1_incumbent",
        candidate_id="v2_cost_quality_balanced",
        promote=True,
    )
    assert promo["promoted"] is True
    assert promo["active_policy_after"] == "v2_cost_quality_balanced"
    assert promo["candidate_summary"]["mean_cost_usd"] < promo["incumbent_summary"]["mean_cost_usd"]

    cfg = get_active_policy_config(policies_dir)
    assert cfg["active_policy_id"] == "v2_cost_quality_balanced"
    assert cfg["previous_policy_id"] == "v1_incumbent"
    assert cfg["history"][-1]["action"] == "promote"

    # 4. Promoted policy changes actual planning for low-risk general query,
    #    while preserving high_assurance for high-risk & technical_diagnosis and honoring budgets
    low_risk_plan = plan_run(
        RunRequest(query="Explain quantum entanglement briefly", mode="high_assurance"),
        run_id="p5-low-risk",
    )
    assert low_risk_plan.dependencies["active_policy_id"] == "v2_cost_quality_balanced"
    assert low_risk_plan.dependencies["mode"] == "balanced"

    high_risk_plan = plan_run(
        RunRequest(query="What is the exact drug dosage for pain?", mode="high_assurance"),
        run_id="p5-high-risk",
    )
    assert high_risk_plan.dependencies["mode"] == "high_assurance"
    assert "verifier" in high_risk_plan.route

    diag_plan = plan_run(
        RunRequest(
            query="Diagnose production HTTP 503 ConnectionTimeoutError on db.pool",
            mode="high_assurance",
        ),
        run_id="p5-diag",
    )
    assert diag_plan.dependencies["mode"] == "high_assurance"
    assert "verifier" in diag_plan.route

    # 5. Rollback via HTTP endpoint restores v1_incumbent and records rollback history
    with TestClient(app) as tc:
        rb = tc.post("/api/optimizer/rollback?reason=canary_regression_drill")
        assert rb.status_code == 200
        rb_data = rb.json()
        assert rb_data["rolled_back"] is True
        assert rb_data["active_policy_before"] == "v2_cost_quality_balanced"
        assert rb_data["active_policy_after"] == "v1_incumbent"
        assert rb_data["history"][-1]["action"] == "rollback"

    restored_plan = plan_run(
        RunRequest(query="Explain quantum entanglement briefly", mode="high_assurance"),
        run_id="p5-restored",
    )
    assert restored_plan.dependencies["active_policy_id"] == "v1_incumbent"
    assert restored_plan.dependencies["mode"] == "high_assurance"


@pytest.mark.asyncio
async def test_regressing_candidate_rejected_by_promotion_gates(tmp_path, monkeypatch):
    policies_dir = str(tmp_path / "policies")
    reports_dir = str(tmp_path / "reports")
    os.makedirs(reports_dir, exist_ok=True)
    monkeypatch.setattr("api.app.optimizer.DEFAULT_POLICIES_DIR", policies_dir)
    monkeypatch.setattr("api.app.optimizer.DEFAULT_REPORTS_DIR", reports_dir)

    regressing = CandidatePolicy(
        policy_id="v3_regressing_test",
        version="routing-policy-v3-bad",
        description="Test candidate that fails quality/verification gates.",
        downgrade_low_risk_high_assurance=True,
        prefer_fast_for_low_complexity_general=True,
    )
    monkeypatch.setitem(POLICY_CANDIDATES, "v3_regressing_test", regressing)

    optimizer = PolicyOptimizer(policies_dir=policies_dir, reports_dir=reports_dir)

    # Mock candidate evaluation with lower verification_pass_rate and lower accuracy
    orig_eval_ds = optimizer._evaluate_policy_on_dataset

    async def fake_eval_ds(policy, dataset, telemetry_guidance=None):
        res = await orig_eval_ds(policy, dataset, telemetry_guidance=telemetry_guidance)
        if policy.policy_id == "v3_regressing_test":
            res["summary"]["accuracy"] = 0.5
            res["summary"]["verification_pass_rate"] = 0.6
            res["summary"]["abstention_rate"] = 0.4
            res["summary"]["utility_score"] = 0.2
        return res

    with patch.object(optimizer, "_evaluate_policy_on_dataset", side_effect=fake_eval_ds):
        out = await optimizer.evaluate(
            incumbent_id="v1_incumbent",
            candidate_id="v3_regressing_test",
            promote=True,
        )

    assert out["promotion_gates"]["passed"] is False
    assert out["promotion_gates"]["checks"]["no_accuracy_regression"] is False
    assert out["promotion_gates"]["checks"]["no_verification_regression"] is False
    assert out["promotion_gates"]["checks"]["no_abstention_spike"] is False
    assert out["promoted"] is False
    assert out["live_routing_mutated"] is False
    assert out["active_policy_after"] == "v1_incumbent"


def test_candidate_policy_cannot_bypass_safety_or_risk_guardrails():
    cand = POLICY_CANDIDATES["v2_cost_quality_balanced"]
    assert resolve_mode_for_policy(cand, "What medication dosage should I take?", "high_assurance") == "high_assurance"
    assert resolve_mode_for_policy(cand, "[trigger-recovery] verify escalation", "high_assurance") == "high_assurance"
    assert resolve_mode_for_policy(cand, "Diagnose production db.pool ConnectionTimeoutError", "high_assurance") == "high_assurance"

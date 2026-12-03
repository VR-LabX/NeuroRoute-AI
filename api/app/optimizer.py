"""Policy optimizer and held-out promotion workflow for NeuroRoute.

Aggregates historical execution telemetry by (task_type, route), scores versioned
candidate routing policies with a constrained utility objective, evaluates
incumbent vs. candidate policies on a stratified held-out dataset, checks
deterministic promotion gates, and writes versioned policy evaluation reports.

Live routing configuration is NEVER mutated automatically unless promotion gates
pass AND explicit promotion is requested.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from api.app.evals.adaptive import AdaptivePipelineRunner
from api.app.evals.dataset import EvalDataset
from api.app.evals.metrics import aggregate, compute_case_result, percentile
from api.app.router_enhanced import EnhancedAnalyzer

_EVAL_DIR = os.environ.get("NEUROROUTE_EVAL_DIR", "").strip()
DEFAULT_HELDOUT_PATH = os.path.join("evals", "datasets", "heldout_v1.jsonl")
DEFAULT_POLICIES_DIR = os.path.join(_EVAL_DIR, "policies") if _EVAL_DIR else os.path.join("evals", "policies")
DEFAULT_REPORTS_DIR = os.path.join(_EVAL_DIR, "reports") if _EVAL_DIR else os.path.join("evals", "reports")
ACTIVE_POLICY_FILE = os.path.join(DEFAULT_POLICIES_DIR, "active_policy.json")


@dataclass(frozen=True)
class CandidatePolicy:
    """Versioned routing policy configuration."""

    policy_id: str
    version: str
    description: str
    downgrade_low_risk_high_assurance: bool = False
    prefer_fast_for_low_complexity_general: bool = False
    cost_penalty_weight: float = 20.0
    latency_penalty_per_sec: float = 0.15
    failure_penalty_weight: float = 1.0


POLICY_CANDIDATES: dict[str, CandidatePolicy] = {
    "v1_incumbent": CandidatePolicy(
        policy_id="v1_incumbent",
        version="routing-policy-v1.2",
        description="Incumbent adaptive policy: honors requested mode directly with risk/complexity escalation.",
        downgrade_low_risk_high_assurance=False,
        prefer_fast_for_low_complexity_general=False,
    ),
    "v2_cost_quality_balanced": CandidatePolicy(
        policy_id="v2_cost_quality_balanced",
        version="routing-policy-v2.0-candidate",
        description=(
            "Constrained cost-quality policy: trims redundant strong-tier/verifier overhead on low-risk "
            "non-recovery requests while preserving full assurance for high/moderate-risk and recovery paths."
        ),
        downgrade_low_risk_high_assurance=True,
        prefer_fast_for_low_complexity_general=True,
    ),
}


def _is_strong_route(route_str: str) -> bool:
    """Detect whether a serialized route includes a stronger-tier LLM component."""
    lower = str(route_str or "").lower()
    if "stronger" in lower:
        return True
    tokens = [t.strip() for t in lower.replace("->", ",").split(",") if t.strip()]
    return any(t in ("hf-model", "gemini-model") for t in tokens)


def get_active_policy_config(policies_dir: Optional[str] = None) -> dict[str, Any]:
    """Return active policy ID and any persisted promoted telemetry guidance."""
    policy_file = os.path.join(policies_dir or DEFAULT_POLICIES_DIR, "active_policy.json")
    if os.path.exists(policy_file):
        try:
            with open(policy_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            pid = str(data.get("active_policy_id", "v1_incumbent"))
            if pid in POLICY_CANDIDATES:
                return {
                    "active_policy_id": pid,
                    "telemetry_guidance": data.get("telemetry_guidance"),
                    "previous_policy_id": data.get("previous_policy_id"),
                    "history": data.get("history", []),
                }
        except (OSError, ValueError):
            pass
    return {
        "active_policy_id": "v1_incumbent",
        "telemetry_guidance": None,
        "previous_policy_id": None,
        "history": [],
    }


def get_active_policy_id(policies_dir: Optional[str] = None) -> str:
    """Return the currently active policy ID without mutating state."""
    return str(get_active_policy_config(policies_dir)["active_policy_id"])


def derive_telemetry_guidance(telemetry_summary: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive per-task-type routing guardrails and downgrade eligibility from telemetry."""
    if not telemetry_summary:
        return {
            "telemetry_available": False,
            "protected_task_types": [],
            "downgrade_eligible_task_types": [],
            "recommendations": [],
        }

    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in telemetry_summary:
        task_type = str(row.get("task_type") or "general")
        by_task.setdefault(task_type, []).append(row)

    protected: list[str] = []
    eligible: list[str] = []
    recommendations: list[dict[str, Any]] = []

    for task_type, rows in sorted(by_task.items()):
        total_samples = sum(int(r.get("sample_count") or 0) for r in rows)
        weighted_acc_num = sum(
            float(r["accuracy"]) * int(r.get("sample_count") or 0)
            for r in rows
            if r.get("accuracy") is not None
        )
        weighted_acc_den = sum(
            int(r.get("sample_count") or 0)
            for r in rows
            if r.get("accuracy") is not None
        )
        mean_acc = (weighted_acc_num / weighted_acc_den) if weighted_acc_den > 0 else 1.0
        mean_fail = (
            sum(float(r.get("failure_rate") or 0.0) * int(r.get("sample_count") or 0) for r in rows)
            / total_samples
            if total_samples > 0
            else 0.0
        )
        best_row = max(rows, key=lambda r: float(r.get("utility_score") or 0.0))

        light_rows = [r for r in rows if not _is_strong_route(str(r.get("route", "")))]
        strong_rows = [r for r in rows if _is_strong_route(str(r.get("route", "")))]
        best_light = (
            max(light_rows, key=lambda r: float(r.get("utility_score") or 0.0))
            if light_rows
            else None
        )
        best_strong_util = (
            max(float(r.get("utility_score") or 0.0) for r in strong_rows)
            if strong_rows
            else float("-inf")
        )

        # Protect task types with high empirical failures, low weighted accuracy, or diagnosis sensitivity.
        if mean_acc < 0.80 or mean_fail > 0.05 or task_type == "technical_diagnosis":
            protected.append(task_type)
            action = "protect_full_assurance"
            reason = (
                f"Protected based on empirical telemetry (weighted_accuracy={mean_acc:.2f}, failure_rate={mean_fail:.2f})."
            )
        elif (
            total_samples >= 2
            and best_light is not None
            and (best_light.get("accuracy") is None or float(best_light["accuracy"]) >= 0.80)
            and float(best_light.get("utility_score") or 0.0) >= best_strong_util
        ):
            eligible.append(task_type)
            action = "allow_lightweight_downgrade"
            reason = (
                f"Lightweight route '{best_light.get('route')}' achieved highest utility ({best_light.get('utility_score')}) across {total_samples} samples."
            )
        else:
            action = "hold_incumbent"
            reason = f"Retaining incumbent policy for '{task_type}' ({total_samples} samples)."

        recommendations.append(
            {
                "task_type": task_type,
                "action": action,
                "sample_count": total_samples,
                "best_route": best_row.get("route"),
                "best_utility": best_row.get("utility_score"),
                "reason": reason,
            }
        )

    return {
        "telemetry_available": True,
        "protected_task_types": protected,
        "downgrade_eligible_task_types": eligible,
        "recommendations": recommendations,
    }


def resolve_mode_for_policy(
    policy: CandidatePolicy,
    query: str,
    requested_mode: str,
    files: Optional[list[dict[str, Any]]] = None,
    analyzer: Optional[EnhancedAnalyzer] = None,
    telemetry_guidance: Optional[dict[str, Any]] = None,
) -> str:
    """Resolve effective execution mode under a candidate or active policy."""
    if not (policy.downgrade_low_risk_high_assurance or policy.prefer_fast_for_low_complexity_general):
        return requested_mode

    q_lower = query.lower()
    if "[trigger-recovery]" in q_lower or "trigger recovery" in q_lower:
        return requested_mode

    file_list = files or []
    eng = analyzer or EnhancedAnalyzer()
    analysis = eng.analyze(query, requested_mode, file_list)
    if analysis.risk != "low" or analysis.clarification_needed or analysis.task_type == "technical_diagnosis":
        return requested_mode

    if telemetry_guidance and telemetry_guidance.get("telemetry_available"):
        protected = set(telemetry_guidance.get("protected_task_types") or [])
        eligible = set(telemetry_guidance.get("downgrade_eligible_task_types") or [])
        if analysis.task_type in protected:
            return requested_mode
        if eligible and analysis.task_type not in eligible:
            return requested_mode

    if policy.downgrade_low_risk_high_assurance and requested_mode == "high_assurance":
        return "balanced"

    if (
        policy.prefer_fast_for_low_complexity_general
        and requested_mode == "balanced"
        and analysis.complexity == "low"
        and analysis.task_type == "general"
        and not file_list
    ):
        return "fast"

    return requested_mode


def resolve_active_policy_mode(
    query: str,
    requested_mode: str,
    files: Optional[list[dict[str, Any]]] = None,
    analyzer: Optional[EnhancedAnalyzer] = None,
) -> tuple[str, str]:
    """Return (effective_mode, active_policy_id) using the currently promoted policy."""
    cfg = get_active_policy_config()
    pid = str(cfg["active_policy_id"])
    policy = POLICY_CANDIDATES[pid]
    guidance = cfg.get("telemetry_guidance")
    return (
        resolve_mode_for_policy(
            policy, query, requested_mode, files, analyzer, telemetry_guidance=guidance
        ),
        pid,
    )


def get_latest_policy_eval(policies_dir: Optional[str] = None) -> dict[str, Any]:
    """Load the latest persisted policy evaluation report if available."""
    target_dir = policies_dir or DEFAULT_POLICIES_DIR
    files = sorted(glob.glob(os.path.join(target_dir, "policy_eval_*.json")))
    if not files:
        return {
            "available": False,
            "active_policy_id": get_active_policy_id(target_dir),
            "active_policy_version": POLICY_CANDIDATES[get_active_policy_id(target_dir)].version,
        }
    latest_path = files[-1]
    try:
        with open(latest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["available"] = True
        data["active_policy_id"] = get_active_policy_id(target_dir)
        data["active_policy_version"] = POLICY_CANDIDATES[data["active_policy_id"]].version
        return data
    except (OSError, ValueError):
        return {"available": False, "active_policy_id": get_active_policy_id(target_dir)}


class PolicyOptimizer:
    """Offline policy optimization and held-out promotion evaluator."""

    def __init__(
        self,
        heldout_path: Optional[str] = None,
        policies_dir: Optional[str] = None,
        reports_dir: Optional[str] = None,
    ) -> None:
        self.heldout_path = heldout_path or DEFAULT_HELDOUT_PATH
        self.policies_dir = policies_dir or DEFAULT_POLICIES_DIR
        self.reports_dir = reports_dir or DEFAULT_REPORTS_DIR
        self._analyzer = EnhancedAnalyzer()

    def aggregate_telemetry(self) -> list[dict[str, Any]]:
        """Aggregate historical eval telemetry grouped by (task_type, route).

        Prefers the newest substantive benchmark report (>= 10 cases, non-mini) so
        small smoke runs never hide full-dataset telemetry.
        """
        files = sorted(glob.glob(os.path.join(self.reports_dir, "eval_*.json")))
        if not files:
            return []

        report: Optional[dict[str, Any]] = None
        fallback_report: Optional[dict[str, Any]] = None
        for path in reversed(files):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    candidate = json.load(f)
            except (OSError, ValueError):
                continue
            if fallback_report is None:
                fallback_report = candidate
            cases = candidate.get("case_comparisons") or []
            if len(cases) >= 10 and candidate.get("dataset_version") != "test-mini":
                report = candidate
                break

        report = report or fallback_report
        if not report:
            return []

        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for case in report.get("case_comparisons", []):
            adaptive = case.get("adaptive") or {}
            category = str(case.get("category") or "general")
            route_list = adaptive.get("components_used") or []
            route_key = " -> ".join(route_list) if isinstance(route_list, list) else str(route_list)
            bucket = groups.setdefault(
                (category, route_key or "unknown"),
                {
                    "task_type": category,
                    "route": route_key or "unknown",
                    "count": 0,
                    "correct": 0,
                    "scorable": 0,
                    "failures": 0,
                    "escalations": 0,
                    "costs": [],
                    "latencies": [],
                },
            )
            bucket["count"] += 1
            corr = adaptive.get("correctness")
            if corr in ("correct", "incorrect"):
                bucket["scorable"] += 1
                if corr == "correct":
                    bucket["correct"] += 1
            if adaptive.get("status") == "failed" or adaptive.get("budget_violation"):
                bucket["failures"] += 1
            if adaptive.get("escalated"):
                bucket["escalations"] += 1
            if adaptive.get("cost_usd") is not None:
                bucket["costs"].append(float(adaptive["cost_usd"]))
            if adaptive.get("elapsed_ms") is not None:
                bucket["latencies"].append(float(adaptive["elapsed_ms"]))

        summary: list[dict[str, Any]] = []
        incumbent = POLICY_CANDIDATES["v1_incumbent"]
        for (_, _), bucket in sorted(groups.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
            acc = (
                round(bucket["correct"] / bucket["scorable"], 4)
                if bucket["scorable"] > 0
                else None
            )
            mean_cost = (
                round(sum(bucket["costs"]) / len(bucket["costs"]), 6)
                if bucket["costs"]
                else 0.0
            )
            sorted_lat = sorted(bucket["latencies"])
            p95_lat = percentile(sorted_lat, 95)
            failure_rate = round(bucket["failures"] / bucket["count"], 4)
            utility = self._compute_utility(
                policy=incumbent,
                accuracy=acc if acc is not None else 1.0,
                mean_cost_usd=mean_cost,
                p95_latency_ms=p95_lat or 0.0,
                failure_rate=failure_rate,
            )
            summary.append(
                {
                    "task_type": bucket["task_type"],
                    "route": bucket["route"],
                    "sample_count": bucket["count"],
                    "accuracy": acc,
                    "mean_cost_usd": mean_cost,
                    "p95_latency_ms": round(p95_lat, 2) if p95_lat is not None else None,
                    "failure_rate": failure_rate,
                    "escalation_rate": round(bucket["escalations"] / bucket["count"], 4),
                    "utility_score": utility,
                }
            )
        return summary

    def _compute_utility(
        self,
        policy: CandidatePolicy,
        accuracy: float,
        mean_cost_usd: float,
        p95_latency_ms: float,
        failure_rate: float,
    ) -> float:
        """Compute constrained scalar utility: reward accuracy, penalize cost/latency/failures."""
        score = (
            accuracy
            - policy.cost_penalty_weight * mean_cost_usd
            - policy.latency_penalty_per_sec * (p95_latency_ms / 1000.0)
            - policy.failure_penalty_weight * failure_rate
        )
        return round(score, 4)

    def _effective_mode(
        self,
        policy: CandidatePolicy,
        query: str,
        requested_mode: str,
        files: list[dict[str, Any]],
        telemetry_guidance: Optional[dict[str, Any]] = None,
    ) -> str:
        """Determine the candidate policy's effective execution mode for a case."""
        return resolve_mode_for_policy(
            policy,
            query,
            requested_mode,
            files,
            self._analyzer,
            telemetry_guidance=telemetry_guidance,
        )

    async def _evaluate_policy_on_dataset(
        self,
        policy: CandidatePolicy,
        dataset: EvalDataset,
        telemetry_guidance: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run every case in the held-out dataset under the specified policy."""
        runner = AdaptivePipelineRunner()
        case_results: list[dict[str, Any]] = []
        per_case_records: list[dict[str, Any]] = []

        for case in dataset:
            effective_mode = self._effective_mode(
                policy,
                case.query,
                case.mode,
                case.files,
                telemetry_guidance=telemetry_guidance,
            )
            raw_out = await runner.run(
                case.query,
                mode=effective_mode,
                files=case.files,
                bypass_active_policy=True,
            )
            metrics = compute_case_result(
                case.category,
                case.expected_answer,
                raw_out,
                expected_aliases=getattr(case, "expected_aliases", None),
            )
            case_results.append(metrics)
            per_case_records.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "requested_mode": case.mode,
                    "effective_mode": effective_mode,
                    "components_used": raw_out.get("components_used", []),
                    "correctness": metrics["correctness"],
                    "elapsed_ms": metrics["elapsed_ms"],
                    "cost_usd": metrics["cost_usd"],
                    "status": metrics["status"],
                    "budget_violation": metrics["budget_violation"],
                }
            )

        summary = aggregate(case_results)
        acc = summary.get("accuracy") or 0.0
        total_cases = int(summary.get("total_cases") or 0)
        mean_cost = float(summary.get("mean_cost_usd") or 0.0)
        summary["total_cost_usd"] = round(mean_cost * total_cases, 6)
        failure_rate = float(summary.get("failure_rate") or 0.0)
        if total_cases > 0:
            failure_rate += int(summary.get("budget_violation_count") or 0) / total_cases
        utility = self._compute_utility(
            policy=policy,
            accuracy=acc,
            mean_cost_usd=mean_cost,
            p95_latency_ms=float(summary.get("p95_latency_ms") or 0.0),
            failure_rate=failure_rate,
        )
        summary["utility_score"] = utility
        summary["policy_id"] = policy.policy_id
        summary["policy_version"] = policy.version
        return {"summary": summary, "cases": per_case_records}

    def check_promotion_gates(
        self,
        incumbent: dict[str, Any],
        candidate: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate deterministic non-regression + efficiency promotion gates."""
        inc_acc = incumbent.get("accuracy")
        cand_acc = candidate.get("accuracy")
        no_accuracy_regression = (
            True
            if inc_acc is None or cand_acc is None
            else float(cand_acc) >= float(inc_acc)
        )

        inc_fail_metric = float(incumbent.get("failure_rate", 0.0)) + int(
            incumbent.get("failure_count", 0)
        ) + int(incumbent.get("budget_violation_count", 0))
        cand_fail_metric = float(candidate.get("failure_rate", 0.0)) + int(
            candidate.get("failure_count", 0)
        ) + int(candidate.get("budget_violation_count", 0))
        no_failure_regression = cand_fail_metric <= inc_fail_metric

        inc_cost = float(
            incumbent.get("total_cost_usd", incumbent.get("mean_cost_usd", 0.0)) or 0.0
        )
        cand_cost = float(
            candidate.get("total_cost_usd", candidate.get("mean_cost_usd", 0.0)) or 0.0
        )
        inc_p95 = incumbent.get("p95_latency_ms")
        cand_p95 = candidate.get("p95_latency_ms")
        improved_efficiency = (cand_cost < inc_cost) or (
            inc_p95 is not None and cand_p95 is not None and float(cand_p95) < float(inc_p95)
        )

        utility_improved = float(candidate.get("utility_score", 0.0)) >= float(
            incumbent.get("utility_score", 0.0)
        )

        inc_verif = incumbent.get("verification_pass_rate")
        cand_verif = candidate.get("verification_pass_rate")
        no_verification_regression = (
            True
            if inc_verif is None or cand_verif is None
            else float(cand_verif) >= float(inc_verif)
        )

        inc_abs = float(incumbent.get("abstention_rate") or 0.0)
        cand_abs = float(candidate.get("abstention_rate") or 0.0)
        no_abstention_spike = cand_abs <= inc_abs + 0.15

        all_passed = (
            no_accuracy_regression
            and no_failure_regression
            and improved_efficiency
            and utility_improved
            and no_verification_regression
            and no_abstention_spike
        )

        return {
            "passed": all_passed,
            "checks": {
                "no_accuracy_regression": no_accuracy_regression,
                "no_failure_regression": no_failure_regression,
                "improved_cost_or_p95_latency": improved_efficiency,
                "utility_non_regression": utility_improved,
                "no_verification_regression": no_verification_regression,
                "no_abstention_spike": no_abstention_spike,
            },
            "deltas": {
                "accuracy_delta": (
                    round(float(cand_acc) - float(inc_acc), 4)
                    if inc_acc is not None and cand_acc is not None
                    else None
                ),
                "cost_delta_usd": round(cand_cost - inc_cost, 6),
                "p95_latency_delta_ms": (
                    round(float(cand_p95) - float(inc_p95), 2)
                    if inc_p95 is not None and cand_p95 is not None
                    else None
                ),
                "utility_delta": round(
                    float(candidate.get("utility_score", 0.0))
                    - float(incumbent.get("utility_score", 0.0)),
                    4,
                ),
            },
        }

    async def evaluate(
        self,
        incumbent_id: str = "v1_incumbent",
        candidate_id: str = "v2_cost_quality_balanced",
        promote: bool = False,
    ) -> dict[str, Any]:
        """Run telemetry aggregation, held-out comparison, and promotion gate checks."""
        if incumbent_id not in POLICY_CANDIDATES:
            raise ValueError(f"Unknown incumbent policy: {incumbent_id}")
        if candidate_id not in POLICY_CANDIDATES:
            raise ValueError(f"Unknown candidate policy: {candidate_id}")

        dataset = EvalDataset(self.heldout_path)
        telemetry_summary = self.aggregate_telemetry()
        telemetry_guidance = derive_telemetry_guidance(telemetry_summary)

        incumbent_policy = POLICY_CANDIDATES[incumbent_id]
        candidate_policy = POLICY_CANDIDATES[candidate_id]

        incumbent_eval = await self._evaluate_policy_on_dataset(
            incumbent_policy, dataset, telemetry_guidance=telemetry_guidance
        )
        candidate_eval = await self._evaluate_policy_on_dataset(
            candidate_policy, dataset, telemetry_guidance=telemetry_guidance
        )

        gates = self.check_promotion_gates(
            incumbent_eval["summary"], candidate_eval["summary"]
        )

        promoted = bool(promote and gates["passed"])
        prev_cfg = get_active_policy_config(self.policies_dir)
        active_before = str(prev_cfg["active_policy_id"])
        active_after = candidate_id if promoted else active_before
        history = list(prev_cfg.get("history") or [])

        os.makedirs(self.policies_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.policies_dir, f"policy_eval_{ts}.json")

        if promoted:
            now_iso = datetime.now(timezone.utc).isoformat()
            history.append(
                {
                    "timestamp": now_iso,
                    "action": "promote",
                    "from_policy_id": active_before,
                    "to_policy_id": candidate_id,
                    "artifact_path": out_path,
                }
            )
            with open(
                os.path.join(self.policies_dir, "active_policy.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    {
                        "active_policy_id": candidate_id,
                        "policy_version": candidate_policy.version,
                        "previous_policy_id": active_before,
                        "previous_telemetry_guidance": prev_cfg.get("telemetry_guidance"),
                        "promoted_at": now_iso,
                        "telemetry_guidance": telemetry_guidance,
                        "history": history[-20:],
                    },
                    f,
                    indent=2,
                )

        run_store_observations = self.aggregate_run_store_telemetry()
        payload = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "heldout_dataset": self.heldout_path,
            "heldout_dataset_version": dataset.version,
            "heldout_case_count": len(dataset),
            "incumbent": asdict(incumbent_policy),
            "candidate": asdict(candidate_policy),
            "telemetry_by_task_route": telemetry_summary,
            "telemetry_guidance": telemetry_guidance,
            "run_store_observations": run_store_observations,
            "incumbent_summary": incumbent_eval["summary"],
            "candidate_summary": candidate_eval["summary"],
            "promotion_gates": gates,
            "promotion_requested": promote,
            "promoted": promoted,
            "live_routing_mutated": promoted,
            "active_policy_before": active_before,
            "active_policy_after": active_after,
            "candidate_case_results": candidate_eval["cases"],
            "artifact_path": out_path,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return payload

    def aggregate_run_store_telemetry(self, db_path: Optional[str] = None) -> dict[str, Any]:
        """Observe recent recorded runs in SQLite RunStore without mutating routing."""
        try:
            from api.app.config import get_settings
            from api.app.db import RunStore

            resolved = db_path or get_settings().db_path
            if not resolved or not os.path.exists(resolved):
                return {"available": False, "sample_count": 0}
            store = RunStore(db_path=resolved)
            recent = store.list_runs(limit=50)
        except Exception:
            return {"available": False, "sample_count": 0}

        if not recent:
            return {"available": False, "sample_count": 0}

        by_task: dict[str, int] = {}
        failures = 0
        abstentions = 0
        for row in recent:
            t = str(row.get("task_type") or "general")
            by_task[t] = by_task.get(t, 0) + 1
            st = str(row.get("status") or "")
            if st == "failed":
                failures += 1
            elif st == "abstained":
                abstentions += 1
        n = len(recent)
        return {
            "available": True,
            "sample_count": n,
            "by_task_type": by_task,
            "failure_rate": round(failures / n, 4),
            "abstention_rate": round(abstentions / n, 4),
        }

    def rollback(
        self,
        target_policy_id: Optional[str] = None,
        reason: str = "manual_rollback",
    ) -> dict[str, Any]:
        """Restore a prior validated routing policy cleanly and record rollback history."""
        cfg = get_active_policy_config(self.policies_dir)
        active_before = str(cfg["active_policy_id"])
        restored_id = str(
            target_policy_id or cfg.get("previous_policy_id") or "v1_incumbent"
        )
        if restored_id not in POLICY_CANDIDATES:
            raise ValueError(f"Unknown rollback target policy: {restored_id}")

        restored_policy = POLICY_CANDIDATES[restored_id]
        history = list(cfg.get("history") or [])
        now_iso = datetime.now(timezone.utc).isoformat()
        history.append(
            {
                "timestamp": now_iso,
                "action": "rollback",
                "from_policy_id": active_before,
                "to_policy_id": restored_id,
                "reason": reason,
            }
        )

        os.makedirs(self.policies_dir, exist_ok=True)
        policy_file = os.path.join(self.policies_dir, "active_policy.json")
        with open(policy_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "active_policy_id": restored_id,
                    "policy_version": restored_policy.version,
                    "previous_policy_id": active_before,
                    "rolled_back_at": now_iso,
                    "rollback_reason": reason,
                    "telemetry_guidance": None if restored_id == "v1_incumbent" else cfg.get("telemetry_guidance"),
                    "history": history[-20:],
                },
                f,
                indent=2,
            )

        return {
            "rolled_back": True,
            "active_policy_before": active_before,
            "active_policy_after": restored_id,
            "restored_version": restored_policy.version,
            "reason": reason,
            "history": history[-10:],
        }

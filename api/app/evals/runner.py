"""Benchmark runner for NeuroRoute.

Runs both fixed-baseline and adaptive pipelines on identical dataset cases,
computes metrics, enforces live-mode provider validation, cost/case caps,
rate-limit pacing, and incremental checkpointing, and generates separate live vs.
mock comparison reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Literal

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.multimodal import MultimodalAdapter
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter
from api.app.adapters.verifier import VerifierAdapter
from api.app.config import redact_secrets

MockModelAdapter()
StrongerMockModelAdapter()
RetrievalAdapter()
VerifierAdapter()
MultimodalAdapter()

from api.app.evals.adaptive import AdaptivePipelineRunner
from api.app.evals.baseline import (
    BASELINE_VERSION,
    FixedBaselinePipeline,
    LiveBenchmarkConfigurationError,
)
from api.app.evals.controlled import CONTROLLED_BASELINE_VERSION, FixedControlledPipeline
from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalCase, EvalDataset
from api.app.evals.metrics import compute_case_result
from api.app.evals.report import generate_report

BenchmarkMode = Literal["auto", "mock", "live"]
ComparisonMode = Literal["end_to_end", "controlled", "both"]


def select_smoke_cases(cases: list[EvalCase], max_cases: int = 6) -> list[EvalCase]:
    """Select a stratified, representative subset covering core routes without synthetic fixtures."""
    if max_cases <= 0:
        return []
    picked: list[EvalCase] = []
    seen_ids: set[str] = set()

    def _add(predicate) -> None:
        if len(picked) >= max_cases:
            return
        for c in cases:
            if c.case_id in seen_ids:
                continue
            if predicate(c):
                picked.append(c)
                seen_ids.add(c.case_id)
                return

    _add(lambda c: c.category == "arithmetic")
    _add(lambda c: c.category == "document_qa" and any(f.get("content") for f in (c.files or [])))
    _add(lambda c: c.category == "document_qa" and not any(f.get("content") for f in (c.files or [])))
    _add(lambda c: c.category == "technical_diagnosis")
    _add(lambda c: c.category == "current_facts")
    _add(lambda c: c.category == "general" and c.risk_level == "high")

    if len(picked) < max_cases:
        for c in cases:
            if c.case_id in seen_ids:
                continue
            if "[trigger-recovery]" in c.query or (
                c.files and any((f.get("mime_type", "").startswith(("image/", "audio/")) and not f.get("base64_content")) for f in c.files)
            ):
                continue
            picked.append(c)
            seen_ids.add(c.case_id)
            if len(picked) >= max_cases:
                break

    return picked[:max_cases]


def _score_arm_output(case: EvalCase, arm_output: dict[str, Any]) -> dict[str, Any]:
    """Compute per-case metrics passing full explicit dataset rubric fields."""
    metrics = compute_case_result(
        case.category,
        case.expected_answer,
        arm_output,
        expected_aliases=getattr(case, "expected_aliases", None),
        expected_sources=getattr(case, "expected_sources", None),
        required_elements=getattr(case, "required_elements", None),
        expected_numeric=getattr(case, "expected_numeric", None),
        expected_unit=getattr(case, "expected_unit", None),
        expected_unit_aliases=getattr(case, "expected_unit_aliases", None),
        expects_abstention=bool(getattr(case, "expects_abstention", False)),
        gradable=bool(getattr(case, "gradable", True)),
        ungradable_reason=getattr(case, "ungradable_reason", None),
    )
    return {**arm_output, **metrics, "case_id": case.case_id}


class BenchmarkRunner:
    """Runs baseline and adaptive pipelines on the same dataset."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000",
        prefer_live: bool | None = None,
        seed: int = 42,
        *,
        mode: BenchmarkMode = "auto",
        comparison_mode: ComparisonMode = "end_to_end",
        max_retries: int = 2,
        per_case_timeout_s: float = 45.0,
        rate_limit_delay_ms: int | None = None,
    ) -> None:
        if mode not in ("auto", "mock", "live"):
            raise ValueError(f"Unsupported benchmark mode '{mode}'. Expected 'auto', 'mock', or 'live'.")
        if comparison_mode not in ("end_to_end", "controlled", "both"):
            raise ValueError(
                f"Unsupported comparison mode '{comparison_mode}'. Expected 'end_to_end', 'controlled', or 'both'."
            )
        if mode == "mock":
            resolved_prefer_live: bool | None = False
            strict_live = False
        elif mode == "live":
            resolved_prefer_live = True
            strict_live = True
        else:
            resolved_prefer_live = prefer_live
            strict_live = False

        self.api_base = api_base
        self.mode: BenchmarkMode = (
            "mock" if resolved_prefer_live is False else ("live" if strict_live else mode)
        )
        self.comparison_mode: ComparisonMode = comparison_mode
        self.strict_live = strict_live
        self.seed = int(seed)
        self.max_retries = max(0, int(max_retries))
        self.per_case_timeout_s = max(1.0, float(per_case_timeout_s))
        self.rate_limit_delay_ms = (
            int(rate_limit_delay_ms)
            if rate_limit_delay_ms is not None
            else (250 if self.mode == "live" else 0)
        )
        random.seed(self.seed)

        self.baseline: FixedBaselinePipeline | None = (
            FixedBaselinePipeline(
                prefer_live=resolved_prefer_live,
                strict_live=strict_live,
                max_retries=self.max_retries,
                timeout_s=self.per_case_timeout_s,
            )
            if comparison_mode in ("end_to_end", "both")
            else None
        )
        self.controlled: FixedControlledPipeline | None = (
            FixedControlledPipeline(
                prefer_live=resolved_prefer_live,
                strict_live=strict_live,
                max_retries=self.max_retries,
                per_case_timeout_s=self.per_case_timeout_s,
            )
            if comparison_mode in ("controlled", "both")
            else None
        )
        self.adaptive = AdaptivePipelineRunner(
            api_base=api_base,
            prefer_live=resolved_prefer_live,
            strict_live=strict_live,
            per_case_timeout_s=self.per_case_timeout_s,
        )

    async def preflight_live_check(self, *, validate_api: bool = True) -> dict[str, Any]:
        """Verify live provider credentials, adapter health, and model reachability."""
        fixed_arm = self.baseline or self.controlled
        strong = fixed_arm.adapter if fixed_arm is not None else None
        strong_spec = strong.describe() if strong is not None else None
        if (
            strong is None
            or strong_spec is None
            or strong_spec.is_mock
            or strong_spec.provider == "mock"
            or not strong.health_check()
        ):
            raise LiveBenchmarkConfigurationError(
                "Live preflight failed: no healthy live baseline model adapter is configured."
            )

        provider = strong_spec.provider
        light_name = "gemini-model-light" if provider == "gemini" else "hf-model-light"
        light = adapter_registry.get(light_name)
        adapters_to_probe = [("stronger", strong)]
        if light is not None and light is not strong and light.health_check():
            adapters_to_probe.append(("lightweight", light))

        probed: list[dict[str, Any]] = []
        if validate_api:
            for tier_label, adapter in adapters_to_probe:
                res = await asyncio.wait_for(
                    adapter.generate(
                        {"prompt": "Reply with OK."},
                        {"model": adapter.name, "max_tokens": 8},
                    ),
                    timeout=min(self.per_case_timeout_s, 20.0),
                )
                meta = res.metadata or {}
                if meta.get("provider_error"):
                    err_msg = redact_secrets(str(res.output or "Live provider probe failed"))
                    action = str(meta.get("corrective_action") or "Verify API credentials and configured model ID.")
                    raise LiveBenchmarkConfigurationError(
                        f"Live preflight probe failed on {tier_label} adapter '{adapter.name}' "
                        f"(model='{res.model}'): {err_msg} Action: {action}"
                    )
                probed.append(
                    {
                        "tier": tier_label,
                        "adapter": adapter.name,
                        "provider": res.provider,
                        "model": res.model,
                        "duration_ms": res.duration_ms,
                    }
                )
        return {"ok": True, "provider": provider, "probed": probed}

    async def _run_arm_and_score(self, arm: Any, case: Any, *, default_model: str) -> dict[str, Any]:
        """Run one pipeline arm on identical case inputs and compute correctness/evidence metrics."""
        case_files = getattr(case, "files", None)
        try:
            arm_output = await arm.run(case.query, case.mode, files=case_files)
        except LiveBenchmarkConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            arm_output = {
                "output": None,
                "error": redact_secrets(str(exc)),
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": False if default_model == "adaptive" else None,
                "provider": "error",
                "model": default_model,
                "execution_mode": "failed",
                "status": "failed",
            }
        return _score_arm_output(case, arm_output)

    async def run_case(self, case) -> dict[str, Any]:
        """Run a single case across configured comparison arms on identical inputs."""
        row: dict[str, Any] = {
            "case_id": case.case_id,
            "category": case.category,
            "query": case.query,
            "mode": case.mode,
            "adaptive_case_id": case.case_id,
        }
        if self.baseline is not None:
            default_b_model = getattr(self.baseline.adapter, "model", "baseline")
            b_res = await self._run_arm_and_score(self.baseline, case, default_model=default_b_model)
            row["baseline_case_id"] = case.case_id
            row["baseline"] = b_res
        if self.controlled is not None:
            default_c_model = getattr(self.controlled.adapter, "model", "controlled_baseline")
            c_res = await self._run_arm_and_score(self.controlled, case, default_model=default_c_model)
            row["controlled_case_id"] = case.case_id
            row["controlled_baseline"] = c_res
            if self.comparison_mode == "controlled":
                row["baseline_case_id"] = case.case_id
                row["baseline"] = c_res

        row["adaptive"] = await self._run_arm_and_score(
            self.adaptive, case, default_model="adaptive"
        )
        return row

    @staticmethod
    def _save_checkpoint(path: str, payload: dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def _format_arm_side(side: dict[str, Any], *, include_retrieval: bool = False) -> dict[str, Any]:
        formatted = {
            "case_id": side.get("case_id"),
            "attempted": bool(side.get("attempted", side.get("status") != "skipped")),
            "correctness": side.get("correctness"),
            "correctness_method": side.get("correctness_method"),
            "arithmetic_semantic_correct": side.get("arithmetic_semantic_correct"),
            "output_preview": side.get("output_preview"),
            "cost_usd": side.get("cost_usd"),
            "cost_basis": side.get("cost_basis"),
            "cost_calculation_method": side.get("cost_calculation_method"),
            "actual_billed_cost_usd": side.get("actual_billed_cost_usd"),
            "actual_billing_verified": bool(side.get("actual_billing_verified", False)),
            "prompt_tokens": side.get("prompt_tokens", 0),
            "completion_tokens": side.get("completion_tokens", 0),
            "cached_tokens": side.get("cached_tokens", 0),
            "reasoning_tokens": side.get("reasoning_tokens", 0),
            "total_tokens": side.get("total_tokens", 0),
            "provider_reported_tokens": side.get("provider_reported_tokens", 0),
            "token_usage_basis": side.get("token_usage_basis", "unavailable"),
            "elapsed_ms": side.get("elapsed_ms"),
            "model_calls": side.get("model_calls"),
            "model_attempts": side.get("model_attempts", side.get("model_calls", 0)),
            "tool_executions": side.get("tool_executions", 0),
            "retrieval_queries": side.get("retrieval_queries", 0),
            "retrieval_attempts": side.get("retrieval_attempts", side.get("retrieval_queries", 0)),
            "retrieved_source_ids": side.get("retrieved_source_ids", []),
            "sources": side.get("sources", []),
            "component_execution_count": int(
                side.get("component_execution_count")
                or len(side.get("component_executions") or [])
            ),
            "component_executions": side.get("component_executions", []),
            "retries": side.get("retries", 0),
            "escalated": side.get("escalated", False),
            "abstained": side.get("abstained", False),
            "budget_violation": side.get("budget_violation", False),
            "components_used": side.get("components_used"),
            "evidence_support": side.get("evidence_support"),
            "relevant_source_hit": side.get("relevant_source_hit"),
            "execution_mode": side.get("execution_mode"),
            "provider": side.get("provider"),
            "model": side.get("model"),
            "http_status": side.get("http_status"),
            "error_category": side.get("error_category"),
            "stop_reason": side.get("stop_reason"),
            "status": side.get("status"),
            "error": side.get("error"),
        }
        if include_retrieval:
            formatted.update(
                {
                    "retrieval_queries": side.get("retrieval_queries", 0),
                    "retrieved_source_ids": side.get("retrieved_source_ids", []),
                    "verification_outcome": side.get("verification_outcome"),
                    "confidence_level": side.get("confidence_level"),
                }
            )
        return formatted

    @classmethod
    def _format_case_comparison(cls, r: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "case_id": r["case_id"],
            "baseline_case_id": r.get("baseline_case_id", r["case_id"]),
            "adaptive_case_id": r.get("adaptive_case_id", r["case_id"]),
            "category": r["category"],
            "query": r["query"],
            "mode": r["mode"],
            "baseline": cls._format_arm_side(
                r["baseline"],
                include_retrieval=bool(r["baseline"].get("baseline_version") == CONTROLLED_BASELINE_VERSION),
            ),
            "adaptive": cls._format_arm_side(r["adaptive"], include_retrieval=True),
        }
        if "controlled_baseline" in r and r["controlled_baseline"] is not None:
            out["controlled_case_id"] = r.get("controlled_case_id", r["case_id"])
            out["controlled_baseline"] = cls._format_arm_side(
                r["controlled_baseline"], include_retrieval=True
            )
        return out

    async def run_dataset(
        self,
        dataset_path: str = DEFAULT_DATASET_PATH,
        output_dir: str | None = None,
        *,
        smoke: bool = False,
        max_cases: int | None = None,
        max_cost_usd: float | None = None,
        checkpoint_path: str | None = None,
        resume_from: str | None = None,
        validate_live_preflight: bool = True,
    ) -> dict[str, Any]:
        """Run the benchmark (full, smoke, or bounded subset) on a dataset."""
        random.seed(self.seed)
        dataset = EvalDataset(dataset_path)
        reconciliation = dataset.reconcile_counts()
        rubric_validation = dataset.validate_rubrics(strict=False)
        reconciliation["rubric_validation"] = rubric_validation
        if rubric_validation["duplicate_case_ids"] or rubric_validation["empty_id_indices"]:
            raise ValueError(
                f"Invalid dataset {dataset.version or dataset_path}: "
                f"duplicates={rubric_validation['duplicate_case_ids']}, "
                f"empty_id_indices={rubric_validation['empty_id_indices']}"
            )

        if self.mode == "live":
            await self.preflight_live_check(validate_api=validate_live_preflight)

        selected_cases = list(dataset.cases)
        if smoke:
            selected_cases = select_smoke_cases(
                selected_cases, max_cases=max_cases if max_cases is not None else 6
            )
        elif max_cases is not None:
            selected_cases = selected_cases[: max(1, int(max_cases))]

        expected_case_ids = [c.case_id for c in selected_cases]
        if len(set(expected_case_ids)) != len(expected_case_ids):
            seen_ds: set[str] = set()
            dup_ds = [cid for cid in expected_case_ids if cid in seen_ds or seen_ds.add(cid)]
            raise ValueError(f"Duplicate case_id(s) in selected dataset: {dup_ds[:10]}")
        selected_id_set = set(expected_case_ids)

        case_results: list[dict[str, Any]] = []
        completed_by_id: dict[str, dict[str, Any]] = {}
        attempted_terminal = {"completed", "timed_out", "failed", "abstained"}

        if resume_from and os.path.exists(resume_from):
            with open(resume_from, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            ckpt_cmp_mode = ckpt.get("comparison_mode")
            if ckpt_cmp_mode and ckpt_cmp_mode != self.comparison_mode:
                raise ValueError(
                    f"Checkpoint comparison_mode='{ckpt_cmp_mode}' conflicts with runner comparison_mode='{self.comparison_mode}'."
                )
            for row in ckpt.get("case_results") or []:
                cid = str(row.get("case_id") or "").strip()
                if not cid or cid not in selected_id_set:
                    continue
                req_arms = ("adaptive", "baseline") + (
                    ("controlled_baseline",) if self.comparison_mode in ("controlled", "both") else ()
                )
                has_req_arms = all(
                    isinstance(row.get(arm_k), dict)
                    and str((row.get(arm_k) or {}).get("status") or "").strip().lower() in attempted_terminal
                    for arm_k in req_arms
                )
                if has_req_arms and cid not in completed_by_id:
                    completed_by_id[cid] = row

        active_checkpoint = checkpoint_path or resume_from

        def _row_cost(row: dict[str, Any]) -> float:
            # In 'controlled' mode row['baseline'] aliases row['controlled_baseline']; never double-count.
            if self.comparison_mode == "controlled":
                arm_keys = ("controlled_baseline", "adaptive")
            elif self.comparison_mode == "both":
                arm_keys = ("baseline", "controlled_baseline", "adaptive")
            else:
                arm_keys = ("baseline", "adaptive")

            total = 0.0
            for arm_key in arm_keys:
                arm = row.get(arm_key)
                if not isinstance(arm, dict):
                    continue
                val = arm.get("cost_usd")
                if isinstance(val, (int, float)):
                    total += float(val)
                else:
                    bc = arm.get("budget_consumption")
                    if isinstance(bc, dict) and isinstance(bc.get("effective_cost_used_usd"), (int, float)):
                        total += float(bc["effective_cost_used_usd"])
                    elif int(arm.get("model_attempts") or arm.get("model_calls") or 0) > 0:
                        total += 0.005 * int(arm.get("model_attempts") or arm.get("model_calls") or 0)
            return total

        cumulative_cost = sum(_row_cost(row) for row in completed_by_id.values())

        stopped_reason = "completed"
        try:
            for idx, case in enumerate(selected_cases):
                if case.case_id in completed_by_id:
                    case_results.append(completed_by_id[case.case_id])
                    continue

                if max_cost_usd is not None and cumulative_cost >= float(max_cost_usd):
                    stopped_reason = "benchmark_cost_limit_reached"
                    break

                result = await self.run_case(case)
                case_results.append(result)
                completed_by_id[case.case_id] = result
                cumulative_cost += _row_cost(result)

                if active_checkpoint:
                    self._save_checkpoint(
                        active_checkpoint,
                        {
                            "benchmark_mode": self.mode,
                            "comparison_mode": self.comparison_mode,
                            "dataset_path": dataset_path,
                            "dataset_version": dataset.version or "unknown",
                            "seed": self.seed,
                            "case_results": list(completed_by_id.values()),
                        },
                    )

                if self.rate_limit_delay_ms > 0 and idx < len(selected_cases) - 1:
                    await asyncio.sleep(self.rate_limit_delay_ms / 1000.0)
        except KeyboardInterrupt:
            stopped_reason = "interrupted_by_user"

        def _skipped_arm_result(case_obj: Any, reason: str, arm_name: str) -> dict[str, Any]:
            raw_skip = {
                "output": None,
                "error": None,
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "cost_calculation_method": "not_attempted_skipped",
                "actual_billed_cost_usd": None,
                "actual_billing_verified": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "provider_reported_tokens": 0,
                "token_usage_basis": "unavailable",
                "retrieval_queries": 0,
                "retrieval_attempts": 0,
                "retrieved_source_ids": [],
                "sources": [],
                "model_calls": 0,
                "model_attempts": 0,
                "live_model_calls": 0,
                "simulated_model_calls": 0,
                "tool_executions": 0,
                "retries": 0,
                "components_used": [],
                "component_executions": [],
                "component_execution_count": 0,
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "stop_reason": reason,
                "skip_reason": reason,
                "provider": "none",
                "model": arm_name,
                "execution_mode": "skipped",
                "status": "skipped",
                "attempted": False,
            }
            return _score_arm_output(case_obj, raw_skip)

        executed_ids = {r["case_id"] for r in case_results}
        if len(executed_ids) < len(selected_cases):
            for case in selected_cases:
                if case.case_id in executed_ids:
                    continue
                skip_row: dict[str, Any] = {
                    "case_id": case.case_id,
                    "category": case.category,
                    "query": case.query,
                    "mode": case.mode,
                    "adaptive_case_id": case.case_id,
                }
                if self.baseline is not None:
                    b_sk = _skipped_arm_result(case, stopped_reason, "baseline")
                    skip_row["baseline_case_id"] = case.case_id
                    skip_row["baseline"] = b_sk
                if self.controlled is not None:
                    c_sk = _skipped_arm_result(case, stopped_reason, "controlled_baseline")
                    skip_row["controlled_case_id"] = case.case_id
                    skip_row["controlled_baseline"] = c_sk
                    if self.comparison_mode == "controlled":
                        skip_row["baseline_case_id"] = case.case_id
                        skip_row["baseline"] = c_sk
                skip_row["adaptive"] = _skipped_arm_result(case, stopped_reason, "adaptive")
                case_results.append(skip_row)

        baseline_results = [r["baseline"] for r in case_results]
        controlled_results = (
            [r["controlled_baseline"] for r in case_results]
            if self.comparison_mode == "both"
            else None
        )
        adaptive_results = [r["adaptive"] for r in case_results]
        case_comparisons = [self._format_case_comparison(r) for r in case_results]

        attempted_cases = sum(1 for r in adaptive_results if r.get("status") not in ("skipped", None))
        completed_cases = sum(1 for r in adaptive_results if r.get("status") == "completed")

        from api.app.optimizer import DEFAULT_REPORTS_DIR, POLICY_CANDIDATES, get_active_policy_id

        active_pid = get_active_policy_id()
        active_pol = POLICY_CANDIDATES.get(active_pid)
        policy_ver = active_pol.version if active_pol else active_pid

        fixed_arm = self.baseline or self.controlled
        fixed_adapter = fixed_arm.adapter if fixed_arm is not None else None
        fixed_spec = fixed_adapter.describe() if fixed_adapter is not None else None
        fixed_model_id = (
            getattr(fixed_adapter, "model", None)
            or (fixed_spec.model if fixed_spec else None)
            or (fixed_adapter.name if fixed_adapter else "unknown")
        )
        fixed_provider_id = fixed_spec.provider if fixed_spec else "mock"

        adaptive_meta = {
            "policy_version": f"{active_pid} ({policy_ver})",
            "components": ["calculator", "vector-retrieval", "multimodal-processor", "model-tiers", "verifier"],
            "tool_access": "calculator (AST math), vector-retrieval (ChromaDB corpus + uploads), multimodal-processor, verifier",
            "retrieval_access": "ChromaDB + all-MiniLM-L6-v2 persistent store",
            "retry_policy": "per-node retry backoff + bounded recovery/escalation controller",
        }
        audit_notes = (
            "Arithmetic strict accuracy enforces single numeric token output (0-LLM calculator matches exact float; "
            "live LLM prose math is reported separately under arithmetic_semantic_accuracy). "
            "Evidence support credits baseline on user-attached inline files when cited/used, while corpus-only RAG cases "
            "remain unsupported on unassisted baseline due to architectural absence of external retrieval."
        )
        end_to_end_fairness = {
            "comparison_scope": "End-to-end complete-system comparison (NOT an isolated measurement of adaptive model routing alone).",
            "baseline": {
                "version": BASELINE_VERSION,
                "provider": fixed_provider_id,
                "model": fixed_model_id,
                "tool_access": "none (receives user-attached inline file passages identically to adaptive)",
                "retrieval_access": "none (no external ChromaDB corpus retrieval)",
                "prompt_policy": "direct user query + optional attached-file context",
                "retry_policy": f"up to {self.max_retries} bounded exponential-backoff retries on retryable HTTP 429/5xx/timeouts",
            },
            "adaptive": adaptive_meta,
            "capability_differences": {
                "model_selection": f"Fixed stronger model ({fixed_model_id}) vs. dynamic routing across lightweight/stronger tiers.",
                "calculator_access": "None in unassisted baseline vs. deterministic AST calculator in adaptive.",
                "retrieval_access": "Inline uploaded files only in unassisted baseline vs. persistent ChromaDB corpus + uploads in adaptive.",
                "verification_and_recovery": "None in unassisted baseline vs. independent verifier + bounded recovery/escalation in adaptive.",
                "tools": "0 tool executions in baseline vs. registered calculator/vector-retrieval/multimodal/verifier tools in adaptive.",
            },
            "audit_notes": audit_notes,
        }
        controlled_fairness = {
            "comparison_scope": (
                "Controlled routing comparison: fixed stronger model + shared ChromaDB vector retrieval + shared uploaded-doc "
                "ingestion + shared BoundedExecutor constraints vs. full adaptive routing (same case IDs & scoring rules)."
            ),
            "baseline": {
                "version": CONTROLLED_BASELINE_VERSION,
                "provider": fixed_provider_id,
                "model": fixed_model_id,
                "tool_access": "vector-retrieval (same ChromaDB corpus + uploaded docs; fixed 2-node DAG, NO adaptive planner, NO model switching)",
                "retrieval_access": "ChromaDB + all-MiniLM-L6-v2 persistent store (unified query)",
                "prompt_policy": "fixed retrieval -> shared solver system instruction + retrieved passages",
                "retry_policy": f"up to {min(2, self.max_retries)} bounded node retries on retryable HTTP/transport errors; adaptive escalation disabled",
            },
            "adaptive": adaptive_meta,
            "unavoidable_differences": [
                "Deterministic AST calculator offloading requires EnhancedAnalyzer/planner; NeuroRoute model adapters do not implement multi-turn LLM function-calling tool loops.",
                "Independent verifier node and bounded recovery/escalation controller are part of the adaptive loop and disabled in the fixed controlled arm.",
                "Adaptive issues parallel logs+docs ChromaDB queries on technical_diagnosis, whereas the fixed controlled arm runs one unified ChromaDB query per case.",
            ],
            "audit_notes": audit_notes,
        }

        primary_version = (
            CONTROLLED_BASELINE_VERSION if self.comparison_mode == "controlled" else BASELINE_VERSION
        )
        primary_fairness = (
            controlled_fairness if self.comparison_mode == "controlled" else end_to_end_fairness
        )

        report = generate_report(
            dataset_version=dataset.version or "unknown",
            baseline_results=baseline_results,
            adaptive_results=adaptive_results,
            output_dir=output_dir or DEFAULT_REPORTS_DIR,
            case_comparisons=case_comparisons,
            policy_version=f"{active_pid} ({policy_ver})",
            baseline_version=primary_version,
            dataset_reconciliation=reconciliation,
            seed=self.seed,
            benchmark_mode=self.mode,
            attempted_cases=attempted_cases,
            completed_cases=completed_cases,
            stopped_reason=stopped_reason,
            fairness_disclosure=primary_fairness,
            comparison_mode=self.comparison_mode,
            controlled_results=controlled_results,
            controlled_version=CONTROLLED_BASELINE_VERSION,
            controlled_fairness_disclosure=controlled_fairness,
            expected_case_ids=expected_case_ids,
            budget_policy={
                "benchmark_max_cost_usd": max_cost_usd,
                "per_run_default_max_cost_usd": 1.0,
                "per_run_default_max_model_calls": 5,
                "per_case_timeout_s": self.per_case_timeout_s,
            },
        )

        return {
            "report_id": report["report_id"],
            "benchmark_mode": report["benchmark_mode"],
            "comparison_mode": report["comparison_mode"],
            "comparison_type": report["comparison_type"],
            "comparison_label": report["comparison_label"],
            "is_isolated_routing_measurement": report["is_isolated_routing_measurement"],
            "dataset_version": report["dataset_version"],
            "dataset_case_count": report["dataset_case_count"],
            "selected_cases": len(selected_cases),
            "attempted_cases": report["attempted_cases"],
            "completed_cases": report["completed_cases"],
            "skipped_cases": len(selected_cases) - report["attempted_cases"],
            "stopped_reason": report["stopped_reason"],
            "is_incomplete_run": report["is_incomplete_run"],
            "incomplete_run_warning": report["incomplete_run_warning"],
            "model_ids": report["model_ids"],
            "case_reconciliation": report["case_reconciliation"],
            "dataset_reconciliation": report["dataset_reconciliation"],
            "seed": report["seed"],
            "baseline_version": report["baseline_version"],
            "policy_version": report["policy_version"],
            "evaluator_version": report["evaluator_version"],
            "budget_policy": report["budget_policy"],
            "fairness_disclosure": report["fairness_disclosure"],
            "baseline_config": report["baseline_config"],
            "adaptive_config": report["adaptive_config"],
            "live_comparison_status": report["live_comparison_status"],
            "cost_calculation_method": report["cost_calculation_method"],
            "total_cases": len(case_results),
            "execution_mode_summary": report["execution_mode_summary"],
            "evaluation_methodology": report["evaluation_methodology"],
            "baseline_summary": report["baseline"],
            "adaptive_summary": report["adaptive"],
            "category_breakdown": report["category_breakdown"],
            "comparison": report["comparison"],
            **({"end_to_end_comparison": report["end_to_end_comparison"]} if "end_to_end_comparison" in report else {}),
            **({"controlled_routing_comparison": report["controlled_routing_comparison"]} if "controlled_routing_comparison" in report else {}),
            "adaptive_worse_cases": report["adaptive_worse_cases"],
            "cases": case_comparisons,
            "json_path": report["json_path"],
            "markdown_path": report["markdown_path"],
        }


def run_benchmark_sync(
    api_base: str = "http://localhost:8000",
    dataset_path: str = DEFAULT_DATASET_PATH,
    output_dir: str | None = None,
    seed: int = 42,
    prefer_live: bool | None = None,
    *,
    mode: BenchmarkMode = "auto",
    comparison_mode: ComparisonMode = "end_to_end",
    smoke: bool = False,
    max_cases: int | None = None,
    max_cost_usd: float | None = None,
    per_case_timeout_s: float = 45.0,
    max_retries: int = 2,
    rate_limit_delay_ms: int | None = None,
    checkpoint_path: str | None = None,
    resume_from: str | None = None,
    validate_live_preflight: bool = True,
) -> dict[str, Any]:
    """Synchronous wrapper for the benchmark runner."""
    runner = BenchmarkRunner(
        api_base=api_base,
        prefer_live=prefer_live,
        seed=seed,
        mode=mode,
        comparison_mode=comparison_mode,
        max_retries=max_retries,
        per_case_timeout_s=per_case_timeout_s,
        rate_limit_delay_ms=rate_limit_delay_ms,
    )
    return asyncio.run(
        runner.run_dataset(
            dataset_path=dataset_path,
            output_dir=output_dir,
            smoke=smoke,
            max_cases=max_cases,
            max_cost_usd=max_cost_usd,
            checkpoint_path=checkpoint_path,
            resume_from=resume_from,
            validate_live_preflight=validate_live_preflight,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroRoute fixed-baseline vs adaptive benchmark.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH, help="Path to JSONL benchmark dataset.")
    parser.add_argument("--output-dir", default=None, help="Output directory for JSON and Markdown reports.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for local evaluation ordering/sampling.")
    parser.add_argument(
        "--mode",
        choices=("auto", "mock", "live"),
        default="auto",
        help="Execution mode: 'mock' (offline simulated/deterministic), 'live' (strict real provider APIs, no mock fallback), or 'auto'.",
    )
    parser.add_argument(
        "--comparison",
        choices=("end_to_end", "controlled", "both"),
        default="end_to_end",
        help="Comparison design: 'end_to_end' (unassisted baseline vs adaptive), 'controlled' (fixed stronger + vector retrieval vs adaptive), or 'both'.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Shortcut for --mode live (strict live provider execution, fails if credentials unavailable).",
    )
    parser.add_argument(
        "--mock-only",
        action="store_true",
        help="Shortcut for --mode mock (force simulated/deterministic offline execution).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small stratified smoke subset (default 6 cases) before running the full 104-case suite.",
    )
    parser.add_argument("--max-cases", type=int, default=None, help="Maximum number of cases to evaluate.")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Cumulative USD cost cap for stopping early.")
    parser.add_argument("--per-case-timeout-s", type=float, default=45.0, help="Timeout per pipeline execution (seconds).")
    parser.add_argument("--max-retries", type=int, default=2, help="Bounded retries on transient provider errors (429/5xx/timeouts).")
    parser.add_argument("--delay-ms", type=int, default=None, help="Delay between live cases in ms (default 250ms in live mode).")
    parser.add_argument("--checkpoint", default=None, help="Path to write incremental per-case JSON checkpoint.")
    parser.add_argument("--resume", default=None, help="Resume from an existing checkpoint JSON file.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip initial live-provider ping probe (still enforces strict live config).")
    args = parser.parse_args()

    resolved_mode: BenchmarkMode = args.mode
    if args.live and args.mock_only:
        parser.error("Cannot specify both --live and --mock-only.")
    if args.live:
        resolved_mode = "live"
    elif args.mock_only:
        resolved_mode = "mock"

    try:
        result = run_benchmark_sync(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            seed=args.seed,
            mode=resolved_mode,
            comparison_mode=args.comparison,
            smoke=args.smoke,
            max_cases=args.max_cases,
            max_cost_usd=args.max_cost_usd,
            per_case_timeout_s=args.per_case_timeout_s,
            max_retries=args.max_retries,
            rate_limit_delay_ms=args.delay_ms,
            checkpoint_path=args.checkpoint,
            resume_from=args.resume,
            validate_live_preflight=not args.skip_preflight,
        )
    except LiveBenchmarkConfigurationError as exc:
        print(f"ERROR (live benchmark preflight): {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    b = result["baseline_summary"]
    a = result["adaptive_summary"]
    print(f"Report ID: {result['report_id']} (mode={result['benchmark_mode']}, comparison={result['comparison_mode']})")
    print(
        f"Dataset: v{result['dataset_version']} "
        f"(attempted={result['attempted_cases']}, completed={result['completed_cases']}, stopped={result['stopped_reason']}, seed={result['seed']})"
    )
    print(f"Live comparison status: {result['live_comparison_status']}")
    b_cost = f"${b['total_cost_usd']:.4f}" if b.get("total_cost_usd") is not None else "N/A"
    a_cost = f"${a['total_cost_usd']:.4f}" if a.get("total_cost_usd") is not None else "N/A"
    b_ms = f"{b['mean_latency_ms']:.1f}" if b.get("mean_latency_ms") is not None else "N/A"
    a_ms = f"{a['mean_latency_ms']:.1f}" if a.get("mean_latency_ms") is not None else "N/A"
    print(f"Baseline: acc={b['accuracy']:.1%}, mean_ms={b_ms}, total_cost={b_cost}")
    if isinstance(result.get("controlled_routing_comparison"), dict) and result["comparison_mode"] == "both":
        cb = result["controlled_routing_comparison"]["baseline"]
        cb_ms = f"{cb['mean_latency_ms']:.1f}" if cb.get("mean_latency_ms") is not None else "N/A"
        print(f"Controlled Baseline: acc={cb['accuracy']:.1%}, mean_ms={cb_ms}")
    print(f"Adaptive: acc={a['accuracy']:.1%}, mean_ms={a_ms}, total_cost={a_cost}")
    print(f"JSON: {result['json_path']}")
    print(f"Markdown: {result['markdown_path']}")


if __name__ == "__main__":
    main()

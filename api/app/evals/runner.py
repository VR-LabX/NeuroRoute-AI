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
from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalCase, EvalDataset
from api.app.evals.metrics import compute_case_result
from api.app.evals.report import generate_report

BenchmarkMode = Literal["auto", "mock", "live"]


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


class BenchmarkRunner:
    """Runs baseline and adaptive pipelines on the same dataset."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000",
        prefer_live: bool | None = None,
        seed: int = 42,
        *,
        mode: BenchmarkMode = "auto",
        max_retries: int = 2,
        per_case_timeout_s: float = 45.0,
        rate_limit_delay_ms: int | None = None,
    ) -> None:
        if mode not in ("auto", "mock", "live"):
            raise ValueError(f"Unsupported benchmark mode '{mode}'. Expected 'auto', 'mock', or 'live'.")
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

        self.baseline = FixedBaselinePipeline(
            prefer_live=resolved_prefer_live,
            strict_live=strict_live,
            max_retries=self.max_retries,
            timeout_s=self.per_case_timeout_s,
        )
        self.adaptive = AdaptivePipelineRunner(
            api_base=api_base,
            prefer_live=resolved_prefer_live,
            strict_live=strict_live,
            per_case_timeout_s=self.per_case_timeout_s,
        )

    async def preflight_live_check(self, *, validate_api: bool = True) -> dict[str, Any]:
        """Verify live provider credentials, adapter health, and model reachability."""
        strong = self.baseline.adapter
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

    async def run_case(self, case) -> dict[str, Any]:
        """Run a single case through both pipelines on identical inputs (no label leakage)."""
        case_files = getattr(case, "files", None)
        try:
            baseline_output = await self.baseline.run(case.query, case.mode, files=case_files)
        except LiveBenchmarkConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            baseline_output = {
                "output": None,
                "error": redact_secrets(str(exc)),
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "provider": "error",
                "model": getattr(self.baseline.adapter, "model", "baseline"),
                "execution_mode": "failed",
                "status": "failed",
            }
        case_aliases = getattr(case, "expected_aliases", None)
        case_sources = getattr(case, "expected_sources", None)
        baseline_metrics = compute_case_result(
            case.category,
            case.expected_answer,
            baseline_output,
            expected_aliases=case_aliases,
            expected_sources=case_sources,
        )

        try:
            adaptive_output = await self.adaptive.run(
                case.query, case.mode, files=case_files
            )
        except LiveBenchmarkConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            adaptive_output = {
                "output": None,
                "error": redact_secrets(str(exc)),
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": False,
                "provider": "error",
                "model": "adaptive",
                "execution_mode": "failed",
                "status": "failed",
            }
        adaptive_metrics = compute_case_result(
            case.category,
            case.expected_answer,
            adaptive_output,
            expected_aliases=case_aliases,
            expected_sources=case_sources,
        )

        return {
            "case_id": case.case_id,
            "baseline_case_id": case.case_id,
            "adaptive_case_id": case.case_id,
            "category": case.category,
            "query": case.query,
            "mode": case.mode,
            "baseline": {**baseline_output, **baseline_metrics, "case_id": case.case_id},
            "adaptive": {**adaptive_output, **adaptive_metrics, "case_id": case.case_id},
        }

    @staticmethod
    def _save_checkpoint(path: str, payload: dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def _format_case_comparison(r: dict[str, Any]) -> dict[str, Any]:
        b = r["baseline"]
        a = r["adaptive"]
        return {
            "case_id": r["case_id"],
            "baseline_case_id": r["baseline_case_id"],
            "adaptive_case_id": r["adaptive_case_id"],
            "category": r["category"],
            "query": r["query"],
            "mode": r["mode"],
            "baseline": {
                "case_id": b.get("case_id"),
                "correctness": b.get("correctness"),
                "correctness_method": b.get("correctness_method"),
                "arithmetic_semantic_correct": b.get("arithmetic_semantic_correct"),
                "output_preview": b.get("output_preview"),
                "cost_usd": b.get("cost_usd"),
                "cost_basis": b.get("cost_basis"),
                "cost_calculation_method": b.get("cost_calculation_method"),
                "prompt_tokens": b.get("prompt_tokens", 0),
                "completion_tokens": b.get("completion_tokens", 0),
                "total_tokens": b.get("total_tokens", 0),
                "provider_reported_tokens": b.get("provider_reported_tokens", 0),
                "token_usage_basis": b.get("token_usage_basis", "unavailable"),
                "elapsed_ms": b.get("elapsed_ms"),
                "model_calls": b.get("model_calls"),
                "tool_executions": b.get("tool_executions", 0),
                "retries": b.get("retries", 0),
                "escalated": b.get("escalated", False),
                "abstained": b.get("abstained", False),
                "budget_violation": b.get("budget_violation", False),
                "components_used": b.get("components_used"),
                "evidence_support": b.get("evidence_support"),
                "relevant_source_hit": b.get("relevant_source_hit"),
                "execution_mode": b.get("execution_mode"),
                "provider": b.get("provider"),
                "model": b.get("model"),
                "http_status": b.get("http_status"),
                "error_category": b.get("error_category"),
                "stop_reason": b.get("stop_reason"),
                "status": b.get("status"),
                "error": b.get("error"),
            },
            "adaptive": {
                "case_id": a.get("case_id"),
                "correctness": a.get("correctness"),
                "correctness_method": a.get("correctness_method"),
                "arithmetic_semantic_correct": a.get("arithmetic_semantic_correct"),
                "output_preview": a.get("output_preview"),
                "cost_usd": a.get("cost_usd"),
                "cost_basis": a.get("cost_basis"),
                "cost_calculation_method": a.get("cost_calculation_method"),
                "prompt_tokens": a.get("prompt_tokens", 0),
                "completion_tokens": a.get("completion_tokens", 0),
                "total_tokens": a.get("total_tokens", 0),
                "provider_reported_tokens": a.get("provider_reported_tokens", 0),
                "token_usage_basis": a.get("token_usage_basis", "unavailable"),
                "retrieval_queries": a.get("retrieval_queries", 0),
                "retrieved_source_ids": a.get("retrieved_source_ids", []),
                "elapsed_ms": a.get("elapsed_ms"),
                "model_calls": a.get("model_calls"),
                "tool_executions": a.get("tool_executions", 0),
                "escalated": a.get("escalated", False),
                "abstained": a.get("abstained", False),
                "budget_violation": a.get("budget_violation", False),
                "verification_outcome": a.get("verification_outcome"),
                "stop_reason": a.get("stop_reason"),
                "components_used": a.get("components_used"),
                "evidence_support": a.get("evidence_support"),
                "relevant_source_hit": a.get("relevant_source_hit"),
                "confidence_level": a.get("confidence_level"),
                "execution_mode": a.get("execution_mode"),
                "provider": a.get("provider"),
                "model": a.get("model"),
                "http_status": a.get("http_status"),
                "error_category": a.get("error_category"),
                "retries": a.get("retries", 0),
                "status": a.get("status"),
                "error": a.get("error"),
            },
        }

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

        if self.mode == "live":
            await self.preflight_live_check(validate_api=validate_live_preflight)

        selected_cases = list(dataset.cases)
        if smoke:
            selected_cases = select_smoke_cases(
                selected_cases, max_cases=max_cases if max_cases is not None else 6
            )
        elif max_cases is not None:
            selected_cases = selected_cases[: max(1, int(max_cases))]

        attempted_cases = len(selected_cases)
        case_results: list[dict[str, Any]] = []
        completed_by_id: dict[str, dict[str, Any]] = {}

        if resume_from and os.path.exists(resume_from):
            with open(resume_from, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            for row in ckpt.get("case_results") or []:
                cid = row.get("case_id")
                if cid:
                    completed_by_id[str(cid)] = row

        active_checkpoint = checkpoint_path or resume_from
        cumulative_cost = 0.0
        for row in completed_by_id.values():
            bc = (row.get("baseline") or {}).get("cost_usd")
            ac = (row.get("adaptive") or {}).get("cost_usd")
            if isinstance(bc, (int, float)):
                cumulative_cost += float(bc)
            if isinstance(ac, (int, float)):
                cumulative_cost += float(ac)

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

                bc = (result.get("baseline") or {}).get("cost_usd")
                ac = (result.get("adaptive") or {}).get("cost_usd")
                if isinstance(bc, (int, float)):
                    cumulative_cost += float(bc)
                if isinstance(ac, (int, float)):
                    cumulative_cost += float(ac)

                if active_checkpoint:
                    self._save_checkpoint(
                        active_checkpoint,
                        {
                            "benchmark_mode": self.mode,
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

        baseline_results = [r["baseline"] for r in case_results]
        adaptive_results = [r["adaptive"] for r in case_results]
        case_comparisons = [self._format_case_comparison(r) for r in case_results]

        from api.app.optimizer import DEFAULT_REPORTS_DIR, POLICY_CANDIDATES, get_active_policy_id

        active_pid = get_active_policy_id()
        active_pol = POLICY_CANDIDATES.get(active_pid)
        policy_ver = active_pol.version if active_pol else active_pid

        baseline_spec = self.baseline.adapter.describe() if self.baseline.adapter is not None else None
        baseline_model_id = (
            getattr(self.baseline.adapter, "model", None)
            or (baseline_spec.model if baseline_spec else None)
            or self.baseline.adapter.name
        )
        baseline_provider_id = baseline_spec.provider if baseline_spec else "mock"
        fairness_disclosure = {
            "baseline": {
                "version": BASELINE_VERSION,
                "provider": baseline_provider_id,
                "model": baseline_model_id,
                "tool_access": "none (receives user-attached inline file passages identically to adaptive)",
                "retrieval_access": "none (no external ChromaDB corpus retrieval)",
                "prompt_policy": "direct user query + optional attached-file context",
                "retry_policy": f"up to {self.max_retries} bounded exponential-backoff retries on retryable HTTP 429/5xx/timeouts",
            },
            "adaptive": {
                "policy_version": f"{active_pid} ({policy_ver})",
                "components": ["calculator", "vector-retrieval", "multimodal-processor", "model-tiers", "verifier"],
                "tool_access": "calculator (AST math), vector-retrieval (ChromaDB corpus + uploads), multimodal-processor, verifier",
                "retrieval_access": "ChromaDB + all-MiniLM-L6-v2 persistent store",
                "retry_policy": "per-node retry backoff + bounded recovery/escalation controller",
            },
            "audit_notes": (
                "Arithmetic strict accuracy enforces single numeric token output (0-LLM calculator matches exact float; "
                "live LLM prose math is reported separately under arithmetic_semantic_accuracy). "
                "Evidence support credits baseline on user-attached inline files when cited/used, while corpus-only RAG cases "
                "remain unsupported on baseline due to architectural absence of external retrieval."
            ),
        }

        report = generate_report(
            dataset_version=dataset.version or "unknown",
            baseline_results=baseline_results,
            adaptive_results=adaptive_results,
            output_dir=output_dir or DEFAULT_REPORTS_DIR,
            case_comparisons=case_comparisons,
            policy_version=f"{active_pid} ({policy_ver})",
            baseline_version=BASELINE_VERSION,
            dataset_reconciliation=reconciliation,
            seed=self.seed,
            benchmark_mode=self.mode,
            attempted_cases=attempted_cases,
            completed_cases=len(case_results),
            stopped_reason=stopped_reason,
            fairness_disclosure=fairness_disclosure,
        )

        return {
            "report_id": report["report_id"],
            "benchmark_mode": report["benchmark_mode"],
            "dataset_version": report["dataset_version"],
            "dataset_case_count": report["dataset_case_count"],
            "attempted_cases": report["attempted_cases"],
            "completed_cases": report["completed_cases"],
            "stopped_reason": report["stopped_reason"],
            "dataset_reconciliation": report["dataset_reconciliation"],
            "seed": report["seed"],
            "baseline_version": report["baseline_version"],
            "policy_version": report["policy_version"],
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
    print(f"Report ID: {result['report_id']} (mode={result['benchmark_mode']})")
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
    print(f"Adaptive: acc={a['accuracy']:.1%}, mean_ms={a_ms}, total_cost={a_cost}")
    print(f"JSON: {result['json_path']}")
    print(f"Markdown: {result['markdown_path']}")


if __name__ == "__main__":
    main()

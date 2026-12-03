"""Benchmark runner for NeuroRoute.

Runs both baseline and adaptive pipelines on the same dataset cases,
computes metrics, and generates a comparison report.
"""

from __future__ import annotations

import asyncio
from typing import Any

from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.multimodal import MultimodalAdapter
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter
from api.app.adapters.verifier import VerifierAdapter

MockModelAdapter()
StrongerMockModelAdapter()
RetrievalAdapter()
VerifierAdapter()
MultimodalAdapter()

from api.app.evals.adaptive import AdaptivePipelineRunner
from api.app.evals.baseline import FixedBaselinePipeline
from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalDataset
from api.app.evals.metrics import compute_case_result
from api.app.evals.report import generate_report


class BenchmarkRunner:
    """Runs baseline and adaptive pipelines on the same dataset."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000",
        prefer_live: bool | None = None,
    ) -> None:
        self.api_base = api_base
        self.baseline = FixedBaselinePipeline(prefer_live=prefer_live)
        self.adaptive = AdaptivePipelineRunner(api_base=api_base)

    async def run_case(self, case) -> dict[str, Any]:
        """Run a single case through both pipelines on identical inputs (no label leakage)."""
        case_files = getattr(case, "files", None)
        try:
            baseline_output = await self.baseline.run(case.query, case.mode, files=case_files)
        except Exception as exc:  # noqa: BLE001
            baseline_output = {
                "output": None,
                "error": str(exc),
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": None,
                "provider": "error",
                "execution_mode": "failed",
                "status": "failed",
            }
        case_aliases = getattr(case, "expected_aliases", None)
        baseline_metrics = compute_case_result(
            case.category, case.expected_answer, baseline_output, expected_aliases=case_aliases
        )

        try:
            adaptive_output = await self.adaptive.run(
                case.query, case.mode, files=case_files
            )
        except Exception as exc:  # noqa: BLE001
            adaptive_output = {
                "output": None,
                "error": str(exc),
                "elapsed_ms": None,
                "cost_usd": None,
                "cost_basis": "unavailable",
                "model_calls": 0,
                "components_used": [],
                "escalated": False,
                "abstained": False,
                "verification_passed": False,
                "provider": "error",
                "execution_mode": "failed",
                "status": "failed",
            }
        adaptive_metrics = compute_case_result(
            case.category, case.expected_answer, adaptive_output, expected_aliases=case_aliases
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

    async def run_dataset(
        self,
        dataset_path: str = DEFAULT_DATASET_PATH,
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        """Run the full benchmark on a dataset."""
        dataset = EvalDataset(dataset_path)

        case_results = []
        for case in dataset:
            result = await self.run_case(case)
            case_results.append(result)

        baseline_results = [r["baseline"] for r in case_results]
        adaptive_results = [r["adaptive"] for r in case_results]

        case_comparisons = [
            {
                "case_id": r["case_id"],
                "baseline_case_id": r["baseline_case_id"],
                "adaptive_case_id": r["adaptive_case_id"],
                "category": r["category"],
                "query": r["query"],
                "mode": r["mode"],
                "baseline": {
                    "case_id": r["baseline"].get("case_id"),
                    "correctness": r["baseline"].get("correctness"),
                    "correctness_method": r["baseline"].get("correctness_method"),
                    "cost_usd": r["baseline"].get("cost_usd"),
                    "cost_basis": r["baseline"].get("cost_basis"),
                    "elapsed_ms": r["baseline"].get("elapsed_ms"),
                    "model_calls": r["baseline"].get("model_calls"),
                    "tool_executions": r["baseline"].get("tool_executions", 0),
                    "escalated": r["baseline"].get("escalated", False),
                    "abstained": r["baseline"].get("abstained", False),
                    "components_used": r["baseline"].get("components_used"),
                    "evidence_support": r["baseline"].get("evidence_support"),
                    "execution_mode": r["baseline"].get("execution_mode"),
                    "provider": r["baseline"].get("provider"),
                    "status": r["baseline"].get("status"),
                    "error": r["baseline"].get("error"),
                },
                "adaptive": {
                    "case_id": r["adaptive"].get("case_id"),
                    "correctness": r["adaptive"].get("correctness"),
                    "correctness_method": r["adaptive"].get("correctness_method"),
                    "cost_usd": r["adaptive"].get("cost_usd"),
                    "cost_basis": r["adaptive"].get("cost_basis"),
                    "elapsed_ms": r["adaptive"].get("elapsed_ms"),
                    "model_calls": r["adaptive"].get("model_calls"),
                    "tool_executions": r["adaptive"].get("tool_executions", 0),
                    "escalated": r["adaptive"].get("escalated", False),
                    "abstained": r["adaptive"].get("abstained", False),
                    "verification_outcome": r["adaptive"].get("verification_outcome"),
                    "stop_reason": r["adaptive"].get("stop_reason"),
                    "components_used": r["adaptive"].get("components_used"),
                    "evidence_support": r["adaptive"].get("evidence_support"),
                    "confidence_level": r["adaptive"].get("confidence_level"),
                    "execution_mode": r["adaptive"].get("execution_mode"),
                    "provider": r["adaptive"].get("provider"),
                    "retries": r["adaptive"].get("retries", 0),
                    "status": r["adaptive"].get("status"),
                    "error": r["adaptive"].get("error"),
                },
            }
            for r in case_results
        ]

        from api.app.evals.baseline import BASELINE_VERSION
        from api.app.optimizer import DEFAULT_REPORTS_DIR, POLICY_CANDIDATES, get_active_policy_id

        active_pid = get_active_policy_id()
        active_pol = POLICY_CANDIDATES.get(active_pid)
        policy_ver = active_pol.version if active_pol else active_pid

        report = generate_report(
            dataset_version=dataset.version or "unknown",
            baseline_results=baseline_results,
            adaptive_results=adaptive_results,
            output_dir=output_dir or DEFAULT_REPORTS_DIR,
            case_comparisons=case_comparisons,
            policy_version=f"{active_pid} ({policy_ver})",
            baseline_version=BASELINE_VERSION,
        )

        return {
            "report_id": report["report_id"],
            "dataset_version": report["dataset_version"],
            "baseline_version": report["baseline_version"],
            "policy_version": report["policy_version"],
            "total_cases": len(case_results),
            "execution_mode_summary": report["execution_mode_summary"],
            "evaluation_methodology": report["evaluation_methodology"],
            "baseline_summary": report["baseline"],
            "adaptive_summary": report["adaptive"],
            "comparison": report["comparison"],
            "cases": case_comparisons,
            "json_path": report["json_path"],
            "markdown_path": report["markdown_path"],
        }


def run_benchmark_sync(
    api_base: str = "http://localhost:8000",
    dataset_path: str = DEFAULT_DATASET_PATH,
) -> dict[str, Any]:
    """Synchronous wrapper for the benchmark runner."""
    runner = BenchmarkRunner(api_base=api_base)
    return asyncio.run(runner.run_dataset(dataset_path))

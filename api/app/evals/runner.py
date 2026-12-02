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

    def __init__(self, api_base: str = "http://localhost:8000") -> None:
        self.api_base = api_base
        self.baseline = FixedBaselinePipeline()
        self.adaptive = AdaptivePipelineRunner(api_base=api_base)

    async def run_case(self, case) -> dict[str, Any]:
        """Run a single case through both pipelines."""
        baseline_output = await self.baseline.run(case.query, case.mode)
        baseline_metrics = compute_case_result(
            case.category, case.expected_answer, baseline_output
        )

        adaptive_output = await self.adaptive.run(
            case.query, case.mode, files=getattr(case, "files", None)
        )
        adaptive_metrics = compute_case_result(
            case.category, case.expected_answer, adaptive_output
        )

        return {
            "case_id": case.case_id,
            "category": case.category,
            "query": case.query,
            "mode": case.mode,
            "baseline": {**baseline_output, **baseline_metrics},
            "adaptive": {**adaptive_output, **adaptive_metrics},
        }

    async def run_dataset(self, dataset_path: str = DEFAULT_DATASET_PATH) -> dict[str, Any]:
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
                "category": r["category"],
                "query": r["query"],
                "mode": r["mode"],
                "baseline": {
                    "correctness": r["baseline"].get("correctness"),
                    "cost_usd": r["baseline"].get("cost_usd"),
                    "elapsed_ms": r["baseline"].get("elapsed_ms"),
                    "components_used": r["baseline"].get("components_used"),
                    "evidence_support": r["baseline"].get("evidence_support"),
                },
                "adaptive": {
                    "correctness": r["adaptive"].get("correctness"),
                    "cost_usd": r["adaptive"].get("cost_usd"),
                    "elapsed_ms": r["adaptive"].get("elapsed_ms"),
                    "components_used": r["adaptive"].get("components_used"),
                    "evidence_support": r["adaptive"].get("evidence_support"),
                    "confidence_level": r["adaptive"].get("confidence_level"),
                },
            }
            for r in case_results
        ]

        report = generate_report(
            dataset_version=dataset.version or "unknown",
            baseline_results=baseline_results,
            adaptive_results=adaptive_results,
            case_comparisons=case_comparisons,
        )

        return {
            "report_id": report["report_id"],
            "dataset_version": report["dataset_version"],
            "policy_version": report["policy_version"],
            "total_cases": len(case_results),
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

"""Versioned JSONL dataset loader for NeuroRoute benchmarks.

Each case in the dataset is a JSON object with:
- case_id: unique identifier
- category: task type (arithmetic, document_qa, current_facts, general)
- query: user query
- expected_answer: ground truth answer (for deterministic validation)
- files: optional list of file metadata
- mode: suggested mode
- risk_level: low/moderate/high
- difficulty: easy/moderate/hard
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalCase:
    """A single evaluation case."""

    case_id: str
    category: str
    query: str
    expected_answer: str | None
    files: list[dict[str, Any]]
    mode: str
    risk_level: str
    difficulty: str
    expected_aliases: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        return cls(
            case_id=data["case_id"],
            category=data["category"],
            query=data["query"],
            expected_answer=data.get("expected_answer"),
            files=data.get("files", []),
            mode=data.get("mode", "balanced"),
            risk_level=data.get("risk_level", "low"),
            difficulty=data.get("difficulty", "moderate"),
            expected_aliases=list(data.get("expected_aliases") or []),
            expected_sources=list(data.get("expected_sources") or []),
        )


class EvalDataset:
    """Loads versioned JSONL evaluation datasets."""

    def __init__(self, dataset_path: str) -> None:
        self.dataset_path = dataset_path
        self.version: str | None = None
        self.expected_case_count: int | None = None
        self.cases: list[EvalCase] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        cases: list[EvalCase] = []
        version: str | None = None
        expected_case_count: int | None = None

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)

                # First line may contain metadata/version
                if data.get("__meta__"):
                    version = data.get("version")
                    raw_count = data.get("expected_case_count")
                    expected_case_count = int(raw_count) if raw_count is not None else None
                    continue

                cases.append(EvalCase.from_dict(data))

        self.version = version
        self.expected_case_count = expected_case_count
        self.cases = cases

    def reconcile_counts(self) -> dict[str, Any]:
        """Reconcile actual loaded cases against __meta__.expected_case_count if specified."""
        actual = len(self.cases)
        return {
            "actual_case_count": actual,
            "expected_case_count": self.expected_case_count,
            "counts_match": self.expected_case_count is None or self.expected_case_count == actual,
        }

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)


# Built-in dataset path
DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "evals", "datasets", "benchmark_v1.jsonl"
)

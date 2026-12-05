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
import math
from typing import Any


class DatasetValidationError(ValueError):
    """Raised when dataset schema, uniqueness, or rubric validation fails."""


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
    required_elements: list[str | list[str]] = field(default_factory=list)
    expected_numeric: float | None = None
    expected_unit: str | None = None
    expected_unit_aliases: list[str] = field(default_factory=list)
    expects_abstention: bool = False
    gradable: bool = True
    ungradable_reason: str | None = None
    rubric_notes: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        raw_num = data.get("expected_numeric")
        parsed_num = float(raw_num) if raw_num is not None else None
        raw_req = data.get("required_elements") or []
        req_clean: list[str | list[str]] = []
        for elem in raw_req:
            if isinstance(elem, list):
                req_clean.append([str(x) for x in elem])
            else:
                req_clean.append(str(elem))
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
            required_elements=req_clean,
            expected_numeric=parsed_num,
            expected_unit=data.get("expected_unit"),
            expected_unit_aliases=list(data.get("expected_unit_aliases") or []),
            expects_abstention=bool(data.get("expects_abstention", False)),
            gradable=bool(data.get("gradable", True)),
            ungradable_reason=data.get("ungradable_reason"),
            rubric_notes=data.get("rubric_notes"),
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

    def validate_rubrics(self, *, strict: bool = False) -> dict[str, Any]:
        """Validate uniqueness of case IDs and integrity of explicit rubric metadata."""
        seen: dict[str, int] = {}
        duplicate_ids: list[str] = []
        empty_id_indices: list[int] = []
        invalid_rubrics: list[dict[str, Any]] = []
        ungradable_case_ids: list[str] = []

        for idx, case in enumerate(self.cases):
            cid = str(case.case_id or "").strip()
            if not cid:
                empty_id_indices.append(idx)
                cid = f"<index_{idx}>"
            else:
                seen[cid] = seen.get(cid, 0) + 1
                if seen[cid] == 2:
                    duplicate_ids.append(cid)

            if case.expected_numeric is not None and not math.isfinite(case.expected_numeric):
                invalid_rubrics.append({"case_id": cid, "reason": "non_finite_expected_numeric"})

            if case.expected_unit is not None and not str(case.expected_unit).strip():
                invalid_rubrics.append({"case_id": cid, "reason": "blank_expected_unit"})

            if case.expected_unit and case.expected_numeric is None:
                invalid_rubrics.append(
                    {"case_id": cid, "reason": "expected_unit_requires_expected_numeric"}
                )

            if case.expects_abstention and case.expected_numeric is not None:
                invalid_rubrics.append(
                    {"case_id": cid, "reason": "conflicting_expects_abstention_and_expected_numeric"}
                )

            for elem in case.required_elements:
                if isinstance(elem, list):
                    if not elem or any(not str(variant).strip() for variant in elem):
                        invalid_rubrics.append(
                            {"case_id": cid, "reason": "empty_variant_in_required_elements"}
                        )
                        break
                elif not str(elem).strip():
                    invalid_rubrics.append(
                        {"case_id": cid, "reason": "empty_item_in_required_elements"}
                    )
                    break

            for field_name, vals in (
                ("expected_aliases", case.expected_aliases),
                ("expected_sources", case.expected_sources),
                ("expected_unit_aliases", case.expected_unit_aliases),
            ):
                if any(not str(v).strip() for v in vals):
                    invalid_rubrics.append(
                        {"case_id": cid, "reason": f"blank_entry_in_{field_name}"}
                    )

            has_reference = bool(
                (case.expected_answer is not None and str(case.expected_answer).strip())
                or case.required_elements
                or case.expected_numeric is not None
                or case.expects_abstention
            )
            if not case.gradable:
                ungradable_case_ids.append(cid)
                if not str(case.ungradable_reason or "").strip():
                    invalid_rubrics.append(
                        {"case_id": cid, "reason": "ungradable_case_missing_ungradable_reason"}
                    )
            elif not has_reference:
                ungradable_case_ids.append(cid)
                invalid_rubrics.append(
                    {"case_id": cid, "reason": "gradable_case_missing_reference_and_rubric"}
                )

        valid = not (duplicate_ids or empty_id_indices or invalid_rubrics)
        report = {
            "valid": valid,
            "duplicate_case_ids": duplicate_ids,
            "empty_id_indices": empty_id_indices,
            "invalid_rubrics": invalid_rubrics,
            "ungradable_case_ids": ungradable_case_ids,
            "ungradable_count": len(ungradable_case_ids),
        }
        if strict and not valid:
            raise DatasetValidationError(
                f"Invalid dataset {self.version or self.dataset_path}: "
                f"duplicates={duplicate_ids}, empty_ids={empty_id_indices}, invalid_rubrics={invalid_rubrics}"
            )
        return report

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)


# Built-in dataset paths (preserve v1 as immutable historical artifact; add v2 + migration manifest)
DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "evals", "datasets", "benchmark_v1.jsonl"
)
BENCHMARK_V2_DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "evals", "datasets", "benchmark_v2.jsonl"
)
MIGRATION_V1_TO_V2_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "evals", "datasets", "benchmark_v1_to_v2_migration.json"
)

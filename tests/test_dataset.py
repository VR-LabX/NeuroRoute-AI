"""Tests for the evaluation dataset loader."""

import json
import os
import tempfile

from api.app.evals.dataset import EvalDataset


def test_dataset_loads_cases():
    """Test that the built-in dataset loads correctly."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "evals", "datasets", "benchmark_v1.jsonl"
    )
    dataset = EvalDataset(dataset_path)
    assert len(dataset) > 0
    assert dataset.version == "1.0.0"


def test_dataset_case_fields():
    """Test that each case has the expected fields."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "evals", "datasets", "benchmark_v1.jsonl"
    )
    dataset = EvalDataset(dataset_path)
    for case in dataset:
        assert case.case_id
        assert case.category
        assert case.query
        assert case.mode in ("fast", "balanced", "high_assurance")
        assert case.risk_level in ("low", "moderate", "high")
        assert case.difficulty in ("easy", "moderate", "hard")


def test_dataset_has_arithmetic_and_document():
    """Test dataset includes arithmetic and document_qa cases."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "evals", "datasets", "benchmark_v1.jsonl"
    )
    dataset = EvalDataset(dataset_path)
    categories = {c.category for c in dataset}
    assert "arithmetic" in categories
    assert "document_qa" in categories


def test_dataset_meta_not_counted_as_case():
    """Test that __meta__ line is not counted as a case."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "evals", "datasets", "benchmark_v1.jsonl"
    )
    # Count actual data lines (non-empty, non-meta)
    with open(dataset_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    data_lines = [l for l in lines if not json.loads(l).get("__meta__")]
    dataset = EvalDataset(dataset_path)
    assert len(dataset) == len(data_lines)

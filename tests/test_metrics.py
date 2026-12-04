"""Tests for the evaluation metrics module."""

from api.app.evals.metrics import aggregate, compute_case_result, percentile


def test_percentile():
    """Test percentile computation."""
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == 5.5
    # Using linear interpolation method (same as numpy default)
    assert abs(percentile(values, 95) - 9.55) < 0.001
    assert percentile([42], 50) == 42
    assert percentile([], 50) is None


def test_compute_case_result_arithmetic_correct():
    """Test arithmetic correctness check."""
    result = compute_case_result(
        "arithmetic", "8", {"output": "8", "elapsed_ms": 100, "cost_usd": 0.0}
    )
    assert result["correctness"] == "correct"


def test_compute_case_result_arithmetic_incorrect():
    """Test arithmetic incorrectness check."""
    result = compute_case_result(
        "arithmetic", "8", {"output": "10", "elapsed_ms": 100, "cost_usd": 0.0}
    )
    assert result["correctness"] == "incorrect"


def test_compute_case_result_evidence_support():
    """Test evidence support check for document QA."""
    result = compute_case_result(
        "document_qa",
        None,
        {"output": "answer", "components_used": ["vector-retrieval", "mock-model"]},
    )
    assert result["evidence_support"] == "supported"


def test_compute_case_result_no_evidence():
    """Test evidence support check when no retrieval used."""
    result = compute_case_result(
        "document_qa",
        None,
        {"output": "answer", "components_used": ["mock-model"]},
    )
    assert result["evidence_support"] == "unsupported"


def test_aggregate_empty():
    """Test aggregation with no results."""
    result = aggregate([])
    assert result == {}


def test_aggregate_basic():
    """Test basic aggregation."""
    results = [
        {
            "correctness": "correct",
            "evidence_support": "supported",
            "elapsed_ms": 100,
            "cost_usd": 0.01,
            "cost_basis": "estimated",
            "model_calls": 1,
            "escalated": False,
            "abstained": False,
            "verification_passed": True,
            "status": "completed",
        },
        {
            "correctness": "incorrect",
            "evidence_support": None,
            "elapsed_ms": 200,
            "cost_usd": 0.02,
            "cost_basis": "estimated",
            "model_calls": 1,
            "escalated": True,
            "abstained": False,
            "verification_passed": False,
            "status": "completed",
        },
    ]
    agg = aggregate(results)
    assert agg["total_cases"] == 2
    assert agg["correct_count"] == 1
    assert agg["accuracy"] == 0.5
    assert agg["escalation_rate"] == 0.5
    assert agg["p50_latency_ms"] == 150.0

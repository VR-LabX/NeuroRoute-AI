"""Tests for the Confidence Checker (Stage 5)."""

import pytest

from api.app.confidence import ConfidenceChecker


def test_arithmetic_high_confidence():
    c = ConfidenceChecker(mode="balanced")
    result = c.check(
        task_type="arithmetic",
        results={"n1": {"status": "completed", "output": {"result": 8}}},
        validation_passed=True,
    )
    assert result["passes_threshold"] is True
    assert result["level"] in ("high", "medium")
    assert "deterministic arithmetic computation" in result["evidence"]


def test_failed_validation_lowers_confidence():
    c = ConfidenceChecker(mode="balanced")
    result = c.check(
        task_type="general",
        results={"n1": {"status": "failed", "error": "timeout"}},
        validation_passed=False,
    )
    assert result["passes_threshold"] is False
    assert result["level"] in ("low", "insufficient")


def test_document_with_sources_boosts_confidence():
    c = ConfidenceChecker(mode="balanced")
    result = c.check(
        task_type="document_qa",
        results={"n1": {"status": "completed"}},
        validation_passed=True,
        sources=[{"source_id": "s1", "title": "Doc 1", "url": "http://example.com"}],
    )
    assert result["passes_threshold"] is True
    assert "source(s) with provenance" in str(result["evidence"])


def test_high_assurance_stricter():
    c_balanced = ConfidenceChecker(mode="balanced")
    c_high = ConfidenceChecker(mode="high_assurance")
    result_balanced = c_balanced.check(
        task_type="general",
        results={"n1": {"status": "completed"}},
        validation_passed=True,
    )
    result_high = c_high.check(
        task_type="general",
        results={"n1": {"status": "completed"}},
        validation_passed=True,
    )
    # high_assurance should be at least as strict as balanced
    assert result_high["passes_threshold"] <= result_balanced["passes_threshold"]


def test_all_failed_zero_confidence():
    c = ConfidenceChecker(mode="balanced")
    result = c.check(
        task_type="general",
        results={"n1": {"status": "failed"}, "n2": {"status": "failed"}},
        validation_passed=False,
    )
    assert result["level"] == "insufficient"
    assert result["passes_threshold"] is False

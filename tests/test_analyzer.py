"""Tests for the Request Analyzer (Stage 2)."""

import pytest

from api.app.analyzer import RequestAnalyzer, AnalysisResult


def test_arithmetic_task_type():
    a = RequestAnalyzer()
    result = a.analyze("2 + 2 * 3")
    assert result["task_type"] == "arithmetic"
    assert result["complexity"] == "low"
    assert result["risk"] == "low"


def test_document_qa_task_type():
    a = RequestAnalyzer()
    result = a.analyze("What does the PDF say about neuroscience?", files=[
        {"filename": "paper.pdf", "mime_type": "application/pdf", "size": 1000}
    ])
    assert result["task_type"] == "document_qa"
    assert result["complexity"] == "moderate"


def test_current_facts_task_type():
    a = RequestAnalyzer()
    result = a.analyze("What is the latest news about AI today?")
    assert result["task_type"] == "current_facts"
    assert result["freshness_needed"] is True


def test_risk_separate_from_complexity():
    """Risk and complexity are independent dimensions."""
    a = RequestAnalyzer()
    # Simple query but high risk (medical)
    result = a.analyze("What is the dosage of this medication?")
    assert result["risk"] == "high"
    assert result["complexity"] in ("low", "moderate")
    # Risk != complexity
    assert result["risk"] != result["complexity"]


def test_modality_detection():
    a = RequestAnalyzer()
    result = a.analyze("Describe this image", files=[
        {"filename": "photo.jpg", "mime_type": "image/jpeg", "size": 5000}
    ])
    assert "vision" in result["modalities"]


def test_high_risk_escalates_mode():
    a = RequestAnalyzer()
    result = a.analyze("I need legal advice for a lawsuit", mode="fast")
    assert result["suggested_mode"] == "high_assurance"


def test_analysis_result_wrapper():
    a = RequestAnalyzer()
    data = a.analyze("2 + 2")
    wrapped = AnalysisResult(data)
    assert wrapped.task_type == "arithmetic"
    assert wrapped.risk == "low"


def test_meaning_of_life_is_general_not_current_facts():
    """'what is the' should not over-match current_facts for philosophical questions."""
    a = RequestAnalyzer()
    result = a.analyze("What is the meaning of life?")
    assert result["task_type"] == "general"
    assert result["freshness_needed"] is False


def test_what_is_the_latest_is_current_facts():
    """Specific current-facts phrasing should still be detected."""
    a = RequestAnalyzer()
    result = a.analyze("What is the latest news about AI?")
    assert result["task_type"] == "current_facts"
    assert result["freshness_needed"] is True

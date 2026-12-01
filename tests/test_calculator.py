"""Tests for the deterministic calculator tool."""

import pytest

from api.app.tools.calculator import evaluate, run_calculator, CalculatorError


def test_basic_arithmetic():
    assert evaluate("2 + 2") == 4
    assert evaluate("2 + 2 * 3") == 8  # precedence
    assert evaluate("(2 + 2) * 3") == 12
    assert evaluate("10 / 2") == 5.0
    assert evaluate("2 ** 3") == 8


def test_negative_and_parentheses():
    assert evaluate("-5 + 3") == -2
    assert evaluate("-(2 + 3)") == -5


def test_rejects_names_and_calls():
    with pytest.raises(CalculatorError):
        evaluate("__import__('os')")
    with pytest.raises(CalculatorError):
        evaluate("open('/etc/passwd')")
    with pytest.raises(CalculatorError):
        evaluate("x + 1")
    with pytest.raises(CalculatorError):
        evaluate("attr.method()")


def test_run_calculator_node_result():
    res = run_calculator({"expression": "2 + 2 * 3", "node_id": "calc-1"})
    assert res.status == "completed"
    assert res.output == {"result": 8, "expression": "2 + 2 * 3"}
    assert res.provider == "deterministic"
    assert res.duration_ms is not None


def test_run_calculator_invalid_expression():
    res = run_calculator({"expression": "hello world", "node_id": "calc-1"})
    assert res.status == "failed"
    assert res.error is not None


def test_empty_expression():
    with pytest.raises(CalculatorError):
        evaluate("")

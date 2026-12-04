"""Deterministic calculator tool.

Only safe arithmetic expressions are supported. Evaluation is performed with the
Python ``ast`` module over a restricted node whitelist — no ``eval``, no
arbitrary code execution, no attribute access, no function calls beyond the
allowed arithmetic operators.
"""

import ast
import operator
from typing import Any, Dict

from packages.shared_schemas.schemas import NodeResult

# Allowed binary operators
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

# Allowed unary operators
_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorError(Exception):
    """Raised when an expression cannot be safely evaluated."""


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):  # numbers, bools, None
        if isinstance(node.value, bool):
            raise CalculatorError("Boolean literals are not supported in arithmetic expressions")
        if isinstance(node.value, (int, float)):
            return node.value
        raise CalculatorError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise CalculatorError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000 or (abs(left) > 1_000_000 and abs(right) > 10):
                raise CalculatorError("Exponentiation exceeds safe limit (|exp| <= 1000)")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise CalculatorError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.Expr):
        return _eval_node(node.value)
    raise CalculatorError(f"Unsupported expression element: {type(node).__name__}")


def evaluate(expression: str) -> Any:
    """Safely evaluate a simple arithmetic expression.

    Supports: integers, floats, + - * / ** % // and parentheses, unary +/-.
    Rejects: names, calls, attributes, subscripts, comprehensions, etc.
    """
    expression = expression.strip()
    if not expression:
        raise CalculatorError("Empty expression")
    if len(expression) > 512:
        raise CalculatorError("Expression exceeds maximum length (512 chars)")
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree)


def run_calculator(input_data: Dict[str, Any]) -> NodeResult:
    """Execute the calculator component and return a NodeResult.

    Expected input: {"expression": "2 + 2 * 3"}
    """
    import time

    node_id = input_data.get("node_id", "calculator")
    start = time.monotonic()
    result = NodeResult(node_id=node_id, status="running")

    try:
        expression = input_data.get("expression", "")
        value = evaluate(expression)
        duration_ms = int((time.monotonic() - start) * 1000)
        result.status = "completed"
        result.output = {"result": value, "expression": expression}
        result.duration_ms = duration_ms
        result.provider = "deterministic"
        result.cost_basis = "estimated"
        result.cost_usd = 0.0
    except CalculatorError as exc:
        duration_ms = int((time.monotonic() - start) * 1000)
        result.status = "failed"
        result.error = str(exc)
        result.duration_ms = duration_ms
    except Exception as exc:  # noqa: BLE001 — defensive boundary for tool
        duration_ms = int((time.monotonic() - start) * 1000)
        result.status = "failed"
        result.error = f"calculator error: {exc}"
        result.duration_ms = duration_ms

    return result

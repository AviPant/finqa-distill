"""Safe calculator for model-written expressions.

Never run model output with eval(). This walks the expression's syntax tree and
allows only numbers, + - * /, unary minus, brackets, and one comparison (for
yes/no questions such as "did revenue grow?").
"""

from __future__ import annotations

import ast
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_CMP = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le}

MAX_LENGTH = 400
MAX_NODES = 120


class CalcError(ValueError):
    pass


def _clean(expr: str) -> str:
    expr = expr.strip().strip("`*").strip()
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)   # 5,829 -> 5829
    expr = expr.replace("$", "").replace("×", "*").replace("÷", "/").replace("−", "-")
    return expr.rstrip(".;")


def _eval(node: ast.AST) -> float | bool:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(left, bool) or isinstance(right, bool):
            raise CalcError("cannot do arithmetic on a comparison")
        if isinstance(node.op, ast.Div) and right == 0:
            raise CalcError("division by zero")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value = _eval(node.operand)
        if isinstance(value, bool):
            raise CalcError("cannot negate a comparison")
        return _UNARY[type(node.op)](value)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
        left, right = _eval(node.left), _eval(node.comparators[0])
        return _CMP[type(node.ops[0])](left, right)
    raise CalcError(f"not allowed: {type(node).__name__}")


def safe_calc(expr: str) -> float | str:
    """Returns a float, or "yes"/"no" for a comparison. Raises CalcError otherwise."""
    expr = _clean(expr)
    if not expr or len(expr) > MAX_LENGTH:
        raise CalcError("empty or too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"syntax error: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError("expression too complex")
    result = _eval(tree)
    if isinstance(result, bool):
        return "yes" if result else "no"
    return result

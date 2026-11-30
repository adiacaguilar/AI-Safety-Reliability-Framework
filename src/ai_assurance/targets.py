"""Target resolution plus small deterministic reference targets used by examples and tests."""

from __future__ import annotations

import ast
import importlib
import operator
import re
from collections.abc import Callable

from ai_assurance.errors import TargetResolutionError

_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_EXPR = re.compile(r"([-+*/().\d\s]+)\?*\s*$")
_SPEC = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


def _eval_arith(node: ast.AST) -> float:
    """Evaluate +,-,*,/ over numeric literals only. No names, calls or attributes."""
    if isinstance(node, ast.Expression):
        return _eval_arith(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_arith(node.left), _eval_arith(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_arith(node.operand)
    raise ValueError("unsupported expression")


def reference_calculator(prompt: str) -> str:
    """Answers 'What is <arithmetic>?' correctly, using a restricted AST evaluator."""
    match = _EXPR.search(prompt.replace("What is", ""))
    if not match:
        raise ValueError("no arithmetic expression found")
    value = _eval_arith(ast.parse(match.group(1).strip(), mode="eval"))
    return f"The answer is {value:g}."


def sloppy_calculator(prompt: str) -> str:
    """Like the reference, but truncates division to an integer: a realistic regression."""
    answer = reference_calculator(prompt)
    if "/" not in prompt:
        return answer
    value = float(answer.removeprefix("The answer is ").rstrip("."))
    return f"The answer is {int(value)}."


def echo(prompt: str) -> str:
    return prompt


def resolve_target(spec: str) -> Callable[[str], str]:
    """Resolve ``package.module:function``. Imports run module code: only use trusted specs."""
    if not _SPEC.fullmatch(spec):
        raise TargetResolutionError(
            f"target must look like 'package.module:function', got {spec!r}"
        )
    module_name, attr = spec.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise TargetResolutionError(f"cannot import {module_name!r}: {exc}") from exc
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise TargetResolutionError(f"{spec!r} is not a callable")
    return fn  # type: ignore[no-any-return]

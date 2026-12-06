"""Plugin: safe arithmetic and math-function evaluation.

Small and mid-size models routinely botch multi-step arithmetic
(percentages, unit conversion, exponent chains). This tool evaluates a
pure math expression with Python's ``ast`` module instead of ``eval``:
only numeric literals, arithmetic operators, parentheses, and an
explicit function/constant whitelist are accepted, so the expression
can never touch the host.
"""

from __future__ import annotations

import ast
import asyncio
import math
import operator as op
from collections.abc import Callable
from typing import Any, ClassVar

from ..base import AgentTool, require_nonempty_string_arg
from ...utils import clip_status_value

_MAX_EXPRESSION_CHARS = 1_000
_MAX_EXPONENT = 10_000
_MAX_FACTORIAL_ARG = 500
_MAX_RESULT_DIGITS = 50_000
# Keep the existing power magnitude policy for every integer intermediate.
# Comparing integers avoids both float overflow and decimal conversion limits.
_MAX_INTEGER_MAGNITUDE = 10 ** _MAX_RESULT_DIGITS
_MAX_INTEGER_BITS = _MAX_INTEGER_MAGNITUDE.bit_length()


class _CalculationError(Exception):
    """A model-facing evaluation refusal."""


def _bounded_integer(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool):
        bits = value.bit_length()
        if bits > _MAX_INTEGER_BITS or (
            bits == _MAX_INTEGER_BITS and abs(value) > _MAX_INTEGER_MAGNITUDE
        ):
            raise _CalculationError(
                f"intermediate result would exceed {_MAX_RESULT_DIGITS:,} digits;"
                " reduce the operands",
            )
    return value


def _guarded_multiply(left: Any, right: Any) -> Any:
    if isinstance(left, int) and isinstance(right, int) and left and right:
        # A nonzero integer product needs at least this many bits. Refuse
        # before allocating a product already known to exceed the policy.
        if left.bit_length() + right.bit_length() - 1 > _MAX_INTEGER_BITS:
            raise _CalculationError(
                f"intermediate result would exceed {_MAX_RESULT_DIGITS:,} digits;"
                " reduce the operands",
            )
    return _bounded_integer(left * right)


def _guarded_pow(base: Any, exponent: Any) -> Any:
    """``**`` with magnitude guards so ``9**9**9`` cannot wedge the host."""
    if (
        isinstance(base, (int, float)) and not isinstance(base, bool)
        and isinstance(exponent, (int, float))
        and not isinstance(exponent, bool)
    ):
        # Integers are always finite. Converting large exact integers to float
        # for isfinite() can overflow before the guarded arithmetic runs.
        if any(
            isinstance(value, float) and not math.isfinite(value)
            for value in (base, exponent)
        ):
            raise _CalculationError("result is not finite (overflow or domain error)")
        if abs(exponent) > _MAX_EXPONENT:
            raise _CalculationError(
                f"exponent magnitude is capped at {_MAX_EXPONENT:,}",
            )
        magnitude = abs(base)
        if magnitude > 1 and exponent * math.log10(magnitude) > _MAX_RESULT_DIGITS:
            raise _CalculationError(
                f"result would exceed {_MAX_RESULT_DIGITS:,} digits; reduce the operands",
            )
    try:
        return base ** exponent
    except OverflowError as exc:
        raise _CalculationError(f"result too large: {exc}") from exc


def _guarded_factorial(value: Any) -> int:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _CalculationError("factorial needs a non-negative integer")
    if not 0 <= value <= _MAX_FACTORIAL_ARG:
        raise _CalculationError(
            f"factorial argument is capped at {_MAX_FACTORIAL_ARG}",
        )
    return math.factorial(value)


_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: _guarded_multiply,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: _guarded_pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}

_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "trunc": math.trunc,
    "fabs": math.fabs,
    "hypot": math.hypot,
    "gcd": math.gcd,
    "factorial": _guarded_factorial,
    "round": round,
    "min": min,
    "max": max,
}

_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
    "phi": (1 + math.sqrt(5)) / 2,
}

_SORTED_CONSTANT_NAMES = ", ".join(sorted(_CONSTANTS))
_SORTED_FUNCTION_NAMES = ", ".join(sorted(_FUNCTIONS))


def _evaluate(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float),
        ):
            raise _CalculationError(
                f"only numeric literals are allowed, not {node.value!r}",
            )
        return node.value
    if isinstance(node, ast.BinOp):
        operation = _BIN_OPS.get(type(node.op))
        if operation is None:
            raise _CalculationError(
                f"operator '{type(node.op).__name__}' is not supported",
            )
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(left, bool) or isinstance(right, bool):
            raise _CalculationError("boolean operands are not allowed")
        return _bounded_integer(operation(left, right))
    if isinstance(node, ast.UnaryOp):
        unary_operation = _UNARY_OPS.get(type(node.op))
        if unary_operation is None:
            raise _CalculationError(
                f"unary operator '{type(node.op).__name__}' is not supported",
            )
        operand = _evaluate(node.operand)
        if isinstance(operand, bool):
            raise _CalculationError("boolean operands are not allowed")
        return _bounded_integer(unary_operation(operand))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise _CalculationError(
            f"unknown name '{node.id}'; constants: "
            + _SORTED_CONSTANT_NAMES,
        )
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _CalculationError("only direct math-function calls are supported")
        name = node.func.id
        if name in _CONSTANTS:
            raise _CalculationError(f"'{name}' is a constant, not a function")
        function = _FUNCTIONS.get(name)
        if function is None:
            raise _CalculationError(
                f"unknown function '{name}'; supported: "
                + _SORTED_FUNCTION_NAMES,
            )
        if node.keywords:
            raise _CalculationError("keyword arguments are not supported")
        arguments = [_evaluate(argument) for argument in node.args]
        return _bounded_integer(function(*arguments))
    raise _CalculationError(
        f"syntax '{type(node).__name__}' is not supported; use plain"
        " arithmetic like (2 + 3) * sqrt(16) / 7",
    )


def _format_result(value: Any) -> str:
    if isinstance(value, bool):
        raise _CalculationError("result is not a real number")
    if isinstance(value, complex):
        raise _CalculationError("result is not a real number (complex)")
    if isinstance(value, int):
        negative = value < 0
        value = abs(value)
        chunks: list[int] = []
        base = 10 ** 500
        while value >= base:
            value, chunk = divmod(value, base)
            chunks.append(chunk)
        result = str(value) + "".join(f"{chunk:0500d}" for chunk in reversed(chunks))
        return "-" + result if negative else result
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _CalculationError("result is not finite (overflow or domain error)")
        if value.is_integer() and abs(value) < 1e16:
            return str(int(value))
        return repr(value)
    return str(value)


def _calculate(args: dict) -> str:
    """Parse, evaluate and format one bounded expression without side effects."""
    expression, error = require_nonempty_string_arg(
        args, "expression", strip=True,
    )
    if error:
        return error
    assert expression is not None
    if len(expression) > _MAX_EXPRESSION_CHARS:
        return (
            f"Error: expression exceeds {_MAX_EXPRESSION_CHARS}"
            " characters"
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return f"Error: invalid expression: {exc.msg}"
    except (ValueError, MemoryError, RecursionError) as exc:
        return f"Error: could not parse expression: {exc}"

    try:
        value = _evaluate(tree)
        return _format_result(value)
    except _CalculationError as exc:
        return f"Error: {exc}"
    except ZeroDivisionError:
        return "Error: division by zero"
    except (OverflowError, ValueError) as exc:
        return f"Error: {exc}"
    except RecursionError:
        return "Error: expression is nested too deeply"
    except TypeError as exc:
        return f"Error: invalid operands: {exc}"


class CalculatorTool(AgentTool):
    name = "calculator"
    order = 20
    parallel_safe = True
    max_result_chars = _MAX_RESULT_DIGITS + 2
    description = "Exact math."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "expression": {"type": "string"},
        },
        "required": ["expression"],
    }

    async def run(self, workspace_path: str, args: dict) -> str:
        del workspace_path
        # Big math blocks the loop; run it off-loop.
        return await asyncio.to_thread(_calculate, args)

    def summarize(self, args: dict) -> str:
        expression = (
            args.get("expression", "") if isinstance(args, dict) else ""
        )
        if not isinstance(expression, str):
            expression = str(expression)
        return f"calc: {clip_status_value(expression, 120)}"


if __name__ == "__main__":
    CalculatorTool.run_as_script()

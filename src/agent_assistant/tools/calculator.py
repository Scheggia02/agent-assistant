"""Small arithmetic grammar. Never compile or evaluate user-provided Python."""

import ast
import operator
import re
from decimal import Decimal, localcontext
from fractions import Fraction

MAX_LENGTH = 256
MAX_DEPTH = 24
MAX_EXPONENT = 100
MAX_BITS = 512
DISPLAY_DIGITS = 28
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}


def _evaluate(node: ast.expr, source: str, depth: int = 0) -> Fraction:
    if depth > MAX_DEPTH:
        raise ValueError("Expression is too deeply nested.")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Read the decimal literal directly to avoid binary floating-point rounding.
        result = Fraction(source[node.col_offset : node.end_col_offset])
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, source, depth + 1)
        return -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp):
        left = _evaluate(node.left, source, depth + 1)
        right = _evaluate(node.right, source, depth + 1)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > MAX_EXPONENT:
                raise ValueError("Use a whole exponent between -100 and 100.")
            result = Fraction(left ** int(right))
        elif operation := _OPERATORS.get(type(node.op)):
            result = operation(left, right)
        else:
            raise ValueError("Unsupported arithmetic operator.")
    else:
        raise ValueError("Use only numbers and arithmetic operators.")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > MAX_BITS:
        raise ValueError("Number is too large.")
    return result


def calculate(expression: str) -> str:
    """Return a checked equation, marking rounded decimal results explicitly."""
    if len(expression) > MAX_LENGTH:
        raise ValueError("Expression is too long.")
    expression = expression.strip()
    source = expression.translate(str.maketrans({"^": "**", "×": "*", "÷": "/", "−": "-"}))
    if not re.fullmatch(r"[0-9.+*/%() \-]+", source):
        raise ValueError("Use decimal numbers and +, -, *, /, %, ^ or parentheses.")
    try:
        value = _evaluate(ast.parse(source, mode="eval").body, source)
    except SyntaxError as error:
        raise ValueError("Invalid arithmetic expression.") from error
    except ZeroDivisionError as error:
        raise ValueError("Cannot divide by zero.") from error
    if value.denominator == 1:
        return f"{expression} = {value}"
    with localcontext() as context:
        context.prec = DISPLAY_DIGITS
        decimal = Decimal(value.numerator) / value.denominator
        sign = "=" if value == decimal else "≈"
        return f"{expression} {sign} {decimal:f}"

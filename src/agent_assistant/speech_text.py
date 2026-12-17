"""Translate common written math into English for speech only."""

import re

import emoji

_OPERATORS = {
    "*": "times",
    "×": "times",
    "·": "times",
    "/": "divided by",
    "÷": "divided by",
    "^": "to the power of",
    "**": "to the power of",
    "+": "plus",
    "-": "minus",
    "−": "minus",
    "=": "equals",
    "==": "equals",
    "≠": "is not equal to",
    "!=": "is not equal to",
    "<": "is less than",
    ">": "is greater than",
    "<=": "is less than or equal to",
    "≤": "is less than or equal to",
    ">=": "is greater than or equal to",
    "≥": "is greater than or equal to",
    "≈": "is approximately equal to",
}
_LATEX = {
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "le": "≤",
    "ge": "≥",
    "leq": "≤",
    "geq": "≥",
    "neq": "≠",
    "approx": "≈",
    "pi": "π",
}
# Require numeric operands, individual variables or groups. Leave words like
# "and/or" and stray Markdown markers alone. Look ahead to allow chains.
_ATOM = r"(?:\d+(?:\.\d+)?|\.\d+|[a-zA-Zα-ωΑ-Ω])"
_OP = "|".join(map(re.escape, sorted(_OPERATORS, key=len, reverse=True)))
_BINARY = re.compile(
    rf"(?P<left>(?<!\w){_ATOM}|[)²³])\s*(?P<op>{_OP})\s*"
    rf"(?P<sign>[-−]?)\s*(?={_ATOM}(?![^\W²³])|\()"
)
_PROTECTED = re.compile(
    r"(https?://\S+|\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{4})\b)"
)


def _math(text):
    text = re.sub(r"\\([a-z]+)\b", lambda m: _LATEX.get(m[1], m[0]), text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", text)
    text = re.sub(r"\\[()[\]]", "", text)
    text = re.sub(r"\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)", r"\1", text)

    def operator(match):
        sign = "negative " if match["sign"] else ""
        return f"{match['left']} {_OPERATORS[match['op']]} {sign}"

    text = _BINARY.sub(operator, text)
    text = re.sub(r"(?<!\w)[-−](?=\d|[a-zA-Z]\b)", "negative ", text)
    return text.replace("²", " squared ").replace("³", " cubed ").replace("π", " pi ")


def speech_text(text: str) -> str:
    text = emoji.replace_emoji(text, replace=" ")
    text = re.sub(
        r"(?<!\w)(?<!\*)(\*{1,3})(?![\s*])(.+?)(?<!\s)\1(?![\w*])", r"\2", text
    )
    text = re.sub(r"(?m)^[ \t]*\*\s+", "", text)
    parts = _PROTECTED.split(text)
    parts[::2] = map(_math, parts[::2])
    text = " ".join("".join(parts).replace("*", " ").split())
    return re.sub(r" +([,.;:!?])", r"\1", text)

"""Recognize math and literal text in a reply without importing a UI or renderer."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

# While streaming, an open fence protects everything up to the current end.
_CODE_BLOCK = r"```(?P<code_block>.*?)(?:```|\Z)"

# Exclude backticks and line breaks so an unmatched opener cannot hide the next line.
_INLINE_CODE = r"`(?P<inline_code>[^`\r\n]+)`"

# Dollar signs and other markup inside a web address are literal.
_URL = r"(?P<url>https?://[^\s<>`]+)"

# Inline math \(x\). The regex matches a literal backslash with \\ and a
# literal parenthesis with \( or \). Only the expression is captured by (?P<inline>...).
_INLINE_PARENTHESES = r"\\\((?P<inline>.*?)\\\)"

# Display math \[x\]. Escape the brackets so they match literally. With DOTALL,
# .*? spans newlines and stops at the first closing delimiter.
_DISPLAY_BRACKETS = r"\\\[(?P<display>.*?)\\\]"

# Display math $$x$$. Each \$ matches a literal dollar sign instead of anchoring
# the match at the end of the string.
_DISPLAY_DOUBLE_DOLLAR = r"\$\$(?P<display_dollar>.*?)\$\$"

# Inline math $x$. (?<!...) rejects a preceding match and (?!...) rejects a
# following match. Neither consumes text. Inside [^...], ^ excludes the listed characters.
_INLINE_SINGLE_DOLLAR = r"""
    (?<![\\$]) \$ (?!\s)            # No backslash or $ before the opener, no whitespace after.
    (?![^$\n]*(?:`|https?://))     # A price must not pair with a $ inside code or a URL.
    (?P<inline_dollar>
        [^$\n]*?                    # Match as few characters as possible, excluding $ and newline.
        [^$\s]                      # End the capture on a non-space, non-dollar character.
    )
    (?<!\\)                         # A backslash here would escape the closing $.
    (?:                             # Group the two endings without adding a capture.
        \$ (?![\d$])                # Allow $x$text. Reject a following digit (\d) or dollar.
      | [ \t]+ \$ (?![\w$])         # After spaces or tabs, reject a word character (\w) or $.
                                    # This keeps the second $ in "$5 and $10" from closing math.
    )
"""

# The first matching alternative wins, so try $$ before $. VERBOSE lets us
# space out the patterns and comment them without matching that whitespace.
_CONTENT_PATTERN = re.compile(
    "|".join(
        (
            _CODE_BLOCK,
            _INLINE_CODE,
            _URL,
            _INLINE_PARENTHESES,
            _DISPLAY_BRACKETS,
            _DISPLAY_DOUBLE_DOLLAR,
            _INLINE_SINGLE_DOLLAR,
        )
    ),
    re.DOTALL | re.VERBOSE,
)


@dataclass(frozen=True)
class ContentPart:
    """Keep the original source and the content inside any math or code delimiters."""

    kind: Literal["markdown", "code", "url", "inline_math", "display_math"]
    source: str
    content: str


def parse_content(source: str) -> Iterator[ContentPart]:
    """Parse the reply so far. Unclosed math stays visible as ordinary text."""
    position = 0
    for match in _CONTENT_PATTERN.finditer(source):
        if position < match.start():
            text = source[position : match.start()]
            yield ContentPart("markdown", text, text)

        # Both delimiter styles have the same meaning for every interface.
        group = match.lastgroup
        original = match.group()
        if group in {"inline", "inline_dollar"}:
            yield ContentPart("inline_math", original, match[group])
        elif group in {"display", "display_dollar"}:
            yield ContentPart("display_math", original, match[group])
        elif group in {"inline_code", "code_block"}:
            yield ContentPart("code", original, match[group])
        elif group == "url":
            yield ContentPart("url", original, original)
        position = match.end()

    if position < len(source):
        text = source[position:]
        yield ContentPart("markdown", text, text)

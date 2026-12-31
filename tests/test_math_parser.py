import unittest

from agent_assistant.math.parser import ContentPart, parse_content


class MathParserTests(unittest.TestCase):
    def test_math_preserves_source_regardless_of_delimiter(self):
        for source, kind in (
            (r"\(x^2\)", "inline_math"),
            ("$x^2$", "inline_math"),
            (r"\[x^2\]", "display_math"),
            ("$$x^2$$", "display_math"),
        ):
            with self.subTest(source=source):
                self.assertEqual(list(parse_content(source)), [ContentPart(kind, source, "x^2")])

    def test_prices_dates_urls_and_code_stay_literal(self):
        source = "Pay $5 and $10 on 2026-12-31. https://example.org/$x$#top $2 `$y$`\n```\n$z$"
        parts = list(parse_content(source))
        self.assertEqual("".join(part.source for part in parts), source)
        self.assertEqual(
            [part.kind for part in parts if part.kind != "markdown"], ["url", "code", "code"]
        )

    def test_multiline_math_is_recognized_only_after_the_closing_delimiter(self):
        source = "Result: \\[\\frac{1}{\n1+x}\\]"
        for end in range(1, len(source)):
            partial = source[:end]
            self.assertEqual(
                list(parse_content(partial)), [ContentPart("markdown", partial, partial)]
            )
        self.assertEqual(list(parse_content(source))[-1].content, "\\frac{1}{\n1+x}")

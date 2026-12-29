import unittest
from unittest.mock import patch

import numpy as np

from agent_assistant.speech.synthesizer import SpeechSynthesizer
from agent_assistant.speech.text import speech_text


class SpeechTextTests(unittest.TestCase):
    def test_math_and_markdown(self):
        for written, spoken in [
            ("**3 * 4** = **12**", "3 times 4 equals 12"),
            ("2^3 / 4 = 2", "2 to the power of 3 divided by 4 equals 2"),
            ("2**-3=1/8", "2 to the power of negative 3 equals 1 divided by 8"),
            ("3.5×2÷7=1", "3.5 times 2 divided by 7 equals 1"),
            ("x² + y³ ≤ 10", "x squared plus y cubed is less than or equal to 10"),
            (r"$n \ge 1$ and $P(n)$", "n is greater than or equal to 1 and P(n)"),
            ("$5 and $7", "$5 and $7"),
            ("* 2 * 4\n* 3 / 2", "2 times 4 3 divided by 2"),
            ("a*b/c", "a times b divided by c"),
            ("3 - 5 = -2", "3 minus 5 equals negative 2"),
            (r"\(x \cdot y \geq 4\)", "x times y is greater than or equal to 4"),
            ("* **Ready**, *sir*! One*two. 😊", "Ready, sir! One two."),
            (
                "and/or 17/12/2026 https://x.org/2/3",
                "and/or 17/12/2026 https://x.org/2/3",
            ),
        ]:
            with self.subTest(written=written):
                self.assertEqual(speech_text(written), spoken)

    def test_all_engines_get_the_same_spoken_math(self):
        with patch("agent_assistant.speech.synthesizer._load_engine"):
            for name in ("pocket", "kokoro"):
                speaker = SpeechSynthesizer(engine=name)
                with patch.object(speaker, "_" + name) as render:
                    render.return_value = np.empty(0), 24000
                    speaker.render("**Answer** 6*7=42")
                    render.assert_called_once_with("Answer 6 times 7 equals 42")

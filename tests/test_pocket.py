import unittest
from unittest.mock import patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.main import run_console
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.voice_effects import apply_effect


class PocketTests(unittest.TestCase):
    def test_change_filter_without_reloading_model(self):
        x = np.sin(np.arange(24000, dtype=np.float32) * 0.1)
        with (
            patch("agent_assistant.speech_synthesizer.PocketEngine") as engine,
            patch("agent_assistant.speech_synthesizer.sd.play") as play,
            patch("builtins.input", side_effect=["/effect c", "/effect wrong", "/q"]),
        ):
            speaker = SpeechSynthesizer(engine="pocket", voice="alba", effect="A")
            engine.return_value.render.return_value = (x, 24000)
            speaker.speak("*Good morning*")
            self.assertIs(play.call_args.args[0], x)
            app = Application()
            app.speech_synthesizer = speaker
            run_console(app)
            self.assertEqual(speaker.effect, "C")
            speaker.speak("Again")
            engine.assert_called_once()
            self.assertFalse(np.array_equal(play.call_args.args[0], x))

    def test_filters_preserve_mono_and_limit_peaks(self):
        x = np.random.default_rng(42).standard_normal(24000).astype(np.float32) * 0.12
        for key in "BCDE":
            with self.subTest(key=key):
                y = apply_effect(x, 24000, key)
                self.assertEqual(y.ndim, 1)
                self.assertEqual(y.dtype, np.float32)
                self.assertTrue(np.isfinite(y).all())
                self.assertLessEqual(np.max(abs(y)), 0.951)
                self.assertGreater(np.std(y), 0.001)

    def test_missing_voice_has_setup_command(self):
        with self.assertRaisesRegex(FileNotFoundError, "setup_pocket.py missing"):
            SpeechSynthesizer(engine="pocket", voice="missing")

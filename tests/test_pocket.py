import unittest
from unittest.mock import patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.speech.effects import EFFECTS, apply_effect
from agent_assistant.speech.synthesizer import SpeechSynthesizer


class PocketTests(unittest.TestCase):
    def test_change_filter_without_reloading_model(self):
        x = np.sin(np.arange(24000, dtype=np.float32) * 0.1)
        with (
            patch("agent_assistant.speech.synthesizer.PocketEngine") as engine,
            patch("agent_assistant.speech.synthesizer.sd.play") as play,
        ):
            speaker = SpeechSynthesizer(engine="pocket", voice="alba", effect="A")
            engine.return_value.render.return_value = (x, 24000)
            speaker.speak("*Good morning*")
            self.assertIs(play.call_args.args[0], x)
            app = Application()
            app.speech_synthesizer = speaker
            app.speech_synthesizer.effect = "C"
            speaker.speak("Again")
            engine.assert_called_once()
            self.assertFalse(np.array_equal(play.call_args.args[0], x))

    def test_filters_preserve_mono_and_limit_peaks(self):
        x = np.random.default_rng(42).standard_normal(24000).astype(np.float32) * 0.12
        for key in EFFECTS.keys() - {"A"}:
            with self.subTest(key=key):
                y = apply_effect(x, 24000, key)
                self.assertEqual(y.ndim, 1)
                self.assertEqual(y.dtype, np.float32)
                self.assertTrue(np.isfinite(y).all())
                self.assertLessEqual(np.max(abs(y)), 0.951)
                self.assertGreater(np.std(y), 0.001)

    def test_missing_voice_has_setup_command(self):
        with self.assertRaisesRegex(FileNotFoundError, "setup_pocket.py missing"):
            SpeechSynthesizer(engine="pocket", voice="missing").render("Hello")

    def test_intensity_blends_the_original_with_the_processed_audio(self):
        x = np.sin(np.arange(24000, dtype=np.float32) * 0.1) * 0.2
        self.assertIs(apply_effect(x, 24000, "F", 0), x)
        wet = apply_effect(x, 24000, "F")
        mix = apply_effect(x, 24000, "F", 50)
        dry = np.pad(x, (0, wet.size - x.size))
        np.testing.assert_allclose(mix, 0.5 * (wet + dry), atol=1e-6)

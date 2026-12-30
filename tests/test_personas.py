import unittest
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.config import DEFAULT_PERSONA, PERSONAS, system_prompt
from agent_assistant.interfaces.cli import run_console
from agent_assistant.llm.conversation import Conversation
from agent_assistant.speech.synthesizer import SpeechSynthesizer


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.llm.chat.return_value = {"content": "Done", "tool_calls": []}
        self.chat = Conversation(self.llm, system_prompt(DEFAULT_PERSONA))
        self.speaker = Mock()
        self.interrupt = Mock()
        self.wake = Mock()

    def commands(self, *commands):
        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = [*commands, "/q"]
            app = Application()
            self.addCleanup(app.stop)
            app.conversation = self.chat
            app.wake_listener = self.wake
            app.interrupt = self.interrupt
            app.speech_synthesizer = self.speaker
            run_console(app)

        return output.getvalue()

    def test_list_and_invalid_choices_do_not_change_models(self):
        output = self.commands("/persona", "/persona unknown")
        for key in PERSONAS:
            self.assertIn(f"/persona {key}", output)

        self.llm.chat.assert_not_called()
        self.speaker.select_voice.assert_not_called()
        self.interrupt.assert_not_called()

    def test_switch_preserves_history_and_reset_preserves_persona(self):
        self.commands("remember this", "/persona AEGIS", "next", "/persona iris", "/reset")
        messages = self.llm.chat.call_args.args[0]
        self.assertTrue(
            messages[0]["content"].startswith(system_prompt("aegis") + "\n\nCurrent date")
        )
        self.assertEqual([m["content"] for m in messages[1:]], ["remember this", "Done", "next"])
        self.assertEqual(self.chat.system_prompt, system_prompt("iris"))
        self.assertEqual(self.chat.history, [])
        self.speaker.select_voice.assert_called_with(PERSONAS["iris"])
        self.assertEqual(self.interrupt.call_count, 5)  # Two prompts, two switches and reset.

    def test_wake_phrase_follows_each_selection(self):
        keys = ("iris", "aegis", "metis", "jarvis")
        output = self.commands(*(f"/persona {key}" for key in keys))
        phrases = [c.args[0].wake_phrase for c in self.wake.set_persona.call_args_list]
        self.assertEqual(phrases, ["Hey Iris", "Hey Aegis", "Hey Metis", "Hey Jarvis"])
        for phrase in phrases:
            self.assertIn(phrase, output)

    def test_detector_tokenizes_a_new_name_with_the_wake_model(self):
        from dataclasses import replace
        from pathlib import Path

        from agent_assistant.audio.detectors import WakeWordsDetector

        def read_keywords(**kwargs):
            return Path(kwargs["keywords_file"]).read_text(encoding="utf-8")

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("sentencepiece.SentencePieceProcessor") as tokenizer,
            patch("sherpa_onnx.KeywordSpotter", side_effect=read_keywords),
        ):
            encode = tokenizer.return_value.encode_as_pieces
            encode.return_value = ["▁HE", "Y", "▁N", "OVA"]
            detector = WakeWordsDetector(replace(PERSONAS["jarvis"], name="Nova"), 0.1)
            encode.assert_called_once_with("HEY NOVA")
            self.assertEqual(detector.model, "▁HE Y ▁N OVA\n")

    @patch("agent_assistant.speech.synthesizer.apply_effect")
    def test_effect_follows_persona_on_both_engines(self, effect):
        speaker = SpeechSynthesizer()
        samples = np.ones(100, dtype=np.float32)
        with (
            patch.object(speaker, "_pocket", return_value=(samples, 24000)),
            patch.object(speaker, "_kokoro", return_value=(samples, 24000)),
        ):
            for key, preset in (
                ("metis", "F"),
                ("iris", "A"),
                ("aegis", "G"),
                ("jarvis", "C"),
            ):
                speaker.select_voice(PERSONAS[key])
                speaker.render("Ready.")
                effect.assert_called_once_with(samples, 24000, preset, 100)
                effect.reset_mock()

    @patch("pathlib.Path.is_file", return_value=True)
    def test_blends_cache_styles_and_restore_original(self, exists):
        with patch("kokoro_onnx.Kokoro"):
            speaker = SpeechSynthesizer(engine="kokoro")

        speaker.model = model = Mock()
        model.get_voice_style.side_effect = lambda name: np.ones(3, dtype=np.float32)
        speaker.select_voice(PERSONAS["iris"])
        speaker._kokoro("Ready.")
        first = model.create.call_args.kwargs
        speaker._kokoro("Ready?")
        second = model.create.call_args.kwargs
        self.assertEqual(model.get_voice_style.call_count, 3)
        self.assertEqual(
            PERSONAS["iris"].blend,
            (("af_heart", 0.55), ("af_bella", 0.30), ("af_nicole", 0.15)),
        )
        np.testing.assert_allclose(first["voice"], 1)
        self.assertIs(first["voice"], second["voice"])
        self.assertGreater(second["speed"], first["speed"])
        speaker.select_voice(PERSONAS["aegis"])
        speaker._kokoro("Ready?")
        self.assertEqual(model.create.call_args.kwargs["lang"], "en-us")
        self.assertIsNot(model.create.call_args.kwargs["voice"], first["voice"])

    def test_missing_voice_keeps_current_prompt(self):
        self.speaker.select_voice.side_effect = FileNotFoundError("missing voice")
        self.assertIn("Keeping Jarvis", self.commands("/persona iris"))
        self.wake.set_persona.assert_not_called()
        self.assertEqual(self.chat.system_prompt, system_prompt(DEFAULT_PERSONA))

    @patch("pathlib.Path.is_file", return_value=True)
    def test_voice_changes_reuse_kokoro_and_echo_reference(self, exists):
        self.enterContext(patch("agent_assistant.speech.synthesizer.PocketEngine"))
        self.enterContext(patch("kokoro_onnx.Kokoro"))
        speaker = SpeechSynthesizer(engine="pocket")
        reference = speaker.playback
        speaker.select_voice(PERSONAS["aegis"])
        self.assertEqual(speaker.voice, "am_onyx")
        speaker.model = model = Mock()
        speaker.select_voice(PERSONAS["iris"])
        self.assertIs(speaker.model, model)
        self.assertEqual(speaker.voice, "af_heart")
        speaker.select_voice(PERSONAS["jarvis"])
        self.assertIs(speaker.playback, reference)
        self.assertEqual(speaker.engine, PERSONAS["jarvis"].engine)

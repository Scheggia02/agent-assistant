import unittest
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS, SYSTEM_PROMPT, system_prompt
from agent_assistant.conversation import Conversation
from agent_assistant.main import run_console
from agent_assistant.speech_synthesizer import SpeechSynthesizer


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.llm.chat.return_value = "Done"
        self.chat = Conversation(self.llm, SYSTEM_PROMPT)
        self.speaker = Mock()
        self.interrupt = Mock()
        self.wake = Mock()

    def commands(self, *commands):
        with (
            patch("agent_assistant.main.Terminal.session") as session,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = [*commands, "/q"]
            app = Application()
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
        self.commands(
            "remember this", "/persona TARS", "next", "/persona iris", "/reset"
        )
        messages = self.llm.chat.call_args.args[0].messages
        self.assertEqual(messages[0]["content"], system_prompt("tars"))
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["remember this", "Done", "next"]
        )
        self.assertEqual(
            self.chat.system_prompts, [{"role": "system", "content": system_prompt("iris")}]
        )
        self.assertEqual(self.chat.user_promps, [])
        self.speaker.select_voice.assert_called_with(PERSONAS["iris"])
        self.assertEqual(self.interrupt.call_count, 2)

    def test_wake_phrase_follows_each_selection(self):
        for key in ("tars", "iris", "jarvis"):
            profile = PERSONAS[key]
            self.assertEqual(
                profile.wake_tokens.replace(" ", "").replace("▁", " ").strip(),
                profile.wake_phrase.upper(),
            )
        output = self.commands("/persona tars", "/persona iris", "/persona jarvis")
        self.assertEqual(
            [c.args[0].wake_phrase for c in self.wake.set_persona.call_args_list],
            ["Hey TARS", "Hey Iris", "Hey Jarvis"],
        )
        self.assertIn("Hey Iris", output)

    @patch("pathlib.Path.is_file", return_value=True)
    def test_blends_cache_styles_and_restore_original(self, exists):
        with patch("agent_assistant.speech_synthesizer.Kokoro"):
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
        speaker.select_voice(PERSONAS["tars"])
        speaker._kokoro("Ready?")
        model.create.assert_called_with(
            "Ready?", voice="am_michael", lang="en-us", speed=1.0
        )

    def test_missing_voice_keeps_current_prompt(self):
        self.speaker.select_voice.side_effect = FileNotFoundError("missing voice")
        self.assertIn("Keeping Jarvis", self.commands("/persona iris"))
        self.wake.set_persona.assert_not_called()
        self.assertEqual(self.chat.system_prompts[0]["content"], SYSTEM_PROMPT)

    @patch("pathlib.Path.is_file", return_value=True)
    def test_voice_changes_reuse_kokoro_and_echo_reference(self, exists):
        self.enterContext(patch("agent_assistant.speech_synthesizer.PocketEngine"))
        self.enterContext(patch("agent_assistant.speech_synthesizer.Kokoro"))
        speaker = SpeechSynthesizer(engine="pocket")
        reference = speaker.playback
        speaker.select_voice(PERSONAS["tars"])
        self.assertEqual(speaker.voice, "am_michael")
        speaker.model = model = Mock()
        speaker.select_voice(PERSONAS["iris"])
        self.assertIs(speaker.model, model)
        self.assertEqual(speaker.voice, "af_heart")
        speaker.select_voice(PERSONAS["jarvis"])
        self.assertIs(speaker.playback, reference)
        self.assertEqual(speaker.engine, PERSONAS["jarvis"].engine)

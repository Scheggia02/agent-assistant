import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_assistant.application import Application
from agent_assistant.config import DEFAULT_MODEL, PERSONAS, system_prompt
from agent_assistant.interfaces.cli import run_console
from agent_assistant.preferences import Preferences


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "data/preferences.json"
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.dict(os.environ, OLLAMA_MODEL=""))

    def test_bad_values_do_not_hide_valid_settings(self):
        self.assertEqual(Preferences.load(self.path), Preferences())
        self.path.parent.mkdir()
        for content in ("{", "[]"):
            self.path.write_text(content)
            self.assertEqual(Preferences.load(self.path), Preferences())

        self.path.write_text(
            '{"model": [], "thinking": "off", "persona": "unknown", '
            '"microphone": true, "wake_microphone": 0, "tts_enabled": false}'
        )
        self.assertEqual(
            Preferences.load(self.path),
            Preferences(microphone=0, tts_enabled=False),
        )

    def test_failed_replace_keeps_old_file_and_session(self):
        Preferences(thinking=True).save(self.path)
        app = Application(self.path)
        self.addCleanup(app.stop)
        with patch.object(Path, "replace", side_effect=PermissionError):
            app.remember(thinking=False)

        self.assertFalse(app.preferences.thinking)
        self.assertTrue(Preferences.load(self.path).thinking)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def start(self, models=("test:latest",)):
        for name in (
            "SpeechRecognizer",
            "SpeechSynthesizer",
            "sd.check_input_settings",
        ):
            self.enterContext(patch(f"agent_assistant.application.{name}"))

        self.wake_factory = self.enterContext(patch("agent_assistant.application.WakeListener"))
        self.enterContext(patch("agent_assistant.application.whisper_backend", return_value="CPU"))
        client = self.enterContext(patch("agent_assistant.llm.ollama_client.Client")).return_value
        client.show.return_value.capabilities = ["completion", "thinking"]
        self.enterContext(
            patch(
                "agent_assistant.llm.ollama_client.OllamaClient.list_models",
                return_value=list(models),
            )
        )
        self.enterContext(
            patch("agent_assistant.application.input_devices", return_value={7: "USB microphone"})
        )
        app = Application(self.path)
        self.addCleanup(app.stop)
        app.start()
        app.wake_listener.active = False
        return app

    def test_startup_prefers_installed_default_or_sole_local_chat_model(self):
        for models, expected in [
            ([DEFAULT_MODEL, "other"], DEFAULT_MODEL),
            (["other:latest"], "other:latest"),
            (["first", "second"], ""),
            ([], ""),
            (["remote:cloud"], ""),
        ]:
            with self.subTest(models=models):
                app = self.start(models)
                llm = app.conversation.llm
                self.assertEqual(llm.model, expected)
                llm.client.pull.assert_not_called()
                self.assertFalse(self.path.exists())
                app.stop()

    def test_saved_choice_wins_over_installed_default(self):
        Preferences(model="saved").save(self.path)
        app = self.start([DEFAULT_MODEL, "saved:latest"])
        self.assertEqual(app.conversation.llm.model, "saved:latest")

    def test_aliases_share_one_selection_and_save_the_installed_tag(self):
        app = self.start(["local", "local:latest"])
        self.assertEqual(app.models, ["local:latest"])
        app.change_selection(model="local").result(2)
        self.assertEqual(Preferences.load(self.path).model, "local:latest")
        app.conversation.llm.client.show.assert_called_once_with("local:latest")

    def test_override_uses_show_even_if_listing_fails(self):
        app = Application(self.path)
        self.addCleanup(app.stop)
        with (
            patch.dict(os.environ, OLLAMA_MODEL="manual"),
            patch("agent_assistant.llm.ollama_client.Client") as factory,
        ):
            client = factory.return_value
            client.list.side_effect = ConnectionError("discovery unavailable")
            client.show.return_value.capabilities = ["completion"]
            app.start()

        client.show.assert_called_once_with("manual")
        self.assertEqual(app.conversation.llm.model, "manual")
        self.assertFalse(self.path.exists())

    def test_invalid_override_never_silently_substitutes_a_different_model(self):
        with patch.dict(os.environ, OLLAMA_MODEL="remote:cloud"):
            app = self.start([DEFAULT_MODEL])

        self.assertEqual(app.conversation.llm.model, "")
        app.conversation.llm.client.chat.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_rejected_switch_preserves_selection_and_preferences(self):
        app = self.start([DEFAULT_MODEL, "embed"])
        app.change_selection(model=DEFAULT_MODEL).result(2)
        llm = app.conversation.llm
        llm.client.show.return_value.capabilities = ["embedding"]
        with self.assertRaises(ValueError):
            app.change_selection(model="embed").result(2)

        self.assertEqual(llm.model, DEFAULT_MODEL)
        self.assertEqual(Preferences.load(self.path).model, DEFAULT_MODEL)

    def test_explicit_choices_survive_restart(self):
        app = self.start()
        with patch("agent_assistant.interfaces.cli.Terminal.session") as session:
            session.return_value.prompt.side_effect = [
                "/model test",
                "/think on",
                "/persona iris",
                "/tts off",
                "/mic USB microphone",
                "/live",
                "/model missing",
                "/reset",
                "/q",
            ]
            run_console(app)

        self.assertFalse(app.tts_enabled)
        app.stop()
        restored = self.start()
        self.assertEqual(restored.conversation.llm.model, "test:latest")
        self.assertTrue(restored.conversation.llm.thinking_enabled)
        self.assertFalse(restored.tts_enabled)
        self.assertEqual(restored.conversation.system_prompt, system_prompt("iris"))
        restored.speech_synthesizer.select_voice.assert_called_once_with(PERSONAS["iris"])
        restored.wake_listener.set_persona.assert_called_once_with(PERSONAS["iris"])
        restored.wake_listener.start.assert_not_called()
        self.assertIsNone(restored.audio_recorder.device)
        restored.prepare_microphone()
        self.assertEqual(restored.audio_recorder.device, 7)
        self.assertEqual(restored.preferences.microphone_name, "USB microphone")

    def test_override_and_missing_model_do_not_replace_saved_choice(self):
        Preferences(model="missing").save(self.path)
        with patch.dict(os.environ, OLLAMA_MODEL="temporary"):
            app = self.start()
            self.assertEqual(app.conversation.llm.model, "temporary")
            app.remember(tts_enabled=True)
            app.stop()

        restored = self.start([DEFAULT_MODEL, "another"])
        self.assertEqual(restored.conversation.llm.model, DEFAULT_MODEL)
        self.assertTrue(restored.tts_enabled)
        self.assertEqual(
            json.loads(self.path.read_text()), {"model": "missing", "tts_enabled": True}
        )

    def test_volume_round_trip_and_startup_preserve_zero(self):
        for volume in (0, 37, 100):
            Preferences(volume=volume).save(self.path)
            self.assertEqual(Preferences.load(self.path).volume, volume)
        Preferences(volume=0).save(self.path)
        self.assertEqual(self.start().speech_synthesizer.playback.volume, 0)

    def test_invalid_volume_is_ignored(self):
        self.path.parent.mkdir()
        for value in (True, "60", -1, 101, 2.5):
            self.path.write_text(json.dumps({"volume": value, "thinking": True}))
            self.assertEqual(Preferences.load(self.path), Preferences(thinking=True))

    def test_voice_settings_round_trip_and_validate_independently(self):
        from agent_assistant.audio.config import VoiceDetectionData

        custom = VoiceDetectionData(0, 100, 4000, 2000)
        Preferences(detection=custom).save(self.path)
        self.assertEqual(Preferences.load(self.path).detection, custom)
        self.start()
        self.assertEqual(self.wake_factory.call_args.kwargs["detection"], custom)

        self.path.write_text(
            json.dumps(
                {
                    "detection": {
                        "speech_sensitivity": True,
                        "wake_sensitivity": 90,
                        "silence_ms": 401,
                        "wait_ms": 11000,
                    }
                }
            )
        )
        self.assertEqual(
            Preferences.load(self.path).detection, VoiceDetectionData(wake_sensitivity=90)
        )

    def test_voice_overrides_survive_restart_and_reset_independently(self):
        from agent_assistant.speech.voices import VoiceSettings

        inventory = {"kokoro": ["am_echo", "am_onyx"], "pocket": ["alba"]}
        self.enterContext(
            patch("agent_assistant.preferences.installed_voices", return_value=inventory)
        )
        app = self.start()
        custom = VoiceSettings("kokoro", {"am_echo": 2, "am_onyx": 3}, 1.01, "I", 43)
        app.change_selection(persona="aegis").result(2)
        app.save_voice(custom).result(2)
        app.stop()
        restored = self.start()
        expected = custom.apply(PERSONAS["aegis"])
        self.assertEqual(expected.blend, (("am_echo", 0.4), ("am_onyx", 0.6)))
        restored.speech_synthesizer.select_voice.assert_called_once_with(expected)
        restored.change_selection(persona="iris").result(2)
        restored.speech_synthesizer.select_voice.assert_called_with(PERSONAS["iris"])
        restored.change_selection(persona="aegis").result(2)
        restored.speech_synthesizer.select_voice.assert_called_with(expected)
        restored.save_voice(VoiceSettings.from_profile(PERSONAS["aegis"])).result(2)
        self.assertIsNone(Preferences.load(self.path).voices)

    def test_invalid_or_missing_voices_fall_back_to_defaults(self):
        from agent_assistant.speech.voices import VoiceSettings

        self.path.parent.mkdir()
        self.path.write_text(
            json.dumps(
                {
                    "persona": "removed",
                    "voices": {
                        "iris": dict(
                            engine="kokoro",
                            weights={"af_heart": 1},
                            speed=1,
                            effect="A",
                            intensity=110,
                        ),
                        "aegis": dict(
                            engine="kokoro",
                            weights={"am_missing": 1},
                            speed=1,
                            effect="A",
                            intensity=50,
                        ),
                        "metis": dict(
                            engine="kokoro",
                            weights={"af_heart": 1},
                            speed=1,
                            effect="F",
                            intensity=68,
                        ),
                    },
                }
            )
        )
        with patch(
            "agent_assistant.preferences.installed_voices", return_value={"kokoro": ["af_heart"]}
        ):
            prefs = Preferences.load(self.path)
        self.assertIsNone(prefs.persona)
        self.assertEqual(
            prefs.voices, {"metis": VoiceSettings("kokoro", {"af_heart": 1}, 1, "F", 68)}
        )

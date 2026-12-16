import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np

from agent_assistant.main import main, run_chat
from agent_assistant.audio import AudioRecorder
from agent_assistant.speech_recognizer import SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer


class SpeechTests(unittest.TestCase):
    def test_only_manual_recordings_need_whisper_vad(self):
        audio = np.ones(48000, dtype=np.float32) * 0.125
        with (
            patch("agent_assistant.speech_recognizer.WhisperModel") as model,
            patch("agent_assistant.main.WakeListener") as listener,
            patch("agent_assistant.main.voice_window",
                  side_effect=lambda recorder, send: send(audio)),
            patch("builtins.input", side_effect=["/wake", "/v", "/q"]),
            patch("agent_assistant.main.spoken_reply") as reply,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            transcribe = model.return_value.transcribe
            transcribe.return_value = ([], None)
            wake = listener.return_value
            wake.stop.is_set.return_value = False
            wake.active = False
            wake.start.side_effect = lambda: listener.call_args.args[1](audio)
            run_chat(None, AudioRecorder(7), SpeechRecognizer(), None)
        self.assertEqual([c.kwargs["vad_filter"] for c in transcribe.call_args_list],
                         [False, True])
        self.assertIn("Whisper returned no text (1.00s, peak 0.1250)", output.getvalue())
        reply.assert_not_called()

    def test_piper_reuses_model_and_levels_audio(self):
        with (
            TemporaryDirectory() as folder,
            patch("agent_assistant.speech_synthesizer.PiperVoice.load") as load,
            patch("agent_assistant.speech_synthesizer.sd.play") as play,
        ):
            path = Path(folder) / "en_GB-jarvis-high.onnx"
            speaker = SpeechSynthesizer(path.parent, engine="piper", speed=1.1)
            path.touch()
            with self.assertRaises(FileNotFoundError):
                speaker.speak("Hello")
            path.with_suffix(".onnx.json").touch()
            model = load.return_value
            model.config.sample_rate = 22050
            model.config.length_scale = 1.1
            chunk = model.synthesize.return_value = []
            speaker.speak("...")
            play.assert_not_called()
            chunk.append(
                SimpleNamespace(audio_float_array=np.full(512, 0.15, dtype=np.float32))
            )
            speaker.speak("Hello")
            speaker.speak("Again")
            load.assert_called_once_with(path)
            self.assertEqual(
                model.synthesize.call_args.kwargs["syn_config"].length_scale, 1
            )
            self.assertEqual(play.call_args.kwargs["samplerate"], 22050)
            self.assertAlmostEqual(float(play.call_args.args[0][-1]), 0.1, places=2)

    def test_unknown_engine_gives_supported_choices(self):
        with self.assertRaisesRegex(ValueError, "piper or kokoro"):
            SpeechSynthesizer(engine="unknown")

    def test_speech_skips_emoji_and_preserves_numbers_and_word_boundaries(self):
        speaker = SpeechSynthesizer(engine="kokoro")
        speaker.speak("👨‍👩‍👧‍👦 👍🏽 🇮🇹 1️⃣ ❤️")
        self.assertIsNone(speaker.model)
        with (
            patch.object(speaker, "model") as model,
            patch("agent_assistant.speech_synthesizer.sd.play"),
        ):
            model.create.return_value = np.zeros(100, dtype=np.float32), 24000
            speaker.speak("🇮🇹 Rome😊is beautiful❤️!\n\nIt's 21°C at 3:15. 👍🏽")
            self.assertEqual(
                model.create.call_args.args[0], "Rome is beautiful! It's 21°C at 3:15."
            )

    def test_lewis_reuses_session_and_plays_at_native_rate(self):
        with (
            TemporaryDirectory() as folder,
            patch("agent_assistant.speech_synthesizer.Kokoro") as model,
            patch("agent_assistant.speech_synthesizer.sd.play") as play,
        ):
            root = Path(folder)
            speaker = SpeechSynthesizer(root, engine="kokoro")
            speaker.speak("   ")
            model.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                speaker.speak("Hello")
            for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
                (root / name).touch()
            samples = np.zeros(100, dtype=np.float32)
            model.return_value.create.return_value = samples, 24000
            speaker.speak("Hello")
            speaker.speak("Again")
            model.assert_called_once()
            model.return_value.create.assert_called_with(
                "Again", voice="bm_lewis", lang="en-gb", speed=1.0
            )
            play.assert_called_with(samples, samplerate=24000, blocking=True)

    def test_only_successful_voice_turns_speak_and_playback_failure_is_nonfatal(self):
        with (
            patch("agent_assistant.main.AudioRecorder"),
            patch(
                "agent_assistant.main.voice_window",
                side_effect=lambda recorder, send: send(np.ones(8)),
            ),
            patch("agent_assistant.main.SpeechRecognizer") as recognizer,
            patch("agent_assistant.main.SpeechSynthesizer") as speaker,
            patch("agent_assistant.main.OllamaClient") as llm,
            patch(
                "builtins.input",
                side_effect=["/v", "/voice", "/v", "/v", "typed", "/q"],
            ),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            recognizer.return_value.transcribe.side_effect = ["", "one", "two", "three"]
            replies = iter(
                ["first", ConnectionError("offline"), "third", "typed reply"]
            )

            def chat(messages, on_text=None):
                reply = next(replies)
                if isinstance(reply, Exception):
                    raise reply
                if on_text:
                    on_text(reply)
                return reply

            llm.return_value.chat.side_effect = chat
            speaker.return_value.speak.side_effect = [OSError("no output"), None]
            main()
        self.assertEqual(
            speaker.return_value.speak.call_args_list, [call("first"), call("third")]
        )
        self.assertIn("Assistant: first", output.getvalue())
        self.assertIn("no output", output.getvalue())
        self.assertIn("Assistant: typed reply", output.getvalue())
        history = llm.return_value.chat.call_args.args[0]
        self.assertEqual(
            [m["content"] for m in history[1:]],
            ["one", "first", "three", "third", "typed"],
        )

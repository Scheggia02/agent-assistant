import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio.config import WHISPER_THREADS
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.interfaces.cli import main, run_console
from agent_assistant.speech.recognizer import SpeechRecognizer
from agent_assistant.speech.synthesizer import SpeechSynthesizer


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch("agent_assistant.llm.ollama_client.OllamaClient.list_models", return_value=[])
        )
        self.enterContext(
            patch(
                "agent_assistant.application.AudioRecorder",
                side_effect=lambda: AudioRecorder(7),
            )
        )

    def test_text_startup_and_persona_changes_leave_voice_models_cold(self):
        app = Application()
        self.addCleanup(app.stop)
        with (
            patch("agent_assistant.application.OllamaClient") as llm,
            patch("agent_assistant.application.whisper_backend") as backend,
            patch("agent_assistant.application.SpeechRecognizer") as recognizer,
            patch("agent_assistant.application.input_devices") as devices,
            patch("agent_assistant.application.sd.default") as default,
            patch("agent_assistant.speech.synthesizer._load_engine") as load,
        ):
            llm.return_value.list_models.return_value = ["local"]
            llm.return_value.chat.return_value = {"content": "Done.", "tool_calls": []}
            app.start()
            app.change_selection(persona="iris").result(2)
            self.assertEqual(app.submit_text("Question").result(2), "Done.")
            app.tts_enabled = True
            devices.assert_not_called()
            self.assertFalse(default.mock_calls)
            backend.assert_not_called()
            recognizer.assert_not_called()
            load.assert_not_called()

            backend.return_value = "CPU"
            recognizer.return_value.transcribe.return_value = "Hello"
            load.return_value.create.return_value = (np.empty(0), 24000)
            for _ in range(2):
                app.submit_voice(np.ones(4800)).result(2)

            backend.assert_called_once()
            recognizer.assert_called_once()
            load.assert_called_once()
            self.assertEqual(load.call_args.args[1], "kokoro")
            self.assertEqual(load.return_value.create.call_count, 2)

    def test_failed_voice_load_does_not_break_text_or_poison_the_cache(self):
        app = Application()
        self.addCleanup(app.stop)
        with (
            patch("agent_assistant.application.OllamaClient") as llm,
            patch("agent_assistant.application.whisper_backend", return_value="CPU"),
            patch("agent_assistant.application.SpeechRecognizer") as recognizer,
            patch("agent_assistant.speech.synthesizer._load_engine") as load,
            patch.object(app.output, "error") as error,
        ):
            llm.return_value.list_models.return_value = ["local"]
            llm.return_value.chat.return_value = {"content": "Ready.", "tool_calls": []}
            app.start()
            app.change_selection(persona="tars").result(2)
            app.tts_enabled = True
            retry = Mock()
            retry.transcribe.return_value = "Again"
            recognizer.side_effect = [OSError("missing ASR"), retry]
            app.submit_voice(np.ones(8)).result(2)
            llm.return_value.chat.assert_not_called()
            self.assertIn("missing ASR", error.call_args.args[0])

            model = Mock()
            model.create.return_value = (np.empty(0), 24000)
            load.side_effect = [OSError("missing TTS"), model]
            self.assertEqual(app.submit_text("Hello").result(2), "Ready.")
            self.assertIn("missing TTS", error.call_args.args[0])
            self.assertEqual(app.conversation.history[-1]["content"], "Ready.")
            app.submit_voice(np.ones(8)).result(2)
            retry.transcribe.assert_called_once()
            model.create.assert_called_once()

    @patch("agent_assistant.hardware.sys.platform", "linux")
    @patch("agent_assistant.application.SpeechSynthesizer", new=Mock())
    @patch("agent_assistant.interfaces.cli.run_console")
    @patch("agent_assistant.application.SpeechRecognizer")
    def test_whisper_backend_selection(self, recognizer, chat):
        for enabled, device, precision in [
            ("0", "cpu", "int8"),
            ("1", "cuda", "float16"),
        ]:
            with patch.dict("os.environ", WHISPER_ROCM=enabled):
                main(preferences_path=None)
                _ = chat.call_args.args[0].speech_recognizer

            recognizer.assert_called_with(
                cpu_threads=WHISPER_THREADS,
                device=device,
                compute_type=precision,
                cpu_fallback=enabled == "1",
            )

    @patch("agent_assistant.application.whisper_backend", new=lambda: "ROCm")
    @patch("agent_assistant.application.SpeechSynthesizer", new=Mock())
    @patch("agent_assistant.interfaces.cli.run_console")
    @patch("faster_whisper.WhisperModel")
    def test_turbo_uses_local_model_and_keeps_english_on_fallback(self, model, chat):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.bin").touch()
            model.side_effect = [RuntimeError("GPU unavailable"), Mock()]
            with patch("agent_assistant.speech.recognizer.TURBO_DIR", root):
                main(preferences_path=None)
                recognizer = chat.call_args.args[0].speech_recognizer

            self.assertEqual([c.args[0] for c in model.call_args_list], [folder, folder])
            self.assertEqual(model.call_args.kwargs["device"], "cpu")
            recognizer.model.transcribe.return_value = (
                [SimpleNamespace(text="ok")],
                None,
            )
            audio = np.zeros(16000, dtype=np.float32)
            self.assertEqual(recognizer.transcribe(audio, vad_filter=False), "ok")
            recognizer.model.transcribe.assert_called_once_with(
                audio, language="en", beam_size=5, vad_filter=False
            )

    @patch("faster_whisper.WhisperModel")
    def test_gpu_load_failure_switches_to_cpu(self, model):
        model.side_effect = [RuntimeError("GPU unavailable"), Mock()]
        recognizer = SpeechRecognizer(
            device="cuda", compute_type="float16", cpu_threads=10, cpu_fallback=True
        )
        self.assertEqual(model.call_args_list[0].args, model.call_args_list[1].args)
        self.assertEqual(model.call_args.kwargs["device"], "cpu")
        self.assertEqual(model.call_args.kwargs["compute_type"], "int8")
        self.assertEqual(model.call_args.kwargs["cpu_threads"], 10)
        self.assertIsNotNone(recognizer.model)

    @patch("faster_whisper.WhisperModel")
    def test_retry_original_audio_after_partial_gpu_output(self, model):
        def broken_segments():
            yield SimpleNamespace(text="partial")
            raise RuntimeError("GPU out of memory")

        gpu, cpu = Mock(), Mock()
        model.side_effect = [gpu, cpu]
        gpu.transcribe.return_value = (broken_segments(), None)
        cpu.transcribe.return_value = ([SimpleNamespace(text="complete")], None)
        recognizer = SpeechRecognizer(
            device="cuda", compute_type="float16", cpu_threads=10, cpu_fallback=True
        )
        audio = np.zeros(16000, dtype=np.float32)
        for _ in range(2):
            self.assertEqual(recognizer.transcribe(audio, vad_filter=False), "complete")

        gpu.transcribe.assert_called_once()
        self.assertEqual(cpu.transcribe.call_count, 2)
        cpu.transcribe.assert_called_with(audio, language="en", beam_size=5, vad_filter=False)

    @patch("faster_whisper.WhisperModel")
    def test_benchmark_gpu_failure_does_not_fall_back(self, model):
        model.side_effect = RuntimeError("GPU unavailable")
        with self.assertRaises(RuntimeError):
            SpeechRecognizer(device="cuda", compute_type="float16", cpu_threads=10)

        model.assert_called_once()

    def test_manual_and_wake_use_the_same_microphone(self):
        devices = []
        app = Application()
        self.addCleanup(app.stop)
        recorder = AudioRecorder(7)
        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("agent_assistant.application.sd.check_input_settings"),
            patch("agent_assistant.application.input_devices", return_value={9: "USB Mic"}),
            patch("agent_assistant.application.AudioRecorder", return_value=recorder) as factory,
            patch("agent_assistant.application.SpeechRecognizer"),
            patch("agent_assistant.application.SpeechSynthesizer"),
            patch(
                "agent_assistant.interfaces.cli._talk",
                side_effect=lambda app: devices.append(app.audio_recorder.device),
            ),
        ):
            session.return_value.prompt.side_effect = ["/v", "/mic usb mic", "/voice", "/v", "/q"]
            app.start()
            run_console(app)

        factory.assert_called_once_with()
        self.assertIs(app.wake_listener.recorder, recorder)
        self.assertEqual(devices, [7, 9, 9])
        self.assertEqual(app.wake_listener.mic_label, 9)

    @patch("faster_whisper.WhisperModel")
    def test_filtered_quiet_voice_retries_once_with_vad(self, model):
        recognizer = SpeechRecognizer()
        audio = np.full(16000, 0.001, dtype=np.float32)
        decode = model.return_value.transcribe
        decode.side_effect = [
            ([], SimpleNamespace(duration_after_vad=0)),
            (
                [SimpleNamespace(text="Recovered")],
                SimpleNamespace(duration_after_vad=0.8),
            ),
        ]
        self.assertEqual(recognizer.transcribe(audio), "Recovered")
        self.assertEqual(decode.call_count, 2)
        self.assertTrue(decode.call_args.kwargs["vad_filter"])
        self.assertEqual(decode.call_args.kwargs["language"], "en")
        np.testing.assert_allclose(decode.call_args.args[0], audio * 8)

    @patch("faster_whisper.WhisperModel")
    def test_single_loud_click_is_not_retried(self, model):
        recognizer = SpeechRecognizer()
        audio = np.zeros(142560, dtype=np.float32)
        audio[800] = 0.3104
        decode = model.return_value.transcribe
        decode.return_value = ([], SimpleNamespace(duration_after_vad=0))
        self.assertEqual(recognizer.transcribe(audio), "")
        decode.assert_called_once()

    def test_only_manual_recordings_need_whisper_vad(self):
        audio = np.ones(48000, dtype=np.float32) * 0.125
        with (
            patch("faster_whisper.WhisperModel") as model,
            patch("agent_assistant.application.WakeListener") as listener,
            patch(
                "agent_assistant.interfaces.cli._talk",
                side_effect=lambda app: app.submit_voice(audio).result(2),
            ),
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("agent_assistant.application.Reply.run") as reply,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = ["/wake", "/v", "/q"]
            transcribe = model.return_value.transcribe
            transcribe.return_value = ([], None)
            wake = listener.return_value
            wake.stop.is_set.return_value = False
            wake.active = False
            wake.start.side_effect = lambda **kwargs: listener.call_args.args[1](audio).result(2)
            with patch("agent_assistant.application.SpeechSynthesizer"):
                main(preferences_path=None)

        self.assertEqual([c.kwargs["vad_filter"] for c in transcribe.call_args_list], [False, True])
        self.assertIn("Whisper returned no text (1.00s, peak 0.1250)", output.getvalue())
        reply.assert_not_called()

    def test_missing_voice_preserves_loaded_engine(self):
        from agent_assistant.config import PERSONAS

        with patch("agent_assistant.speech.synthesizer.PocketEngine"):
            speaker = SpeechSynthesizer(engine="pocket", voice="current")

        speaker.model = loaded = Mock()
        with (
            patch("pathlib.Path.is_file", return_value=False),
            self.assertRaises(FileNotFoundError),
        ):
            speaker.select_voice(PERSONAS["iris"])

        self.assertIs(speaker.model, loaded)
        self.assertEqual((speaker.engine, speaker.voice), ("pocket", "current"))

    def test_unknown_engine_gives_supported_choices(self):
        with self.assertRaisesRegex(ValueError, "pocket or kokoro"):
            SpeechSynthesizer(engine="unknown")

    def test_asterisks_are_silent_in_both_engines(self):
        for engine in ("pocket", "kokoro"):
            with patch("agent_assistant.speech.synthesizer._load_engine"):
                speaker = SpeechSynthesizer(engine=engine)

            with (
                self.subTest(engine=engine),
                patch.object(speaker, "_" + engine) as render,
            ):
                render.return_value = np.empty(0), 24000
                speaker.speak("***")
                render.assert_not_called()
                speaker.speak("* **Ready**, *sir*! One*two.")
                render.assert_called_once_with("Ready, sir! One two.")

    def test_speech_skips_emoji_and_preserves_numbers_and_word_boundaries(self):
        with (
            patch("kokoro_onnx.Kokoro"),
            patch("pathlib.Path.is_file", return_value=True),
        ):
            speaker = SpeechSynthesizer(engine="kokoro")

        speaker.speak("👨‍👩‍👧‍👦 👍🏽 🇮🇹 1️⃣ ❤️")
        self.assertIsNone(speaker.model)
        with (
            patch.object(speaker, "model") as model,
            patch("agent_assistant.speech.synthesizer.sd.play"),
        ):
            model.create.return_value = np.zeros(100, dtype=np.float32), 24000
            speaker.speak("🇮🇹 Rome😊is beautiful❤️!\n\nIt's 21°C at 3:15. 👍🏽")
            self.assertEqual(
                model.create.call_args.args[0], "Rome is beautiful! It's 21°C at 3:15."
            )

    def test_lewis_reuses_session_and_plays_at_native_rate(self):
        with (
            TemporaryDirectory() as folder,
            patch("kokoro_onnx.Kokoro") as model,
            patch("agent_assistant.speech.synthesizer.sd.play") as play,
        ):
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                SpeechSynthesizer(root, engine="kokoro").render("Hello")

            model.assert_not_called()
            for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
                (root / name).touch()

            speaker = SpeechSynthesizer(root, engine="kokoro")
            speaker.speak("   ")
            model.return_value.create.assert_not_called()
            samples = np.zeros(100, dtype=np.float32)
            model.return_value.create.return_value = samples, 24000
            speaker.speak("Hello")
            speaker.speak("Again")
            model.assert_called_once()
            model.return_value.create.assert_called_with(
                "Again", voice="bm_lewis", lang="en-gb", speed=1.0
            )
            play.assert_called_with(samples, samplerate=24000, blocking=True)

    def test_playback_failure_is_nonfatal_and_tts_off_silences_typed_reply(self):
        with (
            patch("agent_assistant.application.AudioRecorder"),
            patch(
                "agent_assistant.interfaces.cli._talk",
                side_effect=lambda app: app.submit_voice(np.ones(8)).result(2),
            ),
            patch("agent_assistant.application.SpeechRecognizer") as recognizer,
            patch("agent_assistant.application.SpeechSynthesizer") as speaker,
            patch("agent_assistant.application.OllamaClient") as llm,
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = [
                "/v",
                "/voice",
                "/v",
                "/v",
                "/tts off",
                "typed",
                "/q",
            ]
            recognizer.return_value.transcribe.side_effect = ["", "one", "two", "three"]
            llm.return_value.chat.side_effect = [
                {"content": "first", "tool_calls": []},
                ConnectionError("offline"),
                {"content": "third", "tool_calls": []},
                {"content": "typed reply", "tool_calls": []},
            ]
            speaker.return_value.render.side_effect = [OSError("no output"), None]
            main(preferences_path=None)

        self.assertEqual(
            [c.args[0] for c in speaker.return_value.render.call_args_list],
            ["first", "third"],
        )
        self.assertIn("first", output.getvalue())
        self.assertIn("no output", output.getvalue())
        self.assertIn("typed reply", output.getvalue())
        history = llm.return_value.chat.call_args.args[0]
        self.assertEqual(
            [m["content"] for m in history[1:]],
            ["one", "first", "three", "third", "typed"],
        )

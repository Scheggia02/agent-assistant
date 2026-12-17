import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from agent_assistant.main import main, run_chat
from agent_assistant.audio import AudioRecorder
from agent_assistant.audio_config import PUSH_TO_TALK_MIC, WHISPER_THREADS
from agent_assistant.speech_recognizer import SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer


class SpeechTests(unittest.TestCase):
    @patch("agent_assistant.hardware.sys.platform", "linux")
    @patch("agent_assistant.main.run_chat")
    @patch("agent_assistant.main.SpeechRecognizer")
    def test_whisper_backend_selection(self, recognizer, chat):
        for enabled, device, precision in [("0", "cpu", "int8"), ("1", "cuda", "float16")]:
            with patch.dict("os.environ", WHISPER_ROCM=enabled, WHISPER_MODEL="medium.en"):
                main()
            recognizer.assert_called_with(
                model_size="medium.en", cpu_threads=WHISPER_THREADS, device=device, compute_type=precision,
                cpu_fallback=enabled == "1",
            )

    @patch.dict("os.environ", WHISPER_MODEL="large-v3-turbo", WHISPER_ROCM="1")
    @patch("agent_assistant.main.run_chat")
    @patch("agent_assistant.speech_recognizer.WhisperModel")
    def test_turbo_uses_local_model_and_keeps_english_on_fallback(self, model, chat):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.bin").touch()
            model.side_effect = [RuntimeError("GPU unavailable"), Mock()]
            with patch("agent_assistant.speech_recognizer.TURBO_DIR", root):
                main()
            recognizer = chat.call_args.args[2]
            self.assertEqual([c.args[0] for c in model.call_args_list], [folder, folder])
            self.assertEqual(model.call_args.kwargs["device"], "cpu")
            recognizer.model.transcribe.return_value = ([SimpleNamespace(text="ok")], None)
            audio = np.zeros(16000, dtype=np.float32)
            self.assertEqual(recognizer.transcribe(audio, vad_filter=False), "ok")
            recognizer.model.transcribe.assert_called_once_with(
                audio, language="en", beam_size=5, vad_filter=False
            )

    @patch("agent_assistant.speech_recognizer.WhisperModel")
    def test_gpu_load_failure_switches_to_cpu(self, model):
        model.side_effect = [RuntimeError("GPU unavailable"), Mock()]
        recognizer = SpeechRecognizer("medium.en", "cuda", "float16", 10, cpu_fallback=True)
        self.assertEqual(model.call_args.args, ("medium.en",))
        self.assertEqual(model.call_args.kwargs["device"], "cpu")
        self.assertEqual(model.call_args.kwargs["compute_type"], "int8")
        self.assertEqual(model.call_args.kwargs["cpu_threads"], 10)
        self.assertIsNotNone(recognizer.model)

    @patch("agent_assistant.speech_recognizer.WhisperModel")
    def test_retry_original_audio_after_partial_gpu_output(self, model):
        def broken_segments():
            yield SimpleNamespace(text="partial")
            raise RuntimeError("GPU out of memory")

        gpu, cpu = Mock(), Mock()
        model.side_effect = [gpu, cpu]
        gpu.transcribe.return_value = (broken_segments(), None)
        cpu.transcribe.return_value = ([SimpleNamespace(text="complete")], None)
        recognizer = SpeechRecognizer("medium.en", "cuda", "float16", 10, cpu_fallback=True)
        audio = np.zeros(16000, dtype=np.float32)
        for _ in range(2):
            self.assertEqual(recognizer.transcribe(audio, vad_filter=False), "complete")
        gpu.transcribe.assert_called_once()
        self.assertEqual(cpu.transcribe.call_count, 2)
        cpu.transcribe.assert_called_with(audio, beam_size=5, vad_filter=False)

    @patch("agent_assistant.speech_recognizer.WhisperModel")
    def test_benchmark_gpu_failure_does_not_fall_back(self, model):
        model.side_effect = RuntimeError("GPU unavailable")
        with self.assertRaises(RuntimeError):
            SpeechRecognizer("medium.en", "cuda", "float16", 10)
        model.assert_called_once()

    def test_manual_mic_selection_is_independent(self):
        devices = []
        recorder = AudioRecorder(8)
        with (
            patch("builtins.input", side_effect=["/v", "/voice 9", "/v", "/q"]),
            patch("agent_assistant.main.voice_window",
                  side_effect=lambda mic, *_: devices.append(mic.device)),
        ):
            run_chat(None, recorder, Mock(), None)
        self.assertEqual(devices, [PUSH_TO_TALK_MIC, 9, 9])
        self.assertEqual(recorder.device, 8)

    @patch("agent_assistant.speech_recognizer.WhisperModel")
    def test_filtered_quiet_voice_retries_once_with_vad(self, model):
        recognizer = SpeechRecognizer("large-v3-turbo")
        audio = np.full(16000, 0.001, dtype=np.float32)
        decode = model.return_value.transcribe
        decode.side_effect = [
            ([], SimpleNamespace(duration_after_vad=0)),
            ([SimpleNamespace(text="Recovered")], SimpleNamespace(duration_after_vad=0.8)),
        ]
        self.assertEqual(recognizer.transcribe(audio), "Recovered")
        self.assertEqual(decode.call_count, 2)
        self.assertTrue(decode.call_args.kwargs["vad_filter"])
        self.assertEqual(decode.call_args.kwargs["language"], "en")
        np.testing.assert_allclose(decode.call_args.args[0], audio * 8)

    @patch("agent_assistant.speech_recognizer.WhisperModel")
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
            patch("agent_assistant.speech_recognizer.WhisperModel") as model,
            patch("agent_assistant.main.WakeListener") as listener,
            patch("agent_assistant.main.voice_window",
                  side_effect=lambda recorder, send, interrupt: send(audio).result(2)),
            patch("builtins.input", side_effect=["/wake", "/v", "/q"]),
            patch("agent_assistant.main.spoken_reply") as reply,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            transcribe = model.return_value.transcribe
            transcribe.return_value = ([], None)
            wake = listener.return_value
            wake.stop.is_set.return_value = False
            wake.active = False
            wake.start.side_effect = lambda: listener.call_args.args[1](audio).result(2)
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

    def test_piper_skips_lowpass_above_nyquist(self):
        speaker = SpeechSynthesizer(engine="piper")
        speaker.model = Mock()
        speaker.model.config = SimpleNamespace(sample_rate=16000, length_scale=1)
        speaker.model.synthesize.return_value = [
            SimpleNamespace(audio_float_array=np.ones(512, dtype=np.float32))
        ]
        samples, rate = speaker._piper("Hi")
        self.assertEqual(rate, 16000)
        np.testing.assert_allclose(samples, 0.5)

    def test_missing_voice_preserves_loaded_engine(self):
        from agent_assistant.config import PERSONAS

        speaker = SpeechSynthesizer(engine="piper", voice="current")
        speaker.model = loaded = Mock()
        with patch("pathlib.Path.is_file", return_value=False), self.assertRaises(FileNotFoundError):
            speaker.select_voice(PERSONAS["iris"])
        self.assertIs(speaker.model, loaded)
        self.assertEqual((speaker.engine, speaker.voice), ("piper", "current"))

    def test_unknown_engine_gives_supported_choices(self):
        with self.assertRaisesRegex(ValueError, "piper or kokoro"):
            SpeechSynthesizer(engine="unknown")

    def test_asterisks_are_silent_in_both_engines(self):
        for engine in ("piper", "kokoro"):
            speaker = SpeechSynthesizer(engine=engine)
            with self.subTest(engine=engine), patch.object(speaker, "_" + engine) as render:
                render.return_value = np.empty(0), 24000
                speaker.speak("***")
                render.assert_not_called()
                speaker.speak("* **Ready**, *sir*! One*two.")
                render.assert_called_once_with("Ready, sir! One two.")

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
                side_effect=lambda recorder, send, interrupt: send(np.ones(8)).result(2),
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

            def chat(messages, on_text_event=None):
                reply = next(replies)
                if isinstance(reply, Exception):
                    raise reply
                if on_text_event:
                    on_text_event(reply)
                return reply

            llm.return_value.chat.side_effect = chat
            speaker.return_value.render.side_effect = [OSError("no output"), None]
            main()
        self.assertEqual(
            [c.args[0] for c in speaker.return_value.render.call_args_list], ["first", "third"]
        )
        self.assertIn("Assistant: first", output.getvalue())
        self.assertIn("no output", output.getvalue())
        self.assertIn("Assistant: typed reply", output.getvalue())
        history = llm.return_value.chat.call_args.args[0]
        self.assertEqual(
            [m["content"] for m in history[1:]],
            ["one", "first", "three", "third", "typed"],
        )

import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio import AudioRecorder
from agent_assistant.config import PERSONAS
from agent_assistant.main import main, run_console
from agent_assistant.wake import FRAME_MS, SILENCE_MS, WakeListener


class WakeTests(unittest.TestCase):
    def setUp(self):
        self.send = Mock()
        self.wake = WakeListener(Mock(), self.send)
        self.wake.detector = Mock()
        self.wake.vad = Mock()
        self.wake._stream = MagicMock()
        self.wake._cue = Mock()
        self.frame = (np.ones(3840, dtype=np.float32), np.zeros(1280, dtype=np.int16))

    @patch("onnxruntime.InferenceSession")
    def test_silero_keeps_state_between_frames_and_resets_per_turn(self, session):
        from agent_assistant.wake import VAD_FRAME_SAMPLES, SpeechDetector

        detector = SpeechDetector()
        state = np.ones_like(detector.h)
        session.return_value.run.side_effect = [
            (np.array([[score]]), state, state) for score in (0.25, 0.75)
        ]
        score = detector.predict(self.frame[1], frame_size=VAD_FRAME_SAMPLES)
        self.assertEqual(score, 0.5)
        self.assertIs(session.return_value.run.call_args.args[1]["h"], state)
        detector.reset_states()
        self.assertFalse(detector.h.any())
        self.assertFalse(detector.c.any())

    def test_switch_restarts_active_listener_on_same_mic(self):
        self.wake.device = 7
        old = self.wake.thread = Mock()
        old.is_alive.return_value = True
        with patch.object(self.wake, "start") as start:
            self.wake.set_persona(PERSONAS["iris"])
            old.join.assert_called_once()
            start.assert_called_once()
        self.assertEqual(self.wake.device, 7)
        self.assertIsNone(self.wake.detector)
        self.assertEqual(self.wake.profile.wake_phrase, "Hey Iris")

    def test_switch_while_muted_stays_muted(self):
        with patch.object(self.wake, "start") as start:
            self.wake.set_persona(PERSONAS["tars"])
            start.assert_not_called()
        self.assertEqual(self.wake.profile.wake_phrase, "Hey TARS")

    @patch("agent_assistant.wake.sd.InputStream")
    def test_native_callback_buffers_are_copied_and_reframed(self, stream):
        wake = WakeListener(AudioRecorder(8), self.send)
        samples = np.linspace(-1, 1, 7680, dtype=np.float32)
        with wake._stream() as chunks:
            callback = stream.call_args.kwargs["callback"]
            for block in np.split(samples, [512, 1536, 3584, 4608]):
                data = block[:, None].copy()
                callback(data, len(data), None, None)
                data.fill(0)
            frames = wake._frames(chunks)
            first, pcm = next(frames)
            second, _ = next(frames)
            self.assertEqual(pcm.shape, (1280,))
            self.assertEqual(pcm.dtype, np.int16)
            np.testing.assert_array_equal(np.concatenate([first, second]), samples)
            stream.return_value.read.assert_not_called()

    @patch("agent_assistant.wake.sd.InputStream")
    def test_mute_without_microphone_data(self, stream):
        from threading import Event

        opened = Event()
        stream.return_value.__enter__.side_effect = opened.set
        wake = WakeListener(AudioRecorder(8), self.send)
        wake.detector = Mock()
        wake.start()
        self.assertTrue(opened.wait(2))
        wake.thread.join(timeout=0.1)
        self.assertTrue(wake.active)
        wake.mute()
        stream.return_value.__exit__.assert_called_once()
        self.send.assert_not_called()

    def test_keyword_match_works_during_playback_and_idle(self):
        playback = self.wake.playback = Mock()
        playback.suppress.side_effect = lambda pcm: pcm
        for active in (False, True):
            with self.subTest(active=active):
                playback.active = active
                self.wake._frames = Mock(return_value=[self.frame] * 3)
                self.wake.detector.predict.side_effect = [False, True]
                self.assertTrue(self.wake._wait())
        self.assertEqual(playback.suppress.call_count, 2)

    @patch("agent_assistant.wake.SpeechDetector")
    @patch("agent_assistant.wake.NameDetector")
    def test_all_profiles_use_named_wake(self, detector, vad):
        for profile in PERSONAS.values():
            self.wake.profile = profile
            self.wake._load()
            detector.assert_called_with(profile)
            self.assertIs(self.wake.vad, vad.return_value)

    @patch("builtins.print")
    def test_quiet_input_reported_once(self, output):
        self.wake._frames = Mock(return_value=[(np.zeros(3840), self.frame[1])] * 150)
        self.wake.detector.predict.return_value = False
        self.assertFalse(self.wake._wait())
        self.assertEqual(sum(" peak " in str(c) for c in output.call_args_list), 1)
        self.assertIn("Very quiet input", str(output.call_args_list))

    @patch("agent_assistant.wake.monotonic", side_effect=[0, 3.1])
    def test_missing_callbacks_do_not_claim_mic_ready(self, clock):
        from queue import Empty

        chunks = Mock()
        chunks.get.side_effect = Empty
        self.wake.recorder.sample_rate = 48000
        with self.assertRaisesRegex(RuntimeError, "No audio"):
            next(self.wake._frames(chunks))

    @patch("agent_assistant.wake.sd")
    def test_switch_only_wake_mic(self, sd):
        recorder = AudioRecorder(8)
        wake = WakeListener(recorder, self.send)
        with (
            patch.object(wake, "start"),
            patch("agent_assistant.main.Terminal.session") as session,
        ):
            session.return_value.prompt.side_effect = ["/wake 9", "/mute", "/wake", "/q"]
            app = Application()
            self.addCleanup(app.stop)
            app.audio_recorder = recorder
            app.wake_listener = wake
            run_console(app)
            self.assertEqual(wake.start.call_count, 2)
        with wake._stream():
            self.assertEqual(sd.InputStream.call_args.kwargs["device"], 9)
        self.assertEqual(recorder.device, 8)
        sd.check_input_settings.side_effect = ValueError("unsupported")
        with self.assertRaises(ValueError):
            wake.select_device(10)
        self.assertEqual(wake.device, 9)

    def test_one_turn_then_rearm_after_reply(self):
        self.wake._wait = Mock(side_effect=[True, False])
        self.wake._frames = Mock(return_value=[self.frame] * 30)
        silent_frames = (SILENCE_MS + FRAME_MS - 1) // FRAME_MS
        self.wake.vad.predict.side_effect = [1, 1] + [0] * silent_frames

        def reply(audio):
            self.assertEqual(len(audio), (2 + silent_frames) * 3840)
            self.wake._stream.return_value.__exit__.assert_called_once()
            self.wake._wait.assert_called_once()

        self.send.side_effect = reply
        self.wake._listen()
        self.wake._cue.assert_called_once()
        self.send.assert_called_once()
        self.assertEqual(self.wake._wait.call_count, 2)

    def test_pause_then_quieter_speech_stays_in_one_turn(self):
        scores = [0.8] + [0.0] * 15 + [0.3] * 20 + [0.0] * 18
        self.wake._frames = Mock(return_value=[self.frame] * len(scores))
        self.wake.vad.predict.side_effect = scores
        audio = self.wake._capture()
        self.assertEqual(len(audio), len(scores) * 3840)

    def test_weak_background_does_not_start_recording(self):
        self.wake._frames = Mock(return_value=[self.frame] * 51)
        self.wake.vad.predict.return_value = 0.3
        self.assertIsNone(self.wake._capture())

    def test_continuous_speech_never_submits_partial_request(self):
        self.wake._wait = Mock(side_effect=[True, False])
        self.wake._frames = Mock(return_value=[self.frame] * 751)
        self.wake.vad.predict.return_value = 1
        self.wake._listen()
        self.assertEqual(self.wake.vad.predict.call_count, 750)
        self.send.assert_not_called()

    def test_no_speech_times_out(self):
        self.wake._frames = Mock(return_value=[self.frame] * 51)
        self.wake.vad.predict.return_value = 0
        self.assertIsNone(self.wake._capture())
        self.assertEqual(self.wake.vad.predict.call_count, 50)

    def test_mute_drops_partial_turn(self):
        from threading import Event

        recording = Event()

        def frames(stream):
            yield self.frame
            recording.set()
            self.wake.stop.wait(2)

        self.wake._frames = frames
        self.wake._wait = Mock(return_value=True)
        self.wake.vad.predict.return_value = 1
        self.wake.start()
        self.assertTrue(recording.wait(2))
        self.wake.start()
        self.wake.mute()
        self.assertFalse(self.wake.active)
        self.wake._cue.assert_called_once()
        self.send.assert_not_called()

    def test_manual_pauses_wake_and_resumes_only_if_enabled(self):
        events = []

        def start():
            events.append("start")
            listener.active = True

        def mute():
            events.append("mute")
            listener.active = False

        with (
            patch("agent_assistant.application.DefaultAudioRecorder"),
            patch("agent_assistant.application.WakeListener") as factory,
            patch("agent_assistant.application.voice_window") as window,
            patch("agent_assistant.main.Terminal.session") as session,
        ):
            session.return_value.prompt.side_effect = ["/wake", "/v", "/mute", "/voice", "/q"]
            listener = factory.return_value
            listener.start.side_effect = start
            listener.mute.side_effect = mute
            window.side_effect = lambda *_: events.append("manual")
            with (
                patch("agent_assistant.application.SpeechRecognizer"),
                patch("agent_assistant.application.SpeechSynthesizer"),
                patch("agent_assistant.application.Conversation") as chat,
            ):
                main()
            chat.return_value.ask.assert_not_called()
        self.assertEqual(
            events,
            ["start", "mute", "manual", "start", "mute", "mute", "manual", "mute"],
        )

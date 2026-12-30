import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio.config import FRAME_MS, VoiceDetectionData
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.audio.wake import WakeListener
from agent_assistant.config import PERSONAS


class WakeTests(unittest.TestCase):
    def setUp(self):
        self.send = Mock()
        self.wake = WakeListener(Mock(), stop_playback_audio=Mock(), send=self.send)
        self.wake.wake_detector = Mock()
        self.wake.speech_detector = Mock()
        self.wake._open_microphone = MagicMock()
        self.wake._play_wake_tone = Mock()
        self.frame = (np.ones(3840, dtype=np.float32), np.full(1280, 8192, dtype=np.int16))

    @patch("onnxruntime.InferenceSession")
    def test_silero_keeps_state_between_frames_and_resets_per_turn(self, session):
        from agent_assistant.audio.detectors import SpeechDetector

        detector = SpeechDetector()
        state = np.ones_like(detector.hidden_state)
        session.return_value.run.side_effect = [
            (np.array([[score]]), state, state) for score in (0.25, 0.75)
        ]
        score = detector.predict(self.frame[1])
        self.assertEqual(score, 0.5)
        self.assertIs(session.return_value.run.call_args.args[1]["h"], state)
        detector.reset_states()
        self.assertFalse(detector.hidden_state.any())
        self.assertFalse(detector.cell_state.any())

    def test_switch_restarts_active_listener_on_same_mic(self):
        self.wake.recorder.device = 7
        old = self.wake.thread = Mock()
        old.is_alive.return_value = True
        with patch.object(self.wake, "start") as start:
            self.wake.set_persona(PERSONAS["iris"])
            old.join.assert_called_once()
            start.assert_called_once()

        self.assertEqual(self.wake.recorder.device, 7)
        self.assertIsNone(self.wake.wake_detector)
        self.assertEqual(self.wake.profile.wake_phrase, "Hey Iris")

    def test_switch_while_muted_stays_muted(self):
        with patch.object(self.wake, "start") as start:
            self.wake.set_persona(PERSONAS["metis"])
            start.assert_not_called()

        self.assertEqual(self.wake.profile.wake_phrase, "Hey Metis")

    @patch("agent_assistant.audio.wake.sd.InputStream")
    def test_native_callback_buffers_are_copied_and_reframed(self, stream):
        wake = WakeListener(AudioRecorder(8), stop_playback_audio=Mock(), send=self.send)
        samples = np.linspace(-1, 1, 7680, dtype=np.float32)
        with wake._open_microphone() as chunks:
            callback = stream.call_args.kwargs["callback"]
            for block in np.split(samples, [512, 1536, 3584, 4608]):
                data = block[:, None].copy()
                callback(data, len(data), None, None)
                data.fill(0)

            frames = wake._read_audio_frames(chunks)
            first, pcm = next(frames)
            second, _ = next(frames)
            self.assertEqual(pcm.shape, (1280,))
            self.assertEqual(pcm.dtype, np.int16)
            np.testing.assert_array_equal(np.concatenate([first, second]), samples)
            stream.return_value.read.assert_not_called()

    @patch("agent_assistant.audio.wake.sd.InputStream")
    def test_mute_without_microphone_data(self, stream):
        from threading import Event

        opened = Event()
        stream.return_value.__enter__.side_effect = opened.set
        wake = WakeListener(AudioRecorder(8), stop_playback_audio=Mock(), send=self.send)
        wake.wake_detector = Mock()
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
                self.wake._read_audio_frames = Mock(return_value=[self.frame] * 3)
                self.wake.wake_detector.predict.side_effect = [False, True]
                self.assertTrue(self.wake._wait_for_wake_phrase())

        self.assertEqual(playback.suppress.call_count, 2)

    @patch("agent_assistant.audio.wake.SpeechDetector")
    @patch("agent_assistant.audio.wake.WakeWordsDetector")
    def test_all_profiles_use_named_wake(self, detector, vad):
        self.wake.speech_detector = None
        for profile in PERSONAS.values():
            self.wake.profile = profile
            self.wake._load_wake_detectors()
            detector.assert_called_with(profile, 0.10)
            self.assertIs(self.wake.speech_detector, vad.return_value)

    @patch("builtins.print")
    def test_quiet_input_reported_once(self, output):
        self.wake._read_audio_frames = Mock(return_value=[(np.zeros(3840), self.frame[1])] * 150)
        self.wake.wake_detector.predict.return_value = False
        self.assertFalse(self.wake._wait_for_wake_phrase())
        self.assertEqual(sum(" peak " in str(c) for c in output.call_args_list), 1)
        self.assertIn("Very quiet input", str(output.call_args_list))

    @patch("agent_assistant.audio.wake.monotonic", side_effect=[0, 3.1])
    def test_missing_callbacks_do_not_claim_mic_ready(self, clock):
        from queue import Empty

        chunks = Mock()
        chunks.get.side_effect = Empty
        self.wake.recorder.sample_rate = 48000
        with self.assertRaisesRegex(RuntimeError, "No audio"):
            next(self.wake._read_audio_frames(chunks))

    @patch("agent_assistant.application.input_devices", return_value={7: "Headset", 8: "USB"})
    @patch("agent_assistant.application.sd.check_input_settings")
    def test_change_input_keeps_mode_and_rejects_bad_device(self, check, devices):
        app = Application()
        self.addCleanup(app.stop)
        app.audio_recorder = self.wake.recorder = AudioRecorder(8)
        app.wake_listener = self.wake
        self.wake.live = True
        self.wake.thread = Mock()
        with patch.object(self.wake, "start") as start:
            app.microphone("Headset")
            start.assert_called_once_with()
            self.assertTrue(self.wake.live)
            check.side_effect = ValueError("unsupported")
            with self.assertRaises(ValueError):
                app.microphone("8")

        self.assertEqual(self.wake.mic_label, 7)
        self.assertEqual(app.preferences.microphone, 7)

    def test_live_keeps_preroll_and_filters_playback_between_requests(self):
        playback = self.wake.playback = Mock(active=False)
        playback.suppress.return_value = np.zeros_like(self.frame[1])
        self.wake.speech_detector.predict.side_effect = lambda pcm: float(pcm.any())
        silence = (np.zeros_like(self.frame[0]), np.zeros_like(self.frame[1]))
        pause_frames = self.wake.detection_data.silence_ms // FRAME_MS

        def frames(stream):
            for _ in range(2):
                yield from [silence] * 25
                yield from [self.frame] * 3
                yield from [silence] * pause_frames
                playback.active = True
                yield from [self.frame] * 60
                playback.active = False

        self.wake._read_audio_frames = frames
        self.wake._run_live_mode()
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(playback.suppress.call_count, 120)
        self.wake.stop_playback_audio.assert_not_called()
        self.wake._open_microphone.assert_called_once()
        self.wake._play_wake_tone.assert_not_called()
        for call in self.send.call_args_list:
            audio = call.args[0]
            self.assertGreater(len(audio), (3 + pause_frames) * len(self.frame[1]))
            self.assertLess(len(audio), (28 + pause_frames) * len(self.frame[1]))

    def test_typed_turn_discards_partial_live_recording(self):
        self.wake.detection_data = VoiceDetectionData(silence_ms=400)
        self.wake.turn_pending = Mock(return_value=False)
        self.wake.speech_detector.predict.side_effect = lambda pcm: float(pcm.any())
        interrupted = (self.frame[0] * 0.5, self.frame[1] // 2)
        silence = (np.zeros_like(self.frame[0]), np.zeros_like(self.frame[1]))

        def frames(stream):
            yield from [interrupted] * 2
            self.wake.turn_pending.return_value = True
            yield interrupted
            yield from [silence] * 5
            self.send.assert_not_called()
            self.wake.turn_pending.return_value = False
            yield from [self.frame] * 2
            yield from [silence] * 5

        self.wake._read_audio_frames = frames
        self.wake._run_live_mode()
        self.send.assert_called_once()
        expected = np.repeat([0.25, 0.25, 0, 0, 0, 0, 0], len(self.frame[1]))
        np.testing.assert_array_equal(self.send.call_args.args[0], expected)

    def test_live_drops_partial_speech_on_mute(self):
        def frames(stream):
            yield self.frame
            yield self.frame
            self.wake.stop_requested.set()

        self.wake._read_audio_frames = frames
        self.wake.speech_detector.predict.return_value = 1
        self.wake._run_live_mode()
        self.send.assert_not_called()

    def test_one_turn_then_rearm_after_reply(self):
        self.wake._wait_for_wake_phrase = Mock(side_effect=[True, False])
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * 30)
        silent_frames = (VoiceDetectionData().silence_ms + FRAME_MS - 1) // FRAME_MS
        self.wake.speech_detector.predict.side_effect = [1, 1] + [0] * silent_frames

        def reply(audio):
            self.assertEqual(len(audio), (2 + silent_frames) * len(self.frame[1]))
            self.wake._open_microphone.return_value.__exit__.assert_called_once()
            self.wake._wait_for_wake_phrase.assert_called_once()

        self.send.side_effect = reply
        self.wake._run_listener()
        self.wake._play_wake_tone.assert_called_once()
        self.send.assert_called_once()
        self.assertEqual(self.wake._wait_for_wake_phrase.call_count, 2)

    def test_pause_then_quieter_speech_stays_in_one_turn(self):
        scores = [0.8] + [0.0] * 15 + [0.3] * 20 + [0.0] * 18
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * len(scores))
        self.wake.speech_detector.predict.side_effect = scores
        audio = self.wake._record_after_wake()
        self.assertEqual(len(audio), len(scores) * len(self.frame[1]))

    def test_weak_background_does_not_start_recording(self):
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * 51)
        self.wake.speech_detector.predict.return_value = 0.3
        self.assertIsNone(self.wake._record_after_wake())

    def test_continuous_speech_never_submits_partial_request(self):
        self.wake._wait_for_wake_phrase = Mock(side_effect=[True, False])
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * 751)
        self.wake.speech_detector.predict.return_value = 1
        self.wake._run_listener()
        self.assertEqual(self.wake.speech_detector.predict.call_count, 750)
        self.send.assert_not_called()

    def test_no_speech_times_out(self):
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * 51)
        self.wake.speech_detector.predict.return_value = 0
        self.assertIsNone(self.wake._record_after_wake())
        self.assertEqual(self.wake.speech_detector.predict.call_count, 50)

    def test_mute_drops_partial_turn(self):
        from threading import Event

        recording = Event()

        def frames(stream):
            yield self.frame
            recording.set()
            self.wake.stop_requested.wait(2)

        self.wake._read_audio_frames = frames
        self.wake._wait_for_wake_phrase = Mock(return_value=True)
        self.wake.speech_detector.predict.return_value = 1
        self.wake.start()
        self.assertTrue(recording.wait(2))
        self.wake.start()
        self.wake.mute()
        self.assertFalse(self.wake.active)
        self.wake._play_wake_tone.assert_called_once()
        self.send.assert_not_called()

    def test_manual_pauses_wake_and_resumes_only_if_enabled(self):
        events = []

        def start(**kwargs):
            events.append("start")
            listener.active = True

        def mute():
            events.append("mute")
            listener.active = False

        app = Application()
        self.addCleanup(app.stop)
        app.audio_recorder = AudioRecorder(7)
        app.wake_listener = listener = Mock(active=True)
        listener.start.side_effect = start
        listener.mute.side_effect = mute

        def capture():
            events.append("manual")

        app.push_to_talk(capture)
        app.mute()
        app.push_to_talk(capture)
        self.assertEqual(events, ["mute", "manual", "start", "mute", "mute", "manual"])

    def test_live_quiet_input_clears_on_signal_and_shutdown(self):
        from agent_assistant.audio.wake import INPUT_REPORT_MS

        def frames(stream):
            self.assertFalse(self.wake.ready)
            silent = (np.zeros(3840), self.frame[1])
            yield from [silent] * (INPUT_REPORT_MS // FRAME_MS)
            self.assertTrue(self.wake.ready)
            self.assertTrue(self.wake.is_input_quiet)
            yield self.frame
            self.assertFalse(self.wake.is_input_quiet)

        self.wake.speech_detector.predict.return_value = 0
        self.wake.live = True
        self.wake._read_audio_frames = frames
        self.wake.report_error = Mock()
        self.wake._run_listener()
        self.wake.report_error.assert_not_called()
        self.assertFalse(self.wake.ready)
        self.send.assert_not_called()

    def test_sensitivity_preserves_default_thresholds_and_adjusts_both_directions(self):
        defaults = VoiceDetectionData()
        self.assertEqual(defaults.speech_start, 0.45)
        self.assertEqual(defaults.speech_continue, 0.25)
        self.assertEqual(defaults.keyword_threshold, 0.10)
        low = VoiceDetectionData(speech_sensitivity=0, wake_sensitivity=0)
        high = VoiceDetectionData(speech_sensitivity=100, wake_sensitivity=100)
        for key in ("speech_start", "speech_continue", "keyword_threshold"):
            self.assertGreater(getattr(low, key), getattr(defaults, key))
            self.assertGreater(getattr(defaults, key), getattr(high, key))
            self.assertGreater(getattr(high, key), 0)

    def test_wake_and_live_use_custom_sensitivity_and_silence(self):
        self.wake.detection_data = VoiceDetectionData(speech_sensitivity=100, silence_ms=400)
        scores = [0.2, 0.2, 0.12] + [0.0] * 5
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * (len(scores) + 1))
        self.wake.speech_detector.predict.side_effect = scores
        audio = self.wake._record_after_wake()
        self.assertEqual(len(audio), len(scores) * len(self.frame[1]))

        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_array_equal(audio, 0.25)

        # Live keeps listening after submission and consumes the extra frame.
        self.wake.speech_detector.predict.side_effect = scores + [0.0]
        self.wake._run_live_mode()
        self.send.assert_called_once()
        np.testing.assert_array_equal(self.send.call_args.args[0], audio)

    def test_wait_for_speech_only_applies_after_wake(self):
        self.wake.detection_data = VoiceDetectionData(wait_ms=2000)
        self.wake._read_audio_frames = Mock(return_value=[self.frame] * 30)
        self.wake.speech_detector.predict.return_value = 0
        self.assertIsNone(self.wake._record_after_wake())
        self.assertEqual(self.wake.speech_detector.predict.call_count, 25)
        self.wake.speech_detector.predict.reset_mock()
        self.wake._run_live_mode()
        self.assertEqual(self.wake.speech_detector.predict.call_count, 30)
        self.send.assert_not_called()

    @patch("agent_assistant.audio.wake.WakeWordsDetector")
    def test_wake_sensitivity_can_change_while_waiting(self, detector):
        self.wake.wake_detector.predict.return_value = False
        detector.return_value.predict.return_value = True

        def frames(stream):
            yield self.frame
            self.wake.detection_data = VoiceDetectionData(wake_sensitivity=100)
            yield self.frame

        self.wake._read_audio_frames = frames
        self.assertTrue(self.wake._wait_for_wake_phrase())
        detector.assert_called_once_with(self.wake.profile, 0.02)
        detector.return_value.reset.assert_called_once()

    def test_timing_changes_apply_to_next_live_utterance(self):
        self.wake.detection_data = VoiceDetectionData(silence_ms=800)

        def frames(stream):
            yield self.frame
            yield self.frame
            self.wake.detection_data = VoiceDetectionData(silence_ms=400)
            yield from [self.frame] * 10

        self.wake._read_audio_frames = frames
        self.wake.speech_detector.predict.side_effect = [1, 1] + [0] * 10
        self.wake._run_live_mode()
        self.assertEqual(len(self.send.call_args.args[0]), 12 * len(self.frame[1]))

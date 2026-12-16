import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from agent_assistant.audio import AudioRecorder
from agent_assistant.main import run_chat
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

    def test_sustained_match_but_not_one_weak_spike(self):
        self.wake._frames = Mock(return_value=[self.frame] * 4)
        predict = self.wake.detector.predict
        predict.side_effect = [{"hey_jarvis": x} for x in (0.4, 0.01, 0.31, 0.35)]
        self.assertTrue(self.wake._wait())
        self.assertEqual(predict.call_count, 4)

    @patch("builtins.print")
    def test_quiet_input_reported_once(self, output):
        self.wake._frames = Mock(return_value=[(np.zeros(3840), self.frame[1])] * 150)
        self.wake.detector.predict.return_value = {"hey_jarvis": 0.02}
        self.assertFalse(self.wake._wait())
        self.assertEqual(sum("Best wake score" in str(c) for c in output.call_args_list), 1)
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
        with patch.object(wake, "start"), patch("builtins.input", side_effect=[
            "/wake 9", "/mute", "/wake", "/q"
        ]):
            from agent_assistant.main import _chat_loop
            _chat_loop(Mock(), recorder, Mock(), wake, Mock())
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

    def test_continuous_speech_stops_at_thirty_seconds(self):
        self.wake._frames = Mock(return_value=[self.frame] * 376)
        self.wake.vad.predict.return_value = 1
        self.assertEqual(len(self.wake._capture()), 30 * 48000)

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
            patch("agent_assistant.main.WakeListener") as factory,
            patch("agent_assistant.main.voice_window") as window,
            patch("builtins.input", side_effect=["/wake", "/v", "/mute", "/voice", "/q"]),
        ):
            listener = factory.return_value
            listener.start.side_effect = start
            listener.mute.side_effect = mute
            window.side_effect = lambda *_: events.append("manual")
            chat = Mock()
            run_chat(chat, Mock(), Mock(), Mock())
            chat.ask.assert_not_called()
        self.assertEqual(events, ["start", "mute", "manual", "start", "mute",
                                  "mute", "manual", "mute"])

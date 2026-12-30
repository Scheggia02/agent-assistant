import unittest
from unittest.mock import MagicMock, Mock

import numpy as np

from agent_assistant.audio.config import FRAME_MS, VoiceDetectionData
from agent_assistant.audio.wake import WakeListener, _LiveRecording


class LiveRecordingTests(unittest.TestCase):
    def test_speech_start_is_reported_once_and_settings_stay_fixed(self):
        recording = _LiveRecording()
        samples = np.zeros(1280, dtype=np.float32)
        original = VoiceDetectionData(silence_ms=800)
        updated = VoiceDetectionData(silence_ms=400)

        self.assertFalse(recording.add_frame(samples, 1.0, original))
        self.assertFalse(recording.is_recording)
        self.assertTrue(recording.add_frame(samples, 1.0, original))
        self.assertTrue(recording.is_recording)

        # A short pause and a slider change must not start a second recording.
        self.assertFalse(recording.add_frame(samples, 0.0, updated))
        self.assertFalse(recording.add_frame(samples, 1.0, updated))
        self.assertTrue(recording.is_recording)
        self.assertEqual(recording.detection_settings, original)

    def test_live_stops_playback_on_confirmation_before_submitting(self):
        stop = Mock()
        send = Mock()
        playback = Mock(active=True)
        playback.suppress.side_effect = lambda pcm: pcm
        settings = VoiceDetectionData(silence_ms=400)
        listener = WakeListener(
            Mock(),
            stop_playback_audio=stop,
            send=send,
            playback=playback,
            detection=settings,
            turn_pending=lambda: True,
        )
        listener._open_microphone = MagicMock()
        listener.speech_detector = Mock()
        pause_frames = settings.silence_ms // FRAME_MS
        listener.speech_detector.predict.side_effect = [1.0] * 4 + [0.0] * pause_frames
        frame = np.ones(3840, dtype=np.float32), np.ones(1280, dtype=np.int16)

        def frames(chunks):
            yield frame
            stop.assert_not_called()
            yield frame
            stop.assert_called_once_with()
            send.assert_not_called()
            # Simulate a slow playback shutdown while the user continues speaking.
            yield frame
            stop.assert_called_once_with()
            playback.active = False
            # Text generation can still be running after playback stops.
            yield from [frame] * (1 + pause_frames)

        listener._read_audio_frames = frames
        listener._run_live_mode()
        stop.assert_called_once_with()
        send.assert_called_once()

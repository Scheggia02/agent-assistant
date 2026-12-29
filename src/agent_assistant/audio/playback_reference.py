"""Use the outgoing voice as a reference for local wake-word detection."""

import numpy as np
from scipy.signal import correlate

from agent_assistant.audio.config import PCM16, SPEECH_HZ
from agent_assistant.audio.recorder import audio_level, resample_speech

ECHO_LOOKBACK_MS = 400
CLOCK_MARGIN_MS = 40
ECHO_PASSES = 2
MIN_ECHO_ENERGY = 1e-6
MIN_CORRELATION = 0.25


class PlaybackReference:
    """Track only the current sentence. No microphone audio is retained."""

    def __init__(self) -> None:
        self.volume = 100  # Speech output percent, sampled once per device callback.
        self._current = None

    @property
    def gain(self) -> float:
        return self.volume / 100

    def begin(self, samples: np.ndarray, rate: int) -> None:
        self.begin_prepared(resample_speech(samples, rate), rate)

    def begin_prepared(self, reference: np.ndarray, rate: int) -> None:
        self.position = 0
        self._current = (reference, rate)

    def end(self) -> None:
        self._current = None

    @property
    def active(self) -> bool:
        return self._current is not None

    @property
    def level(self) -> float:
        """Sample the latest 40 ms of playback without work on the output callback."""
        current = self._current
        if current is None:
            return 0.0
        reference, rate = current
        end = self.position * SPEECH_HZ // rate
        return audio_level(reference[max(0, end - SPEECH_HZ // 25) : end] * self.gain)

    def suppress(self, pcm: np.ndarray) -> np.ndarray:
        current = self._current
        if current is None or self.volume == 0:
            return pcm
        reference, rate = current
        # The output callback leads the mic by the device buffers and room delay.
        end = self.position * SPEECH_HZ // rate
        start = max(0, end - SPEECH_HZ * ECHO_LOOKBACK_MS // 1000)
        window = reference[start : end + SPEECH_HZ * CLOCK_MARGIN_MS // 1000]
        if len(window) < len(pcm):
            return pcm

        residual = pcm.astype(np.float32)
        # Subtract only strongly correlated copies. A second fit handles a
        # reflection or a fractional sample delay without gating the user's voice.
        for _ in range(ECHO_PASSES):
            matches = correlate(window, residual, mode="valid", method="fft")
            offset = int(np.argmax(np.abs(matches)))
            echo = window[offset : offset + len(pcm)]
            energy = float(echo @ echo)
            dot = float(matches[offset])
            if energy < MIN_ECHO_ENERGY or dot * dot <= MIN_CORRELATION**2 * energy * float(
                residual @ residual
            ):
                break
            residual -= echo * (dot / energy)
        return np.clip(residual, PCM16.min, PCM16.max).astype(np.int16)

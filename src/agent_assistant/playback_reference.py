"""Use the outgoing voice as a reference for local wake-word detection."""

from math import gcd

import numpy as np
from scipy.signal import correlate, resample_poly


class PlaybackReference:
    """Track only the current sentence. No microphone audio is retained."""

    def __init__(self):
        self._current = None

    def begin(self, samples, rate):
        divisor = gcd(rate, 16000)
        reference = resample_poly(samples, 16000 // divisor, rate // divisor)
        self.position = 0
        self._current = (reference, rate)

    def end(self):
        self._current = None

    @property
    def active(self):
        return self._current is not None

    def suppress(self, pcm):
        current = self._current
        if current is None:
            return pcm
        reference, rate = current
        # The output callback leads the mic by the device buffers and room delay.
        # Search the last 400 ms for a matching 80 ms frame, including a small
        # margin for clock drift and callback ordering across the two devices.
        end = self.position * 16000 // rate
        window = reference[max(0, end - 6400):end + 640]
        if len(window) < len(pcm):
            return pcm

        residual = pcm.astype(np.float32)
        # Subtract only strongly correlated copies. A second fit handles a
        # reflection or a fractional sample delay without gating the user's voice.
        for _ in range(2):
            matches = correlate(window, residual, mode="valid", method="fft")
            offset = int(np.argmax(np.abs(matches)))
            echo = window[offset:offset + len(pcm)]
            energy = float(echo @ echo)
            dot = float(matches[offset])
            if energy < 1e-6 or dot * dot <= 0.25**2 * energy * float(residual @ residual):
                break
            residual -= echo * (dot / energy)
        return np.clip(residual, -32768, 32767).astype(np.int16)

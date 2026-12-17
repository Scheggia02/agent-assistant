from math import gcd

import numpy as np
from scipy.signal import resample_poly

from agent_assistant.audio_config import INPUT_HZ, SPEECH_HZ


def resample_speech(audio, sample_rate):
    """Convert either microphone or playback audio to the detector rate."""
    divisor = gcd(sample_rate, SPEECH_HZ)
    return resample_poly(audio, SPEECH_HZ // divisor, sample_rate // divisor)


class AudioRecorder:
    def __init__(self, device: int | None, sample_rate: int = INPUT_HZ):
        self.device = device
        self.sample_rate = sample_rate

    def resample(self, audio: np.ndarray) -> np.ndarray:
        return resample_speech(audio, self.sample_rate)

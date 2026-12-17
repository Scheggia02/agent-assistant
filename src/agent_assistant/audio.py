from math import gcd

import numpy as np
import sounddevice as sd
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

    def record(self, duration: float) -> np.ndarray:
        print("Recording started, speak now...")
        audio = sd.rec(
            frames=int(self.sample_rate * duration),
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )

        sd.wait()
        print("Recording ended.")
        return np.squeeze(audio, 1)

    def resample(self, audio: np.ndarray) -> np.ndarray:
        return resample_speech(audio, self.sample_rate)

import numpy as np
import sounddevice as sd
from math import gcd
from scipy.signal import resample_poly

class AudioRecorder:
    def __init__(self, device: int, sample_rate: int = 48000):
        self.device = device
        self.sample_rate = sample_rate

    def record(self, duration: float) -> np.ndarray:
        print("Recording started, speak now...")
        audio = sd.rec(
            frames = int(self.sample_rate * duration),
            samplerate = self.sample_rate,
            channels = 1,
            dtype = "float32",
            device = self.device)

        sd.wait()
        print("Recording ended.")
        return np.squeeze(audio, 1)

    def resample(self, audio: np.ndarray) -> np.ndarray:
        TARGET_HZ = 16000
        divisor = gcd(self.sample_rate, TARGET_HZ)

        up = TARGET_HZ // divisor
        down = self.sample_rate // divisor 
        return resample_poly(audio, up=up, down=down) 
        

from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from agent_assistant.audio_config import INPUT_HZ, SPEECH_HZ


def resample_speech(audio, sample_rate):
    """Convert either microphone or playback audio to the detector rate."""
    divisor = gcd(sample_rate, SPEECH_HZ)
    return resample_poly(audio, SPEECH_HZ // divisor, sample_rate // divisor)

def print_platform_default_devices():
    input_device, output_device = sd.default.device
    input_info, output_info = sd.query_devices(input_device), sd.query_devices(output_device)

    print()
    print(f"Default input device id: {input_info['index']}, Name: {input_info['name']}")
    print(f"Default output device id: {output_info['index']}, Name: {output_info['name']}")
    print()
    
class AudioRecorder:
    def __init__(self, device: int | None, sample_rate: int = INPUT_HZ):
        self.device = device
        self.sample_rate = sample_rate

    def resample(self, audio: np.ndarray) -> np.ndarray:
        return resample_speech(audio, self.sample_rate)

class DefaultAudioRecorder(AudioRecorder):
    def __init__(self):
        input_device, _ = sd.default.device
        super().__init__(input_device, INPUT_HZ)
        print_platform_default_devices()
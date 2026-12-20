from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from agent_assistant.audio_config import INPUT_HZ, SPEECH_HZ


def resample_speech(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert either microphone or playback audio to the detector rate."""
    divisor = gcd(sample_rate, SPEECH_HZ)
    return resample_poly(audio, SPEECH_HZ // divisor, sample_rate // divisor)


def input_devices() -> dict[int, str]:
    return {
        device["index"]: device["name"]
        for device in sd.query_devices()
        if device["max_input_channels"] > 0
    }


def find_microphone(devices: dict[int, str], query: str, *, saved_id: int | None = None) -> int:
    if query.isdecimal() and saved_id is None:
        if int(query) in devices:
            return int(query)
        raise ValueError("Unknown input ID. Use /mic to list devices.")

    name = query.casefold()
    matches = [i for i, label in devices.items() if label.casefold() == name]
    if saved_id is not None and saved_id in matches:
        return saved_id
    if not matches and saved_id is None:
        matches = [i for i, label in devices.items() if name in label.casefold()]
    if not matches:
        raise ValueError(f"No input named '{query}'. Use /mic to list devices.")
    if len(matches) > 1:
        raise ValueError(f"Multiple inputs match. Use /mic with one of these IDs: {matches}")
    return matches[0]


class AudioRecorder:
    def __init__(self, device: int | None, sample_rate: int = INPUT_HZ) -> None:
        self.device = device
        self.sample_rate = sample_rate

    def resample(self, audio: np.ndarray) -> np.ndarray:
        return resample_speech(audio, self.sample_rate)


class DefaultAudioRecorder(AudioRecorder):
    def __init__(self) -> None:
        input_device, _ = sd.default.device
        super().__init__(input_device, INPUT_HZ)

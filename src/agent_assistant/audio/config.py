"""Shared audio settings. Device numbers are local sounddevice input IDs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent_assistant.hardware import CPU_THREADS

MODEL_ROOT = Path(__file__).resolve().parents[3] / "models"
INPUT_HZ = 48_000
SPEECH_HZ = 16_000  # Required by Whisper and the wake detectors.
PCM16 = np.iinfo(np.int16)
PCM16_SCALE = abs(PCM16.min)

WHISPER_THREADS = CPU_THREADS
POCKET_THREADS = min(4, CPU_THREADS)

FRAME_MS = 80
SILENCE_RANGE_MS = (400, 4000)
WAIT_RANGE_MS = (2000, 10000)


@dataclass(frozen=True)
class VoiceDetectionData:
    """Hands-free sensitivity percentages and durations in whole audio frames (ms)."""

    speech_sensitivity: int = 50
    wake_sensitivity: int = 50
    silence_ms: int = 1440
    wait_ms: int = 4000

    # Higher sensitivity lowers the required score. Keep thresholds above zero
    # and keep the original detector scores at the midpoint of each slider.
    @property
    def speech_start(self) -> float:
        return round(0.45 + (50 - self.speech_sensitivity) * 0.006, 3)

    @property
    def speech_continue(self) -> float:
        return round(0.25 + (50 - self.speech_sensitivity) * 0.003, 3)

    @property
    def keyword_threshold(self) -> float:
        return round(0.10 + (50 - self.wake_sensitivity) * 0.0016, 4)

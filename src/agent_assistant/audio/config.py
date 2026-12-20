"""Shared audio settings. Device numbers are local sounddevice input IDs."""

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

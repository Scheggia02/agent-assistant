"""Shared audio settings. Device numbers are local sounddevice input IDs."""

import sys
from pathlib import Path

import numpy as np

from .hardware import CPU_THREADS

MODEL_ROOT = Path(__file__).resolve().parents[2] / "models"
WAKE_MIC = None if sys.platform == "win32" else 8
PUSH_TO_TALK_MIC = None if sys.platform == "win32" else 7
INPUT_HZ = 48_000
SPEECH_HZ = 16_000  # Required by Whisper and the wake detectors.
PCM16 = np.iinfo(np.int16)
PCM16_SCALE = abs(PCM16.min)

WHISPER_THREADS = CPU_THREADS
POCKET_THREADS = min(4, CPU_THREADS)

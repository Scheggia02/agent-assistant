"""Voice effect presets. Edit the values here and restart to retune them."""

from functools import lru_cache
from itertools import pairwise

import numpy as np
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    HighpassFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,  # pyright: ignore[reportPrivateImportUsage] - public re-export
    PitchShift,
    Reverb,
)
from scipy.signal import butter, sosfilt

EFFECTS = {
    "A": "Original",
    "B": "Deep",
    "C": "Intercom",
    "D": "Android",
    "E": "Halo",
    "F": "Soft Focus",
    "G": "Command",
    "H": "Broadcast",
    "I": "Comms",
    "J": "Warm",
    "K": "Vintage",
    "L": "Synthetic",
}


# Preset definitions store settings only. Each sentence gets fresh filter state.
BASE = (
    (HighpassFilter, {"cutoff_frequency_hz": 82}),
    (
        Compressor,
        {"threshold_db": -19, "ratio": 2.2, "attack_ms": 14, "release_ms": 100},
    ),
)
STUDIO = (
    (HighpassFilter, {"cutoff_frequency_hz": 78}),
    (Compressor, {"threshold_db": -21, "ratio": 2.3, "attack_ms": 10, "release_ms": 100}),
)
PRESETS = {
    "B": (
        (PitchShift, {"semitones": -4}),
        *BASE,
        (LowShelfFilter, {"cutoff_frequency_hz": 400, "gain_db": 3}),
    ),
    "C": (
        (HighpassFilter, {"cutoff_frequency_hz": 630}),
        (PeakFilter, {"cutoff_frequency_hz": 1550, "gain_db": 8, "q": 1.6}),
        (Distortion, {"drive_db": 19}),
        (LowpassFilter, {"cutoff_frequency_hz": 2900}),
        (HighpassFilter, {"cutoff_frequency_hz": 500}),
        (Delay, {"delay_seconds": 0.055, "feedback": 0.14, "mix": 0.18}),
    ),
    "D": (
        *BASE,
        (Delay, {"delay_seconds": 0.009, "feedback": 0.36, "mix": 0.25}),
    ),
    "E": (
        (Chorus, {"rate_hz": 0.54, "depth": 0.34, "centre_delay_ms": 19, "mix": 0.38}),
        (Delay, {"delay_seconds": 0.20, "feedback": 0.26, "mix": 0.25}),
        (
            Reverb,
            {"room_size": 0.72, "damping": 0.62, "wet_level": 0.35, "dry_level": 0.96},
        ),
    ),
    "F": (
        *STUDIO,
        (PeakFilter, {"cutoff_frequency_hz": 340, "gain_db": 2, "q": 0.7}),
        (PeakFilter, {"cutoff_frequency_hz": 5800, "gain_db": -2.8, "q": 1.2}),
        (Delay, {"delay_seconds": 0.041, "feedback": 0.08, "mix": 0.07}),
    ),
    "G": (
        *STUDIO,
        (LowShelfFilter, {"cutoff_frequency_hz": 190, "gain_db": 4}),
        (PeakFilter, {"cutoff_frequency_hz": 420, "gain_db": -2, "q": 1}),
        (PeakFilter, {"cutoff_frequency_hz": 2800, "gain_db": 3, "q": 0.8}),
        (Compressor, {"threshold_db": -25, "ratio": 4, "attack_ms": 6, "release_ms": 85}),
    ),
    "H": (
        *STUDIO,
        (LowShelfFilter, {"cutoff_frequency_hz": 200, "gain_db": 3}),
        (PeakFilter, {"cutoff_frequency_hz": 2450, "gain_db": 2.3, "q": 0.9}),
        (Compressor, {"threshold_db": -24, "ratio": 3, "attack_ms": 8, "release_ms": 95}),
    ),
    "I": (
        *STUDIO,
        (HighpassFilter, {"cutoff_frequency_hz": 230}),
        (PeakFilter, {"cutoff_frequency_hz": 1700, "gain_db": 4.5, "q": 1}),
        (LowpassFilter, {"cutoff_frequency_hz": 5200}),
        (Delay, {"delay_seconds": 0.012, "feedback": 0.19, "mix": 0.21}),
    ),
    "J": (
        *BASE,
        (LowShelfFilter, {"cutoff_frequency_hz": 380, "gain_db": 2.5}),
        (LowpassFilter, {"cutoff_frequency_hz": 6500}),
    ),
    "K": (
        (HighpassFilter, {"cutoff_frequency_hz": 440}),
        (Distortion, {"drive_db": 12}),
        (LowpassFilter, {"cutoff_frequency_hz": 3100}),
    ),
    "L": (
        *BASE,
        (Chorus, {"rate_hz": 0.65, "depth": 0.24, "centre_delay_ms": 8, "mix": 0.32}),
        (Delay, {"delay_seconds": 0.018, "feedback": 0.3, "mix": 0.18}),
    ),
}

# Android vocoder
CARRIERS_HZ = (134, 201)
HARMONICS = 47
HARMONIC_DECAY = 0.6
BAND_COUNT = 20
BAND_RANGE_HZ = (105, 8200)
FILTER_ORDER = 2
ENVELOPE_HZ = 38
CONSONANT_HZ = 4400
ANDROID_DRY = 0.18
ANDROID_ROBOT = 0.82
ANDROID_CONSONANTS = 0.65

# Halo pitch layers (semitones, gain)
HALO_LAYERS = ((2.5, 0.84), (7, 0.52))
HALO_DRY = 0.18

TAIL_SECONDS = 0.24
HALO_TAIL_SECONDS = 1.55
TAIL_THRESHOLD = 0.001
FADE_SECONDS = 0.01
PEAK_LIMIT = 0.95
LEVEL_FLOOR = 1e-7


@lru_cache(maxsize=1)
def _bands(rate):
    # The two integer frequencies repeat every second. Cache one cycle per band.
    t = np.arange(rate) / rate
    carrier = np.zeros(rate)
    for frequency in CARRIERS_HZ:
        for harmonic in range(1, HARMONICS + 1):
            carrier += np.sin(2 * np.pi * frequency * harmonic * t) / harmonic**HARMONIC_DECAY
    edges = np.geomspace(*BAND_RANGE_HZ, BAND_COUNT + 1)
    bands = []
    for lo, hi in pairwise(edges):
        band = butter(FILTER_ORDER, (lo, hi), btype="bandpass", fs=rate, output="sos")
        cycle = np.asarray(sosfilt(band, np.tile(carrier, 2)))[rate:]
        bands.append((band, cycle / cycle.std()))
    return bands


def _android(x, rate):
    smooth = butter(FILTER_ORDER, ENVELOPE_HZ, fs=rate, output="sos")
    robot = np.zeros_like(x)
    for band, cycle in _bands(rate):
        envelope = sosfilt(smooth, np.abs(sosfilt(band, x)))
        robot += envelope * np.resize(cycle, x.size)
    consonants = sosfilt(
        butter(FILTER_ORDER, CONSONANT_HZ, btype="highpass", fs=rate, output="sos"), x
    )
    return ANDROID_DRY * x + ANDROID_ROBOT * robot + ANDROID_CONSONANTS * np.asarray(consonants)


def apply_effect(x: np.ndarray, rate: int, key: str, intensity: int = 100) -> np.ndarray:
    """Mix the original voice and the processed signal at the requested percentage."""
    if not 0 <= intensity <= 100:
        raise ValueError("Effect intensity must be between 0 and 100")
    if key == "A" or not intensity or not x.size:
        return x
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {key}")
    board = Pedalboard([plugin(**settings) for plugin, settings in PRESETS[key]])
    y = x
    if key == "D":
        y = _android(x, rate)
    elif key == "E":
        y = HALO_DRY * x
        for semitones, gain in HALO_LAYERS:
            y += gain * PitchShift(semitones=semitones)(x, rate)

    # Flush the filters, then trim inaudible padding between streamed sentences.
    padding = round(rate * (HALO_TAIL_SECONDS if key == "E" else TAIL_SECONDS))
    y = board(np.pad(y.astype(np.float32), (0, padding)), rate)
    tail = np.flatnonzero(np.abs(y[x.size :]) > TAIL_THRESHOLD)
    y = y[: x.size + (tail[-1] + 1 if tail.size else 0)]
    fade = min(round(rate * FADE_SECONDS), y.size)
    if fade:
        y[-fade:] *= np.linspace(1, 0, fade)
    rms = np.sqrt(np.mean(y[: x.size] ** 2))
    y *= min(
        np.sqrt(np.mean(x**2)) / max(rms, LEVEL_FLOOR),
        PEAK_LIMIT / max(np.max(np.abs(y)), LEVEL_FLOOR),
    )
    if intensity < 100:
        y *= intensity / 100
        y[: x.size] += x * (1 - intensity / 100)
    return y

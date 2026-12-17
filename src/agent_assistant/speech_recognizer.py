import os

import numpy as np
from faster_whisper import WhisperModel

from .audio_config import MODEL_ROOT, SPEECH_HZ

TURBO_MODEL = "large-v3-turbo"
TURBO_DIR = MODEL_ROOT / "whisper" / TURBO_MODEL
TURBO_LANGUAGE = "en"
BEAM_SIZE = 5
STANDALONE_THREADS = 4

# Retry only when the speech filter discarded sustained, quiet input.
RETRY_FRAME_MS = 20
RETRY_MIN_FRAMES = 5
RETRY_MIN_RMS = 0.00008
RETRY_GAIN = 8


def _has_quiet_signal(audio):
    size = SPEECH_HZ * RETRY_FRAME_MS // 1000
    count = audio.size // size
    if count < RETRY_MIN_FRAMES:
        return False
    frames = audio[: count * size].reshape(count, size)
    levels = np.sqrt(np.mean(frames**2, axis=1))
    return np.count_nonzero(levels > RETRY_MIN_RMS) >= RETRY_MIN_FRAMES


def selected_model():
    return os.getenv("WHISPER_MODEL", "").strip() or TURBO_MODEL


class SpeechRecognizer:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = STANDALONE_THREADS,
        *,
        cpu_fallback: bool = False,
    ):
        self.model_size = model_size
        self.cpu_threads = cpu_threads
        self._can_fallback = cpu_fallback and device == "cuda"
        try:
            self.model = self._load(device, compute_type)
        except (RuntimeError, ValueError, OSError) as error:
            if not self._can_fallback:
                raise
            self._switch_to_cpu(error)

    def _load(self, device, compute_type):
        model = self.model_size
        if model == TURBO_MODEL and (TURBO_DIR / "model.bin").is_file():
            model = str(TURBO_DIR)
        return WhisperModel(
            model,
            device=device,
            compute_type=compute_type,
            cpu_threads=self.cpu_threads,
            local_files_only=os.getenv("HF_HUB_OFFLINE") == "1",
        )

    def _switch_to_cpu(self, error):
        print(f"Whisper GPU failed ({error}). Switching to CPU INT8.", flush=True)
        self.model = self._load("cpu", "int8")
        self._can_fallback = False

    def transcribe(self, audio: np.ndarray, *, vad_filter: bool = True) -> str:
        try:
            return self._decode(audio, vad_filter)
        except (RuntimeError, ValueError, OSError) as error:
            if not self._can_fallback:
                raise
            self._switch_to_cpu(error)
        return self._decode(audio, vad_filter)

    def _decode(self, audio, vad_filter):
        options = {"beam_size": BEAM_SIZE, "vad_filter": vad_filter}
        if self.model_size == TURBO_MODEL:
            options["language"] = TURBO_LANGUAGE

        def decode(samples):
            segments, info = self.model.transcribe(samples, **options)
            return "".join(seg.text for seg in segments).strip(), info

        text, info = decode(audio)
        if text or not vad_filter or info is None:
            return text

        if info.duration_after_vad == 0 and _has_quiet_signal(audio):
            text, info = decode(np.clip(audio * RETRY_GAIN, -1.0, 1.0))
            if text or info is None:
                return text

        if info.duration_after_vad == 0:
            print(
                "Speech filter found no voice. Check the push-to-talk mic and input level."
            )
        else:
            print(
                f"Speech filter kept {info.duration_after_vad:.2f}s but Whisper decoded no words."
            )
        return ""

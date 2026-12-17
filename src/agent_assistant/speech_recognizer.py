import os
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel


TURBO_DIR = Path(__file__).resolve().parents[2] / "models" / "whisper" / "large-v3-turbo"


def selected_model():
    return os.getenv("WHISPER_MODEL", "").strip() or "large-v3-turbo"


class SpeechRecognizer:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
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
        if model == "large-v3-turbo" and (TURBO_DIR / "model.bin").is_file():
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
        # Whisper can raise during iteration, after yielding partial text.
        # Keep the English trial comparable to medium.en without extra language detection.
        options = {"language": "en"} if self.model_size == "large-v3-turbo" else {}
        segments, info = self.model.transcribe(
            audio, beam_size=5, vad_filter=vad_filter, **options
        )
        text = "".join(seg.text for seg in segments).strip()
        if text or not vad_filter or info is None:
            return text

        if info.duration_after_vad == 0:
            # One click can dominate the peak. Look for at least 100 ms of
            # quieter signal in 20 ms frames, keeping VAD on even for the retry.
            count = audio.size // 320
            if count >= 5:
                frames = audio[:count * 320].reshape(count, 320)
                levels = np.sqrt(np.mean(frames ** 2, axis=1))
                if np.count_nonzero(levels > 0.00008) >= 5:
                    boosted = np.clip(audio * 8, -1.0, 1.0)
                    segments, info = self.model.transcribe(
                        boosted, beam_size=5, vad_filter=True, **options
                    )
                    text = "".join(seg.text for seg in segments).strip()
                    if text:
                        return text
        if info.duration_after_vad == 0:
            print("Speech filter found no voice. Check the push-to-talk mic and input level.")
        else:
            print(f"Speech filter kept {info.duration_after_vad:.2f}s but Whisper decoded no words.")
        return ""

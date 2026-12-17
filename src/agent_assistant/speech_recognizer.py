import os

import numpy as np
from faster_whisper import WhisperModel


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
        return WhisperModel(
            self.model_size,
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
        segments, _ = self.model.transcribe(audio, beam_size=5, vad_filter=vad_filter)
        return "".join(seg.text for seg in segments).strip()

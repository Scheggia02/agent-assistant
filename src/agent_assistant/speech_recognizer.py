import numpy as np
from faster_whisper import WhisperModel

class SpeechRecognizer:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4):

        self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads)

    def transcribe(self, audio: np.ndarray, *, vad_filter: bool = True) -> str:
        segments, _ = self.model.transcribe(
            audio, beam_size=5, vad_filter=vad_filter
        )
        return "".join(seg.text for seg in segments).strip()

"""Local speech and wake-phrase models. Only the listener thread advances their state."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from agent_assistant.audio.config import MODEL_ROOT, PCM16, PCM16_SCALE, SPEECH_HZ
from agent_assistant.personas.persona import Persona

# Sherpa keyword spotting.
KEYWORD_THREADS = 1
KEYWORD_PATHS = 16  # Keep less common names like Metis in the search.
KEYWORD_SCORE = 3.5

WAKE_MODEL_DIR = MODEL_ROOT / "wake"
SPEECH_MODEL_PATH = WAKE_MODEL_DIR / "silero_vad.onnx"
SILERO_WINDOW_SAMPLES = 640  # 40 ms at 16 kHz.
KEYWORD_MODEL = WAKE_MODEL_DIR / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


class SpeechDetector:
    """Run the local Silero model on successive PCM frames of one utterance."""

    def __init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(SPEECH_MODEL_PATH), options, providers=["CPUExecutionProvider"]
        )
        self.sample_rate = np.array(SPEECH_HZ, dtype=np.int64)
        self.reset_states()

    def reset_states(self) -> None:
        # Silero recurrent state dimensions: layers, batch, hidden units.
        self.hidden_state = np.zeros((2, 1, 64), dtype=np.float32)
        self.cell_state = np.zeros_like(self.hidden_state)

    def predict(self, pcm: np.ndarray) -> float:
        # One microphone frame contains multiple Silero windows. Carry state between them.
        scores = []
        for frame in pcm.reshape(-1, SILERO_WINDOW_SAMPLES):
            inputs = {
                "input": frame[None, :].astype(np.float32) / PCM16.max,
                "sr": self.sample_rate,
                "h": self.hidden_state,
                "c": self.cell_state,
            }
            score, self.hidden_state, self.cell_state = self.model.run(None, inputs)
            scores.append(np.asarray(score).item())
        return float(np.mean(scores))


class WakeWordsDetector:
    """Listen for the active persona’s wake phrase."""

    def __init__(self, profile: Persona, threshold: float) -> None:
        from sentencepiece import SentencePieceProcessor
        from sherpa_onnx import KeywordSpotter

        folder = KEYWORD_MODEL
        if not all((folder / name).is_file() for name in ("tokens.txt", "bpe.model")):
            raise FileNotFoundError("Run bash scripts/setup_wake.sh for named wake phrases")
        suffix = "-epoch-12-avg-2-chunk-16-left-64.onnx"
        tokenizer = SentencePieceProcessor(model_file=str(folder / "bpe.model"))
        phrase_tokens = tokenizer.encode_as_pieces(profile.wake_phrase.upper())
        # Sherpa reads the tokenized phrase from a file during initialization.
        with TemporaryDirectory() as temp_dir:
            keyword_file = Path(temp_dir) / "keywords.txt"
            keyword_file.write_text(" ".join(phrase_tokens) + "\n", encoding="utf-8")
            self.model = KeywordSpotter(
                tokens=str(folder / "tokens.txt"),
                encoder=str(folder / ("encoder" + suffix)),
                decoder=str(folder / ("decoder" + suffix)),
                joiner=str(folder / ("joiner" + suffix)),
                keywords_file=str(keyword_file),
                num_threads=KEYWORD_THREADS,
                max_active_paths=KEYWORD_PATHS,
                keywords_score=KEYWORD_SCORE,
                keywords_threshold=threshold,
            )

    def reset(self) -> None:
        self.stream = self.model.create_stream()

    def predict(self, pcm: np.ndarray) -> bool:
        self.stream.accept_waveform(SPEECH_HZ, pcm.astype(np.float32) / PCM16_SCALE)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
            if self.model.get_result(self.stream):
                self.model.reset_stream(self.stream)
                return True
        return False

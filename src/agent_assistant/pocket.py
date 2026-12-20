"""Local English Pocket TTS. Only the setup script downloads assets."""

import re
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from agent_assistant.audio_config import POCKET_THREADS


def split_text(text: str, fits: Callable[[str], bool]) -> Iterator[str]:
    """Keep the original words, preferring a clause break near the middle."""
    if fits(text):
        yield text
        return
    if len(text) <= 1:
        raise ValueError("Pocket cannot fit a single character")
    middle = len(text) // 2
    spaces = [m.start() for m in re.finditer(r"\s+", text)]
    clauses = [i for i in spaces if text[i - 1] in ",;:.!?" and abs(i - middle) <= middle // 2]
    cut = min(clauses or spaces, key=lambda i: abs(i - middle), default=middle)
    yield from split_text(text[:cut].rstrip(), fits)
    yield from split_text(text[cut:].lstrip(), fits)


def voice_file(directory: Path, name: str) -> Path:
    name = name or "alba"
    if not name.replace("_", "").isalpha():
        raise ValueError("Invalid Pocket voice name")
    path = directory / "embeddings" / f"{name}.safetensors"
    for file in (
        path,
        directory / "english.yaml",
        directory / "model.safetensors",
        directory / "tokenizer.json",
    ):
        if not file.is_file():
            raise FileNotFoundError(f"Missing {file}. Run uv run scripts/setup_pocket.py {name}")
    return path


class PocketEngine:
    def __init__(self, directory: Path, voice: str) -> None:
        path = voice_file(directory, voice)
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(POCKET_THREADS)
        self.model = TTSModel.load_model(config=directory / "english.yaml")
        self.state = self.model.get_state_for_audio_prompt(path)

    def _fits(self, text):
        from pocket_tts.default_parameters import MAX_TOKEN_PER_CHUNK
        from pocket_tts.models.text_chunking import prepare_text_prompt

        model = self.model
        model.replace_characters = {
            {
                "â€˜": "‘",
                "â€™": "’",
            }.get(key, key): value
            for key, value in model.replace_characters.items()
        }

        prepared, _ = prepare_text_prompt(
            text,
            model.pad_with_spaces_for_short_inputs,
            model.remove_semicolons,
            model.append_terminal_punctuation,
            model.capitalize_first_letter,
            model.replace_characters,
        )
        return (
            len(model.flow_lm.conditioner.tokenizer.encode(prepared.strip())) <= MAX_TOKEN_PER_CHUNK
        )

    def parts(self, text: str) -> Iterator[str]:
        return split_text(text.strip(), self._fits)

    def render(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        chunks = [self.render_part(part, speed) for part in self.parts(text)]
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate([audio for audio, _ in chunks]), self.model.sample_rate

    def render_part(self, text: str, speed: float) -> tuple[np.ndarray, int]:
        rate = self.model.sample_rate
        audio = self.model.generate_audio(self.state, text).detach().cpu().numpy()
        if speed != 1 and audio.size:
            from pedalboard import time_stretch

            audio = time_stretch(audio, rate, stretch_factor=speed)
        return np.asarray(audio, dtype=np.float32).reshape(-1), rate

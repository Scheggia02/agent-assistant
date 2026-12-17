"""Local English Pocket TTS. Only the setup script downloads assets."""

from pathlib import Path

import numpy as np

from agent_assistant.audio_config import POCKET_THREADS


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
            raise FileNotFoundError(
                f"Missing {file}. Run uv run scripts/setup_pocket.py {name}"
            )
    return path


class PocketEngine:
    def __init__(self, directory, voice):
        path = voice_file(directory, voice)
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(POCKET_THREADS)
        self.model = TTSModel.load_model(config=directory / "english.yaml")
        self.state = self.model.get_state_for_audio_prompt(path)

    def render(self, text, speed=1.0):
        rate = self.model.sample_rate
        audio = self.model.generate_audio(self.state, text).detach().cpu().numpy()
        if speed != 1 and audio.size:
            from pedalboard import time_stretch

            audio = time_stretch(audio, rate, stretch_factor=speed)
        return np.asarray(audio, dtype=np.float32).reshape(-1), rate

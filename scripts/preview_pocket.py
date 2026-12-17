"""Render one short, unfiltered WAV per installed Pocket voice."""

from argparse import ArgumentParser

import numpy as np
from scipy.io.wavfile import write
from setup_pocket import ROOT, VOICES

from agent_assistant.pocket import PocketEngine, voice_file

LINE = "Good evening. Everything's ready. Shall we begin?"
OUTPUT = ROOT.parents[1] / "generated_audio" / "pocket"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("voices", nargs="*", help="Voice names, default all installed")
    parser.add_argument("--text", default=LINE)
    args = parser.parse_args()
    names = args.voices or [
        name
        for name in VOICES
        if (ROOT / "embeddings" / f"{name}.safetensors").is_file()
    ]
    if not names or set(names) - set(VOICES):
        parser.error(
            "Choose installed voices from uv run scripts/setup_pocket.py --list"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    engine = PocketEngine(ROOT, names[0])
    for index, name in enumerate(names):
        if index:
            engine.state = engine.model.get_state_for_audio_prompt(
                voice_file(ROOT, name)
            )
        audio, rate = engine.render(args.text)
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError(f"No usable audio for {name}")
        audio = audio / np.max(np.abs(audio))
        path = OUTPUT / f"{name}.wav"
        write(path, rate, (audio * 30000).astype(np.int16))
        print(f"{path.name}  {audio.size / rate:.2f}s", flush=True)


if __name__ == "__main__":
    main()

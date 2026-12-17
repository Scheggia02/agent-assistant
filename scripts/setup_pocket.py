"""Install the public English Pocket TTS model and selected voice embeddings."""

import argparse
import subprocess
from importlib.metadata import distribution
from pathlib import Path

import yaml
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1] / "models" / "pocket"
BASE = "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve"
REV = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
TOKENIZER_REV = "00eac05ed3d16bdc3f6b5d598874019c34a89214"
VOICES = [
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "daan",
    "eponine",
    "estelle",
    "eve",
    "fantine",
    "george",
    "giovanni",
    "jane",
    "javert",
    "jean",
    "juergen",
    "lola",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "rafael",
    "stuart_bell",
    "vera",
]


def fetch(name, revision=REV):
    path = ROOT / name
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    url = f"{BASE}/{revision}/languages/english/{name}"
    subprocess.run(["curl", "-fSL", "--retry", "2", url, "-o", str(part)], check=True)
    if path.suffix == ".safetensors":
        with safe_open(part, framework="numpy") as data:
            if not data.keys():
                raise ValueError(f"Empty download for {name}")
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voices", nargs="*", type=str.lower)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(" ".join(VOICES))
        return
    voices = args.voices or ["alba"]
    if set(voices) - set(VOICES):
        parser.error("Unknown voice. Run with --list to see available names.")
    fetch("model.safetensors")
    fetch("tokenizer.json", TOKENIZER_REV)
    for name in voices:
        fetch(f"embeddings/{name}.safetensors")
    template = distribution("pocket-tts").locate_file("pocket_tts/config/english.yaml")
    config = yaml.safe_load(template.read_text())
    config["weights_path"] = str(ROOT / "model.safetensors")
    config.pop("weights_path_without_voice_cloning", None)
    config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(ROOT / "tokenizer.json")
    (ROOT / "english.yaml").write_text(yaml.safe_dump(config))
    print("Pocket TTS ready for", ", ".join(voices))


if __name__ == "__main__":
    main()

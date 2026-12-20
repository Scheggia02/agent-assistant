"""Audition local Kokoro voices without loading Whisper or Ollama."""

from argparse import ArgumentParser
from time import sleep

from agent_assistant.config import PERSONAS
from agent_assistant.speech_synthesizer import SpeechSynthesizer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=("tars", "iris"))
    args = parser.parse_args()
    speaker = SpeechSynthesizer(engine="kokoro")
    lines = {
        "tars": (
            "You said this would take five minutes.",
            "I didn't realize we were measuring time on another planet.",
        ),
        "iris": ("Still awake?", "Come on, let's give that brilliant brain a break."),
    }
    for key in [args.name] if args.name else lines:
        profile = PERSONAS[key]
        print(f"{profile.name}   /persona {key}", flush=True)
        speaker.select_voice(profile)
        for line in lines[key]:
            speaker.speak(line)
        sleep(0.5)


if __name__ == "__main__":
    main()

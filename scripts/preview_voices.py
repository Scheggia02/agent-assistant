"""Audition local voices without loading Whisper or Ollama."""

from argparse import ArgumentParser
from time import sleep

from agent_assistant.config import PERSONAS
from agent_assistant.speech.synthesizer import SpeechSynthesizer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PERSONAS)
    parser.add_argument("volume", nargs="?", type=int, default=100)
    args = parser.parse_args()
    speaker = SpeechSynthesizer(engine="kokoro")
    lines = {
        "jarvis": ("Hello sir, systems are ready. Are we set up to start putting the work in?",),
        "iris": ("Still awake?", "Come on, let's give that brilliant brain a break."),
        "metis": (
            "There's one detail that changes my advice. You said you wanted your evenings back.",
        ),
        "aegis": ("You got the hardest part working yesterday. Let's finish the next step.",),
    }

    profile = PERSONAS[args.name]
    print(f"{profile.name} at {args.volume}%", flush=True)
    speaker.select_voice(profile)
    speaker.playback.volume = args.volume
    for line in lines[args.name]:
        speaker.speak(line)
    sleep(0.5)


if __name__ == "__main__":
    main()

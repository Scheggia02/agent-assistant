"""Console entry point for the local assistant."""

import signal
from contextlib import ExitStack

from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.config import OLLAMA_HOST, OLLAMA_MODEL, PERSONAS
from agent_assistant.input_resolver import EInputType, resolve_input
from agent_assistant.terminal import handle_terminal_session
from agent_assistant.voice_effects import EFFECTS


def _terminate(signum, _):
    raise SystemExit(128 + signum)

def main():
    print("Starting local robot assistant...")
    app = Application()
    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                previous = signal.signal(sig, _terminate)
                cleanup.callback(signal.signal, sig, previous)
        cleanup.callback(app.stop)
        try:
            app.start()
            run_console(app)
        except (KeyboardInterrupt, EOFError):
            pass

def run_console(app: Application):
    print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
    prompt_session = handle_terminal_session("\n- You: ")
    while True:
        text = prompt_session.prompt()
        print()

        if not text:
            app.skip_audio()
            continue
            
        command, arg = resolve_input(text)
        if arg and command in (EInputType.QUIT, EInputType.RESET_CHAT, EInputType.MUTE):
            print("This command takes no arguments.")
            continue

        match command:
            case EInputType.QUIT:
                print("Goodbye!")
                return
            case EInputType.RESET_CHAT:
                app.reset_chat()
                print("Conversation reset.")
            case EInputType.MUTE:
                app.mute()
                print("Wake listening off.")
            case EInputType.TTS:
                match arg.lower():
                    case "on" | "off" as setting:
                        app.tts_enabled = setting == "on"
                    case "":
                        pass
                    case _:
                        print("Use /tts, /tts on or /tts off.")
                        continue
                print(f"Spoken replies {'on' if app.tts_enabled else 'off'}.")
            case EInputType.WAKE | EInputType.PUSH_TO_TALK:
                _microphone(app, command, arg)
            case EInputType.PERSONALITY:
                _persona(app, arg.lower())
            case EInputType.EFFECTS:
                key = arg.upper()
                if key in EFFECTS:
                    app.select_effect(key)
                else:
                    print(" | ".join(f"/effect {k} {v}" for k, v in EFFECTS.items()))
                print(f"Pocket TTS effect {app.effect} — {EFFECTS[app.effect]}")
            case EInputType.PROMPT:
                try:
                    app.prompt(arg)
                except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
                    print(f"\nOllama error: {error}")
                    print("Check that Ollama is running and your model is available.\n")
            case EInputType.HELP:
                print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
                print("- /wake [mic] to listen, /mute to stop")
                print("- /voice [mic] for push-to-talk. Hold Space or the button to speak. Esc returns here.")
                print("- /tts [on|off] for spoken replies. Press Enter at an empty prompt to skip audio.")
                print("- /persona to choose a personality, /effect for Pocket TTS filters.")
                print("- /reset to clear chat")
                print("- /quit to exit.")


def _microphone(app, command, arg):
    wake = command == EInputType.WAKE
    if arg and not arg.isdecimal():
        name = "/wake" if wake else "/v"
        print(f"Use {name} or {name} followed by a microphone number.")
        return
    try:
        device = int(arg) if arg else None
        if wake:
            app.start_wake(device)
        else:
            app.push_to_talk(device)
    except Exception as error:  # noqa: BLE001
        # A missing desktop or audio device should leave text chat available.
        message = "Cannot select wake microphone" if wake else "Voice input unavailable"
        print(f"{message}: {error}")


def _persona(app, key):
    if key not in PERSONAS:
        for name, profile in PERSONAS.items():
            marker = "*" if name == app.persona else " "
            print(f"{marker} /persona {name}  {profile.description}  ({profile.wake_phrase})")
        return
    try:
        profile = app.select_persona(key)
    except (OSError, ValueError) as error:
        print(f"Keeping {PERSONAS[app.persona].name}. {error}")
        return
    print(f"{profile.name} selected. Say “{profile.wake_phrase}” in wake mode.")


if __name__ == "__main__":
    main()

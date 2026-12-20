"""Console entry point for the local assistant."""

import signal
from contextlib import ExitStack
from pathlib import Path

import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.config import OLLAMA_HOST, PERSONAS
from agent_assistant.interfaces.input_resolver import InputType, resolve_input
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.preferences import PREFERENCES_PATH


def _terminate(signum, _):
    raise SystemExit(128 + signum)


def main(preferences_path: Path | None = PREFERENCES_PATH) -> None:
    print("Starting local robot assistant...")
    app = Application(preferences_path)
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


def run_console(app: Application) -> None:
    prompt_session = Terminal.session("\n- You: ")
    while True:
        text = prompt_session.prompt()
        print()

        if not text:
            app.skip_audio()
            continue

        command, arg = resolve_input(text)
        if arg and command in (InputType.QUIT, InputType.RESET_CHAT, InputType.MUTE):
            print("This command takes no arguments.")
            continue

        match command:
            case InputType.QUIT:
                print("Goodbye!")
                return

            case InputType.RESET_CHAT:
                app.reset_chat()
                print("Conversation reset.")

            case InputType.MUTE:
                app.mute()
                print("Listening off.")

            case InputType.TTS:
                match arg.lower():
                    case "on" | "off" as setting:
                        app.tts_enabled = setting == "on"
                        app.remember(tts_enabled=app.tts_enabled)
                    case "":
                        pass
                    case _:
                        print("Use /tts, /tts on or /tts off.")
                        continue
                print(f"Spoken replies {'on' if app.tts_enabled else 'off'}.")

            case InputType.THINKING:
                match arg.lower():
                    case "on" | "off" as setting:
                        app.conversation.llm.set_thinking_enabled(setting == "on")
                        app.remember(thinking=setting == "on")
                        print(f"Turned {setting} Thinking Mode.")
                    case "":
                        enabled = app.conversation.llm.thinking_enabled
                        print(f"Thinking mode {'on' if enabled else 'off'}.")
                    case _:
                        print("Use /think, /think on or /think off.")
                        continue

            case InputType.MICROPHONE:
                try:
                    app.microphone(arg)
                except (ValueError, OSError, OverflowError, sd.PortAudioError) as error:
                    print(f"Cannot select microphone. {error}")

            case InputType.WAKE | InputType.PUSH_TO_TALK | InputType.LIVE:
                if arg:
                    print("Use /mic <id or name> to select a microphone first.")
                    continue
                try:
                    if command == InputType.PUSH_TO_TALK:
                        app.push_to_talk()
                    elif command == InputType.LIVE:
                        app.start_live()
                    else:
                        app.start_wake()
                except Exception as error:  # noqa: BLE001 - keep text input available
                    print(f"Voice input unavailable: {error}")

            case InputType.PERSONALITY:
                _persona(app, arg.lower())

            case InputType.MODEL:
                _pick_llm_model(app, arg)

            case InputType.PROMPT:
                try:
                    app.prompt(arg)
                except (
                    ConnectionError,
                    HTTPError,
                    RequestError,
                    ResponseError,
                    ValueError,
                ) as error:
                    print(f"\nOllama error: {error}")
                    print("Check that Ollama is running and your model is available.\n")

            case InputType.HELP:
                model = app.conversation.llm.model or "none selected"
                print(f"Ollama model: {model} | Host: {OLLAMA_HOST}")
                print("- /mic to list inputs, /mic <id or name> to select one.")
                print("- /wake for the wake phrase")
                print("- /live for continuous conversation")
                print("- /mute to stop listening for a wake phrase.")
                print(
                    "- /voice for push-to-talk. Hold Space or "
                    "the button to speak. Esc returns here."
                )
                print(
                    "- /tts [on|off] for spoken replies. Press "
                    "Enter at an empty prompt to skip audio."
                )
                print("- /thinking [on|off] for llm thinking mode usage.")
                print("- /model [model_name] to list installed models or switch models.")
                print("- /persona to choose a personality.")
                print("- /reset to clear chat")
                print("- /quit to exit.")


def _persona(app: Application, key: str) -> None:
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
    app.remember(persona=key)
    print(f"{profile.name} selected. Say “{profile.wake_phrase}” in wake mode.")


def _pick_llm_model(app: Application, name: str) -> None:
    llm = app.conversation.llm
    try:
        models = llm.list_models()
    except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
        print(f"Cannot list Ollama models: {error}")
        return

    if name and name not in models and f"{name}:latest" in models:
        name += ":latest"

    if name in models:
        app.select_model(name)
        app.remember(model=name)
        print(f"Set Ollama model: {llm.model}")
        return

    if name:
        print(f"Model '{name}' is not installed. Keeping {llm.model}.")
    if not models:
        print("No models installed in Ollama. Run 'ollama pull <name>', then /model <name>.")
    for model in models:
        marker = "*" if llm.is_current_model(model) else " "
        print(f"{marker} /model {model}")


if __name__ == "__main__":
    main()

"""Console entry point for the local assistant."""

import signal
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.audio.recorder import Recording
from agent_assistant.config import OLLAMA_HOST, PERSONAS
from agent_assistant.interfaces.input_resolver import InputType, resolve_input
from agent_assistant.interfaces.output import Output
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.preferences import PREFERENCES_PATH


def _terminate(signum, _):
    raise SystemExit(128 + signum)


def main(
    preferences_path: Path | None = PREFERENCES_PATH,
    *,
    run: Callable[[Application], None] | None = None,
    output: Output | None = None,
) -> None:
    print("Starting local robot assistant...")
    app = Application(preferences_path, output=output)
    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                previous = signal.signal(sig, _terminate)
                cleanup.callback(signal.signal, sig, previous)
        cleanup.callback(app.stop)
        try:
            app.start()
            (run or run_console)(app)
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
                app.output.cue("muted")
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
                    case "":
                        pass
                    case _:
                        print("Use /think, /think on or /think off.")
                        continue

                _thinking_status(app)

            case InputType.MICROPHONE:
                try:
                    app.microphone(arg)
                except (ValueError, OSError, OverflowError, sd.PortAudioError) as error:
                    print(f"Cannot select microphone. {error}")

            case InputType.WAKE | InputType.LIVE | InputType.TALK:
                if arg:
                    print("Use /mic <id or name> to select a microphone first.")
                    continue
                try:
                    if command == InputType.TALK:
                        app.push_to_talk(lambda: _talk(app))
                    elif command == InputType.LIVE:
                        app.start_live()
                    else:
                        app.start_wake()
                except Exception as error:  # noqa: BLE001 - keep text input available
                    app.output.error(f"Voice input unavailable: {error}")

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
                    app.output.error(f"\nOllama error: {error}")
                    print("Check that Ollama is running and your model is available.\n")

            case InputType.HELP:
                model = app.conversation.llm.model or "none selected"
                print(f"Ollama model: {model} | Host: {OLLAMA_HOST}")
                print("- /mic to list inputs, /mic <id or name> to select one.")
                print("- /v, /voice or /talk to record. Enter to send, Ctrl+C to cancel.")
                print("- /calc <expression> for arithmetic, /time for local date and time.")
                print("- /wake for the wake phrase")
                print("- /live for continuous conversation")
                print("- /mute to stop listening for a wake phrase.")
                print(
                    "- /tts [on|off] for spoken replies. Press "
                    "Enter at an empty prompt to skip audio."
                )
                print("- /thinking [on|off] for llm thinking mode usage.")
                print("- /model [model_name] to list installed models or switch models.")
                print("- /persona to choose a personality.")
                print("- /reset to clear chat")
                print("- /quit to exit.")


def _talk(app: Application) -> None:
    """Record a single turn in the terminal."""
    recording = Recording(app.audio_recorder)
    recording.start()
    send = False
    try:
        app.output.cue("ready")
        Terminal.session("Recording • Enter to send, Ctrl+C to cancel ").prompt()
        send = True
    except KeyboardInterrupt:
        print("Recording cancelled.")
    finally:
        audio = recording.finish(send=send)
    if audio is not None:
        job = app.submit_voice(audio)
        try:
            job.result()
        except KeyboardInterrupt:
            app.interrupt()
    elif send:
        app.output.error("No audio recorded.")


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


def _thinking_status(app: Application) -> None:
    llm = app.conversation.llm
    if llm.thinking_requested and not llm.supports_thinking:
        print("Thinking requested but unavailable on this model.")
    else:
        print(f"Thinking mode {'on' if llm.thinking_enabled else 'off'}.")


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
        try:
            app.select_model(name)
        except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
            print(f"Cannot select model. Keeping {llm.model}. {error}")
            return
        app.remember(model=name)
        print(f"Set Ollama model: {llm.model}")
        _thinking_status(app)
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

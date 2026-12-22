"""Console entry point for the local assistant."""

import signal
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.audio.recorder import Recording, input_devices
from agent_assistant.config import OLLAMA_HOST, PERSONAS
from agent_assistant.interfaces.input_resolver import InputType, resolve_input
from agent_assistant.interfaces.output import Output
from agent_assistant.interfaces.terminal import _BLUE, _BOLD, _WHITE, Terminal
from agent_assistant.preferences import PREFERENCES_PATH
from agent_assistant.tools import TOOLS_SCHEMA

_MODEL_ERRORS = (ConnectionError, HTTPError, RequestError, ResponseError, ValueError)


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

            case InputType.TTS | InputType.THINKING:
                setting = arg.lower()
                if setting and setting not in ("on", "off"):
                    name = "/tts" if command == InputType.TTS else "/think"
                    print(f"Use {name}, {name} on or {name} off.")
                    continue

                if command == InputType.TTS:
                    if setting:
                        app.tts_enabled = setting == "on"
                        app.remember(tts_enabled=app.tts_enabled)

                    print(f"Spoken replies {'on' if app.tts_enabled else 'off'}.")
                else:
                    if setting:
                        app.conversation.llm.set_thinking_enabled(setting == "on")
                        app.remember(thinking=setting == "on")

                    _thinking_status(app)

            case InputType.MICROPHONE:
                try:
                    app.microphone(arg)
                    if not arg: # Print mics
                        devices = input_devices()
                        if not devices:
                            print("No microphone inputs available.")
                            continue
                
                        mic = app.audio_recorder
                        for device, name in devices.items():
                            if mic.device == device:
                                print(f"{Terminal.highlight_text(f'* {device}  {name}')}")
                            else:
                                print(f"  {device}  {name}")
        
                    continue
                    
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

            case InputType.TOOLS:
                print(f"{Terminal.highlight_text('-> AVAILABLE MODEL TOOLS <-')}\n")
                for tool in TOOLS_SCHEMA:
                    func = tool["function"]
                    print(f"- {Terminal.style_text(func['name'], _BOLD)}: {func['description']}\n")

            case InputType.PROMPT:
                try:
                    app.submit_text(arg, background_audio=True).result()
                except _MODEL_ERRORS as error:
                    app.output.error(f"\nOllama error: {error}")
                    print("Check that Ollama is running and your model is available.\n")

            case InputType.HELP:
                model = app.conversation.llm.model or "none selected"
                print(f"{Terminal.highlight_text('-> INFO <-')}")
                print(f"Ollama model: {Terminal.highlight_text(model)} ", end="")
                print(f"Host: {Terminal.highlight_text(OLLAMA_HOST)}.")
                print(f"\n{Terminal.highlight_text('-> KEY BINDINGS <-')}")
                print(f"{Terminal.highlight_text('Enter')} to send the current prompt.")
                print(f"{Terminal.highlight_text('Ctrl+C')} to cancel the terminal app.")
                print(f"\n{Terminal.highlight_text('-> COMMANDS <-')}")
                print(Terminal.highlight_commands(_HELP))


_HELP = """- /mic to list inputs, /mic [id or name] to select one.
- /voice or /talk to record. 
- /wake for the wake phrase.
- /live for continuous conversation.
- /mute to stop hands-free listening.
- /tts [on|off] for spoken replies. Press Enter at an empty prompt to skip audio.
- /think [on|off] for thinking mode.
- /model to list installed models. /model [model_name] to switch models.
- /tools to list the available model tools connected.
- /persona to choose a personality.
- /reset to clear chat.
- /quit to exit."""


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
        app.change_selection(persona=key).result()
    except (OSError, ValueError) as error:
        print(f"Keeping {PERSONAS[app.persona].name}. {error}")
        return

    profile = PERSONAS[key]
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
        models = app.refresh_models()
        if name:
            app.change_selection(model=name).result()
            print(f"Set Ollama model: {llm.model}")
            _thinking_status(app)
            return
    except _MODEL_ERRORS as error:
        print(f"Cannot select model. Keeping {llm.model}. {error}")
        return

    if not models:
        print("No models installed in Ollama. Run 'ollama pull <name>', then /model <name>.")

    for model in models:
        if llm.is_current_model(model):
            print(f"{Terminal.highlight_text('*/model', _BLUE)} ", end="")
            print(f"{Terminal.highlight_text(model, _WHITE)}")
            continue
            
        print(f"{Terminal.highlight_text(' /model', _BLUE)} ", end="")
        print(f"{model}")

if __name__ == "__main__":
    main()

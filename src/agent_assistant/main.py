"""Console entry point for the local assistant."""

import signal
from contextlib import ExitStack

from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.config import OLLAMA_HOST, OLLAMA_MODEL, PERSONAS
from agent_assistant.input_resolver import EInputType, resolve_input
from agent_assistant.terminal import Terminal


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
    prompt_session = Terminal.session("\n- You: ")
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

            case EInputType.THINKING:
                match arg.lower():
                    case "on" | "off" as setting:
                        app.conversation.llm.set_thinking_enabled(setting == "on")
                    case "":
                        pass
                    case _:
                        print("Use /think, /think on or /think off.")
                        continue

            case EInputType.WAKE | EInputType.PUSH_TO_TALK:
                _microphone(app, command, arg)

            case EInputType.PERSONALITY:
                _persona(app, arg.lower())

            case EInputType.MODEL:
                _pick_llm_model(app, arg)

            case EInputType.PROMPT:
                try:
                    app.prompt(arg)
                except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
                    print(f"\nOllama error: {error}")
                    print("Check that Ollama is running and your model is available.\n")

            case EInputType.HELP:
                print(f"Ollama model: {app.conversation.llm.model} | Host: {OLLAMA_HOST}")
                print("- /wake [mic] to listen, /mute to stop")
                print("- /voice [mic] for push-to-talk. Hold Space or the button to speak. Esc returns here.")
                print("- /tts [on|off] for spoken replies. Press Enter at an empty prompt to skip audio.")
                print("- /thinking [on|off] for llm thinking mode usage.")
                print("- /model [model_name] to list installed models or switch models.")
                print("- /persona to choose a personality.")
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


def _pick_llm_model(app: Application, name: str):
    llm = app.conversation.llm
    try:
        models = llm.list_models()
    except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
        print(f"Cannot list Ollama models: {error}")
        return

    # Add automaticallly :latest if needed
    if name and name not in models and f"{name}:latest" in models:
        name += ":latest"
    
    # Search  
    if name in models:
        app.select_model(name)
        print(f"Set Ollama model: {llm.model}")
        return

    if name:
        print(f"Model '{name}' is not installed. Keeping {llm.model}.")
    if not models:
        print("No models installed in Ollama.")
    for model in models:
        marker = "*" if llm.is_current_model(model) else " "
        print(f"{marker} /model {model}")

if __name__ == "__main__":
    main()

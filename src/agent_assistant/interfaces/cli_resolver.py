from enum import Enum, auto

import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.application import Application
from agent_assistant.audio.recorder import input_devices
from agent_assistant.config import HELP_COMMAND, OLLAMA_HOST, PERSONAS
from agent_assistant.interfaces.terminal import _BLUE, _BOLD, _WHITE, Terminal
from agent_assistant.tools import TOOLS_SCHEMA

_MODEL_ERRORS = (ConnectionError, HTTPError, RequestError, ResponseError, ValueError)


class CommandType(Enum):
    QUIT = auto()
    RESET_CHAT = auto()
    PERSONALITY = auto()
    MICROPHONE = auto()
    LIVE = auto()
    TTS = auto()
    THINKING = auto()
    MODEL = auto()
    TOOLS_INFO = auto()
    USER_PROMPT = auto()
    HELP = auto()


class ParamType(Enum):
    STRING = (auto(),)
    NUMERIC = (auto(),)
    BOOLEAN = (auto(),)
    STATE = (auto(),)


class ParamData:
    def __init__(self, name: str, value_type: ParamType):
        self.name = name
        self.value_type = value_type

    def accept_value(self, value: str) -> bool:
        match self.value_type:
            case ParamType.BOOLEAN:
                return value.lower() in {"true", "false"}
            case ParamType.NUMERIC:
                return value.isnumeric()
            case ParamType.STATE:
                return value.lower() in {"on", "off"}

        # String type
        return not value.isnumeric()


class CommandData:
    def __init__(self, type: CommandType, params: list[ParamData] | None = None):
        self.type = type
        self.params = params if params is not None else []

    def accept_params(self) -> bool:
        return len(self.params) > 0

    def is_valid_param_value(self, param_value: str) -> bool:
        return any([param.accept_value(param_value) for param in self.params])


_STATE_PARAM = ParamData("state", ParamType.STATE)
_COMMANDS = {
    "/quit": CommandData(CommandType.QUIT),
    "/q": CommandData(CommandType.QUIT),
    "/exit": CommandData(CommandType.QUIT),
    "/reset": CommandData(CommandType.RESET_CHAT),
    "/r": CommandData(CommandType.RESET_CHAT),
    "/persona": CommandData(
        CommandType.PERSONALITY,
    ),
    "/mic": CommandData(CommandType.MICROPHONE, [ParamData("mic_name", ParamType.STRING)]),
    "/live": CommandData(CommandType.LIVE),
    "/tts": CommandData(CommandType.TTS, [_STATE_PARAM]),
    "/think": CommandData(CommandType.THINKING, [_STATE_PARAM]),
    "/thinking": CommandData(CommandType.THINKING, [_STATE_PARAM]),
    "/model": CommandData(CommandType.MODEL, [ParamData("name", ParamType.STRING)]),
    "/tools": CommandData(CommandType.TOOLS_INFO),
    "/help": CommandData(CommandType.HELP),
    "/h": CommandData(CommandType.HELP),
}


def resolve_input(text: str) -> tuple[CommandData, str]:
    parts = text.split(maxsplit=1)
    if parts and parts[0].lower() in _COMMANDS:
        return _COMMANDS[parts[0].lower()], parts[1].strip() if len(parts) > 1 else ""

    return CommandData(CommandType.USER_PROMPT), text


class ConsoleInputResolver:
    def handle_user_input(self, input: str, app: Application) -> bool:
        command_data, arg = resolve_input(input)
        command_type = command_data.type

        if command_data.accept_params() and not command_data.is_valid_param_value(arg):
            print("This command takes no such arguments. Check /help for more info.")
            return True

        console_loop_on = True
        match command_type:
            case CommandType.QUIT:
                self.execute_quit()
                console_loop_on = False
            case CommandType.RESET_CHAT:
                self.execute_reset(app)
            case CommandType.TTS:
                self.execute_tts(app, arg)
            case CommandType.THINKING:
                self.execute_thinking(app, arg)
            case CommandType.MICROPHONE:
                self.execute_microphone(app, arg)
            case CommandType.LIVE:
                self.execute_live(app)
            case CommandType.PERSONALITY:
                self.execute_personality(app, arg)
            case CommandType.MODEL:
                self.execute_model(app, arg)
            case CommandType.TOOLS_INFO:
                self.execute_tools_info()
            case CommandType.USER_PROMPT:
                self.execute_user_prompt(app, arg)
            case CommandType.HELP:
                self.execute_help(app)

        return console_loop_on

    def execute_quit(self):
        print("Goodbye!")

    def execute_reset(self, app):
        app.reset_chat()
        print("Conversation reset.")

    def execute_tts(self, app, arg):
        if arg.lower():
            state_arg = arg.lower() == "on"
            app.tts_enabled = state_arg
            app.remember(tts_enabled=app.tts_enabled)

        print(f"Spoken replies {'on' if app.tts_enabled else 'off'}.")

    def execute_thinking(self, app, arg):
        if arg.lower():
            state_arg = arg.lower() == "on"
            app.conversation.llm.set_thinking_enabled(state_arg)
            app.remember(thinking=state_arg)

        app.conversation.llm.check_thinking_status()

    def execute_microphone(self, app, arg):
        try:
            app.microphone(arg)
            if not arg:  # Print mics
                devices = input_devices()
                if not devices:
                    print("No microphone inputs available.")
                    return

                mic = app.audio_recorder
                for device, name in devices.items():
                    if mic.device == device:
                        print(f"{Terminal.highlight_text(f'* {device}  {name}')}")
                    else:
                        print(f"  {device}  {name}")
        except (ValueError, OSError, OverflowError, sd.PortAudioError) as error:
            print(f"Cannot select microphone. {error}")

    def execute_live(self, app):
        app.start_live()

    def execute_personality(self, app, arg):
        personality = arg.lower()
        if personality not in PERSONAS:
            for name, profile in PERSONAS.items():
                marker = "*" if name == app.persona else " "
                print(f"{marker} /persona {name}  {profile.description}  ({profile.wake_phrase})")
            return
        try:
            app.change_selection(persona=personality).result()
        except (OSError, ValueError) as error:
            print(f"Keeping {PERSONAS[app.persona].name}. {error}")
            return

        profile = PERSONAS[personality]
        print(f"{profile.name} selected. Say “{profile.wake_phrase}” in wake mode.")

    def execute_model(self, app, arg):
        name = arg
        llm = app.conversation.llm
        try:
            models = app.refresh_models()
            if name:
                app.change_selection(model=name).result()
                print(f"Set Ollama model: {llm.model}")
                llm.check_thinking_status()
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

    def execute_tools_info(self):
        print(f"{Terminal.highlight_text('-> AVAILABLE MODEL TOOLS <-')}\n")
        for tool in TOOLS_SCHEMA:
            func = tool["function"]
            print(f"- {Terminal.style_text(func['name'], _BOLD)}: {func['description']}\n")

    def execute_user_prompt(self, app, arg):
        try:
            app.submit_text(arg, background_audio=True).result()
        except _MODEL_ERRORS as error:
            app.output.error(f"\nOllama error: {error}")
            print("Check that Ollama is running and your model is available.\n")

    def execute_help(self, app):
        model = app.conversation.llm.model or "none selected"
        print(f"{Terminal.highlight_text('-> INFO <-')}")
        print(f"Ollama model: {Terminal.highlight_text(model)} ", end="")
        print(f"Host: {Terminal.highlight_text(OLLAMA_HOST)}.")
        print(f"\n{Terminal.highlight_text('-> KEY BINDINGS <-')}")
        print(f"{Terminal.highlight_text('Enter')} to send the current prompt.")
        print(f"{Terminal.highlight_text('Ctrl+C')} to cancel the terminal app.")
        print(f"\n{Terminal.highlight_text('-> COMMANDS <-')}")
        print(Terminal.highlight_commands(HELP_COMMAND))

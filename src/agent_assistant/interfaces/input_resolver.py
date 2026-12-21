from enum import Enum, auto


class InputType(Enum):
    QUIT = auto()
    RESET_CHAT = auto()
    TALK = auto()
    PERSONALITY = auto()
    MICROPHONE = auto()
    LIVE = auto()
    WAKE = auto()
    MUTE = auto()
    TTS = auto()
    THINKING = auto()
    MODEL = auto()
    TOOLS = auto()
    PROMPT = auto()
    HELP = auto()


_COMMANDS = {
    "/quit": InputType.QUIT,
    "/q": InputType.QUIT,
    "/exit": InputType.QUIT,
    "/reset": InputType.RESET_CHAT,
    "/r": InputType.RESET_CHAT,
    "/talk": InputType.TALK,
    "/voice": InputType.TALK,
    "/v": InputType.TALK,
    "/persona": InputType.PERSONALITY,
    "/p": InputType.PERSONALITY,
    "/mic": InputType.MICROPHONE,
    "/live": InputType.LIVE,
    "/wake": InputType.WAKE,
    "/mute": InputType.MUTE,
    "/tts": InputType.TTS,
    "/think": InputType.THINKING,
    "/thinking": InputType.THINKING,
    "/model": InputType.MODEL,
    "/tools": InputType.TOOLS,
    "/help": InputType.HELP,
    "/h": InputType.HELP,
}


def resolve_input(text: str) -> tuple[InputType, str]:
    parts = text.split(maxsplit=1)
    if parts and parts[0].lower() in _COMMANDS:
        return _COMMANDS[parts[0].lower()], parts[1].strip() if len(parts) > 1 else ""

    return InputType.PROMPT, text

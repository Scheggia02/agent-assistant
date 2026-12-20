from enum import Enum, auto


class EInputType(Enum):
    QUIT = auto()
    RESET_CHAT = auto()
    PUSH_TO_TALK = auto()
    PERSONALITY = auto()
    WAKE = auto()
    MUTE = auto()
    TTS = auto()
    THINKING = auto()
    MODEL = auto()
    PROMPT = auto()
    HELP = auto()


_COMMANDS = {
    "/quit": EInputType.QUIT,
    "/q": EInputType.QUIT,
    "/exit": EInputType.QUIT,
    "/reset": EInputType.RESET_CHAT,
    "/r": EInputType.RESET_CHAT,
    "/voice": EInputType.PUSH_TO_TALK,
    "/v": EInputType.PUSH_TO_TALK,
    "/persona": EInputType.PERSONALITY,
    "/p": EInputType.PERSONALITY,
    "/wake": EInputType.WAKE,
    "/mute": EInputType.MUTE,
    "/tts": EInputType.TTS,
    "/think": EInputType.THINKING,
    "/thinking": EInputType.THINKING,
    "/model": EInputType.MODEL,
    "/help": EInputType.HELP,
    "/h": EInputType.HELP,
}


def resolve_input(text: str) -> tuple[EInputType, str]:
    parts = text.split(maxsplit=1)
    if parts and parts[0].lower() in _COMMANDS:
        return _COMMANDS[parts[0].lower()], parts[1].strip() if len(parts) > 1 else ""
    return EInputType.PROMPT, text

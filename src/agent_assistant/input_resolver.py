from enum import Enum

class EInputType(Enum):
   QUIT = 0,
   TERMINATE = 1,
   RESET_CHAT = 2,
   PUSH_TO_TALK = 3,
   PERSONALITY = 4,
   EFFECTS = 5,
   WAKE = 6,
   MUTE = 7,
   PROMPT = 8,
   
   
def resolve_input(text: str) -> EInputType:
    if text.lower() in {"/quit", "/q", "/exit"}:
        return EInputType.QUIT

    if text.lower() in {"/reset", "/r"}:
        return EInputType.RESET_CHAT

    if text.lower() in {"/voice", "/v"}:
        return EInputType.PUSH_TO_TALK

    if text.lower() in {"/persona", "/p"}:
        return EInputType.PERSONALITY

    if text.lower() in {"/effect", "/effects"}:
        return EInputType.EFFECTS

    if text.lower() in {"/wake"}:
        return EInputType.WAKE

    if text.lower() in {"/mute"}:
        return EInputType.MUTE

    return EInputType.PROMPT
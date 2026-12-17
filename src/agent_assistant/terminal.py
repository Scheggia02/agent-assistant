"""Transient CLI status and streamed replies for both input modes."""

import os
import sys
from contextlib import contextmanager

from .conversation import Conversation

_GRAY = "\033[90m"
_RESET = "\033[0m"
_ERASE = "\r\033[2K"
_visible = False


def clear_status():
    # A diagnostic or wake event may end the wait line before the turn returns.
    global _visible
    if _visible:
        _visible = False
        print(_ERASE, end="", flush=True)


@contextmanager
def status(message: str):
    global _visible
    if sys.stdout.isatty() and os.getenv("TERM") != "dumb":
        if not os.getenv("NO_COLOR"):
            message = f"{_GRAY}{message}{_RESET}"
        _visible = True
        print(message, end="", flush=True)
    try:
        yield
    finally:
        clear_status()


def stream_reply(conversation: Conversation, question: str, on_text=None) -> str:
    started = False

    def receive(text: str):
        nonlocal started
        if on_text is not None:
            on_text(text)
        if not started:
            text = text.lstrip()
            if not text:
                return
            clear_status()
            text = "Assistant: " + text
            started = True
        print(text, end="", flush=True)

    with status("Agent is thinking..."):
        try:
            answer = conversation.ask(question, on_text_event=receive)
            if not started:  # A non-streaming backend may only return a final reply.
                receive(answer)
            return answer
        finally:
            if started:
                print(flush=True)

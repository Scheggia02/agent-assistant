"""Transient CLI status and streamed replies for both input modes."""
import os
import shutil
import sys
from contextlib import contextmanager
from enum import StrEnum

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

from .conversation import Conversation


class ETerminalStrEffect(StrEnum):
    ITALIC = "\x1b[3m",
    BOLD = "\033[1m",
    
class ETerminalStrColor(StrEnum):
    BLACK = "\033[30m",
    GRAY = "\033[90m",
    LIGHT_GRAY = "\033[248m"
    WHITE =	"\033[37m",
    RED = "\033[31m",
    GREEN =	"\033[32m",
    YELLOW = "\033[33m"
    BLUE = "\033[34m",
    MAGENTA = "\033[35m",
    CYAN = "\033[36m",
    
class ETerminalStrSpecial(StrEnum):
    RESET = "\033[0m",
    ERASE = "\r\033[2K",

_visible = False

def handle_terminal_session(text: str) -> PromptSession:
    bindings = KeyBindings()

    @bindings.add("enter")
    def submit(event):
        event.current_buffer.validate_and_handle()

    # Mintty normally sends LF (Ctrl+J) for Shift+Enter and CR for Enter.
    @bindings.add("c-j")
    def newline(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(
        message=text,
        key_bindings=bindings,
        style=Style.from_dict({
            "prompt": "bold #ffffff",
            "": "#ffffff",  # typed input
        }),
        multiline=True,
    )

def print_separator():
    # Get terminal width (fallback to 80)
    width = shutil.get_terminal_size(fallback=(80, 24)).columns
    print()
    print()
    print("─" * max(1, width - 1), flush=True)

def style_text(text: str, color: ETerminalStrColor, effect: ETerminalStrEffect | None = None) -> str:
    return f"{effect if effect is not None else ''}{color}{text}{ETerminalStrSpecial.RESET}"

def clear_status():
    # A diagnostic or wake event may end the wait line before the turn returns.
    global _visible
    if _visible:
        _visible = False
        print(ETerminalStrSpecial.ERASE, end="", flush=True)

@contextmanager
def status(message: str):
    global _visible
    if sys.stdout.isatty() and os.getenv("TERM") != "dumb":
        if not os.getenv("NO_COLOR"):
            message = style_text(message, ETerminalStrColor.GRAY)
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
            print(style_text("- Assistant: ", ETerminalStrColor.GRAY, ETerminalStrEffect.BOLD), end="", flush=True)
            started = True
            
        print(style_text(text, ETerminalStrColor.LIGHT_GRAY), end="", flush=True)

    with status("- Agent is thinking..."):
        answer = conversation.ask(question, on_text_event=receive)
        if not started:  # A non-streaming backend may only return a final reply.
            receive(answer)
        print_separator()
        return answer
                
"""Transient CLI status and streamed replies for both input modes."""

import os
import shutil
import sys
from contextlib import contextmanager
from enum import StrEnum

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style


class ETerminalStrEffect(StrEnum):
    ITALIC = "\x1b[3m"
    BOLD = "\033[1m"


class ETerminalStrColor(StrEnum):
    BLACK = "\033[30m"
    GRAY = "\033[90m"
    LIGHT_GRAY = "\033[38;5;248m"
    WHITE = "\033[37m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"


class ETerminalStrSpecial(StrEnum):
    RESET = "\033[0m"
    ERASE = "\r\033[2K"


class Terminal:
    """Terminal input and display shared by the console and voice workers."""

    _visible = False

    @staticmethod
    def session(text: str) -> PromptSession:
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
            style=Style.from_dict(
                {
                    "prompt": "bold #ffffff",
                    "": "#ffffff",  # typed input
                }
            ),
            multiline=True,
        )

    @staticmethod
    def style_text(
        text: str, color: ETerminalStrColor, effect: ETerminalStrEffect | None = None
    ) -> str:
        if (
            not sys.stdout.isatty()
            or os.getenv("TERM") == "dumb"
            or os.getenv("NO_COLOR")
        ):
            return text
        return f"{effect or ''}{color}{text}{ETerminalStrSpecial.RESET}"

    @classmethod
    def clear_status(cls) -> None:
        if cls._visible:
            cls._visible = False
            print(ETerminalStrSpecial.ERASE, end="", flush=True)

    @classmethod
    @contextmanager
    def status(cls, message: str):
        if sys.stdout.isatty() and os.getenv("TERM") != "dumb":
            cls._visible = True
            print(cls.style_text(message, ETerminalStrColor.GRAY), end="", flush=True)
        try:
            yield
        finally:
            cls.clear_status()

    @classmethod
    def begin_reply(cls, name: str, thinking: bool) -> None:
        cls.clear_status()
        label = f"- {name or 'Assistant'}{' (Thinking)' if thinking else ''}: "
        print(
            cls.style_text(label, ETerminalStrColor.GRAY, ETerminalStrEffect.BOLD),
            end="",
            flush=True,
        )

    @classmethod
    def write(cls, text: str) -> None:
        print(cls.style_text(text, ETerminalStrColor.LIGHT_GRAY), end="", flush=True)

    @staticmethod
    def separator() -> None:
        width = shutil.get_terminal_size(fallback=(80, 24)).columns
        print("\n\n" + "─" * max(1, width - 1), flush=True)

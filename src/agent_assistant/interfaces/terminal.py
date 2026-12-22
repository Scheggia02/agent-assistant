"""Transient CLI status and streamed replies for both input modes."""

import os
import shutil
import sys
from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
import sounddevice as sd
from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

from agent_assistant.audio.config import INPUT_HZ
from agent_assistant.interfaces.output import AssistantState, Cue

CUE_MS = 75
CUE_FREQUENCIES = {
    "armed": (520, 880),
    "ready": (880,),
    "sent": (520,),
    "muted": (880, 520),
    "error": (300, 240),
}


_GRAY = "\033[90m"
_LIGHT_GRAY = "\033[37m"
_BOLD = "\033[1m"
_RESET = "\033[0m"
_ERASE = "\r\033[2K"


class Terminal:
    """Terminal input and display shared by the console and voice workers."""

    _visible = False

    def __init__(self, *, sounds: bool = False) -> None:
        self.sounds = sounds

    @staticmethod
    def session(text: str) -> PromptSession[str]:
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
            style=Style.from_dict({"prompt": "bold #ffffff", "": "#ffffff"}),
            multiline=True,
        )

    @staticmethod
    def style_text(text: str, color: str) -> str:
        if not sys.stdout.isatty() or os.getenv("TERM") == "dumb" or os.getenv("NO_COLOR"):
            return text

        return f"{color}{text}{_RESET}"

    @classmethod
    def clear_status(cls) -> None:
        if cls._visible:
            cls._visible = False
            print(_ERASE, end="", flush=True)

    @classmethod
    @contextmanager
    def status(cls, message: str) -> Generator[None]:
        if message == AssistantState.THINKING:
            message = "- Agent is thinking..."
        elif message == AssistantState.TRANSCRIBING:
            message = "Transcribing..."

        if sys.stdout.isatty() and os.getenv("TERM") != "dumb":
            cls._visible = True
            print(cls.style_text(message, _GRAY), end="", flush=True)

        try:
            yield
        finally:
            cls.clear_status()

    @classmethod
    def begin_reply(cls, name: str, thinking: bool) -> None:
        cls.clear_status()
        label = f"- {name or 'Assistant'}{' (Thinking)' if thinking else ''}: "
        print(
            cls.style_text(label, _BOLD + _GRAY),
            end="",
            flush=True,
        )

    @classmethod
    def write(cls, text: str) -> None:
        print(cls.style_text(text, _LIGHT_GRAY), end="", flush=True)

    @staticmethod
    def separator() -> None:
        width = shutil.get_terminal_size(fallback=(80, 24)).columns
        print("\n\n" + "─" * max(1, width - 1), flush=True)

    def cue(self, sound: Cue) -> None:
        """Play short local cues outside the real-time PortAudio callback."""
        if not self.sounds:
            return

        t = np.arange(INPUT_HZ * CUE_MS // 1000) / INPUT_HZ
        tones = [
            0.12 * np.sin(2 * np.pi * hz * t) * np.hanning(len(t)) for hz in CUE_FREQUENCIES[sound]
        ]
        try:
            sd.play(np.concatenate(tones).astype(np.float32), INPUT_HZ, blocking=True)
        except (sd.PortAudioError, OSError, ValueError) as error:
            self.sounds = False
            print(f"Audio cues unavailable. {error}")

    def tool_activity(self, name: str, detail: str = "") -> None:
        self.clear_status()
        print(self.style_text(f"- {name} {detail}".rstrip(), _GRAY), flush=True)

    def confirmation(self, command: str, details: str) -> None:
        """Show review details only on screen, outside the speech stream."""
        self.write(f"\n{details}\nType {command} to approve or /cancel to reject.")

    def error(self, message: str) -> None:
        self.clear_status()
        print(message)
        self.cue("error")

    def transcription(self, text: str) -> None:
        print(f"Transcription: {text}")

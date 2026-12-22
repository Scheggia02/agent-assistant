"""Transient CLI status and streamed replies for both input modes."""

import os
import shutil
import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import Tuple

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
_BLACK   = "\033[30m"
_RED     = "\033[31m"
_GREEN   = "\033[32m"
_YELLOW  = "\033[33m"
_BLUE    = "\033[34m"
_MAGENTA = "\033[35m"
_CYAN    = "\033[36m"
_WHITE   = "\033[37m"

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

    @staticmethod
    def highlight_text(content: str, color: str = _WHITE) -> str:
        return Terminal.style_text(content, _BOLD + color)

    @staticmethod
    def highlight_commands(content: str, 
        command_start_symbol: str = "/", 
        arg_start_symbol: str = "[",
        arg_end_symbol: str = "]") -> str:
        assert (command_start_symbol != arg_start_symbol != arg_end_symbol)
        
        def _highlight_range(
            content_str: str,
            text_idxs: tuple[int, int], #Inclusive 
            color: str = _BLUE) -> tuple[str, str]:
            assert (len(content_str) > 0)
            assert (text_idxs[0] >= 0 and text_idxs[-1] <= len(content_str) - 1)
            
            command_str = content_str[text_idxs[0]:(text_idxs[1] + 1)]
            return (command_str, Terminal.highlight_text(command_str, color))
            
        return_str = content
        command_start_idx: int | None = None

        replaced_text: list[tuple[str, str]] = []
        args_start_idx: int | None = None
        
        for i, char in enumerate(content):
            if char == " " and command_start_idx is not None: # End of Command word
                replaced_text.append(_highlight_range(content, (command_start_idx, i - 1)))
                command_start_idx = None
                
            if char == arg_end_symbol and args_start_idx is not None: # End of Arg Brackets
                replaced_text.append(_highlight_range(return_str, (args_start_idx, i), _WHITE))
                args_start_idx = None
                
            if char == command_start_symbol: # Start of Command word    
                command_start_idx = i

            if char == arg_start_symbol: # Start of Arg Brackets
                args_start_idx = i
                
        for word_pair in replaced_text:
            return_str = return_str.replace(word_pair[0], word_pair[1])

        return return_str

    @classmethod
    def write_secondary_activity(cls, message: str) -> None:
        print(cls.style_text(message, _GRAY), end="", flush=True)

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
            cls.style_text(label, _BOLD + _MAGENTA),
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

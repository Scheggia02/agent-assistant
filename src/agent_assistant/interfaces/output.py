"""Small output contract. Callers may run on voice and playback threads."""

from contextlib import AbstractContextManager
from enum import StrEnum
from typing import Literal, Protocol

Cue = Literal["ready", "sent", "error", "armed", "muted"]


class AssistantState(StrEnum):
    IDLE = "Ready"
    LISTENING = "Listening"
    RECORDING = "Recording"
    TRANSCRIBING = "Transcribing"
    THINKING = "Thinking"
    EXECUTING_TOOL = "Working"
    AWAITING_CONFIRMATION = "Confirm"
    COMPLETED = "Done"
    NEEDS_INPUT = "Needs you"
    REPLYING = "Replying"
    SPEAKING = "Speaking"
    STOPPING = "Stopping…"
    SWITCHING = "Switching"
    MUTED = "Muted"
    ERROR = "Error"


class OutputInterface(Protocol):
    def status(self, message: AssistantState) -> AbstractContextManager[None]: ...
    def begin_reply(self, name: str, thinking: bool) -> None: ...
    def write(self, text: str) -> None: ...
    def write_secondary_activity(self, text: str, *, url: str = "") -> None: ...
    def separator(self) -> None: ...
    def transcription(self, text: str) -> None: ...
    def tool_activity(self, name: str, detail: str = "") -> None: ...
    def confirmation(self, command: str, details: str) -> None: ...
    def error(self, message: str) -> None: ...
    def cue(self, sound: Cue) -> None: ...

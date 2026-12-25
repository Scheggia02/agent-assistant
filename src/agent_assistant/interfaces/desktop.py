"""One Qt session. Only the GUI thread drains worker events and touches widgets."""

from __future__ import annotations

import logging
import re
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import contextmanager
from queue import SimpleQueue
from time import monotonic

import sounddevice as sd
from PySide6.QtCore import QPoint, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMenu

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.chat import MODE_LABELS, ChatWindow
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.output import Cue
from agent_assistant.interfaces.overlay import Overlay
from agent_assistant.interfaces.push_to_talk import HoldToTalk
from agent_assistant.interfaces.theme import style_menu

_log = logging.getLogger(__name__)

IDLE_MS = 140  # Poll interval while nothing is happening.
ACTIVE_MS = 40  # Poll interval while audio or a reply is live.
ERROR_SECONDS = 6.0  # Long enough to read the attention pill.
PREVIEW_SECONDS_SPOKEN = 3.0  # Finished reply that was also read aloud.
PREVIEW_SECONDS_SILENT = 8.0  # Finished reply with speech off: time to read.
LIVE_CHARS = 70  # About two lines of the overlay's detail text.

_CONNECTION_HINTS = (
    "connection refused",
    "failed to connect",
    "failed to establish",
    "connecterror",
    "max retries",
)

# Leave arithmetic operators intact, including * and ** between numbers.
_MARKDOWN = re.compile(r"[`#]+|(?<!\w)\*+(?=[A-Za-z])|(?<=[A-Za-z])\*+(?!\w)")


def _humanize_error(error: object) -> tuple[str, str]:
    """Turn an exception or raw message into a short title and detail."""
    text = str(error).strip()
    lowered = text.lower()
    if isinstance(error, ConnectionError) or any(hint in lowered for hint in _CONNECTION_HINTS):
        return "Can't reach Ollama", "Make sure Ollama is running, then try again."

    if isinstance(error, TimeoutError) or "timed out" in lowered:
        return "That took too long", "The model didn't answer in time. Please try again."

    if "model" in lowered and "not found" in lowered:
        return "Model not found", "Choose an installed model in Settings."

    first_line = text.splitlines()[0] if text else ""
    return "Something went wrong", first_line or "Please try again."


def _preview(text: str, *, latest: bool = False) -> str:
    """Keep either the opening words or the streaming tail within two lines."""
    text = " ".join(_MARKDOWN.sub("", text).split())
    if len(text) <= LIVE_CHARS:
        return text

    if latest:
        return "…" + text[1 - LIVE_CHARS :].split(" ", 1)[-1]

    return text[: LIVE_CHARS - 1].rstrip() + "…"


class DesktopOutput:
    """Workers enqueue plain values. Even a hidden chat receives all text."""

    def __init__(self) -> None:
        self.events: SimpleQueue[tuple[str, str, str]] = SimpleQueue()

    @contextmanager
    def status(self, message: State) -> Generator[None]:
        self.events.put(("state", message, ""))
        yield

    def begin_reply(self, name: str, thinking: bool) -> None:
        self.events.put(("assistant", name, ""))

    def write(self, text: str) -> None:
        self.events.put(("text", text, ""))

    def write_secondary_activity(self, text: str) -> None:
        self.write(text)

    def separator(self) -> None:
        pass

    def transcription(self, text: str) -> None:
        self.events.put(("user", text, ""))

    def tool_activity(self, name: str, detail: str = "") -> None:
        self.events.put(("tool", name, detail))

    def confirmation(self, command: str, details: str) -> None:
        self.events.put(("confirmation", command, details))

    def error(self, message: str) -> None:
        self.events.put(("error", message, ""))

    def cue(self, sound: Cue) -> None:
        if sound == "error":
            self.events.put(
                ("error", "No usable recording. Please try again.", "I didn't catch that")
            )


class Desktop:
    """Coordinate model selection, input and both views of one conversation."""

    def __init__(self, output: DesktopOutput, *, compact: bool) -> None:
        self.output = output
        self.compact = compact
        self.settings: Future[None] | None = None
        self.completed: Future | None = None
        self.confirm_command: str | None = None
        self.muted = False
        self.last_state: State | None = None
        self._new_request()

        qt = QApplication.instance() or QApplication([])
        if not isinstance(qt, QApplication):
            raise RuntimeError("The desktop requires a QApplication.")

        self.qt = qt
        self.qt.setApplicationName("Agent Assistant")
        # Closing the chat returns to the overlay; quitting is explicit.
        self.qt.setQuitOnLastWindowClosed(False)
        self.timer = QTimer()
        self.timer.timeout.connect(self._poll)

    def run(self, app: Application) -> None:
        self._setup(app)
        try:
            self.qt.exec()
        finally:
            self.timer.stop()
            self.hold.release(send=False, closing=True)
            self.app.interrupt()

    def _setup(self, app: Application) -> None:
        self.app = app
        self.hold = HoldToTalk(app)
        self.overlay = overlay = Overlay()
        overlay.menu_requested.connect(self._menu)
        overlay.stop_requested.connect(self._stop)
        overlay.open_chat.connect(lambda: self._show(False))

        self.chat = chat = ChatWindow(app.models)
        chat.send_requested.connect(self._send)
        chat.stop_requested.connect(self._stop)
        chat.clear.clicked.connect(self._reset)
        chat.speech.clicked.connect(self._speech)
        chat.overlay.clicked.connect(lambda: self._show(True))
        chat.model.textActivated.connect(lambda name: self._select(model=name))
        chat.persona.activated.connect(lambda i: self._select(persona=chat.persona.itemData(i)))
        chat.mode.activated.connect(self._mode)
        chat.cancel_hold.connect(lambda: self.hold.release(send=False))
        chat.close_requested.connect(lambda: self._show(True))
        QShortcut(QKeySequence("Esc"), chat, self._stop)
        QShortcut(QKeySequence("Ctrl+Q"), chat, self._quit)

        for panel in (chat.confirmation, overlay.confirmation):
            panel.approve.clicked.connect(lambda: self._decide(True))
            panel.reject.clicked.connect(lambda: self._decide(False))

        # Both push-to-talk buttons drive the same recording.
        for mic in (chat.mic, overlay.mic_button):
            mic.pressed.connect(self._press)
            mic.released.connect(self._release)

        self._selection()
        if not app.conversation.llm.model:
            chat.settings_button.setChecked(True)

        self._show(self.compact)

    def _show(self, compact: bool) -> None:
        """Switch between the overlay and the chat window."""
        self.compact = compact
        self.preview_until = 0.0
        if compact:
            self.app.tts_enabled = True  # Session only. Keep the saved chat preference.
            self.overlay.show()
            self.chat.hide()
        else:
            self.chat.show()
            self.chat.raise_()
            self.chat.activateWindow()
            self.chat.entry.setFocus()
            self.overlay.hide()

        self.last_state = None
        self._poll()

    def _quit(self) -> None:
        self.chat.quitting = True  # Let the chat window close for real.
        self.qt.quit()

    def _menu(self, point: QPoint) -> None:
        menu = QMenu(self.overlay)
        idle = not self.hold.active and self.settings is None

        menu.addAction("Open chat", lambda: self._show(False))

        stop = menu.addAction("Stop reply", self._stop)
        stop.setEnabled(self._busy())
        menu.addSeparator()

        current_mode = self._mode_index()
        for index, label in enumerate(MODE_LABELS):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(current_mode == index)
            action.setEnabled(idle)
            action.triggered.connect(lambda checked=False, i=index: self._mode(i))

        personas = menu.addMenu("Persona")
        personas.setEnabled(idle)
        for key, profile in PERSONAS.items():
            action = personas.addAction(profile.name)
            action.setCheckable(True)
            action.setChecked(self.app.persona == key)
            action.triggered.connect(lambda checked=False, k=key: self._select(persona=k))

        menu.addSeparator()
        menu.addAction("Quit", self._quit)

        style_menu(menu)
        menu.exec(point)
        menu.deleteLater()

    def _mode_index(self) -> int:
        listener = self.app.wake_listener
        return (2 if listener.live else 1) if listener.active else 0

    def _mode(self, index: int) -> None:
        self.muted = index == 0
        self.error_until = self.preview_until = 0.0
        try:
            (self.app.mute, self.app.start_wake, self.app.start_live)[index]()
        except (OSError, ValueError, sd.PortAudioError) as error:
            self._error(error, title="Microphone unavailable")

        self._poll()

    def _speech(self, checked: bool) -> None:
        self.app.tts_enabled = checked
        self.app.remember(tts_enabled=checked)

    def _selection(self) -> None:
        """Mirror the app's model and persona in the chat window."""
        name = self.app.conversation.llm.model
        index = self.chat.model.findText(name)
        if name and index < 0:
            index = self.chat.model.count()
            self.chat.model.addItem(name)

        self.chat.model.setCurrentIndex(index)
        self.chat.history.setPlaceholderText(
            "Ask me anything." if name else "Choose a chat model in Settings to get started."
        )
        self.chat.persona.setCurrentIndex(self.chat.persona.findData(self.app.persona))
        self.chat.set_assistant_name(PERSONAS[self.app.persona].name)

    def _select(self, *, model: str = "", persona: str = "") -> None:
        self.settings = self.app.change_selection(model=model, persona=persona)
        self._drain()
        self._new_request()
        self._poll()

    def _new_request(self, text: str = "") -> None:
        """Clear feedback from the previous turn before a new one starts."""
        self.error_until = self.preview_until = 0.0
        self.title = ""
        self.detail = _preview(text)
        self.opening = self.latest = ""
        self.phase = State.THINKING

    def _reset(self) -> None:
        self.app.reset_chat()
        self._new_request()
        self.chat.history.clear()
        self._poll()

    def _press(self) -> None:
        self._new_request()
        self.hold.press()
        self._poll()

    def _release(self) -> None:
        self.hold.release(send=True)
        self._poll()

    def _stop(self) -> None:
        self.app.interrupt()
        # Discard pending preview data, including events queued before Stop.
        self._drain()
        self._new_request()
        self.hold.release(send=False)
        self._poll()

    def _decide(self, approve: bool) -> None:
        """Submit the displayed decision once through the same worker as typed input."""
        command = self.confirm_command
        if not command or command != self.app.conversation.pending_command:
            return

        self.confirm_command = None
        self.chat.append("Approve" if approve else "Reject", label="You")
        self._new_request()
        self.app.submit_text(command if approve else "/cancel")
        self._poll()

    def _send(self) -> None:
        text = self.chat.entry.text().strip()
        if not text or self.chat.busy:
            return

        self.confirm_command = None
        self.chat.entry.clear()
        self.chat.append(text, label="You")
        self._new_request(text)
        self.app.submit_text(text)
        self._poll()

    def _error(self, error: object, *, title: str | None = None) -> None:
        """Show a problem in plain language, in both views."""
        if isinstance(error, BaseException):
            _log.warning("Assistant error", exc_info=error)

        human_title, detail = _humanize_error(error)
        self.title = title or human_title
        self.detail = detail
        self.error_until = monotonic() + ERROR_SECONDS
        self.chat.append(detail, label=self.title, error=True)

    def _drain(self) -> None:
        """Keep the full transcript in chat and only two short excerpts for the pill."""
        # Qt is the sole consumer. Workers can only add events between these calls.
        while not self.output.events.empty():
            kind, text, extra = self.output.events.get_nowait()
            if kind == "state":
                if text == State.TRANSCRIBING:
                    self._new_request()

                self.phase = State(text)
            elif kind == "tool":
                self.phase = State.EXECUTING_TOOL
                self.title, self.detail = text, _preview(extra)
                self.chat.append(extra or text, label=f"Tool · {text}" if extra else "Tool")
            elif kind == "confirmation":
                self.confirm_command = text
                for panel in (self.chat.confirmation, self.overlay.confirmation):
                    panel.details.setPlainText(extra)
            elif kind == "assistant":
                self.chat.append("", label=text)
                self.phase = State.REPLYING
            elif kind == "user":
                self.chat.append(text, label="You")
                self.detail = _preview(text)
            elif kind == "error":
                self._error(text, title=extra)
            elif kind == "text":
                if self.phase == State.EXECUTING_TOOL:
                    self.chat.append("", label=PERSONAS[self.app.persona].name)
                    self.phase = State.REPLYING
                self.chat.append(text)
                self.opening = (self.opening + text)[: 2 * LIVE_CHARS]
                self.latest = (self.latest + text)[-2 * LIVE_CHARS :]

    def _busy(self) -> bool:
        return self.hold.active or self.settings is not None or self.app.turn_pending()

    def _activity(self) -> tuple[State, float]:
        """Resolve the visible state in priority order for both windows."""
        now = monotonic()
        listener = self.app.wake_listener
        playback = self.app.speech_synthesizer.playback

        if self.confirm_command:
            return State.AWAITING_CONFIRMATION, 0.0

        level = self.hold.recording.level if self.hold.active else listener.recording_level
        if level is not None:
            return State.RECORDING, level

        if self.settings:
            return State.SWITCHING, 0.0

        if now < self.error_until:
            return State.ERROR, 0.0

        if playback.active:
            return State.SPEAKING, playback.level

        if self.app.turn_pending():
            return self.phase, 0.0

        if self.compact and now < self.preview_until:
            return State.COMPLETED, 0.0

        if self.compact and not self.app.conversation.llm.model:
            return State.NEEDS_INPUT, 0.0

        if listener.active:
            return State.LISTENING, 0.0

        return (State.MUTED if self.muted else State.IDLE), 0.0

    def _context(self, state: State) -> tuple[str, str]:
        match state:
            case State.ERROR | State.EXECUTING_TOOL:
                return self.title, self.detail
            case State.NEEDS_INPUT:
                return "Pick a model to get started", "Click to open chat."
            case State.RECORDING:
                return "I'm listening", "Release to send." if self.hold.active else ""
            case State.TRANSCRIBING:
                return "Understanding your words", "Turning your speech into text."
            case State.THINKING:
                return "You asked", self.detail
            case State.REPLYING:
                return "Answer", _preview(self.latest, latest=True)
            case State.SPEAKING | State.COMPLETED:
                return "Answer", _preview(self.opening)
            case _:
                return "", ""

    def _collect_updates(self) -> None:
        """Check completion before draining so the final text is included in the preview."""
        job = self.app.current_turn
        if job is self.completed or (job is not None and not job.done()):
            job = None

        self._drain()

        settings = self.settings
        if settings and settings.done():
            if not settings.cancelled() and (error := settings.exception()):
                self._error(error)

            self.settings = None
            self._selection()

        if job is None:
            return

        self.completed = job
        if job.cancelled():
            return

        if error := job.exception():
            self._error(error)
        elif self.opening.strip() and monotonic() >= self.error_until:
            duration = PREVIEW_SECONDS_SPOKEN if self.app.tts_enabled else PREVIEW_SECONDS_SILENT
            self.preview_until = monotonic() + duration

    def _poll(self) -> None:
        """Update both views without waiting for the worker or the audio callback."""
        self._collect_updates()
        # A reset or another turn invalidates the displayed decision in both views.
        if self.confirm_command != self.app.conversation.pending_command:
            self.confirm_command = None
        state, level = self._activity()
        self.chat.confirmation.setVisible(state == State.AWAITING_CONFIRMATION)
        switching = self.settings is not None
        self.chat.set_activity(busy=self._busy(), switching=switching, recording=self.hold.active)
        self.overlay.mic_button.setEnabled(not switching)
        self.chat.speech.setChecked(self.app.tts_enabled)
        self.chat.mode.setCurrentIndex(self._mode_index())

        if state != self.last_state:
            self.chat.display(state)
            self.last_state = state

        if self.compact:
            title, detail = self._context(state)
            wake = state == State.LISTENING and not self.app.wake_listener.live
            self.overlay.display(
                state,
                PERSONAS[self.app.persona].name,
                level,
                context_title=title,
                context_detail=detail,
                label="Wake word" if wake else "",
            )

        interval = IDLE_MS if state in (State.IDLE, State.MUTED, State.NEEDS_INPUT) else ACTIVE_MS
        if self.timer.interval() != interval or not self.timer.isActive():
            self.timer.start(interval)

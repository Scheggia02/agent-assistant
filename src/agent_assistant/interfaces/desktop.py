"""One Qt session. Only the GUI thread drains worker events and touches widgets."""

from __future__ import annotations

import logging
import re
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from queue import SimpleQueue
from time import monotonic

import sounddevice as sd
from PySide6.QtCore import QPoint, QProcess, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMenu, QToolTip

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS, REPLY_RESERVE_TOKENS
from agent_assistant.interfaces.chat import ChatWindow
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.output import Cue
from agent_assistant.interfaces.overlay import Overlay
from agent_assistant.interfaces.push_to_talk import HoldToTalk
from agent_assistant.interfaces.settings import MODE_LABELS, SettingsDialog
from agent_assistant.interfaces.theme import PERSONA_COLORS, style_menu
from agent_assistant.math.parser import parse_content

_log = logging.getLogger(__name__)

SHORTCUT_TIMEOUT_MS = 60_000  # Discard capture if a global key release is lost.
IDLE_MS = 140  # Poll interval while nothing is happening.
ACTIVE_MS = 40  # Poll interval while audio or a reply is live.
ERROR_SECONDS = 6.0  # Long enough to read the attention overlay.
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


def _preview_text(text: str) -> str:
    """Strip Markdown only from prose so symbols inside math, code and URLs survive."""
    parts = (
        _MARKDOWN.sub("", part.content) if part.kind == "markdown" else part.content
        for part in parse_content(text)
    )
    return " ".join("".join(parts).split())


def _preview(text: str, *, latest: bool = False) -> str:
    """Keep either the opening words or the streaming tail within two lines."""
    text = _preview_text(text)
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

    def write_secondary_activity(self, text: str, *, url: str = "") -> None:
        self.events.put(("secondary", text, url))

    def separator(self) -> None:
        # Reply emits this after saving the answer, before waiting for speech.
        self.events.put(("reply_done", "", ""))

    def transcription(self, text: str) -> None:
        self.events.put(("user", text, ""))

    def tool_activity(self, name: str, detail: str = "") -> None:
        if len(detail) > 100:
            detail = detail[:100] + "..."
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
        self.selection_job: Future[None] | None = None
        self.completed: Future | None = None
        self.confirm_command: str | None = None
        self.muted = False
        self._muting = False
        self.last_state: State | None = None
        self._new_request()

        qt = QApplication.instance() or QApplication([])
        if not isinstance(qt, QApplication):
            raise RuntimeError("The desktop requires a QApplication.")

        self.qt = qt
        self.qt.setApplicationName("Agent Assistant")
        self.qt.setQuitOnLastWindowClosed(True)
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
            self.settings.shortcut.setChecked(False)
            if self.portal.state() != QProcess.ProcessState.NotRunning:
                self.portal.kill()
                self.portal.waitForFinished(1000)

    def _setup(self, app: Application) -> None:
        self.app = app
        self.hold = HoldToTalk(app)
        self.overlay = overlay = Overlay()
        overlay.menu_requested.connect(self._menu)
        overlay.send_requested.connect(self._send)
        overlay.stop_requested.connect(self._stop)
        overlay.open_chat.connect(lambda: self._show(False))

        self.chat = chat = ChatWindow()
        self.settings = settings = SettingsDialog(chat, app)
        chat.settings_button.clicked.connect(settings.present)
        chat.hidden.connect(settings.hide)
        settings.model.textActivated.connect(lambda name: self._select(model=name))
        settings.persona.activated.connect(
            lambda i: self._select(persona=settings.persona.itemData(i))
        )
        settings.mode.activated.connect(self._mode)
        settings.thinking.clicked.connect(self._update_warning)
        settings.shortcut.clicked.connect(self._set_shortcut)

        self.portal = QProcess(chat)
        self.portal.readyReadStandardOutput.connect(self._shortcut_events)
        self.portal.finished.connect(self._shortcut_closed)
        self.portal.errorOccurred.connect(self._shortcut_closed)
        self.shortcut_held = False
        self.hold_timeout = QTimer(chat)
        self.hold_timeout.setSingleShot(True)
        self.hold_timeout.timeout.connect(self._cancel_shortcut)
        chat.send_requested.connect(self._send)
        chat.stop_requested.connect(self._stop)
        chat.clear.clicked.connect(self._reset)
        chat.overlay.clicked.connect(lambda: self._show(True))
        self.warning_timer = QTimer(chat)
        self.warning_timer.setSingleShot(True)
        self.warning_timer.setInterval(120)
        self.warning_timer.timeout.connect(self._update_warning)
        chat.entry.textChanged.connect(self.warning_timer.start)
        chat.info.clicked.connect(self._model_info)
        QShortcut(QKeySequence("Esc"), chat, self._stop)
        QShortcut(QKeySequence("Ctrl+Q"), chat, self._quit)

        for panel in (chat.confirmation, overlay.confirmation):
            panel.approve.clicked.connect(lambda: self._decide(True))
            panel.reject.clicked.connect(lambda: self._decide(False))

        chat.mic.pressed.connect(self._mic_pressed)
        chat.mic.clicked.connect(self._mic_clicked)
        overlay.mic_button.pressed.connect(self._overlay_press)
        overlay.mic_button.released.connect(self._release)

        self._selection()
        self._show(self.compact)

    def _show(self, compact: bool) -> None:
        """Switch between the overlay and the chat window."""
        self.compact = compact
        self.preview_until = 0.0
        if compact:
            self.overlay.show()
            self.chat.hide()
        else:
            self.overlay.set_typing(False)
            self.chat.show()
            self.chat.raise_()
            self.chat.activateWindow()
            self.chat.entry.setFocus()
            self.overlay.hide()
            if not self.app.conversation.llm.model:
                self.settings.present()

        self.last_state = None
        self._poll()

    def _quit(self) -> None:
        self.qt.quit()

    def _menu(self, point: QPoint) -> None:
        menu = QMenu(self.overlay)
        idle = not self.hold.active and self.selection_job is None

        menu.addAction("Open chat", lambda: self._show(False))

        label = "Discard recording" if self.last_state == State.RECORDING else "Stop reply"
        stop = menu.addAction(label, self._stop)
        stop.setEnabled(self._busy())
        menu.addSeparator()

        current_mode = self._mode_index()
        for index, label in enumerate(MODE_LABELS):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(current_mode == index)
            action.setEnabled(idle)
            action.triggered.connect(lambda checked=False, i=index: self._mode(i))

        if not self.settings.shortcut.isHidden():
            shortcut = menu.addAction(self.settings.shortcut.text())
            shortcut.setCheckable(True)
            shortcut.setChecked(self.settings.shortcut.isChecked())
            shortcut.triggered.connect(self.settings.shortcut.click)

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

    def _set_shortcut(self, enabled: bool) -> None:
        if enabled:
            self.settings.shortcut.setText("Assigning shortcut…")
            helper = Path(__file__).with_name("_portal.py")
            self.portal.start("/usr/bin/python3", ["-I", "-u", str(helper)])
        else:
            self._cancel_shortcut()
            self.portal.kill()

    def _shortcut_closed(self) -> None:
        self.settings.shortcut.setText("Global push-to-talk")
        if self.settings.shortcut.isChecked():
            self.settings.shortcut.setChecked(False)
            self._cancel_shortcut()
            detail = (
                bytes(self.portal.readAllStandardError().data()).decode(errors="replace").strip()
            )
            if detail == "Desktop shortcut request cancelled.":
                return
            _log.warning("Global shortcut disabled: %s", detail)
            self._error(
                "Check desktop permissions and system Python Gio.", title="Shortcut unavailable"
            )

    def _shortcut_events(self) -> None:
        while self.portal.canReadLine():
            line = bytes(self.portal.readLine().data()).decode(errors="replace").strip()
            if self.settings.shortcut.isChecked():
                self._shortcut_event(line)

    def _shortcut_event(self, line: str) -> None:
        if line.startswith("ready "):
            self.settings.shortcut.setText(line.removeprefix("ready "))
        elif line == "press":
            if QApplication.activeModalWidget() is not None:
                return
            if self.hold.active or self.selection_job or self.app.conversation.pending_user_command:
                return
            self.shortcut_held = True
            self._press()
            self.shortcut_held = self.hold.active
            if self.shortcut_held:
                self.hold_timeout.start(SHORTCUT_TIMEOUT_MS)
        elif line == "release" and self.shortcut_held:
            self.shortcut_held = False
            self.hold_timeout.stop()
            self._release()

    def _cancel_shortcut(self) -> None:
        if self.shortcut_held:
            self._stop()

    def _update_warning(self) -> None:
        draft = self.chat.entry.toPlainText().strip()
        chat = self.app.conversation
        message = chat.context_warning(draft) if chat.llm.model else ""
        self.chat.warning.setText(message)
        self.chat.warning.setVisible(bool(message))

    def _mode_index(self) -> int:
        listener = self.app.wake_listener
        return (2 if listener.live else 1) if listener.active else 0

    def _mode(self, index: int) -> None:
        self.muted = index == 0
        self.error_until = self.preview_until = 0.0
        if self.muted and self._hands_free_capture():
            self._stop(mute=True)
            return
        try:
            (self.app.mute, self.app.start_wake, self.app.start_live)[index]()
        except (OSError, ValueError, sd.PortAudioError) as error:
            self._error(error, title="Microphone unavailable")

        self._poll()

    def _model_info(self) -> None:
        conversation = self.app.conversation
        llm = conversation.llm
        used, limit = conversation.context_usage()
        lines = [
            f"Model   {llm.model}",
            f"Session   ≈{used:,} / {limit:,} tokens ({used / limit:.0%})",
            f"Reply reserve   {REPLY_RESERVE_TOKENS:,} tokens",
        ]
        if llm.context_limit:
            lines.append(f"Model maximum   {llm.context_limit:,} tokens")
        lines.append("Capabilities   " + ", ".join(sorted(llm.capabilities)))
        button = self.chat.info
        QToolTip.showText(button.mapToGlobal(button.rect().bottomLeft()), "\n".join(lines), button)

    def _selection(self) -> None:
        """Refresh both windows after a model or persona change."""
        accent = PERSONA_COLORS[self.app.persona]
        self.chat.set_accent(accent)
        self.overlay.set_accent(accent)
        self.last_state = None
        self.settings.sync_selection()
        model = self.app.conversation.llm.model
        self.chat.history.setPlaceholderText(
            "Ask me anything." if model else "Choose a chat model in Settings to get started."
        )
        self.chat.set_identity(PERSONAS[self.app.persona].name, model)
        self._update_warning()

    def _select(self, *, model: str = "", persona: str = "") -> None:
        self.selection_job = self.app.change_selection(model=model, persona=persona)
        self._drain()
        self._new_request()
        self._poll()

    def _new_request(self, text: str = "") -> None:
        """Clear feedback from the previous turn before a new one starts."""
        self._answered_turn: Future | None = None
        self.error_until = self.preview_until = 0.0
        self.title = ""
        self.detail = _preview(text)
        self.opening = self.latest = ""
        self._voice_prompt_visible = False
        self.phase = State.THINKING

    def _reset(self) -> None:
        self.app.reset_chat()
        self._new_request()
        self.chat.history.clear()
        self._update_warning()
        self._poll()

    def _hands_free_capture(self) -> bool:
        """Include the gap between automatic submission and the next GUI refresh."""
        if self.app.wake_listener.recording_level is not None:
            return True
        return self.last_state in (State.LISTENING, State.RECORDING, State.TRANSCRIBING) and (
            self.app.hands_free_turn_pending()
        )

    def _mic_pressed(self) -> None:
        # Mute immediately. Releasing this same press must never start a manual take.
        self._muting = self.app.wake_listener.active
        if self._muting:
            self._mode(0)

    def _mic_clicked(self) -> None:
        if self._muting:
            self._poll()
        elif self.hold.active:
            self._release()
        else:
            self._press()

    def _overlay_press(self) -> None:
        if self._hands_free_capture():
            self._stop(mute=True)
        else:
            self._press()

    def _press(self) -> None:
        self._new_request()
        self.hold.press()
        self._poll()

    def _release(self) -> None:
        self.hold.release(send=True)
        self._poll()

    def _stop(self, *, mute: bool = False) -> None:
        self.shortcut_held = False
        self.hold_timeout.stop()
        mute = mute or self._hands_free_capture()
        if mute:
            self.muted = True
        pending = self.app.turn_pending()
        self.app.interrupt(mute=mute)
        self._drain(discard_transcript=pending or mute)
        if pending and self._voice_prompt_visible and not self.opening:
            self.chat.history.add_activity("Voice request cancelled.")
        self._new_request()
        self.hold.release(send=False)
        if self.app.turn_pending():
            self.phase = State.STOPPING
        self._poll()

    def _decide(self, approve: bool) -> None:
        """Submit the displayed decision once through the same worker as typed input."""
        command = self.confirm_command
        if not command or command != self.app.conversation.pending_user_command:
            return

        self.confirm_command = None
        self.chat.history.add_message("You", "Approve" if approve else "Reject")
        self._new_request()
        self.app.submit_text(command if approve else "/cancel")
        self._poll()

    def _send(self) -> None:
        if self.compact and (not self.overlay.typing or self.app.conversation.pending_user_command):
            return
        entry = self.overlay.entry if self.compact else self.chat.entry
        text = entry.toPlainText().strip()

        if not text or (self._busy() and not self._can_follow_up()):
            return

        entry.clear()
        if self.compact:
            self.overlay.set_typing(False)
        self.confirm_command = None
        self.chat.history.add_message("You", text)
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
        self.chat.history.add_message(self.title, detail, error=True)

    def _drain(self, *, discard_transcript: bool = False) -> None:
        """Keep the full transcript in chat and only two short excerpts for the overlay."""
        history = self.chat.history
        transcript = ""
        reply_chunks: list[str] = []
        # Qt is the sole consumer. Workers can only add events between these calls.
        while not self.output.events.empty():
            kind, text, extra = self.output.events.get_nowait()
            # Format consecutive tokens together, before the next label or source.
            if reply_chunks and kind != "text":
                history.append_reply_chunk("".join(reply_chunks))
                reply_chunks.clear()

            # On cancellation, keep a queued prompt only if its answer also arrived.
            if kind == "user":
                transcript = text
                if discard_transcript:
                    continue
            if transcript and kind != "state":
                self._voice_prompt_visible = True
                history.add_message("You", transcript)
                self.detail = _preview(transcript)
                transcript = ""

            if kind == "state":
                if text == State.TRANSCRIBING:
                    self._new_request()

                self.phase = State(text)
            elif kind == "reply_done":
                history.finish_reply()
                self._answered_turn = self.app.current_turn
            elif kind == "tool":
                self.phase = State.EXECUTING_TOOL
                self.title, self.detail = text, _preview(extra)
                detail = f"  ·  {extra}" if extra else ""
                history.add_activity(f"{text}{detail}")
            elif kind == "secondary":
                history.add_activity(text, url=extra)
            elif kind == "confirmation":
                self.confirm_command = text
                for panel in (self.chat.confirmation, self.overlay.confirmation):
                    panel.details.setPlainText(extra)
            elif kind == "assistant":
                history.add_message(text)
                self.phase = State.REPLYING
            elif kind == "error":
                self._error(text, title=extra)
            elif kind == "text":
                if self.phase == State.EXECUTING_TOOL:
                    history.add_message(PERSONAS[self.app.persona].name)
                    self.phase = State.REPLYING
                reply_chunks.append(text)
                self.opening = (self.opening + text)[: 2 * LIVE_CHARS]
                self.latest = (self.latest + text)[-2 * LIVE_CHARS :]

        if reply_chunks:
            history.append_reply_chunk("".join(reply_chunks))

    def _input_locked(self) -> bool:
        return (
            self.hold.active
            or self.selection_job is not None
            or self.app.wake_listener.recording_level is not None
        )

    def _busy(self) -> bool:
        return (
            self._input_locked()
            or self.app.turn_pending()
            or self.app.speech_synthesizer.playback.active
        )

    def _can_follow_up(self) -> bool:
        """A completed answer can still be waiting for synthesis or playback."""
        if self.compact or self._input_locked() or self.app.conversation.pending_user_command:
            return False
        return not self.app.turn_pending() or self.app.current_turn is self._answered_turn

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

        if self.selection_job:
            return State.SWITCHING, 0.0

        if now < self.error_until:
            return State.ERROR, 0.0

        if self.phase == State.STOPPING and self.app.turn_pending():
            return State.STOPPING, 0.0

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

    def _chat_label(self, state: State) -> str:
        if state == State.RECORDING:
            if self.shortcut_held:
                return "Recording · release to send"
            return "Recording · mic to send" if self.hold.active else "Recording · mic to mute"
        if state != State.LISTENING:
            return ""

        listener = self.app.wake_listener
        if not listener.live:
            return f"Say “{listener.profile.wake_phrase}”"
        if listener.is_input_quiet:
            return f"Live · check mic {listener.mic_label} input"
        return "Live · speak now" if listener.ready else "Live · getting ready…"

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
            case State.COMPLETED:
                return "", _preview_text(self.opening)
            case State.SPEAKING:
                return "Answer", _preview(self.opening)
            case _:
                return "", ""

    def _collect_updates(self) -> None:
        """Check completion before draining so the final text is included in the preview."""
        job = self.app.current_turn
        if job is self.completed or (job is not None and not job.done()):
            job = None

        self._drain()

        selection = self.selection_job
        if selection and selection.done():
            if not selection.cancelled() and (error := selection.exception()):
                self._error(error)

            self.selection_job = None
            self._selection()

        if job is None:
            return

        self.completed = job
        self._update_warning()
        if job.cancelled():
            return

        if self.phase == State.STOPPING:
            return

        if error := job.exception():
            self._error(error)
        elif not self.app.tts_enabled and self.opening.strip() and monotonic() >= self.error_until:
            self.preview_until = monotonic() + PREVIEW_SECONDS_SILENT

    def _poll(self) -> None:
        """Update both views without waiting for the worker or the audio callback."""
        self._collect_updates()
        # A reset or another turn invalidates the displayed decision in both views.
        if self.confirm_command != self.app.conversation.pending_user_command:
            self.confirm_command = None
        state, level = self._activity()
        self.chat.confirmation.setVisible(state == State.AWAITING_CONFIRMATION)
        switching = self.selection_job is not None
        busy = self._busy()
        self.chat.set_activity(
            busy=busy,
            follow_up=busy and self._can_follow_up(),
            switching=switching,
            recording=self.hold.active,
            hands_free=self.app.wake_listener.active,
        )
        self.chat.info.setEnabled(not switching and bool(self.app.conversation.llm.model))
        self.settings.sync_activity(
            busy=busy, switching=switching, recording=self.hold.active, mode=self._mode_index()
        )
        self.overlay.mic_button.setEnabled(not switching and not self.shortcut_held)
        self.chat.mic.setEnabled(not switching and not self.shortcut_held)

        if state != self.last_state or state == State.LISTENING:
            self.last_state = state
            tip = "Mute and discard recording" if self._hands_free_capture() else "Hold to talk"
            self.overlay.mic_button.setToolTip(tip)
            self.overlay.mic_button.setAccessibleName(tip)
            self.chat.display(state, self._chat_label(state))

        wake = state == State.LISTENING and not self.app.wake_listener.live
        if self.compact:
            title, detail = self._context(state)
            self.overlay.display(
                state,
                PERSONAS[self.app.persona].name,
                level,
                context_title=title,
                context_detail=detail,
                label="Wake word" if wake else "",
                wake=wake,
            )
        else:
            self.chat.mark.display(state, self.chat.accent, level, wake)

        interval = IDLE_MS if state in (State.IDLE, State.MUTED, State.NEEDS_INPUT) else ACTIVE_MS
        if self.timer.interval() != interval or not self.timer.isActive():
            self.timer.start(interval)

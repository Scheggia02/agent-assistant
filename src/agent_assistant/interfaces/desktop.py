"""One Qt session. Only the main thread touches widgets or changes views.

Workers never touch Qt. They push plain events onto ``DesktopOutput``, and
a GUI-thread timer drains them, samples audio levels and redraws both views
of the one conversation: the chat window and the overlay pill.

The overlay is told what is actually happening -- what the user said, which
tool is running and with what, the reply being written, a finished answer,
a problem in plain words -- not just a bare state.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from time import monotonic

from PySide6.QtCore import QPoint, QTimer
from PySide6.QtGui import QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMenu

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.chat import MODE_LABELS, ChatWindow
from agent_assistant.interfaces.output import AssistantState as AssistantState
from agent_assistant.interfaces.output import Cue
from agent_assistant.interfaces.overlay import Overlay
from agent_assistant.interfaces.push_to_talk import HoldToTalk
from agent_assistant.interfaces.theme import style_menu

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

IDLE_MS = 140  # Poll interval while nothing is happening.
ACTIVE_MS = 40  # Poll interval while audio or a reply is live.
ERROR_SECONDS = 6.0  # Long enough to read the attention pill.
TOOL_FLASH_SECONDS = 1.0  # Keeps a fast tool and its result readable.
PREVIEW_SECONDS_SPOKEN = 3.0  # Finished reply that was also read aloud.
PREVIEW_SECONDS_SILENT = 8.0  # Finished reply with speech off: time to read.
LIVE_CHARS = 70  # About two lines of the overlay's detail text.

# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

# States where nothing is in progress, so a reply preview or a setup prompt
# may take over the overlay.
_RESTING = frozenset(
    {AssistantState.IDLE, AssistantState.MUTED, AssistantState.LISTENING}
)

# Overlay states that open the chat when the pill is clicked. COMPLETED and
# NEEDS_INPUT are overlay-only; they are not AssistantState members.
_OPENS_CHAT = frozenset({"ERROR", "NEEDS_INPUT", "COMPLETED"})

# ---------------------------------------------------------------------------
# Tools: how each one is described to the user
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ToolCopy:
    """Human wording for one tool. Raw tool names are never shown."""

    title: str  # Overlay title while it runs, e.g. "Calculating".
    icon: str  # Overlay activity icon.
    noun: str  # Chat note reads "Used <noun>".
    argument: str = ""  # The argument worth showing, e.g. "expression".
    joiner: str = " → "  # Placed between the argument and the result.


_CALCULATOR = _ToolCopy(
    "Calculating", "calculator", "the calculator", "expression", " = "
)
_CLOCK = _ToolCopy("Checking the time", "clock", "the clock")
_CALENDAR = _ToolCopy("Checking the date", "calendar", "the calendar")
_SEARCH = _ToolCopy("Searching the web", "search", "web search", "query")
_FILE = _ToolCopy("Reading a file", "file", "a file", "path")

# Every tool name the app might report, mapped to its wording.
_TOOL_COPY: dict[str, _ToolCopy] = {
    **dict.fromkeys(("calc", "calculator", "calculate", "math"), _CALCULATOR),
    **dict.fromkeys(("time", "clock", "get_time", "current_time"), _CLOCK),
    **dict.fromkeys(("date", "get_date", "calendar"), _CALENDAR),
    **dict.fromkeys(("search", "web_search", "browse"), _SEARCH),
    **dict.fromkeys(("file", "read_file", "open_file"), _FILE),
}

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

# Fragments of connection-failure messages from common HTTP clients.
_CONNECTION_HINTS = (
    "connection refused",
    "failed to connect",
    "failed to establish",
    "connecterror",
    "max retries",
)

_MARKDOWN = re.compile(r"[*`#>]+")


def _humanize_error(error: object) -> tuple[str, str]:
    """Turn an exception or raw message into a short title and detail."""
    text = str(error).strip()
    lowered = text.lower()
    if isinstance(error, ConnectionError) or any(
        hint in lowered for hint in _CONNECTION_HINTS
    ):
        return (
            "Can't reach Ollama",
            "Make sure Ollama is running, then try again.",
        )
    if isinstance(error, TimeoutError) or "timed out" in lowered:
        return (
            "That took too long",
            "The model didn't answer in time. Please try again.",
        )
    if "model" in lowered and "not found" in lowered:
        return (
            "Model not found",
            "Choose an installed model in Settings.",
        )
    first_line = text.splitlines()[0] if text else ""
    return "Something went wrong", first_line or "Please try again."


def _one_line(text: str) -> str:
    """Flatten ``text`` for display: no Markdown marks or line breaks."""
    return " ".join(_MARKDOWN.sub("", text).split())


def _shorten(text: str, limit: int) -> str:
    """Cut ``text`` to ``limit`` characters, ending in an ellipsis."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _latest(text: str, limit: int = LIVE_CHARS) -> str:
    """The newest words of ``text``, which is what is being written now."""
    flat = _one_line(text)
    if len(flat) <= limit:
        return flat
    # Cut at a word boundary so the preview never starts mid-word.
    return "…" + flat[-limit:].split(" ", 1)[-1]


def _tool_copy(name: str) -> _ToolCopy | None:
    return _TOOL_COPY.get(name.lower().lstrip("/"))


def _tool_argument(copy: _ToolCopy | None, arguments: object) -> str:
    """Pick the one argument worth showing, as a short single line."""
    # Tool calls often carry their arguments as a JSON string.
    if isinstance(arguments, str) and arguments.lstrip().startswith("{"):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    if arguments is None or arguments == "":
        return ""
    if isinstance(arguments, dict):
        if copy and copy.argument in arguments:
            value = arguments[copy.argument]
        elif len(arguments) == 1:
            value = next(iter(arguments.values()))
        else:
            return ""
    else:
        value = arguments
    return _shorten(_one_line(str(value)), 80)


# ---------------------------------------------------------------------------
# Worker-facing output
# ---------------------------------------------------------------------------


class DesktopOutput:
    """Workers enqueue plain values. Even a hidden chat receives all text."""

    def __init__(self) -> None:
        self.events: SimpleQueue[tuple[str, object]] = SimpleQueue()

    @contextmanager
    def status(self, message: AssistantState) -> Generator[None]:
        self.events.put(("state", message))
        yield

    def begin_reply(self, name: str, thinking: bool) -> None:
        self.events.put(("assistant", name))

    def write(self, text: str) -> None:
        self.events.put(("text", text))

    def separator(self) -> None:
        pass

    def transcription(self, text: str) -> None:
        self.events.put(("user", text))

    def tool_started(self, name: str = "", arguments: object = None) -> None:
        """Report a tool call, e.g. ``("calculator", {"expression": …})``."""
        self.events.put(("tool", (name, arguments)))

    def tool_finished(self, result: object = None) -> None:
        """Report the result of the tool call that just ran."""
        self.events.put(("tool_done", result))

    def error(self, message: str) -> None:
        self.events.put(("error", message))

    def cue(self, sound: Cue) -> None:
        if sound == "error":
            self.events.put(("unheard", ""))


# ---------------------------------------------------------------------------
# Desktop session
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OverlayView:
    """What the overlay shows on one tick. ``None`` keeps its default."""

    state: AssistantState | str
    label: str | None = None
    title: str | None = None
    detail: str | None = None
    icon: str | None = None
    expanded: bool | None = None


class Desktop:
    """Coordinate model selection, input and both views of one conversation."""

    def __init__(self, output: DesktopOutput, *, compact: bool) -> None:
        self.output = output
        self.compact = compact
        self.settings: Future[None] | None = None
        self.completed: Future | None = None
        self.phase = AssistantState.IDLE
        self.muted = False
        self.last_state: AssistantState | None = None

        # What the overlay describes, gathered from worker events.
        self.heard = ""  # What the user last said or typed.
        self.reply = ""  # Text of the current or last reply.
        self.reply_ready = False  # A finished reply waits to be previewed.
        self.preview_until = 0.0
        self.tool_name = ""
        self.tool_argument = ""  # E.g. the expression being calculated.
        self.tool_result = ""
        self.tool_until = 0.0
        self.error_title = ""
        self.error_detail = ""
        self.error_until = 0.0
        self.overlay_key = ""  # State name the overlay currently shows.

        self.qt = QApplication.instance() or QApplication([])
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
            self._save_position()

    # -- Setup -------------------------------------------------------------

    def _setup(self, app: Application) -> None:
        self.app = app
        self.hold = HoldToTalk(app)
        prefs = app.preferences

        # Overlay. Restore the position before the size mode: the saved
        # point belongs to the compact pill, so a docked pill comes back
        # docked even when it is pinned expanded.
        self.overlay = overlay = Overlay()
        overlay.restore_position(prefs.overlay_x, prefs.overlay_y)
        try:
            overlay.set_size_mode(getattr(prefs, "overlay_size", "auto"))
        except ValueError:
            pass  # Unknown saved value: keep the automatic default.
        overlay.menu_requested.connect(self._menu)
        overlay.stop_requested.connect(self._stop)
        overlay.activated.connect(self._overlay_clicked)
        overlay.position_changed.connect(self._save_position)
        overlay.size_mode_changed.connect(
            lambda mode: self.app.remember(overlay_size=mode)
        )

        # Chat window.
        self.chat = chat = ChatWindow(app.models)
        chat.send_requested.connect(self._send)
        chat.stop_requested.connect(self._stop)
        chat.clear.clicked.connect(self._reset)
        chat.speech.clicked.connect(self._speech)
        chat.overlay.clicked.connect(lambda: self._show(True))
        chat.model.textActivated.connect(lambda name: self._select(model=name))
        chat.persona.activated.connect(
            lambda i: self._select(persona=chat.persona.itemData(i))
        )
        chat.mode.activated.connect(self._mode)
        chat.cancel_hold.connect(lambda: self.hold.release(send=False))
        chat.close_requested.connect(lambda: self._show(True))
        QShortcut(QKeySequence("Esc"), chat, self._stop)
        QShortcut(QKeySequence("Ctrl+Q"), chat, self._quit)

        # Both push-to-talk buttons drive the same recording.
        for mic in (chat.mic, overlay.mic_button):
            mic.pressed.connect(self._press)
            mic.released.connect(self._release)

        self._selection()
        if not app.conversation.llm.model:
            chat.note("Choose a chat model in Settings to get started.")
            chat.show_settings(True)
        self._show(self.compact)

    # -- Views -------------------------------------------------------------

    def _show(self, compact: bool) -> None:
        """Switch between the overlay and the chat window."""
        self.compact = compact
        self.reply_ready = False  # Don't replay a preview already seen.
        if compact:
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

    def _overlay_clicked(self) -> None:
        """A click on an error, a setup prompt or a reply opens the chat."""
        if self.overlay_key in _OPENS_CHAT:
            self._show(False)

    def _save_position(self, point: QPoint | None = None) -> None:
        """Remember where the overlay is docked, for the next launch."""
        # Wayland doesn't let apps place their own windows.
        if QApplication.platformName().startswith("wayland"):
            return
        if point is None:
            point = self.overlay.anchor_position()
        prefs = self.app.preferences
        if (prefs.overlay_x, prefs.overlay_y) != (point.x(), point.y()):
            self.app.remember(overlay_x=point.x(), overlay_y=point.y())

    def _quit(self) -> None:
        self.chat.quitting = True  # Let the chat window close for real.
        self.qt.quit()

    # -- Overlay menu ------------------------------------------------------

    def _menu(self, point: QPoint) -> None:
        menu = QMenu(self.overlay)
        idle = not self.hold.active and self.settings is None

        # Menu item: open the full chat window.
        menu.addAction("Open chat", lambda: self._show(False))

        # Menu item: stop the current reply; greyed out when nothing runs.
        stop = menu.addAction("Stop reply", self._stop)
        stop.setEnabled(self._busy())
        menu.addSeparator()

        # Menu items: microphone mode, named as in the chat window. The
        # group makes them behave like radio buttons.
        modes = QActionGroup(menu)
        for index, label in enumerate(MODE_LABELS):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._mode_index() == index)
            action.setEnabled(idle)
            action.triggered.connect(
                lambda checked=False, i=index: self._mode(i)
            )
            modes.addAction(action)

        # Submenu: persona, one choice at a time.
        personas = menu.addMenu("Persona")
        personas.setEnabled(idle)
        persona_group = QActionGroup(personas)
        for key, profile in PERSONAS.items():
            action = personas.addAction(profile.name)
            action.setCheckable(True)
            action.setChecked(self.app.persona == key)
            action.triggered.connect(
                lambda checked=False, k=key: self._select(persona=k)
            )
            persona_group.addAction(action)

        # Submenu: overlay size (automatic, always expanded, always compact).
        menu.addSeparator()
        self.overlay.add_size_menu(menu)

        # Menu item: quit the whole app.
        menu.addSeparator()
        menu.addAction("Quit", self._quit)

        style_menu(menu)  # After building, so submenus get the style too.
        menu.exec(point)
        menu.deleteLater()

    # -- Selection and modes -----------------------------------------------

    def _mode_index(self) -> int:
        listener = self.app.wake_listener
        return (2 if listener.live else 1) if listener.active else 0

    def _mode(self, index: int) -> None:
        self.muted = index == 0
        self.error_until = 0.0
        (self.app.mute, self.app.start_wake, self.app.start_live)[index]()
        self._poll()

    def _speech(self, checked: bool) -> None:
        self.app.tts_enabled = checked
        self.app.remember(tts_enabled=checked)

    def _selection(self) -> None:
        """Mirror the app's model and persona in the chat window."""
        name = self.app.conversation.llm.model
        if name and self.chat.model.findText(name) < 0:
            self.chat.model.addItem(name)
        self.chat.model.setCurrentIndex(self.chat.model.findText(name))
        self.chat.persona.setCurrentIndex(
            self.chat.persona.findData(self.app.persona)
        )
        self.chat.set_assistant_name(PERSONAS[self.app.persona].name)

    def _select(self, *, model: str = "", persona: str = "") -> None:
        self.app.interrupt()
        self.settings = self.app.change_selection(
            model=model or self.app.conversation.llm.model,
            persona=persona or self.app.persona,
        )
        self._poll()

    # -- User actions ------------------------------------------------------

    def _new_request(self) -> None:
        """Clear feedback from the previous turn before a new one starts."""
        self.error_until = 0.0
        self.reply_ready = False
        self.heard = ""

    def _reset(self) -> None:
        self.app.reset_chat()
        self.tool_until = self.error_until = 0.0
        self.reply = self.heard = ""
        self.reply_ready = False
        self.chat.clear_conversation()

    def _press(self) -> None:
        self._new_request()
        self.hold.press()
        self._poll()

    def _release(self) -> None:
        self.hold.release(send=True)
        self._poll()

    def _stop(self) -> None:
        self.app.interrupt()
        self.tool_until = 0.0
        # A stopped reply is not an answer, so it gets no preview.
        self.reply = ""
        self.reply_ready = False
        self.hold.release(send=False)
        self._poll()

    def _send(self) -> None:
        text = self.chat.entry.text().strip()
        if not text or self.chat.busy:
            return
        self.chat.entry.clear()
        self.chat.append(text, label="You")
        self._new_request()
        self.heard = text
        self.app.submit_text(text)
        self._poll()

    def _error(self, error: object, *, title: str | None = None) -> None:
        """Show a problem in plain language, in both views."""
        if isinstance(error, BaseException):
            _log.warning("Assistant error", exc_info=error)
        human_title, detail = _humanize_error(error)
        self.error_title = title or human_title
        self.error_detail = detail
        self.error_until = monotonic() + ERROR_SECONDS
        self.chat.append(detail, label=self.error_title, error=True)

    # -- Tools -------------------------------------------------------------

    def _tool_started(self, name: str, arguments: object) -> None:
        # Fast tools often finish between two GUI ticks, so the tool state
        # is held briefly to stay readable.
        self.phase = AssistantState.EXECUTING_TOOL
        self.tool_until = monotonic() + TOOL_FLASH_SECONDS
        self.tool_name = name
        copy = _tool_copy(name)
        self.tool_argument = _tool_argument(copy, arguments)
        self.tool_result = ""

        # Chat note, e.g. "Used the calculator: (12 + 8) * 3".
        if copy:
            note = f"Used {copy.noun}"
        elif name:
            note = f"Used {name.replace('_', ' ')}"
        else:
            note = "Used a tool"
        if self.tool_argument:
            note += f": {self.tool_argument}"
        self.chat.note(note)

    def _tool_finished(self, result: object) -> None:
        if result is None or result == "":
            return
        self.tool_result = _shorten(_one_line(str(result)), 60)
        self.tool_until = monotonic() + TOOL_FLASH_SECONDS
        copy = _tool_copy(self.tool_name)
        joiner = copy.joiner if copy else " → "
        # Completes the note: "Used the calculator: (12 + 8) * 3 = 60".
        self.chat.extend_note(f"{joiner}{self.tool_result}")

    def _tool_detail(self) -> str | None:
        """Overlay detail for the running tool: argument, then result."""
        copy = _tool_copy(self.tool_name)
        joiner = copy.joiner if copy else " → "
        if self.tool_argument and self.tool_result:
            return f"{self.tool_argument}{joiner}{self.tool_result}"
        if self.tool_result:
            return f"Result: {self.tool_result}"
        return self.tool_argument or self._heard_detail()

    # -- Worker events -----------------------------------------------------

    def _drain(self) -> None:
        while True:
            try:
                kind, value = self.output.events.get_nowait()
            except Empty:
                break
            if kind == "state":
                self.phase = AssistantState(value)
                if self.phase == AssistantState.EXECUTING_TOOL:
                    self.tool_until = monotonic() + TOOL_FLASH_SECONDS
                else:
                    self.tool_until = 0.0
            elif kind == "tool":
                name, arguments = value
                self._tool_started(str(name or ""), arguments)
            elif kind == "tool_done":
                self._tool_finished(value)
            elif kind == "assistant":
                self.chat.append("", label=str(value))
                self.phase = AssistantState.REPLYING
                self.reply = ""
            elif kind == "user":
                self.chat.append(str(value), label="You")
                self.heard = str(value)
            elif kind == "error":
                self._error(value)
            elif kind == "unheard":
                self._error(
                    "No usable recording. Please try again.",
                    title="I didn't catch that",
                )
            else:
                self.chat.append(str(value))
                self.reply += str(value)

    # -- State -------------------------------------------------------------

    def _busy(self) -> bool:
        return (
            self.hold.active
            or self.settings is not None
            or self.app.turn_pending()
        )

    def _activity(self) -> tuple[AssistantState, float]:
        """The current state and audio level, most urgent first."""
        listener = self.app.wake_listener
        if self.hold.active:
            return AssistantState.RECORDING, self.hold.recording.level
        if (level := listener.recording_level) is not None:
            return AssistantState.RECORDING, level
        if self.settings:
            return AssistantState.SWITCHING, 0.0
        if monotonic() < self.error_until:
            return AssistantState.ERROR, 0.0
        playback = self.app.speech_synthesizer.playback
        if playback.active:
            return AssistantState.SPEAKING, playback.level
        if monotonic() < self.tool_until:
            return AssistantState.EXECUTING_TOOL, 0.0
        if self.app.turn_pending():
            if self.phase == AssistantState.IDLE:
                return AssistantState.THINKING, 0.0
            return self.phase, 0.0
        if listener.active:
            return AssistantState.LISTENING, 0.0
        if self.muted:
            return AssistantState.MUTED, 0.0
        return AssistantState.IDLE, 0.0

    def _heard_detail(self) -> str | None:
        """Echo the request back, so the user knows it was understood."""
        if not self.heard:
            return None
        return f"You asked: “{_one_line(self.heard)}”"

    def _reply_preview(self) -> _OverlayView | None:
        """Show a finished reply for a moment; longer if it wasn't spoken."""
        if not self.reply_ready:
            return None
        now = monotonic()
        if not self.preview_until:
            # The clock starts once the reply is fully done, speech included.
            spoken = self.app.tts_enabled
            seconds = PREVIEW_SECONDS_SPOKEN if spoken else PREVIEW_SECONDS_SILENT
            self.preview_until = now + seconds
        if now >= self.preview_until:
            self.reply_ready = False
            return None
        return _OverlayView(
            "COMPLETED",
            title="Here's my answer",
            detail=_one_line(self.reply),
            expanded=True,  # Desktop times the preview, not the overlay.
        )

    def _overlay_view(self, state: AssistantState) -> _OverlayView:
        """Describe the current moment for the overlay, in plain words."""
        if state == AssistantState.ERROR:
            return _OverlayView(
                state, title=self.error_title, detail=self.error_detail
            )

        # Nothing in progress: a setup prompt or a finished reply may show.
        if state in _RESTING:
            if not self.app.conversation.llm.model:
                return _OverlayView(
                    "NEEDS_INPUT",
                    title="Pick a model to get started",
                    detail="Click here to open the chat window.",
                )
            preview = self._reply_preview()
            if preview is not None:
                return preview

        # The name stays fixed; the microphone mode goes in the state label.
        if state == AssistantState.LISTENING:
            if self.app.wake_listener.live:
                return _OverlayView(
                    state,
                    label="Listening",
                    title="I'm listening",
                    detail="Just start talking.",
                )
            return _OverlayView(
                state,
                label="Wake word",
                title="Waiting for the wake word",
                detail="Say it whenever you need me.",
            )

        if state == AssistantState.RECORDING:
            detail = "Release to send." if self.hold.active else None
            return _OverlayView(state, detail=detail)

        if state == AssistantState.THINKING:
            return _OverlayView(state, detail=self._heard_detail())

        # The tool's own title and icon, with what it's working on.
        if state == AssistantState.EXECUTING_TOOL:
            copy = _tool_copy(self.tool_name)
            return _OverlayView(
                state,
                title=copy.title if copy else None,
                icon=copy.icon if copy else None,
                detail=self._tool_detail(),
            )

        # While writing, show the newest words; while speaking, the start.
        if state == AssistantState.REPLYING:
            return _OverlayView(state, detail=_latest(self.reply) or None)
        if state == AssistantState.SPEAKING:
            return _OverlayView(state, detail=_one_line(self.reply) or None)

        return _OverlayView(state)

    def _show_overlay(self, state: AssistantState, level: float) -> None:
        view = self._overlay_view(state)
        self.overlay_key = str(getattr(view.state, "name", view.state))
        self.overlay.display(
            view.state,
            PERSONAS[self.app.persona].name,
            level,
            context_title=view.title,
            context_detail=view.detail,
            state_label=view.label,
            activity_icon=view.icon,
            expanded=view.expanded,
        )

    # -- Poll loop ---------------------------------------------------------

    def _poll(self) -> None:
        """Sample audio levels only on the GUI thread.

        Never waits for a worker.
        """
        self._drain()
        if self.settings and self.settings.done():
            if error := self.settings.exception():
                self._error(error)
            self.settings = None
            self._selection()

        job = self.app.current_turn
        if job and job is not self.completed and job.done():
            self._drain()
            # A cancelled future raises from exception(), so check first.
            error = None if job.cancelled() else job.exception()
            if error:
                self._error(error)
            elif self.reply.strip():
                self.reply_ready = True
                self.preview_until = 0.0
            self.completed = job
            self.phase = AssistantState.IDLE
            self.heard = ""
            self.tool_name = self.tool_argument = self.tool_result = ""

        state, level = self._activity()
        switching = self.settings is not None

        # Chat controls: lock what can't change mid-turn.
        self.chat.set_activity(
            busy=self._busy(), switching=switching, recording=self.hold.active
        )
        self.overlay.mic_button.setEnabled(not switching)
        self.chat.speech.setChecked(self.app.tts_enabled)
        self.chat.mode.setCurrentIndex(self._mode_index())
        if state != self.last_state:
            self.chat.display(state)
            self.last_state = state

        if self.compact:
            self._show_overlay(state, level)

        resting = state in (AssistantState.IDLE, AssistantState.MUTED)
        interval = IDLE_MS if resting else ACTIVE_MS
        if self.timer.interval() != interval or not self.timer.isActive():
            self.timer.start(interval)
"""One Qt session. Only the main thread touches widgets or changes views."""

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from queue import Empty, SimpleQueue
from time import monotonic

from PySide6.QtCore import QPoint, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMenu

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.chat import ChatWindow
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.output import Cue
from agent_assistant.interfaces.overlay import Overlay
from agent_assistant.interfaces.push_to_talk import HoldToTalk

IDLE_MS = 140
ACTIVE_MS = 40
ERROR_SECONDS = 3
TOOL_FLASH_SECONDS = 0.35


class DesktopOutput:
    """Workers enqueue plain values. Even a hidden chat receives all text."""

    def __init__(self) -> None:
        self.events: SimpleQueue[tuple[str, str]] = SimpleQueue()

    @contextmanager
    def status(self, message: State) -> Iterator[None]:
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

    def tool_started(self) -> None:
        self.events.put(("state", State.EXECUTING_TOOL))

    def error(self, message: str) -> None:
        self.events.put(("error", message))

    def cue(self, sound: Cue) -> None:
        if sound == "error":
            self.error("No usable recording. Please try again.")


class Desktop:
    """Coordinate model selection, manual input and the two views of one conversation."""

    def __init__(self, output: DesktopOutput, *, compact: bool) -> None:
        self.output = output
        self.compact = compact
        self.settings: Future[None] | None = None
        self.completed: Future | None = None
        self.phase = State.IDLE
        self.tool_until = 0.0
        self.muted = False
        self.error_until = 0.0
        self.last_state: State | None = None
        self.qt = QApplication.instance() or QApplication([])
        self.qt.setApplicationName("Agent Assistant")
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

    def _setup(self, app: Application) -> None:
        self.app = app
        self.hold = HoldToTalk(app)
        self.overlay = Overlay()
        prefs = app.preferences
        self.overlay.restore_position(prefs.overlay_x, prefs.overlay_y)
        self.overlay.menu_requested.connect(self._menu)
        self.overlay.stop_requested.connect(self._stop)

        self.chat = chat = ChatWindow(app.models)
        chat.send.clicked.connect(self._send)
        chat.entry.returnPressed.connect(self._send)
        chat.clear.clicked.connect(self._reset)
        chat.stop.clicked.connect(self._stop)
        chat.speech.clicked.connect(self._speech)
        chat.overlay.clicked.connect(lambda: self._show(True))
        chat.model.textActivated.connect(lambda name: self._select(model=name))
        chat.persona.activated.connect(lambda i: self._select(persona=chat.persona.itemData(i)))
        chat.mode.activated.connect(self._mode)
        chat.cancel_hold.connect(lambda: self.hold.release(send=False))
        QShortcut(QKeySequence("Esc"), chat, self._stop)
        for mic in (chat.mic, self.overlay.mic):
            mic.pressed.connect(self._press)
            mic.released.connect(self._release)
        self._selection()
        self._show(self.compact)
        if not app.conversation.llm.model:
            self.output.error("Choose an installed chat model in the chat window.")
        self._poll()

    def _show(self, compact: bool) -> None:
        self.compact = compact
        if compact:
            self.app.tts_enabled = True
            self.overlay.show()
            self.chat.hide()
        else:
            self._save_position()
            self.chat.show()
            self.chat.activateWindow()
            self.chat.entry.setFocus()
            self.overlay.hide()
        self.last_state = None
        self._poll()

    def _save_position(self) -> None:
        if not self.overlay.isVisible() or QApplication.platformName().startswith("wayland"):
            return
        pos = self.overlay.pos()
        prefs = self.app.preferences
        if (prefs.overlay_x, prefs.overlay_y) != (pos.x(), pos.y()):
            self.app.remember(overlay_x=pos.x(), overlay_y=pos.y())

    def _menu(self, point: QPoint) -> None:
        menu = QMenu(self.overlay)
        menu.setStyleSheet("""
            QMenu {background: #19212c; color: #eef4fb; padding: 6px; border: 1px solid #354354;}
            QMenu::item {padding: 7px 22px;}
            QMenu::item:selected {background: #335062; border-radius: 5px;}
            QMenu::separator {height: 1px; background: #394757; margin: 4px;}
        """)
        menu.addAction("Open chat", lambda: self._show(False))
        menu.addAction("Stop reply", self._stop)
        menu.addSeparator()
        for index, label in enumerate(("Mute microphone", "Wake word", "Live conversation")):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._mode_index() == index)
            action.setEnabled(not self.hold.active and self.settings is None)
            action.triggered.connect(lambda checked=False, i=index: self._mode(i))
        personas = menu.addMenu("Persona")
        personas.setEnabled(not self.hold.active and self.settings is None)
        for key, profile in PERSONAS.items():
            action = personas.addAction(profile.name)
            action.setCheckable(True)
            action.setChecked(self.app.persona == key)
            action.triggered.connect(lambda checked=False, k=key: self._select(persona=k))
        menu.addSeparator()
        menu.addAction("Quit", self.qt.quit)
        menu.exec(point)
        menu.deleteLater()

    def _mode_index(self) -> int:
        listener = self.app.wake_listener
        return (2 if listener.live else 1) if listener.active else 0

    def _mode(self, index: int) -> None:
        self.muted = index == 0
        self.error_until = 0
        (self.app.mute, self.app.start_wake, self.app.start_live)[index]()
        self._poll()

    def _speech(self, checked: bool) -> None:
        self.app.tts_enabled = checked
        self.app.remember(tts_enabled=checked)

    def _selection(self) -> None:
        name = self.app.conversation.llm.model
        if name and self.chat.model.findText(name) < 0:
            self.chat.model.addItem(name)
        self.chat.model.setCurrentIndex(self.chat.model.findText(name))
        self.chat.persona.setCurrentIndex(self.chat.persona.findData(self.app.persona))

    def _select(self, *, model: str = "", persona: str = "") -> None:
        self.app.interrupt()
        self.settings = self.app.change_selection(
            model=model or self.app.conversation.llm.model, persona=persona or self.app.persona
        )
        self._poll()

    def _reset(self) -> None:
        self.app.reset_chat()
        self.tool_until = self.error_until = 0
        self.chat.history.clear()

    def _press(self) -> None:
        self.error_until = 0
        self.hold.press()
        self._poll()

    def _release(self) -> None:
        self.hold.release(send=True)
        self._poll()

    def _stop(self) -> None:
        self.app.interrupt()
        self.tool_until = 0
        self.hold.release(send=False)
        self._poll()

    def _send(self) -> None:
        text = self.chat.entry.text().strip()
        if not text or not self.chat.send.isEnabled():
            return
        self.chat.entry.clear()
        self.chat.append(text, label="You")
        self.error_until = 0
        self.app.submit_text(text)
        self._poll()

    def _error(self, text: str) -> None:
        self.chat.append(text, label="Error", error=True)
        self.overlay.setToolTip(text)
        self.error_until = monotonic() + ERROR_SECONDS

    def _drain(self) -> None:
        while True:
            try:
                kind, text = self.output.events.get_nowait()
            except Empty:
                break
            if kind == "state":
                self.phase = State(text)
                # The calculator often finishes between two GUI ticks.
                if self.phase == State.EXECUTING_TOOL:
                    self.tool_until = monotonic() + TOOL_FLASH_SECONDS
                else:
                    self.tool_until = 0
            elif kind == "assistant":
                self.chat.append("", label=text)
                self.phase = State.REPLYING
            elif kind == "user":
                self.chat.append(text, label="You")
            elif kind == "error":
                self._error(text)
            else:
                self.chat.append(text)

    def _activity(self) -> tuple[State, float]:
        listener = self.app.wake_listener
        if self.hold.active:
            return State.RECORDING, self.hold.recording.level
        if (level := listener.recording_level) is not None:
            return State.RECORDING, level
        if self.settings:
            return State.SWITCHING, 0
        if monotonic() < self.error_until:
            return State.ERROR, 0
        playback = self.app.speech_synthesizer.playback
        if playback.active:
            return State.SPEAKING, playback.level
        if monotonic() < self.tool_until:
            return State.EXECUTING_TOOL, 0
        if self.app.turn_pending():
            return self.phase if self.phase != State.IDLE else State.THINKING, 0
        if listener.active:
            return State.LISTENING, 0
        return (State.MUTED if self.muted else State.IDLE), 0

    def _poll(self) -> None:
        """Sample audio levels only on the GUI thread. Never wait for a worker."""
        self._drain()
        if self.settings and self.settings.done():
            if error := self.settings.exception():
                self._error(str(error))
            self.settings = None
            self._selection()
        job = self.app.current_turn
        if job and job is not self.completed and job.done():
            self._drain()
            if error := job.exception():
                self._error(str(error))
            self.completed = job
            self.phase = State.IDLE

        state, level = self._activity()
        busy = self.hold.active or self.settings is not None or self.app.turn_pending()
        chat = self.chat
        for widget in (chat.clear, chat.send, chat.model, chat.persona):
            widget.setEnabled(not busy)
        for widget in (chat.mic, self.overlay.mic, chat.speech):
            widget.setEnabled(self.settings is None)
        chat.mode.setEnabled(not self.hold.active and self.settings is None)
        chat.stop.setEnabled(busy and self.settings is None)
        chat.speech.setChecked(self.app.tts_enabled)
        chat.mode.setCurrentIndex(self._mode_index())
        if state != self.last_state:
            chat.display(state)
            if state != State.ERROR:
                self.overlay.setToolTip("Drag to move • Right-click for options")
            self.last_state = state
        if self.compact:
            subtitle = PERSONAS[self.app.persona].name
            if state == State.LISTENING:
                subtitle = "Live" if self.app.wake_listener.live else "Wake word"
            self.overlay.display(state, subtitle, level)
        interval = IDLE_MS if state in (State.IDLE, State.MUTED) else ACTIVE_MS
        if self.timer.interval() != interval or not self.timer.isActive():
            self.timer.start(interval)

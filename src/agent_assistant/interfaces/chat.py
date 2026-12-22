"""Chat widgets. Insert streamed model text as plain text, never as HTML."""

from functools import cache

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.theme import (
    CHAT_STYLE,
    DIM,
    ERROR,
    FONT_FAMILIES,
    MINT,
    STATE_COLORS,
    TEXT_PRIMARY,
    state_label,
)

# One name per microphone mode, used here and in the overlay menu. The
# order matches the app's mode index: mute, wake word, live.
MODE_LABELS = ("Push to talk", "Wake word", "Always listening")

_WAIT_TIP = "Available when the current reply finishes"

# Vertical rhythm of the conversation, in pixels.
_TURN_GAP = 18  # Above each new speaker.
_BODY_GAP = 4  # Between a speaker's name and their message.


def _button(text: str, *, role: str = "") -> QPushButton:
    """A push button; ``role`` picks its look from the theme."""
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)

    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def _field(label: str, widget: QWidget) -> QVBoxLayout:
    """A small caption above a control, for the settings panel."""
    column = QVBoxLayout()
    column.setSpacing(4)
    caption = QLabel(label)
    caption.setObjectName("field")
    caption.setBuddy(widget)
    widget.setAccessibleName(label)
    column.addWidget(caption)
    column.addWidget(widget)
    return column


@cache
def _char_format(color: str, pixel_size: int, *, bold: bool = False) -> QTextCharFormat:
    """Text style for one run of conversation text."""
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPixelSize(pixel_size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    fmt = QTextCharFormat()
    fmt.setFont(font)
    fmt.setForeground(QColor(color))
    return fmt


class ConfirmationPanel(QWidget):
    """Review the same action in chat or in the floating overlay."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setStyleSheet(CHAT_STYLE)
        self.hide()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self.details = QPlainTextEdit(readOnly=True)
        self.details.setStyleSheet("background: transparent; border: none;")
        self.details.setAccessibleName("Proposed file change")
        self.details.setFixedHeight(72)
        column.addWidget(self.details)
        buttons = QHBoxLayout()
        self.reject = _button("Reject")
        self.approve = _button("Approve", role="primary")
        buttons.addWidget(self.reject)
        buttons.addWidget(self.approve)
        column.addLayout(buttons)


class ChatWindow(QWidget):
    """Full chat view. Model output is always shown as plain text."""

    cancel_hold = Signal()  # The window lost focus during push-to-talk.
    close_requested = Signal()  # Closed by the user; the app only hides it.
    send_requested = Signal()  # Send clicked, or Enter with text to send.
    stop_requested = Signal()  # Stop clicked while a reply is running.

    def __init__(self, models: list[str]) -> None:
        super().__init__()
        self.quitting = False  # Set by the app so Quit can really close.
        self.busy = False  # A reply, recording or model switch is running.
        self._can_stop = False
        self._activity: tuple[bool, bool, bool] | None = None

        self.setWindowTitle("Agent Assistant")
        self.setStyleSheet(CHAT_STYLE)
        self.resize(790, 585)
        self.setMinimumSize(640, 380)

        column = QVBoxLayout(self)
        column.setContentsMargins(24, 20, 24, 20)
        column.setSpacing(14)
        column.addLayout(self._build_header())
        self.settings_panel = self._build_settings(models)
        self.settings_panel.hide()
        self.settings_button.toggled.connect(self.settings_panel.setVisible)
        column.addWidget(self.settings_panel)
        self.history = self._build_history()
        column.addWidget(self.history, 1)
        self.confirmation = ConfirmationPanel(self)
        column.addWidget(self.confirmation)
        column.addWidget(self._build_composer())

        self._sync_action()
        self.entry.setFocus()

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        identity = QVBoxLayout()
        identity.setSpacing(2)

        self.name = QLabel("Assistant")
        self.name.setObjectName("name")

        self.status = QLabel()
        self.status.setObjectName("status")

        identity.addWidget(self.name)
        identity.addWidget(self.status)
        header.addLayout(identity)
        header.addStretch()

        self.settings_button = _button("Settings", role="quiet")
        self.settings_button.setCheckable(True)

        self.clear = _button("New chat", role="quiet")

        self.overlay = _button("Overlay", role="quiet")
        self.overlay.setToolTip("Switch to the floating overlay")

        for button in (self.settings_button, self.clear, self.overlay):
            header.addWidget(button)

        return header

    def _build_settings(self, models: list[str]) -> QFrame:
        panel = QFrame()
        panel.setObjectName("settings")
        row = QHBoxLayout(panel)
        row.setContentsMargins(14, 10, 14, 12)
        row.setSpacing(12)

        self.persona = QComboBox()
        for key, profile in PERSONAS.items():
            self.persona.addItem(profile.name, key)

        self.model = QComboBox()
        self.model.addItems(models)
        self.model.setPlaceholderText("Choose a model")
        self.model.setMinimumWidth(150)
        self.model.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )

        self.mode = QComboBox()
        self.mode.addItems(MODE_LABELS)

        row.addLayout(_field("Persona", self.persona))
        row.addLayout(_field("Model", self.model), 1)
        row.addLayout(_field("Microphone", self.mode))

        self.speech = QCheckBox("Speak replies")
        row.addWidget(self.speech, 0, Qt.AlignmentFlag.AlignBottom)
        return panel

    def _build_history(self) -> QTextEdit:
        history = QTextEdit()
        history.setReadOnly(True)
        history.setAccessibleName("Conversation")
        history.setPlaceholderText("Ask me anything.")
        return history

    def _build_composer(self) -> QFrame:
        composer = QFrame()
        composer.setObjectName("composer")
        row = QHBoxLayout(composer)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(6)

        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Message your assistant")
        self.entry.setAccessibleName("Message")
        self.entry.returnPressed.connect(self.send_requested.emit)
        self.entry.textChanged.connect(self._sync_action)

        self.mic = _button("Hold to talk")
        self.mic.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.action = _button("Send", role="primary")
        self.action.setMinimumWidth(76)
        self.action.clicked.connect(self._on_action)

        row.addWidget(self.entry, 1)
        row.addWidget(self.mic)
        row.addWidget(self.action)
        return composer

    def set_assistant_name(self, name: str) -> None:
        """Show the persona's name in the header, title and message box."""
        self.name.setText(name)
        self.setWindowTitle(name)
        self.entry.setPlaceholderText(f"Message {name}")

    def display(self, state: State) -> None:
        """Show ``state`` in the header's status line."""
        self.status.setText(f"●  {state_label(state)}")
        self.status.setStyleSheet(f"color: {STATE_COLORS.get(state, DIM)};")
        held = self.mic.isDown()
        self.mic.setText("Release to send" if held else "Hold to talk")

    def set_activity(self, *, busy: bool, switching: bool, recording: bool) -> None:
        """Lock what can't change mid-turn and flip Send to Stop."""
        activity = busy, switching, recording
        if activity == self._activity:
            return

        self._activity = activity
        for widget in (self.clear, self.model, self.persona):
            widget.setEnabled(not busy)
            widget.setToolTip(_WAIT_TIP if busy else "")

        for widget in (self.mic, self.speech):
            widget.setEnabled(not switching)

        self.mode.setEnabled(not recording and not switching)

        self.busy, self._can_stop = busy, not switching
        self._sync_action()

    def append(self, text: str, *, label: str = "", error: bool = False) -> None:
        """Start a labelled turn or continue a streamed message, preserving selection."""
        bar = self.history.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 3
        cursor = QTextCursor(self.history.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)

        if label:
            color = ERROR if error else DIM if label == "You" else MINT
            self._new_block(cursor, _TURN_GAP)
            cursor.insertText(label, _char_format(color, 12, bold=True))
            self._new_block(cursor, _BODY_GAP)

        color = ERROR if error else TEXT_PRIMARY
        cursor.insertText(text, _char_format(color, 15))

        if follow:
            bar.setValue(bar.maximum())

    def _on_action(self) -> None:
        signal = self.stop_requested if self.busy else self.send_requested
        signal.emit()

    def _sync_action(self) -> None:
        """Make the action button match the current activity."""
        if self.busy:
            text, role, enabled = "Stop", "stop", self._can_stop
            tip = "Stop the reply (Esc)"
        else:
            has_text = bool(self.entry.text().strip())
            text, role, enabled = "Send", "primary", has_text
            tip = "Send (Enter)"

        self.action.setText(text)
        self.action.setEnabled(enabled)
        self.action.setToolTip(tip)
        if self.action.property("role") != role:
            self.action.setProperty("role", role)
            # Re-apply the style sheet so the new role's colours show.
            self.action.style().unpolish(self.action)
            self.action.style().polish(self.action)

    def _new_block(self, cursor: QTextCursor, top_margin: int) -> None:
        """Start a paragraph; the very first one gets no top margin."""
        block = QTextBlockFormat()
        if self.history.document().isEmpty():
            cursor.setBlockFormat(block)
        else:
            block.setTopMargin(top_margin)
            cursor.insertBlock(block)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        # Losing focus must not leave the microphone recording.
        inactive = not self.isActiveWindow()
        if event.type() == QEvent.Type.ActivationChange and inactive:
            self.cancel_hold.emit()

        super().changeEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.quitting:
            event.accept()
            return

        event.ignore()
        self.close_requested.emit()

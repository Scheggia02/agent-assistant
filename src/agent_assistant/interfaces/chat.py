"""Chat widgets with live Markdown and math for assistant replies."""

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QHideEvent,
    QIcon,
    QKeyEvent,
    QPainter,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.interfaces.activity import ActivityMark
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.theme import (
    AMBER,
    DIM,
    ERROR,
    ICON_INK,
    STATE_COLORS,
    chat_style,
    state_label,
)
from agent_assistant.interfaces.transcript import Transcript


def draw_microphone(painter: QPainter, *, recording: bool = False) -> None:
    """Draw the shared microphone glyph around the painter origin."""
    painter.drawRoundedRect(QRectF(-3.5, -9.5, 7, 12), 3.5, 3.5)
    painter.drawArc(QRectF(-7, -6.5, 14, 14), 180 * 16, 180 * 16)
    painter.drawLine(0, 8, 0, 10)
    painter.drawLine(-4, 10, 4, 10)
    if recording:
        painter.setPen(QPen(QColor(ICON_INK), 1.5))
        painter.setBrush(QColor(ERROR))
        painter.drawEllipse(QRectF(5, -11, 6.5, 6.5))


def _mic_icon(accent: str, *, recording: bool) -> QIcon:
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(24, 24)
        painter.scale(2, 2)
        painter.setPen(QPen(QColor(ICON_INK if recording else accent), 2))
        draw_microphone(painter, recording=recording)
    icon = QIcon(pixmap)
    if recording:
        # The global shortcut disables clicks, but the recording dot stays visible.
        icon.addPixmap(pixmap, QIcon.Mode.Disabled)
    return icon


def _button(text: str, *, role: str = "") -> QPushButton:
    """A push button; ``role`` picks its look from the theme."""
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)

    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class _ModelLabel(QLabel):
    """Keep the model family and tag visible without widening the chat."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("model")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_model(self, model: str) -> None:
        self.setToolTip(model)
        self.setAccessibleName(model)
        self._fit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        self.setText(
            self.fontMetrics().elidedText(
                self.toolTip(), Qt.TextElideMode.ElideMiddle, self.width()
            )
        )


class MessageEntry(QTextEdit):
    """Grow with the draft up to five lines, then scroll."""

    send = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("entry")
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        self.setAccessibleName("Message")
        self.setToolTip("Enter to send · Shift+Enter for a new line")
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def _fit(self) -> None:
        height = int(self.document().size().height())
        self.setFixedHeight(max(36, min(height + 8, self.fontMetrics().lineSpacing() * 5 + 16)))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.textCursor().insertBlock()
            elif not event.isAutoRepeat():
                self.send.emit()
            return
        super().keyPressEvent(event)


class ConfirmationPanel(QWidget):
    """Review the same action in chat or in the floating overlay."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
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
    """Full chat view with a streaming, formatted transcript."""

    hidden = Signal()
    send_requested = Signal()  # Send clicked, or Enter with text to send.
    stop_requested = Signal()  # Stop clicked while a reply is running.

    def __init__(self) -> None:
        super().__init__()
        self.accent = DIM
        self.busy = False  # A reply, recording or model switch is running.
        self._can_stop = False
        self._send_on_click = False
        self._recording = False
        self._follow_up = False
        self._activity: tuple[bool, bool, bool, bool, bool] | None = None

        self.setWindowTitle("Agent Assistant")
        self.resize(790, 585)
        self.setMinimumSize(640, 380)

        column = QVBoxLayout(self)
        column.setContentsMargins(24, 20, 24, 20)
        column.setSpacing(14)
        column.addLayout(self._build_header())
        self.history = Transcript()
        column.addWidget(self.history, 1)
        self.confirmation = ConfirmationPanel(self)
        column.addWidget(self.confirmation)
        self.warning = QLabel()
        self.warning.setStyleSheet(f"color: {AMBER}; font-size: 13px;")
        self.warning.setWordWrap(True)
        self.warning.hide()
        column.addWidget(self.warning)
        column.addWidget(self._build_composer())

        self._sync_action()
        self.entry.setFocus()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        self.hidden.emit()
        super().hideEvent(event)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        self.mark = ActivityMark(self)
        header.addWidget(self.mark)
        header.addSpacing(6)
        identity = QVBoxLayout()
        identity.setSpacing(2)

        self.name = QLabel("Assistant")
        self.name.setObjectName("name")
        self.model = _ModelLabel()
        title = QHBoxLayout()
        title.setSpacing(10)
        title.addWidget(self.name)
        title.addWidget(self.model, 1)

        self.status = QLabel()
        self.status.setObjectName("status")

        identity.addLayout(title)
        identity.addWidget(self.status)
        header.addLayout(identity, 1)

        self.info = _button("Info", role="quiet")
        self.info.setAccessibleName("Model and context usage")
        self.info.setToolTip("Model and context usage")

        self.settings_button = _button("Settings", role="quiet")

        self.clear = _button("New chat", role="quiet")

        self.overlay = _button("Overlay", role="quiet")
        self.overlay.setToolTip("Switch to the floating overlay")

        for button in (self.info, self.settings_button, self.clear, self.overlay):
            header.addWidget(button)

        return header

    def _build_composer(self) -> QFrame:
        composer = QFrame()
        composer.setObjectName("composer")
        row = QHBoxLayout(composer)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(6)

        self.entry = MessageEntry()
        self.entry.send.connect(self.send_requested.emit)
        self.entry.textChanged.connect(self._sync_action)

        self.mic = _button("")
        self.mic.setObjectName("mic")
        self.mic.setIconSize(QSize(24, 24))
        self.mic.setFixedSize(40, 40)
        self.mic.setCheckable(True)

        self.action = _button("Send", role="primary")
        self.action.setMinimumWidth(76)
        self.action.pressed.connect(self._action_pressed)
        self.action.clicked.connect(self._action_clicked)

        row.addWidget(self.entry, 1)
        row.addWidget(self.mic)
        row.addWidget(self.action)
        return composer

    def set_accent(self, accent: str) -> None:
        """Keep old messages in their original speaker's colour."""
        if accent != self.accent:
            self.accent = accent
            self.history.accent = accent
            self.setStyleSheet(chat_style(accent))
            self._style_mic()

    def _style_mic(self) -> None:
        self.mic.setStyleSheet(f"background: {self.accent};" if self._recording else "")
        self.mic.setIcon(_mic_icon(self.accent, recording=self._recording))

    def set_identity(self, name: str, model: str) -> None:
        """Address the persona directly and keep the model separate in the header."""
        self.name.setText(name)
        self.model.set_model(model)
        self.setWindowTitle(f"{name} - {model}" if model else name)
        self.entry.setPlaceholderText(f"Message {name}")

    def display(self, state: State, label: str = "") -> None:
        """Show the current state and highlight capture in every input mode."""
        recording = state == State.RECORDING
        if self._recording != recording:
            self._recording = recording
            self._style_mic()

        text = label or state_label(state)
        style = f"color: {STATE_COLORS.get(state, self.accent)};"
        if self.status.text() != text:
            self.status.setText(text)
        if self.status.styleSheet() != style:
            self.status.setStyleSheet(style)

    def set_activity(
        self, *, busy: bool, switching: bool, recording: bool, hands_free: bool, follow_up: bool
    ) -> None:
        """Lock what can't change mid-turn and flip Send to Stop."""
        self.mic.setChecked(recording or hands_free)
        activity = busy, switching, recording, hands_free, follow_up
        if activity == self._activity:
            return

        self._activity = activity
        self._follow_up = follow_up
        tip = "Send recording" if recording else "Start recording"
        if hands_free:
            tip = "Mute hands-free input and discard any recording"
        self.mic.setToolTip(tip)
        self.mic.setAccessibleName(tip)
        self.clear.setEnabled(not busy)
        self.mic.setEnabled(not switching)
        self.overlay.setEnabled(not recording)
        self.busy, self._can_stop = busy, not switching
        self._sync_action()

    def _action_pressed(self) -> None:
        # A turn can finish between press and release. Never send a draft on Stop.
        self._send_on_click = self.action.property("role") == "primary"
        if not self._send_on_click:
            self.stop_requested.emit()

    def _action_clicked(self) -> None:
        if self._send_on_click and self.action.property("role") == "primary":
            self.send_requested.emit()

    def _sync_action(self) -> None:
        """Make the action button match the current activity."""
        has_text = bool(self.entry.toPlainText().strip())
        if self.busy and not (self._follow_up and has_text):
            text, role, enabled = "Stop", "stop", self._can_stop
            tip = "Discard recording or cancel request (Esc)"
        else:
            text, role, enabled = "Send", "primary", has_text
            tip = "Stop speech and send (Enter)" if self._follow_up else "Send (Enter)"

        self.action.setText(text)
        self.action.setEnabled(enabled)
        self.action.setToolTip(tip)
        if self.action.property("role") != role:
            self.action.setProperty("role", role)
            # Re-apply the style sheet so the new role's colours show.
            self.action.style().unpolish(self.action)
            self.action.style().polish(self.action)

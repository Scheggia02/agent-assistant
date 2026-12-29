"""Floating assistant. Only the message editor requests keyboard focus."""

from functools import cache

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from agent_assistant.interfaces.activity import ActivityMark
from agent_assistant.interfaces.chat import ConfirmationPanel, MessageEntry, draw_microphone
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.theme import (
    BACKGROUND,
    BORDER,
    CORNER_RADIUS,
    DIM,
    FONT_FAMILIES,
    ICON_INK,
    RAISED,
    STATE_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    chat_style,
    state_label,
)

COMPACT_SIZE = (242, 50)
EXPANDED_SIZE = (360, 76)
ATTENTION_SIZE = (360, 90)
CONFIRMATION_SIZE = (400, 144)
RESIZE_MS = 200
SNAP_DISTANCE = 24
DOCK_MARGIN = 8

_COMPACT = {State.IDLE, State.LISTENING, State.MUTED, State.SWITCHING}
_CAN_TYPE = {State.IDLE, State.LISTENING, State.MUTED, State.COMPLETED}
_ATTENTION = {State.ERROR, State.NEEDS_INPUT, State.AWAITING_CONFIRMATION}
_WORKING = {State.TRANSCRIBING, State.THINKING, State.EXECUTING_TOOL, State.REPLYING}
_STOPPABLE = _WORKING | {State.RECORDING, State.SPEAKING}
_AUDIO = {State.RECORDING, State.SPEAKING}


@cache
def _font(size: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return font


def _text(
    painter: QPainter, text: str, x: int, y: int, width: int, font: QFont, color: str
) -> None:
    painter.setFont(font)
    painter.setPen(QColor(color))
    line = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)
    painter.drawText(x, y, line)


def _wrap(text: str, width: int, limit: int, *, size: int = 10) -> list[str]:
    """Leave the final line intact for _text to elide."""
    metrics = QFontMetrics(_font(size))
    words = text.split()
    lines: list[str] = []
    line = ""

    for i, word in enumerate(words):
        candidate = f"{line} {word}" if line else word
        if line and metrics.horizontalAdvance(candidate) > width:
            lines.append(line)
            if len(lines) == limit - 1:
                return [*lines, " ".join(words[i:])]

            line = word
        else:
            line = candidate

    if line:
        lines.append(line)

    return lines


def _placement(anchor: QRect, size: tuple[int, int], area: QRect) -> QRect:
    """Grow from the last drag position, keeping nearby screen edges fixed."""
    width, height = size
    x = anchor.left()
    y = anchor.top() + (anchor.height() - height) // 2

    if anchor.left() - area.left() <= SNAP_DISTANCE:
        x = area.left() + DOCK_MARGIN
    elif area.right() - anchor.right() <= SNAP_DISTANCE:
        x = area.right() - width + 1 - DOCK_MARGIN
    elif x + width > area.right() + 1:
        x = anchor.right() - width + 1

    if anchor.top() - area.top() <= SNAP_DISTANCE:
        y = area.top() + DOCK_MARGIN
    elif area.bottom() - anchor.bottom() <= SNAP_DISTANCE:
        y = area.bottom() - height + 1 - DOCK_MARGIN

    x = max(area.left(), min(x, area.right() - width + 1))
    y = max(area.top(), min(y, area.bottom() - height + 1))
    return QRect(x, y, width, height)


class Overlay(QWidget):
    """Show the current activity or a quick message editor."""

    menu_requested = Signal(QPoint)
    stop_requested = Signal()
    open_chat = Signal()
    send_requested = Signal()

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Agent Assistant")
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.state = State.IDLE
        self.typing = False
        self.assistant_name = "Assistant"
        self.state_label = self.state.value
        self.context_title = self.context_detail = ""
        self.accent = DIM
        self.mark = ActivityMark(self)
        self.mark.fade.valueChanged.connect(lambda: self.update())
        self._drag_origin: QPoint | None = None
        self._dragged = False

        self._resize = QPropertyAnimation(self, b"geometry", self)
        self._resize.setDuration(RESIZE_MS)
        self._resize.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._settle = QTimer(self, singleShot=True, interval=250)
        self._settle.timeout.connect(self._place)

        self.mic_button = self._button("Hold to talk")
        self.keyboard_button = self._button("Type a message")
        self.keyboard_button.clicked.connect(lambda: self.set_typing(not self.typing))
        self.more_button = self._button("Assistant menu")
        self.more_button.clicked.connect(self._menu)

        self.entry = MessageEntry()
        self.entry.setParent(self)
        self.entry.hide()
        self.entry.send.connect(self.send_requested)
        self.send_button = self._button("Send message (Enter)")
        self.send_button.hide()
        self.send_button.setText("↑")
        self.send_button.setProperty("role", "primary")
        self.send_button.setEnabled(False)
        self.entry.textChanged.connect(
            lambda: self.send_button.setEnabled(bool(self.entry.toPlainText().strip()))
        )
        self.send_button.clicked.connect(self.send_requested)

        self.confirmation = ConfirmationPanel(self)
        self.resize(*COMPACT_SIZE)
        if screen := self.screen():
            self.move(screen.availableGeometry().center() - self.rect().center())

        self._anchor = self.geometry()
        self._target = self.geometry()
        self.entry.document().documentLayout().documentSizeChanged.connect(self._fit_editor)

    def _button(self, name: str) -> QPushButton:
        button = QPushButton(self)
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setStyleSheet("""
            QPushButton { background: transparent; border: 0; border-radius: 9px; }
            QPushButton:hover { background: rgba(255,255,255,20); }
            QPushButton:pressed { background: rgba(0,0,0,40); }
        """)
        return button

    def set_accent(self, accent: str) -> None:
        """Match chat controls when the active assistant changes."""
        if accent != self.accent:
            self.accent = accent
            style = chat_style(accent)
            self.confirmation.setStyleSheet(style)
            self.entry.setStyleSheet(
                style + "QTextEdit#entry { background: " + RAISED + "; border-radius: 9px; }"
            )
            self.send_button.setStyleSheet(style + "QPushButton { padding: 0; font-size: 21px; }")

    def set_typing(self, enabled: bool) -> None:
        """Temporarily accept keyboard focus. Keep unsent text when collapsing."""
        if enabled == self.typing or (enabled and self.state not in _CAN_TYPE):
            return

        self.typing = enabled
        # Set the native flag directly so the animated overlay stays mapped.
        if handle := self.windowHandle():
            handle.setFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not enabled)
        if not enabled:
            self.entry.clearFocus()
        self.entry.setVisible(enabled)
        self.send_button.setVisible(enabled)
        self.mic_button.setVisible(not enabled)
        self.more_button.setVisible(not enabled)
        tip = "Collapse (Esc)" if enabled else "Type a message"
        self.keyboard_button.setToolTip(tip)
        self.keyboard_button.setAccessibleName(tip)

        if enabled:
            self.activateWindow()
            self.entry.setFocus()

        self._position_controls()
        self._place()
        self.update()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.ActivationChange
            and self.isVisible()
            and not self.isActiveWindow()
        ):
            self.set_typing(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.typing and event.key() == Qt.Key.Key_Escape:
            self.set_typing(False)
            return
        super().keyPressEvent(event)

    def display(
        self,
        state: State,
        name: str = "",
        level: float = 0.0,
        *,
        context_title: str = "",
        context_detail: str = "",
        label: str = "",
        wake: bool = False,
    ) -> None:
        """Sample one audio level in [0, 1] on each active desktop tick."""
        name = name or self.assistant_name
        label = label or state_label(state)
        changed = (state, name, label, context_title, context_detail) != (
            self.state,
            self.assistant_name,
            self.state_label,
            self.context_title,
            self.context_detail,
        )

        if state != self.state:
            self.state = state
            if state not in _CAN_TYPE:
                self.set_typing(False)
            self.keyboard_button.setVisible(state in _CAN_TYPE)
            confirming = state == State.AWAITING_CONFIRMATION
            self.mic_button.setVisible(not self.typing and not confirming)
            self.confirmation.setVisible(confirming)
            self._position_controls()
            self._place()

        if changed:
            self.assistant_name = name
            self.entry.setPlaceholderText(f"Message {name}…")
            self.state_label = label
            self.context_title = context_title
            self.context_detail = context_detail
            self.setAccessibleName(f"{name} — {label}")
            self.setAccessibleDescription(f"{context_title} {context_detail}".strip())
            self.setToolTip(self._hint())

        self.mark.display(state, self.accent, level, wake)
        if changed:
            self.update()

    def _fit_editor(self) -> None:
        if self.typing:
            self._position_controls()
            self._place()

    def _position_controls(self) -> None:
        mid = self.height() // 2
        self.keyboard_button.setGeometry(8 if self.typing else 46, mid - 17, 34, 34)
        if self.typing:
            self.mark.hide()
            height = self.entry.height()
            self.entry.setGeometry(49, mid - height // 2, self.width() - 105, height)
            self.send_button.setGeometry(self.width() - 46, mid - 18, 36, 36)
            return

        if self.state in _COMPACT:
            self.mark.move(87, mid - 10)
        else:
            self.mark.move(48, mid + 10)
        self.mark.setVisible(
            self.state in _COMPACT
            or self.state in _AUDIO
            or self.state in (State.THINKING, State.EXECUTING_TOOL, State.ERROR)
        )

    def _hint(self) -> str:
        if self.state == State.RECORDING:
            return "Click to discard recording"
        if self.state in _STOPPABLE:
            return "Click to stop"

        if self.state in _ATTENTION or self.state == State.COMPLETED:
            return "Click to open chat"

        return "Drag to move • Right-click for options"

    def _place(self) -> None:
        if self._dragged and self._drag_origin is not None:
            return

        size = COMPACT_SIZE if self.state in _COMPACT and not self.typing else EXPANDED_SIZE
        if self.typing:
            width, height = EXPANDED_SIZE
            size = width, max(height, self.entry.height() + 24)
        elif self.state == State.AWAITING_CONFIRMATION:
            size = CONFIRMATION_SIZE
        elif self.state in _ATTENTION:
            size = ATTENTION_SIZE

        screen = QApplication.screenAt(self._anchor.center()) or self.screen()
        if not screen:
            self.resize(*size)
            return

        target = _placement(self._anchor, size, screen.availableGeometry())
        running = self._resize.state() == QPropertyAnimation.State.Running
        if target == self._target and (self.geometry() == target or running):
            return

        self._resize.stop()
        self._target = target
        if not self.isVisible() or self.state == State.AWAITING_CONFIRMATION:
            self.setGeometry(target)
            return

        self._resize.setStartValue(self.geometry())
        self._resize.setEndValue(target)
        self._resize.start()

    def _finish_resize(self) -> None:
        if self._resize.state() == QPropertyAnimation.State.Running:
            self._resize.stop()
            self.setGeometry(self._target)

    def moveEvent(self, event: QMoveEvent) -> None:
        # Only a user move changes the anchor. Animated movement must not accumulate.
        if (
            self._resize.state() == QPropertyAnimation.State.Stopped
            and self.geometry() != self._target
        ):
            self._anchor = self.geometry()
            self._settle.start()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._position_controls()
        self.confirmation.setGeometry(18, 12, CONFIRMATION_SIZE[0] - 56, CONFIRMATION_SIZE[1] - 24)
        top = self.height() // 2 - 17
        self.mic_button.setGeometry(8, top, 34, 34)
        self.more_button.setGeometry(self.width() - 34, top, 34, 34)

    def hideEvent(self, event: QHideEvent) -> None:
        self._settle.stop()
        self._finish_resize()

    def _menu(self) -> None:
        self.menu_requested.emit(self.mapToGlobal(QPoint(self.width() - 28, self.height())))

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        self.menu_requested.emit(event.globalPos())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position().toPoint()
            self._dragged = False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return

        if not self._dragged:
            distance = (event.position().toPoint() - self._drag_origin).manhattanLength()
            if distance < QApplication.startDragDistance():
                return

            self._dragged = True
            self._finish_resize()
            # Wayland requires the compositor to move the window.
            handle = self.windowHandle()
            if handle and handle.startSystemMove():
                self._drag_origin = None
                return

        self.move(event.globalPosition().toPoint() - self._drag_origin)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin is None or event.button() != Qt.MouseButton.LeftButton:
            return

        self._drag_origin = None
        if self._dragged:
            self._place()
        elif self.state in _STOPPABLE:
            self.stop_requested.emit()
        elif not self.typing and (self.state in _ATTENTION or self.state == State.COMPLETED):
            self.open_chat.emit()

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            accent = STATE_COLORS.get(self.state, self.mark.color.name())
            border = accent if self.state in _ATTENTION else BORDER
            painter.setPen(QColor(border))
            painter.setBrush(QColor(BACKGROUND))
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), CORNER_RADIUS, CORNER_RADIUS
            )
            if self.state in _CAN_TYPE:
                self._keyboard(painter)
            if self.typing:
                return
            if self.state != State.AWAITING_CONFIRMATION:
                self._icon(painter, accent)

            mid = self.height() // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(DIM))

            for offset in (11, 17, 23):
                painter.drawEllipse(QPointF(self.width() - offset, mid), 1.5, 1.5)

            if self.state == State.AWAITING_CONFIRMATION:
                return
            if self.state in _COMPACT:
                _text(painter, self.assistant_name, 134, mid - 3, 72, _font(12, True), TEXT_PRIMARY)
                _text(painter, self.state_label, 134, mid + 11, 72, _font(11), accent)
            else:
                self._expanded(painter, mid, accent)

    def _keyboard(self, painter: QPainter) -> None:
        painter.save()
        painter.translate(self.keyboard_button.x() + 17, self.height() / 2)
        painter.setPen(QPen(QColor(TEXT_SECONDARY), 1.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.typing:
            painter.drawLine(-6, -3, 0, 3)
            painter.drawLine(0, 3, 6, -3)
        else:
            painter.drawRoundedRect(QRectF(-11, -7, 22, 14), 3, 3)
            for x in range(-6, 7, 4):
                painter.drawPoint(x, -3)
                painter.drawPoint(x, 0)
            painter.drawLine(-5, 4, 5, 4)
        painter.restore()

    def _icon(self, painter: QPainter, accent: str) -> None:
        painter.save()
        painter.translate(25.0, self.height() / 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(accent))
        painter.drawRoundedRect(QRectF(-17, -17, 34, 34), 9, 9)
        pen = QPen(QColor(ICON_INK), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if self.state in _ATTENTION:
            painter.drawLine(0, -6, 0, 1)
            painter.drawPoint(0, 6)
        elif self.state in _WORKING:
            path = QPainterPath(QPointF(0, -8))
            for x, y in ((8, 0), (0, 8), (-8, 0), (0, -8)):
                path.quadTo(0, 0, x, y)

            painter.fillPath(path, QColor(ICON_INK))
        else:
            draw_microphone(painter, recording=self.state == State.RECORDING)
            if self.state == State.MUTED:
                painter.drawLine(-8, -8, 8, 8)

        painter.restore()

    def _expanded(self, painter: QPainter, mid: int, accent: str) -> None:
        if self.state == State.COMPLETED:
            width = self.width() - 130
            lines = _wrap(self.context_detail, width, 3, size=12)
            y = mid + 4 - 8 * (len(lines) - 1)
            for i, line in enumerate(lines):
                _text(painter, line, 90, y + 16 * i, width, _font(12), TEXT_PRIMARY)
            return

        _text(painter, self.assistant_name, 50, mid - 11, 66, _font(10), TEXT_SECONDARY)
        font = _font(14, True)
        if QFontMetrics(font).horizontalAdvance(self.state_label) > 66:
            font = _font(12, True)

        _text(painter, self.state_label, 50, mid + 5, 66, font, accent)

        painter.setPen(QColor(BORDER))
        painter.drawLine(120, mid // 2, 120, mid + mid // 2)
        width = self.width() - 168
        if width < 50:
            return

        limit = 3 if self.state in _ATTENTION else 2
        lines = _wrap(self.context_detail, width, limit)
        y = mid + 4 - 6 * len(lines)
        title = self.context_title or self.state_label
        _text(painter, title, 130, y, width, _font(12, True), TEXT_PRIMARY)

        for i, line in enumerate(lines):
            _text(painter, line, 130, y + 16 + 12 * i, width, _font(10), TEXT_SECONDARY)

"""Non-activating voice overlay. Desktop owns the turn and preview timing."""

from functools import cache

from PySide6.QtCore import (
    QEasingCurve,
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
from agent_assistant.interfaces.chat import ConfirmationPanel, draw_microphone
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.theme import (
    BACKGROUND,
    BORDER,
    CORNER_RADIUS,
    DIM,
    FONT_FAMILIES,
    ICON_INK,
    STATE_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    chat_style,
    state_label,
)

COMPACT_SIZE = (212, 50)
EXPANDED_SIZE = (360, 76)
ATTENTION_SIZE = (360, 90)
CONFIRMATION_SIZE = (400, 144)
RESIZE_MS = 200
SNAP_DISTANCE = 24
DOCK_MARGIN = 8

_COMPACT = {State.IDLE, State.LISTENING, State.MUTED, State.SWITCHING}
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


def _wrap(text: str, width: int, limit: int) -> list[str]:
    """Leave the final line intact for _text to elide."""
    metrics = QFontMetrics(_font(10))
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
    """Show one activity without taking focus from the user's application."""

    menu_requested = Signal(QPoint)
    stop_requested = Signal()
    open_chat = Signal()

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
        self.more_button = self._button("Assistant menu")
        self.more_button.clicked.connect(self._menu)

        self.confirmation = ConfirmationPanel(self)
        self.resize(*COMPACT_SIZE)
        if screen := self.screen():
            self.move(screen.availableGeometry().center() - self.rect().center())

        self._anchor = self.geometry()
        self._target = self.geometry()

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
            confirming = state == State.AWAITING_CONFIRMATION
            self.mic_button.setVisible(not confirming)
            self.confirmation.setVisible(confirming)
            self._position_controls()
            self._place()

        if changed:
            self.assistant_name = name
            self.state_label = label
            self.context_title = context_title
            self.context_detail = context_detail
            self.setAccessibleName(f"{name} — {label}")
            self.setAccessibleDescription(f"{context_title} {context_detail}".strip())
            self.setToolTip(self._hint())

        self.mark.display(state, self.accent, level, wake)
        if changed:
            self.update()

    def _position_controls(self) -> None:
        mid = self.height() // 2
        if self.state in _COMPACT:
            self.mark.move(52, mid - 10)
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

        size = COMPACT_SIZE if self.state in _COMPACT else EXPANDED_SIZE
        if self.state == State.AWAITING_CONFIRMATION:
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
        elif self.state in _ATTENTION or self.state == State.COMPLETED:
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
                _text(painter, self.assistant_name, 100, mid - 3, 72, _font(12, True), TEXT_PRIMARY)
                _text(painter, self.state_label, 100, mid + 11, 72, _font(11), accent)
            else:
                self._expanded(painter, mid, accent)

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

        if self.state == State.COMPLETED:
            painter.drawLine(-6, 0, -2, 4)
            painter.drawLine(-2, 4, 6, -5)
        elif self.state in _ATTENTION:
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
        _text(painter, self.assistant_name, 46, mid - 11, 66, _font(10), TEXT_SECONDARY)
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

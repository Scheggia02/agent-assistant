"""A non-activating status pill. The only audio data here is a trail of levels."""

from collections import deque
from math import sin
from time import monotonic

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from agent_assistant.interfaces.output import AssistantState as State

MINT = "#76edc1"
DIM = "#acbace"
COLORS = {
    State.RECORDING: "#6edbff",
    State.SPEAKING: MINT,
    State.LISTENING: MINT,
    State.TRANSCRIBING: "#aea6ff",
    State.THINKING: "#c5a6ff",
    State.EXECUTING_TOOL: "#ffca76",
    State.REPLYING: "#9bbaff",
    State.ERROR: "#ff917e",
}
BAR_COUNT = 9
WIDTH, HEIGHT = 212, 56


class Overlay(QWidget):
    """Paint the status and waveform without taking keyboard focus."""

    menu_requested = Signal(QPoint)
    stop_requested = Signal()

    def __init__(self) -> None:
        flags = Qt.WindowType
        super().__init__(
            None,
            flags.Tool
            | flags.FramelessWindowHint
            | flags.WindowStaysOnTopHint
            | flags.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedSize(WIDTH, HEIGHT)
        self.setWindowTitle("Agent Assistant")
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.state = State.IDLE
        self.subtitle = ""
        self.levels = deque([0.0] * BAR_COUNT, maxlen=BAR_COUNT)
        self._origin: QPoint | None = None
        self._dragged = False
        self.mic = self._button(7, 42, "Hold to talk")
        self.more = self._button(174, 32, "Assistant menu")
        self.more.clicked.connect(
            lambda: self.menu_requested.emit(self.mapToGlobal(QPoint(180, 48)))
        )

    def _button(self, x: int, width: int, label: str) -> QPushButton:
        button = QPushButton(self)
        button.setGeometry(x, 7, width, 42)
        button.setAccessibleName(label)
        button.setToolTip(label)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet("border: 0; background: transparent;")
        return button

    def restore_position(self, x: int | None, y: int | None) -> None:
        """Ignore saved coordinates when a monitor has been disconnected."""
        if x is not None and y is not None:
            rect = self.rect().translated(x, y)
            if any(screen.availableGeometry().contains(rect) for screen in QApplication.screens()):
                self.move(x, y)
                return
        area = self.screen().availableGeometry()
        self.move(area.right() - WIDTH - 28, area.top() + 28)

    def display(self, state: State, subtitle: str, level: float) -> None:
        if self.state != state:
            self.levels = deque([0.0] * BAR_COUNT, maxlen=BAR_COUNT)
        elif state in (State.IDLE, State.MUTED) and subtitle == self.subtitle:
            return
        self.state = state
        self.subtitle = subtitle
        self.levels.append(level)
        self.setAccessibleName(f"{subtitle} {state.value}")
        self.update()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        self.menu_requested.emit(event.globalPos())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._dragged = False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        if not self._dragged:
            if (
                event.position().toPoint() - self._origin
            ).manhattanLength() < QApplication.startDragDistance():
                return
            self._dragged = True
            handle = self.windowHandle()
            if handle and handle.startSystemMove():
                self._origin = None
                return
        self.move(event.globalPosition().toPoint() - self._origin)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if (
            self._origin is not None
            and not self._dragged
            and self.state in (State.SPEAKING, State.THINKING, State.TRANSCRIBING, State.REPLYING)
        ):
            self.stop_requested.emit()
        self._origin = None

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, p: QPainter) -> None:
        color = QColor(COLORS.get(self.state, DIM))
        phase = monotonic() * 4
        if self.state in (State.LISTENING, State.ERROR):
            color.setAlphaF(0.78 + 0.21 * sin(phase))
        fill = QLinearGradient(0, 0, WIDTH, HEIGHT)
        fill.setColorAt(0, QColor("#21303b"))
        fill.setColorAt(1, QColor("#10151d"))
        p.setPen(QPen(QColor("#46505e"), 1))
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(1, 1, WIDTH - 2, HEIGHT - 2), 27, 27)
        # Microphone icon and a separate menu target leave the centre draggable.
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(QPointF(28, 28), 19, 19)
        p.setPen(QPen(QColor("#111b24"), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(24.5, 18.5, 7, 12), 3.5, 3.5)
        p.drawArc(QRectF(21, 20, 14, 14), 180 * 16, 180 * 16)
        p.drawLine(28, 34, 28, 37)
        p.drawLine(25, 37, 31, 37)
        if self.state == State.MUTED:
            p.setPen(QPen(color, 5))
            p.drawLine(18, 18, 38, 38)
            p.setPen(QPen(QColor("#111b24"), 2))
            p.drawLine(18, 18, 38, 38)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(DIM))
        for x in (185, 190, 195):
            p.drawEllipse(QPointF(x, 28), 1.45, 1.45)
        p.setBrush(color)
        for i, level in enumerate(self.levels):
            if self.state in (State.RECORDING, State.SPEAKING):
                height = 3 + 25 * level
            elif self.state in (
                State.THINKING,
                State.TRANSCRIBING,
                State.EXECUTING_TOOL,
                State.REPLYING,
            ):
                height = 3 + 14 * ((1 + sin(phase * 1.8 - i * 0.68)) / 2) ** 3
            else:
                height = (4, 7, 12, 8, 18, 11, 6, 9, 4)[i]
            p.drawRoundedRect(QRectF(55 + i * 4.4, 28 - height / 2, 2.7, height), 1.3, 1.3)
        font = QFont("Sans Serif")
        font.setPixelSize(10)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        p.setPen(color)
        p.drawText(104, 23, self.subtitle.upper())
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(QColor("#f6f9ff"))
        p.drawText(104, 39, self.state.value)

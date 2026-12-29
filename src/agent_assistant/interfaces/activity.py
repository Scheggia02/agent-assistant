"""Small status indicator shared by the chat header and floating overlay."""

from collections import deque
from math import cos, tau
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.theme import DIM, STATE_COLORS

_BARS = (3, 6, 11, 7, 15, 9, 5, 8, 3)
_AUDIO = {State.RECORDING, State.SPEAKING}
_FADE_MS = 180
_ERROR_SECONDS = 0.6


class ActivityMark(QWidget):
    """Use the desktop's audio ticks for motion. Only colour changes need a fade."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(36, 20)
        self.state = State.IDLE
        self.wake = False
        self.started = monotonic()
        self.levels = deque([0.0] * len(_BARS), maxlen=len(_BARS))
        self.color = QColor(DIM)
        self.fade = QVariantAnimation(self)
        self.fade.setDuration(_FADE_MS)
        self.fade.valueChanged.connect(self._set_color)

    def _set_color(self, color: QColor) -> None:
        self.color = color
        self.update()

    def display(self, state: State, accent: str, level: float, wake: bool) -> None:
        """Sample live audio or repaint a time-based activity while it is visible."""
        target = QColor(STATE_COLORS.get(state, accent))
        previous = self.fade.endValue()
        if previous != target:
            self.fade.stop()
            self.fade.setStartValue(self.color)
            self.fade.setEndValue(target)
            if previous is not None and self.isVisible():
                self.fade.start()
            else:
                self._set_color(target)

        if (state, wake) != (self.state, self.wake):
            self.state, self.wake = state, wake
            self.started = monotonic()
            self.levels.clear()
            self.levels.extend([0.0] * len(_BARS))
            self.update()

        if state in _AUDIO:
            self.levels.append(max(0.0, min(level, 1.0)))
            self.update()
            return

        pulsing = state == State.ERROR and monotonic() - self.started <= _ERROR_SECONDS
        if wake or pulsing or state in (State.THINKING, State.EXECUTING_TOOL):
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        elapsed = monotonic() - self.started
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self.color)
            if self.state == State.THINKING:
                for i in range(3):
                    pulse = 0.5 + 0.5 * cos(tau * (elapsed / 1.2 - i * 0.2))
                    painter.setOpacity(0.35 + 0.65 * pulse)
                    painter.drawEllipse(QPointF(8 + i * 10, 11 - 3 * pulse), 2.6, 2.6)
                return

            if self.state == State.EXECUTING_TOOL:
                painter.setOpacity(0.25)
                painter.drawRoundedRect(QRectF(1, 8.5, 34, 3), 1.5, 1.5)
                painter.setOpacity(1)
                painter.drawEllipse(QPointF(18 - 14 * cos(tau * elapsed / 2), 10), 3, 3)
                return

            if self.wake:
                painter.setOpacity(0.72 + 0.28 * cos(tau * elapsed / 3.6))
            elif self.state == State.ERROR:
                painter.setOpacity(0.7 + 0.3 * cos(tau * min(1, elapsed / _ERROR_SECONDS)))

            for i, level in enumerate(self.levels):
                height = 3 + 16 * level if self.state in _AUDIO else _BARS[i]
                painter.drawRoundedRect(QRectF(1 + i * 4, 10 - height / 2, 2.6, height), 1.3, 1.3)

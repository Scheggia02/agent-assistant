"""A small, non-activating desktop overlay for the agent assistant.

The overlay is a floating pill with three presentations:

* compact   -- state icon, a miniature waveform, assistant name and state;
* expanded  -- the same identity block plus a contextual preview of the
  current activity, tool call, spoken text or result;
* attention -- a taller expanded pill used when the user must act.

Layout of the expanded pill, left to right::

    ( icon )  Name         |  [i] Context title                 ...
              State label  |      Detail text, wrapped to two
              ▮▮▮▮▮▮▮▮▮    |      or three lines

Docking: when the user drops the pill near a screen edge it snaps to that
edge, and every later resize keeps the docked edges fixed. A pill docked on
the right grows to the left; one docked at the bottom grows upward. Sizes
are always computed from where the user placed the pill, so expanding and
collapsing never makes it drift.

Size mode: the user can let the pill expand automatically, or pin it
always expanded or always compact (see ``add_size_menu``).
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import sin
from time import monotonic

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QActionGroup,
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
    QShowEvent,
)
from PySide6.QtWidgets import QApplication, QMenu, QPushButton, QWidget

from agent_assistant.interfaces.output import AssistantState
from agent_assistant.interfaces.theme import (
    AMBER,
    BACKGROUND,
    BORDER,
    DIM,
    FONT_FAMILIES,
    ICON_INK,
    MINT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

__all__ = [
    "ATTENTION_SIZE",
    "COMPACT_SIZE",
    "DIM",
    "EXPANDED_SIZE",
    "MINT",
    "STATE_COLORS",
    "Overlay",
    "SizeMode",
    "state_label",
]

# ---------------------------------------------------------------------------
# Palette and sizes
# ---------------------------------------------------------------------------

# Window size (width, height) for each presentation.
COMPACT_SIZE = (212, 46)
EXPANDED_SIZE = (360, 76)
ATTENTION_SIZE = (360, 90)

# Accent colour per state: used for the state disc, state label, waveform
# and activity icon. Shared with the chat window, so it stays keyed by
# AssistantState rather than by name.
STATE_COLORS: dict[AssistantState, str] = {
    AssistantState.IDLE: DIM,
    AssistantState.LISTENING: MINT,
    AssistantState.RECORDING: "#6edbff",
    AssistantState.TRANSCRIBING: "#aea6ff",
    AssistantState.THINKING: "#c5a6ff",
    AssistantState.EXECUTING_TOOL: "#c5a6ff",
    AssistantState.REPLYING: "#9bbaff",
    AssistantState.SPEAKING: MINT,
    AssistantState.SWITCHING: DIM,
    AssistantState.MUTED: DIM,
    AssistantState.ERROR: "#ff917e",
}

# The same accents keyed by state name. The runtime may also send states
# that are not AssistantState members, so those are added here.
_ACCENTS: dict[str, str] = {
    **{state.name: color for state, color in STATE_COLORS.items()},
    "NEEDS_INPUT": AMBER,
    "WAITING_FOR_APPROVAL": AMBER,
    "COMPLETED": MINT,
    "DONE": MINT,
    "SUCCESS": MINT,
}

# ---------------------------------------------------------------------------
# State groups: which states share a behaviour or an icon.
# ---------------------------------------------------------------------------

_COMPLETED = frozenset({"COMPLETED", "DONE", "SUCCESS"})
_NEEDS_USER = frozenset({"NEEDS_INPUT", "WAITING_FOR_APPROVAL"})
_ATTENTION = _NEEDS_USER | {"ERROR"}  # Show the taller attention pill.
_WORKING = frozenset(
    {"TRANSCRIBING", "THINKING", "EXECUTING_TOOL", "REPLYING"}
)
_STOPPABLE = _WORKING | {"SPEAKING"}  # A click on the pill sends "stop".
_EXPANDED_BY_DEFAULT = _STOPPABLE | _COMPLETED | {"RECORDING"}
_PULSING = _NEEDS_USER | {"LISTENING", "ERROR"}  # Accent gently pulses.

_AUDIO_SOURCES = frozenset({"input", "output"})
_IMPLIED_AUDIO = {"RECORDING": "input", "SPEAKING": "output"}

# ---------------------------------------------------------------------------
# Human-facing copy: enum names and internal tool states are never shown raw.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StateCopy:
    """Default wording for one state."""

    label: str  # Short state label under the assistant name.
    title: str = ""  # Context title in the expanded pill.
    detail: str = ""  # Context detail under the title.


_FALLBACK_TITLE = "Working on your request"

_STATE_COPY: dict[str, _StateCopy] = {
    "IDLE": _StateCopy("Ready"),
    "MUTED": _StateCopy("Muted", "Microphone muted"),
    "SWITCHING": _StateCopy("Switching"),
    "LISTENING": _StateCopy("Listening", "I'm listening"),
    "RECORDING": _StateCopy(
        "Listening",
        "I'm listening",
        "Your voice is being picked up.",
    ),
    "TRANSCRIBING": _StateCopy(
        "Processing",
        "Understanding your words",
        "Turning your speech into text.",
    ),
    "THINKING": _StateCopy(
        "Thinking",
        "Putting everything together",
        "Working out the best way to approach your request.",
    ),
    "EXECUTING_TOOL": _StateCopy(
        "Working",
        "Working on your request",
        "Taking care of the next step.",
    ),
    "REPLYING": _StateCopy("Responding", "Preparing a response"),
    "SPEAKING": _StateCopy("Speaking", "Here's what I found"),
    "NEEDS_INPUT": _StateCopy(
        "Needs you",
        "I need your input",
        "There's a decision or approval waiting for you.",
    ),
    "WAITING_FOR_APPROVAL": _StateCopy(
        "Needs you",
        "I need your approval",
        "Please review before I continue.",
    ),
    "COMPLETED": _StateCopy(
        "Completed",
        "Task completed",
        "The result is ready to review.",
    ),
    "ERROR": _StateCopy(
        "Error",
        "Something went wrong",
        "Please check the details.",
    ),
}

# ---------------------------------------------------------------------------
# Size modes: the user's preference, offered in the overlay menu.
# ---------------------------------------------------------------------------


class SizeMode(str, enum.Enum):
    """How the pill chooses its size. Values are safe to persist."""

    AUTO = "auto"  # Expand while working, compact when idle.
    EXPANDED = "expanded"  # Always expanded.
    COMPACT = "compact"  # Always compact, even when attention is needed.


_SIZE_MODE_LABELS = {
    SizeMode.AUTO: "Expand automatically",
    SizeMode.EXPANDED: "Always expanded",
    SizeMode.COMPACT: "Always compact",
}

# ---------------------------------------------------------------------------
# Layout, docking, waveform and timing
# ---------------------------------------------------------------------------


class _Layout(enum.Enum):
    COMPACT = "compact"
    EXPANDED = "expanded"
    ATTENTION = "attention"


_LAYOUT_SIZES = {
    _Layout.COMPACT: COMPACT_SIZE,
    _Layout.EXPANDED: EXPANDED_SIZE,
    _Layout.ATTENTION: ATTENTION_SIZE,
}

# Pill shape.
_MAX_CORNER_RADIUS = 23.0

# State disc on the left edge.
_ICON_X = 23  # Horizontal centre of the disc.
_ICON_RADIUS_COMPACT = 17.0
_ICON_RADIUS = 16.0
_GLYPH_UNIT = 16.0  # Glyphs are drawn for a 16 px radius, then scaled.

# Three-dot menu on the right edge.
_MENU_WIDTH = 34

# Compact pill: waveform, then name and state.
_COMPACT_WAVE_X = 52
_COMPACT_TEXT_X = 100

# Expanded pill: identity block, divider, then context block.
_IDENTITY_X = 46
_IDENTITY_WIDTH = 66
_DIVIDER_X = 120
_CONTEXT_X = 130
_CONTEXT_RIGHT_PAD = 38  # Leaves room for the menu dots.
_ACTIVITY_ICON_SPACE = 18  # Indent for the title when an icon is shown.
_DETAIL_GAP = 3  # Space between the context title and detail text.

# Docking. An edge closer than the snap distance counts as docked, and a
# pill dropped that close snaps to sit exactly the margin away from it.
_SNAP_DISTANCE = 24
_DOCK_MARGIN = 8

# Waveform bars.
BAR_COUNT = 9
IDLE_WAVEFORM = (4, 8, 13, 7, 17, 11, 6, 9, 4)  # Static bar heights.
_IDLE_PEAK = max(IDLE_WAVEFORM)
_BAR_WIDTH = 2.5
_STATIC_WAVE_SCALE = 0.72
_STATIC_WAVE_OPACITY = 0.72

# Timing.
_RESIZE_MS = 200
_FADE_MS = 180
_COMPLETED_PREVIEW_MS = 2500
_SETTLE_MS = 250  # Quiet time after a move before it counts as finished.
_FRAME_MS = 16  # About 60 frames per second.
_LEVEL_EASING = 0.35  # Share of the gap to the target closed per frame.
_PULSE_SPEED = 4.0
_PULSE_CENTER = 0.78  # Pulsing alpha swings between 0.57 and 0.99.
_PULSE_DEPTH = 0.21

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state_key(state: object) -> str:
    """Normalise an enum member, enum value or plain string to a key."""
    name = getattr(state, "name", None)
    if name:
        return str(name).upper()
    value = getattr(state, "value", state)
    return str(value).rsplit(".", 1)[-1].replace(" ", "_").upper()


def _copy_for(key: str) -> _StateCopy:
    """Return the default wording for a state, with a readable fallback."""
    if key in _COMPLETED:
        key = "COMPLETED"
    fallback = _StateCopy(key.replace("_", " ").title(), _FALLBACK_TITLE)
    return _STATE_COPY.get(key, fallback)

def state_label(state: object) -> str:
    """Friendly label for ``state``, as shown on the overlay."""
    return _copy_for(_state_key(state)).label

def _clamp_unit(value: object) -> float:
    """Clamp a level to ``[0, 1]``; anything unparsable becomes 0."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


@lru_cache(maxsize=None)
def _font(pixel_size: int, weight: QFont.Weight) -> QFont:
    """Build a font once and reuse it on every repaint."""
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    return font


def _fitting_font(
    text: str, sizes: tuple[int, ...], width: int, weight: QFont.Weight
) -> QFont:
    """Return the largest font from ``sizes`` that fits ``text``."""
    for size in sizes:
        font = _font(size, weight)
        if QFontMetrics(font).horizontalAdvance(text) <= width:
            return font
    return _font(sizes[-1], weight)


def _draw_elided(
    painter: QPainter, text: str, x: float, baseline: float, width: int
) -> None:
    """Draw one line of text, ending in an ellipsis if it is too wide."""
    elided = painter.fontMetrics().elidedText(
        text, Qt.TextElideMode.ElideRight, width
    )
    painter.drawText(QPointF(x, baseline), elided)


def _wrap_text(
    text: str, metrics: QFontMetrics, width: int, *, max_lines: int
) -> list[str]:
    """Wrap ``text`` to at most ``max_lines``, eliding the last line."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for index, word in enumerate(words):
        candidate = f"{current} {word}" if current else word
        # A single word that is too wide still starts a line; it is
        # elided below rather than looping forever.
        if not current or metrics.horizontalAdvance(candidate) <= width:
            current = candidate
            continue
        if len(lines) == max_lines - 1:
            # Last allowed line: keep every remaining word so the ellipsis
            # shows that text was cut.
            current = " ".join([current, *words[index:]])
            break
        lines.append(current)
        current = word
    if current:
        lines.append(current)
    return [
        metrics.elidedText(line, Qt.TextElideMode.ElideRight, width)
        for line in lines
    ]


# ---------------------------------------------------------------------------
# Docking geometry
# ---------------------------------------------------------------------------


class _Edge(enum.Flag):
    """Screen edges a pill can be docked against."""

    NONE = 0
    LEFT = enum.auto()
    RIGHT = enum.auto()
    TOP = enum.auto()
    BOTTOM = enum.auto()


def _docked_edges(rect: QRect, area: QRect) -> _Edge:
    """Return the edges of ``area`` that ``rect`` is docked against."""
    edges = _Edge.NONE
    if rect.left() - area.left() <= _SNAP_DISTANCE:
        edges |= _Edge.LEFT
    if area.right() - rect.right() <= _SNAP_DISTANCE:
        edges |= _Edge.RIGHT
    if rect.top() - area.top() <= _SNAP_DISTANCE:
        edges |= _Edge.TOP
    if area.bottom() - rect.bottom() <= _SNAP_DISTANCE:
        edges |= _Edge.BOTTOM
    return edges


def _snap_to_edges(rect: QRect, area: QRect) -> QRect:
    """Pull ``rect`` to a fixed margin from any edge it was dropped near."""
    edges = _docked_edges(rect, area)
    x, y = rect.x(), rect.y()
    if edges & _Edge.LEFT:
        x = area.left() + _DOCK_MARGIN
    elif edges & _Edge.RIGHT:
        x = area.right() - _DOCK_MARGIN - rect.width() + 1
    if edges & _Edge.TOP:
        y = area.top() + _DOCK_MARGIN
    elif edges & _Edge.BOTTOM:
        y = area.bottom() - _DOCK_MARGIN - rect.height() + 1
    return QRect(x, y, rect.width(), rect.height())


def _clamp_to_area(rect: QRect, area: QRect) -> QRect:
    """Shift ``rect`` so it lies inside ``area`` where possible."""
    max_x = max(area.left(), area.right() - rect.width() + 1)
    max_y = max(area.top(), area.bottom() - rect.height() + 1)
    x = min(max(rect.x(), area.left()), max_x)
    y = min(max(rect.y(), area.top()), max_y)
    return QRect(x, y, rect.width(), rect.height())


def _resized_from_anchor(
    anchor: QRect, size: tuple[int, int], area: QRect
) -> QRect:
    """Resize ``anchor`` to ``size`` while keeping its docked edges put.

    Horizontally the pill grows rightward from its left edge, unless it is
    docked on the right or growing rightward would leave the screen; then
    it grows leftward from its right edge. Vertically it keeps a docked
    top or bottom edge, and otherwise keeps its vertical centre.
    """
    width, height = size
    edges = _docked_edges(anchor, area)

    docked_right_only = bool(edges & _Edge.RIGHT) and not (
        edges & _Edge.LEFT
    )
    overflows_right = anchor.left() + width - 1 > area.right()
    if docked_right_only or overflows_right:
        x = anchor.right() - width + 1
    else:
        x = anchor.left()

    if edges & _Edge.TOP:
        y = anchor.top()
    elif edges & _Edge.BOTTOM:
        y = anchor.bottom() - height + 1
    else:
        y = anchor.top() + anchor.height() // 2 - height // 2

    return _clamp_to_area(QRect(x, y, width, height), area)


# ---------------------------------------------------------------------------
# Glyphs, drawn around the origin. The caller translates and scales.
# ---------------------------------------------------------------------------

_Glyph = Callable[[QPainter, QColor], None]


def _round_pen(color: QColor, width: float) -> QPen:
    """Pen with round caps and joins, used for every line glyph."""
    return QPen(
        color,
        width,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )


def _draw_check(painter: QPainter, ink: QColor) -> None:
    # UI icon: check mark on the state disc for a completed task.
    path = QPainterPath(QPointF(-5.5, 0.5))
    path.lineTo(-2.0, 4.5)
    path.lineTo(5.5, -4.5)
    painter.setPen(_round_pen(ink, 2.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)


def _draw_exclamation(painter: QPainter, ink: QColor) -> None:
    # UI icon: exclamation mark on the state disc for errors, decisions
    # and approval requests.
    painter.setPen(_round_pen(ink, 2.2))
    painter.drawLine(QPointF(0.0, -6.5), QPointF(0.0, 1.5))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawEllipse(QPointF(0.0, 5.8), 1.4, 1.4)


def _draw_sparkle(painter: QPainter, ink: QColor) -> None:
    # UI icon: filled four-point sparkle on the state disc while the
    # assistant is transcribing, thinking, using a tool or replying.
    # Each quadTo bows a point inward toward the centre.
    path = QPainterPath(QPointF(0.0, -8.0))
    path.quadTo(QPointF(1.4, -1.4), QPointF(8.0, 0.0))
    path.quadTo(QPointF(1.4, 1.4), QPointF(0.0, 8.0))
    path.quadTo(QPointF(-1.4, 1.4), QPointF(-8.0, 0.0))
    path.quadTo(QPointF(-1.4, -1.4), QPointF(0.0, -8.0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawPath(path)


def _draw_microphone(painter: QPainter, ink: QColor) -> None:
    # UI icon: microphone on the state disc for ready, listening,
    # recording and speaking. Shifted up so the whole glyph is centred.
    painter.setPen(_round_pen(ink, 1.8))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(-3.5, -9.5, 7.0, 12.0), 3.5, 3.5)
    # Lower half-circle cradle; Qt angles are in 1/16ths of a degree.
    painter.drawArc(QRectF(-7.0, -6.5, 14.0, 14.0), 180 * 16, 180 * 16)
    painter.drawLine(QPointF(0.0, 7.5), QPointF(0.0, 9.5))  # Stand.
    painter.drawLine(QPointF(-4.0, 9.5), QPointF(4.0, 9.5))  # Base.


def _draw_muted_microphone(painter: QPainter, ink: QColor) -> None:
    # UI icon: microphone with a diagonal slash when the mic is muted.
    _draw_microphone(painter, ink)
    painter.setPen(_round_pen(ink, 2.2))
    painter.drawLine(QPointF(-8.5, -8.5), QPointF(8.5, 8.5))


def _state_glyph(key: str, attention: bool) -> _Glyph:
    """Choose the glyph for the state disc. Order sets priority."""
    if key in _COMPLETED:
        return _draw_check
    if key in _ATTENTION or attention:
        return _draw_exclamation
    if key in _WORKING:
        return _draw_sparkle
    if key == "MUTED":
        return _draw_muted_microphone
    return _draw_microphone


# Activity icons sit beside the context title and name the kind of tool in
# use, so raw tool or API names never need to be shown. The dispatcher sets
# a thin outline pen before each one is called.


def _draw_web_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: globe for web search and browsing.
    painter.drawEllipse(QPointF(), 6.0, 6.0)
    painter.drawEllipse(QRectF(-2.5, -6.0, 5.0, 12.0))
    painter.drawLine(QPointF(-5.5, 0.0), QPointF(5.5, 0.0))


def _draw_calendar_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: calendar page with two binder rings.
    painter.drawRoundedRect(QRectF(-6.0, -5.0, 12.0, 11.0), 1.5, 1.5)
    painter.drawLine(QPointF(-6.0, -1.5), QPointF(6.0, -1.5))
    painter.drawLine(QPointF(-3.0, -7.0), QPointF(-3.0, -3.5))
    painter.drawLine(QPointF(3.0, -7.0), QPointF(3.0, -3.5))


def _draw_code_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: terminal window with a ">_" prompt for code and shell tools.
    painter.drawRoundedRect(QRectF(-7.0, -5.0, 14.0, 11.0), 1.5, 1.5)
    prompt = QPainterPath(QPointF(-4.0, -1.5))
    prompt.lineTo(-1.0, 0.5)
    prompt.lineTo(-4.0, 2.5)
    painter.drawPath(prompt)
    painter.drawLine(QPointF(1.0, 2.5), QPointF(4.0, 2.5))


def _draw_file_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: document with three text lines for file tools.
    painter.drawRoundedRect(QRectF(-5.0, -7.0, 10.0, 14.0), 1.0, 1.0)
    for y in (-2.0, 1.0, 4.0):
        painter.drawLine(QPointF(-2.5, y), QPointF(2.5, y))


def _draw_dot_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: small filled dot for any tool category without its own icon.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(), 3.0, 3.0)

def _draw_calculator_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: calculator with a display line and four keys.
    painter.drawRoundedRect(QRectF(-5.0, -7.0, 10.0, 14.0), 1.5, 1.5)
    painter.drawLine(QPointF(-2.5, -3.5), QPointF(2.5, -3.5))  # Display.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    for x in (-2.0, 2.0):
        for y in (0.5, 4.0):
            painter.drawEllipse(QPointF(x, y), 1.0, 1.0)

def _draw_clock_icon(painter: QPainter, color: QColor) -> None:
    # UI icon: clock face with hour and minute hands.
    painter.drawEllipse(QPointF(), 6.0, 6.0)
    painter.drawLine(QPointF(), QPointF(0.0, -3.5))
    painter.drawLine(QPointF(), QPointF(2.5, 1.5))

# Every accepted icon name, mapped to its drawing function.
_ACTIVITY_GLYPHS: dict[str, _Glyph] = {
    **dict.fromkeys(("globe", "web", "browser", "search"), _draw_web_icon),
    **dict.fromkeys(("calendar", "calendar-days"), _draw_calendar_icon),
    **dict.fromkeys(("terminal", "code", "python"), _draw_code_icon),
    **dict.fromkeys(("file", "document", "file-text"), _draw_file_icon),
    **dict.fromkeys(("calculator", "calc", "math"), _draw_calculator_icon),
    **dict.fromkeys(("clock", "time"), _draw_clock_icon),
}

def _draw_activity_icon(
    painter: QPainter, name: str, center: QPointF, color: QColor
) -> None:
    """Draw a small monochrome category glyph; unknown names get a dot."""
    glyph = _ACTIVITY_GLYPHS.get(name.lower(), _draw_dot_icon)
    painter.save()
    painter.translate(center)
    painter.setPen(_round_pen(color, 1.2))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    glyph(painter, color)
    painter.restore()

# ---------------------------------------------------------------------------
# Overlay widget
# ---------------------------------------------------------------------------


class Overlay(QWidget):
    """Floating status pill that never takes keyboard focus.

    ``display(state, subtitle, level)`` keeps the original positional API:
    ``subtitle`` is the assistant's displayed name and ``level`` an audio
    level in ``[0, 1]``. Keyword-only arguments describe the activity shown
    in the expanded pill.

    ``audio_source`` is ``"input"``, ``"output"`` or ``None``. When it is
    omitted, RECORDING implies input audio and SPEAKING output audio.
    """

    menu_requested = Signal(QPoint)  # Global position to open a menu at.
    stop_requested = Signal()  # The pill was clicked while stoppable.
    activated = Signal()  # Clicked while there is nothing to stop.
    mic_pressed = Signal()  # Push-to-talk started on the state disc.
    mic_released = Signal()  # Push-to-talk ended.
    size_mode_changed = Signal(str)  # A SizeMode value, for persisting.
    position_changed = Signal(QPoint)  # Value for restore_position().

    def __init__(self) -> None:
        # Window: frameless, always on top, and never steals focus from the
        # app the user is typing in.
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("Agent Assistant")
        self.setCursor(Qt.CursorShape.OpenHandCursor)  # Hints draggable.

        # Presentation state: what the pill currently shows.
        self.assistant_name = "Mira"
        self.state: AssistantState | str = AssistantState.IDLE
        self.state_label = _STATE_COPY["IDLE"].label
        self.context_title = ""
        self.context_detail = ""
        self.activity_icon: str | None = None
        self.audio_source: str | None = None
        self.attention_required = False
        # Target audio levels, newest on the right; the waveform scrolls.
        self.levels: deque[float] = deque(
            [0.0] * BAR_COUNT, maxlen=BAR_COUNT
        )
        # Levels actually drawn, eased toward ``levels`` each frame.
        self._shown_levels = [0.0] * BAR_COUNT
        self._expanded_override: bool | None = None
        self._completed_preview_expired = False
        self._size_mode = SizeMode.AUTO
        self._layout = _Layout.COMPACT
        self._content_opacity = 1.0

        # Docking. ``_anchor`` is where the user last placed the pill; every
        # resize is computed from it, so expand/collapse cycles always come
        # back to the same spot. ``_expected_geometry`` is the last geometry
        # we set ourselves, used to tell our own moves from the user's.
        self._anchor: QRect | None = None
        self._expected_geometry = QRect()

        # Drag-to-move state.
        self._drag_origin: QPoint | None = None
        self._dragged = False

        # Animates the window geometry for resizes and edge snapping.
        self._resize_animation = QPropertyAnimation(self, b"geometry", self)
        self._resize_animation.setDuration(_RESIZE_MS)
        self._resize_animation.setEasingCurve(QEasingCurve.Type.InOutCubic)

        # Fades the pill's contents in after a layout change, so text is
        # never seen clipped while the window is still resizing.
        self._fade_animation = QVariantAnimation(self)
        self._fade_animation.setDuration(_FADE_MS)
        self._fade_animation.setStartValue(0.0)
        self._fade_animation.setEndValue(1.0)
        self._fade_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_animation.valueChanged.connect(self._set_content_opacity)

        # Drives the pulse and level easing; runs only while needed.
        self._ticker = QTimer(self)
        self._ticker.setInterval(_FRAME_MS)
        self._ticker.timeout.connect(self._tick)

        # Collapses a completed result back to compact after a short preview.
        self._completion_timer = QTimer(self)
        self._completion_timer.setSingleShot(True)
        self._completion_timer.setInterval(_COMPLETED_PREVIEW_MS)
        self._completion_timer.timeout.connect(
            self._collapse_completed_preview
        )

        # Fires once the window has stopped moving. System-managed drags
        # send no mouse release, so a pause is the only reliable signal.
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(_SETTLE_MS)
        self._settle_timer.timeout.connect(self._on_move_settled)

        # UI element: invisible push-to-talk button over the state disc.
        self.mic_button = self._make_hit_target("Hold to talk")
        self.mic_button.pressed.connect(self.mic_pressed.emit)
        self.mic_button.released.connect(self.mic_released.emit)

        # UI element: invisible menu button over the three dots.
        self.more_button = self._make_hit_target("Assistant menu")
        self.more_button.clicked.connect(self._emit_menu_requested)

        # Size last, once every child the resize handler touches exists.
        self.resize(*COMPACT_SIZE)
        self._place_hit_targets()
        self._update_accessibility()

    # -- Compatibility -----------------------------------------------------

    @property
    def subtitle(self) -> str:
        """Alias of :attr:`assistant_name`, kept for older callers."""
        return self.assistant_name

    @subtitle.setter
    def subtitle(self, value: str) -> None:
        self.assistant_name = value

    # -- Public API: position ----------------------------------------------

    def restore_position(self, x: int | None, y: int | None) -> None:
        """Move to saved coordinates if on screen, otherwise centre.

        Pass the point from ``anchor_position()`` or ``position_changed``,
        not ``pos()``, so a docked pill comes back docked.
        """
        rect = None
        if x is not None and y is not None:
            # Only accept a position where the whole pill is visible on
            # some screen; a monitor may have been unplugged since.
            candidate = self.rect().translated(x, y)
            if any(
                screen.availableGeometry().contains(candidate)
                for screen in QApplication.screens()
            ):
                rect = candidate

        if rect is None:
            screen = self.screen() or QApplication.primaryScreen()
            if screen is None:
                return
            area = screen.availableGeometry()
            rect = self.rect().translated(area.center() - self.rect().center())

        self._adopt_position(rect, animate=False)

    def anchor_position(self) -> QPoint:
        """Top-left of the compact pill at the user's chosen position.

        This is independent of the current layout, so it is the value to
        save and pass back to ``restore_position()`` on the next launch.
        """
        return self._target_geometry(_Layout.COMPACT).topLeft()

    # -- Public API: size mode ---------------------------------------------

    @property
    def size_mode(self) -> SizeMode:
        """The user's size preference."""
        return self._size_mode

    def set_size_mode(self, mode: SizeMode | str) -> None:
        """Pin the pill expanded or compact, or let it follow the state.

        A pinned mode wins over ``display(expanded=...)`` and
        ``set_expanded()``. Pinned compact also stays compact when the user
        is needed; the disc still turns amber or red and pulses.
        """
        mode = SizeMode(mode)
        if mode is self._size_mode:
            return
        self._size_mode = mode
        self.size_mode_changed.emit(mode.value)
        self._refresh()

    def add_size_menu(
        self, menu: QMenu, title: str = "Overlay size"
    ) -> QMenu:
        """Add a submenu with one checkable item per size mode to ``menu``.

        Call this wherever the app builds the overlay's menu; choosing an
        item calls ``set_size_mode``. Returns the new submenu.
        """
        submenu = menu.addMenu(title)
        # The group makes the items behave like radio buttons.
        group = QActionGroup(submenu)
        for mode in SizeMode:
            action = submenu.addAction(_SIZE_MODE_LABELS[mode])
            action.setCheckable(True)
            action.setChecked(mode is self._size_mode)
            action.setData(mode.value)
            group.addAction(action)
        group.triggered.connect(
            lambda action: self.set_size_mode(action.data())
        )
        return submenu

    # -- Public API: presentation ------------------------------------------

    def display(
        self,
        state: AssistantState | str,
        subtitle: str | None = None,
        level: float = 0.0,
        *,
        context_title: str | None = None,
        context_detail: str | None = None,
        audio_source: str | None = None,
        state_label: str | None = None,
        activity_icon: str | None = None,
        expanded: bool | None = None,
        attention_required: bool = False,
    ) -> None:
        """Show ``state``, optionally with a more specific context.

        Omitted context fields fall back to friendly defaults for the
        state. Passing ``expanded`` forces the compact or expanded layout,
        unless the user has pinned a size mode.
        """
        key = _state_key(state)
        # Old audio levels belong to the previous state, so clear them.
        if key != self._key:
            self._reset_levels()
        self.state = state
        if subtitle:
            self.assistant_name = str(subtitle)

        # Caller-supplied wording wins; otherwise use the state defaults.
        # ``None`` means "use the default", while "" deliberately clears.
        copy = _copy_for(key)
        self.state_label = state_label or copy.label
        self.context_title = (
            copy.title if context_title is None else context_title
        )
        self.context_detail = (
            copy.detail if context_detail is None else context_detail
        )
        self.activity_icon = activity_icon

        # The waveform animates only for real microphone or speech audio.
        if audio_source is None:
            audio_source = _IMPLIED_AUDIO.get(key)
        if audio_source is not None and audio_source not in _AUDIO_SOURCES:
            raise ValueError("audio_source must be 'input', 'output' or None")
        self.audio_source = audio_source
        self.levels.append(_clamp_unit(level))

        self.attention_required = bool(attention_required) or key in _ATTENTION
        self._expanded_override = expanded
        self._completed_preview_expired = False

        # A completed result is previewed briefly before the pill collapses.
        # Any newer update cancels a pending collapse.
        self._completion_timer.stop()
        if key in _COMPLETED and expanded is None:
            self._completion_timer.start()

        self._refresh()

    def set_context(
        self,
        title: str,
        detail: str = "",
        *,
        activity_icon: str | None = None,
        expanded: bool = True,
    ) -> None:
        """Update the contextual preview without changing the state."""
        self.context_title = title
        self.context_detail = detail
        self.activity_icon = activity_icon
        self._expanded_override = expanded
        self._completed_preview_expired = False
        self._refresh()

    def set_assistant_name(self, name: str) -> None:
        """Change the assistant name shown in every layout."""
        self.assistant_name = name
        self._update_accessibility()
        self.update()

    def set_audio_level(self, level: float, source: str) -> None:
        """Append a live audio level in ``[0, 1]`` for the waveform."""
        if source not in _AUDIO_SOURCES:
            raise ValueError("source must be 'input' or 'output'")
        self.audio_source = source
        self.levels.append(_clamp_unit(level))
        self._sync_ticker()  # Restart easing toward the new level.
        self.update()

    def set_expanded(self, expanded: bool, *, attention: bool = False) -> None:
        """Choose the compact, expanded or attention layout manually."""
        self._expanded_override = expanded
        self.attention_required = attention
        self._refresh()

    # -- State and layout --------------------------------------------------

    @property
    def _key(self) -> str:
        return _state_key(self.state)

    def _refresh(self) -> None:
        """Re-apply layout, accessibility and animation after a change."""
        self._apply_layout(self._target_layout())
        self._update_accessibility()
        self._sync_ticker()
        self.update()

    def _target_layout(self) -> _Layout:
        """Pick the presentation, from strongest rule to weakest."""
        # 1. Pinned compact: the user's explicit choice beats everything.
        if self._size_mode is SizeMode.COMPACT:
            return _Layout.COMPACT
        # 2. The user must act: show the taller attention pill.
        if self.attention_required:
            return _Layout.ATTENTION
        # 3. Pinned expanded.
        if self._size_mode is SizeMode.EXPANDED:
            return _Layout.EXPANDED
        # 4. The runtime asked for a specific layout.
        if self._expanded_override is not None:
            if self._expanded_override:
                return _Layout.EXPANDED
            return _Layout.COMPACT
        # 5. Automatic: expand while working, collapse after a result.
        key = self._key
        if key in _COMPLETED and self._completed_preview_expired:
            return _Layout.COMPACT
        if key in _EXPANDED_BY_DEFAULT:
            return _Layout.EXPANDED
        return _Layout.COMPACT

    def _apply_layout(self, layout: _Layout) -> None:
        """Resize the window to ``layout``, animating when visible."""
        if layout is self._layout:
            return
        self._layout = layout

        animate = self.isVisible()
        self._fade_animation.stop()
        self._content_opacity = 0.0 if animate else 1.0
        self._place(self._target_geometry(layout), animate=animate)
        if animate:
            self._fade_animation.start()
        self._place_hit_targets()

    def _collapse_completed_preview(self) -> None:
        # Only collapse if the pill still shows the completed result that
        # started the timer; a newer state may have replaced it.
        if self._key not in _COMPLETED:
            return
        self._completed_preview_expired = True
        self._expanded_override = None
        self._refresh()

    def _update_accessibility(self) -> None:
        """Keep screen-reader text and the tooltip in sync with the pill."""
        self.setAccessibleName(f"{self.assistant_name} — {self.state_label}")
        context = (self.context_title, self.context_detail)
        self.setAccessibleDescription(" ".join(filter(None, context)))
        
        if self._key in _STOPPABLE:
            tip = "Click to stop"
        elif self._key in _ATTENTION | _COMPLETED:
            tip = "Click to open the chat"
        else:
            tip = "Drag to move • Right-click for options"
        self.setToolTip(tip)

    # -- Positioning and docking -------------------------------------------

    def _screen_area(self, rect: QRect) -> QRect | None:
        """Available area of the screen ``rect`` is on (minus taskbars)."""
        screen = (
            QApplication.screenAt(rect.center())
            or self.screen()
            or QApplication.primaryScreen()
        )
        return screen.availableGeometry() if screen is not None else None

    def _target_geometry(self, layout: _Layout) -> QRect:
        """Geometry for ``layout``, derived from the user's anchor."""
        anchor = self._anchor or self.geometry()
        size = _LAYOUT_SIZES[layout]
        area = self._screen_area(anchor)
        if area is None:
            return QRect(anchor.x(), anchor.y(), *size)
        return _resized_from_anchor(anchor, size, area)

    def _place(self, rect: QRect, *, animate: bool) -> None:
        """Move and resize the window ourselves, not as a user move."""
        self._expected_geometry = QRect(rect)
        self._resize_animation.stop()
        if animate and self.isVisible():
            self._resize_animation.setStartValue(self.geometry())
            self._resize_animation.setEndValue(rect)
            self._resize_animation.start()
        else:
            self.setGeometry(rect)

    def _finish_placement(self) -> None:
        """Jump an in-flight resize to its end, e.g. before a drag."""
        running = QAbstractAnimation.State.Running
        if self._resize_animation.state() == running:
            self._resize_animation.stop()
            self.setGeometry(self._expected_geometry)

    def _adopt_position(self, rect: QRect, *, animate: bool) -> None:
        """Snap ``rect`` to nearby screen edges and make it the anchor."""
        area = self._screen_area(rect)
        if area is not None:
            rect = _snap_to_edges(rect, area)
        self._anchor = QRect(rect)
        if rect != self.geometry():
            self._place(rect, animate=animate)
        else:
            self._expected_geometry = QRect(rect)

    def _on_move_settled(self) -> None:
        """Treat a finished user move as the new docked position."""
        # A manual (non-system) drag is still in progress; wait for it.
        if self._drag_origin is not None:
            self._settle_timer.start()
            return
        # Our own resize or snap, give or take a pixel of window-manager
        # rounding, is not a user move.
        expected = self._expected_geometry
        drift = (self.pos() - expected.topLeft()).manhattanLength()
        if self.size() == expected.size() and drift <= 2:
            return
        self._adopt_position(self.geometry(), animate=True)
        self.position_changed.emit(self.anchor_position())

    # -- Animation ---------------------------------------------------------

    def _set_content_opacity(self, value: float) -> None:
        self._content_opacity = float(value)
        self.update()

    def _reset_levels(self) -> None:
        self.levels = deque([0.0] * BAR_COUNT, maxlen=BAR_COUNT)
        self._shown_levels = [0.0] * BAR_COUNT

    def _levels_settled(self) -> bool:
        """True once the drawn bars have caught up with the targets."""
        return all(
            abs(shown - target) < 0.005
            for shown, target in zip(self._shown_levels, self.levels)
        )

    def _needs_ticking(self) -> bool:
        """True while something on screen is still moving."""
        if not self.isVisible():
            return False
        if self._key in _PULSING:
            return True
        return self.audio_source is not None and not self._levels_settled()

    def _sync_ticker(self) -> None:
        """Start or stop the frame timer to match ``_needs_ticking``."""
        if not self._needs_ticking():
            self._ticker.stop()
        elif not self._ticker.isActive():
            self._ticker.start()

    def _tick(self) -> None:
        """Advance one animation frame."""
        # Ease each bar part of the way toward its target for smooth motion.
        for index, target in enumerate(self.levels):
            shown = self._shown_levels[index]
            self._shown_levels[index] += (target - shown) * _LEVEL_EASING
        self.update()
        if not self._needs_ticking():
            self._ticker.stop()

    # -- Hit targets -------------------------------------------------------
    # Transparent child buttons give real, accessible click targets over
    # painted shapes without drawing any button chrome of their own.

    def _make_hit_target(self, name: str) -> QPushButton:
        button = QPushButton(self)
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setFlat(True)
        button.setStyleSheet("border: none; background: transparent;")
        button.installEventFilter(self)  # Repaint hover feedback.
        button.pressed.connect(self.update)  # Repaint pressed feedback.
        button.released.connect(self.update)
        return button

    def _place_hit_targets(self) -> None:
        """Keep the hit targets over the disc and dots in every layout."""
        height = self.height()

        # UI element: push-to-talk target, centred on the state disc.
        mic = 36 if self._layout is _Layout.COMPACT else 34
        self.mic_button.setGeometry(
            _ICON_X - mic // 2, (height - mic) // 2, mic, mic
        )

        # UI element: menu target, covering the dots at the right edge.
        self.more_button.setGeometry(
            self.width() - _MENU_WIDTH, (height - 34) // 2, _MENU_WIDTH - 2, 34
        )

    def _emit_menu_requested(self) -> None:
        # Open the menu just below the dots.
        anchor = QPoint(self.width() - 28, self.height())
        self.menu_requested.emit(self.mapToGlobal(anchor))

    # -- Qt event handlers -------------------------------------------------

    def eventFilter(  # noqa: N802 - Qt override
        self, watched: QObject, event: QEvent
    ) -> bool:
        # Hovering a hit target changes how the pill is painted.
        if event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self.update()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        self._place_hit_targets()
        super().resizeEvent(event)

    def moveEvent(self, event: QMoveEvent) -> None:  # noqa: N802
        super().moveEvent(event)
        # Every move restarts the settle timer; once the window rests,
        # _on_move_settled decides whether the user moved it.
        if self.isVisible():
            self._settle_timer.start()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        # Without a restored position, wherever the window first appears
        # becomes the anchor.
        if self._anchor is None:
            self._anchor = self.geometry()
            self._expected_geometry = self.geometry()
        self._sync_ticker()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        self._ticker.stop()  # No point animating an invisible window.
        super().hideEvent(event)

    def contextMenuEvent(  # noqa: N802 - Qt override
        self, event: QContextMenuEvent
    ) -> None:
        # Right-click anywhere on the pill opens the same menu as the dots.
        self.menu_requested.emit(event.globalPos())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position().toPoint()
            self._dragged = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        left_held = event.buttons() & Qt.MouseButton.LeftButton
        if self._drag_origin is None or not left_held:
            return

        if not self._dragged:
            # Ignore small jitters so a click is not mistaken for a drag.
            travelled = event.position().toPoint() - self._drag_origin
            if travelled.manhattanLength() < QApplication.startDragDistance():
                return
            self._dragged = True
            # Don't fight a resize animation that is still running.
            self._finish_placement()
            # Prefer a compositor-managed move; it is required on Wayland.
            handle = self.windowHandle()
            if handle is not None and handle.startSystemMove():
                self._drag_origin = None
                return
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

        # Fallback: move the window ourselves, following the cursor.
        self.move(event.globalPosition().toPoint() - self._drag_origin)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        # A click without a drag stops the current reply or task; any other
        # click is reported so the app can, for example, open the chat.
        clicked = self._drag_origin is not None and not self._dragged
        if clicked:
            if self._key in _STOPPABLE:
                self.stop_requested.emit()
            else:
                self.activated.emit()
                
        self._drag_origin = None
        self._dragged = False
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

    # -- Painting ----------------------------------------------------------
    # One solid rounded background, then identity, waveform, context and the
    # menu dots. There are deliberately no gradients.

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.setRenderHints(
                QPainter.RenderHint.Antialiasing
                | QPainter.RenderHint.TextAntialiasing
            )
            accent = self._accent()

            # The background, state disc and menu dots appear in every
            # layout, so they are drawn at full opacity. Only the
            # layout-specific contents fade in after a resize.
            self._paint_background(painter, accent)
            self._paint_state_icon(painter, accent)

            painter.setOpacity(self._content_opacity)
            if self._layout is _Layout.COMPACT:
                self._paint_compact(painter, accent)
            else:
                self._paint_expanded(painter, accent)
            painter.setOpacity(1.0)

            self._paint_menu(painter)
        finally:
            painter.end()

    def _accent(self) -> QColor:
        """Current accent colour, pulsing for states that need noticing."""
        key = self._key
        color = QColor(_ACCENTS.get(key, DIM))
        if key in _PULSING:
            wave = sin(monotonic() * _PULSE_SPEED)
            color.setAlphaF(_PULSE_CENTER + _PULSE_DEPTH * wave)
        return color

    def _paint_background(self, painter: QPainter, accent: QColor) -> None:
        # UI element: the pill itself, a solid rounded rectangle with a
        # fine border. The border takes the accent colour in attention mode.
        # Inset by half a pixel so the 1 px border lands on whole pixels.
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = min(rect.height() / 2.0, _MAX_CORNER_RADIUS)
        border = QColor(BORDER)
        if self._layout is _Layout.ATTENTION:
            border = QColor(accent)
            border.setAlphaF(0.6)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(QColor(BACKGROUND))
        painter.drawRoundedRect(rect, radius, radius)

    def _paint_state_icon(self, painter: QPainter, accent: QColor) -> None:
        # UI element: the coloured state disc on the left edge, with a glyph
        # for the current state. It doubles as the push-to-talk button.
        compact = self._layout is _Layout.COMPACT
        radius = _ICON_RADIUS_COMPACT if compact else _ICON_RADIUS
        if self.mic_button.isDown():
            radius -= 1.0  # Shrink slightly while held, like a press.

        painter.save()
        painter.translate(_ICON_X, self.height() / 2.0)
        painter.setPen(Qt.PenStyle.NoPen)

        # UI element: soft halo around the disc while it is hovered.
        if self.mic_button.underMouse():
            halo = QColor(accent)
            halo.setAlphaF(0.22)
            painter.setBrush(halo)
            painter.drawEllipse(QPointF(), radius + 3.0, radius + 3.0)

        # UI element: the solid disc.
        painter.setBrush(accent)
        painter.drawEllipse(QPointF(), radius, radius)

        # UI element: the state glyph, scaled to match the disc size.
        painter.scale(radius / _GLYPH_UNIT, radius / _GLYPH_UNIT)
        glyph = _state_glyph(self._key, self.attention_required)
        glyph(painter, QColor(ICON_INK))
        painter.restore()

    def _paint_compact(self, painter: QPainter, accent: QColor) -> None:
        center_y = self.height() / 2.0

        # UI element: miniature waveform beside the disc. It shows live
        # levels during audio and a quiet static pattern otherwise.
        self._paint_waveform(
            painter,
            accent,
            x=_COMPACT_WAVE_X,
            center_y=center_y,
            max_height=14.0,
            stride=3.8,
        )

        width = self.width() - _COMPACT_TEXT_X - _MENU_WIDTH

        # UI element: assistant name, top line of the compact text block.
        painter.setFont(_font(12, QFont.Weight.DemiBold))
        painter.setPen(QColor(TEXT_PRIMARY))
        _draw_elided(
            painter, self.assistant_name, _COMPACT_TEXT_X, center_y - 3, width
        )

        # UI element: state label in the accent colour, under the name.
        painter.setFont(_font(11, QFont.Weight.Medium))
        painter.setPen(accent)
        _draw_elided(
            painter, self.state_label, _COMPACT_TEXT_X, center_y + 11, width
        )

    def _paint_expanded(self, painter: QPainter, accent: QColor) -> None:
        center_y = self.height() / 2.0

        # UI element: assistant name, small and muted, at the top of the
        # identity block.
        painter.setFont(_font(10, QFont.Weight.Medium))
        painter.setPen(QColor(TEXT_SECONDARY))
        _draw_elided(
            painter,
            self.assistant_name,
            _IDENTITY_X,
            center_y - 11,
            _IDENTITY_WIDTH,
        )

        # UI element: state label, the strongest text in the identity block.
        # Long labels step down a size so they stay on one line rather than
        # being elided.
        painter.setFont(
            _fitting_font(
                self.state_label,
                (14, 13, 12),
                _IDENTITY_WIDTH,
                QFont.Weight.DemiBold,
            )
        )
        painter.setPen(accent)
        _draw_elided(
            painter,
            self.state_label,
            _IDENTITY_X,
            center_y + 5,
            _IDENTITY_WIDTH,
        )

        # UI element: live waveform under the state label, shown only while
        # the microphone is recording or the assistant is speaking.
        if self.audio_source is not None:
            self._paint_waveform(
                painter,
                accent,
                x=_IDENTITY_X,
                center_y=center_y + 21,
                max_height=11.0,
                stride=4.0,
            )

        self._paint_divider(painter)
        self._paint_context(painter, accent)

    def _paint_waveform(
        self,
        painter: QPainter,
        accent: QColor,
        *,
        x: float,
        center_y: float,
        max_height: float,
        stride: float,
    ) -> None:
        # UI element: row of small rounded bars, vertically centred on
        # ``center_y``. Live bars follow audio levels; otherwise a fixed,
        # dimmer pattern acts as a quiet signature.
        live = self.audio_source is not None
        color = QColor(accent)
        if not live:
            color.setAlphaF(color.alphaF() * _STATIC_WAVE_OPACITY)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)

        corner = _BAR_WIDTH / 2.0  # Fully rounded bar ends.
        for index in range(BAR_COUNT):
            if live:
                height = 1.8 + max_height * self._shown_levels[index]
            else:
                share = IDLE_WAVEFORM[index] / _IDLE_PEAK
                height = share * max_height * _STATIC_WAVE_SCALE
            height = max(2.0, height)  # Silent bars stay visible as dots.
            bar = QRectF(
                x + index * stride,
                center_y - height / 2.0,
                _BAR_WIDTH,
                height,
            )
            painter.drawRoundedRect(bar, corner, corner)

    def _paint_divider(self, painter: QPainter) -> None:
        # UI element: thin vertical line between the identity block and the
        # context preview, inset from the top and bottom edges.
        inset = self.height() * 0.24
        x = _DIVIDER_X + 0.5  # Half-pixel offset for a crisp 1 px line.
        painter.setPen(QPen(QColor(BORDER), 1.0))
        painter.drawLine(
            QPointF(x, inset), QPointF(x, self.height() - inset)
        )

    def _paint_context(self, painter: QPainter, accent: QColor) -> None:
        # UI element: right-hand context preview -- optional activity icon,
        # a one-line title and wrapped detail text, centred as one block.
        title_font = _font(12, QFont.Weight.DemiBold)
        detail_font = _font(10, QFont.Weight.Normal)
        title_metrics = QFontMetrics(title_font)
        detail_metrics = QFontMetrics(detail_font)

        # Indent all text when an icon is shown, so the icon hangs at left.
        x = float(_CONTEXT_X)
        if self.activity_icon:
            x += _ACTIVITY_ICON_SPACE
        width = max(40, self.width() - _CONTEXT_RIGHT_PAD - int(x))
        max_lines = 3 if self._layout is _Layout.ATTENTION else 2
        lines = _wrap_text(
            self.context_detail, detail_metrics, width, max_lines=max_lines
        )

        # Measure the whole block first so it can be centred vertically.
        block = title_metrics.height()
        if lines:
            block += _DETAIL_GAP + len(lines) * detail_metrics.lineSpacing()
        top = (self.height() - block) / 2.0
        baseline = top + title_metrics.ascent()

        # UI element: tool-category icon, aligned with the title's capitals.
        if self.activity_icon:
            icon_center = QPointF(
                _CONTEXT_X + 6, baseline - title_metrics.capHeight() / 2.0
            )
            _draw_activity_icon(
                painter, self.activity_icon, icon_center, accent
            )

        # UI element: context title, e.g. "Searching the web".
        painter.setFont(title_font)
        painter.setPen(QColor(TEXT_PRIMARY))
        title = self.context_title or self.state_label
        _draw_elided(painter, title, x, baseline, width)

        # UI element: muted detail text under the title.
        painter.setFont(detail_font)
        painter.setPen(QColor(TEXT_SECONDARY))
        baseline = top + title_metrics.height() + _DETAIL_GAP
        baseline += detail_metrics.ascent()
        for line in lines:
            painter.drawText(QPointF(x, baseline), line)
            baseline += detail_metrics.lineSpacing()

    def _paint_menu(self, painter: QPainter) -> None:
        # UI element: three small dots at the far-right edge that open the
        # assistant menu; they brighten and gain a soft backdrop on hover.
        hovered = self.more_button.underMouse()
        center = QPointF(self.width() - 16.0, self.height() / 2.0)
        painter.setPen(Qt.PenStyle.NoPen)

        # UI element: circular hover backdrop behind the dots.
        if hovered:
            backdrop = QColor(TEXT_PRIMARY)
            backdrop.setAlphaF(0.08)
            painter.setBrush(backdrop)
            painter.drawEllipse(center, 12.0, 12.0)

        # UI element: the dots themselves.
        painter.setBrush(QColor(TEXT_PRIMARY if hovered else DIM))
        for dx in (-6.0, 0.0, 6.0):
            painter.drawEllipse(center + QPointF(dx, 0.0), 1.5, 1.5)

"""Shared desktop colours, type and styles."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMenu

from agent_assistant.interfaces.output import AssistantState as State

WINDOW = "#171819"  # Chat window background.
BACKGROUND = "#202326"  # "#202a32"  # Overlay, menus and chat panels.
RAISED = "#2a3640"  # Buttons and pickers.
HOVER = "#33414c"  # Hovered control or menu item.
PRESSED = "#3b4b57"  # Pressed or toggled-on control.
BORDER = "#48535b"  # Overlay outline, menu border and separators.
BORDER_SUBTLE = "#313d46"  # Quiet outlines inside the chat window.
SELECTION = "#355572"  # Selected text.
CORNER_RADIUS = 14  # Chat composer and floating overlay.

TEXT_PRIMARY = "#f0f0eb"
TEXT_SECONDARY = "#b4c0c5"
TEXT_DISABLED = "#6f7b83"
ICON_INK = "#18242b"  # Text and glyphs drawn on a coloured fill.

PERSONA_COLORS = {
    "jarvis": "#8ed6ff",
    "iris": "#ccb4ff",
    "metis": "#76edc1",
    "aegis": "#ffc16b",
}
AMBER = "#ffc66e"
ERROR = "#ff917e"
DIM = "#acbace"

# Keep warnings and inactive states distinct from the persona accent.
STATE_COLORS = {
    State.SWITCHING: DIM,
    State.STOPPING: DIM,
    State.MUTED: DIM,
    State.ERROR: ERROR,
    State.NEEDS_INPUT: AMBER,
    State.AWAITING_CONFIRMATION: AMBER,
}

_LABELS = {
    State.TRANSCRIBING: "Processing",
    State.REPLYING: "Responding",
}


def state_label(state: State) -> str:
    """Short status shared by the overlay and the chat header."""
    return _LABELS.get(state, state.value)


FONT_FAMILIES = ("Inter", "Roboto", "Segoe UI", "Noto Sans")
FONT_CSS = ", ".join(f'"{name}"' for name in FONT_FAMILIES)

MENU_STYLE = f"""
QMenu {{
    background: {BACKGROUND};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 6px;
    font-family: {FONT_CSS};
    font-size: 13px;
}}
QMenu::item {{
    padding: 7px 22px 7px 28px;
    border-radius: 7px;
}}
QMenu::item:selected {{
    background: {HOVER};
}}
QMenu::item:disabled {{
    color: {TEXT_DISABLED};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 5px 10px;
}}
"""


def style_menu(menu: QMenu) -> None:
    """Apply the shared look to ``menu`` and every submenu it contains.

    Call this after the menu is built and before it is shown. Submenus
    inherit the style sheet from their parent, but not the translucent
    background, which is what lets the rounded corners show cleanly.
    """
    for widget in (menu, *menu.findChildren(QMenu)):
        widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    menu.setStyleSheet(MENU_STYLE)


# Buttons take a "role" property: primary (persona accent), stop (red outline)
# or quiet (no fill until hovered, for header actions).
def chat_style(accent: str) -> str:
    """Build the stylesheet once per persona switch, never on animation frames."""
    hover = QColor(accent).lighter(112).name()
    return f"""
QWidget {{
    background: {WINDOW};
    color: {TEXT_PRIMARY};
    font-family: {FONT_CSS};
    font-size: 14px;
}}
QLabel, QCheckBox {{
    background: transparent;
}}
QLabel#name {{
    font-size: 19px;
    font-weight: 600;
}}
QLabel#model {{
    font-size: 13px;
    color: {TEXT_SECONDARY};
}}
QLabel#status {{
    font-size: 13px;
}}
QLabel#section {{
    color: {accent};
    font-size: 15px;
    font-weight: 600;
}}
QToolButton {{
    background: transparent;
    border: none;
    color: {TEXT_SECONDARY};
    padding: 2px 0;
}}
QToolButton:hover, QToolButton:focus, QToolButton:checked {{
    color: {accent};
}}
QSlider:horizontal {{
    background: transparent;
    min-height: 22px;
}}
QSlider::groove:horizontal {{
    background: {BORDER};
    height: 5px;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {accent};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    width: 15px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:focus, QSlider::handle:horizontal:hover {{
    background: {hover};
}}

QPushButton, QComboBox, QLineEdit, QSpinBox {{
    background: {RAISED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
    padding: 7px 13px;
}}
QPushButton:hover, QComboBox:hover {{
    background: {HOVER};
}}
QPushButton:pressed, QPushButton:checked {{
    background: {PRESSED};
}}
QPushButton:disabled, QComboBox:disabled {{
    color: {TEXT_DISABLED};
    background: {BACKGROUND};
}}
QPushButton#mic {{
    padding: 3px;
}}
QPushButton#mic:checked {{
    border-color: {accent};
}}
QCheckBox:disabled {{
    color: {TEXT_DISABLED};
}}
QPushButton[role="primary"] {{
    background: {accent};
    color: {ICON_INK};
    border: none;
    font-weight: 600;
}}
QPushButton[role="primary"]:hover {{
    background: {hover};
}}
QPushButton[role="primary"]:disabled {{
    background: {RAISED};
    color: {TEXT_DISABLED};
}}
QPushButton[role="stop"] {{
    color: {ERROR};
    border-color: {ERROR};
    font-weight: 600;
}}
QPushButton[role="stop"]:disabled {{
    color: {TEXT_DISABLED};
    border-color: {BORDER_SUBTLE};
}}
QPushButton[role="quiet"] {{
    background: transparent;
    border-color: transparent;
    color: {TEXT_SECONDARY};
}}
QPushButton[role="quiet"]:hover {{
    background: {RAISED};
    color: {TEXT_PRIMARY};
}}
QPushButton[role="quiet"]:checked {{
    background: {RAISED};
    color: {TEXT_PRIMARY};
}}
QComboBox QAbstractItemView {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    selection-background-color: {HOVER};
    outline: none;
}}

QFrame#settings, QFrame#composer {{
    background: {BACKGROUND};
    border: 1px solid {BORDER_SUBTLE};
}}
QFrame#settings {{
    border-radius: 12px;
}}
QFrame#composer {{
    border-radius: {CORNER_RADIUS}px;
}}
QTextEdit#entry {{
    background: transparent;
    border: none;
    font-size: 15px;
    padding: 2px;
}}
QTextEdit {{
    background: transparent;
    border: none;
    selection-background-color: {SELECTION};
}}

QCheckBox {{
    color: {TEXT_SECONDARY};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {BORDER};
    border-radius: 5px;
    background: {RAISED};
}}
QCheckBox::indicator:checked {{
    background: {accent};
    border-color: {accent};
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {RAISED};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QToolTip {{
    color: {TEXT_PRIMARY};
    background: {BACKGROUND};
    border: 1px solid {BORDER};
}}
"""

"""Shared look for every window: colours, fonts and style sheets.

The overlay, the chat window and the menus all import from here, so a
colour changes in one place and the app keeps looking like one thing.

Surfaces go from dark to light: the window, then panels (the same colour
as the overlay pill), then raised controls such as buttons.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

WINDOW = "#182027"  # Chat window background.
BACKGROUND = "#202a32"  # Overlay pill, menus and chat panels.
RAISED = "#2a3640"  # Buttons and pickers.
HOVER = "#33414c"  # Hovered control or menu item.
PRESSED = "#3b4b57"  # Pressed or toggled-on control.
BORDER = "#48535b"  # Pill outline, menu border and separators.
BORDER_SUBTLE = "#313d46"  # Quiet outlines inside the chat window.
SELECTION = "#355572"  # Selected text.

TEXT_PRIMARY = "#f0f0eb"
TEXT_SECONDARY = "#b4c0c5"
TEXT_DISABLED = "#6f7b83"
ICON_INK = "#18242b"  # Text and glyphs drawn on a mint or coloured fill.

MINT = "#76edc1"
MINT_HOVER = "#a4ffdf"
AMBER = "#ffc66e"
ERROR = "#ff917e"
DIM = "#acbace"

# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------

# Preferred fonts, in order; Qt falls back to the next one if missing.
FONT_FAMILIES = ("Inter", "Roboto", "Segoe UI", "Noto Sans")
FONT_CSS = ", ".join(f'"{name}"' for name in FONT_FAMILIES)

# ---------------------------------------------------------------------------
# Context menu
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Chat window
# ---------------------------------------------------------------------------

# Buttons take a "role" property: primary (mint, Send), stop (red outline)
# or quiet (no fill until hovered, for header actions).
CHAT_STYLE = f"""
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
QLabel#status {{
    font-size: 13px;
}}
QLabel#field {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}

QPushButton, QComboBox {{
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
QPushButton[role="primary"] {{
    background: {MINT};
    color: {ICON_INK};
    border: none;
    font-weight: 600;
}}
QPushButton[role="primary"]:hover {{
    background: {MINT_HOVER};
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
    border-radius: 14px;
}}
QLineEdit {{
    background: transparent;
    border: none;
    font-size: 15px;
    padding: 6px;
}}
QTextEdit {{
    background: transparent;
    border: none;
    selection-background-color: {SELECTION};
}}

QCheckBox {{
    color: {TEXT_SECONDARY};
    spacing: 8px;
    padding-bottom: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {BORDER};
    border-radius: 5px;
    background: {RAISED};
}}
QCheckBox::indicator:checked {{
    background: {MINT};
    border-color: {MINT};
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
"""Desktop chat widgets. The controller owns the session and all actions."""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.overlay import COLORS, DIM, MINT

STYLE = """
QWidget { background: #10151c; color: #edf2fa; font: 14px "Sans Serif"; }
QPushButton, QComboBox {
    background: #202936; border: 1px solid #303c4b; border-radius: 9px;
    padding: 8px 13px;
}
QPushButton:hover, QComboBox:hover {background: #2a3848;}
QPushButton:pressed {background: #385467;}
QPushButton#primary {background: #76edc1; color: #0e231e; font-weight: bold;}
QPushButton#primary:hover {background: #a4ffdf;}
QPushButton:disabled, QComboBox:disabled, QPushButton#primary:disabled {
    color: #8393a6; background: #19212c;
}
QLabel#title {font-size: 19px; font-weight: bold;}
QLabel#status {font-size: 13px;}
QFrame#composer, QLineEdit {background: #1b2430; border: none;}
QFrame#composer {border: 1px solid #334052; border-radius: 14px;}
QLineEdit {font-size: 15px; padding: 6px;}
QTextEdit {border: none; font-size: 16px; selection-background-color: #355572;}
QCheckBox {color: #bbc9d8; spacing: 8px;}
QCheckBox::indicator {width: 14px; height: 14px; border: 1px solid #526478; border-radius: 5px;}
QCheckBox::indicator:checked {background: #76edc1; border-color: #76edc1;}
QToolTip {color: white; background: #202936;}
"""


class ChatWindow(QWidget):
    """Display streamed content as plain text, including untrusted model output."""

    cancel_hold = Signal()

    def __init__(self, models: list[str]) -> None:
        super().__init__()
        self.setWindowTitle("Agent Assistant")
        self.setStyleSheet(STYLE)
        self.resize(790, 585)
        self.setMinimumSize(640, 380)
        column = QVBoxLayout(self)
        column.setContentsMargins(25, 22, 25, 22)
        column.setSpacing(16)
        top = QHBoxLayout()
        title = QLabel("Agent Assistant")
        title.setObjectName("title")
        top.addWidget(title)
        top.addSpacing(10)
        self.status = QLabel()
        self.status.setObjectName("status")
        top.addWidget(self.status)
        top.addStretch()
        self.overlay = QPushButton("Open overlay")
        self.clear = QPushButton("New chat")
        top.addWidget(self.overlay)
        top.addWidget(self.clear)
        column.addLayout(top)
        controls = QHBoxLayout()
        self.persona = QComboBox()
        for key, profile in PERSONAS.items():
            self.persona.addItem(profile.name, key)
        self.model = QComboBox()
        self.model.addItems(models)
        self.model.setPlaceholderText("Choose model")
        self.model.setMinimumWidth(140)
        self.model.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode = QComboBox()
        self.mode.addItems(["Manual", "Wake word", "Live"])
        for widget, label in (
            (self.persona, "Persona"),
            (self.model, "Ollama model"),
            (self.mode, "Microphone mode"),
        ):
            widget.setAccessibleName(label)
            widget.setToolTip(label)
            controls.addWidget(widget, int(widget is self.model))
        self.speech = QCheckBox("Speak replies")
        controls.addSpacing(6)
        controls.addWidget(self.speech)
        column.addLayout(controls)
        self.history = QTextEdit()
        self.history.setReadOnly(True)
        self.history.setAccessibleName("Conversation")
        self.history.setPlaceholderText("Start a conversation, or try /calc (12 + 8) * 3 or /time")
        column.addWidget(self.history)
        composer = QFrame()
        composer.setObjectName("composer")
        row = QHBoxLayout(composer)
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Message your assistant")
        self.entry.setAccessibleName("Message")
        self.mic = QPushButton("Hold to talk")
        self.mic.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stop = QPushButton("Stop")
        self.send = QPushButton("Send")
        self.send.setObjectName("primary")
        row.addWidget(self.entry, 1)
        for button in (self.mic, self.stop, self.send):
            row.addWidget(button)
        column.addWidget(composer)
        self.entry.setFocus()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.cancel_hold.emit()
        super().changeEvent(event)

    def display(self, state: State) -> None:
        self.status.setText(f"●  {state.value}")
        self.status.setStyleSheet(f"color: {COLORS.get(state, DIM)};")
        self.mic.setText("Release to send" if self.mic.isDown() else "Hold to talk")

    def append(self, text: str, *, label: str = "", error: bool = False) -> None:
        scroll = self.history.verticalScrollBar()
        follow = scroll.value() >= scroll.maximum() - 3
        cursor = self.history.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        fmt = QTextCharFormat()
        if label:
            fmt.setForeground(QColor(MINT if label != "You" else DIM))
            fmt.setFontWeight(QFont.Weight.Bold)
            fmt.setFontPointSize(10)
            prefix = "" if self.history.document().isEmpty() else "\n\n"
            cursor.insertText(prefix + label.upper() + "\n", fmt)
        body = QTextCharFormat()
        body.setForeground(QColor(COLORS[State.ERROR] if error else "#eef4fb"))
        cursor.insertText(text, body)
        if follow:
            scroll.setValue(scroll.maximum())

"""The chat window: the full view of the conversation.

The controller owns the session and every action; this module only lays
out widgets and renders text. Model output is untrusted, so it is always
inserted as plain text, never as HTML or Markdown.

Layout, top to bottom::

    Mira                              Settings   New chat   Overlay
    ●  Ready
    [ Persona ▾ ] [ Model ▾ ] [ Microphone ▾ ]  ☐ Speak replies   (hidden)
    conversation ...
    ( Message Mira                        Hold to talk  [ Send ] )
"""

from __future__ import annotations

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
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.output import AssistantState as AssistantState
from agent_assistant.interfaces.overlay import STATE_COLORS, state_label
from agent_assistant.interfaces.theme import (
    CHAT_STYLE,
    DIM,
    ERROR,
    FONT_FAMILIES,
    MINT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

# One name per microphone mode, used here and in the overlay menu. The
# order matches the app's mode index: mute, wake word, live.
MODE_LABELS = ("Push to talk", "Wake word", "Always listening")

_WAIT_TIP = "Available when the current reply finishes"

# Vertical rhythm of the conversation, in pixels.
_TURN_GAP = 18  # Above each new speaker.
_BODY_GAP = 4  # Between a speaker's name and their message.
_NOTE_GAP = 8  # Around quiet notes such as tool use.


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


def _char_format(
    color: str, pixel_size: int, *, bold: bool = False, italic: bool = False
) -> QTextCharFormat:
    """Text style for one run of conversation text."""
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPixelSize(pixel_size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    font.setItalic(italic)
    fmt = QTextCharFormat()
    fmt.setFont(font)
    fmt.setForeground(QColor(color))
    return fmt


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
        self._last_block = ""  # "body" or "note": what ends the log.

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
        column.addWidget(self.settings_panel)
        self.history = self._build_history()
        column.addWidget(self.history, 1)
        column.addWidget(self._build_composer())

        self._sync_action()
        self.entry.setFocus()

    # -- Layout ------------------------------------------------------------

    def _build_header(self) -> QHBoxLayout:
        # UI element: header -- assistant name and live status on the left,
        # window actions on the right.
        header = QHBoxLayout()
        identity = QVBoxLayout()
        identity.setSpacing(2)

        # UI element: assistant name, the window's title.
        self.name = QLabel("Assistant")
        self.name.setObjectName("name")

        # UI element: status line, e.g. "●  Thinking", in the state colour.
        self.status = QLabel()
        self.status.setObjectName("status")

        identity.addWidget(self.name)
        identity.addWidget(self.status)
        header.addLayout(identity)
        header.addStretch()

        # UI element: toggle for the settings panel.
        self.settings_button = _button("Settings", role="quiet")
        self.settings_button.setCheckable(True)
        self.settings_button.toggled.connect(self.show_settings)

        # UI element: start over with an empty conversation.
        self.clear = _button("New chat", role="quiet")

        # UI element: hide this window and show the overlay pill instead.
        self.overlay = _button("Overlay", role="quiet")
        self.overlay.setToolTip("Switch to the floating overlay")

        for button in (self.settings_button, self.clear, self.overlay):
            header.addWidget(button)
        return header

    def _build_settings(self, models: list[str]) -> QFrame:
        # UI element: settings panel, hidden until "Settings" is pressed.
        panel = QFrame()
        panel.setObjectName("settings")
        row = QHBoxLayout(panel)
        row.setContentsMargins(14, 10, 14, 12)
        row.setSpacing(12)

        # UI element: persona picker.
        self.persona = QComboBox()
        for key, profile in PERSONAS.items():
            self.persona.addItem(profile.name, key)

        # UI element: chat model picker, listing models installed in Ollama.
        self.model = QComboBox()
        self.model.addItems(models)
        self.model.setPlaceholderText("Choose a model")
        self.model.setMinimumWidth(150)
        self.model.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )

        # UI element: microphone mode picker.
        self.mode = QComboBox()
        self.mode.addItems(MODE_LABELS)

        row.addLayout(_field("Persona", self.persona))
        row.addLayout(_field("Model", self.model), 1)
        row.addLayout(_field("Microphone", self.mode))

        # UI element: read replies aloud.
        self.speech = QCheckBox("Speak replies")
        row.addWidget(self.speech, 0, Qt.AlignmentFlag.AlignBottom)
        return panel

    def _build_history(self) -> QTextEdit:
        # UI element: the conversation log, read-only plain text.
        history = QTextEdit()
        history.setReadOnly(True)
        history.setAccessibleName("Conversation")
        history.setPlaceholderText(
            "Ask me anything. Try /calc (12 + 8) * 3 or /time."
        )
        return history

    def _build_composer(self) -> QFrame:
        # UI element: composer -- message box, push-to-talk and Send/Stop.
        composer = QFrame()
        composer.setObjectName("composer")
        row = QHBoxLayout(composer)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(6)

        # UI element: message box. Enter sends.
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Message your assistant")
        self.entry.setAccessibleName("Message")
        self.entry.returnPressed.connect(self._on_return)
        self.entry.textChanged.connect(lambda _text: self._sync_action())

        # UI element: push-to-talk button, held down while speaking.
        self.mic = _button("Hold to talk")
        self.mic.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # UI element: the one action button -- Send when idle, Stop while
        # a reply runs, so there is never a dead button on screen.
        self.action = _button("Send", role="primary")
        self.action.setMinimumWidth(76)
        self.action.clicked.connect(self._on_action)

        row.addWidget(self.entry, 1)
        row.addWidget(self.mic)
        row.addWidget(self.action)
        return composer

    # -- Public API --------------------------------------------------------

    def set_assistant_name(self, name: str) -> None:
        """Show the persona's name in the header, title and message box."""
        self.name.setText(name)
        self.setWindowTitle(name)
        self.entry.setPlaceholderText(f"Message {name}")

    def display(self, state: AssistantState) -> None:
        """Show ``state`` in the header's status line."""
        self.status.setText(f"●  {state_label(state)}")
        self.status.setStyleSheet(f"color: {STATE_COLORS.get(state, DIM)};")
        held = self.mic.isDown()
        self.mic.setText("Release to send" if held else "Hold to talk")

    def set_activity(
        self, *, busy: bool, switching: bool, recording: bool
    ) -> None:
        """Lock what can't change mid-turn and flip Send to Stop."""
        for widget in (self.clear, self.model, self.persona):
            widget.setEnabled(not busy)
            widget.setToolTip(_WAIT_TIP if busy else "")
        for widget in (self.mic, self.speech):
            widget.setEnabled(not switching)
        self.mode.setEnabled(not recording and not switching)

        # A model switch can't be stopped, so Stop is greyed out then.
        if (busy, not switching) != (self.busy, self._can_stop):
            self.busy, self._can_stop = busy, not switching
            self._sync_action()

    def show_settings(self, visible: bool) -> None:
        """Open or close the settings panel."""
        self.settings_panel.setVisible(visible)
        self.settings_button.setChecked(visible)

    def append(
        self, text: str, *, label: str = "", error: bool = False
    ) -> None:
        """Add text to the log. A label starts a new turn under that name.

        Without a label, the text continues the current message, which is
        how streamed replies arrive.
        """
        follow = self._at_bottom()
        cursor = self._end_cursor()
        if label:
            # UI element: speaker line -- "You" in grey, the assistant in
            # mint, problems in red.
            if error:
                color = ERROR
            else:
                color = DIM if label == "You" else MINT
            self._new_block(cursor, _TURN_GAP)
            cursor.insertText(label, _char_format(color, 12, bold=True))
            self._new_block(cursor, _BODY_GAP)
            self._last_block = "body"
        elif self._last_block == "note":
            # Text after a tool note resumes the reply in a new paragraph.
            self._new_block(cursor, _NOTE_GAP)
            self._last_block = "body"

        # UI element: message text.
        color = ERROR if error else TEXT_PRIMARY
        cursor.insertText(text, _char_format(color, 15))
        self._follow(follow)

    def note(self, text: str) -> None:
        """Add a quiet one-line note, such as a tool that was used."""
        follow = self._at_bottom()
        cursor = self._end_cursor()
        self._new_block(cursor, _NOTE_GAP)
        # UI element: note line -- small muted italics between messages.
        cursor.insertText(text, self._note_format())
        self._last_block = "note"
        self._follow(follow)

    def extend_note(self, text: str) -> None:
        """Add to the last note, if nothing has been written since."""
        if self._last_block != "note":
            return
        follow = self._at_bottom()
        self._end_cursor().insertText(text, self._note_format())
        self._follow(follow)

    def clear_conversation(self) -> None:
        """Empty the log for a new chat."""
        self.history.clear()
        self._last_block = ""

    # -- Composer behaviour ------------------------------------------------

    def _on_return(self) -> None:
        # Enter only ever sends; stopping is a deliberate click or Esc.
        if not self.busy and self.entry.text().strip():
            self.send_requested.emit()

    def _on_action(self) -> None:
        if self.busy:
            self.stop_requested.emit()
        else:
            self.send_requested.emit()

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

    # -- Conversation helpers ----------------------------------------------

    @staticmethod
    def _note_format() -> QTextCharFormat:
        return _char_format(TEXT_SECONDARY, 13, italic=True)

    def _end_cursor(self) -> QTextCursor:
        # A separate cursor, so the user's own selection is left alone.
        cursor = QTextCursor(self.history.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        return cursor

    def _new_block(self, cursor: QTextCursor, top_margin: int) -> None:
        """Start a paragraph; the very first one gets no top margin."""
        block = QTextBlockFormat()
        if self.history.document().isEmpty():
            cursor.setBlockFormat(block)
        else:
            block.setTopMargin(top_margin)
            cursor.insertBlock(block)

    def _at_bottom(self) -> bool:
        bar = self.history.verticalScrollBar()
        return bar.value() >= bar.maximum() - 3

    def _follow(self, follow: bool) -> None:
        # Keep scrolling with new text only if the user was already at
        # the bottom; never yank them away from something they're reading.
        if follow:
            bar = self.history.verticalScrollBar()
            bar.setValue(bar.maximum())

    # -- Qt event handlers -------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        # Releasing focus mid-recording cancels the hold, so a recording
        # never gets stuck on.
        inactive = not self.isActiveWindow()
        if event.type() == QEvent.Type.ActivationChange and inactive:
            self.cancel_hold.emit()
        super().changeEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        # Closing the chat returns to the overlay instead of quitting.
        if self.quitting:
            event.accept()
            return
        event.ignore()
        self.close_requested.emit()
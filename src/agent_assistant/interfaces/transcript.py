"""Conversation text, source links and streaming assistant replies."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

from PySide6.QtCore import QMimeData, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)
from PySide6.QtWidgets import QTextBrowser

from agent_assistant.interfaces.formatting import format_reply
from agent_assistant.interfaces.theme import DIM, ERROR, FONT_FAMILIES, TEXT_PRIMARY

# Vertical rhythm of the conversation, in pixels.
_TURN_GAP = 18  # Above each new speaker.
_BODY_GAP = 4  # Between a speaker's name and their message.

# A final line of markers can still become emphasis, a list or a horizontal rule.
_PENDING_RULE = re.compile(r"(?m)^ {0,3}([*_-])(?:[ \t]*\1)*[ \t]*\Z")


@cache
def _char_format(color: str, pixel_size: int, *, bold: bool = False) -> QTextCharFormat:
    """Text style for one run of conversation text."""
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPixelSize(pixel_size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    style = QTextCharFormat()
    style.setFont(font)
    style.setForeground(QColor(color))
    return style


def _open_source(url: QUrl) -> None:
    if url.isValid() and url.scheme() in ("http", "https") and url.host():
        QDesktopServices.openUrl(url)


class Transcript(QTextBrowser):
    """Display messages and keep each assistant reply's original Markdown."""

    def __init__(self) -> None:
        super().__init__()
        self.setOpenLinks(False)
        self.anchorClicked.connect(_open_source)
        self.setAccessibleName("Conversation")
        self.setPlaceholderText("Ask me anything.")
        self.accent = DIM

        # Only the last reply changes, so earlier document positions stay valid.
        self.reply_sources: dict[int, str] = {}
        self._reply_start: int | None = None

    def clear(self) -> None:
        """Discard the displayed conversation and its original replies together."""
        self._reply_start = None
        self.reply_sources.clear()
        super().clear()

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802
        """Copy equations as LaTeX alongside the selected text."""
        cursor = self.textCursor()
        # Qt represents embedded objects with U+FFFC. Keep normal text copying unchanged.
        if "\ufffc" not in cursor.selectedText():
            return super().createMimeDataFromSelection()

        # Work on a copy so replacing images never changes the visible transcript.
        selected_document = QTextDocument()
        QTextCursor(selected_document).insertFragment(cursor.selection())
        match = selected_document.find("\ufffc")
        copied_math = False
        while not match.isNull():
            image = match.charFormat().toImageFormat()
            latex = image.stringProperty(QTextFormat.Property.ImageAltText)
            if image.name().startswith("math:") and latex:
                match.insertText(latex)
                copied_math = True
            match = selected_document.find("\ufffc", match)

        if not copied_math:
            return super().createMimeDataFromSelection()
        clipboard = QMimeData()
        clipboard.setText(selected_document.toPlainText())
        return clipboard

    def add_message(self, label: str, text: str = "", *, error: bool = False) -> None:
        """Show a speaker label followed by plain text or a streamed reply."""
        self.finish_reply()
        label_color = DIM if label == "You" else self.accent
        with self._edit() as cursor:
            self._new_block(cursor, _TURN_GAP)
            cursor.insertText(label, _char_format(ERROR if error else label_color, 12, bold=True))
            self._new_block(cursor, _BODY_GAP)
            cursor.insertText(text, _char_format(ERROR if error else TEXT_PRIMARY, 15))

    def add_activity(self, text: str, url: str = "") -> None:
        """Show a muted tool update or source link outside the answer."""
        # Sources can arrive before the reply completion event.
        self.finish_reply()
        style = QTextCharFormat(_char_format(DIM, 13))
        if url:
            style.setAnchor(True)
            style.setAnchorHref(url)
            style.setFontUnderline(True)
            style.setToolTip(url)
        with self._edit() as cursor:
            self._new_block(cursor, _BODY_GAP)
            cursor.insertText(text.strip(), style)

    def append_reply_chunk(self, text: str) -> None:
        """Reformat the active answer as its Markdown and LaTeX arrive."""
        if not text:
            return
        if self._reply_start is None:
            # Qt counts the final paragraph separator as part of the document.
            self._reply_start = self.document().characterCount() - 1
            self.reply_sources[self._reply_start] = ""

        start = self._reply_start
        self.reply_sources[start] += text
        source = self.reply_sources[start]
        pending = _PENDING_RULE.search(source)
        if pending:
            source = source[: pending.start()]
        if source:
            self._render_reply(start, source)

    def finish_reply(self) -> None:
        """Render any pending divider and close the current reply."""
        start = self._reply_start
        if start is None:
            return
        source = self.reply_sources[start]
        if _PENDING_RULE.search(source):
            self._render_reply(start, source)
        self._reply_start = None

    def _render_reply(self, start: int, source: str) -> None:
        with self._edit() as cursor:
            cursor.setPosition(start, QTextCursor.MoveMode.KeepAnchor)
            cursor.removeSelectedText()
            # Qt keeps the first paragraph's style when its text is removed.
            # Reset it so a previous divider or list cannot leak into this update.
            block = QTextBlockFormat()
            block.setTopMargin(_BODY_GAP)
            cursor.setBlockFormat(block)
            cursor.setCharFormat(QTextCharFormat())
            format_reply(cursor, source)

    @contextmanager
    def _edit(self) -> Iterator[QTextCursor]:
        """Edit at the end without pulling the reader away from a selection or scroll position."""
        bar = self.verticalScrollBar()
        scroll = bar.value()
        selection = self.textCursor()
        anchor, position = selection.anchor(), selection.position()
        follow = scroll >= bar.maximum() - 3 and not selection.hasSelection()

        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.beginEditBlock()
        try:
            yield cursor
        finally:
            cursor.endEditBlock()

        # Replacing a streamed reply can collapse a selection inside it.
        if anchor != position and max(anchor, position) < self.document().characterCount():
            selection.setPosition(anchor)
            selection.setPosition(position, QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(selection)
        bar.setValue(bar.maximum() if follow else scroll)

    def _new_block(self, cursor: QTextCursor, top_margin: int) -> None:
        block = QTextBlockFormat()
        if self.document().isEmpty():
            cursor.setBlockFormat(block)
        else:
            block.setTopMargin(top_margin)
            cursor.insertBlock(block)

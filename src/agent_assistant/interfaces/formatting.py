"""Format streaming assistant replies in the desktop chat."""

from urllib.parse import quote

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import (
    QColor,
    QFontInfo,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextImageFormat,
)

from agent_assistant.interfaces.math_renderer import render_equation
from agent_assistant.interfaces.theme import TEXT_PRIMARY
from agent_assistant.math.parser import ContentPart, parse_content

# ZiaMath's lowercase letters are a little shorter than the chat font.
_INLINE_SCALE = 1.15
_DISPLAY_SIZE = 20


def format_reply(cursor: QTextCursor, source: str) -> None:
    """Format the selected reply, keeping Markdown intact across equations."""
    # Keep literal placeholder examples in the reply and in code blocks intact.
    prefix = "MATHPLACEHOLDER"
    while prefix in source.upper():
        prefix += "X"

    equations: dict[str, ContentPart] = {}
    markdown_parts: list[str] = []

    for part in parse_content(source):
        if part.kind not in {"inline_math", "display_math"}:
            markdown_parts.append(part.source)
            continue

        # A single Markdown span can start before an equation and end after it.
        placeholder = f"{prefix}{len(equations)}END"
        equations[placeholder] = part
        if part.kind == "display_math":
            # Markdown turns single line breaks into spaces. Give display math its own block.
            markdown_parts.append(f"\n\n{placeholder}\n\n")
        else:
            markdown_parts.append(placeholder)

    markdown = "".join(markdown_parts)
    # A space stops Qt treating the text between two leading --- rules as YAML metadata.
    if markdown.startswith("---"):
        markdown = " " + markdown

    reply_start = cursor.selectionStart()
    cursor.insertMarkdown(
        markdown,
        features=(
            QTextDocument.MarkdownFeature.MarkdownDialectGitHub
            | QTextDocument.MarkdownFeature.MarkdownNoHTML
        ),
    )

    # Qt resets the text color when inserting Markdown. Merge only the color
    # so headings, emphasis and code keep their own fonts.
    reply = QTextCursor(cursor)
    reply.setPosition(reply_start, QTextCursor.MoveMode.KeepAnchor)
    color = QTextCharFormat()
    color.setForeground(QColor(TEXT_PRIMARY))
    reply.mergeCharFormat(color)

    # find() returns a new cursor selecting the match. The original cursor
    # tracks the end of this reply as each placeholder is replaced.
    search_from = reply_start
    for placeholder, equation in equations.items():
        equation_cursor = cursor.document().find(placeholder, search_from)
        if equation_cursor.isNull() or equation_cursor.selectionEnd() > cursor.position():
            continue

        _insert_equation(equation_cursor, equation.content, inline=equation.kind == "inline_math")
        search_from = equation_cursor.position()


def _insert_equation(cursor: QTextCursor, latex: str, *, inline: bool) -> None:
    """Replace a placeholder with an equation, or its source if rendering fails."""
    text_size = QFontInfo(cursor.charFormat().font()).pixelSize()
    font_size = round(text_size * _INLINE_SCALE) if inline else _DISPLAY_SIZE

    # Store each rendering once in the document, even across many streaming updates.
    document = cursor.document()
    device = document.documentLayout().paintDevice()
    pixel_ratio = device.devicePixelRatioF() if device else 1.0
    url = QUrl(f"math:{inline}:{font_size}:{pixel_ratio}:{quote(latex)}")
    if document.resource(QTextDocument.ResourceType.ImageResource, url) is None:
        image = render_equation(
            latex, inline=inline, font_size=font_size, color=TEXT_PRIMARY, pixel_ratio=pixel_ratio
        )
        if image is None:
            cursor.insertText(latex)
            return
        document.addResource(QTextDocument.ResourceType.ImageResource, url, image)

    image_format = QTextImageFormat()
    image_format.setName(url.toString())
    # Keep the source on the image so copying doesn't depend on the cache URL.
    image_format.setProperty(QTextFormat.Property.ImageAltText, latex)
    if inline:
        image_format.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignMiddle)
    else:
        block = cursor.blockFormat()
        block.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        cursor.setBlockFormat(block)

    cursor.insertImage(image_format)

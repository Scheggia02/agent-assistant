"""Render individual LaTeX expressions for the desktop chat."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

try:
    from ziamath.config import config
    from ziamath.zmath import Latex
except ImportError:
    Latex = None
else:
    # Qt can load SVG 2 without drawing the glyphs referenced by ZiaMath.
    config.svg2 = False


def render_equation(
    latex: str, *, inline: bool, font_size: int, color: str, pixel_ratio: float = 1.0
) -> QImage | None:
    """Render at the screen's pixel density while keeping the requested layout size."""
    if Latex is None or not latex.strip():
        return None

    try:
        equation = Latex(latex, size=font_size, color=color, inline=inline)
        svg = equation.svg()
    except Exception:  # noqa: BLE001 - malformed TeX raises several unrelated parser exceptions.
        return None

    # ZiaMath draws some rules (including overlines) in black even on dark backgrounds.
    svg = svg.replace('fill="black"', f'fill="{color}"')
    renderer = QSvgRenderer(svg.encode("utf-8"))
    if not renderer.isValid():
        return None

    # Draw at double the physical resolution, then smooth thin strokes and
    # diagonals before Qt displays the image at its native pixel density.
    size = renderer.defaultSize() * pixel_ratio
    image = QImage(size * 2, QImage.Format.Format_ARGB32_Premultiplied)
    if image.isNull():
        return None
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter)
    image = image.scaled(size, mode=Qt.TransformationMode.SmoothTransformation)

    if inline:
        # Qt centers the image beside lowercase text. Center the math axis
        # (about a quarter em above the baseline) even for powers and subscripts.
        below_axis = equation.margin - equation.getyofst() + font_size / 4
        padding = round(2 * below_axis * pixel_ratio - image.height())
        if padding:
            # Copying outside the image adds transparent pixels above or below.
            image = image.copy(0, -max(0, padding), image.width(), image.height() + abs(padding))
    image.setDevicePixelRatio(pixel_ratio)
    return image

"""Type, color and checks shared by SILKern's figures.

A figure is one self-contained SVG. Its text is selectable and set in STIX Two, and the file
embeds just the glyphs it uses, so it looks the same everywhere and fetches nothing. Layout
code measures those same fonts. ``Figure.save`` therefore knows where every label is, and
refuses one that leaves the canvas, touches another label or a line, or lies beneath a shape.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
from collections.abc import Sequence
from functools import cache
from html import escape
from pathlib import Path
from typing import NamedTuple

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
ROMAN, ITALIC = (ROOT / "tools" / "fonts" / f"STIXTwoText-{face}.ttf" for face in ("Regular", "Italic"))
#: Exports go to assets/; the figure tests write to a scratch directory instead.
ASSETS = Path(os.environ.get("SILKERN_ASSETS_DIR") or ROOT / "assets")

#: Canvas widths. A README shows the wide one at about 840 pixels, a phone the narrow one at 340.
WIDE, NARROW = 1120, 420
#: The two type sizes, about 16 and 14 pixels as shown.
TITLE, LABEL = 21, 18
#: A subscript's size and how far it is lowered, relative to its text.
SMALL, LOWER = 0.72, 0.2

LIGHT = {
    "ink": "#1f2328", "soft": "#3d444d", "mute": "#656d76", "paper": "#ffffff",
    "edge": "#27334a", "flow": "#7a97bd", "frame": "#6e7781", "ground": "#f3f5f7",
    "rule": "#d0d7de", "grid": "#e8ebef",
    "blue": "#2563b0", "blue-w": "#c0d6f2", "orange": "#bd5521", "orange-w": "#f7d2bb",
    "green": "#257a58", "green-w": "#c9e8da", "violet": "#6e52a3", "violet-w": "#d3c8ea",
    "ours": "#3a7bd5", "usual": "#7b848f", "changed": "#cf222e",
    "kernel": "#e2edfb", "arrow": "#9db5d2",
}
DARK = {
    "ink": "#e6edf3", "soft": "#c9d1d9", "mute": "#9198a1", "paper": "#0d1117",
    "edge": "#c9d1d9", "flow": "#5d7ca3", "frame": "#7d8590", "ground": "#151a21",
    "rule": "#3d444d", "grid": "#262c34",
    "blue": "#6fa8ee", "blue-w": "#203d5f", "orange": "#ef9a63", "orange-w": "#65371a",
    "green": "#5ec49a", "green-w": "#2d5341", "violet": "#b49ce6", "violet-w": "#392a55",
    "ours": "#5b9bf0", "usual": "#8b949e", "changed": "#ff7b72",
    "kernel": "#14263e", "arrow": "#54708f",
}


def _theme(palette: dict[str, str]) -> str:
    return "svg{" + ";".join(f"--{name}:{color}" for name, color in palette.items()) + "}"


CSS = (
    _theme(LIGHT) + "@media(prefers-color-scheme:dark){" + _theme(DARK) + "}"
    f"text{{font:{LABEL}px 'SILKern Text',serif;fill:var(--ink);white-space:pre}}"
    f".title{{font-size:{TITLE}px}}.soft{{fill:var(--soft)}}.mute{{fill:var(--mute)}}"
    f".i{{font-style:italic}}.sub{{font-size:{SMALL:.0%}}}"
    ".paper{fill:var(--paper)}.rule{fill:none;stroke:var(--rule);stroke-width:1.2}"
)


@cache
def _advances(path: Path) -> dict[str, float]:
    font = TTFont(path, recalcTimestamp=False)
    metrics, em = font["hmtx"].metrics, font["head"].unitsPerEm
    return {chr(code): metrics[name][0] / em for code, name in font.getBestCmap().items()}


def _face(cls: str) -> Path:
    return ITALIC if "i" in cls.split() else ROMAN


def measure(text: str, size: float = LABEL, cls: str = "") -> float:
    """Width of ``text``. A character the font lacks is an error, never a fallback."""
    scale = SMALL if "sub" in cls.split() else 1
    return sum(_advances(_face(cls))[char] for char in text) * size * scale


def formula(source: str) -> list[tuple[str, str]]:
    """The runs of a formula: variables in italics, and the character after ``_`` set lower."""
    return [(low, "i sub" if low.isalpha() else "sub") if low else (upright or variable, "i" * bool(variable))
            for low, upright, variable in re.findall(r"_(.)|(max|exp|fma|divmod|mod|if|[^A-Za-z_]+)|([A-Za-z])", source)]


def number(value: float) -> str:
    """A coordinate with at most two decimals."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


class Box(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float
    name: str

    def meets(self, other: Box, pad: float = 0.0) -> bool:
        return (self.left < other.right + pad and other.left < self.right + pad
                and self.top < other.bottom + pad and other.top < self.bottom + pad)

    def is_crossed_by(self, a: Sequence[float], b: Sequence[float], pad: float = 1.5) -> bool:
        """Whether the segment ``ab`` comes within ``pad`` of this box (Liang-Barsky clipping)."""
        enters, leaves = 0.0, 1.0
        for start, step, low, high in (
            (a[0], b[0] - a[0], self.left - pad, self.right + pad),
            (a[1], b[1] - a[1], self.top - pad, self.bottom + pad),
        ):
            if step == 0:
                if not low < start < high:
                    return False
                continue
            first, last = sorted(((low - start) / step, (high - start) / step))
            enters, leaves = max(enters, first), min(leaves, last)
        return enters < leaves


class Figure:
    """An SVG canvas that remembers where its labels, lines and shapes are."""

    def __init__(self, width: int, height: int, title: str, description: str, css: str = "") -> None:
        self.width, self.height = width, height
        self.title, self.description, self.css = title, description, css
        self.items: list[str] = []
        self.labels: list[Box] = []
        self.segments: list[tuple] = []
        self.shapes: list[tuple[int, Box]] = []  # with the number of labels drawn before each
        self.characters: dict[Path, set[str]] = {ROMAN: set(), ITALIC: set()}

    def text(self, x: float, y: float, text: object, cls: str = "", *, anchor: str = "start",
             size: float | None = None) -> float:
        """Set a label on the baseline ``y`` and return its right edge.

        ``text`` may be a list of ``(text, class)`` runs: for more than one color, or a formula.
        """
        runs = text if isinstance(text, list) else [(str(text), "")]
        whole = "".join(run for run, _ in runs)
        height = size or (TITLE if "title" in cls.split() else LABEL)
        width = sum(measure(run, height, own) for run, own in runs)
        left = x - {"start": 0, "middle": width / 2, "end": width}[anchor]
        attributes = f'x="{number(x)}" y="{number(y)}"'
        if anchor != "start":
            attributes += f' text-anchor="{anchor}"'
        if cls:
            attributes += f' class="{cls}"'
        if size:
            attributes += f' style="font-size:{number(size)}px"'
        body, low = "", False
        for run, own in runs:
            self.characters[_face(own)].update(run)
            moves = low != ("sub" in own.split())
            low ^= moves
            shift = f' dy="{number((LOWER if low else -LOWER) * height)}"' if moves else ""
            styled = f' class="{own}"' if own else ""
            body += f"<tspan{styled}{shift}>{escape(run)}</tspan>" if own or moves else escape(run)
        self.items.append(f"<text {attributes}>{body}</text>")
        self.labels.append(Box(left, y - 0.7 * height, left + width, y + 0.24 * height, whole))
        return left + width

    def rect(self, x: float, y: float, width: float, height: float, cls: str, rx: float = 0) -> None:
        self.shapes.append((len(self.labels), Box(x, y, x + width, y + height, cls)))
        corner = f' rx="{number(rx)}"' if rx else ""
        self.items.append(
            f'<rect x="{number(x)}" y="{number(y)}" width="{number(width)}" height="{number(height)}"'
            f'{corner} class="{cls}"/>')

    def polygon(self, corners: Sequence[Sequence[float]], cls: str) -> None:
        xs, ys = zip(*corners, strict=True)
        self.shapes.append((len(self.labels), Box(min(xs), min(ys), max(xs), max(ys), cls)))
        path = "L".join(" ".join(map(number, corner)) for corner in corners)
        self.items.append(f'<path d="M{path}Z" class="{cls}"/>')

    def circle(self, x: float, y: float, radius: float, cls: str) -> None:
        self.shapes.append(
            (len(self.labels), Box(x - radius, y - radius, x + radius, y + radius, cls)))
        self.items.append(
            f'<circle cx="{number(x)}" cy="{number(y)}" r="{number(radius)}" class="{cls}"/>')

    def line(self, points: Sequence[Sequence[float]], cls: str = "rule", radius: float = 0) -> None:
        """A polyline, with its corners rounded by ``radius``."""
        self.segments += zip(points, points[1:], strict=False)
        path = "M" + " ".join(map(number, points[0]))
        for before, corner, after in zip(points, points[1:], points[2:], strict=False):
            if radius:
                into, out = (
                    [c + (o - c) * min(0.5, radius / math.dist(corner, other))
                     for c, o in zip(corner, other, strict=True)] for other in (before, after))
                path += "L{} {}Q{} {} {} {}".format(*map(number, (*into, *corner, *out)))
            else:
                path += "L" + " ".join(map(number, corner))
        path += "L" + " ".join(map(number, points[-1]))
        self.items.append(f'<path d="{path}" class="{cls}"/>')

    def arrow(self, points: Sequence[Sequence[float]], cls: str, radius: float = 0) -> None:
        """A line with a head at its last point."""
        (*start, before, tip), length = points, math.dist(points[-2], points[-1])
        dx, dy = ((b - a) / length for a, b in zip(before, tip, strict=True))
        back = tip[0] - 9 * dx, tip[1] - 9 * dy
        self.line([*start, before, back], cls, radius)
        corners = tip, (back[0] - 5 * dy, back[1] + 5 * dx), (back[0] + 5 * dy, back[1] - 5 * dx)
        path = "L".join(" ".join(map(number, corner)) for corner in corners)
        self.items.append(f'<path d="M{path}Z" class="{cls}-head"/>')

    def check(self) -> None:
        """Raise when a label would be hard to read."""
        for index, label in enumerate(self.labels):
            if min(label.left, label.top, self.width - label.right, self.height - label.bottom) < 1:
                raise ValueError(f"{label.name!r} leaves the canvas")
            for other in self.labels[index + 1 :]:
                if label.meets(other, pad=1):
                    raise ValueError(f"{label.name!r} touches {other.name!r}")
            for drawn_before, shape in self.shapes:
                if index < drawn_before and label.meets(shape):
                    raise ValueError(f"{label.name!r} lies beneath a shape, {shape.name!r}")
            for a, b in self.segments:
                if label.is_crossed_by(a, b):
                    raise ValueError(f"{label.name!r} is crossed by the line from {a} to {b}")

    def _font(self) -> str:
        options = subset.Options()
        options.layout_features = ["kern", "liga"]
        options.name_IDs = [0, 1, 2, 13, 14]
        options.hinting = False
        options.recalc_timestamp = False
        faces = ""
        for path, characters in self.characters.items():
            if not characters:
                continue
            font = TTFont(path, recalcTimestamp=False)
            subsetter = subset.Subsetter(options)
            subsetter.populate(text="".join(sorted(characters)))
            subsetter.subset(font)
            font.flavor = "woff"
            buffer = io.BytesIO()
            font.save(buffer)
            data = base64.b64encode(buffer.getvalue()).decode()
            style = "font-style:italic;" if path == ITALIC else ""
            faces += (f"@font-face{{font-family:'SILKern Text';{style}"
                      f"src:url(data:font/woff;base64,{data}) format('woff')}}")
        return faces

    def save(self, name: str) -> None:
        """Check the figure, then write it to the assets directory."""
        self.check()
        size = f'width="{self.width}" height="{self.height}"'
        (ASSETS / name).write_text("\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="0 0 {self.width} {self.height}" '
            'role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(self.title)}</title>',
            f'<desc id="desc">{escape(self.description)}</desc>',
            "<!-- Text: a subset of STIX Two Text, SIL Open Font License 1.1 (tools/fonts/OFL.txt) -->",
            f"<style>{self._font()}{CSS}{self.css}</style>",
            # An opaque page: the theme an SVG follows can differ from the one chosen on GitHub.
            f'<rect class="paper" {size}/>',
            *self.items,
            "</svg>\n",
        ]))

"""Render SILKern's mark, wordmark and social card as self-contained SVGs.

    python tools/render_brand.py

The mark is three threads that enter spread out and leave packed against a rail. The blue
one passes over the ink one and under the orange one, so they read as woven; the gaps are
masks, so they work on any background. The wordmark is Manrope converted to outlines (SIL
Open Font License 1.1, ``tools/fonts``).
"""

from __future__ import annotations

from figure_style import ASSETS, ROOT, Figure, number
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from render_figures import DEGREES, TREE, TREE_CSS, outputs, tree

FONT = ROOT / "tools" / "fonts" / "Manrope-SILKern.ttf"

# Brand hues: the figures' blue and orange, lifted for a mark seen at icon size.
LIGHT = {"ink": "#1f2328", "blue": "#2a6fd1", "orange": "#de6129", "paper": "#ffffff"}
DARK = {"ink": "#e6edf3", "blue": "#6aa6f0", "orange": "#f09a5f", "paper": "#0d1117"}

# The mark on a 64-unit grid: threads run from x 6 to 50, the rail stands at 53.5.
SPREAD = {"orange": 14, "ink": 32, "blue": 50}  # entry heights, spread out
PACKED = {"blue": 20, "orange": 32, "ink": 44}  # exit heights, packed
STROKE, GAP = 5.5, 2.2
RAIL = (53.5, 14, 5.0, 36)  # x, y, width, height


def _css(palette: dict[str, str]) -> str:
    return (
        f".brand-ink{{fill:{palette['ink']}}}.thread-ink{{stroke:{palette['ink']}}}"
        f".thread-blue{{stroke:{palette['blue']}}}.thread-orange{{stroke:{palette['orange']}}}"
        f".brand-paper{{fill:{palette['paper']}}}"
    )


STYLE = (
    "<style>.thread-ink,.thread-blue,.thread-orange{fill:none;stroke-linecap:round}"
    f"{_css(LIGHT)}@media (prefers-color-scheme:dark){{{_css(DARK)}}}</style>"
)
FONT_NOTICE = (
    "<!-- Wordmark outlines from Manrope, SIL Open Font License 1.1 "
    "(tools/fonts/Manrope-OFL.txt). -->"
)


def _thread(name: str) -> str:
    y0, y1 = SPREAD[name], PACKED[name]
    return f"M6 {y0}H14C28 {y0} 28 {y1} 42 {y1}H50"


def mark(prefix: str) -> str:
    """The woven mark's elements in its 64-unit box; ``prefix`` keeps mask ids unique."""
    cut = number(STROKE + 2 * GAP)

    def mask(name: str, over: str) -> str:
        return (
            f'<mask id="{prefix}-{name}" maskUnits="userSpaceOnUse" x="0" y="0" width="64" '
            f'height="64"><rect width="64" height="64" fill="#fff"/><path d="{_thread(over)}" '
            f'fill="none" stroke="#000" stroke-width="{cut}"/></mask>'
        )

    x, y, w, h = RAIL
    return (
        f"<defs>{mask('under-blue', 'blue')}{mask('under-orange', 'orange')}</defs>"
        f'<path class="thread-ink" d="{_thread("ink")}" stroke-width="{STROKE}" '
        f'mask="url(#{prefix}-under-blue)"/>'
        f'<path class="thread-blue" d="{_thread("blue")}" stroke-width="{STROKE}" '
        f'mask="url(#{prefix}-under-orange)"/>'
        f'<path class="thread-orange" d="{_thread("orange")}" stroke-width="{STROKE}"/>'
        f'<rect class="brand-ink" x="{number(x)}" y="{number(y)}" width="{number(w)}" height="{number(h)}" '
        f'rx="{number(w / 2)}"/>'
    )


_INSTANCES: dict[int, TTFont] = {}


def _instance(weight: int) -> TTFont:
    if weight not in _INSTANCES:
        source = TTFont(FONT, recalcTimestamp=False)
        _INSTANCES[weight] = instancer.instantiateVariableFont(source, {"wght": weight})
    return _INSTANCES[weight]


def _kern(font: TTFont, left: str, right: str) -> int:
    """The first pair adjustment GPOS gives for two glyphs (class or glyph pairs)."""
    for lookup in font["GPOS"].table.LookupList.Lookup:
        for table in lookup.SubTable:
            table = getattr(table, "ExtSubTable", table)
            if table.__class__.__name__ != "PairPos" or left not in table.Coverage.glyphs:
                continue
            if table.Format == 1:
                pairs = table.PairSet[table.Coverage.glyphs.index(left)].PairValueRecord
                for record in pairs:
                    if record.SecondGlyph == right:
                        return getattr(record.Value1, "XAdvance", 0) or 0
            else:
                first = table.ClassDef1.classDefs.get(left, 0)
                second = table.ClassDef2.classDefs.get(right, 0)
                value = table.Class1Record[first].Class2Record[second].Value1
                if advance := getattr(value, "XAdvance", 0) or 0:
                    return advance
    return 0


def outline(text: str, weight: int, size: float, x: float, y: float) -> tuple[str, float]:
    """Kerned Manrope outlines for ``text`` with its baseline at ``y``; returns (d, advance)."""
    font = _instance(weight)
    names = [font.getBestCmap()[ord(char)] for char in text]
    glyphs, metrics = font.getGlyphSet(), font["hmtx"].metrics
    scale = size / font["head"].unitsPerEm
    pen = SVGPathPen(glyphs, ntos=number)
    advance = 0.0
    for k, name in enumerate(names):
        glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x + advance, y)))
        step = metrics[name][0] + (_kern(font, name, names[k + 1]) if k + 1 < len(names) else 0)
        advance += step * scale
    return pen.getCommands(), advance


def cap_height(weight: int) -> float:
    font = _instance(weight)
    return font["OS/2"].sCapHeight / font["head"].unitsPerEm


def lockup(prefix: str, size: float, x: float, baseline: float) -> tuple[str, float]:
    """Mark and wordmark, "SIL" heavy and "Kern" medium; returns (svg, right edge)."""
    cap = cap_height(800) * size
    scale = cap * 1.25 / RAIL[3]  # the rail spans 1.25 cap heights
    top = baseline - cap / 2 - (RAIL[1] + RAIL[3] / 2) * scale
    left = x - 3.25 * scale  # the threads' round caps start at the box's x 3.25
    parts = [
        f'<g transform="translate({number(left)} {number(top)}) scale({scale:.5f})">{mark(prefix)}</g>'
    ]
    pen_x = left + (RAIL[0] + RAIL[2]) * scale + size * 0.30
    for text, weight in (("SIL", 800), ("Kern", 500)):
        d, advance = outline(text, weight, size, pen_x, baseline)
        parts.append(f'<path class="brand-ink" d="{d}"/>')
        pen_x += advance
    return "".join(parts), pen_x


def _write(name: str, width: float, height: float, label: str, body: str) -> None:
    size = f'width="{number(width)}" height="{number(height)}"'
    (ASSETS / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="0 0 {number(width)} {number(height)}" '
        f'role="img" aria-label="{label}">{FONT_NOTICE}{STYLE}{body}</svg>\n'
    )


def render_logo() -> None:
    size, pad = 64, 4
    cap = cap_height(800) * size
    scale = cap * 1.25 / RAIL[3]
    # Half the mark's height around the cap centre: rail centre to a thread's outer edge.
    half = (RAIL[1] + RAIL[3] / 2 - (SPREAD["orange"] - STROKE / 2)) * scale
    baseline = pad + half + cap / 2
    body, right = lockup("logo-text", size, pad, baseline)
    height = 2 * (pad + half)
    paper = f'<rect class="brand-paper" width="{number(right + pad)}" height="{number(height)}"/>'
    _write("logo-text.svg", right + pad, height, "SILKern: woven threads beside the wordmark",
           paper + body)
    _write("logo.svg", 64, 64, "SILKern mark: three woven threads packed against a rail", mark("logo"))


def render_banner() -> None:
    """The 1280 x 640 social card; ``cover.png`` is a screenshot of it."""
    output = outputs()[True, 1]
    s = Figure(1280, 640, "SILKern", (
        "The woven mark and wordmark; the line 'Sparse-attention kernels with bit-identical output "
        "at every degree of context parallelism'; and one reduction tree drawn on one, two and "
        f"four ranks, with the same output, {output}, below each."), TREE_CSS)
    body, width = lockup("banner", 104, 0, 0)
    s.items.append(f'{STYLE}<g transform="translate({number(640 - width / 2)} 158)">{body}</g>')
    s.text(640, 236, "Sparse-attention kernels with bit-identical output", anchor="middle", size=34)
    s.text(640, 280, "at every degree of context parallelism", anchor="middle", size=34)
    for column, degree in enumerate(DEGREES):
        x = 640 + (column - 1) * (TREE + 70) - TREE / 2
        s.text(x + TREE / 2, 358, "1 rank" if degree == 1 else f"{degree} ranks", "soft",
               anchor="middle", size=26)
        across, below = tree(s, x, 378, degree, True, named=False)
        s.text(across, below + 32, output, anchor="middle", size=26)
    s.save("banner.svg")


def main() -> None:
    render_logo()
    render_banner()


if __name__ == "__main__":
    main()

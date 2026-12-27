"""Render SILKern's three figures, each for a wide page and for a phone.

    python -m pip install -e ".[dev]"
    python tools/render_figures.py

The numbers in ``fig-fold`` are computed here by the reference. The other two figures plot
records from ``evidence/``; this script measures nothing.
"""

from __future__ import annotations

import json
import math
import random

from figure_style import NARROW, WIDE, Figure, measure
from render_tables import EVIDENCE, layers

from silkern import attend_reference, combine_reference, localize_reference
from silkern.float32 import single

# The method: one reduction on 1, 2 and 4 ranks --------------------------------------------

HUES = ("blue", "orange", "green", "violet")  # one per strand
#: The strand of each of sixteen selected tokens, in the selector's order.
SELECTION = (0, 2, 1, 3, 3, 0, 1, 2, 2, 1, 0, 3, 1, 3, 2, 0)
#: Strands from left to right. Neighbours meet first, and strand v first meets v + 2.
ORDER = (0, 2, 1, 3)
DEGREES = (1, 2, 4)
CELL, STRAND, GAP = 15, 60, 28  # a token, a strand of four, the space between strands
TREE = 4 * STRAND + 3 * GAP
TREE_CSS = (
    ".rank{fill:var(--ground);stroke:var(--frame);stroke-width:1.1}"
    ".inside{fill:none;stroke:var(--edge);stroke-width:1.6}"
    ".between{fill:none;stroke:var(--flow);stroke-width:3.4}"
    ".node{fill:var(--edge)}.changed{fill:var(--changed)}"
    + "".join(f".{hue}{{fill:var(--{hue}-w);stroke:var(--{hue});stroke-width:1.1}}" for hue in HUES)
)


def tree(s: Figure, x: float, y: float, degree: int, strands: bool, scale: float = 1.0) -> tuple:
    """Draw one reduction below ``(x, y)`` and return the point where its result leaves.

    Ranks are boxes, tokens are cells colored by strand, and sums are dots. A rank's box
    encloses every node the rank can compute alone.
    """
    levels = [y + scale * (60 + 38 * i) for i in range(3)]
    centers = [x + scale * (STRAND / 2 + i * (STRAND + GAP)) for i in range(4)]
    share = 4 // degree  # strands per rank
    inner = share.bit_length() - 1 if strands else 0  # levels a rank folds alone
    for rank in range(degree):
        left = centers[rank * share] - scale * (STRAND / 2 + 9)
        right = centers[rank * share + share - 1] + scale * (STRAND / 2 + 9)
        s.rect(left, y, right - left, levels[inner] + scale * 17 - y, "rank", rx=scale * 6)
    leaves = 4 if strands else degree
    span, row = 4 // leaves, []
    for leaf in range(leaves):
        members = ORDER[leaf * span : (leaf + 1) * span]
        tokens = [strand for strand in SELECTION if strand in members]
        middle = sum(centers[leaf * span : (leaf + 1) * span]) / span
        cell, top = scale * CELL, y + scale * 14
        for i, strand in enumerate(tokens):
            s.rect(middle + (i - len(tokens) / 2) * cell, top, cell, cell + 2, HUES[strand])
        s.line([(middle, top + cell + 2), (middle, levels[0])], "inside")
        row.append(middle)
    level = 0
    while len(row) > 1:
        merged = [(a + b) / 2 for a, b in zip(row[::2], row[1::2], strict=True)]
        for i, child in enumerate(row):
            s.line([(child, levels[level]), (child, levels[level + 1]), (merged[i // 2], levels[level + 1])],
                   "inside" if level < inner else "between", radius=scale * 6)
        for center in row:
            s.circle(center, levels[level], scale * 5, "node")
        row, level = merged, level + 1
    end = row[0], y + scale * 168
    s.line([(row[0], levels[level]), end], "inside")
    s.circle(row[0], levels[level], scale * 5, "node")
    return end


def outputs() -> dict[tuple[bool, int], str]:
    """One output channel of a small random example, reduced both ways at every degree."""
    rng = random.Random(0)
    tokens = [strand + 4 * rng.randrange(8) for strand in SELECTION]

    def draw() -> list[list[float]]:
        return [[single(rng.gauss(0, 1.2)) for _ in range(32)]]

    keys, values, query = [draw() for _ in range(32)], [draw() for _ in range(32)], [draw()]
    result = {}
    for strands in (False, True):
        for degree in DEGREES:
            partials = [
                attend_reference(
                    query, keys[rank::degree], values[rank::degree],
                    *localize_reference(
                        [0], [list(range(8))], [tokens], block_size=4, dcp_size=degree,
                        dcp_rank=rank, strands=4 if strands else None))
                for rank in range(degree)
            ]
            result[strands, degree] = f"{combine_reference(partials)[0][0][10]:.8f}"
    assert len({result[False, d] for d in DEGREES}) == 3
    assert len({result[True, d] for d in DEGREES}) == 1
    return result


def _reduction(s: Figure, x: float, y: float, degree: int, strands: bool, output: str,
               scale: float = 1.0) -> None:
    across, below = tree(s, x, y, degree, strands, scale)
    # The digits that change with the number of ranks stand out.
    label = output if strands else [(output[:-2], ""), (output[-2:], "changed")]
    s.text(across, below + 23, label, "title" if scale == 1 else "", anchor="middle")


def _ranks(degree: int) -> str:
    return "1 rank" if degree == 1 else f"{degree} ranks"


def render_fold() -> None:
    output = outputs()
    title = "The same tree on one, two and four ranks"
    description = (
        "Sixteen selected tokens added up on 1, 2 and 4 ranks. The usual practice is one sum per "
        "rank, so there are one, two or four sums to add and the output is "
        f"{', '.join(output[False, d] for d in DEGREES)}. SILKern computes one sum per strand: "
        "the four strands and the tree that adds them stay the same, only the rank boxes around "
        f"them change, and the output is {output[True, 1]} every time."
    )
    s = Figure(WIDE, 582, title, description, TREE_CSS)
    for column, degree in enumerate(DEGREES):
        x = 29 + column * (WIDE - TREE - 58) / 2
        s.text(x + TREE / 2, 30, _ranks(degree), "title", anchor="middle")
        for row, strands in enumerate((False, True)):
            _reduction(s, x, 104 + row * 264, degree, strands, output[strands, degree])
    for row, heading in enumerate(("The usual practice: one sum per rank", "SILKern: one sum per strand")):
        s.line([(20, 52 + row * 264), (WIDE - 20, 52 + row * 264)])
        s.text(20, 84 + row * 264, heading, "title")
    s.save("fig-fold.svg")

    n = Figure(NARROW, 564, title, description, TREE_CSS)
    scale = 0.55
    for column, (strands, *heading) in enumerate((
            (False, "The usual practice", "one sum per rank"), (True, "SILKern", "one sum per strand"))):
        x = 18 + column * (NARROW - TREE * scale - 36)
        for line, cls in enumerate(("title", "soft")):
            n.text(x + TREE * scale / 2, 28 + 24 * line, heading[line], cls, anchor="middle")
        for row, degree in enumerate(DEGREES):
            _reduction(n, x, 100 + row * 160, degree, strands, output[strands, degree], scale)
    for row, degree in enumerate(DEGREES):
        n.text(NARROW / 2, 89 + row * 160, _ranks(degree), "soft", anchor="middle")
    n.save("fig-fold-narrow.svg")


# The results: generated text and time ------------------------------------------------------

CHART_CSS = (
    ".grid{fill:none;stroke:var(--grid);stroke-width:1}"
    ".axis{fill:none;stroke:var(--frame);stroke-width:1.2}"
    ".ours{fill:none;stroke:var(--ours);stroke-width:4.4}"
    ".usual{fill:none;stroke:var(--usual);stroke-width:2.2;stroke-linejoin:round}"
    ".faster{fill:var(--ours)}.slower{fill:var(--usual)}"
)


def _queries(count: int) -> str:
    return "1 query" if count == 1 else f"{count} queries"


def _heading(s: Figure, title: str, subtitle: str) -> None:
    s.text(s.width / 2, 30, title, "title", anchor="middle")
    s.text(s.width / 2, 57, subtitle, "soft", anchor="middle")


def render_text() -> None:
    record = json.loads((EVIDENCE / "decode-qwen3-1.7b.json").read_text())
    total, steps = record["requests"], record["steps"]
    counts = {name: arm["identical_after_step"] for name, arm in record["arms"].items()}
    assert all(counts[f"strands/{ranks}"] == [total] * steps for ranks in (2, 4, 8))
    ends = [counts[f"per-rank/{ranks}"][-1] for ranks in (2, 4, 8)]
    title = "Generations still identical to one rank"
    description = (
        f"{total} greedy generations of {steps} tokens by Qwen3-1.7B with sparse attention, "
        "compared token by token with the same model on one rank. With SILKern all "
        f"{total} stay identical on 2, 4 and 8 ranks. With one sum per rank the number falls "
        f"steadily: after {steps} tokens {ends[0]}, {ends[1]} and {ends[2]} are still "
        "identical on 2, 4 and 8 ranks."
    )

    def draw(s: Figure, left: float, right: float, *, every: int, names: float, usual: str,
             height: float) -> None:
        top, bottom = 92, 392

        def at(token: float, count: float) -> tuple[float, float]:
            return left + (right - left) * token / steps, bottom - (bottom - top) * count / total

        for count in range(0, total + 1, total // 4):
            _, y = at(0, count)
            s.line([(left, y), (right, y)], "grid" if count else "axis")
            s.text(left - 10, y + 6, count, "mute", anchor="end")
        for token in range(0, steps + 1, every):
            s.text(at(token, 0)[0], bottom + 25, token, "mute", anchor="middle")
        s.text((left + right) / 2, bottom + 53, "generated tokens", anchor="middle")
        for name in ("per-rank/2", "per-rank/4", "per-rank/8", "strands/8"):
            s.line([at(0, total)] + [at(i, n) for i, n in enumerate(counts[name], 1)],
                   "ours" if name == "strands/8" else "usual")
        # The curves leave the upper right corner free, so their names go there.
        s.text(names, top + 27, "SILKern, on 2, 4 or 8 ranks")
        for i, line in enumerate(usual.split("\n")):
            s.text(names, height + 24 * i, line)

    s = Figure(WIDE, 460, title, description, CHART_CSS)
    _heading(s, title, f"Qwen3-1.7B, {total} prompts, greedy decoding  •  Higher is better")
    draw(s, 50, 1096, every=64, names=740, usual="One sum per rank, on 2, 4 or 8 ranks", height=298)
    s.save("fig-text.svg")

    n = Figure(NARROW, 460, title, description, CHART_CSS)
    _heading(n, title, f"Qwen3-1.7B, {total} prompts  •  Higher is better")
    draw(n, 38, 400, every=128, names=196, usual="One sum per rank,\non 2, 4 or 8 ranks", height=195)
    n.save("fig-text-narrow.svg")


def render_cost() -> None:
    panels = [(f"{name}, against {framework}", layers(device)) for name, framework, device in (
        ("Apple M5 Max", "MLX", "apple-m5-max"), ("NVIDIA T4", "PyTorch", "nvidia-t4"))]
    title = "Speed of one sparse-attention layer"
    description = "SILKern against gathering the keys and values first. " + " ".join(
        f"{heading}: " + "; ".join(
            f"{model} with {_queries(n)}, {gathering / ours:.2g} times as fast"
            for model, n, gathering, ours in rows) + "."
        for heading, rows in panels)
    doublings = [math.log2(gathering / ours) for _, rows in panels for *_, gathering, ours in rows]
    slowest, fastest = min(doublings), max(doublings)
    value, count = 50, measure("8 queries")  # room for a bar's value, and for a row's name

    def draw(s: Figure, left: float, right: float, y: float, rows: list, names: float | None) -> float:
        """Bars on a logarithmic scale that leave the line of equal speed on the side they belong."""
        unit = (right - left - 2 * value) / (fastest - slowest)
        equal = left + value - slowest * unit
        bottom = y + 27 * len(rows) + 12 * (len(rows) // 2 - 1)
        for i, (model, n, gathering, ours) in enumerate(rows):
            middle, speed = y + 27 * (i + 0.5) + 12 * (i // 2), gathering / ours
            end = equal + math.log2(speed) * unit
            if speed >= 1:
                s.rect(equal, middle - 9, end - equal, 18, "faster")
                s.text(end + 8, middle + 6, f"{speed:.1f}×")
            else:
                s.rect(end, middle - 9, equal - end, 18, "slower")
                s.text(end - 8, middle + 6, f"{speed:.2f}×", anchor="end")
            if names is not None:
                s.text(names + count, middle + 6, _queries(n), "soft", anchor="end")
                if i % 2 == 0:
                    s.text(names - 18, middle + 6, model, anchor="end")
        s.line([(equal, y - 4), (equal, bottom + 28)], "axis")
        s.text(equal - 12, bottom + 25, "slower", "mute", anchor="end")
        s.text(equal + 12, bottom + 25, "faster", "mute")
        return bottom

    longest = max(measure(model) for model, *_ in panels[0][1])
    subtitle = "SILKern against gathering first  •  Logarithmic scale"
    s = Figure(WIDE, 414, title, description, CHART_CSS)
    _heading(s, title, subtitle)
    names = 16 + longest + 18
    start = names + count + 14
    half = (WIDE - 10 - start) / 2
    for i, (heading, rows) in enumerate(panels):
        left = start + i * half
        s.text(left + half / 2, 102, heading, anchor="middle")
        draw(s, left, left + half, 122, rows, names if i == 0 else None)
    s.save("fig-cost.svg")

    n = Figure(NARROW, 758, title, description, CHART_CSS)
    _heading(n, title, subtitle)
    y = 102
    for heading, rows in panels:
        n.text(NARROW / 2, y, heading, anchor="middle")
        y = draw(n, start - 6, NARROW - 4, y + 20, rows, names - 6) + 72
    n.save("fig-cost-narrow.svg")


if __name__ == "__main__":
    render_fold()
    render_text()
    render_cost()

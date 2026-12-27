"""Render SILKern's three figures, each for a wide page and for a phone.

    python -m pip install -e ".[dev]"
    python tools/render_figures.py

The numbers in ``fig-fold`` are computed here by the oracle. The other two figures plot
records from ``evidence/``; this script measures nothing.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from figure_style import NARROW, ROOT, WIDE, Figure, measure

from silkern import attend_reference, combine_reference, localize_reference
from silkern.float32 import single

EVIDENCE = Path(os.environ.get("SILKERN_EVIDENCE_DIR") or ROOT / "evidence")


def _record(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())


# The method: one reduction on 1, 2 and 4 ranks --------------------------------------------

HUES = ("blue", "orange", "green", "violet")  # one per strand
#: The strand of each of sixteen selected tokens, in the selector's order.
SELECTION = (0, 2, 1, 3, 3, 0, 1, 2, 2, 1, 0, 3, 1, 3, 2, 0)
#: Strands from left to right. Neighbours meet first, and strand v first meets v + 2.
ORDER = (0, 2, 1, 3)
DEGREES = (1, 2, 4)
CELL, STRAND, GAP = 15, 60, 24  # a token, a strand of four, the space between strands
TREE = 4 * STRAND + 3 * GAP
TREE_CSS = (
    ".rank{fill:var(--ground);stroke:var(--frame);stroke-width:1.1}"
    ".inside{fill:none;stroke:var(--edge);stroke-width:1.6}"
    ".between{fill:none;stroke:var(--flow);stroke-width:3.4}"
    ".node{fill:var(--edge)}.varies{fill:var(--orange)}"
    + "".join(f".{hue}{{fill:var(--{hue}-w);stroke:var(--{hue});stroke-width:1.1}}" for hue in HUES)
)


def tree(s: Figure, x: float, y: float, degree: int, strands: bool, *, scale: float = 1.0,
         named: bool = True) -> tuple[float, float]:
    """Draw one reduction below ``(x, y)`` and return the point where its result leaves.

    Ranks are boxes, tokens are cells colored by strand, and partial results are dots. A
    rank's box encloses every node the rank can compute alone.
    """
    head = 32 if named else 14
    levels = [y + scale * (head + 46 + 38 * i) for i in range(3)]
    centers = [x + scale * (STRAND / 2 + i * (STRAND + GAP)) for i in range(4)]
    share = 4 // degree  # strands per rank
    inner = share.bit_length() - 1 if strands else 0  # levels a rank folds alone
    for rank in range(degree):
        left = centers[rank * share] - scale * (STRAND / 2 + 10)
        right = centers[rank * share + share - 1] + scale * (STRAND / 2 + 10)
        s.rect(left, y, right - left, levels[inner] + scale * 17 - y, "rank", rx=scale * 6)
        if named:
            s.text((left + right) / 2, y + 21, f"rank {ORDER[rank * share]}", "soft", anchor="middle")
    leaves = 4 if strands else degree
    span, row = 4 // leaves, []
    for leaf in range(leaves):
        members = ORDER[leaf * span : (leaf + 1) * span]
        tokens = [strand for strand in SELECTION if strand in members]
        middle = sum(centers[leaf * span : (leaf + 1) * span]) / span
        cell, top = scale * CELL, y + scale * head
        for i, strand in enumerate(tokens):
            s.rect(middle + (i - len(tokens) / 2) * cell, top, cell, cell + 2, HUES[strand])
        s.line([(middle, top + cell + 2), (middle, levels[0])], "inside")
        row.append(middle)
    level = 0
    while row:
        merged = [(a + b) / 2 for a, b in zip(row[::2], row[1::2], strict=False)]
        for i, child in enumerate(row if merged else ()):
            s.line([(child, levels[level]), (child, levels[level + 1]), (merged[i // 2], levels[level + 1])],
                   "inside" if level < inner else "between", radius=scale * 6)
        if not merged:
            end = (row[0], y + scale * (head + 154))
            s.line([(row[0], levels[level]), end], "inside" if degree == 1 else "between")
        for center in row:
            s.circle(center, levels[level], scale * 5, "node")
        row, level = merged, level + 1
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


def _reduction(s: Figure, x: float, y: float, degree: int, strands: bool, output: str, *,
               cls: str = "title", **options) -> None:
    across, below = tree(s, x, y, degree, strands, **options)
    # The digits that change with the degree stand out.
    label = output if strands else [(output[:-2], ""), (output[-2:], "varies")]
    s.text(across, below + 23, label, cls, anchor="middle")


def _ranks(degree: int) -> str:
    return "1 rank" if degree == 1 else f"{degree} ranks"


def render_fold() -> None:
    output = outputs()
    title = "The same tree on one, two and four ranks"
    description = (
        "Sixteen selected tokens reduced on 1, 2 and 4 ranks. Top row, the usual practice: each "
        "rank reduces its tokens to one partial result, so the tree has one, two or four leaves "
        f"and the output is {', '.join(output[False, d] for d in DEGREES)}. Bottom row, SILKern: "
        "the tokens always form the same four strands and the same tree, only the rank boxes "
        f"around it change, and the output is {output[True, 1]} every time."
    )
    rows = ((False, "One partial result per rank, the usual practice"),
            (True, "SILKern: the same four strands, folded in half"))

    s = Figure(WIDE, 596, title, description, TREE_CSS)
    for column, degree in enumerate(DEGREES):
        x = 30 + column * (WIDE - TREE - 60) / 2
        s.text(x + TREE / 2, 30, _ranks(degree), "title", anchor="middle")
        for row, (strands, _) in enumerate(rows):
            _reduction(s, x, 104 + row * 276, degree, strands, output[strands, degree])
    for row, (_, heading) in enumerate(rows):
        s.line([(20, 52 + row * 276), (WIDE - 20, 52 + row * 276)])
        s.text(20, 84 + row * 276, heading, "title")
    s.save("fig-fold.svg")

    # On a phone the two reductions stand side by side, too small to name the ranks.
    n = Figure(NARROW, 530, title, description, TREE_CSS)
    scale = 0.56
    for column, (strands, heading) in enumerate(((False, "One partial per rank"), (True, "SILKern"))):
        x = 20 + column * (NARROW - TREE * scale - 40)
        n.text(x + TREE * scale / 2, 28, heading, "title", anchor="middle")
        for row, degree in enumerate(DEGREES):
            _reduction(n, x, 74 + row * 160, degree, strands, output[strands, degree],
                       cls="", scale=scale, named=False)
    for row, degree in enumerate(DEGREES):
        n.text(NARROW / 2, 64 + row * 160, _ranks(degree), "soft", anchor="middle")
    n.save("fig-fold-narrow.svg")


# The results: generated text and time ------------------------------------------------------

CHART_CSS = (
    ".grid{fill:none;stroke:var(--grid);stroke-width:1}"
    ".axis{fill:none;stroke:var(--frame);stroke-width:1.2}"
    ".ours{fill:none;stroke:var(--ours);stroke-width:4.4}"
    + "".join(f".r{n}{{fill:none;stroke:var(--gray-{i});stroke-width:2.4;stroke-linejoin:round}}"
              for i, n in enumerate((2, 4, 8), 1))
    + ".bar{fill:var(--ours)}"
)


def _heading(s: Figure, title: str, subtitle: str) -> None:
    s.text(s.width / 2, 30, title, "title", anchor="middle")
    s.text(s.width / 2, 57, subtitle, "soft", anchor="middle")


def render_text() -> None:
    record = _record("decode-qwen3-1.7b.json")
    total, steps = record["requests"], record["steps"]
    counts = {name: arm["identical_after_step"] for name, arm in record["arms"].items()}
    assert all(counts[f"strands/{ranks}"] == [total] * steps for ranks in (2, 4, 8))
    ends = [counts[f"per-rank/{ranks}"][-1] for ranks in (2, 4, 8)]
    title = "Generations still identical to one rank"
    description = (
        f"{total} greedy generations of {steps} tokens by Qwen3-1.7B with sparse attention, "
        "compared token by token with the same model on one rank. With SILKern all "
        f"{total} stay identical on 2, 4 and 8 ranks. With one partial result per rank the number "
        f"falls steadily: after {steps} tokens {ends[0]}, {ends[1]} and {ends[2]} are still "
        "identical on 2, 4 and 8 ranks."
    )

    def draw(s: Figure, left: float, right: float, bottom: float, *, every: int, key: float,
             gap: float, swatch: float) -> None:
        top = 92

        def at(token: float, count: float) -> tuple[float, float]:
            return left + (right - left) * token / steps, bottom - (bottom - top) * count / total

        for count in range(0, total + 1, total // 4):
            _, y = at(0, count)
            s.line([(left, y), (right, y)], "grid" if count else "axis")
            s.text(left - 10, y + 6, count, "mute", anchor="end")
        for token in range(0, steps + 1, every):
            s.text(at(token, 0)[0], bottom + 25, token, "mute", anchor="middle")
        s.text((left + right) / 2, bottom + 53, "generated tokens", anchor="middle")
        for name, cls in (("per-rank/2", "r2"), ("per-rank/4", "r4"), ("per-rank/8", "r8"),
                          ("strands/8", "ours")):
            s.line([at(0, total)] + [at(i, n) for i, n in enumerate(counts[name], 1)], cls)
        # The curves leave the upper right corner free, so their names go there.
        band = (bottom - top) / 4
        s.text(key, top + 27, "SILKern, on 2, 4 or 8 ranks")
        s.text(key, top + band + 26, "One partial result per rank")
        x = key
        for ranks in (2, 4, 8):
            y = top + band + 53
            s.line([(x, y - 6), (x + swatch, y - 6)], f"r{ranks}")
            x = s.text(x + swatch + 8, y, f"{ranks} ranks" if ranks == 8 or gap > 20 else ranks) + gap

    s = Figure(WIDE, 460, title, description, CHART_CSS)
    _heading(s, title, f"Qwen3-1.7B, {total} prompts, greedy decoding  •  Higher is better")
    draw(s, 50, 1096, 392, every=64, key=740, gap=26, swatch=34)
    s.save("fig-text.svg")

    n = Figure(NARROW, 460, title, description, CHART_CSS)
    _heading(n, title, f"Qwen3-1.7B, {total} prompts  •  Higher is better")
    draw(n, 38, 400, 392, every=128, key=196, gap=16, swatch=24)
    n.save("fig-text-narrow.svg")


def render_cost() -> None:
    panels = [
        (f"{name}, against {framework}", [
            (row, row["arms"]["gather_sdpa"]["us"] / row["arms"]["silkern"]["us"])
            for row in _record(record)["layer"]])
        for name, framework, record in (
            ("Apple M5 Max", "MLX", "cost-apple-m5-max.json"),
            ("NVIDIA T4", "PyTorch", "cost-nvidia-t4.json"))
    ]
    names = [
        f"{row['batch']} × {row['width']}" + (", float32" if row["dtype"] == "float32" else "")
        for row, _ in panels[0][1]
    ]
    title = "Speed of one selected-attention layer"
    subtitle = "against gathering the keys and values first  •  Higher is better"
    description = "Speedup of SILKern over gathering first. " + " ".join(
        f"{heading}: " + ", ".join(
            f"{name}, {speedup:.1f} times" for name, (_, speedup) in zip(names, rows, strict=True)) + "."
        for heading, rows in panels)
    longest = [max(speedup for _, speedup in rows) for _, rows in panels]
    start = 34 + max(map(measure, names))  # where the bars begin, right of their names

    def draw(s: Figure, left: float, y: float, rows: list, unit: float, *, named: bool = True) -> float:
        bottom = y + 34 * len(rows)
        s.line([(left + unit, y), (left + unit, bottom + 8)])
        s.text(left + unit, bottom + 27, "same speed", "mute", anchor="middle")
        for i, (name, (_, speedup)) in enumerate(zip(names, rows, strict=True)):
            middle = y + 34 * (i + 0.5)
            s.rect(left, middle - 10, speedup * unit, 20, "bar")
            s.text(left + speedup * unit + 8, middle + 6, f"{speedup:.1f}×")
            if named:
                s.text(left - 14, middle + 6, name, anchor="end")
        s.line([(left, y), (left, bottom)], "axis")
        return bottom

    s = Figure(WIDE, 340, title, description, CHART_CSS)
    _heading(s, title, subtitle)
    s.text(start - 14, 102, "queries × tokens", "soft", anchor="end")
    value, gap = 50, 34  # room for the value after the longest bar, and between the panels
    unit = (WIDE - start - 2 * value - gap - 10) / sum(longest)  # one scale for both
    left = start
    for (heading, rows), most in zip(panels, longest, strict=True):
        s.text(left, 102, heading)
        draw(s, left, 120, rows, unit, named=left == start)
        left += most * unit + value + gap
    s.save("fig-cost.svg")

    n = Figure(NARROW, 590, title, description, CHART_CSS)
    n.text(NARROW / 2, 30, title, "title", anchor="middle")
    n.text(NARROW / 2, 57, "against gathering first  •  Higher is better", "soft", anchor="middle")
    y = 102
    for heading, rows in panels:
        n.text(16, y, heading)
        y = draw(n, start, y + 16, rows, (NARROW - 10 - start - value) / max(longest)) + 74
    n.save("fig-cost-narrow.svg")


if __name__ == "__main__":
    render_fold()
    render_text()
    render_cost()

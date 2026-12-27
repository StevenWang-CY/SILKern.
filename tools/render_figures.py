"""Render SILKern's six figures, each for a wide page and for a phone.

    python -m pip install -e ".[dev]"
    python tools/render_figures.py

The numbers in ``fig-fold``, ``fig-system`` and ``fig-localize`` are computed here by the
reference. ``fig-text`` and ``fig-cost`` plot records from ``evidence/``; this script measures nothing.
"""

from __future__ import annotations

import json
import math
import random

from figure_style import NARROW, WIDE, Figure, formula, measure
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


# The system: one query on two ranks ---------------------------------------------------------

#: What the selector chose, tokens in a block, and the physical blocks of each rank's cache.
ROW, BLOCK, TABLES = [130, 5, 8, 7, -1, 262], 64, ([11, 2, 7], [4, 9, 6])
TOKENS = [(token, token % 4 if token >= 0 else None) for token in ROW]  # each with its strand
SYSTEM_CSS = TREE_CSS + (
    ".kernel{fill:var(--kernel);stroke:var(--ours);stroke-width:1.5}"
    ".outside{fill:var(--paper);stroke:var(--edge);stroke-width:1.4;stroke-linejoin:round}"
    ".cells{fill:var(--paper);stroke:var(--frame);stroke-width:1.1}.tint{stroke:none}"
    ".cut{fill:none;stroke:var(--rule);stroke-width:1}"
    ".flow{fill:none;stroke:var(--arrow);stroke-width:2.8}.flow-head{fill:var(--arrow)}"
)


def _located(rank: int) -> tuple[list[tuple[int, int | None]], list[int]]:
    """The slots of ``ROW`` on one of two ranks, each with its strand, and the count per strand."""
    (slots,), (counts,) = localize_reference(
        [0], [TABLES[rank]], [ROW], block_size=BLOCK, dcp_size=2, dcp_rank=rank, strands=4)
    strands = [rank + 2 * part for part, count in enumerate(counts) for _ in range(count)]
    return list(zip(slots, strands + [None] * (len(slots) - len(strands)), strict=True)), counts


def _strip(s: Figure, x: float, y: float, cells: list, width: float, height: float = 30, *,
           down: bool = False) -> None:
    """Cells side by side around ``x``, or below each other. Each is a text and a strand, or None."""
    count = len(cells)
    left = x - width * (1 if down else count) / 2
    corners = [(left, y + i * height) if down else (left + i * width, y) for i in range(count)]
    s.rect(left, y, width * (1 if down else count), height * (count if down else 1), "cells")
    for (across, below), (_, strand) in zip(corners, cells, strict=True):
        if strand is not None:
            s.rect(across + 0.5, below + 0.5, width - 1, height - 1, f"{HUES[strand]} tint")
        if (across, below) != corners[0]:
            end = (across + width - 0.5, below) if down else (across, below + height - 0.5)
            s.line([(across + 0.5 * down, below + 0.5 * (not down)), end], "cut")
    for (across, below), (value, _) in zip(corners, cells, strict=True):
        if value is not None:
            text, cls = ("−1", "mute") if value == -1 else (value, "")
            s.text(across + width / 2, below + height / 2 + 6, text, cls, anchor="middle")


def _box(s: Figure, x: float, y: float, width: float, name: str | list) -> None:
    s.rect(x - width / 2, y, width, 34, "kernel", rx=6)
    s.text(x, y + 23, name, anchor="middle")


def _selection(s: Figure, x: float, cell: float) -> None:
    """From the query down to the row of selected tokens, which ends at ``y = 138``."""
    s.text(x, 24, [("query ", ""), *formula("q")], anchor="middle")
    s.arrow([(x, 33), (x, 51)], "flow")
    s.polygon([(x - 135, 52), (x + 135, 52), (x + 107, 86), (x - 107, 86)], "outside")
    s.text(x, 75, "sparse selector", anchor="middle")
    s.arrow([(x, 87), (x, 107)], "flow")
    _strip(s, x, 108, TOKENS, cell)
    s.text(x - 3 * cell - 10, 129, formula("t"), anchor="end")


def _rank(s: Figure, a: float, top: float, rank: int, left: float, right: float, *, box: float,
          cell: float, cache: float, apart: float) -> None:
    """What one rank does, down the axis ``a``, and its cache. The result leaves at ``top + 308``."""
    located, counts = _located(rank)
    s.rect(left, top, right - left, 324, "rank", rx=8)
    s.text(left + 14, top + 27, f"rank {rank}")
    for y, source in ((top + 63, f"P_{rank}"), (top + 175, "q")):  # Two inputs from the left.
        s.text(left + 14, y + 6, formula(source))
        s.arrow([(left + 38, y), (a - box / 2 - 1, y)], "flow")

    _box(s, a, top + 46, box, "localize")
    s.arrow([(a, top + 81), (a, top + 103)], "flow")
    _strip(s, a, top + 104, located, cell)
    s.text(a - 3 * cell - 10, top + 125, formula(f"s_{rank}"), anchor="end")
    s.text(a + 3 * cell + 10, top + 125, formula(f"n_{rank} = ({counts[0]}, {counts[1]})"))
    s.arrow([(a, top + 135), (a, top + 157)], "flow")
    _box(s, a, top + 158, box, "attend")

    edge = right - 14 - 5 * cache - 46  # The cache shows the beginning of every block.
    s.rect(edge, top + 140, right - 14 - edge, 104, "cells", rx=6)
    s.text((edge + right - 14) / 2, top + 162, "KV cache", anchor="middle")
    for i, block in enumerate(sorted(TABLES[rank])):
        y, held = top + 173 + 22 * i, {slot: strand for slot, strand in located if slot // BLOCK == block}
        s.text(edge + 30, y + 12, block, "mute", anchor="end", size=15)
        _strip(s, edge + 37 + 2.5 * cache, y, [(None, held.get(block * BLOCK + j)) for j in range(5)],
               cache, 15)
    s.text((edge + right - 14) / 2, top + 264, "read in place", "soft", anchor="middle")
    s.arrow([(edge - 1, top + 175), (a + box / 2 + 1, top + 175)], "flow")

    for x, strand in ((a - apart, rank), (a + apart, rank + 2)):  # A partial result for each strand.
        s.arrow([(x, top + 193), (x, top + 213)], "flow")
        _strip(s, x, top + 214, [(formula(name), strand) for name in "mNZ"], apart / 2, 28)
        s.line([(x, top + 242), (x, top + 258), (a, top + 258)], "inside", radius=5)
    s.line([(a, top + 258), (a, top + 278)], "inside")
    s.circle(a, top + 258, 5, "node")
    s.text(a - apart - 12, top + 264, "fold", anchor="end")
    _strip(s, a, top + 278, [(formula(f"{name}_{rank}"), None) for name in "mNZ"], 40)


def render_system() -> None:
    title = "One query on two ranks"
    found = [", ".join(str(slot) for slot, strand in _located(rank)[0] if strand is not None)
             for rank in (0, 1)]
    description = (
        f"A selector chooses the tokens {', '.join(str(t) for t in ROW if t >= 0)} for a query, and "
        "two ranks get the same row. On each rank, localize turns the tokens the rank stores into "
        f"slots of its cache, grouped by strand: {found[0]} on rank 0 and {found[1]} on rank 1. "
        "Attend reads keys and values at these slots in place and computes a partial result for "
        "each strand: the largest logit m, the weighted sum of the values N and the sum of the "
        "weights Z. The rank folds its partial results into one, and combine joins those of both "
        "ranks and divides N by Z."
    )
    s = Figure(WIDE, 624, title, description, SYSTEM_CSS)
    middle = WIDE / 2
    _selection(s, middle, 46)
    s.text(middle + 150, 129, "the same row on every rank", "soft")
    s.line([(middle, 139), (middle, 160)], "flow")
    for rank, left in enumerate((40, 580)):
        a = left + 190
        _rank(s, a, 184, rank, left, left + 500, box=232, cell=38, cache=13, apart=62)
        s.arrow([(middle, 160), (a, 160), (a, 229)], "flow", radius=8)
        s.arrow([(a, 493), (a, 533)], "flow")
    _box(s, middle, 534, WIDE - 80, [("combine:   ", ""), *formula(
        "m = max_r m_r,   N = Σ_r exp(m_r − m) N_r,   Z = Σ_r exp(m_r − m) Z_r,   y = N / Z")])
    s.arrow([(middle, 569), (middle, 589)], "flow")
    s.text(middle, 609, [("output ", ""), *formula("y"), (", the same bits on 1 to 32 ranks", "")],
           anchor="middle")
    s.save("fig-system.svg")

    n = Figure(NARROW, 1040, title, description, SYSTEM_CSS)
    middle, a, left, right = NARROW / 2, 172, 24, NARROW - 24
    _selection(n, middle, 46)
    n.line([(middle, 139), (middle, 160)], "flow")
    for rank, top in enumerate((184, 548)):
        _rank(n, a, top, rank, left, right, box=190, cell=33, cache=11, apart=54)
    n.arrow([(middle, 160), (a, 160), (a, 229)], "flow", radius=8)
    n.arrow([(middle, 160), (right + 12, 160), (right + 12, 611), (a + 96, 611)], "flow", radius=8)
    n.arrow([(a, 493), (a, 528), (left - 12, 528), (left - 12, 933), (left - 1, 933)], "flow", radius=8)
    n.arrow([(a, 857), (a, 895)], "flow")
    n.rect(left, 896, right - left, 84, "kernel", rx=6)
    n.text(middle, 919, [("combine:   ", ""), *formula("m = max_r m_r,   y = N / Z")], anchor="middle")
    n.text(middle, 945, formula("N = Σ_r exp(m_r − m) N_r"), anchor="middle")
    n.text(middle, 970, formula("Z = Σ_r exp(m_r − m) Z_r"), anchor="middle")
    n.arrow([(middle, 981), (middle, 1001)], "flow")
    n.text(middle, 1022, [("output ", ""), *formula("y"), (", the same bits on 1 to 32 ranks", "")],
           anchor="middle")
    n.save("fig-system-narrow.svg")


# The slots: the same row on rank 0 ----------------------------------------------------------

LOCALIZE_CSS = SYSTEM_CSS + "".join(
    f".to-{hue}{{fill:none;stroke:var(--{hue});stroke-width:2}}.to-{hue}-head{{fill:var(--{hue})}}"
    for hue in HUES)


def render_localize() -> None:
    kept = {i: strand for i, (token, strand) in enumerate(TOKENS) if token >= 0 and token % 2 == 0}
    (found,), _ = localize_reference([0], [TABLES[0]], [ROW], block_size=BLOCK, dcp_size=2, dcp_rank=0)
    local, slots = ([(None, None)] * len(ROW) for _ in range(2))
    for (i, strand), slot in zip(kept.items(), found[: len(kept)], strict=True):
        local[i], slots[i] = (ROW[i] // 2, strand), (slot, strand)
    grouped, counts = _located(0)
    places = {i: grouped.index(slots[i]) for i in kept}
    holds = {ROW[i] // 2 // BLOCK: strand for i, strand in kept.items()}
    table = [(block, holds[local_block]) for local_block, block in enumerate(TABLES[0])]
    first, second, third = (", ".join(str(cells[i][0]) for i in kept) for cells in (TOKENS, local, slots))
    title = "How localize finds the slots of a rank"
    description = (
        f"Rank 0 of two stores the tokens {first} of the row. They are its local positions {second}, and "
        f"its block table turns those into the slots {third}. The slots are then grouped by strand: "
        f"{', '.join(str(slot) for slot, strand in grouped if strand is not None)}."
    )
    own, find = formula("if t mod D = r"), formula("b, o = divmod(ℓ, S)")
    count = formula(f"n = ({counts[0]}, {counts[1]})")

    s = Figure(WIDE, 316, title, description, LOCALIZE_CSS)
    top, cell, high, gap = 92, 56, 30, 34
    rows = [top + (i + 0.5) * high for i in range(len(ROW))]

    def column(left: float, name: str, cells: list) -> float:
        s.text(left + cell / 2, top - 14, formula(name), anchor="middle")
        _strip(s, left + cell / 2, top, cells, cell, high, down=True)
        return left + cell

    def step(left: float, width: float, *lines: list) -> float:
        """A box between two columns, with an arrow in and out for each token that is kept."""
        s.rect(left + gap, top, width, high * len(ROW), "kernel", rx=6)
        for i, line in enumerate(lines):
            s.text(left + gap + width / 2, rows[2] + 7 + 28 * i, line, anchor="middle")
        for i in kept:
            s.arrow([(left + 1, rows[i]), (left + gap - 1, rows[i])], "flow")
            s.arrow([(left + gap + width + 1, rows[i]), (left + width + 2 * gap - 1, rows[i])], "flow")
        return left + width + 2 * gap

    right = step(column(82, "t", TOKENS), 150, own, formula("ℓ = t // D"))
    left = column(right, "ℓ", local)
    middle = left + gap + 105
    _strip(s, middle, top - 56, table, 46, 25)
    s.text(middle - 79, top - 38, formula("P"), anchor="end")
    s.arrow([(middle, top - 30), (middle, top - 1)], "flow")
    right = column(step(left, 210, find, formula("a = P[b] S + o")), "a", slots)
    left = right + 150
    for i, place in places.items():
        s.arrow([(right + 1, rows[i]), (left - 1, rows[place])], f"to-{HUES[kept[i]]}")
    s.text((right + left) / 2, top + high * len(ROW) + 26, "grouped by strand", "soft", anchor="middle")
    s.text(column(left, "s", grouped) + 12, rows[1] + 6, count)
    s.save("fig-localize.svg")

    n = Figure(NARROW, 440, title, description, LOCALIZE_CSS)
    x, cell = 178, 44
    columns = [x + (i - 2.5) * cell for i in range(len(ROW))]
    for y, name, cells in ((20, "t", TOKENS), (132, "ℓ", local), (270, "a", slots), (364, "s", grouped)):
        _strip(n, x, y, cells, cell)
        n.text(x - 3 * cell - 10, y + 21, formula(name), anchor="end")
    _box(n, x, 76, 6 * cell, [*own, (":   ", ""), *formula("ℓ = t // D")])
    n.rect(x - 3 * cell, 188, 6 * cell, 58, "kernel", rx=6)
    n.text(x, 212, find, anchor="middle")
    n.text(x, 236, formula("a = P[b] S + o"), anchor="middle")
    for i in kept:
        for start, end in ((51, 75), (111, 131), (163, 187), (247, 269)):
            n.arrow([(columns[i], start), (columns[i], end)], "flow")
    _strip(n, 372, 180, table, 40, 25, down=True)
    n.text(372, 168, formula("P"), anchor="middle")
    n.arrow([(351, 217), (x + 3 * cell + 1, 217)], "flow")
    for i, place in places.items():
        n.arrow([(columns[i], 301), (columns[place], 363)], f"to-{HUES[kept[i]]}")
    n.text(x + 3 * cell + 10, 385, count)
    n.text(x, 422, "grouped by strand", "soft", anchor="middle")
    n.save("fig-localize-narrow.svg")


# The arithmetic: eight tokens of one strand ------------------------------------------------

ATTEND_CSS = SYSTEM_CSS + (
    ".pale{stroke:none;opacity:.75}.row{fill:none;stroke:var(--frame);stroke-width:.8}"
    ".run{fill:none;stroke:var(--paper);stroke-width:1.4}"
)
HEIGHT, RUN = 25, 26  # a token's row, and a run of its channels


def _tokens(s: Figure, x: float, y: float, name: str, *, runs: bool = False) -> float:
    """Eight tokens below each other, named in their cells or, with runs, beside them."""
    width = 8 * RUN if runs else 46
    s.rect(x, y, width, 8 * HEIGHT, "cells")
    s.rect(x + 0.5, y + 0.5, width - 1, 8 * HEIGHT - 1, "green pale")
    for i in range(1, 8):
        if runs:
            s.line([(x + i * RUN, y + 1), (x + i * RUN, y + 8 * HEIGHT - 1)], "run")
    for i in range(1, 8):
        s.line([(x, y + i * HEIGHT), (x + width, y + i * HEIGHT)], "row")
    for i in ((1, 8) if runs else range(1, 9)):
        at = (x - 10, "end") if runs else (x + width / 2, "middle")
        s.text(at[0], y + (i - 0.5) * HEIGHT + 5.5, formula(f"{name}_{i}"), anchor=at[1])
    return x + width


def _weights(s: Figure, x: float, y: float, width: float, height: float) -> None:
    s.rect(x, y, width, height, "kernel", rx=6)
    s.text(x + width / 2, y + height / 2 - 8, formula("m′ = max(m, z_1, …, z_8)"), anchor="middle")
    s.text(x + width / 2, y + height / 2 + 20, formula("w_i = exp(z_i − m′)"), anchor="middle")


def _logits(s: Figure, x: float, y: float, gap: float) -> float:
    """From the query and eight keys to eight logits. Returns the right edge."""
    center, middle = x + 4 * RUN, y + 4 * HEIGHT
    s.text(center, y - 68, "32 runs of channels", "soft", anchor="middle")
    _strip(s, center, y - 56, [(None, None)] * 8, RUN, HEIGHT)
    s.text(x - 10, y - 38, formula("q"), anchor="end")
    s.arrow([(center, y - 30), (center, y - 1)], "flow")
    right = _tokens(s, x, y, "k", runs=True)
    s.text(center, y + 8 * HEIGHT + 24, "one sum per run, left to right", "soft", anchor="middle")
    s.arrow([(right + 1, middle), (right + gap - 1, middle)], "flow")
    s.rect(right + gap, y, 58, 8 * HEIGHT, "kernel", rx=6)
    s.text(right + gap + 29, middle + 6, "fold", anchor="middle")
    s.arrow([(right + gap + 59, middle), (right + 2 * gap + 57, middle)], "flow")
    return _tokens(s, right + 2 * gap + 58, y, "z")


def _values(s: Figure, x: float, y: float, *, side: int = 1) -> None:
    """The running values pass eight tokens, one after the other. ``side`` is where the sum is named."""
    center = x + 4 * RUN
    _strip(s, center, y - 56, [(None, None)] * 8, RUN, HEIGHT)
    s.text(x - 10, y - 38, formula("N"), anchor="end")
    s.arrow([(center, y - 30), (center, y - 1)], "flow")
    s.text(center + 12, y - 9, formula("× exp(m − m′)"))
    _tokens(s, x, y, "v", runs=True)
    s.arrow([(center, y + 8 * HEIGHT + 1), (center, y + 8 * HEIGHT + 35)], "flow")
    s.text(center + 12 * side, y + 8 * HEIGHT + 24, formula("+ w_1 v_1 + … + w_8 v_8"),
           anchor="start" if side > 0 else "end")
    _strip(s, center, y + 8 * HEIGHT + 36, [(None, None)] * 8, RUN, HEIGHT)
    s.text(x - 10, y + 8 * HEIGHT + 54, formula("N′"), anchor="end")


def render_attend() -> None:
    title = "How attend adds eight tokens of a strand"
    description = (
        "The query and the keys of eight tokens are cut into 32 runs of channels. Every run is summed "
        "on its own, and the 32 sums of a token fold into its logit z. The peak m becomes the largest "
        "logit so far, and a token's weight w is the exponential of its logit minus the peak. The "
        "running values N are scaled to the new peak, then take in the weighted values of the eight "
        "tokens one after another. The running weight Z is scaled in the same way and takes in the "
        "sum of the eight weights."
    )
    total = formula("Z′ = fma(Z, exp(m − m′), w_1 + … + w_8)")
    s = Figure(WIDE, 380, title, description, ATTEND_CSS)
    top, gap = 92, 34
    middle = top + 4 * HEIGHT
    right = _logits(s, 58, top, gap)
    s.arrow([(right + 1, middle), (right + gap - 1, middle)], "flow")
    left, right = right + gap, right + gap + 208
    _weights(s, left, top, 208, 8 * HEIGHT)
    s.text((left + right) / 2, top + 8 * HEIGHT + 54, total, anchor="middle")
    s.arrow([(right + 1, middle), (right + gap - 1, middle)], "flow")
    right = _tokens(s, right + gap, top, "w")
    s.arrow([(right + 1, middle), (right + 65, middle)], "flow")
    _values(s, right + 66, top)
    s.save("fig-attend.svg")

    n = Figure(NARROW, 806, title, description, ATTEND_CSS)
    right = _logits(n, 38, top, 22)
    n.arrow([(right - 23, top + 8 * HEIGHT + 1), (right - 23, 339)], "flow")
    _weights(n, 24, 340, right - 24, 68)
    n.arrow([(63, 409), (63, 497)], "flow")
    _tokens(n, 40, 498, "w")
    n.arrow([(87, 498 + 4 * HEIGHT), (right - 8 * RUN - 1, 498 + 4 * HEIGHT)], "flow")
    _values(n, right - 8 * RUN, 498, side=-1)
    n.text(NARROW / 2, 790, total, anchor="middle")
    n.save("fig-attend-narrow.svg")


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
    render_system()
    render_localize()
    render_attend()
    render_text()
    render_cost()

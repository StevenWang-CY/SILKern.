"""Render the two method figures. Every number in them comes from the oracle.

    python -m pip install -e ".[docs]"
    python tools/render_diagrams.py
"""

from __future__ import annotations

import random

from figure_style import CAPTION, NARROW, NOTE, VALUE, WIDTH, Figure, measure

from silkern import attend_reference, combine_reference, localize_reference
from silkern.float32 import single

HUES = ("blue", "orange", "green", "violet")  # one per strand
#: The strand of each of sixteen selected tokens, in the selector's order.
SELECTION = (0, 2, 1, 3, 3, 0, 1, 2, 2, 1, 0, 3, 1, 3, 2, 0)
DEGREES = (1, 2, 4)


def _worked_attention() -> dict[tuple[str, int], str]:
    """One output channel of a small random example, reduced both ways at every degree."""
    rng = random.Random(0)
    tokens = [strand + 4 * rng.randrange(8) for strand in SELECTION]

    def draw() -> list[list[float]]:
        return [[single(rng.gauss(0, 1.2)) for _ in range(32)]]

    keys, values, query = [draw() for _ in range(32)], [draw() for _ in range(32)], [draw()]
    shown = {}
    for name, strands in (("usual", None), ("strands", 4)):
        for degree in DEGREES:
            partials = [
                attend_reference(
                    query, keys[rank::degree], values[rank::degree],
                    *localize_reference(
                        [0], [list(range(8))], [tokens], block_size=4, dcp_size=degree,
                        dcp_rank=rank, strands=strands))
                for rank in range(degree)
            ]
            shown[name, degree] = f"{combine_reference(partials)[0][0][10]:.8f}"
    assert len({shown["usual", d] for d in DEGREES}) == 3
    assert {shown["strands", d] for d in DEGREES} == {shown["usual", 4]}
    return shown


CELL, TRACK, GAP = 15, 60, 24  # a token, a strand of four, the space between strands
CELL_WIDTH = 4 * TRACK + 3 * GAP


def _reduction(s: Figure, x: float, y: float, degree: int, strands: bool, value: str) -> None:
    """One reduction: ranks as boxes, tokens as cells, partial results as dots."""
    leaves = 4 if strands else degree
    centers = [x + TRACK / 2 + i * (TRACK + GAP) for i in range(4)]  # strands 0, 2, 1, 3
    order = (0, 2, 1, 3)
    levels = [y + 78, y + 116, y + 154]
    # Rank boxes: each holds its tokens and every node it can compute alone.
    share = 4 // degree
    depth = {4: 2, 2: 1, 1: 0}[share] if strands else 0
    for rank in range(degree):
        left = centers[rank * share] - TRACK / 2 - 10
        right = centers[rank * share + share - 1] + TRACK / 2 + 10
        s.rect(left, y, right - left, levels[depth] + 17 - y, "rank", rx=6)
        s.text((left + right) / 2, y + 21, f"rank {order[rank * share]}" if degree > 1 else "rank 0",
               size=NOTE, anchor="middle", cls="soft")
    # Tokens: each leaf's tokens in the selector's order, colored by strand.
    nodes = []
    for leaf in range(leaves):
        span = 4 // leaves
        members = {order[leaf * span + i] for i in range(span)}
        tokens = [strand for strand in SELECTION if strand in members]
        middle = sum(centers[leaf * span : leaf * span + span]) / span
        start = middle - len(tokens) * CELL / 2
        for i, strand in enumerate(tokens):
            s.rect(start + i * CELL, y + 32, CELL, CELL + 2, f"{HUES[strand]} token")
        s.line([(middle, y + 32 + CELL + 2), (middle, levels[0])], cls="edge", collide=False)
        nodes.append(middle)
    # The tree: neighbours in this drawing are strands v and v + n/2.
    row, level = nodes, 0
    while len(row) > 1:
        merged = [(a + b) / 2 for a, b in zip(row[::2], row[1::2], strict=True)]
        inside = strands and level < depth
        for i, center in enumerate(merged):
            for child in row[2 * i : 2 * i + 2]:
                s.line([(child, levels[level]), (child, levels[level + 1]), (center, levels[level + 1])],
                       cls="edge" if inside else "crossing", radius=6, collide=False)
        for center in row:
            s.circle(center, levels[level], 5, "node")
        row, level = merged, level + 1
    s.line([(row[0], levels[level]), (row[0], y + 186)], cls="crossing" if degree > 1 else "edge",
           collide=False)
    s.circle(row[0], levels[level], 5, "node")
    # The digits that depend on the degree are set apart; each number is one word to the checks.
    width, tail = measure(value, VALUE), measure(value[-2:], VALUE)
    left = row[0] - width / 2
    s.text(left, y + 208, value[:-2] if not strands else value, size=VALUE)
    if not strands:
        s.text(left + width - tail, y + 208, value[-2:], size=VALUE, cls="orange tint", collide=False)


FOLD_CSS = (
    ".rank{fill:var(--ground-b);stroke:var(--wire);stroke-width:1.1}"
    ".token{fill:var(--w);stroke:var(--c);stroke-width:1.1}"
    ".edge{fill:none;stroke:var(--outline);stroke-width:1.6}"
    ".crossing{fill:none;stroke:var(--flow);stroke-width:3.4}"
    ".node{fill:var(--outline)}"
)
TITLES = (
    ("usual", "One partial result per rank, the usual practice"),
    ("strands", "SILKern: the same four strands, folded in half"),
)


def render_fold() -> None:
    values = _worked_attention()
    description = (
        "Sixteen selected tokens reduced on 1, 2 and 4 ranks. Top row, the usual practice: each "
        "rank reduces all its tokens to one partial result, so the tree has one, two or four "
        f"leaves and the output is {', '.join(values['usual', d] for d in DEGREES)}. Bottom row, "
        "SILKern: the tokens always form the same four strands and the same tree, only the rank "
        f"boxes around it change, and the output is {values['strands', 1]} every time."
    )
    pitch, top = (WIDTH - CELL_WIDTH - 60) / 2, 70
    s = Figure(WIDTH, 598, "The same tree on one, two and four ranks", description)
    s.readme = True
    s.raw(f"<style>{FOLD_CSS}</style>")
    for column, degree in enumerate(DEGREES):
        x = 30 + column * pitch
        s.text(x + CELL_WIDTH / 2, 30, "1 rank" if degree == 1 else f"{degree} ranks",
               size=CAPTION, anchor="middle")
        for row, (name, _) in enumerate(TITLES):
            _reduction(s, x, top + 36 + row * 274, degree, name == "strands", values[name, degree])
    for row, (_, title) in enumerate(TITLES):
        s.text(20, top + 16 + row * 274, title, size=CAPTION)
        s.rule(20, WIDTH - 20, top - 16 + row * 274, cls="rule")
    s.save("fig-fold.svg")

    n = Figure(NARROW, 1700, "The same tree on one, two and four ranks, narrow", description)
    n.readme = True
    n.raw(f"<style>{FOLD_CSS}</style>")
    y = 28
    for name, title in TITLES:
        n.text(14, y, title if name == "strands" else "One partial result per rank, as usual",
               size=CAPTION)
        for degree in DEGREES:
            y += 38
            n.text(NARROW / 2, y, "1 rank" if degree == 1 else f"{degree} ranks", size=NOTE,
                   anchor="middle")
            _reduction(n, (NARROW - CELL_WIDTH) / 2, y + 14, degree, name == "strands",
                       values[name, degree])
            y += 226
        y += 50
    n.save("fig-fold-narrow.svg")


if __name__ == "__main__":
    render_fold()

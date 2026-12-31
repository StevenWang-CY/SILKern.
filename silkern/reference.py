"""The contract, as the slowest and most obviously correct code in the package.

Three functions define SILKern. Every backend must return what they return: the
same integers from :func:`localize_reference`, and the same 32 bits per value
from :func:`attend_reference` and :func:`combine_reference`.

**Localize** turns the global token positions a selector chose into slots of one
rank's paged KV cache. Position ``t`` survives when it is nonnegative, its owner
``(t // interleave) % dcp_size`` is this rank, and its local block is mapped.
Survivors are grouped by strand and keep the selector's order inside each strand.

**Attend** deals the tokens of a strand to its two chains, eight at a time and in
that order. The exponential of a logit is a number near 1 times a power of two. A chain
keeps the largest of these powers, and relative to it a running sum of the weights and
one of the weighted values. Then the two chains are merged.

**Combine** folds partial results in half: the first half onto the second, until
one is left. Strands ``v`` and ``v + n/2`` meet at every level, so the strands
of one rank always form a complete subtree. The degree of parallelism decides
where a node of the tree is evaluated, never which nodes there are.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from itertools import accumulate
from numbers import Integral
from typing import Any, NamedTuple

from silkern.errors import SilkernError
from silkern.float32 import fma, power_of_two, settle, single, split
from silkern.geometry import MAX_ROW_WIDTH, MAX_STRANDS, Geometry

#: Partial sums a dot product is split into; the width of a SIMD group or warp.
LANES = 32
#: Tokens a chain takes in at a time.
CHUNK = 8
#: Chains that the chunks of a strand go to in turn. No number of ranks cuts a strand, so
#: how it is summed is free to choose, and two threads can share the work on it.
CHAINS = 2


class Partial(NamedTuple):
    """Attention over some of the strands, before normalization.

    The leading axis of each field holds ``parts`` subtrees that are still to be
    folded together. Part ``p`` covers every segment ``s`` of the localized rows with
    ``s % parts == p``. If there are more parts than segments, every part is a chain, and
    part ``p`` belongs to segment ``p % segments``. A field gathered from several ranks
    holds them on that axis, one folded part each, in rank order.
    """

    #: Weighted values, ``(parts, batch, heads, value_dim)``.
    values: Any
    #: Sum of the weights, ``(parts, batch, heads)``.
    weight: Any
    #: The largest logit, as an integer power of two that weights are relative to: ``exp(logit)``
    #: is within a factor of 2**0.5 of ``2**peak``, or of 2 with ``portable=False``. ``-inf`` when
    #: nothing was selected.
    peak: Any


def _rows(name: str, value: Iterable) -> list[list[int]]:
    """A nonempty rectangular list of integer rows, or a SilkernError."""
    try:
        rows = [list(row) for row in value]
    except TypeError as exc:
        raise SilkernError(f"{name} must be a sequence of integer rows") from exc
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise SilkernError(f"{name} must be nonempty and rectangular")
    for row in rows:
        for item in row:
            if not isinstance(item, Integral) or isinstance(item, bool):
                raise SilkernError(f"{name} must contain integers, not {type(item).__name__}")
    return [[int(item) for item in row] for row in rows]


def localize_reference(
    req_ids: Iterable[int],
    block_table: Iterable[Iterable[int]],
    tokens: Iterable[Iterable[int]],
    *,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    dcp_interleave: int = 1,
    strands: int | None = None,
    max_ranks: int | None = None,
) -> tuple[list[list[int]], list]:
    """Slots of the selected tokens this rank stores, and how many there are.

    Returns ``(slots, counts)``. Row ``i`` of ``slots`` is as wide as row ``i`` of
    ``tokens``: survivors first, then ``-1``. Without ``strands`` they form one
    segment and ``counts[i]`` is its length. With ``strands`` they form
    ``strands // dcp_size`` consecutive segments, and ``counts[i]`` lists their
    lengths. A token is dropped, not an error, when it is negative, belongs to
    another rank, names a request outside the table, or falls in a block that is
    beyond the table or has a negative entry.

    ``max_ranks`` is the largest number of ranks that has to agree, by default as many
    as there are strands. With a smaller one, several strands share every run of
    ``dcp_interleave`` tokens, and neighbors fall into different strands.
    """
    geometry = Geometry.of(
        block_size=block_size, dcp_size=dcp_size, dcp_rank=dcp_rank,
        dcp_interleave=dcp_interleave, strands=strands, max_ranks=max_ranks,
    )
    runs = geometry.segments // geometry.split
    table = _rows("block_table", block_table)
    selection = _rows("tokens", tokens)
    requests = _rows("req_ids", [req_ids])[0]
    if len(requests) != len(selection):
        raise SilkernError("req_ids must contain one request id per row")
    if len(selection[0]) > MAX_ROW_WIDTH:
        raise SilkernError(f"row width exceeds {MAX_ROW_WIDTH}")

    slots, counts = [], []
    for request, row in zip(requests, selection, strict=True):
        segments: list[list[int]] = [[] for _ in range(geometry.segments)]
        blocks = table[request] if 0 <= request < len(table) else []
        for token in row:
            if token < 0:
                continue
            group, lane = divmod(token, geometry.dcp_interleave)
            period, owner = divmod(group, geometry.dcp_size)
            local = period * geometry.dcp_interleave + lane
            block, offset = divmod(local, geometry.block_size)
            if owner == geometry.dcp_rank and block < len(blocks) and blocks[block] >= 0:
                slot = blocks[block] * geometry.block_size + offset
                segments[period % runs + token % geometry.split * runs].append(slot)
        kept = [slot for segment in segments for slot in segment]
        slots.append(kept + [-1] * (len(row) - len(kept)))
        counts.append([len(segment) for segment in segments] if strands is not None else len(kept))
    return slots, counts


def check_attention(
    *, heads: int, groups: int, key_dim: int, value_dim: int, segments: int
) -> None:
    """Raise a SilkernError for shapes that no backend's ``attend`` accepts."""
    if heads % groups or key_dim % LANES or value_dim % LANES:
        raise SilkernError(
            f"heads must be a multiple of groups, and key_dim and value_dim of {LANES}")
    if segments & (segments - 1) or segments > MAX_STRANDS:
        raise SilkernError(f"counts must have a power of two of segments, at most {MAX_STRANDS}")


def _dot(query: Sequence[float], key: Sequence[float]) -> float:
    """Each lane sums its own run of channels; the lanes then fold in half."""
    run = len(query) // LANES
    sums = []
    for lane in range(LANES):
        total = 0.0
        for channel in range(lane * run, (lane + 1) * run):
            total = fma(query[channel], key[channel], total)
        sums.append(total)
    while len(sums) > 1:
        half = len(sums) // 2
        sums = [single(sums[i] + sums[i + half]) for i in range(half)]
    return sums[0]


def _chain(
    query: Sequence[float], keys: Sequence, values: Sequence, slots: Sequence[int], dim: int,
    first: int,
) -> tuple[list[float], float, float]:
    """One head over one chain of a strand: ``(weighted values, weight, peak)``."""
    total, weight, peak = [0.0] * dim, 0.0, -math.inf
    for start in range(first * CHUNK, len(slots), CHAINS * CHUNK):
        chunk = slots[start : start + CHUNK]
        exponentials = [split(_dot(query, keys[slot])) for slot in chunk]
        top = max(peak, *(n for _, n in exponentials if n == n), -math.inf)
        weights = [p * power_of_two(n - top) for p, n in exponentials]
        rescale, peak = power_of_two(peak - top), top
        total = [settle(single(v * rescale)) for v in total]
        for slot, w in zip(chunk, weights, strict=True):
            total = [fma(w, v, t) for v, t in zip(values[slot], total, strict=True)]
        added = 0.0
        for w in weights:
            added = single(added + w)
        weight = fma(weight, rescale, added)
    return total, weight, peak


def attend_reference(
    queries: Sequence, keys: Sequence, values: Sequence, slots: Sequence, counts: Sequence,
    *, scale: float | None = None,
) -> Partial:
    """Attention of each query over its localized slots, one part per strand.

    ``queries`` is ``(batch, heads, key_dim)``; ``keys`` and ``values`` are the
    cache, ``(slots, groups, dim)``, with ``heads`` a multiple of ``groups`` and
    both dimensions a multiple of 32. ``scale`` defaults to ``key_dim ** -0.5``.
    """
    heads, groups = len(queries[0]), len(keys[0])
    key_dim, value_dim = len(keys[0][0]), len(values[0][0])
    segments = len(counts[0]) if isinstance(counts[0], Sequence) else 1
    check_attention(
        heads=heads, groups=groups, key_dim=key_dim, value_dim=value_dim, segments=segments)
    factor = single(key_dim**-0.5 if scale is None else scale)
    by_group = [
        ([slot[g] for slot in keys], [slot[g] for slot in values]) for g in range(groups)
    ]
    parts = [([], [], []) for _ in range(segments)]
    for row, query in enumerate(queries):
        lengths = counts[row] if segments > 1 or isinstance(counts[row], Sequence) else [counts[row]]
        ends = list(accumulate(lengths))
        for segment, end in enumerate(ends):
            chosen = slots[row][end - lengths[segment] : end]
            states = [
                _merge(*(
                    _chain([single(q * factor) for q in query[head]],
                           *by_group[head * groups // heads], chosen, value_dim, first)
                    for first in range(CHAINS)))
                for head in range(heads)
            ]
            for field, items in zip(parts[segment], zip(*states, strict=True), strict=True):
                field.append(list(items))
    return Partial(*([part[i] for part in parts] for i in range(3)))


def _merge(a: tuple, b: tuple) -> tuple:
    """Scale the partial with the smaller peak onto the other; one rounding per value."""
    (values, weight, peak), (low_values, low_weight, low_peak) = (a, b) if a[2] >= b[2] else (b, a)
    e = power_of_two(low_peak - peak)
    folded = [settle(fma(low, e, high)) for low, high in zip(low_values, values, strict=True)]
    return folded, fma(low_weight, e, weight), peak


def _fold(partials: Partial | Sequence[Partial]) -> list:
    """Rows of ``(values, weight, peak)`` per head, after folding every part of every rank."""
    partials = [partials] if isinstance(partials, Partial) else partials
    sizes = {len(partial.peak) for partial in partials}
    if len(sizes) != 1 or any(n & (n - 1) for n in (len(partials), *sizes)):
        raise SilkernError("partials must be a power of two of ranks with equal parts each")
    leaves = [
        [list(zip(*row, strict=True)) for row in zip(p.values[i], p.weight[i], p.peak[i], strict=True)]
        for i in range(sizes.pop()) for p in partials
    ]
    while len(leaves) > 1:
        half = len(leaves) // 2
        leaves = [
            [[_merge(a, b) for a, b in zip(*rows, strict=True)]
             for rows in zip(leaves[i], leaves[i + half], strict=True)]
            for i in range(half)
        ]
    return leaves[0]


def fold_reference(partial: Partial) -> Partial:
    """Fold a rank's own parts into one, so that it sends a single partial result."""
    rows = _fold(partial)
    return Partial(*([[[head[i] for head in row] for row in rows]] for i in range(3)))


def combine_reference(partials: Partial | Sequence[Partial]) -> list:
    """The attention output ``(batch, heads, value_dim)`` from one partial per rank, in rank order.

    Folded partials that were gathered into one, ranks first, are passed as that one. A
    head that no rank selected anything for is all zeros.
    """
    return [
        [[single(settle(v) / weight) if weight else 0.0 for v in values] for values, weight, _ in row]
        for row in _fold(partials)
    ]

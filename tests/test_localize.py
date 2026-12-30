"""Localization on every backend, against an independent restatement of the contract."""

from __future__ import annotations

import os
import random

import pytest

from silkern import MAX_ROW_WIDTH, SilkernError, localize_reference

CASES = int(os.environ.get("SILKERN_CASES", "40"))
INT32_MAX = 2**31 - 1


def _restated(req_ids, table, tokens, *, block_size, dcp_size, dcp_rank, dcp_interleave=1,
              strands=None, max_ranks=None):
    """Sort instead of append: the same result from different code."""
    segments = (strands or dcp_size) // dcp_size
    most = max_ranks or strands or dcp_size
    slots, counts = [], []
    for request, row in zip(req_ids, tokens, strict=True):
        kept = []
        for column, t in enumerate(row):
            if t < 0 or not 0 <= request < len(table):
                continue
            if t // dcp_interleave % dcp_size != dcp_rank:
                continue
            period = t // (dcp_interleave * dcp_size)
            local = period * dcp_interleave + t % dcp_interleave
            if local // block_size < len(table[request]) and table[request][local // block_size] >= 0:
                slot = table[request][local // block_size] * block_size + local % block_size
                strand = t // dcp_interleave % most + t % (segments * dcp_size // most) * most
                kept.append((strand // dcp_size, column, slot))
        kept.sort()
        slots.append([slot for *_, slot in kept] + [-1] * (len(row) - len(kept)))
        lengths = [sum(s == segment for s, *_ in kept) for segment in range(segments)]
        counts.append(lengths if strands else lengths[0])
    return slots, counts


def _check(backend, req_ids, table, tokens, **geometry) -> None:
    arrays = [backend.array(x) for x in (req_ids, table, tokens)]
    slots, counts = backend.localize(*arrays, **geometry)
    want = _restated(req_ids, table, tokens, **geometry)
    assert (backend.tolist(slots), backend.tolist(counts)) == want, geometry
    assert [backend.tolist(x) for x in arrays] == [req_ids, table, tokens]


def test_worked_example() -> None:
    request = ([0], [[11, 2, 7, 5]], [[8, 5, 130, 7, -1, 262]])
    geometry = dict(block_size=64, dcp_size=2)
    assert localize_reference(*request, dcp_rank=0, **geometry) == ([[708, 129, 451, -1, -1, -1]], [3])
    assert localize_reference(*request, dcp_rank=1, **geometry) == ([[706, 707, -1, -1, -1, -1]], [2])
    # Tokens 8, 130 and 262 are periods 4, 65 and 131: strands 0, 1 and 3 of this rank's four.
    assert localize_reference(*request, dcp_rank=0, strands=8, **geometry)[1] == [[1, 1, 0, 1]]


def test_random_geometries(backend) -> None:
    rng = random.Random(7)
    for _ in range(CASES):
        split = rng.choice((1, 2, 4, 8))  # Strands that share a run of tokens.
        interleave = split * rng.choice((1, 1, 2, 3))
        block_size = interleave * rng.choice((1, 2, 5, 8, 16))
        dcp_size = rng.choice((1, 2, 3, 4, 7, 8))
        strands = rng.choice([None] + [s for s in (1, 2, 4, 8, 16, 32) if s % (dcp_size * split) == 0])
        max_ranks = strands and strands // split
        requests, blocks = rng.randint(1, 4), rng.randint(1, 40)
        limit = block_size * blocks * dcp_size
        batch, width = rng.randint(1, 4), rng.choice((1, 2, 31, 32, 33, 255, 256, 257, 700))
        _check(
            backend,
            [rng.randrange(-1, requests + 1) for _ in range(batch)],
            [[rng.randrange(-1, 500) for _ in range(blocks)] for _ in range(requests)],
            [[rng.randrange(-block_size, limit + block_size) for _ in range(width)]
             for _ in range(batch)],
            block_size=block_size, dcp_size=dcp_size, dcp_rank=rng.randrange(dcp_size),
            dcp_interleave=interleave, strands=strands, max_ranks=max_ranks,
        )


# On either side of the widths at which CUDA and Metal divide a row differently, and the widest.
@pytest.mark.parametrize("width", [4096, 4097, 8192, 8193, MAX_ROW_WIDTH])
@pytest.mark.parametrize("fill", ["random", "one strand", "nothing"])
def test_wide_and_skewed_rows(backend, width, fill) -> None:
    rng = random.Random(width)
    tokens = {
        "random": lambda: rng.randrange(-1, 4096),
        "one strand": lambda: 64 * rng.randrange(64),  # Every survivor in the same segment.
        "nothing": lambda: -1,
    }[fill]
    _check(backend, [0], [list(range(8, 0, -1))], [[tokens() for _ in range(width)]],
           block_size=256, dcp_size=2, dcp_rank=0, strands=32)


@pytest.mark.parametrize("geometry, table, tokens", [
    (dict(block_size=2**30, dcp_size=2, dcp_rank=1), [[1, -1]], [INT32_MAX, INT32_MAX - 1, -(2**31)]),
    (dict(block_size=1, dcp_size=2, dcp_rank=0), [[INT32_MAX, 0]], [0, 2]),
    (dict(block_size=2**28, dcp_size=7, dcp_rank=6), [[0, 3]], [INT32_MAX - 2, INT32_MAX, 5]),
    (dict(block_size=3, dcp_size=715827882, dcp_rank=5, dcp_interleave=3), [[4]], [15, 17, 16]),
])
def test_int32_limits(backend, geometry, table, tokens) -> None:
    _check(backend, [0], table, [tokens], **geometry)


@pytest.mark.parametrize("geometry, degrees, strand", [
    (dict(strands=16), (1, 2, 4, 8, 16), lambda t: t % 16),
    (dict(strands=16, dcp_interleave=8), (1, 2, 4, 8, 16), lambda t: t // 8 % 16),
    (dict(strands=16, dcp_interleave=8, max_ranks=4), (1, 2, 4), lambda t: t // 8 % 4 + t % 4 * 4),
], ids=["tokens dealt", "blocks dealt", "four strands to a block"])
def test_ranks_partition_the_selection_and_strands_ignore_the_degree(geometry, degrees, strand) -> None:
    rng = random.Random(3)
    tokens = [[rng.randrange(1024) for _ in range(200)]]
    run = geometry.get("dcp_interleave", 1)
    by_strand = {}
    for degree in degrees:
        found = {}
        for rank in range(degree):
            (row,), (counts,) = localize_reference(
                [0], [list(range(128))], tokens, block_size=8, dcp_size=degree, dcp_rank=rank,
                **geometry)
            start = 0
            for segment, count in enumerate(counts):
                # With an identity block table a slot is the token's local position.
                found[rank + degree * segment] = [
                    (slot // run * degree + rank) * run + slot % run
                    for slot in row[start : start + count]]
                start += count
        assert found == (by_strand := by_strand or found)
    assert {s: [t for t in tokens[0] if strand(t) == s] for s in range(16)} == by_strand


@pytest.mark.parametrize("change, message", [
    (dict(block_size=0), "block_size"), (dict(block_size=2.0), "block_size"),
    (dict(block_size=True), "block_size"), (dict(dcp_rank=2), "dcp_rank"),
    (dict(dcp_size=2**20, dcp_interleave=2**12, block_size=2**12), "dcp_size \\* dcp_interleave"),
    (dict(dcp_interleave=3), "divisible"), (dict(strands=6), "power of two"),
    (dict(strands=1), "power of two"), (dict(strands=64), "strands"),
    (dict(max_ranks=2), "needs strands"), (dict(strands=8, max_ranks=1), "max_ranks"),
    (dict(strands=8, max_ranks=3), "max_ranks"), (dict(strands=8, max_ranks=16), "max_ranks"),
    (dict(strands=8, max_ranks=4), "2 strands cannot share a run of 1 tokens"),
])
def test_bad_geometry_is_named(backend, change, message) -> None:
    arrays = [backend.array(x) for x in ([0], [[1]], [[0]])]
    with pytest.raises(SilkernError, match=message):
        backend.localize(*arrays, **{**dict(block_size=4, dcp_size=2, dcp_rank=0), **change})


@pytest.mark.parametrize("inputs", [
    ([0, 0], [[1]], [[0]]), ([0], [], [[0]]), ([0], [[1]], [[]]), ([0], [[1], [1, 2]], [[0]]),
    ([0], [[1]], [[0.0]]), ([0], [[True]], [[0]]), ([0], 5, [[0]]), ([0], [[1]], [[0] * (MAX_ROW_WIDTH + 1)]),
])
def test_the_reference_rejects_malformed_inputs(inputs) -> None:
    with pytest.raises(SilkernError):
        localize_reference(*inputs, block_size=4, dcp_size=2, dcp_rank=0)

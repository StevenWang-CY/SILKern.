"""Attention: right in value, identical in bits, whatever the split."""

from __future__ import annotations

import math
import random
import struct

import pytest

from silkern import Partial, SilkernError, combine_reference
from silkern.cuda import _divide
from silkern.float32 import power_of_two, single, split
from silkern.verify import MATRIX, Backend, Cell, Fixture, _same


def _attend(backend, fixture, degree, *, strands="cell", **options):
    """One partial per rank for a fixture split over ``degree`` ranks."""
    cell = fixture.cell
    geometry = cell.geometry if strands == "cell" else dict(
        cell.geometry, strands=strands, max_ranks=None)
    partials = []
    for rank in range(degree):
        table, keys, values = fixture.split(degree, rank)
        slots, counts = backend.localize(
            *(backend.array(x) for x in (fixture.req_ids, table, fixture.tokens)),
            dcp_size=degree, dcp_rank=rank, **geometry,
        )
        partials.append(backend.attend(
            backend.array(fixture.queries, "float32"), backend.array(keys, cell.dtype),
            backend.array(values, cell.dtype), slots, counts, **options))
    return partials


def test_matches_attention_computed_in_double_precision(attending) -> None:
    cell = Cell(width=200, block_size=8, batch=2, heads=4, groups=2, key_dim=64, value_dim=32)
    fixture = Fixture(cell, 11)
    got = attending.tolist(attending.combine(_attend(attending, fixture, 2)))
    for head in range(cell.heads):
        chosen = [t for t in fixture.tokens[0] if 0 <= t < fixture.length]
        keys, values = (x[fixture.req_ids[0]] for x in (fixture.keys, fixture.values))
        q, g = fixture.queries[0][head], head // 2
        logits = [math.fsum(a * b for a, b in zip(q, keys[t][g], strict=True)) / 8 for t in chosen]
        weights = [math.exp(z - max(logits)) for z in logits]
        for channel in range(cell.value_dim):
            want = math.fsum(w * values[t][g][channel] for w, t in zip(weights, chosen, strict=True))
            want /= math.fsum(weights)
            assert got[0][head][channel] == pytest.approx(want, rel=1e-4, abs=1e-5)
    assert got[1] == [[0.0] * cell.value_dim] * cell.heads  # The row that routes nowhere.


def test_the_degree_shows_without_shared_strands(attending) -> None:
    """The control: one partial per rank, as usual, gives other bits at another degree."""
    fixture = Fixture(Cell(width=300, batch=1), 5)
    outputs = [
        attending.tolist(attending.combine(_attend(attending, fixture, degree, strands=None)))
        for degree in (1, 2, 4)
    ]
    assert not _same(outputs[0], outputs[1]) and not _same(outputs[1], outputs[2])
    for other in outputs[1:]:
        for a, b in zip(outputs[0][0][0], other[0][0], strict=True):
            assert a == pytest.approx(b, rel=1e-4, abs=1e-5)


def test_a_partial_is_the_same_wherever_its_strands_are_folded(attending) -> None:
    fixture = Fixture(Cell(width=150, batch=2), 6)
    partials = _attend(attending, fixture, 4)
    once = attending.tolist(attending.combine(partials))
    assert _same(attending.tolist(attending.combine([attending.fold(p) for p in partials])), once)
    folded = attending.fold(partials[0])
    assert all(len(attending.tolist(field)) == 1 for field in folded)


def test_scale_defaults_to_the_inverse_root_of_the_key_dimension(attending) -> None:
    fixture = Fixture(Cell(width=40, batch=1, key_dim=64), 8)
    outputs = [
        attending.tolist(attending.combine(_attend(attending, fixture, 1, **options)))
        for options in ({}, {"scale": 0.125}, {"scale": 0.25})
    ]
    assert _same(outputs[0], outputs[1]) and not _same(outputs[0], outputs[2])


def test_a_dominant_logit_silences_the_rest_without_nan(attending) -> None:
    """Logits hundreds apart: weights underflow to exact zeros, on every backend."""
    rng = random.Random(0)
    size, dim = 64, 32
    keys = [[[rng.choice((-40.0, 40.0)) for _ in range(dim)]] for _ in range(size)]
    values = [[[single(rng.uniform(-2, 2)) for _ in range(dim)]] for _ in range(size)]

    def attention(tokens):
        slots, counts = attending.localize(
            *(attending.array(x) for x in ([0], [list(range(8))], [tokens])),
            block_size=8, dcp_size=1, dcp_rank=0, strands=8)
        return attending.tolist(attending.combine([attending.attend(
            *(attending.array(x, "float32") for x in ([[keys[17][0]]], keys, values)), slots, counts)]))

    output = attention(list(range(size)))
    assert _same(output, attention([17])) and output[0][0] == pytest.approx(values[17][0], rel=2**-22)


@pytest.mark.parametrize("tokens, strands", [(range(24), 8), (range(8, 16), 8), (range(24), 1)],
                         ids=["among others", "alone", "in the second chain"])
@pytest.mark.parametrize("where", ["key", "value"])
def test_nan_in_a_selected_token_reaches_the_output(attending, where, tokens, strands) -> None:
    """A cache slot that was never written must not vanish, even as its strand's only token."""
    size, dim = 24, 32
    good = [[[1.0] * dim] for _ in range(size)]
    bad = [[[math.nan if t == 13 else 1.0] * dim] for t in range(size)]
    keys, values = (bad, good) if where == "key" else (good, bad)
    slots, counts = attending.localize(
        *(attending.array(x) for x in ([0], [[0, 1, 2]], [list(tokens)])),
        block_size=8, dcp_size=1, dcp_rank=0, strands=strands)
    for options in ({},) if attending.name == "reference" else ({}, {"portable": False}):
        output = attending.combine([attending.attend(
            *(attending.array(x, "float16") for x in ([good[0]], keys, values)), slots, counts, **options)])
        assert all(math.isnan(v) for v in attending.tolist(output)[0][0])


def test_portable_makes_a_difference(attending) -> None:
    """The control for the check of GPUs of one kind, which a kernel would pass that ignores the option."""
    if attending.name == "reference":
        pytest.skip("the reference has one arithmetic")
    fixture = Fixture(Cell(width=100, batch=1, dtype="float16"), 4)
    default, other = (attending.tolist(attending.combine(_attend(attending, fixture, 1, portable=portable)))
                      for portable in (True, False))
    assert not _same(default, other)


@pytest.mark.parametrize("strands, levels", [(1, (0, 0, 1, 0, 2)), (1, (0, 2, 1)), (4, (0, 2, 1, 2))],
                         ids=["within a chain", "between chains", "between strands"])
@pytest.mark.parametrize("step, kept", [(33.0, True), (37.5, False)],
                         ids=["2^-95 of it", "2^-108 of it"])
def test_a_value_that_has_all_but_vanished_is_zero(attending, strands, levels, step, kept) -> None:
    """No number may come near the subnormal ones. Only the first token has a value; the logits
    of the others lie up to two steps above its own. Chunks go to the two chains of a strand in turn."""
    dim, size = 32, 8 * len(levels)
    level = [levels[t // 8 if strands == 1 else t % strands] for t in range(size)]
    keys = [[[step * up] * dim] for up in level]
    values = [[[1.0 if t == 0 else -0.0] * dim] for t in range(size)]
    slots, counts = attending.localize(
        *(attending.array(x) for x in ([0], [[0]], [list(range(size))])),
        block_size=size, dcp_size=1, dcp_rank=0, strands=strands)
    # On Metal the strands meet right there, and the chains there or in one SIMD group.
    for options in [dict(parts=1, chains=n) for n in (1, 2)] if attending.name == "metal" else [{}]:
        partial = attending.attend(
            *(attending.array(x, "float32") for x in ([[[1 / dim] * dim]], keys, values)),
            slots, counts, scale=1.0, **options)
        left = attending.tolist(attending.fold(partial).values)[0][0][0]
        _, peak = split(2 * step)
        assert left == pytest.approx([2.0**-peak if kept else 0.0] * dim, rel=1e-6, abs=0)
        assert all((x > 0.0) is kept for x in attending.tolist(attending.combine(partial))[0][0])


@pytest.mark.parametrize("value, output", [(2.0**-99, 2.0**-99), (2.0**-100, 2.0**-100), (2.0**-101, 0.0)])
def test_a_tiny_sum_is_zero_when_it_is_divided(attending, value, output) -> None:
    one, only = [[[1.0] * 32]], [[[value] * 32]]
    partial = attending.attend(*(attending.array(x, "float32") for x in (one, one, only)),
                               attending.array([[0]]), attending.array([[1]]), scale=0.0)
    assert attending.tolist(attending.combine(partial)) == [[[output] * 32]]


def test_partials_must_form_a_tree() -> None:
    partial = Partial([[[[1.0] * 32]]], [[[1.0]]], [[[0.0]]])
    assert combine_reference([partial] * 2) == [[[1.0] * 32]]
    with pytest.raises(SilkernError, match="power of two"):
        combine_reference([partial] * 3)


@pytest.mark.parametrize("change", [dict(key_dim=48), dict(value_dim=40), dict(heads=3, groups=2)])
def test_unsupported_shapes_are_refused(attending, change) -> None:
    with pytest.raises(SilkernError, match="multiple"):
        _attend(attending, Fixture(Cell(width=4, batch=1, **change), 0), 1)


@pytest.mark.parametrize("segments", [3, 6, 64])
def test_counts_that_localize_never_returns_are_refused(attending, segments) -> None:
    ones = attending.array([[[1.0] * 32]], "float32")
    with pytest.raises(SilkernError, match="segments"):
        attending.attend(ones, ones, ones, attending.array([[0]]),
                         attending.array([[1] + [0] * (segments - 1)]))


@pytest.mark.parametrize("cell", [cell for cell in MATRIX if 200 < cell.width < 4096],
                         ids=lambda cell: f"{cell.width}-{cell.dtype}")
def test_every_strand_has_the_bits_of_the_reference(attending, cell) -> None:
    """And so has their fold. In the output, a difference could have been rounded away."""
    fixture = Fixture(cell, 9)
    options = {} if attending.name == "reference" else {"parts": cell.strands}
    (strands,), (right,) = _attend(attending, fixture, 1, **options), _attend(Backend(), fixture, 1)
    for pair in (strands, right), (attending.fold(strands), Backend().fold(right)):
        for ours, want in zip(*pair, strict=True):
            assert _same(attending.tolist(ours), want)


def _next(x: float, towards: float) -> float:
    """The binary32 value next to a negative ``x``."""
    (bits,) = struct.unpack("<i", struct.pack("<f", x))
    return struct.unpack("<f", struct.pack("<i", bits + (1 if towards < x else -1)))[0]


def test_what_vanishes_inside_a_chain_does_not_round_the_next_sum(attending) -> None:
    """The first value falls to 2**-100.4 in two steps. If it were kept, it would round up the sum with the
    last token of the chain, whose weight is about 2**-57."""
    size, step = 40, 50 * math.log(2)
    level = [0.0] * 16 + [step] * 8 + [0.0] * 8 + [2 * step] * 7 + [2 * step - 57 * math.log(2) + 0.1]
    value = [0.75] + [0.0] * (size - 2) + [2.0**-20]
    keys, values = ([[[single(x)] * 32] for x in column] for column in (level, value))
    partial = attending.attend(
        *(attending.array(x, "float32") for x in ([[[1 / 32] * 32]], keys, values)),
        attending.array([list(range(size))]), attending.array([[size]]), scale=1.0)
    (p, n), (_, peak) = split(single(level[-1])), split(single(2 * step))
    assert _same(attending.tolist(attending.fold(partial).values), [[[[p * 2.0 ** (n - peak - 20)] * 32]]])


def test_every_weight_has_the_bits_of_the_reference(attending) -> None:
    """Token ``t`` of a row has a logit of our choice and the value 1 in channel ``t`` alone."""
    rng, rows = random.Random(3), 500
    chosen = [-27.3677197, -31.5147038, -4.43881083, -34.3018494, -6.56651449, -18.3528061, -32.5805931, -24.9556828]
    for k in range(1, 59):  # The two logits between which the exponent changes from 1 - k to -k.
        x = single((0.5 - k) * math.log(2))
        while split(x)[1] <= -k:
            x = _next(x, math.inf)
        while split(x)[1] > -k:
            x = _next(x, -math.inf)
        chosen += [x, _next(x, math.inf)]
    chosen = [single(x) for x in chosen] + [single(rng.uniform(-41, 0)) for _ in range(7 * rows - len(chosen))]
    # Most rows have their largest logit at 0, and the last ones at the borders of what the contract allows.
    highest = [0.0] * (rows - 100) + [2.0**21 - 1, 64 - 2.0**21] * 50
    logits = [[top] + [single(top + x) for x in chosen[7 * row : 7 * row + 7]] for row, top in enumerate(highest)]
    keys = [[[logit] + [0.0] * 31] for row in logits for logit in row]
    values = [[[float(channel == t) for channel in range(32)]] for _ in range(rows) for t in range(8)]
    partial = attending.attend(
        attending.array([[[1.0] + [0.0] * 31]] * rows, "float32"),
        attending.array(keys, "float32"), attending.array(values, "float32"),
        attending.array([list(range(8 * row, 8 * row + 8)) for row in range(rows)]),
        attending.array([[8]] * rows), scale=1.0)
    weights = [head[0][:8] for head in attending.tolist(partial.values)[0]]
    exponentials = [[split(logit) for logit in row] for row in logits]
    assert _same(weights, [[p * power_of_two(n - row[0][1]) for p, n in row] for row in exponentials])


def test_every_weight_is_an_exponential_on_gpus_of_one_kind(attending) -> None:
    """``portable=False`` promises no bits, but its weights are right to the precision of their type."""
    if attending.name == "reference":
        pytest.skip("the reference has one arithmetic")
    rng, rows = random.Random(4), 200
    logits = [[top] + [top - rng.randrange(448) / 64 for _ in range(7)]
              for top in (rng.randrange(-1280, 1280) / 64 for _ in range(rows))]
    keys = [[[logit] + [0.0] * 31] for row in logits for logit in row]
    values = [[[float(channel == t) for channel in range(32)]] for _ in range(rows) for t in range(8)]
    partial = attending.attend(
        attending.array([[[1.0] + [0.0] * 31]] * rows, "float32"),
        attending.array(keys, "float16"), attending.array(values, "float16"),
        attending.array([list(range(8 * row, 8 * row + 8)) for row in range(rows)]),
        attending.array([[8]] * rows), scale=1.0, portable=False)
    weights, peaks = (attending.tolist(x) for x in (attending.fold(partial).values, attending.fold(partial).peak))
    for row, (ours,), (peak,) in zip(logits, weights[0], peaks[0], strict=True):
        want = [math.exp(logit) * 2.0**-peak for logit in row]
        assert ours[:8] == pytest.approx(want, rel=2**-18 if attending.name == "metal" else 2**-10, abs=0)


def test_a_cuda_launch_is_divided_by_its_size() -> None:
    """What an L4 does fastest, with 58 SMs. A program gets less work while SMs would be idle."""
    def divide(blocks, members, segments, *, warps=4, parts=None):
        return _divide(blocks, members, 2 * segments, warps, 58, portable=warps != 4, parts=parts)

    assert [divide(10**4, heads, 32, warps=2)[1] for heads in (1, 2, 4, 7, 8, 12, 16)] == [
        1, 2, 4, 8, 8, 4, 8]
    assert [divide(2, 8, segments, warps=2) for segments in (32, 8)] == [(64, 4), (16, 4)]
    assert [divide(16, 8, segments, warps=2) for segments in (32, 4)] == [(32, 4), (8, 4)]
    assert divide(2, 8, 32, warps=2, parts=8) == (8, 4)
    assert [divide(2, 8, segments) for segments in (32, 16, 8, 4)] == [
        (32, 16), (32, 16), (16, 16), (8, 16)]
    assert [divide(16, 8, segments) for segments in (32, 4, 1)] == [(32, 16), (4, 16), (2, 16)]
    assert divide(2, 8, 32, parts=64) == (64, 16)

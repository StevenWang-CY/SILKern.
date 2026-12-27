"""The reference's arithmetic, against exact rational numbers."""

from __future__ import annotations

import math
import random
import struct
from fractions import Fraction

from silkern.float32 import EXP_CUTOFF, exp, fma, single


def _neighbours(x: float) -> tuple[float, float, float]:
    (bits,) = struct.unpack("<i", struct.pack("<f", abs(x)))
    below, above = (struct.unpack("<f", struct.pack("<i", bits + d))[0] for d in (-1, 1))
    return (below, abs(x), above) if x >= 0 else (-above, x, -below)


def _nearest(x: Fraction) -> float:
    """The binary32 value nearest to ``x``, ties to even."""
    candidates = _neighbours(single(float(x)))
    return min(candidates, key=lambda v: (
        abs(Fraction(v) - x), struct.unpack("<i", struct.pack("<f", v))[0] & 1))


def test_fma_rounds_once() -> None:
    # 2**24 + 1 = 97 * 172961, so the product is exactly halfway between two values and
    # the tiny addend decides. Rounding in binary64 first would lose it.
    a, b = 97 * 2.0**-7, 172961 * 2.0**-17
    assert fma(a, b, 2.0**-60) == 1.0 + 2.0**-23
    assert fma(a, b, -(2.0**-60)) == 1.0
    assert single(a * b + 2.0**-60) == 1.0


def test_fma_is_correctly_rounded() -> None:
    rng = random.Random(1)

    def value() -> float:
        return single(rng.choice((-1, 1)) * (1 + rng.random()) * 2.0 ** rng.randint(-12, 12))

    for _ in range(20_000):
        a, b, c = value(), value(), value()
        if rng.random() < 0.4:  # Cancellation, where the low half of the product survives.
            c = single(-a * b * (1 + rng.choice((0.0, 1e-7, -1e-7))))
        exact = Fraction(a) * Fraction(b) + Fraction(c)
        if exact:
            assert fma(a, b, c) == _nearest(exact), (a, b, c)


def test_exp_is_within_one_ulp_and_exact_at_zero() -> None:
    assert exp(0.0) == exp(-0.0) == 1.0
    assert exp(EXP_CUTOFF) == exp(-math.inf) == 0.0 and math.isnan(exp(math.nan))
    rng = random.Random(2)
    for _ in range(20_000):
        x = single(rng.uniform(EXP_CUTOFF, 0.0) * rng.random() ** 3)
        want = math.exp(x)
        _, near, above = _neighbours(single(want))
        assert abs(exp(x) - want) <= above - near, x

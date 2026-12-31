"""IEEE single precision in pure Python, so the reference can define attention to the last bit.

A Python float holds a binary64 value. Each function takes binary32 values and
returns the correctly rounded binary32 result of one operation. SILKern's kernels are
built from the same operations and write every multiply-add as an fma. A product is
never the operand of a separate addition, so a compiler that likes to fuse the two
finds nothing to change.

A weight is a number near 1 and a power of two, and what is summed is relative to the
largest power so far. When that grows, or when two partial results join, the smaller one
is multiplied by a power of two, which only changes its exponent.

Apple GPUs flush subnormal numbers to zero and others keep them, so no result may be
one. Two rules see to that: a power of 2**-58 or less is zero, and a running value that
was scaled is zero below 2**-100. Both are far under one ulp of any sum that matters.
"""

from __future__ import annotations

import math
import struct
from ctypes import c_float

LOG2_E = c_float(1 / math.log(2)).value
LN2_HIGH = 0.693145751953125  # Fifteen significant bits, so x - n * LN2_HIGH is exact.
LN2_LOW = c_float(math.log(2) - LN2_HIGH).value
#: exp(r) on [-ln2/2, ln2/2], highest power first. For all x up to 4096 in magnitude, split() is
#: within 0.89 ulp.
EXP_COEFFICIENTS = tuple(
    c_float(c).value
    for c in (0.0013814538, 0.008368745, 0.04166839, 0.16666521, 0.49999994, 1.0, 1.0)
)
#: Powers of two from 2**VANISHING down are zero.
VANISHING = -58
#: Scaled values of a smaller magnitude are zero.
TINY = 2.0**-100
#: Adding this rounds a number below 2**22 to an integer: binary32 values near it are 1 apart.
ROUND_TO_INTEGER = 1.5 * 2**23


def single(x: float) -> float:
    """``x`` rounded to the nearest binary32 value, ties to even."""
    return c_float(x).value


def fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` with one rounding.

    The product of two binary32 values is exact in binary64. The sum may not be,
    and rounding it twice could move a tie, so it is first rounded to odd.
    """
    product = a * b
    total = product + c
    if math.isfinite(total):
        part = total - product
        error = (product - (total - part)) + (c - part)
        if error and not struct.unpack("<q", struct.pack("<d", total))[0] & 1:
            total = math.nextafter(total, math.copysign(math.inf, error))
    return single(total)


def settle(x: float) -> float:
    """``x``, or zero when it is tiny. NaN stays NaN."""
    return 0.0 if abs(x) < TINY else x


def split(x: float) -> tuple[float, float]:
    """``(p, n)`` with exp(x) = p * 2**n, an integer ``n``, and ``p`` between 0.70 and 1.42."""
    if not math.isfinite(x):
        return math.nan, x
    n = fma(x, LOG2_E, ROUND_TO_INTEGER) - ROUND_TO_INTEGER
    r = fma(n, -LN2_LOW, fma(n, -LN2_HIGH, x))
    p = EXP_COEFFICIENTS[0]
    for coefficient in EXP_COEFFICIENTS[1:]:
        p = fma(p, r, coefficient)
    return p, n


def power_of_two(n: float) -> float:
    """2**n for an integer ``n <= 0``, or zero when that has vanished."""
    return math.ldexp(1.0, int(n)) if n > VANISHING else 0.0

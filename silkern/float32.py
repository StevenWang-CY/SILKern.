"""IEEE single precision in pure Python, so the oracle can define attention to the last bit.

A Python float holds a binary64 value. Each function takes binary32 values and
returns the correctly rounded binary32 result of one operation. SILKern's kernels are
built from the same operations and write every multiply-add as an fma. A product is
never the operand of a separate addition, so a compiler that likes to fuse the two
finds nothing to change.
"""

from __future__ import annotations

import math
import struct
from ctypes import c_float

LOG2_E = c_float(1 / math.log(2)).value
LN2_HIGH = 0.693145751953125  # Nine significant bits, so n * LN2_HIGH is exact.
LN2_LOW = c_float(math.log(2) - LN2_HIGH).value
#: exp(r) on [-ln2/2, ln2/2], highest power first; within 0.87 ulp after rounding.
EXP_COEFFICIENTS = tuple(
    c_float(c).value
    for c in (0.0013814538, 0.008368745, 0.04166839, 0.16666521, 0.49999994, 1.0, 1.0)
)
#: Weights below exp(EXP_CUTOFF) are zero: far under one ulp of any sum they
#: could join, and high enough that no product with them is subnormal.
EXP_CUTOFF = -64.0
#: Adding this rounds a small number to an integer: binary32 values near it are 1 apart.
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


def exp(x: float) -> float:
    """exp(x) for ``x <= 0`` from fma and exact scaling only; exp(0) is exactly 1."""
    if math.isnan(x):
        return x
    if x <= EXP_CUTOFF:
        return 0.0
    n = fma(x, LOG2_E, ROUND_TO_INTEGER) - ROUND_TO_INTEGER
    r = fma(n, -LN2_LOW, fma(n, -LN2_HIGH, x))
    p = EXP_COEFFICIENTS[0]
    for coefficient in EXP_COEFFICIENTS[1:]:
        p = fma(p, r, coefficient)
    return math.ldexp(p, int(n))

"""What the two cost benchmarks share: the layers they measure, and how they print the result."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any, NamedTuple

BLOCK_SIZE, TOKENS, WIDTH = 64, 32768, 2048  # tokens in a block, in a query's cache, and selected
#: Every layer of a model reads a cache of its own. The layers of a benchmark read this many bytes
#: together, or there are ``MOST`` of them. At least 96 MB of others are then read before a cache is
#: read again, so the GPU's own cache, 48 MB on an L4, no longer holds it.
FAR, MOST = 192_000_000, 24


class Shape(NamedTuple):
    """The attention of a released model.

    ``groups`` is the number of heads that keys and values have; the others share them.
    """

    model: str
    heads: int
    groups: int
    key_dim: int = 128
    value_dim: int = 128

    def caches(self, batch: int) -> int:
        """How many caches the layers of a benchmark read in turn."""
        read = batch * WIDTH * self.groups * (self.key_dim + self.value_dim) * 2  # bytes, in 16 bits
        return min(MOST, math.ceil(FAR / read))


SHAPES = (
    Shape("Qwen4-35B-A3B", 16, 2, 256, 256),  # These three select tokens themselves.
    Shape("Qwen3.8-Flash-Next", 24, 2, 256, 256),
    Shape("Naive-N0.5-Flash", 64, 4, 192, 128),
    Shape("Qwen3-1.7B", 16, 8),
    Shape("Qwen3-8B", 32, 8),
    Shape("Llama-3.3-70B", 64, 8),
)
#: Where gathering first is faster for a batch: all heads read the same keys, as in multi-head latent
#: attention.
LATENT = Shape("128 heads on one key", 128, 1, 576, 512)
QUERIES = (1, 8)


def spread(times: Sequence[float]) -> dict[str, float]:
    """The median of many evaluations, and the quartiles around it."""
    low, middle, high = statistics.quantiles(times, n=4)
    return {"us": middle, "low_us": low, "high_us": high}


def show(report: dict[str, Any]) -> None:
    """Microseconds of every arm: the median evaluation and, in brackets, the quartiles."""
    for row in [*report["layer"], *report["latent"]]:
        timings = "  ".join(
            f"{name} {arm['us']:.1f} ({arm['low_us']:.1f} to {arm['high_us']:.1f})"
            for name, arm in row["arms"].items())
        print(f"{row['model']}, {row['batch']} queries: {timings} us")

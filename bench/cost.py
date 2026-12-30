"""What the two cost benchmarks share: the layers they measure, and how they print the result."""

from __future__ import annotations

from typing import Any, NamedTuple

BLOCK_SIZE, TOKENS, WIDTH = 64, 32768, 2048  # tokens in a block, in a query's cache, and selected


class Shape(NamedTuple):
    """The attention of a released model.

    ``groups`` is the number of heads that keys and values have; the others share them.
    """

    model: str
    heads: int
    groups: int
    key_dim: int = 128
    value_dim: int = 128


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


def show(report: dict[str, Any]) -> None:
    """Microseconds of every arm: the fastest and, in brackets, the median evaluation."""
    for row in [*report["layer"], *report["latent"]]:
        timings = "  ".join(
            f"{name} {arm['us']:.1f} ({arm['median_us']:.1f})" for name, arm in row["arms"].items())
        print(f"{row['model']}, {row['batch']} queries: {timings} us")

"""What the two cost benchmarks share: the layers they measure, and how they print the result."""

from __future__ import annotations

from typing import Any, NamedTuple

BLOCK_SIZE, TOKENS, WIDTH = 64, 32768, 2048  # tokens in a block, in a query's cache, and selected


class Shape(NamedTuple):
    """The attention of a released model.

    ``groups`` is the number of heads that keys and values have; the others share them. With
    fewer channels for values than for keys, one latent vector holds both: the values are its
    first channels.
    """

    model: str
    heads: int
    groups: int
    key_dim: int = 128
    value_dim: int = 128


SHAPES = (
    Shape("Qwen3-1.7B", 16, 8),
    Shape("Qwen3-8B", 32, 8),
    Shape("Qwen2.5-7B", 28, 4),
    Shape("DeepSeek-V3.2", 128, 1, 576, 512),
)
QUERIES = (1, 8)


def show(report: dict[str, Any]) -> None:
    """Microseconds of every arm: the fastest and, in brackets, the median evaluation."""
    for row in report["layer"]:
        timings = "  ".join(
            f"{name} {arm['us']:.1f} ({arm['median_us']:.1f})" for name, arm in row["arms"].items())
        print(f"{row['model']}, {row['batch']} queries: {timings} us")

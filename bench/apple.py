"""What a sparse-attention layer costs on Apple silicon.

A decode step evaluates many layers in one command buffer, so a synchronized call to one
layer mostly measures the round trip to the GPU. This benchmark builds chains of 8 and of
40 layers, each layer depending on the one before, evaluates both, and divides the
difference by 32: the cost one more layer adds. Evaluations of all arms take turns.

    python -m bench.apple --output apple.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

from bench.cost import BLOCK_SIZE, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show
from silkern import __version__, attend_mlx, combine_mlx, localize_mlx

SHORT, LONG = 8, 40


def chain(layer: Callable[[mx.array], mx.array], state: mx.array, length: int) -> Callable:
    def run(x: mx.array) -> mx.array:
        for _ in range(length):
            x = x + layer(x)
        return x

    compiled = mx.compile(run)
    return lambda: mx.eval(compiled(state))


def measure(layers: dict[str, Callable], state: mx.array, *, seconds: float) -> dict:
    """Microseconds that one more layer adds, from the fastest and the median evaluations.

    Whatever else the machine does can only add time, so the fastest evaluation is the one
    that says most about the kernels. The median shows how quiet the machine was.
    """
    chains = {(name, n): chain(layer, state, n) for name, layer in layers.items() for n in (SHORT, LONG)}
    times: dict[tuple, list[float]] = {key: [] for key in chains}
    order = list(chains)
    for key in order:  # Compile.
        chains[key]()
    began, turn = time.perf_counter(), 0
    while turn < 20 or time.perf_counter() - began < seconds:
        for key in order[turn % len(order) :] + order[: turn % len(order)]:
            start = time.perf_counter()
            chains[key]()
            times[key].append(time.perf_counter() - start)
        turn += 1
    return {
        name: {field: (pick(times[name, LONG]) - pick(times[name, SHORT])) * 1e6 / (LONG - SHORT)
               for field, pick in (("us", min), ("median_us", statistics.median))}
        for name in layers
    }


def layer(shape: Shape, batch: int, seconds: float) -> dict:
    """A sparse-attention layer on one rank: SILKern against what MLX's own attention can do.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    keys = mx.random.split(mx.random.key(0), 4 + batch)
    size = batch * TOKENS
    caches = [mx.random.normal((size, groups, key_dim), dtype=mx.float16, key=key)
              for key in (keys[:2] if value_dim == key_dim else keys[:1])]
    queries = mx.random.normal((batch, heads, key_dim), key=keys[2])
    table = mx.random.permutation(size // BLOCK_SIZE, key=keys[3]).reshape(batch, -1)
    req_ids = mx.arange(batch)
    tokens = mx.stack([mx.random.permutation(TOKENS, key=key)[:WIDTH] for key in keys[4:]])
    table, tokens = table.astype(mx.int32), tokens.astype(mx.int32)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    # The same cache with the tokens of a query side by side, as a mask over them needs it.
    whole = [mx.contiguous(mx.unflatten(cache, 0, (-1, BLOCK_SIZE))[table]
                           .reshape(batch, TOKENS, groups, -1).transpose(0, 2, 1, 3))
             for cache in caches]
    mx.eval(caches, whole, queries, table, tokens)

    def chosen(x: mx.array) -> mx.array:
        return tokens + (x[:, :1, 0] * 0).astype(mx.int32)  # Every layer selects anew.

    def silkern(x: mx.array) -> mx.array:
        slots, counts = localize_mlx(req_ids, table, chosen(x), **geometry, strands=32)
        return combine_mlx(attend_mlx(x, caches[0], caches[-1], slots, counts))[..., :value_dim]

    def attention(x: mx.array, at_once: int, *cached: mx.array, **options) -> mx.array:
        """MLX's own. Heads that share keys and values can be queries of one head, ``at_once``."""
        q = x.reshape(batch, -1, at_once, key_dim).astype(mx.float16)
        k, v = cached[0], cached[-1][..., :value_dim]
        output = mx.fast.scaled_dot_product_attention(q, k, v, scale=key_dim**-0.5, **options)
        return output.reshape(batch, heads, value_dim).astype(mx.float32)

    def gathered(x: mx.array, at_once: int) -> mx.array:
        """The fastest of five ways to gather that we tried. Every token is valid: no mask."""
        slots, _ = localize_mlx(req_ids, table, chosen(x), **geometry)
        return attention(x, at_once, *(
            mx.take(cache.reshape(size, -1), slots, axis=0)
            .reshape(batch, WIDTH, groups, -1).transpose(0, 2, 1, 3) for cache in caches))

    def masked(x: mx.array) -> mx.array:
        """Nothing is copied: every cached token is read, and a mask hides those not selected."""
        mask = mx.zeros((batch, TOKENS), dtype=mx.bool_)
        mask = mx.put_along_axis(mask, chosen(x), mx.array(True), axis=1)[:, None, None]
        return attention(x, heads // groups, *whole, mask=mask)

    arms = {
        "silkern": silkern,
        "gather_by_head": lambda x: gathered(x, 1),
        "gather_by_group": lambda x: gathered(x, heads // groups),
        "mask_by_group": masked,
    }
    want, *others = (arm(queries) for arm in arms.values())
    error = max(mx.abs(want - other).max().item() for other in others)
    assert error < 2e-2, error

    def following(y: mx.array) -> mx.array:
        """An output as the next layer's input, which has ``key_dim`` channels."""
        return 1e-3 * mx.concatenate([y, y[..., : key_dim - value_dim]], axis=-1)

    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "dtype": "float16",
            "max_difference": error,
            "arms": measure({name: lambda x, arm=arm: following(arm(x)) for name, arm in arms.items()},
                            queries, seconds=seconds)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seconds", type=float, default=20, help="for each layer")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = {
        "silkern": __version__, "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": mx.__version__, "platform": platform.platform(),
        "layer": [layer(shape, batch, options.seconds) for shape in SHAPES for batch in QUERIES],
    }
    show(report)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

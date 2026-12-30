"""What a sparse-attention layer costs on Apple silicon.

A decode step evaluates many layers in one command buffer, so a synchronized call to one
layer mostly measures the round trip to the GPU. This benchmark builds chains of 8 and of
40 layers, each layer depending on the one before, evaluates both, and divides the
difference by 32: the cost one more layer adds. Evaluations of all arms take turns. Every layer
is measured in several passes, each time in a new process with a cache of its own, and every arm
keeps its fastest pass.

    python -m bench.apple --output apple.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mlx.core as mx

from bench.cost import BLOCK_SIZE, LATENT, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show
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
    """A sparse-attention layer on one rank: SILKern, and MLX's own attention on a copy.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    keys = mx.random.split(mx.random.key(0), 4 + batch)
    size = batch * TOKENS
    caches = [mx.random.normal((size, groups, dim), dtype=mx.float16, key=key)
              for dim, key in ((key_dim, keys[0]), (value_dim, keys[1]))]
    queries = mx.random.normal((batch, heads, key_dim), key=keys[2])
    table = mx.random.permutation(size // BLOCK_SIZE, key=keys[3]).reshape(batch, -1)
    req_ids = mx.arange(batch)
    tokens = mx.stack([mx.random.permutation(TOKENS, key=key)[:WIDTH] for key in keys[4:]])
    table, tokens = table.astype(mx.int32), tokens.astype(mx.int32)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    # The same cache with the tokens of a query side by side, as MLX's own attention needs it.
    whole = [mx.contiguous(mx.unflatten(cache, 0, (-1, BLOCK_SIZE))[table]
                           .reshape(batch, TOKENS, groups, -1).transpose(0, 2, 1, 3))
             for cache in caches]
    first = mx.arange(0, batch * groups * TOKENS, TOKENS).reshape(batch, groups, 1)
    mx.eval(caches, whole, queries, table, tokens, first)

    def chosen(x: mx.array) -> mx.array:
        return tokens + (x[:, :1, 0] * 0).astype(mx.int32)  # Every layer selects anew.

    def silkern(x: mx.array) -> mx.array:
        slots, counts = localize_mlx(req_ids, table, chosen(x), **geometry, strands=32)
        return combine_mlx(attend_mlx(x, *caches, slots, counts))

    def gather(x: mx.array, together: int = 1) -> mx.array:
        """Copy the selected rows first, as MLX LM does when it decodes with Qwen4.

        Of the heads that share a copy, ``together`` are passed as the queries of one head.
        """
        rows = first + chosen(x)[:, None]
        k, v = (mx.take(c.reshape(-1, c.shape[-1]), rows, axis=0) for c in whole)
        q = x.reshape(batch, -1, together, key_dim).astype(mx.float16)
        output = mx.fast.scaled_dot_product_attention(q, k, v, scale=key_dim**-0.5)
        return output.reshape(batch, heads, value_dim).astype(mx.float32)

    arms = {"silkern": silkern, "gather": gather,
            "gather_by_group": lambda x: gather(x, heads // groups)}
    want, *others = (arm(queries) for arm in arms.values())
    error = max(mx.abs(want - other).max().item() for other in others)
    assert error < 2e-2, error

    def following(y: mx.array) -> mx.array:
        """An output as the next layer's input, which has ``key_dim`` channels."""
        if value_dim < key_dim:
            y = mx.concatenate([y, y[..., : key_dim - value_dim]], axis=-1)
        return 1e-3 * y

    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "dtype": "float16",
            "max_difference": error,
            "arms": measure({name: lambda x, arm=arm: following(arm(x)) for name, arm in arms.items()},
                            queries, seconds=seconds)}


def fastest(rows: list[dict]) -> dict:
    """One row from several passes, in which every arm keeps its fastest pass."""
    arms = {name: min((row["arms"][name] for row in rows), key=lambda arm: arm["us"])
            for name in rows[0]["arms"]}
    return {**rows[0], "arms": arms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seconds", type=float, default=3, help="for each layer in a pass")
    parser.add_argument("--passes", type=int, default=5, help="through all layers")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    with ProcessPoolExecutor(1, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        passes = [[pool.submit(layer, shape, batch, options.seconds)
                   for shape in (*SHAPES, LATENT) for batch in QUERIES] for _ in range(options.passes)]
        layers = [fastest([run.result() for run in runs]) for runs in zip(*passes, strict=True)]
    report = {
        "silkern": __version__, "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": mx.__version__, "platform": platform.platform(),
        "layer": layers[: -len(QUERIES)], "latent": layers[-len(QUERIES) :],
    }
    show(report)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

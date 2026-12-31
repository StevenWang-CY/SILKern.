"""What a sparse-attention layer costs on Apple silicon.

A decode step evaluates many layers in one command buffer, so a synchronized call to one
layer mostly measures the round trip to the GPU. This benchmark builds a short and a long
chain of layers, each layer depending on the one before, evaluates both, and divides the
difference: the cost one more layer adds. The layers of a chain read different caches in turn,
as in a model. The clock starts once a chain is encoded and sent to the GPU, so a busy CPU does not
count. Chains take milliseconds, because the GPU lowers its clock after shorter ones. All arms take
turns, and the median of their turns counts.

    python -m bench.apple --output apple.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path

# MLX sends a command buffer once the arrays that it binds pass a limit, here after every layer. The
# GPU would then wait for the CPU to encode the next one. Without the limit a chain is one buffer.
os.environ.update(MLX_MAX_OPS_PER_BUFFER="1000000", MLX_MAX_MB_PER_BUFFER="1000000")

import mlx.core as mx

from bench.cost import BLOCK_SIZE, LATENT, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show, spread
from silkern import __version__, attend_mlx, combine_mlx, localize_mlx

#: Seconds that the long chain of the fastest arm takes at least.
SPAN = 5e-3


def chain(layer: Callable[[mx.array, int], mx.array], state: mx.array, length: int) -> Callable:
    def run(x: mx.array) -> mx.array:
        for i in range(length):
            x = x + layer(x, i)
        return x

    compiled = mx.compile(run)
    return lambda: compiled(state)


def clock(run: Callable[[], mx.array]) -> float:
    """Seconds from the moment that a chain is encoded until the GPU has finished it."""
    output = run()
    mx.async_eval(output)
    start = time.perf_counter()
    mx.eval(output)
    return time.perf_counter() - start


def measure(
    layers: dict[str, Callable], state: mx.array, *, caches: int, seconds: float
) -> dict:
    """Microseconds that one more layer adds. Layer ``i`` of a chain reads cache ``i % caches``."""
    more = caches
    while True:  # How many layers a long chain has more than a short one.
        runs = [chain(layer, state, more) for layer in layers.values()]
        if min(clock(run) for _ in range(40) for run in runs) >= SPAN:
            break
        more *= 2
    chains = {(name, n): chain(layer, state, n)
              for name, layer in layers.items() for n in (caches, caches + more)}
    order = list(chains)
    for key in order:  # Compile.
        mx.eval(chains[key]())
    times: dict[str, list[float]] = {name: [] for name in layers}
    began, turn = time.perf_counter(), 0
    while turn < 20 or time.perf_counter() - began < seconds:
        took = {key: clock(chains[key])
                for key in order[turn % len(order) :] + order[: turn % len(order)]}
        for name, all_of_it in times.items():
            all_of_it.append((took[name, caches + more] - took[name, caches]) * 1e6 / more)
        turn += 1
    return {name: spread(all_of_it) for name, all_of_it in times.items()}


def layer(shape: Shape, batch: int, seconds: float) -> dict:
    """A sparse-attention layer on one rank: SILKern, and MLX's own attention on a copy.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    size, count = batch * TOKENS, shape.caches(batch)
    req_ids = mx.arange(batch)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    first = mx.arange(0, batch * groups * TOKENS, TOKENS).reshape(batch, groups, 1)
    queries = mx.random.normal((batch, heads, key_dim), key=mx.random.key(count))
    caches, tables, selections, whole = [], [], [], []
    for n in range(count):
        keys = mx.random.split(mx.random.key(n), 3 + batch)
        cache = [mx.random.normal((size, groups, dim), dtype=mx.float16, key=key)
                 for dim, key in ((key_dim, keys[0]), (value_dim, keys[1]))]
        table = mx.random.permutation(size // BLOCK_SIZE, key=keys[2]).reshape(batch, -1)
        tokens = mx.stack([mx.random.permutation(TOKENS, key=key)[:WIDTH] for key in keys[3:]])
        caches.append(cache)
        tables.append(table.astype(mx.int32))
        selections.append(tokens.astype(mx.int32))
        # The same cache with the tokens of a query side by side, as MLX's own attention needs it.
        whole.append([mx.contiguous(mx.unflatten(x, 0, (-1, BLOCK_SIZE))[table]
                                    .reshape(batch, TOKENS, groups, -1).transpose(0, 2, 1, 3))
                      for x in cache])
        mx.eval(caches[-1], tables[-1], selections[-1], whole[-1])

    def chosen(x: mx.array, i: int) -> mx.array:
        return selections[i % count] + (x[:, :1, 0] * 0).astype(mx.int32)  # Every layer selects anew.

    def silkern(x: mx.array, i: int, portable: bool = True) -> mx.array:
        slots, counts = localize_mlx(
            req_ids, tables[i % count], chosen(x, i), **geometry, strands=32)
        return combine_mlx(attend_mlx(x, *caches[i % count], slots, counts, portable=portable))

    def gather(x: mx.array, i: int, together: int = 1) -> mx.array:
        """Copy the selected rows first, as MLX LM does when it decodes with Qwen4.

        Of the heads that share a copy, ``together`` are passed as the queries of one head.
        """
        rows = first + chosen(x, i)[:, None]
        k, v = (mx.take(c.reshape(-1, c.shape[-1]), rows, axis=0) for c in whole[i % count])
        q = x.reshape(batch, -1, together, key_dim).astype(mx.float16)
        output = mx.fast.scaled_dot_product_attention(q, k, v, scale=key_dim**-0.5)
        return output.reshape(batch, heads, value_dim).astype(mx.float32)

    arms = {"silkern": silkern, "silkern_one_kind": lambda x, i: silkern(x, i, portable=False),
            "gather": gather, "gather_by_group": lambda x, i: gather(x, i, heads // groups)}
    error = 0.0
    for i in range(count):
        want, *others = (arm(queries, i) for arm in arms.values())
        error = max(error, *(mx.abs(want - other).max().item() for other in others))
    assert error < 2e-2, error

    def following(y: mx.array) -> mx.array:
        """An output as the next layer's input, which has ``key_dim`` channels."""
        if value_dim < key_dim:
            y = mx.concatenate([y, y[..., : key_dim - value_dim]], axis=-1)
        return 1e-3 * y

    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "caches": count, "dtype": "float16", "max_difference": error,
            "arms": measure(
                {name: lambda x, i, arm=arm: following(arm(x, i)) for name, arm in arms.items()},
                queries, caches=count, seconds=seconds)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seconds", type=float, default=10, help="for each layer")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    layers = []
    for shape in (*SHAPES, LATENT):
        for batch in QUERIES:
            layers.append(layer(shape, batch, options.seconds))
            mx.clear_cache()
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

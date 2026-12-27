"""What each step costs per layer on Apple silicon.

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

from silkern import __version__, attend_mlx, combine_mlx, localize_mlx, localize_reference

BLOCK_SIZE, TOKENS = 64, 8192
SHORT, LONG = 8, 40


def chain(layer: Callable[[mx.array], mx.array], state: mx.array, length: int) -> Callable:
    def run(x: mx.array) -> mx.array:
        for _ in range(length):
            x = x + layer(x)
        return x

    compiled = mx.compile(run)
    return lambda: mx.eval(compiled(state))


def measure(layers: dict[str, Callable], state: mx.array, *, rounds: int) -> dict:
    """Microseconds that one more layer adds, from the fastest and the median evaluations.

    Whatever else the machine does can only add time, so the fastest evaluation is the one
    that says most about the kernels. The median shows how quiet the machine was.
    """
    chains = {(name, n): chain(layer, state, n) for name, layer in layers.items() for n in (SHORT, LONG)}
    times: dict[tuple, list[float]] = {key: [] for key in chains}
    order = list(chains)
    for turn in range(rounds + 1):  # The first round compiles, and is dropped.
        for key in order[turn % len(order) :] + order[: turn % len(order)]:
            start = time.perf_counter()
            chains[key]()
            if turn:
                times[key].append(time.perf_counter() - start)
    return {
        name: {field: (pick(times[name, LONG]) - pick(times[name, SHORT])) * 1e6 / (LONG - SHORT)
               for field, pick in (("us", min), ("median_us", statistics.median))}
        for name in layers
    }


def by_operations(req_ids, table, tokens, *, ranks: int) -> tuple[mx.array, mx.array]:
    """The baseline for localization: rank 0 of ``ranks`` from MLX's own operations."""
    batch, width = tokens.shape
    period, owner = tokens // ranks, tokens % ranks
    block = period // BLOCK_SIZE
    physical = table[req_ids[:, None], mx.minimum(block, table.shape[1] - 1)]
    valid = (tokens >= 0) & (owner == 0) & (block < table.shape[1]) & (physical >= 0)
    slot = mx.where(valid, physical * BLOCK_SIZE + period % BLOCK_SIZE, -1)
    kept = valid.astype(mx.int32)
    count, before = kept.sum(axis=1), mx.cumsum(kept, axis=1) - kept
    # Survivors take the front in order; the rest take the distinct places behind them.
    place = mx.where(valid, before, count[:, None] + mx.arange(width)[None] - before)
    return mx.put_along_axis(mx.full(tokens.shape, -1), place, slot, axis=1), count


def localization(batch: int, width: int, rounds: int, ranks: int = 2) -> dict:
    key = mx.random.key(batch + width)
    per_rank = TOKENS * 2 // (ranks * BLOCK_SIZE)
    table = mx.stack([mx.random.permutation(4096, key=k)[:per_rank] for k in mx.random.split(key, 4)])
    table = table.astype(mx.int32)
    req_ids = mx.arange(batch) % 4
    tokens = mx.random.randint(0, TOKENS * 2, (batch, width), key=key)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=ranks, dcp_rank=0)
    want = localize_reference(req_ids.tolist(), table.tolist(), tokens.tolist(), **geometry)
    arms = {
        "silkern": lambda t: localize_mlx(req_ids, table, t, **geometry),
        "silkern_32_strands": lambda t: localize_mlx(req_ids, table, t, **geometry, strands=32),
        "mlx_operations": lambda t: by_operations(req_ids, table, t, ranks=ranks),
    }
    for name in ("silkern", "mlx_operations"):
        slots, counts = arms[name](tokens)
        assert (slots.tolist(), counts.tolist()) == want, name
    # The next layer's tokens depend on this layer's result but keep their values.
    layers = {name: lambda t, arm=arm: mx.minimum(arm(t)[0][:, :1], 0) * 0 for name, arm in arms.items()}
    return {"batch": batch, "width": width, "ranks": ranks,
            "arms": measure(layers, tokens, rounds=rounds)}


def layer(batch: int, heads: int, groups: int, dim: int, width: int, dtype: mx.Dtype,
          rounds: int) -> dict:
    """A selected-attention layer on one rank: SILKern against gathering and MLX attention."""
    keys = mx.random.split(mx.random.key(0), 4 + batch)
    k_cache, v_cache = (mx.random.normal((TOKENS, groups, dim), key=k).astype(dtype) for k in keys[:2])
    queries = mx.random.normal((batch, heads, dim), key=keys[2])
    table = mx.random.permutation(TOKENS // BLOCK_SIZE, key=keys[3])[None]
    req_ids = mx.zeros((batch,), dtype=mx.int32)
    tokens = mx.stack([mx.random.permutation(TOKENS, key=k)[:width] for k in keys[4:]])
    table, tokens = table.astype(mx.int32), tokens.astype(mx.int32)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    mx.eval(k_cache, v_cache, queries, table, tokens)

    def chosen(x: mx.array) -> mx.array:
        return tokens + (x[:, :1, 0] * 0).astype(mx.int32)  # Every layer selects anew.

    def silkern(x: mx.array) -> mx.array:
        slots, counts = localize_mlx(req_ids, table, chosen(x), **geometry, strands=32)
        return combine_mlx([attend_mlx(x, k_cache, v_cache, slots, counts)])

    def gathered(x: mx.array) -> mx.array:
        """The fastest of five ways to gather that we tried. Every token is valid: no mask."""
        slots, _ = localize_mlx(req_ids, table, chosen(x), **geometry)
        k, v = (mx.take(cache.reshape(TOKENS, -1), slots, axis=0)
                .reshape(batch, width, groups, dim).transpose(0, 2, 1, 3)
                for cache in (k_cache, v_cache))
        return mx.fast.scaled_dot_product_attention(
            x[:, :, None].astype(dtype), k, v, scale=dim**-0.5)[:, :, 0].astype(mx.float32)

    error = mx.abs(silkern(queries) - gathered(queries)).max().item()
    assert error < (2e-2 if dtype != mx.float32 else 1e-3), error
    arms = {name: lambda x, arm=arm: arm(x) * 1e-3
            for name, arm in (("silkern", silkern), ("gather_sdpa", gathered))}
    return {"batch": batch, "heads": heads, "groups": groups, "dim": dim, "width": width,
            "dtype": str(dtype).removeprefix("mlx.core."), "max_difference": error,
            "arms": measure(arms, queries, rounds=rounds)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    n = options.rounds
    report = {
        "silkern": __version__, "device": mx.device_info(mx.gpu)["device_name"],
        "mlx": mx.__version__, "platform": platform.platform(),
        "localization": [localization(b, k, n) for b in (1, 32, 256) for k in (512, 2048)],
        "layer": [
            layer(b, 16, 8, 128, k, dtype, n)
            for b, k, dtype in ((1, 2048, mx.float16), (8, 2048, mx.float16), (32, 2048, mx.float16),
                                (8, 512, mx.float16), (8, 2048, mx.float32))
        ],
    }
    for section in ("localization", "layer"):
        for row in report[section]:
            timings = "  ".join(f"{k} {v['us']:.1f} ({v['median_us']:.1f})" for k, v in row["arms"].items())
            print(f"{section}: batch {row['batch']}, width {row['width']}"
                  f"{', ' + row['dtype'] if 'dtype' in row else ''}: {timings} us", flush=True)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

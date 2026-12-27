"""What each step costs on an NVIDIA GPU, and what an atomic allocator does to order.

Every arm is captured in a CUDA graph, as decode steps are, and timed by CUDA events
around a block of replays. Arms rotate between blocks. A block's launches run back to
back, so the figures are device time per launch, not latency of a single call.

    python -m bench.cuda --output cuda.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
import triton
import triton.language as tl

from silkern import (
    Partial,
    __version__,
    attend_cuda,
    combine_cuda,
    localize_cuda,
    localize_reference,
)
from silkern.cuda import _map

BLOCK_SIZE, TOKENS = 64, 8192


@triton.jit
def _reserve(req_ids, table, tokens, slots, counts, width, requests, blocks, rank,
             TILE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr):
    """The baseline: a tile reserves its output range with an atomic, in arrival order."""
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    column = tile * TILE + tl.arange(0, TILE)
    slot, _, valid = _map(
        tokens + row * width, table, tl.load(req_ids + row), column, column < width, requests,
        blocks, rank, BLOCK_SIZE, RANKS, 1, 1)
    here = valid.to(tl.int32)
    base = tl.atomic_add(counts + row, tl.sum(here, axis=0))
    tl.store(slots + row * width + base + tl.cumsum(here, axis=0) - here, slot, mask=valid)


def reserve(req_ids, table, tokens, slots, counts, ranks: int) -> None:
    """Atomic localization of rank 0, with the initialization it needs."""
    slots.fill_(-1)
    counts.zero_()
    batch, width = tokens.shape
    _reserve[(batch, triton.cdiv(width, 128))](
        req_ids, table, tokens, slots, counts, width, *table.shape, 0, TILE=128,
        BLOCK_SIZE=BLOCK_SIZE, RANKS=ranks, num_warps=4)


def captured(launch: Callable[[], object]) -> torch.cuda.CUDAGraph:
    for _ in range(3):
        launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    gc.disable()  # Freeing any loaded Triton kernel would invalidate the capture.
    with torch.cuda.graph(graph):
        launch()
    gc.enable()
    return graph


def measure(arms: dict[str, Callable], *, blocks: int = 11, replays: int = 200) -> dict:
    """Microseconds per launch, in the fastest and the median of several blocks of replays."""
    graphs = {name: captured(launch) for name, launch in arms.items()}
    samples: dict[str, list[float]] = {name: [] for name in arms}
    names = list(arms)
    for block in range(blocks + 1):  # The first block warms every graph and is dropped.
        for name in names[block % len(names) :] + names[: block % len(names)]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            torch.cuda.synchronize()
            if block:
                samples[name].append(start.elapsed_time(end) * 1e3 / replays)
    return {name: {"us": min(x), "median_us": statistics.median(x)} for name, x in samples.items()}


def localization(batch: int, width: int, ranks: int = 2) -> dict:
    """One launch per row against an atomic allocator, and the price of 32 strands."""
    generator = torch.Generator("cuda").manual_seed(batch + width)
    blocks = TOKENS * 2 // (ranks * BLOCK_SIZE)
    table = torch.stack([
        torch.randperm(4096, generator=generator, device="cuda")[:blocks] for _ in range(4)]).int()
    req_ids = torch.arange(batch, device="cuda").int() % 4
    tokens = torch.randint(TOKENS * 2, (batch, width), generator=generator, device="cuda").int()
    slots, counts = torch.empty_like(tokens), torch.empty(batch, dtype=torch.int32, device="cuda")
    by_strand = torch.empty((batch, 32 // ranks), dtype=torch.int32, device="cuda")
    other = torch.empty_like(tokens)
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=ranks, dcp_rank=0)
    want = localize_reference(req_ids.tolist(), table.tolist(), tokens.tolist(), **geometry)
    localize_cuda(req_ids, table, tokens, **geometry, out=(slots, counts))
    assert (slots.tolist(), counts.tolist()) == want

    reserved, reserved_counts = torch.empty_like(tokens), torch.empty_like(counts)
    orders = set()
    for _ in range(20):
        reserve(req_ids, table, tokens, reserved, reserved_counts, ranks)
        orders.add(str(reserved.tolist()))
        assert torch.equal(reserved.sort().values, slots.sort().values)
    return {
        "batch": batch, "width": width, "ranks": ranks, "atomic_orders_in_20_calls": len(orders),
        "arms": measure({
            "silkern": lambda: localize_cuda(req_ids, table, tokens, **geometry, out=(slots, counts)),
            "silkern_32_strands": lambda: localize_cuda(
                req_ids, table, tokens, **geometry, strands=32, out=(other, by_strand)),
            "atomic": lambda: reserve(req_ids, table, tokens, reserved, reserved_counts, ranks),
        }),
    }


def layer(batch: int, heads: int, groups: int, dim: int, width: int, dtype: torch.dtype) -> dict:
    """A sparse-attention layer on one rank: SILKern against gathering and PyTorch attention."""
    generator = torch.Generator("cuda").manual_seed(0)
    blocks = TOKENS // BLOCK_SIZE

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    keys, values = (normal(TOKENS, groups, dim).to(dtype) for _ in "kv")
    queries = normal(batch, heads, dim)
    table = torch.randperm(blocks, generator=generator, device="cuda").int()[None]
    req_ids = torch.zeros(batch, dtype=torch.int32, device="cuda")
    tokens = torch.stack([
        torch.randperm(TOKENS, generator=generator, device="cuda")[:width] for _ in range(batch)
    ]).int()
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)

    def empty(*shape, kind=torch.float32):
        return torch.empty(shape, dtype=kind, device="cuda")

    chosen = (torch.empty_like(tokens), empty(batch, 32, kind=torch.int32))
    partial = Partial(empty(32, batch, heads, dim), empty(32, batch, heads), empty(32, batch, heads))
    output = empty(batch, heads, dim)

    def silkern():
        slots, counts = localize_cuda(req_ids, table, tokens, **geometry, strands=32, out=chosen)
        return combine_cuda([attend_cuda(queries, keys, values, slots, counts, out=partial)], out=output)

    shared = heads // groups

    def gathered():
        """The fastest of four ways to gather that we tried. Every token is valid: no mask."""
        slots, _ = localize_cuda(req_ids, table, tokens, **geometry)
        k, v = (x.index_select(0, slots.flatten()).view(batch, width, groups, dim).transpose(1, 2)
                for x in (keys, values))
        q = queries.to(dtype).view(batch, groups, shared, dim)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).reshape(batch, heads, dim)

    want, got = gathered().float(), silkern()
    error = (want - got).abs().max().item()
    assert error < (2e-2 if dtype != torch.float32 else 1e-4), error
    return {"batch": batch, "heads": heads, "groups": groups, "dim": dim, "width": width,
            "dtype": str(dtype).removeprefix("torch."), "max_difference": error,
            "arms": measure({"silkern": silkern, "gather_sdpa": gathered})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = {
        "silkern": __version__, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "triton": triton.__version__,
        "localization": [localization(b, k) for b in (1, 32, 256) for k in (512, 2048)],
        "layer": [
            layer(b, 16, 8, 128, k, dtype)
            for b, k, dtype in ((1, 2048, torch.float16), (8, 2048, torch.float16),
                                (32, 2048, torch.float16), (8, 512, torch.float16),
                                (8, 2048, torch.float32))
        ],
    }
    for section in ("localization", "layer"):
        for row in report[section]:
            timings = "  ".join(f"{k} {v['us']:.1f} ({v['median_us']:.1f})" for k, v in row["arms"].items())
            print(f"{section}: batch {row['batch']}, width {row['width']}"
                  f"{', ' + row['dtype'] if 'dtype' in row else ''}: {timings} us"
                  + (f"; atomic orders {row['atomic_orders_in_20_calls']}/20"
                     if "atomic_orders_in_20_calls" in row else ""), flush=True)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

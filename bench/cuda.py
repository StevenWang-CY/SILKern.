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

from bench.cost import BLOCK_SIZE, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show
from silkern import (
    Partial,
    __version__,
    attend_cuda,
    combine_cuda,
    localize_cuda,
    localize_reference,
)
from silkern.cuda import _map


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


def layer(shape: Shape, batch: int) -> dict:
    """A sparse-attention layer on one rank: SILKern against what PyTorch's own attention can do.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    generator = torch.Generator("cuda").manual_seed(0)
    size = batch * TOKENS

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    keys, values = (normal(size, groups, dim).half() for dim in (key_dim, value_dim))
    queries = normal(batch, heads, key_dim)
    table = torch.randperm(size // BLOCK_SIZE, generator=generator, device="cuda").int().view(batch, -1)
    req_ids = torch.arange(batch, dtype=torch.int32, device="cuda")
    tokens = torch.stack([
        torch.randperm(TOKENS, generator=generator, device="cuda")[:WIDTH] for _ in range(batch)
    ]).int()
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    # The same cache with the tokens of a query side by side, as a mask over them needs it.
    whole = [x.unflatten(0, (-1, BLOCK_SIZE))[table].flatten(1, 2).transpose(1, 2).contiguous()
             for x in (keys, values)]

    def empty(*shape, kind=torch.float32):
        return torch.empty(shape, dtype=kind, device="cuda")

    chosen = (torch.empty_like(tokens), empty(batch, 32, kind=torch.int32))
    partial = Partial(
        empty(32, batch, heads, value_dim), empty(32, batch, heads), empty(32, batch, heads))
    output = empty(batch, heads, value_dim)

    def silkern():
        slots, counts = localize_cuda(req_ids, table, tokens, **geometry, strands=32, out=chosen)
        return combine_cuda(attend_cuda(queries, keys, values, slots, counts, out=partial), out=output)

    sdpa = torch.nn.functional.scaled_dot_product_attention

    def products(q, k, v):
        logits = q * key_dim**-0.5 @ k.transpose(-1, -2)
        return torch.softmax(logits, -1, dtype=torch.float32).half() @ v

    def by_group(attention, k, v, **options):
        """Heads that share keys and values are queries of one head: one matrix product."""
        q = queries.half().view(batch, groups, heads // groups, key_dim)
        return attention(q, k, v, **options).reshape(batch, heads, value_dim)

    def gathered(attention):
        """The fastest of five ways to gather that we tried. Every token is valid: no mask."""
        slots, _ = localize_cuda(req_ids, table, tokens, **geometry)
        return by_group(attention, *(
            x.index_select(0, slots.flatten()).view(batch, WIDTH, groups, -1).transpose(1, 2)
            for x in (keys, values)))

    def masked():
        """Nothing is copied: every cached token is read, and a mask hides those not selected."""
        mask = torch.zeros(batch, 1, 1, TOKENS, dtype=torch.bool, device="cuda")
        return by_group(sdpa, *whole, attn_mask=mask.scatter_(3, tokens[:, None, None].long(), True))

    arms = {
        "silkern": silkern,
        "gather_sdpa": lambda: gathered(sdpa),
        "gather_matmul": lambda: gathered(products),
        "mask_sdpa": masked,
    }
    want, *others = (arm() for arm in arms.values())
    error = max((want - other).abs().max().item() for other in others)
    assert error < 2e-2, error
    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "dtype": "float16",
            "max_difference": error, "arms": measure(arms)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = {
        "silkern": __version__, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "triton": triton.__version__,
        "localization": [localization(b, k) for b in (1, 32, 256) for k in (512, 2048)],
        "layer": [layer(shape, batch) for shape in SHAPES for batch in QUERIES],
    }
    show(report)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

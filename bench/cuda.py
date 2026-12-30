"""What a sparse-attention layer costs on an NVIDIA GPU.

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

from bench.cost import BLOCK_SIZE, LATENT, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show
from silkern import Partial, __version__, attend_cuda, combine_cuda, localize_cuda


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


def layer(shape: Shape, batch: int) -> dict:
    """A sparse-attention layer on one rank: SILKern, and PyTorch's own attention on a copy.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    generator = torch.Generator("cuda").manual_seed(0)
    size = batch * TOKENS

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    caches = [normal(size, groups, dim).half() for dim in (key_dim, value_dim)]
    queries = normal(batch, heads, key_dim)
    table = torch.randperm(size // BLOCK_SIZE, generator=generator, device="cuda").int().view(batch, -1)
    req_ids = torch.arange(batch, dtype=torch.int32, device="cuda")
    tokens = torch.stack([
        torch.randperm(TOKENS, generator=generator, device="cuda")[:WIDTH] for _ in range(batch)
    ]).int()
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    # The same cache with the tokens of a query side by side, as PyTorch's own attention needs it.
    whole = [x.unflatten(0, (-1, BLOCK_SIZE))[table].flatten(1, 2).transpose(1, 2).contiguous()
             for x in caches]
    first = torch.arange(0, batch * groups * TOKENS, TOKENS, device="cuda").view(batch, groups, 1)

    def empty(*shape, kind=torch.float32):
        return torch.empty(shape, dtype=kind, device="cuda")

    chosen = (torch.empty_like(tokens), empty(batch, 32, kind=torch.int32))
    partial = Partial(
        empty(32, batch, heads, value_dim), empty(32, batch, heads), empty(32, batch, heads))
    output = empty(batch, heads, value_dim)

    def silkern():
        slots, counts = localize_cuda(req_ids, table, tokens, **geometry, strands=32, out=chosen)
        return combine_cuda(attend_cuda(queries, *caches, slots, counts, out=partial), out=output)

    def gather(together=1):
        """Copy the selected rows first, in the steps of MLX LM when it decodes with Qwen4.

        Of the heads that share a copy, ``together`` are passed as the queries of one head.
        """
        rows = (first + tokens[:, None]).flatten()
        k, v = (x.flatten(0, 2).index_select(0, rows).view(batch, groups, WIDTH, -1) for x in whole)
        q = queries.half().view(batch, -1, together, key_dim)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=q.shape[1] != groups).reshape(batch, heads, value_dim)

    arms = {"silkern": silkern, "gather": gather,
            "gather_by_group": lambda: gather(heads // groups)}
    want, *others = (arm() for arm in arms.values())
    error = max((want - other).abs().max().item() for other in others)
    assert error < 2e-2, error
    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "dtype": "float16",
            "max_difference": error, "arms": measure(arms, replays=200 // batch)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = {
        "silkern": __version__, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "triton": triton.__version__,
        "layer": [layer(shape, batch) for shape in SHAPES for batch in QUERIES],
        "latent": [layer(LATENT, batch) for batch in QUERIES],
    }
    show(report)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

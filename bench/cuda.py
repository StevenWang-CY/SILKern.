"""What a sparse-attention layer costs on an NVIDIA GPU.

Every arm is captured in a CUDA graph, as decode steps are, and timed by CUDA events around a
block of replays. The layers of a graph read different caches in turn, as in a model. A block's
launches run back to back, so the figures are device time per layer, not latency of a single
call. All arms take turns, and the median of their turns counts.

    python -m bench.cuda --output cuda.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections.abc import Callable
from pathlib import Path

import torch
import triton

from bench.cost import BLOCK_SIZE, LATENT, QUERIES, SHAPES, TOKENS, WIDTH, Shape, show, spread
from silkern import __version__, attend_cuda, combine_cuda, localize_cuda

#: Milliseconds that a block of replays takes at least, and the number of blocks.
SPAN, BLOCKS = 10, 21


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


def clock(graph: torch.cuda.CUDAGraph, replays: int) -> float:
    """Milliseconds that a replay takes on the GPU."""
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / replays


def measure(arms: dict[str, Callable[[int], object]], *, caches: int) -> dict:
    """Microseconds per layer. A graph has one layer for each cache."""
    def layers(arm: Callable[[int], object]) -> None:
        for i in range(caches):
            arm(i)

    graphs = {name: captured(lambda arm=arm: layers(arm)) for name, arm in arms.items()}
    replays = {name: math.ceil(SPAN / min(clock(graph, 3) for _ in range(3)))
               for name, graph in graphs.items()}
    samples: dict[str, list[float]] = {name: [] for name in arms}
    names = list(arms)
    for block in range(BLOCKS):
        for name in names[block % len(names) :] + names[: block % len(names)]:
            samples[name].append(clock(graphs[name], replays[name]) * 1e3 / caches)
    return {name: spread(times) for name, times in samples.items()}


def layer(shape: Shape, batch: int) -> dict:
    """A sparse-attention layer on one rank: SILKern, and PyTorch's own attention on a copy.

    Every query belongs to a request of its own, with ``TOKENS`` cached tokens.
    """
    model, heads, groups, key_dim, value_dim = shape
    half = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
    generator = torch.Generator("cuda").manual_seed(0)
    size, count = batch * TOKENS, shape.caches(batch)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    def permutation(n):
        return torch.randperm(n, generator=generator, device="cuda")

    queries = normal(batch, heads, key_dim)
    req_ids = torch.arange(batch, dtype=torch.int32, device="cuda")
    geometry = dict(block_size=BLOCK_SIZE, dcp_size=1, dcp_rank=0)
    first = torch.arange(0, batch * groups * TOKENS, TOKENS, device="cuda").view(batch, groups, 1)
    caches, tables, selections, whole = [], [], [], []
    for _ in range(count):
        cache = [normal(size, groups, dim).to(half) for dim in (key_dim, value_dim)]
        table = permutation(size // BLOCK_SIZE).int().view(batch, -1)
        caches.append(cache)
        tables.append(table)
        selections.append(torch.stack([permutation(TOKENS)[:WIDTH] for _ in range(batch)]).int())
        # The same cache with the tokens of a query side by side, as PyTorch's own attention needs it.
        whole.append([
            x.unflatten(0, (-1, BLOCK_SIZE))[table].flatten(1, 2).transpose(1, 2).contiguous()
            for x in cache])

    def silkern(tensor_cores):
        """The kernels with buffers for what they return, so that a graph allocates nothing."""
        def attend(i, slots, counts, **buffers):
            return attend_cuda(
                queries, *caches[i], slots, counts, tensor_cores=tensor_cores, **buffers)

        chosen = localize_cuda(req_ids, tables[0], selections[0], **geometry, strands=32)
        partial = attend(0, *chosen)
        output = combine_cuda(partial)

        def launch(i):
            slots, counts = localize_cuda(
                req_ids, tables[i], selections[i], **geometry, strands=32, out=chosen)
            return combine_cuda(attend(i, slots, counts, out=partial), out=output)

        return launch

    def gather(i, together=1):
        """Copy the selected rows first, in the steps of MLX LM when it decodes with Qwen4.

        Of the heads that share a copy, ``together`` are passed as the queries of one head.
        """
        rows = (first + selections[i][:, None]).flatten()
        k, v = (x.flatten(0, 2).index_select(0, rows).view(batch, groups, WIDTH, -1) for x in whole[i])
        q = queries.to(half).view(batch, -1, together, key_dim)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=q.shape[1] != groups).reshape(batch, heads, value_dim)

    arms = {"silkern": silkern(False), "silkern_tensor_cores": silkern(True), "gather": gather,
            "gather_by_group": lambda i: gather(i, heads // groups)}
    error = 0.0
    for i in range(count):
        want = arms["silkern"](i).clone()
        error = max(error, *((want - arm(i)).abs().max().item() for arm in arms.values()))
    assert error < 3e-2, error
    return {**shape._asdict(), "batch": batch, "cached": TOKENS, "width": WIDTH,
            "caches": count, "dtype": str(half).removeprefix("torch."),
            "max_difference": error, "arms": measure(arms, caches=count)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    layers = []
    for shape in (*SHAPES, LATENT):
        for batch in QUERIES:
            layers.append(layer(shape, batch))
            torch.cuda.empty_cache()
    report = {
        "silkern": __version__, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "triton": triton.__version__,
        "layer": layers[: -len(QUERIES)], "latent": layers[-len(QUERIES) :],
    }
    show(report)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

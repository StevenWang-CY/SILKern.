# Guide

[README](../README.md) · [Report](report.md) · [Contract](contract.md) · [Evidence](../evidence/README.md)

## Three steps

Every backend has the same functions, named after it: `localize_mlx`, `attend_mlx`,
`combine_mlx`, and likewise `_cuda` and `_reference`.

```python
import random

from silkern import attend_reference, combine_reference, localize_reference

rng = random.Random(0)
cache = [[[rng.randrange(-64, 64) / 32 for _ in range(32)]] for _ in range(16)]  # 16 tokens
query, tokens = [[cache[3][0]]], [[8, 5, 13, 7, -1, 2]]


def attention(ranks):
    partials = []
    for rank in range(ranks):
        held = cache[rank::ranks]  # The tokens this rank stores, here in one block each.
        slots, counts = localize_reference(
            [0], [list(range(16 // ranks))], tokens,
            block_size=1, dcp_size=ranks, dcp_rank=rank, strands=8,
        )
        partials.append(attend_reference(query, held, held, slots, counts))
    return combine_reference(partials)


assert attention(1) == attention(2) == attention(4) == attention(8)
```

**Choose `strands` once** and keep it everywhere the results must agree: samplers, trainers, tests.
32 is the maximum and a good choice. It allows up to 32 ranks, and one GPU sums the strands in
parallel.

**If the cache is dealt out in runs of tokens**, such as `dcp_interleave=64`, pass `max_ranks=8` as
well. Selectors tend to pick neighbors, which would all fall into one strand, and the longest strand
decides how long a GPU takes. With `max_ranks=8`, four strands share every run, and up to 8 ranks
still agree. Choose both once, like `strands`, and pass them on a single rank too: they decide which
tokens a strand holds.

The kernels compute no gradients. A trainer can use them wherever it recomputes what a sampler saw,
but not in the pass it differentiates.

Call `localize` without `strands` if you only need slots for another attention kernel.

## Apple silicon

```bash
python -m pip install "silkern[mlx] @ https://github.com/StevenWang-CY/SILKern./releases/download/v4.0.0/silkern-4.0.0-py3-none-any.whl"
```

```python
import mlx.core as mx

from silkern import attend_mlx, combine_mlx, localize_mlx

keys = mx.random.normal((512, 4, 64))  # slots, groups, key_dim
values = mx.random.normal((512, 4, 64))
queries = mx.random.normal((2, 8, 64))  # batch, heads, key_dim
tokens = mx.random.randint(0, 512, (2, 100))

if mx.metal.is_available():
    slots, counts = localize_mlx(
        mx.array([0, 0]), mx.arange(8)[None], tokens,
        block_size=64, dcp_size=1, dcp_rank=0, strands=32,
    )
    output = combine_mlx(attend_mlx(queries, keys, values, slots, counts))
    assert output.shape == (2, 8, 64)
```

- Results are lazy, like every MLX array. A whole decode step can stay one graph.
- `parts=`, `shared=` and `chains=` say how the work is divided between GPU cores. The defaults follow
  from the shapes and the number of queries, and no choice changes a bit. A batch of another size can
  compile another kernel. Pass all three to keep to one.
- `localize_mlx` runs a Metal kernel on a GPU stream and MLX's own operations on a CPU
  stream. Attention needs Metal.
- Pass the whole cache. MLX copies a slice whose rows are not contiguous before a kernel can read
  it, and the copy holds every cached token, not only the selected ones. If one latent vector holds
  keys and values, pass it as both and drop the extra channels of the output.
- In threads, give each worker a stream from `mx.new_thread_local_stream` through `stream=`.
- `mx.compile` works. `shapeless=True` is refused by MLX, because it would replay the first
  call's shapes.

## NVIDIA

```bash
python -m pip install "silkern[gpu] @ https://github.com/StevenWang-CY/SILKern./releases/download/v4.0.0/silkern-4.0.0-py3-none-any.whl"
```

PyTorch's usual build starts with Turing. For GPUs of the Pascal and Volta generations, install its build
for CUDA 12.6 first.

Every function takes `out=`, the buffers to write into. A call that receives them allocates
nothing, so the three steps can be captured in one CUDA graph and replayed. Only a list of partial
results is copied into one tensor before `combine_cuda` can read it.

```python
import gc

import torch

from silkern import Partial, attend_cuda, combine_cuda, localize_cuda

batch, heads, dim, width, strands = 2, 8, 64, 100, 32


def empty(*shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device="cuda")


keys, values = torch.randn(512, 4, dim, device="cuda"), torch.randn(512, 4, dim, device="cuda")
queries = torch.randn(batch, heads, dim, device="cuda")
req_ids = torch.zeros(batch, dtype=torch.int32, device="cuda")
block_table = torch.arange(8, dtype=torch.int32, device="cuda")[None]
tokens = torch.randint(512, (batch, width), dtype=torch.int32, device="cuda")

chosen = empty(batch, width, dtype=torch.int32), empty(batch, strands, dtype=torch.int32)
partial = Partial(
    empty(strands, batch, heads, dim), empty(strands, batch, heads), empty(strands, batch, heads)
)
output = empty(batch, heads, dim)


def step():
    localize_cuda(req_ids, block_table, tokens, block_size=64, dcp_size=1, dcp_rank=0,
                  strands=strands, out=chosen)
    attend_cuda(queries, keys, values, *chosen, out=partial)
    combine_cuda(partial, out=output)


step()  # Compile the kernels before capture, with the buffers the graph will use.
graph = torch.cuda.CUDAGraph()
gc.disable()
with torch.cuda.graph(graph):
    step()
gc.enable()
graph.replay()
```

- Update inputs in place between replays; a graph reads the same addresses every time.
- Keep Python's garbage collector off during capture. If it frees any loaded Triton kernel,
  the graph becomes invalid.
- Tensors must be contiguous. Only `keys` and `values` may be views whose rows lie apart:
  `cache.transpose(0, 1)` of a cache that stores heads before tokens, or `latent[..., :512]`.
- `parts=` and `shared=` say how many programs a row gets and how many heads that read the same keys
  a program takes. The defaults follow from the shapes and the number of queries, and no choice changes
  a bit. If `out` is given, it has room for some number of parts, and that is the default.
- A batch of another size can compile another kernel, so warm up with every size. Or pass `parts=` and
  `shared=`, which keep `attend_cuda` to one kernel. `localize_cuda` then still has three, for up to 32
  strands in all rows together, for up to 16 rows, and for more.
- Rows wider than 4096 are localized in tiles. Pass `workspace=`, sized by `silkern.cuda.workspace_shape`,
  to keep that free of allocation too. Up to 8192, a batch of at most four rows needs none if a rank has at
  least 16 strands of each.
- [`portable=False`](#gpus-of-one-kind) needs a cache in float16, or in bfloat16 on GPUs of compute
  capability 8.0 or later. Queries and weights are rounded to the type of the cache, and in float16 a query
  of 65520 or more would become infinite. A program takes up to sixteen heads that read the same keys,
  whatever `shared=` says.

## GPUs of one kind

By default, every GPU that passes [the check below](#check-your-own-machine) returns the reference's
bits. If all ranks have the same kind of GPU, they only have to agree with each other, and
`attend_mlx(..., portable=False)` is faster, and so is `attend_cuda(..., portable=False)` from Ampere
on. They take logits and weighted sums from matrix products on the tensor cores of an NVIDIA GPU, and
exponentials from an instruction of an Apple GPU. The strands and their tree stay the same, so the
output still has the same bits on every number of ranks, however the work is divided. But no vendor
documents how these operations round, so other GPUs may return other bits. All ranks have to choose the
same.

## Several ranks

Each rank localizes against its own block table and attends to its own cache. It folds its strands
into one partial result, gathers those of all ranks, and combines them. In this program every rank
is a process:

```python
import hashlib

import mlx.core as mx

from silkern import Partial, attend_mlx, combine_mlx, fold_mlx, localize_mlx

group = mx.distributed.init()
rank, ranks = group.rank(), group.size()

mx.random.seed(0)  # Every process draws the same tokens, and keeps those its rank stores.
keys, values = (x[rank::ranks] for x in mx.random.normal((2, 4096, 4, 64)))
queries = mx.random.normal((2, 8, 64))
tokens = mx.argsort(mx.random.normal((2, 4096)))[:, :1000]

if mx.metal.is_available():
    slots, counts = localize_mlx(
        mx.array([0, 0]), mx.arange(len(keys) // 64)[None], tokens,
        block_size=64, dcp_size=ranks, dcp_rank=rank, strands=32,
    )
    mine = fold_mlx(attend_mlx(queries, keys, values, slots, counts))
    every = Partial(*(mx.distributed.all_gather(x) for x in mine))  # Ranks first, in order.
    output = combine_mlx(every)
    print(hashlib.sha256(memoryview(output.flatten())).hexdigest())
```

```bash
python ranks.py                  # One rank prints the digest of its output.
mlx.launch -n 4 python ranks.py  # Each of four ranks prints the same one.
```

On CUDA, `fold_cuda` can write its result as one message, and `combine_cuda` reads messages as they
arrive. So one collective is enough, and nothing is copied before or after it:

```python
import hashlib
import os

import torch
import torch.distributed as dist

from silkern import attend_cuda, combine_cuda, fold_cuda, localize_cuda

rank, ranks = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
if ranks > 1:
    dist.init_process_group("nccl")
batch, heads, dim = 2, 8, 64

random = torch.Generator("cuda").manual_seed(0)  # Every process draws the same tokens.
keys, values = (x[rank::ranks].contiguous() for x in torch.randn(
    2, 4096, 4, dim, generator=random, device="cuda"))
queries = torch.randn(batch, heads, dim, generator=random, device="cuda")
tokens = torch.rand(batch, 4096, generator=random, device="cuda").argsort()[:, :1000].int().contiguous()
req_ids = torch.zeros(batch, dtype=torch.int32, device="cuda")
block_table = torch.arange(len(keys) // 64, dtype=torch.int32, device="cuda")[None]

slots, counts = localize_cuda(
    req_ids, block_table, tokens, block_size=64, dcp_size=ranks, dcp_rank=rank, strands=32)
message = torch.empty(heads, batch, dim + 2, device="cuda")
fold_cuda(attend_cuda(queries, keys, values, slots, counts), out=message)
received = message[None]
if ranks > 1:
    received = torch.empty(ranks, *message.shape, device="cuda")
    dist.all_gather_single(received.flatten(0, 1), message)
output = combine_cuda(received)
print(hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest())
```

`torchrun --nproc-per-node=4 ranks.py` prints one digest four times, the same one as `python ranks.py`.

Heads come first in a message. Under tensor parallelism, where every rank goes on with its share of the
heads, `all_to_all_single` sends each rank only these. They arrive as `(ranks, heads // ranks, batch,
value_dim + 2)`. A CUDA graph can hold the exchange along with the kernels. Delete the graph before the
process group, or `destroy_process_group` can hang.

Fold before the exchange: parts that were not folded would arrive in another order and give other bits.
Keep the exchanged numbers in float32, because rounding them to a shorter type on the wire would make the
result depend on the number of ranks again.

The strands keep the selector's order, so it has to be the same on any number of ranks. If a
distributed selector merges its candidates differently, sort each row before localizing it.

[`bench/decode.py`](../bench/decode.py) runs a real model this way, all ranks on one GPU.

## Relation to vLLM

Where every block is mapped, `localize` without `strands` returns what vLLM's
`triton_filter_and_convert_dcp_index` returns with `return_valid_counts=True`: the same slots in the
same order, for rows up to 4096 wide and for wider ones whose width is a power of two. In other rows
vLLM reserves space with an atomic, whose order changes from run to run. vLLM then adds one partial
result per rank, which is the step SILKern replaces.

## Check your own machine

```bash
silkern-verify-mlx --require-device   # Apple silicon
silkern-verify --require-device       # NVIDIA
```

Each compares its backend with the Python reference, bit for bit, on thirteen geometries at up to 32
ranks. Exit status 0 means every cell passed, 1 that one failed, and 3 that `--require-device`
found no backend.

## When something is refused

| Message | Cause |
|---|---|
| `strands must be a power of two divisible by dcp_size` | 3 ranks cannot share 32 strands; the number of ranks must be a power of two |
| `strands cannot share a run` | A run of `dcp_interleave` tokens cannot be divided evenly by `strands / max_ranks`; raise `max_ranks` or leave it out |
| `key_dim and value_dim of 32` | Dimensions are cut into 32 equal runs; pad smaller heads with zeros and pass their own `scale` |
| `attention needs a Metal GPU stream` | A CPU stream was passed, or there is no Metal GPU |
| `must be contiguous and resolved` | Call `.contiguous()` or `.resolve_neg()` before binding a CUDA tensor |
| `requires a gradient, which the kernels do not compute` | Call the kernels under `torch.no_grad()` |
| `Triton is unavailable; ...` | The message ends with the import error of your installation |

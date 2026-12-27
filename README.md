<div align="center">

<img src="assets/logo-text.svg" width="350" alt="SILKern">

Sparse-attention kernels with bit-identical output at every degree of context parallelism,<br>
for Apple silicon and CUDA.

[![CI](https://img.shields.io/github/actions/workflow/status/StevenWang-CY/SILKern./ci.yml?branch=main&label=CI)](https://github.com/StevenWang-CY/SILKern./actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/StevenWang-CY/SILKern.?label=release)](https://github.com/StevenWang-CY/SILKern./releases/latest)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FStevenWang-CY%2FSILKern.%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/StevenWang-CY/SILKern.)](LICENSE)

[Report](docs/report.md) · [Guide](docs/guide.md) · [Contract](docs/contract.md) · [Evidence](evidence/README.md) · [Changelog](CHANGELOG.md)

</div>

Decode context parallelism splits a KV cache across ranks, usually one GPU each. Every rank
reduces its share of the attention sum, and the shares are merged. Floating-point addition is not
associative, so the output depends on the number of ranks, and greedy text soon diverges.

SILKern divides the selected tokens into 32 strands that never span two ranks, and always folds
them along the same tree. The number of ranks decides where a node of the tree is computed, and
nothing else.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-fold-narrow.svg">
  <img src="assets/fig-fold.svg" width="100%" alt="Sixteen selected tokens reduced on one, two and four ranks. With one partial result per rank, the tree and the last digits of the output change with the number of ranks. With four strands folded in half, both stay the same.">
</picture>

<p align="center"><em>One reduction on 1, 2 and 4 ranks. Boxes are ranks, cells are selected tokens, dots are partial results, and wide lines cross between ranks.</em></p>

## Results

**The text stays the same.** Qwen3-1.7B answers 64 math problems with sparse attention. When each
rank returns one partial result, nine of ten answers change within 384 tokens. With strands none
does.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-text-narrow.svg">
  <img src="assets/fig-text.svg" width="100%" alt="Number of generations still identical to one rank, against generated tokens. SILKern stays at 64 of 64 on 2, 4 and 8 ranks. With one partial result per rank the number falls steadily toward zero.">
</picture>

**It is also faster.** The kernels read keys and values in place, where a framework gathers the
selected rows before it attends to them.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-cost-narrow.svg">
  <img src="assets/fig-cost.svg" width="100%" alt="Speedup of one selected-attention layer over gathering the keys and values first, for five shapes on an Apple M5 Max and an NVIDIA T4.">
</picture>

The [report](docs/report.md) explains the method, the measurements and their limits in a few
minutes of reading.

## Install

```bash
python -m pip install "silkern[mlx] @ https://github.com/StevenWang-CY/SILKern./releases/download/v3.0.0/silkern-3.0.0-py3-none-any.whl"
```

`silkern[mlx]` is for Apple silicon and `silkern[gpu]` for CUDA, with PyTorch and Triton. Plain
`silkern` has no dependencies and contains the reference implementation. Python 3.11 or later.

## Quickstart

The same attention on one rank and on eight, here all on one Apple GPU:

```python
import mlx.core as mx
from silkern import attend_mlx, combine_mlx, localize_mlx

keys, values = mx.random.normal((2, 4096, 8, 128))  # tokens, groups, channels
queries = mx.random.normal((1, 16, 128))  # batch, heads, channels
tokens = mx.argsort(mx.random.normal((1, 4096)))[:, :1024]  # what a selector chose


def attention(ranks):
    partials = []
    for rank in range(ranks):
        k, v = keys[rank::ranks], values[rank::ranks]  # the tokens this rank stores
        slots, counts = localize_mlx(
            mx.array([0]), mx.arange(len(k) // 64)[None], tokens,
            block_size=64, dcp_size=ranks, dcp_rank=rank, strands=32,
        )
        partials.append(attend_mlx(queries, k, v, slots, counts))
    return combine_mlx(partials)


if mx.metal.is_available():
    assert mx.array_equal(attention(1), attention(8))
```

| Step | What it does |
|---|---|
| `localize` | Turns selected positions into slots of this rank's cache, grouped by strand |
| `attend` | Reduces each strand, reading keys and values in place |
| `combine` | Folds the partial results of all ranks into the output |

Each function ends in `_mlx`, `_cuda` or `_reference`. The [guide](docs/guide.md) covers CUDA
graphs, several GPUs, streams and threads.

## Check your machine

A backend is correct when it returns the bits of the [Python reference](silkern/reference.py).
These commands compare the two on your device:

```bash
silkern-verify-mlx --require-device  # Apple silicon
silkern-verify --require-device      # CUDA
```

## Scope

SILKern computes attention over tokens that were already selected. Selection, projections and
sampling stay with you, and have to be independent of the number of ranks for a whole model to be.
The number of ranks is a power of two up to 32. The [contract](docs/contract.md) states every rule.

## Citation

```bibtex
@software{silkern2026,
  title   = {SILKern: sparse attention with the same bits on any number of ranks},
  author  = {{The SILKern Authors}},
  year    = {2026},
  version = {3.0.0},
  license = {Apache-2.0},
  url     = {https://github.com/StevenWang-CY/SILKern.}
}
```

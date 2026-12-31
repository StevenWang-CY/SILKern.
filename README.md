<div align="center">

<img src="assets/logo-text.svg" width="350" alt="SILKern">

**Split-invariant LLM kernels**

Sparse attention with bit-identical output, however many GPUs share the KV cache.<br>
For Apple silicon and CUDA.

[![CI](https://img.shields.io/github/actions/workflow/status/StevenWang-CY/SILKern./ci.yml?branch=main&label=CI)](https://github.com/StevenWang-CY/SILKern./actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/StevenWang-CY/SILKern.?label=release)](https://github.com/StevenWang-CY/SILKern./releases/latest)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FStevenWang-CY%2FSILKern.%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/StevenWang-CY/SILKern.)](LICENSE)

[Report](docs/report.md) · [Guide](docs/guide.md) · [Contract](docs/contract.md) · [Evidence](evidence/README.md) · [Changelog](CHANGELOG.md)

</div>

Decode context parallelism (DCP) deals the tokens of a KV cache out to several ranks in turn,
usually one GPU each. Every rank computes its part of the attention sum, and the parts are added.
Floating-point addition is not associative, so the output depends on the number of ranks, and greedy
text soon diverges.

Sparse attention reads only the tokens that a selector chose. SILKern puts token *t* in strand *t*
mod 32. The number of ranks divides 32, so no strand spans two ranks. Each strand has a sum of its
own, and the 32 sums are always added along the same tree. The number of ranks decides where a node
of the tree is computed, and nothing else.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-fold-narrow.svg">
  <img src="assets/fig-fold.svg" width="100%" alt="Sixteen selected tokens added up on one, two and four ranks. With one sum per rank, the tree and the last digits of the output change with the number of ranks. With one sum per strand, both stay the same.">
</picture>

<p align="center"><em>Boxes are ranks, cells are tokens, colors are strands (four here, 32 in SILKern), dots are sums, and wide lines join ranks. Red digits change with the number of ranks.</em></p>

## How it works

Every rank runs the same three steps. `localize` turns the selected tokens into slots of the rank's
own cache, grouped by strand. `attend` reads keys and values at these slots and sums each strand. The
rank folds its sums into one partial result and sends it, and `combine` joins those of all ranks.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-system-narrow.svg">
  <img src="assets/fig-system.svg" width="100%" alt="A query on two ranks. A selector gives both ranks the same row of tokens. Each rank localizes the tokens it stores, attends to them in its own cache, gets one partial result per strand and folds them into one. Combine joins the partial results of both ranks into the output.">
</picture>

<p align="center"><em>Colors are strands. P is a rank's block table, s the slots of its tokens, and n their number per strand. A partial result is the weighted sum N of the values, the sum Z of the weights, and the power of two m that both are relative to. exp2(x) is 2<sup>x</sup>.</em></p>

## Results

**The text stays the same.** Qwen3-1.7B answers 64 math problems with sparse attention, on ranks
that take turns on one GPU. With one sum per rank, at least 58 of the 64 generations change within 384
tokens. With SILKern none does.

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-text-narrow.svg">
  <img src="assets/fig-text.svg" width="100%" alt="Number of generations still identical to one rank, against generated tokens. SILKern stays at 64 of 64 on 2, 4 and 8 ranks. With one sum per rank the number falls steadily toward zero.">
</picture>

**It reads the cache in place.** In MLX or PyTorch, the selected keys and values are usually
gathered into a buffer first. Without that copy, a layer is faster for the attention shapes of all
six models in the figure, the first three of which select tokens themselves. The copy is the one that
MLX LM makes. For some shapes another call of the framework's attention [narrows the
lead](docs/report.md#results). Where dozens of heads share a key, as in multi-head latent attention,
gathering [can be faster](docs/report.md#limits).

<picture>
  <source media="(max-width: 767px)" srcset="assets/fig-cost-narrow.svg">
  <img src="assets/fig-cost.svg" width="100%" alt="Speed of one sparse-attention layer against gathering the keys and values first, for the attention shapes of six models on an Apple M5 Max and on the tensor cores of an NVIDIA L4. SILKern is faster for all of them.">
</picture>

**It uses what a GPU does best.** With `portable=False`, as in the figure, SILKern takes its sums from the
tensor cores of an NVIDIA GPU, and its exponentials from an instruction of an Apple GPU. The output still
has the same bits on any number of ranks, if all of them have the same kind of GPU. By default, an Apple
GPU and [eight NVIDIA GPUs of seven generations](docs/report.md#results) agree as well.

The [report](docs/report.md) explains the method, the measurements and their limits.

## Install

```bash
python -m pip install "silkern[mlx] @ https://github.com/StevenWang-CY/SILKern./releases/download/v4.0.0/silkern-4.0.0-py3-none-any.whl"
```

`silkern[mlx]` is for Apple silicon and `silkern[gpu]` for CUDA, with PyTorch and Triton. Plain
`silkern` has no dependencies and contains the reference implementation. Python 3.11 or later.

## Quickstart

The same attention on one rank and on eight, here all on one Apple GPU:

```python
import mlx.core as mx
from silkern import attend_mlx, combine_mlx, localize_mlx

keys, values = mx.random.normal((2, 4096, 8, 128))  # tokens, key and value heads, channels
queries = mx.random.normal((1, 16, 128))  # batch, heads, channels
tokens = mx.argsort(mx.random.normal((1, 4096)))[:, :1024]  # what a selector chose


def attention(ranks):
    partials = []
    for rank in range(ranks):
        k, v = keys[rank::ranks], values[rank::ranks]  # the tokens this rank stores
        blocks = mx.arange(len(k) // 64)[None]  # where each block of 64 tokens lies in k and v
        slots, counts = localize_mlx(
            mx.array([0]), blocks, tokens,  # each query's row of `blocks`, the table, its tokens
            block_size=64, dcp_size=ranks, dcp_rank=rank, strands=32,
        )
        partials.append(attend_mlx(queries, k, v, slots, counts))
    return combine_mlx(partials)


if mx.metal.is_available():
    assert mx.array_equal(attention(1), attention(8))
```

Each function ends in `_mlx`, `_cuda` or `_reference`. The [guide](docs/guide.md) covers CUDA
graphs, several ranks, streams and threads.

## Check your machine

A backend is correct when it returns the bits of the [Python reference](silkern/reference.py).
These commands compare the two on your device:

```bash
silkern-verify-mlx --require-device  # Apple silicon
silkern-verify --require-device      # CUDA
```

## Scope

SILKern computes attention over tokens that were already selected, and no gradients. Selection,
projections and sampling stay with you. The whole model gives the same bits only if they do too. The
number of ranks is a power of two up to 32. The [contract](docs/contract.md) states every rule.

## Citation

```bibtex
@software{silkern2026,
  title   = {SILKern: split-invariant LLM kernels},
  author  = {{The SILKern Authors}},
  year    = {2026},
  version = {4.0.0},
  license = {Apache-2.0},
  url     = {https://github.com/StevenWang-CY/SILKern.}
}
```

# Contract

[README](../README.md) · [Report](report.md) · [Guide](guide.md) · [Evidence](../evidence/README.md)

The reference, [`silkern/reference.py`](../silkern/reference.py), defines every result in plain
Python. This page states the same rules in words. A backend conforms when it returns the
reference's integers and the reference's 32 bits per value.

## Localize

| Input | Shape | Meaning |
|---|---|---|
| `req_ids` | `(batch,)` | Row of the block table each selection uses |
| `block_table` | `(requests, blocks)` | Local block to physical block, for this rank's cache |
| `tokens` | `(batch, width)` | Selected global token positions, in the selector's order; `width` is at most 16384 |
| `block_size` | | Tokens per block |
| `dcp_size`, `dcp_rank` | | Number of ranks, and this one |
| `dcp_interleave` | default 1 | Consecutive tokens a rank owns; divides `block_size` |
| `strands` | default none | Power of two, at most 32, that `dcp_size` divides |
| `max_ranks` | default `strands` | Largest number of ranks that must agree; divides `strands`, and `dcp_size` divides it |

Arrays hold int32. MLX ones may also hold uint32, as `argsort` returns them.

A position `t` maps to a slot of this rank's cache as follows:

```text
period = t // (dcp_interleave * dcp_size)
local  = period * dcp_interleave + t % dcp_interleave
slot   = block_table[request][local // block_size] * block_size + local % block_size
```

It is dropped when `t` is negative, when `(t // dcp_interleave) % dcp_size` is another
rank, when the request is outside the table, or when the block is beyond the table or its
entry is negative. Dropping is never an error, and the counts show it. Nothing checks an entry
against the size of the cache: one past its end leads attention to read out of bounds.

`slots` has the shape of `tokens`: survivors first, then `-1`. Without `strands` they keep the
selector's order, and `counts` is `(batch,)`. With `strands`, `split = strands // max_ranks` of them
share every run of `dcp_interleave` tokens, which `split` must divide, and position `t` belongs to

```text
strand = (t // dcp_interleave) % max_ranks + (t % split) * max_ranks
```

By default `split` is 1 and the strand is the number of the run modulo `strands`. A rank stores
`segments = strands // dcp_size` strands and puts one after the other: strand `s` is segment
`s // dcp_size` of rank `s % dcp_size`, each segment keeps the selector's order, and `counts` is
`(batch, segments)`. Repeated positions stay repeated.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-localize-narrow.svg">
  <img src="../assets/fig-localize.svg" width="100%" alt="One row of six tokens on rank 0 of two. The rank keeps the three tokens it stores and turns each into its local position, then into a slot by way of the block table. The slots are grouped by strand, and the rest of the row is filled with minus one.">
</picture>

<p align="center"><em>Rank r = 0 of D = 2, with four strands and blocks of S = 64 tokens. P is the block table, ℓ a token's local position, a its slot, s the grouped slots, and n their number per strand.</em></p>

## Attend

`queries` is `(batch, heads, key_dim)`. `keys` and `values` are the whole cache,
`(slots, groups, dim)`, in float32, bfloat16 or float16; `heads` is a multiple of `groups`,
and head `h` reads group `h // (heads / groups)`. Both dimensions are multiples of 32. All
arithmetic is float32.

Each head reduces each strand on its own. The segment's slots are cut into chunks of eight, in
order, and the chunks go to the strand's two *chains* in turn. A chain starts with sums of zero and a
`peak` of minus infinity, and takes its chunks in order:

1. **Logits.** The query is multiplied by `scale`, by default `key_dim ** -0.5`. The channels are
   cut into 32 equal runs; each run is summed with fma from left to right; the 32 sums fold in half.
2. **Weights.** The exponential of a logit is `p * 2**n`, with an integer `n` and `p` between 0.68 and
   1.46. `peak` becomes the chain's largest `n` so far, and a token weighs `w = p * 2**(n - peak)`.
3. **Sums.** The running values are multiplied by `rescale = 2**(old peak - peak)`. Then each token in
   turn, with value `v`, sets `values = fma(w, v, values)`. The eight weights are added from left to
   right, and `weight = fma(weight, rescale, their sum)`.

The two chains then join like two partials, as described below. No number of ranks cuts a strand, so
its inner order is free. With two chains, two cores can share the work on a strand.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-attend-narrow.svg">
  <img src="../assets/fig-attend.svg" width="100%" alt="Eight tokens of a chain. The query and eight keys are cut into 32 runs of channels, each run is summed, and the 32 sums of a token fold into its logit. The logits and the old peak give the new peak and eight weights. The running values are scaled to the new peak and take in the eight weighted values in order.">
</picture>

<p align="center"><em>Eight tokens of one chain for one head, with eight of the 32 runs drawn. q is the scaled query, z a logit, m the peak, N the running values, and Z the running weight. A prime marks their new state, and exp2(x) is 2<sup>x</sup>.</em></p>

The result is a `Partial`: weighted `values`, their `weight`, and the `peak` they are relative to.
Its first axis counts parts: one for each strand, two if its chains are still apart, or fewer if the
backend has already folded some.

## Fold and combine

**Folding in half** joins item `i` with item `i + n/2` for every `i < n/2`, and repeats until
one item is left. The 32 sums of a logit, the strands and the ranks all fold this way.

Two partials join by scaling the one with the smaller peak onto the other:
`fma(low, 2**(low.peak - high.peak), high)` for the values and the weight. A power of two only
changes an exponent, so scaling rounds nothing.

`combine` takes one partial per rank, in rank order. If each still has `p` parts, part `i`
of rank `r` is leaf `i * ranks + r`. It folds all leaves and returns `values / weight`, or
zeros where nothing was selected. `fold` reduces one rank's parts to a single one, which
changes the size of a message and nothing else.

## Arithmetic

Every operation is a float32 add, multiply, fma or divide, rounded to nearest. Every multiply-add is
written as an fma, or its product is exact like that of a weight, so a compiler has nothing to fuse. For
a logit `x`, one fma adds `x * log2(e)` to 1.5 * 2<sup>23</sup>, and subtracting that number again leaves
the integer `n`. Two more take `n * ln(2)` from `x`, the larger part of `ln(2)` first, and `p` is a
degree-6 polynomial in the rest, by Horner's rule with one fma for each step. For all logits up to 4096
in magnitude, `p` lies between 0.70 and 1.42 and is within 0.90 units in the last place. Powers of two from 2<sup>-58</sup> down are zero. The constants are
in [`silkern/float32.py`](../silkern/float32.py).

Apple GPUs before the M6 flush subnormal numbers to zero and NVIDIA GPUs keep them, so no result may be
one. A running value below 2<sup>-100</sup> in magnitude therefore becomes +0 before every chunk, after
each merge, and before the final division, even if the power of two was 1 or the other partial is empty.

## What is guaranteed

With `strands`, `max_ranks`, `dcp_interleave`, the queries, the selection and the cached values held
fixed, the output has the same bits

- for every `dcp_size` that divides `max_ranks`,
- for a row alone or in any batch, on every run, and however `parts`, `shared` and `chains` divide
  the work between the cores of a GPU,
- on every backend that passes conformance on its device.

**Conditions.** The selection must be the same, in the same order, on any number of ranks; if a
selector orders it differently, sort each row first. Queries, keys and values must be finite, and
logits below 2<sup>21</sup> in magnitude; a NaN in a selected token still reaches the output. Slots must
fit int32. Equality between Apple and other
devices also needs every query, key and value to be zero or at least 2<sup>-20</sup> in magnitude,
about 1e-6: then no result can be subnormal. With a bfloat16 cache 2<sup>-38</sup>, about 4e-12, is
enough, and in a float16 cache smaller keys and values are harmless too.

**GPUs of one kind.** With `portable=False`, `attend_mlx` and `attend_cuda` keep the strands, their tree
and the way in which partials join, but not the arithmetic inside a chain. On GPUs of one kind the output
has the same bits for every `dcp_size`, for a row alone or in any batch, on every run, and however the
work is divided. They are not the reference's bits.

**Not covered.** Another value of `strands`, `max_ranks` or `dcp_interleave` is another reduction
with other bits, and so is another library's attention kernel. The rest of the model is the
caller's: projections, the selector, collectives and sampling must be invariant on their own.

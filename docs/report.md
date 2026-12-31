# Sparse attention with the same bits, however many GPUs share the KV cache

[README](../README.md) · [Guide](guide.md) · [Contract](contract.md) · [Evidence](../evidence/README.md)

Decode context parallelism (DCP) splits a KV cache across ranks, usually one GPU each. Every rank
computes its part of the attention sum, and the parts are added. Floating-point addition is not
associative, so the output depends on the number of ranks. SILKern, short for *split-invariant LLM
kernels*, removes that dependence for sparse attention. The selected tokens always form the same 32
sums, added along the same tree, and the number of ranks decides only where each node of the tree is
computed. The kernels run on Metal and CUDA, and read the cache in place.

## Problem

Sparse attention selects a few thousand tokens from a long context and attends to those alone;
Qwen3.8-Flash-Next selects about 2048 for each query token [[1]](#references). With DCP on *D* ranks, rank
*t* mod *D* stores token *t*. Each rank attends to the selected tokens it stores and returns a
partial result: the weighted sum of the values, the sum of the weights, and the largest logit,
which was subtracted before the exponential. Two things outside the model then decide the last
bits.

**The order inside a rank.** First a kernel looks up where the cache holds each selected token. If
its parallel workers reserve output space with an atomic counter, the tokens can arrive in a new
order on every call. A prefix sum fixes this, and vLLM now uses one for all common widths
[[2]](#references).

**The grouping across ranks.** *D* ranks make *D* sums, so a different *D* groups the tokens
differently. In vLLM's own test with dense attention, reruns on the same number of ranks agree to
the bit, while log-probabilities on one and two ranks differ by 0.05 on average, weighted by
probability [[3]](#references). This matters whenever deployments of different size must agree, for
example when one samples text and another recomputes its probabilities.

## Method

**Strands.** Token *t* belongs to strand *t* mod 32. The number of ranks divides 32, so a strand is
stored on one rank whatever that number is. Engines also deal out runs of 64 tokens, and *t* is then
the number of a run. Selectors pick neighbors, so some strands become longer than others. If at most 8
ranks have to agree, four strands can [share each run](contract.md#localize), which evens them out.

**Folding in half.** Of *n* partial results, number *i* joins number *i* + *n*/2, and so on until
one is left. The strands of a rank are congruent modulo *D*, which makes them exactly the leaves
of one subtree. A rank therefore folds its own strands and sends a single partial result, and the
last levels of the tree join the ranks. Zhang et al. align subtrees with tensor-parallel ranks in
the same way [[4]](#references), and MLX's kernel for dense attention also deals the keys to 32 SIMD
groups in turn [[5]](#references).

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-fold-narrow.svg">
  <img src="../assets/fig-fold.svg" width="100%" alt="Sixteen selected tokens added up on one, two and four ranks. With one sum per rank, the tree and the last digits of the output change with the number of ranks. With one sum per strand, both stay the same.">
</picture>

<p align="center"><em>Boxes are ranks, cells are tokens, colors are strands (four here, 32 in SILKern), dots are sums, and wide lines join ranks. Red digits change with the number of ranks.</em></p>

**Units of work.** Any node of the tree can be a unit of work, and no such choice changes a bit. The
tree goes on below the strands: no number of ranks cuts a strand, so its inner order is free. Its tokens
go to two chains in turn, eight at a time, and the chains are merged like two strands. In a small launch
every chain is a unit of its own, which keeps more of the GPU busy. In a large one a unit can be two whole
strands.

**Arithmetic.** The same tree gives the same bits only if every node computes the same function on every
device. All arithmetic is float32 add, multiply, fused multiply-add and divide, rounded to nearest. A
multiply-add is written as fused or has an exact product, so a compiler has nothing to fuse. On CUDA a
series of additions is written as fused multiply-adds by one, because the LLVM snapshot in Triton 3.8
can reorder plain ones. LLVM 23.1 and Triton 3.9 keep their order. The exponential is a polynomial of
fused multiply-adds, because math libraries differ between devices. A
[reference](../silkern/reference.py) in plain Python defines every operation, and a backend is correct
when it returns the same bits.

**Powers of two.** A partial result is relative to its largest weight, or a sum could overflow. When two
of them join, the one with the smaller weights is scaled to the other. SILKern measures all partial results
in powers of two instead. Scaling then changes only an exponent: it rounds nothing, and it takes no
exponential.

**GPUs of one kind** compute the same function anyway, so the tree is all they need. With
`portable=False`, a kernel uses what its GPU does best. An NVIDIA GPU takes logits and weighted values
from matrix products of sixteen heads and sixteen tokens on its tensor cores, with queries and weights in
the 16 bits of the cache. An Apple GPU computes the exponentials with an instruction of its own. The output
has the same bits on any number of ranks, however the work is divided. They are not the reference's bits,
because no vendor documents how these operations round, and GPUs of another kind may return others. GPUs
before Ampere, such as the T4, are faster without this option.

**Communication.** A rank sends one value per channel and two more per head, as many as without
strands. They are float32, twice the size of a bfloat16 partial result, because rounding them on
the wire would make the output depend on the number of ranks again.

## Kernels

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-system-narrow.svg">
  <img src="../assets/fig-system.svg" width="100%" alt="A query on two ranks. A selector gives both ranks the same row of tokens. Each rank localizes the tokens it stores, attends to them in its own cache, gets one partial result per strand and folds them into one. Combine joins the partial results of both ranks into the output.">
</picture>

<p align="center"><em>Colors are strands. P is a rank's block table, s the slots of its tokens, and n their number per strand. A partial result is the weighted sum N of the values, the sum Z of the weights, and the power of two m that both are relative to. exp2(x) is 2<sup>x</sup>.</em></p>

**Localize** maps each selected position to its [slot](contract.md#localize) in the rank's paged
cache, or drops it, and groups the slots by strand. A prefix sum over the counts of each strand gives
every slot its place.

**Attend** reads keys and values where they are. Gathering first moves them three times: read from the
cache, written to a buffer, read again. A unit of work is a SIMD group on Metal and a program on CUDA.
It takes [eight tokens at a time](contract.md#attend), or sixteen on tensor cores, and weighs them
against the largest so far, so one pass is enough. Heads that share keys and values share the reads too:
up to four at a time on Metal, and up to eight on CUDA or sixteen on tensor cores. More would not fit in
registers. In a launch that is too small to fill the GPU, fewer heads share, because each of them is
then done sooner.

A logit is the sum of 32 runs of channels, one in each lane. On Metal, up to 32 logits fold at once:
when two lanes meet, each of them goes on with half of the logits. That takes 31 exchanges between
lanes, where 32 separate folds would take 160.

**Combine** folds what the ranks sent and divides by the weight.

## Results

**Identical bits.** The [conformance suite](../silkern/verify.py) covers thirteen geometries, with 1
to 16384 selected tokens, three data types and up to 32 ranks, each with block tables of its own.
Every slot that holds no token is NaN, so a wrong address cannot pass. An Apple M5 Max and eight NVIDIA
GPUs of seven generations return the reference's bits in every case, however the work is divided: a
GTX 1080 Ti, a Titan V, a T4, an RTX 3070, an A100, an L4, an H200 and an RTX 5060 Ti. With
`portable=False`, each of the nine returns the same bits on any number of ranks. On Apple silicon,
[separate processes](guide.md#several-ranks) that gather their partial results through a collective also
agree to the bit.

**Generated text.** Qwen3-1.7B answers 64 problems from MATH-500 greedily. After a dense pass over
the problem, each layer attends only to the 128 tokens with the largest attention logits. The runs
share everything outside attention, so the way it is summed is their only difference. With one sum
per rank, at least 58 of the 64 generations change within 384 tokens. With SILKern none does, and the
fastest decoding step takes at most 3 % longer.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-text-narrow.svg">
  <img src="../assets/fig-text.svg" width="100%" alt="Number of generations still identical to one rank, against generated tokens. SILKern stays at 64 of 64 on 2, 4 and 8 ranks. With one sum per rank the number falls steadily toward zero.">
</picture>

**Speed.** The alternative to reading in place is to gather the selected keys and values into a
buffer and to call MLX's or PyTorch's attention on it. The figure compares SILKern with the copy and
the call that MLX LM makes when it decodes with Qwen4, for one layer, from the selected positions to
the output, and for the attention shapes of six released models. The first three of them select tokens
themselves. Every query selects 2048 of the 32768 tokens in its cache. The figure shows SILKern with
`portable=False`.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-cost-narrow.svg">
  <img src="../assets/fig-cost.svg" width="100%" alt="Speed of one sparse-attention layer against gathering the keys and values first, for the attention shapes of six models on an Apple M5 Max and on the tensor cores of an NVIDIA L4. SILKern is faster for all of them.">
</picture>

Microseconds per layer, gathering first → SILKern. Next to them stands SILKern by default, whose bits are
those of any GPU:

| Model | Queries | Apple M5 Max | portable | NVIDIA L4 | portable |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 1 | 43 → 26 | 26 | 43 → 27 | 27 |
| Qwen4-35B-A3B | 8 | 230 → 99 | 100 | 277 → 154 | 159 |
| Qwen3.8-Flash-Next | 1 | 49 → 32 | 33 | 44 → 27 | 30 |
| Qwen3.8-Flash-Next | 8 | 260 → 115 | 115 | 284 → 158 | 175 |
| Naive-N0.5-Flash | 1 | 63 → 35 | 36 | 173 → 31 | 36 |
| Naive-N0.5-Flash | 8 | 366 → 150 | 145 | 1215 → 195 | 224 |
| Qwen3-1.7B | 1 | 54 → 33 | 33 | 62 → 42 | 41 |
| Qwen3-1.7B | 8 | 400 → 145 | 145 | 733 → 282 | 283 |
| Qwen3-8B | 1 | 57 → 35 | 35 | 62 → 42 | 42 |
| Qwen3-8B | 8 | 401 → 154 | 154 | 742 → 286 | 291 |
| Llama-3.3-70B | 1 | 68 → 37 | 36 | 64 → 43 | 47 |
| Llama-3.3-70B | 8 | 482 → 168 | 173 | 749 → 296 | 314 |

Every layer reads a cache of its own, as in a model, so keys and values come from memory and not from the
GPU's own cache. They are in float16 on the M5 Max and in bfloat16 on the L4, all on one rank. A time is
what one more layer adds to a sequence of them on Apple silicon, and a layer's share of a captured graph
on CUDA. The table has the median, and half of the evaluations lie within 5 % of it on the M5 Max and
within 4 % on the L4.

By default, SILKern takes up to 3 % longer on the M5 Max and up to 15 % on the L4. It is still 1.4 to 5.4 times
as fast as gathering first, and both GPUs return the same bits.

MLX LM's call has one query for every head. It can be faster to pass the heads that share a key as the
queries of one head. This gains most for Naive-N0.5-Flash with 8 queries, where SILKern's lead shrinks
from 2.4 to 1.8 times on the M5 Max and from 6.2 to 2.3 times on the L4. SILKern is still 1.5 to 3.3 times as fast as
the faster of the two calls.

## Related work

For dense attention, others already get identical bits on any number of ranks: Unimatch adds 64-bit
integers [[6]](#references), CertiSum merges exact sums of MXFP4 products [[7]](#references), and
fleet-invariant-ops fixes the KV pages and their order [[8]](#references). For sparse attention,
Megatron-LM gathers all keys and values on every rank [[9]](#references). IsoExec cuts the selection
at fixed offsets, so one piece holds tokens of several ranks [[10]](#references). As of December 2026
we know of no other kernels that do this for top-k sparse attention without moving keys or values.
CertK makes the selection itself exact over a split cache [[11]](#references).
Thinking Machines traces most nondeterminism in LLM serving to kernels whose result depends on the
batch [[12]](#references); SILKern's does not. SamePath and Canonifier get equal bits from GPUs of
several vendors for dense attention, by fixing every operation and its order [[13]](#references), or
by adding integers [[14]](#references).

## Limits

- The number of ranks is a power of two up to 32, and channels come in multiples of 32.
- Another number of strands is another way to add, with other bits. Choose it once.
- Only attention is covered. The selection, the projections and the sampler must not depend on the
  number of ranks either.
- The kernels compute the forward pass and no gradients.
- Apple GPUs before the M6 flush subnormal numbers. Equal bits between them and other devices need inputs that are
  zero or at least 2<sup>-20</sup> in magnitude.
- In every measurement the ranks shared one GPU. The time of a collective between GPUs is not
  included.
- The comparison above is with a copy and the framework's own attention. vLLM, MLX LM and FlashInfer
  also have kernels that read a selection in place, each for some attention shapes. Those of vLLM and
  FlashInfer use tensor cores as well and can be faster than SILKern.
- The kernels are made for grouped queries, where up to about 16 heads share a key. Where dozens of
  heads do, as in multi-head latent attention, it can be faster to gather the rows and to multiply all
  heads at once. With 128 heads on one key and 8 queries, that takes 26 % of SILKern's time on the M5 Max
  and 63 % on the L4.
- Another GPU can differ from the three that were checked. Run
  [`silkern-verify`](guide.md#check-your-own-machine) on yours.

## References

1. Qiu et al. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. [arXiv:2608.30320](https://arxiv.org/abs/2608.30320), 2026.
2. vLLM. Pull requests [#50365](https://github.com/vllm-project/vllm/pull/50365) and [#57458](https://github.com/vllm-project/vllm/pull/57458), 2026.
3. vLLM. Pull request [#77428](https://github.com/vllm-project/vllm/pull/77428), 2026.
4. Zhang et al. Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch. [ICML 2026](https://proceedings.mlr.press/v306/zhang26ag.html).
5. MLX. [`sdpa_vector`](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/sdpa_vector.h), 2024.
6. Zhu et al. Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with Unimatch. [arXiv:2611.37869](https://arxiv.org/abs/2611.37869), 2026.
7. Rhyner et al. CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts. [arXiv:2611.21584](https://arxiv.org/abs/2611.21584), 2026.
8. Herbert. [fleet-invariant-ops](https://github.com/pherber3/fleet-invariant-ops), 2026.
9. Megatron-LM. Pull request [#10172](https://github.com/NVIDIA/Megatron-LM/pull/10172), 2026.
10. Jiang et al. IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems. [arXiv:2612.27534](https://arxiv.org/abs/2612.27534), 2026.
11. Zhao. CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models. [arXiv:2612.31652](https://arxiv.org/abs/2612.31652), 2026.
12. He and Thinking Machines Lab. [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), 2025.
13. Wang et al. SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors. [arXiv:2612.11575](https://arxiv.org/abs/2612.11575), 2026.
14. Sonnino and Kokoris Kogias. Canonifier: Byzantine Fault-Tolerant, Deterministic LLM Inference Across Heterogeneous GPUs. [arXiv:2612.08359](https://arxiv.org/abs/2612.08359), 2026.

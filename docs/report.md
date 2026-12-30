# Sparse attention with the same bits, however many GPUs share the KV cache

[README](../README.md) · [Guide](guide.md) · [Contract](contract.md) · [Evidence](../evidence/README.md)

Decode context parallelism (DCP) splits a KV cache across ranks, usually one GPU each. Every rank
computes its part of the attention sum, and the parts are added. Floating-point addition is not
associative, so the output depends on the number of ranks. SILKern removes that dependence for
sparse attention. The selected tokens always form the same 32 sums, added along the same tree, and
the number of ranks decides only where each node of the tree is computed. The kernels run on Metal
and CUDA, and read the cache in place.

## Problem

Sparse attention selects a few thousand tokens from a long context and attends to those alone;
DeepSeek-V3.2 selects 2048 for each query token [[1]](#references). With DCP on *D* ranks, rank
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
stored on one rank whatever that number is. Each strand is summed in the selector's order. Engines
also deal out runs of 64 tokens, and *t* is then the number of a run. Selectors pick neighbors, so
some strands become longer than others. If at most 8 ranks have to agree, four strands can [share
each run](contract.md#localize), which evens them out. In ten selections of 2048 tokens that
Qwen4-35B-A3B made in a text of 11,051, the longest strand held 2.1 times the tokens of an average
one. With four strands to a run it held 1.2 times as many.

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

**Arithmetic.** The same tree gives the same bits only if every node computes the same function on
every device. All arithmetic is float32 add, multiply, fused multiply-add and divide, rounded to
nearest. No product feeds a separate addition, so a compiler has nothing to fuse. On CUDA a chain of
additions is written as fused multiply-adds by one, because the LLVM snapshot in Triton 3.8 can
reorder plain ones. LLVM 23.1 and Triton 3.9 keep their order. The exponential is a polynomial of
fused multiply-adds, because math libraries differ between devices. A
[reference](../silkern/reference.py) in plain Python defines every operation, and a backend is
correct when it returns the same bits.

**Communication.** A rank sends one value per channel and two more per head, as many as without
strands. They are float32, twice the size of a bfloat16 partial result, because rounding them on
the wire would make the output depend on the number of ranks again.

## Kernels

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-system-narrow.svg">
  <img src="../assets/fig-system.svg" width="100%" alt="A query on two ranks. A selector gives both ranks the same row of tokens. Each rank localizes the tokens it stores, attends to them in its own cache, gets one partial result per strand and folds them into one. Combine joins the partial results of both ranks into the output.">
</picture>

<p align="center"><em>Colors are strands. P is a rank's block table, s the slots of its tokens, and n their number per strand. A partial result is the largest logit m, the weighted sum N of the values, and the sum Z of the weights.</em></p>

**Localize** maps each selected position to its [slot](contract.md#localize) in the rank's paged
cache, or drops it, and groups the slots by strand. A prefix sum over the counts of each strand gives
every slot its place.

**Attend** reads keys and values where they are. Gathering first moves them three times: read from
the cache, written to a buffer, read again. The strands are summed in parallel, each by a SIMD group
on Metal and a program on CUDA. It takes [eight tokens at a time](contract.md#attend) and scales them
against a running maximum, so one pass is enough. Heads that share keys and values share the reads
too, two at a time on Metal and up to eight on CUDA. More would not fit in registers.

**Combine** folds what the ranks sent and divides by the weight.

## Results

**Identical bits.** The [conformance suite](../silkern/verify.py) covers ten geometries, with 1
to 16384 selected tokens, three data types and up to 32 ranks, each with block tables of its own.
Every slot that holds no token is NaN, so a wrong address cannot pass. An Apple M5 Max and an
NVIDIA T4 return the reference's bits in every case. On Apple silicon, [separate
processes](guide.md#several-ranks) that gather their partial results through a collective also agree
to the bit.

**Generated text.** Qwen3-1.7B answers 64 problems from MATH-500 greedily. After a dense pass over
the problem, each layer attends only to the 128 tokens with the largest attention logits. The runs
share everything outside attention, so the way it is summed is their only difference. With one sum
per rank, nine of ten generations change within 384 tokens. With SILKern none does, and its fastest
decoding step takes as long as with one sum per rank, within 5 %.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-text-narrow.svg">
  <img src="../assets/fig-text.svg" width="100%" alt="Number of generations still identical to one rank, against generated tokens. SILKern stays at 64 of 64 on 2, 4 and 8 ranks. With one sum per rank the number falls steadily toward zero.">
</picture>

**Speed.** The alternative to reading in place is to gather the selected keys and values into a
buffer and attend to them there with MLX or PyTorch. The figure compares the two for one layer, from
the selected positions to the output. Every query selects 2048 of the 32768 tokens in its cache;
hiding the others behind a mask instead takes longer than gathering.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-cost-narrow.svg">
  <img src="../assets/fig-cost.svg" width="100%" alt="Speed of one sparse-attention layer against gathering the keys and values first, for the attention shapes of four models on an Apple M5 Max and an NVIDIA T4. SILKern is faster for three Qwen models and slower for DeepSeek-V3.2.">
</picture>

Reading in place wins where few heads share keys and values, because gathering then moves many bytes
for each head. DeepSeek-V3.2, the only one of the four that selects tokens this way itself, is the
opposite case. It stores one latent vector for each token, which all 128 heads use as key and as
value. One small copy serves them all, and the framework multiplies it by their queries in half
precision, which is faster than SILKern's float32 sums.

Microseconds per layer, gathering first → SILKern:

| Model | Queries | Apple M5 Max | NVIDIA T4 |
|---|---:|---:|---:|
| Qwen3-1.7B | 1 | 60 → 38 | 169 → 49 |
| Qwen3-1.7B | 8 | 658 → 147 | 866 → 321 |
| Qwen3-8B | 1 | 72 → 50 | 179 → 53 |
| Qwen3-8B | 8 | 737 → 190 | 867 → 352 |
| Qwen2.5-7B | 1 | 47 → 40 | 139 → 40 |
| Qwen2.5-7B | 8 | 404 → 142 | 475 → 217 |
| DeepSeek-V3.2 | 1 | 65 → 169 | 86 → 308 |
| DeepSeek-V3.2 | 8 | 293 → 1315 | 569 → 2877 |

The caches are in float16, each on one rank. The times are the fastest of many evaluations, and for
gathering the faster of the two versions in the records. On Apple silicon they are what one more
layer adds to a chain, because a single synchronized call mostly measures the round trip to the GPU.
On CUDA they are one replay of a captured graph.

## Related work

For dense attention, others already get identical bits on any number of ranks: Unimatch adds 64-bit
integers [[6]](#references), CertiSum merges exact sums of MXFP4 products [[7]](#references), and
fleet-invariant-ops fixes the KV pages and their order [[8]](#references). For sparse attention,
Megatron-LM gathers all keys and values on every rank [[9]](#references). IsoExec cuts the selection
at fixed offsets, so one piece holds tokens of several ranks [[10]](#references). As of December 2026
we know of no other kernels that do this for top-k sparse attention without moving keys or values.
CertK makes the selection itself exact over a split cache [[11]](#references).
Thinking Machines traces most nondeterminism in LLM serving to kernels whose result depends on the
batch [[12]](#references); SILKern's does not. SamePath gets equal bits from NVIDIA and AMD GPUs by
fixing every operation and its order [[13]](#references).

## Limits

- The number of ranks is a power of two up to 32, and channels come in multiples of 32.
- Another number of strands is another way to add, with other bits. Choose it once.
- Only attention is covered. The selection, the projections and the sampler must not depend on the
  number of ranks either.
- The kernels compute the forward pass and no gradients.
- Apple GPUs flush subnormal numbers. Equal bits between them and other devices need inputs that are
  zero or at least 2<sup>-20</sup> in magnitude.
- In every measurement the ranks shared one GPU. The time of a collective between GPUs is not
  included.
- On recent NVIDIA GPUs, vLLM attends with [FlashMLA](https://github.com/deepseek-ai/FlashMLA) and
  similar kernels, which also read a sparse selection in place. They do not run on a T4, so the
  comparison above leaves them out.
- The T4 is older than the GPUs Triton supports officially. Run
  [`silkern-verify`](guide.md#check-your-own-machine) on yours.

## References

1. DeepSeek-AI. DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. [arXiv:2512.02556](https://arxiv.org/abs/2512.02556), 2025.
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

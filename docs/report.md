# Sparse attention with the same bits on any number of ranks

[README](../README.md) · [Guide](guide.md) · [Contract](contract.md) · [Evidence](../evidence/README.md)

Decode context parallelism (DCP) splits a KV cache across ranks, usually one GPU each. Every
rank reduces its share of the attention sum, and the shares are merged. Floating-point addition
is not associative, so the output depends on the number of ranks. SILKern removes that
dependence for sparse attention. The selected tokens always form the same 32 partial sums,
joined along the same tree, and the number of ranks decides only where each node of the tree is
computed. The kernels run on Metal and CUDA. They read the cache in place, which also makes them
faster than gathering the selected rows first.

## Problem

Sparse attention selects a few thousand tokens from a long context and attends to those alone;
DeepSeek-V3.2 selects 2048 for each query token [[1]](#references). With DCP on *D* ranks, rank
*t* mod *D* stores token *t*. Each rank attends to the selected tokens it stores and returns a
partial result: the weighted sum of the values, the sum of the weights, and the largest logit,
to which the weights are relative. Two things that no model specifies then decide the last bits.

**The order inside a rank.** If parallel tiles reserve output space with an atomic counter, the
selected tokens arrive in a new order on every call. A prefix sum fixes this, and vLLM now
localizes rows of up to 4096 tokens that way [[2]](#references).

**The grouping across ranks.** *D* ranks make *D* partial sums, so another *D* adds other tokens
together first. In vLLM's own test, reruns at one degree agree to the bit, while one and two
ranks differ by 0.05 in mean log-probability [[3]](#references). This matters whenever
deployments of different size must agree, such as a sampler and a trainer.

## Method

**Strands.** Token *t* belongs to strand *t* mod 32. The number of ranks divides 32, so a strand
is stored on one rank whatever that number is. Each strand is reduced in the selector's order.

**Folding in half.** Of *n* partial results, number *i* joins number *i* + *n*/2, and so on until
one is left. The strands of a rank are congruent modulo *D*, which makes them exactly the leaves
of one subtree. A rank therefore folds its own strands and sends a single partial result, and
the last levels of the tree join the ranks. TBIK aligns subtrees with tensor-parallel ranks in
the same way [[4]](#references).

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-fold-narrow.svg">
  <img src="../assets/fig-fold.svg" width="100%" alt="Sixteen selected tokens reduced on one, two and four ranks. With one partial result per rank, the tree and the last digits of the output change with the number of ranks. With four strands folded in half, both stay the same.">
</picture>

<p align="center"><em>One reduction on 1, 2 and 4 ranks. Boxes are ranks, cells are selected tokens, dots are partial results, and wide lines cross between ranks.</em></p>

**Arithmetic.** The same tree gives the same bits only if every node computes the same function
on every device. All arithmetic is float32 add, multiply, fused multiply-add and divide, rounded
to nearest. No product is an operand of a separate addition, so a compiler that fuses the two
finds nothing to change. The exponential is a polynomial of fused multiply-adds, because library
versions differ between devices. A [reference](../silkern/reference.py) in plain Python defines
every operation, and a backend is correct when it returns the same bits.

**Communication.** A rank sends *d* + 2 values per head, as many as without strands. They are
float32, twice the size of a bfloat16 partial result, because rounding them on the wire would
make the output depend on the number of ranks again.

## Kernels

**Localize** maps each selected position to its slot in the rank's paged cache, or drops it, and
groups the slots by strand. A prefix sum over the counts of each strand gives every survivor its
destination. The counts of several strands travel in one machine word, so that one scan serves
them together.

**Attend** reads keys and values where they are. Gathering first moves each selected row three
times: out of the cache, into a buffer, and back. A strand is reduced eight tokens at a time
against a running maximum, so nothing is read twice, and heads that share keys and values share
the reads. On Metal each SIMD lane keeps the same channels throughout, so strands meet lane by
lane.

**Combine** folds what the ranks sent and divides by the weight.

## Results

**Identical bits.** The [conformance suite](../silkern/verify.py) covers nine geometries with
rows of 1 to 16384 tokens, three data types, and every degree from 1 to 32, each with block
tables of its own. Every slot that holds no token is NaN, so a wrong address cannot pass. An
Apple M5 Max and an NVIDIA T4 return the reference's bits in every case.

**Generated text.** Qwen3-1.7B answers 64 problems from MATH-500 greedily, each layer attending
to the 128 tokens with the largest logits. The runs share everything outside attention, so the
reduction is their only difference. With one partial result per rank, nine of ten answers change
within 384 tokens. With strands none does.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-text-narrow.svg">
  <img src="../assets/fig-text.svg" width="100%" alt="Number of generations still identical to one rank, against generated tokens. SILKern stays at 64 of 64 on 2, 4 and 8 ranks. With one partial result per rank the number falls steadily toward zero.">
</picture>

**Speed.** A layer, from selected positions to output, takes less time than localizing,
gathering, and calling the framework's own attention.

<picture>
  <source media="(max-width: 767px)" srcset="../assets/fig-cost-narrow.svg">
  <img src="../assets/fig-cost.svg" width="100%" alt="Speedup of one selected-attention layer over gathering the keys and values first, for five shapes on an Apple M5 Max and an NVIDIA T4.">
</picture>

| Queries × tokens | M5 Max, gather first | M5 Max, SILKern | T4, gather first | T4, SILKern |
|---|---:|---:|---:|---:|
| 1 × 2048 | 54 | 53 | 217 | 101 |
| 8 × 2048 | 624 | 119 | 859 | 607 |
| 32 × 2048 | 2624 | 529 | 3426 | 2239 |
| 8 × 512 | 171 | 53 | 236 | 183 |
| 8 × 2048, float32 | 1219 | 181 | 1915 | 710 |

Microseconds per layer: medians for 16 heads in 8 groups of 128 channels, float16 unless noted.
On Apple silicon this is what one more layer adds to a chain, because a single synchronized call
mostly measures the round trip to the GPU. On CUDA it is one replay of a captured graph.

Localization is a small part of it. Dividing each row into 32 strands instead of one segment adds
1 to 8 µs on the M5 Max and 5 to 31 µs on the T4.

## Related work

For dense attention, identical bits at every degree of context parallelism are known: UniMatch
adds 64-bit integers [[5]](#references), CertiSum merges exact sums of MXFP4 products
[[6]](#references), and fleet-invariant-ops fixes the KV pages and their order
[[7]](#references). For sparse attention, Megatron-LM gathers all keys and values on every rank
[[8]](#references). As of December 2026 we have not found it for top-k sparse attention over a
KV cache that stays split, which is the case treated here. Thinking Machines traces most
nondeterminism in LLM serving to kernels whose result depends on the batch [[9]](#references);
SILKern's does not. SamePath obtains equal bits on NVIDIA and AMD GPUs with the same explicit
arithmetic [[10]](#references).

## Limits

- The number of ranks is a power of two up to 32, and channels come in multiples of 32.
- Another number of strands is another reduction, with other bits. Choose it once.
- Only attention is covered. The selection, the projections and the sampler must not depend on
  the number of ranks either.
- All ranks ran in turn on one GPU. A collective moves partial results without changing them, so
  it cannot change the bits, but its time is not measured here.
- The T4 is older than the GPUs Triton supports officially. Run
  [`silkern-verify`](guide.md#check-your-own-machine) on yours.

## References

1. DeepSeek-AI. DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. [arXiv:2512.02556](https://arxiv.org/abs/2512.02556), 2025.
2. vLLM. Pull request [#50365](https://github.com/vllm-project/vllm/pull/50365), 2026.
3. vLLM. Pull request [#77428](https://github.com/vllm-project/vllm/pull/77428), 2026. The test uses dense attention.
4. Zhang et al. Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch. [ICML 2026](https://proceedings.mlr.press/v306/zhang26ag.html).
5. Zhu et al. Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with UniMatch. [arXiv:2611.37869](https://arxiv.org/abs/2611.37869), 2026.
6. Rhyner et al. CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts. [arXiv:2611.21584](https://arxiv.org/abs/2611.21584), 2026.
7. Herbert. [fleet-invariant-ops](https://github.com/pherber3/fleet-invariant-ops), 2026.
8. Megatron-LM. Pull request [#10172](https://github.com/NVIDIA/Megatron-LM/pull/10172), 2026.
9. He and Thinking Machines Lab. [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), 2025.
10. Wang et al. SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors. [arXiv:2612.11575](https://arxiv.org/abs/2612.11575), 2026.

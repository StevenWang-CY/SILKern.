# Changelog

## 4.0.0 — 2026-12-31

The output has other bits than in 3.x, because every strand is now summed in two chains, and because
weights are relative to a power of two. It still has the same bits on any number of ranks, on Apple and on
NVIDIA GPUs. With two chains, two cores can share the work on a strand. With powers of two, joining two
partial results takes no exponential and rounds nothing but the sum.

### Added

- `portable=False` for `attend_mlx` and `attend_cuda`, for ranks whose GPUs are of one kind. On CUDA,
  tensor cores compute logits and weighted sums, for a cache in float16 or bfloat16. On Metal, an
  instruction of the GPU computes the exponentials. The output has the same bits for any number of ranks of
  one kind of GPU, for any division of the work, and for a row alone or in a batch. They are not the bits of
  the reference or of another kind of GPU.
- `chains=` for `attend_mlx` and `parts=` for `attend_cuda`. A unit of work can now be any node of the
  tree: a chain, a strand or several strands. No choice changes a bit, and the defaults follow from the
  size of a launch.
- Partial results as one message, on CUDA. `fold_cuda` writes it into `out=` if that is one tensor, and
  `combine_cuda` takes the messages of all ranks as they arrive. A rank needs one collective and copies
  nothing. Heads come first in a message, so `all_to_all_single` gives every rank its share of them.
- The verifier also checks `portable=False` and the new ways to divide the work. Its check `shared` is now
  called `divided`. It has one more geometry, and longer strands in two others, so that every kernel
  rescales what it has summed.

### Changed

- The eight-token chunks of a strand go to two chains in turn, which are merged like partial results.
- `peak`, the last field of a partial result, is an integer: weights are relative to `2**peak`. It used to
  be the largest logit. The shapes and types stay the same, so all ranks need the same major version.
- Logits have to be below 2<sup>21</sup> in magnitude. A logit of minus infinity used to have the weight 0,
  and now gives NaN.
- Attention over a single token returns its value to within one unit in the last place. It used to return
  the value itself.
- `attend_cuda` returns as many parts as the work was divided into, up to two for each strand. It used
  to return one for each strand. If `out=` is given, its size decides.
- By default, `attend_mlx` returns one, four or eight parts, or more for wide values. The number now
  depends on the size of the launch and on the GPU, and no longer on the shapes alone.
- `fold_mlx` and `fold_cuda` return a partial result that has only one part as it is.
- `localize_cuda` takes rows of up to 8192 tokens in one launch if a batch has at most four rows and a rank
  at least 16 strands of each. The limit was 4096, and otherwise still is.
- `localize_cuda` is faster if few strands are left, up to 32 in all rows together. Each of them then gets a
  program of its own.
- `localize_mlx` is faster for long rows: with 32 strands on one rank, a row of 8192 tokens takes 39 %
  less time on an M5 Max. Where a lane used to need too much code, it now takes four tokens at a time.
  From the M3 on, rows of more than 8192 tokens also get 16 SIMD groups.
- In the cost benchmarks every layer reads a cache of its own, as in a model. In 3.x all layers read
  the same one. Part of it stayed in the GPU's own cache, which made the times too short, for SILKern
  and for what it is compared with. So the times of 3.x and 4.0.0 cannot be compared.
- The cost records hold the median and the quartiles of all evaluations. They used to hold the fastest
  one and the median.
- The cost on NVIDIA GPUs is measured on an L4 with a cache in bfloat16, and no longer on a T4.
  Conformance is recorded on an M5 Max and on eight NVIDIA GPUs, from Pascal to Hopper and Blackwell.

## 3.2.0 — 2026-12-30

For the six attention shapes in the report, a layer takes 6 to 39 % less time than with 3.1.0 on an
M5 Max. All results keep their bits.

### Added

- `shared=` for `attend_mlx` and `attend_cuda`: how many heads that read the same keys are reduced
  together. The default follows from the size of the launch. A small one leaves part of the GPU idle,
  and fewer heads together then finish sooner.
- The verifier checks every number of heads that a program can reduce together, not only the default, and
  has two more geometries, with eight heads on keys of 128 and of 256 channels.

### Changed

- The name is now short for *split-invariant LLM kernels*. It used to stand for sparse-index
  localization kernels, which is only the first of today's three steps.
- `attend_mlx` folds the lane sums of all its logits at once: when two lanes meet, each of them goes on
  with half of the logits. It reduces four heads together where at least eight share a key, unless a key
  and its value have more than 512 channels. Only heads of 512 channels got slower, by about a tenth
  with eight queries.
- `attend_mlx` loads long keys eight at a time before it uses the first, and `attend_cuda` loads long
  values before it computes the logits.
- `attend_cuda` takes twelve heads that share a key in three programs. It used to take two, which
  computed the last head five times.
- `localize_mlx` divides a row of 257 to 8192 tokens among 16 SIMD groups on the GPUs of the M3 and
  later. It used to be 8, and still is elsewhere.
- The cost benchmarks and the [report](docs/report.md) cover six models, three of which select tokens
  themselves. SILKern is compared with the copy that MLX LM makes. The records also have the faster call
  that 3.1.0 compared with, which passes heads that share a key as the queries of one head.

## 3.1.0 — 2026-12-30

On one rank and for up to 8 queries, localizing 2048 tokens into 32 strands takes a third less time
on an M5 Max and half the time on a T4. All results keep their bits.

### Added

- `max_ranks=` for `localize`. Where a cache is dealt out in runs of tokens, several strands can
  share each run. Neighboring tokens then fall into different strands, which evens out their lengths.

### Changed

- `localize_cuda` runs a program for every four strands of a row when there are at most 16 rows,
  where one program used to take all strands one after another. With more rows it still does.
- `localize_mlx` finds the tokens that share a strand with ballots of a SIMD group, where every
  thread used to keep a counter for each strand. Its kernel is compiled for one block size, number
  of ranks and interleave, which turns divisions into shifts. All ranks still share it.
- The [report](docs/report.md) names the LLVM version that reorders additions, and cites MLX's dense
  kernel, IsoExec and CertK.

## 3.0.0 — 2026-12-27

SILKern now computes the attention, not only the addresses. Its output has the same bits on 1, 2, 4,
8, 16 and 32 ranks, on Metal and on CUDA. The [report](docs/report.md) explains how.

### Added

- `attend`, `fold` and `combine` for Metal, CUDA and the Python reference. They read keys and values
  in place and reduce the selected tokens in strands that never span two ranks.
- `strands=` for `localize`, which groups the slots of a row by strand.
- A reference with exact float32 arithmetic. Backends must match it bit for bit.
- `out=` buffers for every CUDA function, so all three steps fit in one CUDA graph. A cache may be a
  view whose rows lie apart.
- `bench/decode.py`, which decodes with a real model on several numbers of ranks and compares the
  text.

### Changed

- `localize_cuda` replaces `localize_rowwise` and `localize_hierarchical`. It picks the kernel from
  the row width, which may now be up to 16384. `tile_size=` still selects the tiled one.
- One output layout: survivors first, then `-1`. The option to keep columns in place is gone, and so
  is the exception for a single rank.
- A token whose block has a negative entry, or whose request is outside the table, is dropped on
  every backend.
- `LocalizationError` is now `SilkernError`, and `rows` in `localize_reference` is now `tokens`.
- Metal kernels no longer compile again for another rank or table size.

### Removed

- The vLLM adapter. vLLM now localizes rows of all common widths in a stable order by itself
  ([#50365](https://github.com/vllm-project/vllm/pull/50365),
  [#57458](https://github.com/vllm-project/vllm/pull/57458)).
- The evidence of 2.x, which describes kernels that are gone. It stays at
  [v2.2.0](https://github.com/StevenWang-CY/SILKern./tree/v2.2.0/evidence).

## 2.2.0 — 2026-10-09

- Malformed inputs raise one error type from every entry point.
- The MLX verifier also checks strided inputs.
- Figures stay legible when the theme on GitHub differs from the system's.

## 2.1.0 — 2026-10-07

- `mx.compile(..., shapeless=True)` is refused instead of replaying stale shapes.
- Concurrent CPU and GPU calls no longer move each other's work between streams.
- The CUDA verifier fails on graphs that do no work, freeze their inputs or allocate.

## 2.0.0 — 2026-10-06

- Localization on Apple silicon, with a Metal kernel and a path of MLX operations.

## 0.1.0 — 2026-08-04

- The localization contract, its Python reference, and two Triton kernels.

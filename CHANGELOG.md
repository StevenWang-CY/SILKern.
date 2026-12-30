# Changelog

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

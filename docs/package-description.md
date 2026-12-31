# SILKern

Split-invariant LLM kernels: sparse attention with bit-identical output, however many GPUs share the KV
cache. For Apple silicon and CUDA.

When a KV cache is split across ranks, attention is added up in as many parts as there are ranks,
and its last bits depend on that number. SILKern divides the selected tokens into 32 strands that
never span two ranks, and always adds their sums along the same tree.

```bash
python -m pip install "silkern[mlx] @ https://github.com/StevenWang-CY/SILKern./releases/download/v4.0.0/silkern-4.0.0-py3-none-any.whl"
```

Use `silkern[mlx]` on Apple silicon and `silkern[gpu]` on CUDA. Plain `silkern` has no
dependencies and contains the reference implementation.

[Quickstart](https://github.com/StevenWang-CY/SILKern./blob/v4.0.0/README.md)
· [Report](https://github.com/StevenWang-CY/SILKern./blob/v4.0.0/docs/report.md)
· [Guide](https://github.com/StevenWang-CY/SILKern./blob/v4.0.0/docs/guide.md)
· [Contract](https://github.com/StevenWang-CY/SILKern./blob/v4.0.0/docs/contract.md)
· [Changelog](https://github.com/StevenWang-CY/SILKern./blob/v4.0.0/CHANGELOG.md)

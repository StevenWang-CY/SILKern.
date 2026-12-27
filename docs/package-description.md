# SILKern

Sparse-attention kernels with bit-identical output at every degree of context parallelism, for
Apple silicon and CUDA.

When a KV cache is split across ranks, attention is reduced in as many pieces as there are ranks,
and its output bits depend on that number. SILKern divides the selected tokens into 32 strands
that never span two ranks, and always folds them along the same tree.

```bash
python -m pip install "silkern[mlx] @ https://github.com/StevenWang-CY/SILKern./releases/download/v3.0.0/silkern-3.0.0-py3-none-any.whl"
```

Use `silkern[mlx]` on Apple silicon and `silkern[gpu]` on CUDA. Plain `silkern` has no
dependencies and contains the reference implementation.

[Quickstart](https://github.com/StevenWang-CY/SILKern./blob/v3.0.0/README.md)
· [Report](https://github.com/StevenWang-CY/SILKern./blob/v3.0.0/docs/report.md)
· [Guide](https://github.com/StevenWang-CY/SILKern./blob/v3.0.0/docs/guide.md)
· [Contract](https://github.com/StevenWang-CY/SILKern./blob/v3.0.0/docs/contract.md)
· [Changelog](https://github.com/StevenWang-CY/SILKern./blob/v3.0.0/CHANGELOG.md)

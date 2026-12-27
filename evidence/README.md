# Evidence

The records behind the [report](../docs/report.md). Each names the device and the library versions
it was made with, and the figures and tables are drawn from these files.

| Record | Contents | Command |
|---|---|---|
| `conformance-apple-m5-max.json` | The conformance suite on Metal, and its localization checks for MLX on the CPU | `silkern-verify-mlx --json` |
| `conformance-nvidia-t4.json` | The conformance suite for both CUDA localizers, with graph replay, allocation and guarded buffers | `silkern-verify --json` |
| `cost-apple-m5-max.json` | Microseconds per layer on Apple silicon, also with MLX's own attention | `python -m bench.apple --output FILE` |
| `cost-nvidia-t4.json` | The same on CUDA with PyTorch's, and how many orders an atomic counter gives | `python -m bench.cuda --output FILE` |
| `decode-qwen3-1.7b.json` | After each token, how many generations are still identical to one rank | `python -m bench.decode MODEL PROMPTS --steps 384 --output FILE` |

`MODEL` is a local copy of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), whose revision
the record names, and `PROMPTS` is `test.jsonl` of
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), of which the first 64 are used.

```bash
(cd evidence && shasum -a 256 -c SHA256SUMS)
```

Records of SILKern 2.x describe kernels that no longer exist. They stay at
[v2.2.0](https://github.com/StevenWang-CY/SILKern./tree/v2.2.0/evidence).

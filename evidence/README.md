# Evidence

The records behind the [report](../docs/report.md). Each names the device and the library versions
it was made with. The report's table and its two charts are drawn from these files.

| Record | Contents | Command |
|---|---|---|
| `conformance-apple-m5-max.json` | The conformance suite on Metal, and its localization checks for MLX on the CPU | `silkern-verify-mlx --json` |
| `conformance-nvidia-gtx-1080-ti.json`, `conformance-nvidia-titan-v.json`, `conformance-nvidia-t4.json`, `conformance-nvidia-rtx-3070.json`, `conformance-nvidia-a100.json`, `conformance-nvidia-l4.json`, `conformance-nvidia-h200.json`, `conformance-nvidia-rtx-5060-ti.json` | The conformance suite for both CUDA localizers, with graph replay, allocation and guarded buffers | `silkern-verify --json` |
| `cost-apple-m5-max.json` | Microseconds per layer on Apple silicon, with SILKern and with MLX: the median and the quartiles | `python -m bench.apple --output FILE` |
| `cost-nvidia-l4.json` | The same on CUDA, with SILKern and with PyTorch | `python -m bench.cuda --output FILE` |
| `decode-qwen3-1.7b.json` | After each token, how many generations are still identical to one rank, and the seconds of a step | `python -m bench.decode MODEL PROMPTS --steps 384 --output FILE` |

In the cost records, `silkern` is the default and `silkern_one_kind` has `portable=False`. `gather` copies
the selected keys and values and calls the framework's attention as MLX LM does. `gather_by_group` passes the
heads that share a key as the queries of one head.

`MODEL` is a local copy of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), whose revision
the record names, and `PROMPTS` is `test.jsonl` of
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), of which the first 64 are used.

```bash
(cd evidence && shasum -a 256 -c SHA256SUMS)
```

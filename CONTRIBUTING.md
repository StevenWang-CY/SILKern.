# Contributing

```bash
python -m pip install -e ".[dev]"       # add mlx or gpu for a backend: ".[dev,mlx]"
python -m pytest -q -m "not gpu and not mlx"
python -m ruff check .
```

**The reference is the specification.** [`silkern/reference.py`](silkern/reference.py) defines every
result, and a backend has to return the same bits. If a result should change, change the reference
and the [contract](docs/contract.md) first and say so in the [changelog](CHANGELOG.md): other bits
are a breaking change.

**Where things are.**

| Path | Contents |
|---|---|
| `silkern/geometry.py`, `float32.py`, `reference.py` | Validation, exact arithmetic, the reference |
| `silkern/mlx.py`, `silkern/metal/` | Apple silicon |
| `silkern/cuda.py` | CUDA |
| `silkern/verify.py` | The conformance suite behind `silkern-verify` |
| `bench/`, `evidence/` | Measurements and their records |
| `tools/`, `assets/` | Figures and the scripts that draw them |

**Test on the hardware you change.** A skipped GPU test proves nothing, and CI has no CUDA device.
Run both of these on a machine that has one, and mention the device in the pull request:

```bash
silkern-verify --require-device        # or silkern-verify-mlx
python -m pytest -q -m gpu             # or -m mlx
```

**Measure before you claim.** A change that is meant to be faster comes with a new record from
[`bench/`](bench/). The figures and tables are drawn from the records in [`evidence/`](evidence/README.md),
and a test compares them.

**Reporting a problem.** Include the output of the verifier with `--json`, or the smallest input for
which a backend and the reference disagree.

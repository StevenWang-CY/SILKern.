"""Split-invariant LLM kernels: sparse attention with the same bits, however many ranks share a KV cache.

Three steps, each on three backends (``reference``, ``mlx``, ``cuda``)::

    slots, counts = localize_mlx(req_ids, block_table, tokens, ..., strands=32)
    partial = attend_mlx(queries, keys, values, slots, counts)
    output = combine_mlx(partials)  # one partial per rank, in rank order

``silkern.reference`` defines the result in plain Python. The other backends must match
it exactly; ``conformance_mlx()`` and ``conformance()`` (CUDA) check that they do.
"""

from __future__ import annotations

from silkern.cuda import attend_cuda, combine_cuda, fold_cuda, localize_cuda
from silkern.errors import SilkernError
from silkern.geometry import MAX_ROW_WIDTH, MAX_STRANDS
from silkern.mlx import attend_mlx, combine_mlx, fold_mlx, localize_mlx
from silkern.reference import (
    Partial,
    attend_reference,
    combine_reference,
    fold_reference,
    localize_reference,
)
from silkern.verify import conformance, conformance_mlx

__version__ = "4.0.0"

__all__ = [
    "MAX_ROW_WIDTH",
    "MAX_STRANDS",
    "Partial",
    "SilkernError",
    "attend_cuda",
    "attend_mlx",
    "attend_reference",
    "combine_cuda",
    "combine_mlx",
    "combine_reference",
    "conformance",
    "conformance_mlx",
    "fold_cuda",
    "fold_mlx",
    "fold_reference",
    "localize_cuda",
    "localize_mlx",
    "localize_reference",
]

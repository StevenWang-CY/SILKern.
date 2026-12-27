"""Apple silicon backend: Metal kernels behind three functions on lazy MLX arrays.

MLX is imported when a function is called. Every operation names its stream, so
MLX's process-wide default device is never read twice or changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from silkern.errors import LocalizationError
from silkern.geometry import INT32_MAX, MAX_ROW_WIDTH, Geometry
from silkern.reference import LANES, Partial

if TYPE_CHECKING:
    import mlx.core as mx

    StreamLike = mx.Stream | mx.ThreadLocalStream | mx.Device | mx.DeviceType

#: Heads one threadgroup reduces together when they share keys and values.
_MAX_SHARED = 8

_SIGNATURES = {
    "localize": (["req_ids", "block_table", "tokens"], ["slots", "counts"]),
    "attend": (
        ["queries", "keys", "values", "slots", "counts", "scale"],
        ["out_values", "out_weight", "out_peak"],
    ),
    "combine": (["values", "weights", "peaks"], ["out_values", "out_weight", "out_peak"]),
}


def _load_mlx() -> Any:
    try:
        import mlx.core as mx
    except Exception as exc:  # A broken installation can fail with any error type.
        raise LocalizationError(
            "MLX is unavailable; install silkern[mlx] with a native arm64 Python on "
            f"Apple silicon ({type(exc).__name__}: {exc})"
        ) from exc
    return mx


@cache
def _kernel(name: str) -> Any:
    inputs, outputs = _SIGNATURES[name]
    source = files("silkern") / "metal"
    return _load_mlx().fast.metal_kernel(
        name=f"silkern_{name}", input_names=inputs, output_names=outputs,
        source=(source / f"{name}.metal").read_text(),
        header=(source / "float32.metal").read_text(),
    )


def _stream(mx: Any, stream: StreamLike | None) -> tuple[Any, bool]:
    """The stream to use, and whether it runs Metal."""
    if stream is None:
        stream = mx.default_device()
    if isinstance(stream, (mx.Device, mx.DeviceType)):
        stream = mx.default_stream(stream)
    elif not isinstance(stream, (mx.Stream, mx.ThreadLocalStream)):
        raise LocalizationError("stream must be an MLX stream or device")
    return stream, stream.device == mx.gpu and mx.metal.is_available()


def _array(mx: Any, name: str, value: Any, ndim: int, dtypes: tuple) -> tuple[int, ...]:
    if not isinstance(value, mx.array):
        raise LocalizationError(f"{name} must be an mlx.core.array")
    if value.dtype not in dtypes:
        expected = " or ".join(str(dtype).removeprefix("mlx.core.") for dtype in dtypes)
        raise LocalizationError(f"{name} must have dtype {expected}, not {value.dtype}")
    if value.ndim != ndim or not value.size:
        raise LocalizationError(f"{name} must be a nonempty {ndim}-dimensional array")
    return value.shape


def _compose(mx: Any, s: Any, req_ids, block_table, tokens, g: Geometry) -> tuple[Any, Any]:
    """Localization from MLX operations: the CPU path, and the baseline for the kernel.

    Unsigned arithmetic makes negative tokens and request ids too large to be valid.
    """
    requests, blocks = block_table.shape
    batch, width = tokens.shape
    token = mx.view(tokens, mx.uint32, stream=s)
    row = mx.view(req_ids, mx.uint32, stream=s)
    group = mx.floor_divide(token, g.dcp_interleave, stream=s)
    period = mx.floor_divide(group, g.dcp_size, stream=s)
    owner = mx.subtract(group, mx.multiply(period, g.dcp_size, stream=s), stream=s)
    lane = mx.subtract(token, mx.multiply(group, g.dcp_interleave, stream=s), stream=s)
    local = mx.add(mx.multiply(period, g.dcp_interleave, stream=s), lane, stream=s)
    block = mx.floor_divide(local, g.block_size, stream=s)
    offset = mx.subtract(local, mx.multiply(block, g.block_size, stream=s), stream=s)
    # Clamp before the gather: masking its result would not make a bad address safe.
    address = mx.add(
        mx.expand_dims(mx.multiply(mx.minimum(row, requests - 1, stream=s), blocks, stream=s), 1,
                       stream=s),
        mx.minimum(block, blocks - 1, stream=s), stream=s,
    )
    physical = mx.take(mx.reshape(block_table, (-1,), stream=s), address, stream=s)
    valid = mx.less_equal(token, INT32_MAX, stream=s)
    for condition in (
        mx.equal(owner, g.dcp_rank, stream=s),
        mx.less(block, blocks, stream=s),
        mx.expand_dims(mx.less(row, requests, stream=s), 1, stream=s),
        mx.greater_equal(physical, 0, stream=s),
    ):
        valid = mx.logical_and(valid, condition, stream=s)
    slot = mx.add(mx.multiply(physical, g.block_size, stream=s),
                  mx.astype(offset, mx.int32, stream=s), stream=s)
    slot = mx.where(valid, slot, -1, stream=s)
    segment = mx.remainder(period, g.segments, stream=s)
    # Distinct keys, so the sort is stable: by segment, then by column, dropped tokens last.
    key = mx.add(
        mx.multiply(mx.where(valid, segment, g.segments, stream=s), width, stream=s),
        mx.arange(width, dtype=mx.uint32, stream=s), stream=s,
    )
    slots = mx.take_along_axis(slot, mx.argsort(key, axis=1, stream=s), axis=1, stream=s)
    here = mx.logical_and(
        mx.expand_dims(valid, 1, stream=s),
        mx.equal(mx.expand_dims(segment, 1, stream=s),
                 mx.reshape(mx.arange(g.segments, dtype=mx.uint32, stream=s), (1, -1, 1), stream=s),
                 stream=s),
        stream=s,
    )
    return slots, mx.astype(mx.sum(here, axis=2, stream=s), mx.int32, stream=s)


def localize_mlx(
    req_ids: mx.array,
    block_table: mx.array,
    tokens: mx.array,
    *,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    dcp_interleave: int = 1,
    strands: int | None = None,
    stream: StreamLike | None = None,
) -> tuple[mx.array, mx.array]:
    """Slots of the selected tokens this rank stores, and how many there are.

    ``req_ids`` ``(batch,)``, ``block_table`` ``(requests, blocks)`` and ``tokens``
    ``(batch, width)`` are int32 arrays. Returns int32 ``(slots, counts)`` exactly
    as :func:`silkern.localize_reference` does: ``counts`` is ``(batch,)``, or
    ``(batch, strands // dcp_size)`` when ``strands`` is given. A GPU stream runs
    the Metal kernel; a CPU stream composes MLX operations.
    """
    mx = _load_mlx()
    geometry = Geometry.of(
        block_size=block_size, dcp_size=dcp_size, dcp_rank=dcp_rank,
        dcp_interleave=dcp_interleave, strands=strands,
    )
    (batch,) = _array(mx, "req_ids", req_ids, 1, (mx.int32,))
    _array(mx, "block_table", block_table, 2, (mx.int32,))
    rows, width = _array(mx, "tokens", tokens, 2, (mx.int32,))
    if rows != batch:
        raise LocalizationError("req_ids must contain one request id per row")
    if width > MAX_ROW_WIDTH:
        raise LocalizationError(f"row width exceeds {MAX_ROW_WIDTH}")
    target, metal = _stream(mx, stream)
    if metal:
        slots, counts = _kernel("localize")(
            inputs=[req_ids, block_table, tokens],
            template=[
                ("ITEMS", math.ceil(width / 256)), ("BLOCK_SIZE", geometry.block_size),
                ("RANKS", geometry.dcp_size), ("RANK", geometry.dcp_rank),
                ("INTERLEAVE", geometry.dcp_interleave), ("SEGMENTS", geometry.segments),
            ],
            grid=(256, batch, 1), threadgroup=(256, 1, 1),
            output_shapes=[(batch, width), (batch, geometry.segments)],
            output_dtypes=[mx.int32, mx.int32], stream=target,
        )
    else:
        slots, counts = _compose(mx, target, req_ids, block_table, tokens, geometry)
    return slots, counts if strands is not None else mx.squeeze(counts, 1, stream=target)


def _require_metal(mx: Any, stream: StreamLike | None) -> Any:
    target, metal = _stream(mx, mx.gpu if stream is None and mx.metal.is_available() else stream)
    if not metal:
        raise LocalizationError("attention needs a Metal GPU stream; use attend_reference elsewhere")
    return target


def attend_mlx(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    slots: mx.array,
    counts: mx.array,
    *,
    scale: float | None = None,
    parts: int | None = None,
    stream: StreamLike | None = None,
) -> Partial:
    """Attention of each query over its localized slots, reading the cache in place.

    ``queries`` is ``(batch, heads, key_dim)``. ``keys`` and ``values`` are this
    rank's cache, ``(slots, groups, dim)``, in float16, bfloat16 or float32; heads
    are assigned to groups in order. Both dimensions must be multiples of 32.
    ``slots`` and ``counts`` come from :func:`localize_mlx`.

    ``parts`` is how many subtrees to leave for :func:`combine_mlx`. It decides how
    many GPU cores share one head and never changes a result.
    """
    mx = _load_mlx()
    floats = (mx.float32, mx.bfloat16, mx.float16)
    batch, heads, key_dim = _array(mx, "queries", queries, 3, floats)
    cache_size, groups, dim = _array(mx, "keys", keys, 3, floats)
    *same, value_dim = _array(mx, "values", values, 3, floats)
    rows, _ = _array(mx, "slots", slots, 2, (mx.int32,))
    if counts.ndim == 1:
        counts = counts[:, None]
    lengths, segments = _array(mx, "counts", counts, 2, (mx.int32,))
    if dim != key_dim or [*same] != [cache_size, groups] or values.dtype != keys.dtype:
        raise LocalizationError("keys and values must be one cache whose key_dim matches queries")
    if rows != batch or lengths != batch:
        raise LocalizationError("slots and counts must have one row per query")
    if heads % groups or key_dim % LANES or value_dim % LANES:
        raise LocalizationError(
            f"heads must be a multiple of groups, and key_dim and value_dim of {LANES}"
        )
    parts = min(4, segments) if parts is None else parts
    if not isinstance(parts, int) or parts < 1 or segments % parts or parts & (parts - 1):
        raise LocalizationError(f"parts must be a power of two that divides {segments}")
    shared = next(n for n in range(_MAX_SHARED, 0, -1) if heads // groups % n == 0)
    strands = segments // parts
    return Partial(*_kernel("attend")(
        inputs=[queries, keys, values, slots, counts,
                mx.array(key_dim**-0.5 if scale is None else scale, dtype=mx.float32)],
        template=[
            ("HEADS", heads), ("GROUPS", groups), ("SHARED", shared),
            ("KEY_DIM", key_dim), ("VALUE_DIM", value_dim), ("SEGMENTS", segments),
            ("PARTS", parts), ("MEETINGS", max(1, strands // 2)),
        ],
        grid=(32 * strands * parts, heads // shared, batch), threadgroup=(32 * strands, 1, 1),
        output_shapes=[(parts, batch, heads, value_dim), (parts, batch, heads), (parts, batch, heads)],
        output_dtypes=[mx.float32] * 3, stream=_require_metal(mx, stream),
    ))


def _fold(partials: Sequence[Partial], *, normalize: bool, stream: StreamLike | None) -> list:
    mx = _load_mlx()
    target = _require_metal(mx, stream)
    shapes = {partial.values.shape for partial in partials}
    if len(shapes) != 1:
        raise LocalizationError("partials must have one shape")
    parts, batch, heads, dim = shapes.pop()
    leaves = parts * len(partials)
    if leaves & (leaves - 1):
        raise LocalizationError("partials must be a power of two of ranks with equal parts each")
    # Part p of rank r is leaf p * ranks + r, which keeps every rank's strands in one subtree.
    fields = [
        field[0] if len(field) == 1 else mx.stack(field, axis=1, stream=target)
        for field in zip(*partials, strict=True)
    ]
    items = batch * heads
    return _kernel("combine")(
        inputs=[mx.reshape(fields[0], (leaves, items, dim), stream=target),
                mx.reshape(fields[1], (leaves, items), stream=target),
                mx.reshape(fields[2], (leaves, items), stream=target)],
        template=[("LEAVES", leaves), ("NORMALIZE", normalize)],
        grid=(dim, items, 1), threadgroup=(min(dim, 256), 1, 1),
        output_shapes=[(batch, heads, dim), (batch, heads), (batch, heads)],
        output_dtypes=[mx.float32] * 3, stream=target,
    )


def fold_mlx(partial: Partial, *, stream: StreamLike | None = None) -> Partial:
    """Fold a rank's own parts into one, so that it sends a single partial result."""
    return Partial(*(field[None] for field in _fold([partial], normalize=False, stream=stream)))


def combine_mlx(partials: Sequence[Partial], *, stream: StreamLike | None = None) -> mx.array:
    """The attention output ``(batch, heads, value_dim)`` from one partial per rank, in rank order."""
    return _fold(partials, normalize=True, stream=stream)[0]

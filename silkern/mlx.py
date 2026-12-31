"""Apple silicon backend: Metal kernels behind three functions on lazy MLX arrays.

MLX is imported when a function is called. Every operation names its stream, so
MLX's process-wide default device is never read twice or changed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from silkern.errors import SilkernError
from silkern.geometry import INT32_MAX, MAX_ROW_WIDTH, Geometry, integer, one_of
from silkern.reference import CHAINS, Partial, check_attention

if TYPE_CHECKING:
    import mlx.core as mx

    StreamLike = mx.Stream | mx.ThreadLocalStream | mx.Device | mx.DeviceType

#: SIMD groups that keep the GPU busy: on a Max (s), on an Ultra (d), and elsewhere. In a smaller
#: launch every chain of a strand gets a SIMD group of its own, and then fewer heads share one. Two
#: short heads are only parted if less than half of the GPU would be busy.
_BUSY, _BUSY_ELSEWHERE = {"s": 512, "d": 1024}, 128
#: If a key and a value have more channels together than this, the registers of a SIMD group hold
#: one chain and two heads. Otherwise they hold two chains and four heads.
_NARROW = 512
#: SIMD groups that can share a threadgroup and meet in its memory. Every Apple GPU accepts 256
#: threads even for a large kernel, and newer ones accept 512.
_MEETING, _LARGE_MEETING = 8, 16
_THREADGROUP_BYTES = 32768
#: Elements of a cache that 32-bit addresses reach.
_ADDRESSABLE = 2**32

_SIGNATURES = {
    "localize": (["req_ids", "block_table", "tokens", "rank"], ["slots", "counts"]),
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
        raise SilkernError(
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


@cache
def _architecture() -> tuple[int, str]:
    """The generation of the GPU, 15 for the M3, and the letter that stands for its size."""
    mx = _load_mlx()
    found = re.search(r"_g(\d+)(\w)", mx.device_info(mx.gpu).get("architecture", ""))
    return (int(found[1]), found[2]) if found else (0, "")


def _large_threadgroups() -> bool:
    """Whether 512 threads can share a threadgroup of any kernel, as on the M3 and later GPUs.

    On older ones, a kernel that needs many registers gets fewer threads.
    """
    return _architecture()[0] >= 15


def _stream(mx: Any, stream: StreamLike | None) -> tuple[Any, bool]:
    """The stream to use, and whether it runs Metal."""
    if stream is None:
        stream = mx.default_device()
    if isinstance(stream, (mx.Device, mx.DeviceType)):
        stream = mx.default_stream(stream)
    elif not isinstance(stream, (mx.Stream, mx.ThreadLocalStream)):
        raise SilkernError("stream must be an MLX stream or device")
    return stream, stream.device == mx.gpu and mx.metal.is_available()


def _array(mx: Any, name: str, value: Any, ndim: int, dtypes: tuple) -> tuple[int, ...]:
    if not isinstance(value, mx.array):
        raise SilkernError(f"{name} must be an mlx.core.array")
    if value.dtype not in dtypes:
        expected = " or ".join(str(dtype).removeprefix("mlx.core.") for dtype in dtypes)
        raise SilkernError(f"{name} must have dtype {expected}, not {value.dtype}")
    if value.ndim != ndim or not value.size:
        raise SilkernError(f"{name} must be a nonempty {ndim}-dimensional array")
    return value.shape


def _compose(mx: Any, s: Any, req_ids, block_table, tokens, g: Geometry) -> tuple[Any, Any]:
    """Localization from MLX operations, for a CPU stream.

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
    runs = g.segments // g.split
    segment = mx.add(
        mx.remainder(period, runs, stream=s),
        mx.multiply(mx.remainder(token, g.split, stream=s), runs, stream=s), stream=s,
    )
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
    max_ranks: int | None = None,
    stream: StreamLike | None = None,
) -> tuple[mx.array, mx.array]:
    """Slots of the selected tokens this rank stores, and how many there are.

    ``req_ids`` ``(batch,)``, ``block_table`` ``(requests, blocks)`` and ``tokens``
    ``(batch, width)`` are int32 arrays, or uint32 as ``mx.argsort`` returns them.
    Returns int32 ``(slots, counts)`` exactly as :func:`silkern.localize_reference`
    does: ``counts`` is ``(batch,)``, or ``(batch, strands // dcp_size)`` when
    ``strands`` is given. A GPU stream runs the Metal kernel; a CPU stream composes
    MLX operations.
    """
    mx = _load_mlx()
    geometry = Geometry.of(
        block_size=block_size, dcp_size=dcp_size, dcp_rank=dcp_rank,
        dcp_interleave=dcp_interleave, strands=strands, max_ranks=max_ranks,
    )
    integers = (mx.int32, mx.uint32)
    (batch,) = _array(mx, "req_ids", req_ids, 1, integers)
    _array(mx, "block_table", block_table, 2, integers)
    rows, width = _array(mx, "tokens", tokens, 2, integers)
    if rows != batch:
        raise SilkernError("req_ids must contain one request id per row")
    if width > MAX_ROW_WIDTH:
        raise SilkernError(f"row width exceeds {MAX_ROW_WIDTH}")
    target, metal = _stream(mx, stream)
    req_ids, block_table, tokens = (
        mx.view(x, mx.int32, stream=target) for x in (req_ids, block_table, tokens))
    if metal:
        # The SIMD groups that share a row. A short one leaves half of sixteen idle.
        groups = 16 if width > 256 and _large_threadgroups() else 8
        threads = 32 * groups
        items = math.ceil(width / threads)
        # A lane takes its tokens at once, unless that is so much code that fetching it costs more
        # than running it. The code for a token grows with the bits of a segment.
        step = 4 if items * (geometry.segments.bit_length() + 4) > 90 else items
        slots, counts = _kernel("localize")(
            # The rank is data, so all ranks share one kernel. Dividing by a constant is faster.
            inputs=[req_ids, block_table, tokens, mx.array(geometry.dcp_rank)],
            template=[("ITEMS", items), ("STEP", step), ("GROUPS", groups),
                      ("SEGMENTS", geometry.segments), ("BLOCK_SIZE", geometry.block_size),
                      ("RANKS", geometry.dcp_size), ("INTERLEAVE", geometry.dcp_interleave),
                      ("SPLIT", geometry.split)],
            grid=(threads, batch, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(batch, width), (batch, geometry.segments)],
            output_dtypes=[mx.int32, mx.int32], stream=target,
        )
    else:
        slots, counts = _compose(mx, target, req_ids, block_table, tokens, geometry)
    return slots, counts if strands is not None else mx.squeeze(counts, 1, stream=target)


def _require_metal(mx: Any, stream: StreamLike | None) -> Any:
    target, metal = _stream(mx, mx.gpu if stream is None and mx.metal.is_available() else stream)
    if not metal:
        raise SilkernError("attention needs a Metal GPU stream; use attend_reference elsewhere")
    return target


def _divide(
    blocks: int, members: int, segments: int, *, wide: bool, message: int,
    parts: int | None = None, shared: int | None = None, chains: int | None = None,
) -> tuple[int, int, int]:
    """Into how many parts to divide a row, how many heads to give to a threadgroup, and how many
    chains of a strand to a SIMD group.

    A launch has ``blocks`` groups of ``members`` heads that read the same keys, and a SIMD group
    hands ``message`` bytes to another for each head. The more work a SIMD group gets, the more of it
    is shared, but no core should wait for work. What the caller has decided stays as it is, except
    that fewer heads go together if the memory of a threadgroup is too small for so many.
    """
    busy = _BUSY.get(_architecture()[1], _BUSY_ELSEWHERE)
    meeting = _LARGE_MEETING if _large_threadgroups() else _MEETING

    def launched(shared: int, chains: int) -> int:
        """The SIMD groups of the launch."""
        return blocks * math.ceil(members / shared) * segments * CHAINS // chains

    def least(chains: int) -> int:
        """The fewest parts for which the SIMD groups of a part can meet in one threadgroup."""
        units = segments * CHAINS // chains
        parts = max(1, units // meeting)
        while units // parts // 2 * message > _THREADGROUP_BYTES:
            parts *= 2
        return parts

    together = shared or (2 if wide else 4)
    while together > members:
        together //= 2
    fewest = least(chains or CHAINS)
    if chains is None:  # Few parts can need SIMD groups that take both chains.
        apart = wide or launched(together, CHAINS) < busy
        chains = 1 if apart and (parts is None or parts >= least(1)) else CHAINS
    if shared is None:
        if members in (5, 6):  # Four at a time would compute the last one three or four times over.
            together = 2
        while together > 1 and launched(together, chains) < (
            busy if together > 2 or wide else busy // 2
        ):
            together //= 2
    if parts is None:
        # A few strands meet in one place and need no fold. In a large launch, small parts spread
        # better over the cores, and none of them waits for the fold.
        large = wide or 2 * launched(together, chains) >= 3 * busy
        parts = 1 if segments <= (4 if large else 8) else 8 if large and segments > 16 else 4
        parts = max(parts, least(chains))
    elif not fewest <= parts <= segments or parts & (parts - 1):
        raise SilkernError(f"parts must be a power of two from {fewest} to {segments}")
    meetings = max(1, segments * CHAINS // chains // parts // 2)
    while meetings * together * message > _THREADGROUP_BYTES:
        together //= 2
    return parts, together, chains


def attend_mlx(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    slots: mx.array,
    counts: mx.array,
    *,
    scale: float | None = None,
    portable: bool = True,
    parts: int | None = None,
    shared: int | None = None,
    chains: int | None = None,
    stream: StreamLike | None = None,
) -> Partial:
    """Attention of each query over its localized slots, reading the cache in place.

    ``queries`` is ``(batch, heads, key_dim)``. ``keys`` and ``values`` are this
    rank's cache, ``(slots, groups, dim)``, in float16, bfloat16 or float32; heads
    are assigned to groups in order. Both dimensions must be multiples of 32.
    ``slots`` and ``counts`` come from :func:`localize_mlx`. Pass the whole cache: MLX
    copies a slice of it whose rows are not contiguous before any kernel can read it.

    By default the result has the reference's bits, on every kind of GPU. ``portable=False`` is
    faster if all ranks have GPUs of one kind: an instruction of the GPU computes the exponentials.
    The output then has the same bits on every number of ranks, but not those of the reference.

    ``parts`` is how many subtrees to leave for :func:`combine_mlx`, ``shared`` how many
    heads that read the same keys, 1, 2 or 4, a threadgroup reduces at once if it can, and
    ``chains`` how many of the two chains of a strand a SIMD group reduces. They divide the
    work between GPU cores and never change a result.
    """
    mx = _load_mlx()
    target = _require_metal(mx, stream)
    floats = (mx.float32, mx.bfloat16, mx.float16)
    batch, heads, key_dim = _array(mx, "queries", queries, 3, floats)
    cache_size, groups, dim = _array(mx, "keys", keys, 3, floats)
    *same, value_dim = _array(mx, "values", values, 3, floats)
    rows, _ = _array(mx, "slots", slots, 2, (mx.int32,))
    if isinstance(counts, mx.array) and counts.ndim == 1:  # Localized without strands.
        counts = mx.expand_dims(counts, 1, stream=target)
    lengths, segments = _array(mx, "counts", counts, 2, (mx.int32,))
    if dim != key_dim or [*same] != [cache_size, groups] or values.dtype != keys.dtype:
        raise SilkernError("keys and values must be one cache whose key_dim matches queries")
    if rows != batch or lengths != batch:
        raise SilkernError("slots and counts must have one row per query")
    check_attention(
        heads=heads, groups=groups, key_dim=key_dim, value_dim=value_dim, segments=segments)
    if portable not in (True, False):  # None would silently give up the reference's bits.
        raise SilkernError("portable must be True or False")
    message = 4 * value_dim + 8  # what one SIMD group hands to another for one head, in bytes
    if message > _THREADGROUP_BYTES:
        raise SilkernError("value_dim must be at most 8160")
    parts, shared, chains = _divide(
        batch * groups, heads // groups, segments, wide=key_dim + value_dim > _NARROW, message=message,
        parts=None if parts is None else integer("parts", parts),
        shared=None if shared is None else one_of("shared", shared, (1, 2, 4)),
        chains=None if chains is None else one_of("chains", chains, (1, 2)))
    units = segments * CHAINS // chains
    blocks = groups * math.ceil(heads // groups / shared)
    return Partial(*_kernel("attend")(
        inputs=[queries, keys, values, slots, counts,
                mx.array(key_dim**-0.5 if scale is None else scale, dtype=mx.float32)],
        template=[("SHARED", shared), ("KEY_DIM", key_dim), ("VALUE_DIM", value_dim),
                  ("CHAINS", chains), ("MEETINGS", max(1, units // parts // 2)),
                  ("LARGE", cache_size * groups * max(key_dim, value_dim) > _ADDRESSABLE),
                  ("PORTABLE", bool(portable))],
        grid=(32 * units, blocks, batch), threadgroup=(32 * units // parts, 1, 1),
        output_shapes=[(parts, batch, heads, value_dim), (parts, batch, heads), (parts, batch, heads)],
        output_dtypes=[mx.float32] * 3, stream=target,
    ))


def _fold(
    partials: Partial | Sequence[Partial], *, normalize: bool, stream: StreamLike | None
) -> list:
    mx = _load_mlx()
    target = _require_metal(mx, stream)
    partials = [partials] if isinstance(partials, Partial) else partials
    shapes = {
        tuple(_array(mx, name, field, ndim, (mx.float32,))
              for name, field, ndim in zip(Partial._fields, partial, (4, 3, 3), strict=True))
        for partial in partials
    }
    if len(shapes) != 1:
        raise SilkernError("partials must have one shape")
    (parts, batch, heads, dim), *others = shapes.pop()
    if others != [(parts, batch, heads)] * 2:
        raise SilkernError("weight and peak must have the shape of values without channels")
    leaves = parts * len(partials)
    if leaves & (leaves - 1):
        raise SilkernError("partials must be a power of two of ranks with equal parts each")
    if leaves == 1 and not normalize:  # Nothing is left to fold.
        return list(partials[0])
    # Part p of rank r is leaf p * ranks + r, which keeps every rank's strands in one subtree.
    fields = [
        field[0] if len(field) == 1 else mx.stack(field, axis=1, stream=target)
        for field in zip(*partials, strict=True)
    ]
    items, lead = batch * heads, () if normalize else (1,)
    return _kernel("combine")(
        inputs=[mx.reshape(fields[0], (leaves, items, dim), stream=target),
                mx.reshape(fields[1], (leaves, items), stream=target),
                mx.reshape(fields[2], (leaves, items), stream=target)],
        template=[("LEAVES", leaves), ("NORMALIZE", normalize)],
        grid=(dim, items, 1), threadgroup=(min(dim, 256), 1, 1),
        output_shapes=[(*lead, batch, heads, dim), (*lead, batch, heads), (*lead, batch, heads)],
        output_dtypes=[mx.float32] * 3, stream=target,
    )


def fold_mlx(partial: Partial, *, stream: StreamLike | None = None) -> Partial:
    """Fold a rank's own parts into one, so that it sends a single partial result.

    A partial result with one part is returned as it is.
    """
    return Partial(*_fold(partial, normalize=False, stream=stream))


def combine_mlx(
    partials: Partial | Sequence[Partial], *, stream: StreamLike | None = None
) -> mx.array:
    """The attention output ``(batch, heads, value_dim)`` from one partial per rank, in rank order.

    Folded partials that were gathered into one, ranks first, are passed as that one.
    """
    return _fold(partials, normalize=True, stream=stream)[0]

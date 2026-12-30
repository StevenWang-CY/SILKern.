"""NVIDIA backend: the same functions as Triton kernels on PyTorch tensors.

Every function accepts the buffers to write into. A call that receives them allocates
nothing, so it can be captured in a CUDA graph and replayed at the same addresses.
PyTorch is imported when a function is called. Triton is imported with this module,
because kernels are defined by decorators; without it the functions explain why they
cannot run.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from silkern.errors import SilkernError
from silkern.geometry import MAX_ROW_WIDTH, Geometry, integer
from silkern.reference import LANES, Partial, check_attention

if TYPE_CHECKING:
    from torch import Tensor

#: Widest row localized in one launch; wider rows, or an explicit ``tile_size``, take three.
ROW_PROGRAM = 4096
#: Up to this many rows leave a GPU half empty, and it is faster if several programs share a row.
FEW_ROWS = 16
TILE_SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
DEFAULT_TILE = 1024
#: Heads one program reduces together when they share keys and values. More of them than
#: this no longer fit in registers once heads are wide.
_MAX_SHARED = 8
#: Warps that keep one SM busy. In a launch with fewer, fewer heads share a program.
_BUSY = 5
#: For the float kernels. They leave nothing to fuse; this forbids it as well.
_EXACT = {"enable_fp_fusion": False}

try:
    import triton
    import triton.language as tl
except Exception as exc:  # A broken installation can fail with any error type.
    triton = None
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"

if triton is not None:

    @triton.jit
    def _map(tokens, table, request, column, inside, requests, blocks, rank,
             BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr, INTERLEAVE: tl.constexpr,
             SEGMENTS: tl.constexpr, SPLIT: tl.constexpr):
        """Each column's slot, its segment, and whether this rank stores it."""
        RUNS: tl.constexpr = SEGMENTS // SPLIT  # SPLIT strands share a run of INTERLEAVE tokens.
        token = tl.load(tokens + column, mask=inside, other=-1)
        period = token // INTERLEAVE // RANKS
        local = period * INTERLEAVE + token % INTERLEAVE
        block = local // BLOCK_SIZE
        owned = (token >= 0) & (token // INTERLEAVE % RANKS == rank) & (block < blocks)
        owned = owned & (request >= 0) & (request < requests)
        physical = tl.load(table + request.to(tl.int64) * blocks + block, mask=owned, other=-1)
        slot = physical * BLOCK_SIZE + local % BLOCK_SIZE
        return slot, period % RUNS + token % SPLIT * RUNS, owned & (physical >= 0)

    @triton.jit
    def _ones(segment, here):
        """1 in the 16-bit field of a column's segment: four counters travel in one int64."""
        return tl.where(here, 1, 0).to(tl.int64) << (16 * (segment & 3)).to(tl.int64)

    @triton.jit
    def _field(packed, index):
        return ((packed >> (16 * (index & 3)).to(tl.int64)) & 0xFFFF).to(tl.int32)

    # Triton compiles a kernel again when an integer becomes 1 or a multiple of 16. These
    # change while a server runs, so they must not.
    _varying = triton.jit(do_not_specialize=["requests", "blocks"])

    @_varying
    def _localize_rows(req_ids, table, tokens, slots, counts, width, requests, blocks, rank,
                       COLUMNS: tl.constexpr, BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr,
                       INTERLEAVE: tl.constexpr, SEGMENTS: tl.constexpr, SPLIT: tl.constexpr,
                       WORDS: tl.constexpr):
        """Every program of a row places the survivors of ``WORDS`` times four segments.

        A prefix sum over the row numbers the survivors of four segments at once.
        """
        row, turn = tl.program_id(0).to(tl.int64), tl.program_id(1)
        column = tl.arange(0, COLUMNS)
        inside = column < width
        slot, segment, valid = _map(
            tokens + row * width, table, tl.load(req_ids + row), column, inside, requests, blocks,
            rank, BLOCK_SIZE, RANKS, INTERLEAVE, SEGMENTS, SPLIT)
        owner = segment // (4 * WORDS)
        position = tl.zeros([COLUMNS], dtype=tl.int32)
        if 4 * WORDS < SEGMENTS:  # Other programs place survivors before this one's.
            kept = tl.sum(tl.where(valid & (owner < turn), 1, 0), axis=0).to(tl.int64)
        else:
            kept = tl.zeros([], dtype=tl.int64)
        lane = tl.arange(0, 4)
        for i in tl.static_range(WORDS):
            word = turn * WORDS + i
            here = valid & (segment // 4 == word)
            one = _ones(segment, here)
            total = tl.sum(one, axis=0)
            tl.store(counts + row * SEGMENTS + 4 * word + lane, _field(total, lane),
                     mask=4 * word + lane < SEGMENTS)
            # Multiplying by a one in every field turns counts into running sums, the segments' ends.
            end = (kept + total) * 0x0001000100010001
            first = (end << 16) + kept
            position = tl.where(
                here, _field(first + tl.cumsum(one, axis=0) - one, segment), position)
            kept = end >> 48
        tl.store(slots + row * width + position, slot, mask=valid & (owner == turn))
        # The last program knows where the survivors end.
        last = turn == tl.num_programs(1) - 1
        tl.store(slots + row * width + column, -1, mask=inside & (column >= kept) & last)

    @_varying
    def _count_tiles(req_ids, table, tokens, offsets, width, requests, blocks, rank, tiles,
                     TILE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr,
                     INTERLEAVE: tl.constexpr, SEGMENTS: tl.constexpr, SPLIT: tl.constexpr):
        """Survivors of each segment in each tile."""
        row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
        column = tile * TILE + tl.arange(0, TILE)
        _, segment, valid = _map(
            tokens + row * width, table, tl.load(req_ids + row), column, column < width, requests,
            blocks, rank, BLOCK_SIZE, RANKS, INTERLEAVE, SEGMENTS, SPLIT)
        entry = offsets + row * (SEGMENTS * tiles + 1) + tile
        lane = tl.arange(0, 4)
        for word in tl.static_range((SEGMENTS + 3) // 4):
            total = tl.sum(_ones(segment, valid & (segment // 4 == word)), axis=0)
            tl.store(entry + (4 * word + lane) * tiles, _field(total, lane),
                     mask=4 * word + lane < SEGMENTS)

    @triton.jit
    def _scan_tiles(offsets, counts, tiles, ENTRIES: tl.constexpr, SEGMENTS: tl.constexpr):
        """Counts become first destinations: a prefix sum over segments, then tiles."""
        row = tl.program_id(0).to(tl.int64)
        entry = tl.arange(0, ENTRIES)
        used = entry < SEGMENTS * tiles
        base = offsets + row * (SEGMENTS * tiles + 1)
        count = tl.load(base + entry, mask=used, other=0)
        tl.store(base + entry, tl.cumsum(count, axis=0) - count, mask=used)
        tl.store(base + SEGMENTS * tiles, tl.sum(count, axis=0))
        for s in tl.static_range(SEGMENTS):
            tl.store(counts + row * SEGMENTS + s,
                     tl.sum(tl.where(entry // tiles == s, count, 0), axis=0))

    @_varying
    def _scatter_tiles(req_ids, table, tokens, slots, offsets, width, requests, blocks, rank, tiles,
                       TILE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr,
                       INTERLEAVE: tl.constexpr, SEGMENTS: tl.constexpr, SPLIT: tl.constexpr):
        """Every tile maps its columns again and writes its survivors where they belong."""
        row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
        column = tile * TILE + tl.arange(0, TILE)
        slot, segment, valid = _map(
            tokens + row * width, table, tl.load(req_ids + row), column, column < width, requests,
            blocks, rank, BLOCK_SIZE, RANKS, INTERLEAVE, SEGMENTS, SPLIT)
        entry = offsets + row * (SEGMENTS * tiles + 1)
        position = tl.load(entry + segment * tiles + tile, mask=valid, other=0)
        for word in tl.static_range((SEGMENTS + 3) // 4):
            here = valid & (segment // 4 == word)
            one = _ones(segment, here)
            position += tl.where(here, _field(tl.cumsum(one, axis=0) - one, segment), 0)
        tl.store(slots + row * width + position, slot, mask=valid)
        kept = tl.load(entry + SEGMENTS * tiles)
        tl.store(slots + row * width + column, -1, mask=(column < width) & (column >= kept))

    @triton.jit
    def _settle(x):
        """silkern.float32.settle: tiny values become zero."""
        return tl.where(tl.abs(x) < 7.888609052210118e-31, 0.0, x)

    @triton.jit
    def _weight_of(x):
        """silkern.float32.exp, operation for operation."""
        n = tl.fma(x, 1.44269504, 12582912.0) - 12582912.0
        r = tl.fma(n, -1.42860677e-6, tl.fma(n, -0.693145751953125, x))
        p = tl.fma(0.0013814538, r, 0.008368745)
        p = tl.fma(p, r, 0.04166839)
        p = tl.fma(p, r, 0.16666521)
        p = tl.fma(p, r, 0.49999994)
        p = tl.fma(p, r, 1.0)
        p = tl.fma(p, r, 1.0)
        bits = p.to(tl.int32, bitcast=True) + (n.to(tl.int32) << 23)
        weight = tl.where(x <= -40.0, 0.0, bits.to(tl.float32, bitcast=True))
        return tl.where(x != x, x, weight)

    # The LLVM snapshot in Triton 3.8 can reorder a chain of additions once its terms share a
    # thread. It leaves fma alone. So the sums below add with fma as well, times a one that
    # only arrives at run time, where no compiler can simplify it away.

    @triton.jit
    def _halves(x):
        """The first and the second half of the last of three axes."""
        A: tl.constexpr = x.shape[0]
        B: tl.constexpr = x.shape[1]
        HALF: tl.constexpr = x.shape[2] // 2
        return tl.split(tl.permute(tl.reshape(x, (A, B, 2, HALF)), (0, 1, 3, 2)))

    @triton.jit
    def _fold_lanes(x, one):
        """Sum the last axis by folding it in half until one element is left."""
        if x.shape[2] == 1:
            x = tl.reshape(x, (x.shape[0], x.shape[1]))
        else:
            first, second = _halves(x)
            x = _fold_lanes(tl.fma(second, one, first), one)
        return x

    @triton.jit
    def _dot(sums, q, k):
        """Every lane adds the products of its channels, the last axis, from left to right."""
        if q.shape[2] == 1:
            sums = tl.fma(tl.reshape(q, (q.shape[0], 1, 32)), tl.reshape(k, (1, 8, 32)), sums)
        else:
            q0, q1 = _halves(q)
            k0, k1 = _halves(k)
            sums = _dot(_dot(sums, q0, k0), q1, k1)
        return sums

    @triton.jit
    def _unstack(x):
        """The eight columns of a matrix."""
        ROWS: tl.constexpr = x.shape[0]
        even, odd = tl.split(tl.reshape(x, (ROWS, 4, 2)))
        x04, x26 = tl.split(tl.reshape(even, (ROWS, 2, 2)))
        x15, x37 = tl.split(tl.reshape(odd, (ROWS, 2, 2)))
        x0, x4 = tl.split(x04)
        x2, x6 = tl.split(x26)
        x1, x5 = tl.split(x15)
        x3, x7 = tl.split(x37)
        return x0, x1, x2, x3, x4, x5, x6, x7

    @triton.jit
    def _attend(queries, keys, values, slots, counts, out_values, out_weight, out_peak,
                width, heads, groups, segments, key_step, key_gap, value_step, value_gap, scale, one,
                KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr, CHANNELS: tl.constexpr,
                SHARED: tl.constexpr, LOAD: tl.constexpr, AHEAD: tl.constexpr):
        """One program reduces one strand for ``SHARED`` heads that read the same cache rows.

        Slots of the cache lie a ``step`` apart, and the groups of a slot a ``gap``.
        """
        row, segment = tl.program_id(0).to(tl.int64), tl.program_id(2)
        # A group's heads come SHARED at a time. If they do not come out even, the last one
        # is computed more than once.
        members = heads // groups
        blocks = (members + SHARED - 1) // SHARED
        group, turn = tl.program_id(1) // blocks, tl.program_id(1) % blocks
        head = group * members + tl.minimum(turn * SHARED + tl.arange(0, SHARED), members - 1)
        index = tl.arange(0, 32)
        lengths = tl.load(counts + row * segments + index, mask=index < segments, other=0)
        start = tl.sum(tl.where(index < segment, lengths, 0), axis=0)
        length = tl.sum(tl.where(index == segment, lengths, 0), axis=0)
        chosen = slots + row * width + start
        query = queries + (row * heads + head) * KEY_DIM
        lane, member, channel = tl.arange(0, 32), tl.arange(0, 8), tl.arange(0, CHANNELS)
        RUN: tl.constexpr = KEY_DIM // 32

        total = tl.zeros([SHARED, CHANNELS], dtype=tl.float32)
        weight = tl.zeros([SHARED], dtype=tl.float32)
        peak = tl.full([SHARED], float("-inf"), tl.float32)
        for base in range(0, length, 8):
            # Past the end a weight and its values are zero, so those tokens change nothing.
            inside = base + member < length
            slot = tl.load(chosen + base + member, mask=inside, other=0).to(tl.int64)
            key = keys + slot * key_step + group.to(tl.int64) * key_gap
            value = values + slot * value_step + group.to(tl.int64) * value_gap
            used = inside[None, :] & (channel[:, None] < VALUE_DIM)
            if AHEAD:  # Long values travel while the logits are computed. Short ones would fill registers.
                rows = tl.load(value[None, :] + channel[:, None], mask=used, other=0.0)
            sums = tl.zeros([SHARED, 8, 32], dtype=tl.float32)
            for first in tl.static_range(0, RUN, LOAD):
                at = lane[:, None] * RUN + first + tl.arange(0, LOAD)[None, :]
                q = tl.load(query[:, None, None] + at[None, :, :]).to(tl.float32) * scale
                k = tl.load(key[:, None, None] + at[None, :, :], mask=inside[:, None, None], other=0.0)
                sums = _dot(sums, q, k.to(tl.float32))
            logits = tl.where(inside[None, :], _fold_lanes(sums, one), float("-inf"))
            top = tl.maximum(peak, tl.max(logits, axis=1))
            share, rescale = _weight_of(logits - top[:, None]), _weight_of(peak - top)
            if not AHEAD:
                rows = tl.load(value[None, :] + channel[:, None], mask=used, other=0.0)
            # Before the running sums are rescaled: after it, wide heads would run out of registers.
            v, w = _unstack(rows.to(tl.float32)), _unstack(share)
            total, added = _settle(total * rescale[:, None]), tl.zeros([SHARED], dtype=tl.float32)
            for t in tl.static_range(8):
                total = tl.fma(w[t][:, None], v[t][None, :], total)
                added = tl.fma(w[t], one, added)
            weight = tl.fma(weight, rescale, added)
            peak = top

        item = (segment * tl.num_programs(0) + row) * heads + head
        tl.store(out_values + item[:, None] * VALUE_DIM + channel[None, :], total,
                 mask=channel[None, :] < VALUE_DIM)
        tl.store(out_weight + item, weight)
        tl.store(out_peak + item, peak)

    @triton.jit(do_not_specialize=["items"])
    def _combine(values, weights, peaks, out_values, out_weight, out_peak, items,
                 DIM: tl.constexpr, CHANNELS: tl.constexpr, LEAVES: tl.constexpr,
                 LEVELS: tl.constexpr, NORMALIZE: tl.constexpr):
        """Fold all partial results of one head in half until one is left."""
        item = tl.program_id(0).to(tl.int64)
        leaf, channel = tl.arange(0, LEAVES), tl.arange(0, CHANNELS)
        at = leaf.to(tl.int64) * items + item
        total = tl.load(values + at[:, None] * DIM + channel[None, :],
                        mask=channel[None, :] < DIM, other=0.0)
        weight, peak = tl.load(weights + at), tl.load(peaks + at)
        for level in tl.static_range(LEVELS):
            a, b = tl.split(tl.permute(
                tl.reshape(total, (2, LEAVES >> (level + 1), CHANNELS)), (1, 2, 0)))
            wa, wb = tl.split(tl.permute(
                tl.reshape(weight, (2, LEAVES >> (level + 1))), (1, 0)))
            pa, pb = tl.split(tl.permute(tl.reshape(peak, (2, LEAVES >> (level + 1))), (1, 0)))
            first = pa >= pb
            low, high = tl.where(first, pb, pa), tl.where(first, pa, pb)
            e = tl.where(low == float("-inf"), 0.0, _weight_of(low - high))
            total = _settle(
                tl.where(first[:, None], tl.fma(b, e[:, None], a), tl.fma(a, e[:, None], b)))
            weight = tl.where(first, tl.fma(wb, e, wa), tl.fma(wa, e, wb))
            peak = high
        total = tl.reshape(total, (CHANNELS,))
        weight, peak = tl.sum(weight, axis=0), tl.max(peak, axis=0)  # One element each.
        if NORMALIZE:
            safe = tl.where(weight == 0.0, 1.0, weight)
            total = tl.where(
                weight == 0.0, 0.0, tl.fdiv(_settle(total), safe, ieee_rounding=True))
        else:
            tl.store(out_weight + item, weight)
            tl.store(out_peak + item, peak)
        tl.store(out_values + item * DIM + channel, total, mask=channel < DIM)


def _load_torch() -> Any:
    if triton is None:
        raise SilkernError(f"Triton is unavailable; install silkern[gpu] ({_TRITON_ERROR})")
    try:
        import torch
    except Exception as exc:  # A broken installation can fail with any error type.
        raise SilkernError(
            f"PyTorch is unavailable; install silkern[gpu] ({type(exc).__name__}: {exc})"
        ) from exc
    return torch


def _tensor(
    torch: Any, name: str, value: Any, shape: Sequence, dtypes: tuple, *, view: bool = False
) -> tuple[int, ...]:
    """Check one tensor; ``None`` in ``shape`` accepts any positive extent.

    The rows of a ``view`` may lie apart, as long as each of them is contiguous.
    """
    if not isinstance(value, torch.Tensor) or not value.is_cuda:
        raise SilkernError(f"{name} must be a CUDA tensor")
    if value.dtype not in dtypes:
        expected = " or ".join(str(dtype).removeprefix("torch.") for dtype in dtypes)
        raise SilkernError(f"{name} must have dtype {expected}, not {value.dtype}")
    if value.ndim != len(shape) or not value.numel() or any(
        want is not None and have != want for have, want in zip(value.shape, shape, strict=True)
    ):
        raise SilkernError(f"{name} must have shape {tuple(shape)}, not {tuple(value.shape)}")
    whole = value.is_contiguous() or (view and value.stride(-1) == 1)
    if not whole or value.is_neg():
        raise SilkernError(f"{name} must be contiguous and resolved; kernels read raw memory")
    if value.requires_grad and torch.is_grad_enabled():
        raise SilkernError(f"{name} requires a gradient, which the kernels do not compute")
    return tuple(value.shape)


def _buffers(torch: Any, out: Sequence | None, like: Any, inputs: Sequence, **shapes) -> list:
    """The caller's output buffers after checking them, or new ones."""
    kinds = {"slots": torch.int32, "counts": torch.int32, "workspace": torch.int32}
    if out is None:
        return [torch.empty(shape, dtype=kinds.get(name, torch.float32), device=like.device)
                for name, shape in shapes.items()]
    if len(out) != len(shapes):
        raise SilkernError(f"out must hold {', '.join(shapes)}")
    taken = {tensor.untyped_storage().data_ptr() for tensor in inputs}
    for (name, shape), tensor in zip(shapes.items(), out, strict=True):
        _tensor(torch, name, tensor, shape, (kinds.get(name, torch.float32),))
        if tensor.untyped_storage().data_ptr() in taken:
            raise SilkernError(f"{name} must have storage of its own")
        taken.add(tensor.untyped_storage().data_ptr())
    return list(out)


def _same_device(tensors: Sequence) -> Any:
    devices = {tensor.device for tensor in tensors}
    if len(devices) != 1:
        raise SilkernError("all tensors must be on one device")
    return devices.pop()


def workspace_shape(
    batch: int, width: int, segments: int, tile_size: int = DEFAULT_TILE
) -> tuple[int, int]:
    """Shape of the int32 scratch buffer that tiled localization needs."""
    return batch, segments * math.ceil(width / tile_size) + 1


def localize_cuda(
    req_ids: Tensor,
    block_table: Tensor,
    tokens: Tensor,
    *,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    dcp_interleave: int = 1,
    strands: int | None = None,
    max_ranks: int | None = None,
    tile_size: int | None = None,
    out: tuple[Tensor, Tensor] | None = None,
    workspace: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Slots of the selected tokens this rank stores, and how many there are.

    Takes contiguous int32 CUDA tensors and returns int32 ``(slots, counts)`` exactly as
    :func:`silkern.localize_reference` does. Rows up to 4096 wide take one launch, with one
    program for each row, or for every four strands of it when rows are few. Wider rows, or any
    row when ``tile_size`` is given, are counted, scanned and scattered in tiles of ``tile_size``
    columns, 1024 by default. That needs a ``workspace``; see :func:`workspace_shape`. ``out``
    and ``workspace`` are allocated when omitted.
    """
    torch = _load_torch()
    geometry = Geometry.of(
        block_size=block_size, dcp_size=dcp_size, dcp_rank=dcp_rank,
        dcp_interleave=dcp_interleave, strands=strands, max_ranks=max_ranks,
    )
    int32 = (torch.int32,)
    batch, width = _tensor(torch, "tokens", tokens, (None, None), int32)
    _tensor(torch, "req_ids", req_ids, (batch,), int32)
    requests, blocks = _tensor(torch, "block_table", block_table, (None, None), int32)
    if width > MAX_ROW_WIDTH:
        raise SilkernError(f"row width exceeds {MAX_ROW_WIDTH}")
    tile = DEFAULT_TILE if tile_size is None else integer("tile_size", tile_size)
    if tile not in TILE_SIZES:
        raise SilkernError(f"tile_size must be one of {TILE_SIZES}")
    inputs = (req_ids, block_table, tokens)
    segments = geometry.segments
    slots, counts = _buffers(
        torch, out, tokens, inputs, slots=(batch, width),
        counts=(batch, segments) if strands is not None else (batch,))
    constants = dict(
        BLOCK_SIZE=geometry.block_size, RANKS=geometry.dcp_size,
        INTERLEAVE=geometry.dcp_interleave, SEGMENTS=segments, SPLIT=geometry.split,
    )
    with torch.cuda.device(_same_device((*inputs, slots, counts))):
        if tile_size is None and width <= ROW_PROGRAM:
            words = (segments + 3) // 4
            programs = words if batch <= FEW_ROWS else 1
            _localize_rows[(batch, programs)](
                req_ids, block_table, tokens, slots, counts, width, requests, blocks, geometry.dcp_rank,
                COLUMNS=triton.next_power_of_2(width), WORDS=words // programs, num_warps=8,
                **constants)
            return slots, counts
        shape = workspace_shape(batch, width, segments, tile)
        tiles = (shape[1] - 1) // segments
        (offsets,) = _buffers(
            torch, None if workspace is None else [workspace], tokens, (*inputs, slots, counts),
            workspace=shape)
        _same_device((tokens, offsets))
        shared = dict(TILE=tile, num_warps=4, **constants)
        _count_tiles[(batch, tiles)](
            req_ids, block_table, tokens, offsets, width, requests, blocks, geometry.dcp_rank,
            tiles, **shared)
        _scan_tiles[(batch,)](
            offsets, counts, tiles, ENTRIES=triton.next_power_of_2(segments * tiles),
            SEGMENTS=segments, num_warps=4)
        _scatter_tiles[(batch, tiles)](
            req_ids, block_table, tokens, slots, offsets, width, requests, blocks,
            geometry.dcp_rank, tiles, **shared)
    return slots, counts


def _heads_at_once(members: int, warps: int, enough: int) -> int:
    """How many of the heads that read the same keys to reduce in one program.

    ``warps`` is what the launch has for every program that these heads get, and ``enough`` keeps
    the GPU busy.
    """
    shared = min(1 << (members - 1).bit_length(), _MAX_SHARED)
    while shared > 2:
        programs, more = math.ceil(members / shared), math.ceil(members / (shared // 2))
        # Of twelve heads, eight at a time would compute the last one five times.
        if programs * warps >= enough and 2 * more > 3 * programs:
            break
        shared //= 2
    return shared


def attend_cuda(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    slots: Tensor,
    counts: Tensor,
    *,
    scale: float | None = None,
    shared: int | None = None,
    out: Partial | None = None,
) -> Partial:
    """Attention of each query over its localized slots, reading the cache in place.

    Shapes and dtypes are those of :func:`silkern.attend_mlx`. ``keys`` and ``values`` may be
    views whose rows lie apart, such as ``cache.transpose(0, 1)`` of a cache that stores heads
    before tokens. The result has one part per strand; :func:`fold_cuda` reduces them to one
    before they are sent. ``shared`` is how many heads that read the same keys, 1, 2, 4 or 8, a
    program reduces at once if it can, and never changes a result.
    """
    torch = _load_torch()
    floats = (torch.float32, torch.bfloat16, torch.float16)
    batch, heads, key_dim = _tensor(torch, "queries", queries, (None, None, None), floats)
    size, groups, _ = _tensor(torch, "keys", keys, (None, None, key_dim), floats, view=True)
    *_, value_dim = _tensor(torch, "values", values, (size, groups, None), (keys.dtype,), view=True)
    _, width = _tensor(torch, "slots", slots, (batch, None), (torch.int32,))
    if isinstance(counts, torch.Tensor) and counts.ndim == 1:  # Localized without strands.
        counts = counts[:, None]
    _, segments = _tensor(torch, "counts", counts, (batch, None), (torch.int32,))
    check_attention(
        heads=heads, groups=groups, key_dim=key_dim, value_dim=value_dim, segments=segments)
    inputs = (queries, keys, values, slots, counts)
    partial = _buffers(
        torch, out, queries, inputs, values=(segments, batch, heads, value_dim),
        weight=(segments, batch, heads), peak=(segments, batch, heads))
    device, members = _same_device((*inputs, *partial)), heads // groups
    channels, run = triton.next_power_of_2(value_dim), key_dim // LANES
    warps = min(max(channels // 128, 1), 4)  # The values of eight tokens then fill 32 registers.
    if shared is None:
        shared = _heads_at_once(
            members, batch * groups * segments * warps,
            _BUSY * torch.cuda.get_device_properties(device).multi_processor_count)
    elif integer("shared", shared) not in (1, 2, 4, 8):
        raise SilkernError("shared must be 1, 2, 4 or 8")
    shared = min(shared, triton.next_power_of_2(members))
    blocks = groups * triton.cdiv(members, shared)
    with torch.cuda.device(device):
        _attend[(batch, blocks, segments)](
            *inputs, *partial, width, heads, groups, segments, *keys.stride()[:2],
            *values.stride()[:2], float(key_dim**-0.5 if scale is None else scale), 1.0,
            KEY_DIM=key_dim, VALUE_DIM=value_dim, CHANNELS=channels, SHARED=shared,
            LOAD=min(run & -run, 8),  # The largest power of two that divides a lane's run.
            AHEAD=channels >= 256, num_warps=warps, **_EXACT)
    return Partial(*partial)


def _fold(
    partials: Partial | Sequence[Partial], out: Sequence | None, *, normalize: bool
) -> list:
    torch = _load_torch()
    partials = [partials] if isinstance(partials, Partial) else partials
    shapes = {tuple(partial.values.shape) for partial in partials}
    if len(shapes) != 1:
        raise SilkernError("partials must have one shape")
    parts, batch, heads, dim = shapes.pop()
    leaves, items = parts * len(partials), batch * heads
    if leaves & (leaves - 1):
        raise SilkernError("partials must be a power of two of ranks with equal parts each")
    # Part p of rank r is leaf p * ranks + r, which keeps every rank's strands in one subtree.
    fields = [
        field[0] if len(field) == 1 else torch.stack(field, dim=1).flatten(0, 1)
        for field in zip(*partials, strict=True)
    ]
    for name, field, shape in zip(
        Partial._fields, fields, ((leaves, batch, heads, dim), *[(leaves, batch, heads)] * 2),
        strict=True,
    ):
        _tensor(torch, name, field, shape, (torch.float32,))
    lead = () if normalize else (1,)
    names = {"output": (batch, heads, dim)} if normalize else {
        "values": (*lead, batch, heads, dim), "weight": (*lead, batch, heads),
        "peak": (*lead, batch, heads)}
    result = _buffers(torch, out, fields[0], fields, **names)
    targets = result if len(result) == 3 else [result[0], *fields[1:]]
    with torch.cuda.device(_same_device((*fields, *result))):
        _combine[(items,)](
            *fields, *targets, items, DIM=dim, CHANNELS=triton.next_power_of_2(dim),
            LEAVES=leaves, LEVELS=leaves.bit_length() - 1, NORMALIZE=normalize, num_warps=4,
            **_EXACT)
    return result


def fold_cuda(partial: Partial, *, out: Partial | None = None) -> Partial:
    """Fold a rank's own parts into one, so that it sends a single partial result."""
    return Partial(*_fold(partial, out, normalize=False))


def combine_cuda(partials: Partial | Sequence[Partial], *, out: Tensor | None = None) -> Tensor:
    """The attention output ``(batch, heads, value_dim)`` from one partial per rank, in rank order.

    Folded partials that were gathered into one, ranks first, are passed as that one. Only
    this form allocates nothing.
    """
    return _fold(partials, None if out is None else [out], normalize=True)[0]

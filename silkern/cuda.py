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
from silkern.geometry import MAX_ROW_WIDTH, Geometry, integer, one_of
from silkern.reference import CHAINS, LANES, Partial, check_attention

if TYPE_CHECKING:
    from torch import Tensor

#: Up to this many strands, of all rows together, each get a program of their own.
FEW_PROGRAMS = 32
#: Up to this many rows, or wide rows, leave a GPU half empty. It is faster if several programs share one.
FEW_ROWS, FEW_WIDE_ROWS = 16, 4
#: Widest row localized in one launch, and widest one if rows are few and have at least so many strands.
#: Wider rows, or an explicit ``tile_size``, take three.
ROW_PROGRAM, SHARED_ROW_PROGRAM, WIDE_ROW_STRANDS = 4096, 8192, 16
TILE_SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
DEFAULT_TILE = 1024
#: Chains one program reduces at most.
_MAX_LEAVES = 8
#: So many warps have to wait for each SM before a program of the fixed operations takes more work.
_BUSY = 20
#: So many programs has each SM to have before one of them takes four, or two, chains to tensor cores.
_BUSY_CORES = {4: 4.5, 2: 1.0}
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
    def _localize_strand(req_ids, table, tokens, slots, counts, width, requests, blocks, rank,
                         COLUMNS: tl.constexpr, BLOCK_SIZE: tl.constexpr, RANKS: tl.constexpr,
                         INTERLEAVE: tl.constexpr, SEGMENTS: tl.constexpr, SPLIT: tl.constexpr):
        """Every program places the survivors of one segment, behind those of the segments before it."""
        row, turn = tl.program_id(0).to(tl.int64), tl.program_id(1)
        column = tl.arange(0, COLUMNS)
        inside = column < width
        slot, segment, valid = _map(
            tokens + row * width, table, tl.load(req_ids + row), column, inside, requests, blocks,
            rank, BLOCK_SIZE, RANKS, INTERLEAVE, SEGMENTS, SPLIT)
        here = valid & (segment == turn)
        kept = tl.sum(tl.where(valid & (segment < turn), 1, 0), axis=0)
        running = tl.cumsum(tl.where(here, 1, 0), axis=0)
        total = tl.max(running, axis=0)
        tl.store(counts + row * SEGMENTS + turn, total)
        tl.store(slots + row * width + kept + running - 1, slot, mask=here)
        last = turn == SEGMENTS - 1  # The last program knows where the survivors end.
        tl.store(slots + row * width + column, -1, mask=inside & (column >= kept + total) & last)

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
    def _split(x):
        """silkern.float32.split, operation for operation: exp(x) = p * 2**n."""
        n = tl.fma(x, 1.44269504, 12582912.0) - 12582912.0
        r = tl.fma(n, -1.42860677e-6, tl.fma(n, -0.693145751953125, x))
        p = tl.fma(0.0013814538, r, 0.008368745)
        p = tl.fma(p, r, 0.04166839)
        p = tl.fma(p, r, 0.16666521)
        p = tl.fma(p, r, 0.49999994)
        p = tl.fma(p, r, 1.0)
        p = tl.fma(p, r, 1.0)
        return p, n

    @triton.jit
    def _power_of_two(n):
        """silkern.float32.power_of_two: 2**n for an integer n <= 0, and zero from 2**-58 down.

        Next to this constant, the last bits of a float are an integer: here the exponent of 2**n.
        """
        power = ((n + 12583039.0).to(tl.int32, bitcast=True) << 23).to(tl.float32, bitcast=True)
        return tl.where(n > -58.0, power, 0.0)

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
    def _merge(values, weight, peak, more_values, more_weight, more_peak):
        """Two partial results as one: the one with the smaller peak is scaled onto the other."""
        first = peak >= more_peak
        low, high = tl.where(first, more_peak, peak), tl.where(first, peak, more_peak)
        e = _power_of_two(low - high)
        values = _settle(tl.where(first[:, None], tl.fma(more_values, e[:, None], values),
                                  tl.fma(values, e[:, None], more_values)))
        weight = tl.where(first, tl.fma(more_weight, e, weight), tl.fma(weight, e, more_weight))
        return values, weight, high

    @triton.jit
    def _chain(query, keys, values, chosen, length, chain, key_step, value_step, scale, one,
               KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr, CHANNELS: tl.constexpr,
               SHARED: tl.constexpr, LOAD: tl.constexpr, AHEAD: tl.constexpr):
        """One chain of a strand, eight tokens at a time, in SILKern's own arithmetic."""
        lane, member, channel = tl.arange(0, 32), tl.arange(0, 8), tl.arange(0, CHANNELS)
        RUN: tl.constexpr = KEY_DIM // 32
        total = tl.zeros([SHARED, CHANNELS], dtype=tl.float32)
        weight = tl.zeros([SHARED], dtype=tl.float32)
        peak = tl.full([SHARED], float("-inf"), tl.float32)
        for base in range(8 * chain, length, 16):
            # Past the end a weight and its values are zero, so those tokens change nothing.
            inside = base + member < length
            slot = tl.load(chosen + base + member, mask=inside, other=0).to(tl.int64)
            key, value = keys + slot * key_step, values + slot * value_step
            used = inside[None, :] & (channel[:, None] < VALUE_DIM)
            if AHEAD:  # Long values travel while the logits are computed. Short ones would fill registers.
                rows = tl.load(value[None, :] + channel[:, None], mask=used, other=0.0)
            sums = tl.zeros([SHARED, 8, 32], dtype=tl.float32)
            for first in tl.static_range(0, RUN, LOAD):
                at = lane[:, None] * RUN + first + tl.arange(0, LOAD)[None, :]
                q = tl.load(query[:, None, None] + at[None, :, :]).to(tl.float32) * scale
                k = tl.load(key[:, None, None] + at[None, :, :], mask=inside[:, None, None], other=0.0)
                sums = _dot(sums, q, k.to(tl.float32))
            near, power = _split(_fold_lanes(sums, one))
            power = tl.where(inside[None, :], power, float("-inf"))
            top = tl.maximum(peak, tl.max(power, axis=1))
            share, rescale = near * _power_of_two(power - top[:, None]), _power_of_two(peak - top)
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
        return total, weight, peak

    @triton.jit
    def _product_chain(query, keys, values, chosen, length, chain, key_step, value_step, scale, one,
                       KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr, CHANNELS: tl.constexpr,
                       SHARED: tl.constexpr, KEYS: tl.constexpr):
        """One chain of a strand, sixteen tokens at a time, from matrix products on tensor cores.

        Only the sum of the weights needs an order that does not follow the number of threads.
        """
        member, part, channel = tl.arange(0, 16), tl.arange(0, KEYS), tl.arange(0, CHANNELS)
        q = tl.load(query[:, None] + part[None, :], mask=part[None, :] < KEY_DIM, other=0.0)
        total = tl.zeros([SHARED, CHANNELS], dtype=tl.float32)
        weight = tl.zeros([SHARED], dtype=tl.float32)
        peak = tl.full([SHARED], float("-inf"), tl.float32)
        for base in tl.range(16 * chain, length, 32, num_stages=2):
            inside = base + member < length
            slot = tl.load(chosen + base + member, mask=inside, other=0).to(tl.int64)
            k = tl.load((keys + slot * key_step)[None, :] + part[:, None],
                        mask=inside[None, :] & (part[:, None] < KEY_DIM), other=0.0)
            v = tl.load((values + slot * value_step)[:, None] + channel[None, :],
                        mask=inside[:, None] & (channel[None, :] < VALUE_DIM), other=0.0)
            logits = tl.where(inside[None, :], tl.dot(q.to(k.dtype), k) * scale, float("-inf"))
            top = tl.maximum(peak, tl.math.ceil(tl.max(logits, axis=1) * 1.44269504))
            share = tl.exp(tl.fma(top[:, None], -0.693147181, logits))
            rescale = _power_of_two(peak - top)
            total = tl.dot(share.to(v.dtype), v, acc=total * rescale[:, None])
            added = tl.reshape(_fold_lanes(tl.reshape(share, (SHARED, 1, 16)), one), (SHARED,))
            weight = tl.fma(weight, rescale, added)
            peak = top
        return total, weight, peak

    @triton.jit
    def _subtree(first, gap, query, keys, values, chosen, lengths, segments, key_step, value_step,
                 scale, one, KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr, CHANNELS: tl.constexpr,
                 SHARED: tl.constexpr, LOAD: tl.constexpr, AHEAD: tl.constexpr, KEYS: tl.constexpr,
                 LEAVES: tl.constexpr, STEP: tl.constexpr):
        """The chains ``first``, ``first + STEP * gap`` and so on, ``LEAVES`` of them, folded in half.

        Of the two chains of every segment, all first ones are counted before all second ones.
        """
        if LEAVES == 1:
            segment, index = first % segments, tl.arange(0, 32)
            start = tl.sum(tl.where(index < segment, lengths, 0), axis=0)
            length = tl.sum(tl.where(index == segment, lengths, 0), axis=0)
            if KEYS == 0:
                total, weight, peak = _chain(
                    query, keys, values, chosen + start, length, first // segments, key_step, value_step,
                    scale, one, KEY_DIM, VALUE_DIM, CHANNELS, SHARED, LOAD, AHEAD)
            else:
                total, weight, peak = _product_chain(
                    query, keys, values, chosen + start, length, first // segments, key_step, value_step,
                    scale, one, KEY_DIM, VALUE_DIM, CHANNELS, SHARED, KEYS)
        else:
            HALF: tl.constexpr = LEAVES // 2
            a, wa, pa = _subtree(
                first, gap, query, keys, values, chosen, lengths, segments, key_step, value_step, scale,
                one, KEY_DIM, VALUE_DIM, CHANNELS, SHARED, LOAD, AHEAD, KEYS, HALF, 2 * STEP)
            b, wb, pb = _subtree(
                first + STEP * gap, gap, query, keys, values, chosen, lengths, segments, key_step,
                value_step, scale, one, KEY_DIM, VALUE_DIM, CHANNELS, SHARED, LOAD, AHEAD, KEYS, HALF,
                2 * STEP)
            total, weight, peak = _merge(a, wa, pa, b, wb, pb)
        return total, weight, peak

    @triton.jit(do_not_specialize=["segments"])
    def _attend(queries, keys, values, slots, counts, out_values, out_weight, out_peak,
                width, heads, groups, segments, key_step, key_gap, value_step, value_gap, scale, one,
                KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr, CHANNELS: tl.constexpr,
                SHARED: tl.constexpr, LOAD: tl.constexpr, AHEAD: tl.constexpr, KEYS: tl.constexpr,
                LEAVES: tl.constexpr):
        """One program reduces one part for ``SHARED`` heads that read the same cache rows.

        A part is a subtree over ``LEAVES`` chains. Slots of the cache lie a ``step`` apart, and the
        groups of a slot a ``gap``.
        """
        row, part = tl.program_id(0).to(tl.int64), tl.program_id(2)
        # A group's heads come SHARED at a time. If they do not come out even, the last one
        # is computed more than once.
        members = heads // groups
        blocks = (members + SHARED - 1) // SHARED
        group, turn = tl.program_id(1) // blocks, tl.program_id(1) % blocks
        head = group * members + tl.minimum(turn * SHARED + tl.arange(0, SHARED), members - 1)
        index, channel = tl.arange(0, 32), tl.arange(0, CHANNELS)
        lengths = tl.load(counts + row * segments + index, mask=index < segments, other=0)
        total, weight, peak = _subtree(
            part, 2 * segments // LEAVES, queries + (row * heads + head) * KEY_DIM,
            keys + group.to(tl.int64) * key_gap, values + group.to(tl.int64) * value_gap,
            slots + row * width, lengths, segments, key_step, value_step, scale, one, KEY_DIM, VALUE_DIM,
            CHANNELS, SHARED, LOAD, AHEAD, KEYS, LEAVES, 1)
        item = (part * tl.num_programs(0) + row) * heads + head
        tl.store(out_values + item[:, None] * VALUE_DIM + channel[None, :], total,
                 mask=channel[None, :] < VALUE_DIM)
        tl.store(out_weight + item, weight)
        tl.store(out_peak + item, peak)

    @triton.jit(do_not_specialize=["batch", "heads"])
    def _combine(values, weights, peaks, out_values, out_weight, out_peak, batch, heads,
                 DIM: tl.constexpr, CHANNELS: tl.constexpr, LEAVES: tl.constexpr,
                 LEVELS: tl.constexpr, NORMALIZE: tl.constexpr, RECEIVED: tl.constexpr,
                 SEND: tl.constexpr):
        """Fold all partial results of one head in half until one is left.

        In a message, the numbers of one head and query lie together, and heads come before queries.
        """
        item = tl.program_id(0).to(tl.int64)
        turned = item % heads * batch + item // heads
        leaf, channel = tl.arange(0, LEAVES), tl.arange(0, CHANNELS)
        at = leaf.to(tl.int64) * (batch * heads) + (turned if RECEIVED else item)
        STEP: tl.constexpr = DIM + 2 if RECEIVED else DIM
        NEXT: tl.constexpr = DIM + 2 if RECEIVED else 1
        total = tl.load(values + at[:, None] * STEP + channel[None, :],
                        mask=channel[None, :] < DIM, other=0.0)
        weight, peak = tl.load(weights + at * NEXT), tl.load(peaks + at * NEXT)
        for level in tl.static_range(LEVELS):
            a, b = tl.split(tl.permute(
                tl.reshape(total, (2, LEAVES >> (level + 1), CHANNELS)), (1, 2, 0)))
            wa, wb = tl.split(tl.permute(
                tl.reshape(weight, (2, LEAVES >> (level + 1))), (1, 0)))
            pa, pb = tl.split(tl.permute(tl.reshape(peak, (2, LEAVES >> (level + 1))), (1, 0)))
            total, weight, peak = _merge(a, wa, pa, b, wb, pb)
        total = tl.reshape(total, (CHANNELS,))
        weight, peak = tl.sum(weight, axis=0), tl.max(peak, axis=0)  # One element each.
        if NORMALIZE:
            safe = tl.where(weight == 0.0, 1.0, weight)
            total = tl.where(
                weight == 0.0, 0.0, tl.fdiv(_settle(total), safe, ieee_rounding=True))
        elif SEND:
            tl.store(out_weight + turned * (DIM + 2), weight)
            tl.store(out_peak + turned * (DIM + 2), peak)
        else:
            tl.store(out_weight + item, weight)
            tl.store(out_peak + item, peak)
        to = turned * (DIM + 2) if SEND else item * DIM
        tl.store(out_values + to + channel, total, mask=channel < DIM)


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
    program for each row. When rows are few, a program takes four strands of one, or a single strand,
    and rows with at least 16 strands may be 8192 wide. Other rows, or any row when ``tile_size`` is given,
    are counted, scanned and scattered in tiles of ``tile_size`` columns, 1024 by default. That needs a
    ``workspace``; see :func:`workspace_shape`. ``out`` and ``workspace`` are allocated when omitted.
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
        wide = width > ROW_PROGRAM
        few = batch <= (FEW_WIDE_ROWS if wide else FEW_ROWS)
        single = batch * segments <= FEW_PROGRAMS
        whole = tile_size is None and (
            not wide or (width <= SHARED_ROW_PROGRAM and few and segments >= WIDE_ROW_STRANDS))
        if whole and single:
            _localize_strand[(batch, segments)](
                req_ids, block_table, tokens, slots, counts, width, requests, blocks, geometry.dcp_rank,
                COLUMNS=triton.next_power_of_2(width), num_warps=16 if wide else 8, **constants)
            return slots, counts
        if whole:
            words = (segments + 3) // 4
            programs = words if few else 1
            _localize_rows[(batch, programs)](
                req_ids, block_table, tokens, slots, counts, width, requests, blocks, geometry.dcp_rank,
                COLUMNS=triton.next_power_of_2(width), WORDS=words // programs,
                num_warps=16 if wide else 8, **constants)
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


def _product_dtypes(torch: Any, device: Any = None) -> tuple:
    """The types that the tensor cores of a GPU can multiply and add up in float32."""
    recent = torch.cuda.get_device_capability(device) >= (8, 0)
    return (torch.float16, torch.bfloat16) if recent else (torch.float16,)


def _warps(channels: int, portable: bool) -> int:
    """Threads for the values: those of eight tokens then fill 32 registers of each."""
    return min(max(channels // 128, 1), 4) if portable else 4


def _divide(
    blocks: int, members: int, chains: int, warps: int, sms: int, *, portable: bool,
    parts: int | None,
) -> tuple[int, int]:
    """Into how many parts to divide a row, and how many heads to give to a program.

    A launch has ``blocks`` groups of ``members`` heads that read the same keys. The more work a
    program gets, the more of it is shared, but no SM should wait for work.
    """
    if not portable:  # Tensor cores multiply at least sixteen rows, so heads are repeated to fill up.
        if parts is None:
            most = blocks * math.ceil(members / 16) * chains / sms
            parts = chains // next(
                (n for n, enough in _BUSY_CORES.items() if n <= chains and most / n >= enough), 1)
        return parts, 16

    def busy(shared: int, parts: int) -> bool:
        return blocks * math.ceil(members / shared) * parts * warps >= _BUSY * sms

    if parts is None:
        parts = chains // CHAINS if busy(4, chains // CHAINS) else chains
    # More than eight heads would not fit in registers once they are wide. Of twelve, eight at a
    # time would compute the last one five times.
    many = busy(8, parts) and 2 * math.ceil(members / 4) > 3 * math.ceil(members / 8)
    return parts, min(8 if many else 4, 1 << (members - 1).bit_length())


def attend_cuda(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    slots: Tensor,
    counts: Tensor,
    *,
    scale: float | None = None,
    portable: bool = True,
    parts: int | None = None,
    shared: int | None = None,
    out: Partial | None = None,
) -> Partial:
    """Attention of each query over its localized slots, reading the cache in place.

    Shapes and dtypes are those of :func:`silkern.attend_mlx`. ``keys`` and ``values`` may be
    views whose rows lie apart, such as ``cache.transpose(0, 1)`` of a cache that stores heads
    before tokens.

    By default the result has the reference's bits, on every kind of GPU. ``portable=False`` is faster
    from Ampere on, if all ranks have GPUs of one kind: tensor cores compute matrix products of
    queries, keys, weights and values, for a cache in float16 or bfloat16. Queries and weights are
    rounded to the type of the cache. The output then has the same bits on every number of ranks, but
    not those of the reference.

    ``parts`` is how many subtrees to leave for :func:`combine_cuda`, each reduced by a program of
    its own, and ``shared`` how many heads that read the same keys, 1, 2, 4 or 8, a program takes at
    once if it can. On tensor cores it takes up to sixteen, whatever ``shared`` says. They divide the
    work and never change a result. By default they follow from the size of the launch, or ``parts``
    from the size of ``out``.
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
    if portable not in (True, False):  # None would silently give up the reference's bits.
        raise SilkernError("portable must be True or False")
    if not portable and keys.dtype not in _product_dtypes(torch, keys.device):
        raise SilkernError(
            "portable=False needs a cache in float16, or in bfloat16 from compute capability 8.0 on")
    if shared is not None:
        shared = one_of("shared", shared, (1, 2, 4, 8))
    members, chains = heads // groups, CHAINS * segments
    channels, run = triton.next_power_of_2(value_dim), key_dim // LANES
    warps = _warps(channels, portable)
    if parts is None and out is not None and len(out):  # An empty one is refused below.
        parts, *_ = _tensor(torch, "values", out[0], (None, batch, heads, value_dim), (torch.float32,))
    parts, together = _divide(
        batch * groups, members, chains, warps,
        torch.cuda.get_device_properties(queries.device).multi_processor_count,
        portable=portable, parts=None if parts is None else integer("parts", parts))
    least = max(1, chains // _MAX_LEAVES)
    if not least <= parts <= chains or parts & (parts - 1):
        raise SilkernError(f"parts, or those of out, must be a power of two from {least} to {chains}")
    if not portable or shared is None:
        shared = together
    else:
        shared = min(shared, triton.next_power_of_2(members))
    inputs = (queries, keys, values, slots, counts)
    partial = _buffers(
        torch, out, queries, inputs, values=(parts, batch, heads, value_dim),
        weight=(parts, batch, heads), peak=(parts, batch, heads))
    blocks = groups * triton.cdiv(members, shared)
    with torch.cuda.device(_same_device((*inputs, *partial))):
        _attend[(batch, blocks, parts)](
            *inputs, *partial, width, heads, groups, segments, *keys.stride()[:2],
            *values.stride()[:2], float(key_dim**-0.5 if scale is None else scale), 1.0,
            KEY_DIM=key_dim, VALUE_DIM=value_dim, CHANNELS=channels, SHARED=shared,
            LOAD=min(run & -run, 8),  # The largest power of two that divides a lane's run.
            AHEAD=channels >= 256, KEYS=0 if portable else triton.next_power_of_2(key_dim),
            LEAVES=chains // parts, num_warps=warps, **_EXACT)
    return Partial(*partial)


def _message(torch: Any, name: str, value: Tensor, shape: tuple) -> tuple[int, ...]:
    """Check partial results that travel as one tensor, and return their shape."""
    shape = _tensor(torch, name, value, shape, (torch.float32,))
    if shape[-1] < 3 or not shape[-1] % LANES:  # The latter are values without weight and peak.
        raise SilkernError(f"{name} must hold value_dim + 2 numbers for every head and query")
    return shape


def _fields(message: Tensor) -> list:
    return [message, message[..., -2:], message[..., -1:]]


def _fold(
    partials: Partial | Tensor | Sequence[Partial], out: Sequence | Tensor | None, *, normalize: bool
) -> list:
    torch = _load_torch()
    received = normalize and isinstance(partials, torch.Tensor)  # Only combine_cuda reads a message.
    if received:
        leaves, heads, batch, dim = _message(torch, "message", partials, (None,) * 4)
        dim, fields, inputs = dim - 2, _fields(partials), [partials]
    else:
        partials = [partials] if isinstance(partials, Partial) else partials
        shapes = {
            tuple(_tensor(torch, name, field, (None,) * ndim, (torch.float32,), view=True)
                  for name, field, ndim in zip(Partial._fields, partial, (4, 3, 3), strict=True))
            for partial in partials
        }
        if len(shapes) != 1:
            raise SilkernError("partials must have one shape")
        _same_device([field for partial in partials for field in partial])
        (parts, batch, heads, dim), *_ = shapes.pop()
        leaves = parts * len(partials)
        # Part p of rank r is leaf p * ranks + r, which keeps every rank's strands in one subtree.
        inputs = fields = [
            field[0] if len(field) == 1 else torch.stack(field, dim=1).flatten(0, 1)
            for field in zip(*partials, strict=True)
        ]
        for name, field, shape in zip(
            Partial._fields, fields, ((leaves, batch, heads, dim), *[(leaves, batch, heads)] * 2),
            strict=True,
        ):
            _tensor(torch, name, field, shape, (torch.float32,))
    if leaves & (leaves - 1):
        raise SilkernError("partials must be a power of two of ranks with equal parts each")
    if leaves == 1 and out is None and not normalize:  # Nothing is left to fold.
        return fields
    send = not normalize and isinstance(out, torch.Tensor)
    if send:
        result = _buffers(torch, [out], fields[0], inputs, message=(heads, batch, dim + 2))
        targets = _fields(result[0])
    else:
        lead = () if normalize else (1,)
        names = {"output": (batch, heads, dim)} if normalize else {
            "values": (*lead, batch, heads, dim), "weight": (*lead, batch, heads),
            "peak": (*lead, batch, heads)}
        result = _buffers(torch, out, fields[0], inputs, **names)
        targets = result if len(result) == 3 else [result[0], *fields[1:]]
    with torch.cuda.device(_same_device((*inputs, *result))):
        _combine[(batch * heads,)](
            *fields, *targets, batch, heads, DIM=dim, CHANNELS=triton.next_power_of_2(dim),
            LEAVES=leaves, LEVELS=leaves.bit_length() - 1, NORMALIZE=normalize, RECEIVED=received,
            SEND=send, num_warps=4, **_EXACT)
    return result


def fold_cuda(partial: Partial, *, out: Partial | Tensor | None = None) -> Partial | Tensor:
    """Fold a rank's own parts into one, so that it sends a single partial result.

    A partial result with one part is returned as it is, unless ``out`` asks for a copy.

    ``out`` may also be the message to send, one tensor of shape ``(heads, batch, value_dim + 2)``. It
    holds the values of a head and query, then its weight and its peak. Heads come first, so
    ``torch.distributed.all_to_all_single`` hands every rank its share of them.
    """
    folded = _fold(partial, out, normalize=False)
    return Partial(*folded) if len(folded) == 3 else folded[0]


def combine_cuda(
    partials: Partial | Tensor | Sequence[Partial], *, out: Tensor | None = None
) -> Tensor:
    """The attention output ``(batch, heads, value_dim)`` from one partial per rank, in rank order.

    Folded partials that were gathered into one, ranks first, are passed as that one. So are
    messages of :func:`fold_cuda`, as one tensor ``(ranks, heads, batch, value_dim + 2)``. Only these
    two forms allocate nothing.
    """
    return _fold(partials, None if out is None else [out], normalize=True)[0]

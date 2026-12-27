// Body of one kernel; MLX writes its signature. One threadgroup reduces the strands of
// one part, for one row and for SHARED heads that read the same keys and values.
// A SIMD group is a strand. A lane is a run of channels. K and V are read in place.
constexpr uint KEYS = KEY_DIM / 32, VALUES = VALUE_DIM / 32;
typedef conditional_t<LARGE, ulong, uint> Address;  // 32 bits are faster where they reach
const uint segments = counts_shape[1], heads = queries_shape[1], groups = keys_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint strand = simdgroup_index_in_threadgroup;
const uint strands = simdgroups_per_threadgroup, parts = threadgroups_per_grid.x;
const uint part = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.z;
// A group's heads come SHARED at a time. If they do not come out even, the last one is
// computed twice.
const uint members = heads / groups, blocks = (members + SHARED - 1) / SHARED;
const uint group = threadgroup_position_in_grid.y / blocks;
uint item[SHARED];
UNROLL for (uint h = 0; h < SHARED; ++h) {
    const uint turn = threadgroup_position_in_grid.y % blocks * SHARED + h;
    item[h] = row * heads + group * members + min(turn, members - 1);
}

const uint segment = strand * parts + part;
uint start = row * slots_shape[1];
for (uint i = 0; i < segment; ++i) start += counts[row * segments + i];
const uint length = counts[row * segments + segment];

float query[SHARED][KEYS], total[SHARED][VALUES], weight[SHARED], peak[SHARED];
UNROLL for (uint h = 0; h < SHARED; ++h) {
    UNROLL for (uint c = 0; c < KEYS; ++c) {
        query[h][c] = float(queries[(item[h] * 32 + lane) * KEYS + c]) * scale;
    }
    UNROLL for (uint c = 0; c < VALUES; ++c) total[h][c] = 0.0f;
    weight[h] = 0.0f;
    peak[h] = -INFINITY;
}

const uint member = lane / 4;  // the token of a chunk whose folded logit this lane ends up with
for (uint base = 0; base < length; base += 8) {
    // Past the end, repeat the last token with a weight of zero: no load waits for a condition.
    const uint own = uint(slots[start + min(base + lane % 8, length - 1)]);
    Address at[8];  // first element of the token's row in units of one lane's run
    UNROLL for (uint t = 0; t < 8; ++t) {
        at[t] = (Address(simd_shuffle(own, ushort(t))) * groups + group) * 32 + lane;
    }

    float sum[8][SHARED];
    UNROLL for (uint t = 0; t < 8; ++t) {
        float key[KEYS];
        load<KEYS>(keys + at[t] * KEYS, key);
        UNROLL for (uint h = 0; h < SHARED; ++h) {
            sum[t][h] = 0.0f;
            UNROLL for (uint c = 0; c < KEYS; ++c) sum[t][h] = fma(query[h][c], key[c], sum[t][h]);
        }
    }
    // Fold the 32 lane sums in half. While several tokens are left, a pair of lanes also
    // splits them between itself, so eight folds cost nine exchanges and not forty.
    UNROLL for (uint middle = 16, left = 4; middle > 0; middle /= 2, left /= 2) {
        const bool upper = lane & middle;
        UNROLL for (uint t = 0; t < max(left, 1u); ++t) UNROLL for (uint h = 0; h < SHARED; ++h) {
            const float a = sum[t][h], b = left ? sum[t + left][h] : a;
            sum[t][h] = (upper ? b : a) + simd_shuffle_xor(upper ? a : b, middle);
        }
    }

    float share[SHARED], rescale[SHARED], added[SHARED];
    UNROLL for (uint h = 0; h < SHARED; ++h) {
        const float logit = base + member < length ? sum[0][h] : -INFINITY;
        const float top = max(peak[h], simd_max(logit));
        share[h] = weight_of(logit - top);
        rescale[h] = weight_of(peak[h] - top);
        UNROLL for (uint c = 0; c < VALUES; ++c) total[h][c] = settle(total[h][c] * rescale[h]);
        peak[h] = top;
        added[h] = 0.0f;
    }
    float value[8][VALUES];
    UNROLL for (uint t = 0; t < 8; ++t) load<VALUES>(values + at[t] * VALUES, value[t]);
    UNROLL for (uint t = 0; t < 8; ++t) UNROLL for (uint h = 0; h < SHARED; ++h) {
        const float w = simd_shuffle(share[h], ushort(4 * t));
        added[h] += w;
        UNROLL for (uint c = 0; c < VALUES; ++c) total[h][c] = fma(w, value[t][c], total[h][c]);
    }
    UNROLL for (uint h = 0; h < SHARED; ++h) weight[h] = fma(weight[h], rescale[h], added[h]);
}

// Fold the strands in half. A lane keeps its channels, so strands meet lane by lane.
threadgroup float sent[MEETINGS][32][VALUES];
threadgroup float2 state[MEETINGS];
for (uint h = 0; h < SHARED; ++h) for (uint middle = strands / 2; middle > 0; middle /= 2) {
    if (strand >= middle && strand < 2 * middle) {
        UNROLL for (uint c = 0; c < VALUES; ++c) sent[strand - middle][lane][c] = total[h][c];
        if (lane == 0) state[strand - middle] = float2(weight[h], peak[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (strand < middle) {
        const Merge merge(peak[h], state[strand].y);
        UNROLL for (uint c = 0; c < VALUES; ++c) {
            total[h][c] = settle(merge(total[h][c], sent[strand][lane][c]));
        }
        weight[h] = merge(weight[h], state[strand].x);
        peak[h] = max(peak[h], state[strand].y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (strand == 0) UNROLL for (uint h = 0; h < SHARED; ++h) {
    const uint at = part * queries_shape[0] * heads + item[h];
    UNROLL for (uint c = 0; c < VALUES; ++c) out_values[(at * 32 + lane) * VALUES + c] = total[h][c];
    if (lane == 0) {
        out_weight[at] = weight[h];
        out_peak[at] = peak[h];
    }
}

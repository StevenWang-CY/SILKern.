// Body of one kernel; MLX writes its signature. One threadgroup reduces the strands of
// one part, for one row and for SHARED heads that read the same keys and values.
// A SIMD group is a strand. A lane is a run of channels. K and V are read in place.
constexpr uint KEYS = KEY_DIM / 32, VALUES = VALUE_DIM / 32;
const uint segments = counts_shape[1], heads = queries_shape[1], groups = keys_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint strand = simdgroup_index_in_threadgroup;
const uint strands = simdgroups_per_threadgroup, parts = threadgroups_per_grid.x;
const uint part = threadgroup_position_in_grid.x;
const uint head = threadgroup_position_in_grid.y * SHARED;
const uint row = threadgroup_position_in_grid.z;
const uint group = head / (heads / groups);

const uint segment = strand * parts + part;
uint start = row * slots_shape[1];
for (uint i = 0; i < segment; ++i) start += counts[row * segments + i];
const uint length = counts[row * segments + segment];

float query[SHARED][KEYS], total[SHARED][VALUES], weight[SHARED], peak[SHARED];
for (uint h = 0; h < SHARED; ++h) {
    for (uint c = 0; c < KEYS; ++c) {
        query[h][c] = float(queries[((row * heads + head + h) * 32 + lane) * KEYS + c]) * scale;
    }
    for (uint c = 0; c < VALUES; ++c) total[h][c] = 0.0f;
    weight[h] = 0.0f;
    peak[h] = -INFINITY;
}

const uint member = lane / 4;  // the token of a chunk whose folded logit this lane ends up with
for (uint base = 0; base < length; base += 8) {
    // Past the end, repeat the last token and mask it below: eight loads leave back to back.
    const uint own = uint(slots[start + min(base + lane % 8, length - 1)]);
    ulong at[8];  // first element of the token's row in units of one lane's run
    for (uint t = 0; t < 8; ++t) at[t] = (ulong(simd_shuffle(own, ushort(t))) * groups + group) * 32 + lane;

    float sum[8][SHARED];
    for (uint t = 0; t < 8; ++t) {
        float key[KEYS];
        load<KEYS>(keys + at[t] * KEYS, key);
        for (uint h = 0; h < SHARED; ++h) sum[t][h] = 0.0f;
        for (uint c = 0; c < KEYS; ++c) {
            for (uint h = 0; h < SHARED; ++h) sum[t][h] = fma(query[h][c], key[c], sum[t][h]);
        }
    }
    // Fold the 32 lane sums in half. While several tokens are left, a pair of lanes also
    // splits them between itself, so eight folds cost nine exchanges and not forty.
    for (uint middle = 16, left = 4; middle > 0; middle /= 2, left /= 2) {
        const bool upper = lane & middle;
        for (uint t = 0; t < max(left, 1u); ++t) for (uint h = 0; h < SHARED; ++h) {
            const float a = sum[t][h], b = left ? sum[t + left][h] : a;
            sum[t][h] = (upper ? b : a) + simd_shuffle_xor(upper ? a : b, middle);
        }
    }

    float share[SHARED], rescale[SHARED], added[SHARED];
    for (uint h = 0; h < SHARED; ++h) {
        const float logit = base + member < length ? sum[0][h] : -INFINITY;
        const float top = max(peak[h], simd_max(logit));
        share[h] = weight_of(logit - top);
        rescale[h] = weight_of(peak[h] - top);
        for (uint c = 0; c < VALUES; ++c) total[h][c] = settle(total[h][c] * rescale[h]);
        peak[h] = top;
        added[h] = 0.0f;
    }
    // Two rows of values are read at once. Past the end a weight is zero and so is its row.
    for (uint t = 0; t < 8 && base + t < length; t += 2) {
        float value[2][VALUES];
        for (uint i = 0; i < 2; ++i) load<VALUES>(values + at[t + i] * VALUES, value[i]);
        for (uint i = 0; i < 2; ++i) for (uint h = 0; h < SHARED; ++h) {
            const float w = simd_shuffle(share[h], ushort(4 * (t + i)));
            added[h] += w;
            for (uint c = 0; c < VALUES; ++c) {
                const float v = base + t + i < length ? value[i][c] : 0.0f;
                total[h][c] = fma(w, v, total[h][c]);
            }
        }
    }
    for (uint h = 0; h < SHARED; ++h) weight[h] = fma(weight[h], rescale[h], added[h]);
}

// Fold the strands in half. A lane keeps its channels, so strands meet lane by lane.
threadgroup float sent[MEETINGS][32][VALUES];
threadgroup float2 state[MEETINGS];
for (uint h = 0; h < SHARED; ++h) for (uint middle = strands / 2; middle > 0; middle /= 2) {
    if (strand >= middle && strand < 2 * middle) {
        for (uint c = 0; c < VALUES; ++c) sent[strand - middle][lane][c] = total[h][c];
        if (lane == 0) state[strand - middle] = float2(weight[h], peak[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (strand < middle) {
        const Merge merge(peak[h], state[strand].y);
        for (uint c = 0; c < VALUES; ++c) total[h][c] = settle(merge(total[h][c], sent[strand][lane][c]));
        weight[h] = merge(weight[h], state[strand].x);
        peak[h] = max(peak[h], state[strand].y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (strand == 0) for (uint h = 0; h < SHARED; ++h) {
    const uint item = (part * queries_shape[0] + row) * heads + head + h;
    for (uint c = 0; c < VALUES; ++c) out_values[(item * 32 + lane) * VALUES + c] = total[h][c];
    if (lane == 0) {
        out_weight[item] = weight[h];
        out_peak[item] = peak[h];
    }
}

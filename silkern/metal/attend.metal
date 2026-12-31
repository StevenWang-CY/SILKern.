// Body of one kernel; MLX writes its signature. One threadgroup reduces the strands of
// one part, for one row and for SHARED heads that read the same keys and values. The
// chunks of a strand go to its two chains in turn. A SIMD group reduces both chains, one
// after the other, or one of them. A lane is a run of channels. K and V are read in place.
// If the bits need not be PORTABLE, the GPU's own exponential weighs the tokens.
constexpr uint KEYS = KEY_DIM / 32, VALUES = VALUE_DIM / 32;
constexpr uint COPIES = 4 / SHARED;  // lanes that end up with the same logit
constexpr uint AHEAD = KEYS < 8 ? 1 : 8;  // keys to load before using the first: long ones travel together
typedef conditional_t<LARGE, ulong, uint> Address;  // 32 bits are faster where they reach
const uint segments = counts_shape[1], heads = queries_shape[1], groups = keys_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint unit = simdgroup_index_in_threadgroup, units = simdgroups_per_threadgroup;
const uint strands = units * CHAINS / 2, strand = unit % strands;
const uint parts = threadgroups_per_grid.x;
const uint part = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.z;
// A group's heads come SHARED at a time. If they do not come out even, the last one is
// computed more than once.
const uint members = heads / groups, blocks = (members + SHARED - 1) / SHARED;
const uint group = threadgroup_position_in_grid.y / blocks;
const uint turn = threadgroup_position_in_grid.y % blocks;
#define ITEM(h) (row * heads + group * members + min(turn * SHARED + (h), members - 1))
// Where the keys or values of a token of this chunk begin for this lane, in runs of channels.
#define RUN(t) ((Address(simd_shuffle(own, ushort(t))) * groups + group) * 32 + lane)

const uint segment = strand * parts + part;
const uint count = lane < segments ? uint(counts[row * segments + lane]) : 0;
const uint start = row * slots_shape[1] + simd_sum(lane < segment ? count : 0);
const uint length = simd_shuffle(count, ushort(segment));

// Of every chunk of eight tokens, this lane ends up with the logit of one token and one head.
// Its registers hold the tokens and heads by their distance (exclusive or) from these two, so
// two lanes that meet always swap the same registers.
const uint token = lane / 4, member = lane % 4 / COPIES;
float query[SHARED][KEYS];
UNROLL for (uint h = 0; h < SHARED; ++h) {
    const device auto* from = queries + (ITEM(h ^ member) * 32 + lane) * KEYS;
    UNROLL for (uint c = 0; c < KEYS; ++c) query[h][c] = float(from[c]) * scale;
}
float total[SHARED][VALUES], weight[SHARED], largest[SHARED];
float first_total[SHARED][VALUES], first_weight[SHARED], first_largest[SHARED];
for (uint pass = 0; pass < CHAINS; ++pass) {
    const uint chain = CHAINS == 2 ? pass : unit / strands;
    UNROLL for (uint h = 0; h < SHARED; ++h) {
        UNROLL for (uint c = 0; c < VALUES; ++c) total[h][c] = 0.0f;
        weight[h] = 0.0f;
    }
    float peak = -INFINITY;
    for (uint base = 8 * chain; base < length; base += 16) {
        // Past the end, repeat the last token with a weight of zero: no load waits for a condition.
        const uint own = uint(slots[start + min(base + lane % 8, length - 1)]);
        float sum[8][SHARED];
        UNROLL for (uint first = 0; first < 8; first += AHEAD) {
            float key[AHEAD][KEYS];
            UNROLL for (uint i = 0; i < AHEAD; ++i) {
                load<KEYS>(keys + RUN((first + i) ^ token) * KEYS, key[i]);
            }
            UNROLL for (uint i = 0; i < AHEAD; ++i) UNROLL for (uint h = 0; h < SHARED; ++h) {
                float x = 0.0f;
                UNROLL for (uint c = 0; c < KEYS; ++c) x = fma(query[h][c], key[i][c], x);
                sum[first + i][h] = x;
            }
        }
        // Fold the 32 lane sums in half. Lanes that meet split the tokens and then the heads
        // between themselves, so 32 folds cost 31 exchanges and not 160.
        UNROLL for (uint h = 0; h < SHARED; ++h) {
            UNROLL for (uint t = 0; t < 4; ++t) sum[t][h] += simd_shuffle_xor(sum[t + 4][h], 16);
            UNROLL for (uint t = 0; t < 2; ++t) sum[t][h] += simd_shuffle_xor(sum[t + 2][h], 8);
            sum[0][h] += simd_shuffle_xor(sum[1][h], 4);
        }
        UNROLL for (uint h = 0; h < max(SHARED / 2, 1); ++h) {
            sum[0][h] += simd_shuffle_xor(sum[0][h + SHARED / 2], 2);
        }
        sum[0][0] += simd_shuffle_xor(sum[0][SHARED / 4], 1);

        // The largest power of two so far. Repeating the last token does not change it.
        float mine = sum[0][0], near = 1.0f;
        if (PORTABLE) near = split(mine, mine);
        float top = mine;
        UNROLL for (uint far = 4; far < 32; far *= 2) top = max(top, simd_shuffle_xor(top, far));
        top = max(peak, PORTABLE ? top : ceil(top * LOG2_E));
        const float relative = PORTABLE ? near * power_of_two(mine - top) : fast::exp2(fma(mine, LOG2_E, -top));
        const float share = base + token < length ? relative : 0.0f;
        const float rescale = PORTABLE ? power_of_two(peak - top) : fast::exp2(peak - top);
        peak = top;
        float old[SHARED], added[SHARED];
        UNROLL for (uint h = 0; h < SHARED; ++h) {
            old[h] = simd_shuffle(rescale, ushort(h * COPIES));
            added[h] = 0.0f;
            UNROLL for (uint c = 0; c < VALUES; ++c) {
                const float x = total[h][c] * old[h];
                total[h][c] = PORTABLE ? settle(x) : x;
            }
        }
        float value[8][VALUES];
        UNROLL for (uint t = 0; t < 8; ++t) load<VALUES>(values + RUN(t) * VALUES, value[t]);
        UNROLL for (uint t = 0; t < 8; ++t) UNROLL for (uint h = 0; h < SHARED; ++h) {
            const float w = simd_shuffle(share, ushort(4 * t + h * COPIES));
            added[h] += w;
            UNROLL for (uint c = 0; c < VALUES; ++c) total[h][c] = fma(w, value[t][c], total[h][c]);
        }
        UNROLL for (uint h = 0; h < SHARED; ++h) weight[h] = fma(weight[h], old[h], added[h]);
    }

    UNROLL for (uint h = 0; h < SHARED; ++h) largest[h] = simd_shuffle(peak, ushort(h * COPIES));
    if (CHAINS == 2) UNROLL for (uint h = 0; h < SHARED; ++h) {
        if (pass == 0) {  // Keep the first chain until the second one is done.
            UNROLL for (uint c = 0; c < VALUES; ++c) first_total[h][c] = total[h][c];
            first_weight[h] = weight[h];
            first_largest[h] = largest[h];
        } else {
            const Merge merge(first_largest[h], largest[h]);
            UNROLL for (uint c = 0; c < VALUES; ++c) {
                total[h][c] = settle(merge(first_total[h][c], total[h][c]));
            }
            weight[h] = merge(first_weight[h], weight[h]);
            largest[h] = max(first_largest[h], largest[h]);
        }
    }
}

// Fold the units in half, chains before strands. A lane keeps its channels, so they meet lane by lane.
threadgroup float sent[MEETINGS][32][SHARED][VALUES];
threadgroup float2 state[MEETINGS][SHARED];
for (uint middle = units / 2; middle > 0; middle /= 2) {
    if (unit >= middle && unit < 2 * middle) UNROLL for (uint h = 0; h < SHARED; ++h) {
        UNROLL for (uint c = 0; c < VALUES; ++c) sent[unit - middle][lane][h][c] = total[h][c];
        if (lane == h) state[unit - middle][h] = float2(weight[h], largest[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (unit < middle) UNROLL for (uint h = 0; h < SHARED; ++h) {
        const float2 other = state[unit][h];
        const Merge merge(largest[h], other.y);
        UNROLL for (uint c = 0; c < VALUES; ++c) {
            total[h][c] = settle(merge(total[h][c], sent[unit][lane][h][c]));
        }
        weight[h] = merge(weight[h], other.x);
        largest[h] = max(largest[h], other.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (unit == 0) UNROLL for (uint h = 0; h < SHARED; ++h) {
    const uint at = part * queries_shape[0] * heads + ITEM(h);
    UNROLL for (uint c = 0; c < VALUES; ++c) out_values[(at * 32 + lane) * VALUES + c] = total[h][c];
    if (lane == 0) {
        out_weight[at] = weight[h];
        out_peak[at] = largest[h];
    }
}
#undef ITEM
#undef RUN

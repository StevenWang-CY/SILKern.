// Body of one kernel; MLX writes its signature. One threadgroup localizes one row. Each of its
// GROUPS SIMD groups owns 32 * KEPT consecutive columns, 32 at a time. Survivors move to
//   first[strand][SIMD group] + earlier survivors of that strand in the SIMD group,
// which depends on column order alone. No slot is ever reserved by whoever comes first.
#define BALLOT(x) uint(simd_vote::vote_t(simd_ballot(x)))  // one bit from every lane
constexpr uint RUNS = SEGMENTS / SPLIT;  // SPLIT strands share a run of INTERLEAVE tokens
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint thread_id = group * 32 + lane;
const uint width = tokens_shape[1];
const uint blocks = block_table_shape[1];
const uint request = uint(req_ids[row]);  // a negative id becomes too large
const bool routed = request < uint(block_table_shape[0]);

// A lane takes STEP tokens at a time, and no load waits for a condition, so the loads of a step
// overlap. A long row takes several steps, and the compiler must not find out how many there are,
// or it unrolls them.
constexpr uint KEPT = (ITEMS + STEP - 1) / STEP * STEP;
const uint end = KEPT > STEP ? min(KEPT, width) : STEP;  // which is always KEPT
uint segment[KEPT], place[KEPT];
int slot[KEPT];
// Lane s counts the survivors of segment s. One ballot for each bit tells every lane which lanes
// hold its own token's segment, and which hold the one it counts. Dropped tokens have a bit of
// their own.
uint counter = 0;
for (uint base = 0; base < end; base += STEP) {
    uint token[STEP], strand[STEP];
    UNROLL for (uint i = 0; i < STEP; ++i) {
        const uint column = (group * KEPT + base + i) * 32 + lane;
        const uint read = uint(tokens[row * width + min(column, width - 1)]);
        token[i] = column < width ? read : ~0u;
    }
    UNROLL for (uint i = 0; i < STEP; ++i) {
        const uint turn = token[i] / INTERLEAVE, period = turn / RANKS;
        const uint local = period * INTERLEAVE + token[i] % INTERLEAVE;
        const uint block = local / BLOCK_SIZE;
        const bool own = routed && token[i] <= INT_MAX && turn % RANKS == uint(rank) && block < blocks;
        const int physical = block_table[own ? request * blocks + block : 0];
        slot[base + i] = int(uint(physical) * BLOCK_SIZE + local % BLOCK_SIZE);  // may wrap if it is dropped
        strand[i] = own && physical >= 0 ? period % RUNS + token[i] % SPLIT * RUNS : SEGMENTS;
    }
    UNROLL for (uint i = 0; i < STEP; ++i) {
        uint same = ~0u, mine = ~0u;
        UNROLL for (uint bit = 1; bit <= SEGMENTS; bit *= 2) {
            const uint set = BALLOT((strand[i] & bit) != 0);
            same &= strand[i] & bit ? set : ~set;
            mine &= lane & bit ? set : ~set;
        }
        segment[base + i] = strand[i];
        place[base + i] =
            simd_shuffle(counter, ushort(strand[i] % 32)) + popcount(same & ((1u << lane) - 1));
        counter += popcount(mine);
    }
}
threadgroup uint counted[GROUPS][32];
counted[group][lane] = counter;
threadgroup_barrier(mem_flags::mem_threadgroup);

// Thread j now holds one count, of segment j / GROUPS in SIMD group j % GROUPS. A prefix sum in
// that order gives every (segment, SIMD group) pair its first destination.
threadgroup uint first[SEGMENTS * GROUPS + 1], partial[GROUPS];
const uint cells = SEGMENTS * GROUPS;
const uint count = thread_id < cells ? counted[thread_id % GROUPS][thread_id / GROUPS] : 0;
uint prefix = simd_prefix_exclusive_sum(count);
if (lane == 31) partial[group] = prefix + count;
threadgroup_barrier(mem_flags::mem_threadgroup);
prefix += simd_sum(lane < group ? partial[lane] : 0);
if (thread_id < cells) first[thread_id] = prefix;
if (thread_id == 32 * GROUPS - 1) first[cells] = prefix + count;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (thread_id < SEGMENTS) {
    const uint from = thread_id * GROUPS;
    counts[row * SEGMENTS + thread_id] = int(first[from + GROUPS] - first[from]);
}
const uint kept = first[cells];
for (uint base = 0; base < end; base += STEP) UNROLL for (uint i = base; i < base + STEP; ++i) {
    if (segment[i] < SEGMENTS) slots[row * width + first[segment[i] * GROUPS + group] + place[i]] = slot[i];
    const uint column = i * 32 * GROUPS + thread_id;
    if (column >= kept && column < width) slots[row * width + column] = -1;
}

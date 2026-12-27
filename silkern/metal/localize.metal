// Body of one kernel; MLX writes its signature. One threadgroup localizes one row:
// 256 threads own ITEMS consecutive columns each. Survivors move to
//   first[strand][SIMD group] + earlier survivors of that strand in the SIMD group,
// which depends on column order alone. No slot is ever reserved by whoever comes first.
constexpr uint WORDS = (SEGMENTS + 1) / 2;  // two 16-bit counters per word
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint thread_id = group * 32 + lane;
const uint block_size = geometry[0], ranks = geometry[1], rank = geometry[2], interleave = geometry[3];
const uint width = tokens_shape[1];
const uint blocks = block_table_shape[1];
const uint request = uint(req_ids[row]);  // a negative id becomes too large
const bool routed = request < uint(block_table_shape[0]);

int slot[ITEMS];
uint segment[ITEMS];
uint before[WORDS] = {0};
for (uint i = 0; i < ITEMS; ++i) {
    segment[i] = SEGMENTS;
    const uint column = thread_id * ITEMS + i;
    const uint token = column < width ? uint(tokens[row * width + column]) : ~0u;
    if (!routed || token > INT_MAX) continue;
    const uint period = token / interleave / ranks;
    const uint local = period * interleave + token % interleave;
    const uint block = local / block_size;
    if ((token / interleave) % ranks != rank || block >= blocks) continue;
    const int physical = block_table[request * blocks + block];
    if (physical < 0) continue;
    slot[i] = physical * int(block_size) + int(local % block_size);
    segment[i] = period % SEGMENTS;
    before[segment[i] / 2] += 1u << (16 * (segment[i] % 2));
}

threadgroup uint counted[8][WORDS];
for (uint w = 0; w < WORDS; ++w) {
    const uint own = before[w];
    before[w] = simd_prefix_exclusive_sum(own);
    if (lane == 31) counted[group][w] = before[w] + own;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Thread j now holds one count, of segment j / 8 in SIMD group j % 8. A prefix sum in
// that order gives every (segment, SIMD group) pair its first destination.
threadgroup uint first[SEGMENTS * 8 + 1], partial[8];
const uint s = thread_id / 8;
const uint count = s < SEGMENTS ? (counted[thread_id % 8][s / 2] >> (16 * (s % 2))) & 0xffff : 0;
uint prefix = simd_prefix_exclusive_sum(count);
if (lane == 31) partial[group] = prefix + count;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint g = 0; g < group; ++g) prefix += partial[g];
if (thread_id < SEGMENTS * 8) first[thread_id] = prefix;
if (thread_id == 255) first[SEGMENTS * 8] = prefix + count;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (thread_id < SEGMENTS) {
    counts[row * SEGMENTS + thread_id] = int(first[thread_id * 8 + 8] - first[thread_id * 8]);
}
for (uint i = 0; i < ITEMS; ++i) {
    if (segment[i] == SEGMENTS) continue;
    const uint w = segment[i] / 2, shift = 16 * (segment[i] % 2);
    slots[row * width + first[segment[i] * 8 + group] + ((before[w] >> shift) & 0xffff)] = slot[i];
    before[w] += 1u << shift;
}
for (uint column = thread_id; column < width; column += 256) {
    if (column >= first[SEGMENTS * 8]) slots[row * width + column] = -1;
}

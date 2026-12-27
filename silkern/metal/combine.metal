// Body of one kernel; MLX writes its signature. One thread folds one channel of one head
// over all LEAVES; NORMALIZE divides the result by its weight.
const uint channel = thread_position_in_grid.x;
const uint item = thread_position_in_grid.y;
const uint items = weights_shape[1], channels = values_shape[2];
float total[LEAVES], weight[LEAVES], peak[LEAVES];
for (uint i = 0; i < LEAVES; ++i) {
    total[i] = values[(i * items + item) * channels + channel];
    weight[i] = weights[i * items + item];
    peak[i] = peaks[i * items + item];
}
for (uint middle = LEAVES / 2; middle > 0; middle /= 2) for (uint i = 0; i < middle; ++i) {
    const Merge merge(peak[i], peak[i + middle]);
    total[i] = settle(merge(total[i], total[i + middle]));
    weight[i] = merge(weight[i], weight[i + middle]);
    peak[i] = max(peak[i], peak[i + middle]);
}
out_values[item * channels + channel] =
    !NORMALIZE ? total[0] : weight[0] == 0.0f ? 0.0f : settle(total[0]) / weight[0];
if (channel == 0) {
    out_weight[item] = weight[0];
    out_peak[item] = peak[0];
}

// The arithmetic of silkern/float32.py: no operation may be reordered or approximated,
// and every multiply-add is written as an fma, so there is nothing left to fuse.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Small arrays live in registers only if every index is known when the kernel is compiled.
#define UNROLL _Pragma("clang loop unroll(full)")

// x, or zero below 2^-100: this GPU flushes subnormal numbers, so none may arise.
inline float settle(float x) { return fabs(x) < 7.88860905e-31f ? 0.0f : x; }

// exp(x) for x <= 0; zero from exp(-40) down, exactly 1 at 0, and NaN for NaN.
inline float weight_of(float x) {
    if (x <= -40.0f || isnan(x)) return isnan(x) ? x : 0.0f;
    const float n = fma(x, 1.44269504f, 12582912.0f) - 12582912.0f;  // nearest integer
    const float r = fma(n, -1.42860677e-6f, fma(n, -0.693145751953125f, x));
    float p = 0.0013814538f;
    p = fma(p, r, 0.008368745f);
    p = fma(p, r, 0.04166839f);
    p = fma(p, r, 0.16666521f);
    p = fma(p, r, 0.49999994f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    return as_type<float>(as_type<int>(p) + (int(n) << 23));
}

// Merging two partial results scales the one with the smaller peak onto the other.
struct Merge {
    bool first;
    float scale;
    Merge(float a, float b) : first(a >= b) {
        const float low = first ? b : a, high = first ? a : b;
        scale = low == -INFINITY ? 0.0f : weight_of(low - high);
    }
    float operator()(float a, float b) const { return first ? fma(b, scale, a) : fma(a, scale, b); }
};

// One lane's run of W channels, in the widest loads that fit it.
template <uint W, typename T> inline void load(const device T* from, thread float* to) {
    constexpr uint N = W % 4 == 0 ? 4 : W % 2 == 0 ? 2 : 1;
    UNROLL for (uint i = 0; i < W; i += N) {
        if (N == 1) { to[i] = float(from[i]); continue; }
        const vec<T, N == 1 ? 2 : N> x = *(const device packed_vec<T, N == 1 ? 2 : N>*)(from + i);
        UNROLL for (uint j = 0; j < N; ++j) to[i + j] = float(x[j]);
    }
}

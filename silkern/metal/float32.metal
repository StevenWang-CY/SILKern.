// The arithmetic of silkern/float32.py: no operation may be reordered or approximated. Every
// multiply-add is written as an fma, or its product is exact, so there is nothing left to fuse.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Small arrays live in registers only if every index is known when the kernel is compiled.
#define UNROLL _Pragma("clang loop unroll(full)")

// x, or zero below 2^-100: this GPU flushes subnormal numbers, so none may arise.
inline float settle(float x) { return fabs(x) < 7.88860905e-31f ? 0.0f : x; }

constant float LOG2_E = 1.44269504f;

// exp(x) = p * 2^n: returns p, which lies between 0.68 and 1.46, and sets the integer n.
inline float split(float x, thread float& n) {
    n = fma(x, LOG2_E, 12582912.0f) - 12582912.0f;
    const float r = fma(n, -1.42860677e-6f, fma(n, -0.693145751953125f, x));
    float p = 0.0013814538f;
    p = fma(p, r, 0.008368745f);
    p = fma(p, r, 0.04166839f);
    p = fma(p, r, 0.16666521f);
    p = fma(p, r, 0.49999994f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    return p;
}

// 2^n for an integer n <= 0, and zero from 2^-58 down. Next to this constant, the last bits of a
// float are an integer: here the exponent of 2^n, which only has to move into its place.
inline float power_of_two(float n) {
    return n > -58.0f ? as_type<float>(as_type<uint>(n + 12583039.0f) << 23) : 0.0f;
}

// Merging two partial results scales the one with the smaller peak onto the other.
struct Merge {
    bool first;
    float scale;
    Merge(float a, float b) : first(a >= b), scale(power_of_two(first ? b - a : a - b)) {}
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

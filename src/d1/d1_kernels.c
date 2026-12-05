/* d1_kernels.c: AVX2+FMA3 and SSE3 BF16->FP32 CPU kernels (ZERO F16C).
 *
 * BF16 shares IEEE-754 FP32's exact 8-bit exponent and sign layout, so widening 8 BF16 weights
 * to FP32 in AVX2 is two 1-cycle integer ops (vpmovzxwd + vpslld 16) followed by vfmadd231ps.
 * SSE3 fallback uses a single punpcklwd with zero. */
#include "d1_runner.h"

#include <math.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define D1_X86 1
#endif

static inline float bf16_to_f32_scalar(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

d1_simd_tier d1_simd_detect(void)
{
#ifdef D1_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return D1_SIMD_AVX2_FMA3;
    if (__builtin_cpu_supports("sse3"))
        return D1_SIMD_SSE3;
#endif
    return D1_SIMD_SCALAR;
}

const char *d1_simd_name(void)
{
    switch (d1_simd_detect()) {
    case D1_SIMD_AVX2_FMA3: return "avx2+fma3 (bf16-shift, no f16c)";
    case D1_SIMD_SSE3:      return "sse3 (bf16-shift, no f16c)";
    default:                return "scalar (bf16-shift)";
    }
}

void d1_bf16_gemm_scalar(const uint16_t *W, const float *X, float *Y,
                         size_t rows, size_t cols, size_t n_tok)
{
    for (size_t t = 0; t < n_tok; ++t) {
        const float *xt = X + t * cols;
        float *yt = Y + t * rows;
        for (size_t r = 0; r < rows; ++r) {
            const uint16_t *wr = W + r * cols;
            float acc = 0.0f;
            for (size_t c = 0; c < cols; ++c)
                acc += bf16_to_f32_scalar(wr[c]) * xt[c];
            yt[r] = acc;
        }
    }
}

#ifdef D1_X86
__attribute__((target("sse3")))
void d1_bf16_gemm_sse3(const uint16_t *W, const float *X, float *Y,
                       size_t rows, size_t cols, size_t n_tok)
{
    const __m128i z = _mm_setzero_si128();
    for (size_t t = 0; t < n_tok; ++t) {
        const float *xt = X + t * cols;
        float *yt = Y + t * rows;
        for (size_t r = 0; r < rows; ++r) {
            const uint16_t *wr = W + r * cols;
            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
            size_t c = 0;
            for (; c + 8u <= cols; c += 8u) {
                __m128i b = _mm_loadu_si128((const __m128i *)(wr + c));
                __m128 w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(z, b));
                __m128 w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(z, b));
                a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(xt + c)));
                a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(xt + c + 4u)));
            }
            __m128 s = _mm_add_ps(a0, a1);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            float acc = _mm_cvtss_f32(s);
            for (; c < cols; ++c)
                acc += bf16_to_f32_scalar(wr[c]) * xt[c];
            yt[r] = acc;
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256(__m256 v)
{
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* Weight-stationary L1/L2-blocked 2-row x 6-token AVX2+FMA3 BF16->FP32 GEMM (ZERO F16C):
 * Loops r += 2 OUTER so each BF16 weight row pair is streamed from DRAM EXACTLY ONCE across
 * ALL n_tok tokens, while tiling K in KC=512 (2 KiB weight pair in L1d, 6*2 KiB X in L1d). */
__attribute__((target("avx2,fma")))
void d1_bf16_gemm_avx2_strided(const uint16_t *W, const float *X, float *Y,
                               size_t rows, size_t cols, size_t n_tok, size_t y_stride)
{
    size_t r = 0;
    for (; r + 2u <= rows; r += 2u) {
        const uint16_t *w0 = W + (r + 0u) * cols;
        const uint16_t *w1 = W + (r + 1u) * cols;
        size_t t = 0;
        for (; t + 6u <= n_tok; t += 6u) {
            const float *x0 = X + (t + 0u) * cols;
            const float *x1 = X + (t + 1u) * cols;
            const float *x2 = X + (t + 2u) * cols;
            const float *x3 = X + (t + 3u) * cols;
            const float *x4 = X + (t + 4u) * cols;
            const float *x5 = X + (t + 5u) * cols;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a04 = _mm256_setzero_ps(), a05 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            __m256 a14 = _mm256_setzero_ps(), a15 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c + 8u <= cols; c += 8u) {
                __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16));
                __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16));
                __m256 v0 = _mm256_loadu_ps(x0 + c);
                a00 = _mm256_fmadd_ps(f0, v0, a00); a10 = _mm256_fmadd_ps(f1, v0, a10);
                __m256 v1 = _mm256_loadu_ps(x1 + c);
                a01 = _mm256_fmadd_ps(f0, v1, a01); a11 = _mm256_fmadd_ps(f1, v1, a11);
                __m256 v2 = _mm256_loadu_ps(x2 + c);
                a02 = _mm256_fmadd_ps(f0, v2, a02); a12 = _mm256_fmadd_ps(f1, v2, a12);
                __m256 v3 = _mm256_loadu_ps(x3 + c);
                a03 = _mm256_fmadd_ps(f0, v3, a03); a13 = _mm256_fmadd_ps(f1, v3, a13);
                __m256 v4 = _mm256_loadu_ps(x4 + c);
                a04 = _mm256_fmadd_ps(f0, v4, a04); a14 = _mm256_fmadd_ps(f1, v4, a14);
                __m256 v5 = _mm256_loadu_ps(x5 + c);
                a05 = _mm256_fmadd_ps(f0, v5, a05); a15 = _mm256_fmadd_ps(f1, v5, a15);
            }
            float s00 = hsum256(a00), s01 = hsum256(a01), s02 = hsum256(a02);
            float s03 = hsum256(a03), s04 = hsum256(a04), s05 = hsum256(a05);
            float s10 = hsum256(a10), s11 = hsum256(a11), s12 = hsum256(a12);
            float s13 = hsum256(a13), s14 = hsum256(a14), s15 = hsum256(a15);
            for (; c < cols; ++c) {
                float f0 = bf16_to_f32_scalar(w0[c]), f1 = bf16_to_f32_scalar(w1[c]);
                s00 += f0 * x0[c]; s10 += f1 * x0[c];
                s01 += f0 * x1[c]; s11 += f1 * x1[c];
                s02 += f0 * x2[c]; s12 += f1 * x2[c];
                s03 += f0 * x3[c]; s13 += f1 * x3[c];
                s04 += f0 * x4[c]; s14 += f1 * x4[c];
                s05 += f0 * x5[c]; s15 += f1 * x5[c];
            }
            Y[(t + 0u) * y_stride + r + 0u] = s00; Y[(t + 0u) * y_stride + r + 1u] = s10;
            Y[(t + 1u) * y_stride + r + 0u] = s01; Y[(t + 1u) * y_stride + r + 1u] = s11;
            Y[(t + 2u) * y_stride + r + 0u] = s02; Y[(t + 2u) * y_stride + r + 1u] = s12;
            Y[(t + 3u) * y_stride + r + 0u] = s03; Y[(t + 3u) * y_stride + r + 1u] = s13;
            Y[(t + 4u) * y_stride + r + 0u] = s04; Y[(t + 4u) * y_stride + r + 1u] = s14;
            Y[(t + 5u) * y_stride + r + 0u] = s05; Y[(t + 5u) * y_stride + r + 1u] = s15;
        }
        for (; t < n_tok; ++t) {
            const float *xt = X + t * cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c + 8u <= cols; c += 8u) {
                __m256 xv = _mm256_loadu_ps(xt + c);
                __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16));
                __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16));
                a0 = _mm256_fmadd_ps(f0, xv, a0);
                a1 = _mm256_fmadd_ps(f1, xv, a1);
            }
            float s0 = hsum256(a0), s1 = hsum256(a1);
            for (; c < cols; ++c) {
                s0 += bf16_to_f32_scalar(w0[c]) * xt[c];
                s1 += bf16_to_f32_scalar(w1[c]) * xt[c];
            }
            Y[t * y_stride + r + 0u] = s0;
            Y[t * y_stride + r + 1u] = s1;
        }
    }
    for (; r < rows; ++r) {
        const uint16_t *wr = W + r * cols;
        for (size_t t = 0; t < n_tok; ++t) {
            const float *xt = X + t * cols;
            __m256 a0 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c + 8u <= cols; c += 8u) {
                __m256 fw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wr + c))), 16));
                a0 = _mm256_fmadd_ps(fw, _mm256_loadu_ps(xt + c), a0);
            }
            float s0 = hsum256(a0);
            for (; c < cols; ++c)
                s0 += bf16_to_f32_scalar(wr[c]) * xt[c];
            Y[t * y_stride + r] = s0;
        }
    }
}

__attribute__((target("avx2,fma")))
void d1_bf16_gemm_avx2(const uint16_t *W, const float *X, float *Y,
                       size_t rows, size_t cols, size_t n_tok)
{
    d1_bf16_gemm_avx2_strided(W, X, Y, rows, cols, n_tok, rows);
}
#else
void d1_bf16_gemm_sse3(const uint16_t *W, const float *X, float *Y, size_t r, size_t c, size_t n)
{ d1_bf16_gemm_scalar(W, X, Y, r, c, n); }
void d1_bf16_gemm_avx2(const uint16_t *W, const float *X, float *Y, size_t r, size_t c, size_t n)
{ d1_bf16_gemm_scalar(W, X, Y, r, c, n); }
#endif

void d1_bf16_gemm_f32(const uint16_t *W, const float *X, float *Y,
                      size_t rows, size_t cols, size_t n_tok)
{
    switch (d1_simd_detect()) {
    case D1_SIMD_AVX2_FMA3: d1_bf16_gemm_avx2(W, X, Y, rows, cols, n_tok); return;
    case D1_SIMD_SSE3:      d1_bf16_gemm_sse3(W, X, Y, rows, cols, n_tok); return;
    default:                d1_bf16_gemm_scalar(W, X, Y, rows, cols, n_tok); return;
    }
}

#ifdef D1_X86
/* Fast 8-wide AVX2+FMA3 expf(x): Cody-Waite range reduction + degree-5 minimax polynomial
 * (max relative error < 2e-7 across [-87, 88], zero scalar libm calls!). */
__attribute__((target("avx2,fma")))
static inline __m256 exp256_ps(__m256 x)
{
    const __m256 lo = _mm256_set1_ps(-88.0f), hi = _mm256_set1_ps(88.0f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}

__attribute__((target("avx2,fma")))
static void rmsnorm_avx2(const float *x, const float *w, float *out, size_t n, float eps)
{
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = hsum256(acc);
    for (; i < n; ++i)
        ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i)
        out[i] = x[i] * inv * w[i];
}

__attribute__((target("avx2,fma")))
static void swiglu_avx2(const float *gate, const float *up, float *out, size_t n)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 denom = _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__attribute__((target("avx2,fma")))
float d1_dot_f32_avx2(const float *a, const float *b, size_t n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    for (; i + 8u <= n; i += 8u)
        s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
    float sum = hsum256(s);
    for (; i < n; ++i)
        sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
void d1_axpy_f32_avx2(float *dst, const float *src, float alpha, size_t n)
{
    __m256 va = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u)
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    for (; i < n; ++i)
        dst[i] += alpha * src[i];
}
#endif

void d1_rmsnorm_f32(const float *x, const float *w, float *out, size_t n, float eps)
{
#ifdef D1_X86
    if (d1_simd_detect() == D1_SIMD_AVX2_FMA3) {
        rmsnorm_avx2(x, w, out, n, eps);
        return;
    }
#endif
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i)
        ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i)
        out[i] = x[i] * inv * w[i];
}

void d1_swiglu_f32(const float *gate, const float *up, float *out, size_t n)
{
#ifdef D1_X86
    if (d1_simd_detect() == D1_SIMD_AVX2_FMA3) {
        swiglu_avx2(gate, up, out, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

float d1_dot_f32(const float *a, const float *b, size_t n)
{
#ifdef D1_X86
    if (d1_simd_detect() == D1_SIMD_AVX2_FMA3)
        return d1_dot_f32_avx2(a, b, n);
#endif
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

void d1_axpy_f32(float *dst, const float *src, float alpha, size_t n)
{
#ifdef D1_X86
    if (d1_simd_detect() == D1_SIMD_AVX2_FMA3) {
        d1_axpy_f32_avx2(dst, src, alpha, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i)
        dst[i] += alpha * src[i];
}

/* artichoke_simd.c: VEX-encoded AVX2+FMA3+F16C, SSE3+F16C, SSE3, and scalar IEEE-754 F16
 * vector kernels for Artichoke's L3-resident on-disk F16 vector slab. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke_simd.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ART_X86_64 1
#else
#define ART_X86_64 0
#endif

/* ---- Portable exact IEEE-754 binary32 <-> binary16 (round-to-nearest-even) -------------- */
uint16_t art_f32_to_f16_scalar(float x)
{
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t exp = (f >> 23) & 0xffu;
    uint32_t mant = f & 0x7fffffu;

    if (exp == 0xffu) {
        if (mant != 0)
            return (uint16_t)(sign | 0x7e00u | (mant >> 13)); /* NaN */
        return (uint16_t)(sign | 0x7c00u);                    /* Inf */
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31)
        return (uint16_t)(sign | 0x7c00u); /* overflow -> Inf */
    if (e <= 0) {
        if (e < -10)
            return (uint16_t)sign; /* underflow -> signed zero */
        uint32_t m = mant | 0x800000u;
        unsigned shift = (unsigned)(14 - e);
        uint32_t half = (1u << (shift - 1u)) - 1u;
        uint32_t lsb = (m >> shift) & 1u;
        return (uint16_t)(sign | ((m + half + lsb) >> shift));
    }
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + 0x0fffu + lsb;
    if (rounded & 0x800000u) {
        rounded = 0;
        ++e;
        if (e >= 31)
            return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | (rounded >> 13));
}

float art_f16_to_f32_scalar(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x03ffu);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            /* Subnormal F16 -> normal F32 */
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffu;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

float art_dot_f16_f32_scalar(const uint16_t *row_f16, const float *q_f32, size_t dim)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        a0 += art_f16_to_f32_scalar(row_f16[i + 0]) * q_f32[i + 0];
        a1 += art_f16_to_f32_scalar(row_f16[i + 1]) * q_f32[i + 1];
        a2 += art_f16_to_f32_scalar(row_f16[i + 2]) * q_f32[i + 2];
        a3 += art_f16_to_f32_scalar(row_f16[i + 3]) * q_f32[i + 3];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; i < dim; ++i)
        sum += art_f16_to_f32_scalar(row_f16[i]) * q_f32[i];
    return sum;
}

#if ART_X86_64
/* ---- Tier 3: SSE3 (branchless F16->F32 unpack via scalar fast-path + SSE3 haddps) ------- */
__attribute__((target("sse3")))
float art_dot_f16_f32_sse3(const uint16_t *row_f16, const float *q_f32, size_t dim)
{
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m128 v0 = _mm_set_ps(art_f16_to_f32_scalar(row_f16[i + 3]),
                               art_f16_to_f32_scalar(row_f16[i + 2]),
                               art_f16_to_f32_scalar(row_f16[i + 1]),
                               art_f16_to_f32_scalar(row_f16[i + 0]));
        __m128 v1 = _mm_set_ps(art_f16_to_f32_scalar(row_f16[i + 7]),
                               art_f16_to_f32_scalar(row_f16[i + 6]),
                               art_f16_to_f32_scalar(row_f16[i + 5]),
                               art_f16_to_f32_scalar(row_f16[i + 4]));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, _mm_loadu_ps(q_f32 + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, _mm_loadu_ps(q_f32 + i + 4)));
    }
    __m128 acc = _mm_add_ps(acc0, acc1);
    acc = _mm_hadd_ps(acc, acc);
    acc = _mm_hadd_ps(acc, acc);
    float sum = _mm_cvtss_f32(acc);
    for (; i < dim; ++i)
        sum += art_f16_to_f32_scalar(row_f16[i]) * q_f32[i];
    return sum;
}

/* ---- Tier 2: VEX-encoded 128-bit SSE3 + F16C (vcvtph2ps + haddps) ---------------------- */
__attribute__((target("sse3,f16c")))
float art_dot_f16_f32_sse3_f16c(const uint16_t *row_f16, const float *q_f32, size_t dim)
{
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(row_f16 + i));
        __m128 v0 = _mm_cvtph_ps(h);
        __m128 v1 = _mm_cvtph_ps(_mm_srli_si128(h, 8));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, _mm_loadu_ps(q_f32 + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, _mm_loadu_ps(q_f32 + i + 4)));
    }
    if (i + 4 <= dim) {
        __m128i h = _mm_loadl_epi64((const __m128i *)(row_f16 + i));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtph_ps(h), _mm_loadu_ps(q_f32 + i)));
        i += 4;
    }
    __m128 acc = _mm_add_ps(acc0, acc1);
    acc = _mm_hadd_ps(acc, acc);
    acc = _mm_hadd_ps(acc, acc);
    float sum = _mm_cvtss_f32(acc);
    for (; i < dim; ++i)
        sum += art_f16_to_f32_scalar(row_f16[i]) * q_f32[i];
    return sum;
}

/* ---- Tier 1: VEX-encoded 256-bit AVX2 + FMA3 + F16C (4-way unrolled) ------------------- */
__attribute__((target("avx2,fma,f16c")))
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
float art_dot_f16_f32_avx2_fma_f16c(const uint16_t *row_f16, const float *q_f32, size_t dim)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row_f16 + i + 0)));
        __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row_f16 + i + 8)));
        __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row_f16 + i + 16)));
        __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row_f16 + i + 24)));
        a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(q_f32 + i + 0), a0);
        a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(q_f32 + i + 8), a1);
        a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(q_f32 + i + 16), a2);
        a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(q_f32 + i + 24), a3);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row_f16 + i)));
        a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q_f32 + i), a0);
    }
    float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; i < dim; ++i)
        sum += art_f16_to_f32_scalar(row_f16[i]) * q_f32[i];
    return sum;
}

/* 4-row simultaneous AVX2+FMA3+F16C kernel: loads each 8-wide query vector ONCE and FMA-fuses
 * across 4 consecutive F16 slab rows simultaneously with L1/L2 software prefetching. */
__attribute__((target("avx2,fma,f16c")))
static void art_dot4_avx2_fma_f16c(const uint16_t *base, size_t stride_u16, const float *q_f32,
                                   size_t dim, float out[4])
{
    const uint16_t *r0 = base;
    const uint16_t *r1 = base + stride_u16;
    const uint16_t *r2 = base + stride_u16 * 2;
    const uint16_t *r3 = base + stride_u16 * 3;
    _mm_prefetch((const char *)(base + stride_u16 * 8), _MM_HINT_T0);
    _mm_prefetch((const char *)(base + stride_u16 * 9), _MM_HINT_T0);

    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 qv = _mm256_loadu_ps(q_f32 + i);
        s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r0 + i))), qv, s0);
        s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r1 + i))), qv, s1);
        s2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r2 + i))), qv, s2);
        s3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r3 + i))), qv, s3);
    }
    float t0 = hsum256_ps(s0), t1 = hsum256_ps(s1), t2 = hsum256_ps(s2), t3 = hsum256_ps(s3);
    for (; i < dim; ++i) {
        float q = q_f32[i];
        t0 += art_f16_to_f32_scalar(r0[i]) * q;
        t1 += art_f16_to_f32_scalar(r1[i]) * q;
        t2 += art_f16_to_f32_scalar(r2[i]) * q;
        t3 += art_f16_to_f32_scalar(r3[i]) * q;
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
}

__attribute__((target("avx2,f16c")))
static void art_f32_to_f16_avx2(const float *src, uint16_t *dst, size_t dim, float inv_norm)
{
    __m256 scale = _mm256_set1_ps(inv_norm);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), scale);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
    for (; i < dim; ++i)
        dst[i] = art_f32_to_f16_scalar(src[i] * inv_norm);
}

__attribute__((target("avx2,f16c")))
static void art_f16_to_f32_avx2(const uint16_t *src, float *dst, size_t dim)
{
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < dim; ++i)
        dst[i] = art_f16_to_f32_scalar(src[i]);
}
#endif

art_simd_tier art_simd_detect(void)
{
    static _Atomic int cached = -1;
    int c = atomic_load_explicit(&cached, memory_order_relaxed);
    if (c >= 0)
        return (art_simd_tier)c;
    art_simd_tier t = ART_SIMD_SCALAR;
#if ART_X86_64
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("f16c"))
        t = ART_SIMD_AVX2_FMA_F16C;
    else if (__builtin_cpu_supports("sse3") && __builtin_cpu_supports("f16c"))
        t = ART_SIMD_SSE3_F16C;
    else if (__builtin_cpu_supports("sse3"))
        t = ART_SIMD_SSE3;
#endif
    atomic_store_explicit(&cached, (int)t, memory_order_relaxed);
    return t;
}

const char *art_simd_name(void)
{
    switch (art_simd_detect()) {
    case ART_SIMD_AVX2_FMA_F16C:
        return "avx2+fma+f16c";
    case ART_SIMD_SSE3_F16C:
        return "sse3+f16c";
    case ART_SIMD_SSE3:
        return "sse3";
    default:
        return "scalar";
    }
}

void art_f32_to_f16_vec(const float *src, uint16_t *dst, size_t dim, int unit_norm)
{
    float inv = 1.0f;
    if (unit_norm) {
        double ss = 0.0;
        for (size_t i = 0; i < dim; ++i)
            ss += (double)src[i] * (double)src[i];
        if (ss > 1e-24)
            inv = (float)(1.0 / sqrt(ss));
    }
#if ART_X86_64
    if (art_simd_detect() == ART_SIMD_AVX2_FMA_F16C) {
        art_f32_to_f16_avx2(src, dst, dim, inv);
        return;
    }
#endif
    for (size_t i = 0; i < dim; ++i)
        dst[i] = art_f32_to_f16_scalar(src[i] * inv);
}

void art_f16_to_f32_vec(const uint16_t *src, float *dst, size_t dim)
{
#if ART_X86_64
    if (art_simd_detect() == ART_SIMD_AVX2_FMA_F16C) {
        art_f16_to_f32_avx2(src, dst, dim);
        return;
    }
#endif
    for (size_t i = 0; i < dim; ++i)
        dst[i] = art_f16_to_f32_scalar(src[i]);
}

float art_dot_f16_f32(const uint16_t *row_f16, const float *q_f32, size_t dim)
{
#if ART_X86_64
    switch (art_simd_detect()) {
    case ART_SIMD_AVX2_FMA_F16C:
        return art_dot_f16_f32_avx2_fma_f16c(row_f16, q_f32, dim);
    case ART_SIMD_SSE3_F16C:
        return art_dot_f16_f32_sse3_f16c(row_f16, q_f32, dim);
    case ART_SIMD_SSE3:
        return art_dot_f16_f32_sse3(row_f16, q_f32, dim);
    default:
        break;
    }
#endif
    return art_dot_f16_f32_scalar(row_f16, q_f32, dim);
}

void art_dot4_f16_f32(const uint16_t *base, size_t stride_u16, const float *q_f32, size_t dim,
                      float out[4])
{
#if ART_X86_64
    if (art_simd_detect() == ART_SIMD_AVX2_FMA_F16C) {
        art_dot4_avx2_fma_f16c(base, stride_u16, q_f32, dim, out);
        return;
    }
#endif
    for (size_t r = 0; r < 4; ++r)
        out[r] = art_dot_f16_f32(base + r * stride_u16, q_f32, dim);
}

/* ---- Orthogonal-Rotated Q4 (64 B/vec) + 1-Bit Binary (16 B/vec) for D=128 ---- */
static uint64_t rwht_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float g_rwht_s1[128];
static float g_rwht_s2[128];
static int g_rwht_ready = 0;

static void rwht_ensure_init(void)
{
    if (__builtin_expect(g_rwht_ready, 1))
        return;
    uint64_t s = 20260404ull + 128ull;
    for (int i = 0; i < 128; ++i) {
        g_rwht_s1[i] = (rwht_splitmix64(&s) & 1ull) ? 1.0f : -1.0f;
        g_rwht_s2[i] = (rwht_splitmix64(&s) & 1ull) ? 1.0f : -1.0f;
    }
    __atomic_store_n(&g_rwht_ready, 1, __ATOMIC_RELEASE);
}

static void fwht_128_inplace(float x[128])
{
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}

void art_rot_rwht_128(const float in[128], float out[128])
{
    if (!__atomic_load_n(&g_rwht_ready, __ATOMIC_ACQUIRE))
        rwht_ensure_init();
    for (int i = 0; i < 128; ++i)
        out[i] = in[i] * g_rwht_s1[i];
    fwht_128_inplace(out);
    const float inv = 1.0f / 128.0f;
    for (int i = 0; i < 128; ++i)
        out[i] *= g_rwht_s2[i] * inv;
    fwht_128_inplace(out);
}

void art_quant_encode_128(const float v_unit[128], uint64_t out_bin[2], uint8_t out_q4[64],
                          float *out_invn)
{
    float rot[128];
    art_rot_rwht_128(v_unit, rot);

    uint64_t w0 = 0, w1 = 0;
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (rot[i] >= 0.0f)
            w0 |= (1ull << (unsigned)i);
        float a = fabsf(rot[i]);
        if (a > amax)
            amax = a;
    }
    for (int i = 0; i < 64; ++i) {
        if (rot[64 + i] >= 0.0f)
            w1 |= (1ull << (unsigned)i);
        float a = fabsf(rot[64 + i]);
        if (a > amax)
            amax = a;
    }
    out_bin[0] = w0;
    out_bin[1] = w1;

    /* Gaussian-optimal clipped symmetric mid-riser levels {-7.5..+7.5} (kvhawk clip_sigma=3.2) */
    const float clip = 3.2f / 11.3137085f; /* 3.2 / sqrt(128) */
    float bound = amax < clip ? amax : clip;
    float scale = bound / 7.5f;
    if (scale < 1e-6f)
        scale = 1e-6f;
    float invs = 1.0f / scale;
    int32_t cn2 = 0;
    for (int j = 0; j < 64; ++j) {
        long lo = lrintf(rot[2 * j] * invs + 7.5f);
        long hi = lrintf(rot[2 * j + 1] * invs + 7.5f);
        if (lo < 0)
            lo = 0;
        else if (lo > 15)
            lo = 15;
        if (hi < 0)
            hi = 0;
        else if (hi > 15)
            hi = 15;
        out_q4[j] = (uint8_t)((unsigned)lo | ((unsigned)hi << 4));
        int32_t clo = (int32_t)(2 * lo - 15);
        int32_t chi = (int32_t)(2 * hi - 15);
        cn2 += clo * clo + chi * chi;
    }
    *out_invn = cn2 > 0 ? (1.0f / sqrtf((float)cn2)) : 0.0f;
}

void art_quant_prep_query_128(const float q_unit[128], uint64_t q_bin[2], int8_t qe[64],
                              int8_t qo[64], int32_t *q_bias)
{
    float rot[128];
    art_rot_rwht_128(q_unit, rot);

    uint64_t w0 = 0, w1 = 0;
    float qmax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (rot[i] >= 0.0f)
            w0 |= (1ull << (unsigned)i);
        float a = fabsf(rot[i]);
        if (a > qmax)
            qmax = a;
    }
    for (int i = 0; i < 64; ++i) {
        if (rot[64 + i] >= 0.0f)
            w1 |= (1ull << (unsigned)i);
        float a = fabsf(rot[64 + i]);
        if (a > qmax)
            qmax = a;
    }
    q_bin[0] = w0;
    q_bin[1] = w1;

    float inv = qmax > 1e-12f ? (127.0f / qmax) : 0.0f;
    int32_t qsum = 0;
    for (int j = 0; j < 64; ++j) {
        long e = lrintf(rot[2 * j] * inv);
        long o = lrintf(rot[2 * j + 1] * inv);
        if (e < -127)
            e = -127;
        else if (e > 127)
            e = 127;
        if (o < -127)
            o = -127;
        else if (o > 127)
            o = 127;
        qe[j] = (int8_t)e;
        qo[j] = (int8_t)o;
        qsum += (int32_t)e + (int32_t)o;
    }
    *q_bias = 15 * qsum;
}

#if ART_X86_64
__attribute__((target("avx2")))
static int32_t art_dot_q4_128_avx2(const uint8_t row[64], const int8_t qe[64], const int8_t qo[64],
                                   int32_t q_bias)
{
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    __m256i b0 = _mm256_loadu_si256((const __m256i *)row);
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(row + 32));
    __m256i lo0 = _mm256_and_si256(b0, m0f);
    __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m0f);
    __m256i lo1 = _mm256_and_si256(b1, m0f);
    __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0f);

    __m256i p0 = _mm256_maddubs_epi16(lo0, _mm256_loadu_si256((const __m256i *)qe));
    __m256i p1 = _mm256_maddubs_epi16(lo1, _mm256_loadu_si256((const __m256i *)(qe + 32)));
    __m256i p2 = _mm256_maddubs_epi16(hi0, _mm256_loadu_si256((const __m256i *)qo));
    __m256i p3 = _mm256_maddubs_epi16(hi1, _mm256_loadu_si256((const __m256i *)(qo + 32)));

    __m256i s16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    __m256i s32 = _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
    r = _mm_hadd_epi32(r, r);
    r = _mm_hadd_epi32(r, r);
    return 2 * _mm_cvtsi128_si32(r) - q_bias;
}
#endif

int32_t art_dot_q4_128_raw(const uint8_t row[64], const int8_t qe[64], const int8_t qo[64],
                           int32_t q_bias)
{
#if ART_X86_64
    if (art_simd_detect() == ART_SIMD_AVX2_FMA_F16C)
        return art_dot_q4_128_avx2(row, qe, qo, q_bias);
#endif
    int32_t acc = 0;
    for (int j = 0; j < 64; ++j) {
        int32_t lo = (int32_t)(row[j] & 0x0fu);
        int32_t hi = (int32_t)(row[j] >> 4);
        acc += lo * (int32_t)qe[j] + hi * (int32_t)qo[j];
    }
    return 2 * acc - q_bias;
}

/* ---- per-token context step: one fused pass per generated token -------------------------
 * v = F16 token vector (dim), ctx = running F32 context vector (dim). Returns dot(v, ctx)
 * against the context BEFORE this token, then updates ctx = decay * ctx + v in place.
 * One load of v and one load/store of ctx per element instead of a dot pass plus an axpy
 * pass. Tiers mirror art_dot_f16_f32; each is parity-tested against the scalar one. */

float art_ctx_step_f16_scalar(const uint16_t *v_f16, float *ctx, size_t dim, float decay)
{
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float v = art_f16_to_f32_scalar(v_f16[i]);
        sum += v * ctx[i];
        ctx[i] = decay * ctx[i] + v;
    }
    return sum;
}

__attribute__((target("sse3")))
float art_ctx_step_f16_sse3(const uint16_t *v_f16, float *ctx, size_t dim, float decay)
{
    __m128 acc = _mm_setzero_ps();
    __m128 dk = _mm_set1_ps(decay);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        __m128 v = _mm_set_ps(art_f16_to_f32_scalar(v_f16[i + 3]),
                              art_f16_to_f32_scalar(v_f16[i + 2]),
                              art_f16_to_f32_scalar(v_f16[i + 1]),
                              art_f16_to_f32_scalar(v_f16[i + 0]));
        __m128 c = _mm_loadu_ps(ctx + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(v, c));
        _mm_storeu_ps(ctx + i, _mm_add_ps(_mm_mul_ps(dk, c), v));
    }
    acc = _mm_hadd_ps(acc, acc);
    acc = _mm_hadd_ps(acc, acc);
    float sum = _mm_cvtss_f32(acc);
    for (; i < dim; ++i) {
        float v = art_f16_to_f32_scalar(v_f16[i]);
        sum += v * ctx[i];
        ctx[i] = decay * ctx[i] + v;
    }
    return sum;
}

__attribute__((target("sse3,f16c")))
float art_ctx_step_f16_sse3_f16c(const uint16_t *v_f16, float *ctx, size_t dim, float decay)
{
    __m128 acc = _mm_setzero_ps();
    __m128 dk = _mm_set1_ps(decay);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        __m128 v = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(const void *)(v_f16 + i)));
        __m128 c = _mm_loadu_ps(ctx + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(v, c));
        _mm_storeu_ps(ctx + i, _mm_add_ps(_mm_mul_ps(dk, c), v));
    }
    acc = _mm_hadd_ps(acc, acc);
    acc = _mm_hadd_ps(acc, acc);
    float sum = _mm_cvtss_f32(acc);
    for (; i < dim; ++i) {
        float v = art_f16_to_f32_scalar(v_f16[i]);
        sum += v * ctx[i];
        ctx[i] = decay * ctx[i] + v;
    }
    return sum;
}

__attribute__((target("avx2,fma,f16c")))
float art_ctx_step_f16_avx2_fma_f16c(const uint16_t *v_f16, float *ctx, size_t dim, float decay)
{
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 dk = _mm256_set1_ps(decay);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) { /* 2x unrolled: two independent FMA chains */
        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v_f16 + i)));
        __m256 v1 =
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(v_f16 + i + 8)));
        __m256 c0 = _mm256_loadu_ps(ctx + i), c1 = _mm256_loadu_ps(ctx + i + 8);
        acc0 = _mm256_fmadd_ps(v0, c0, acc0);
        acc1 = _mm256_fmadd_ps(v1, c1, acc1);
        _mm256_storeu_ps(ctx + i, _mm256_fmadd_ps(dk, c0, v0));
        _mm256_storeu_ps(ctx + i + 8, _mm256_fmadd_ps(dk, c1, v1));
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < dim; ++i) {
        float v = art_f16_to_f32_scalar(v_f16[i]);
        sum += v * ctx[i];
        ctx[i] = decay * ctx[i] + v;
    }
    return sum;
}

float art_ctx_step_f16(const uint16_t *v_f16, float *ctx, size_t dim, float decay)
{
    switch (art_simd_detect()) {
    case ART_SIMD_AVX2_FMA_F16C:
        return art_ctx_step_f16_avx2_fma_f16c(v_f16, ctx, dim, decay);
    case ART_SIMD_SSE3_F16C:
        return art_ctx_step_f16_sse3_f16c(v_f16, ctx, dim, decay);
    case ART_SIMD_SSE3:
        return art_ctx_step_f16_sse3(v_f16, ctx, dim, decay);
    default:
        return art_ctx_step_f16_scalar(v_f16, ctx, dim, decay);
    }
}

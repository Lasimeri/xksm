/* artichoke_simd.h: multi-tier IEEE-754 F16 VEX SIMD vector engine for Artichoke.
 * Runtime CPUID dispatch:
 *   1. avx2+fma+f16c : VEX 256-bit vcvtph2ps + 4-way unrolled vfmadd231ps + prefetch
 *   2. sse3+f16c     : VEX 128-bit vcvtph2ps + SSE3 haddps
 *   3. sse3          : branchless SSE3 IEEE-754 F16->F32 unpack + SSE3 haddps
 *   4. scalar        : portable C17 bit-level IEEE-754 binary16 conversion + dot */
#ifndef ARTICHOKE_SIMD_H
#define ARTICHOKE_SIMD_H

#include <stddef.h>
#include <stdint.h>

typedef enum art_simd_tier {
    ART_SIMD_SCALAR = 0,
    ART_SIMD_SSE3 = 1,
    ART_SIMD_SSE3_F16C = 2,
    ART_SIMD_AVX2_FMA_F16C = 3
} art_simd_tier;

art_simd_tier art_simd_detect(void);
const char *art_simd_name(void);

/* Round-to-nearest-even IEEE-754 binary32 <-> binary16 conversion (exact bit-level). */
uint16_t art_f32_to_f16_scalar(float x);
float art_f16_to_f32_scalar(uint16_t h);

/* Convert a vector of dim floats to F16 (unit-normalizes if unit_norm != 0). */
void art_f32_to_f16_vec(const float *src, uint16_t *dst, size_t dim, int unit_norm);
void art_f16_to_f32_vec(const uint16_t *src, float *dst, size_t dim);

/* Exact cosine dot product between an F32 query vector and one F16 slab row. */
float art_dot_f16_f32(const uint16_t *row_f16, const float *q_f32, size_t dim);

/* Explicit per-tier dot kernels (exposed for parity tests and microbenchmarks). */
float art_dot_f16_f32_scalar(const uint16_t *row_f16, const float *q_f32, size_t dim);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
float art_dot_f16_f32_sse3(const uint16_t *row_f16, const float *q_f32, size_t dim);
float art_dot_f16_f32_sse3_f16c(const uint16_t *row_f16, const float *q_f32, size_t dim);
float art_dot_f16_f32_avx2_fma_f16c(const uint16_t *row_f16, const float *q_f32, size_t dim);

/* Per-token context step: returns dot(v, ctx) and updates ctx = decay * ctx + v (fused). */
float art_ctx_step_f16(const uint16_t *v_f16, float *ctx, size_t dim, float decay);
float art_ctx_step_f16_scalar(const uint16_t *v_f16, float *ctx, size_t dim, float decay);
float art_ctx_step_f16_sse3(const uint16_t *v_f16, float *ctx, size_t dim, float decay);
float art_ctx_step_f16_sse3_f16c(const uint16_t *v_f16, float *ctx, size_t dim, float decay);
float art_ctx_step_f16_avx2_fma_f16c(const uint16_t *v_f16, float *ctx, size_t dim, float decay);
#endif

/* Batch-score 4 consecutive F16 rows (stride_u16 elements apart) against one F32 query
 * simultaneously to amortize query register loads across 4 cache streams. */
void art_dot4_f16_f32(const uint16_t *base, size_t stride_u16, const float *q_f32, size_t dim,
                      float out[4]);

/* ---- Orthogonal-Rotated Q4 (64 B/vec) + 1-Bit Binary (16 B/vec) for D=128 ----
 * Inspired by barrhawk/kvhawk ann_index.py: deterministic 2-round orthogonal RWHT
 * (Q^T Q = I, 0 bytes matrix storage) eliminates outlier dimensions before quantization,
 * keeping 133k..500k vectors inside 32 MiB L3 (Q4) and 1M..2M vectors inside L3 (1-bit). */
void art_rot_rwht_128(const float in[128], float out[128]);
void art_quant_encode_128(const float v_unit[128], uint64_t out_bin[2], uint8_t out_q4[64],
                          float *out_invn);
void art_quant_prep_query_128(const float q_unit[128], uint64_t q_bin[2], int8_t qe[64],
                              int8_t qo[64], int32_t *q_bias);
int32_t art_dot_q4_128_raw(const uint8_t row[64], const int8_t qe[64], const int8_t qo[64],
                           int32_t q_bias);
static inline int art_hamming_128(const uint64_t a[2], const uint64_t b[2])
{
    return __builtin_popcountll(a[0] ^ b[0]) + __builtin_popcountll(a[1] ^ b[1]);
}

#endif /* ARTICHOKE_SIMD_H */

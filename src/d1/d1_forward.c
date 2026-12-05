/* d1_forward.c: 8-thread 24-layer LFM3 non-causal decision forward pass (BF16->FP32, zero F16C).
 *
 * Implements the exact llama.cpp src/models/lfm3.cpp + lfm-base.cpp decision graph:
 *   - 13 shortconv layers (in_proj -> b,c,x -> causal depthwise conv7 -> c*conv -> out_proj)
 *   -  5 SWA causal attention layers (window 256, RoPE base 1e4, no attn_scope)
 *   -  6 full bidirectional attention layers (RoPE base 1e6 * rope_freqs, attn_scope mask)
 *   - Sandwich RMSNorm (pre+post attn, pre+post ffn) + SwiGLU FFN
 *   - Sparse tied-embedding label readout (computes only requested label logits, never full 128k). */
#define _POSIX_C_SOURCE 200809L
#include "d1_runner.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct gemm_job {
    const uint16_t *W;
    const float *X;
    float *Y;
    size_t rows, cols, n_tok;
    size_t r0, r1;
} gemm_job;

static void *gemm_worker(void *arg)
{
    gemm_job *j = (gemm_job *)arg;
    size_t sub_rows = j->r1 - j->r0;
    /* Weight-stationary strided AVX2+FMA3 path: streams W[r0..r1) from DRAM ONCE across all n_tok! */
    if (d1_simd_detect() == D1_SIMD_AVX2_FMA3) {
        d1_bf16_gemm_avx2_strided(j->W + j->r0 * j->cols, j->X, j->Y + j->r0,
                                  sub_rows, j->cols, j->n_tok, j->rows);
        return NULL;
    }
    for (size_t t = 0; t < j->n_tok; ++t)
        d1_bf16_gemm_f32(j->W + j->r0 * j->cols, j->X + t * j->cols,
                         j->Y + t * j->rows + j->r0, sub_rows, j->cols, 1u);
    return NULL;
}

void d1_bf16_gemm_mt(const uint16_t *W, const float *X, float *Y,
                     size_t rows, size_t cols, size_t n_tok, int n_threads)
{
    if (n_threads <= 1 || rows < 64u) {
        d1_bf16_gemm_f32(W, X, Y, rows, cols, n_tok);
        return;
    }
    if (n_threads > 16)
        n_threads = 16;
    pthread_t th[16];
    gemm_job jobs[16];
    size_t chunk = (rows + (size_t)n_threads - 1u) / (size_t)n_threads;
    /* Align chunk to 4 rows for the 4-row AVX2 microkernel */
    chunk = (chunk + 3u) & ~(size_t)3u;
    int launched = 0;
    for (int i = 0; i < n_threads; ++i) {
        size_t r0 = (size_t)i * chunk;
        if (r0 >= rows)
            break;
        size_t r1 = r0 + chunk;
        if (r1 > rows)
            r1 = rows;
        jobs[launched] = (gemm_job){W, X, Y, rows, cols, n_tok, r0, r1};
        if (launched > 0)
            pthread_create(&th[launched], NULL, gemm_worker, &jobs[launched]);
        ++launched;
    }
    if (launched > 0)
        gemm_worker(&jobs[0]);
    for (int i = 1; i < launched; ++i)
        pthread_join(th[i], NULL);
}

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Precomputed RoPE table [n_tok, head_dim/2] for cos and sin (eliminates powf/cosf/sinf per head). */
static void precompute_rope(float *cos_t, float *sin_t, size_t n_tok, size_t head_dim,
                            float base, const float *rope_freqs)
{
    size_t half = head_dim / 2u;
    float inv_f[128];
    for (size_t j = 0; j < half; ++j) {
        float inv = 1.0f / powf(base, (2.0f * (float)j) / (float)head_dim);
        if (rope_freqs)
            inv /= rope_freqs[j];
        inv_f[j] = inv;
    }
    for (size_t t = 0; t < n_tok; ++t) {
        float *ct = cos_t + t * half;
        float *st = sin_t + t * half;
        for (size_t j = 0; j < half; ++j) {
            float ang = (float)t * inv_f[j];
            ct[j] = cosf(ang);
            st[j] = sinf(ang);
        }
    }
}

static void apply_rope_tab(float *vec, size_t n_heads, size_t head_dim,
                           const float *ct, const float *st)
{
    size_t half = head_dim / 2u;
    for (size_t h = 0; h < n_heads; ++h) {
        float *v = vec + h * head_dim;
        for (size_t j = 0; j < half; ++j) {
            float x0 = v[j], x1 = v[j + half];
            v[j]        = x0 * ct[j] - x1 * st[j];
            v[j + half] = x0 * st[j] + x1 * ct[j];
        }
    }
}

int d1_forward_labels(const d1_model *m, const uint32_t *token_ids, const int32_t *attn_scope,
                      size_t n_tok, size_t out_pos, const uint32_t *label_ids, size_t n_labels,
                      float *logits_out, int n_threads)
{
    if (!m || !token_ids || n_tok == 0 || out_pos >= n_tok || !label_ids || !logits_out)
        return -1;
    const size_t D = m->n_embd;
    const size_t FF = m->n_ff;
    const size_t H = m->n_head;
    const size_t HD = m->head_dim;
    const size_t LC = m->shortconv_l_cache;

    float *x = malloc(n_tok * D * sizeof *x);
    float *h = malloc(n_tok * D * sizeof *h);
    float *op_out = malloc(n_tok * D * sizeof *op_out);
    float *bcx = malloc(n_tok * 3u * D * sizeof *bcx);
    float *bx = malloc(n_tok * D * sizeof *bx);
    float *q = malloc(n_tok * H * HD * sizeof *q);
    float *k = malloc(n_tok * H * HD * sizeof *k);
    float *v = malloc(n_tok * H * HD * sizeof *v);
    float *gate_h = malloc(n_tok * H * sizeof *gate_h);
    float *ff_g = malloc(n_tok * FF * sizeof *ff_g);
    float *ff_u = malloc(n_tok * FF * sizeof *ff_u);
    float *scores = malloc(n_tok * sizeof *scores);
    size_t half = HD / 2u;
    float *rcos_full = malloc(n_tok * half * sizeof *rcos_full);
    float *rsin_full = malloc(n_tok * half * sizeof *rsin_full);
    float *rcos_swa  = malloc(n_tok * half * sizeof *rcos_swa);
    float *rsin_swa  = malloc(n_tok * half * sizeof *rsin_swa);
    if (!x || !h || !op_out || !bcx || !bx || !q || !k || !v || !gate_h || !ff_g || !ff_u ||
        !scores || !rcos_full || !rsin_full || !rcos_swa || !rsin_swa) {
        free(x); free(h); free(op_out); free(bcx); free(bx);
        free(q); free(k); free(v); free(gate_h); free(ff_g); free(ff_u); free(scores);
        free(rcos_full); free(rsin_full); free(rcos_swa); free(rsin_swa);
        return -1;
    }
    precompute_rope(rcos_full, rsin_full, n_tok, HD, m->rope_base, m->rope_freqs);
    precompute_rope(rcos_swa, rsin_swa, n_tok, HD, m->rope_base_swa, NULL);

    /* 1. Token embedding lookup (BF16 -> FP32) */
    for (size_t t = 0; t < n_tok; ++t) {
        uint32_t tid = token_ids[t] < m->n_vocab ? token_ids[t] : 0u;
        const uint16_t *row = m->tok_embd + (size_t)tid * D;
        float *dst = x + t * D;
        for (size_t d = 0; d < D; ++d)
            dst[d] = bf16_to_f32(row[d]);
    }

    const float scale = 1.0f / sqrtf((float)HD);

    /* 2. 24-layer LFM3 backbone */
    for (uint32_t il = 0; il < m->n_layer; ++il) {
        const d1_layer *L = &m->layers[il];

        for (size_t t = 0; t < n_tok; ++t)
            d1_rmsnorm_f32(x + t * D, L->attn_norm, h + t * D, D, m->rms_eps);

        if (L->is_recr) {
            /* ShortConv: in_proj -> [b, c, x] -> causal depthwise conv(L_cache) -> c*conv -> out_proj */
            d1_bf16_gemm_mt(L->sc_in_proj, h, bcx, 3u * D, D, n_tok, n_threads);
            for (size_t t = 0; t < n_tok; ++t) {
                const float *b = bcx + t * 3u * D;
                const float *xv = b + 2u * D;
                float *dst = bx + t * D;
                for (size_t d = 0; d < D; ++d)
                    dst[d] = b[d] * xv[d];
            }
            for (size_t t = 0; t < n_tok; ++t) {
                const float *c_ptr = bcx + t * 3u * D + D;
                float *dst = h + t * D; /* reuse h as y_sc */
                for (size_t d = 0; d < D; ++d) {
                    const float *cw = L->sc_conv + d * LC;
                    float sum = 0.0f;
                    for (size_t j = 0; j < LC; ++j) {
                        size_t lag = (LC - 1u) - j;
                        if (t >= lag)
                            sum += cw[j] * bx[(t - lag) * D + d];
                    }
                    dst[d] = c_ptr[d] * sum;
                }
            }
            d1_bf16_gemm_mt(L->sc_out_proj, h, op_out, D, D, n_tok, n_threads);
        } else {
            /* GQA Attention: Q/K/V, per-head RMSNorm, RoPE, SWA-causal or Full-bidirectional(scope), head gate */
            const size_t HKV = L->n_head_kv;
            const size_t gqa = H / HKV;
            d1_bf16_gemm_mt(L->wq, h, q, H * HD, D, n_tok, n_threads);
            d1_bf16_gemm_mt(L->wk, h, k, HKV * HD, D, n_tok, n_threads);
            d1_bf16_gemm_mt(L->wv, h, v, HKV * HD, D, n_tok, n_threads);
            d1_bf16_gemm_mt(L->wqkv_gate, h, gate_h, H, D, n_tok, n_threads);

            const float *rcos = L->is_swa ? rcos_swa : rcos_full;
            const float *rsin = L->is_swa ? rsin_swa : rsin_full;
            for (size_t t = 0; t < n_tok; ++t) {
                for (size_t hi = 0; hi < H; ++hi)
                    d1_rmsnorm_f32(q + (t * H + hi) * HD, L->q_norm, q + (t * H + hi) * HD, HD, m->rms_eps);
                for (size_t hi = 0; hi < HKV; ++hi)
                    d1_rmsnorm_f32(k + (t * HKV + hi) * HD, L->k_norm, k + (t * HKV + hi) * HD, HD, m->rms_eps);
                apply_rope_tab(q + t * H * HD, H, HD, rcos + t * half, rsin + t * half);
                apply_rope_tab(k + t * HKV * HD, HKV, HD, rcos + t * half, rsin + t * half);
            }

            for (size_t t = 0; t < n_tok; ++t) {
                int32_t g0 = attn_scope ? attn_scope[t] : 0;
                for (size_t hi = 0; hi < H; ++hi) {
                    const float *qh = q + (t * H + hi) * HD;
                    size_t kvh = hi / gqa;
                    float smax = -FLT_MAX;
                    for (size_t s = 0; s < n_tok; ++s) {
                        int masked = 0;
                        if (L->is_swa) {
                            if (s > t || (t - s) >= m->swa_window)
                                masked = 1;
                        } else {
                            int32_t g1 = attn_scope ? attn_scope[s] : 0;
                            if (g0 != 0 && g1 != 0 && g0 != g1)
                                masked = 1;
                        }
                        if (masked) {
                            scores[s] = -FLT_MAX;
                        } else {
                            const float *kh = k + (s * HKV + kvh) * HD;
                            scores[s] = d1_dot_f32(qh, kh, HD) * scale;
                            if (scores[s] > smax)
                                smax = scores[s];
                        }
                    }
                    float ssum = 0.0f;
                    for (size_t s = 0; s < n_tok; ++s) {
                        if (scores[s] == -FLT_MAX)
                            scores[s] = 0.0f;
                        else {
                            scores[s] = expf(scores[s] - smax);
                            ssum += scores[s];
                        }
                    }
                    float inv_sum = ssum > 0.0f ? 1.0f / ssum : 0.0f;
                    float gsig = 1.0f / (1.0f + expf(-gate_h[t * H + hi]));
                    float *dst = h + (t * H + hi) * HD; /* reuse h as gated attn_out */
                    memset(dst, 0, HD * sizeof *dst);
                    for (size_t s = 0; s < n_tok; ++s) {
                        float w = scores[s] * inv_sum * gsig;
                        if (w == 0.0f)
                            continue;
                        const float *vh = v + (s * HKV + kvh) * HD;
                        d1_axpy_f32(dst, vh, w, HD);
                    }
                }
            }
            d1_bf16_gemm_mt(L->wo, h, op_out, D, H * HD, n_tok, n_threads);
        }

        /* Sandwich post-op norm + residual */
        for (size_t t = 0; t < n_tok; ++t) {
            d1_rmsnorm_f32(op_out + t * D, L->post_attn_norm, op_out + t * D, D, m->rms_eps);
            float *xt = x + t * D;
            const float *ot = op_out + t * D;
            for (size_t d = 0; d < D; ++d)
                xt[d] += ot[d];
        }

        /* FFN: pre-norm -> gate & up -> SwiGLU -> down -> post-norm -> residual */
        for (size_t t = 0; t < n_tok; ++t)
            d1_rmsnorm_f32(x + t * D, L->ffn_norm, h + t * D, D, m->rms_eps);
        d1_bf16_gemm_mt(L->ffn_gate, h, ff_g, FF, D, n_tok, n_threads);
        d1_bf16_gemm_mt(L->ffn_up, h, ff_u, FF, D, n_tok, n_threads);
        for (size_t t = 0; t < n_tok; ++t)
            d1_swiglu_f32(ff_g + t * FF, ff_u + t * FF, ff_g + t * FF, FF);
        d1_bf16_gemm_mt(L->ffn_down, ff_g, op_out, D, FF, n_tok, n_threads);
        for (size_t t = 0; t < n_tok; ++t) {
            d1_rmsnorm_f32(op_out + t * D, L->post_ffn_norm, op_out + t * D, D, m->rms_eps);
            float *xt = x + t * D;
            const float *ot = op_out + t * D;
            for (size_t d = 0; d < D; ++d)
                xt[d] += ot[d];
        }
    }

    /* 3. Final output_norm at out_pos + sparse tied-embedding label logits */
    d1_rmsnorm_f32(x + out_pos * D, m->output_norm, h, D, m->rms_eps);
    for (size_t li = 0; li < n_labels; ++li) {
        uint32_t lid = label_ids[li] < m->n_vocab ? label_ids[li] : 0u;
        const uint16_t *row = m->tok_embd + (size_t)lid * D;
        float dot = 0.0f;
        for (size_t d = 0; d < D; ++d)
            dot += bf16_to_f32(row[d]) * h[d];
        logits_out[li] = dot;
    }

    free(x); free(h); free(op_out); free(bcx); free(bx);
    free(q); free(k); free(v); free(gate_h); free(ff_g); free(ff_u); free(scores);
    free(rcos_full); free(rsin_full); free(rcos_swa); free(rsin_swa);
    return 0;
}

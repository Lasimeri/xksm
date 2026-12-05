/* test_d1_r1.c: Verify R1 BF16 GGUF zero-copy loader + AVX2+FMA3/SSE3/scalar parity (no F16C). */
#define _POSIX_C_SOURCE 200809L
#include "../src/d1/d1_runner.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/media/1TB-NVMe/models/d1/d1-Omni-2B-BF16.gguf";
    d1_model *m = NULL;
    if (d1_open(path, &m) != 0) {
        fprintf(stderr, "FAIL: d1_open(%s)\n", path);
        return 1;
    }
    uint32_t n_recr = 0, n_swa = 0, n_full = 0;
    for (uint32_t i = 0; i < m->n_layer; ++i) {
        if (m->layers[i].is_recr) ++n_recr;
        else if (m->layers[i].is_swa) ++n_swa;
        else ++n_full;
    }
    printf("d1_open OK: simd=%s | layers=%u (recr=%u swa=%u full=%u) embd=%u ff=%u head=%u dim=%u vocab=%u temp=%.5f\n",
           d1_simd_name(), m->n_layer, n_recr, n_swa, n_full, m->n_embd, m->n_ff,
           m->n_head, m->head_dim, m->n_vocab, m->temp_noul);

    /* Parity test on real BF16 weights: blk.0.ffn_gate [7680 x 2048], n_tok = 4 */
    const size_t rows = m->n_ff, cols = m->n_embd, n_tok = 4u;
    float *X = malloc(n_tok * cols * sizeof *X);
    float *Y_sc = malloc(n_tok * rows * sizeof *Y_sc);
    float *Y_s3 = malloc(n_tok * rows * sizeof *Y_s3);
    float *Y_av = malloc(n_tok * rows * sizeof *Y_av);
    if (!X || !Y_sc || !Y_s3 || !Y_av)
        return 2;
    for (size_t i = 0; i < n_tok * cols; ++i)
        X[i] = (float)((int)(i % 37u) - 18) * 0.03125f;

    const uint16_t *W = m->layers[0].ffn_gate;
    double t0 = now_s();
    d1_bf16_gemm_scalar(W, X, Y_sc, rows, cols, n_tok);
    double dt_sc = now_s() - t0;

    t0 = now_s();
    d1_bf16_gemm_sse3(W, X, Y_s3, rows, cols, n_tok);
    double dt_s3 = now_s() - t0;

    t0 = now_s();
    d1_bf16_gemm_avx2(W, X, Y_av, rows, cols, n_tok);
    double dt_av = now_s() - t0;

    float max_s3 = 0.0f, max_av = 0.0f;
    for (size_t i = 0; i < n_tok * rows; ++i) {
        float d3 = fabsf(Y_s3[i] - Y_sc[i]);
        float da = fabsf(Y_av[i] - Y_sc[i]);
        if (d3 > max_s3) max_s3 = d3;
        if (da > max_av) max_av = da;
    }
    double flops = 2.0 * (double)n_tok * (double)rows * (double)cols;
    printf("GEMM [%zu x %zu] x %zu toks (1T, real BF16 blk.0.ffn_gate):\n"
           "  scalar: %.3f ms (%.2f GFLOP/s)\n"
           "  sse3  : %.3f ms (%.2f GFLOP/s) max_diff=%.2e\n"
           "  avx2  : %.3f ms (%.2f GFLOP/s) max_diff=%.2e (%.2fx vs scalar)\n",
           rows, cols, n_tok,
           dt_sc * 1e3, flops / (dt_sc * 1e9),
           dt_s3 * 1e3, flops / (dt_s3 * 1e9), max_s3,
           dt_av * 1e3, flops / (dt_av * 1e9), max_av, dt_sc / dt_av);

    free(X); free(Y_sc); free(Y_s3); free(Y_av);
    d1_close(m);
    if (max_s3 > 1e-4f || max_av > 1e-4f) {
        fprintf(stderr, "FAIL: parity tolerance exceeded\n");
        return 1;
    }
    printf("PASS test_d1_r1\n");
    return 0;
}

/* test_stream.c: real-time per-token augmentation (xksm_stream_*).
 *   1. chunk invariance: the same text fed whole and in random 1..9 byte chunks gives
 *      byte-identical token records (lookup_ns excluded);
 *   2. oracle: each record's n-gram fields equal art_infini_match over an independently
 *      tokenized id array (window of 32 ending at the token);
 *   3. kernel parity: every SIMD tier of art_ctx_step_f16 the CPU supports matches the scalar
 *      reference (dot and updated context) on dims 7, 33, 128;
 *   4. measurement: ns per kernel call per tier, ns per committed token end to end. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *const W[] = {"lattice", "cache", "eviction", "allocator", "arena", "vector",
                                "quantize", "cipher", "nonce", "stream", "token", "prefix",
                                "suffix", "ledger", "window", "kernel", "scalar", "fused"};
#define NW (sizeof W / sizeof W[0])
enum { NDOC = 600, MAXTOK = 4096 };

static uint64_t rng = 0x243f6a8885a308d3ull;
static uint32_t nxt(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

typedef struct recs {
    xksm_token_aug r[MAXTOK];
    size_t n;
} recs;

static void collect(void *ctx, const xksm_token_aug *t)
{
    recs *R = ctx;
    if (R->n < MAXTOK)
        R->r[R->n++] = *t;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int same_rec(const xksm_token_aug *a, const xksm_token_aug *b)
{
    xksm_token_aug x = *a, y = *b;
    x.lookup_ns = y.lookup_ns = 0;
    return memcmp(&x, &y, sizeof x) == 0;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *store = argv[1];
    test_remove_db(store);
    xksm *x = NULL;
    CHECK(xksm_open(store, &x) == XKSM_OK);

    /* corpus: placeholder word sequences with recurring phrases */
    for (int d = 0; d < NDOC; ++d) {
        char t[1024];
        size_t len = 0, n = 20 + nxt() % 20;
        for (size_t i = 0; i < n; ++i) {
            const char *w = (i % 5 == 4) ? "fused" : W[nxt() % NW];
            len += (size_t)snprintf(t + len, sizeof t - len, "%s%s", i ? " " : "", w);
        }
        xksm_memory_in in = {0};
        in.category = XKSM_CAT_SEMANTIC;
        in.text = t;
        in.text_len = len;
        xksm_id id;
        CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);
    }
    xksm_semantic_report rep;
    CHECK(xksm_semantic_build(x, NULL, &rep) == XKSM_OK);
    size_t dim = art_vocab_dim(x->art);
    CHECK(dim > 0);
    CHECK(art_infini_has(x->art, NULL, NULL) == 1);

    /* generated text: corpus-like words, punctuation, mixed case, an unknown word */
    char gen[8192];
    size_t gl = 0;
    for (int i = 0; i < 700 && gl < sizeof gen - 32; ++i) {
        const char *w = (i % 97 == 50) ? "Zyxwvut" : W[nxt() % NW];
        const char *sep = (i % 11 == 10) ? ". " : (i % 7 == 6) ? ",\n" : " ";
        gl += (size_t)snprintf(gen + gl, sizeof gen - gl, "%s%s", w, sep);
    }

    /* 1. whole vs chunked */
    static recs A, B;
    xksm_stream *s = NULL;
    CHECK(xksm_stream_open(x, &s) == XKSM_OK);
    CHECK(xksm_stream_feed(s, gen, gl, collect, &A) == XKSM_OK);
    CHECK(xksm_stream_finish(s, collect, &A) == XKSM_OK);
    xksm_stream_stats st;
    xksm_stream_get_stats(s, &st);
    int64_t ev[16];
    size_t nev = xksm_stream_evidence(s, ev, 16);
    xksm_stream_close(s);

    CHECK(xksm_stream_open(x, &s) == XKSM_OK);
    for (size_t off = 0; off < gl;) {
        size_t c = 1 + nxt() % 9;
        if (c > gl - off)
            c = gl - off;
        CHECK(xksm_stream_feed(s, gen + off, c, collect, &B) == XKSM_OK);
        off += c;
    }
    CHECK(xksm_stream_finish(s, collect, &B) == XKSM_OK);
    xksm_stream_close(s);
    CHECK(A.n == B.n && A.n > 600);
    size_t diff = 0;
    for (size_t i = 0; i < A.n && i < B.n; ++i)
        diff += !same_rec(&A.r[i], &B.r[i]);
    CHECK(diff == 0);

    /* 2. oracle: independent tokenization, direct match per position */
    static uint32_t ids[MAXTOK];
    size_t ni = 0;
    for (size_t i = 0; i < gl && ni < MAXTOK;) {
        while (i < gl && !(gen[i] == '_' || (gen[i] >= '0' && gen[i] <= '9') ||
                           (gen[i] >= 'a' && gen[i] <= 'z') || (gen[i] >= 'A' && gen[i] <= 'Z')))
            ++i;
        size_t st0 = i;
        while (i < gl && (gen[i] == '_' || (gen[i] >= '0' && gen[i] <= '9') ||
                          (gen[i] >= 'a' && gen[i] <= 'z') || (gen[i] >= 'A' && gen[i] <= 'Z')))
            ++i;
        if (i > st0)
            ids[ni++] = art_infini_tok_id(gen + st0, i - st0);
    }
    CHECK(ni == A.n);
    size_t mism = 0, matched = 0, vec = 0;
    for (size_t p = 0; p < ni && p < A.n; ++p) {
        size_t lo = p + 1 > 32 ? p + 1 - 32 : 0;
        art_infini_hit h;
        art_infini_match(x->art, ids + lo, p + 1 - lo, p - lo, 0u, &h);
        const xksm_token_aug *r = &A.r[p];
        mism += r->tok_id != ids[p] || r->bi_occ != h.bi_occ || r->tri_occ != h.tri_occ ||
                r->quad_occ != h.quad_occ || r->matched_len != h.matched_len ||
                r->occurrences != h.occurrences;
        matched += r->matched_len >= 2;
        vec += r->has_vec;
    }
    CHECK(mism == 0);
    CHECK(matched > 0 && vec > 0 && nev > 0);
    CHECK(A.r[0].ctx_cos == 0.0f); /* no prior context for the first token */

    /* 3. kernel parity on every supported tier */
    art_simd_tier tier = art_simd_detect();
    typedef float (*step_fn)(const uint16_t *, float *, size_t, float);
    step_fn fns[4] = {art_ctx_step_f16_scalar, art_ctx_step_f16_sse3, art_ctx_step_f16_sse3_f16c,
                      art_ctx_step_f16_avx2_fma_f16c};
    static const char *const names[4] = {"scalar", "sse3", "sse3+f16c", "avx2+fma+f16c"};
    double worst = 0.0;
    size_t dims[3] = {7, 33, 128};
    for (int di = 0; di < 3; ++di) {
        size_t n = dims[di];
        uint16_t v[128];
        float c0[128], cr[128], ct[128];
        for (size_t i = 0; i < n; ++i) {
            v[i] = art_f32_to_f16_scalar(((float)(nxt() % 2001) - 1000.0f) / 1000.0f);
            c0[i] = ((float)(nxt() % 2001) - 1000.0f) / 500.0f;
        }
        memcpy(cr, c0, sizeof cr);
        float dr = art_ctx_step_f16_scalar(v, cr, n, 0.85f);
        for (int t = 1; t <= (int)tier; ++t) {
            memcpy(ct, c0, sizeof ct);
            float dt = fns[t](v, ct, n, 0.85f);
            double e = fabs((double)dt - (double)dr) / (fabs((double)dr) + 1e-6);
            for (size_t i = 0; i < n; ++i) {
                double ei = fabs((double)ct[i] - (double)cr[i]);
                if (ei > e)
                    e = ei;
            }
            if (e > worst)
                worst = e;
        }
    }
    CHECK(worst < 1e-4);

    /* 4. measurement: 3 interleaved rounds per tier, 2,000,000 calls each, dim = 128 */
    printf("kernel art_ctx_step_f16, dim 128, ns/call (3 interleaved rounds):\n");
    {
        uint16_t v[128];
        float c[128];
        for (size_t i = 0; i < 128; ++i) {
            v[i] = art_f32_to_f16_scalar(((float)(nxt() % 2001) - 1000.0f) / 1000.0f);
            c[i] = 0.0f;
        }
        double ns[4][3] = {{0}};
        volatile float sink = 0.0f;
        for (int round = 0; round < 3; ++round)
            for (int t = 0; t <= (int)tier; ++t) {
                double t0 = now_s();
                for (int k = 0; k < 2000000; ++k)
                    sink += fns[t](v, c, 128, 0.85f);
                ns[t][round] = (now_s() - t0) * 1e9 / 2000000.0;
            }
        (void)sink;
        for (int t = 0; t <= (int)tier; ++t)
            printf("  %-14s %7.2f %7.2f %7.2f  (vs scalar %.2fx)\n", names[t], ns[t][0], ns[t][1],
                   ns[t][2], ns[0][1] / ns[t][1]);
    }
    printf("stream: %llu tokens, %llu matched, %llu with vector, %llu evidence ids, simd %s, "
           "%.0f ns/token mean, %llu ns max, %zu chunk-split diffs, %zu oracle mismatches, "
           "kernel worst rel err %.2e\n",
           (unsigned long long)st.tokens, (unsigned long long)st.matched,
           (unsigned long long)st.with_vec, (unsigned long long)st.evidence, st.simd,
           st.tokens ? (double)st.ns_total / (double)st.tokens : 0.0,
           (unsigned long long)st.ns_max, diff, mism, worst);

    xksm_close(x);
    test_remove_db(store);
    printf("test_stream: %d failures\n", test_failures);
    return test_failures ? 1 : 0;
}

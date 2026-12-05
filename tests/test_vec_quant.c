/* test_vec_quant.c: verify orthogonal RWHT rotation, rotated Q4 (64 B/vec) + 1-bit binary
 * (16 B/vec) slabs, adaptive F16-vs-Q4-vs-Binary dispatch, exact F16 rescoring parity,
 * secure-delete scrubbing, art_vec_rebuild_quant, backup/restore, and 256 MiB RAM buffer. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t rng = 0x123456789abcdef1ull;
static uint64_t xnext(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static float frand_sym(void)
{
    return (float)((double)(xnext() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void make_unit_vec(float v[128], int cluster)
{
    double n2 = 0.0;
    for (int d = 0; d < 128; ++d) {
        float base = (((d + cluster * 7) % 16) == 0) ? 3.5f : 0.0f; /* planted outlier spikes */
        float x = base + 0.35f * frand_sym();
        v[d] = x;
        n2 += (double)x * (double)x;
    }
    float inv = (float)(1.0 / sqrt(n2));
    for (int d = 0; d < 128; ++d)
        v[d] *= inv;
}

static float dot128(const float a[128], const float b[128])
{
    double s = 0.0;
    for (int d = 0; d < 128; ++d)
        s += (double)a[d] * (double)b[d];
    return (float)s;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    setenv("XKSM_CONFIG", "/dev/null", 1);
    const char *store = argv[1];
    test_remove_db(store);

    /* 1. Verify RWHT orthogonality (Q^T Q = I) and inner-product preservation */
    double max_ortho_err = 0.0;
    for (int t = 0; t < 200; ++t) {
        float u[128], v[128], ru[128], rv[128];
        make_unit_vec(u, t % 16);
        make_unit_vec(v, (t + 5) % 16);
        art_rot_rwht_128(u, ru);
        art_rot_rwht_128(v, rv);
        double e1 = fabs((double)dot128(u, v) - (double)dot128(ru, rv));
        double e2 = fabs((double)dot128(ru, ru) - 1.0);
        if (e1 > max_ortho_err)
            max_ortho_err = e1;
        if (e2 > max_ortho_err)
            max_ortho_err = e2;
    }
    printf("rwht_ortho_max_err = %.3e\n", max_ortho_err);
    CHECK(max_ortho_err < 1e-5);

    /* 2. Verify Q4 quantization cosine MAE against exact F32 */
    {
        float q[128];
        make_unit_vec(q, 3);
        uint64_t qbin[2];
        int8_t qe[64], qo[64];
        int32_t qbias = 0;
        art_quant_prep_query_128(q, qbin, qe, qo, &qbias);
        double q_i8_n2 = 0.0;
        for (int i = 0; i < 64; ++i)
            q_i8_n2 += (double)qe[i] * (double)qe[i] + (double)qo[i] * (double)qo[i];
        float q_i8_inv = (float)(1.0 / sqrt(q_i8_n2));

        double mae = 0.0;
        for (int i = 0; i < 1000; ++i) {
            float v[128];
            make_unit_vec(v, i % 16);
            uint64_t bin[2];
            uint8_t q4[64];
            float invn = 0.0f;
            art_quant_encode_128(v, bin, q4, &invn);
            int32_t raw = art_dot_q4_128_raw(q4, qe, qo, qbias);
            float approx = (float)raw * invn * q_i8_inv;
            float exact = dot128(q, v);
            mae += fabs((double)approx - (double)exact);
        }
        mae /= 1000.0;
        printf("q4_cosine_mae = %.5f\n", mae);
        CHECK(mae < 0.025);
    }

    /* 3. Verify 8 MiB L3 buffer + 256 MiB host RAM buffer defaults & unlimited on-disk constants */
    CHECK(XKSM_MAX_SOURCE == 0);
    CHECK(XKSM_CACHE_MB_DEFAULT == 256);
    CHECK(XKSM_CACHE_BYTES_DEFAULT == (256u << 20));
    CHECK(XKSM_L3_MB_DEFAULT == 8);
    CHECK(XKSM_L3_BYTES_DEFAULT == (8u << 20));
    xksm_config cfg;
    xksm_config_defaults(&cfg);
    CHECK(cfg.cache_mb == 256);
    CHECK(cfg.l3_buffer_mb == 8);
    CHECK(strcmp(cfg.ngram_residency, "disk") == 0);

    /* 4. Store integration with 9000 vectors (crosses 8192 adaptive Q4 threshold) */
    xksm *x = NULL;
    CHECK(xksm_open(store, &x) == XKSM_OK);
    xksm_cache_info ci;
    xksm_cache_stats(x, &ci);
    CHECK(ci.byte_limit == XKSM_CACHE_BYTES_DEFAULT);
    CHECK(xksm_get_l3_budget(x) == XKSM_L3_BYTES_DEFAULT);

    enum { NVECS = 9000 };
    xksm_id *ids = malloc(NVECS * sizeof *ids);
    CHECK(ids != NULL);
    CHECK(art_begin(x->art) == XKSM_OK);
    for (int i = 0; i < NVECS; ++i) {
        char txt[64];
        int tl = snprintf(txt, sizeof txt, "quant_item_%05d cluster_%02d", i, i % 32);
        xksm_memory_in in = {0};
        in.category = XKSM_CAT_SEMANTIC;
        in.text = txt;
        in.text_len = (size_t)tl;
        CHECK(xksm_memory_add(x, &in, &ids[i]) == XKSM_OK);
        float v[128];
        make_unit_vec(v, i % 32);
        CHECK(xksm_vector_put(x, ids[i], XKSM_SEMANTIC_MODEL, v, 128) == XKSM_OK);
    }
    CHECK(art_commit(x->art) == XKSM_OK);
    CHECK(xksm_vector_has_quant(x) == 1);

    /* Compare exact F16 vs Adaptive Q4->F16 vs 3-Stage Binary->Q4->F16 across 20 queries */
    int q4_matches = 0, bin_matches = 0, total_k = 0;
    double max_score_diff = 0.0;
    xksm_vector_opts vo = {0};
    vo.limit = 10;

    for (int qidx = 0; qidx < 20; ++qidx) {
        float q[128];
        make_unit_vec(q, qidx % 32);

        xksm_search_result rf16 = {0}, rq4 = {0}, rbin = {0};
        setenv("XKSM_FORCE_F16", "1", 1);
        unsetenv("XKSM_FORCE_Q4");
        unsetenv("XKSM_FORCE_BIN");
        CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q, 128, &vo, &rf16) == XKSM_OK);
        CHECK(rf16.count == 10);

        unsetenv("XKSM_FORCE_F16");
        CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q, 128, &vo, &rq4) == XKSM_OK);
        CHECK(rq4.count == 10);

        setenv("XKSM_FORCE_BIN", "1", 1);
        CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q, 128, &vo, &rbin) == XKSM_OK);
        CHECK(rbin.count == 10);
        unsetenv("XKSM_FORCE_BIN");

        for (size_t a = 0; a < rf16.count; ++a) {
            total_k++;
            for (size_t b = 0; b < rq4.count; ++b) {
                if (rf16.hits[a].id == rq4.hits[b].id) {
                    q4_matches++;
                    double d = fabs(rf16.hits[a].score - rq4.hits[b].score);
                    if (d > max_score_diff)
                        max_score_diff = d;
                    break;
                }
            }
            for (size_t b = 0; b < rbin.count; ++b) {
                if (rf16.hits[a].id == rbin.hits[b].id) {
                    bin_matches++;
                    double d = fabs(rf16.hits[a].score - rbin.hits[b].score);
                    if (d > max_score_diff)
                        max_score_diff = d;
                    break;
                }
            }
        }
        xksm_search_free(&rf16);
        xksm_search_free(&rq4);
        xksm_search_free(&rbin);
    }
    double r10_q4 = (double)q4_matches / (double)total_k;
    double r10_bin = (double)bin_matches / (double)total_k;
    printf("9000-vec parity: Q4 Recall@10 = %.4f (%d/%d), Bin3 Recall@10 = %.4f (%d/%d), max_exact_diff = %.2e\n",
           r10_q4, q4_matches, total_k, r10_bin, bin_matches, total_k, max_score_diff);
    CHECK(r10_q4 >= 0.99);
    CHECK(r10_bin >= 0.85);
    CHECK(max_score_diff < 1e-6);

    /* 4b. Verify real-time telemetry counters & hook injection ring buffer */
    {
        xksm_telemetry tm = {0};
        CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK);
        CHECK(tm.l3_budget_bytes == XKSM_L3_BYTES_DEFAULT);
        CHECK(tm.l3_hot_q4_bytes <= tm.l3_budget_bytes);
        CHECK(tm.ram_limit_bytes == XKSM_CACHE_BYTES_DEFAULT);
        CHECK(tm.quant_ready == 1u);
        CHECK(tm.scans_f16 >= 20u);
        CHECK(tm.scans_q4 >= 20u);
        CHECK(tm.scans_bin >= 20u);
        CHECK(tm.q4_rescores > 0u);

        xksm_hook_event he;
        memset(&he, 0, sizeof he);
        he.timestamp_us = 1793887380000000ll;
        he.latency_us = 4200u;
        he.memories_injected = 3u;
        he.chars_injected = 42u;
        he.ngram_hits = 5u;
        he.bigram_hits = 2u;
        he.oov_hits = 1u;
        he.scan_mode = 1u;
        snprintf(he.harness, sizeof he.harness, "agy");
        snprintf(he.event, sizeof he.event, "PreInvocation");
        snprintf(he.session, sizeof he.session, "sess-test-1");
        snprintf(he.query, sizeof he.query, "orthogonal rotated q4");
        snprintf(he.payload, sizeof he.payload, "INJECTED_PAYLOAD_VERBATIM_42");
        he.payload_len = (uint32_t)strlen(he.payload);
        CHECK(xksm_hook_event_record(x, &he) == XKSM_OK);

        xksm_hook_event rd[4];
        size_t rdc = 0;
        CHECK(xksm_hook_events_read(x, rd, 4, &rdc) == XKSM_OK);
        CHECK(rdc == 1u && rd[0].seq == 1u);
        CHECK(strcmp(rd[0].harness, "agy") == 0);
        CHECK(strcmp(rd[0].payload, "INJECTED_PAYLOAD_VERBATIM_42") == 0);
    }

    /* 5. Secure delete scrubs Q4 + Binary rows immediately */
    float q0[128];
    make_unit_vec(q0, 0);
    xksm_search_result rpre = {0}, rpost = {0};
    CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q0, 128, &vo, &rpre) == XKSM_OK);
    CHECK(rpre.count == 10);
    xksm_id del_id = rpre.hits[0].id;
    CHECK(xksm_memory_delete(x, del_id) == XKSM_OK);
    CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q0, 128, &vo, &rpost) == XKSM_OK);
    for (size_t i = 0; i < rpost.count; ++i)
        CHECK(rpost.hits[i].id != del_id);
    xksm_search_free(&rpre);

    /* 6. Reopen persistence, fallback when vectors.q4 absent, and xksm_vector_rebuild_quant */
    xksm_close(x);
    CHECK(xksm_open(store, &x) == XKSM_OK);
    CHECK(xksm_vector_has_quant(x) == 1);
    xksm_close(x);

    char q4path[4200];
    snprintf(q4path, sizeof q4path, "%s/vectors.q4", store);
    CHECK(unlink(q4path) == 0);
    CHECK(xksm_open(store, &x) == XKSM_OK);
    CHECK(xksm_vector_has_quant(x) == 0);
    xksm_search_result rfb = {0};
    CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q0, 128, &vo, &rfb) == XKSM_OK);
    CHECK(rfb.count == rpost.count);
    for (size_t i = 0; i < rpost.count; ++i)
        CHECK(rfb.hits[i].id == rpost.hits[i].id);
    xksm_search_free(&rfb);

    CHECK(xksm_vector_rebuild_quant(x) == XKSM_OK);
    CHECK(xksm_vector_has_quant(x) == 1);
    xksm_search_result rreb = {0};
    CHECK(xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q0, 128, &vo, &rreb) == XKSM_OK);
    CHECK(rreb.count == rpost.count);
    for (size_t i = 0; i < rpost.count; ++i)
        CHECK(rreb.hits[i].id == rpost.hits[i].id);
    xksm_search_free(&rreb);

    /* 7. Backup & restore archive preserves Q4 + Binary slabs */
    char arc[4200], rest[4200];
    snprintf(arc, sizeof arc, "%s.backup.art", store);
    snprintf(rest, sizeof rest, "%s.restored", store);
    unlink(arc);
    test_remove_db(rest);
    xksm_backup_report brep;
    CHECK(xksm_backup(x, arc, &brep) == XKSM_OK);
    CHECK(art_restore_archive(arc, rest) == XKSM_OK);
    xksm *xr = NULL;
    CHECK(xksm_open(rest, &xr) == XKSM_OK);
    CHECK(xksm_vector_has_quant(xr) == 1);
    xksm_search_result rrest = {0};
    CHECK(xksm_vector_search(xr, XKSM_SEMANTIC_MODEL, q0, 128, &vo, &rrest) == XKSM_OK);
    CHECK(rrest.count == rpost.count);
    for (size_t i = 0; i < rpost.count; ++i)
        CHECK(rrest.hits[i].id == rpost.hits[i].id);
    xksm_search_free(&rrest);
    xksm_search_free(&rpost);
    xksm_close(xr);

    free(ids);
    xksm_close(x);
    unlink(arc);
    test_remove_db(rest);
    test_remove_db(store);
    return test_report("vec_quant");
}

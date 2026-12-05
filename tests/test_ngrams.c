/* test_ngrams.c: verify real word bigram PPMI+rSVD embeddings (vocab.f16) and FastText-style
 * character 3..5-gram SGD subword embeddings (ngrams.f16), OOV morphological & compound
 * generalization, warm/cold bit-parity, and backup/restore persistence. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke.h"
#include "internal.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static double cos_sim(const float *a, const float *b, size_t d)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < d; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *store = argv[1];
    test_remove_db(store);

    xksm *x = NULL;
    CHECK(xksm_open(store, &x) == XKSM_OK);

    /* Three distinct semantic domains with morphological families & multi-word phrases.
     * Deliberately withhold OOV test forms: "reallocation", "dequantizer", "unencrypted". */
    static const char *const dom_alloc[] = {
        "memory allocator slab arena allocate pages virtual buffer pool",
        "slab allocation arenas allocated fast memory allocator chunks",
        "allocating memory buffer pool pages arena slab alignment",
        "allocates contiguous slab pages memory allocator arenas",
        "allocations tracked arena memory allocator slab pool",
        "allocator arena buffer pages allocate memory pool fast",
    };
    static const char *const dom_quant[] = {
        "vector quantization orthogonal rotation quantize four bit nibble",
        "quantized vectors cosine similarity vector quantization speed",
        "quantizing orthogonal rotated vectors four bit cache line",
        "quantizer compresses vector quantization nibble dot product",
        "quantizes unit vectors orthogonal rotation cosine recall",
        "vector quantization cache bandwidth quantized cosine score",
    };
    static const char *const dom_crypt[] = {
        "chacha20 poly1305 cipher encrypt stream authenticated nonce",
        "encrypted backup payload chacha20 poly1305 sha3 digest",
        "encrypting archive blocks cipher stream authenticated tag",
        "encryption key derivation chacha20 poly1305 post quantum",
        "encryptor seals backup cipher nonce authenticated tag",
        "chacha20 poly1305 encrypts stream authenticated digest",
    };

    CHECK(art_begin(x->art) == XKSM_OK);
    xksm_id mid = 0;
    for (int rep = 0; rep < 30; ++rep) {
        for (size_t i = 0; i < 6; ++i) {
            char buf[256];
            int n = snprintf(buf, sizeof buf, "%s tag%02d ctx%02d doc%03d", dom_alloc[i],
                             rep % 15, (rep + (int)i) % 15, rep);
            xksm_memory_in in = {0};
            in.category = XKSM_CAT_SEMANTIC;
            in.text = buf;
            in.text_len = (size_t)n;
            CHECK(xksm_memory_add(x, &in, &mid) == XKSM_OK);

            n = snprintf(buf, sizeof buf, "%s tag%02d ctx%02d doc%03d", dom_quant[i],
                         rep % 15, (rep + (int)i) % 15, rep);
            in.text = buf;
            in.text_len = (size_t)n;
            CHECK(xksm_memory_add(x, &in, &mid) == XKSM_OK);

            n = snprintf(buf, sizeof buf, "%s tag%02d ctx%02d doc%03d", dom_crypt[i],
                         rep % 15, (rep + (int)i) % 15, rep);
            in.text = buf;
            in.text_len = (size_t)n;
            CHECK(xksm_memory_add(x, &in, &mid) == XKSM_OK);
        }
    }
    CHECK(art_commit(x->art) == XKSM_OK);

    enum { DIM = 32 };
    xksm_semantic_opts so = {0};
    so.dim = DIM;
    so.min_count = 2;
    xksm_semantic_report srep;
    CHECK(xksm_semantic_build(x, &so, &srep) == XKSM_OK);
    printf("ngrams model: %zu memories, vocab %zu (unigrams+bigrams), nnz %llu\n",
           srep.memories, srep.vocab, (unsigned long long)srep.nnz);

    /* 1. Verify recurring multi-word phrases were natively trained as word bigrams in vocab.f16 */
    float bg_vec[DIM];
    uint64_t bg_cnt = 0;
    CHECK(art_vocab_lookup(x->art, "memory\x1f" "allocator", NULL, &bg_cnt, bg_vec, DIM) == 1);
    CHECK(bg_cnt >= 20);
    CHECK(art_vocab_lookup(x->art, "vector\x1f" "quantization", NULL, &bg_cnt, bg_vec, DIM) == 1);
    CHECK(bg_cnt >= 20);
    CHECK(art_vocab_lookup(x->art, "chacha20\x1f" "poly1305", NULL, &bg_cnt, bg_vec, DIM) == 1);
    CHECK(bg_cnt >= 20);

    /* 2. Verify ngrams.f16 character subword table was trained and persisted */
    uint32_t ng_dim = 0, ng_b = 0, ng_min = 0, ng_max = 0;
    CHECK(art_ngrams_has(x->art, &ng_dim, &ng_b, &ng_min, &ng_max) == 1);
    CHECK(ng_dim == DIM && ng_b >= 32768u && ng_min == 3u && ng_max == 5u);
    xksm_telemetry ng_tm = {0};
    CHECK(xksm_telemetry_get(x, &ng_tm) == XKSM_OK);
    CHECK(ng_tm.ngram_active_buckets > 0);
    CHECK(ng_tm.ngram_tokens_total > 0);
    CHECK(ng_tm.vocab_tokens_total > 0);
    CHECK(ng_tm.bigram_tokens_total > 0);
    CHECK(ng_tm.ngram_base_bytes == (64ull << 20));

    /* 3. Verify SGD reconstruction quality on trained morphological words */
    static const char *const trained_words[] = {
        "allocate", "allocated", "allocating", "allocation", "allocator",
        "quantize", "quantized", "quantizing", "quantization", "quantizer",
        "encrypt", "encrypted", "encrypting", "encryption", "encryptor"
    };
    double sum_recon = 0.0;
    int n_recon = 0;
    for (size_t i = 0; i < sizeof trained_words / sizeof trained_words[0]; ++i) {
        float wv[DIM], nv[DIM];
        if (art_vocab_lookup(x->art, trained_words[i], NULL, NULL, wv, DIM) &&
            art_ngrams_embed_word(x->art, trained_words[i], strlen(trained_words[i]), nv, DIM)) {
            sum_recon += cos_sim(wv, nv, DIM);
            n_recon++;
        }
    }
    double avg_recon = n_recon ? (sum_recon / (double)n_recon) : 0.0;
    printf("ngram_sgd_recon_cos = %.4f (n=%d)\n", avg_recon, n_recon);
    CHECK(n_recon >= 12 && avg_recon > 0.65);

    /* 4. Verify OOV morphological variants & compounds NEVER in vocab produce real domain vectors */
    CHECK(art_vocab_lookup(x->art, "reallocation", NULL, NULL, NULL, 0) == 0);
    CHECK(art_vocab_lookup(x->art, "dequantizer", NULL, NULL, NULL, 0) == 0);
    CHECK(art_vocab_lookup(x->art, "unencrypted", NULL, NULL, NULL, 0) == 0);

    float v_realloc[DIM], v_dequant[DIM], v_unenc[DIM];
    float v_alloc[DIM], v_quant[DIM], v_crypt[DIM];
    CHECK(xksm_semantic_embed(x, "reallocation", 12, v_realloc, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "dequantizer", 11, v_dequant, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "unencrypted", 11, v_unenc, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "memory allocator", 16, v_alloc, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "vector quantization", 19, v_quant, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "chacha20 poly1305", 17, v_crypt, DIM) == XKSM_OK);

    double c_ra = cos_sim(v_realloc, v_alloc, DIM);
    double c_rc = cos_sim(v_realloc, v_crypt, DIM);
    double c_dq = cos_sim(v_dequant, v_quant, DIM);
    double c_da = cos_sim(v_dequant, v_alloc, DIM);
    double c_uc = cos_sim(v_unenc, v_crypt, DIM);
    double c_uq = cos_sim(v_unenc, v_quant, DIM);
    printf("oov_cos: realloc->alloc=%.3f (vs crypt=%.3f), dequant->quant=%.3f (vs alloc=%.3f), unenc->crypt=%.3f (vs quant=%.3f)\n",
           c_ra, c_rc, c_dq, c_da, c_uc, c_uq);
    CHECK(c_ra > c_rc + 0.25);
    CHECK(c_dq > c_da + 0.25);
    CHECK(c_uc > c_uq + 0.25);

    /* 5. Pure OOV recall retrieves the right domain memories! */
    xksm_hybrid_result hr = {0};
    CHECK(xksm_semantic_recall(x, "reallocation", NULL, NULL, &hr) == XKSM_OK);
    CHECK(hr.count >= 5);
    int alloc_hits = 0;
    for (size_t i = 0; i < 5 && i < hr.count; ++i) {
        xksm_memory m;
        CHECK(xksm_memory_get(x, hr.hits[i].id, &m) == XKSM_OK);
        if (strstr(m.text, "alloc") != NULL)
            alloc_hits++;
        xksm_memory_free(&m);
    }
    printf("oov recall 'reallocation' top-5 domain hits = %d / 5\n", alloc_hits);
    CHECK(alloc_hits >= 4);
    xksm_hybrid_free(&hr);

    /* 6. Warm vs Cold bit-identical parity on both word bigrams and OOV subwords */
    float warm_bg[DIM], cold_bg[DIM], warm_oov[DIM], cold_oov[DIM];
    CHECK(xksm_semantic_embed(x, "vector quantization", 19, warm_bg, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "reallocation", 12, warm_oov, DIM) == XKSM_OK);
    xksm_close(x);

    CHECK(xksm_open(store, &x) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "vector quantization", 19, cold_bg, DIM) == XKSM_OK);
    CHECK(xksm_semantic_embed(x, "reallocation", 12, cold_oov, DIM) == XKSM_OK);
    CHECK(memcmp(warm_bg, cold_bg, sizeof warm_bg) == 0);
    CHECK(memcmp(warm_oov, cold_oov, sizeof warm_oov) == 0);

    /* 6b. Verify On-Disk F16 default vs optional Host RAM residency (always F16, never Q4) */
    {
        xksm_telemetry tm = {0};
        CHECK(strcmp(xksm_ngram_get_residency(x), "disk") == 0);
        CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK);
        CHECK(tm.ngram_in_ram == 0u);
        CHECK(tm.ngram_precision_bits == 16u);
        CHECK(tm.ram_ngram_bytes == 0u);
        CHECK(tm.ngram_embed_calls > 0u);
        CHECK(tm.ngram_word_hits > 0u);
        CHECK(tm.ngram_bigram_hits > 0u);
        CHECK(tm.ngram_oov_hits > 0u);
        CHECK(tm.ngram_queries_enhanced > 0u);

        CHECK(xksm_ngram_set_residency(x, "ram") == XKSM_OK);
        CHECK(strcmp(xksm_ngram_get_residency(x), "ram") == 0);
        CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK);
        CHECK(tm.ngram_in_ram == 1u);
        CHECK(tm.ram_ngram_bytes > 0u);
        CHECK(tm.ngram_precision_bits == 16u);

        CHECK(xksm_ngram_set_residency(x, "disk") == XKSM_OK);
        CHECK(strcmp(xksm_ngram_get_residency(x), "disk") == 0);
        CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK);
        CHECK(tm.ngram_in_ram == 0u);
        CHECK(tm.ram_ngram_bytes == 0u);
        CHECK(tm.ngram_precision_bits == 16u);

        float disk_bg[DIM], disk_oov[DIM];
        CHECK(xksm_semantic_embed(x, "vector quantization", 19, disk_bg, DIM) == XKSM_OK);
        CHECK(xksm_semantic_embed(x, "reallocation", 12, disk_oov, DIM) == XKSM_OK);
        CHECK(memcmp(warm_bg, disk_bg, sizeof warm_bg) == 0);
        CHECK(memcmp(warm_oov, disk_oov, sizeof warm_oov) == 0);

        CHECK(xksm_ngram_set_residency(x, "ram") == XKSM_OK);
        CHECK(strcmp(xksm_ngram_get_residency(x), "ram") == 0);
    }

    /* 7. Backup & restore archive preserves ngrams.f16 and bigram vocab.f16 */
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
    float rest_oov[DIM];
    CHECK(xksm_semantic_embed(xr, "reallocation", 12, rest_oov, DIM) == XKSM_OK);
    CHECK(memcmp(warm_oov, rest_oov, sizeof warm_oov) == 0);
    xksm_close(xr);

    xksm_close(x);
    unlink(arc);
    test_remove_db(rest);
    test_remove_db(store);
    return test_report("ngrams");
}

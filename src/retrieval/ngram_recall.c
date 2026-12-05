/* ngram_recall.c: Structured Multi-Order N-Gram & Dynamic Infini-Gram Recall (PTECA).
 *
 * Implements two explicit structured recall regimes strictly over Artichoke's binary slabs
 * (mgrams.f16 + ngrams.f16 + infini.idx + vectors.f16; NEVER reads plaintext .md files):
 *   - XKSM_NGRAM_MODE_BT:   Bigrams + Trigrams ONLY (w_2 = 0.375, w_3 = 0.625)
 *   - XKSM_NGRAM_MODE_FULL: Bigrams + Trigrams + Quadgrams + Dynamic Infini-grams
 *                           S_i(d)  = 0.15*R_2(d) + 0.25*R_3(d) + 0.30*R_4(d) + 0.30*R_inf(d)
 *                           S'_i(d) = S_i(d) * F(d) * C(d)
 */
#define _POSIX_C_SOURCE 200809L

#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint8_t k_nr_lut[256] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, '0','1','2','3','4','5','6','7','8','9',0,0,0,0,0,0,
    0,'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o',
    'p','q','r','s','t','u','v','w','x','y','z',0,0,0,0,'_',
    0,'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o',
    'p','q','r','s','t','u','v','w','x','y','z',0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};

typedef struct nr_tok {
    const char *ptr;
    size_t len;
    uint32_t id;
} nr_tok;

typedef struct nr_acc {
    int64_t mem_id;
    double r2;
    double r3;
    double r4;
    double r_inf;
    uint32_t bi_hits;
    uint32_t tri_hits;
    uint32_t quad_hits;
    uint32_t infini_hits;
    uint32_t infini_max_len;
    uint32_t infini_occ;
    uint32_t per_tok_embeds;
    int64_t created_us;
} nr_acc;

typedef struct nr_map {
    nr_acc *slots;
    size_t mask;
    size_t n;
} nr_map;

static int nr_map_grow(nr_map *m)
{
    size_t nc = m->mask ? (m->mask + 1u) * 2u : 256u;
    nr_acc *ns = calloc(nc, sizeof *ns);
    if (!ns)
        return 0;
    size_t nm = nc - 1u;
    for (size_t i = 0; m->slots && i <= m->mask; ++i) {
        if (m->slots[i].mem_id <= 0)
            continue;
        size_t p = ((uint64_t)m->slots[i].mem_id * 11400714819323198485ull) & nm;
        while (ns[p].mem_id > 0)
            p = (p + 1u) & nm;
        ns[p] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->mask = nm;
    return 1;
}

static nr_acc *nr_map_get(nr_map *m, int64_t mem_id)
{
    if (mem_id <= 0)
        return NULL;
    if (!m->slots || (m->n + 1u) * 10u >= (m->mask + 1u) * 7u) {
        if (!nr_map_grow(m))
            return NULL;
    }
    size_t p = ((uint64_t)mem_id * 11400714819323198485ull) & m->mask;
    for (;;) {
        if (m->slots[p].mem_id == 0) {
            m->slots[p].mem_id = mem_id;
            m->n++;
            return &m->slots[p];
        }
        if (m->slots[p].mem_id == mem_id)
            return &m->slots[p];
        p = (p + 1u) & m->mask;
    }
}

static int64_t now_us_wall(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000ll + (int64_t)(ts.tv_nsec / 1000ll);
}

static int nr_hit_desc(const void *a, const void *b)
{
    const xksm_ngram_hit *x = (const xksm_ngram_hit *)a;
    const xksm_ngram_hit *y = (const xksm_ngram_hit *)b;
    if (x->score != y->score)
        return x->score < y->score ? 1 : -1;
    if (x->infini_max_len != y->infini_max_len)
        return x->infini_max_len < y->infini_max_len ? 1 : -1;
    return x->id < y->id ? 1 : (x->id > y->id ? -1 : 0);
}

static void nr_normalize(float *v, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; ++i)
        s += (double)v[i] * (double)v[i];
    if (s > 1e-12) {
        float inv = (float)(1.0 / sqrt(s));
        for (size_t i = 0; i < n; ++i)
            v[i] *= inv;
    }
}

static double nr_dot(const float *a, const float *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; ++i)
        s += (double)a[i] * (double)b[i];
    return s;
}

static size_t tokenize_query(const char *text, nr_tok **out_toks)
{
    size_t n = strlen(text);
    size_t cap = 64u, cnt = 0;
    nr_tok *t = malloc(cap * sizeof *t);
    if (!t)
        return (size_t)-1;
    size_t i = 0;
    while (i < n && cnt < 512u) {
        while (i < n && k_nr_lut[(uint8_t)text[i]] == 0)
            ++i;
        if (i >= n)
            break;
        size_t st = i;
        while (i < n && k_nr_lut[(uint8_t)text[i]] != 0)
            ++i;
        size_t wl = i - st;
        if (wl > 64u)
            wl = 64u;
        if (cnt == cap) {
            cap *= 2u;
            nr_tok *nt = realloc(t, cap * sizeof *nt);
            if (!nt) {
                free(t);
                return (size_t)-1;
            }
            t = nt;
        }
        t[cnt].ptr = text + st;
        t[cnt].len = wl;
        t[cnt].id = art_infini_tok_id(text + st, wl);
        cnt++;
    }
    *out_toks = t;
    return cnt;
}

xksm_status xksm_ngram_recall(xksm *x, const char *text, const xksm_ngram_opts *opts,
                              xksm_ngram_result *out)
{
    if (!x || !x->art || !text || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);

    xksm_ngram_opts o = {0};
    if (opts)
        o = *opts;
    size_t limit = o.limit ? o.limit : 10u;
    if (limit > 256u)
        limit = 256u;
    double recency_days = o.recency_days > 0.0 ? o.recency_days : 30.0;
    int bt_only = (o.mode == XKSM_NGRAM_MODE_BT);
    uint32_t max_order = bt_only ? 3u : ART_INFINI_MAX_LEN;

    nr_tok *toks = NULL;
    size_t ntoks = tokenize_query(text, &toks);
    if (ntoks == (size_t)-1)
        return XKSM_ENOMEM;
    out->query_tokens = (uint64_t)ntoks;
    if (ntoks < 2u) {
        free(toks);
        return XKSM_OK;
    }

    /* Ensure infini.idx exists if memories are present and store is writable */
    if (!art_infini_has(x->art, NULL, NULL) && art_memory_slot_count(x->art) > 0)
        (void)art_infini_build(x->art);

    uint32_t *tids = malloc(ntoks * sizeof *tids);
    if (!tids) {
        free(toks);
        return XKSM_ENOMEM;
    }
    for (size_t i = 0; i < ntoks; ++i)
        tids[i] = toks[i].id;

    /* Check mgrams.f16 dimension to accumulate multi-order F16 query vector for C(d) compat */
    uint32_t mg_dim = 0;
    int has_mg = art_mgrams_has(x->art, &mg_dim, NULL, NULL, NULL) && mg_dim > 0 && mg_dim <= 512u;
    float q_mg[512], v_tmp[512];
    int q_mg_has = 0;
    if (has_mg)
        memset(q_mg, 0, mg_dim * sizeof(float));

    nr_map acc = {0};
    uint64_t infini_queries = 0;
    uint64_t total_bi = 0, total_tri = 0, total_quad = 0, total_inf = 0;
    uint64_t per_tok_emb_recalled = 0;
    uint64_t tail_hits = 0;
    uint32_t max_inf_len = 0;

    for (size_t pos = 1u; pos < ntoks; ++pos) {
        /* Per-token F16 multi-order embedding lookup (mgrams.f16: strictly IEEE-754 F16) */
        uint32_t pos_emb_hits = 0;
        if (has_mg) {
            const char *t2[2] = {toks[pos - 1u].ptr, toks[pos].ptr};
            size_t l2[2] = {toks[pos - 1u].len, toks[pos].len};
            if (art_mgrams_lookup(x->art, 2u, t2, l2, NULL, v_tmp, mg_dim)) {
                for (uint32_t d = 0; d < mg_dim; ++d)
                    q_mg[d] += 0.35f * v_tmp[d];
                pos_emb_hits++;
                q_mg_has = 1;
            }
            if (pos >= 2u) {
                const char *t3[3] = {toks[pos - 2u].ptr, toks[pos - 1u].ptr, toks[pos].ptr};
                size_t l3[3] = {toks[pos - 2u].len, toks[pos - 1u].len, toks[pos].len};
                if (art_mgrams_lookup(x->art, 3u, t3, l3, NULL, v_tmp, mg_dim)) {
                    for (uint32_t d = 0; d < mg_dim; ++d)
                        q_mg[d] += 0.55f * v_tmp[d];
                    pos_emb_hits++;
                    q_mg_has = 1;
                }
            }
            if (!bt_only && pos >= 3u) {
                const char *t4[4] = {toks[pos - 3u].ptr, toks[pos - 2u].ptr, toks[pos - 1u].ptr,
                                     toks[pos].ptr};
                size_t l4[4] = {toks[pos - 3u].len, toks[pos - 2u].len, toks[pos - 1u].len,
                                toks[pos].len};
                if (art_mgrams_lookup(x->art, 4u, t4, l4, NULL, v_tmp, mg_dim)) {
                    for (uint32_t d = 0; d < mg_dim; ++d)
                        q_mg[d] += 0.75f * v_tmp[d];
                    pos_emb_hits++;
                    q_mg_has = 1;
                }
            }
            per_tok_emb_recalled += pos_emb_hits;
        }

        /* Exact reversed-suffix-array lookup for B_i, T_i, Q_i, and dynamic Infini-gram I_i */
        art_infini_hit ih;
        infini_queries++;
        if (!art_infini_match(x->art, tids, ntoks, pos, max_order, &ih))
            continue;
        if (ih.tail_len >= 2u)
            tail_hits++;

        if (ih.bi_occ > 0 && ih.bi_n_docs > 0) {
            double r2 = 1.0 / log2(2.0 + (double)ih.bi_occ);
            total_bi++;
            for (uint32_t j = 0; j < ih.bi_n_docs; ++j) {
                nr_acc *a = nr_map_get(&acc, ih.bi_doc_ids[j]);
                if (a) {
                    a->r2 += r2;
                    a->bi_hits++;
                    a->per_tok_embeds += pos_emb_hits;
                }
            }
        }
        if (ih.tri_occ > 0 && ih.tri_n_docs > 0) {
            double r3 = 1.0 / log2(2.0 + (double)ih.tri_occ);
            total_tri++;
            for (uint32_t j = 0; j < ih.tri_n_docs; ++j) {
                nr_acc *a = nr_map_get(&acc, ih.tri_doc_ids[j]);
                if (a) {
                    a->r3 += r3;
                    a->tri_hits++;
                    a->per_tok_embeds += pos_emb_hits;
                }
            }
        }
        if (!bt_only && ih.quad_occ > 0 && ih.quad_n_docs > 0) {
            double r4 = 1.0 / log2(2.0 + (double)ih.quad_occ);
            total_quad++;
            for (uint32_t j = 0; j < ih.quad_n_docs; ++j) {
                nr_acc *a = nr_map_get(&acc, ih.quad_doc_ids[j]);
                if (a) {
                    a->r4 += r4;
                    a->quad_hits++;
                    a->per_tok_embeds += pos_emb_hits;
                }
            }
        }
        if (!bt_only && ih.matched_len >= 2u && ih.occurrences > 0 && ih.n_docs > 0) {
            double r_inf = log2(1.0 + (double)ih.matched_len) / log2(2.0 + (double)ih.occurrences);
            total_inf++;
            if (ih.matched_len > max_inf_len)
                max_inf_len = ih.matched_len;
            for (uint32_t j = 0; j < ih.n_docs; ++j) {
                nr_acc *a = nr_map_get(&acc, ih.doc_ids[j]);
                if (a) {
                    a->r_inf += r_inf;
                    a->infini_hits++;
                    if (ih.matched_len > a->infini_max_len) {
                        a->infini_max_len = ih.matched_len;
                        a->infini_occ = ih.occurrences;
                    }
                    if (a->created_us == 0)
                        a->created_us = ih.doc_ts[j];
                    a->per_tok_embeds += pos_emb_hits;
                }
            }
        }
    }

    if (q_mg_has)
        nr_normalize(q_mg, mg_dim);

    /* Record PTECA telemetry atomically */
    art_telem_record_pteca(x->art, 0ull, 0ull, 0ull, per_tok_emb_recalled, total_bi, total_tri,
                           total_quad, total_inf, infini_queries, (uint64_t)max_inf_len);

    out->per_tok_embeds_recalled = per_tok_emb_recalled;
    out->total_bi_hits = total_bi;
    out->total_tri_hits = total_tri;
    out->total_quad_hits = total_quad;
    out->total_infini_hits = total_inf;
    out->max_infini_len = max_inf_len;
    out->tail_infini_hits = tail_hits;
    art_telem_add_infini_tail_hits(x->art, tail_hits);

    free(tids);
    free(toks);

    if (acc.n == 0) {
        free(acc.slots);
        return XKSM_OK;
    }

    /* Evaluate S'_i(d) = S_i(d) * F(d) * C(d) and filter by optional ns/session */
    xksm_ngram_hit *cands = calloc(acc.n, sizeof *cands);
    if (!cands) {
        free(acc.slots);
        return XKSM_ENOMEM;
    }

    int64_t now_us = now_us_wall();
    double decay_k = log(2.0) / (recency_days * 86400.0 * 1e6);
    size_t nc = 0;
    float mem_vec[512];

    for (size_t i = 0; i <= acc.mask; ++i) {
        const nr_acc *a = &acc.slots[i];
        if (a->mem_id <= 0)
            continue;
        xksm_memory mem;
        memset(&mem, 0, sizeof mem);
        if (xksm_memory_get(x, a->mem_id, &mem) != XKSM_OK)
            continue;
        int keep = (mem.state == XKSM_STATE_ACTIVE);
        if (keep && o.ns && o.ns[0] && (!mem.ns || strcmp(mem.ns, o.ns) != 0))
            keep = 0;
        char src_uri[256] = {0};
        char sess_id[128] = {0};
        char harness_name[64] = {0};
        if (keep && mem.source_id > 0 &&
            art_source_info(x->art, mem.source_id, src_uri, sizeof src_uri, NULL) == XKSM_OK) {
            /* URI format: "<harness>:<session>:<turn>" or "<harness>://<session>/..." */
            const char *c1 = strchr(src_uri, ':');
            if (c1 && c1 > src_uri && (size_t)(c1 - src_uri) < sizeof harness_name) {
                memcpy(harness_name, src_uri, (size_t)(c1 - src_uri));
                harness_name[c1 - src_uri] = 0;
                const char *sstart = c1 + 1;
                if (sstart[0] == '/' && sstart[1] == '/')
                    sstart += 2;
                const char *s1 = strpbrk(sstart, ":/");
                size_t slen = s1 ? (size_t)(s1 - sstart) : strlen(sstart);
                if (slen >= sizeof sess_id)
                    slen = sizeof sess_id - 1u;
                memcpy(sess_id, sstart, slen);
                sess_id[slen] = 0;
            }
        }
        if (keep && o.session && o.session[0] && strcmp(sess_id, o.session) != 0)
            keep = 0;
        if (!keep) {
            xksm_memory_free(&mem);
            continue;
        }

        double raw_s = 0.0;
        if (bt_only) {
            /* Bigrams + Trigrams ONLY: normalized weights w_2 = 0.375, w_3 = 0.625 */
            raw_s = 0.375 * a->r2 + 0.625 * a->r3;
        } else {
            /* Full PTECA: w_2 = 0.15, w_3 = 0.25, w_4 = 0.30, w_inf = 0.30 */
            raw_s = 0.15 * a->r2 + 0.25 * a->r3 + 0.30 * a->r4 + 0.30 * a->r_inf;
        }
        if (raw_s <= 0.0) {
            xksm_memory_free(&mem);
            continue;
        }

        /* Freshness F(d) in [0.15, 1.0] */
        int64_t ts = mem.created_us > 0 ? mem.created_us : a->created_us;
        double age_us = (ts > 0 && now_us > ts) ? (double)(now_us - ts) : 0.0;
        double F = exp(-decay_k * age_us);
        if (F < 0.15)
            F = 0.15;

        /* Compatibility C(d): CWD project affinity + F16 multi-order embedding cosine */
        double C = 1.0;
        if (o.cwd && o.cwd[0] && harness_name[0] && sess_id[0]) {
            xksm_session_info si;
            memset(&si, 0, sizeof si);
            if (art_session_get(x->art, harness_name, sess_id, &si) == XKSM_OK) {
                if (si.cwd && strcmp(o.cwd, si.cwd) == 0)
                    C += 0.25;
                free(si.harness);
                free(si.id);
                free(si.cwd);
            }
        }
        if (q_mg_has && mg_dim > 0) {
            if (art_vec_get_f32(x->art, a->mem_id, mem_vec, mg_dim) == XKSM_OK) {
                double cosv = nr_dot(q_mg, mem_vec, mg_dim);
                if (cosv > 0.0)
                    C += 0.35 * cosv;
            }
        }

        xksm_ngram_hit *h = &cands[nc++];
        h->id = a->mem_id;
        h->raw_ngram_score = raw_s;
        h->freshness = F;
        h->compat = C;
        h->score = raw_s * F * C;
        h->bi_hits = a->bi_hits;
        h->tri_hits = a->tri_hits;
        h->quad_hits = bt_only ? 0u : a->quad_hits;
        h->infini_hits = bt_only ? 0u : a->infini_hits;
        h->infini_max_len = bt_only ? (a->tri_hits ? 3u : (a->bi_hits ? 2u : 0u)) : a->infini_max_len;
        h->infini_occ = bt_only ? 0u : a->infini_occ;
        h->per_tok_embeds = a->per_tok_embeds;
        xksm_memory_free(&mem);
    }
    free(acc.slots);

    if (nc == 0) {
        free(cands);
        return XKSM_OK;
    }

    if (nc > 1u)
        qsort(cands, nc, sizeof *cands, nr_hit_desc);
    if (nc > limit)
        nc = limit;
    out->hits = cands;
    out->count = nc;
    return XKSM_OK;
}

void xksm_ngram_free(xksm_ngram_result *r)
{
    if (!r)
        return;
    free(r->hits);
    memset(r, 0, sizeof *r);
}

/* stream.c: real-time per-token augmentation, predictive local prefetch, and 5-signal
 * PTECA observable output-stream recurrence & loop detection.
 *
 * Incremental token adapter: bytes arrive in arbitrary chunks; a token ([a-z0-9_] run, the same
 * rule infini.idx uses) is committed only when a separator byte follows it, so the unstable
 * trailing span is held back and any split of the same text produces identical records.
 *
 * Per committed token:
 *   1. id = art_infini_tok_id(token); dynamic unbounded window matched against infini.idx + tail.
 *   2. fused SIMD F16 context step (art_ctx_step_f16) + infini-gram LM P(tok | context).
 *   3. matched memories scored against updated context & accumulated as local prefetch evidence.
 *   4. PTECA output-stream recurrence tracker updates:
 *      - Signal 1: O(1) amortized rolling 4-gram self-repeat index -> exact longest repeated span.
 *      - Signal 2: 24-token sliding F32 span embeddings -> cosine similarity across consecutive spans.
 *      - Signal 3: repeated identical tool calls with unchanged env_state_hash.
 *      - Signal 4: cosine/4-gram match against recorded failed/disproven session hypotheses.
 *      - Signal 5: consecutive stagnant spans with no new entity/task-state transition.
 *
 * Visibility boundary: operates strictly on the observable API stream; cannot recover billed
 * tokens or inspect opaque private provider reasoning. Stopping/steering requires task-completion
 * evidence or a validated recovery path (otherwise caps at REASSESS). */
#define _POSIX_C_SOURCE 200809L

#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"

#include "../vector/kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STREAM_WIN_INIT 64u
#define STREAM_DIM_MAX 512u
#define STREAM_DECAY 0.85f
#define STREAM_EVID_MAX 256u
#define STREAM_SPAN_TOKS 24u
#define STREAM_HALF_TOKS 12u
#define STREAM_SPAN_RING 16u
#define STREAM_SPAN_DIM 128u
#define STREAM_TOOL_RING 32u
#define STREAM_FAIL_RING 16u
#define STREAM_REP_HASH_CAP 4096u /* power of 2 */

/* [a-z0-9_] lowercased, everything else 0 (separator): same classes as infini.idx */
static const uint8_t k_lut[256] = {
    ['0'] = '0', ['1'] = '1', ['2'] = '2', ['3'] = '3', ['4'] = '4', ['5'] = '5', ['6'] = '6',
    ['7'] = '7', ['8'] = '8', ['9'] = '9', ['_'] = '_',
    ['a'] = 'a', ['b'] = 'b', ['c'] = 'c', ['d'] = 'd', ['e'] = 'e', ['f'] = 'f', ['g'] = 'g',
    ['h'] = 'h', ['i'] = 'i', ['j'] = 'j', ['k'] = 'k', ['l'] = 'l', ['m'] = 'm', ['n'] = 'n',
    ['o'] = 'o', ['p'] = 'p', ['q'] = 'q', ['r'] = 'r', ['s'] = 's', ['t'] = 't', ['u'] = 'u',
    ['v'] = 'v', ['w'] = 'w', ['x'] = 'x', ['y'] = 'y', ['z'] = 'z',
    ['A'] = 'a', ['B'] = 'b', ['C'] = 'c', ['D'] = 'd', ['E'] = 'e', ['F'] = 'f', ['G'] = 'g',
    ['H'] = 'h', ['I'] = 'i', ['J'] = 'j', ['K'] = 'k', ['L'] = 'l', ['M'] = 'm', ['N'] = 'n',
    ['O'] = 'o', ['P'] = 'p', ['Q'] = 'q', ['R'] = 'r', ['S'] = 's', ['T'] = 't', ['U'] = 'u',
    ['V'] = 'v', ['W'] = 'w', ['X'] = 'x', ['Y'] = 'y', ['Z'] = 'z',
};

typedef struct evid {
    int64_t id;
    uint32_t hits;
    float best;
    uint8_t staged;
} evid;

typedef struct tool_rec {
    uint64_t call_hash;
    uint64_t env_hash;
} tool_rec;

typedef struct fail_rec {
    float vec[STREAM_SPAN_DIM];
    uint64_t bloom[4]; /* 256-bit 4-gram Bloom */
    uint32_t n_toks;
} fail_rec;

struct xksm_stream {
    xksm *x;
    size_t dim;
    char tok[65];
    size_t tok_n;
    uint32_t *win;
    size_t win_n;
    size_t win_cap;
    float ctx[STREAM_DIM_MAX];
    float ctx_norm2;
    uint16_t vbuf[STREAM_DIM_MAX];
    float mbuf[STREAM_DIM_MAX];
    evid ev[STREAM_EVID_MAX];
    size_t n_ev;
    xksm_stream_keep_fn keep;
    void *keep_ctx;
    xksm_stream_stats st;

    /* PTECA 5-signal output-stream recurrence detector state */
    uint32_t rep_pos[STREAM_REP_HASH_CAP]; /* 1-based end index of last 4-gram in win[] */
    uint32_t longest_repeat_len;

    float cur_span_vec[STREAM_SPAN_DIM];
    float prev_half_vec[STREAM_SPAN_DIM];
    int has_prev_half;
    uint64_t cur_span_bloom[4];
    uint64_t prev_half_bloom[4];
    uint32_t cur_span_toks;
    uint32_t cur_span_novel;
    float span_vecs[STREAM_SPAN_RING][STREAM_SPAN_DIM];
    uint32_t span_count;
    float max_span_sem_sim;
    float last_span_sem_sim;

    uint64_t seen_bloom[16]; /* 1024-bit session entity/token Bloom */
    uint32_t stagnant_spans;
    uint64_t last_env_hash;
    int env_changed_in_span;

    tool_rec tools[STREAM_TOOL_RING];
    uint32_t tool_n;
    uint32_t repeated_tool_calls;

    fail_rec fails[STREAM_FAIL_RING];
    uint32_t fail_n;
    uint32_t disproven_hits;
};

static inline uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint64_t h = 1469598103934665603ull;
    h = (h ^ a) * 1099511628211ull;
    h = (h ^ b) * 1099511628211ull;
    h = (h ^ c) * 1099511628211ull;
    h = (h ^ d) * 1099511628211ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h;
}

static inline void bloom4_set(uint64_t b[4], uint32_t h)
{
    uint32_t i1 = h & 255u;
    uint32_t i2 = (h >> 8) & 255u;
    b[i1 >> 6] |= 1ull << (i1 & 63u);
    b[i2 >> 6] |= 1ull << (i2 & 63u);
}

static inline int bloom4_overlap(const uint64_t a[4], const uint64_t b[4])
{
    int bits = 0;
    for (int i = 0; i < 4; ++i)
        bits += __builtin_popcountll(a[i] & b[i]);
    return bits;
}

static inline int seen_bloom_test_and_set(uint64_t b[16], uint32_t tok_id)
{
    uint32_t i1 = tok_id & 1023u;
    uint32_t i2 = (tok_id >> 10) & 1023u;
    uint64_t m1 = 1ull << (i1 & 63u);
    uint64_t m2 = 1ull << (i2 & 63u);
    int was = ((b[i1 >> 6] & m1) != 0ull) && ((b[i2 >> 6] & m2) != 0ull);
    b[i1 >> 6] |= m1;
    b[i2 >> 6] |= m2;
    return !was; /* 1 if novel */
}

static void normalize_vec(float *v, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; ++i)
        s += (double)v[i] * (double)v[i];
    if (s > 1e-12) {
        float inv = (float)(1.0 / sqrt(s));
        for (size_t i = 0; i < d; ++i)
            v[i] *= inv;
    }
}

static void add_tok_to_span_vec(xksm_stream *s, float dst[STREAM_SPAN_DIM], const char *tok,
                                size_t wl, uint32_t tok_id)
{
    size_t d = s->dim > 0 && s->dim <= STREAM_SPAN_DIM ? s->dim : 0u;
    if (d > 0 && art_vocab_lookup_f16(s->x->art, tok, wl, s->vbuf, d)) {
        float tmp[STREAM_SPAN_DIM];
        art_f16_to_f32_vec(s->vbuf, tmp, d);
        for (size_t i = 0; i < d; ++i)
            dst[i] += tmp[i];
    } else {
        /* Deterministic signed random-projection fallback (works with or without vocab.f16) */
        uint32_t h1 = tok_id;
        uint32_t h2 = tok_id * 2654435761u;
        dst[h1 & (STREAM_SPAN_DIM - 1u)] += (h1 & 0x80000000u) ? 1.0f : -1.0f;
        dst[(h2 >> 16) & (STREAM_SPAN_DIM - 1u)] += (h2 & 0x8000u) ? 0.7071f : -0.7071f;
    }
}

static void finalize_span(xksm_stream *s)
{
    if (s->cur_span_toks == 0u)
        return;

    /* 50%-overlapping stride-12 half-span hop: combine prev_half + cur_half into a 24-token
     * window and compare ONLY against disjoint prior spans (k >= 2) to eliminate phase drift
     * on arbitrary loop periods without ever introducing self-overlap false positives. */
    if (!s->has_prev_half) {
        memcpy(s->prev_half_vec, s->cur_span_vec, sizeof s->prev_half_vec);
        memcpy(s->prev_half_bloom, s->cur_span_bloom, sizeof s->prev_half_bloom);
        s->has_prev_half = 1;
        memset(s->cur_span_vec, 0, sizeof s->cur_span_vec);
        memset(s->cur_span_bloom, 0, sizeof s->cur_span_bloom);
        s->cur_span_toks = 0u;
        s->cur_span_novel = 0u;
        s->env_changed_in_span = 0;
        return;
    }

    float v[STREAM_SPAN_DIM];
    for (size_t i = 0; i < STREAM_SPAN_DIM; ++i)
        v[i] = s->prev_half_vec[i] + s->cur_span_vec[i];
    normalize_vec(v, STREAM_SPAN_DIM);

    uint64_t full_bloom[4];
    for (int i = 0; i < 4; ++i)
        full_bloom[i] = s->prev_half_bloom[i] | s->cur_span_bloom[i];

    /* Signal 2: semantic similarity against disjoint prior 24-token spans (k >= 2) */
    uint32_t look = s->span_count < 12u ? s->span_count : 12u;
    float best_sim = 0.0f;
    for (uint32_t k = 2u; k <= look; ++k) {
        uint32_t idx = (s->span_count - k) & (STREAM_SPAN_RING - 1u);
        float c = xksm__dot_f32(v, s->span_vecs[idx], STREAM_SPAN_DIM);
        if (k == 2u)
            s->last_span_sem_sim = c;
        if (c > best_sim)
            best_sim = c;
    }
    if (best_sim > s->max_span_sem_sim)
        s->max_span_sem_sim = best_sim;
    memcpy(s->span_vecs[s->span_count & (STREAM_SPAN_RING - 1u)], v, sizeof v);
    s->span_count++;

    /* Signal 4: check against previously disproven / failed hypotheses */
    uint32_t fn = s->fail_n < STREAM_FAIL_RING ? s->fail_n : STREAM_FAIL_RING;
    for (uint32_t fi = 0u; fi < fn; ++fi) {
        float c = xksm__dot_f32(v, s->fails[fi].vec, STREAM_SPAN_DIM);
        int ov = bloom4_overlap(full_bloom, s->fails[fi].bloom);
        if (c >= 0.80f || (c >= 0.62f && ov >= 4)) {
            s->disproven_hits++;
            break;
        }
    }

    /* Signal 5: absence of new task-state transitions / novel entities */
    float nov_ratio = (float)s->cur_span_novel / (float)s->cur_span_toks;
    if (s->span_count > 1u && !s->env_changed_in_span && nov_ratio < 0.15f)
        s->stagnant_spans++;
    else if (s->env_changed_in_span || nov_ratio >= 0.25f)
        s->stagnant_spans = 0u;

    /* Slide half-window forward */
    memcpy(s->prev_half_vec, s->cur_span_vec, sizeof s->prev_half_vec);
    memcpy(s->prev_half_bloom, s->cur_span_bloom, sizeof s->prev_half_bloom);
    memset(s->cur_span_vec, 0, sizeof s->cur_span_vec);
    memset(s->cur_span_bloom, 0, sizeof s->cur_span_bloom);
    s->cur_span_toks = 0u;
    s->cur_span_novel = 0u;
    s->env_changed_in_span = 0;
}

void xksm_stream_set_filter(xksm_stream *s, xksm_stream_keep_fn keep, void *ctx)
{
    if (s) {
        s->keep = keep;
        s->keep_ctx = ctx;
    }
}

static uint32_t take_kept(const xksm_stream *s, const int64_t *src, uint32_t n, xksm_token_aug *a)
{
    uint32_t k = 0;
    for (uint32_t i = 0; i < n && k < XKSM_TOKEN_MEMS; ++i)
        if (!s->keep || s->keep(s->keep_ctx, src[i]))
            a->mem_ids[k++] = src[i];
    return k;
}

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

xksm_status xksm_stream_open(xksm *x, xksm_stream **out)
{
    if (!x || !x->art || !out)
        return XKSM_EINVAL;
    xksm_stream *s = calloc(1, sizeof *s);
    if (!s)
        return XKSM_ENOMEM;
    s->x = x;
    size_t d = art_vocab_dim(x->art);
    s->dim = (d > 0 && d <= STREAM_DIM_MAX) ? d : 0;
    s->st.simd = art_simd_name();
    *out = s;
    return XKSM_OK;
}

static void evid_add(xksm_stream *s, int64_t id, float score)
{
    for (size_t i = 0; i < s->n_ev; ++i) {
        if (s->ev[i].id == id) {
            s->ev[i].hits++;
            if (score > s->ev[i].best)
                s->ev[i].best = score;
            return;
        }
    }
    if (s->n_ev < STREAM_EVID_MAX) {
        s->ev[s->n_ev++] = (evid){id, 1u, score, 0u};
        s->st.evidence = s->n_ev;
    }
}

static void commit(xksm_stream *s, xksm_token_cb cb, void *cbx)
{
    uint64_t t0 = now_ns();
    size_t wl = s->tok_n > 64u ? 64u : s->tok_n;
    xksm_token_aug a;
    memset(&a, 0, sizeof a);
    a.pos = s->st.tokens;
    a.tok_id = art_infini_tok_id(s->tok, wl);
    a.text_len = (uint32_t)wl;
    memcpy(a.text, s->tok, wl < XKSM_TOKEN_TEXT - 1u ? wl : XKSM_TOKEN_TEXT - 1u);

    /* 1. dynamic unbounded window of committed token ids, this token last */
    if (s->win_n == s->win_cap) {
        size_t ncap = s->win_cap ? s->win_cap * 2u : STREAM_WIN_INIT;
        uint32_t *nw = realloc(s->win, ncap * sizeof *nw);
        if (nw) {
            s->win = nw;
            s->win_cap = ncap;
        } else if (s->win_n > 0) {
            memmove(s->win, s->win + 1, (s->win_n - 1u) * sizeof s->win[0]);
            s->win_n--;
        }
    }
    if (s->win && s->win_n < s->win_cap)
        s->win[s->win_n++] = a.tok_id;

    /* 1b. PTECA Signal 1: O(1) rolling 4-gram self-repeat detector over observable stream */
    if (s->win_n >= 4u) {
        size_t cur = s->win_n - 1u;
        uint32_t h = hash4(s->win[cur - 3u], s->win[cur - 2u], s->win[cur - 1u], s->win[cur]);
        bloom4_set(s->cur_span_bloom, h);
        uint32_t slot = h & (STREAM_REP_HASH_CAP - 1u);
        uint32_t prev1 = s->rep_pos[slot];
        if (prev1 > 0u) {
            size_t prev = (size_t)(prev1 - 1u);
            if (prev + 3u < cur && s->win[prev] == s->win[cur] &&
                s->win[prev - 1u] == s->win[cur - 1u] && s->win[prev - 2u] == s->win[cur - 2u] &&
                s->win[prev - 3u] == s->win[cur - 3u]) {
                uint32_t len = 4u;
                size_t p = prev - 3u;
                size_t c = cur - 3u;
                /* Extend backward up to non-overlapping boundary */
                while (p > 0u && c > prev + 1u && s->win[p - 1u] == s->win[c - 1u] && len < 4096u) {
                    --p;
                    --c;
                    ++len;
                }
                if (len > s->longest_repeat_len)
                    s->longest_repeat_len = len;
            }
        }
        s->rep_pos[slot] = (uint32_t)(cur + 1u);
    }

    /* 1c. PTECA Signal 2 & 5 span accumulation */
    if (seen_bloom_test_and_set(s->seen_bloom, a.tok_id))
        s->cur_span_novel++;
    add_tok_to_span_vec(s, s->cur_span_vec, s->tok, wl, a.tok_id);
    s->cur_span_toks++;
    if (s->cur_span_toks >= STREAM_HALF_TOKS)
        finalize_span(s);

    art_infini_hit h = {0};
    if (s->win_n > 0 && art_infini_match(s->x->art, s->win, s->win_n, s->win_n - 1u, 0u, &h)) {
        if ((a.n_mems = take_kept(s, h.doc_ids, h.n_docs, &a)) != 0) {
            a.matched_len = h.matched_len;
            a.occurrences = h.occurrences;
        } else if (h.matched_len > 4u &&
                   (a.n_mems = take_kept(s, h.quad_doc_ids, h.quad_n_docs, &a))) {
            a.matched_len = 4u;
            a.occurrences = h.quad_occ;
        } else if (h.matched_len > 3u &&
                   (a.n_mems = take_kept(s, h.tri_doc_ids, h.tri_n_docs, &a))) {
            a.matched_len = 3u;
            a.occurrences = h.tri_occ;
        } else if (h.matched_len > 2u &&
                   (a.n_mems = take_kept(s, h.bi_doc_ids, h.bi_n_docs, &a))) {
            a.matched_len = 2u;
            a.occurrences = h.bi_occ;
        }
    }
    a.bi_occ = h.bi_occ;
    a.tri_occ = h.tri_occ;
    a.quad_occ = h.quad_occ;
    a.tail_len = h.tail_len;
    a.uni_occ = h.uni_occ;
    {
        art_infini_lm lm;
        if (s->win_n > 0 && art_infini_lm_at(s->x->art, s->win, s->win_n, s->win_n - 1u, &lm)) {
            a.inf_n = lm.eff_n;
            a.inf_prob = (float)lm.prob;
        }
    }

    /* 2. fused SIMD context step over raw F16 word vector */
    if (s->dim && art_vocab_lookup_f16(s->x->art, s->tok, wl, s->vbuf, s->dim)) {
        float prior = s->ctx_norm2;
        float dot = art_ctx_step_f16(s->vbuf, s->ctx, s->dim, STREAM_DECAY);
        a.ctx_cos = prior > 1e-12f ? dot / sqrtf(prior) : 0.0f;
        s->ctx_norm2 = STREAM_DECAY * STREAM_DECAY * prior + 2.0f * STREAM_DECAY * dot + 1.0f;
        a.has_vec = 1u;
        s->st.with_vec++;
    }

    /* 3. memories of longest match scored against updated context; 4. local evidence cache */
    float inv = s->ctx_norm2 > 1e-12f ? 1.0f / sqrtf(s->ctx_norm2) : 0.0f;
    for (uint32_t i = 0; i < a.n_mems; ++i) {
        if (s->dim && inv > 0.0f &&
            art_vec_get_f32(s->x->art, a.mem_ids[i], s->mbuf, s->dim) == XKSM_OK)
            a.mem_cos[i] = xksm__dot_f32(s->mbuf, s->ctx, s->dim) * inv;
        evid_add(s, a.mem_ids[i], a.mem_cos[i]);
    }

    a.lookup_ns = now_ns() - t0;
    s->st.tokens++;
    s->st.matched += a.matched_len >= 2u;
    s->st.ns_total += a.lookup_ns;
    if (a.lookup_ns > s->st.ns_max)
        s->st.ns_max = a.lookup_ns;
    s->tok_n = 0;
    if (cb)
        cb(cbx, &a);
}

xksm_status xksm_stream_feed(xksm_stream *s, const char *bytes, size_t n, xksm_token_cb cb,
                             void *cbx)
{
    if (!s || (!bytes && n))
        return XKSM_EINVAL;
    s->st.bytes += n;
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = k_lut[(uint8_t)bytes[i]];
        if (c) {
            if (s->tok_n < 64u)
                s->tok[s->tok_n] = (char)c;
            s->tok_n++;
        } else if (s->tok_n) {
            commit(s, cb, cbx);
        }
    }
    return XKSM_OK;
}

xksm_status xksm_stream_finish(xksm_stream *s, xksm_token_cb cb, void *cbx)
{
    if (!s)
        return XKSM_EINVAL;
    if (s->tok_n)
        commit(s, cb, cbx);
    if (s->cur_span_toks >= 8u)
        finalize_span(s);
    if (s->st.tokens)
        art_telem_record_pteca(s->x->art, 0ull, s->st.tokens, 0ull, s->st.with_vec, 0ull, 0ull,
                               0ull, 0ull, 0ull, 0ull);
    return XKSM_OK;
}

static int evid_cmp(const void *pa, const void *pb)
{
    const evid *a = pa, *b = pb;
    if (a->hits != b->hits)
        return a->hits < b->hits ? 1 : -1;
    if (a->best != b->best)
        return a->best < b->best ? 1 : -1;
    return a->id < b->id ? -1 : (a->id > b->id);
}

size_t xksm_stream_evidence(const xksm_stream *s, int64_t *ids, size_t cap)
{
    if (!s || !ids || !cap || !s->n_ev)
        return 0;
    evid tmp[STREAM_EVID_MAX];
    memcpy(tmp, s->ev, s->n_ev * sizeof tmp[0]);
    qsort(tmp, s->n_ev, sizeof tmp[0], evid_cmp);
    size_t n = s->n_ev < cap ? s->n_ev : cap;
    for (size_t i = 0; i < n; ++i)
        ids[i] = tmp[i].id;
    return n;
}

/* Demand-paged semantic memory: speculatively pull top streaming candidates into local Tier-1
 * RAM cache (zero cloud API tokens consumed). Returns number of newly staged records. */
size_t xksm_stream_prefetch_stage(xksm_stream *s)
{
    if (!s || !s->x || !s->n_ev)
        return 0;
    size_t newly_staged = 0;
    for (size_t i = 0; i < s->n_ev; ++i) {
        if (s->ev[i].staged)
            continue;
        xksm_memory m;
        if (xksm_memory_get(s->x, s->ev[i].id, &m) == XKSM_OK) {
            xksm_memory_free(&m);
            s->ev[i].staged = 1u;
            newly_staged++;
        }
    }
    if (newly_staged)
        art_telem_record_opt_prefetch(s->x->art, (uint64_t)newly_staged, 0ull, 0ull);
    return newly_staged;
}

/* Selective transmission gate at a supported request boundary: promote high-utility unseen
 * staged candidates and discard unnecessary ones locally. */
size_t xksm_stream_prefetch_commit(xksm_stream *s, float min_score, const xksm_id *already_sent,
                                   size_t n_sent, xksm_prefetch_item *out, size_t cap)
{
    if (!s || !s->x || !s->n_ev)
        return 0;
    evid tmp[STREAM_EVID_MAX];
    memcpy(tmp, s->ev, s->n_ev * sizeof tmp[0]);
    qsort(tmp, s->n_ev, sizeof tmp[0], evid_cmp);

    size_t written = 0, promoted = 0, discarded = 0;
    for (size_t i = 0; i < s->n_ev; ++i) {
        int dup = 0;
        for (size_t j = 0; already_sent && j < n_sent; ++j) {
            if (already_sent[j] == tmp[i].id) {
                dup = 1;
                break;
            }
        }
        /* Utility blends semantic cosine + multi-hit recurrence confirmation */
        float eff = tmp[i].best + (tmp[i].hits >= 2u ? 0.25f : 0.0f) +
                    (s->dim == 0u && tmp[i].hits >= 1u ? 0.45f : 0.0f);
        int keep = !dup && (eff >= min_score) && (cap == 0 || promoted < cap);
        if (keep) {
            promoted++;
            if (out && written < cap)
                out[written++] = (xksm_prefetch_item){tmp[i].id, eff, tmp[i].hits, 1};
        } else {
            discarded++;
        }
    }
    art_telem_record_opt_prefetch(s->x->art, 0ull, (uint64_t)promoted, (uint64_t)discarded);
    return written;
}

void xksm_stream_record_tool_call(xksm_stream *s, const char *tool_name, const char *args,
                                  uint64_t env_state_hash)
{
    if (!s || !tool_name)
        return;
    uint64_t ch = xksm__fnv64(tool_name, strlen(tool_name));
    if (args && *args)
        ch ^= xksm__fnv64(args, strlen(args)) * 0x9e3779b97f4a7c15ull;

    if (s->tool_n > 0u && env_state_hash != s->last_env_hash)
        s->env_changed_in_span = 1;
    s->last_env_hash = env_state_hash;

    uint32_t lim = s->tool_n < STREAM_TOOL_RING ? s->tool_n : STREAM_TOOL_RING;
    int repeated = 0;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (s->tools[i].call_hash == ch && s->tools[i].env_hash == env_state_hash) {
            repeated = 1;
            break;
        }
    }
    if (repeated)
        s->repeated_tool_calls++;
    s->tools[s->tool_n & (STREAM_TOOL_RING - 1u)] = (tool_rec){ch, env_state_hash};
    s->tool_n++;
}

void xksm_stream_record_failed_attempt(xksm_stream *s, const char *hypothesis_text, size_t len)
{
    if (!s || !hypothesis_text || len == 0u)
        return;
    fail_rec *fr = &s->fails[s->fail_n & (STREAM_FAIL_RING - 1u)];
    memset(fr, 0, sizeof *fr);
    uint32_t prev[3] = {0, 0, 0};
    uint32_t nt = 0;
    size_t i = 0;
    while (i < len) {
        while (i < len && !k_lut[(uint8_t)hypothesis_text[i]])
            ++i;
        size_t st = i;
        char w[65];
        size_t wl = 0;
        while (i < len && k_lut[(uint8_t)hypothesis_text[i]]) {
            if (wl < 64u)
                w[wl++] = (char)k_lut[(uint8_t)hypothesis_text[i]];
            ++i;
        }
        if (wl == 0u)
            break;
        uint32_t tid = art_infini_tok_id(w, wl);
        add_tok_to_span_vec(s, fr->vec, w, wl, tid);
        if (nt >= 3u)
            bloom4_set(fr->bloom, hash4(prev[0], prev[1], prev[2], tid));
        prev[0] = prev[1];
        prev[1] = prev[2];
        prev[2] = tid;
        nt++;
        (void)st;
    }
    fr->n_toks = nt;
    normalize_vec(fr->vec, STREAM_SPAN_DIM);
    s->fail_n++;
}

void xksm_stream_check_recurrence(xksm_stream *s, int has_completion_evidence,
                                  int has_validated_recovery, xksm_recurrence_report *out)
{
    if (!out)
        return;
    memset(out, 0, sizeof *out);
    snprintf(out->visibility_note, sizeof out->visibility_note,
             "Observable API stream only; cannot recover billed tokens or inspect private reasoning");
    if (!s) {
        out->verdict = XKSM_REC_CONTINUE;
        snprintf(out->action, sizeof out->action, "continue: no active stream");
        return;
    }
    /* Evaluate trailing partial span non-destructively if >= 12 tokens accumulated */
    float eff_sem_sim = s->max_span_sem_sim;
    uint32_t eff_disproven = s->disproven_hits;
    if (s->cur_span_toks >= 6u && s->has_prev_half) {
        float v[STREAM_SPAN_DIM];
        for (size_t i = 0; i < STREAM_SPAN_DIM; ++i)
            v[i] = s->prev_half_vec[i] + s->cur_span_vec[i];
        normalize_vec(v, STREAM_SPAN_DIM);
        if (s->span_count >= 2u) {
            uint32_t idx = (s->span_count - 2u) & (STREAM_SPAN_RING - 1u);
            float c = xksm__dot_f32(v, s->span_vecs[idx], STREAM_SPAN_DIM);
            if (c > eff_sem_sim)
                eff_sem_sim = c;
        }
        uint64_t fb[4];
        for (int i = 0; i < 4; ++i)
            fb[i] = s->prev_half_bloom[i] | s->cur_span_bloom[i];
        uint32_t fn = s->fail_n < STREAM_FAIL_RING ? s->fail_n : STREAM_FAIL_RING;
        for (uint32_t fi = 0u; fi < fn; ++fi) {
            float c = xksm__dot_f32(v, s->fails[fi].vec, STREAM_SPAN_DIM);
            int ov = bloom4_overlap(fb, s->fails[fi].bloom);
            if (c >= 0.80f || (c >= 0.62f && ov >= 4)) {
                eff_disproven++;
                break;
            }
        }
    }

    out->longest_repeat_len = s->longest_repeat_len;
    out->span_sem_sim = eff_sem_sim;
    out->repeated_tool_calls = s->repeated_tool_calls;
    out->disproven_hits = eff_disproven;
    out->stagnant_spans = s->stagnant_spans;

    uint32_t sigs = 0u;
    if (out->longest_repeat_len >= 8u)
        sigs++;
    if (out->span_sem_sim >= 0.85f)
        sigs++;
    if (out->repeated_tool_calls >= 2u)
        sigs++;
    if (out->disproven_hits >= 1u)
        sigs++;
    if (out->stagnant_spans >= 2u)
        sigs++;
    out->signals_fired = sigs;

    int sustained = (sigs >= 2u) || (out->longest_repeat_len >= 16u) || (out->disproven_hits >= 1u);
    if (sigs == 0u) {
        out->verdict = XKSM_REC_CONTINUE;
        snprintf(out->action, sizeof out->action, "continue: novel useful information");
    } else if (!sustained) {
        out->verdict = XKSM_REC_WARN;
        snprintf(out->action, sizeof out->action, "advisory: early recurrence signal (%u/5)", sigs);
    } else if (has_completion_evidence || has_validated_recovery) {
        out->verdict = XKSM_REC_INTERVENE;
        if (has_completion_evidence)
            snprintf(out->action, sizeof out->action,
                     "finish: task-completion evidence verified (%u/5 signals)", sigs);
        else
            snprintf(out->action, sizeof out->action,
                     "steer/restart: validated recovery path ready (%u/5 signals)", sigs);
    } else {
        out->verdict = XKSM_REC_REASSESS;
        out->safety_gate_blocked = 1;
        snprintf(out->action, sizeof out->action,
                 "reassess: sustained loop (%u/5); stop gated without completion/recovery", sigs);
    }

    if (s->x && s->x->art)
        art_telem_record_opt_recurrence(s->x->art, (uint32_t)out->verdict,
                                        (uint64_t)out->longest_repeat_len,
                                        (uint64_t)out->repeated_tool_calls,
                                        (uint64_t)out->disproven_hits);
}

void xksm_stream_get_stats(const xksm_stream *s, xksm_stream_stats *out)
{
    if (s && out)
        *out = s->st;
}

void xksm_stream_close(xksm_stream *s)
{
    if (s)
        free(s->win);
    free(s);
}

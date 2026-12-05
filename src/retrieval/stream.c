/* stream.c: real-time per-token augmentation of streamed (generated) text.
 *
 * Incremental token adapter: bytes arrive in arbitrary chunks; a token ([a-z0-9_] run, the same
 * rule infini.idx uses) is committed only when a separator byte follows it, so the unstable
 * trailing span is held back and any split of the same text produces identical records.
 *
 * Per committed token, in this order:
 *   1. id = art_infini_tok_id(token); a 32-token window ending at this token is matched against
 *      infini.idx + the live tail tier: exact 2/3/4-gram occurrences, longest k-gram, its ids.
 *   2. the token's F16 word vector (vocab.f16, copied raw) goes through art_ctx_step_f16, one
 *      fused SIMD pass: c = v . ctx (prior context), ctx = DECAY * ctx + v. |ctx|^2 is carried
 *      algebraically (|d c + v|^2 = d^2 |c|^2 + 2 d (c . v) + |v|^2, |v| = 1 for row-normalized
 *      vocab vectors), so the cosine costs no extra pass over ctx.
 *   3. each memory holding the longest k-gram is scored by cosine to the updated context.
 *   4. matched memories accumulate as pending evidence (count and best score per id).
 * Nothing here talks to a model: evidence is delivered at the next request boundary. */
#define _POSIX_C_SOURCE 200809L

#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"

#include "../vector/kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STREAM_WIN_INIT 64u /* initial dynamic heap window for unbounded infini-gram queries */
#define STREAM_DIM_MAX 512u
#define STREAM_DECAY 0.85f
#define STREAM_EVID_MAX 256u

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
} evid;

struct xksm_stream {
    xksm *x;
    size_t dim;                  /* vocab dimension, 0 = no vocab.f16 */
    char tok[65];                /* pending (uncommitted) token bytes, lowercase, capped at 64 */
    size_t tok_n;                /* bytes of the pending token seen (may exceed 64) */
    uint32_t *win;               /* committed token ids, oldest first (heap-grown, unbounded) */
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
};

void xksm_stream_set_filter(xksm_stream *s, xksm_stream_keep_fn keep, void *ctx)
{
    if (s) {
        s->keep = keep;
        s->keep_ctx = ctx;
    }
}

/* copy the kept ids of src into a (up to XKSM_TOKEN_MEMS); returns how many were kept */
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
        s->ev[s->n_ev++] = (evid){id, 1u, score};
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
    art_infini_hit h = {0};
    if (s->win_n > 0 && art_infini_match(s->x->art, s->win, s->win_n, s->win_n - 1u, 0u, &h)) {
        /* longest n-gram with a kept memory: the longest match, then 4-, 3-, 2-gram */
        if ((a.n_mems = take_kept(s, h.doc_ids, h.n_docs, &a)) != 0) {
            a.matched_len = h.matched_len;
            a.occurrences = h.occurrences;
        } else if (h.matched_len > 4u && (a.n_mems = take_kept(s, h.quad_doc_ids, h.quad_n_docs, &a))) {
            a.matched_len = 4u;
            a.occurrences = h.quad_occ;
        } else if (h.matched_len > 3u && (a.n_mems = take_kept(s, h.tri_doc_ids, h.tri_n_docs, &a))) {
            a.matched_len = 3u;
            a.occurrences = h.tri_occ;
        } else if (h.matched_len > 2u && (a.n_mems = take_kept(s, h.bi_doc_ids, h.bi_n_docs, &a))) {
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
        art_infini_lm lm; /* infini-gram LM over the window: effective n and P(token | context) */
        if (s->win_n > 0 && art_infini_lm_at(s->x->art, s->win, s->win_n, s->win_n - 1u, &lm)) {
            a.inf_n = lm.eff_n;
            a.inf_prob = (float)lm.prob;
        }
    }

    /* 2. fused SIMD context step over the raw F16 word vector */
    if (s->dim && art_vocab_lookup_f16(s->x->art, s->tok, wl, s->vbuf, s->dim)) {
        float prior = s->ctx_norm2;
        float dot = art_ctx_step_f16(s->vbuf, s->ctx, s->dim, STREAM_DECAY);
        a.ctx_cos = prior > 1e-12f ? dot / sqrtf(prior) : 0.0f;
        s->ctx_norm2 = STREAM_DECAY * STREAM_DECAY * prior + 2.0f * STREAM_DECAY * dot + 1.0f;
        a.has_vec = 1u;
        s->st.with_vec++;
    }

    /* 3. memories of the longest match scored against the updated context; 4. evidence */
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

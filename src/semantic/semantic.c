/* semantic.c: count-based semantic model built from the store's own memories.
 *   tokens -> vocabulary (min count) -> harmonic-window co-occurrence with deterministic
 *   subsampling weights -> PPMI with context distribution smoothing -> randomized SVD ->
 *   word vectors (U + V) Sigma^0.5, row-normalized -> SIF memory vectors minus the first
 *   principal component -> memory_vec under XKSM_SEMANTIC_MODEL.
 * Cold single-query invocations (x->sem == NULL) use O(query_words) point lookups via
 * semantic_vocab(word) and semantic_vocab(id) + mmap'd .ptgt, producing bit-identical
 * embeddings without scanning the full vocabulary table. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "pool.h"
#include "../scheduler/scheduler.h"

#include "../vector/backend.h"
#include "../vector/kernels.h"
#include "port.h"
#include "rsvd.h"
#include "sparse.h"
#ifdef XKSM_HAVE_OPENCL
#include "../../backends/opencl/ocl_rsvd.h"
#endif

#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAXTOK 64
#define MAXBG 130
#define ART_BIGRAM_SEP '\x1f'
#define NGRAM_MIN 3u
#define NGRAM_MAX 5u
#define NGRAM_BASE_BUCKETS_128 262144u /* 262,144 * 128 * 2 B = 64.00 MiB F16 base */
#define NGRAM_BASE_BUCKETS_SMALL 32768u
#define NGRAM_MAX_BUCKETS (1u << 23)   /* grows dynamically up to 8M buckets (2 GiB F16) */
#define NGRAM_EPOCHS 6
#define BIGRAM_BASE_CAP 32768u         /* base cap; grows dynamically with vocab size */

/* ---- vocabulary: open addressing over an arena of NUL-terminated words ---------- */
typedef struct vocab {
    char *arena;
    size_t used, cap;
    uint64_t *off;     /* word i starts at arena + off[i] */
    uint64_t *count;
    uint32_t n, ncap;
    uint32_t *slot;    /* table of word index + 1; 0 = empty */
    uint32_t mask;
} vocab;

static int vocab_grow_table(vocab *v)
{
    uint32_t nm = v->mask ? 2u * (v->mask + 1u) - 1u : 1023u;
    uint32_t *ns = calloc((size_t)nm + 1u, sizeof *ns);
    if (!ns)
        return 0;
    for (uint32_t i = 0; i < v->n; ++i) {
        const char *w = v->arena + v->off[i];
        uint32_t h = (uint32_t)xksm__fnv64_str(w) & nm;
        while (ns[h])
            h = (h + 1u) & nm;
        ns[h] = i + 1u;
    }
    free(v->slot);
    v->slot = ns;
    v->mask = nm;
    return 1;
}

static int vocab_reserve(vocab *v, uint32_t want_n, size_t want_arena)
{
    if (want_n > v->ncap) {
        uint64_t *o = realloc(v->off, (size_t)want_n * sizeof *o);
        if (o)
            v->off = o;
        uint64_t *c = realloc(v->count, (size_t)want_n * sizeof *c);
        if (c)
            v->count = c;
        if (!o || !c)
            return 0;
        v->ncap = want_n;
    }
    if (want_arena > v->cap) {
        char *a = realloc(v->arena, want_arena);
        if (!a)
            return 0;
        v->arena = a;
        v->cap = want_arena;
    }
    if (want_n > 0 && (!v->slot || (uint64_t)want_n * 2u > (uint64_t)v->mask + 1u)) {
        uint32_t sz = 1024u;
        while ((uint64_t)sz < (uint64_t)want_n * 2u && sz < (1u << 30))
            sz <<= 1;
        uint32_t *ns = calloc(sz, sizeof *ns);
        if (!ns)
            return 0;
        free(v->slot);
        v->slot = ns;
        v->mask = sz - 1u;
    }
    return 1;
}

/* index of word, adding it if add; UINT32_MAX if absent (or on allocation failure) */
static uint32_t vocab_find(vocab *v, const char *w, size_t n, int add)
{
    if (!v->slot && !vocab_grow_table(v))
        return UINT32_MAX;
    uint32_t h = (uint32_t)xksm__fnv64(w, n) & v->mask;
    for (; v->slot[h]; h = (h + 1u) & v->mask) {
        const char *x = v->arena + v->off[v->slot[h] - 1u];
        if (!strncmp(x, w, n) && x[n] == 0)
            return v->slot[h] - 1u;
    }
    if (!add)
        return UINT32_MAX;
    if (v->n == v->ncap) {
        uint32_t nc = v->ncap ? 2u * v->ncap : 4096u;
        uint64_t *o = realloc(v->off, (size_t)nc * sizeof *o);
        if (o)
            v->off = o;
        uint64_t *c = realloc(v->count, (size_t)nc * sizeof *c);
        if (c)
            v->count = c;
        if (!o || !c)
            return UINT32_MAX;
        v->ncap = nc;
    }
    if (v->used + n + 1 > v->cap) {
        size_t nc = v->cap ? 2 * v->cap : (1u << 16);
        while (nc < v->used + n + 1)
            nc *= 2;
        char *a = realloc(v->arena, nc);
        if (!a)
            return UINT32_MAX;
        v->arena = a;
        v->cap = nc;
    }
    memcpy(v->arena + v->used, w, n);
    v->arena[v->used + n] = 0;
    v->off[v->n] = v->used;
    v->count[v->n] = 0;
    v->used += n + 1;
    v->slot[h] = ++v->n;
    if ((uint64_t)v->n * 2u > (uint64_t)v->mask + 1u && !vocab_grow_table(v))
        return UINT32_MAX;
    return v->n - 1u;
}

static void vocab_free(vocab *v)
{
    free(v->arena);
    free(v->off);
    free(v->count);
    free(v->slot);
    memset(v, 0, sizeof *v);
}

/* next token: ASCII letters / digits / '_' (lowercased) and non-ASCII bytes */
static int tok_char(unsigned char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c >= 0x80u;
}

static size_t next_token(const char *s, size_t n, size_t *pos, char *out)
{
    size_t i = *pos;
    while (i < n && !tok_char((unsigned char)s[i]))
        ++i;
    size_t len = 0;
    while (i < n && tok_char((unsigned char)s[i])) {
        char c = s[i++];
        if (len < MAXTOK - 1)
            out[len++] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
    }
    *pos = i;
    return len;
}

/* ---- co-occurrence accumulator: open addressing, key = (i << 32 | j) ---------------- */
typedef struct pairs {
    uint64_t *key; /* UINT64_MAX = empty */
    float *val;
    uint64_t n, mask;
} pairs;

static int pairs_grow(pairs *p)
{
    uint64_t nm = p->mask ? 2 * (p->mask + 1) - 1 : (1u << 20) - 1;
    uint64_t *nk = malloc(sizeof *nk * (nm + 1));
    float *nv = malloc(sizeof *nv * (nm + 1));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return 0;
    }
    memset(nk, 0xff, sizeof *nk * (nm + 1));
    for (uint64_t i = 0; p->key && i <= p->mask; ++i)
        if (p->key[i] != UINT64_MAX) {
            uint64_t h = (p->key[i] * 0x9E3779B97F4A7C15ull) >> 20 & nm;
            while (nk[h] != UINT64_MAX)
                h = (h + 1) & nm;
            nk[h] = p->key[i];
            nv[h] = p->val[i];
        }
    free(p->key);
    free(p->val);
    p->key = nk;
    p->val = nv;
    p->mask = nm;
    return 1;
}

static int pairs_add(pairs *p, uint32_t i, uint32_t j, float w)
{
    if ((p->n + 1) * 2 > p->mask + 1 && !pairs_grow(p))
        return 0;
    uint64_t k = (uint64_t)i << 32 | j;
    uint64_t h = (k * 0x9E3779B97F4A7C15ull) >> 20 & p->mask;
    while (p->key[h] != UINT64_MAX && p->key[h] != k)
        h = (h + 1) & p->mask;
    if (p->key[h] == UINT64_MAX) {
        p->key[h] = k;
        p->val[h] = 0;
        p->n++;
    }
    p->val[h] += w;
    return 1;
}

/* ---- parallel co-occurrence and PPMI (embedding pool) ------------------------------------ */
typedef struct cooc_job {
    const uint32_t *seq;    /* kept tokens of every memory, back to back */
    const uint64_t *sstart; /* memory m = seq[sstart[m] .. sstart[m + 1]) */
    size_t nm, win;
    const float *keep;
    pairs *part;            /* one table per worker: keys (a, b) with a % nw == worker */
    _Atomic int fail;
} cooc_job;

static void cooc_task(void *arg, unsigned w, unsigned nw)
{
    cooc_job *j = arg;
    pairs *P = &j->part[w];
    for (size_t m = 0; m < j->nm; ++m) {
        const uint32_t *s = j->seq + j->sstart[m];
        size_t ns = (size_t)(j->sstart[m + 1] - j->sstart[m]);
        for (size_t i = 0; i < ns; ++i)
            for (size_t d = 1; d <= j->win && i + d < ns; ++d) {
                uint32_t a = s[i], b = s[i + d];
                int mine_a = a % nw == w, mine_b = b % nw == w;
                if (!mine_a && !mine_b)
                    continue;
                float wt = j->keep[a] * j->keep[b] / (float)d;
                if ((mine_a && !pairs_add(P, a, b, wt)) || (mine_b && !pairs_add(P, b, a, wt))) {
                    atomic_store(&j->fail, 1);
                    return;
                }
            }
    }
}

typedef struct ppmi_job {
    pairs *P;
    double *rs;            /* row sums, rows owned by one worker each */
    const double *rs_cds;  /* precomputed pow(rs[w], cds) per vocab word */
    double Ta, shift;
    xksm_triplet **tr;     /* per worker */
    uint64_t *nt;
    int phase;             /* 1 = row sums, 2 = triplets */
    _Atomic int fail;
} ppmi_job;

static void ppmi_task(void *arg, unsigned w, unsigned nw)
{
    (void)nw;
    ppmi_job *j = arg;
    const pairs *P = &j->P[w];
    if (j->phase == 1) {
        for (uint64_t i = 0; P->key && i <= P->mask; ++i)
            if (P->key[i] != UINT64_MAX)
                j->rs[P->key[i] >> 32] += P->val[i];
        return;
    }
    xksm_triplet *tr = malloc(sizeof *tr * (size_t)(P->n ? P->n : 1));
    if (!tr) {
        atomic_store(&j->fail, 1);
        return;
    }
    uint64_t nt = 0;
    for (uint64_t i = 0; P->key && i <= P->mask; ++i) {
        if (P->key[i] == UINT64_MAX)
            continue;
        uint32_t a = (uint32_t)(P->key[i] >> 32), b = (uint32_t)P->key[i];
        double pmi = log((double)P->val[i] * j->Ta / (j->rs[a] * j->rs_cds[b])) - j->shift;
        if (pmi > 0)
            tr[nt++] = (xksm_triplet){a, b, (float)pmi};
    }
    j->tr[w] = tr;
    j->nt[w] = nt;
}

/* ---- the loaded model (for warm embedding / updates) ---------------------------------- */
struct tgt {
    size_t n;
    uint32_t *tid;  /* store word id */
    uint32_t *tpid; /* port key index */
    float *scale;
    int8_t *code;   /* n x port dim */
};

struct xksm_semantic {
    vocab v;
    size_t dim;
    float *vec;    /* n x dim, row-normalized word vectors */
    float *sif;    /* n: a / (a + p(w)) */
    float *pc;     /* dim: removed common component */
    double sif_a;
    uint64_t total_count;
    int64_t data_ver;
    uint64_t built_memories;
    uint64_t pc_hash;
    struct tgt tg[16];
    void *tmap;    /* mapping of the snapshot, or NULL (arrays owned) */
    size_t tmap_len;
    int targets;
};

static void targets_free(struct xksm_semantic *s)
{
    if (s->tmap)
        munmap(s->tmap, s->tmap_len);
    else
        for (int b = 0; b < 16; ++b) {
            free(s->tg[b].tid);
            free(s->tg[b].tpid);
            free(s->tg[b].scale);
            free(s->tg[b].code);
        }
    memset(s->tg, 0, sizeof s->tg);
    s->tmap = NULL;
    s->tmap_len = 0;
    s->targets = 0;
}

void xksm__semantic_free(xksm *x)
{
    struct xksm_semantic *s = x->sem;
    if (!s)
        return;
    vocab_free(&s->v);
    free(s->vec);
    free(s->sif);
    free(s->pc);
    targets_free(s);
    free(s);
    x->sem = NULL;
}

static int build_bigram_str(const char *a, size_t al, const char *b, size_t bl, char out[MAXBG],
                            size_t *out_len)
{
    if (al < 2 || bl < 2 || al + 1u + bl >= MAXBG)
        return 0;
    memcpy(out, a, al);
    out[al] = ART_BIGRAM_SEP;
    memcpy(out + al + 1u, b, bl);
    out[al + 1u + bl] = 0;
    *out_len = al + 1u + bl;
    return 1;
}

/* Over-Tokenized multi-order F16 word n-gram fusion (mgrams.f16: bi/tri/quad) over a token
 * sequence. Adds position-sensitive F16 phrase vectors directly into out[] and returns
 * per-order hit counters for live PTECA telemetry. */
static void sem_fuse_mgrams(art_db *art, const char *const *toks, const size_t *lens, size_t nseq,
                            size_t dim, double sif_a, double total_count, float *out,
                            float *wsum_io, size_t *count_io, uint64_t *bi_hits_io,
                            uint64_t *tri_hits_out, uint64_t *quad_hits_out)
{
    uint64_t bi = 0, tri = 0, quad = 0;
    if (tri_hits_out)
        *tri_hits_out = 0;
    if (quad_hits_out)
        *quad_hits_out = 0;
    if (!art || !toks || !lens || nseq < 2u || dim == 0 || !out)
        return;
    if (!art_mgrams_has(art, NULL, NULL, NULL, NULL))
        return;
    float stack_v[512];
    float *v = (dim <= 512u) ? stack_v : malloc(dim * sizeof *v);
    if (!v)
        return;
    double tc = total_count > 1.0 ? total_count : 1.0;

    for (size_t i = 1u; i < nseq; ++i) {
        /* Order 2: Bigram B_i = (t_{i-1}, t_i) */
        {
            const char *t2[2] = {toks[i - 1u], toks[i]};
            size_t l2[2] = {lens[i - 1u], lens[i]};
            uint32_t cnt = 0;
            if (art_mgrams_lookup(art, 2u, t2, l2, &cnt, v, dim)) {
                float sf = (float)(sif_a / (sif_a + (double)cnt / tc));
                float coeff = 0.45f * sf;
                for (size_t d = 0; d < dim; ++d)
                    out[d] += coeff * v[d];
                *wsum_io += 0.45f;
                if (count_io)
                    (*count_io)++;
                bi++;
            }
        }
        /* Order 3: Trigram T_i = (t_{i-2}, t_{i-1}, t_i) */
        if (i >= 2u) {
            const char *t3[3] = {toks[i - 2u], toks[i - 1u], toks[i]};
            size_t l3[3] = {lens[i - 2u], lens[i - 1u], lens[i]};
            uint32_t cnt = 0;
            if (art_mgrams_lookup(art, 3u, t3, l3, &cnt, v, dim)) {
                float sf = (float)(sif_a / (sif_a + (double)cnt / tc));
                float coeff = 0.60f * sf;
                for (size_t d = 0; d < dim; ++d)
                    out[d] += coeff * v[d];
                *wsum_io += 0.60f;
                if (count_io)
                    (*count_io)++;
                tri++;
            }
        }
        /* Order 4: Quadgram Q_i = (t_{i-3}, t_{i-2}, t_{i-1}, t_i) */
        if (i >= 3u) {
            const char *t4[4] = {toks[i - 3u], toks[i - 2u], toks[i - 1u], toks[i]};
            size_t l4[4] = {lens[i - 3u], lens[i - 2u], lens[i - 1u], lens[i]};
            uint32_t cnt = 0;
            if (art_mgrams_lookup(art, 4u, t4, l4, &cnt, v, dim)) {
                float sf = (float)(sif_a / (sif_a + (double)cnt / tc));
                float coeff = 0.75f * sf;
                for (size_t d = 0; d < dim; ++d)
                    out[d] += coeff * v[d];
                *wsum_io += 0.75f;
                if (count_io)
                    (*count_io)++;
                quad++;
            }
        }
    }
    if (v != stack_v)
        free(v);
    if (bi_hits_io)
        *bi_hits_io += bi;
    if (tri_hits_out)
        *tri_hits_out = tri;
    if (quad_hits_out)
        *quad_hits_out = quad;
}

/* SIF average of known unigrams (context-enhanced with F16 char subword n-grams) +
 * recurring word bigrams + multi-order F16 word bi/tri/quadgrams (mgrams.f16) +
 * trained F16 char subword OOV n-grams, minus PC1.
 * Identical operation order to cold_embed_plain() so warm and cold embeds are bit-identical. */
static size_t embed_text(art_db *art, const struct xksm_semantic *s, vocab *v, const char *text,
                         size_t n, float *out)
{
    double t0 = xksm__now_s();
    char tok[MAXTOK], prev[MAXTOK], bg[MAXBG];
    size_t pos = 0, prev_len = 0, len, count = 0;
    uint64_t ng_word_hits = 0, ng_oov_hits = 0, ng_bg_hits = 0;
    uint64_t mg_tri_hits = 0, mg_quad_hits = 0;
    float wsum = 0.0f;
    float ng_stack[512];
    float *ng_tmp = (s->dim <= 512u) ? ng_stack : malloc(s->dim * sizeof(float));
    /* Collect normalized token sequence so sem_fuse_mgrams runs in identical order to cold path */
    size_t seq_cap = 64u, seq_n = 0;
    char (*seq_buf)[MAXTOK] = malloc(seq_cap * sizeof *seq_buf);
    size_t *seq_len = malloc(seq_cap * sizeof *seq_len);
    memset(out, 0, sizeof(float) * s->dim);
    while ((len = next_token(text, n, &pos, tok)) > 0) {
        if (seq_buf && seq_len) {
            if (seq_n == seq_cap) {
                size_t nc = seq_cap * 2u;
                char (*nb)[MAXTOK] = realloc(seq_buf, nc * sizeof *nb);
                size_t *nl = realloc(seq_len, nc * sizeof *nl);
                if (nb && nl) {
                    seq_buf = nb;
                    seq_len = nl;
                    seq_cap = nc;
                } else {
                    if (nb)
                        seq_buf = nb;
                    if (nl)
                        seq_len = nl;
                }
            }
            if (seq_n < seq_cap) {
                memcpy(seq_buf[seq_n], tok, len);
                seq_buf[seq_n][len] = 0;
                seq_len[seq_n] = len;
                seq_n++;
            }
        }
        uint32_t w = vocab_find(v, tok, len, 0);
        if (w != UINT32_MAX) {
            const float *wv = s->vec + (size_t)w * s->dim;
            int has_ng = (len >= 4u && !xksm__port_stop(tok, len) && art && ng_tmp &&
                          art_ngrams_embed_word(art, tok, len, ng_tmp, s->dim));
            if (has_ng) {
                xksm__normalize(ng_tmp, s->dim);
                float sf = s->sif[w];
                for (size_t d = 0; d < s->dim; ++d)
                    out[d] += sf * (0.85f * wv[d] + 0.15f * ng_tmp[d]);
                ng_word_hits++;
            } else {
                for (size_t d = 0; d < s->dim; ++d)
                    out[d] += s->sif[w] * wv[d];
            }
            wsum += 1.0f;
            ++count;
        } else if (len >= NGRAM_MIN && art && ng_tmp &&
                   art_ngrams_embed_word(art, tok, len, ng_tmp, s->dim)) {
            xksm__normalize(ng_tmp, s->dim);
            for (size_t d = 0; d < s->dim; ++d)
                out[d] += 0.85f * ng_tmp[d];
            wsum += 1.0f;
            ++count;
            ng_oov_hits++;
        }
        size_t bgl = 0;
        if (prev_len >= 2 && build_bigram_str(prev, prev_len, tok, len, bg, &bgl)) {
            uint32_t bw = vocab_find(v, bg, bgl, 0);
            if (bw != UINT32_MAX) {
                const float *bv = s->vec + (size_t)bw * s->dim;
                float coeff = 0.5f * s->sif[bw];
                for (size_t d = 0; d < s->dim; ++d)
                    out[d] += coeff * bv[d];
                wsum += 0.5f;
                ++count;
                ng_bg_hits++;
            }
        }
        memcpy(prev, tok, len);
        prev[len] = 0;
        prev_len = len;
    }
    if (ng_tmp != ng_stack)
        free(ng_tmp);
    if (art && seq_buf && seq_len && seq_n >= 2u) {
        const char **ptoks = malloc(seq_n * sizeof *ptoks);
        if (ptoks) {
            for (size_t si = 0; si < seq_n; ++si)
                ptoks[si] = seq_buf[si];
            sem_fuse_mgrams(art, ptoks, seq_len, seq_n, s->dim, s->sif_a > 0.0 ? s->sif_a : 1e-3,
                            (double)(s->total_count ? s->total_count : 1ull), out, &wsum, &count,
                            &ng_bg_hits, &mg_tri_hits, &mg_quad_hits);
            free(ptoks);
        }
    }
    free(seq_buf);
    free(seq_len);
    uint64_t dt_us = (uint64_t)((xksm__now_s() - t0) * 1e6);
    if (art) {
        uint64_t embeds = ng_word_hits + ng_oov_hits + ng_bg_hits + mg_tri_hits + mg_quad_hits;
        art_telem_record_embed(art, ng_word_hits, ng_oov_hits, ng_bg_hits, (uint64_t)seq_n, dt_us);
        if (embeds || seq_n)
            art_telem_record_pteca(art, (uint64_t)seq_n, 0ull, embeds, 0ull, ng_bg_hits,
                                   mg_tri_hits, mg_quad_hits, 0ull, 0ull, 0ull);
    }
    if (wsum <= 0.0f)
        return 0;
    double dot = 0;
    for (size_t d = 0; d < s->dim; ++d) {
        out[d] /= wsum;
        dot += (double)out[d] * s->pc[d];
    }
    for (size_t d = 0; d < s->dim; ++d)
        out[d] -= (float)dot * s->pc[d];
    return count;
}

/* ---- modular stages of xksm_semantic_build -------------------------------------------- */
typedef struct sem_corpus {
    vocab v;
    uint32_t *toks;
    uint64_t ntok, kept_tokens;
    xksm_id *mid;
    uint64_t *mstart;
    size_t nm;
} sem_corpus;

static void sem_corpus_free(sem_corpus *c)
{
    vocab_free(&c->v);
    free(c->toks);
    free(c->mid);
    free(c->mstart);
    memset(c, 0, sizeof *c);
}

static xksm_status sem_collect_tokens(xksm *x, uint32_t minc, sem_corpus *c)
{
    memset(c, 0, sizeof *c);
    vocab full = {0};
    uint64_t tcap = 0;
    size_t mcap = 0;
    xksm_status rc = art_refresh(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "semantic: %s", art_errmsg(x->art));
    uint64_t n_slots = art_memory_slot_count(x->art);
    for (uint64_t s = 0; s < n_slots; ++s) {
        art_meta_hot mh;
        const char *text = NULL;
        size_t n = 0;
        if (!art_memory_slot_view(x->art, s, 1, &mh, &text, &n))
            continue;
        if (c->nm + 1 >= mcap) {
            size_t nc = mcap ? 2 * mcap : 4096;
            xksm_id *a = realloc(c->mid, nc * sizeof *a);
            if (a)
                c->mid = a;
            uint64_t *b = realloc(c->mstart, (nc + 1) * sizeof *b);
            if (b)
                c->mstart = b;
            if (!a || !b) {
                rc = XKSM_ENOMEM;
                break;
            }
            mcap = nc;
        }
        c->mid[c->nm] = mh.id;
        c->mstart[c->nm] = c->ntok;
        size_t pos = 0, len;
        char tok[MAXTOK];
        while (text && (len = next_token(text, n, &pos, tok)) > 0) {
            uint32_t w = vocab_find(&full, tok, len, 1);
            if (w == UINT32_MAX) {
                rc = XKSM_ENOMEM;
                break;
            }
            full.count[w]++;
            if (c->ntok == tcap) {
                uint64_t ntc = tcap ? 2 * tcap : (1u << 20);
                uint32_t *nt = realloc(c->toks, (size_t)ntc * sizeof *nt);
                if (!nt) {
                    rc = XKSM_ENOMEM;
                    break;
                }
                c->toks = nt;
                tcap = ntc;
            }
            c->toks[c->ntok++] = w;
        }
        if (rc != XKSM_OK)
            break;
        ++c->nm;
    }
    if (c->mstart)
        c->mstart[c->nm] = c->ntok;

    /* prune: words with count >= min_count, remap token ids */
    uint32_t *remap = rc == XKSM_OK ? malloc(sizeof *remap * (full.n ? full.n : 1)) : NULL;
    if (rc == XKSM_OK && !remap)
        rc = XKSM_ENOMEM;
    for (uint32_t i = 0; rc == XKSM_OK && i < full.n; ++i) {
        remap[i] = UINT32_MAX;
        if (full.count[i] >= minc) {
            const char *w = full.arena + full.off[i];
            uint32_t id = vocab_find(&c->v, w, strlen(w), 1);
            if (id == UINT32_MAX) {
                rc = XKSM_ENOMEM;
                break;
            }
            c->v.count[id] = full.count[i];
            remap[i] = id;
        }
    }
    for (uint64_t i = 0; rc == XKSM_OK && i < c->ntok; ++i) {
        c->toks[i] = remap[c->toks[i]];
        c->kept_tokens += c->toks[i] != UINT32_MAX;
    }
    free(remap);
    vocab_free(&full);

    /* Phase 2: mine recurring non-stop word bigrams ("w1\x1fw2") and splice them directly
     * into the corpus sequence so PPMI + rSVD trains genuine distributional phrase vectors. */
    if (rc == XKSM_OK && c->v.n > 0 && c->nm > 0) {
        uint32_t n_uni = c->v.n;
        uint8_t *ok_uni = calloc(n_uni, 1);
        if (ok_uni) {
            for (uint32_t u = 0; u < n_uni; ++u) {
                const char *wu = c->v.arena + c->v.off[u];
                size_t lu = strlen(wu);
                if (lu >= 2 && !xksm__port_stop(wu, lu))
                    ok_uni[u] = 1;
            }
            /* Open-addressed table: key = (u << 32) | v, count = occurrences */
            uint64_t bg_mask = (1u << 16) - 1u;
            uint64_t bg_n = 0;
            uint64_t *bg_key = malloc((size_t)(bg_mask + 1u) * sizeof *bg_key);
            uint32_t *bg_cnt = calloc((size_t)(bg_mask + 1u), sizeof *bg_cnt);
            if (bg_key && bg_cnt) {
                memset(bg_key, 0xff, (size_t)(bg_mask + 1u) * sizeof *bg_key);
                int bg_ok = 1;
                for (size_t m = 0; bg_ok && m < c->nm; ++m) {
                    uint64_t s0 = c->mstart[m], s1 = c->mstart[m + 1];
                    for (uint64_t i = s0; i + 1ull < s1; ++i) {
                        uint32_t u = c->toks[i], v = c->toks[i + 1ull];
                        if (u == UINT32_MAX || v == UINT32_MAX || !ok_uni[u] || !ok_uni[v])
                            continue;
                        if ((bg_n + 1u) * 2u > bg_mask + 1u) {
                            uint64_t nm = 2u * (bg_mask + 1u) - 1u;
                            uint64_t *nk = malloc((size_t)(nm + 1u) * sizeof *nk);
                            uint32_t *nc = calloc((size_t)(nm + 1u), sizeof *nc);
                            if (!nk || !nc) {
                                free(nk);
                                free(nc);
                                bg_ok = 0;
                                break;
                            }
                            memset(nk, 0xff, (size_t)(nm + 1u) * sizeof *nk);
                            for (uint64_t j = 0; j <= bg_mask; ++j) {
                                if (bg_key[j] == UINT64_MAX)
                                    continue;
                                uint64_t h = (bg_key[j] * 0x9E3779B97F4A7C15ull) >> 20 & nm;
                                while (nk[h] != UINT64_MAX)
                                    h = (h + 1u) & nm;
                                nk[h] = bg_key[j];
                                nc[h] = bg_cnt[j];
                            }
                            free(bg_key);
                            free(bg_cnt);
                            bg_key = nk;
                            bg_cnt = nc;
                            bg_mask = nm;
                        }
                        uint64_t k = ((uint64_t)u << 32) | v;
                        uint64_t h = (k * 0x9E3779B97F4A7C15ull) >> 20 & bg_mask;
                        while (bg_key[h] != UINT64_MAX && bg_key[h] != k)
                            h = (h + 1u) & bg_mask;
                        if (bg_key[h] == UINT64_MAX) {
                            bg_key[h] = k;
                            bg_cnt[h] = 1u;
                            bg_n++;
                        } else if (bg_cnt[h] < UINT32_MAX) {
                            bg_cnt[h]++;
                        }
                    }
                }
                uint32_t bg_minc = (c->nm >= 2000u)
                                       ? (minc * 5u > 10u ? minc * 5u : 10u)
                                       : (minc > 2u ? minc : 2u);
                typedef struct bg_cand {
                    uint64_t key;
                    uint32_t cnt;
                } bg_cand;
                size_t ncands = 0;
                for (uint64_t j = 0; bg_ok && j <= bg_mask; ++j)
                    if (bg_key[j] != UINT64_MAX && bg_cnt[j] >= bg_minc)
                        ncands++;
                if (bg_ok && ncands > 0) {
                    bg_cand *cands = malloc(ncands * sizeof *cands);
                    if (cands) {
                        size_t ci = 0;
                        for (uint64_t j = 0; j <= bg_mask; ++j)
                            if (bg_key[j] != UINT64_MAX && bg_cnt[j] >= bg_minc)
                                cands[ci++] = (bg_cand){bg_key[j], bg_cnt[j]};
                        size_t dyn_bg_cap = BIGRAM_BASE_CAP + (size_t)(c->v.n / 3u);
                        if (ncands > dyn_bg_cap) {
                            /* Simple descending heapsort on cands by cnt */
                            for (size_t i = ncands / 2u; i > 0; --i) {
                                size_t p = i - 1u;
                                for (;;) {
                                    size_t l = 2u * p + 1u, r = l + 1u, sm = p;
                                    if (l < ncands && cands[l].cnt < cands[sm].cnt)
                                        sm = l;
                                    if (r < ncands && cands[r].cnt < cands[sm].cnt)
                                        sm = r;
                                    if (sm == p)
                                        break;
                                    bg_cand tmp = cands[p];
                                    cands[p] = cands[sm];
                                    cands[sm] = tmp;
                                    p = sm;
                                }
                            }
                            for (size_t end = ncands; end > 1u; --end) {
                                bg_cand tmp = cands[0];
                                cands[0] = cands[end - 1u];
                                cands[end - 1u] = tmp;
                                size_t p = 0, lim = end - 1u;
                                for (;;) {
                                    size_t l = 2u * p + 1u, r = l + 1u, sm = p;
                                    if (l < lim && cands[l].cnt < cands[sm].cnt)
                                        sm = l;
                                    if (r < lim && cands[r].cnt < cands[sm].cnt)
                                        sm = r;
                                    if (sm == p)
                                        break;
                                    bg_cand t2 = cands[p];
                                    cands[p] = cands[sm];
                                    cands[sm] = t2;
                                    p = sm;
                                }
                            }
                            ncands = dyn_bg_cap;
                        }
                        /* Reuse bg_cnt as bg_id + 1 (0 = not kept) */
                        memset(bg_cnt, 0, (size_t)(bg_mask + 1u) * sizeof *bg_cnt);
                        uint64_t extra_toks = 0;
                        char bgbuf[MAXBG];
                        for (size_t i = 0; i < ncands; ++i) {
                            uint32_t u = (uint32_t)(cands[i].key >> 32);
                            uint32_t v = (uint32_t)cands[i].key;
                            const char *wu = c->v.arena + c->v.off[u];
                            const char *wv = c->v.arena + c->v.off[v];
                            size_t bgl = 0;
                            if (!build_bigram_str(wu, strlen(wu), wv, strlen(wv), bgbuf, &bgl))
                                continue;
                            uint32_t bid = vocab_find(&c->v, bgbuf, bgl, 1);
                            if (bid == UINT32_MAX) {
                                rc = XKSM_ENOMEM;
                                break;
                            }
                            c->v.count[bid] = cands[i].cnt;
                            extra_toks += cands[i].cnt;
                            uint64_t h = (cands[i].key * 0x9E3779B97F4A7C15ull) >> 20 & bg_mask;
                            while (bg_key[h] != cands[i].key)
                                h = (h + 1u) & bg_mask;
                            bg_cnt[h] = bid + 1u;
                        }
                        free(cands);
                        if (rc == XKSM_OK && extra_toks > 0) {
                            uint32_t *ntoks = malloc((size_t)(c->ntok + extra_toks) * sizeof *ntoks);
                            if (!ntoks) {
                                rc = XKSM_ENOMEM;
                            } else {
                                uint64_t out_n = 0;
                                for (size_t m = 0; m < c->nm; ++m) {
                                    uint64_t s0 = c->mstart[m], s1 = c->mstart[m + 1];
                                    c->mstart[m] = out_n;
                                    for (uint64_t i = s0; i < s1; ++i) {
                                        uint32_t cur = c->toks[i];
                                        ntoks[out_n++] = cur;
                                        if (i > s0 && cur != UINT32_MAX &&
                                            c->toks[i - 1ull] != UINT32_MAX) {
                                            uint32_t prev_id = c->toks[i - 1ull];
                                            if (prev_id < n_uni && cur < n_uni && ok_uni[prev_id] &&
                                                ok_uni[cur]) {
                                                uint64_t k = ((uint64_t)prev_id << 32) | cur;
                                                uint64_t h =
                                                    (k * 0x9E3779B97F4A7C15ull) >> 20 & bg_mask;
                                                while (bg_key[h] != UINT64_MAX && bg_key[h] != k)
                                                    h = (h + 1u) & bg_mask;
                                                if (bg_key[h] == k && bg_cnt[h] != 0) {
                                                    ntoks[out_n++] = bg_cnt[h] - 1u;
                                                    c->kept_tokens++;
                                                }
                                            }
                                        }
                                    }
                                }
                                c->mstart[c->nm] = out_n;
                                free(c->toks);
                                c->toks = ntoks;
                                c->ntok = out_n;
                            }
                        }
                    }
                }
            }
            free(bg_key);
            free(bg_cnt);
            free(ok_uni);
        }
    }
    if (rc != XKSM_OK)
        sem_corpus_free(c);
    return rc;
}

static xksm_status sem_build_ppmi(xksm *x, const sem_corpus *c, size_t win, double sub_t,
                                  double cds, double shift, xksm_csr *A, xksm_csr *At,
                                  uint64_t *pairs_out, double *t_cooc, double *t_ppmi)
{
    double t = xksm__now_s();
    xksm_pool *epool = xksm__pool_embed(x);
    unsigned nw = epool ? xksm__pool_size(epool) : 1;
    xksm_status rc = XKSM_OK;
    pairs *part = calloc(nw, sizeof *part);
    float *keep = malloc(sizeof *keep * c->v.n);
    uint32_t *seq = malloc(sizeof *seq * (size_t)(c->ntok ? c->ntok : 1));
    uint64_t *sstart = malloc(sizeof *sstart * (c->nm + 1));
    if (!part || !keep || !seq || !sstart) {
        rc = XKSM_ENOMEM;
        goto cleanup;
    }
    for (uint32_t w = 0; w < c->v.n; ++w) {
        double f = (double)c->v.count[w] / (double)c->kept_tokens;
        keep[w] = (float)(f > sub_t ? sqrt(sub_t / f) : 1.0);
    }
    uint64_t ns = 0;
    for (size_t m = 0; m < c->nm; ++m) {
        sstart[m] = ns;
        for (uint64_t i = c->mstart[m]; i < c->mstart[m + 1]; ++i)
            if (c->toks[i] != UINT32_MAX)
                seq[ns++] = c->toks[i];
    }
    sstart[c->nm] = ns;
    cooc_job cj = {seq, sstart, c->nm, win, keep, part, 0};
    if (epool)
        xksm__pool_run(epool, cooc_task, &cj);
    else
        cooc_task(&cj, 0, 1);
    if (atomic_load(&cj.fail))
        rc = XKSM_ENOMEM;
    *pairs_out = 0;
    for (unsigned w = 0; w < nw; ++w)
        *pairs_out += part[w].n;
    *t_cooc = xksm__now_s() - t;
    t = xksm__now_s();

    if (rc == XKSM_OK) {
        double *rs = calloc(c->v.n, sizeof *rs);
        double *rs_cds = malloc(sizeof *rs_cds * c->v.n);
        xksm_triplet **trp = calloc(nw, sizeof *trp);
        uint64_t *nt = calloc(nw, sizeof *nt);
        if (!rs || !rs_cds || !trp || !nt) {
            rc = XKSM_ENOMEM;
        } else {
            ppmi_job pj = {part, rs, rs_cds, 0.0, shift, trp, nt, 1, 0};
            if (epool)
                xksm__pool_run(epool, ppmi_task, &pj);
            else
                ppmi_task(&pj, 0, 1);
            double Ta = 0.0;
            for (uint32_t w = 0; w < c->v.n; ++w) {
                rs_cds[w] = pow(rs[w], cds); /* precomputed once per vocab word */
                Ta += rs_cds[w];
            }
            pj.Ta = Ta;
            pj.phase = 2;
            if (epool)
                xksm__pool_run(epool, ppmi_task, &pj);
            else
                ppmi_task(&pj, 0, 1);
            if (atomic_load(&pj.fail))
                rc = XKSM_ENOMEM;
            uint64_t total_nt = 0;
            for (unsigned w = 0; rc == XKSM_OK && w < nw; ++w)
                total_nt += nt[w];
            xksm_triplet *tr = rc == XKSM_OK ? malloc(sizeof *tr * (size_t)(total_nt ? total_nt : 1)) : NULL;
            if (rc == XKSM_OK && !tr)
                rc = XKSM_ENOMEM;
            uint64_t at = 0;
            for (unsigned w = 0; rc == XKSM_OK && w < nw; ++w) {
                if (nt[w])
                    memcpy(tr + at, trp[w], sizeof *tr * nt[w]);
                at += nt[w];
            }
            if (rc == XKSM_OK &&
                (!xksm__csr_from_triplets(A, c->v.n, c->v.n, tr, total_nt) ||
                 !xksm__csr_transpose(A, At)))
                rc = XKSM_ENOMEM;
            free(tr);
        }
        for (unsigned w = 0; trp && w < nw; ++w)
            free(trp[w]);
        free(trp);
        free(nt);
        free(rs);
        free(rs_cds);
    }
    *t_ppmi = xksm__now_s() - t;

cleanup:
    for (unsigned w = 0; part && w < nw; ++w) {
        free(part[w].key);
        free(part[w].val);
    }
    free(part);
    free(keep);
    free(seq);
    free(sstart);
    return rc;
}

static xksm_status sem_compute_mem_vecs(const sem_corpus *c, struct xksm_semantic *s, double sif_a,
                                        float **mv_out, uint8_t **has_out)
{
    size_t dim = s->dim;
    float *mv = calloc(c->nm * dim, sizeof *mv);
    uint8_t *has = calloc(c->nm ? c->nm : 1, 1);
    double *acc = malloc(sizeof *acc * dim);
    if (!mv || !has || !acc) {
        free(mv);
        free(has);
        free(acc);
        return XKSM_ENOMEM;
    }
    for (uint32_t w = 0; w < c->v.n; ++w)
        s->sif[w] = (float)(sif_a / (sif_a + (double)c->v.count[w] / (double)c->kept_tokens));
    for (size_t m = 0; m < c->nm; ++m) {
        float *out = mv + m * dim;
        size_t known = 0;
        for (uint64_t i = c->mstart[m]; i < c->mstart[m + 1]; ++i) {
            uint32_t w = c->toks[i];
            if (w == UINT32_MAX)
                continue;
            const float *wv = s->vec + (size_t)w * dim;
            for (size_t d = 0; d < dim; ++d)
                out[d] += s->sif[w] * wv[d];
            ++known;
        }
        if (known) {
            for (size_t d = 0; d < dim; ++d)
                out[d] /= (float)known;
            has[m] = 1;
        }
    }
    /* first right singular vector of the memory matrix by power iteration (no centering) */
    float *pc = s->pc;
    for (size_t d = 0; d < dim; ++d)
        pc[d] = 1.0f / sqrtf((float)dim);
    for (int it = 0; it < 100; ++it) {
        memset(acc, 0, sizeof *acc * dim);
        for (size_t m = 0; m < c->nm; ++m) {
            const float *row = mv + m * dim;
            double p = 0;
            for (size_t d = 0; d < dim; ++d)
                p += (double)row[d] * pc[d];
            for (size_t d = 0; d < dim; ++d)
                acc[d] += p * row[d];
        }
        double nrm = 0, delta = 0;
        for (size_t d = 0; d < dim; ++d)
            nrm += acc[d] * acc[d];
        nrm = sqrt(nrm);
        if (nrm == 0)
            break;
        for (size_t d = 0; d < dim; ++d) {
            float nv = (float)(acc[d] / nrm);
            delta += fabs((double)nv - pc[d]);
            pc[d] = nv;
        }
        if (delta < 1e-7)
            break;
    }
    free(acc);
    for (size_t m = 0; m < c->nm; ++m) {
        float *row = mv + m * dim;
        double p = 0;
        for (size_t d = 0; d < dim; ++d)
            p += (double)row[d] * pc[d];
        for (size_t d = 0; d < dim; ++d)
            row[d] -= (float)p * pc[d];
    }
    *mv_out = mv;
    *has_out = has;
    return XKSM_OK;
}

/* Extract unique active character 3..5-gram buckets for "<word>" */
static size_t extract_word_ngrams(const char *w, size_t wl, const uint32_t *bdf, uint32_t min_df,
                                  uint32_t mask, uint32_t out_b[128])
{
    char buf[160];
    size_t cl = wl > 156u ? 156u : wl;
    buf[0] = '<';
    memcpy(buf + 1, w, cl);
    buf[cl + 1u] = '>';
    size_t blen = cl + 2u;
    size_t k = 0;
    for (uint32_t n = NGRAM_MIN; n <= NGRAM_MAX && n <= blen && k < 128u; ++n) {
        for (size_t i = 0; i + n <= blen && k < 128u; ++i) {
            uint32_t b = art_ngram_bucket(buf + i, n, mask);
            if (bdf && bdf[b] < min_df)
                continue;
            int dup = 0;
            for (size_t j = 0; j < k; ++j) {
                if (out_b[j] == b) {
                    dup = 1;
                    break;
                }
            }
            if (!dup)
                out_b[k++] = b;
        }
    }
    return k;
}

/* Train FastText-style character 3..5-gram bucket vectors via multi-epoch SGD directly
 * against the real unit-normalized rSVD word vectors.
 * Starts at 64.00 MiB F16 base (262,144 buckets @ dim=128) and grows dynamically by 2x
 * whenever active bucket saturation crosses 75% as memories & vocabulary grow. */
static xksm_status sem_train_ngrams(const vocab *v, const float *word_vecs, size_t dim,
                                    float **ng_vecs_out, uint32_t *nbuckets_out,
                                    uint64_t *trained_words_out, uint64_t *active_buckets_out,
                                    uint64_t *total_ngram_tokens_out)
{
    *ng_vecs_out = NULL;
    *nbuckets_out = 0;
    *trained_words_out = 0;
    *active_buckets_out = 0;
    *total_ngram_tokens_out = 0;
    if (!v || v->n == 0 || !word_vecs || dim == 0)
        return XKSM_OK;

    uint32_t nbuckets = (dim >= 128u) ? NGRAM_BASE_BUCKETS_128 : NGRAM_BASE_BUCKETS_SMALL;
    const char *env_b = getenv("XKSM_NGRAM_BUCKETS");
    if (env_b && *env_b) {
        unsigned long long v_b = strtoull(env_b, NULL, 10);
        if (v_b >= 1024ull && v_b <= (unsigned long long)NGRAM_MAX_BUCKETS &&
            (v_b & (v_b - 1ull)) == 0)
            nbuckets = (uint32_t)v_b;
    }

    uint32_t *bdf = NULL;
    uint32_t blist[128];
    uint32_t min_df = 1u;
    uint64_t active_b = 0;
    uint64_t total_ng_toks = 0;

    /* Dynamic bucket sizing pass: double capacity whenever active bucket fill exceeds 75%. */
    for (;;) {
        free(bdf);
        bdf = calloc(nbuckets, sizeof *bdf);
        if (!bdf)
            return XKSM_ENOMEM;
        uint32_t mask = nbuckets - 1u;
        uint64_t n_uni = 0;
        total_ng_toks = 0;
        for (uint32_t w = 0; w < v->n; ++w) {
            const char *ws = v->arena + v->off[w];
            size_t wl = strlen(ws);
            if (wl < 2 || memchr(ws, ART_BIGRAM_SEP, wl) != NULL)
                continue;
            n_uni++;
            size_t k = extract_word_ngrams(ws, wl, NULL, 0u, mask, blist);
            total_ng_toks += (uint64_t)k * v->count[w];
            for (size_t j = 0; j < k; ++j)
                if (bdf[blist[j]] < UINT32_MAX)
                    bdf[blist[j]]++;
        }
        min_df = (n_uni >= 64u) ? 2u : 1u;
        active_b = 0;
        for (uint32_t b = 0; b < nbuckets; ++b)
            if (bdf[b] >= min_df)
                active_b++;
        if (env_b && *env_b)
            break;
        if (active_b > ((uint64_t)nbuckets * 75u) / 100u && nbuckets < NGRAM_MAX_BUCKETS) {
            nbuckets <<= 1;
            continue;
        }
        break;
    }

    uint32_t mask = nbuckets - 1u;
    float *B = calloc((size_t)nbuckets * dim, sizeof *B);
    float *pred = malloc(dim * sizeof *pred);
    if (!B || !pred) {
        free(bdf);
        free(B);
        free(pred);
        return XKSM_ENOMEM;
    }

    uint64_t trained = 0;
    for (int ep = 0; ep < NGRAM_EPOCHS; ++ep) {
        float lr = 0.30f * (1.0f - 0.13f * (float)ep);
        uint64_t ep_words = 0;
        for (uint32_t idx = 0; idx < v->n; ++idx) {
            uint32_t wi = (ep & 1) ? (v->n - 1u - idx) : idx;
            const char *ws = v->arena + v->off[wi];
            size_t wl = strlen(ws);
            if (wl < 2 || memchr(ws, ART_BIGRAM_SEP, wl) != NULL)
                continue;
            size_t k = extract_word_ngrams(ws, wl, bdf, min_df, mask, blist);
            if (k == 0)
                continue;
            ep_words++;
            memset(pred, 0, dim * sizeof(float));
            for (size_t j = 0; j < k; ++j) {
                const float *row = B + (size_t)blist[j] * dim;
                for (size_t d = 0; d < dim; ++d)
                    pred[d] += row[d];
            }
            float invk = 1.0f / (float)k;
            const float *tgt = word_vecs + (size_t)wi * dim;
            for (size_t d = 0; d < dim; ++d)
                pred[d] = lr * (tgt[d] - pred[d] * invk);
            for (size_t j = 0; j < k; ++j) {
                float *row = B + (size_t)blist[j] * dim;
                for (size_t d = 0; d < dim; ++d)
                    row[d] += pred[d];
            }
        }
        trained = ep_words;
    }
    free(bdf);
    free(pred);
    *ng_vecs_out = B;
    *nbuckets_out = nbuckets;
    *trained_words_out = trained;
    *active_buckets_out = active_b;
    *total_ngram_tokens_out = total_ng_toks;
    return XKSM_OK;
}

/* ---- Dynamic Multi-Order F16 Word N-Gram Training (Bigrams, Trigrams, Quadgrams) --------- */
typedef struct mg_slot {
    uint64_t h1;
    uint64_t h2;
    uint32_t w[4];
    uint32_t count;
    uint8_t order;
} mg_slot;

typedef struct mg_tbl {
    mg_slot *s;
    uint64_t mask;
    size_t n;
} mg_tbl;

static int mg_tbl_grow(mg_tbl *t)
{
    uint64_t nc = t->mask ? (t->mask + 1ull) * 2ull : (1ull << 16);
    mg_slot *ns = calloc((size_t)nc, sizeof *ns);
    if (!ns)
        return 0;
    uint64_t nm = nc - 1ull;
    for (uint64_t i = 0; t->s && i <= t->mask; ++i) {
        if (t->s[i].count == 0)
            continue;
        uint64_t p = t->s[i].h1 & nm;
        while (ns[p].count != 0)
            p = (p + 1ull) & nm;
        ns[p] = t->s[i];
    }
    free(t->s);
    t->s = ns;
    t->mask = nm;
    return 1;
}

static int mg_tbl_add(mg_tbl *t, uint8_t order, uint64_t h1, uint64_t h2, const uint32_t w[4])
{
    if (!t->s || (t->n + 1u) * 10u >= (t->mask + 1ull) * 7u) {
        if (!mg_tbl_grow(t))
            return 0;
    }
    uint64_t p = h1 & t->mask;
    for (;;) {
        if (t->s[p].count == 0) {
            t->s[p].h1 = h1;
            t->s[p].h2 = h2;
            t->s[p].order = order;
            t->s[p].count = 1u;
            for (uint8_t k = 0; k < order; ++k)
                t->s[p].w[k] = w[k];
            t->n++;
            return 1;
        }
        if (t->s[p].order == order && t->s[p].h1 == h1 && t->s[p].h2 == h2) {
            if (t->s[p].count < UINT32_MAX)
                t->s[p].count++;
            return 1;
        }
        p = (p + 1ull) & t->mask;
    }
}

static int mg_slot_desc(const void *a, const void *b)
{
    const mg_slot *x = (const mg_slot *)a;
    const mg_slot *y = (const mg_slot *)b;
    if (x->count != y->count)
        return x->count < y->count ? 1 : -1;
    if (x->h1 != y->h1)
        return x->h1 < y->h1 ? -1 : 1;
    return 0;
}

static xksm_status sem_train_mgrams(const sem_corpus *c, const struct xksm_semantic *s,
                                    art_mgram_item **items_out, float **vecs_out,
                                    size_t *n_items_out)
{
    *items_out = NULL;
    *vecs_out = NULL;
    *n_items_out = 0;
    if (!c || !s || c->nm == 0 || c->v.n == 0 || s->dim == 0)
        return XKSM_OK;

    uint32_t nw = c->v.n;
    uint8_t *is_uni = calloc(nw, 1);
    uint8_t *is_content = calloc(nw, 1);
    uint32_t *wlen = calloc(nw, sizeof *wlen);
    if (!is_uni || !is_content || !wlen) {
        free(is_uni);
        free(is_content);
        free(wlen);
        return XKSM_ENOMEM;
    }
    for (uint32_t w = 0; w < nw; ++w) {
        const char *ws = c->v.arena + c->v.off[w];
        size_t l = strlen(ws);
        wlen[w] = (uint32_t)l;
        if (memchr(ws, ART_BIGRAM_SEP, l) == NULL) {
            is_uni[w] = 1u;
            if (l >= 2u && !xksm__port_stop(ws, l))
                is_content[w] = 1u;
        }
    }

    mg_tbl tbl = {0};
    int ok = 1;
    for (size_t m = 0; ok && m < c->nm; ++m) {
        uint64_t s0 = c->mstart[m], s1 = c->mstart[m + 1u];
        uint32_t win[4];
        size_t wn = 0;
        for (uint64_t i = s0; ok && i < s1; ++i) {
            uint32_t tid = c->toks[i];
            if (tid == UINT32_MAX) {
                wn = 0; /* break n-gram span across pruned/unknown token */
                continue;
            }
            if (!is_uni[tid])
                continue; /* skip spliced vocab bigrams to preserve exact word order */
            if (wn == 4u) {
                win[0] = win[1];
                win[1] = win[2];
                win[2] = win[3];
                win[3] = tid;
            } else {
                win[wn++] = tid;
            }
            /* Order 2: Bigram (at least 1 content word, both >= 2 chars) */
            if (wn >= 2u) {
                uint32_t w0 = win[wn - 2u], w1 = win[wn - 1u];
                if (wlen[w0] >= 2u && wlen[w1] >= 2u &&
                    (is_content[w0] + is_content[w1] >= 1u)) {
                    const char *ts[2] = {c->v.arena + c->v.off[w0], c->v.arena + c->v.off[w1]};
                    size_t ls[2] = {wlen[w0], wlen[w1]};
                    uint64_t h1 = 0, h2 = 0;
                    uint32_t ww[4] = {w0, w1, 0, 0};
                    art_mgram_hash_tokens(2u, ts, ls, &h1, &h2);
                    ok = mg_tbl_add(&tbl, 2u, h1, h2, ww);
                }
            }
            /* Order 3: Trigram (at least 2 content words) */
            if (ok && wn >= 3u) {
                uint32_t w0 = win[wn - 3u], w1 = win[wn - 2u], w2 = win[wn - 1u];
                if (is_content[w0] + is_content[w1] + is_content[w2] >= 2) {
                    const char *ts[3] = {c->v.arena + c->v.off[w0], c->v.arena + c->v.off[w1],
                                         c->v.arena + c->v.off[w2]};
                    size_t ls[3] = {wlen[w0], wlen[w1], wlen[w2]};
                    uint64_t h1 = 0, h2 = 0;
                    uint32_t ww[4] = {w0, w1, w2, 0};
                    art_mgram_hash_tokens(3u, ts, ls, &h1, &h2);
                    ok = mg_tbl_add(&tbl, 3u, h1, h2, ww);
                }
            }
            /* Order 4: Quadgram (at least 2 content words) */
            if (ok && wn >= 4u) {
                uint32_t w0 = win[0], w1 = win[1], w2 = win[2], w3 = win[3];
                if (is_content[w0] + is_content[w1] + is_content[w2] + is_content[w3] >= 2) {
                    const char *ts[4] = {c->v.arena + c->v.off[w0], c->v.arena + c->v.off[w1],
                                         c->v.arena + c->v.off[w2], c->v.arena + c->v.off[w3]};
                    size_t ls[4] = {wlen[w0], wlen[w1], wlen[w2], wlen[w3]};
                    uint64_t h1 = 0, h2 = 0;
                    uint32_t ww[4] = {w0, w1, w2, w3};
                    art_mgram_hash_tokens(4u, ts, ls, &h1, &h2);
                    ok = mg_tbl_add(&tbl, 4u, h1, h2, ww);
                }
            }
        }
    }
    free(is_uni);
    free(is_content);
    free(wlen);

    if (!ok || !tbl.s || tbl.n == 0) {
        free(tbl.s);
        return ok ? XKSM_OK : XKSM_ENOMEM;
    }

    /* Dynamic scaling proportional to memory count (zero fixed global ceiling) */
    uint32_t min_cnt = (c->nm < 128u) ? 1u : 2u;
    size_t dyn_per_order = (c->nm / 2u < 4096u) ? 4096u : (c->nm / 2u);

    mg_slot *by_ord[3] = {NULL, NULL, NULL};
    size_t n_ord[3] = {0, 0, 0};
    for (uint64_t i = 0; i <= tbl.mask; ++i) {
        if (tbl.s[i].count >= min_cnt && tbl.s[i].order >= 2u && tbl.s[i].order <= 4u)
            n_ord[tbl.s[i].order - 2u]++;
    }
    for (int o = 0; o < 3; ++o) {
        if (n_ord[o] > 0) {
            by_ord[o] = malloc(n_ord[o] * sizeof *by_ord[o]);
            if (!by_ord[o])
                ok = 0;
        }
        n_ord[o] = 0;
    }
    if (ok) {
        for (uint64_t i = 0; i <= tbl.mask; ++i) {
            if (tbl.s[i].count >= min_cnt && tbl.s[i].order >= 2u && tbl.s[i].order <= 4u) {
                int o = tbl.s[i].order - 2;
                by_ord[o][n_ord[o]++] = tbl.s[i];
            }
        }
    }
    free(tbl.s);
    if (!ok) {
        for (int o = 0; o < 3; ++o)
            free(by_ord[o]);
        return XKSM_ENOMEM;
    }

    size_t total_keep = 0;
    for (int o = 0; o < 3; ++o) {
        if (n_ord[o] > dyn_per_order) {
            qsort(by_ord[o], n_ord[o], sizeof *by_ord[o], mg_slot_desc);
            n_ord[o] = dyn_per_order;
        }
        total_keep += n_ord[o];
    }
    if (total_keep == 0) {
        for (int o = 0; o < 3; ++o)
            free(by_ord[o]);
        return XKSM_OK;
    }

    size_t dim = s->dim;
    art_mgram_item *items = calloc(total_keep, sizeof *items);
    float *vecs = calloc(total_keep * dim, sizeof *vecs);
    if (!items || !vecs) {
        free(items);
        free(vecs);
        for (int o = 0; o < 3; ++o)
            free(by_ord[o]);
        return XKSM_ENOMEM;
    }

    /* Position weights emphasizing recent head token while binding sequential word order */
    static const float k_pos_w[3][4] = {
        {0.45f, 0.55f, 0.0f, 0.0f},   /* order 2 */
        {0.25f, 0.35f, 0.40f, 0.0f},  /* order 3 */
        {0.18f, 0.22f, 0.28f, 0.32f}, /* order 4 */
    };

    size_t out_i = 0;
    for (int o = 0; o < 3; ++o) {
        uint8_t ord = (uint8_t)(o + 2);
        for (size_t j = 0; j < n_ord[o]; ++j) {
            const mg_slot *ms = &by_ord[o][j];
            items[out_i].key_hash = ms->h1;
            items[out_i].key_sig = ms->h2;
            items[out_i].count = ms->count;
            items[out_i].order = ord;
            float *dst = vecs + out_i * dim;
            for (uint8_t p = 0; p < ord; ++p) {
                uint32_t wid = ms->w[p];
                const float *wv = s->vec + (size_t)wid * dim;
                float coeff = k_pos_w[o][p] * s->sif[wid];
                size_t shift = ((size_t)p * 3u) % dim;
                for (size_t d = 0; d < dim; ++d) {
                    size_t sd = d + shift;
                    if (sd >= dim)
                        sd -= dim;
                    dst[d] += coeff * (0.85f * wv[d] + 0.15f * wv[sd]);
                }
            }
            xksm__normalize(dst, dim);
            out_i++;
        }
        free(by_ord[o]);
    }

    *items_out = items;
    *vecs_out = vecs;
    *n_items_out = out_i;
    return XKSM_OK;
}

static xksm_status sem_persist_model(xksm *x, const sem_corpus *c, struct xksm_semantic *s,
                                     float *mv, const uint8_t *has, const float *ng_vecs,
                                     uint32_t ng_buckets, uint64_t ng_trained,
                                     uint64_t ng_active_b, uint64_t ng_total_toks,
                                     const art_mgram_item *mg_items, const float *mg_vecs,
                                     size_t mg_count, const double params[6], size_t *embedded_out)
{
    size_t dim = s->dim;
    const char **wptrs = malloc((size_t)(c->v.n ? c->v.n : 1u) * sizeof *wptrs);
    if (!wptrs)
        return XKSM_ENOMEM;
    for (uint32_t w = 0; w < c->v.n; ++w)
        wptrs[w] = c->v.arena + c->v.off[w];

    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK) {
        free(wptrs);
        return xksm__fail(x, rc, "semantic begin: %s", art_errmsg(x->art));
    }

    rc = art_vec_clear_model(x->art, XKSM_SEMANTIC_MODEL);
    if (rc == XKSM_OK)
        (void)art_kv_delete(x->art, "semantic:embedded_upto");

    if (rc == XKSM_OK) {
        art_vocab_meta vm = {
            .nwords = c->v.n,
            .built_memories = c->nm,
            .total_count = c->kept_tokens,
            .dim = (uint32_t)dim,
            .sif_a = params[5],
        };
        memcpy(vm.params, params, sizeof vm.params);
        rc = art_vocab_write(x->art, &vm, s->pc, wptrs, c->v.count, s->vec);
        /* Round-trip in-RAM word vectors through F16 so warm and cold embeds are bit-identical. */
        if (rc == XKSM_OK && c->v.n > 0) {
            uint16_t *tmp16 = malloc(dim * sizeof *tmp16);
            if (tmp16) {
                for (uint32_t w = 0; w < c->v.n; ++w) {
                    float *row = s->vec + (size_t)w * dim;
                    art_f32_to_f16_vec(row, tmp16, dim, 0);
                    art_f16_to_f32_vec(tmp16, row, dim);
                }
                free(tmp16);
            }
        }
    }
    free(wptrs);
    if (rc == XKSM_OK && ng_vecs && ng_buckets > 0 && ng_trained > 0)
        rc = art_ngrams_write(x->art, (uint32_t)dim, ng_buckets, NGRAM_MIN, NGRAM_MAX, ng_trained,
                              ng_active_b, ng_total_toks, ng_vecs);
    if (rc == XKSM_OK && mg_items && mg_vecs && mg_count > 0)
        rc = art_mgrams_write(x->art, (uint32_t)dim, mg_items, mg_count, mg_vecs);

    size_t emb = 0;
    for (size_t m = 0; rc == XKSM_OK && m < c->nm; ++m) {
        if (!has[m])
            continue;
        float *row = mv + m * dim;
        xksm__normalize(row, dim);
        rc = art_vec_put_f32_model(x->art, XKSM_SEMANTIC_MODEL, c->mid[m], row, dim);
        if (rc == XKSM_OK)
            ++emb;
    }
    if (rc == XKSM_OK)
        rc = art_commit(x->art);
    if (rc != XKSM_OK) {
        art_rollback(x->art);
        return xksm__fail(x, rc, "semantic store: %s", art_errmsg(x->art));
    }
    *embedded_out = emb;
    return XKSM_OK;
}

xksm_status xksm_semantic_build(xksm *x, const xksm_semantic_opts *opts,
                                xksm_semantic_report *rep)
{
    if (!x)
        return XKSM_EINVAL;
    xksm_semantic_opts o = {0};
    if (opts)
        o = *opts;
    size_t dim = o.dim ? o.dim : 128, win = o.window ? o.window : 5;
    uint32_t minc = o.min_count ? o.min_count : 2;
    double cds = o.cds > 0 ? o.cds : 0.75, shift = o.shift > 1 ? log(o.shift) : 0.0;
    double sub_t = o.sub_t > 0 ? o.sub_t : 1e-4, sif_a = o.sif_a > 0 ? o.sif_a : 1e-3;
    int q = o.power_iters > 0 ? o.power_iters : 4;
    xksm_semantic_report r;
    memset(&r, 0, sizeof r);
    double t0 = xksm__now_s(), t = t0;

    sem_corpus c = {0};
    xksm_status rc = sem_collect_tokens(x, minc, &c);
    r.memories = c.nm;
    r.tokens = (size_t)c.ntok;
    r.vocab = c.v.n;
    r.t_tokens = xksm__now_s() - t;
    if (rc == XKSM_OK && (c.v.n <= dim + 16 || c.kept_tokens == 0))
        rc = xksm__fail(x, XKSM_EINVAL, "semantic: vocabulary %u too small for dim %zu", c.v.n, dim);

    xksm_csr A = {0}, At = {0};
    if (rc == XKSM_OK)
        rc = sem_build_ppmi(x, &c, win, sub_t, cds, shift, &A, &At, &r.pairs, &r.t_cooc, &r.t_ppmi);
    r.nnz = A.nnz;

    t = xksm__now_s();
    float *U = NULL, *Vr = NULL, *sig = NULL;
    if (rc == XKSM_OK) {
        U = malloc(sizeof *U * c.v.n * dim);
        Vr = malloc(sizeof *Vr * c.v.n * dim);
        sig = malloc(sizeof *sig * dim);
        if (!U || !Vr || !sig)
            rc = XKSM_ENOMEM;
        else {
            int done = 0;
#ifdef XKSM_HAVE_OPENCL
            if (o.gpu >= 1)
                done = xksm__ocl_rsvd(&A, &At, dim, 16, q, 0x5EED, U, sig, Vr, r.device,
                                      sizeof r.device);
#endif
            r.gpu_used = done;
            if (!done && o.gpu == 1)
                rc = xksm__fail(x, XKSM_EIO, "semantic: GPU required but unavailable");
            else if (!done &&
                     !xksm__rsvd(xksm__pool_embed(x), &A, &At, dim, 16, q, 0x5EED, U, sig, Vr))
                rc = xksm__fail(x, XKSM_EIO, "semantic: SVD failed (rank deficient matrix)");
        }
    }
    xksm__csr_free(&A);
    xksm__csr_free(&At);
    if (rc == XKSM_OK) {
        for (uint32_t w = 0; w < c.v.n; ++w) {
            float *uw = U + (size_t)w * dim;
            const float *vw = Vr + (size_t)w * dim;
            for (size_t d = 0; d < dim; ++d)
                uw[d] = (uw[d] + vw[d]) * sqrtf(sig[d]);
            xksm__normalize(uw, dim);
        }
    }
    free(Vr);
    free(sig);
    r.t_svd = xksm__now_s() - t;

    t = xksm__now_s();
    struct xksm_semantic *s = NULL;
    float *mv = NULL;
    uint8_t *has = NULL;
    if (rc == XKSM_OK) {
        s = calloc(1, sizeof *s);
        if (!s)
            rc = XKSM_ENOMEM;
    }
    if (rc == XKSM_OK) {
        s->dim = dim;
        s->vec = U;
        U = NULL;
        s->sif = malloc(sizeof *s->sif * c.v.n);
        s->pc = calloc(dim, sizeof *s->pc);
        if (!s->sif || !s->pc)
            rc = XKSM_ENOMEM;
    }
    if (rc == XKSM_OK)
        rc = sem_compute_mem_vecs(&c, s, sif_a, &mv, &has);
    r.t_embed = xksm__now_s() - t;

    t = xksm__now_s();
    float *ng_vecs = NULL;
    uint32_t ng_buckets = 0;
    uint64_t ng_trained = 0, ng_active_b = 0, ng_total_toks = 0;
    art_mgram_item *mg_items = NULL;
    float *mg_vecs = NULL;
    size_t mg_count = 0;
    if (rc == XKSM_OK)
        rc = sem_train_ngrams(&c.v, s->vec, dim, &ng_vecs, &ng_buckets, &ng_trained, &ng_active_b,
                              &ng_total_toks);
    if (rc == XKSM_OK)
        rc = sem_train_mgrams(&c, s, &mg_items, &mg_vecs, &mg_count);
    if (rc == XKSM_OK) {
        double params[6] = {(double)win, (double)minc, cds, o.shift, sub_t, sif_a};
        rc = sem_persist_model(x, &c, s, mv, has, ng_vecs, ng_buckets, ng_trained, ng_active_b,
                               ng_total_toks, mg_items, mg_vecs, mg_count, params, &r.embedded);
    }
    free(mg_items);
    free(mg_vecs);
    free(ng_vecs);
    if (rc == XKSM_OK)
        rc = art_infini_build(x->art);
    r.t_store = xksm__now_s() - t;
    free(mv);
    free(has);
    free(U);
    if (rc == XKSM_OK) {
        xksm__semantic_free(x);
        s->v = c.v;
        memset(&c.v, 0, sizeof c.v); /* ownership transferred to s */
        s->data_ver = art_change_counter(x->art);
        s->built_memories = c.nm;
        s->sif_a = sif_a;
        s->total_count = c.kept_tokens;
        s->pc_hash = xksm__fnv64(s->pc, dim * sizeof(float));
        x->sem = s;
    } else if (s) {
        free(s->vec);
        free(s->sif);
        free(s->pc);
        free(s);
    }
    sem_corpus_free(&c);
    r.t_total = xksm__now_s() - t0;
    if (rep)
        *rep = r;
    return rc;
}

/* ---- lightweight metadata snapshot (O(1) read for cold path and staleness check) ------ */
typedef struct sem_meta {
    size_t dim;
    float *pc;
    size_t pc_bytes;
    double sif_a;
    uint64_t memories;
    uint64_t vocab_count;
    uint64_t total_count;
} sem_meta;

static void sem_meta_free(sem_meta *m)
{
    free(m->pc);
    memset(m, 0, sizeof *m);
}

static xksm_status read_sem_meta(xksm *x, sem_meta *m)
{
    memset(m, 0, sizeof *m);
    m->sif_a = 1e-3;
    art_vocab_meta vm;
    if (!art_vocab_get_meta(x->art, &vm, NULL, 0) || vm.dim == 0 || vm.nwords == 0)
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic model built");
    m->dim = vm.dim;
    m->pc_bytes = m->dim * sizeof(float);
    m->pc = malloc(m->pc_bytes);
    if (!m->pc)
        return XKSM_ENOMEM;
    if (!art_vocab_get_meta(x->art, &vm, m->pc, m->dim)) {
        sem_meta_free(m);
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic model built");
    }
    m->sif_a = vm.sif_a > 0.0 ? vm.sif_a : 1e-3;
    m->memories = vm.built_memories;
    m->vocab_count = vm.nwords;
    m->total_count = vm.total_count;
    return XKSM_OK;
}

static xksm_status ensure_meta_counts(xksm *x, sem_meta *m)
{
    (void)x;
    if (m->vocab_count == 0 || m->total_count == 0)
        return xksm__fail(x, XKSM_ENOTFOUND, "semantic model is empty");
    return XKSM_OK;
}

/* Check if x->sem is still fresh against cross-process rebuilds via superblock generation. */
static int sem_is_fresh(xksm *x)
{
    if (!x->sem)
        return 0;
    int64_t dv = art_change_counter(x->art);
    if (dv >= 0 && dv == x->sem->data_ver)
        return 1;
    sem_meta m;
    if (read_sem_meta(x, &m) != XKSM_OK) {
        xksm__semantic_free(x);
        return 0;
    }
    uint64_t ph = xksm__fnv64(m.pc, m.pc_bytes);
    int same = m.dim == x->sem->dim && m.memories == x->sem->built_memories &&
               ph == x->sem->pc_hash;
    sem_meta_free(&m);
    if (same) {
        x->sem->data_ver = dv;
        return 1;
    }
    xksm__semantic_free(x);
    return 0;
}

/* load the full persisted model from zero-copy vocab.f16 into x->sem */
static xksm_status load_model(xksm *x)
{
    if (sem_is_fresh(x))
        return XKSM_OK;
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK)
        return rc;
    struct xksm_semantic *s = calloc(1, sizeof *s);
    if (!s) {
        sem_meta_free(&m);
        return XKSM_ENOMEM;
    }
    s->dim = m.dim;
    s->pc = m.pc;
    m.pc = NULL;
    s->built_memories = m.memories;
    s->sif_a = m.sif_a;
    s->total_count = m.total_count;
    s->pc_hash = xksm__fnv64(s->pc, s->dim * sizeof(float));
    s->data_ver = art_change_counter(x->art);

    uint64_t total = 0;
    uint32_t vn = (uint32_t)m.vocab_count;
    if (!vocab_reserve(&s->v, vn, (size_t)vn * 10u) ||
        !(s->vec = malloc(sizeof *s->vec * (size_t)vn * s->dim))) {
        rc = XKSM_ENOMEM;
    }
    for (uint32_t i = 0; rc == XKSM_OK && i < vn; ++i) {
        const char *w = NULL;
        uint64_t cnt = 0;
        if (!art_vocab_get_by_id(x->art, i, &w, &cnt, s->vec + (size_t)i * s->dim, s->dim) || !w)
            continue;
        uint32_t id = vocab_find(&s->v, w, strlen(w), 1);
        if (id == UINT32_MAX) {
            rc = XKSM_ENOMEM;
            break;
        }
        s->v.count[id] = cnt;
        total += cnt;
    }
    if (rc == XKSM_OK && s->v.n && total > 0) {
        s->sif = malloc(sizeof *s->sif * s->v.n);
        if (!s->sif)
            rc = XKSM_ENOMEM;
        for (uint32_t w = 0; s->sif && w < s->v.n; ++w)
            s->sif[w] = (float)(m.sif_a / (m.sif_a + (double)s->v.count[w] / (double)total));
    }
    if (rc != XKSM_OK || !s->v.n || total == 0) {
        vocab_free(&s->v);
        free(s->vec);
        free(s->sif);
        free(s->pc);
        free(s);
        return rc != XKSM_OK ? rc : xksm__fail(x, XKSM_ENOTFOUND, "semantic model is empty");
    }
    x->sem = s;
    return XKSM_OK;
}

/* O(1) dim query without loading full vocabulary when x->sem is NULL. */
size_t xksm_semantic_dim(xksm *x)
{
    if (!x || !x->art)
        return 0;
    if (sem_is_fresh(x))
        return x->sem->dim;
    return art_vocab_dim(x->art);
}

/* ---- query token deduplication -------------------------------------------------------- */
typedef struct qtok {
    char tok[MAXTOK];
    size_t len;
    size_t occ;
} qtok;

static size_t collect_unique_qtoks(const char *text, size_t len, qtok **out_qt,
                                     size_t **out_seq, size_t *out_nseq)
{
    size_t n = 0, cap = 0, nseq = 0, scap = 0, pos = 0, tl;
    qtok *qt = NULL;
    size_t *seq = NULL;
    char tok[MAXTOK];
    while ((tl = next_token(text, len, &pos, tok)) > 0) {
        size_t idx = n;
        for (size_t i = 0; i < n; ++i)
            if (qt[i].len == tl && !memcmp(qt[i].tok, tok, tl)) {
                qt[i].occ++;
                idx = i;
                break;
            }
        if (idx == n) {
            if (n == cap) {
                size_t nc = cap ? 2 * cap : 32;
                qtok *nq = realloc(qt, nc * sizeof *nq);
                if (!nq) {
                    free(qt);
                    free(seq);
                    *out_qt = NULL;
                    if (out_seq)
                        *out_seq = NULL;
                    return (size_t)-1;
                }
                qt = nq;
                cap = nc;
            }
            memcpy(qt[n].tok, tok, tl);
            qt[n].tok[tl] = 0;
            qt[n].len = tl;
            qt[n].occ = 1;
            ++n;
        }
        if (out_seq) {
            if (nseq == scap) {
                size_t nc = scap ? 2 * scap : 64;
                size_t *ns = realloc(seq, nc * sizeof *ns);
                if (!ns) {
                    free(qt);
                    free(seq);
                    *out_qt = NULL;
                    *out_seq = NULL;
                    return (size_t)-1;
                }
                seq = ns;
                scap = nc;
            }
            seq[nseq++] = idx;
        }
    }
    *out_qt = qt;
    if (out_seq)
        *out_seq = seq;
    if (out_nseq)
        *out_nseq = nseq;
    return n;
}

/* Cold single-query plain embed via UNIQUE index on semantic_vocab(word).
 * Fetches each unique word once, accumulates in exact original token order for bit-parity. */
static xksm_status cold_embed_plain(xksm *x, const char *text, size_t len, float *out, size_t dim)
{
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK)
        return rc;
    if (dim != m.dim) {
        size_t md = m.dim;
        sem_meta_free(&m);
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, md);
    }
    rc = ensure_meta_counts(x, &m);
    if (rc != XKSM_OK) {
        sem_meta_free(&m);
        return rc;
    }
    qtok *qt = NULL;
    size_t *seq = NULL, nseq = 0;
    size_t nq = collect_unique_qtoks(text, len, &qt, &seq, &nseq);
    if (nq == (size_t)-1) {
        sem_meta_free(&m);
        return XKSM_ENOMEM;
    }
    uint8_t *found = calloc(nq ? nq : 1, 1);
    float *sifs = calloc(nq ? nq : 1, sizeof *sifs);
    float *vecs = malloc((nq ? nq : 1) * dim * sizeof *vecs);
    if (!found || !sifs || !vecs)
        rc = XKSM_ENOMEM;
    for (size_t i = 0; rc == XKSM_OK && i < nq; ++i) {
        uint64_t cnt = 0;
        if (art_vocab_lookup(x->art, qt[i].tok, NULL, &cnt, vecs + i * dim, dim)) {
            found[i] = 1;
            sifs[i] = (float)(m.sif_a / (m.sif_a + (double)cnt / (double)m.total_count));
        }
    }
    double t0_cold = xksm__now_s();
    uint64_t ng_word_hits = 0, ng_oov_hits = 0, ng_bg_hits = 0;
    memset(out, 0, sizeof(float) * dim);
    float wsum = 0.0f;
    float ng_stack[512], bg_stack[512];
    float *ng_tmp = (dim <= 512u) ? ng_stack : malloc(dim * sizeof(float));
    float *bg_tmp = (dim <= 512u) ? bg_stack : malloc(dim * sizeof(float));
    char bg[MAXBG];
    for (size_t si = 0; rc == XKSM_OK && si < nseq; ++si) {
        size_t qi = seq[si];
        if (found[qi]) {
            const float *wv = vecs + qi * dim;
            int has_ng = (qt[qi].len >= 4u && !xksm__port_stop(qt[qi].tok, qt[qi].len) && ng_tmp &&
                          art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, ng_tmp, dim));
            if (has_ng) {
                xksm__normalize(ng_tmp, dim);
                float sf = sifs[qi];
                for (size_t d = 0; d < dim; ++d)
                    out[d] += sf * (0.85f * wv[d] + 0.15f * ng_tmp[d]);
                ng_word_hits++;
            } else {
                for (size_t d = 0; d < dim; ++d)
                    out[d] += sifs[qi] * wv[d];
            }
            wsum += 1.0f;
        } else if (qt[qi].len >= NGRAM_MIN && ng_tmp &&
                   art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, ng_tmp, dim)) {
            xksm__normalize(ng_tmp, dim);
            for (size_t d = 0; d < dim; ++d)
                out[d] += 0.85f * ng_tmp[d];
            wsum += 1.0f;
            ng_oov_hits++;
        }
        if (si > 0 && bg_tmp) {
            size_t pqi = seq[si - 1u];
            size_t bgl = 0;
            if (build_bigram_str(qt[pqi].tok, qt[pqi].len, qt[qi].tok, qt[qi].len, bg, &bgl)) {
                uint64_t bcnt = 0;
                if (art_vocab_lookup(x->art, bg, NULL, &bcnt, bg_tmp, dim)) {
                    float bsif =
                        (float)(m.sif_a / (m.sif_a + (double)bcnt / (double)m.total_count));
                    float coeff = 0.5f * bsif;
                    for (size_t d = 0; d < dim; ++d)
                        out[d] += coeff * bg_tmp[d];
                    wsum += 0.5f;
                    ng_bg_hits++;
                }
            }
        }
    }
    if (ng_tmp != ng_stack)
        free(ng_tmp);
    if (bg_tmp != bg_stack)
        free(bg_tmp);
    uint64_t mg_tri_hits = 0, mg_quad_hits = 0;
    if (rc == XKSM_OK && nseq >= 2u) {
        const char **ptoks = malloc(nseq * sizeof *ptoks);
        size_t *plens = malloc(nseq * sizeof *plens);
        if (ptoks && plens) {
            for (size_t si = 0; si < nseq; ++si) {
                ptoks[si] = qt[seq[si]].tok;
                plens[si] = qt[seq[si]].len;
            }
            sem_fuse_mgrams(x->art, ptoks, plens, nseq, dim, m.sif_a, (double)m.total_count, out,
                            &wsum, NULL, &ng_bg_hits, &mg_tri_hits, &mg_quad_hits);
        }
        free(ptoks);
        free(plens);
    }
    art_telem_record_embed(x->art, ng_word_hits, ng_oov_hits, ng_bg_hits, (uint64_t)nseq,
                           (uint64_t)((xksm__now_s() - t0_cold) * 1e6));
    {
        uint64_t emb_inj = ng_word_hits + ng_oov_hits + ng_bg_hits + mg_tri_hits + mg_quad_hits;
        art_telem_record_pteca(x->art, (uint64_t)nseq, 0ull, emb_inj, 0ull, ng_bg_hits,
                               mg_tri_hits, mg_quad_hits, 0ull, 0ull, 0ull);
    }
    free(found);
    free(sifs);
    free(vecs);
    free(seq);
    free(qt);
    if (rc == XKSM_OK && wsum <= 0.0f)
        rc = xksm__fail(x, XKSM_EINVAL, "no known word in the text");
    if (rc == XKSM_OK) {
        double dot = 0;
        for (size_t d = 0; d < dim; ++d) {
            out[d] /= wsum;
            dot += (double)out[d] * m.pc[d];
        }
        for (size_t d = 0; d < dim; ++d)
            out[d] -= (float)dot * m.pc[d];
    }
    sem_meta_free(&m);
    return rc;
}

xksm_status xksm_semantic_embed(xksm *x, const char *text, size_t len, float *out, size_t dim)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (!sem_is_fresh(x))
        return cold_embed_plain(x, text, len, out, dim);
    if (dim != x->sem->dim)
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, x->sem->dim);
    if (!embed_text(x->art, x->sem, &x->sem->v, text, len, out))
        return xksm__fail(x, XKSM_EINVAL, "no known word in the text");
    return XKSM_OK;
}

xksm_status xksm_semantic_port_load(xksm *x, const char *path)
{
    if (!x || !path)
        return XKSM_EINVAL;
    xksm_port *p = xksm__port_open(path);
    if (!p)
        return xksm__fail(x, XKSM_EIO, "port %s: not a readable XKSMPRT1 file", path);
    xksm__port_close(x->port);
    x->port = p;
    if (x->sem) /* targets depend on the port: rebuild on next use */
        targets_free(x->sem);
    return XKSM_OK;
}

/* ---- target snapshot <store>.ptgt ------------------------------------------------------
 * header 256 B: "XKSMPTG1", u32 port dim, u32 16, u64 port size, i64 port mtime ns,
 * u64 port keys, u64 vocabulary size, u64 memories the table was built from, u64 n[16];
 * then per bucket: tid u32[n], tpid u32[n], scale f32[n], pad 64, code i8[n x dim], pad 64. */
enum { TGT_HEADER = 256 };

static int tgt_path(xksm *x, char *out, size_t cap)
{
    const char *f = art_path(x->art);
    if (!f || !*f || getenv("XKSM_NO_VIDX"))
        return 0;
    int n = snprintf(out, cap, "%s/port.ptgt", f);
    return n > 0 && (size_t)n < cap;
}

/* the identity a snapshot must match: port file, port shape, word table */
static void tgt_ident_raw(const xksm_port *port, uint64_t vocab_n, uint64_t built_mem,
                          uint64_t id[6])
{
    int64_t mt;
    xksm__port_ident(port, &id[0], &mt);
    id[1] = (uint64_t)mt;
    id[2] = xksm__port_size(port);
    id[3] = xksm__port_dim(port);
    id[4] = vocab_n;
    id[5] = built_mem;
}

static size_t tgt_layout(const size_t n[16], size_t pd, size_t off[16])
{
    size_t o = TGT_HEADER;
    for (int b = 0; b < 16; ++b) {
        off[b] = o;
        o = xksm__up64(o + n[b] * (2 * sizeof(uint32_t) + sizeof(float)));
        o = xksm__up64(o + n[b] * pd);
    }
    return o;
}

/* Map .ptgt and validate every tid/tpid bound against vocab_n and port_size. */
static int tgt_map_raw(xksm *x, uint64_t vocab_n, uint64_t built_mem, struct tgt tg[16],
                       void **tmap_out, size_t *tmap_len_out)
{
    char path[4096];
    if (!tgt_path(x, path, sizeof path))
        return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    struct stat st;
    void *m = MAP_FAILED;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= TGT_HEADER)
        m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return 0;
    const uint8_t *h = m;
    uint64_t want[6], have[6], cnt[16];
    uint32_t pd32, nb;
    tgt_ident_raw(x->port, vocab_n, built_mem, want);
    memcpy(&pd32, h + 8, 4);
    memcpy(&nb, h + 12, 4);
    memcpy(have, h + 16, sizeof have);
    memcpy(cnt, h + 64, sizeof cnt);
    size_t n[16], off[16], pd = xksm__port_dim(x->port), psize = xksm__port_size(x->port);
    int ok = !memcmp(h, "XKSMPTG1", 8) && pd32 == pd && nb == 16 && !memcmp(have, want, sizeof want);
    for (int b = 0; ok && b < 16; ++b) {
        ok = cnt[b] <= vocab_n;
        n[b] = (size_t)cnt[b];
    }
    if (!ok || tgt_layout(n, pd, off) != (size_t)st.st_size) {
        munmap(m, (size_t)st.st_size);
        return 0;
    }
    for (int b = 0; b < 16; ++b) {
        uint8_t *p = (uint8_t *)m + off[b];
        tg[b].n = n[b];
        tg[b].tid = (uint32_t *)(void *)p;
        tg[b].tpid = (uint32_t *)(void *)(p + n[b] * sizeof(uint32_t));
        tg[b].scale = (float *)(void *)(p + 2 * n[b] * sizeof(uint32_t));
        tg[b].code =
            (int8_t *)(p + xksm__up64(off[b] + n[b] * (2 * sizeof(uint32_t) + sizeof(float))) -
                       off[b]);
        /* Validate every tid and tpid bound to prevent OOB reads on corrupt snapshots. */
        for (size_t i = 0; i < n[b]; ++i) {
            if ((uint64_t)tg[b].tid[i] >= vocab_n || (size_t)tg[b].tpid[i] >= psize) {
                memset(tg, 0, sizeof(struct tgt) * 16);
                munmap(m, (size_t)st.st_size);
                return 0;
            }
        }
    }
    *tmap_out = m;
    *tmap_len_out = (size_t)st.st_size;
    return 1;
}

static void tgt_write(xksm *x, const struct xksm_semantic *s)
{
    char path[4096], tmp[4200];
    if (!tgt_path(x, path, sizeof path))
        return;
    int fd = xksm__open_temp(path, tmp, sizeof tmp);
    if (fd < 0)
        return;
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        unlink(tmp);
        return;
    }
    size_t n[16], off[16], pd = xksm__port_dim(x->port);
    uint8_t h[TGT_HEADER] = {0};
    uint64_t id[6], cnt[16];
    uint32_t pd32 = (uint32_t)pd, nb = 16;
    tgt_ident_raw(x->port, s->v.n, xksm_semantic_built_memories(x), id);
    for (int b = 0; b < 16; ++b)
        cnt[b] = n[b] = s->tg[b].n;
    size_t total = tgt_layout(n, pd, off);
    memcpy(h, "XKSMPTG1", 8);
    memcpy(h + 8, &pd32, 4);
    memcpy(h + 12, &nb, 4);
    memcpy(h + 16, id, sizeof id);
    memcpy(h + 64, cnt, sizeof cnt);
    int ok = fwrite(h, 1, TGT_HEADER, f) == TGT_HEADER;
    for (int b = 0; ok && b < 16; ++b) {
        const struct tgt *t = &s->tg[b];
        if (t->n == 0)
            continue; /* guard nonnull pointers for empty buckets (UBSan) */
        size_t code_off = xksm__up64(off[b] + n[b] * (2 * sizeof(uint32_t) + sizeof(float)));
        ok = fseeko(f, (off_t)off[b], SEEK_SET) == 0 &&
             fwrite(t->tid, sizeof *t->tid, t->n, f) == t->n &&
             fwrite(t->tpid, sizeof *t->tpid, t->n, f) == t->n &&
             fwrite(t->scale, sizeof *t->scale, t->n, f) == t->n &&
             fseeko(f, (off_t)code_off, SEEK_SET) == 0 && fwrite(t->code, pd, t->n, f) == t->n;
    }
    /* extend to the exact layout size (trailing padding) */
    ok = ok && fseeko(f, (off_t)total - 1, SEEK_SET) == 0 && fputc(0, f) != EOF &&
         ftello(f) == (off_t)total;
    ok = fclose(f) == 0 && ok;
    if (ok)
        ok = rename(tmp, path) == 0;
    if (!ok)
        unlink(tmp);
}

/* per bucket: the store words that have a port vector, as lattice codes (expansion
 * targets); mapped from the snapshot when it matches, else built and written */
static xksm_status build_targets(xksm *x)
{
    struct xksm_semantic *s = x->sem;
    if (s->targets)
        return XKSM_OK;
    if (tgt_map_raw(x, s->v.n, xksm_semantic_built_memories(x), s->tg, &s->tmap, &s->tmap_len)) {
        s->targets = 1;
        return XKSM_OK;
    }
    size_t pd = xksm__port_dim(x->port), cap[16] = {0};
    for (uint32_t w = 0; w < s->v.n; ++w) {
        const char *word = s->v.arena + s->v.off[w];
        size_t n = strlen(word);
        if (xksm__port_stop(word, n))
            continue;
        int64_t pi = xksm__port_find(x->port, word, n);
        if (pi < 0)
            continue;
        int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
        struct tgt *t = &s->tg[b];
        if (t->n == cap[b]) {
            cap[b] = cap[b] ? 2 * cap[b] : 1024;
            uint32_t *a = realloc(t->tid, sizeof *a * cap[b]);
            if (a)
                t->tid = a;
            uint32_t *c = realloc(t->tpid, sizeof *c * cap[b]);
            if (c)
                t->tpid = c;
            float *sc = realloc(t->scale, sizeof *sc * cap[b]);
            if (sc)
                t->scale = sc;
            int8_t *cd = realloc(t->code, pd * cap[b]);
            if (cd)
                t->code = cd;
            if (!a || !c || !sc || !cd) {
                targets_free(s);
                return XKSM_ENOMEM;
            }
        }
        t->tid[t->n] = w;
        t->tpid[t->n] = (uint32_t)pi;
        t->scale[t->n] = xksm__lattice_encode(xksm__port_vec(x->port, (size_t)pi), pd,
                                              t->code + t->n * pd);
        t->n++;
    }
    s->targets = 1;
    tgt_write(x, s);
    return XKSM_OK;
}

typedef struct thit {
    float score;
    uint32_t i; /* index within the bucket */
} thit;

static int thit_desc(const void *a, const void *b)
{
    const thit *p = a, *q = b;
    if (p->score != q->score)
        return p->score < q->score ? 1 : -1;
    return p->i < q->i ? -1 : p->i > q->i;
}

/* the port recorded in the store (kv key semantic:port), loaded on first use */
static xksm_status ensure_port(xksm *x)
{
    char path[4096] = {0};
    size_t n = 0;
    if (art_kv_get(x->art, "semantic:port", path, sizeof path - 1, &n) != XKSM_OK || n == 0)
        return XKSM_OK;
    path[n < sizeof path ? n : sizeof path - 1] = 0;
    return xksm_semantic_port_load(x, path);
}

/* Cold single-query expanded embed: uses semantic_meta + mapped .ptgt + point lookups on
 * semantic_vocab(word) and semantic_vocab(id). Returns 1 if handled, 0 if .ptgt needs build. */
static int try_cold_embed_expanded(xksm *x, const char *text, size_t len,
                                   const xksm_expand_opts *opts, float *out, size_t dim,
                                   size_t *expanded, xksm_status *rc_out)
{
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK) {
        *rc_out = rc;
        return 1;
    }
    if (dim != m.dim) {
        size_t md = m.dim;
        sem_meta_free(&m);
        *rc_out = xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, md);
        return 1;
    }
    rc = ensure_meta_counts(x, &m);
    if (rc != XKSM_OK) {
        sem_meta_free(&m);
        *rc_out = rc;
        return 1;
    }
    if (!x->port && (rc = ensure_port(x)) != XKSM_OK) {
        sem_meta_free(&m);
        *rc_out = rc;
        return 1;
    }
    if (!x->port) {
        sem_meta_free(&m);
        *rc_out = xksm__fail(x, XKSM_ENOTFOUND, "no semantic port loaded");
        return 1;
    }

    struct tgt tg[16];
    memset(tg, 0, sizeof tg);
    void *tmap = NULL;
    size_t tmap_len = 0;
    if (!tgt_map_raw(x, m.vocab_count, m.memories, tg, &tmap, &tmap_len)) {
        sem_meta_free(&m);
        return 0; /* .ptgt missing or stale: fall back once to full load + build_targets */
    }

    xksm_expand_opts o = {0};
    if (opts)
        o = *opts;
    size_t k = o.k ? o.k : 5;
    float min_cos = o.min_cos > 0 ? o.min_cos : 0.6f, alpha = o.alpha > 0 ? o.alpha : 0.5f;
    if (k > 64)
        k = 64;

    qtok *qt = NULL;
    size_t *seq = NULL, nseq = 0;
    size_t nq = collect_unique_qtoks(text, len, &qt, &seq, &nseq);
    if (nq == (size_t)-1) {
        munmap(tmap, tmap_len);
        sem_meta_free(&m);
        *rc_out = XKSM_ENOMEM;
        return 1;
    }

    size_t pd = xksm__port_dim(x->port);
    int8_t *qcode = malloc(pd);
    float *wbuf = malloc(dim * sizeof *wbuf);
    float *ng_buf = malloc(dim * sizeof *ng_buf);
    if (!qcode || !wbuf || !ng_buf)
        rc = XKSM_ENOMEM;

    double t0_ce = xksm__now_s();
    uint64_t ng_word_hits = 0, ng_oov_hits = 0, ng_bg_hits = 0;
    size_t known = 0, added = 0;
    float wsum = 0.0f;
    memset(out, 0, sizeof(float) * dim);
    if (rc == XKSM_OK) {
        xksm_vbackend be = xksm__vbackend_cpu(xksm__pool(x));
        enum { RCAND = 256 };
        xksm_hit cand[RCAND];
        thit hit[RCAND];
        int dbg = getenv("XKSM_EXP_DEBUG") != NULL;

        for (size_t qi = 0; qi < nq && rc == XKSM_OK; ++qi) {
            uint32_t wid = UINT32_MAX;
            uint64_t cnt = 0;
            if (art_vocab_lookup(x->art, qt[qi].tok, &wid, &cnt, wbuf, dim)) {
                float sif = (float)(m.sif_a / (m.sif_a + (double)cnt / (double)m.total_count));
                int has_ng = (qt[qi].len >= 4u && !xksm__port_stop(qt[qi].tok, qt[qi].len) &&
                              art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, ng_buf, dim));
                if (has_ng) {
                    xksm__normalize(ng_buf, dim);
                    ng_word_hits += qt[qi].occ;
                }
                for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                    if (has_ng) {
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += sif * (0.85f * wbuf[d] + 0.15f * ng_buf[d]);
                    } else {
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += sif * wbuf[d];
                    }
                    wsum += 1.0f;
                    ++known;
                }
            } else {
                wid = UINT32_MAX;
                if (qt[qi].len >= NGRAM_MIN &&
                    art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, wbuf, dim)) {
                    xksm__normalize(wbuf, dim);
                    ng_oov_hits += qt[qi].occ;
                    for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += 0.85f * wbuf[d];
                        wsum += 1.0f;
                        ++known;
                    }
                }
            }

            if (xksm__port_stop(qt[qi].tok, qt[qi].len) || (wid != UINT32_MAX && o.unknown_only))
                continue;
            int64_t pi = xksm__port_find(x->port, qt[qi].tok, qt[qi].len);
            if (pi < 0)
                continue;
            int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
            const struct tgt *tb = &tg[b];
            if (!tb->n)
                continue;
            const float *qv = xksm__port_vec(x->port, (size_t)pi);
            (void)xksm__lattice_encode(qv, pd, qcode);
            size_t R = RCAND < tb->n ? RCAND : tb->n;
            size_t nc = be.topk_i8(be.ctx, tb->code, tb->scale, tb->n, pd, qcode, R, cand);
            size_t nh = 0;
            for (size_t c = 0; c < nc; ++c)
                hit[nh++] = (thit){xksm__dot_f32(xksm__port_vec(x->port, tb->tpid[cand[c].index]),
                                                 qv, pd),
                                   cand[c].index};
            qsort(hit, nh, sizeof *hit, thit_desc);

            size_t taken = 0;
            for (size_t h = 0; h < nh && taken < k; ++h) {
                if (hit[h].score < min_cos)
                    break;
                uint32_t t = tb->tid[hit[h].i];
                if (t == wid)
                    continue;
                uint64_t tcnt = 0;
                if (art_vocab_get_by_id(x->art, t, NULL, &tcnt, wbuf, dim)) {
                    if (dbg)
                        fprintf(stderr, "expand %.*s -> id=%u (%.3f)\n", (int)qt[qi].len,
                                qt[qi].tok, t, (double)hit[h].score);
                    float tsif = (float)(m.sif_a / (m.sif_a + (double)tcnt / (double)m.total_count));
                    float coeff = alpha * hit[h].score * tsif;
                    for (size_t occ = 0; occ < qt[qi].occ; ++occ)
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += coeff * wbuf[d];
                    ++taken;
                }
            }
            added += taken * qt[qi].occ;
        }
        char bg[MAXBG];
        for (size_t si = 1; si < nseq && rc == XKSM_OK; ++si) {
            size_t pqi = seq[si - 1u], qi = seq[si], bgl = 0;
            if (build_bigram_str(qt[pqi].tok, qt[pqi].len, qt[qi].tok, qt[qi].len, bg, &bgl)) {
                uint64_t bcnt = 0;
                if (art_vocab_lookup(x->art, bg, NULL, &bcnt, wbuf, dim)) {
                    float bsif =
                        (float)(m.sif_a / (m.sif_a + (double)bcnt / (double)m.total_count));
                    float coeff = 0.5f * bsif;
                    for (size_t d = 0; d < dim; ++d)
                        out[d] += coeff * wbuf[d];
                    wsum += 0.5f;
                    ++known;
                    ng_bg_hits++;
                }
            }
        }
    }

    uint64_t mg_tri_hits = 0, mg_quad_hits = 0;
    if (rc == XKSM_OK && nseq >= 2u) {
        const char **ptoks = malloc(nseq * sizeof *ptoks);
        size_t *plens = malloc(nseq * sizeof *plens);
        if (ptoks && plens) {
            for (size_t si = 0; si < nseq; ++si) {
                ptoks[si] = qt[seq[si]].tok;
                plens[si] = qt[seq[si]].len;
            }
            sem_fuse_mgrams(x->art, ptoks, plens, nseq, dim, m.sif_a, (double)m.total_count, out,
                            &wsum, &known, &ng_bg_hits, &mg_tri_hits, &mg_quad_hits);
        }
        free(ptoks);
        free(plens);
    }
    art_telem_record_embed(x->art, ng_word_hits, ng_oov_hits, ng_bg_hits, (uint64_t)nseq,
                           (uint64_t)((xksm__now_s() - t0_ce) * 1e6));
    {
        uint64_t emb_inj = ng_word_hits + ng_oov_hits + ng_bg_hits + mg_tri_hits + mg_quad_hits;
        art_telem_record_pteca(x->art, (uint64_t)nseq, 0ull, emb_inj, 0ull, ng_bg_hits,
                               mg_tri_hits, mg_quad_hits, 0ull, 0ull, 0ull);
    }
    free(ng_buf);
    free(wbuf);
    free(qcode);
    free(seq);
    free(qt);
    munmap(tmap, tmap_len);

    if (rc == XKSM_OK && !known && !added)
        rc = xksm__fail(x, XKSM_EINVAL, "no known or related word in the text");
    if (rc == XKSM_OK) {
        double dot = 0;
        float denom = wsum > 0.0f ? wsum : 1.0f;
        for (size_t d = 0; d < dim; ++d) {
            out[d] /= denom;
            dot += (double)out[d] * m.pc[d];
        }
        for (size_t d = 0; d < dim; ++d)
            out[d] -= (float)dot * m.pc[d];
        if (expanded)
            *expanded = added;
    }
    sem_meta_free(&m);
    *rc_out = rc;
    return 1;
}

xksm_status xksm_semantic_embed_expanded(xksm *x, const char *text, size_t len,
                                         const xksm_expand_opts *opts, float *out, size_t dim,
                                         size_t *expanded)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (expanded)
        *expanded = 0;
    /* Cold single-query fast path: avoid scanning 105k vocab rows when x->sem is not loaded. */
    if (!sem_is_fresh(x)) {
        xksm_status cold_rc = XKSM_OK;
        if (try_cold_embed_expanded(x, text, len, opts, out, dim, expanded, &cold_rc))
            return cold_rc;
    }
    xksm_status rc = load_model(x);
    if (rc != XKSM_OK)
        return rc;
    struct xksm_semantic *s = x->sem;
    if (dim != s->dim)
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, s->dim);
    if (!x->port && (rc = ensure_port(x)) != XKSM_OK)
        return rc;
    if (!x->port)
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic port loaded");
    if ((rc = build_targets(x)) != XKSM_OK)
        return rc;
    xksm_expand_opts o = {0};
    if (opts)
        o = *opts;
    size_t k = o.k ? o.k : 5;
    float min_cos = o.min_cos > 0 ? o.min_cos : 0.6f, alpha = o.alpha > 0 ? o.alpha : 0.5f;
    if (k > 64)
        k = 64;
    qtok *qt = NULL;
    size_t *seq = NULL, nseq = 0;
    size_t nq = collect_unique_qtoks(text, len, &qt, &seq, &nseq);
    if (nq == (size_t)-1)
        return XKSM_ENOMEM;
    size_t pd = xksm__port_dim(x->port);
    xksm_vbackend be = xksm__vbackend_cpu(xksm__pool(x));
    enum { RCAND = 256 };
    xksm_hit cand[RCAND];
    thit hit[RCAND];
    int8_t *qcode = malloc(pd);
    float *ng_tmp = malloc(dim * sizeof *ng_tmp);
    if (!qcode || !ng_tmp) {
        free(qcode);
        free(ng_tmp);
        free(seq);
        free(qt);
        return XKSM_ENOMEM;
    }
    double t0_we = xksm__now_s();
    uint64_t ng_word_hits = 0, ng_oov_hits = 0, ng_bg_hits = 0;
    int dbg = getenv("XKSM_EXP_DEBUG") != NULL;
    size_t known = 0, added = 0;
    float wsum = 0.0f;
    memset(out, 0, sizeof(float) * dim);
    for (size_t qi = 0; qi < nq; ++qi) {
        uint32_t w = vocab_find(&s->v, qt[qi].tok, qt[qi].len, 0);
        if (w != UINT32_MAX) { /* typed word: full SIF weight + F16 char n-gram context fusion */
            const float *wv = s->vec + (size_t)w * dim;
            int has_ng = (qt[qi].len >= 4u && !xksm__port_stop(qt[qi].tok, qt[qi].len) &&
                          art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, ng_tmp, dim));
            if (has_ng) {
                xksm__normalize(ng_tmp, dim);
                ng_word_hits += qt[qi].occ;
            }
            for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                if (has_ng) {
                    for (size_t d = 0; d < dim; ++d)
                        out[d] += s->sif[w] * (0.85f * wv[d] + 0.15f * ng_tmp[d]);
                } else {
                    for (size_t d = 0; d < dim; ++d)
                        out[d] += s->sif[w] * wv[d];
                }
                wsum += 1.0f;
                ++known;
            }
        } else if (qt[qi].len >= NGRAM_MIN &&
                   art_ngrams_embed_word(x->art, qt[qi].tok, qt[qi].len, ng_tmp, dim)) {
            xksm__normalize(ng_tmp, dim);
            ng_oov_hits += qt[qi].occ;
            for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                for (size_t d = 0; d < dim; ++d)
                    out[d] += 0.85f * ng_tmp[d];
                wsum += 1.0f;
                ++known;
            }
        }
        if (xksm__port_stop(qt[qi].tok, qt[qi].len) || (w != UINT32_MAX && o.unknown_only))
            continue;
        int64_t pi = xksm__port_find(x->port, qt[qi].tok, qt[qi].len);
        if (pi < 0)
            continue;
        int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
        const struct tgt *tg = &s->tg[b];
        if (!tg->n)
            continue;
        /* lattice candidates, then exact cosines on the port vectors (read in place) */
        const float *qv = xksm__port_vec(x->port, (size_t)pi);
        (void)xksm__lattice_encode(qv, pd, qcode);
        size_t R = RCAND < tg->n ? RCAND : tg->n;
        size_t nc = be.topk_i8(be.ctx, tg->code, tg->scale, tg->n, pd, qcode, R, cand);
        size_t nh = 0;
        for (size_t c = 0; c < nc; ++c)
            hit[nh++] = (thit){xksm__dot_f32(xksm__port_vec(x->port, tg->tpid[cand[c].index]), qv, pd),
                               cand[c].index};
        qsort(hit, nh, sizeof *hit, thit_desc);
        size_t taken = 0;
        for (size_t h = 0; h < nh && taken < k; ++h) {
            if (hit[h].score < min_cos)
                break;
            uint32_t t = tg->tid[hit[h].i];
            if (t == w)
                continue; /* the word itself */
            if (dbg)
                fprintf(stderr, "expand %.*s -> %s (%.3f)\n", (int)qt[qi].len, qt[qi].tok,
                        s->v.arena + s->v.off[t], (double)hit[h].score);
            const float *tv = s->vec + (size_t)t * dim;
            float c = alpha * hit[h].score * s->sif[t];
            for (size_t occ = 0; occ < qt[qi].occ; ++occ)
                for (size_t d = 0; d < dim; ++d)
                    out[d] += c * tv[d];
            ++taken;
        }
        added += taken * qt[qi].occ;
    }
    char bg[MAXBG];
    for (size_t si = 1; si < nseq; ++si) {
        size_t pqi = seq[si - 1u], qi = seq[si], bgl = 0;
        if (build_bigram_str(qt[pqi].tok, qt[pqi].len, qt[qi].tok, qt[qi].len, bg, &bgl)) {
            uint32_t bw = vocab_find(&s->v, bg, bgl, 0);
            if (bw != UINT32_MAX) {
                const float *bv = s->vec + (size_t)bw * dim;
                float coeff = 0.5f * s->sif[bw];
                for (size_t d = 0; d < dim; ++d)
                    out[d] += coeff * bv[d];
                wsum += 0.5f;
                ++known;
                ng_bg_hits++;
            }
        }
    }
    uint64_t mg_tri_hits = 0, mg_quad_hits = 0;
    if (nseq >= 2u) {
        const char **ptoks = malloc(nseq * sizeof *ptoks);
        size_t *plens = malloc(nseq * sizeof *plens);
        if (ptoks && plens) {
            for (size_t si = 0; si < nseq; ++si) {
                ptoks[si] = qt[seq[si]].tok;
                plens[si] = qt[seq[si]].len;
            }
            sem_fuse_mgrams(x->art, ptoks, plens, nseq, dim, s->sif_a > 0.0 ? s->sif_a : 1e-3,
                            (double)(s->total_count ? s->total_count : 1ull), out, &wsum, &known,
                            &ng_bg_hits, &mg_tri_hits, &mg_quad_hits);
        }
        free(ptoks);
        free(plens);
    }
    art_telem_record_embed(x->art, ng_word_hits, ng_oov_hits, ng_bg_hits, (uint64_t)nseq,
                           (uint64_t)((xksm__now_s() - t0_we) * 1e6));
    {
        uint64_t emb_inj = ng_word_hits + ng_oov_hits + ng_bg_hits + mg_tri_hits + mg_quad_hits;
        art_telem_record_pteca(x->art, (uint64_t)nseq, 0ull, emb_inj, 0ull, ng_bg_hits,
                               mg_tri_hits, mg_quad_hits, 0ull, 0ull, 0ull);
    }
    free(ng_tmp);
    free(qcode);
    free(seq);
    free(qt);
    if (!known && !added)
        return xksm__fail(x, XKSM_EINVAL, "no known or related word in the text");
    double dot = 0;
    float denom = wsum > 0.0f ? wsum : 1.0f;
    for (size_t d = 0; d < dim; ++d) {
        out[d] /= denom;
        dot += (double)out[d] * s->pc[d];
    }
    for (size_t d = 0; d < dim; ++d)
        out[d] -= (float)dot * s->pc[d];
    if (expanded)
        *expanded = added;
    return XKSM_OK;
}

xksm_status xksm_semantic_port_set(xksm *x, const char *path)
{
    if (!x || !x->art || !path || strlen(path) >= 4096)
        return XKSM_EINVAL;
    xksm_status rc = xksm_semantic_port_load(x, path);
    if (rc != XKSM_OK)
        return rc;
    rc = art_kv_put(x->art, "semantic:port", path, strlen(path));
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "port record: %s", art_errmsg(x->art));
    return XKSM_OK;
}

/* vector branch of recall: O(1) dim check, cold point-lookup embed + port expansion, lattice scan */
typedef struct recall_ctx {
    const char *text;
    const xksm_expand_opts *xo;
    uint64_t budget_us;
} recall_ctx;

static xksm_status recall_vector_side(xksm *x, void *ctx, const xksm_vector_opts *vo,
                                      xksm_search_result *out)
{
    recall_ctx *c = ctx;
    memset(out, 0, sizeof *out);
    size_t dim = xksm_semantic_dim(x);
    if (dim == 0)
        return XKSM_OK; /* no word-vector table yet: the lexical list alone */
    float *q = malloc(sizeof *q * dim);
    if (!q)
        return XKSM_ENOMEM;
    xksm_sched_plan plan;
    xksm__sched_plan(x, c->text, 1, 1, x->port != NULL, c->budget_us, &plan);
    xksm_status rc;
    if (x->port && !plan.skip_port) {
        size_t expanded = 0;
        double tp0 = xksm__now_s();
        rc = xksm_semantic_embed_expanded(x, c->text, strlen(c->text), c->xo, q, dim, &expanded);
        xksm__sched_record(x->sched, XKSM_STAGE_PORT_EXPAND, (xksm__now_s() - tp0) * 1e6,
                           expanded ? (uint64_t)expanded : 1);
    } else {
        if (x->port && plan.skip_port)
            xksm__sched_record_skip(x->sched, XKSM_STAGE_PORT_EXPAND);
        rc = xksm_semantic_embed(x, c->text, strlen(c->text), q, dim);
    }
    if (rc == XKSM_OK)
        rc = xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q, dim, vo, out);
    else if (rc == XKSM_EINVAL) /* no known or related word: the lexical list alone */
        rc = XKSM_OK;
    free(q);
    return rc;
}

xksm_status xksm_semantic_recall(xksm *x, const char *text, const xksm_expand_opts *xo,
                                 const xksm_hybrid_opts *ho, xksm_hybrid_result *out)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (!x->port)
        (void)ensure_port(x); /* load on main thread before concurrent dispatch */
    recall_ctx c = {text, xo, ho ? ho->budget_us : 0};
    return xksm__hybrid_concurrent(x, text, ho, recall_vector_side, &c, 1, out);
}

xksm_status xksm__semantic_recall_nosnip(xksm *x, const char *text, const xksm_expand_opts *xo,
                                         const xksm_hybrid_opts *ho, xksm_hybrid_result *out)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (!x->port)
        (void)ensure_port(x);
    recall_ctx c = {text, xo, ho ? ho->budget_us : 0};
    return xksm__hybrid_concurrent(x, text, ho, recall_vector_side, &c, 0, out);
}

size_t xksm_semantic_built_memories(xksm *x)
{
    if (!x || !x->art)
        return 0;
    return art_vocab_built_memories(x->art);
}

xksm_status xksm_semantic_update(xksm *x, size_t *embedded)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    if (embedded)
        *embedded = 0;
    size_t dim = xksm_semantic_dim(x);
    if (dim == 0)
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic model built");

    (void)art_refresh(x->art);
    char wv[32] = {0};
    size_t wl = 0;
    int64_t upto = 0;
    if (xksm_kv_get(x, "semantic:embedded_upto", wv, sizeof wv - 1, &wl) == XKSM_OK)
        upto = atoll(wv);
    uint64_t n_slots = art_memory_slot_count(x->art);
    int64_t top = (int64_t)n_slots;
    if (top <= upto)
        return XKSM_OK;

    xksm_id *ids = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    for (uint64_t s = (upto > 0 ? (uint64_t)upto : 0ull); s < n_slots; ++s) {
        art_meta_hot mh;
        if (!art_memory_slot_view(x->art, s, 1, &mh, NULL, NULL))
            continue;
        if (mh.has_vec)
            continue;
        if (n == cap) {
            cap = cap ? 2 * cap : 256;
            xksm_id *ni = realloc(ids, sizeof *ni * cap);
            if (!ni) { rc = XKSM_ENOMEM; break; }
            ids = ni;
        }
        ids[n++] = mh.id;
    }

    size_t done = 0;
    if (rc == XKSM_OK && n > 0) {
        int use_cold = !sem_is_fresh(x) && n <= 32;
        if (!use_cold && (rc = load_model(x)) != XKSM_OK) {
            free(ids);
            return rc;
        }
        float *v = malloc(sizeof *v * dim);
        if (!v) {
            free(ids);
            return XKSM_ENOMEM;
        }
        rc = art_begin(x->art);
        if (rc != XKSM_OK) {
            free(v);
            free(ids);
            return xksm__fail(x, rc, "semantic update: %s", art_errmsg(x->art));
        }
        for (size_t i = 0; i < n && rc == XKSM_OK; ++i) {
            xksm_memory m;
            if (xksm_memory_get(x, ids[i], &m) != XKSM_OK)
                continue;
            int has_vec = 0;
            if (use_cold) {
                xksm_status er = cold_embed_plain(x, m.text, m.text_len, v, dim);
                if (er == XKSM_OK)
                    has_vec = 1;
                else if (er != XKSM_EINVAL)
                    rc = er;
            } else {
                has_vec = embed_text(x->art, x->sem, &x->sem->v, m.text, m.text_len, v) > 0;
            }
            xksm_memory_free(&m);
            if (rc == XKSM_OK && has_vec) {
                xksm__normalize(v, dim);
                rc = art_vec_put_f32_model(x->art, XKSM_SEMANTIC_MODEL, ids[i], v, dim);
                if (rc == XKSM_OK)
                    ++done;
            }
        }
        if (rc == XKSM_OK)
            rc = art_commit(x->art);
        else
            art_rollback(x->art);
        free(v);
    }
    if (rc == XKSM_OK && top > upto) {
        snprintf(wv, sizeof wv, "%lld", (long long)top);
        rc = xksm_kv_put(x, "semantic:embedded_upto", wv, strlen(wv));
    }
    free(ids);
    if (embedded)
        *embedded = rc == XKSM_OK ? done : 0;
    return rc;
}

size_t xksm_semantic_port_path(xksm *x, char *buf, size_t cap)
{
    if (buf && cap)
        buf[0] = 0;
    if (!x || !x->art)
        return 0;
    size_t n = 0;
    if (art_kv_get(x->art, "semantic:port", buf, cap ? cap - 1 : 0, &n) != XKSM_OK)
        return 0;
    if (buf && cap)
        buf[n < cap - 1 ? n : cap - 1] = 0;
    return n;
}

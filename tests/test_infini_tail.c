/* test_infini_tail.c: the live Infini-gram tail tier against a brute-force oracle.
 *
 * Builds infini.idx over a first batch of memories, adds a second batch (the tail: memories
 * newer than infini.idx), deletes one of them, and checks art_infini_match at every position
 * of many queries against an independent naive count over the token streams of the active
 * memories: longest matched k (k <= max_order), occurrences of that k-gram, bigram, trigram and
 * quadgram occurrences, and the memory ids holding them. Then it rebuilds infini.idx (the tail
 * empties) and checks the same answers again. A control proves the corpus exercises the tail:
 * counts over the first batch alone differ from the answers at many positions. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke.h"
#include "internal.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_MAIN = 300, N_TAIL = 120, MAX_DOC = 64, N_QUERY = 160, QLEN = 24 };

static const char *const VOCAB[] = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
                                    "golf", "hotel", "india", "juliet", "kilo", "lima"};
#define NV (sizeof VOCAB / sizeof VOCAB[0])

typedef struct doc {
    int64_t id;
    int active;
    int in_main; /* indexed by the first infini.idx build */
    size_t n;
    uint32_t tok[MAX_DOC];
} doc;

static doc D[N_MAIN + N_TAIL + 1]; /* + the memory added after the rebuild */
static size_t ND;

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static uint32_t tid(const char *w)
{
    return art_infini_tok_id(w, strlen(w));
}

/* occurrences of q[pos-k+1 .. pos] inside single documents (main_only: first batch only) */
static uint64_t oracle_count(const uint32_t *q, size_t pos, size_t k, int main_only)
{
    uint64_t c = 0;
    for (size_t d = 0; d < ND; ++d) {
        if (!D[d].active || (main_only && !D[d].in_main) || D[d].n < k)
            continue;
        for (size_t e = k - 1; e < D[d].n; ++e) {
            size_t j = 0;
            while (j < k && D[d].tok[e - j] == q[pos - j])
                ++j;
            c += j == k;
        }
    }
    return c;
}

/* distinct active memory ids holding the k-gram, or -1 if more than cap */
static int oracle_docs(const uint32_t *q, size_t pos, size_t k, int64_t *ids, int cap)
{
    int n = 0;
    for (size_t d = 0; d < ND; ++d) {
        if (!D[d].active || D[d].n < k)
            continue;
        int hit = 0;
        for (size_t e = k - 1; e < D[d].n && !hit; ++e) {
            size_t j = 0;
            while (j < k && D[d].tok[e - j] == q[pos - j])
                ++j;
            hit = j == k;
        }
        if (hit) {
            if (n == cap)
                return -1;
            ids[n++] = D[d].id;
        }
    }
    return n;
}

static int same_set(const int64_t *a, uint32_t na, const int64_t *b, int nb)
{
    if ((int)na != nb)
        return 0;
    for (uint32_t i = 0; i < na; ++i) {
        int f = 0;
        for (int j = 0; j < nb && !f; ++j)
            f = a[i] == b[j];
        if (!f)
            return 0;
    }
    return 1;
}

static void add_doc(xksm *x, int in_main, const char *plant)
{
    doc *d = &D[ND];
    char text[MAX_DOC * 12];
    size_t len = 0, n = 8 + next() % (MAX_DOC - 16);
    for (size_t i = 0; i < n; ++i) {
        const char *w = VOCAB[next() % NV];
        len += (size_t)snprintf(text + len, sizeof text - len, "%s%s", i ? " " : "", w);
        d->tok[d->n++] = tid(w);
    }
    if (plant) { /* tail-only phrase made of words that never occur in the first batch */
        char pw[128];
        snprintf(pw, sizeof pw, "%s", plant);
        for (char *w = strtok(pw, " "); w; w = strtok(NULL, " ")) {
            len += (size_t)snprintf(text + len, sizeof text - len, " %s", w);
            d->tok[d->n++] = tid(w);
        }
    }
    xksm_memory_in in = {0};
    in.category = XKSM_CAT_SEMANTIC;
    in.text = text;
    in.text_len = len;
    xksm_id id = 0;
    CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);
    d->id = id;
    d->active = 1;
    d->in_main = in_main;
    ND++;
}

/* checks every position of every query; returns positions where the tail contributed */
static size_t check_all(xksm *x, uint32_t (*qs)[QLEN], uint32_t max_order, size_t *diff_main_only,
                        size_t *checks)
{
    size_t tail_pos = 0;
    for (int qi = 0; qi < N_QUERY; ++qi) {
        const uint32_t *q = qs[qi];
        for (size_t pos = 0; pos < QLEN; ++pos) {
            art_infini_hit h;
            art_infini_match(x->art, q, QLEN, pos, max_order, &h);
            size_t best = 0;
            for (size_t k = 1; k <= max_order && k <= pos + 1; ++k) {
                if (oracle_count(q, pos, k, 0) == 0)
                    break;
                best = k;
            }
            uint64_t want_occ = best >= 2 ? oracle_count(q, pos, best, 0) : 0;
            CHECK(h.matched_len == (best >= 2 ? best : 0));
            CHECK(h.occurrences == want_occ);
            uint32_t got_o[3] = {h.bi_occ, h.tri_occ, h.quad_occ};
            const int64_t *got_ids[3] = {h.bi_doc_ids, h.tri_doc_ids, h.quad_doc_ids};
            uint32_t got_n[3] = {h.bi_n_docs, h.tri_n_docs, h.quad_n_docs};
            for (size_t o = 2; o <= 4; ++o) {
                uint64_t want = (o <= best) ? oracle_count(q, pos, o, 0) : 0;
                CHECK(got_o[o - 2] == want);
                int64_t ids[16];
                int nd = (o <= best && want <= 64) ? oracle_docs(q, pos, o, ids, 16) : -1;
                if (nd >= 0)
                    CHECK(same_set(got_ids[o - 2], got_n[o - 2], ids, nd));
                if (o <= best && oracle_count(q, pos, o, 1) != want)
                    (*diff_main_only)++;
                *checks += 2;
            }
            if (best >= 2 && want_occ <= 64) {
                int64_t ids[ART_INFINI_MAX_DOCS];
                int nd = oracle_docs(q, pos, best, ids, ART_INFINI_MAX_DOCS);
                if (nd >= 0)
                    CHECK(same_set(h.doc_ids, h.n_docs, ids, nd));
            }
            tail_pos += h.tail_len >= 2;
            *checks += 2;

            /* unigram (order 1) */
            CHECK(h.uni_occ == oracle_count(q, pos, 1, 0));

            /* infini-gram LM: effective n, P = cnt(ctx + w) / cnt(ctx), continuations */
            if (max_order == ART_INFINI_MAX_LEN) {
                art_infini_lm lm;
                CHECK(art_infini_lm_at(x->art, q, QLEN, pos, &lm) == 1);
                size_t L = 0;
                for (size_t l = 1; l <= ART_INFINI_MAX_LEN - 1u && l <= pos; ++l) {
                    if (oracle_count(q, pos - 1, l, 0) == 0)
                        break;
                    L = l;
                }
                uint64_t corpus = 0;
                for (size_t d = 0; d < ND; ++d)
                    corpus += D[d].active ? D[d].n : 0;
                uint64_t want_ctx = L ? oracle_count(q, pos - 1, L, 0) : corpus;
                uint64_t want_next = oracle_count(q, pos, L + 1, 0);
                CHECK(lm.eff_n == L + 1);
                CHECK(lm.cnt_ctx == want_ctx);
                CHECK(lm.cnt_next == want_next);
                CHECK(fabs(lm.prob - (want_ctx ? (double)want_next / (double)want_ctx : 0.0)) <
                      1e-12);
                uint64_t sum = 0;
                for (uint32_t i = 0; i < lm.n_next; ++i) {
                    sum += lm.next_cnt[i];
                    if (i)
                        CHECK(lm.next_cnt[i] <= lm.next_cnt[i - 1]);
                    if (lm.next_tok[i] == q[pos])
                        CHECK(lm.next_cnt[i] == want_next);
                }
                CHECK(sum <= want_ctx);
                *checks += 6;
            }
        }
    }
    return tail_pos;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *store = argv[1];
    test_remove_db(store);
    xksm *x = NULL;
    CHECK(xksm_open(store, &x) == XKSM_OK);

    for (int i = 0; i < N_MAIN; ++i)
        add_doc(x, 1, NULL);
    CHECK(art_infini_build(x->art) == XKSM_OK);
    uint64_t ntok = 0, ndoc = 0;
    CHECK(art_infini_has(x->art, &ntok, &ndoc) == 1 && ndoc == N_MAIN);

    static const char *const plants[] = {"zulu yankee xray", "zulu yankee whiskey victor",
                                         "uniform tango zulu yankee xray sierra"};
    for (int i = 0; i < N_TAIL; ++i)
        add_doc(x, 0, (i % 7 == 0) ? plants[(size_t)i % 3] : NULL);
    /* a deleted tail memory must not be matched */
    CHECK(xksm_memory_delete(x, D[N_MAIN + 3].id) == XKSM_OK);
    D[N_MAIN + 3].active = 0;

    /* queries: random words, windows copied from random memories, and the planted phrases */
    static uint32_t qs[N_QUERY][QLEN];
    for (int qi = 0; qi < N_QUERY; ++qi) {
        size_t p = 0;
        while (p < QLEN) {
            uint32_t mode = next() % 3;
            if (mode == 0) {
                qs[qi][p++] = tid(VOCAB[next() % NV]);
            } else if (mode == 1) {
                const doc *d = &D[next() % ND];
                size_t st = next() % d->n, len = 2 + next() % 10;
                for (size_t j = st; j < d->n && j < st + len && p < QLEN; ++j)
                    qs[qi][p++] = d->tok[j];
            } else {
                char pw[128];
                snprintf(pw, sizeof pw, "%s", plants[next() % 3]);
                for (char *w = strtok(pw, " "); w && p < QLEN; w = strtok(NULL, " "))
                    qs[qi][p++] = tid(w);
            }
        }
    }

    size_t checks = 0, diff_tail = 0, diff_main = 0, diff_bt = 0;
    size_t tail_pos = check_all(x, qs, ART_INFINI_MAX_LEN, &diff_tail, &checks);
    size_t tail_bt = check_all(x, qs, 3u, &diff_bt, &checks);
    CHECK(tail_pos > 0);
    CHECK(tail_bt > 0);
    CHECK(diff_tail > 0); /* control: the first batch alone gives different counts */

    /* the full rebuild absorbs the tail: same answers, and the tail tier is empty */
    CHECK(art_infini_build(x->art) == XKSM_OK);
    CHECK(art_infini_has(x->art, &ntok, &ndoc) == 1 && ndoc == N_MAIN + N_TAIL - 1);
    for (size_t d = N_MAIN; d < ND; ++d)
        D[d].in_main = 1;
    size_t tail_after = check_all(x, qs, ART_INFINI_MAX_LEN, &diff_main, &checks);
    CHECK(tail_after == 0);
    CHECK(diff_main == 0);

    /* a memory added after the rebuild is found at once through the tail tier */
    add_doc(x, 0, "quebec romeo papa oscar");
    uint32_t q4[4] = {tid("quebec"), tid("romeo"), tid("papa"), tid("oscar")};
    art_infini_hit h;
    CHECK(art_infini_match(x->art, q4, 4, 3, ART_INFINI_MAX_LEN, &h) == 1);
    CHECK(h.matched_len == 4 && h.occurrences == 1 && h.tail_len == 4 && h.n_docs == 1 &&
          h.doc_ids[0] == D[ND - 1].id);

    xksm_close(x);
    test_remove_db(store);
    printf("test_infini_tail: %zu checks, %zu tail positions (bt %zu), %zu main-only control "
           "differences, %d failures\n",
           checks, tail_pos, tail_bt, diff_tail, test_failures);
    return test_failures ? 1 : 0;
}

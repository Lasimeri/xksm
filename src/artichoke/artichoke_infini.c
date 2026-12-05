/* artichoke_infini.c: Dynamic Variable-Length Infini-Gram Suffix Array (infini.idx, ARTINF01).
 *
 * Indexes every active memory's normalized token stream in REVERSED order per document with a
 * 0-sentinel delimiter, sorted up to ART_INFINI_MAX_LEN (32) tokens deep via 16-bit top-radix
 * partitioning + parallel 3-way multi-key quicksort.
 *
 * Because each document's tokens are reversed, a single monotonic interval-narrowing binary
 * search starting from query position pos yields exact corpus counts and matching memory IDs for:
 *   k = 2: Bigram   B_pos = (t_{pos-1}, t_pos)
 *   k = 3: Trigram  T_pos = (t_{pos-2}, t_{pos-1}, t_pos)
 *   k = 4: Quadgram Q_pos = (t_{pos-3}, t_{pos-2}, t_{pos-1}, t_pos)
 *   k = k*: Dynamic Infini-gram I_pos = (t_{pos-k*+1}, ..., t_pos) up to 32 tokens deep.
 */
#define _POSIX_C_SOURCE 200809L

#include "artichoke_internal.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Branchless ASCII token table: [a-z0-9_] mapped to lowercase, everything else 0. */
static const uint8_t k_tok_lut[256] = {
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

uint32_t art_infini_tok_id(const char *tok, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = (uint8_t)tok[i];
        uint8_t lc = k_tok_lut[c];
        h ^= (lc ? lc : c);
        h *= 16777619u;
    }
    /* Murmur3 fmix32 avalanche, LSB forced to 1 so 0u is strictly reserved for doc sentinel */
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h | 1u;
}

static inline uint64_t align64(uint64_t v)
{
    return (v + 63ull) & ~63ull;
}

static inline uint32_t tok_at(const uint32_t *tok, uint32_t n_tok, uint32_t pos, uint32_t depth)
{
    uint32_t idx = pos + depth;
    return (idx < n_tok) ? tok[idx] : 0u;
}

static int cmp_suffix_bounded(const uint32_t *tok, uint32_t n_tok, uint32_t a, uint32_t b,
                              uint32_t start_d)
{
    for (uint32_t d = start_d; d < ART_INFINI_MAX_LEN; ++d) {
        uint32_t va = tok_at(tok, n_tok, a, d);
        uint32_t vb = tok_at(tok, n_tok, b, d);
        if (va != vb)
            return va < vb ? -1 : 1;
        if (va == 0u)
            break;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

static void insertion_sort_suffix(const uint32_t *tok, uint32_t n_tok, uint32_t *sa, size_t n,
                                  uint32_t d)
{
    for (size_t i = 1; i < n; ++i) {
        uint32_t key = sa[i];
        size_t j = i;
        while (j > 0 && cmp_suffix_bounded(tok, n_tok, key, sa[j - 1u], d) < 0) {
            sa[j] = sa[j - 1u];
            --j;
        }
        sa[j] = key;
    }
}

typedef struct mkqs_frame {
    uint32_t *a;
    size_t n;
    uint32_t d;
} mkqs_frame;

/* Iterative 3-way multi-key quicksort bounded at depth ART_INFINI_MAX_LEN (zero recursion blowup) */
static void mkqs_suffix(const uint32_t *tok, uint32_t n_tok, uint32_t *sa, size_t n,
                        uint32_t init_d)
{
    mkqs_frame stk[128];
    size_t sp = 0;
    stk[sp++] = (mkqs_frame){sa, n, init_d};

    while (sp > 0) {
        mkqs_frame f = stk[--sp];
        uint32_t *a = f.a;
        size_t len = f.n;
        uint32_t d = f.d;

        while (len > 16u && d < ART_INFINI_MAX_LEN) {
            /* Median-of-3 pivot on key at depth d */
            size_t mid = len >> 1;
            uint32_t v0 = tok_at(tok, n_tok, a[0], d);
            uint32_t vm = tok_at(tok, n_tok, a[mid], d);
            uint32_t v1 = tok_at(tok, n_tok, a[len - 1u], d);
            size_t pidx = mid;
            if ((v0 <= vm && vm <= v1) || (v1 <= vm && vm <= v0))
                pidx = mid;
            else if ((vm <= v0 && v0 <= v1) || (v1 <= v0 && v0 <= vm))
                pidx = 0;
            else
                pidx = len - 1u;

            uint32_t tmp = a[0];
            a[0] = a[pidx];
            a[pidx] = tmp;
            uint32_t piv = tok_at(tok, n_tok, a[0], d);

            /* Dutch National Flag 3-way partition: [0..lt) < piv, [lt..gt] == piv, (gt..len) > piv */
            size_t lt = 0, i = 1, gt = len - 1u;
            while (i <= gt) {
                uint32_t v = tok_at(tok, n_tok, a[i], d);
                if (v < piv) {
                    tmp = a[lt];
                    a[lt] = a[i];
                    a[i] = tmp;
                    lt++;
                    i++;
                } else if (v > piv) {
                    tmp = a[i];
                    a[i] = a[gt];
                    a[gt] = tmp;
                    if (gt == 0)
                        break;
                    gt--;
                } else {
                    i++;
                }
            }

            size_t n_lo = lt;
            size_t n_eq = gt + 1u - lt;
            size_t n_hi = len - (gt + 1u);

            /* Push smaller partitions, loop directly on largest (keeps stack <= O(log N)) */
            mkqs_frame subs[3];
            size_t ns = 0;
            if (n_lo > 1u)
                subs[ns++] = (mkqs_frame){a, n_lo, d};
            if (n_eq > 1u && piv != 0u && d + 1u < ART_INFINI_MAX_LEN)
                subs[ns++] = (mkqs_frame){a + lt, n_eq, d + 1u};
            if (n_hi > 1u)
                subs[ns++] = (mkqs_frame){a + gt + 1u, n_hi, d};
            if (ns == 0) {
                len = 0;
                break;
            }
            /* Pick largest sub-partition for tail loop */
            size_t best = 0;
            for (size_t s = 1; s < ns; ++s) {
                if (subs[s].n > subs[best].n)
                    best = s;
            }
            for (size_t s = 0; s < ns; ++s) {
                if (s != best && sp < 128u)
                    stk[sp++] = subs[s];
            }
            a = subs[best].a;
            len = subs[best].n;
            d = subs[best].d;
        }
        if (len > 1u && d < ART_INFINI_MAX_LEN)
            insertion_sort_suffix(tok, n_tok, a, len, d);
    }
}

typedef struct infini_sort_ctx {
    const uint32_t *tok;
    uint32_t n_tok;
    uint32_t *sa;
    const uint32_t *b_off;
    _Atomic uint32_t next_b;
} infini_sort_ctx;

static void *infini_sort_worker(void *arg)
{
    infini_sort_ctx *c = (infini_sort_ctx *)arg;
    for (;;) {
        uint32_t b0 = atomic_fetch_add_explicit(&c->next_b, 256u, memory_order_relaxed);
        if (b0 >= 65536u)
            break;
        uint32_t b1 = b0 + 256u;
        if (b1 > 65536u)
            b1 = 65536u;
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t lo = c->b_off[b];
            uint32_t hi = c->b_off[b + 1u];
            if (hi > lo + 1u)
                mkqs_suffix(c->tok, c->n_tok, c->sa + lo, (size_t)(hi - lo), 0u);
        }
    }
    return NULL;
}

static const art_infini_hdr *infini_hdr_locked(const art_db *db)
{
    if (!db || !db->infini.ptr || db->infini.map_len < sizeof(art_infini_hdr))
        return NULL;
    const art_infini_hdr *h = (const art_infini_hdr *)db->infini.ptr;
    if (memcmp(h->magic, ART_INFINI_MAGIC, 8) != 0 || h->version != 1u || h->n_tokens == 0 ||
        h->n_docs == 0)
        return NULL;
    uint64_t e1 = h->tok_off + h->n_tokens * sizeof(uint32_t);
    uint64_t e2 = h->sa_off + h->n_tokens * sizeof(uint32_t);
    uint64_t e3 = h->doc_starts_off + (h->n_docs + 1ull) * sizeof(uint32_t);
    uint64_t e4 = h->doc_ids_off + h->n_docs * sizeof(int64_t);
    uint64_t e5 = h->doc_ts_off + h->n_docs * sizeof(int64_t);
    if (e1 > db->infini.map_len || e2 > db->infini.map_len || e3 > db->infini.map_len ||
        e4 > db->infini.map_len || e5 > db->infini.map_len)
        return NULL;
    return h;
}

/* ---- corpus collection, shared by infini.idx and the in-RAM tail tier ------------------ */

typedef struct infini_corpus {
    uint32_t *tok;        /* reversed tokens per document, 0 sentinel after each */
    size_t tok_n, tok_cap;
    uint32_t *doc_starts; /* doc_n + 1 entries once collected */
    int64_t *doc_ids;     /* increasing: documents are collected in slot order, slot = id - 1 */
    int64_t *doc_ts;
    size_t doc_n, doc_cap;
} infini_corpus;

static void corpus_free(infini_corpus *c)
{
    free(c->tok);
    free(c->doc_starts);
    free(c->doc_ids);
    free(c->doc_ts);
    memset(c, 0, sizeof *c);
}

/* Tokenize the active memories in slots [slot_lo, slot_hi) into c. Caller holds db->rwlock
 * (read or write). Returns 0 on allocation failure (c is then freed). */
static int corpus_collect(art_db *db, uint64_t slot_lo, uint64_t slot_hi, infini_corpus *c)
{
    memset(c, 0, sizeof *c);
    c->tok_cap = 4096u;
    c->doc_cap = 256u;
    c->tok = malloc(c->tok_cap * sizeof *c->tok);
    c->doc_starts = malloc((c->doc_cap + 1u) * sizeof *c->doc_starts);
    c->doc_ids = malloc(c->doc_cap * sizeof *c->doc_ids);
    c->doc_ts = malloc(c->doc_cap * sizeof *c->doc_ts);
    if (!c->tok || !c->doc_starts || !c->doc_ids || !c->doc_ts) {
        corpus_free(c);
        return 0;
    }
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const uint8_t *text_base = (const uint8_t *)db->text.ptr;
    uint64_t text_len = db->sb.text_slab_len;
    if (slot_hi > db->sb.mem_slot_count)
        slot_hi = db->sb.mem_slot_count;
    if (!mh || !text_base)
        slot_hi = slot_lo;

    uint32_t *doc_buf = NULL;
    size_t doc_buf_cap = 0;
    int oom = 0;
    for (uint64_t s = slot_lo; s < slot_hi && !oom; ++s) {
        if (mh[s].state != XKSM_STATE_ACTIVE || mh[s].id <= 0 || mh[s].text_len == 0)
            continue;
        if (mh[s].text_off + mh[s].text_len > text_len)
            continue;
        const char *txt = (const char *)(text_base + mh[s].text_off);
        size_t tlen = mh[s].text_len;

        /* Tokenize this document into doc_buf[] in forward order */
        size_t dn = 0;
        size_t i = 0;
        while (i < tlen) {
            while (i < tlen && k_tok_lut[(uint8_t)txt[i]] == 0)
                ++i;
            if (i >= tlen)
                break;
            size_t st = i;
            while (i < tlen && k_tok_lut[(uint8_t)txt[i]] != 0)
                ++i;
            size_t wl = i - st;
            if (wl > 64u)
                wl = 64u;
            if (dn == doc_buf_cap) {
                size_t nc = doc_buf_cap ? doc_buf_cap * 2u : 512u;
                uint32_t *nb = realloc(doc_buf, nc * sizeof *nb);
                if (!nb) {
                    oom = 1;
                    break;
                }
                doc_buf = nb;
                doc_buf_cap = nc;
            }
            doc_buf[dn++] = art_infini_tok_id(txt + st, wl);
        }
        if (oom || dn == 0)
            continue;
        /* Guard uint32_t offset range (up to 4B tokens) */
        if ((uint64_t)c->tok_n + (uint64_t)dn + 2ull >= (uint64_t)UINT32_MAX)
            break;

        if (c->doc_n == c->doc_cap) {
            size_t nc = c->doc_cap * 2u;
            uint32_t *ns = realloc(c->doc_starts, (nc + 1u) * sizeof *ns);
            if (ns)
                c->doc_starts = ns;
            int64_t *ni = ns ? realloc(c->doc_ids, nc * sizeof *ni) : NULL;
            if (ni)
                c->doc_ids = ni;
            int64_t *nt = ni ? realloc(c->doc_ts, nc * sizeof *nt) : NULL;
            if (nt)
                c->doc_ts = nt;
            if (!ns || !ni || !nt) {
                oom = 1;
                break;
            }
            c->doc_cap = nc;
        }
        while (c->tok_n + dn + 1u > c->tok_cap) {
            size_t nc = c->tok_cap * 2u;
            uint32_t *nt = realloc(c->tok, nc * sizeof *nt);
            if (!nt) {
                oom = 1;
                break;
            }
            c->tok = nt;
            c->tok_cap = nc;
        }
        if (oom)
            break;

        c->doc_starts[c->doc_n] = (uint32_t)c->tok_n;
        c->doc_ids[c->doc_n] = mh[s].id;
        c->doc_ts[c->doc_n] = mh[s].created_us;
        c->doc_n++;

        /* Store tokens REVERSED so left-extending Infini-gram suffixes become forward prefixes */
        for (size_t k = dn; k > 0; --k)
            c->tok[c->tok_n++] = doc_buf[k - 1u];
        c->tok[c->tok_n++] = 0u; /* document boundary sentinel */
    }
    free(doc_buf);
    if (oom) {
        corpus_free(c);
        return 0;
    }
    c->doc_starts[c->doc_n] = (uint32_t)c->tok_n;
    return 1;
}

/* Suffix array of c bounded at ART_INFINI_MAX_LEN: 16-bit top-radix bucket scatter, then 3-way
 * multi-key quicksort per bucket (up to 16 threads when allowed and the corpus is large).
 * Returns NULL on allocation failure or an empty corpus. */
static uint32_t *corpus_sort(const infini_corpus *c, int allow_threads)
{
    size_t tok_n = c->tok_n;
    if (tok_n == 0)
        return NULL;
    uint32_t *sa = malloc(tok_n * sizeof *sa);
    uint32_t *b_off = calloc(65537u, sizeof *b_off);
    uint32_t *b_cur = malloc(65536u * sizeof *b_cur);
    if (!sa || !b_off || !b_cur) {
        free(sa);
        free(b_off);
        free(b_cur);
        return NULL;
    }
    for (size_t i = 0; i < tok_n; ++i)
        b_off[(c->tok[i] >> 16) + 1u]++;
    for (uint32_t b = 1u; b <= 65536u; ++b)
        b_off[b] += b_off[b - 1u];
    memcpy(b_cur, b_off, 65536u * sizeof *b_cur);
    for (size_t i = 0; i < tok_n; ++i) {
        uint32_t bk = c->tok[i] >> 16;
        sa[b_cur[bk]++] = (uint32_t)i;
    }
    free(b_cur);

    infini_sort_ctx sctx = {
        .tok = c->tok,
        .n_tok = (uint32_t)tok_n,
        .sa = sa,
        .b_off = b_off,
        .next_b = 0u,
    };
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nth = (allow_threads && tok_n >= 65536u && ncpu > 1) ? (int)(ncpu > 16 ? 16 : ncpu) : 1;
    if (nth <= 1) {
        infini_sort_worker(&sctx);
    } else {
        pthread_t th[16];
        int spawned = 0;
        for (int t = 0; t < nth; ++t) {
            if (pthread_create(&th[spawned], NULL, infini_sort_worker, &sctx) == 0)
                spawned++;
        }
        if (spawned == 0)
            infini_sort_worker(&sctx);
        for (int t = 0; t < spawned; ++t)
            pthread_join(th[t], NULL);
    }
    free(b_off);
    return sa;
}

xksm_status art_infini_build(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    if (db->read_only)
        return art__fail(db, XKSM_EINVAL, "infini: read-only store");

    /* Snapshot active memories under read lock into a flat reversed-token corpus */
    (void)art_refresh(db);
    pthread_rwlock_rdlock(&db->rwlock);
    infini_corpus c;
    int collected = corpus_collect(db, 0, db->sb.mem_slot_count, &c);
    pthread_rwlock_unlock(&db->rwlock);
    if (!collected)
        return XKSM_ENOMEM;
    if (c.doc_n == 0 || c.tok_n == 0) {
        corpus_free(&c);
        return XKSM_OK;
    }
    uint32_t *sa = corpus_sort(&c, 1);
    if (!sa) {
        corpus_free(&c);
        return XKSM_ENOMEM;
    }
    size_t tok_n = c.tok_n, doc_n = c.doc_n;

    /* Write infini.idx atomically via streaming write (avoids doubling peak RAM on 23M tokens) */
    uint64_t tok_off = align64(sizeof(art_infini_hdr));
    uint64_t sa_off = align64(tok_off + (uint64_t)tok_n * sizeof(uint32_t));
    uint64_t ds_off = align64(sa_off + (uint64_t)tok_n * sizeof(uint32_t));
    uint64_t di_off = align64(ds_off + (uint64_t)(doc_n + 1u) * sizeof(uint32_t));
    uint64_t dt_off = align64(di_off + (uint64_t)doc_n * sizeof(int64_t));
    uint64_t total_sz = dt_off + (uint64_t)doc_n * sizeof(int64_t);

    art_infini_hdr hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, ART_INFINI_MAGIC, 8);
    hdr.version = 1u;
    hdr.max_match_cap = ART_INFINI_MAX_LEN;
    hdr.n_tokens = (uint64_t)tok_n;
    hdr.n_docs = (uint64_t)doc_n;
    hdr.tok_off = tok_off;
    hdr.sa_off = sa_off;
    hdr.doc_starts_off = ds_off;
    hdr.doc_ids_off = di_off;
    hdr.doc_ts_off = dt_off;

    char p[4200], tmp_p[4264];
    int n1 = snprintf(p, sizeof p, "%s/infini.idx", db->dir);
    int n2 = snprintf(tmp_p, sizeof tmp_p, "%s/infini.idx.tmp.%d", db->dir, (int)getpid());
    int ok = (n1 > 0 && (size_t)n1 < sizeof p && n2 > 0 && (size_t)n2 < sizeof tmp_p);
    if (ok) {
        int fd = open(tmp_p, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            ok = 0;
        } else {
            if (ftruncate(fd, (off_t)total_sz) != 0 ||
                !art__pwrite_all(fd, &hdr, sizeof hdr, 0u) ||
                !art__pwrite_all(fd, c.tok, tok_n * sizeof(uint32_t), tok_off) ||
                !art__pwrite_all(fd, sa, tok_n * sizeof(uint32_t), sa_off) ||
                !art__pwrite_all(fd, c.doc_starts, (doc_n + 1u) * sizeof(uint32_t), ds_off) ||
                !art__pwrite_all(fd, c.doc_ids, doc_n * sizeof(int64_t), di_off) ||
                !art__pwrite_all(fd, c.doc_ts, doc_n * sizeof(int64_t), dt_off) ||
                fsync(fd) != 0)
                ok = 0;
            close(fd);
            if (ok && rename(tmp_p, p) != 0)
                ok = 0;
            if (!ok)
                (void)unlink(tmp_p);
        }
    }

    free(sa);
    corpus_free(&c);

    if (!ok)
        return art__fail(db, XKSM_EIO, "infini: cannot write infini.idx");

    /* Remap infini.idx into this db handle */
    int need_lock = !art__owns_txn(db);
    if (need_lock)
        pthread_rwlock_wrlock(&db->rwlock);
    art__unmap(&db->infini);
    if (db->infini.fd >= 0) {
        close(db->infini.fd);
        db->infini.fd = -1;
    }
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        db->infini.fd = fd;
        (void)art__remap(&db->infini, 0, 0);
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    art_telem_record_io(db, 0ull, total_sz);
    return XKSM_OK;
}

int art_infini_has(art_db *db, uint64_t *n_tokens_out, uint64_t *n_docs_out)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_infini_hdr *h = infini_hdr_locked(db);
    int ok = h != NULL;
    if (ok) {
        if (n_tokens_out)
            *n_tokens_out = h->n_tokens;
        if (n_docs_out)
            *n_docs_out = h->n_docs;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return ok;
}

/* ---- live tail tier: memories newer than infini.idx, indexed in RAM ------------------- */

/* Newest slots indexed by the tail tier when infini.idx is missing or far behind; the
 * harness rebuilds infini.idx every auto_rebuild_threshold (default 500) new memories. */
#define ART_INFINI_TAIL_MAX_SLOTS 65536u

struct art_infini_tail {
    uint64_t key_slots;       /* mem_slot_count when built */
    int64_t key_main_last;    /* last memory id in infini.idx (0 = no infini.idx) */
    uint64_t key_main_tokens; /* infini.idx token count (detects a rebuild) */
    infini_corpus c;
    uint32_t *sa;
};

void art_infini_tail_free(art_db *db)
{
    if (!db || !db->infini_tail)
        return;
    corpus_free(&db->infini_tail->c);
    free(db->infini_tail->sa);
    free(db->infini_tail);
    db->infini_tail = NULL;
}

static uint64_t mono_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

/* The tail tier for the current store state, rebuilt when memories were added or infini.idx
 * changed. Caller holds db->rwlock (read or write) and db->infini_tail_mu. NULL = empty tail. */
static const struct art_infini_tail *tail_locked(art_db *db, const art_infini_hdr *h)
{
    int64_t main_last = 0;
    uint64_t main_tokens = 0;
    if (h) {
        const int64_t *ids = (const int64_t *)((const uint8_t *)db->infini.ptr + h->doc_ids_off);
        main_last = ids[h->n_docs - 1u];
        main_tokens = h->n_tokens;
    }
    uint64_t n_slots = db->sb.mem_slot_count;
    struct art_infini_tail *t = db->infini_tail;
    if (!t || t->key_slots != n_slots || t->key_main_last != main_last ||
        t->key_main_tokens != main_tokens) {
        art_infini_tail_free(db);
        uint64_t lo = main_last > 0 ? (uint64_t)main_last : 0ull; /* first slot with id > main_last */
        if (n_slots > ART_INFINI_TAIL_MAX_SLOTS && lo < n_slots - ART_INFINI_TAIL_MAX_SLOTS)
            lo = n_slots - ART_INFINI_TAIL_MAX_SLOTS;
        t = calloc(1, sizeof *t);
        if (!t)
            return NULL;
        t->key_slots = n_slots;
        t->key_main_last = main_last;
        t->key_main_tokens = main_tokens;
        if (lo < n_slots) {
            uint64_t t0 = mono_us();
            if (!corpus_collect(db, lo, n_slots, &t->c)) {
                free(t);
                return NULL;
            }
            if (t->c.tok_n) {
                t->sa = corpus_sort(&t->c, 0);
                if (!t->sa) {
                    corpus_free(&t->c);
                    free(t);
                    return NULL;
                }
            }
            art_telem_record_infini_tail(db, t->c.doc_n, t->c.tok_n, mono_us() - t0);
        }
        db->infini_tail = t;
    }
    return (t->sa && t->c.doc_n) ? t : NULL;
}

/* ---- matching over the main index and the tail tier ----------------------------------- */

typedef struct infini_view {
    const uint32_t *tok;
    const uint32_t *sa;
    const uint32_t *doc_starts;
    const int64_t *doc_ids;
    const int64_t *doc_ts;
    uint64_t n_tok;
    uint64_t n_docs;
} infini_view;

static uint64_t locate_doc_idx(const uint32_t *doc_starts, uint64_t n_docs, uint32_t pos)
{
    uint64_t lo = 0, hi = n_docs;
    while (lo + 1ull < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (doc_starts[mid] <= pos)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

/* Narrow the suffix interval one token at a time leftwards from pos. Returns the matched depth
 * d; for k < d, [lo_k[k], hi_k[k]) holds every suffix matching the k + 1 tokens ending at pos. */
static uint32_t view_walk(const infini_view *v, const uint32_t *tok_ids, size_t pos,
                          uint32_t max_order, uint64_t *lo_k, uint64_t *hi_k)
{
    uint64_t lo = 0, hi = v->n_tok;
    uint32_t n_tok = (uint32_t)v->n_tok, d = 0;
    for (uint32_t k = 0; k < max_order && (size_t)k <= pos; ++k) {
        uint32_t want = tok_ids[pos - (size_t)k];
        if (want == 0u)
            break;
        uint64_t l = lo, r = hi;
        while (l < r) { /* lower bound: first suffix whose token k is >= want */
            uint64_t m = l + ((r - l) >> 1);
            if (tok_at(v->tok, n_tok, v->sa[m], k) < want)
                l = m + 1ull;
            else
                r = m;
        }
        uint64_t nlo = l;
        r = hi;
        while (l < r) { /* upper bound: first suffix whose token k is > want */
            uint64_t m = l + ((r - l) >> 1);
            if (tok_at(v->tok, n_tok, v->sa[m], k) <= want)
                l = m + 1ull;
            else
                r = m;
        }
        if (nlo >= l)
            break;
        lo = lo_k[k] = nlo;
        hi = hi_k[k] = l;
        d = k + 1u;
    }
    return d;
}

/* Append up to max_out distinct memory ids from suffixes [lo, hi) to ids[0..n), sampling with
 * a stride on large ranges. Returns the new count. */
static uint32_t view_docs(const infini_view *v, uint64_t lo, uint64_t hi, int64_t *ids,
                          int64_t *ts, uint32_t n, uint32_t max_out)
{
    uint64_t cnt = hi - lo;
    if (cnt == 0 || n >= max_out)
        return n;
    uint64_t stride = (cnt > (uint64_t)max_out * 4ull) ? (cnt / ((uint64_t)max_out * 4ull)) : 1ull;
    for (uint64_t idx = lo; idx < hi && n < max_out; idx += stride) {
        uint64_t d = locate_doc_idx(v->doc_starts, v->n_docs, v->sa[idx]);
        int64_t mid = v->doc_ids[d];
        int dup = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (ids[j] == mid) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            ids[n] = mid;
            if (ts)
                ts[n] = v->doc_ts[d];
            n++;
        }
    }
    return n;
}

static uint32_t sat32(uint64_t v)
{
    return v > UINT32_MAX ? UINT32_MAX : (uint32_t)v;
}

int art_infini_match(art_db *db, const uint32_t *tok_ids, size_t ntoks, size_t pos,
                     uint32_t max_order, art_infini_hit *out)
{
    if (!db || !tok_ids || !out || pos >= ntoks)
        return 0;
    memset(out, 0, sizeof *out);
    if (max_order == 0 || max_order > ART_INFINI_MAX_LEN)
        max_order = ART_INFINI_MAX_LEN;

    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    pthread_mutex_lock(&db->infini_tail_mu);

    /* views[0] = tail tier (fresher memories first), views[1] = infini.idx */
    infini_view views[2];
    uint32_t nv = 0;
    const struct art_infini_tail *t = NULL;
    const art_infini_hdr *h = infini_hdr_locked(db);
    t = tail_locked(db, h);
    int tail_ix = -1;
    if (t) {
        views[nv] = (infini_view){t->c.tok, t->sa, t->c.doc_starts, t->c.doc_ids, t->c.doc_ts,
                                  (uint64_t)t->c.tok_n, (uint64_t)t->c.doc_n};
        tail_ix = (int)nv++;
    }
    if (h) {
        const uint8_t *base = (const uint8_t *)db->infini.ptr;
        views[nv++] = (infini_view){(const uint32_t *)(base + h->tok_off),
                                    (const uint32_t *)(base + h->sa_off),
                                    (const uint32_t *)(base + h->doc_starts_off),
                                    (const int64_t *)(base + h->doc_ids_off),
                                    (const int64_t *)(base + h->doc_ts_off), h->n_tokens,
                                    h->n_docs};
    }

    uint64_t lo_k[2][ART_INFINI_MAX_LEN], hi_k[2][ART_INFINI_MAX_LEN];
    uint32_t depth[2] = {0u, 0u}, best = 0;
    for (uint32_t v = 0; v < nv; ++v) {
        depth[v] = view_walk(&views[v], tok_ids, pos, max_order, lo_k[v], hi_k[v]);
        if (depth[v] > best)
            best = depth[v];
    }
    if (tail_ix >= 0)
        out->tail_len = depth[tail_ix];
    {
        uint64_t uni = 0; /* order 1: exact unigram occurrences over both tiers */
        for (uint32_t v = 0; v < nv; ++v)
            if (depth[v] >= 1u)
                uni += hi_k[v][0] - lo_k[v][0];
        out->uni_occ = sat32(uni);
    }

    /* Fixed orders 2, 3, 4: exact occurrences summed over both tiers, up to 16 memory ids */
    uint32_t *occ_out[3] = {&out->bi_occ, &out->tri_occ, &out->quad_occ};
    uint32_t *nd_out[3] = {&out->bi_n_docs, &out->tri_n_docs, &out->quad_n_docs};
    int64_t *ids_out[3] = {out->bi_doc_ids, out->tri_doc_ids, out->quad_doc_ids};
    for (uint32_t o = 2u; o <= 4u; ++o) {
        uint64_t occ = 0;
        uint32_t n = 0;
        for (uint32_t v = 0; v < nv; ++v)
            if (depth[v] >= o)
                occ += hi_k[v][o - 1u] - lo_k[v][o - 1u];
        if (occ == 0)
            continue;
        for (uint32_t v = 0; v < nv; ++v)
            if (depth[v] >= o)
                n = view_docs(&views[v], lo_k[v][o - 1u], hi_k[v][o - 1u], ids_out[o - 2u], NULL,
                              n, 16u);
        *occ_out[o - 2u] = sat32(occ);
        *nd_out[o - 2u] = n;
    }

    /* Longest dynamic k-gram over both tiers */
    if (best >= 2u) {
        uint64_t occ = 0;
        uint32_t n = 0;
        for (uint32_t v = 0; v < nv; ++v)
            if (depth[v] == best)
                occ += hi_k[v][best - 1u] - lo_k[v][best - 1u];
        for (uint32_t v = 0; v < nv; ++v)
            if (depth[v] == best)
                n = view_docs(&views[v], lo_k[v][best - 1u], hi_k[v][best - 1u], out->doc_ids,
                              out->doc_ts, n, ART_INFINI_MAX_DOCS);
        out->matched_len = best;
        out->occurrences = sat32(occ);
        out->n_docs = n;
    }

    pthread_mutex_unlock(&db->infini_tail_mu);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return out->matched_len >= 2u;
}

/* ---- infini-gram language model (Liu et al. 2024, "Infini-gram", arXiv:2401.17377) ------
 * Documents are stored reversed, so a context read leftwards from toks[pos-1] is a forward
 * prefix of suffixes in the array, and the token that FOLLOWS the context in forward order sits
 * one position before the suffix start (tok[sa[m] - 1]; a 0 there is the previous document's
 * sentinel, i.e. the context ends its document). */

typedef struct lm_next {
    uint32_t tok;
    uint64_t cnt;
} lm_next;

/* count continuations of [lo, hi) into a small open table (up to 256 distinct tokens) */
static void lm_scan_next(const infini_view *v, uint64_t lo, uint64_t hi, lm_next *tab,
                         uint32_t *n_tab)
{
    for (uint64_t m = lo; m < hi; ++m) {
        uint32_t p = v->sa[m];
        if (p == 0)
            continue;
        uint32_t t = v->tok[p - 1u];
        if (t == 0u)
            continue;
        uint32_t i = 0;
        while (i < *n_tab && tab[i].tok != t)
            ++i;
        if (i < *n_tab)
            tab[i].cnt++;
        else if (*n_tab < 256u)
            tab[(*n_tab)++] = (lm_next){t, 1ull};
    }
}

int art_infini_lm_at(art_db *db, const uint32_t *tok_ids, size_t ntoks, size_t pos,
                     art_infini_lm *out)
{
    if (!db || !tok_ids || !out || pos >= ntoks)
        return 0;
    memset(out, 0, sizeof *out);
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    pthread_mutex_lock(&db->infini_tail_mu);
    infini_view views[2];
    uint32_t nv = 0;
    const art_infini_hdr *h = infini_hdr_locked(db);
    const struct art_infini_tail *t = tail_locked(db, h);
    if (t)
        views[nv++] = (infini_view){t->c.tok, t->sa, t->c.doc_starts, t->c.doc_ids, t->c.doc_ts,
                                    (uint64_t)t->c.tok_n, (uint64_t)t->c.doc_n};
    if (h) {
        const uint8_t *base = (const uint8_t *)db->infini.ptr;
        views[nv++] = (infini_view){(const uint32_t *)(base + h->tok_off),
                                    (const uint32_t *)(base + h->sa_off),
                                    (const uint32_t *)(base + h->doc_starts_off),
                                    (const int64_t *)(base + h->doc_ids_off),
                                    (const int64_t *)(base + h->doc_ts_off), h->n_tokens,
                                    h->n_docs};
    }
    uint64_t corpus = 0; /* |D|: tokens without document sentinels */
    for (uint32_t v = 0; v < nv; ++v)
        corpus += views[v].n_tok - views[v].n_docs;

    /* 1. longest context suffix (ending at pos - 1) with a non-zero count */
    uint64_t clo[2][ART_INFINI_MAX_LEN], chi[2][ART_INFINI_MAX_LEN];
    uint32_t cdep[2] = {0u, 0u}, L = 0;
    if (pos > 0)
        for (uint32_t v = 0; v < nv; ++v) {
            cdep[v] = view_walk(&views[v], tok_ids, pos - 1u, ART_INFINI_MAX_LEN - 1u, clo[v],
                                chi[v]);
            if (cdep[v] > L)
                L = cdep[v];
        }
    out->eff_n = L + 1u;

    /* 2. the context + next token, read leftwards from pos: L + 1 tokens */
    uint64_t flo[2][ART_INFINI_MAX_LEN], fhi[2][ART_INFINI_MAX_LEN];
    for (uint32_t v = 0; v < nv; ++v) {
        uint32_t d = view_walk(&views[v], tok_ids, pos, L + 1u, flo[v], fhi[v]);
        if (d >= L + 1u)
            out->cnt_next += fhi[v][L] - flo[v][L];
    }
    if (L == 0) {
        out->cnt_ctx = corpus;
    } else {
        for (uint32_t v = 0; v < nv; ++v)
            if (cdep[v] >= L)
                out->cnt_ctx += chi[v][L - 1u] - clo[v][L - 1u];
    }
    out->prob = out->cnt_ctx ? (double)out->cnt_next / (double)out->cnt_ctx : 0.0;

    /* 3. next-token distribution of the context (skipped for intervals over 65,536 suffixes,
     *    e.g. the empty context, where it is the unigram distribution) */
    if (L >= 1u && out->cnt_ctx <= 65536u) {
        lm_next tab[256];
        uint32_t n_tab = 0;
        for (uint32_t v = 0; v < nv; ++v)
            if (cdep[v] >= L)
                lm_scan_next(&views[v], clo[v][L - 1u], chi[v][L - 1u], tab, &n_tab);
        for (uint32_t k = 0; k < ART_INFINI_NEXT && k < n_tab; ++k) {
            uint32_t best = k;
            for (uint32_t j = k + 1u; j < n_tab; ++j)
                if (tab[j].cnt > tab[best].cnt ||
                    (tab[j].cnt == tab[best].cnt && tab[j].tok < tab[best].tok))
                    best = j;
            lm_next tmp = tab[k];
            tab[k] = tab[best];
            tab[best] = tmp;
            out->next_tok[k] = tab[k].tok;
            out->next_cnt[k] = tab[k].cnt;
            out->n_next = k + 1u;
        }
    }
    pthread_mutex_unlock(&db->infini_tail_mu);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return nv > 0;
}

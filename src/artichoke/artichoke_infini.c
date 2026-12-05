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

xksm_status art_infini_build(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    if (db->read_only)
        return art__fail(db, XKSM_EINVAL, "infini: read-only store");

    /* Snapshot active memories under read lock into a flat reversed-token corpus */
    (void)art_refresh(db);
    pthread_rwlock_rdlock(&db->rwlock);
    uint64_t n_slots = db->sb.mem_slot_count;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const uint8_t *text_base = (const uint8_t *)db->text.ptr;
    uint64_t text_len = db->sb.text_slab_len;

    size_t tok_cap = 4096u, tok_n = 0;
    size_t doc_cap = 256u, doc_n = 0;
    uint32_t *tok = malloc(tok_cap * sizeof *tok);
    uint32_t *doc_starts = malloc((doc_cap + 1u) * sizeof *doc_starts);
    int64_t *doc_ids = malloc(doc_cap * sizeof *doc_ids);
    int64_t *doc_ts = malloc(doc_cap * sizeof *doc_ts);
    uint32_t *doc_buf = NULL;
    size_t doc_buf_cap = 0;

    if (!tok || !doc_starts || !doc_ids || !doc_ts) {
        pthread_rwlock_unlock(&db->rwlock);
        free(tok);
        free(doc_starts);
        free(doc_ids);
        free(doc_ts);
        return XKSM_ENOMEM;
    }

    int oom = 0;
    for (uint64_t s = 0; s < n_slots && !oom; ++s) {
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
        if ((uint64_t)tok_n + (uint64_t)dn + 2ull >= (uint64_t)UINT32_MAX)
            break;

        if (doc_n == doc_cap) {
            size_t nc = doc_cap * 2u;
            uint32_t *ns = realloc(doc_starts, (nc + 1u) * sizeof *ns);
            int64_t *ni = realloc(doc_ids, nc * sizeof *ni);
            int64_t *nt = realloc(doc_ts, nc * sizeof *nt);
            if (!ns || !ni || !nt) {
                free(ns);
                free(ni);
                free(nt);
                oom = 1;
                break;
            }
            doc_starts = ns;
            doc_ids = ni;
            doc_ts = nt;
            doc_cap = nc;
        }
        while (tok_n + dn + 1u > tok_cap) {
            size_t nc = tok_cap * 2u;
            uint32_t *nt = realloc(tok, nc * sizeof *nt);
            if (!nt) {
                oom = 1;
                break;
            }
            tok = nt;
            tok_cap = nc;
        }
        if (oom)
            break;

        doc_starts[doc_n] = (uint32_t)tok_n;
        doc_ids[doc_n] = mh[s].id;
        doc_ts[doc_n] = mh[s].created_us;
        doc_n++;

        /* Store tokens REVERSED so left-extending Infini-gram suffixes become forward prefixes */
        for (size_t k = dn; k > 0; --k)
            tok[tok_n++] = doc_buf[k - 1u];
        tok[tok_n++] = 0u; /* document boundary sentinel */
    }
    pthread_rwlock_unlock(&db->rwlock);
    free(doc_buf);

    if (oom) {
        free(tok);
        free(doc_starts);
        free(doc_ids);
        free(doc_ts);
        return XKSM_ENOMEM;
    }
    if (doc_n == 0 || tok_n == 0) {
        free(tok);
        free(doc_starts);
        free(doc_ids);
        free(doc_ts);
        return XKSM_OK;
    }
    doc_starts[doc_n] = (uint32_t)tok_n;

    /* 16-bit top-radix bucket scatter into sa[0..tok_n) */
    uint32_t *sa = malloc(tok_n * sizeof *sa);
    uint32_t *b_off = calloc(65537u, sizeof *b_off);
    uint32_t *b_cur = malloc(65536u * sizeof *b_cur);
    if (!sa || !b_off || !b_cur) {
        free(sa);
        free(b_off);
        free(b_cur);
        free(tok);
        free(doc_starts);
        free(doc_ids);
        free(doc_ts);
        return XKSM_ENOMEM;
    }

    for (size_t i = 0; i < tok_n; ++i)
        b_off[(tok[i] >> 16) + 1u]++;
    for (uint32_t b = 1u; b <= 65536u; ++b)
        b_off[b] += b_off[b - 1u];
    memcpy(b_cur, b_off, 65536u * sizeof *b_cur);
    for (size_t i = 0; i < tok_n; ++i) {
        uint32_t bk = tok[i] >> 16;
        sa[b_cur[bk]++] = (uint32_t)i;
    }
    free(b_cur);

    /* Parallel bucket suffix sort (16 threads on large corpora, 1 thread on tiny corpora) */
    infini_sort_ctx sctx = {
        .tok = tok,
        .n_tok = (uint32_t)tok_n,
        .sa = sa,
        .b_off = b_off,
        .next_b = 0u,
    };
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nth = (tok_n >= 65536u && ncpu > 1) ? (int)(ncpu > 16 ? 16 : ncpu) : 1;
    if (nth <= 1) {
        infini_sort_worker(&sctx);
    } else {
        pthread_t th[16];
        int spawned = 0;
        for (int t = 0; t < nth; ++t) {
            if (pthread_create(&th[spawned], NULL, infini_sort_worker, &sctx) == 0)
                spawned++;
        }
        for (int t = 0; t < spawned; ++t)
            pthread_join(th[t], NULL);
    }
    free(b_off);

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
                !art__pwrite_all(fd, tok, tok_n * sizeof(uint32_t), tok_off) ||
                !art__pwrite_all(fd, sa, tok_n * sizeof(uint32_t), sa_off) ||
                !art__pwrite_all(fd, doc_starts, (doc_n + 1u) * sizeof(uint32_t), ds_off) ||
                !art__pwrite_all(fd, doc_ids, doc_n * sizeof(int64_t), di_off) ||
                !art__pwrite_all(fd, doc_ts, doc_n * sizeof(int64_t), dt_off) ||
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
    free(tok);
    free(doc_starts);
    free(doc_ids);
    free(doc_ts);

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

static uint32_t sample_range_docs(const uint32_t *sa, const uint32_t *doc_starts,
                                  const int64_t *doc_ids, const int64_t *doc_ts, uint64_t n_docs,
                                  uint64_t lo, uint64_t hi, int64_t *ids_out, int64_t *ts_out,
                                  uint32_t max_out)
{
    uint64_t cnt = hi - lo;
    if (cnt == 0)
        return 0u;
    uint64_t stride = (cnt > (uint64_t)max_out * 4ull) ? (cnt / ((uint64_t)max_out * 4ull)) : 1ull;
    uint32_t n = 0;
    for (uint64_t idx = lo; idx < hi && n < max_out; idx += stride) {
        uint64_t d = locate_doc_idx(doc_starts, n_docs, sa[idx]);
        int64_t mid = doc_ids[d];
        int dup = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (ids_out[j] == mid) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            ids_out[n] = mid;
            if (ts_out)
                ts_out[n] = doc_ts[d];
            n++;
        }
    }
    return n;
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
    const art_infini_hdr *h = infini_hdr_locked(db);
    if (!h) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }

    const uint8_t *base = (const uint8_t *)db->infini.ptr;
    const uint32_t *tok = (const uint32_t *)(base + h->tok_off);
    const uint32_t *sa = (const uint32_t *)(base + h->sa_off);
    const uint32_t *doc_starts = (const uint32_t *)(base + h->doc_starts_off);
    const int64_t *doc_ids = (const int64_t *)(base + h->doc_ids_off);
    const int64_t *doc_ts = (const int64_t *)(base + h->doc_ts_off);
    uint32_t n_tok = (uint32_t)h->n_tokens;
    uint64_t n_docs = h->n_docs;

    uint64_t lo = 0, hi = h->n_tokens;
    uint64_t best_lo = 0, best_hi = 0;
    uint32_t best_len = 0;

    for (uint32_t k = 0; k < max_order && (size_t)k <= pos; ++k) {
        uint32_t want = tok_ids[pos - (size_t)k];
        if (want == 0u)
            break;
        /* Lower bound: first index in [lo, hi) with tok[sa[m] + k] >= want */
        uint64_t l = lo, r = hi;
        while (l < r) {
            uint64_t m = l + ((r - l) >> 1);
            if (tok_at(tok, n_tok, sa[m], k) < want)
                l = m + 1ull;
            else
                r = m;
        }
        uint64_t nlo = l;
        /* Upper bound: first index in [nlo, hi) with tok[sa[m] + k] > want */
        l = nlo;
        r = hi;
        while (l < r) {
            uint64_t m = l + ((r - l) >> 1);
            if (tok_at(tok, n_tok, sa[m], k) <= want)
                l = m + 1ull;
            else
                r = m;
        }
        uint64_t nhi = l;
        if (nlo >= nhi)
            break;

        lo = nlo;
        hi = nhi;
        best_lo = lo;
        best_hi = hi;
        best_len = k + 1u;
        uint32_t occ = (hi - lo > UINT32_MAX) ? UINT32_MAX : (uint32_t)(hi - lo);
        if (best_len == 2u) {
            out->bi_occ = occ;
            out->bi_n_docs = sample_range_docs(sa, doc_starts, doc_ids, doc_ts, n_docs, lo, hi,
                                               out->bi_doc_ids, NULL, 16u);
        } else if (best_len == 3u) {
            out->tri_occ = occ;
            out->tri_n_docs = sample_range_docs(sa, doc_starts, doc_ids, doc_ts, n_docs, lo, hi,
                                                out->tri_doc_ids, NULL, 16u);
        } else if (best_len == 4u) {
            out->quad_occ = occ;
            out->quad_n_docs = sample_range_docs(sa, doc_starts, doc_ids, doc_ts, n_docs, lo, hi,
                                                 out->quad_doc_ids, NULL, 16u);
        }
    }

    if (best_len >= 2u && best_hi > best_lo) {
        out->matched_len = best_len;
        out->occurrences =
            (best_hi - best_lo > UINT32_MAX) ? UINT32_MAX : (uint32_t)(best_hi - best_lo);
        out->n_docs = sample_range_docs(sa, doc_starts, doc_ids, doc_ts, n_docs, best_lo, best_hi,
                                        out->doc_ids, out->doc_ts, ART_INFINI_MAX_DOCS);
    }

    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return out->matched_len >= 2u;
}

/* cache.c: Tier-1 RAM record cache. Capacity = ceil(records * percent / 100), percent in
 * 5..50 (default 25), optional byte ceiling;
 * read-through, CLOCK eviction, open-addressing index with Fibonacci hashing and
 * backward-shift deletion (no tombstones). Not thread-safe: one handle per thread. */
#include "internal.h"

#include <stdlib.h>
#include <string.h>

typedef struct entry {
    xksm_memory m;       /* m.ns and m.text point into blob */
    char *blob;
    uint64_t generation; /* store view from which this record was read */
    uint64_t sig;        /* 64-bit token Bloom fingerprint for O(1) context overlap */
    uint64_t last_turn;  /* last turn index that accessed or admitted this entry */
    uint32_t bytes;      /* RAM charged to this entry (blob + entry + index slots) */
    uint8_t ref;         /* CLOCK reference bit */
    uint8_t tier;        /* 0 = Tier-0 L3-hot (8 MiB budget), 1 = Tier-1 RAM (256 MiB budget) */
} entry;

struct xksm_cache {
    art_db *db;
    entry *e;        /* dense entries [0, size) */
    uint32_t size, cap, hand;
    int32_t *slot;   /* index table: entry number or -1; length 1 << bits */
    unsigned bits;
    int64_t records; /* rows in the store, drives cap */
    int counted;     /* 0 until lazily initialized from Artichoke on first put/stats/resize */
    uint64_t hits, misses, evictions;
    uint64_t l3_hits, l3_promotions, l3_demotions, ctx_evictions;
    size_t bytes, limit;       /* total RAM in use; ceiling (default 256 MiB) */
    size_t l3_bytes, l3_limit; /* Tier-0 L3-hot bytes in use; ceiling (default 8 MiB) */
    uint64_t ctx_sig;          /* active turn/hook 64-bit token Bloom fingerprint */
    uint64_t ctx_turn;         /* active turn counter */
    int64_t pct;               /* capacity as a percentage of records, 5..50, default 25 */
};

/* Branchless ASCII lower-alnum LUT: [a-z0-9_] -> lowercase, else 0. */
static const uint8_t k_sig_lut[256] = {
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

/* Compute a 64-bit token Bloom fingerprint in one branchless-LUT pass (zero allocations). */
static uint64_t tok_sig64(const char *s, size_t n)
{
    if (!s || !n)
        return 0ull;
    uint64_t sig = 0ull;
    uint32_t h = 2166136261u;
    size_t tlen = 0;
    size_t lim = n; /* scan full text, no token/byte ingest cap */
    for (size_t i = 0; i <= lim; ++i) {
        uint8_t c = (i < lim) ? k_sig_lut[(uint8_t)s[i]] : 0u;
        if (c) {
            h = (h ^ c) * 16777619u;
            ++tlen;
        } else {
            if (tlen >= 2u) {
                uint32_t x = h ^ (h >> 16);
                sig |= (1ull << (x & 63u)) | (1ull << ((x >> 6) & 63u));
            }
            h = 2166136261u;
            tlen = 0;
        }
    }
    return sig;
}

static inline uint32_t popcnt64(uint64_t x)
{
    return (uint32_t)__builtin_popcountll(x);
}

/* Branchless integer retention score relative to active turn/hook context. */
static inline uint32_t retention_score(const struct xksm_cache *c, const entry *e)
{
    uint32_t ov = c->ctx_sig ? popcnt64(e->sig & c->ctx_sig) : 0u;
    uint32_t cur = (c->ctx_turn && e->last_turn == c->ctx_turn) ? 8u : 0u;
    uint32_t hot = (e->tier == 0u) ? 4u : 0u;
    return (ov << 3) + ((uint32_t)e->ref << 2) + hot + cur;
}

static inline uint32_t hash_id(int64_t id, unsigned bits)
{
    return (uint32_t)(((uint64_t)id * 0x9E3779B97F4A7C15ull) >> (64 - bits));
}

static uint32_t target_cap(const struct xksm_cache *c)
{
    if (c->records <= 0)
        return 0;
    /* When an expanded RAM cache (>= 1 GiB, e.g. 4 GiB) is configured, let the record capacity
     * scale up to 100% of active records (bounded by byte_limit) so the full RAM budget is usable. */
    int64_t t = (c->limit >= (1024ull << 20)) ? c->records : ((c->records * c->pct + 99) / 100);
    return t > (int64_t)(UINT32_MAX / 8u) ? (UINT32_MAX / 8u) : (uint32_t)t;
}

/* table slot holding id, or the empty slot where it would go */
static uint32_t find(const struct xksm_cache *c, int64_t id)
{
    uint32_t mask = (1u << c->bits) - 1, i = hash_id(id, c->bits);
    while (c->slot[i] >= 0 && c->e[c->slot[i]].m.id != id)
        i = (i + 1) & mask;
    return i;
}

/* remove table slot i, shifting later members of the probe run back into the gap */
static void slot_remove(struct xksm_cache *c, uint32_t i)
{
    uint32_t mask = (1u << c->bits) - 1, j = i;
    c->slot[i] = -1;
    for (;;) {
        j = (j + 1) & mask;
        if (c->slot[j] < 0)
            return;
        uint32_t home = hash_id(c->e[c->slot[j]].m.id, c->bits);
        /* move j into the gap at i unless its home lies cyclically in (i, j] */
        if (((j - home) & mask) >= ((j - i) & mask)) {
            c->slot[i] = c->slot[j];
            c->slot[j] = -1;
            i = j;
        }
    }
}

static int rehash(struct xksm_cache *c, unsigned bits)
{
    if (bits >= 31u)
        return 0;
    size_t nslots = (size_t)1u << bits;
    int32_t *s = malloc(nslots * sizeof(int32_t));
    if (!s)
        return 0;
    memset(s, 0xff, nslots * sizeof(int32_t));
    free(c->slot);
    c->slot = s;
    c->bits = bits;
    for (uint32_t k = 0; k < c->size; ++k)
        c->slot[find(c, c->e[k].m.id)] = (int32_t)k;
    return 1;
}

/* drop entry k: move the last entry into its place to keep the array dense */
static void drop(struct xksm_cache *c, uint32_t k)
{
    slot_remove(c, find(c, c->e[k].m.id));
    c->bytes -= c->e[k].bytes;
    if (c->e[k].tier == 0u)
        c->l3_bytes -= c->e[k].bytes;
    free(c->e[k].blob);
    uint32_t last = --c->size;
    if (k != last) {
        c->e[k] = c->e[last];
        c->slot[find(c, c->e[k].m.id)] = (int32_t)k;
    }
    if (c->hand >= c->size)
        c->hand = 0;
}

/* Demote lowest-context-relevance Tier-0 entries to Tier-1 until l3_bytes <= l3_limit. */
static void demote_l3_if_needed(struct xksm_cache *c)
{
    while (c->l3_limit && c->l3_bytes > c->l3_limit) {
        uint32_t best = UINT32_MAX;
        uint32_t best_sc = UINT32_MAX;
        uint32_t scan = c->size < 64u ? c->size : 64u;
        uint32_t pos = c->hand < c->size ? c->hand : 0u;
        for (uint32_t step = 0; step < scan; ++step) {
            uint32_t idx = (pos + step) % c->size;
            if (c->e[idx].tier == 0u) {
                uint32_t sc = retention_score(c, &c->e[idx]);
                if (sc < best_sc) {
                    best_sc = sc;
                    best = idx;
                    if (sc == 0u)
                        break;
                }
            }
        }
        if (best == UINT32_MAX) {
            for (uint32_t idx = 0; idx < c->size; ++idx) {
                if (c->e[idx].tier == 0u) {
                    best = idx;
                    break;
                }
            }
        }
        if (best == UINT32_MAX)
            break;
        c->e[best].tier = 1u;
        c->l3_bytes -= c->e[best].bytes;
        ++c->l3_demotions;
    }
}

/* Evict one entry: when an active turn context is set (ctx_sig != 0), sample a bounded
 * 16-entry window from hand and evict the lowest context-retention entry; otherwise run
 * exact CLOCK (preserving deterministic scan eviction when no context is active). */
static uint32_t victim(struct xksm_cache *c)
{
    if (c->ctx_sig != 0ull) {
        uint32_t win = c->size < 16u ? c->size : 16u;
        uint32_t best = c->hand < c->size ? c->hand : 0u;
        uint32_t best_sc = UINT32_MAX;
        for (uint32_t s = 0; s < win; ++s) {
            uint32_t idx = (best + s) % c->size;
            entry *e = &c->e[idx];
            uint32_t sc = retention_score(c, e);
            if (sc < best_sc) {
                best_sc = sc;
                best = idx;
                if (sc == 0u)
                    break;
            }
            if (e->ref)
                e->ref = 0;
        }
        entry *e = &c->e[best];
        slot_remove(c, find(c, e->m.id));
        c->bytes -= e->bytes;
        if (e->tier == 0u)
            c->l3_bytes -= e->bytes;
        free(e->blob);
        ++c->evictions;
        ++c->ctx_evictions;
        c->hand = (best + 1u) % c->size;
        return best;
    }
    for (;;) {
        if (c->hand >= c->size)
            c->hand = 0;
        entry *e = &c->e[c->hand];
        if (e->ref) {
            e->ref = 0;
            ++c->hand;
            continue;
        }
        uint32_t k = c->hand++;
        slot_remove(c, find(c, e->m.id));
        c->bytes -= e->bytes;
        if (e->tier == 0u)
            c->l3_bytes -= e->bytes;
        free(e->blob);
        ++c->evictions;
        return k;
    }
}

/* shrink path: evict by CLOCK, then close the hole by moving the last entry into it */
static void evict_one(struct xksm_cache *c)
{
    uint32_t k = victim(c), last = --c->size;
    if (k != last) {
        c->e[k] = c->e[last];
        c->slot[find(c, c->e[k].m.id)] = (int32_t)k;
    }
    if (c->hand >= c->size)
        c->hand = 0;
}

/* apply the percent rule after the record count changed */
static void resize(struct xksm_cache *c)
{
    uint32_t want = target_cap(c);
    while (c->size > want)
        evict_one(c);
    if (want > c->cap) {
        uint32_t grow = c->cap ? c->cap : 16u;
        while (grow < want) {
            if (grow > (1u << 27))
                return;
            grow *= 2u;
        }
        entry *e = realloc(c->e, sizeof(entry) * (size_t)grow);
        if (!e)
            return; /* keep the old capacity; the cache is an optimization */
        c->e = e;
        unsigned bits = c->bits ? c->bits : 5u;
        while (bits < 30u && (1u << bits) < 2u * grow) /* load factor <= 0.5 */
            ++bits;
        if ((1u << bits) < 2u * grow)
            return;
        if (bits != c->bits && !rehash(c, bits))
            return;
        c->cap = grow;
    }
}

static void ensure_counted(struct xksm_cache *c)
{
    if (!c || c->counted || !c->db)
        return;
    int64_t cnt = art_memory_count(c->db, NULL);
    if (cnt >= 0) {
        c->records = cnt;
        c->counted = 1;
        resize(c);
    }
}

xksm_status xksm__cache_init(xksm *x)
{
    struct xksm_cache *c = calloc(1, sizeof *c);
    if (!c)
        return XKSM_ENOMEM;
    c->db = x->art;
    c->pct = XKSM_CACHE_PCT_DEFAULT;
    c->limit = XKSM_CACHE_BYTES_DEFAULT;    /* 256 MiB default host RAM buffer */
    c->l3_limit = XKSM_L3_BYTES_DEFAULT;    /* 8 MiB default Tier-0 L3-hot buffer */
    c->counted = 0; /* lazy: avoid full-table count on every xksm_open */
    x->cache = c;
    return XKSM_OK;
}

void xksm__cache_free(xksm *x)
{
    struct xksm_cache *c = x->cache;
    if (!c)
        return;
    for (uint32_t k = 0; k < c->size; ++k)
        free(c->e[k].blob);
    free(c->e);
    free(c->slot);
    free(c);
    x->cache = NULL;
}

void xksm__cache_records_delta(xksm *x, int64_t delta)
{
    struct xksm_cache *c = x->cache;
    if (!c || !c->counted)
        return; /* if not yet counted, the DB already reflects delta for the lazy query */
    c->records += delta;
    if (c->records < 0)
        c->records = 0;
    resize(c);
}

/* copy out: caller-owned strings, freed by xksm_memory_free */
static int copy_out(const xksm_memory *src, xksm_memory *dst)
{
    *dst = *src;
    size_t nl = strlen(src->ns);
    dst->ns = malloc(nl + 1);
    dst->text = malloc(src->text_len + 1);
    if (!dst->ns || !dst->text) {
        free(dst->ns);
        free(dst->text);
        dst->ns = dst->text = NULL;
        return 0;
    }
    memcpy(dst->ns, src->ns, nl + 1);
    memcpy(dst->text, src->text, src->text_len + 1);
    return 1;
}

int xksm__cache_get(xksm *x, xksm_id id, xksm_memory *out, xksm_status *rc)
{
    struct xksm_cache *c = x->cache;
    if (!c || !c->size) {
        if (c)
            ++c->misses;
        return 0;
    }
    int32_t k = c->slot[find(c, id)];
    if (k < 0) {
        ++c->misses;
        return 0;
    }
    int64_t current = art_change_counter(c->db);
    if (current < 0 || c->e[k].generation != (uint64_t)current) {
        drop(c, (uint32_t)k);
        ++c->misses;
        return 0;
    }
    entry *e = &c->e[k];
    e->last_turn = c->ctx_turn;
    if (e->tier == 1u && c->l3_limit && e->bytes <= c->l3_limit &&
        (e->ref || (c->ctx_sig && popcnt64(e->sig & c->ctx_sig) >= 2u))) {
        e->tier = 0u;
        c->l3_bytes += e->bytes;
        ++c->l3_promotions;
        demote_l3_if_needed(c);
    }
    if (e->tier == 0u)
        ++c->l3_hits;
    e->ref = 1;
    ++c->hits;
    *rc = copy_out(&e->m, out) ? XKSM_OK : XKSM_ENOMEM;
    return 1;
}

void xksm__cache_put(xksm *x, const xksm_memory *m, int64_t generation)
{
    struct xksm_cache *c = x->cache;
    if (!c || generation < 0)
        return;
    if (!c->counted)
        ensure_counted(c);
    if (c->cap == 0 || target_cap(c) == 0)
        return;
    if (c->slot[find(c, m->id)] >= 0)
        return; /* already resident */
    size_t nl = strlen(m->ns);
    size_t blen = nl + 1 + m->text_len + 1;
    size_t cost = blen + sizeof(entry) + 2 * sizeof(int32_t);
    if (c->limit && cost > c->limit)
        return; /* larger than the whole ceiling: never cached */
    while (c->limit && c->size && c->bytes + cost > c->limit)
        evict_one(c); /* make room under the byte ceiling */
    char *blob = malloc(blen);
    if (!blob)
        return;
    memcpy(blob, m->ns, nl + 1);
    memcpy(blob + nl + 1, m->text, m->text_len + 1);
    uint32_t k;
    if (c->size < target_cap(c) && c->size < c->cap)
        k = c->size++;           /* room: append */
    else
        k = victim(c);           /* full: replace the CLOCK victim in place */
    entry *e = &c->e[k];
    e->m = *m;
    e->m.ns = blob;
    e->m.text = blob + nl + 1;
    e->blob = blob;
    e->generation = (uint64_t)generation;
    e->sig = tok_sig64(m->text, m->text_len);
    e->last_turn = c->ctx_turn;
    e->bytes = (uint32_t)cost;
    e->ref = 0; /* earns its bit on the first hit; a one-time scan is evicted first */
    int hot = c->l3_limit && cost <= c->l3_limit &&
              (c->ctx_sig != 0ull && popcnt64(e->sig & c->ctx_sig) >= 2u);
    e->tier = (uint8_t)(hot ? 0u : 1u);
    c->bytes += cost;
    if (hot) {
        c->l3_bytes += cost;
        ++c->l3_promotions;
        demote_l3_if_needed(c);
    }
    c->slot[find(c, m->id)] = (int32_t)k;
}

void xksm__cache_evict(xksm *x, xksm_id id)
{
    struct xksm_cache *c = x->cache;
    if (!c || !c->size)
        return;
    int32_t k = c->slot[find(c, id)];
    if (k >= 0)
        drop(c, (uint32_t)k);
}

int xksm_cache_set_percent(xksm *x, int percent)
{
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c)
        return 0;
    c->pct = percent < XKSM_CACHE_PCT_MIN   ? XKSM_CACHE_PCT_MIN
             : percent > XKSM_CACHE_PCT_MAX ? XKSM_CACHE_PCT_MAX
                                            : percent;
    if (!c->counted)
        ensure_counted(c);
    else
        resize(c); /* shrinking evicts now; growing lets reads fill it */
    return (int)c->pct;
}

void xksm_cache_set_byte_limit(xksm *x, size_t bytes)
{
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c)
        return;
    c->limit = bytes;
    if (c->counted)
        resize(c);
    while (c->limit && c->size && c->bytes > c->limit)
        evict_one(c);
}

void xksm_cache_stats(const xksm *x, xksm_cache_info *out)
{
    if (!out)
        return;
    memset(out, 0, sizeof *out);
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c)
        return;
    if (!c->counted)
        ensure_counted(c);
    out->records = c->records;
    out->capacity = target_cap(c);
    out->resident = c->size;
    out->hits = c->hits;
    out->misses = c->misses;
    out->evictions = c->evictions;
    out->bytes = c->bytes;
    out->byte_limit = c->limit;
    out->percent = (int)c->pct;
}

void xksm__cache_set_context(xksm *x, const char *text, size_t len, uint64_t turn)
{
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c)
        return;
    c->ctx_sig = tok_sig64(text, len);
    c->ctx_turn = turn;
}

void xksm__cache_set_l3_limit(xksm *x, size_t bytes)
{
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c)
        return;
    c->l3_limit = bytes;
    demote_l3_if_needed(c);
}

size_t xksm__cache_l3_bytes(const xksm *x)
{
    const struct xksm_cache *c = x ? x->cache : NULL;
    return c ? c->l3_bytes : 0u;
}

/* Fast cached-first recall: scan resident Tier-0 (L3-hot) and Tier-1 (RAM) entries for
 * generation-valid matches with token-signature overlap >= min_bits against active ctx_sig. */
size_t xksm__cache_recall_hot(xksm *x, xksm_id *ids, double *scores, size_t cap,
                              uint32_t min_bits)
{
    struct xksm_cache *c = x ? x->cache : NULL;
    if (!c || !c->size || !c->ctx_sig || !ids || !cap)
        return 0;
    int64_t current = art_change_counter(c->db);
    if (current < 0)
        return 0;
    size_t n = 0;
    uint32_t ctx_bits = popcnt64(c->ctx_sig);
    double denom = ctx_bits > 0u ? (double)ctx_bits : 1.0;
    uint32_t i = 0;
    while (i < c->size) {
        entry *e = &c->e[i];
        if (e->generation != (uint64_t)current) {
            drop(c, i);
            continue;
        }
        uint32_t ov = popcnt64(e->sig & c->ctx_sig);
        if (ov >= min_bits) {
            double sc = (double)ov / denom + (e->tier == 0u ? 0.15 : 0.0);
            /* Promote high-overlap RAM hit into 8 MiB Tier-0 L3-hot */
            if (e->tier == 1u && c->l3_limit && e->bytes <= c->l3_limit) {
                e->tier = 0u;
                c->l3_bytes += e->bytes;
                ++c->l3_promotions;
            }
            e->ref = 1;
            e->last_turn = c->ctx_turn;
            if (n < cap) {
                size_t pos = n++;
                while (pos > 0 && scores && scores[pos - 1] < sc) {
                    ids[pos] = ids[pos - 1];
                    scores[pos] = scores[pos - 1];
                    --pos;
                }
                ids[pos] = e->m.id;
                if (scores)
                    scores[pos] = sc;
            } else if (scores && sc > scores[cap - 1]) {
                size_t pos = cap - 1;
                while (pos > 0 && scores[pos - 1] < sc) {
                    ids[pos] = ids[pos - 1];
                    scores[pos] = scores[pos - 1];
                    --pos;
                }
                ids[pos] = e->m.id;
                scores[pos] = sc;
            }
        }
        ++i;
    }
    demote_l3_if_needed(c);
    return n;
}

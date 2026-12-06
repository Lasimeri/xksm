/* internal.h: shared private declarations of libxksm (zero-SQLite Artichoke core). Not installed. */
#ifndef XKSM_INTERNAL_H
#define XKSM_INTERNAL_H

#include "../artichoke/artichoke.h"
#include "../artichoke/artichoke_simd.h"
#include "xksm.h"

#include <stdio.h>

#define XKSM_MAX_TEXT ((size_t)0) /* 0 = unlimited on-disk memory text size */

struct xksm {
    art_db *art;                  /* Artichoke zero-SQLite on-disk vector+BM25 engine */
    int schema;
    char err[512];
    struct xksm_cache *cache;     /* Tier-1 record cache, cache/cache.c */
    struct xksm_pool *pool;       /* worker pool, created on first parallel use */
    unsigned threads;             /* recall pool size, 1..XKSM_THREADS_MAX, default 4 */
    struct xksm_pool *pool_embed; /* embedding pool (table build), created on first use */
    unsigned threads_embed;       /* its size, default 4 */
    struct xksm_semantic *sem;    /* loaded semantic model, semantic/semantic.c */
    struct xksm_port *port;       /* semantic port (static word vectors), semantic/port.c */
    struct xksm_sched *sched;     /* Phase 12 adaptive cost scheduler, scheduler/scheduler.c */
};

/* Record a formatted error on the handle and return status s. */
xksm_status xksm__fail(xksm *x, xksm_status s, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

/* Current wall-clock time, unix microseconds UTC (C11 timespec_get). */
int64_t xksm__now_us(void);

/* Monotonic clock in seconds (core/xksm.c). */
double xksm__now_s(void);

/* Shared inline helpers: FNV-1a 64-bit, 64-byte alignment, UTF-8 boundary cut. */
static inline uint64_t xksm__fnv64(const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static inline uint64_t xksm__fnv64_str(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; ++s)
        h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

static inline size_t xksm__up64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static inline size_t xksm__utf8_cut(const char *s, size_t n, size_t max)
{
    if (n <= max)
        return n;
    size_t c = max;
    while (c > 0 && ((unsigned char)s[c] & 0xC0u) == 0x80u)
        --c;
    return c;
}

/* Create directory and parents mode 0700 (core/xksm.c); returns 1 on success. */
int xksm__mkdir_p(const char *path);

/* Create a thread-unique mode-0600 temp file near base_path with O_CREAT|O_EXCL|O_CLOEXEC.
 * Writes temp path to tmp_out and returns fd >= 0, or -1 on error (core/xksm.c). */
int xksm__open_temp(const char *base_path, char *tmp_out, size_t tmp_cap);

/* 1 if s[0..n) is valid UTF-8 per RFC 3629 (memory/memory.c). */
int xksm__utf8_valid(const uint8_t *s, size_t n);

/* One memory inside an open Artichoke transaction (memory/memory.c). */
xksm_status xksm__memory_add_in_txn(xksm *x, const xksm_memory_in *in, xksm_id *id_out,
                                    int64_t now);

/* Tier-1 record cache (cache/cache.c). Capacity = ceil(records * percent / 100). */
xksm_status xksm__cache_init(xksm *x);
void xksm__cache_free(xksm *x);
void xksm__cache_records_delta(xksm *x, int64_t delta);
int xksm__cache_get(xksm *x, xksm_id id, xksm_memory *out, xksm_status *rc); /* 1 = hit */
void xksm__cache_put(xksm *x, const xksm_memory *m, int64_t generation);
void xksm__cache_evict(xksm *x, xksm_id id);
void xksm__cache_set_context(xksm *x, const char *text, size_t len, uint64_t turn);
void xksm__cache_set_l3_limit(xksm *x, size_t bytes);
size_t xksm__cache_l3_bytes(const xksm *x);
size_t xksm__cache_recall_hot(xksm *x, xksm_id *ids, double *scores, size_t cap,
                              uint32_t min_bits);

typedef struct xksm_shm_cache_info {
    int attached;
    uint32_t slots;
    uint32_t slot_bytes;
    uint64_t total_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t puts;
    uint64_t evictions;
    uint64_t stale_evictions;
    uint64_t corrupt_recoveries;
    uint64_t dead_lock_recoveries;
} xksm_shm_cache_info;

void xksm__cache_shm_stats(const xksm *x, xksm_shm_cache_info *out);

/* Local loopback HTTP API (src/api/http_server.c). */
int xksm_http_serve(xksm *x, uint16_t port);

/* The handle's worker pools (core/xksm.c). */
struct xksm_pool *xksm__pool(xksm *x);
struct xksm_pool *xksm__pool_embed(xksm *x);

/* Drop the loaded semantic model (semantic/semantic.c); it reloads on next use. */
void xksm__semantic_free(xksm *x);

/* Remove the readable files of a session and its folder (core/mirror.c). */
void xksm__mirror_forget(xksm *x, const char *harness, const char *id, const xksm_id *sources,
                         size_t n);

/* Lexical search with optional snippet deferral (retrieval/lexical.c). */
xksm_status xksm__search_internal(xksm *x, const char *query, const xksm_search_opts *opts,
                                  int want_snippets, xksm_search_result *out);
xksm_status xksm__search_fill_snippets(xksm *x, const char *query, xksm_match match,
                                       xksm_hybrid_result *hr);

/* Concurrent hybrid recall (retrieval/hybrid.c). */
typedef xksm_status (*xksm__vector_side)(xksm *x, void *ctx, const xksm_vector_opts *vo,
                                         xksm_search_result *out);
xksm_status xksm__hybrid_concurrent(xksm *x, const char *text, const xksm_hybrid_opts *opts,
                                    xksm__vector_side vec_side, void *ctx, int want_snippets,
                                    xksm_hybrid_result *out);

/* Internal no-snippet semantic recall for hook/context/MCP paths (semantic/semantic.c). */
xksm_status xksm__semantic_recall_nosnip(xksm *db, const char *text, const xksm_expand_opts *xo,
                                         const xksm_hybrid_opts *ho, xksm_hybrid_result *out);

#endif

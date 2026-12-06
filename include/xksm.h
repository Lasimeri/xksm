/* xksm.h: public C ABI of libxksm (XKS-Memory core).
 * Every consumer (CLI, HTTP API, Rust TUI) goes through this header only. */
#ifndef XKSM_H
#define XKSM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XKSM_VERSION_MAJOR 0
#define XKSM_VERSION_MINOR 9
#define XKSM_VERSION_PATCH 0

/* Schema version written to PRAGMA user_version by the newest migration. */
#define XKSM_SCHEMA_VERSION 5

typedef struct xksm xksm;

typedef enum xksm_status {
    XKSM_OK = 0,
    XKSM_EINVAL = 1,   /* bad argument */
    XKSM_ENOMEM = 2,   /* allocation failed */
    XKSM_EIO = 3,      /* SQLite or filesystem error; see xksm_errmsg */
    XKSM_ESCHEMA = 4,  /* database schema newer than this library */
    XKSM_ENOTFOUND = 5,
    XKSM_EXISTS = 6,   /* identical memory already stored; its id is returned */
    XKSM_ECORRUPT = 7  /* stored bytes do not hash to their recorded SHA-256 */
} xksm_status;

/* Memory categories (stored as integers; values are part of the on-disk format). */
typedef enum xksm_category {
    XKSM_CAT_WORKING = 0,
    XKSM_CAT_EPISODIC = 1,
    XKSM_CAT_SEMANTIC = 2,
    XKSM_CAT_PROCEDURAL = 3,
    XKSM_CAT_PROJECT = 4,
    XKSM_CAT_ARCHIVAL = 5
} xksm_category;

/* Lifecycle states (on-disk format). */
typedef enum xksm_state {
    XKSM_STATE_CANDIDATE = 0,
    XKSM_STATE_ACTIVE = 1,
    XKSM_STATE_CONSOLIDATED = 2,
    XKSM_STATE_SUPERSEDED = 3,
    XKSM_STATE_ARCHIVED = 4,
    XKSM_STATE_EXPIRED = 5
    /* Deleted memories are removed, not stored with a state. */
} xksm_state;

/* Library version string, e.g. "0.9.0". */
const char *xksm_version(void);

/* Active host-CPU SIMD kernel tier selected at runtime via CPUID:
 * "avx2+fma", "ssse3+sse3", or "scalar". */
const char *xksm_simd_name(void);

/* Open or create a store at path and migrate it to XKSM_SCHEMA_VERSION.
 * On error *out is still set when allocation succeeded, so xksm_errmsg can be read;
 * the caller must xksm_close it in every case. */
xksm_status xksm_open(const char *path, xksm **out);
void xksm_close(xksm *db);

/* Schema version of the open store (PRAGMA user_version). */
int xksm_schema_version(const xksm *db);

/* Last error message for this handle; never NULL. */
const char *xksm_errmsg(const xksm *db);

/* ---- CPU threads ------------------------------------------------------------------
 * Two worker pools per handle, so a long embedding job never takes the cores recall needs:
 *   recall pool (xksm_set_threads): vector scans, port expansion; default 4
 *   embedding pool (xksm_set_embed_threads): word-vector table build (co-occurrence,
 *     PPMI, SVD, memory vectors); default 4
 * Settable 1..128 (clamped); returns the count applied; a pool is rebuilt at the new size
 * on its next use. xksm_open applies $XKSM_THREADS and $XKSM_EMBED_THREADS when set. */
#define XKSM_THREADS_DEFAULT 4
#define XKSM_EMBED_THREADS_DEFAULT 4
#define XKSM_THREADS_MAX 128
int xksm_set_threads(xksm *db, int threads);
int xksm_get_threads(const xksm *db);
int xksm_set_embed_threads(xksm *db, int threads);
int xksm_get_embed_threads(const xksm *db);

/* ---- memories ---------------------------------------------------------------- */

typedef int64_t xksm_id;            /* row id; 0 = none */
#define XKSM_TIME_NONE INT64_MIN    /* "no timestamp" for optional time fields */

/* Input for xksm_memory_add. Zero-initialise, then set what you need:
 * text/text_len are required; everything else has a default. */
typedef struct xksm_memory_in {
    const char *ns;         /* namespace; NULL = "default" */
    xksm_category category;
    const char *text;       /* UTF-8, need not be NUL-terminated */
    size_t text_len;
    int64_t event_us;       /* when the remembered event happened; 0 = XKSM_TIME_NONE */
    double importance;      /* 0..1; 0 = default 0.5 */
    xksm_id source_id;      /* evidence row in source; 0 = none */
    int64_t source_off;     /* byte range of the evidence in source.body (with source_id) */
    int64_t source_len;
} xksm_memory_in;

/* A stored memory as returned by xksm_memory_get. Strings are owned by the record;
 * release it with xksm_memory_free. */
typedef struct xksm_memory {
    xksm_id id;
    char *ns;
    xksm_category category;
    xksm_state state;
    char *text;             /* normalized text, NUL-terminated */
    size_t text_len;
    int64_t created_us, modified_us, event_us;
    double importance;
    int pinned;
    xksm_id source_id;
    uint8_t checksum[32];   /* SHA-256 of text */
    uint8_t sha3_512[64];   /* SHA3-512 (FIPS 202) of text */
} xksm_memory;

/* Store a memory. Text is validated (UTF-8), normalized (CRLF -> LF, outer whitespace
 * trimmed) and checksummed. If the namespace already holds a memory with the same
 * checksum, nothing is written, *id_out receives the existing id and XKSM_EXISTS is
 * returned. */
xksm_status xksm_memory_add(xksm *db, const xksm_memory_in *in, xksm_id *id_out);

/* Store n memories in one transaction. ids[i] and item_status[i] receive each item's
 * result (XKSM_OK, XKSM_EXISTS, or XKSM_EINVAL for an item that was skipped). Duplicates
 * inside the batch are detected too. Returns XKSM_OK when the transaction committed; on
 * XKSM_EIO or XKSM_ENOMEM nothing from the batch is stored and every ids[i] is 0. */
xksm_status xksm_memory_add_batch(xksm *db, const xksm_memory_in *in, size_t n, xksm_id *ids,
                                  xksm_status *item_status);

/* Load one memory. XKSM_ENOTFOUND if the id does not exist. */
xksm_status xksm_memory_get(xksm *db, xksm_id id, xksm_memory *out);
void xksm_memory_free(xksm_memory *m);

/* Remove a memory and its full-text entry in one transaction (FTS5 secure-delete).
 * The change log records the id and the action only, never the text. */
xksm_status xksm_memory_delete(xksm *db, xksm_id id);

/* ---- Phase 7: temporal validity, correction, supersession, consolidation ------------
 * Every memory can carry an explicit validity interval [valid_from_us, valid_until_us)
 * and lineage links (superseded_by, consolidated_to) stored in an optional 32 B/slot
 * Artichoke mmap slab (lineage.idx). Default queries (as_of_us == 0) return only current
 * active memories; point-in-time queries (as_of_us > 0) reconstruct truth at that instant. */
typedef struct xksm_memory_lineage {
    xksm_id id;
    xksm_state state;
    int64_t valid_from_us;   /* effective validity start; 0 = event_us/created_us */
    int64_t valid_until_us;  /* exclusive end; 0 = open-ended (still valid) */
    xksm_id superseded_by;   /* 0 = current; >0 = newer replacement memory id */
    xksm_id consolidated_to; /* 0 = standalone; >0 = consolidated summary memory id */
} xksm_memory_lineage;

/* Atomically supersede/correct old_id with a new memory. old_id transitions to
 * XKSM_STATE_SUPERSEDED with valid_until_us = effective_us and superseded_by = *new_id_out;
 * the new memory inherits old_id's namespace and category when omitted and starts valid at
 * effective_us (0 = now). */
xksm_status xksm_memory_supersede(xksm *db, xksm_id old_id, const xksm_memory_in *new_in,
                                  int64_t effective_us, xksm_id *new_id_out);

/* Transition a memory's lifecycle state (ACTIVE, CONSOLIDATED, SUPERSEDED, ARCHIVED,
 * EXPIRED). valid_until_us > 0 closes the validity interval (0 leaves it unchanged;
 * transitioning back to ACTIVE clears valid_until_us if valid_until_us == 0). */
xksm_status xksm_memory_set_state(xksm *db, xksm_id id, xksm_state new_state,
                                  int64_t valid_until_us);

/* Read a memory's temporal validity and lineage links. */
xksm_status xksm_memory_lineage_get(xksm *db, xksm_id id, xksm_memory_lineage *out);

/* Trace the full supersession chain containing id (oldest -> newest); free with free(). */
xksm_status xksm_memory_chain(xksm *db, xksm_id id, xksm_id **ids_out, size_t *count_out);

/* Consolidate n_src memories into one new summary memory atomically. Every src_ids[i]
 * transitions to XKSM_STATE_CONSOLIDATED with consolidated_to = *summary_id_out and
 * valid_until_us = effective_us (0 = now). */
xksm_status xksm_memory_consolidate(xksm *db, const xksm_id *src_ids, size_t n_src,
                                    const xksm_memory_in *summary_in, int64_t effective_us,
                                    xksm_id *summary_id_out);

typedef struct xksm_consolidate_opts {
    const char *ns;             /* NULL = all namespaces */
    float min_cos;              /* near-duplicate cosine threshold; 0 = 0.94f */
    double min_age_days;        /* only consolidate memories older than this; 0 = any age */
    double expire_working_days; /* >0: expire XKSM_CAT_WORKING older than this */
    size_t max_candidates;      /* cap memories scanned per call; 0 = 8192 */
    int dry_run;                /* 1 = report only, do not mutate store */
} xksm_consolidate_opts;

typedef struct xksm_consolidate_report {
    size_t scanned;             /* active memories inspected */
    size_t clusters;            /* near-duplicate clusters found */
    size_t consolidated;        /* redundant memories marked CONSOLIDATED */
    size_t expired;             /* stale working memories marked EXPIRED */
    double seconds;
} xksm_consolidate_report;

/* Model-free SIMD cosine auto-consolidation & working-memory expiration. */
xksm_status xksm_consolidate_auto(xksm *db, const xksm_consolidate_opts *opts,
                                  xksm_consolidate_report *report);

/* ---- explicit import --------------------------------------------------------------
 * Only what the caller names is read: one file or one buffer per call, never a
 * directory walk. The original bytes are stored unchanged in the source table as
 * evidence; each chunk becomes a memory pointing at its byte range. One transaction:
 * either the source and all its chunks are stored, or nothing is.
 * JSON, JSONL and CSV records are stored as text lines "path: value" (JSON paths like
 * a.b[2].c; CSV: header name); strings are unescaped, numbers and booleans kept as
 * written, null and empty values omitted; a record longer than 2 x chunk_target is split
 * like text, every piece pointing at the record's raw bytes. Any syntax error refuses the
 * whole import with its line and column. */

typedef enum xksm_format {
    XKSM_FMT_AUTO = 0,     /* from the extension: .md .markdown .json .jsonl .ndjson .csv;
                            * anything else = text */
    XKSM_FMT_TEXT = 1,
    XKSM_FMT_MARKDOWN = 2, /* headings start a new chunk */
    XKSM_FMT_JSON = 3,     /* top-level array: one memory per element, else one memory */
    XKSM_FMT_JSONL = 4,    /* one memory per non-blank line (one JSON value each) */
    XKSM_FMT_CSV = 5       /* RFC 4180, first row = header; one memory per data row */
} xksm_format;

typedef struct xksm_import_opts {
    const char *ns;          /* namespace; NULL = "default" */
    xksm_category category;  /* category of every chunk */
    xksm_format format;
    size_t chunk_target;     /* bytes; 0 = 1024. Paragraphs are packed up to this size */
    int64_t event_us;        /* when the content happened (every chunk); 0 = none */
    const char *header;      /* NULL, or text put before every chunk's memory text (not into
                              * the stored source), e.g. a time + role line; at most 1 KiB */
} xksm_import_opts;

typedef struct xksm_import_result {
    xksm_id source_id;
    size_t chunks;           /* chunks produced */
    size_t added;            /* new memories */
    size_t duplicates;       /* chunks already stored in the namespace */
} xksm_import_result;

#define XKSM_MAX_SOURCE ((size_t)0) /* 0 = unlimited on-disk source size */

/* Import one regular file. XKSM_EXISTS: an identical source (same SHA-256) is already
 * stored; result->source_id names it and nothing is written. */
xksm_status xksm_import_file(xksm *db, const char *path, const xksm_import_opts *opts,
                             xksm_import_result *result);

/* Same for bytes already in memory; uri is recorded as the source's name. */
xksm_status xksm_import_buffer(xksm *db, const char *uri, const void *data, size_t len,
                               const xksm_import_opts *opts, xksm_import_result *result);

/* Name and import time of a source. uri receives at most cap - 1 bytes, NUL-terminated. */
xksm_status xksm_source_info(xksm *db, xksm_id source, char *uri, size_t cap,
                             int64_t *imported_us);

/* ---- store key-value state ---------------------------------------------------------
 * Small settings and integration state kept in the store (table kv, schema 4). */
xksm_status xksm_kv_put(xksm *db, const char *key, const void *value, size_t len);
/* XKSM_ENOTFOUND if absent; *len receives the full length (value truncated to cap). */
xksm_status xksm_kv_get(xksm *db, const char *key, void *value, size_t cap, size_t *len);
/* Integer counter: adds delta (absent = 0) and returns the new value in *out. */
xksm_status xksm_kv_add(xksm *db, const char *key, int64_t delta, int64_t *out);
xksm_status xksm_kv_delete(xksm *db, const char *key);

/* ---- agent sessions per harness --------------------------------------------------------
 * Turns of an agent harness (Claude Code, omp, ...) are stored as sources with uri
 * xksm-turn://HARNESS/SESSION/ROLE/TIME_US and memories in the namespaces HARNESS
 * (dialogue) and HARNESS-trace (tool calls, results, thinking), so harnesses never mix.
 * The session table indexes them. */
typedef struct xksm_session_info {
    char *harness, *id, *cwd; /* cwd may be NULL */
    int64_t first_us, last_us;
    int64_t turns;
} xksm_session_info;

/* Record one turn of a session at event_us (creates the row on first use). */
xksm_status xksm_session_touch(xksm *db, const char *harness, const char *id, const char *cwd,
                               int64_t event_us);
/* Sessions of a harness (NULL = every harness), most recent first, at most limit (0 = all). */
xksm_status xksm_session_list(xksm *db, const char *harness, size_t limit,
                              xksm_session_info **out, size_t *count);
void xksm_session_list_free(xksm_session_info *list, size_t count);
/* Delete every memory and source of a session (secure delete) and its row; *deleted (may
 * be NULL) receives the number of memories removed. */
xksm_status xksm_session_forget(xksm *db, const char *harness, const char *id, size_t *deleted);
/* Memory ids of a session in time order (event time, then id); free with free(). */
xksm_status xksm_session_memories(xksm *db, const char *harness, const char *id,
                                  xksm_id **ids, size_t *count);

/* Per namespace: active memories and how many have a vector under model (NULL =
 * XKSM_SEMANTIC_MODEL). */
typedef struct xksm_ns_count {
    char *ns;
    int64_t memories, embedded;
} xksm_ns_count;
xksm_status xksm_ns_counts(xksm *db, const char *model, xksm_ns_count **out, size_t *count);
void xksm_ns_counts_free(xksm_ns_count *list, size_t count);

/* Active memories of a namespace (NULL = all), counted now in the store (other processes'
 * inserts included, unlike the per-handle cache counter); -1 on error. */
int64_t xksm_memory_count(xksm *db, const char *ns);

/* A value that changes whenever the store changed: a commit by this handle or by any other
 * connection or process since the previous call (PRAGMA data_version + this handle's change
 * count); compare successive values, the number itself has no meaning; -1 on error. Costs
 * one prepared statement, so a viewer can poll it several times a second. */
int64_t xksm_change_counter(xksm *db);

/* ---- readable session files ---------------------------------------------------------------
 * ROOT/<harness>/<YYYY-MM-DD_HHMMSS>_<session>/ holds session.md and one file per turn,
 * <YYYY-MM-DD_HH-MM-SS.mmm>_<role>_<sha8>.md, containing the stored turn (header line + text).
 * Local times; files 0600, folders 0700. The index stays authoritative for search; each path
 * written is recorded in the store, so forgetting a session (xksm_session_forget) removes
 * its files and folder. */
/* Write (or rewrite) the file of one agent-turn source; XKSM_EINVAL if it is not a turn. */
xksm_status xksm_mirror_turn(xksm *db, const char *root, xksm_id source);
/* Write (or rewrite) the plain-text .md file of one standalone memory (notes / CLI / MCP). */
xksm_status xksm_mirror_memory(xksm *db, const char *root, xksm_id mem_id);
/* Write the plain-text .md files of every agent turn and standalone memory that is active. */
xksm_status xksm_mirror_rebuild(xksm *db, const char *root, size_t *written);
/* Reconcile plain-text .md files under root <-> Artichoke store (bidirectional zero-loss sync). */
typedef struct xksm_md_sync_report {
    size_t md_files;
    uint64_t md_bytes;
    size_t ingested_from_md;
    size_t written_to_md;
    size_t skipped_existing;
    size_t errors;
    double seconds;
} xksm_md_sync_report;
xksm_status xksm_md_sync(xksm *db, const char *root, uint32_t build_trigger,
                         xksm_md_sync_report *rep);
/* After deleting a memory: when no active memory of its turn remains, remove the turn file
 * and the turn source. */
xksm_status xksm_mirror_prune(xksm *db, xksm_id source);

/* ---- integrity ---------------------------------------------------------------------------
 * Every memory carries the SHA-256 of its text (xksm_memory.checksum), every source the
 * SHA-256 of its body, every session file is the body of its source. */

/* SHA-256 (SHA-NI when the CPU has it, else the scalar reference). */
void xksm_sha256_digest(const void *data, size_t n, uint8_t out[32]);

/* The recorded SHA-256 and size of a source; XKSM_ENOTFOUND if it does not exist. */
xksm_status xksm_source_sha256(xksm *db, xksm_id source, uint8_t out[32], int64_t *bytes);

/* XKSM_OK when the file's bytes hash to sha, XKSM_ECORRUPT when they do not,
 * XKSM_ENOTFOUND when it cannot be read. */
xksm_status xksm_file_matches(const char *path, const uint8_t sha[32]);

typedef struct xksm_verify_report {
    size_t memories, memory_bad;             /* checksum != SHA-256(text) */
    size_t sources, source_bad;              /* sha256 != SHA-256(body) or bytes != length */
    size_t sources_without_body;             /* nothing stored to recompute from */
    size_t files, file_bad, file_missing;    /* session files: content or name differ, unreadable */
    xksm_id first_bad_memory, first_bad_source, first_bad_file_source; /* 0 = none */
    double seconds;
} xksm_verify_report;

/* Recompute every hash of the store in one read snapshot (writers keep running): memories,
 * sources, and the session files under root (NULL = the root recorded by the mirror, none
 * when nothing was mirrored). XKSM_OK means the check ran; the counts say what it found. */
xksm_status xksm_verify(xksm *db, const char *root, xksm_verify_report *out);

/* ---- live-safe backup & merge ------------------------------------------------------------ */
typedef struct xksm_backup_report {
    uint64_t bytes;        /* bytes written to the snapshot database */
    uint8_t sha256[32];    /* SHA-256 of the snapshot database */
    double seconds;
    uint8_t sha3_512[64];  /* SHA3-512 (FIPS 202) of the snapshot database */
} xksm_backup_report;

/* Write a live-safe, atomic, WAL-free snapshot of db to dest_path (via VACUUM INTO,
 * with sqlite3_backup fallback). dest_path must not already exist; created mode 0600. */
xksm_status xksm_backup(xksm *db, const char *dest_path, xksm_backup_report *report);

/* Merge active memories (and their sources, sessions, and vectors when compatible) from
 * src_path into db, deduplicating by (namespace, sha256). Idempotent: running twice adds
 * 0 memories on the second pass. added/skipped may be NULL. */
xksm_status xksm_merge_from(xksm *db, const char *src_path, size_t *added, size_t *skipped);

/* Active memory ids of a namespace (NULL = all), newest first (event time, else creation),
 * limit (0 = all) from offset; free with free(). */
xksm_status xksm_memory_ids(xksm *db, const char *ns, size_t offset, size_t limit, xksm_id **ids,
                            size_t *count);

/* ---- lexical retrieval (FTS5, BM25) -------------------------------------------------
 * Only active memories are searched (superseded, expired, archived and candidate ones are
 * never returned as current). User text is never interpreted as FTS5 syntax except in
 * XKSM_MATCH_RAW: each whitespace-separated term is quoted; a trailing '*' on a term makes
 * it a prefix search. Hits are ordered by BM25, ties by id, so results are deterministic. */

typedef enum xksm_match {
    XKSM_MATCH_ANY = 0, /* any term (OR), ranked by BM25: default */
    XKSM_MATCH_ALL = 1, /* every term (AND) */
    XKSM_MATCH_RAW = 2  /* the query is FTS5 syntax as written; errors -> XKSM_EINVAL */
} xksm_match;

typedef struct xksm_search_opts {
    const char *ns;          /* only this namespace; NULL = all */
    uint32_t categories;     /* bit (1 << category); 0 = all */
    xksm_match match;
    size_t limit;            /* 0 = 10 */
    int64_t as_of_us;        /* 0 = current active only; >0 = point-in-time validity */
} xksm_search_opts;

typedef struct xksm_search_hit {
    xksm_id id;
    double score;            /* -bm25: higher is better */
    char *snippet;           /* matched terms in [brackets]; owned by the result */
} xksm_search_hit;

typedef struct xksm_search_result {
    xksm_search_hit *hits;
    size_t count;
} xksm_search_result;

#define XKSM_MAX_QUERY 4096  /* bytes */
#define XKSM_MAX_TERMS 64

xksm_status xksm_search(xksm *db, const char *query, const xksm_search_opts *opts,
                        xksm_search_result *out);
void xksm_search_free(xksm_search_result *r);

/* ---- vectors ------------------------------------------------------------------------
 * Embeddings are produced by whatever the caller uses (a local model); the store keeps
 * one vector per (memory, model), unit-normalized, as f32 plus a square-lattice int8 code.
 * Search scans the codes on the worker pool, rescoring the best candidates exactly. */

typedef struct xksm_vector_opts {
    const char *ns;          /* only this namespace; NULL = all */
    uint32_t categories;     /* bit (1 << category); 0 = all */
    size_t limit;            /* 0 = 10 */
    size_t rerank;           /* lattice candidates rescored exactly; 0 = 100 */
    int64_t as_of_us;        /* 0 = current active only; >0 = point-in-time validity */
} xksm_vector_opts;

/* Store or replace the vector of a memory under a model name. XKSM_ENOTFOUND if the memory
 * does not exist; XKSM_EINVAL if dim differs from the model's existing vectors. */
xksm_status xksm_vector_put(xksm *db, xksm_id memory, const char *model, const float *v,
                            size_t dim);

/* Nearest active memories by cosine similarity (score in -1..1, exact). Hits carry no
 * snippet. A model with no vectors gives zero hits. */
xksm_status xksm_vector_search(xksm *db, const char *model, const float *q, size_t dim,
                               const xksm_vector_opts *opts, xksm_search_result *out);

/* Rebuild orthogonal-rotated Q4 (64 B/vec) + 1-bit binary (16 B/vec) acceleration slabs
 * from the canonical vectors.f16 slab (for D=128). Safe to call on existing stores. */
xksm_status xksm_vector_rebuild_quant(xksm *db);
int xksm_vector_has_quant(xksm *db);

/* ---- semantic model (no neural network) ---------------------------------------------
 * Built from the store's own active memories: co-occurrence (harmonic window, frequency
 * subsampling) -> PPMI with context distribution smoothing -> randomized truncated SVD ->
 * word vectors; a memory's vector is the SIF-weighted average of its word vectors with
 * the common component removed (Levy et al. 2015, Arora et al. 2017, Halko et al. 2011).
 * Vectors are stored under the model name XKSM_SEMANTIC_MODEL for xksm_vector_search and
 * xksm_hybrid_search; xksm_semantic_embed turns query text into the same space. */
#define XKSM_SEMANTIC_MODEL "xksm-semantic"

typedef struct xksm_semantic_opts {
    size_t dim;            /* 0 = 128 */
    size_t window;         /* 0 = 5 */
    uint32_t min_count;    /* 0 = 2 */
    double cds;            /* context distribution smoothing exponent; 0 = 0.75 */
    double shift;          /* PPMI shift k (PMI - log k); 0 = 1, no shift */
    double sub_t;          /* subsampling threshold; 0 = 1e-4 */
    double sif_a;          /* SIF weight a / (a + p(w)); 0 = 1e-3 */
    int power_iters;       /* 0 = 4 */
    int gpu;               /* 0 = CPU (default: AVX2/FMA when present), 1 = require an OpenCL
                            * GPU, 2 = OpenCL GPU when available, else CPU; -1 = CPU */
} xksm_semantic_opts;

typedef struct xksm_semantic_report {
    size_t memories, embedded, tokens, vocab;
    uint64_t pairs, nnz;
    double t_tokens, t_cooc, t_ppmi, t_svd, t_embed, t_store, t_total; /* seconds */
    int gpu_used;          /* 1 if the SVD ran on the GPU */
    char device[64];       /* GPU name when gpu_used */
} xksm_semantic_report;

xksm_status xksm_semantic_build(xksm *db, const xksm_semantic_opts *opts,
                                xksm_semantic_report *report);

/* Embed text with the stored model into out[dim]. XKSM_ENOTFOUND if no model is built;
 * XKSM_EINVAL if dim differs or the text has no known word. */
xksm_status xksm_semantic_embed(xksm *db, const char *text, size_t len, float *out, size_t dim);

/* Embed every active memory that has no XKSM_SEMANTIC_MODEL vector yet with the current
 * model (fold-in of new memories; words new to the model carry no signal until the next
 * build). *embedded (may be NULL) receives the count. XKSM_ENOTFOUND if no model. */
xksm_status xksm_semantic_update(xksm *db, size_t *embedded);

/* Number of memories the current model was built from; 0 if none. */
size_t xksm_semantic_built_memories(xksm *db);

/* Model dimension, 0 if no model is built. */
size_t xksm_semantic_dim(xksm *db);

/* ---- semantic port: model-made word relations, used without the model ----------------
 * A port file (tools/port_build) holds a static vector per word, computed once by an
 * embedding model, each tagged with a bucket (Unicode script, or code). Query expansion
 * relates a query word only to store words of the same bucket, and adds them with weight
 * alpha * cosine on the semantic side; typed words always count fully. */
typedef struct xksm_expand_opts {
    size_t k;          /* related words per query word; 0 = 5 */
    float min_cos;     /* minimum cosine; 0 = 0.6 */
    float alpha;       /* weight of a related word relative to a typed word; 0 = 0.5 */
    int unknown_only;  /* 0 (default): expand every content word; 1: only words the store
                        * does not contain (term precision kept, paraphrase recall lower) */
} xksm_expand_opts;

/* Load a port for this handle only. */
xksm_status xksm_semantic_port_load(xksm *db, const char *path);

/* Load a port and record its path in the store, so every later handle loads it on first
 * use (survives xksm_semantic_build). */
xksm_status xksm_semantic_port_set(xksm *db, const char *path);

/* The port path recorded in the store, NUL-terminated into buf (at most cap - 1 bytes);
 * returns its full length, 0 if none is recorded. */
size_t xksm_semantic_port_path(xksm *db, char *buf, size_t cap);

/* As xksm_semantic_embed, plus expansion through the loaded port. *expanded (may be NULL)
 * receives the number of related words added. */
xksm_status xksm_semantic_embed_expanded(xksm *db, const char *text, size_t len,
                                         const xksm_expand_opts *opts, float *out, size_t dim,
                                         size_t *expanded);


/* ---- hybrid retrieval: reciprocal rank fusion ----------------------------------------
 * Lexical and vector results fused by RRF: score = sum over lists of w / (k + rank),
 * rank counted from 1 (Cormack, Clarke, Buettcher 2009; k = 60 by default). Each hit
 * keeps its rank and score in each list, which is why it was retrieved. */

typedef struct xksm_hybrid_opts {
    const char *ns;          /* only this namespace; NULL = all */
    uint32_t categories;     /* bit (1 << category); 0 = all */
    xksm_match match;        /* lexical match mode */
    size_t limit;            /* fused hits; 0 = 10 */
    size_t depth;            /* hits taken from each list; 0 = 50 */
    double k;                /* RRF constant; 0 = 60 */
    double w_lexical, w_vector; /* list weights; both 0 = 1 and 1 */
    int64_t after_us;        /* 0 = no lower time bound (event_us/created_us >= after_us) */
    int64_t before_us;       /* 0 = no upper time bound (event_us/created_us <= before_us) */
    double recency_half_life_days; /* 0 = disabled; >0 gently boosts newer memories */
    int64_t as_of_us;        /* 0 = current active only; >0 = point-in-time "as of" query */
    uint64_t budget_us;      /* 0 = full hybrid; >0 = soft latency budget (Phase 12) */
} xksm_hybrid_opts;

typedef struct xksm_hybrid_hit {
    xksm_id id;
    double score;            /* fused */
    size_t lexical_rank;     /* 1-based; 0 = not in the lexical list */
    size_t vector_rank;      /* 1-based; 0 = not in the vector list */
    double lexical_score;    /* -bm25 when lexical_rank > 0 */
    double vector_score;     /* cosine when vector_rank > 0 */
    char *snippet;           /* from the lexical list, or NULL */
} xksm_hybrid_hit;

typedef struct xksm_hybrid_result {
    xksm_hybrid_hit *hits;
    size_t count;
} xksm_hybrid_result;

/* text or (model, q, dim) may be absent (NULL / 0), or its weight 0: the other list alone
 * is ranked. */
xksm_status xksm_hybrid_search(xksm *db, const char *text, const char *model, const float *q,
                               size_t dim, const xksm_hybrid_opts *opts,
                               xksm_hybrid_result *out);
void xksm_hybrid_free(xksm_hybrid_result *r);

/* Recall: the default retrieval setup (project decision 2026-11-06). Hybrid search: BM25
 * over the query as typed, fused by RRF with the lattice vector scan over
 * XKSM_SEMANTIC_MODEL, whose query vector expands every content word through the store's
 * semantic port (xksm_semantic_port_set; xo->unknown_only narrows it; without a port the
 * query vector is the plain model embedding). text is
 * NUL-terminated; xo, ho may be NULL (defaults). Free out with xksm_hybrid_free. */
xksm_status xksm_semantic_recall(xksm *db, const char *text, const xksm_expand_opts *xo,
                                 const xksm_hybrid_opts *ho, xksm_hybrid_result *out);

/* ---- Structured Multi-Order N-Gram & Dynamic Infini-Gram Recall (PTECA) ----------------- */
typedef enum xksm_ngram_mode {
    XKSM_NGRAM_MODE_BT = 0,   /* Structured recall from word bigrams + trigrams ONLY */
    XKSM_NGRAM_MODE_FULL = 1  /* Full PTECA: bi + tri + quad + dynamic Infini-gram fusion */
} xksm_ngram_mode;

typedef struct xksm_ngram_opts {
    xksm_ngram_mode mode;
    const char *ns;           /* optional namespace filter */
    const char *session;      /* optional session filter */
    const char *cwd;          /* optional CWD for task compatibility C(d) boost */
    size_t limit;             /* default 10 */
    double recency_days;      /* freshness decay half-life in days (default 30.0) */
    int bidirectional;        /* 1 = scan full token window bidirectionally (default 1) */
} xksm_ngram_opts;

typedef struct xksm_ngram_hit {
    xksm_id id;
    double score;             /* S'_i(d) = S_i(d) * F(d) * C(d) */
    double raw_ngram_score;   /* S_i(d) = sum(w_o * R_o(d)) */
    double freshness;         /* F(d) in (0, 1] */
    double compat;            /* C(d) >= 1.0 */
    uint32_t bi_hits;
    uint32_t tri_hits;
    uint32_t quad_hits;
    uint32_t infini_hits;
    uint32_t infini_max_len;  /* longest dynamic k_i-gram matched in this memory */
    uint32_t infini_occ;      /* corpus occurrences of longest match (lower = rarer) */
    uint32_t per_tok_embeds;  /* multi-order per-token F16 embeddings matched */
} xksm_ngram_hit;

typedef struct xksm_ngram_result {
    xksm_ngram_hit *hits;
    size_t count;
    uint64_t query_tokens;
    uint64_t per_tok_embeds_recalled;
    uint64_t total_bi_hits;
    uint64_t total_tri_hits;
    uint64_t total_quad_hits;
    uint64_t total_infini_hits;
    uint32_t max_infini_len;
    uint64_t tail_infini_hits;  /* query positions matched in the live tail tier */
} xksm_ngram_result;

xksm_status xksm_ngram_recall(xksm *db, const char *text, const xksm_ngram_opts *opts,
                              xksm_ngram_result *out);
void xksm_ngram_free(xksm_ngram_result *r);

/* ---- Real-time per-token augmentation of streamed (generated) text --------------------------
 * Feed generated text as it streams, in any chunking. A token is committed once a separator
 * follows it (the unstable trailing span is held until then), so any split of the same text
 * yields identical records. Each committed token gets: exact multi-order n-gram matches over
 * infini.idx + the live tail tier (bi/tri/quad occurrences, longest k-gram, memory ids), and
 * its F16 word vector folded into a running context vector by the fused SIMD context step
 * (AVX2+FMA3+F16C / SSE3+F16C / SSE3 / scalar), giving its cosine to the context and each
 * matched memory's cosine to the context. Matched memories accumulate as pending evidence for
 * the next request boundary; nothing is sent to a model from here. */
#define XKSM_TOKEN_TEXT 48
#define XKSM_TOKEN_MEMS 4

typedef struct xksm_token_aug {
    uint64_t pos;                        /* committed token index in this stream */
    uint32_t tok_id;                     /* art_infini_tok_id of the token */
    uint32_t text_len;
    char text[XKSM_TOKEN_TEXT];          /* lowercase token text, NUL-terminated, truncated */
    uint32_t matched_len;                /* longest k-gram ending here (0 = none, else 2..32) */
    uint32_t occurrences;                /* corpus occurrences of that k-gram */
    uint32_t bi_occ, tri_occ, quad_occ;  /* exact occurrences of the 2/3/4-gram ending here */
    uint32_t tail_len;                   /* longest match inside the live tail tier */
    uint32_t uni_occ;                    /* exact occurrences of the token itself (k = 1) */
    uint32_t inf_n;                      /* infini-gram effective n (1 + context length) */
    float inf_prob;                      /* infini-gram P(token | longest seen context) */
    uint32_t n_mems;
    int64_t mem_ids[XKSM_TOKEN_MEMS];    /* memories holding the longest k-gram */
    float mem_cos[XKSM_TOKEN_MEMS];      /* cosine of each memory vector to the context */
    float ctx_cos;                       /* cosine of the token vector to the prior context */
    uint32_t has_vec;                    /* 1 if the token is in vocab.f16 */
    uint64_t lookup_ns;                  /* wall time spent on this token */
} xksm_token_aug;

typedef struct xksm_stream_stats {
    uint64_t bytes, tokens, matched, with_vec, evidence;
    uint64_t ns_total, ns_max;
    const char *simd;                    /* kernel tier in use */
} xksm_stream_stats;

typedef struct xksm_stream xksm_stream;
typedef void (*xksm_token_cb)(void *ctx, const xksm_token_aug *tok);

xksm_status xksm_stream_open(xksm *db, xksm_stream **out);
/* Optional filter: memories for which keep() returns 0 are not reported; the token then reports
 * the longest of its n-grams (longest match, 4-, 3-, 2-gram) that has a kept memory. */
typedef int (*xksm_stream_keep_fn)(void *ctx, int64_t memory_id);
void xksm_stream_set_filter(xksm_stream *s, xksm_stream_keep_fn keep, void *ctx);
xksm_status xksm_stream_feed(xksm_stream *s, const char *bytes, size_t n, xksm_token_cb cb,
                             void *ctx);
xksm_status xksm_stream_finish(xksm_stream *s, xksm_token_cb cb, void *ctx);
/* pending evidence: distinct memory ids matched so far, strongest first (count returned) */
size_t xksm_stream_evidence(const xksm_stream *s, int64_t *ids, size_t cap);
void xksm_stream_get_stats(const xksm_stream *s, xksm_stream_stats *out);
void xksm_stream_close(xksm_stream *s);

/* ---- Tier-1 RAM record cache ------------------------------------------------------
 * Holds a percentage of the store's records, capacity = ceil(records * percent / 100),
 * percent 5..50 (default 25); filled on read, CLOCK eviction, evicted on delete. */
#define XKSM_CACHE_PCT_MIN 5
#define XKSM_CACHE_PCT_MAX 50
#define XKSM_CACHE_PCT_DEFAULT 25
#define XKSM_CACHE_MB_DEFAULT 256
#define XKSM_CACHE_BYTES_DEFAULT ((size_t)XKSM_CACHE_MB_DEFAULT << 20) /* 256 MiB host RAM buffer */
#define XKSM_CACHE_EXPANDED_MIN_MB 4096                                /* 4 GiB expanded min */
#define XKSM_CACHE_EXPANDED_MAX_MB 16384                               /* 16 GiB expanded max */
#define XKSM_L3_MB_MIN 1
#define XKSM_L3_MB_MAX 32
#define XKSM_L3_MB_DEFAULT 8
#define XKSM_L3_BYTES_DEFAULT ((size_t)XKSM_L3_MB_DEFAULT << 20)       /* 8 MiB strict L3 hot buffer */

typedef struct xksm_cache_info {
    int64_t records;     /* memories in the store */
    uint32_t capacity;   /* ceil(records * percent / 100) */
    uint32_t resident;   /* records currently cached */
    uint64_t hits, misses, evictions;
    size_t bytes;        /* RAM held by cached records */
    size_t byte_limit;   /* host RAM ceiling in bytes (default 256 MiB; 0 = unlimited) */
    int percent;         /* 5..50 */
} xksm_cache_info;

void xksm_cache_stats(const xksm *db, xksm_cache_info *out);

/* Cache size as a percentage of the records, clamped to 5..50. Returns the percentage
 * applied. Shrinking evicts immediately; growing lets later reads fill the cache. */
int xksm_cache_set_percent(xksm *db, int percent);

/* Optional RAM ceiling for the cache in bytes; 0 (the default) = none. With a ceiling the
 * cache holds min(percent of the records, what fits in the ceiling). */
void xksm_cache_set_byte_limit(xksm *db, size_t bytes);

/* ---- Post-Quantum Crypto & SHA3-512 (FIPS 202 / FIPS 203 / RFC 8439) ----------------
 * Zero-dependency client-side AEAD for encrypted local backups, GitHub backups, and disk
 * exports: ML-KEM-1024 (Category 5, ek=1568 B, dk=3168 B, ct=1568 B) + ChaCha20-Poly1305
 * (AVX2 8-block SIMD when available, constant-time scalar fallback) + SHA3-512 /
 * PBKDF2-HMAC-SHA3-512. */
#define XKSM_MLKEM1024_PK_BYTES 1568
#define XKSM_MLKEM1024_SK_BYTES 3168
#define XKSM_MLKEM1024_CT_BYTES 1568
#define XKSM_MLKEM1024_SS_BYTES 32

void xksm_sha3_512_digest(const void *data, size_t n, uint8_t out[64]);
xksm_status xksm_file_sha3_512(const char *path, uint8_t out[64]);
xksm_status xksm_file_matches_sha3_512(const char *path, const uint8_t sha3[64]);

xksm_status xksm_random_bytes(uint8_t *buf, size_t len);
xksm_status xksm_mlkem1024_keygen(uint8_t ek[1568], uint8_t dk[3168]);
xksm_status xksm_mlkem1024_encaps(const uint8_t ek[1568], uint8_t ct[1568], uint8_t ss[32]);
xksm_status xksm_mlkem1024_decaps(const uint8_t dk[3168], const uint8_t ct[1568], uint8_t ss[32]);

xksm_status xksm_encrypt_file_pq(const char *src_path, const char *dst_path,
                                 const uint8_t ek[1568]);
xksm_status xksm_decrypt_file_pq(const char *src_path, const char *dst_path,
                                 const uint8_t dk[3168]);
xksm_status xksm_encrypt_file(const char *src_path, const char *dst_path, const uint8_t *secret,
                              size_t secret_len, int is_raw_key);
xksm_status xksm_decrypt_file(const char *src_path, const char *dst_path, const uint8_t *secret,
                              size_t secret_len, int is_raw_key);
int xksm_file_is_encrypted(const char *path);
/* -1 = not encrypted, 0 = ML-KEM-1024+ChaCha20-Poly1305, 1 = PBKDF2-SHA3-512+ChaCha20-Poly1305, 2 = raw key */
int xksm_file_enc_mode(const char *path);

/* ---- Persistent Configuration (~/.config/xks-memory/config.ini) -------------------------- */
typedef struct xksm_config {
    int turn_recall_min;         /* 1..20, default 1 */
    int turn_recall_max;         /* 1..32, default 8 */
    int turn_recall_k;           /* 0 = dynamic, >0 = fixed K */
    int turn_recall_budget;      /* 400..32000, default 4096 */
    double turn_recall_floor;    /* default 0.0500 */
    int turn_recall_cooldown;    /* 0..50, default 0 */
    double mmr_max_cos;          /* 0.0..1.0, default 0.95 */
    double recency_days;         /* 0.0..3650.0, default 30.0 */
    char cross_harness[16];      /* "off", "project", "all" */
    int recall_code;             /* 1 = recall relevant code + verbal turns (default), 0 = verbal only */
    int threads;                 /* 0 = auto-scale (up to 64 cores), 1..128 explicit */
    int embed_threads;           /* 0 = auto-scale (up to 128 threads), 1..128 explicit */
    int cache_percent;           /* 5..50, default 25 */
    int auto_rebuild_threshold;  /* 50..50000, default 250 */
    char github_repo[256];       /* optional OWNER/REPO */
    char backup_schedule[32];    /* "off", "hourly", "daily", "weekly" */
    int cache_mb;                /* host RAM memory buffer in MiB (0 = unlimited, default 256) */
    int l3_buffer_mb;            /* strict L3 cache hot vector buffer in MiB (1..32, default 8) */
    char ngram_residency[16];    /* F16 n-gram table residency: "disk" (default) or "ram" */
} xksm_config;

/* Auto-detect host CPU core/thread topology (scales cleanly up to 64 cores / 128 threads). */
void xksm_auto_threads(int *recall_out, int *embed_out);
void xksm_config_defaults(xksm_config *cfg);
xksm_status xksm_config_path(char *buf, size_t cap);
xksm_status xksm_config_load(xksm_config *cfg);
xksm_status xksm_config_load_file(xksm_config *cfg);
xksm_status xksm_config_save(const xksm_config *cfg);

/* ---- Artichoke Engine Telemetry & Index Control ------------------------------------------ */
typedef struct xksm_engine_info {
    uint64_t generation;
    uint64_t memories_active;
    uint64_t memories_slots;
    uint64_t sources_count;
    uint64_t vec_count;
    uint32_t vec_dim;
    uint32_t vec_stride_u16;
    uint64_t vec_slab_bytes;
    uint64_t meta_hot_bytes;
    uint64_t text_slab_bytes;
    uint64_t vocab_words;
    uint64_t vocab_bytes;
    uint64_t lex_bytes;
    uint64_t lex_indexed_slots;
    uint64_t lex_tail_slots;
    uint64_t total_disk_bytes;
    char engine[32];
    char simd[32];
} xksm_engine_info;

xksm_status xksm_engine_stats(xksm *db, xksm_engine_info *out);
xksm_status xksm_lex_rebuild(xksm *db);

/* Strict L3 hot-buffer ceiling (default 8 MiB) & F16 n-gram residency ("ram" | "disk", always F16) */
size_t xksm_set_l3_budget(xksm *db, size_t bytes);
size_t xksm_get_l3_budget(const xksm *db);
xksm_status xksm_ngram_set_residency(xksm *db, const char *mode);
const char *xksm_ngram_get_residency(const xksm *db);

/* ---- Real-Time Cross-Process Telemetry & Hook Injection Monitor (telemetry.bin) ---------- */
#define XKSM_HOOK_RING_CAP 64u
#define XKSM_TELEMETRY_HIST 32u

typedef struct xksm_telemetry {
    /* Tiered memory hierarchy: 8 MiB L3 | 256 MiB Host RAM | Unlimited Disk */
    uint64_t l3_budget_bytes;
    uint64_t l3_hot_q4_bytes;
    uint64_t l3_hot_slots;
    uint64_t cold_stream_q4_bytes;
    uint64_t ram_limit_bytes;
    uint64_t ram_cache_bytes;
    uint64_t ram_ngram_bytes;
    uint64_t disk_total_bytes;
    /* Vectorized semantic KV slabs & live scan counters */
    uint64_t vec_f16_bytes;
    uint64_t vec_q4_bytes;
    uint64_t vec_q4n_bytes;
    uint64_t vec_bin_bytes;
    uint64_t scans_f16;
    uint64_t scans_q4;
    uint64_t scans_bin;
    uint64_t q4_rescores;
    uint64_t last_scan_us;
    uint32_t last_scan_mode;     /* 0 = F16, 1 = Q4->F16, 2 = Bin->Q4->F16 */
    uint32_t quant_ready;
    /* Context-enhancing F16 n-grams (never Q4) */
    uint64_t vocab_unigrams;
    uint64_t vocab_bigrams;
    uint64_t vocab_bytes;
    uint64_t ngram_buckets;
    uint64_t ngram_bytes;
    uint64_t ngram_trained_words;
    uint32_t ngram_in_ram;       /* 1 = pinned F16 in host RAM, 0 = on-disk mmap F16 */
    uint32_t ngram_precision_bits; /* always 16 (IEEE-754 F16) */
    uint64_t ngram_embed_calls;
    uint64_t ngram_word_hits;
    uint64_t ngram_oov_hits;
    uint64_t ngram_bigram_hits;
    uint64_t ngram_queries_enhanced;
    uint64_t last_embed_us;
    /* Hook injection ring summary + latency sparkline history */
    uint64_t hook_inject_total;
    uint32_t hook_ring_count;
    uint32_t hook_ring_cap;
    uint32_t recent_scan_us[XKSM_TELEMETRY_HIST];
    uint32_t recent_hook_us[XKSM_TELEMETRY_HIST];
    /* Live performance, throughput, I/O data rates & recall statistics */
    uint64_t bytes_read_total;
    uint64_t bytes_written_total;
    uint64_t vec_slots_scanned_total;
    uint64_t vec_scan_us_total;
    uint64_t last_scan_slots;
    uint64_t tokens_embedded_total;
    uint64_t embed_us_total;
    uint64_t recalls_total;
    uint64_t recalls_injected;
    uint64_t recall_hits_verbal;
    uint64_t recall_hits_code;
    uint64_t recall_mmr_drops;
    uint64_t recall_gate_drops;
    uint64_t recall_chars_total;
    uint64_t recall_us_total;
    uint64_t last_recall_us;
    uint32_t recent_recall_us[XKSM_TELEMETRY_HIST];
    /* Plain-text .md sync & live DB build monitor */
    uint64_t md_files_total;
    uint64_t md_bytes_total;
    uint64_t md_synced_total;
    uint64_t md_dirty_count;
    int64_t md_last_sync_us;
    uint32_t build_state;    /* 0=IDLE, 1=RUNNING, 2=OK, 3=ERROR */
    uint32_t build_phase;    /* 0=idle, 1=scan_md, 2=reconcile, 3=semantic, 4=q4, 5=lex, 6=warm */
    uint32_t build_trigger;  /* 0=manual, 1=login, 2=sync */
    uint32_t build_pad;
    uint64_t build_done;
    uint64_t build_total;
    int64_t build_started_us;
    uint64_t build_last_ms;
    uint64_t build_rate_ops_s;
    uint64_t build_rate_kib_s;
    /* Exact database, vocabulary, bigram, and dynamic F16 n-gram token counts */
    uint64_t db_tokens_total;
    uint64_t vocab_tokens_total;
    uint64_t bigram_tokens_total;
    uint64_t ngram_active_buckets;
    uint64_t ngram_tokens_total;
    uint64_t ngram_base_bytes;
    /* Multi-order F16 word n-grams (mgrams.f16), dynamic Infini-gram (infini.idx) & PTECA */
    uint64_t mgram_bigrams;
    uint64_t mgram_trigrams;
    uint64_t mgram_quadgrams;
    uint64_t mgram_bytes;
    uint64_t trigram_tokens_total;
    uint64_t quadgram_tokens_total;
    uint64_t infini_tokens_indexed;
    uint64_t infini_docs_indexed;
    uint64_t infini_bytes;
    uint64_t infini_queries_total;
    uint64_t infini_max_match_len;
    uint64_t pteca_tokens_ingested;
    uint64_t pteca_tokens_generated;
    uint64_t pteca_per_tok_embeds_injected;
    uint64_t pteca_per_tok_embeds_recalled;
    uint64_t pteca_bi_hits;
    uint64_t pteca_tri_hits;
    uint64_t pteca_quad_hits;
    uint64_t pteca_infini_hits;
    /* KV-cache-safe append-only per-token augmentation counters */
    uint64_t pteca_kv_prefix_preserved;
    uint64_t pteca_kv_delta_skips;
    /* Live Infini-gram tail tier (memories newer than infini.idx) */
    uint64_t infini_tail_docs;
    uint64_t infini_tail_tokens;
    uint64_t infini_tail_builds;
    uint64_t infini_tail_build_us;
    uint64_t infini_tail_hits;
    /* Append-only context ledger: request k is a prefix of request k+1 */
    uint64_t pteca_kv_prefix_breaks;
    uint64_t pteca_kv_ledger_reused;
    uint64_t pteca_kv_ledger_new;
    uint64_t pteca_kv_ledger_bytes;
    /* Closed-loop optimization & PTECA output-stream recurrence telemetry */
    uint64_t opt_compress_calls;
    uint64_t opt_compress_orig_tokens;
    uint64_t opt_compress_kept_tokens;
    uint64_t opt_compress_protected_tokens;
    uint64_t opt_obs_calls;
    uint64_t opt_obs_orig_bytes;
    uint64_t opt_obs_condensed_bytes;
    uint64_t opt_prefetch_staged;
    uint64_t opt_prefetch_promoted;
    uint64_t opt_prefetch_discarded;
    uint64_t opt_budget_low;
    uint64_t opt_budget_med;
    uint64_t opt_budget_high;
    uint64_t opt_budget_reuse_hits;
    uint64_t opt_rec_continue;
    uint64_t opt_rec_warn;
    uint64_t opt_rec_reassess;
    uint64_t opt_rec_intervene;
    uint64_t opt_rec_longest_repeat;
    uint64_t opt_rec_tool_loops;
    uint64_t opt_rec_disproven_hits;
} xksm_telemetry;

typedef struct xksm_hook_event {
    uint64_t seq;
    int64_t timestamp_us;
    uint32_t latency_us;
    uint32_t memories_injected;
    uint32_t chars_injected;
    uint32_t ngram_hits;
    uint32_t bigram_hits;
    uint32_t oov_hits;
    uint32_t scan_mode;          /* 0 = F16, 1 = Q4->F16, 2 = Bin->Q4->F16 */
    uint32_t payload_len;
    uint32_t trigram_hits;
    uint32_t quadgram_hits;
    uint32_t infini_hits;
    uint32_t infini_max_len;
    uint32_t per_tok_injected;
    uint32_t per_tok_recalled;
    uint32_t kv_delta_skips;
    uint32_t block_len;          /* v4: full injected block byte length (before payload cap) */
    uint32_t block_tokens;       /* v4: estimated tokens in injected block */
    uint32_t phase;              /* v4: 0=other 1=prompt 2=pre-tool 3=post-tool 4=pre-turn 5=post-gen */
    uint8_t block_sha256[32];    /* v4: SHA-256 of full injected block */
    char harness[24];
    char event[32];
    char session[64];
    char query[256];
    char payload[1552];
} xksm_hook_event;

xksm_status xksm_telemetry_get(xksm *db, xksm_telemetry *out);
xksm_status xksm_hook_event_record(xksm *db, const xksm_hook_event *ev);
xksm_status xksm_hook_events_read(xksm *db, xksm_hook_event *out, size_t cap, size_t *count_out);
void xksm_telemetry_record_recall(xksm *db, uint64_t recall_us, uint64_t verbal_hits,
                                  uint64_t code_hits, uint64_t mmr_drops, uint64_t gate_drops,
                                  uint64_t chars_injected);
void xksm_telemetry_record_pteca(xksm *db, uint64_t tok_ingested, uint64_t tok_generated,
                                 uint64_t embeds_injected, uint64_t embeds_recalled,
                                 uint64_t bi_hits, uint64_t tri_hits, uint64_t quad_hits,
                                 uint64_t infini_hits, uint64_t infini_queries,
                                 uint64_t infini_max_len);
void xksm_telemetry_record_kv_cache(xksm *db, uint64_t prefix_preserved, uint64_t delta_skips);
/* Append-only context ledger report from a harness: requests whose message list extended
 * the previous one (preserved), requests that broke it, injections re-sent unchanged, new
 * injections, and bytes re-sent from the ledger. */
void xksm_telemetry_record_kv_ledger(xksm *db, uint64_t prefix_ok, uint64_t prefix_breaks,
                                     uint64_t reused, uint64_t fresh, uint64_t bytes);
void xksm_telemetry_record_io(xksm *db, uint64_t bytes_read, uint64_t bytes_written);
void xksm_telemetry_update_md_sync(xksm *db, uint64_t md_files, uint64_t md_bytes,
                                   uint64_t md_synced, uint64_t md_dirty, int64_t sync_us);
void xksm_telemetry_update_build(xksm *db, uint32_t state, uint32_t phase, uint32_t trigger,
                                 uint64_t done, uint64_t total, int64_t started_us,
                                 uint64_t last_ms, uint64_t rate_ops_s, uint64_t rate_kib_s);
xksm_status xksm_warm_ram(xksm *db, size_t *loaded_records, size_t *loaded_bytes);

/* ---- Phase 12: Adaptive Cost Scheduler & Retrieval Controller -----------------------
 * Continuously measures real per-stage latency (EWMA microseconds) across Artichoke's
 * lexical index, tail scan, semantic port expansion, serial/parallel F16 SIMD scans,
 * RRF fusion, and Tier-1 RAM cache, choosing serial vs parallel worker dispatch and
 * optional stage skipping on live hardware measurements. */
typedef enum xksm_stage_id {
    XKSM_STAGE_LEX_INDEX = 0,
    XKSM_STAGE_LEX_TAIL = 1,
    XKSM_STAGE_PORT_EXPAND = 2,
    XKSM_STAGE_VEC_SERIAL = 3,
    XKSM_STAGE_VEC_PARALLEL = 4,
    XKSM_STAGE_RRF_FUSE = 5,
    XKSM_STAGE_CACHE_GET = 6,
    XKSM_STAGE_COUNT = 7
} xksm_stage_id;

/* Plan flags bitmask reported in xksm_sched_stats.last_plan_flags */
#define XKSM_PLAN_USED_PARALLEL_VEC  (1u << 0)
#define XKSM_PLAN_USED_CONCURRENT    (1u << 1)
#define XKSM_PLAN_SKIPPED_PORT       (1u << 2)
#define XKSM_PLAN_SKIPPED_VEC_BUDGET (1u << 3)
#define XKSM_PLAN_CODE_IDENT_QUERY   (1u << 4)
#define XKSM_PLAN_RECOMMEND_LEX      (1u << 5)

typedef struct xksm_stage_metrics {
    const char *name;
    uint64_t calls;
    uint64_t skips;
    uint64_t items;          /* total slots/hits processed */
    double total_us;
    double ewma_us;          /* exponentially weighted moving average (us) */
    double last_us;
} xksm_stage_metrics;

typedef struct xksm_sched_stats {
    xksm_stage_metrics stages[XKSM_STAGE_COUNT];
    uint64_t serial_vec_crossover_slots; /* measured serial->parallel F16 crossover N* */
    uint32_t recommended_vec_threads;    /* optimal worker threads for current store */
    uint32_t configured_vec_threads;
    uint64_t lex_tail_slots;
    int recommend_lex_rebuild;           /* 1 if tail scan cost justifies art_lex_rebuild */
    double cache_hit_rate;               /* 0.0..1.0 from Tier-1 RAM cache */
    int recommended_cache_percent;       /* 5..50 */
    uint32_t last_plan_flags;
    double last_query_us;
    int calibrated;                      /* 1 if hardware crossover was measured */
} xksm_sched_stats;

xksm_status xksm_sched_get_stats(const xksm *db, xksm_sched_stats *out);
void xksm_sched_reset(xksm *db);
xksm_status xksm_sched_calibrate(xksm *db, xksm_sched_stats *out);

/* ---- Closed-Loop Input/Output Token Optimization & PTECA Recurrence Engine --------------
 * Turns XKSM's historical traces, tool outputs, F16 embeddings, Infini-gram probabilities,
 * and optional BF16 d1 model into real-time input/output optimization signals:
 *   1. Statistical query-conditioned prompt compression (LLMLingua-2 style retention mask):
 *      U(t_i) = alpha*R_i + beta*N_i + gamma*I_i + delta*C_i - lambda*D_i,
 *      with I_i = -log2 P_infini(t_i | t_<i) and hard protection for constraints/negation.
 *   2. Tool-output observation masking (JetBrains/ACON): retains lossless raw output in
 *      Artichoke (mem_XXXXXX) while emitting compact structured error/status digest.
 *   3. Predictive demand-paged prefetch cache: speculative local RAM staging with selective
 *      transmission gate (promote vs discard at supported request boundaries).
 *   4. Adaptive reasoning-budget classification + historical reasoning reuse:
 *      B*(q) = min_b { b : P_hat(success | q, b) >= tau } over {512, 2048, 8192}.
 *   5. PTECA observable output-stream recurrence & loop detection (5 corroborating signals,
 *      safety-gated: INTERVENE requires task-completion evidence or validated recovery path). */

typedef struct xksm_compress_opts {
    double target_ratio;     /* target kept fraction in (0.10..1.0], 0 = default 0.45 (~2.2x) */
    double alpha_rel;        /* R_i weight (0 = default 0.30) */
    double beta_nov;         /* N_i weight (0 = default 0.20) */
    double gamma_info;       /* I_i = -log2 P_infini weight (0 = default 0.25) */
    double delta_const;      /* C_i constraint protection weight (0 = default 0.35) */
    double lambda_dup;       /* D_i contextual redundancy penalty (0 = default 0.35) */
    const char *active_ctx;  /* optional already-present context text for exact/semantic dedup */
    size_t active_ctx_len;
} xksm_compress_opts;

typedef struct xksm_compress_result {
    char *text;              /* heap-allocated compressed outbound context; free via xksm_compress_free */
    size_t text_len;
    size_t orig_tokens;
    size_t kept_tokens;
    size_t protected_tokens;
    size_t redundant_dropped;
    double compression_ratio;/* orig_tokens / max(kept_tokens, 1) */
    double mean_surprisal;   /* mean -log2 P_infini(t_i | t_<i) in bits */
} xksm_compress_result;

xksm_status xksm_compress_context(xksm *db, const char *query, const char *candidate,
                                  size_t candidate_len, const xksm_compress_opts *opts,
                                  xksm_compress_result *out);
void xksm_compress_free(xksm_compress_result *r);

typedef struct xksm_condense_opts {
    const char *tool_name;   /* e.g. "bash", "cargo", "cmake", "compiler" */
    const char *ns;          /* namespace for lossless Artichoke storage (NULL = "observations") */
    int exit_code;           /* command exit code (-1 if unknown) */
    int store_full;          /* 1 = store full raw output in Artichoke and embed mem_XXXXXX handle */
    size_t max_chars;        /* compact digest cap (0 = default 600 chars) */
} xksm_condense_opts;

typedef struct xksm_condense_result {
    char *digest;            /* compact structured observation; free via xksm_condense_free */
    size_t digest_len;
    xksm_id full_mem_id;     /* permanent Artichoke memory ID holding lossless original (0 if not stored) */
    size_t orig_bytes;
    size_t orig_tokens;
    size_t condensed_tokens;
    uint32_t unique_errors;
    uint32_t unique_warnings;
    double reduction_pct;    /* 0..100 % token reduction */
} xksm_condense_result;

xksm_status xksm_condense_observation(xksm *db, const char *raw_output, size_t raw_len,
                                      const xksm_condense_opts *opts, xksm_condense_result *out);
void xksm_condense_free(xksm_condense_result *r);

typedef enum xksm_budget_tier {
    XKSM_BUDGET_LOW = 0,     /* 512 tokens: known procedure / verified prior solution */
    XKSM_BUDGET_MEDIUM = 1,  /* 2048 tokens: partial evidence */
    XKSM_BUDGET_HIGH = 2     /* 8192 tokens: novel problem / escalated retry */
} xksm_budget_tier;

typedef struct xksm_budget_opts {
    double tau;              /* calibrated success probability threshold (0 = default 0.80) */
    uint32_t prior_retries;  /* >0 triggers escalation if prior lower budget failed */
    const char *ns;          /* optional namespace scope for historical solution lookup */
    const char *d1_model;    /* optional BF16 d1 GGUF path; NULL = model-free statistical estimator */
    int d1_threads;          /* threads for optional d1 forward (0 = auto) */
    int skip_recall;         /* 1 = reuse hint_reuse_id/cos from caller without extra hybrid scan */
    int no_env_d1;           /* 1 = ignore XKSM_D1_MODEL env var (force sub-ms statistical path) */
    xksm_id hint_reuse_id;   /* caller-supplied top hit id when skip_recall != 0 */
    double hint_reuse_cos;   /* caller-supplied top hit cosine when skip_recall != 0 */
} xksm_budget_opts;

typedef struct xksm_budget_result {
    xksm_budget_tier tier;
    uint32_t token_budget;   /* 512, 2048, or 8192 */
    double p_success[3];     /* calibrated P_hat(success | q, b) for LOW, MEDIUM, HIGH */
    double complexity_score; /* 0..1 estimated task complexity */
    double mean_surprisal;   /* mean Infini-gram bits on query */
    xksm_id reuse_mem_id;    /* >0 when a verified prior solution can be reused directly */
    double reuse_cos;        /* cosine similarity to prior solution */
    int used_d1;             /* 1 if BF16 d1_decide_choice contributed to posterior */
    int escalated;           /* 1 if escalated due to prior_retries > 0 */
    char reason[160];
} xksm_budget_result;

xksm_status xksm_estimate_budget(xksm *db, const char *query, const xksm_budget_opts *opts,
                                 xksm_budget_result *out);
xksm_status xksm_opt_record_outcome(xksm *db, xksm_budget_tier tier, int success,
                                    uint32_t tokens_used, xksm_id solution_mem_id);

/* PTECA Observable Output-Stream Recurrence & Loop Detector + Predictive Prefetch */
typedef enum xksm_recurrence_verdict {
    XKSM_REC_CONTINUE = 0,   /* novel useful information */
    XKSM_REC_WARN = 1,       /* early recurrence signal (advisory only) */
    XKSM_REC_REASSESS = 2,   /* sustained redundancy (recommend steer; no unvalidated stop) */
    XKSM_REC_INTERVENE = 3   /* safety-gated control action (ONLY with completion or recovery proof) */
} xksm_recurrence_verdict;

typedef struct xksm_recurrence_report {
    xksm_recurrence_verdict verdict;
    uint32_t signals_fired;         /* count of corroborating signals active (0..5) */
    uint32_t longest_repeat_len;    /* Signal 1: longest repeated contiguous token span in stream */
    float span_sem_sim;             /* Signal 2: max cosine similarity across consecutive output spans */
    uint32_t repeated_tool_calls;   /* Signal 3: repeated identical tool call with unchanged env state */
    uint32_t disproven_hits;        /* Signal 4: re-proposed previously failed/disproven hypothesis */
    uint32_t stagnant_spans;        /* Signal 5: consecutive spans with no new task-state transition */
    int safety_gate_blocked;        /* 1 if sustained loop capped at REASSESS lacking completion/recovery */
    char action[96];                /* recommended control: continue / advisory / steer / finish / restart */
    char visibility_note[128];      /* explicit boundary: observable API stream only */
} xksm_recurrence_report;

typedef struct xksm_prefetch_item {
    xksm_id mem_id;
    float score;
    uint32_t hits;
    int promoted;                   /* 1 = transmitted at boundary, 0 = discarded locally */
} xksm_prefetch_item;

/* Predictive local RAM prefetch + selective boundary transmission on an open xksm_stream */
size_t xksm_stream_prefetch_stage(xksm_stream *s);
size_t xksm_stream_prefetch_commit(xksm_stream *s, float min_score, const xksm_id *already_sent,
                                   size_t n_sent, xksm_prefetch_item *out, size_t cap);

/* Record tool calls (env_state_hash = hash of exit code + cwd/files digest) & failed hypotheses */
void xksm_stream_record_tool_call(xksm_stream *s, const char *tool_name, const char *args,
                                  uint64_t env_state_hash);
void xksm_stream_record_failed_attempt(xksm_stream *s, const char *hypothesis_text, size_t len);
void xksm_stream_check_recurrence(xksm_stream *s, int has_completion_evidence,
                                  int has_validated_recovery, xksm_recurrence_report *out);

/* One-shot analysis of an observable output stream buffer */
xksm_status xksm_analyze_recurrence(xksm *db, const char *stream_text, size_t len,
                                    const char *failed_attempt, int has_completion_evidence,
                                    int has_validated_recovery, xksm_recurrence_report *out);

#ifdef __cplusplus
}
#endif
#endif /* XKSM_H */

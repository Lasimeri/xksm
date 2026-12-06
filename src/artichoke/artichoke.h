/* artichoke.h: Artichoke on-disk vectorized semantic database engine.
 * Zero-SQLite, crash-safe, mmap-backed layered storage:
 *   super.0 / super.1 : double-buffered 4 KiB MVCC root superblocks (SHA3-512 authenticated)
 *   lock              : cross-process writer flock file (readers are lock-free MVCC)
 *   meta_hot.idx      : 64-byte dense per-memory hot filter/locator array (1 cache line/row)
 *   meta_ext.idx      : 16-byte cold per-memory source byte-range array (source_off, source_len)
 *   hashes.idx        : 96-byte per-memory cryptographic digests (sha256[32] || sha3_512[64])
 *   vectors.f16       : 64-byte cache-line-aligned dense IEEE-754 F16 vector slab (model 0)
 *   vec_<id>.f16      : additional named model F16 vector slabs + presence bitmaps
 *   text.slab         : append-only UTF-8 memory texts (zero-wiped on secure-delete)
 *   sources.idx/.slab : append-only source metadata + raw evidence bodies
 *   source_meta.slab  : append-only NUL-terminated source kind & URI strings
 *   ns.tbl            : interned namespace table (ns_id -> string)
 *   models.tbl        : registered vector model table (model 0 = XKSM_SEMANTIC_MODEL)
 *   vocab.f16         : zero-copy mmap open-addressed F16 word-vector hash table + meta + PC1
 *   lex.inv           : native on-disk Okapi BM25 inverted index (delta-varint postings)
 *   sessions.idx      : agent harness session registry
 *   kv.bin            : store key-value map
 *   events.log        : append-only memory event log */
#ifndef ARTICHOKE_H
#define ARTICHOKE_H

#include "xksm.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct xksm_pool;

#define ART_MAGIC "ARTICHO1"
#define ART_MAGIC_LEN 8
#define ART_FORMAT_VERSION 1u
#define ART_VEC_STRIDE_ALIGN 32u /* 32 x uint16_t = 64-byte cache line alignment */
#define ART_MAX_MODELS 64u

/* On-disk hot per-memory record (exact 64 bytes = 1 cache line) */
typedef struct art_meta_hot {
    int64_t id;          /* 1-based monotonic memory id (0 = unused/deleted slot) */
    uint32_t ns_id;      /* interned namespace id */
    uint8_t category;    /* xksm_category */
    uint8_t state;       /* xksm_state (0 when deleted) */
    uint8_t pinned;      /* 0 or 1 */
    uint8_t has_vec;     /* 1 if vectors.f16 (model 0) row at slot is populated */
    uint64_t text_off;   /* byte offset in text.slab */
    uint32_t text_len;   /* byte length in text.slab */
    float importance;    /* [0..1] */
    int64_t created_us;  /* UTC unix microseconds */
    int64_t modified_us; /* UTC unix microseconds */
    int64_t event_us;    /* XKSM_TIME_NONE when absent */
    int64_t source_id;   /* 0 = none */
} art_meta_hot;

_Static_assert(sizeof(art_meta_hot) == 64, "art_meta_hot must be exactly 64 bytes (1 cache line)");

/* Cold per-memory extension (exact 16 bytes, indexed by slot = id - 1) */
typedef struct art_meta_ext {
    int64_t source_off;
    int64_t source_len;
} art_meta_ext;

_Static_assert(sizeof(art_meta_ext) == 16, "art_meta_ext must be 16 bytes");

/* On-disk cryptographic digest record per memory slot (96 bytes) */
typedef struct art_mem_hashes {
    uint8_t sha256[32];
    uint8_t sha3_512[64];
} art_mem_hashes;

_Static_assert(sizeof(art_mem_hashes) == 96, "art_mem_hashes must be 96 bytes");

/* On-disk source record (152 bytes) */
typedef struct art_source_rec {
    int64_t id;          /* 1-based source id (0 = deleted) */
    uint64_t body_off;   /* byte offset in sources.slab (UINT64_MAX = NULL body) */
    uint64_t body_len;   /* recorded bytes (even when body is NULL) */
    int64_t imported_us; /* UTC unix microseconds */
    uint32_t uri_off;    /* offset in source_meta.slab */
    uint32_t uri_len;
    uint32_t kind_off;   /* offset in source_meta.slab */
    uint32_t kind_len;
    uint8_t sha256[32];
    uint8_t sha3_512[64];
    uint32_t flags;      /* bit 0 = has_body */
    uint32_t pad;
} art_source_rec;

/* On-disk temporal validity & lineage record (exact 32 bytes, 2 per cache line,
 * optional mmap slab lineage.idx indexed by slot = id - 1). */
typedef struct art_lineage_rec {
    int64_t valid_from_us;   /* 0 = fall back to event_us / created_us */
    int64_t valid_until_us;  /* 0 = open validity interval [valid_from, +inf) */
    int64_t superseded_by;   /* 0 = current; >0 = newer replacement memory id */
    int64_t consolidated_to; /* 0 = standalone; >0 = consolidated summary memory id */
} art_lineage_rec;

_Static_assert(sizeof(art_lineage_rec) == 32, "art_lineage_rec must be exactly 32 bytes");

typedef struct art_db art_db;

/* Open or create an Artichoke database directory (mode 0700, files 0600).
 * Supports ":memory:" (ephemeral private temp store cleaned on art_close).
 * read_only != 0 opens lock-free MVCC read-only snapshot. */
xksm_status art_open(const char *dir_path, int read_only, art_db **out);
void art_close(art_db *db);
const char *art_errmsg(const art_db *db);
const char *art_path(const art_db *db);
int art_schema_version(const art_db *db);
uint64_t art_generation(const art_db *db);
int64_t art_change_counter(art_db *db);

/* Transaction batching (nested safe; outermost commit flushes & flips SHA3-512 superblock). */
xksm_status art_begin(art_db *db);
xksm_status art_commit(art_db *db);
void art_rollback(art_db *db);

/* Refresh read view if another process advanced the on-disk superblock generation. */
xksm_status art_refresh(art_db *db);

/* Namespace interning */
uint32_t art_ns_intern(art_db *db, const char *ns);
const char *art_ns_name(const art_db *db, uint32_t ns_id);
uint32_t art_ns_find(const art_db *db, const char *ns);
xksm_status art_ns_counts(art_db *db, const char *model, xksm_ns_count **out, size_t *count);

/* Memories (exact ID preservation supported when explicit_id > 0 during porting) */
xksm_status art_memory_add_ex(art_db *db, int64_t explicit_id, const char *ns,
                              xksm_category category, xksm_state state, const char *text,
                              size_t text_len, int64_t created_us, int64_t modified_us,
                              int64_t event_us, double importance, int pinned, int64_t source_id,
                              int64_t source_off, int64_t source_len, int64_t *id_out);
xksm_status art_memory_find_dedup(art_db *db, const char *ns, const uint8_t sha256[32],
                                  int64_t *id_out);
xksm_status art_memory_get(art_db *db, int64_t id, xksm_memory *out);
xksm_status art_memory_delete(art_db *db, int64_t id);
xksm_status art_memory_set_state(art_db *db, int64_t id, xksm_state new_state,
                                 int64_t valid_until_us);
xksm_status art_lineage_get(art_db *db, int64_t id, xksm_memory_lineage *out);
xksm_status art_lineage_set(art_db *db, int64_t id, const art_lineage_rec *rec);
xksm_status art_lineage_chain(art_db *db, int64_t id, xksm_id **ids_out, size_t *count_out);
int64_t art_memory_count(art_db *db, const char *ns);
xksm_status art_memory_ids(art_db *db, const char *ns, size_t offset, size_t limit,
                           xksm_id **ids_out, size_t *count_out);
uint64_t art_memory_slot_count(const art_db *db);

/* Direct read-only view of an active memory slot for semantic build/update/verify.
 * Returns 1 if slot holds an active memory (or any live memory when active_only == 0). */
int art_memory_slot_view(const art_db *db, uint64_t slot, int active_only,
                         art_meta_hot *meta_out, const char **text_out, size_t *len_out);

/* Sources */
xksm_status art_source_put_ex(art_db *db, int64_t explicit_id, const char *kind, const char *uri,
                              const void *body, size_t body_len, int has_body,
                              const uint8_t sha256_in[32], int64_t imported_us, int64_t *id_out);
xksm_status art_source_find_sha256(art_db *db, const uint8_t sha256[32], int64_t *id_out);
xksm_status art_source_info(art_db *db, int64_t id, char *uri, size_t cap, int64_t *imported_us);
xksm_status art_source_sha256(art_db *db, int64_t id, uint8_t sha256_out[32], int64_t *bytes_out);
xksm_status art_source_body(art_db *db, int64_t id, void **body_out, size_t *len_out,
                            int *has_body_out, uint8_t sha256_out[32]);
xksm_status art_source_delete(art_db *db, int64_t id);
int art_source_has_active_memory(art_db *db, int64_t source_id);
xksm_status art_source_ids_with_prefix(art_db *db, const char *uri_prefix, int active_only,
                                       xksm_id **ids_out, size_t *count_out);

/* Dense F16 semantic vectors (model == NULL -> XKSM_SEMANTIC_MODEL) */
xksm_status art_vec_clear_model(art_db *db, const char *model);
size_t art_vec_dim_model(art_db *db, const char *model);
size_t art_vec_count_model(art_db *db, const char *model);
int art_vec_has(const art_db *db, const char *model, int64_t mem_id);
xksm_status art_vec_put_f32_model(art_db *db, const char *model, int64_t mem_id, const float *vec,
                                  size_t dim);
xksm_status art_vec_get_f32_model(art_db *db, const char *model, int64_t mem_id, float *out,
                                  size_t dim);
/* Convenience wrappers for default XKSM_SEMANTIC_MODEL */
size_t art_vec_dim(art_db *db);
size_t art_vec_count(art_db *db);
xksm_status art_vec_put_f32(art_db *db, int64_t mem_id, const float *vec, size_t dim);
xksm_status art_vec_get_f32(art_db *db, int64_t mem_id, float *out, size_t dim);
uint64_t art_vec_epoch(const art_db *db);
/* Rebuild orthogonal-rotated Q4 (64 B/vec) + 1-bit binary (16 B/vec) slabs from vectors.f16 */
xksm_status art_vec_rebuild_quant(art_db *db);
int art_vec_has_quant(art_db *db);

/* Parallel AVX2+FMA3+F16C / SSE3+F16C / SSE3 / scalar F16 cosine scan directly over mmap slab */
typedef struct art_vec_filter {
    const char *model;    /* NULL = XKSM_SEMANTIC_MODEL */
    const char *ns;       /* NULL = all */
    uint32_t categories;  /* bitmask; 0 = all */
    int64_t after_us;     /* 0 = no lower bound */
    int64_t before_us;    /* 0 = no upper bound */
    size_t limit;         /* 0 = 10 */
    struct xksm_pool *pool; /* NULL = single-threaded */
    int64_t as_of_us;     /* 0 = current active only; >0 = point-in-time validity */
    uint64_t serial_crossover_slots; /* 0 = default 2048; Phase 12 adaptive crossover */
    int *used_parallel_out; /* optional: set to 1 if worker pool ran, 0 if serial */
    uint64_t *scanned_slots_out; /* optional: slots scanned */
} art_vec_filter;

xksm_status art_vec_scan_f16(art_db *db, const float *q_f32, size_t dim, const art_vec_filter *flt,
                             xksm_search_result *out);

/* Zero-copy F16 vocabulary table (vocab.f16) */
typedef struct art_vocab_meta {
    uint64_t nwords;
    uint64_t built_memories;
    uint64_t total_count;
    uint32_t dim;
    double sif_a;
    double params[6];
} art_vocab_meta;

xksm_status art_vocab_write(art_db *db, const art_vocab_meta *meta, const float *pc,
                            const char *const *words, const uint64_t *counts, const float *vecs);
int art_vocab_get_meta(art_db *db, art_vocab_meta *meta_out, float *pc_out, size_t pc_cap);
int art_vocab_lookup(art_db *db, const char *word, uint32_t *id_out, uint64_t *count_out,
                     float *vec_out, size_t dim);
int art_vocab_get_by_id(art_db *db, uint32_t id, const char **word_out, uint64_t *count_out,
                        float *vec_out, size_t dim);
int art_vocab_lookup_f16(art_db *db, const char *word, size_t wl, uint16_t *vec_out, size_t dim);
size_t art_vocab_size(art_db *db);
size_t art_vocab_built_memories(art_db *db);
size_t art_vocab_dim(art_db *db);

/* Zero-copy F16 character subword n-gram embedding table (ngrams.f16; RAM or Disk, always F16) */
uint32_t art_ngram_bucket(const char *s, size_t len, uint32_t mask);
xksm_status art_ngrams_write(art_db *db, uint32_t dim, uint32_t nbuckets, uint32_t min_n,
                             uint32_t max_n, uint64_t trained_words, uint64_t active_buckets,
                             uint64_t total_ngram_tokens, const float *vecs);
int art_ngrams_has(art_db *db, uint32_t *dim_out, uint32_t *nbuckets_out, uint32_t *min_n_out,
                   uint32_t *max_n_out);
int art_ngrams_embed_word(art_db *db, const char *word, size_t wlen, float *out, size_t dim);
xksm_status art_ngrams_set_ram(art_db *db, int in_ram);
int art_ngrams_in_ram(const art_db *db);
size_t art_ngrams_ram_bytes(const art_db *db);

/* Multi-order IEEE-754 F16 word n-gram embeddings (mgrams.f16: bigrams/trigrams/quadgrams) */
typedef struct art_mgram_item {
    uint64_t key_hash;
    uint64_t key_sig;
    uint32_t count;
    uint8_t order;   /* 2 = bigram, 3 = trigram, 4 = quadgram */
    uint8_t flags;
    uint16_t pad;
} art_mgram_item;

void art_mgram_hash_tokens(uint8_t order, const char *const *toks, const size_t *lens,
                           uint64_t *h1_out, uint64_t *h2_out);
xksm_status art_mgrams_write(art_db *db, uint32_t dim, const art_mgram_item *items, size_t n_items,
                             const float *vecs);
int art_mgrams_lookup(art_db *db, uint8_t order, const char *const *toks, const size_t *lens,
                      uint32_t *count_out, float *vec_out, size_t dim);
int art_mgrams_has(art_db *db, uint32_t *dim_out, uint64_t *bi_out, uint64_t *tri_out,
                   uint64_t *quad_out);

/* Dynamic variable-length Infini-gram suffix array index (infini.idx) */
#define ART_INFINI_MAX_LEN 32u
#define ART_INFINI_MAX_DOCS 32u

typedef struct art_infini_hit {
    uint32_t matched_len;                    /* longest k_i matched (0..32) */
    uint32_t occurrences;                    /* exact corpus occurrences of matched suffix */
    uint32_t bi_occ;                         /* exact occurrences for k = 2 */
    uint32_t tri_occ;                        /* exact occurrences for k = 3 */
    uint32_t quad_occ;                       /* exact occurrences for k = 4 */
    uint32_t n_docs;                         /* distinct memory IDs returned for longest match */
    int64_t doc_ids[ART_INFINI_MAX_DOCS];
    int64_t doc_ts[ART_INFINI_MAX_DOCS];
    uint32_t bi_n_docs;
    int64_t bi_doc_ids[16];
    uint32_t tri_n_docs;
    int64_t tri_doc_ids[16];
    uint32_t quad_n_docs;
    int64_t quad_doc_ids[16];
    uint32_t tail_len;                       /* longest match found in the in-RAM tail tier */
    uint32_t uni_occ;                        /* exact occurrences of the unigram (k = 1) */
} art_infini_hit;

uint32_t art_infini_tok_id(const char *tok, size_t len);
xksm_status art_infini_build(art_db *db);
void art_infini_tail_free(art_db *db);
int art_infini_has(art_db *db, uint64_t *n_tokens_out, uint64_t *n_docs_out);
uint64_t art_infini_indexed_slots(art_db *db);
int art_infini_match(art_db *db, const uint32_t *tok_ids, size_t ntoks, size_t pos,
                     uint32_t max_order, art_infini_hit *out);

/* Infini-gram (Liu et al. 2024) language model at one position: with context toks[..pos-1],
 * the effective n is 1 + the longest context suffix that occurs in the corpus (backoff to the
 * unigram when none does); prob = cnt(context suffix + toks[pos]) / cnt(context suffix);
 * next[] holds the most frequent continuations of that context suffix. Counts are summed over
 * infini.idx and the live tail tier. Context length is bounded by ART_INFINI_MAX_LEN - 1. */
#define ART_INFINI_NEXT 8u
typedef struct art_infini_lm {
    uint32_t eff_n;                          /* 1 + context suffix length used */
    uint64_t cnt_ctx;                        /* count of the context suffix (corpus tokens if n=1) */
    uint64_t cnt_next;                       /* count of the context suffix followed by toks[pos] */
    double prob;                             /* cnt_next / cnt_ctx (0 when cnt_ctx = 0) */
    uint32_t n_next;                         /* continuations listed (0 if the interval is huge) */
    uint32_t next_tok[ART_INFINI_NEXT];
    uint64_t next_cnt[ART_INFINI_NEXT];
} art_infini_lm;
int art_infini_lm_at(art_db *db, const uint32_t *tok_ids, size_t ntoks, size_t pos,
                     art_infini_lm *out);

/* Strict L3 hot-buffer ceiling (default 8 MiB) */
size_t art_set_l3_budget(art_db *db, size_t bytes);
size_t art_get_l3_budget(const art_db *db);

/* Real-time cross-process telemetry & hook injection ring (telemetry.bin) */
void art_telem_record_embed(art_db *db, uint64_t word_hits, uint64_t oov_hits,
                            uint64_t bigram_hits, uint64_t tokens, uint64_t embed_us);
void art_telem_record_scan(art_db *db, uint32_t scan_mode, uint64_t slots_scanned,
                           uint64_t rescores, uint64_t bytes_scanned, uint64_t scan_us);
void art_telem_record_io(art_db *db, uint64_t bytes_read, uint64_t bytes_written);
void art_telem_record_recall(art_db *db, uint64_t recall_us, uint64_t verbal_hits,
                             uint64_t code_hits, uint64_t mmr_drops, uint64_t gate_drops,
                             uint64_t chars_injected);
void art_telem_record_pteca(art_db *db, uint64_t tok_ingested, uint64_t tok_generated,
                            uint64_t embeds_injected, uint64_t embeds_recalled,
                            uint64_t bi_hits, uint64_t tri_hits, uint64_t quad_hits,
                            uint64_t infini_hits, uint64_t infini_queries,
                            uint64_t infini_max_len);
void art_telem_record_kv_cache(art_db *db, uint64_t prefix_preserved, uint64_t delta_skips);
void art_telem_record_infini_tail(art_db *db, uint64_t docs, uint64_t tokens, uint64_t build_us);
void art_telem_add_infini_tail_hits(art_db *db, uint64_t hits);
void art_telem_record_kv_ledger(art_db *db, uint64_t prefix_ok, uint64_t prefix_breaks,
                                uint64_t reused, uint64_t fresh, uint64_t bytes);
void art_telem_record_opt_compress(art_db *db, uint64_t orig_tokens, uint64_t kept_tokens,
                                   uint64_t protected_tokens);
void art_telem_record_opt_obs(art_db *db, uint64_t orig_bytes, uint64_t condensed_bytes);
void art_telem_record_opt_prefetch(art_db *db, uint64_t staged, uint64_t promoted,
                                   uint64_t discarded);
void art_telem_record_opt_budget(art_db *db, uint32_t tier, uint64_t reuse_hit);
void art_telem_record_opt_recurrence(art_db *db, uint32_t verdict, uint64_t longest_repeat,
                                     uint64_t tool_loops, uint64_t disproven_hits);
void art_telem_update_md_sync(art_db *db, uint64_t md_files, uint64_t md_bytes,
                              uint64_t md_synced, uint64_t md_dirty, int64_t sync_us);
void art_telem_update_build(art_db *db, uint32_t state, uint32_t phase, uint32_t trigger,
                            uint64_t done, uint64_t total, int64_t started_us,
                            uint64_t last_ms, uint64_t rate_ops_s, uint64_t rate_kib_s);
xksm_status art_telem_record_hook(art_db *db, const xksm_hook_event *ev);
xksm_status art_telem_read_hooks(art_db *db, xksm_hook_event *out, size_t cap, size_t *count_out);
void art_telem_snapshot(art_db *db, uint64_t ram_limit_bytes, uint64_t ram_cache_bytes,
                        xksm_telemetry *out);

/* Sessions, KV, Event Log */
xksm_status art_session_put(art_db *db, const char *harness, const char *id, const char *cwd,
                            int64_t first_us, int64_t last_us, int64_t turns);
xksm_status art_session_touch(art_db *db, const char *harness, const char *id, const char *cwd,
                              int64_t event_us);
xksm_status art_session_get(art_db *db, const char *harness, const char *id,
                            xksm_session_info *out);
xksm_status art_session_list(art_db *db, const char *harness, size_t limit,
                             xksm_session_info **out, size_t *count);
xksm_status art_session_delete(art_db *db, const char *harness, const char *id);
xksm_status art_session_memories(art_db *db, const char *harness, const char *id, xksm_id **ids_out,
                                 size_t *count_out);
xksm_status art_session_forget_ids(art_db *db, const char *harness, const char *id,
                                   xksm_id **mids_out, size_t *nm_out, xksm_id **sids_out,
                                   size_t *ns_out);

xksm_status art_kv_put(art_db *db, const char *key, const void *val, size_t len);
xksm_status art_kv_get(art_db *db, const char *key, void *val, size_t cap, size_t *len_out);
xksm_status art_kv_delete(art_db *db, const char *key);
size_t art_kv_count(art_db *db);
typedef int (*art_kv_cb)(const char *key, const void *val, size_t len, void *ctx);
xksm_status art_kv_iter_prefix(art_db *db, const char *prefix, art_kv_cb cb, void *ctx);

xksm_status art_event_append(art_db *db, int64_t memory_id, int64_t at_us, const char *action,
                             const char *detail);
size_t art_event_count(art_db *db);

/* Native on-disk Okapi BM25 inverted index (lex.inv) */
xksm_status art_lex_rebuild(art_db *db);
xksm_status art_lex_search(art_db *db, const char *query, const xksm_search_opts *opts,
                           int64_t after_us, int64_t before_us, int want_snippets,
                           xksm_search_result *out);
xksm_status art_lex_search_timed(art_db *db, const char *query, const xksm_search_opts *opts,
                                 int64_t after_us, int64_t before_us, int want_snippets,
                                 double *index_us_out, double *tail_us_out,
                                 uint64_t *tail_slots_out, xksm_search_result *out);
xksm_status art_lex_fill_snippets(art_db *db, const char *query, xksm_match match,
                                  xksm_hybrid_result *hr);

/* Full SHA-256 + SHA3-512 integrity check over every memory, source, and mirror file */
xksm_status art_verify(art_db *db, const char *mirror_root, xksm_verify_report *out);

/* Live-safe single-file Artichoke archive backup (.art) & idempotent merge */
xksm_status art_backup_archive(art_db *db, const char *dest_path, xksm_backup_report *rep);
xksm_status art_restore_archive(const char *archive_path, const char *dst_dir);
int art_file_is_archive(const char *path);
xksm_status art_merge_from(art_db *dst, const char *src_path, size_t *added, size_t *skipped);

/* Engine telemetry (used by CLI info & Rust TUI Engine tab) */
typedef struct art_engine_stats {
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
} art_engine_stats;

void art_get_stats(art_db *db, art_engine_stats *out);

#ifdef __cplusplus
}
#endif
#endif /* ARTICHOKE_H */

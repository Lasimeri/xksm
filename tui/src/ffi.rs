//! The subset of include/xksm.h the interface uses. Every struct is #[repr(C)] and matches
//! the C definition field for field (C enums are int).
#![allow(non_camel_case_types)]
use std::os::raw::{c_char, c_int};

pub type xksm_status = c_int;
pub const XKSM_OK: xksm_status = 0;
#[cfg(test)]
pub const XKSM_EINVAL: xksm_status = 1;
#[cfg(test)]
pub const XKSM_ENOMEM: xksm_status = 2;
#[cfg(test)]
pub const XKSM_EIO: xksm_status = 3;
#[cfg(test)]
pub const XKSM_ESCHEMA: xksm_status = 4;
pub const XKSM_ENOTFOUND: xksm_status = 5;
pub const XKSM_EXISTS: xksm_status = 6;
pub const XKSM_ECORRUPT: xksm_status = 7;

pub const XKSM_CAT_SEMANTIC: c_int = 2;
pub const XKSM_CAT_PROJECT: c_int = 4;

#[repr(C)]
pub struct xksm {
    _p: [u8; 0],
}

#[repr(C)]
pub struct xksm_memory {
    pub id: i64,
    pub ns: *mut c_char,
    pub category: c_int,
    pub state: c_int,
    pub text: *mut c_char,
    pub text_len: usize,
    pub created_us: i64,
    pub modified_us: i64,
    pub event_us: i64,
    pub importance: f64,
    pub pinned: c_int,
    pub source_id: i64,
    pub checksum: [u8; 32],
    pub sha3_512: [u8; 64],
}

#[repr(C)]
pub struct xksm_search_opts {
    pub ns: *const c_char,
    pub categories: u32,
    pub match_: c_int,
    pub limit: usize,
    pub as_of_us: i64,
}

#[repr(C)]
pub struct xksm_search_hit {
    pub id: i64,
    pub score: f64,
    pub snippet: *mut c_char,
}

#[repr(C)]
pub struct xksm_search_result {
    pub hits: *mut xksm_search_hit,
    pub count: usize,
}

#[repr(C)]
pub struct xksm_hybrid_opts {
    pub ns: *const c_char,
    pub categories: u32,
    pub match_: c_int,
    pub limit: usize,
    pub depth: usize,
    pub k: f64,
    pub w_lexical: f64,
    pub w_vector: f64,
    pub after_us: i64,
    pub before_us: i64,
    pub recency_half_life_days: f64,
    pub as_of_us: i64,
    pub budget_us: u64,
}

#[repr(C)]
pub struct xksm_hybrid_hit {
    pub id: i64,
    pub score: f64,
    pub lexical_rank: usize,
    pub vector_rank: usize,
    pub lexical_score: f64,
    pub vector_score: f64,
    pub snippet: *mut c_char,
}

#[repr(C)]
pub struct xksm_hybrid_result {
    pub hits: *mut xksm_hybrid_hit,
    pub count: usize,
}

#[repr(C)]
pub struct xksm_semantic_report {
    pub memories: usize,
    pub embedded: usize,
    pub tokens: usize,
    pub vocab: usize,
    pub pairs: u64,
    pub nnz: u64,
    pub t_tokens: f64,
    pub t_cooc: f64,
    pub t_ppmi: f64,
    pub t_svd: f64,
    pub t_embed: f64,
    pub t_store: f64,
    pub t_total: f64,
    pub gpu_used: c_int,
    pub device: [c_char; 64],
}

#[repr(C)]
pub struct xksm_cache_info {
    pub records: i64,
    pub capacity: u32,
    pub resident: u32,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes: usize,
    pub byte_limit: usize,
    pub percent: c_int,
}

#[repr(C)]
pub struct xksm_session_info {
    pub harness: *mut c_char,
    pub id: *mut c_char,
    pub cwd: *mut c_char,
    pub first_us: i64,
    pub last_us: i64,
    pub turns: i64,
}

#[repr(C)]
pub struct xksm_ns_count {
    pub ns: *mut c_char,
    pub memories: i64,
    pub embedded: i64,
}

#[repr(C)]
pub struct xksm_memory_in {
    pub ns: *const c_char,
    pub category: c_int,
    pub text: *const c_char,
    pub text_len: usize,
    pub event_us: i64,
    pub importance: f64,
    pub source_id: i64,
    pub source_off: i64,
    pub source_len: i64,
}

#[repr(C)]
pub struct xksm_import_opts {
    pub ns: *const c_char,
    pub category: c_int,
    pub format: c_int,
    pub chunk_target: usize,
    pub event_us: i64,
    pub header: *const c_char,
}

#[repr(C)]
pub struct xksm_import_result {
    pub source_id: i64,
    pub chunks: usize,
    pub added: usize,
    pub duplicates: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_verify_report {
    pub memories: usize,
    pub memory_bad: usize,
    pub sources: usize,
    pub source_bad: usize,
    pub sources_without_body: usize,
    pub files: usize,
    pub file_bad: usize,
    pub file_missing: usize,
    pub first_bad_memory: i64,
    pub first_bad_source: i64,
    pub first_bad_file_source: i64,
    pub seconds: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_backup_report {
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub seconds: f64,
    pub sha3_512: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_config {
    pub turn_recall_min: c_int,
    pub turn_recall_max: c_int,
    pub turn_recall_k: c_int,
    pub turn_recall_budget: c_int,
    pub turn_recall_floor: f64,
    pub turn_recall_cooldown: c_int,
    pub mmr_max_cos: f64,
    pub recency_days: f64,
    pub cross_harness: [c_char; 16],
    pub recall_code: c_int,
    pub threads: c_int,
    pub embed_threads: c_int,
    pub cache_percent: c_int,
    pub auto_rebuild_threshold: c_int,
    pub github_repo: [c_char; 256],
    pub backup_schedule: [c_char; 32],
    pub cache_mb: c_int,
    pub l3_buffer_mb: c_int,
    pub ngram_residency: [c_char; 16],
}

pub const XKSM_HOOK_RING_CAP: usize = 64;
pub const XKSM_TELEMETRY_HIST: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_telemetry {
    pub l3_budget_bytes: u64,
    pub l3_hot_q4_bytes: u64,
    pub l3_hot_slots: u64,
    pub cold_stream_q4_bytes: u64,
    pub ram_limit_bytes: u64,
    pub ram_cache_bytes: u64,
    pub ram_ngram_bytes: u64,
    pub disk_total_bytes: u64,
    pub vec_f16_bytes: u64,
    pub vec_q4_bytes: u64,
    pub vec_q4n_bytes: u64,
    pub vec_bin_bytes: u64,
    pub scans_f16: u64,
    pub scans_q4: u64,
    pub scans_bin: u64,
    pub q4_rescores: u64,
    pub last_scan_us: u64,
    pub last_scan_mode: u32,
    pub quant_ready: u32,
    pub vocab_unigrams: u64,
    pub vocab_bigrams: u64,
    pub vocab_bytes: u64,
    pub ngram_buckets: u64,
    pub ngram_bytes: u64,
    pub ngram_trained_words: u64,
    pub ngram_in_ram: u32,
    pub ngram_precision_bits: u32,
    pub ngram_embed_calls: u64,
    pub ngram_word_hits: u64,
    pub ngram_oov_hits: u64,
    pub ngram_bigram_hits: u64,
    pub ngram_queries_enhanced: u64,
    pub last_embed_us: u64,
    pub hook_inject_total: u64,
    pub hook_ring_count: u32,
    pub hook_ring_cap: u32,
    pub recent_scan_us: [u32; XKSM_TELEMETRY_HIST],
    pub recent_hook_us: [u32; XKSM_TELEMETRY_HIST],
    pub bytes_read_total: u64,
    pub bytes_written_total: u64,
    pub vec_slots_scanned_total: u64,
    pub vec_scan_us_total: u64,
    pub last_scan_slots: u64,
    pub tokens_embedded_total: u64,
    pub embed_us_total: u64,
    pub recalls_total: u64,
    pub recalls_injected: u64,
    pub recall_hits_verbal: u64,
    pub recall_hits_code: u64,
    pub recall_mmr_drops: u64,
    pub recall_gate_drops: u64,
    pub recall_chars_total: u64,
    pub recall_us_total: u64,
    pub last_recall_us: u64,
    pub recent_recall_us: [u32; XKSM_TELEMETRY_HIST],
    pub md_files_total: u64,
    pub md_bytes_total: u64,
    pub md_synced_total: u64,
    pub md_dirty_count: u64,
    pub md_last_sync_us: i64,
    pub build_state: u32,
    pub build_phase: u32,
    pub build_trigger: u32,
    pub build_pad: u32,
    pub build_done: u64,
    pub build_total: u64,
    pub build_started_us: i64,
    pub build_last_ms: u64,
    pub build_rate_ops_s: u64,
    pub build_rate_kib_s: u64,
    pub db_tokens_total: u64,
    pub vocab_tokens_total: u64,
    pub bigram_tokens_total: u64,
    pub ngram_active_buckets: u64,
    pub ngram_tokens_total: u64,
    pub ngram_base_bytes: u64,
    pub mgram_bigrams: u64,
    pub mgram_trigrams: u64,
    pub mgram_quadgrams: u64,
    pub mgram_bytes: u64,
    pub trigram_tokens_total: u64,
    pub quadgram_tokens_total: u64,
    pub infini_tokens_indexed: u64,
    pub infini_docs_indexed: u64,
    pub infini_bytes: u64,
    pub infini_queries_total: u64,
    pub infini_max_match_len: u64,
    pub pteca_tokens_ingested: u64,
    pub pteca_tokens_generated: u64,
    pub pteca_per_tok_embeds_injected: u64,
    pub pteca_per_tok_embeds_recalled: u64,
    pub pteca_bi_hits: u64,
    pub pteca_tri_hits: u64,
    pub pteca_quad_hits: u64,
    pub pteca_infini_hits: u64,
    pub pteca_kv_prefix_preserved: u64,
    pub pteca_kv_delta_skips: u64,
    pub infini_tail_docs: u64,
    pub infini_tail_tokens: u64,
    pub infini_tail_builds: u64,
    pub infini_tail_build_us: u64,
    pub infini_tail_hits: u64,
    pub pteca_kv_prefix_breaks: u64,
    pub pteca_kv_ledger_reused: u64,
    pub pteca_kv_ledger_new: u64,
    pub pteca_kv_ledger_bytes: u64,
    pub opt_compress_calls: u64,
    pub opt_compress_orig_tokens: u64,
    pub opt_compress_kept_tokens: u64,
    pub opt_compress_protected_tokens: u64,
    pub opt_obs_calls: u64,
    pub opt_obs_orig_bytes: u64,
    pub opt_obs_condensed_bytes: u64,
    pub opt_prefetch_staged: u64,
    pub opt_prefetch_promoted: u64,
    pub opt_prefetch_discarded: u64,
    pub opt_budget_low: u64,
    pub opt_budget_med: u64,
    pub opt_budget_high: u64,
    pub opt_budget_reuse_hits: u64,
    pub opt_rec_continue: u64,
    pub opt_rec_warn: u64,
    pub opt_rec_reassess: u64,
    pub opt_rec_intervene: u64,
    pub opt_rec_longest_repeat: u64,
    pub opt_rec_tool_loops: u64,
    pub opt_rec_disproven_hits: u64,
}

/* xksm_telemetry_get writes the whole C struct into this one: a size drift is memory corruption.
 * 1336 = sizeof(xksm_telemetry) on x86_64 (measured with tcc against include/xksm.h). */
const _: () = assert!(std::mem::size_of::<xksm_telemetry>() == 1336);
const _: () = assert!(std::mem::size_of::<xksm_hook_event>() == 2048);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_hook_event {
    pub seq: u64,
    pub timestamp_us: i64,
    pub latency_us: u32,
    pub memories_injected: u32,
    pub chars_injected: u32,
    pub ngram_hits: u32,
    pub bigram_hits: u32,
    pub oov_hits: u32,
    pub scan_mode: u32,
    pub payload_len: u32,
    pub trigram_hits: u32,
    pub quadgram_hits: u32,
    pub infini_hits: u32,
    pub infini_max_len: u32,
    pub per_tok_injected: u32,
    pub per_tok_recalled: u32,
    pub kv_delta_skips: u32,
    pub block_len: u32,
    pub block_tokens: u32,
    pub phase: u32,
    pub block_sha256: [u8; 32],
    pub harness: [c_char; 24],
    pub event: [c_char; 32],
    pub session: [c_char; 64],
    pub query: [c_char; 256],
    pub payload: [c_char; 1552],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xksm_engine_info {
    pub generation: u64,
    pub memories_active: u64,
    pub memories_slots: u64,
    pub sources_count: u64,
    pub vec_count: u64,
    pub vec_dim: u32,
    pub vec_stride_u16: u32,
    pub vec_slab_bytes: u64,
    pub meta_hot_bytes: u64,
    pub text_slab_bytes: u64,
    pub vocab_words: u64,
    pub vocab_bytes: u64,
    pub lex_bytes: u64,
    pub lex_indexed_slots: u64,
    pub lex_tail_slots: u64,
    pub total_disk_bytes: u64,
    pub engine: [c_char; 32],
    pub simd: [c_char; 32],
}

extern "C" {
    pub fn xksm_open(path: *const c_char, out: *mut *mut xksm) -> xksm_status;
    pub fn xksm_close(db: *mut xksm);
    pub fn xksm_errmsg(db: *const xksm) -> *const c_char;
    pub fn xksm_schema_version(db: *const xksm) -> c_int;
    pub fn xksm_version() -> *const c_char;
    pub fn xksm_simd_name() -> *const c_char;
    pub fn xksm_set_threads(db: *mut xksm, threads: c_int) -> c_int;
    pub fn xksm_get_threads(db: *const xksm) -> c_int;
    pub fn xksm_set_embed_threads(db: *mut xksm, threads: c_int) -> c_int;
    pub fn xksm_get_embed_threads(db: *const xksm) -> c_int;
    pub fn xksm_cache_set_percent(db: *mut xksm, percent: c_int) -> c_int;
    pub fn xksm_cache_set_byte_limit(db: *mut xksm, bytes: usize);
    pub fn xksm_memory_get(db: *mut xksm, id: i64, out: *mut xksm_memory) -> xksm_status;
    pub fn xksm_memory_free(m: *mut xksm_memory);
    pub fn xksm_memory_delete(db: *mut xksm, id: i64) -> xksm_status;
    pub fn xksm_source_info(
        db: *mut xksm,
        source: i64,
        uri: *mut c_char,
        cap: usize,
        imported_us: *mut i64,
    ) -> xksm_status;
    pub fn xksm_search(
        db: *mut xksm,
        query: *const c_char,
        opts: *const xksm_search_opts,
        out: *mut xksm_search_result,
    ) -> xksm_status;
    pub fn xksm_search_free(r: *mut xksm_search_result);
    pub fn xksm_semantic_recall(
        db: *mut xksm,
        text: *const c_char,
        xo: *const u8,
        ho: *const xksm_hybrid_opts,
        out: *mut xksm_hybrid_result,
    ) -> xksm_status;
    pub fn xksm_hybrid_free(r: *mut xksm_hybrid_result);
    pub fn xksm_semantic_build(
        db: *mut xksm,
        opts: *const u8,
        rep: *mut xksm_semantic_report,
    ) -> xksm_status;
    pub fn xksm_semantic_update(db: *mut xksm, embedded: *mut usize) -> xksm_status;
    pub fn xksm_semantic_built_memories(db: *mut xksm) -> usize;
    pub fn xksm_semantic_dim(db: *mut xksm) -> usize;
    pub fn xksm_semantic_port_set(db: *mut xksm, path: *const c_char) -> xksm_status;
    pub fn xksm_semantic_port_path(db: *mut xksm, buf: *mut c_char, cap: usize) -> usize;
    pub fn xksm_cache_stats(db: *const xksm, out: *mut xksm_cache_info);
    pub fn xksm_session_list(
        db: *mut xksm,
        harness: *const c_char,
        limit: usize,
        out: *mut *mut xksm_session_info,
        count: *mut usize,
    ) -> xksm_status;
    pub fn xksm_session_list_free(list: *mut xksm_session_info, count: usize);
    pub fn xksm_session_forget(
        db: *mut xksm,
        harness: *const c_char,
        id: *const c_char,
        deleted: *mut usize,
    ) -> xksm_status;
    pub fn xksm_session_memories(
        db: *mut xksm,
        harness: *const c_char,
        id: *const c_char,
        ids: *mut *mut i64,
        count: *mut usize,
    ) -> xksm_status;
    pub fn xksm_ns_counts(
        db: *mut xksm,
        model: *const c_char,
        out: *mut *mut xksm_ns_count,
        count: *mut usize,
    ) -> xksm_status;
    pub fn xksm_ns_counts_free(list: *mut xksm_ns_count, count: usize);
    pub fn xksm_kv_get(
        db: *mut xksm,
        key: *const c_char,
        value: *mut u8,
        cap: usize,
        len: *mut usize,
    ) -> xksm_status;
    pub fn xksm_kv_put(
        db: *mut xksm,
        key: *const c_char,
        value: *const u8,
        len: usize,
    ) -> xksm_status;
    pub fn xksm_memory_add(
        db: *mut xksm,
        input: *const xksm_memory_in,
        id_out: *mut i64,
    ) -> xksm_status;
    pub fn xksm_import_file(
        db: *mut xksm,
        path: *const c_char,
        opts: *const xksm_import_opts,
        result: *mut xksm_import_result,
    ) -> xksm_status;
    pub fn xksm_memory_count(db: *mut xksm, ns: *const c_char) -> i64;
    pub fn xksm_mirror_rebuild(
        db: *mut xksm,
        root: *const c_char,
        written: *mut usize,
    ) -> xksm_status;
    pub fn xksm_mirror_prune(db: *mut xksm, source: i64) -> xksm_status;
    pub fn xksm_change_counter(db: *mut xksm) -> i64;
    pub fn xksm_sha256_digest(data: *const u8, n: usize, out: *mut u8);
    pub fn xksm_sha3_512_digest(data: *const u8, n: usize, out: *mut u8);
    pub fn xksm_source_sha256(
        db: *mut xksm,
        source: i64,
        out: *mut u8,
        bytes: *mut i64,
    ) -> xksm_status;
    pub fn xksm_file_matches(path: *const c_char, sha: *const u8) -> xksm_status;
    pub fn xksm_verify(
        db: *mut xksm,
        root: *const c_char,
        out: *mut xksm_verify_report,
    ) -> xksm_status;
    pub fn xksm_backup(
        db: *mut xksm,
        dest_path: *const c_char,
        report: *mut xksm_backup_report,
    ) -> xksm_status;
    pub fn xksm_merge_from(
        db: *mut xksm,
        src_path: *const c_char,
        added: *mut usize,
        skipped: *mut usize,
    ) -> xksm_status;
    pub fn xksm_memory_ids(
        db: *mut xksm,
        ns: *const c_char,
        offset: usize,
        limit: usize,
        ids: *mut *mut i64,
        count: *mut usize,
    ) -> xksm_status;
    pub fn xksm_auto_threads(recall_out: *mut c_int, embed_out: *mut c_int);
    pub fn xksm_config_defaults(cfg: *mut xksm_config);
    pub fn xksm_config_path(buf: *mut c_char, cap: usize) -> xksm_status;
    pub fn xksm_config_load_file(cfg: *mut xksm_config) -> xksm_status;
    pub fn xksm_config_save(cfg: *const xksm_config) -> xksm_status;
    pub fn xksm_engine_stats(db: *mut xksm, out: *mut xksm_engine_info) -> xksm_status;
    pub fn xksm_lex_rebuild(db: *mut xksm) -> xksm_status;
    pub fn xksm_vector_rebuild_quant(db: *mut xksm) -> xksm_status;
    pub fn xksm_set_l3_budget(db: *mut xksm, bytes: usize) -> usize;
    pub fn xksm_ngram_set_residency(db: *mut xksm, mode: *const c_char) -> xksm_status;
    pub fn xksm_telemetry_get(db: *mut xksm, out: *mut xksm_telemetry) -> xksm_status;
    pub fn xksm_hook_events_read(
        db: *mut xksm,
        out: *mut xksm_hook_event,
        cap: usize,
        count_out: *mut usize,
    ) -> xksm_status;
    pub fn free(p: *mut std::ffi::c_void);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_codes_match_header() {
        assert_eq!(XKSM_OK, 0);
        assert_eq!(XKSM_EINVAL, 1);
        assert_eq!(XKSM_ENOMEM, 2);
        assert_eq!(XKSM_EIO, 3);
        assert_eq!(XKSM_ESCHEMA, 4);
        assert_eq!(XKSM_ENOTFOUND, 5);
        assert_eq!(XKSM_EXISTS, 6);
        assert_eq!(XKSM_ECORRUPT, 7);
    }

    #[test]
    fn config_defaults_and_auto_threads_abi() {
        let mut r: c_int = 0;
        let mut e: c_int = 0;
        unsafe { xksm_auto_threads(&mut r, &mut e) };
        assert!((1..=64).contains(&r), "recall threads out of range: {r}");
        assert!((1..=128).contains(&e), "embed threads out of range: {e}");
        assert!(e >= r);

        let mut cfg: xksm_config = unsafe { std::mem::zeroed() };
        unsafe { xksm_config_defaults(&mut cfg) };
        assert_eq!(cfg.turn_recall_min, 1);
        assert_eq!(cfg.turn_recall_max, 8);
        assert_eq!(cfg.turn_recall_k, 0);
        assert_eq!(cfg.turn_recall_budget, 4096);
        assert!((cfg.turn_recall_floor - 0.05).abs() < 1e-9);
        assert_eq!(cfg.turn_recall_cooldown, 0);
        assert!((cfg.mmr_max_cos - 0.95).abs() < 1e-9);
        assert!(cfg.cache_percent >= 5 && cfg.cache_percent <= 50);
        assert_eq!(cfg.auto_rebuild_threshold, 250);
        assert_eq!(cfg.recall_code, 1);
        assert_eq!(cfg.threads, r);
        assert_eq!(cfg.embed_threads, e);
    }

    #[test]
    fn sha3_512_empty_vector() {
        let mut out = [0u8; 64];
        unsafe { xksm_sha3_512_digest(std::ptr::null(), 0, out.as_mut_ptr()) };
        // FIPS 202 SHA3-512("") starts with a69f73cca23a9ac5
        assert_eq!(&out[..8], &[0xa6, 0x9f, 0x73, 0xcc, 0xa2, 0x3a, 0x9a, 0xc5]);
    }
}

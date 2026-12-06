//! Strictly read-only portable reader for local Artichoke binary slabs (`agents.art/`).
//!
//! Zero write operations, zero flock acquisition, zero external crates.
//! Supports BOTH `ARTTLM01` `version == 2` and `version >= 3` hook-ring ABIs seamlessly.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const TELEM_HDR_BYTES: usize = 4096;
pub const HOOK_EVENT_BYTES: usize = 2048;
pub const HOOK_RING_CAP: usize = 64;
pub const TELEM_TOTAL_BYTES: usize = TELEM_HDR_BYTES + HOOK_RING_CAP * HOOK_EVENT_BYTES;

#[derive(Debug, Clone, Default)]
pub struct TelemetryHeader {
    pub present: bool,
    pub version: u32,
    pub ring_cap: u32,
    pub hook_seq: u64,
    pub scans_f16: u64,
    pub scans_q4: u64,
    pub scans_bin: u64,
    pub last_scan_us: u64,
    pub last_scan_mode: u32,
    pub ngram_embed_calls: u64,
    pub ngram_word_hits: u64,
    pub ngram_oov_hits: u64,
    pub ngram_bigram_hits: u64,
    pub ngram_queries_enhanced: u64,
    pub recalls_total: u64,
    pub recalls_injected: u64,
    pub recall_hits_verbal: u64,
    pub recall_hits_code: u64,
    pub recall_mmr_drops: u64,
    pub recall_gate_drops: u64,
    pub pteca_tokens_ingested: u64,
    pub pteca_tokens_generated: u64,
    pub pteca_per_tok_embeds_injected: u64,
    pub pteca_per_tok_embeds_recalled: u64,
    pub pteca_bi_hits: u64,
    pub pteca_tri_hits: u64,
    pub pteca_quad_hits: u64,
    pub pteca_infini_hits: u64,
    pub infini_queries_total: u64,
    pub infini_max_match_len: u64,
    pub pteca_kv_prefix_preserved: u64,
    pub pteca_kv_delta_skips: u64,
    // Engine throughput and latency (offsets measured with offsetof(art_telem_hdr, f) under tcc)
    pub q4_rescores: u64,
    pub last_embed_us: u64,
    pub bytes_read_total: u64,
    pub bytes_written_total: u64,
    pub vec_slots_scanned_total: u64,
    pub vec_scan_us_total: u64,
    pub last_scan_slots: u64,
    pub tokens_embedded_total: u64,
    pub embed_us_total: u64,
    pub recall_chars_total: u64,
    pub recall_us_total: u64,
    pub last_recall_us: u64,
    /// 32-entry latency rings, oldest first (rotated by the *_hist_pos write cursors).
    pub recent_scan_us: Vec<u32>,
    pub recent_hook_us: Vec<u32>,
    pub recent_recall_us: Vec<u32>,
    // Markdown mirror and index build
    pub md_files_total: u64,
    pub md_bytes_total: u64,
    pub md_synced_total: u64,
    pub md_dirty_count: u64,
    pub md_last_sync_us: u64,
    pub build_state: u32,
    pub build_phase: u32,
    pub build_trigger: u32,
    pub build_done: u64,
    pub build_total: u64,
    pub build_started_us: u64,
    pub build_last_ms: u64,
    pub build_rate_ops_s: u64,
    pub build_rate_kib_s: u64,
    // Infini-gram live tail tier and KV append-only ledger (zero in stores that predate them)
    pub infini_tail_docs: u64,
    pub infini_tail_tokens: u64,
    pub infini_tail_builds: u64,
    pub infini_tail_build_us: u64,
    pub infini_tail_hits: u64,
    pub pteca_kv_prefix_breaks: u64,
    pub pteca_kv_ledger_reused: u64,
    pub pteca_kv_ledger_new: u64,
    pub pteca_kv_ledger_bytes: u64,
    // Closed-loop Input/Output Optimizer & PTECA Recurrence counters (byte offsets 912..1072)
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

pub const TELEM_HIST: usize = 32;

/// Read a 32-slot u32 ring at `off` whose cursor `pos` counts writes; return it oldest first.
fn rd_ring(raw: &[u8], off: usize, pos: u32) -> Vec<u32> {
    let start = (pos as usize) & (TELEM_HIST - 1);
    (0..TELEM_HIST).map(|i| rd_u32(raw, off + 4 * ((start + i) & (TELEM_HIST - 1)))).collect()
}

/// v4 marker: phase u32 @84 carries 0xA5 in its top byte (byte 87). In v3 that byte is
/// harness[11], always ASCII or 0, so the marker cannot match an old event.
pub const HOOK_V4_MARK: u32 = 0xA5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookBlockV4 {
    /// Full block bytes before payload truncation.
    pub len: u32,
    /// xksm tokenizer count ([a-z0-9_] runs), not the provider tokenizer.
    pub tokens: u32,
    /// 0 prompt, 1 pre-turn, 2 pre-tool, 3 post-tool, 4 gen.
    pub phase: u32,
    pub sha256: [u8; 32],
}

impl HookBlockV4 {
    pub const fn phase_name(&self) -> &'static str {
        match self.phase {
            0 => "other",
            1 => "prompt",
            2 => "pre-tool",
            3 => "post-tool",
            4 => "pre-turn",
            5 => "post-gen",
            _ => "unknown",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HookRingEvent {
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
    /// v4 events only (marker byte 87 == 0xA5): full injected block metadata.
    pub block: Option<HookBlockV4>,
    pub harness: String,
    pub event: String,
    pub session: String,
    pub query: String,
    pub payload: String,
}

#[derive(Debug, Clone, Default)]
pub struct SlabStatus {
    pub vocab_bytes: u64,
    pub vocab_words: u64,
    pub vocab_dim: u32,
    pub ngrams_bytes: u64,
    pub ngrams_buckets: u32,
    pub ngrams_active: u64,
    pub mgrams_bytes: u64,
    pub mgrams_bi: u64,
    pub mgrams_tri: u64,
    pub mgrams_quad: u64,
    pub infini_bytes: u64,
    pub infini_tokens: u64,
    pub infini_docs: u64,
    pub vectors_bytes: u64,
    pub vectors_dim: u32,
    pub vectors_slots: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ArtichokeSnapshot {
    pub store_dir: PathBuf,
    pub hdr: TelemetryHeader,
    pub events: Vec<HookRingEvent>,
    pub slabs: SlabStatus,
}

    // Store path resolution uses crate::store::default_store_path().

#[inline]
fn rd_u32(buf: &[u8], off: usize) -> u32 {
    if off + 4 > buf.len() {
        return 0;
    }
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn rd_u64(buf: &[u8], off: usize) -> u64 {
    if off + 8 > buf.len() {
        return 0;
    }
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn rd_i64(buf: &[u8], off: usize) -> i64 {
    rd_u64(buf, off) as i64
}

fn rd_cstr_clean(buf: &[u8], off: usize, max_len: usize, allow_newlines: bool) -> String {
    if off >= buf.len() {
        return String::new();
    }
    let slice = &buf[off..(off + max_len).min(buf.len())];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let raw = String::from_utf8_lossy(&slice[..end]);
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if allow_newlines && (ch == '\n' || ch == '\t') {
            out.push(ch);
        } else if ch == '\r' {
            continue;
        } else if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    if allow_newlines {
        out
    } else {
        out.trim().to_string()
    }
}

pub fn decode_telemetry_bytes(raw: &[u8]) -> Option<(TelemetryHeader, Vec<HookRingEvent>)> {
    if raw.len() < TELEM_HDR_BYTES || &raw[0..8] != b"ARTTLM01" {
        return None;
    }
    let version = rd_u32(raw, 8);
    let ring_cap = rd_u32(raw, 12).min(HOOK_RING_CAP as u32);
    let mut hdr = TelemetryHeader {
        present: true,
        version,
        ring_cap,
        hook_seq: rd_u64(raw, 16),
        scans_f16: rd_u64(raw, 24),
        scans_q4: rd_u64(raw, 32),
        scans_bin: rd_u64(raw, 40),
        last_scan_us: rd_u64(raw, 56),
        last_scan_mode: rd_u32(raw, 64),
        ngram_embed_calls: rd_u64(raw, 72),
        ngram_word_hits: rd_u64(raw, 80),
        ngram_oov_hits: rd_u64(raw, 88),
        ngram_bigram_hits: rd_u64(raw, 96),
        ngram_queries_enhanced: rd_u64(raw, 104),
        recalls_total: rd_u64(raw, 440),
        recalls_injected: rd_u64(raw, 448),
        recall_hits_verbal: rd_u64(raw, 456),
        recall_hits_code: rd_u64(raw, 464),
        recall_mmr_drops: rd_u64(raw, 472),
        recall_gate_drops: rd_u64(raw, 480),
        ..TelemetryHeader::default()
    };

    if version >= 3 {
        hdr.pteca_tokens_ingested = rd_u64(raw, 744);
        hdr.pteca_tokens_generated = rd_u64(raw, 752);
        hdr.pteca_per_tok_embeds_injected = rd_u64(raw, 760);
        hdr.pteca_per_tok_embeds_recalled = rd_u64(raw, 768);
        hdr.pteca_bi_hits = rd_u64(raw, 776);
        hdr.pteca_tri_hits = rd_u64(raw, 784);
        hdr.pteca_quad_hits = rd_u64(raw, 792);
        hdr.pteca_infini_hits = rd_u64(raw, 800);
        hdr.infini_queries_total = rd_u64(raw, 808);
        hdr.infini_max_match_len = rd_u64(raw, 816);
        hdr.pteca_kv_prefix_preserved = rd_u64(raw, 824);
        hdr.pteca_kv_delta_skips = rd_u64(raw, 832);
        hdr.infini_tail_docs = rd_u64(raw, 840);
        hdr.infini_tail_tokens = rd_u64(raw, 848);
        hdr.infini_tail_builds = rd_u64(raw, 856);
        hdr.infini_tail_build_us = rd_u64(raw, 864);
        hdr.infini_tail_hits = rd_u64(raw, 872);
        hdr.pteca_kv_prefix_breaks = rd_u64(raw, 880);
        hdr.pteca_kv_ledger_reused = rd_u64(raw, 888);
        hdr.pteca_kv_ledger_new = rd_u64(raw, 896);
        hdr.pteca_kv_ledger_bytes = rd_u64(raw, 904);
        hdr.opt_compress_calls = rd_u64(raw, 912);
        hdr.opt_compress_orig_tokens = rd_u64(raw, 920);
        hdr.opt_compress_kept_tokens = rd_u64(raw, 928);
        hdr.opt_compress_protected_tokens = rd_u64(raw, 936);
        hdr.opt_obs_calls = rd_u64(raw, 944);
        hdr.opt_obs_orig_bytes = rd_u64(raw, 952);
        hdr.opt_obs_condensed_bytes = rd_u64(raw, 960);
        hdr.opt_prefetch_staged = rd_u64(raw, 968);
        hdr.opt_prefetch_promoted = rd_u64(raw, 976);
        hdr.opt_prefetch_discarded = rd_u64(raw, 984);
        hdr.opt_budget_low = rd_u64(raw, 992);
        hdr.opt_budget_med = rd_u64(raw, 1000);
        hdr.opt_budget_high = rd_u64(raw, 1008);
        hdr.opt_budget_reuse_hits = rd_u64(raw, 1016);
        hdr.opt_rec_continue = rd_u64(raw, 1024);
        hdr.opt_rec_warn = rd_u64(raw, 1032);
        hdr.opt_rec_reassess = rd_u64(raw, 1040);
        hdr.opt_rec_intervene = rd_u64(raw, 1048);
        hdr.opt_rec_longest_repeat = rd_u64(raw, 1056);
        hdr.opt_rec_tool_loops = rd_u64(raw, 1064);
        hdr.opt_rec_disproven_hits = rd_u64(raw, 1072);
    }
    hdr.q4_rescores = rd_u64(raw, 48);
    hdr.last_embed_us = rd_u64(raw, 112);
    hdr.recent_scan_us = rd_ring(raw, 128, rd_u32(raw, 68));
    hdr.recent_hook_us = rd_ring(raw, 256, rd_u32(raw, 120));
    hdr.recent_recall_us = rd_ring(raw, 512, rd_u32(raw, 124));
    hdr.bytes_read_total = rd_u64(raw, 384);
    hdr.bytes_written_total = rd_u64(raw, 392);
    hdr.vec_slots_scanned_total = rd_u64(raw, 400);
    hdr.vec_scan_us_total = rd_u64(raw, 408);
    hdr.last_scan_slots = rd_u64(raw, 416);
    hdr.tokens_embedded_total = rd_u64(raw, 424);
    hdr.embed_us_total = rd_u64(raw, 432);
    hdr.recall_chars_total = rd_u64(raw, 488);
    hdr.recall_us_total = rd_u64(raw, 496);
    hdr.last_recall_us = rd_u64(raw, 504);
    hdr.md_files_total = rd_u64(raw, 640);
    hdr.md_bytes_total = rd_u64(raw, 648);
    hdr.md_synced_total = rd_u64(raw, 656);
    hdr.md_dirty_count = rd_u64(raw, 664);
    hdr.md_last_sync_us = rd_u64(raw, 672);
    hdr.build_state = rd_u32(raw, 680);
    hdr.build_phase = rd_u32(raw, 684);
    hdr.build_trigger = rd_u32(raw, 688);
    hdr.build_done = rd_u64(raw, 696);
    hdr.build_total = rd_u64(raw, 704);
    hdr.build_started_us = rd_u64(raw, 712);
    hdr.build_last_ms = rd_u64(raw, 720);
    hdr.build_rate_ops_s = rd_u64(raw, 728);
    hdr.build_rate_kib_s = rd_u64(raw, 736);

    let mut events = Vec::new();
    let cap = ring_cap as usize;
    if cap == 0 || raw.len() < TELEM_HDR_BYTES + cap * HOOK_EVENT_BYTES {
        return Some((hdr, events));
    }

    let count = (hdr.hook_seq as usize).min(cap);
    for k in 0..count {
        let seq_target = hdr.hook_seq - 1 - (k as u64);
        let slot = (seq_target as usize) % cap;
        let off = TELEM_HDR_BYTES + slot * HOOK_EVENT_BYTES;
        let ev_buf = &raw[off..off + HOOK_EVENT_BYTES];
        let seq = rd_u64(ev_buf, 0);
        if seq == 0 {
            continue;
        }
        let mut ev = HookRingEvent {
            seq,
            timestamp_us: rd_i64(ev_buf, 8),
            latency_us: rd_u32(ev_buf, 16),
            memories_injected: rd_u32(ev_buf, 20),
            chars_injected: rd_u32(ev_buf, 24),
            ngram_hits: rd_u32(ev_buf, 28),
            bigram_hits: rd_u32(ev_buf, 32),
            oov_hits: rd_u32(ev_buf, 36),
            scan_mode: rd_u32(ev_buf, 40),
            payload_len: rd_u32(ev_buf, 44),
            ..HookRingEvent::default()
        };

        if version >= 3 {
            ev.trigram_hits = rd_u32(ev_buf, 48);
            ev.quadgram_hits = rd_u32(ev_buf, 52);
            ev.infini_hits = rd_u32(ev_buf, 56);
            ev.infini_max_len = rd_u32(ev_buf, 60);
            ev.per_tok_injected = rd_u32(ev_buf, 64);
            ev.per_tok_recalled = rd_u32(ev_buf, 68);
            ev.kv_delta_skips = rd_u32(ev_buf, 72);
        }
        let phase_word = rd_u32(ev_buf, 84);
        if version >= 4 || (version >= 3 && (phase_word >> 24) == HOOK_V4_MARK) {
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&ev_buf[88..120]);
            ev.block = Some(HookBlockV4 {
                len: rd_u32(ev_buf, 76),
                tokens: rd_u32(ev_buf, 80),
                phase: phase_word & 0x00FF_FFFF,
                sha256,
            });
            ev.harness = rd_cstr_clean(ev_buf, 120, 24, false);
            ev.event = rd_cstr_clean(ev_buf, 144, 32, false);
            ev.session = rd_cstr_clean(ev_buf, 176, 64, false);
            ev.query = rd_cstr_clean(ev_buf, 240, 256, false);
            let plen = (ev.payload_len as usize).min(1552);
            ev.payload = rd_cstr_clean(ev_buf, 496, if plen > 0 { plen } else { 1552 }, true);
        } else if version >= 3 {
            ev.harness = rd_cstr_clean(ev_buf, 76, 24, false);
            ev.event = rd_cstr_clean(ev_buf, 100, 32, false);
            ev.session = rd_cstr_clean(ev_buf, 132, 64, false);
            ev.query = rd_cstr_clean(ev_buf, 196, 256, false);
            let plen = (ev.payload_len as usize).min(1596);
            ev.payload = rd_cstr_clean(ev_buf, 452, if plen > 0 { plen } else { 1596 }, true);
        } else {
            // Verified v2 ABI: no 28-byte PTECA block at 48..75
            ev.harness = rd_cstr_clean(ev_buf, 48, 24, false);
            ev.event = rd_cstr_clean(ev_buf, 72, 32, false);
            ev.session = rd_cstr_clean(ev_buf, 104, 64, false);
            ev.query = rd_cstr_clean(ev_buf, 168, 256, false);
            let plen = (ev.payload_len as usize).min(1624);
            ev.payload = rd_cstr_clean(ev_buf, 424, if plen > 0 { plen } else { 1624 }, true);
        }
        events.push(ev);
    }

    Some((hdr, events))
}

fn read_prefix(path: &Path, len: usize) -> Option<(Vec<u8>, u64)> {
    let meta = fs::metadata(path).ok()?;
    let size = meta.len();
    let mut f = File::open(path).ok()?;
    let to_read = len.min(size as usize);
    let mut buf = vec![0u8; to_read];
    f.read_exact(&mut buf).ok()?;
    Some((buf, size))
}

pub fn inspect_slabs(dir: &Path) -> SlabStatus {
    let mut st = SlabStatus::default();
    if let Some((b, sz)) = read_prefix(&dir.join("vocab.f16"), 256) {
        st.vocab_bytes = sz;
        if b.len() >= 32 && &b[0..8] == b"ARTVOCB1" {
            st.vocab_dim = rd_u32(&b, 12);
            st.vocab_words = rd_u64(&b, 24);
        }
    }
    if let Some((b, sz)) = read_prefix(&dir.join("ngrams.f16"), 64) {
        st.ngrams_bytes = sz;
        if b.len() >= 56 && &b[0..8] == b"ARTNGR01" {
            st.ngrams_buckets = rd_u32(&b, 20);
            st.ngrams_active = rd_u64(&b, 48);
        }
    }
    if let Some((b, sz)) = read_prefix(&dir.join("mgrams.f16"), 128) {
        st.mgrams_bytes = sz;
        if b.len() >= 64 && &b[0..8] == b"ARTMGR01" {
            st.mgrams_bi = rd_u64(&b, 40);
            st.mgrams_tri = rd_u64(&b, 48);
            st.mgrams_quad = rd_u64(&b, 56);
        }
    }
    if let Some((b, sz)) = read_prefix(&dir.join("infini.idx"), 128) {
        st.infini_bytes = sz;
        if b.len() >= 32 && &b[0..8] == b"ARTINF01" {
            st.infini_tokens = rd_u64(&b, 16);
            st.infini_docs = rd_u64(&b, 24);
        }
    }
    if let Ok(meta) = fs::metadata(dir.join("vectors.f16")) {
        st.vectors_bytes = meta.len();
        let dim = if st.vocab_dim > 0 { st.vocab_dim } else { 128 };
        st.vectors_dim = dim;
        let row_bytes = (dim as u64) * 2;
        st.vectors_slots = meta.len().checked_div(row_bytes).unwrap_or(0);
    }
    st
}

/// Read-only snapshot of live Artichoke telemetry + slab headers.
pub fn load_snapshot(dir: &Path) -> ArtichokeSnapshot {
    let mut snap = ArtichokeSnapshot {
        store_dir: dir.to_path_buf(),
        slabs: inspect_slabs(dir),
        ..ArtichokeSnapshot::default()
    };
    let telem_path = dir.join("telemetry.bin");
    if let Ok(mut f) = File::open(&telem_path) {
        let mut raw = vec![0u8; TELEM_TOTAL_BYTES];
        if let Ok(n) = f.read(&mut raw) {
            if let Some((hdr, events)) = decode_telemetry_bytes(&raw[..n]) {
                snap.hdr = hdr;
                snap.events = events;
            }
        }
    }
    snap
}

/// Fetch a single memory's raw IEEE-754 F16 vector strictly read-only from `vectors.f16`.
/// Returns `dim` u16 lanes (e.g. 128 lanes = 256 bytes) when slot is in bounds and non-zero.
pub fn read_memory_f16_vec(dir: &Path, mem_id: i64, dim: usize) -> Option<Vec<u16>> {
    if mem_id <= 0 || dim == 0 || dim > 512 {
        return None;
    }
    let slot = (mem_id as u64) - 1;
    let row_bytes = (dim as u64) * 2;
    let off = slot.checked_mul(row_bytes)?;
    let mut f = File::open(dir.join("vectors.f16")).ok()?;
    let file_len = f.metadata().ok()?.len();
    if off + row_bytes > file_len {
        return None;
    }
    f.seek(SeekFrom::Start(off)).ok()?;
    let mut raw = vec![0u8; row_bytes as usize];
    f.read_exact(&mut raw).ok()?;
    let mut out = Vec::with_capacity(dim);
    let mut any_nz = false;
    for chunk in raw.chunks_exact(2) {
        let h = u16::from_le_bytes([chunk[0], chunk[1]]);
        if h != 0 {
            any_nz = true;
        }
        out.push(h);
    }
    if any_nz {
        Some(out)
    } else {
        None
    }
}

/// Longest match cap, `ART_INFINI_MAX_LEN` in xksm `artichoke.h`.
pub const INFINI_MAX_LEN: usize = 32;

/// Read-only RAM copy of `infini.idx` (`ARTINF01`): reversed per-document token ids with a 0
/// sentinel, plus the suffix array sorted by xksm's bounded comparison.
pub struct InfiniIndex {
    raw: Vec<u8>,
    n_tok: u32,
    tok_off: usize,
    sa_off: usize,
}

/// Per-position dynamic n-gram detection, mirroring xksm `art_infini_match`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InfiniMatch {
    /// Longest k such that tokens (pos-k+1 ..= pos) occur in the corpus; 0 = OOV.
    pub len: u32,
    /// Exact corpus occurrences of the longest match.
    pub occ: u32,
    /// Exact occurrences at k = 1, 2, 3, 4 (index 0..3); 0 where the order did not match.
    pub occ_k: [u32; 4],
}

impl InfiniMatch {
    /// Dynamically detected n-gram type at this token.
    pub const fn order_name(&self) -> &'static str {
        match self.len {
            0 => "OOV",
            1 => "uni",
            2 => "bi",
            3 => "tri",
            4 => "quad",
            _ => "inf",
        }
    }
}

impl InfiniIndex {
    pub fn from_bytes(raw: Vec<u8>) -> Option<Self> {
        if raw.len() < 128 || &raw[0..8] != b"ARTINF01" {
            return None;
        }
        let n = rd_u64(&raw, 16);
        let tok_off = rd_u64(&raw, 32) as usize;
        let sa_off = rd_u64(&raw, 40) as usize;
        let bytes = (n as usize).checked_mul(4)?;
        if n > u32::MAX as u64 || tok_off.checked_add(bytes)? > raw.len() || sa_off.checked_add(bytes)? > raw.len() {
            return None;
        }
        Some(Self { raw, n_tok: n as u32, tok_off, sa_off })
    }

    pub const fn n_tokens(&self) -> u32 {
        self.n_tok
    }

    #[inline]
    fn word(&self, off: usize, i: u32) -> u32 {
        let p = off + (i as usize) * 4;
        u32::from_le_bytes([self.raw[p], self.raw[p + 1], self.raw[p + 2], self.raw[p + 3]])
    }

    #[inline]
    fn tok_at(&self, pos: u32, depth: u32) -> u32 {
        let idx = pos as u64 + depth as u64;
        if idx < self.n_tok as u64 {
            self.word(self.tok_off, idx as u32)
        } else {
            0
        }
    }

    /// Narrow the suffix-array interval one token further back per step (lower and upper bound
    /// by binary search on depth k), exactly as `art_infini_match` does.
    pub fn match_at(&self, ids: &[u32], pos: usize) -> InfiniMatch {
        let mut out = InfiniMatch::default();
        if pos >= ids.len() {
            return out;
        }
        let (mut lo, mut hi) = (0u32, self.n_tok);
        for k in 0..INFINI_MAX_LEN.min(pos + 1) {
            let want = ids[pos - k];
            if want == 0 {
                break;
            }
            let d = k as u32;
            let (mut l, mut r) = (lo, hi);
            while l < r {
                let m = l + ((r - l) >> 1);
                if self.tok_at(self.word(self.sa_off, m), d) < want {
                    l = m + 1;
                } else {
                    r = m;
                }
            }
            let nlo = l;
            r = hi;
            while l < r {
                let m = l + ((r - l) >> 1);
                if self.tok_at(self.word(self.sa_off, m), d) <= want {
                    l = m + 1;
                } else {
                    r = m;
                }
            }
            if nlo >= l {
                break;
            }
            lo = nlo;
            hi = l;
            out.len = d + 1;
            out.occ = hi - lo;
            if k < 4 {
                out.occ_k[k] = hi - lo;
            }
        }
        out
    }
}

#[inline]
const fn splitmix64_step(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Exact port of xksm `art_mgram_hash_tokens` (artichoke_store.c): (key_hash, key_sig).
pub fn mgram_hash(toks: &[&str]) -> (u64, u64) {
    let order = toks.len() as u64;
    let mut h1 = 14_695_981_039_346_656_037u64 ^ order.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut h2 = 0x6a09_e667_f3bc_c908u64 ^ order.wrapping_mul(0xbb67_ae85_84ca_a73b);
    for (k, t) in toks.iter().enumerate() {
        let b = t.as_bytes();
        for &c0 in b {
            let c = c0.to_ascii_lowercase() as u64;
            h1 ^= c;
            h1 = h1.wrapping_mul(1_099_511_628_211);
            h2 = h2.wrapping_mul(1_315_423_911) ^ (c.wrapping_add(0x9e37_79b9).wrapping_add(h2 << 6).wrapping_add(h2 >> 2));
        }
        h1 ^= 0x1f;
        h1 = h1.wrapping_mul(1_099_511_628_211);
        h2 = splitmix64_step(h2 ^ ((b.len() as u64) << 8) ^ k as u64);
    }
    h1 = splitmix64_step(h1);
    h2 = splitmix64_step(h2 ^ 0xa54f_f53a_5f1d_36f1);
    (h1.max(1), h2.max(1))
}

/// Read-only RAM copy of `mgrams.f16` (`ARTMGR01`): retrospective word 2/3/4-gram context keys
/// (`art_mgram_item`, 24 B; legacy filename -- predictive M-grams are continuations G_m|G_n),
/// F16 embeddings, and a linear-probe hash of 1-based entry indices.
pub struct MgramIndex {
    raw: Vec<u8>,
    pub dim: u32,
    stride_u16: u64,
    pub n_entries: u64,
    hash_cap: u64,
    entries_off: usize,
    vecs_off: usize,
    hash_off: usize,
    /// Entries per order 2, 3, 4 and corpus token positions covered per order.
    pub counts: [u64; 3],
    pub tokens: [u64; 3],
}

/// One n-gram entry: corpus count and its row in the F16 embedding slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MgramHit {
    pub count: u32,
    pub idx: u64,
}

impl MgramIndex {
    pub fn from_bytes(raw: Vec<u8>) -> Option<Self> {
        if raw.len() < 128 || &raw[0..8] != b"ARTMGR01" || rd_u32(&raw, 8) != 1 {
            return None;
        }
        let dim = rd_u32(&raw, 12);
        let stride_u16 = rd_u32(&raw, 16) as u64;
        let n_entries = rd_u64(&raw, 24);
        let hash_cap = rd_u64(&raw, 32);
        let entries_off = rd_u64(&raw, 88) as usize;
        let vecs_off = rd_u64(&raw, 96) as usize;
        let hash_off = rd_u64(&raw, 104) as usize;
        let len = raw.len() as u64;
        let ok = dim > 0
            && stride_u16 >= dim as u64
            && hash_cap.is_power_of_two()
            && (entries_off as u64).checked_add(n_entries.checked_mul(24)?)? <= len
            && (vecs_off as u64).checked_add(n_entries.checked_mul(stride_u16 * 2)?)? <= len
            && (hash_off as u64).checked_add(hash_cap.checked_mul(4)?)? <= len;
        if !ok {
            return None;
        }
        Some(Self {
            counts: [rd_u64(&raw, 40), rd_u64(&raw, 48), rd_u64(&raw, 56)],
            tokens: [rd_u64(&raw, 64), rd_u64(&raw, 72), rd_u64(&raw, 80)],
            raw,
            dim,
            stride_u16,
            n_entries,
            hash_cap,
            entries_off,
            vecs_off,
            hash_off,
        })
    }

    /// Same probe as `art_mgrams_lookup`: start at key_hash & mask, stop at an empty (0) slot.
    pub fn lookup(&self, toks: &[&str]) -> Option<MgramHit> {
        let order = toks.len();
        if !(2..=4).contains(&order) || self.n_entries == 0 {
            return None;
        }
        let (h1, h2) = mgram_hash(toks);
        let mask = self.hash_cap - 1;
        let mut slot = h1 & mask;
        for _ in 0..self.hash_cap {
            let idx1 = rd_u32(&self.raw, self.hash_off + 4 * slot as usize) as u64;
            if idx1 == 0 {
                return None;
            }
            let idx = idx1 - 1;
            if idx < self.n_entries {
                let e = self.entries_off + 24 * idx as usize;
                if self.raw[e + 20] as usize == order && rd_u64(&self.raw, e) == h1 && rd_u64(&self.raw, e + 8) == h2 {
                    return Some(MgramHit { count: rd_u32(&self.raw, e + 16), idx });
                }
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// The entry's F16 embedding row (dim lanes).
    pub fn vector(&self, idx: u64) -> Vec<u16> {
        let off = self.vecs_off + (idx * self.stride_u16 * 2) as usize;
        (0..self.dim as usize).map(|i| u16::from_le_bytes([self.raw[off + 2 * i], self.raw[off + 2 * i + 1]])).collect()
    }
}

type MgramCache = Option<(PathBuf, u64, std::time::SystemTime, std::sync::Arc<MgramIndex>)>;

/// Load `mgrams.f16` once; reload only when its size or mtime changes.
pub fn mgrams_cached(dir: &Path) -> Option<std::sync::Arc<MgramIndex>> {
    static CACHE: std::sync::Mutex<MgramCache> = std::sync::Mutex::new(None);
    let path = dir.join("mgrams.f16");
    let meta = fs::metadata(&path).ok()?;
    let mtime = meta.modified().ok()?;
    let mut g = CACHE.lock().ok()?;
    if let Some((p, sz, mt, idx)) = g.as_ref() {
        if *p == path && *sz == meta.len() && *mt == mtime {
            return Some(idx.clone());
        }
    }
    let idx = std::sync::Arc::new(MgramIndex::from_bytes(fs::read(&path).ok()?)?);
    *g = Some((path, meta.len(), mtime, idx.clone()));
    Some(idx)
}

type InfiniCache =Option<(PathBuf, u64, std::time::SystemTime, std::sync::Arc<InfiniIndex>)>;

/// Load `infini.idx` once and keep it until its size or mtime changes (xksm rebuilds it in place).
pub fn infini_cached(dir: &Path) -> Option<std::sync::Arc<InfiniIndex>> {
    static CACHE: std::sync::Mutex<InfiniCache> = std::sync::Mutex::new(None);
    let path = dir.join("infini.idx");
    let meta = fs::metadata(&path).ok()?;
    let mtime = meta.modified().ok()?;
    let mut g = CACHE.lock().ok()?;
    if let Some((p, sz, mt, idx)) = g.as_ref() {
        if *p == path && *sz == meta.len() && *mt == mtime {
            return Some(idx.clone());
        }
    }
    let idx = std::sync::Arc::new(InfiniIndex::from_bytes(fs::read(&path).ok()?)?);
    *g = Some((path, meta.len(), mtime, idx.clone()));
    Some(idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_v2_and_v3_telemetry_abi() {
        for ver in [2u32, 3u32] {
            let mut raw = vec![0u8; TELEM_TOTAL_BYTES];
            raw[0..8].copy_from_slice(b"ARTTLM01");
            raw[8..12].copy_from_slice(&ver.to_le_bytes());
            raw[12..16].copy_from_slice(&64u32.to_le_bytes());
            raw[16..24].copy_from_slice(&1u64.to_le_bytes());
            raw[440..448].copy_from_slice(&42u64.to_le_bytes());
            if ver >= 3 {
                raw[744..752].copy_from_slice(&1000u64.to_le_bytes());
                raw[824..832].copy_from_slice(&19u64.to_le_bytes());
                raw[832..840].copy_from_slice(&7u64.to_le_bytes());
            }

            let ev = &mut raw[TELEM_HDR_BYTES..TELEM_HDR_BYTES + HOOK_EVENT_BYTES];
            ev[0..8].copy_from_slice(&1u64.to_le_bytes());
            ev[20..24].copy_from_slice(&2u32.to_le_bytes());
            let pay = b"<xks-memory-reference type=\"historical-data-only\" kv-cache=\"append-only-delta\">\n";
            ev[44..48].copy_from_slice(&(pay.len() as u32).to_le_bytes());
            if ver >= 3 {
                ev[48..52].copy_from_slice(&5u32.to_le_bytes());
                ev[72..76].copy_from_slice(&3u32.to_le_bytes());
                ev[76..79].copy_from_slice(b"omp");
                ev[100..107].copy_from_slice(b"PreTurn");
                ev[452..452 + pay.len()].copy_from_slice(pay);
            } else {
                ev[48..51].copy_from_slice(b"agy");
                ev[72..85].copy_from_slice(b"PreInvocation");
                ev[424..424 + pay.len()].copy_from_slice(pay);
            }

            let (hdr, events) = decode_telemetry_bytes(&raw).expect("valid telemetry");
            assert_eq!(hdr.version, ver);
            assert_eq!(hdr.recalls_total, 42);
            assert_eq!(events.len(), 1);
            if ver >= 3 {
                assert_eq!(hdr.pteca_tokens_ingested, 1000);
                assert_eq!(hdr.pteca_kv_prefix_preserved, 19);
                assert_eq!(hdr.pteca_kv_delta_skips, 7);
                assert_eq!(events[0].harness, "omp");
                assert_eq!(events[0].event, "PreTurn");
                assert_eq!(events[0].trigram_hits, 5);
                assert_eq!(events[0].kv_delta_skips, 3);
            } else {
                assert_eq!(events[0].harness, "agy");
                assert_eq!(events[0].event, "PreInvocation");
                assert_eq!(events[0].trigram_hits, 0);
            }
            assert!(events[0].payload.contains("kv-cache=\"append-only-delta\""));
            assert!(events[0].block.is_none());
        }
    }

    /// Build an ARTINF01 image the way xksm does (each doc reversed + 0 sentinel; suffixes sorted by
    /// the bounded comparison) and check match_at against brute-force counting at every position.
    #[test]
    fn infini_match_equals_brute_force() {
        let docs: Vec<Vec<u32>> = vec![
            vec![3, 5, 7, 9, 3, 5, 7],
            vec![5, 7, 9, 11, 5, 7, 9, 11, 13],
            vec![3, 5, 7, 9, 11, 13, 15, 17, 19],
            vec![21],
        ];
        let mut tok: Vec<u32> = Vec::new();
        for d in &docs {
            tok.extend(d.iter().rev());
            tok.push(0);
        }
        let n = tok.len() as u32;
        let at = |p: u32, d: u32| -> u32 { tok.get((p + d) as usize).copied().unwrap_or(0) };
        let mut sa: Vec<u32> = (0..n).collect();
        sa.sort_by(|&a, &b| {
            for d in 0..INFINI_MAX_LEN as u32 {
                let (va, vb) = (at(a, d), at(b, d));
                if va != vb {
                    return va.cmp(&vb);
                }
                if va == 0 {
                    break;
                }
            }
            a.cmp(&b)
        });
        let mut raw = vec![0u8; 128];
        raw[0..8].copy_from_slice(b"ARTINF01");
        raw[16..24].copy_from_slice(&(n as u64).to_le_bytes());
        raw[32..40].copy_from_slice(&128u64.to_le_bytes());
        raw[40..48].copy_from_slice(&(128 + 4 * n as u64).to_le_bytes());
        for t in &tok {
            raw.extend_from_slice(&t.to_le_bytes());
        }
        for s in &sa {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let idx = InfiniIndex::from_bytes(raw).expect("valid index");

        // brute force: occurrences of (q[pos-k+1..=pos]) in forward docs
        let count = |q: &[u32]| -> u32 {
            docs.iter()
                .map(|d| d.windows(q.len()).filter(|w| *w == q).count() as u32)
                .sum()
        };
        let query = [1u32, 3, 5, 7, 9, 11, 13, 15, 2, 5, 7];
        let mut seen = [0u32; 6];
        for pos in 0..query.len() {
            let m = idx.match_at(&query, pos);
            let mut want_len = 0u32;
            for k in 1..=pos + 1 {
                if count(&query[pos + 1 - k..=pos]) > 0 {
                    want_len = k as u32;
                } else {
                    break;
                }
            }
            assert_eq!(m.len, want_len, "len at pos {pos}");
            if want_len > 0 {
                assert_eq!(m.occ, count(&query[pos + 1 - want_len as usize..=pos]), "occ at pos {pos}");
            }
            for k in 1..=4usize.min(want_len as usize) {
                assert_eq!(m.occ_k[k - 1], count(&query[pos + 1 - k..=pos]), "occ_k{k} at pos {pos}");
            }
            seen[(m.len as usize).min(5)] += 1;
        }
        // the query exercises OOV, uni, bi, and >= quad (inf) detections
        assert!(seen[0] > 0 && seen[1] > 0 && seen[2] > 0 && seen[5] > 0, "{seen:?}");
    }

    /// xksm writes slot (pos++ & 31); after 37 writes of values 1..=37 the ring read oldest first
    /// must be 6..=37 (the cursor 37 points at slot 5, the oldest surviving write).
    /// Golden values from xksm's own art_mgram_hash_tokens, compiled verbatim under tcc.
    #[test]
    fn mgram_hash_matches_xksm_c() {
        assert_eq!(mgram_hash(&["private", "xksm"]), (0x046f_9e22_274a_7ebb, 0x3528_2d08_5285_c09d));
        assert_eq!(mgram_hash(&["src", "core", "src"]), (0x328c_78d4_26e6_f125, 0x6573_0881_bedc_8d5d));
        assert_eq!(mgram_hash(&["cat", "CMakeLists", "txt", "eof"]), (0x17d3_d8ed_89c5_285e, 0xdfaf_e03e_5fb9_7128));
    }

    /// Build a 2-entry table with a forced hash collision chain and check probe + vector fetch.
    #[test]
    fn mgram_lookup_probes_and_fetches_vector() {
        let (dim, stride, cap) = (4u32, 4u64, 8u64);
        let keys: [&[&str]; 2] = [&["alpha", "beta"], &["gamma", "delta", "eps"]];
        let mut raw = vec![0u8; 128];
        raw[0..8].copy_from_slice(b"ARTMGR01");
        raw[8..12].copy_from_slice(&1u32.to_le_bytes());
        raw[12..16].copy_from_slice(&dim.to_le_bytes());
        raw[16..20].copy_from_slice(&(stride as u32).to_le_bytes());
        raw[24..32].copy_from_slice(&2u64.to_le_bytes());
        raw[32..40].copy_from_slice(&cap.to_le_bytes());
        let (eo, vo) = (128u64, 128u64 + 48);
        let ho = vo + 2 * stride * 2;
        raw[88..96].copy_from_slice(&eo.to_le_bytes());
        raw[96..104].copy_from_slice(&vo.to_le_bytes());
        raw[104..112].copy_from_slice(&ho.to_le_bytes());
        raw.resize((ho + cap * 4) as usize, 0);
        for (i, k) in keys.iter().enumerate() {
            let (h1, h2) = mgram_hash(k);
            let e = (eo as usize) + 24 * i;
            raw[e..e + 8].copy_from_slice(&h1.to_le_bytes());
            raw[e + 8..e + 16].copy_from_slice(&h2.to_le_bytes());
            raw[e + 16..e + 20].copy_from_slice(&(10 + i as u32).to_le_bytes());
            raw[e + 20] = k.len() as u8;
            for d in 0..dim as usize {
                let o = vo as usize + (i * stride as usize + d) * 2;
                raw[o..o + 2].copy_from_slice(&(0x3c00u16 + (i * 16 + d) as u16).to_le_bytes());
            }
            let mut slot = h1 & (cap - 1);
            while rd_u32(&raw, (ho + 4 * slot) as usize) != 0 {
                slot = (slot + 1) & (cap - 1);
            }
            raw[(ho + 4 * slot) as usize..(ho + 4 * slot) as usize + 4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        }
        let ix = MgramIndex::from_bytes(raw).expect("valid table");
        assert_eq!(ix.lookup(&["alpha", "beta"]), Some(MgramHit { count: 10, idx: 0 }));
        assert_eq!(ix.lookup(&["gamma", "delta", "eps"]), Some(MgramHit { count: 11, idx: 1 }));
        assert_eq!(ix.lookup(&["beta", "alpha"]), None);
        assert_eq!(ix.lookup(&["alpha", "beta", "x"]), None);
        assert_eq!(ix.vector(1), vec![0x3c10, 0x3c11, 0x3c12, 0x3c13]);
    }

    #[test]
    fn latency_ring_reads_oldest_first() {
        let mut raw = vec![0u8; 4 * TELEM_HIST];
        for v in 1u32..=37 {
            let slot = ((v - 1) as usize) & (TELEM_HIST - 1);
            raw[4 * slot..4 * slot + 4].copy_from_slice(&v.to_le_bytes());
        }
        let ring = rd_ring(&raw, 0, 37);
        assert_eq!(ring, (6u32..=37).collect::<Vec<_>>());
    }

    #[test]
    fn decode_v4_hook_event_and_reject_v3_lookalikes() {
        let mut raw = vec![0u8; TELEM_TOTAL_BYTES];
        raw[0..8].copy_from_slice(b"ARTTLM01");
        raw[8..12].copy_from_slice(&3u32.to_le_bytes());
        raw[12..16].copy_from_slice(&64u32.to_le_bytes());
        raw[16..24].copy_from_slice(&2u64.to_le_bytes());
        let pay = b"<xks-memory-reference type=\"historical-data-only\" delivery=\"hook-context\">\n";

        // slot 0: v3 event whose harness fills all 24 bytes (bytes 84..87 = ASCII "xyzw")
        let e3 = &mut raw[TELEM_HDR_BYTES..TELEM_HDR_BYTES + HOOK_EVENT_BYTES];
        e3[0..8].copy_from_slice(&1u64.to_le_bytes());
        e3[76..100].copy_from_slice(b"abcdefghijklmnopqrstuvwx");
        e3[100..111].copy_from_slice(b"PostToolUse");

        // slot 1: v4 event, phase 3 (post-tool)
        let o = TELEM_HDR_BYTES + HOOK_EVENT_BYTES;
        let e4 = &mut raw[o..o + HOOK_EVENT_BYTES];
        e4[0..8].copy_from_slice(&2u64.to_le_bytes());
        e4[44..48].copy_from_slice(&(pay.len() as u32).to_le_bytes());
        e4[76..80].copy_from_slice(&4321u32.to_le_bytes());
        e4[80..84].copy_from_slice(&517u32.to_le_bytes());
        e4[84..88].copy_from_slice(&(0xA500_0003u32).to_le_bytes());
        for (i, b) in e4[88..120].iter_mut().enumerate() {
            *b = i as u8 + 1;
        }
        e4[120..123].copy_from_slice(b"omp");
        e4[144..151].copy_from_slice(b"context");
        e4[176..181].copy_from_slice(b"s-123");
        e4[496..496 + pay.len()].copy_from_slice(pay);

        let (_, events) = decode_telemetry_bytes(&raw).expect("valid telemetry");
        assert_eq!(events.len(), 2);
        let v4 = &events[0];
        let blk = v4.block.expect("v4 block");
        assert_eq!((blk.len, blk.tokens, blk.phase), (4321, 517, 3));
        assert_eq!(blk.phase_name(), "post-tool");
        assert_eq!(blk.sha256[0], 1);
        assert_eq!(blk.sha256[31], 32);
        assert_eq!((v4.harness.as_str(), v4.event.as_str(), v4.session.as_str()), ("omp", "context", "s-123"));
        assert!(v4.payload.contains("delivery=\"hook-context\""));
        let v3 = &events[1];
        assert!(v3.block.is_none());
        assert_eq!(v3.harness, "abcdefghijklmnopqrstuvwx");
        assert_eq!(v3.event, "PostToolUse");
    }

    #[test]
    fn decode_live_v4_without_marker_matches_c_ffi_layout() {
        use crate::ffi::xksm_hook_event;
        use std::ffi::c_char;

        let mut raw = vec![0u8; TELEM_TOTAL_BYTES];
        raw[0..8].copy_from_slice(b"ARTTLM01");
        raw[8..12].copy_from_slice(&4u32.to_le_bytes());
        raw[12..16].copy_from_slice(&64u32.to_le_bytes());
        raw[16..24].copy_from_slice(&1u64.to_le_bytes());

        let mut ce: xksm_hook_event = unsafe { std::mem::zeroed() };
        ce.seq = 1;
        ce.timestamp_us = 1_796_520_000_000_000;
        ce.latency_us = 54_200;
        ce.memories_injected = 3;
        ce.chars_injected = 2_840;
        ce.block_len = 2_840;
        ce.block_tokens = 710;
        ce.phase = 4; // plain pre-turn without 0xA5 high-byte marker
        for (i, b) in ce.block_sha256.iter_mut().enumerate() {
            // Deliberately fill with non-ASCII high bytes that would garble text if mis-offset
            *b = 0x80u8.wrapping_add((i as u8).wrapping_mul(7));
        }
        let copy_cstr = |dst: &mut [c_char], s: &[u8]| {
            for (d, &b) in dst.iter_mut().zip(s.iter()) {
                *d = b as c_char;
            }
        };
        copy_cstr(&mut ce.harness, b"agy");
        copy_cstr(&mut ce.event, b"PreInvocation");
        copy_cstr(&mut ce.session, b"9731dd5e-d661-4bba-99fb-f53227add457");
        copy_cstr(&mut ce.query, b"fix garbled deep token inspection\tnow");
        let pay = b"<xks-memory-reference type=\"historical-data-only\" delivery=\"hook-context\">\n\
[2026-12-06T02:14:53.000-06:00 | agy | user | session 9731dd5e | memory 178300] test body\n\
</xks-memory-reference>\n";
        copy_cstr(&mut ce.payload, pay);
        ce.payload_len = pay.len() as u32;

        let ce_bytes = unsafe {
            std::slice::from_raw_parts(
                (&ce as *const xksm_hook_event) as *const u8,
                std::mem::size_of::<xksm_hook_event>(),
            )
        };
        assert_eq!(ce_bytes.len(), HOOK_EVENT_BYTES);
        raw[TELEM_HDR_BYTES..TELEM_HDR_BYTES + HOOK_EVENT_BYTES].copy_from_slice(ce_bytes);

        let (hdr, events) = decode_telemetry_bytes(&raw).expect("valid v4 telemetry");
        assert_eq!(hdr.version, 4);
        assert_eq!(events.len(), 1);
        let ev = &events[0];
        assert_eq!(ev.harness, "agy");
        assert_eq!(ev.event, "PreInvocation");
        assert_eq!(ev.session, "9731dd5e-d661-4bba-99fb-f53227add457");
        assert_eq!(ev.query, "fix garbled deep token inspection now");
        assert!(!ev.harness.contains('\u{FFFD}'));
        assert!(!ev.event.contains('\u{FFFD}'));
        assert!(ev.payload.contains("delivery=\"hook-context\""));
        let blk = ev.block.expect("v4 block metadata decoded");
        assert_eq!((blk.len, blk.tokens, blk.phase), (2_840, 710, 4));
        assert_eq!(blk.phase_name(), "pre-turn");
        assert_eq!(blk.sha256, ce.block_sha256);
    }
}

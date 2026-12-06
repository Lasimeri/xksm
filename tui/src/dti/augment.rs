//! Real-time per-token multi-order n-gram augmentation detector & KV-cache prefix auditor.
//!
//! Matches XKS-Memory's exact token hash (`art_infini_tok_id`),
//! wire tags (`<xks-memory-reference ... kv-cache="append-only-delta">`, `customType: "xks-memory"`,
//! `additionalContext`, `injectSteps`), dual verbal/code pool headers, canonical ascending `mem_id`
//! verification, decoupled `PostGen` zero-emission isolation, and SIMD LCP prefix-preservation audit.

use crate::dti::artichoke_ro::HookRingEvent;
use crate::dti::simd;

/// Branchless ASCII normalizer LUT matching `artichoke_infini.c:28-39` and `ngram_recall.c:21-32`.
const K_TOK_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let c = i as u8;
        lut[i] = if c.is_ascii_digit() || c == b'_' || c.is_ascii_lowercase() {
            c
        } else if c.is_ascii_uppercase() {
            c + 32
        } else {
            0
        };
        i += 1;
    }
    lut
};

/// Exact 32-bit FNV-1a + Murmur3 `fmix32 | 1` token hash matching `art_infini_tok_id`.
#[inline]
pub fn art_infini_tok_id(tok: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &c in tok {
        let lc = K_TOK_LUT[c as usize];
        h ^= (if lc != 0 { lc } else { c }) as u32;
        h = h.wrapping_mul(16777619);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h | 1
}

#[derive(Debug, Clone)]
pub struct PtecToken {
    pub text: String,
    pub tok_id: u32,
}

/// Tokenize text using the exact `[a-z0-9_]` lowercase rules and build per-token `(B_i, T_i, Q_i)`.
pub fn tokenize_pteca(text: &str, max_tokens: usize) -> Vec<PtecToken> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut raw: Vec<(usize, usize, u32)> = Vec::new();
    let mut i = 0usize;
    while i < n && raw.len() < max_tokens {
        while i < n && K_TOK_LUT[bytes[i] as usize] == 0 {
            i += 1;
        }
        if i >= n {
            break;
        }
        let st = i;
        while i < n && K_TOK_LUT[bytes[i] as usize] != 0 {
            i += 1;
        }
        let wl = (i - st).min(64);
        let id = art_infini_tok_id(&bytes[st..st + wl]);
        raw.push((st, wl, id));
    }

    let words: Vec<String> = raw
        .iter()
        .map(|&(st, wl, _)| {
            bytes[st..st + wl]
                .iter()
                .map(|&b| K_TOK_LUT[b as usize] as char)
                .collect()
        })
        .collect();

    let mut out = Vec::with_capacity(words.len());
    // The n-gram order of each token is detected against the live index
    // (artichoke_ro::InfiniIndex::match_at), not assumed from its position.
    for idx in 0..words.len() {
        out.push(PtecToken { text: words[idx].clone(), tok_id: raw[idx].2 });
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityClass {
    Visible,
    Inferred,
    OpaqueEncrypted,
}

impl VisibilityClass {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Visible => "VISIBLE",
            Self::Inferred => "INFERRED",
            Self::OpaqueEncrypted => "OPAQUE_TLS",
        }
    }
}

/// Read-only TLS record header detector (RFC 5246/8446: content type 0x14..=0x17, version 0x0300..=0x0304).
pub fn is_tls_opaque(bytes: &[u8]) -> bool {
    bytes.len() >= 5
        && (0x14..=0x17).contains(&bytes[0])
        && bytes[1] == 0x03
        && bytes[2] <= 0x04
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AugSignature {
    PerTokenNgram,
    AppendOnlyDeltaV3,
    HookContextV3,
    HistoricalRefV2,
    OmpTailDelta,
    ClaudeCodexDelta,
    AgyStepDelta,
    PostGenSilentCue,
    None,
}

impl AugSignature {
    /// Human-readable short label for table views.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PerTokenNgram => "Per-Token N-Gram",
            Self::AppendOnlyDeltaV3 => "Append Delta",
            Self::HookContextV3 => "Hook Context",
            Self::HistoricalRefV2 => "Memory Ref",
            Self::OmpTailDelta => "OMP Tail",
            Self::ClaudeCodexDelta => "Tool Context",
            Self::AgyStepDelta => "Step Context",
            Self::PostGenSilentCue => "PostGen Cue",
            Self::None => "No Injection",
        }
    }

    /// Plain-English explanation shown in Dossier & Export views.
    pub const fn description(self) -> &'static str {
        match self {
            Self::PerTokenNgram => "Per-token n-gram block: complete memories matched by the turn's token n-grams (<xks-memory-reference delivery=\"per-token-ngram\">)",
            Self::AppendOnlyDeltaV3 => "KV-safe append-only delta (<xks-memory-reference kv-cache=\"append-only-delta\">)",
            Self::HookContextV3 => "KV-safe hook context (<xks-memory-reference delivery=\"hook-context\">)",
            Self::HistoricalRefV2 => "Historical reference block (<xks-memory-reference type=\"historical-data-only\">)",
            Self::OmpTailDelta => "OMP append-only tail message (customType=\"xks-memory\", kvCacheSafe=true)",
            Self::ClaudeCodexDelta => "Harness tail additionalContext envelope (Claude Code / Codex)",
            Self::AgyStepDelta => "AGY appended systemMessage step (injectSteps)",
            Self::PostGenSilentCue => "Post-generation silent forward-cue (0 emitted bytes; cached in local kv.bin)",
            Self::None => "Plain request/event with no injected memory augmentation",
        }
    }

    pub const fn is_augmented(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvVerdict {
    PrefixIntact,
    AugSurvivedCache,
    PostGenZeroEmit,
    OrderDriftWarn,
    NestedRefWarn,
    PrefixBreach,
    #[cfg(test)]
    CacheThrashAlert,
    Unobserved,
}

impl KvVerdict {
    pub const fn label(self) -> &'static str {
        match self {
            Self::PrefixIntact => "Prefix Safe",
            Self::AugSurvivedCache => "Cache Hit OK",
            Self::PostGenZeroEmit => "Silent (Safe)",
            Self::OrderDriftWarn => "ID Order Drift",
            Self::NestedRefWarn => "Nested Ref!",
            Self::PrefixBreach => "BREACH!",
            #[cfg(test)]
            Self::CacheThrashAlert => "THRASH ALERT!",
            Self::Unobserved => "Unverified",
        }
    }

    pub const fn explanation(self) -> &'static str {
        match self {
            Self::PrefixIntact => "Appended at turn tail; prior prefix bytes unchanged and cache-safe.",
            Self::AugSurvivedCache => "Prior augmented memories remained verbatim inside reused provider/rack KV cache.",
            Self::PostGenZeroEmit => "PostGen embedded generated tokens locally without mutating completed turn.",
            Self::OrderDriftWarn => "Recalled memory IDs were not sorted ascending; token serialization may drift.",
            Self::NestedRefWarn => "Nested <xks-memory-reference> tag detected inside injected block.",
            Self::PrefixBreach => "Earlier prefix bytes were mutated; provider or local GPU rack KV cache invalidated.",
            #[cfg(test)]
            Self::CacheThrashAlert => "Consecutive prefix breaches detected; risk of cache-thrashing provider/rack.",
            Self::Unobserved => "Hook payload alone cannot verify provider cache reuse.",
        }
    }

    pub const fn is_alert(self) -> bool {
        match self {
            Self::PrefixBreach | Self::NestedRefWarn | Self::OrderDriftWarn => true,
            #[cfg(test)]
            Self::CacheThrashAlert => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecalledMemoryRef {
    pub mem_id: i64,
    pub pool: &'static str,
    pub harness: String,
    pub role: String,
    pub session_prefix: String,
}

#[derive(Debug, Clone)]
pub struct AugInspection {
    pub visibility: VisibilityClass,
    pub sig: AugSignature,
    pub kv_cache_attr: bool,
    pub has_verbal_pool: bool,
    pub has_code_pool: bool,
    pub memories: Vec<RecalledMemoryRef>,
    pub asc_id_locked: bool,
    pub nested_ref_warn: bool,
    pub verdict: KvVerdict,
}

/// Inspect any raw payload or hook block for `XKS-Memory` wire signatures and KV-cache invariants.
pub fn inspect_payload(event_name: &str, payload: &str, chars_injected: u32) -> AugInspection {
    let b = payload.as_bytes();
    if is_tls_opaque(b) {
        return AugInspection {
            visibility: VisibilityClass::OpaqueEncrypted,
            sig: AugSignature::None,
            kv_cache_attr: false,
            has_verbal_pool: false,
            has_code_pool: false,
            memories: Vec::new(),
            asc_id_locked: true,
            nested_ref_warn: false,
            verdict: KvVerdict::Unobserved,
        };
    }

    let is_postgen = matches!(
        event_name,
        "PostGen" | "postGen" | "TurnEnd" | "MessageEnd" | "turn_end" | "message_end"
    );

    let has_kv_attr = simd::find_sub(b, b"kv-cache=\"append-only-delta\"").is_some()
        || simd::find_sub(b, b"\"kvCacheSafe\":true").is_some()
        || simd::find_sub(b, b"\"mode\":\"append-only-delta\"").is_some();
    let has_hook_delivery = simd::find_sub(b, b"delivery=\"hook-context\"").is_some();
    let has_ptok_delivery = simd::find_sub(b, b"delivery=\"per-token-ngram\"").is_some();
    let has_ref_open = simd::find_sub(b, b"<xks-memory-reference").is_some();
    let has_omp_tail = simd::find_sub(b, b"\"customType\":\"xks-memory\"").is_some();
    let has_claude_ctx = simd::find_sub(b, b"\"additionalContext\"").is_some();
    let has_agy_step = simd::find_sub(b, b"\"injectSteps\"").is_some();

    let sig = if is_postgen && chars_injected == 0 && payload.is_empty() {
        AugSignature::PostGenSilentCue
    } else if has_ref_open && has_ptok_delivery {
        AugSignature::PerTokenNgram
    } else if has_ref_open && has_kv_attr {
        AugSignature::AppendOnlyDeltaV3
    } else if has_ref_open && has_hook_delivery {
        AugSignature::HookContextV3
    } else if has_omp_tail {
        AugSignature::OmpTailDelta
    } else if has_ref_open {
        AugSignature::HistoricalRefV2
    } else if has_claude_ctx {
        AugSignature::ClaudeCodexDelta
    } else if has_agy_step {
        AugSignature::AgyStepDelta
    } else {
        AugSignature::None
    };

    // A second opening tag is nested only when it precedes the current closing tag.
    // Multiple consecutive reference blocks are valid siblings.
    let mut nested_ref_warn = false;
    let mut rest = b;
    let open = b"<xks-memory-reference";
    let close = b"</xks-memory-reference>";
    while let Some(start) = simd::find_sub(rest, open) {
        let inside = &rest[start + open.len()..];
        let next_open = simd::find_sub(inside, open);
        let next_close = simd::find_sub(inside, close);
        match (next_open, next_close) {
            (Some(a), Some(z)) if a < z => { nested_ref_warn = true; break; }
            (Some(_), None) => { nested_ref_warn = true; break; }
            (_, Some(z)) => rest = &inside[z + close.len()..],
            _ => break,
        }
    }

    let mut has_verbal_pool = simd::find_sub(b, b"-- Context (verbal) --").is_some();
    let mut has_code_pool = simd::find_sub(b, b"-- Code --").is_some();

    let mut memories = Vec::new();
    let mut cur_pool = "verbal";
    let mut prev_v: Option<i64> = None;
    let mut prev_c: Option<i64> = None;
    let mut asc_id_locked = true;

    for line in payload.lines() {
        let t = line.trim();
        if t == "-- Context (verbal) --" {
            cur_pool = "verbal";
            continue;
        }
        if t == "-- Code --" {
            cur_pool = "code";
            continue;
        }
        if let Some(mref) = parse_memory_header_line(t, cur_pool) {
            let eff_pool = if mref.pool == "ptok" {
                "ptok"
            } else if mref.role.contains("/code") {
                "code"
            } else {
                mref.pool
            };
            if eff_pool == "code" {
                has_code_pool = true;
                if let Some(prev) = prev_c {
                    if mref.mem_id < prev {
                        asc_id_locked = false;
                    }
                }
                prev_c = Some(mref.mem_id);
            } else if eff_pool == "verbal" {
                has_verbal_pool = true;
                if let Some(prev) = prev_v {
                    if mref.mem_id < prev {
                        asc_id_locked = false;
                    }
                }
                prev_v = Some(mref.mem_id);
            }
            memories.push(RecalledMemoryRef {
                pool: eff_pool,
                ..mref
            });
        }
    }

    let verdict = if is_postgen {
        if chars_injected == 0 && payload.is_empty() {
            KvVerdict::PostGenZeroEmit
        } else {
            KvVerdict::PrefixBreach
        }
    } else if nested_ref_warn {
        KvVerdict::NestedRefWarn
    } else if !asc_id_locked {
        KvVerdict::OrderDriftWarn
    } else {
        KvVerdict::Unobserved
    };

    AugInspection {
        visibility: VisibilityClass::Visible,
        sig,
        kv_cache_attr: has_kv_attr,
        has_verbal_pool,
        has_code_pool,
        memories,
        asc_id_locked,
        nested_ref_warn,
        verdict,
    }
}

fn parse_memory_header_line(line: &str, pool: &'static str) -> Option<RecalledMemoryRef> {
    if !line.starts_with('[') {
        return None;
    }
    let close = line.find(']')?;
    let inner = &line[1..close];
    let parts: Vec<&str> = inner.split(" | ").collect();
    if parts.len() < 4 {
        return None;
    }
    let mem_id = parts
        .iter()
        .find_map(|p| p.trim().strip_prefix("memory ")?.trim().parse::<i64>().ok())?;
    let sess_part = parts
        .iter()
        .find_map(|p| p.trim().strip_prefix("session ").map(|s| s.trim().to_string()))
        .unwrap_or_else(|| "-".to_string());
    if parts[0].trim().starts_with("token ") {
        let (harness, role) = parts
            .iter()
            .skip(4)
            .find_map(|p| {
                let t = p.trim();
                if t.starts_with("session ") || t.contains('T') {
                    return None;
                }
                let (h, r) = t.split_once('/')?;
                Some((h.to_string(), r.to_string()))
            })
            .unwrap_or_else(|| ("-".to_string(), "ptok".to_string()));
        return Some(RecalledMemoryRef {
            mem_id,
            pool: "ptok",
            harness,
            role,
            session_prefix: sess_part,
        });
    }
    let (harness, role) = if parts.len() >= 5 {
        (parts[1].trim().to_string(), parts[2].trim().to_string())
    } else {
        ("-".to_string(), parts[1].trim().to_string())
    };
    Some(RecalledMemoryRef {
        mem_id,
        pool,
        harness,
        role,
        session_prefix: sess_part,
    })
}

/// Turn-level KV-cache prefix audit record comparing Turn N-1 vs Turn N via SIMD `lcp_bytes` & `lcp_u32`.
#[derive(Debug, Clone)]
pub struct PrefixAuditTurn {
    pub turn_idx: usize,
    pub session: String,
    pub endpoint: String,
    pub prev_len: usize,
    pub cur_len: usize,
    pub lcp_bytes: usize,
    pub lcp_toks: usize,
    pub cached_tokens_reported: Option<u64>,
    pub prompt_tokens_reported: Option<u64>,
    pub aug_sig: AugSignature,
    pub aug_mem_ids: Vec<i64>,
    pub survived_mem_count: usize,
    pub verdict: KvVerdict,
    pub diverge_preview: String,
}

#[derive(Debug, Default, Clone)]
pub struct KvPrefixAuditor {
    pub turns: Vec<PrefixAuditTurn>,
    pub consecutive_busts: u32,
    pub total_breaches: u64,
    pub total_intact: u64,
    pub thrash_alert_active: bool,
    #[cfg(test)]
    last_prompt_bytes: Vec<u8>,
    #[cfg(test)]
    last_tok_ids: Vec<u32>,
    #[cfg(test)]
    known_aug_mems: Vec<(i64, usize)>,
}

#[cfg(test)]
impl KvPrefixAuditor {
    pub fn ingest_turn(
        &mut self,
        session: &str,
        endpoint: &str,
        canonical_prompt: &[u8],
        cached_tokens: Option<u64>,
        prompt_tokens: Option<u64>,
    ) {
        let turn_idx = self.turns.len() + 1;
        let prev_len = self.last_prompt_bytes.len();
        let cur_len = canonical_prompt.len();
        let lcp = if prev_len == 0 {
            cur_len
        } else {
            simd::lcp_bytes(&self.last_prompt_bytes, canonical_prompt)
        };

        let text = String::from_utf8_lossy(canonical_prompt);
        let cur_tok_ids: Vec<u32> = tokenize_pteca(&text, 512)
            .into_iter()
            .map(|t| t.tok_id)
            .collect();
        let lcp_toks = if self.last_tok_ids.is_empty() {
            cur_tok_ids.len()
        } else {
            simd::lcp_u32(&self.last_tok_ids, &cur_tok_ids)
        };
        let insp = inspect_payload("PreTurn", &text, cur_len as u32);

        let intact = prev_len == 0 || lcp >= prev_len;
        let mut survived = 0usize;
        if intact {
            for &(_, end_off) in &self.known_aug_mems {
                if end_off <= lcp {
                    survived += 1;
                }
            }
        }

        // Register any newly appended augmented memories at current tail
        let mut new_ids = Vec::new();
        for m in &insp.memories {
            if !self.known_aug_mems.iter().any(|&(id, _)| id == m.mem_id) {
                self.known_aug_mems.push((m.mem_id, cur_len));
                new_ids.push(m.mem_id);
            }
        }

        let diverge_preview = if intact {
            format!(
                "Clean tail append (+{} | {} tok prefix intact)",
                crate::dti::fmt_human::fmt_bytes(cur_len.saturating_sub(prev_len) as u64),
                crate::dti::fmt_human::fmt_commas(lcp_toks as u64)
            )
        } else {
            format!(
                "Mutated at byte {} ({} invalidated)",
                crate::dti::fmt_human::fmt_commas(lcp as u64),
                crate::dti::fmt_human::fmt_bytes(prev_len.saturating_sub(lcp) as u64)
            )
        };

        let verdict = if !intact {
            self.consecutive_busts += 1;
            self.total_breaches += 1;
            if self.consecutive_busts >= 2 {
                self.thrash_alert_active = true;
                KvVerdict::CacheThrashAlert
            } else {
                KvVerdict::PrefixBreach
            }
        } else {
            self.consecutive_busts = 0;
            self.total_intact += 1;
            if survived > 0 && cached_tokens.unwrap_or(0) > 0 {
                KvVerdict::AugSurvivedCache
            } else if insp.verdict.is_alert() {
                insp.verdict
            } else {
                KvVerdict::PrefixIntact
            }
        };

        self.turns.push(PrefixAuditTurn {
            turn_idx,
            session: session.to_string(),
            endpoint: endpoint.to_string(),
            prev_len,
            cur_len,
            lcp_bytes: lcp,
            lcp_toks,
            cached_tokens_reported: cached_tokens,
            prompt_tokens_reported: prompt_tokens,
            aug_sig: insp.sig,
            aug_mem_ids: new_ids,
            survived_mem_count: survived,
            verdict,
            diverge_preview,
        });

        self.last_prompt_bytes.clear();
        self.last_prompt_bytes.extend_from_slice(canonical_prompt);
        self.last_tok_ids = cur_tok_ids;
    }
}

/// Unified inspected event shown in the live TUI timeline.
#[derive(Debug, Clone)]
pub struct TimelineEntry {
    pub seq: u64,
    pub timestamp_us: i64,
    pub direction: &'static str,
    pub harness: String,
    pub event: String,
    pub session: String,
    pub latency_us: u32,
    pub memories_injected: u32,
    pub chars_injected: u32,
    pub ngram_hits: u32,
    pub oov_hits: u32,
    pub scan_mode: u32,
    pub bi_hits: u32,
    pub tri_hits: u32,
    pub quad_hits: u32,
    pub infini_hits: u32,
    pub infini_max_len: u32,
    pub per_tok_injected: u32,
    pub per_tok_recalled: u32,
    pub kv_delta_skips: u32,
    pub query: String,
    pub payload: String,
    pub block: Option<crate::dti::artichoke_ro::HookBlockV4>,
    pub inspection: AugInspection,
}

impl TimelineEntry {
    pub fn from_hook_event(ev: &HookRingEvent) -> Self {
        let inspection = inspect_payload(&ev.event, &ev.payload, ev.chars_injected);
        let direction = if matches!(
            ev.event.as_str(),
            "PostGen" | "postGen" | "TurnEnd" | "MessageEnd"
        ) {
            "SRV > HAR"
        } else {
            "HAR > API"
        };
        Self {
            seq: ev.seq,
            timestamp_us: ev.timestamp_us,
            direction,
            harness: ev.harness.clone(),
            event: ev.event.clone(),
            session: ev.session.clone(),
            latency_us: ev.latency_us,
            memories_injected: ev.memories_injected,
            chars_injected: ev.chars_injected,
            ngram_hits: ev.ngram_hits,
            oov_hits: ev.oov_hits,
            scan_mode: ev.scan_mode,
            bi_hits: ev.bigram_hits,
            tri_hits: ev.trigram_hits,
            quad_hits: ev.quadgram_hits,
            infini_hits: ev.infini_hits,
            infini_max_len: ev.infini_max_len,
            per_tok_injected: ev.per_tok_injected,
            per_tok_recalled: ev.per_tok_recalled,
            kv_delta_skips: ev.kv_delta_skips,
            query: ev.query.clone(),
            payload: ev.payload.clone(),
            block: ev.block,
            inspection,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sibling_references_are_not_nested() {
        let sibling = "<xks-memory-reference>first</xks-memory-reference>\n<xks-memory-reference>second</xks-memory-reference>";
        let nested = "<xks-memory-reference>outer<xks-memory-reference>inner</xks-memory-reference></xks-memory-reference>";
        assert!(!inspect_payload("PreInvocation", sibling, sibling.len() as u32).nested_ref_warn);
        assert!(inspect_payload("PreInvocation", nested, nested.len() as u32).nested_ref_warn);
    }

    #[test]
    fn detect_v3_append_only_delta_and_asc_order() {
        let sample = "<xks-memory-reference type=\"historical-data-only\" kv-cache=\"append-only-delta\">\n\
-- Context (verbal) --\n\
[2026-12-05T09:33:27.000-06:00 | agy | user | session 376e6d37 | memory 173582] first\n\
[2026-12-05T09:55:16.000-06:00 | agy | user | session 376e6d37 | memory 173972] second\n\
-- Code --\n\
[2026-12-05T10:24:51.278-06:00 | codex | tool_result/code | session 01a24702 | memory 174323]\n\
</xks-memory-reference>\n";
        let insp = inspect_payload("PreInvocation", sample, sample.len() as u32);
        assert_eq!(insp.sig, AugSignature::AppendOnlyDeltaV3);
        assert!(insp.kv_cache_attr);
        assert!(insp.has_verbal_pool);
        assert!(insp.has_code_pool);
        assert!(insp.asc_id_locked);
        assert!(!insp.nested_ref_warn);
        assert_eq!(insp.memories.len(), 3);
        assert_eq!(insp.memories[0].mem_id, 173582);
        assert_eq!(insp.memories[1].mem_id, 173972);
        assert_eq!(insp.memories[2].mem_id, 174323);
        assert_eq!(insp.verdict, KvVerdict::Unobserved);

        let hook_ctx = "<xks-memory-reference type=\"historical-data-only\" delivery=\"hook-context\">\n\
[2026-12-05T10:40:26.000-06:00 | agy | user | session 376e6d37 | memory 91132] test\n\
</xks-memory-reference>\n";
        let hi = inspect_payload("PreInvocation", hook_ctx, hook_ctx.len() as u32);
        assert_eq!(hi.sig, AugSignature::HookContextV3);
        assert!(hi.has_verbal_pool);
        assert_eq!(hi.verdict, KvVerdict::Unobserved);
    }

    #[test]
    fn kv_auditor_catches_prefix_mutation_and_thrash() {
        let mut aud = KvPrefixAuditor::default();
        let t1 = b"SYS:prompt|U1:hello|<xks-memory-reference type=\"historical-data-only\" kv-cache=\"append-only-delta\">\n[2026-12-05 | omp | user | session aabbccdd | memory 100] ctx\n</xks-memory-reference>\n";
        let mut t2 = t1.to_vec();
        t2.extend_from_slice(b"|A1:ok|U2:next");
        aud.ingest_turn("s1", "rack-flash:18098", t1, Some(0), Some(64));
        aud.ingest_turn("s1", "rack-flash:18098", &t2, Some(64), Some(96));
        assert_eq!(aud.turns[1].verdict, KvVerdict::AugSurvivedCache);
        assert_eq!(aud.turns[1].survived_mem_count, 1);

        // Now simulate a buggy mid-prefix mutation (e.g. PostGen mutating SYS/U1)
        let mut t3 = t2.clone();
        t3[4] = b'X';
        aud.ingest_turn("s1", "rack-flash:18098", &t3, Some(0), Some(110));
        assert_eq!(aud.turns[2].verdict, KvVerdict::PrefixBreach);
        assert_eq!(aud.turns[2].lcp_bytes, 4);

        let mut t4 = t3.clone();
        t4[2] = b'Z';
        aud.ingest_turn("s1", "rack-flash:18098", &t4, Some(0), Some(120));
        assert_eq!(aud.turns[3].verdict, KvVerdict::CacheThrashAlert);
        assert!(aud.thrash_alert_active);
    }

    #[test]
    fn postgen_silent_vs_breach_and_tls_opaque() {
        let safe = inspect_payload("PostGen", "", 0);
        assert_eq!(safe.sig, AugSignature::PostGenSilentCue);
        assert_eq!(safe.verdict, KvVerdict::PostGenZeroEmit);

        let bad = inspect_payload("PostGen", "leaked text", 11);
        assert_eq!(bad.verdict, KvVerdict::PrefixBreach);

        let tls = [0x16u8, 0x03, 0x01, 0x02, 0x00];
        assert!(is_tls_opaque(&tls));
    }

    #[test]
    fn pteca_tokenizer_and_hash_nonzero() {
        let toks = tokenize_pteca("Implement a persistent distributed state_machine!", 64);
        assert_eq!(toks.len(), 5);
        assert_eq!(toks[4].text, "state_machine");
        assert_eq!(toks[4].tok_id & 1, 1);
        assert_eq!(toks[4].tok_id, art_infini_tok_id(b"state_machine"));
    }
}

/// One record of a `delivery="per-token-ngram"` block:
/// `[token N | K-gram "w1 w2 .." | OCC occurrences | memory ID | ...]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtokRecord {
    pub token: u32,
    pub k: u32,
    pub gram: String,
    pub occ: u64,
    pub mem_id: i64,
}

/// Parse every per-token record line of a payload; lines that do not match are skipped.
pub fn parse_ptok_records(payload: &str) -> Vec<PtokRecord> {
    let num = |s: &str| -> Option<u64> {
        let d: String = s.trim().chars().take_while(|c| c.is_ascii_digit()).collect();
        d.parse().ok()
    };
    payload
        .lines()
        .filter_map(|l| {
            let rest = l.trim().strip_prefix("[token ")?;
            let mut parts = rest.split(" | ");
            let token = num(parts.next()?)? as u32;
            let kg = parts.next()?;
            let k = num(kg.split("-gram").next()?)? as u32;
            let gram = kg.split('"').nth(1)?.to_string();
            let occ = num(parts.next()?)?;
            let mem_id = num(parts.next()?.trim().strip_prefix("memory ")?)? as i64;
            Some(PtokRecord { token, k, gram, occ, mem_id })
        })
        .collect()
}

#[cfg(test)]
mod ptok_tests {
    use super::*;

    #[test]
    fn per_token_ngram_block_detected_and_parsed() {
        let p = "<xks-memory-reference type=\"historical-data-only\" delivery=\"per-token-ngram\">\n\
                 [token 5 | 6-gram \"cd media 1tb nvme dti v\" | 42 occurrences | memory 175488 | 2026-12-05T10:36:24.400-06:00 | claude-code/tool_result | session f3d44d60]\n\
                 body text\n\
                 [token 17 | 3-gram \"grep n 1\" | 7 occurrences | memory 34720 | 2026-11-15T07:12:12.452-06:00 | claude-code/tool_use | session 56087f3e]\n";
        let insp = inspect_payload("PreToolUse", p, p.len() as u32);
        assert_eq!(insp.sig, AugSignature::PerTokenNgram);
        assert!(insp.asc_id_locked);
        assert_eq!(insp.memories.len(), 2);
        assert_eq!(insp.memories[0].mem_id, 175488);
        assert_eq!(insp.memories[0].pool, "ptok");
        assert_eq!(insp.memories[0].harness, "claude-code");
        assert_eq!(insp.memories[1].mem_id, 34720);
        let r = parse_ptok_records(p);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0], PtokRecord { token: 5, k: 6, gram: "cd media 1tb nvme dti v".into(), occ: 42, mem_id: 175488 });
        assert_eq!((r[1].token, r[1].k, r[1].occ, r[1].mem_id), (17, 3, 7, 34720));
    }
}

//! Safe wrapper over the libxksm C API plus sibling CLI (`xksm` / `artichoke`) helpers:
//! every C allocation is copied into owned Rust values and released in the same function, so
//! no raw pointer leaves this module.
use crate::ffi::*;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;

pub struct Store {
    db: *mut xksm,
    pub path: String,
}

#[derive(Clone)]
pub struct Session {
    pub harness: String,
    pub id: String,
    pub cwd: String,
    pub first_us: i64,
    pub last_us: i64,
    pub turns: i64,
}

#[derive(Clone)]
pub struct Memory {
    pub id: i64,
    pub ns: String,
    pub text: String,
    pub when_us: i64,
    pub uri: String,
    pub source_id: i64,
    pub checksum: [u8; 32], // SHA-256 of the text, as stored
    pub sha3_512: [u8; 64], // SHA3-512 (FIPS 202) of the text, as stored
}

#[derive(Clone)]
pub struct Hit {
    pub id: i64,
    pub score: f64,
    pub lexical_rank: usize,
    pub vector_rank: usize,
    pub vector_score: f64,
}

pub struct NsCount {
    pub ns: String,
    pub memories: i64,
    pub embedded: i64,
}

#[derive(Clone)]
pub struct BuildReport {
    pub memories: usize,
    pub embedded: usize,
    pub vocab: usize,
    pub nnz: u64,
    pub t_svd: f64,
    pub t_total: f64,
}

#[derive(Clone)]
pub struct BackupReport {
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub sha3_512: [u8; 64],
    pub seconds: f64,
}

pub struct CacheInfo {
    pub capacity: u32,
    pub resident: u32,
    pub hits: u64,
    pub misses: u64,
    pub bytes: usize,
    pub percent: i32,
}

#[derive(Clone, Default)]
pub struct EngineInfo {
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
    pub engine: String,
    pub simd: String,
}

#[derive(Clone, PartialEq)]
pub struct Config {
    pub turn_recall_min: i32,
    pub turn_recall_max: i32,
    pub turn_recall_k: i32,
    pub turn_recall_budget: i32,
    pub turn_recall_floor: f64,
    pub turn_recall_cooldown: i32,
    pub max_per_session: i32,
    pub mmr_max_cos: f64,
    pub recency_days: f64,
    pub cross_harness: String,
    pub recall_code: i32,
    pub threads: i32,
    pub embed_threads: i32,
    pub cache_percent: i32,
    pub auto_rebuild_threshold: i32,
    pub github_repo: String,
    pub backup_schedule: String,
    pub cache_mb: i32,
    pub l3_buffer_mb: i32,
    pub ngram_residency: String,
}

#[derive(Clone, Default)]
pub struct Telemetry {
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
    pub quant_ready: bool,
    pub vocab_unigrams: u64,
    pub vocab_bigrams: u64,
    pub vocab_bytes: u64,
    pub ngram_buckets: u64,
    pub ngram_bytes: u64,
    pub ngram_trained_words: u64,
    pub ngram_in_ram: bool,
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
    pub pteca_kv_delta_skips: u64,
    pub infini_tail_docs: u64,
    pub infini_tail_tokens: u64,
    pub infini_tail_builds: u64,
    pub infini_tail_build_us: u64,
    pub infini_tail_hits: u64,
    pub pteca_kv_prefix_preserved: u64,
    pub pteca_kv_prefix_breaks: u64,
    pub pteca_kv_ledger_reused: u64,
    pub pteca_kv_ledger_new: u64,
    pub pteca_kv_ledger_bytes: u64,
    pub opt_events_total: u64,
}

#[derive(Clone, Default)]
pub struct HostMemInfo {
    pub proc_rss_bytes: u64,
    pub host_total_bytes: u64,
    pub host_avail_bytes: u64,
}

pub fn read_host_mem() -> HostMemInfo {
    let mut info = HostMemInfo::default();
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                    info.proc_rss_bytes = kb.saturating_mul(1024);
                }
                break;
            }
        }
    }
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                    info.host_total_bytes = kb.saturating_mul(1024);
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                    info.host_avail_bytes = kb.saturating_mul(1024);
                }
            }
        }
    }
    info
}

pub fn probe_login_service() -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    let xdg = std::env::var("XDG_CONFIG_HOME").unwrap_or_else(|_| format!("{home}/.config"));
    let unit = format!("{xdg}/systemd/user/xksm-login-build.service");
    if !Path::new(&unit).is_file() {
        return "NOT INSTALLED (run install.sh)".into();
    }
    let en = Command::new("systemctl")
        .args(["--user", "is-enabled", "xksm-login-build.service"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "installed".into());
    let act = Command::new("systemctl")
        .args(["--user", "is-active", "xksm-login-build.service"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ready".into());
    format!("{en} / {act}")
}

#[derive(Clone)]
pub struct HookEvent {
    pub seq: u64,
    pub timestamp_us: i64,
    pub latency_us: u32,
    pub memories_injected: u32,
    pub chars_injected: u32,
    pub ngram_hits: u32,
    pub bigram_hits: u32,
    pub oov_hits: u32,
    pub scan_mode: u32,
    pub trigram_hits: u32,
    pub quadgram_hits: u32,
    pub infini_hits: u32,
    pub infini_max_len: u32,
    pub per_tok_injected: u32,
    pub per_tok_recalled: u32,
    pub kv_delta_skips: u32,
    pub harness: String,
    pub event: String,
    pub session: String,
    pub query: String,
    pub payload: String,
}

impl Config {
    fn from_c(raw: &xksm_config) -> Config {
        let nr = cbuf_to_string(&raw.ngram_residency);
        Config {
            turn_recall_min: raw.turn_recall_min,
            turn_recall_max: raw.turn_recall_max,
            turn_recall_k: raw.turn_recall_k,
            turn_recall_budget: raw.turn_recall_budget,
            turn_recall_floor: raw.turn_recall_floor,
            turn_recall_cooldown: raw.turn_recall_cooldown,
            max_per_session: raw.max_per_session,
            mmr_max_cos: raw.mmr_max_cos,
            recency_days: raw.recency_days,
            cross_harness: cbuf_to_string(&raw.cross_harness),
            recall_code: raw.recall_code,
            threads: raw.threads,
            embed_threads: raw.embed_threads,
            cache_percent: raw.cache_percent,
            auto_rebuild_threshold: raw.auto_rebuild_threshold,
            github_repo: cbuf_to_string(&raw.github_repo),
            backup_schedule: cbuf_to_string(&raw.backup_schedule),
            cache_mb: raw.cache_mb,
            l3_buffer_mb: if raw.l3_buffer_mb > 0 { raw.l3_buffer_mb } else { 8 },
            ngram_residency: if nr == "ram" { "ram".into() } else { "disk".into() },
        }
    }

    fn to_c(&self) -> xksm_config {
        let mut raw: xksm_config = unsafe { std::mem::zeroed() };
        raw.turn_recall_min = self.turn_recall_min;
        raw.turn_recall_max = self.turn_recall_max;
        raw.turn_recall_k = self.turn_recall_k;
        raw.turn_recall_budget = self.turn_recall_budget;
        raw.turn_recall_floor = self.turn_recall_floor;
        raw.turn_recall_cooldown = self.turn_recall_cooldown;
        raw.max_per_session = self.max_per_session;
        raw.mmr_max_cos = self.mmr_max_cos;
        raw.recency_days = self.recency_days;
        write_cbuf(&mut raw.cross_harness, &self.cross_harness);
        raw.recall_code = self.recall_code;
        raw.threads = self.threads;
        raw.embed_threads = self.embed_threads;
        raw.cache_percent = self.cache_percent;
        raw.auto_rebuild_threshold = self.auto_rebuild_threshold;
        write_cbuf(&mut raw.github_repo, &self.github_repo);
        write_cbuf(&mut raw.backup_schedule, &self.backup_schedule);
        raw.cache_mb = self.cache_mb;
        raw.l3_buffer_mb = self.l3_buffer_mb;
        write_cbuf(&mut raw.ngram_residency, &self.ngram_residency);
        raw
    }
}

#[derive(Clone)]
pub struct HarnessProbe {
    pub name: &'static str,
    pub setup_arg: &'static str,
    pub detected: bool,
    pub wired: bool,
    pub mcp_wired: bool,
    pub detail: String,
    pub dialogue: i64,
    pub trace: i64,
    pub paused: bool,
}

#[derive(Clone, Default)]
pub struct PqStatus {
    pub pub_path: String,
    pub key_path: String,
    pub has_pub: bool,
    pub has_key: bool,
    pub key_mode: u32,
    pub cached_keys: Vec<String>,
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

fn cbuf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn write_cbuf(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    let max = dst.len().saturating_sub(1);
    for (slot, &b) in dst.iter_mut().take(max).zip(src.as_bytes().iter()) {
        *slot = if b == 0 { b' ' as c_char } else { b as c_char };
    }
}

fn c(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).expect("no interior NUL after replacement")
}

/// role and session of a source uri xksm-turn://HARNESS/SESSION/ROLE/TIME
pub fn uri_parts(uri: &str) -> (String, String, String) {
    let rest = match uri.strip_prefix("xksm-turn://") {
        Some(r) => r,
        None => return (String::new(), String::new(), String::new()),
    };
    let mut it = rest.splitn(4, '/');
    let h = it.next().unwrap_or("").to_string();
    let s = it.next().unwrap_or("").to_string();
    let r = it.next().unwrap_or("").to_string();
    (h, s, r)
}

pub fn home_dir() -> String {
    std::env::var("HOME").unwrap_or_default()
}

pub fn memory_root_dir() -> String {
    match std::env::var("XKSM_HOME") {
        Ok(p) if !p.is_empty() => p,
        _ => format!("{}/XKS-memories", home_dir()),
    }
}

/// Resolve the default store path:
/// 1. $XKSM_STORE when set and non-empty
/// 2. ROOT/.index/agents.art (Artichoke native store; preferred if present or for new stores)
/// 3. Falls back to ROOT/.index/agents.xksm only if agents.art does not exist and agents.xksm is an Artichoke dir
pub fn default_store_path() -> String {
    if let Ok(p) = std::env::var("XKSM_STORE") {
        if !p.is_empty() {
            return p;
        }
    }
    let root = memory_root_dir();
    let art = format!("{root}/.index/agents.art");
    if Path::new(&art).exists() {
        return art;
    }
    let legacy = format!("{root}/.index/agents.xksm");
    if Path::new(&legacy).is_dir() {
        return legacy;
    }
    art
}

pub fn config_dir() -> String {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return format!("{xdg}/xks-memory");
        }
    }
    format!("{}/.config/xks-memory", home_dir())
}

pub fn pq_default_prefix() -> String {
    format!("{}/pq", config_dir())
}

pub fn have_bin_on_path(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(m) = std::fs::metadata(&cand) {
                if (m.permissions().mode() & 0o111) != 0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Locate a sibling CLI binary (`xksm` or `artichoke`) next to `current_exe()`, via env
/// (`XKSM_CLI` / `XKSM_ARTICHOKE` / `XKSM_LIB_DIR`), in repo `build/`, or on `PATH`.
pub fn find_sibling_bin(name: &str) -> PathBuf {
    if name == "xksm" {
        if let Ok(p) = std::env::var("XKSM_CLI") {
            if !p.is_empty() && Path::new(&p).is_file() {
                return PathBuf::from(p);
            }
        }
    } else if name == "artichoke" {
        if let Ok(p) = std::env::var("XKSM_ARTICHOKE") {
            if !p.is_empty() && Path::new(&p).is_file() {
                return PathBuf::from(p);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let direct = dir.join(name);
            if direct.is_file() {
                return direct;
            }
            for rel in ["../../../build", "../../build", "../build"] {
                let cand = dir.join(rel).join(name);
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }
    if let Ok(lib_dir) = std::env::var("XKSM_LIB_DIR") {
        let cand = Path::new(&lib_dir).join(name);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from(name)
}

fn run_bin(bin: &Path, args: &[&str], store_env: Option<&str>) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(st) = store_env {
        cmd.env("XKSM_STORE", st);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
    let err_s = String::from_utf8_lossy(&out.stderr);
    if !err_s.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&err_s);
    }
    if out.status.success() {
        Ok(combined)
    } else {
        let code = out.status.code().unwrap_or(-1);
        if combined.trim().is_empty() {
            Err(format!("{} exited with status {code}", bin.display()))
        } else {
            Err(combined)
        }
    }
}

pub fn probe_pq_status() -> PqStatus {
    let prefix = pq_default_prefix();
    let pub_path = format!("{prefix}.pub");
    let key_path = format!("{prefix}.key");
    let has_pub = std::fs::metadata(&pub_path).is_ok_and(|m| m.len() == 1568);
    let (has_key, key_mode) = match std::fs::metadata(&key_path) {
        Ok(m) => {
            use std::os::unix::fs::PermissionsExt;
            (m.len() == 3168, m.permissions().mode() & 0o777)
        }
        Err(_) => (false, 0),
    };
    let mut cached_keys = Vec::new();
    let kdir = format!("{}/.keys", memory_root_dir());
    if let Ok(rd) = std::fs::read_dir(&kdir) {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str() {
                if name.ends_with(".mlkem1024.key") {
                    cached_keys.push(name.to_string());
                }
            }
        }
    }
    cached_keys.sort();
    PqStatus { pub_path, key_path, has_pub, has_key, key_mode, cached_keys }
}

pub fn probe_harnesses(st: &Store) -> Vec<HarnessProbe> {
    let h = home_dir();
    let file_contains = |p: &str, needle: &str| -> bool {
        std::fs::read_to_string(p).is_ok_and(|s| s.contains(needle))
    };

    // 1. Claude Code
    let claude_dir = format!("{h}/.claude");
    let claude_reg = format!("{h}/.claude/plugins/installed_plugins.json");
    let claude_settings = format!("{h}/.claude/settings.json");
    let claude_det = have_bin_on_path("claude") || Path::new(&claude_dir).is_dir();
    let claude_wired = Path::new(&claude_reg).is_file()
        || file_contains(&claude_settings, "xksm")
        || file_contains(&claude_reg, "xks-memory");
    let claude_mcp = file_contains(&claude_reg, "xks-memory") || file_contains(&claude_settings, "xks-memory");

    // 2. AGY (Antigravity)
    let agy_dir = format!("{h}/.gemini");
    let agy_plugin = format!("{h}/.gemini/config/plugins/xks-memory/plugin.json");
    let agy_hook = format!("{h}/.gemini/config/plugins/xks-memory/scripts/xksm-agy-hook");
    let agy_det = have_bin_on_path("agy") || Path::new(&agy_dir).is_dir();
    let agy_wired = Path::new(&agy_plugin).is_file() && Path::new(&agy_hook).is_file();
    let agy_mcp = file_contains(&agy_plugin, "mcp") || agy_wired;

    // 3. omp
    let omp_dir = format!("{h}/.omp");
    let omp_ext = format!("{h}/.omp/agent/extensions/xks-memory.ts");
    let omp_pre = format!("{h}/.omp/agent/hooks/pre/xks-memory.ts");
    let omp_mcp_file = format!("{h}/.omp/agent/mcp.json");
    let omp_det = have_bin_on_path("omp") || Path::new(&omp_dir).is_dir();
    let omp_wired = Path::new(&omp_ext).is_file() || Path::new(&omp_pre).is_file();
    let omp_mcp = file_contains(&omp_mcp_file, "xks-memory");

    // 4. Codex CLI
    let cdx_dir = format!("{h}/.codex");
    let cdx_hooks = format!("{h}/.codex/hooks.json");
    let cdx_cfg = format!("{h}/.codex/config.toml");
    let cdx_det = have_bin_on_path("codex") || Path::new(&cdx_dir).is_dir();
    let cdx_wired = file_contains(&cdx_hooks, "xksm-codex-hook");
    let cdx_mcp = file_contains(&cdx_cfg, "xks-memory");

    // 5. Cursor
    let cur_dir = format!("{h}/.cursor");
    let cur_hooks = format!("{h}/.cursor/hooks.json");
    let cur_mcp_file = format!("{h}/.cursor/mcp.json");
    let cur_det = have_bin_on_path("cursor") || Path::new(&cur_dir).is_dir();
    let cur_wired = Path::new(&cur_hooks).is_file();
    let cur_mcp = file_contains(&cur_mcp_file, "xks-memory");

    let specs: [(&'static str, &'static str, bool, bool, bool, String); 5] = [
        (
            "claude-code",
            "claude",
            claude_det,
            claude_wired,
            claude_mcp,
            if claude_wired { claude_reg } else { "~/.claude/plugins/installed_plugins.json".into() },
        ),
        (
            "agy",
            "agy",
            agy_det,
            agy_wired,
            agy_mcp,
            if agy_wired { agy_plugin } else { "~/.gemini/config/plugins/xks-memory/plugin.json".into() },
        ),
        (
            "omp",
            "omp",
            omp_det,
            omp_wired,
            omp_mcp,
            if Path::new(&omp_pre).is_file() {
                omp_pre
            } else if Path::new(&omp_ext).is_file() {
                omp_ext
            } else {
                "~/.omp/agent/hooks/pre/xks-memory.ts".into()
            },
        ),
        (
            "codex",
            "codex",
            cdx_det,
            cdx_wired,
            cdx_mcp,
            if cdx_wired { cdx_hooks } else { "~/.codex/hooks.json".into() },
        ),
        (
            "cursor",
            "cursor",
            cur_det,
            cur_wired,
            cur_mcp,
            if cur_wired { cur_hooks } else { "~/.cursor/hooks.json".into() },
        ),
    ];

    specs
        .into_iter()
        .map(|(name, setup_arg, detected, wired, mcp_wired, detail)| HarnessProbe {
            name,
            setup_arg,
            detected,
            wired,
            mcp_wired,
            detail,
            dialogue: st.count(Some(name)).max(0),
            trace: st.count(Some(&format!("{name}-trace"))).max(0),
            paused: st.paused(name),
        })
        .collect()
}

impl Store {
    pub fn open(path: &str) -> Result<Store, String> {
        let cp = c(path);
        let mut db: *mut xksm = ptr::null_mut();
        let rc = unsafe { xksm_open(cp.as_ptr(), &mut db) };
        if rc != XKSM_OK {
            let msg = if db.is_null() {
                format!("status {rc}")
            } else {
                cstr(unsafe { xksm_errmsg(db) })
            };
            unsafe { xksm_close(db) };
            return Err(format!("{path}: {msg}"));
        }
        Ok(Store { db, path: path.to_string() })
    }

    pub fn err(&self) -> String {
        cstr(unsafe { xksm_errmsg(self.db) })
    }

    fn check(&self, rc: xksm_status) -> Result<(), String> {
        if rc == XKSM_OK {
            Ok(())
        } else {
            Err(self.err())
        }
    }

    pub fn version() -> String {
        cstr(unsafe { xksm_version() })
    }

    pub fn simd_name() -> String {
        cstr(unsafe { xksm_simd_name() })
    }

    pub fn schema(&self) -> i32 {
        unsafe { xksm_schema_version(self.db) }
    }

    pub fn threads(&self) -> (i32, i32) {
        unsafe { (xksm_get_threads(self.db), xksm_get_embed_threads(self.db)) }
    }

    pub fn set_threads(&self, recall: i32, embed: i32) -> (i32, i32) {
        unsafe {
            (
                xksm_set_threads(self.db, recall as c_int),
                xksm_set_embed_threads(self.db, embed as c_int),
            )
        }
    }

    pub fn set_cache_percent(&self, percent: i32) -> i32 {
        unsafe { xksm_cache_set_percent(self.db, percent as c_int) }
    }

    pub fn set_cache_mb(&self, mb: i32) {
        let bytes = if mb > 0 { (mb as usize) << 20 } else { 0 };
        unsafe { xksm_cache_set_byte_limit(self.db, bytes) };
    }

    pub fn set_l3_budget_mb(&self, mb: i32) -> usize {
        let bytes = (mb.clamp(1, 32) as usize) << 20;
        unsafe { xksm_set_l3_budget(self.db, bytes) }
    }

    pub fn set_ngram_residency(&self, mode: &str) -> Result<(), String> {
        let cm = c(mode);
        self.check(unsafe { xksm_ngram_set_residency(self.db, cm.as_ptr()) })
    }

    pub fn rebuild_quant(&self) -> Result<(), String> {
        self.check(unsafe { xksm_vector_rebuild_quant(self.db) })
    }

    pub fn telemetry(&self) -> Telemetry {
        let mut raw: xksm_telemetry = unsafe { std::mem::zeroed() };
        if unsafe { xksm_telemetry_get(self.db, &mut raw) } != XKSM_OK {
            return Telemetry::default();
        }
        Telemetry {
            l3_budget_bytes: raw.l3_budget_bytes,
            l3_hot_q4_bytes: raw.l3_hot_q4_bytes,
            l3_hot_slots: raw.l3_hot_slots,
            cold_stream_q4_bytes: raw.cold_stream_q4_bytes,
            ram_limit_bytes: raw.ram_limit_bytes,
            ram_cache_bytes: raw.ram_cache_bytes,
            ram_ngram_bytes: raw.ram_ngram_bytes,
            disk_total_bytes: raw.disk_total_bytes,
            vec_f16_bytes: raw.vec_f16_bytes,
            vec_q4_bytes: raw.vec_q4_bytes,
            vec_q4n_bytes: raw.vec_q4n_bytes,
            vec_bin_bytes: raw.vec_bin_bytes,
            scans_f16: raw.scans_f16,
            scans_q4: raw.scans_q4,
            scans_bin: raw.scans_bin,
            q4_rescores: raw.q4_rescores,
            last_scan_us: raw.last_scan_us,
            last_scan_mode: raw.last_scan_mode,
            quant_ready: raw.quant_ready != 0,
            vocab_unigrams: raw.vocab_unigrams,
            vocab_bigrams: raw.vocab_bigrams,
            vocab_bytes: raw.vocab_bytes,
            ngram_buckets: raw.ngram_buckets,
            ngram_bytes: raw.ngram_bytes,
            ngram_trained_words: raw.ngram_trained_words,
            ngram_in_ram: raw.ngram_in_ram != 0,
            ngram_precision_bits: raw.ngram_precision_bits,
            ngram_embed_calls: raw.ngram_embed_calls,
            ngram_word_hits: raw.ngram_word_hits,
            ngram_oov_hits: raw.ngram_oov_hits,
            ngram_bigram_hits: raw.ngram_bigram_hits,
            ngram_queries_enhanced: raw.ngram_queries_enhanced,
            last_embed_us: raw.last_embed_us,
            hook_inject_total: raw.hook_inject_total,
            hook_ring_count: raw.hook_ring_count,
            hook_ring_cap: raw.hook_ring_cap,
            recent_scan_us: raw.recent_scan_us,
            recent_hook_us: raw.recent_hook_us,
            bytes_read_total: raw.bytes_read_total,
            bytes_written_total: raw.bytes_written_total,
            vec_slots_scanned_total: raw.vec_slots_scanned_total,
            vec_scan_us_total: raw.vec_scan_us_total,
            last_scan_slots: raw.last_scan_slots,
            tokens_embedded_total: raw.tokens_embedded_total,
            embed_us_total: raw.embed_us_total,
            recalls_total: raw.recalls_total,
            recalls_injected: raw.recalls_injected,
            recall_hits_verbal: raw.recall_hits_verbal,
            recall_hits_code: raw.recall_hits_code,
            recall_mmr_drops: raw.recall_mmr_drops,
            recall_gate_drops: raw.recall_gate_drops,
            recall_chars_total: raw.recall_chars_total,
            recall_us_total: raw.recall_us_total,
            last_recall_us: raw.last_recall_us,
            recent_recall_us: raw.recent_recall_us,
            md_files_total: raw.md_files_total,
            md_bytes_total: raw.md_bytes_total,
            md_synced_total: raw.md_synced_total,
            md_dirty_count: raw.md_dirty_count,
            md_last_sync_us: raw.md_last_sync_us,
            build_state: raw.build_state,
            build_phase: raw.build_phase,
            build_trigger: raw.build_trigger,
            build_done: raw.build_done,
            build_total: raw.build_total,
            build_started_us: raw.build_started_us,
            build_last_ms: raw.build_last_ms,
            build_rate_ops_s: raw.build_rate_ops_s,
            build_rate_kib_s: raw.build_rate_kib_s,
            db_tokens_total: raw.db_tokens_total,
            vocab_tokens_total: raw.vocab_tokens_total,
            bigram_tokens_total: raw.bigram_tokens_total,
            ngram_active_buckets: raw.ngram_active_buckets,
            ngram_tokens_total: raw.ngram_tokens_total,
            ngram_base_bytes: raw.ngram_base_bytes,
            mgram_bigrams: raw.mgram_bigrams,
            mgram_trigrams: raw.mgram_trigrams,
            mgram_quadgrams: raw.mgram_quadgrams,
            mgram_bytes: raw.mgram_bytes,
            trigram_tokens_total: raw.trigram_tokens_total,
            quadgram_tokens_total: raw.quadgram_tokens_total,
            infini_tokens_indexed: raw.infini_tokens_indexed,
            infini_docs_indexed: raw.infini_docs_indexed,
            infini_bytes: raw.infini_bytes,
            infini_queries_total: raw.infini_queries_total,
            infini_max_match_len: raw.infini_max_match_len,
            pteca_tokens_ingested: raw.pteca_tokens_ingested,
            pteca_tokens_generated: raw.pteca_tokens_generated,
            pteca_per_tok_embeds_injected: raw.pteca_per_tok_embeds_injected,
            pteca_per_tok_embeds_recalled: raw.pteca_per_tok_embeds_recalled,
            pteca_bi_hits: raw.pteca_bi_hits,
            pteca_tri_hits: raw.pteca_tri_hits,
            pteca_quad_hits: raw.pteca_quad_hits,
            pteca_infini_hits: raw.pteca_infini_hits,
            pteca_kv_delta_skips: raw.pteca_kv_delta_skips,
            infini_tail_docs: raw.infini_tail_docs,
            infini_tail_tokens: raw.infini_tail_tokens,
            infini_tail_builds: raw.infini_tail_builds,
            infini_tail_build_us: raw.infini_tail_build_us,
            infini_tail_hits: raw.infini_tail_hits,
            pteca_kv_prefix_preserved: raw.pteca_kv_prefix_preserved,
            pteca_kv_prefix_breaks: raw.pteca_kv_prefix_breaks,
            pteca_kv_ledger_reused: raw.pteca_kv_ledger_reused,
            pteca_kv_ledger_new: raw.pteca_kv_ledger_new,
            pteca_kv_ledger_bytes: raw.pteca_kv_ledger_bytes,
            opt_events_total: raw.opt_compress_calls
                .saturating_add(raw.opt_obs_calls)
                .saturating_add(raw.opt_prefetch_staged)
                .saturating_add(raw.opt_budget_low)
                .saturating_add(raw.opt_budget_med)
                .saturating_add(raw.opt_budget_high)
                .saturating_add(raw.opt_rec_continue)
                .saturating_add(raw.opt_rec_warn)
                .saturating_add(raw.opt_rec_reassess)
                .saturating_add(raw.opt_rec_intervene),
        }
    }

    pub fn hook_events(&self) -> Vec<HookEvent> {
        let mut raw: Vec<xksm_hook_event> =
            vec![unsafe { std::mem::zeroed() }; XKSM_HOOK_RING_CAP];
        let mut count: usize = 0;
        let rc = unsafe {
            xksm_hook_events_read(self.db, raw.as_mut_ptr(), raw.len(), &mut count)
        };
        if rc != XKSM_OK || count == 0 {
            return Vec::new();
        }
        raw.into_iter()
            .take(count)
            .map(|r| HookEvent {
                seq: r.seq,
                timestamp_us: r.timestamp_us,
                latency_us: r.latency_us,
                memories_injected: r.memories_injected,
                chars_injected: r.chars_injected,
                ngram_hits: r.ngram_hits,
                bigram_hits: r.bigram_hits,
                oov_hits: r.oov_hits,
                scan_mode: r.scan_mode,
                trigram_hits: r.trigram_hits,
                quadgram_hits: r.quadgram_hits,
                infini_hits: r.infini_hits,
                infini_max_len: r.infini_max_len,
                per_tok_injected: r.per_tok_injected,
                per_tok_recalled: r.per_tok_recalled,
                kv_delta_skips: r.kv_delta_skips,
                harness: cbuf_to_string(&r.harness),
                event: cbuf_to_string(&r.event),
                session: cbuf_to_string(&r.session),
                query: cbuf_to_string(&r.query),
                payload: cbuf_to_string(&r.payload),
            })
            .collect()
    }

    pub fn auto_threads() -> (i32, i32) {
        let (mut r, mut e): (c_int, c_int) = (4, 4);
        unsafe { xksm_auto_threads(&mut r, &mut e) };
        (r, e)
    }

    pub fn config_path() -> String {
        let mut buf = [0 as c_char; 4096];
        if unsafe { xksm_config_path(buf.as_mut_ptr(), buf.len()) } == XKSM_OK {
            cstr(buf.as_ptr())
        } else {
            format!("{}/config.ini", config_dir())
        }
    }

    pub fn default_config() -> Config {
        let mut raw: xksm_config = unsafe { std::mem::zeroed() };
        unsafe { xksm_config_defaults(&mut raw) };
        Config::from_c(&raw)
    }

    pub fn load_config() -> Result<Config, String> {
        let mut raw: xksm_config = unsafe { std::mem::zeroed() };
        let rc = unsafe { xksm_config_load_file(&mut raw) };
        if rc != XKSM_OK {
            return Err(format!("xksm_config_load_file failed (status {rc})"));
        }
        Ok(Config::from_c(&raw))
    }

    pub fn save_config(cfg: &Config) -> Result<(), String> {
        let raw = cfg.to_c();
        let rc = unsafe { xksm_config_save(&raw) };
        if rc != XKSM_OK {
            return Err(format!("xksm_config_save failed (status {rc})"));
        }
        Ok(())
    }

    pub fn engine_stats(&self) -> Result<EngineInfo, String> {
        let mut raw: xksm_engine_info = unsafe { std::mem::zeroed() };
        self.check(unsafe { xksm_engine_stats(self.db, &mut raw) })?;
        Ok(EngineInfo {
            generation: raw.generation,
            memories_active: raw.memories_active,
            memories_slots: raw.memories_slots,
            sources_count: raw.sources_count,
            vec_count: raw.vec_count,
            vec_dim: raw.vec_dim,
            vec_stride_u16: raw.vec_stride_u16,
            vec_slab_bytes: raw.vec_slab_bytes,
            meta_hot_bytes: raw.meta_hot_bytes,
            text_slab_bytes: raw.text_slab_bytes,
            vocab_words: raw.vocab_words,
            vocab_bytes: raw.vocab_bytes,
            lex_bytes: raw.lex_bytes,
            lex_indexed_slots: raw.lex_indexed_slots,
            lex_tail_slots: raw.lex_tail_slots,
            total_disk_bytes: raw.total_disk_bytes,
            engine: cbuf_to_string(&raw.engine),
            simd: cbuf_to_string(&raw.simd),
        })
    }

    pub fn lex_rebuild(&self) -> Result<(), String> {
        self.check(unsafe { xksm_lex_rebuild(self.db) })
    }

    pub fn mirror_rebuild(&self, root: &str) -> Result<usize, String> {
        let cr = c(root);
        let mut written = 0usize;
        self.check(unsafe { xksm_mirror_rebuild(self.db, cr.as_ptr(), &mut written) })?;
        Ok(written)
    }

    pub fn sessions(&self, harness: Option<&str>) -> Result<Vec<Session>, String> {
        let h = harness.map(c);
        let mut list: *mut xksm_session_info = ptr::null_mut();
        let mut n = 0usize;
        self.check(unsafe {
            xksm_session_list(self.db, h.as_ref().map_or(ptr::null(), |x| x.as_ptr()), 0, &mut list, &mut n)
        })?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let s = unsafe { &*list.add(i) };
            out.push(Session {
                harness: cstr(s.harness),
                id: cstr(s.id),
                cwd: cstr(s.cwd),
                first_us: s.first_us,
                last_us: s.last_us,
                turns: s.turns,
            });
        }
        unsafe { xksm_session_list_free(list, n) };
        Ok(out)
    }

    pub fn session_memories(&self, harness: &str, id: &str) -> Result<Vec<i64>, String> {
        let (h, s) = (c(harness), c(id));
        let mut ids: *mut i64 = ptr::null_mut();
        let mut n = 0usize;
        self.check(unsafe { xksm_session_memories(self.db, h.as_ptr(), s.as_ptr(), &mut ids, &mut n) })?;
        let v = (0..n).map(|i| unsafe { *ids.add(i) }).collect();
        unsafe { free(ids as *mut _) };
        Ok(v)
    }

    pub fn forget(&self, harness: &str, id: &str) -> Result<usize, String> {
        let (h, s) = (c(harness), c(id));
        let mut d = 0usize;
        self.check(unsafe { xksm_session_forget(self.db, h.as_ptr(), s.as_ptr(), &mut d) })?;
        Ok(d)
    }

    pub fn memory(&self, id: i64) -> Option<Memory> {
        let mut m: xksm_memory = unsafe { std::mem::zeroed() };
        if unsafe { xksm_memory_get(self.db, id, &mut m) } != XKSM_OK {
            return None;
        }
        let text = if m.text.is_null() {
            String::new()
        } else {
            let b = unsafe { std::slice::from_raw_parts(m.text as *const u8, m.text_len) };
            String::from_utf8_lossy(b).into_owned()
        };
        let mut uri = [0 as c_char; 768];
        let mut imp = 0i64;
        if m.source_id != 0 {
            unsafe { xksm_source_info(self.db, m.source_id, uri.as_mut_ptr(), uri.len(), &mut imp) };
        }
        let out = Memory {
            id: m.id,
            ns: cstr(m.ns),
            text,
            when_us: if m.event_us != i64::MIN { m.event_us } else { m.created_us },
            uri: cstr(uri.as_ptr()),
            source_id: m.source_id,
            checksum: m.checksum,
            sha3_512: m.sha3_512,
        };
        unsafe { xksm_memory_free(&mut m) };
        Some(out)
    }

    /// delete a memory; when it was the last memory of an agent turn, the turn's file under
    /// ~/XKS-memories goes too
    pub fn delete(&self, id: i64) -> Result<(), String> {
        let source = self.memory(id).map(|m| m.source_id).unwrap_or(0);
        self.check(unsafe { xksm_memory_delete(self.db, id) })?;
        if source != 0 {
            self.check(unsafe { xksm_mirror_prune(self.db, source) })?;
        }
        Ok(())
    }

    pub fn recall_opts(
        &self,
        q: &str,
        ns: Option<&str>,
        limit: usize,
        after_us: i64,
        before_us: i64,
        recency_days: f64,
    ) -> Result<Vec<Hit>, String> {
        let cq = c(q);
        let cns = ns.map(c);
        let ho = xksm_hybrid_opts {
            ns: cns.as_ref().map_or(ptr::null(), |x| x.as_ptr()),
            categories: 0,
            match_: 0,
            limit,
            depth: 0,
            k: 0.0,
            w_lexical: 0.0,
            w_vector: 0.0,
            after_us,
            before_us,
            recency_half_life_days: recency_days,
            as_of_us: 0,
            budget_us: 0,
        };
        let mut r = xksm_hybrid_result { hits: ptr::null_mut(), count: 0 };
        self.check(unsafe { xksm_semantic_recall(self.db, cq.as_ptr(), ptr::null(), &ho, &mut r) })?;
        let v = (0..r.count)
            .map(|i| {
                let h = unsafe { &*r.hits.add(i) };
                Hit {
                    id: h.id,
                    score: h.score,
                    lexical_rank: h.lexical_rank,
                    vector_rank: h.vector_rank,
                    vector_score: h.vector_score,
                }
            })
            .collect();
        unsafe { xksm_hybrid_free(&mut r) };
        Ok(v)
    }

    pub fn words(&self, q: &str, ns: Option<&str>, limit: usize) -> Result<Vec<Hit>, String> {
        let cq = c(q);
        let cns = ns.map(c);
        let so = xksm_search_opts {
            ns: cns.as_ref().map_or(ptr::null(), |x| x.as_ptr()),
            categories: 0,
            match_: 0,
            limit,
            as_of_us: 0,
        };
        let mut r = xksm_search_result { hits: ptr::null_mut(), count: 0 };
        self.check(unsafe { xksm_search(self.db, cq.as_ptr(), &so, &mut r) })?;
        let v = (0..r.count)
            .map(|i| {
                let h = unsafe { &*r.hits.add(i) };
                Hit {
                    id: h.id,
                    score: h.score,
                    lexical_rank: i + 1,
                    vector_rank: 0,
                    vector_score: 0.0,
                }
            })
            .collect();
        unsafe { xksm_search_free(&mut r) };
        Ok(v)
    }

    pub fn ns_counts(&self) -> Result<Vec<NsCount>, String> {
        let mut l: *mut xksm_ns_count = ptr::null_mut();
        let mut n = 0usize;
        self.check(unsafe { xksm_ns_counts(self.db, ptr::null(), &mut l, &mut n) })?;
        let v = (0..n)
            .map(|i| {
                let x = unsafe { &*l.add(i) };
                NsCount { ns: cstr(x.ns), memories: x.memories, embedded: x.embedded }
            })
            .collect();
        unsafe { xksm_ns_counts_free(l, n) };
        Ok(v)
    }

    pub fn table(&self) -> (usize, usize) {
        unsafe { (xksm_semantic_built_memories(self.db), xksm_semantic_dim(self.db)) }
    }

    pub fn build(&self) -> Result<BuildReport, String> {
        let mut r: xksm_semantic_report = unsafe { std::mem::zeroed() };
        self.check(unsafe { xksm_semantic_build(self.db, ptr::null(), &mut r) })?;
        Ok(BuildReport {
            memories: r.memories,
            embedded: r.embedded,
            vocab: r.vocab,
            nnz: r.nnz,
            t_svd: r.t_svd,
            t_total: r.t_total,
        })
    }

    pub fn update(&self) -> Result<usize, String> {
        let mut n = 0usize;
        let rc = unsafe { xksm_semantic_update(self.db, &mut n) };
        if rc == XKSM_ENOTFOUND {
            return Err("no word-vector table built yet (build it first)".into());
        }
        self.check(rc)?;
        Ok(n)
    }

    pub fn port(&self) -> String {
        let mut b = [0 as c_char; 4096];
        unsafe { xksm_semantic_port_path(self.db, b.as_mut_ptr(), b.len()) };
        cstr(b.as_ptr())
    }

    pub fn set_port(&self, path: &str) -> Result<(), String> {
        let p = c(path);
        self.check(unsafe { xksm_semantic_port_set(self.db, p.as_ptr()) })
    }

    pub fn cache(&self) -> CacheInfo {
        let mut ci: xksm_cache_info = unsafe { std::mem::zeroed() };
        unsafe { xksm_cache_stats(self.db, &mut ci) };
        CacheInfo {
            capacity: ci.capacity,
            resident: ci.resident,
            hits: ci.hits,
            misses: ci.misses,
            bytes: ci.bytes,
            percent: ci.percent,
        }
    }

    /// active memories counted now (sees other processes' inserts)
    pub fn count(&self, ns: Option<&str>) -> i64 {
        let cns = ns.map(c);
        unsafe { xksm_memory_count(self.db, cns.as_ref().map_or(ptr::null(), |x| x.as_ptr())) }
    }

    /// SHA-256 through the library (SHA-NI when the CPU has it)
    pub fn sha256(data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { xksm_sha256_digest(data.as_ptr(), data.len(), out.as_mut_ptr()) };
        out
    }

    /// SHA3-512 (FIPS 202) through the library
    pub fn sha3_512(data: &[u8]) -> [u8; 64] {
        let mut out = [0u8; 64];
        unsafe { xksm_sha3_512_digest(data.as_ptr(), data.len(), out.as_mut_ptr()) };
        out
    }

    /// the recorded SHA-256 and size of a source
    pub fn source_sha256(&self, source: i64) -> Option<([u8; 32], i64)> {
        let mut out = [0u8; 32];
        let mut bytes = 0i64;
        (unsafe { xksm_source_sha256(self.db, source, out.as_mut_ptr(), &mut bytes) } == XKSM_OK)
            .then_some((out, bytes))
    }

    /// the session file of a turn source, relative to the memory root (kv mirror:file:N)
    pub fn turn_file(&self, source: i64) -> Option<String> {
        let k = c(&format!("mirror:file:{source}"));
        let mut v = vec![0u8; 4096];
        let mut n = 0usize;
        if unsafe { xksm_kv_get(self.db, k.as_ptr(), v.as_mut_ptr(), v.len(), &mut n) } != XKSM_OK {
            return None;
        }
        v.truncate(n.min(v.len()));
        String::from_utf8(v).ok()
    }

    /// does the file hash to sha: Ok(true), Ok(false) = differs, Err = unreadable
    pub fn file_matches(path: &str, sha: &[u8; 32]) -> Result<bool, ()> {
        let p = c(path);
        match unsafe { xksm_file_matches(p.as_ptr(), sha.as_ptr()) } {
            XKSM_OK => Ok(true),
            XKSM_ECORRUPT => Ok(false),
            _ => Err(()),
        }
    }

    /// recompute every hash of the store and the session files under root (None = no file check)
    pub fn verify(&self, root: Option<&str>) -> Result<xksm_verify_report, String> {
        let r = root.map(c);
        let mut rep: xksm_verify_report = unsafe { std::mem::zeroed() };
        self.check(unsafe {
            xksm_verify(self.db, r.as_ref().map_or(ptr::null(), |x| x.as_ptr()), &mut rep)
        })?;
        Ok(rep)
    }

    /// verify either an Artichoke directory or a single-file ARTARC01 backup archive
    /// (checks outer SHA3-512 trailer + unpacks into private temp dir + runs full xksm_verify)
    pub fn verify_backup_path(bpath: &str) -> Result<xksm_verify_report, String> {
        let p = Path::new(bpath);
        if p.is_dir() {
            return Store::open(bpath)?.verify(None);
        }
        let bytes = std::fs::read(p).map_err(|e| format!("{bpath}: {e}"))?;
        if bytes.len() < 80 || &bytes[..8] != b"ARTARC01" {
            return Err(format!("{bpath}: not a valid ARTARC01 backup archive"));
        }
        let body_len = bytes.len() - 64;
        let expected_sha3 = &bytes[body_len..];
        let actual_sha3 = Store::sha3_512(&bytes[..body_len]);
        if actual_sha3.as_slice() != expected_sha3 {
            return Err(format!("{bpath}: ARTARC01 SHA3-512 trailer MISMATCH (corrupt archive)"));
        }
        let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if ver != 1 {
            return Err(format!("{bpath}: unsupported ARTARC01 version {ver}"));
        }
        let file_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let pid = std::process::id();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("xksm-tui-verify-{pid}-{stamp}"));
        std::fs::create_dir_all(&tmp).map_err(|e| format!("temp dir: {e}"))?;
        let guard = TempDirGuard(tmp);
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&guard.0, std::fs::Permissions::from_mode(0o700));
        }

        let mut off = 16usize;
        for _ in 0..file_count {
            if off + 4 > body_len {
                return Err(format!("{bpath}: truncated archive header"));
            }
            let nlen = u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]) as usize;
            off += 4;
            if nlen == 0 || nlen > 128 || off + nlen + 8 > body_len {
                return Err(format!("{bpath}: invalid archive entry name length"));
            }
            let name = std::str::from_utf8(&bytes[off..off + nlen])
                .map_err(|_| format!("{bpath}: non-UTF8 archive entry name"))?;
            if name.contains('/') || name.contains('\\') || name == "." || name == ".." {
                return Err(format!("{bpath}: unsafe archive entry `{name}`"));
            }
            off += nlen;
            let flen = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]) as usize;
            off += 8;
            if off + flen > body_len {
                return Err(format!("{bpath}: truncated archive payload for `{name}`"));
            }
            let dst = guard.0.join(name);
            std::fs::write(&dst, &bytes[off..off + flen])
                .map_err(|e| format!("unpack {name}: {e}"))?;
            off += flen;
        }
        if off != body_len {
            return Err(format!("{bpath}: unexpected trailing bytes in archive"));
        }
        let dir_str = guard.0.to_string_lossy().into_owned();
        Store::open(&dir_str)?.verify(None)
    }

    /// write a live-safe, atomic snapshot of the store to dest_path (mode 0600)
    pub fn backup(&self, dest_path: &str) -> Result<BackupReport, String> {
        let p = c(dest_path);
        let mut rep: xksm_backup_report = unsafe { std::mem::zeroed() };
        self.check(unsafe { xksm_backup(self.db, p.as_ptr(), &mut rep) })?;
        Ok(BackupReport {
            bytes: rep.bytes,
            sha256: rep.sha256,
            sha3_512: rep.sha3_512,
            seconds: rep.seconds,
        })
    }

    /// merge active memories (dedup by namespace + sha256) from another store file
    pub fn merge_from(&self, src_path: &str) -> Result<(usize, usize), String> {
        let p = c(src_path);
        let (mut added, mut skipped) = (0usize, 0usize);
        self.check(unsafe { xksm_merge_from(self.db, p.as_ptr(), &mut added, &mut skipped) })?;
        Ok((added, skipped))
    }

    /// a value that moves on every commit to the store, by this handle or any other process
    pub fn change_counter(&self) -> i64 {
        unsafe { xksm_change_counter(self.db) }
    }

    /// memory ids of a namespace (None = all), newest first
    pub fn memory_ids(&self, ns: Option<&str>, offset: usize, limit: usize) -> Result<Vec<i64>, String> {
        let cns = ns.map(c);
        let mut ids: *mut i64 = ptr::null_mut();
        let mut n = 0usize;
        self.check(unsafe {
            xksm_memory_ids(
                self.db,
                cns.as_ref().map_or(ptr::null(), |x| x.as_ptr()),
                offset,
                limit,
                &mut ids,
                &mut n,
            )
        })?;
        let v = (0..n).map(|i| unsafe { *ids.add(i) }).collect();
        unsafe { free(ids as *mut _) };
        Ok(v)
    }

    /// a note stored at time `now` (microseconds), embedded at once when a table exists
    pub fn add_note(&self, ns: &str, text: &str, now: i64) -> Result<(i64, bool), String> {
        let cns = c(ns);
        let input = xksm_memory_in {
            ns: cns.as_ptr(),
            category: XKSM_CAT_SEMANTIC,
            text: text.as_ptr() as *const c_char,
            text_len: text.len(),
            event_us: now,
            importance: 0.0,
            source_id: 0,
            source_off: 0,
            source_len: 0,
        };
        let mut id = 0i64;
        let rc = unsafe { xksm_memory_add(self.db, &input, &mut id) };
        if rc != XKSM_OK && rc != XKSM_EXISTS {
            return Err(self.err());
        }
        Ok((id, rc == XKSM_EXISTS))
    }

    /// import a text, Markdown, JSON, JSONL or CSV file (format from the extension): (chunks, added, duplicates)
    pub fn import_file(&self, path: &str, ns: &str) -> Result<(usize, usize, usize), String> {
        let (cp, cns) = (c(path), c(ns));
        let o = xksm_import_opts {
            ns: cns.as_ptr(),
            category: XKSM_CAT_PROJECT,
            format: 0,
            chunk_target: 0,
            event_us: 0,
            header: ptr::null(),
        };
        let mut r = xksm_import_result { source_id: 0, chunks: 0, added: 0, duplicates: 0 };
        let rc = unsafe { xksm_import_file(self.db, cp.as_ptr(), &o, &mut r) };
        if rc == XKSM_EXISTS {
            return Err(format!("{path}: an identical file is already stored (source {})", r.source_id));
        }
        self.check(rc)?;
        Ok((r.chunks, r.added, r.duplicates))
    }

    pub fn paused(&self, harness: &str) -> bool {
        let k = c(&format!("{harness}:paused"));
        let mut v = [0u8; 4];
        let mut n = 0usize;
        unsafe { xksm_kv_get(self.db, k.as_ptr(), v.as_mut_ptr(), v.len(), &mut n) == XKSM_OK && n == 1 && v[0] == b'1' }
    }

    pub fn set_paused(&self, harness: &str, on: bool) -> Result<(), String> {
        let k = c(&format!("{harness}:paused"));
        let v = if on { b"1" } else { b"0" };
        self.check(unsafe { xksm_kv_put(self.db, k.as_ptr(), v.as_ptr(), 1) })
    }

    // ---- sibling CLI subprocess helpers (`xksm` & `artichoke`) ---------------------------------
    pub fn run_xksm_for_store(store_path: &str, args: &[&str]) -> Result<String, String> {
        let bin = find_sibling_bin("xksm");
        run_bin(&bin, args, Some(store_path))
    }

    pub fn run_artichoke(args: &[&str]) -> Result<String, String> {
        let bin = find_sibling_bin("artichoke");
        run_bin(&bin, args, None)
    }

    pub fn cli_explain(
        store_path: &str,
        harness: Option<&str>,
        cross: &str,
        since: Option<&str>,
        query: &str,
    ) -> Result<String, String> {
        let mut args: Vec<&str> = vec!["explain", "--cross-harness", cross];
        if let Some(h) = harness {
            args.push("--harness");
            args.push(h);
        }
        if let Some(s) = since {
            args.push("--since");
            args.push(s);
        }
        args.push(query);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_doctor(store_path: &str) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["doctor"])
    }

    pub fn cli_setup(store_path: &str, target: &str) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["setup", target])
    }

    pub fn cli_setup_test(store_path: &str, target: &str) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["setup", "--test", target])
    }

    pub fn cli_setup_unwire(store_path: &str, target: &str) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["setup", "--unwire", target])
    }

    pub fn cli_pause(store_path: &str, harness: &str, on: bool) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["pause", harness, if on { "on" } else { "off" }])
    }

    pub fn cli_backup(store_path: &str, extra_args: &[&str]) -> Result<String, String> {
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push("backup");
        args.extend_from_slice(extra_args);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_restore(store_path: &str, extra_args: &[&str]) -> Result<String, String> {
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push("restore");
        args.extend_from_slice(extra_args);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_merge(store_path: &str, extra_args: &[&str]) -> Result<String, String> {
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push("merge");
        args.extend_from_slice(extra_args);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_sync(store_path: &str, extra_args: &[&str]) -> Result<String, String> {
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push("sync");
        args.extend_from_slice(extra_args);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_export(store_path: &str, extra_args: &[&str]) -> Result<String, String> {
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push("export");
        args.extend_from_slice(extra_args);
        Self::run_xksm_for_store(store_path, &args)
    }

    pub fn cli_decrypt(store_path: &str, from_path: &str, to_path: &str) -> Result<String, String> {
        Self::run_xksm_for_store(
            store_path,
            &["export", "--decrypt", "--from", from_path, "--to", to_path],
        )
    }

    pub fn cli_sync_md(store_path: &str) -> Result<String, String> {
        Self::run_xksm_for_store(store_path, &["sync-md"])
    }

    pub fn cli_login_build(store_path: &str, force_rebuild: bool) -> Result<String, String> {
        if force_rebuild {
            Self::run_xksm_for_store(
                store_path,
                &["login-build", "--force-rebuild", "--warm-ram", "--manual"],
            )
        } else {
            Self::run_xksm_for_store(store_path, &["login-build", "--warm-ram", "--manual"])
        }
    }

    pub fn cli_artichoke_port(src_sqlite: &str, dst_art: &str) -> Result<String, String> {
        Self::run_artichoke(&["port", src_sqlite, dst_art])
    }

    pub fn cli_artichoke_verify_parity(
        src_sqlite: &str,
        dst_art: &str,
        queries: usize,
    ) -> Result<String, String> {
        let qs = queries.to_string();
        Self::run_artichoke(&["verify-parity", src_sqlite, dst_art, "--queries", &qs])
    }

    pub fn cli_artichoke_bench(
        store_path: &str,
        queries: usize,
        threads: i32,
    ) -> Result<String, String> {
        let qs = queries.to_string();
        let ts = threads.max(1).to_string();
        Self::run_artichoke(&["bench", store_path, "--queries", &qs, "--threads", &ts])
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        unsafe { xksm_close(self.db) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_c_roundtrip_preserves_all_17_fields() {
        let mut cfg = Store::default_config();
        cfg.turn_recall_min = 3;
        cfg.turn_recall_max = 12;
        cfg.turn_recall_k = 5;
        cfg.turn_recall_budget = 6400;
        cfg.turn_recall_floor = 0.0125;
        cfg.turn_recall_cooldown = 7;
        cfg.max_per_session = 4;
        cfg.mmr_max_cos = 0.85;
        cfg.recency_days = 45.0;
        cfg.cross_harness = "project".into();
        cfg.recall_code = 0;
        cfg.threads = 6;
        cfg.embed_threads = 12;
        cfg.cache_percent = 35;
        cfg.auto_rebuild_threshold = 750;
        cfg.github_repo = "owner/private-mem".into();
        cfg.backup_schedule = "daily".into();

        let raw = cfg.to_c();
        let back = Config::from_c(&raw);
        assert!(cfg == back);
    }

    #[test]
    fn sha3_512_helper_matches_fips_202() {
        let h = Store::sha3_512(b"");
        assert_eq!(&h[..4], &[0xa6, 0x9f, 0x73, 0xcc]);
    }
}

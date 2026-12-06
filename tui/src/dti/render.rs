//! Responsive, human-readable tactical surveillance-triage TUI renderer (5 views + `?` help overlay).
//!
//! Designed for zero clipping from 80x24 up to ultrawide terminals, formatting all telemetry
//! into immediately scannable numbers, relative timestamps, percentages, progress bars, and
//! plain-English cache-safety verdicts.

use crate::dti::artichoke_ro::{self, ArtichokeSnapshot};
use crate::dti::augment::{
    self, AugSignature, KvPrefixAuditor, KvVerdict, TimelineEntry, VisibilityClass,
};
use crate::dti::fmt_human::{
    bar, fmt_bytes, fmt_commas, fmt_compact, fmt_duration_us, fmt_pct, fmt_relative_age,
    fmt_timestamp_utc, now_unix_us, pad_left, pad_right, trunc_ellipsis,
};
use crate::dti::simd;
use crate::dti::buffer::{ansi, Rect, ScreenBuffer, Style, ATTR_BOLD, ATTR_DIM, ATTR_REV};

// Exact `xksm-tui` terminal-native ANSI theme (default terminal bg, DARK borders, SELBG selection)
const BG_OBSIDIAN: u32 = 0;
const BG_PANEL: u32 = 0;
const BG_LOCK: u32 = ansi(100);
const BG_BANNER: u32 = 0;
const BG_MODAL: u32 = 0;

const FG_CYAN: u32 = ansi(36);
const FG_AMBER: u32 = ansi(33);
const FG_TITAN: u32 = 0;
const FG_DIM: u32 = ansi(90);
const FG_RED: u32 = ansi(31);
const FG_OK: u32 = ansi(32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Timeline = 1,
    Dossier = 2,
    KvAudit = 3,
    ShmTelemetry = 4,
    Export = 5,
    TokenFlow = 6,
    OptLoop = 7,
}

impl View {
    pub const fn index(self) -> usize {
        self as usize
    }
}

pub const HARNESS_FILTERS: [&str; 6] = ["all", "omp", "agy", "codex", "claude-code", "cursor"];

pub struct AppState {
    pub view: View,
    pub snap: ArtichokeSnapshot,
    pub entries: Vec<TimelineEntry>,
    pub auditor: KvPrefixAuditor,
    pub selected: usize,
    pub selected_mem_idx: usize,
    pub paused: bool,
    pub aug_only: bool,
    pub harness_filter_idx: usize,
    pub show_help: bool,
    pub status_note: String,
    pub trace_path: Option<String>,
}

impl AppState {
    pub fn harness_filter(&self) -> &'static str {
        HARNESS_FILTERS[self.harness_filter_idx % HARNESS_FILTERS.len()]
    }

    pub fn visible_indices(&self) -> Vec<usize> {
        let hf = self.harness_filter();
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let aug_ok = !self.aug_only || e.inspection.sig.is_augmented();
                let har_ok = hf == "all" || e.harness.eq_ignore_ascii_case(hf);
                aug_ok && har_ok
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn selected_entry(&self) -> Option<&TimelineEntry> {
        let vis = self.visible_indices();
        if vis.is_empty() {
            return None;
        }
        let idx = self.selected.min(vis.len() - 1);
        self.entries.get(vis[idx])
    }
}

pub fn render_app(buf: &mut ScreenBuffer, app: &AppState) {
    let w = buf.width;
    let h = buf.height;
    buf.clear(FG_TITAN, BG_OBSIDIAN);
    if w < 64 || h < 16 {
        buf.put_str(
            1,
            1,
            w.saturating_sub(2),
            "dti-v: please resize terminal to at least 64x16",
            Style::new(FG_AMBER, BG_OBSIDIAN, ATTR_BOLD),
        );
        return;
    }

    let now_us = now_unix_us();
    render_banner(buf, app);
    render_tabs(buf, app);

    // Row 0 = banner, Row 1 = tabs, Rows 2..h-1 = body (zero orphan gap), Row h-1 = footer
    let body_y = 2;
    let body_h = h.saturating_sub(3);
    match app.view {
        View::Timeline => render_timeline(buf, app, body_y, body_h, now_us),
        View::Dossier => render_dossier(buf, app, body_y, body_h, now_us),
        View::KvAudit => render_kv_audit(buf, app, body_y, body_h),
        View::ShmTelemetry => render_shm(buf, app, body_y, body_h),
        View::Export => render_export(buf, app, body_y, body_h),
        View::TokenFlow => render_flow(buf, app, body_y, body_h),
        View::OptLoop => render_opt_loop(buf, app, body_y, body_h),
    }

    render_footer(buf, app);

    if app.show_help {
        render_help_overlay(buf);
    }
}

fn render_banner(buf: &mut ScreenBuffer, app: &AppState) {
    let w = buf.width;
    buf.fill_rect(Rect::new(0, 0, w, 1), FG_TITAN, BG_BANNER);
    let aug_count = app
        .entries
        .iter()
        .filter(|e| e.inspection.sig.is_augmented())
        .count();
    let (kv_txt, kv_fg) = if app.auditor.thrash_alert_active {
        ("CACHE: THRASH!", FG_RED)
    } else if app.auditor.total_breaches > 0 {
        ("CACHE: BREACH!", FG_RED)
    } else if app.auditor.turns.is_empty() {
        ("CACHE: UNVERIFIED", FG_TITAN)
    } else {
        ("CACHE: SAFE", FG_OK)
    };
    let left = if !app.snap.hdr.present {
        format!(
            " PASSIVE RO | {} | NO SHM (telemetry.bin absent) | Events {}",
            simd::detect_tier().as_str(),
            app.entries.len()
        )
    } else if w < 104 {
        format!(
            " PASSIVE RO | {} | v{} | Aug {}/{} | Skip {}",
            simd::detect_tier().as_str(),
            app.snap.hdr.version,
            aug_count,
            app.entries.len(),
            fmt_compact(app.snap.hdr.pteca_kv_delta_skips)
        )
    } else {
        format!(
            " PASSIVE RO (No TLS MITM) | {} | Store v{} #{} | Aug {}/{} | Skips {}",
            simd::detect_tier().as_str(),
            app.snap.hdr.version,
            fmt_commas(app.snap.hdr.hook_seq),
            aug_count,
            app.entries.len(),
            fmt_commas(app.snap.hdr.pteca_kv_delta_skips)
        )
    };
    let max_left = w.saturating_sub(kv_txt.len() + 3);
    buf.put_str(
        0,
        0,
        max_left,
        &trunc_ellipsis(&left, max_left),
        Style::new(FG_CYAN, BG_BANNER, ATTR_BOLD),
    );
    let rx = w.saturating_sub(kv_txt.len() + 1);
    buf.put_str(rx, 0, kv_txt.len() + 1, kv_txt, Style::new(kv_fg, BG_BANNER, ATTR_BOLD));
}

fn render_tabs(buf: &mut ScreenBuffer, app: &AppState) {
    let w = buf.width;
    buf.fill_rect(Rect::new(0, 1, w, 1), FG_DIM, BG_OBSIDIAN);
    let compact = w < 148;
    let tabs: [(View, &str); 7] = if compact {
        [
            (View::Timeline, "1 Live"),
            (View::Dossier, "2 Dossier"),
            (View::KvAudit, "3 KV"),
            (View::ShmTelemetry, "4 Telem"),
            (View::Export, "5 Exp"),
            (View::TokenFlow, "6 Flow"),
            (View::OptLoop, "7 Opt/Rec"),
        ]
    } else {
        [
            (View::Timeline, "1 Live Stream"),
            (View::Dossier, "2 Token Dossier"),
            (View::KvAudit, "3 KV-Cache"),
            (View::ShmTelemetry, "4 Telemetry"),
            (View::Export, "5 Export"),
            (View::TokenFlow, "6 Token Flow"),
            (View::OptLoop, "7 Opt & Recurrence"),
        ]
    };

    let state_tag = if app.paused {
        "PAUSED".to_string()
    } else if app.aug_only && app.harness_filter() != "all" {
        format!("AUG+{}", app.harness_filter())
    } else if app.aug_only {
        "AUG ONLY".to_string()
    } else if app.harness_filter() != "all" {
        format!("HAR:{}", app.harness_filter())
    } else {
        format!("LIVE V{}", app.view.index())
    };
    let badge_w = state_tag.len() + 2;
    let tab_limit = w.saturating_sub(badge_w + 1);

    let mut x = 1usize;
    for (v, label) in tabs {
        if x >= tab_limit {
            break;
        }
        let active = app.view == v;
        let text = if active {
            format!("[{}]", label)
        } else {
            format!(" {} ", label)
        };
        let avail = tab_limit.saturating_sub(x);
        if avail < 3 {
            break;
        }
        let st = if active {
            Style::new(FG_CYAN, BG_LOCK, ATTR_BOLD)
        } else {
            Style::new(FG_DIM, BG_OBSIDIAN, 0)
        };
        buf.put_str(x, 1, avail, &trunc_ellipsis(&text, avail), st);
        x += text.len() + 1;
    }

    let sx = w.saturating_sub(state_tag.len() + 1);
    let sfg = if app.paused {
        FG_AMBER
    } else if app.aug_only || app.harness_filter() != "all" {
        FG_CYAN
    } else {
        FG_OK
    };
    buf.put_str(sx, 1, state_tag.len(), &state_tag, Style::new(sfg, BG_OBSIDIAN, ATTR_BOLD));
}

fn render_timeline(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize, now_us: i64) {
    let w = buf.width;
    let vis_h = if h >= 18 { 5 } else { 4 };
    let main_h = h.saturating_sub(vis_h);

    let vis = app.visible_indices();
    let aug_in_view = vis
        .iter()
        .filter(|&&i| app.entries[i].inspection.sig.is_augmented())
        .count();
    let avg_lat_us = if vis.is_empty() {
        0u64
    } else {
        let sum: u64 = vis.iter().map(|&i| app.entries[i].latency_us as u64).sum();
        sum / vis.len() as u64
    };
    let title = format!(
        "LIVE TOKEN & CONTEXT AUGMENTATION STREAM ({} shown of {})",
        vis.len(),
        app.entries.len()
    );
    buf.draw_box_double(Rect::new(0, y, w, main_h), &title, FG_CYAN, FG_TITAN, BG_PANEL);

    // Human-readable KPI summary bar
    let kpi = format!(
        "Augmented: {}/{} ({})  |  Avg Hook Time: {}  |  Cache Skips: {}  |  Filter: {}{}",
        aug_in_view,
        vis.len(),
        fmt_pct(aug_in_view as u64, vis.len() as u64),
        fmt_duration_us(avg_lat_us),
        fmt_commas(app.snap.hdr.pteca_kv_delta_skips),
        if app.aug_only { "Augmented Only" } else { "All Events" },
        if app.harness_filter() != "all" {
            format!(" ({})", app.harness_filter())
        } else {
            String::new()
        }
    );
    buf.put_str(
        2,
        y + 1,
        w.saturating_sub(4),
        &trunc_ellipsis(&kpi, w.saturating_sub(4)),
        Style::new(FG_OK, BG_PANEL, 0),
    );

    let narrow = w < 108;
    let hdr = if narrow {
        format!(
            " {} {} {} {} {} {} {}",
            pad_left("#", 5),
            pad_left("Harness", 8),
            pad_left("Event", 11),
            pad_right("Mem", 3),
            pad_left("N-Grams(2/3/4)", 14),
            pad_left("N-Sub", 6),
            pad_left("Augmentation", 12)
        )
    } else {
        format!(
            " {} {} {} {} {} {} {} {} {} {} {}",
            pad_left("#", 5),
            pad_left("Age", 7),
            pad_left("Harness", 9),
            pad_left("Hook Event", 14),
            pad_right("Mem", 3),
            pad_left("N-Grams(2/3/4)", 15),
            pad_right("N-Sub", 5),
            pad_right("Inf", 4),
            pad_left("Augmentation", 16),
            pad_left("Safety", 11),
            pad_right("Latency", 8)
        )
    };
    buf.put_str(1, y + 2, w.saturating_sub(2), &hdr, Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));
    let sep = Style::new(FG_DIM, BG_PANEL, 0);
    for col in 1..w.saturating_sub(1) {
        buf.set(col, y + 3, '─', sep);
    }

    let rows_avail = main_h.saturating_sub(5);
    let sel_pos = if vis.is_empty() { 0 } else { app.selected.min(vis.len() - 1) };
    let scroll = sel_pos.saturating_sub(rows_avail.saturating_sub(1));

    if vis.is_empty() {
        buf.put_wrapped(
            Rect::new(3, y + 4, w.saturating_sub(6), rows_avail),
            "No matching events. Press 'f' to clear augmentation filter or 'h' to reset harness filter.",
            Style::new(FG_DIM, BG_PANEL, 0),
        );
    } else {
        for (row_i, &entry_idx) in vis.iter().skip(scroll).take(rows_avail).enumerate() {
            let e = &app.entries[entry_idx];
            let ry = y + 4 + row_i;
            let locked = scroll + row_i == sel_pos;
            let row_bg = if locked { BG_LOCK } else { BG_PANEL };
            if locked {
                buf.fill_rect(Rect::new(1, ry, w.saturating_sub(2), 1), FG_TITAN, row_bg);
            }
            let mg = format!(
                "{}/{}/{}",
                fmt_compact(e.bi_hits as u64),
                fmt_compact(e.tri_hits as u64),
                fmt_compact(e.quad_hits as u64)
            );
            let nsub = fmt_compact(e.ngram_hits as u64);
            let inf = fmt_compact(e.infini_hits as u64);
            let mark = if locked { "▶" } else { " " };
            let line = if narrow {
                format!(
                    "{}{} {} {} {} {} {} {}",
                    mark,
                    pad_left(&e.seq.to_string(), 5),
                    pad_left(&e.harness, 8),
                    pad_left(&e.event, 11),
                    pad_right(&e.memories_injected.to_string(), 3),
                    pad_left(&mg, 14),
                    pad_left(&nsub, 6),
                    pad_left(e.inspection.sig.label(), 12)
                )
            } else {
                let age = fmt_relative_age(e.timestamp_us, now_us);
                let lat = fmt_duration_us(e.latency_us as u64);
                format!(
                    "{}{} {} {} {} {} {} {} {} {} {} {}",
                    mark,
                    pad_left(&e.seq.to_string(), 5),
                    pad_left(&age, 7),
                    pad_left(&e.harness, 9),
                    pad_left(&e.event, 14),
                    pad_right(&e.memories_injected.to_string(), 3),
                    pad_left(&mg, 15),
                    pad_right(&nsub, 5),
                    pad_right(&inf, 4),
                    pad_left(e.inspection.sig.label(), 16),
                    pad_left(e.inspection.verdict.label(), 11),
                    pad_right(&lat, 8)
                )
            };
            let row_fg = if e.inspection.verdict.is_alert() {
                FG_RED
            } else if matches!(
                e.inspection.sig,
                AugSignature::AppendOnlyDeltaV3
                    | AugSignature::HookContextV3
                    | AugSignature::OmpTailDelta
            ) {
                FG_OK
            } else if e.inspection.sig.is_augmented() {
                FG_AMBER
            } else {
                FG_TITAN
            };
            buf.put_str(
                1,
                ry,
                w.saturating_sub(2),
                &trunc_ellipsis(&line, w.saturating_sub(2)),
                Style::new(row_fg, row_bg, if locked { ATTR_BOLD } else { 0 }),
            );
        }
    }

    // Bottom detail reticle + visibility boundary (zero title overwrite, zero mid-word clipping)
    let by = y + main_h;
    let left_w = (w * 3 / 5).max(40).min(w.saturating_sub(26));
    let right_w = w.saturating_sub(left_w);
    let lr = Rect::new(0, by, left_w, vis_h);
    buf.draw_box_single(lr, "SELECTED EVENT SUMMARY", FG_CYAN, FG_CYAN, BG_PANEL);

    if let Some(e) = app.selected_entry() {
        let lw = left_w.saturating_sub(4);
        let l1 = format!(
            "#{} {} ({}) -- {}",
            e.seq,
            e.inspection.sig.label(),
            e.direction,
            e.inspection.verdict.explanation()
        );
        let mlist: String = if e.inspection.memories.is_empty() {
            "none".to_string()
        } else {
            e.inspection
                .memories
                .iter()
                .take(4)
                .map(|m| format!("#{}({})", m.mem_id, m.pool))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let l2 = format!(
            "Recalled: {} | Size: {} | ID Order: {} | Enter=Inspect Vector",
            mlist,
            fmt_bytes(e.chars_injected as u64),
            if e.inspection.asc_id_locked { "Ascending OK" } else { "DRIFT!" }
        );
        let mut sy = by + 1;
        let sy_lim = by + vis_h - 1;
        if sy < sy_lim {
            sy += buf.put_wrapped(Rect::new(2, sy, lw, sy_lim - sy), &l1, Style::new(FG_TITAN, BG_PANEL, ATTR_BOLD));
        }
        if sy < sy_lim {
            sy += buf.put_wrapped(Rect::new(2, sy, lw, sy_lim - sy), &l2, Style::new(FG_AMBER, BG_PANEL, 0));
        }
        if sy < sy_lim {
            let l3 = format!("Query: {}", e.query);
            buf.put_wrapped(Rect::new(2, sy, lw, sy_lim - sy), &l3, Style::new(FG_DIM, BG_PANEL, 0));
        }
    }

    let rr = Rect::new(left_w, by, right_w, vis_h);
    buf.draw_box_single(rr, "VISIBILITY BOUNDARY", FG_AMBER, FG_AMBER, BG_PANEL);
    let rw = right_w.saturating_sub(4);
    let mut vy = by + 1;
    let vy_lim = by + vis_h - 1;
    if vy < vy_lim {
        vy += buf.put_wrapped(Rect::new(left_w + 2, vy, rw, vy_lim - vy), "Visible: Plaintext, SHM telemetry, F16 vectors", Style::new(FG_OK, BG_PANEL, 0));
    }
    if vy < vy_lim {
        vy += buf.put_wrapped(Rect::new(left_w + 2, vy, rw, vy_lim - vy), "Inferred: Local retokenization spans", Style::new(FG_AMBER, BG_PANEL, 0));
    }
    if vy < vy_lim {
        buf.put_wrapped(Rect::new(left_w + 2, vy, rw, vy_lim - vy), "Hidden: Remote KV/logits | TLS: Opaque", Style::new(FG_DIM, BG_PANEL, 0));
    }
}

fn render_dossier(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize, now_us: i64) {
    let w = buf.width;
    let half = w / 2;
    let rw = w.saturating_sub(half);

    buf.draw_box_double(
        Rect::new(0, y, half, h),
        "TOKEN DOSSIER & MULTI-ORDER N-GRAMS",
        FG_CYAN,
        FG_TITAN,
        BG_PANEL,
    );
    buf.draw_box_double(
        Rect::new(half, y, rw, h),
        "RECALLED MEMORY F16 VECTOR & EXCERPT",
        FG_AMBER,
        FG_TITAN,
        BG_PANEL,
    );

    let Some(e) = app.selected_entry() else {
        buf.put_str(2, y + 2, half.saturating_sub(4), "No event selected.", Style::new(FG_DIM, BG_PANEL, 0));
        return;
    };

    let lw = half.saturating_sub(4);
    let mode_s = match e.scan_mode {
        0 => "Direct F16",
        1 => "Q4 -> F16 rescore",
        2 => "1-Bit -> Q4 -> F16",
        _ => "Unknown",
    };
    let pools_s = match (e.inspection.has_verbal_pool, e.inspection.has_code_pool) {
        (true, true) => "Verbal + Code",
        (true, false) => "Verbal",
        (false, true) => "Code",
        (false, false) => "None",
    };
    let src_text = if !e.query.is_empty() { &e.query } else { &e.payload };
    let toks = augment::tokenize_pteca(src_text, 24);
    let ids: Vec<u32> = toks.iter().map(|t| t.tok_id).collect();
    let index = artichoke_ro::infini_cached(&app.snap.store_dir);
    let matches: Vec<artichoke_ro::InfiniMatch> = match index.as_deref() {
        Some(ix) => (0..ids.len()).map(|p| ix.match_at(&ids, p)).collect(),
        None => Vec::new(),
    };
    let mut mix = [0usize; 6];
    for m in &matches {
        mix[(m.len as usize).min(5)] += 1;
    }
    let idx_summary = match index.as_deref() {
        Some(ix) => format!(
            "OOV {} | 1w {} | 2w {} | 3w {} | 4w {} | Inf {} ({} idx)",
            mix[0], mix[1], mix[2], mix[3], mix[4], mix[5], fmt_compact(ix.n_tokens() as u64)
        ),
        None => "infini.idx unavailable".to_string(),
    };

    let kv_meta: [(&str, String, u32); 4] = [
        (
            "Event",
            format!(
                "#{} | {} -> {} | ses {:.8} | {} ({}) | {} ({})",
                e.seq,
                e.harness,
                e.event,
                e.session,
                fmt_relative_age(e.timestamp_us, now_us),
                fmt_timestamp_utc(e.timestamp_us),
                fmt_duration_us(e.latency_us as u64),
                mode_s
            ),
            FG_CYAN,
        ),
        (
            "Augmentation",
            format!(
                "{} | {} | Pools: {} | {} | KVTag:{} Nest:{} | {}",
                e.inspection.sig.label(),
                e.inspection.verdict.label(),
                pools_s,
                fmt_bytes(e.chars_injected as u64),
                if e.inspection.kv_cache_attr { "yes" } else { "no" },
                if e.inspection.nested_ref_warn { "WARN" } else { "ok" },
                e.inspection.visibility.tag()
            ),
            if e.inspection.verdict.is_alert() { FG_RED } else { FG_OK },
        ),
        (
            "N-Gram Keys ",
            format!(
                "Word N-Grams {}/{}/{} | Char N-Grams {} ({} oov) | Embeds {}/{} | Inf N->M max {} | Skips {}",
                fmt_compact(e.bi_hits as u64),
                fmt_compact(e.tri_hits as u64),
                fmt_compact(e.quad_hits as u64),
                fmt_compact(e.ngram_hits as u64),
                fmt_compact(e.oov_hits as u64),
                fmt_compact(e.per_tok_injected as u64),
                fmt_compact(e.per_tok_recalled as u64),
                e.infini_max_len,
                e.kv_delta_skips
            ),
            FG_AMBER,
        ),
        ("Index Match", idx_summary, FG_TITAN),
    ];

    let mut my = y + 1;
    let y_lim = y + h - 1;
    for (k, v, fg) in &kv_meta {
        if my + 3 >= y_lim {
            break;
        }
        my += buf.put_kv_wrapped(
            Rect::new(2, my, lw, (y_lim - my).min(2)),
            k,
            12,
            v,
            Style::new(FG_DIM, BG_PANEL, ATTR_BOLD),
            Style::new(*fg, BG_PANEL, 0),
        );
    }

    if my + 3 < y_lim {
        let sep = Style::new(FG_DIM, BG_PANEL, 0);
        for col in 1..half.saturating_sub(1) {
            buf.set(col, my, '─', sep);
        }
        let tbl_y = my + 1;
        let phrase_w = lw.saturating_sub(36).max(8);
        let hdr = format!(
            "{} {} {} {} {} {}",
            pad_left("#", 2),
            pad_left("Token", 12),
            pad_left("Order", 6),
            pad_right("Hits", 5),
            pad_right("MGram", 5),
            pad_left("Matched Phrase", phrase_w)
        );
        buf.put_str(2, tbl_y, lw, &hdr, Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));

        let mgi = artichoke_ro::mgrams_cached(&app.snap.store_dir);
        let mut best: Option<(usize, usize, artichoke_ro::MgramHit)> = None;
        let mg: Vec<Option<artichoke_ro::MgramHit>> = toks
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let mut hit_best = None;
                if let Some(ix) = mgi.as_deref() {
                    for o in 2..=4usize {
                        if i + 1 >= o {
                            let wv: Vec<&str> = toks[i + 1 - o..=i].iter().map(|x| x.text.as_str()).collect();
                            if let Some(hit) = ix.lookup(&wv) {
                                hit_best = Some(hit);
                                if best.map_or(true, |(bo, _, _)| o >= bo) {
                                    best = Some((o, i, hit));
                                }
                            }
                        }
                    }
                }
                hit_best
            })
            .collect();

        let max_rows = y_lim.saturating_sub(tbl_y + 3);
        for (i, t) in toks.iter().take(max_rows).enumerate() {
            let (order_s, hits_s, phrase_s, fg) = match matches.get(i) {
                Some(m) => {
                    let k = m.len as usize;
                    let ord = if k >= 5 {
                        format!("{}({})", m.order_name(), k)
                    } else {
                        m.order_name().to_string()
                    };
                    let occ = if k == 0 {
                        "0".to_string()
                    } else if k <= 4 {
                        fmt_compact(m.occ_k[k - 1] as u64)
                    } else {
                        fmt_compact(m.occ as u64)
                    };
                    let phrase = if k >= 2 {
                        toks[i + 1 - k..=i]
                            .iter()
                            .map(|x| x.text.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    } else {
                        t.text.clone()
                    };
                    let col_fg = match k {
                        0 => FG_RED,
                        1 => FG_DIM,
                        2 => FG_CYAN,
                        3 | 4 => FG_AMBER,
                        _ => FG_OK,
                    };
                    (ord, occ, phrase, col_fg)
                }
                None => ("?".to_string(), "-".to_string(), t.text.clone(), FG_TITAN),
            };
            let mg_s = mg[i].map_or("-".to_string(), |x| fmt_compact(x.count as u64));
            let line = format!(
                "{} {} {} {} {} {}",
                pad_left(&format!("{i:02}"), 2),
                pad_left(&t.text, 12),
                pad_left(&order_s, 6),
                pad_right(&hits_s, 5),
                pad_right(&mg_s, 5),
                pad_left(&phrase_s, phrase_w)
            );
            buf.put_str(2, tbl_y + 1 + i, lw, &line, Style::new(fg, BG_PANEL, 0));
        }

        let shown = toks.len().min(max_rows);
        let ey = tbl_y + 2 + shown;
        if ey < y_lim {
            let (txt, fg) = match (best, mgi.as_deref()) {
                (Some((o, i, hit)), Some(ix)) => {
                    let raw = ix.vector(hit.idx);
                    let mut v = vec![0.0f32; raw.len()];
                    simd::unpack_f16_to_f32(&raw, &mut v);
                    let l2 = simd::dot_f16_f32(&raw, &v).sqrt();
                    let key = toks[i + 1 - o..=i].iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ");
                    (
                        format!(
                            "Best N-Gram Key F16 ({o}-gram): \"{key}\" | count {} | norm {l2:.4}",
                            fmt_commas(hit.count as u64)
                        ),
                        FG_OK,
                    )
                }
                (None, Some(ix)) => (
                    format!(
                        "N-Gram Key F16: no 2/3/4-gram phrase hit ({} entries @ {}d)",
                        fmt_compact(ix.n_entries),
                        ix.dim
                    ),
                    FG_DIM,
                ),
                _ => ("N-Gram Key F16: mgrams.f16 unavailable".to_string(), FG_DIM),
            };
            buf.put_wrapped(Rect::new(2, ey, lw, y_lim - ey), &txt, Style::new(fg, BG_PANEL, 0));
        }
    }

    // Right pane: recalled memory selector + live 128-dim F16 vector + human-readable payload preview
    let r_inner = rw.saturating_sub(4);
    let dim = (app.snap.slabs.vectors_dim as usize).clamp(16, 256);
    if !e.inspection.memories.is_empty() {
        let mcount = e.inspection.memories.len();
        let midx = app.selected_mem_idx % mcount;
        let mref = &e.inspection.memories[midx];
        let mid = mref.mem_id;
        let hdr1 = format!(
            "Memory {}/{}: #{} ({} pool | {}/{} | session {})",
            midx + 1,
            mcount,
            mid,
            mref.pool,
            mref.harness,
            mref.role,
            mref.session_prefix
        );
        buf.put_str(
            half + 2,
            y + 1,
            r_inner,
            &trunc_ellipsis(&hdr1, r_inner),
            Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD),
        );
        if mcount > 1 {
            buf.put_str(
                half + 2,
                y + 2,
                r_inner,
                &trunc_ellipsis("Tip: press '[' or ']' to switch between recalled memories in this event.", r_inner),
                Style::new(FG_DIM, BG_PANEL, 0),
            );
        }
        let v_y = if mcount > 1 { y + 3 } else { y + 2 };
        if let Some(raw_f16) = artichoke_ro::read_memory_f16_vec(&app.snap.store_dir, mid, dim) {
            let mut f32_v = vec![0.0f32; dim];
            simd::unpack_f16_to_f32(&raw_f16, &mut f32_v);
            let l2 = simd::dot_f16_f32(&raw_f16, &f32_v).sqrt();
            let nz = raw_f16.iter().filter(|&&x| x != 0).count();
            let vstat = format!(
                "Vector Norm: {:.4} (unit) | Active: {}/{} | Unpack: {}",
                l2,
                nz,
                dim,
                simd::detect_tier().as_str()
            );
            buf.put_str(half + 2, v_y, r_inner, &trunc_ellipsis(&vstat, r_inner), Style::new(FG_OK, BG_PANEL, 0));

            let blocks = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
            let max_abs = f32_v.iter().fold(1e-6f32, |m, &v| m.max(v.abs()));
            let mut row_s1 = String::new();
            let mut row_s2 = String::new();
            let span = r_inner.min(64);
            for (idx, &v) in f32_v.iter().take(128).enumerate() {
                let norm = (v.abs() / max_abs).clamp(0.0, 1.0);
                let bch = blocks[((norm * 7.0).round() as usize).min(7)];
                if idx < 64 && row_s1.chars().count() < span {
                    row_s1.push(bch);
                } else if idx >= 64 && row_s2.chars().count() < span {
                    row_s2.push(bch);
                }
            }
            if v_y + 4 < y + h {
                buf.put_str(half + 2, v_y + 1, r_inner, "F16 Embedding Spectrum (Dims 0..63 / 64..127):", Style::new(FG_DIM, BG_PANEL, 0));
                buf.put_str(half + 2, v_y + 2, r_inner, &row_s1, Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));
                buf.put_str(half + 2, v_y + 3, r_inner, &row_s2, Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD));
            }

            let mut ranked: Vec<(usize, u16, f32)> = f32_v
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, raw_f16[i], v))
                .collect();
            ranked.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
            let top_y = v_y + 5;
            if top_y + 2 < y + h {
                buf.put_str(
                    half + 2,
                    top_y,
                    r_inner,
                    "Strongest F16 Dimensions (Dim | Value | Raw Hex | Magnitude):",
                    Style::new(FG_TITAN, BG_PANEL, ATTR_BOLD),
                );
                let n_lanes = ((y + h).saturating_sub(top_y + 5)).clamp(2, 5);
                for (ri, &(di, hu, fv)) in ranked.iter().take(n_lanes).enumerate() {
                    let mag = bar((fv.abs() / max_abs) as f64, 10);
                    let ln = format!("  dim {:03}  {:+.4}  0x{:04X}  {}", di, fv, hu, mag);
                    let fg = if fv >= 0.0 { FG_OK } else { FG_AMBER };
                    buf.put_str(half + 2, top_y + 1 + ri, r_inner, &trunc_ellipsis(&ln, r_inner), Style::new(fg, BG_PANEL, 0));
                }

                // Reconstructed human-readable payload excerpt below the F16 vector
                let ex_y = top_y + 2 + n_lanes;
                if ex_y + 2 < y + h {
                    buf.put_str(half + 2, ex_y, r_inner, "Reconstructed Context Excerpt:", Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD));
                    let avail_ex = (y + h - 1).saturating_sub(ex_y + 1);
                    let mut shown = 0usize;
                    for raw_ln in e.payload.lines() {
                        let t = raw_ln.trim();
                        if t.is_empty() || t.starts_with("<xks-memory-reference") || t.starts_with("</xks-memory-reference") || t.starts_with("XKS-Memory (local store") {
                            continue;
                        }
                        if shown >= avail_ex {
                            break;
                        }
                        shown += buf.put_wrapped(
                            Rect::new(half + 2, ex_y + 1 + shown, r_inner, avail_ex - shown),
                            t,
                            Style::new(FG_TITAN, BG_PANEL, 0),
                        );
                    }
                }
            }
        } else {
            buf.put_str(half + 2, v_y, r_inner, "Vector slot unavailable in vectors.f16.", Style::new(FG_DIM, BG_PANEL, 0));
        }
    } else {
        buf.put_str(
            half + 2,
            y + 2,
            r_inner,
            &trunc_ellipsis(e.inspection.sig.description(), r_inner),
            Style::new(FG_TITAN, BG_PANEL, 0),
        );
        buf.put_str(
            half + 2,
            y + 4,
            r_inner,
            &trunc_ellipsis("No recalled memory vector attached to this event.", r_inner),
            Style::new(FG_DIM, BG_PANEL, 0),
        );
        buf.put_str(
            half + 2,
            y + 5,
            r_inner,
            &trunc_ellipsis("Press 'f' to filter augmented events, then j/k to inspect live F16 vectors.", r_inner),
            Style::new(FG_AMBER, BG_PANEL, 0),
        );
    }
}

fn render_kv_audit(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize) {
    let w = buf.width;
    let bot_h = 6usize.min(h.saturating_sub(8));
    let top_h = h.saturating_sub(bot_h);
    buf.draw_box_double(
        Rect::new(0, y, w, top_h),
        "KV-CACHE PREFIX & AUGMENTATION SURVIVAL AUDITOR",
        FG_CYAN,
        FG_TITAN,
        BG_PANEL,
    );

    let health = if app.auditor.thrash_alert_active {
        format!(
            "ALERT: Consecutive cache invalidations ({} busts)! Stop & inspect offending hook immediately.",
            app.auditor.consecutive_busts
        )
    } else if app.auditor.total_breaches > 0 {
        format!(
            "WARNING: {} prefix mutation(s) detected across {} audited turns.",
            app.auditor.total_breaches,
            app.auditor.turns.len()
        )
    } else if app.auditor.turns.is_empty() {
        "UNVERIFIED: provider request prefixes and cache counters not observed.".to_string()
    } else {
        format!(
            "HEALTHY: {}/{} audited turns kept 100% of prior prefix intact (0 cache invalidations).",
            app.auditor.total_intact,
            app.auditor.turns.len()
        )
    };
    buf.put_str(
        2,
        y + 1,
        w.saturating_sub(4),
        &trunc_ellipsis(&health, w.saturating_sub(4)),
        Style::new(if app.auditor.total_breaches > 0 { FG_RED } else { FG_OK }, BG_PANEL, ATTR_BOLD),
    );

    let narrow = w < 104;
    let hdr = if narrow {
        format!(
            "{:<4} {:<12} {:>8} {:>6} {:>9} {:<12} {}",
            "Turn", "Endpoint", "Matched", "Match%", "Cached", "Status", "Detail"
        )
    } else {
        format!(
            "{:<4} {:<8} {:<15} {:>9} {:>9} {:>6} {:>11} {:>5} {:<12} {}",
            "Turn", "Session", "Endpoint", "Prev Size", "Matched", "Match%", "Cache/Prmpt", "Surv", "Status", "Summary"
        )
    };
    buf.put_str(2, y + 2, w.saturating_sub(4), &hdr, Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));
    let sep = Style::new(FG_DIM, BG_PANEL, 0);
    for col in 1..w.saturating_sub(1) {
        buf.set(col, y + 3, '─', sep);
    }

    let rows_avail = top_h.saturating_sub(5);
    if app.auditor.turns.is_empty() && rows_avail >= 4 {
        let iw = w.saturating_sub(6);
        let msg = "No provider wire trace loaded. Live hook telemetry alone cannot prove remote prompt-cache hits.\n\
                   Use `xksm ledger-check` to audit append-only SHA-256 chain integrity across logged turns,\n\
                   or capture proxy request traces to audit Turn N-1 vs Turn N prefix survival.";
        buf.put_wrapped(Rect::new(3, y + 5, iw, rows_avail.saturating_sub(1)), msg, Style::new(FG_DIM, BG_PANEL, 0));
    }
    for (i, t) in app.auditor.turns.iter().rev().take(rows_avail).enumerate() {
        let match_pct = if t.prev_len == 0 {
            "100%".to_string()
        } else {
            fmt_pct(t.lcp_bytes.min(t.prev_len) as u64, t.prev_len as u64)
        };
        let ratio = format!(
            "{}/{}",
            t.cached_tokens_reported.map(fmt_compact).unwrap_or_else(|| "-".to_string()),
            t.prompt_tokens_reported.map(fmt_compact).unwrap_or_else(|| "-".to_string())
        );
        let ln = if narrow {
            format!(
                "{:<4} {:<12.12} {:>8} {:>6} {:>9} {:<12.12} {}",
                t.turn_idx,
                t.endpoint,
                fmt_bytes(t.lcp_bytes as u64),
                match_pct,
                ratio,
                t.verdict.label(),
                t.diverge_preview
            )
        } else {
            format!(
                "{:<4} {:<8.8} {:<15.15} {:>9} {:>9} {:>6} {:>11} {:>5} {:<12.12} [{} +{}m] {}",
                t.turn_idx,
                t.session,
                t.endpoint,
                fmt_bytes(t.prev_len as u64),
                fmt_bytes(t.lcp_bytes as u64),
                match_pct,
                ratio,
                t.survived_mem_count,
                t.verdict.label(),
                t.aug_sig.label(),
                t.aug_mem_ids.len(),
                t.diverge_preview
            )
        };
        let fg = if t.verdict.is_alert() {
            FG_RED
        } else if t.verdict == KvVerdict::AugSurvivedCache || t.verdict == KvVerdict::PrefixIntact {
            FG_OK
        } else {
            FG_TITAN
        };
        buf.put_str(
            2,
            y + 4 + i,
            w.saturating_sub(4),
            &trunc_ellipsis(&ln, w.saturating_sub(4)),
            Style::new(fg, BG_PANEL, 0),
        );
    }

    let by = y + top_h;
    buf.draw_box_single(
        Rect::new(0, by, w, bot_h),
        "CLOUD API & LOCAL GPU RACK CACHE PROTECTION SENTINEL",
        if app.auditor.thrash_alert_active { FG_RED } else { FG_OK },
        FG_TITAN,
        BG_PANEL,
    );
    let postgen_safe = app
        .entries
        .iter()
        .filter(|e| e.inspection.verdict == KvVerdict::PostGenZeroEmit)
        .count();
    let postgen_bad = app
        .entries
        .iter()
        .filter(|e| e.event == "PostGen" && e.inspection.verdict == KvVerdict::PrefixBreach)
        .count();
    let bw = w.saturating_sub(4);
    let kv_bot: [(&str, String, u32); 4] = [
        (
            "Delta & Skips",
            format!(
                "{} prefix-safe blocks | {} cooldown dedup skips | {} PostGen silent cues ({} leaks)",
                fmt_commas(app.snap.hdr.pteca_kv_prefix_preserved),
                fmt_commas(app.snap.hdr.pteca_kv_delta_skips),
                postgen_safe,
                postgen_bad
            ),
            FG_CYAN,
        ),
        (
            "Cloud APIs",
            "Anthropic (cache_read/create) | OpenAI (cached_tokens) | Gemini (cachedContentTokenCount)".to_string(),
            FG_TITAN,
        ),
        (
            "Local Rack",
            "omp-gpu rack-flash (127.0.0.1:18098 -> :8095 split proxy) | inkblot-subagent (:8201 Q4 KV)".to_string(),
            FG_DIM,
        ),
        (
            "Thrash Sentinel",
            format!(
                "{} | Current Prefix Buffer: {} ({} tokens)",
                if app.auditor.thrash_alert_active { "ALARM ACTIVE" } else { "CLEAR (No accidental cache-busting pattern)" },
                fmt_bytes(app.auditor.turns.last().map(|t| t.cur_len as u64).unwrap_or(0)),
                fmt_commas(app.auditor.turns.last().map(|t| t.lcp_toks as u64).unwrap_or(0))
            ),
            if app.auditor.thrash_alert_active { FG_RED } else { FG_OK },
        ),
    ];
    let mut sy = by + 1;
    let sy_lim = by + bot_h - 1;
    for (k, v, fg) in &kv_bot {
        if sy >= sy_lim {
            break;
        }
        sy += buf.put_kv_wrapped(
            Rect::new(2, sy, bw, sy_lim - sy),
            k,
            15,
            v,
            Style::new(FG_DIM, BG_PANEL, ATTR_BOLD),
            Style::new(*fg, BG_PANEL, 0),
        );
    }
}

fn render_shm(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize) {
    let w = buf.width;
    let half = w / 2;
    let rw = w.saturating_sub(half);
    buf.draw_box_double(
        Rect::new(0, y, half, h),
        "MEMORY ENGINE & PER-TOKEN TELEMETRY",
        FG_CYAN,
        FG_TITAN,
        BG_PANEL,
    );
    buf.draw_box_double(
        Rect::new(half, y, rw, h),
        "READ-ONLY BINARY SLABS & WIRE SIGNATURES",
        FG_AMBER,
        FG_TITAN,
        BG_PANEL,
    );

    let th = &app.snap.hdr;
    let mode_s = match th.last_scan_mode {
        0 => "F16 direct",
        1 => "Q4 -> F16",
        2 => "Bin -> Q4 -> F16",
        _ => "Unknown",
    };
    let inj_frac = if th.recalls_total == 0 {
        0.0
    } else {
        th.recalls_injected as f64 / th.recalls_total as f64
    };
    let lw = half.saturating_sub(4);
    let mut cy = y + 1;
    let y_lim = y + h - 1;
    let kv_rows: [(&str, String, u32); 12] = [
        (
            "Injection Rate",
            format!(
                "{} / {} ({}) [{}]",
                fmt_commas(th.recalls_injected),
                fmt_commas(th.recalls_total),
                fmt_pct(th.recalls_injected, th.recalls_total),
                bar(inj_frac, 10)
            ),
            FG_OK,
        ),
        (
            "Verbal vs Code",
            format!("{} verbal | {} code", fmt_commas(th.recall_hits_verbal), fmt_commas(th.recall_hits_code)),
            FG_TITAN,
        ),
        (
            "Hook Counters",
            format!("{} prefix claims | {} dedup skips", fmt_commas(th.pteca_kv_prefix_preserved), fmt_commas(th.pteca_kv_delta_skips)),
            FG_CYAN,
        ),
        (
            "Filtered Noise",
            format!("{} MMR dedup | {} gate drops", fmt_commas(th.recall_mmr_drops), fmt_commas(th.recall_gate_drops)),
            FG_DIM,
        ),
        (
            "Vector Scans",
            format!("{} F16 | {} Q4 | {} Bin (last {} {})", fmt_commas(th.scans_f16), fmt_commas(th.scans_q4), fmt_commas(th.scans_bin), fmt_duration_us(th.last_scan_us), mode_s),
            FG_TITAN,
        ),
        (
            "Tokens In/Gen",
            format!("{} ingested | {} generated", fmt_commas(th.pteca_tokens_ingested), fmt_commas(th.pteca_tokens_generated)),
            FG_OK,
        ),
        (
            "Token Embeds",
            format!("{} injected | {} recalled", fmt_commas(th.pteca_per_tok_embeds_injected), fmt_commas(th.pteca_per_tok_embeds_recalled)),
            FG_OK,
        ),
        (
            "N-Grams (Word)",
            format!(
                "Bi {} | Tri {} | Quad {} (word 2/3/4 N-gram keys, mgrams.f16; M-gram = G_m|G_n)",
                fmt_compact(th.pteca_bi_hits),
                fmt_compact(th.pteca_tri_hits),
                fmt_compact(th.pteca_quad_hits)
            ),
            FG_AMBER,
        ),
        (
            "N-Grams (Char)",
            format!(
                "{} calls ({} enh | {}w / {} oov / {} bi; char 3..5-gram F16, ngrams.f16)",
                fmt_commas(th.ngram_embed_calls),
                fmt_commas(th.ngram_queries_enhanced),
                fmt_compact(th.ngram_word_hits),
                fmt_compact(th.ngram_oov_hits),
                fmt_compact(th.ngram_bigram_hits)
            ),
            FG_CYAN,
        ),
        (
            "Infini-Grams",
            format!(
                "{} hits across {} queries (max {} tok; suffix array, infini.idx)",
                fmt_commas(th.pteca_infini_hits),
                fmt_commas(th.infini_queries_total),
                th.infini_max_match_len
            ),
            FG_OK,
        ),
        (
            "Live SHM",
            format!("ARTTLM01 v{} | Event #{} ({}-slot ring)", th.version, fmt_commas(th.hook_seq), th.ring_cap),
            FG_DIM,
        ),
        (
            "Store Path",
            app.snap.store_dir.display().to_string(),
            FG_DIM,
        ),
    ];
    for (k, v, fg) in &kv_rows {
        if cy >= y_lim {
            break;
        }
        cy += buf.put_kv_wrapped(
            Rect::new(2, cy, lw, y_lim - cy),
            k,
            15,
            v,
            Style::new(FG_DIM, BG_PANEL, ATTR_BOLD),
            Style::new(*fg, BG_PANEL, 0),
        );
    }

    let sl = &app.snap.slabs;
    let total_slab_bytes =
        sl.vocab_bytes + sl.ngrams_bytes + sl.mgrams_bytes + sl.infini_bytes + sl.vectors_bytes;
    let ng_fill = if sl.ngrams_buckets == 0 {
        0.0
    } else {
        sl.ngrams_active as f64 / sl.ngrams_buckets as f64
    };
    let r_inner = rw.saturating_sub(4);
    let slab_kvs: [(&str, String, u32); 5] = [
        (
            "vocab.f16",
            format!("{:>9} ({} words @ {}d F16)", fmt_bytes(sl.vocab_bytes), fmt_commas(sl.vocab_words), sl.vocab_dim),
            FG_TITAN,
        ),
        (
            "ngrams.f16",
            format!(
                "{:>9} ({} buckets, {} full [{}])",
                fmt_bytes(sl.ngrams_bytes),
                fmt_compact(sl.ngrams_buckets as u64),
                fmt_pct(sl.ngrams_active, sl.ngrams_buckets as u64),
                bar(ng_fill, 6)
            ),
            FG_TITAN,
        ),
        (
            "mgrams.f16",
            format!(
                "{:>9} (bi {} | tri {} | quad {})",
                fmt_bytes(sl.mgrams_bytes),
                fmt_compact(sl.mgrams_bi),
                fmt_compact(sl.mgrams_tri),
                fmt_compact(sl.mgrams_quad)
            ),
            FG_OK,
        ),
        (
            "infini.idx",
            format!(
                "{:>9} ({} tokens | {} memories)",
                fmt_bytes(sl.infini_bytes),
                fmt_compact(sl.infini_tokens),
                fmt_commas(sl.infini_docs)
            ),
            FG_OK,
        ),
        (
            "vectors.f16",
            format!("{:>9} ({} slots @ {}d F16)", fmt_bytes(sl.vectors_bytes), fmt_commas(sl.vectors_slots), sl.vectors_dim),
            FG_TITAN,
        ),
    ];
    let sig_rows = [
        (String::new(), FG_DIM, 0),
        ("MONITORED AUGMENTATION SIGNATURES".to_string(), FG_CYAN, ATTR_BOLD),
        ("* delivery=\"hook-context\" & kv-cache=\"append-only-delta\"".to_string(), FG_OK, 0),
        ("* omp customType:\"xks-memory\" (append-only tail)".to_string(), FG_TITAN, 0),
        ("* hookSpecificOutput.additionalContext / injectSteps".to_string(), FG_TITAN, 0),
        ("* Ascending memory ID order per Verbal / Code pool".to_string(), FG_TITAN, 0),
        ("* PostGen silent local gen_cue (0 bytes emitted)".to_string(), FG_TITAN, 0),
    ];
    let mut ry = y + 1;
    let ry_lim = y + h - 1;
    if ry < ry_lim {
        let hdr_slabs = format!("BINARY MEMORY SLABS (Total: {})", fmt_bytes(total_slab_bytes));
        buf.put_str(half + 2, ry, r_inner, &trunc_ellipsis(&hdr_slabs, r_inner), Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));
        ry += 1;
    }
    for (k, v, fg) in &slab_kvs {
        if ry >= ry_lim {
            break;
        }
        ry += buf.put_kv_wrapped(
            Rect::new(half + 2, ry, r_inner, ry_lim - ry),
            k,
            12,
            v,
            Style::new(FG_DIM, BG_PANEL, ATTR_BOLD),
            Style::new(*fg, BG_PANEL, 0),
        );
    }
    for (line, fg, attr) in &sig_rows {
        if ry >= ry_lim {
            break;
        }
        ry += buf.put_wrapped(Rect::new(half + 2, ry, r_inner, ry_lim - ry), line, Style::new(*fg, BG_PANEL, *attr));
    }

    // Header fields that the rows above do not cover: drawn below them, wrapped cleanly.
    let left_extra = engine_extra_rows(th);
    cy += 1;
    for (line, fg, attr) in &left_extra {
        if cy >= y_lim {
            break;
        }
        cy += buf.put_wrapped(Rect::new(2, cy, lw, y_lim - cy), line, Style::new(*fg, BG_PANEL, *attr));
    }
    let right_extra = build_extra_rows(th, &app.snap.store_dir, now_unix_us());
    ry += 1;
    for (line, fg, attr) in &right_extra {
        if ry >= ry_lim {
            break;
        }
        ry += buf.put_wrapped(Rect::new(half + 2, ry, r_inner, ry_lim - ry), line, Style::new(*fg, BG_PANEL, *attr));
    }
}

/// `▁▂▃▄▅▆▇█` over a ring, scaled to its own max; also returns (min, median, max).
fn spark(v: &[u32]) -> (String, u32, u32, u32) {
    const G: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let mut s: Vec<u32> = v.iter().copied().filter(|&x| x > 0).collect();
    if s.is_empty() {
        return ("(no samples)".to_string(), 0, 0, 0);
    }
    s.sort_unstable();
    let (mn, md, mx) = (s[0], s[s.len() / 2], s[s.len() - 1]);
    let line = v
        .iter()
        .map(|&x| if x == 0 { ' ' } else { G[((x as u64 * 7) / mx.max(1) as u64) as usize] })
        .collect();
    (line, mn, md, mx)
}

type Row = (String, u32, u32);

fn engine_extra_rows(th: &artichoke_ro::TelemetryHeader) -> Vec<Row> {
    let per = |num: u64, den: u64| if den == 0 { 0.0 } else { num as f64 / den as f64 };
    let mut r: Vec<Row> = vec![
        ("THROUGHPUT & LATENCY (cumulative since store open)".to_string(), FG_CYAN, ATTR_BOLD),
        (
            format!(
                "  Vector Scan      : {} slots in {} = {:.1} M slots/s  |  last {} slots, {} Q4 rescores",
                fmt_compact(th.vec_slots_scanned_total),
                fmt_duration_us(th.vec_scan_us_total),
                per(th.vec_slots_scanned_total, th.vec_scan_us_total),
                fmt_commas(th.last_scan_slots),
                fmt_compact(th.q4_rescores)
            ),
            FG_TITAN,
            0,
        ),
        (
            format!(
                "  Embedding        : {} tokens in {} = {:.1} us/token  |  last {}",
                fmt_compact(th.tokens_embedded_total),
                fmt_duration_us(th.embed_us_total),
                per(th.embed_us_total, th.tokens_embedded_total),
                fmt_duration_us(th.last_embed_us)
            ),
            FG_TITAN,
            0,
        ),
        (
            format!(
                "  Recall           : mean {}  |  last {}  |  {} chars injected ({:.0} per injection)",
                fmt_duration_us(th.recall_us_total.checked_div(th.recalls_total).unwrap_or(0)),
                fmt_duration_us(th.last_recall_us),
                fmt_commas(th.recall_chars_total),
                per(th.recall_chars_total, th.recalls_injected)
            ),
            FG_TITAN,
            0,
        ),
        (
            format!(
                "  Store I/O        : {} read  |  {} written",
                fmt_bytes(th.bytes_read_total),
                fmt_bytes(th.bytes_written_total)
            ),
            FG_TITAN,
            0,
        ),
    ];
    for (name, ring) in [("Scan  ", &th.recent_scan_us), ("Hook  ", &th.recent_hook_us), ("Recall", &th.recent_recall_us)] {
        let (line, mn, md, mx) = spark(ring);
        r.push((
            format!(
                "  {} last 32 : {}  min {} | med {} | max {}",
                name,
                line,
                fmt_duration_us(mn as u64),
                fmt_duration_us(md as u64),
                fmt_duration_us(mx as u64)
            ),
            FG_CYAN,
            0,
        ));
    }
    r.push((String::new(), FG_DIM, 0));
    r.push(("KV APPEND-ONLY LEDGER & INFINI-GRAM LIVE TAIL".to_string(), FG_CYAN, ATTR_BOLD));
    r.push((
        format!(
            "  Prefix Breaks    : {}  |  ledger blocks reused {} / new {}  ({})",
            fmt_commas(th.pteca_kv_prefix_breaks),
            fmt_commas(th.pteca_kv_ledger_reused),
            fmt_commas(th.pteca_kv_ledger_new),
            fmt_bytes(th.pteca_kv_ledger_bytes)
        ),
        if th.pteca_kv_prefix_breaks > 0 { FG_RED } else { FG_OK },
        0,
    ));
    let tail_live = th.infini_tail_builds > 0 || th.infini_tail_docs > 0;
    r.push((
        if tail_live {
            format!(
                "  Live Tail Tier   : {} memories / {} tokens not yet in infini.idx  |  {} hits  |  {} builds, {}",
                fmt_commas(th.infini_tail_docs),
                fmt_compact(th.infini_tail_tokens),
                fmt_commas(th.infini_tail_hits),
                fmt_commas(th.infini_tail_builds),
                fmt_duration_us(th.infini_tail_build_us)
            )
        } else {
            "  Live Tail Tier   : inactive (0 builds; running xksm predates it or nothing newer than infini.idx)".to_string()
        },
        if tail_live { FG_TITAN } else { FG_DIM },
        0,
    ));
    r
}

fn build_extra_rows(th: &artichoke_ro::TelemetryHeader, store: &std::path::Path, now_us: i64) -> Vec<Row> {
    let state = match th.build_state {
        0 => "IDLE",
        1 => "RUNNING",
        2 => "OK",
        3 => "ERROR",
        _ => "?",
    };
    let phase = match th.build_phase {
        0 => "idle",
        1 => "scan_md",
        2 => "reconcile",
        3 => "semantic",
        4 => "q4",
        5 => "lex",
        6 => "warm",
        _ => "?",
    };
    let trigger = match th.build_trigger {
        0 => "manual",
        1 => "login",
        2 => "sync",
        4 => "realtime",
        _ => "?",
    };
    let frac = if th.build_total == 0 { 0.0 } else { th.build_done as f64 / th.build_total as f64 };
    let mg = match artichoke_ro::mgrams_cached(store) {
        Some(ix) => format!(
            "  mgrams.f16       : {} entries @ {}d  |  bi {} / tri {} / quad {} entries over {} / {} / {} corpus tokens",
            fmt_commas(ix.n_entries), ix.dim,
            fmt_compact(ix.counts[0]), fmt_compact(ix.counts[1]), fmt_compact(ix.counts[2]),
            fmt_compact(ix.tokens[0]), fmt_compact(ix.tokens[1]), fmt_compact(ix.tokens[2])
        ),
        None => "  mgrams.f16       : unavailable".to_string(),
    };
    vec![
        ("WORD N-GRAM EMBEDDING TABLE".to_string(), FG_CYAN, ATTR_BOLD),
        (mg, FG_TITAN, 0),
        (String::new(), FG_DIM, 0),
        ("INDEX BUILD & MARKDOWN MIRROR".to_string(), FG_CYAN, ATTR_BOLD),
        (
            format!("  Build            : {} (phase {}, trigger {})  {} / {}  {}", state, phase, trigger,
                fmt_commas(th.build_done), fmt_commas(th.build_total), bar(frac, 10)),
            match th.build_state { 3 => FG_RED, 1 => FG_AMBER, _ => FG_OK },
            0,
        ),
        (
            format!("  Build Timing     : started {}  |  last {} ms  |  {} ops/s  |  {} KiB/s",
                fmt_relative_age(th.build_started_us as i64, now_us), fmt_commas(th.build_last_ms),
                fmt_commas(th.build_rate_ops_s), fmt_commas(th.build_rate_kib_s)),
            FG_TITAN,
            0,
        ),
        (
            format!("  Markdown Mirror  : {} files ({})  |  {} synced  |  {} dirty  |  last sync {}",
                fmt_commas(th.md_files_total), fmt_bytes(th.md_bytes_total), fmt_commas(th.md_synced_total),
                fmt_commas(th.md_dirty_count), fmt_relative_age(th.md_last_sync_us as i64, now_us)),
            if th.md_dirty_count > 0 { FG_AMBER } else { FG_TITAN },
            0,
        ),
    ]
}

fn render_export(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize) {
    let w = buf.width;
    let inner = w.saturating_sub(4);
    buf.draw_box_double(
        Rect::new(0, y, w, h),
        "EXPORT, ACTIVE FILTERS & OPERATOR GUIDE",
        FG_CYAN,
        FG_TITAN,
        BG_PANEL,
    );
    let status_kvs: [(&str, String, u32); 4] = [
        ("Memory Store (RO)", app.snap.store_dir.display().to_string(), FG_CYAN),
        (
            "Telemetry Source",
            app.trace_path
                .as_deref()
                .unwrap_or("Live Artichoke telemetry.bin SHM (use `xksm ledger-check` for SHA-256 chain audit)")
                .to_string(),
            FG_TITAN,
        ),
        (
            "Active Filters",
            format!(
                "Augmented Only = {} | Harness = {} | Refresh = {}",
                if app.aug_only { "ON" } else { "OFF" },
                app.harness_filter(),
                if app.paused { "PAUSED" } else { "LIVE" }
            ),
            FG_AMBER,
        ),
        (
            "Last Status",
            if app.status_note.is_empty() {
                "Ready (all systems nominal)".to_string()
            } else {
                app.status_note.clone()
            },
            FG_OK,
        ),
    ];
    let controls: [(&str, &str); 12] = [
        ("Left / Right / v", "Cycle Tab 9 sub-views (1 Live .. 7 Opt & Recurrence)"),
        ("O / F", "Jump directly to View 7 (Opt & Recurrence) or View 6 (Token Flow)"),
        ("1 .. 9 / Tab", "Switch top-level xksm-tui tabs (Tab 9 = Deep Token Inspect)"),
        ("Up / Down / j / k", "Move cursor across intercepted hook events (PgUp/PgDn by 10)"),
        ("Enter / Esc", "Drill down Live -> Token Dossier -> Token Flow (Esc returns to Live)"),
        ("[ / ]", "Cycle through recalled memory F16 vectors in View 2 Dossier"),
        ("f", "Toggle Augmented-Only filter (hide non-augmented events)"),
        ("h", "Cycle Harness filter (all -> omp -> agy -> codex -> claude-code -> cursor)"),
        ("Space", "Pause / resume live telemetry refresh"),
        ("r", "Force immediate read-only reload of telemetry.bin and binary slabs"),
        ("e", "Export redacted JSONL report (SHA-256 metadata, 0 plaintext) -> ./dti-v-export.jsonl"),
        ("? / q", "Toggle global xksm-tui help overlay / quit cleanly"),
    ];
    let mut row = 0usize;
    let lim = h.saturating_sub(2);
    for (k, v, fg) in &status_kvs {
        if row >= lim {
            break;
        }
        row += buf.put_kv_wrapped(
            Rect::new(2, y + 1 + row, inner, lim - row),
            k,
            18,
            v,
            Style::new(FG_DIM, BG_PANEL, ATTR_BOLD),
            Style::new(*fg, BG_PANEL, 0),
        );
    }
    row += 1;
    if row < lim {
        buf.put_str(
            2,
            y + 1 + row,
            inner,
            &trunc_ellipsis("KEYBOARD CONTROLS (EMBEDDED TAB 9 INSPECT)", inner),
            Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD),
        );
        row += 1;
    }
    for (k, desc) in &controls {
        if row >= lim {
            break;
        }
        row += buf.put_kv_wrapped(
            Rect::new(2, y + 1 + row, inner, lim - row),
            k,
            18,
            desc,
            Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD),
            Style::new(FG_TITAN, BG_PANEL, 0),
        );
    }
}

fn render_help_overlay(buf: &mut ScreenBuffer) {
    let w = buf.width;
    let h = buf.height;
    let mw = 74usize.min(w.saturating_sub(4));
    let mh = 16usize.min(h.saturating_sub(4));
    let mx = (w.saturating_sub(mw)) / 2;
    let my = (h.saturating_sub(mh)) / 2;
    let r = Rect::new(mx, my, mw, mh);
    buf.draw_box_double(r, "QUICK HELP & TELEMETRY GLOSSARY (Esc or ? to close)", FG_AMBER, FG_TITAN, BG_MODAL);
    let iw = mw.saturating_sub(4);
    let lines = [
        ("KEYS: [Left/Right/v] Sub-Views (1-7) | [O] Opt/Rec | [F] Flow | [j/k] Sel", FG_CYAN),
        ("      [Enter] Dossier | [[/]] Vec | [f] Aug | [h] Har | [Space] Pause | [e] Exp", FG_CYAN),
        ("", FG_DIM),
        ("M-Grams (Word)  : Multi-order word 2/3/4-gram F16 phrase vectors (mgrams.f16)", FG_AMBER),
        ("N-Grams (Char)  : Character 3..5-gram subword F16 OOV buckets (ngrams.f16)", FG_CYAN),
        ("Infini-Grams    : Dynamic variable-length token suffix array k<=32 (infini.idx)", FG_OK),
        ("Prefix Safe     : Context appended strictly at turn tail (0 prefix edits)", FG_OK),
        ("Dedup Skips     : Already-cached memories skipped by session cooldown ledger", FG_AMBER),
        ("BREACH / THRASH : Earlier prompt bytes mutated; KV cache was invalidated!", FG_RED),
        ("F16 Spectrum    : Live 128-dim IEEE-754 F16 vector unpacked via host SIMD", FG_TITAN),
    ];
    let mut hy = my + 1;
    let hy_lim = my + mh - 1;
    for (line, fg) in &lines {
        if hy >= hy_lim {
            break;
        }
        hy += buf.put_wrapped(Rect::new(mx + 2, hy, iw, hy_lim - hy), line, Style::new(*fg, BG_MODAL, 0));
    }
}

fn render_footer(buf: &mut ScreenBuffer, app: &AppState) {
    let w = buf.width;
    let y = buf.height - 1;
    buf.fill_rect(Rect::new(0, y, w, 1), FG_DIM, BG_BANNER);
    let keys = if w < 114 {
        " [Left/Right/v] Views [O] Opt/Rec [F] Flow [j/k] Sel [f] Aug [h] Har [e] Exp"
    } else {
        " [Left/Right/v] Sub-Views (1-7)  [O] Opt & Recurrence  [F] Token Flow  [j/k] Sel  [Enter] Dossier  [f] Aug  [h] Harness  [Space] Pause  [e] Export"
    };
    let note_len = if app.status_note.is_empty() { 0 } else { app.status_note.len() + 3 };
    let key_max = w.saturating_sub(note_len);
    buf.put_str(0, y, key_max, &trunc_ellipsis(keys, key_max), Style::new(FG_DIM, BG_BANNER, ATTR_DIM));
    if !app.status_note.is_empty() && note_len < w {
        let n = format!(" {} ", app.status_note);
        let nx = w.saturating_sub(n.len());
        buf.put_str(nx, y, n.len(), &n, Style::new(FG_OK, BG_BANNER, ATTR_BOLD));
    }
}

pub fn visibility_legend() -> [VisibilityClass; 3] {
    [
        VisibilityClass::Visible,
        VisibilityClass::Inferred,
        VisibilityClass::OpaqueEncrypted,
    ]
}

/// Per-side statistics of a token stream, measured against the live infini.idx.
#[derive(Default, Clone, Copy)]
struct FlowStats {
    tokens: u64,
    unique: u64,
    bytes: u64,
    /// OOV, uni, bi, tri, quad, inf (k >= 5)
    order: [u64; 6],
    k_sum: u64,
}

fn flow_tokens(
    text: &str,
    cap: usize,
    ix: Option<&artichoke_ro::InfiniIndex>,
) -> (Vec<augment::PtecToken>, Vec<u32>, FlowStats) {
    let toks = augment::tokenize_pteca(text, cap);
    let ids: Vec<u32> = toks.iter().map(|t| t.tok_id).collect();
    let lens: Vec<u32> = match ix {
        Some(ix) => (0..ids.len()).map(|p| ix.match_at(&ids, p).len).collect(),
        None => Vec::new(),
    };
    let mut s = FlowStats { tokens: toks.len() as u64, bytes: text.len() as u64, ..FlowStats::default() };
    let mut u = ids.clone();
    u.sort_unstable();
    u.dedup();
    s.unique = u.len() as u64;
    for &l in &lens {
        s.order[(l as usize).min(5)] += 1;
        s.k_sum += l as u64;
    }
    (toks, lens, s)
}

const fn order_fg(len: u32) -> u32 {
    match len {
        0 => FG_RED,
        1 => FG_DIM,
        2 => FG_CYAN,
        3 | 4 => FG_AMBER,
        _ => FG_OK,
    }
}

/// Lay tokens out as wrapped chips coloured by detected n-gram order; tokens present on the
/// other side are drawn reversed. Returns the number of rows used.
fn draw_chips(
    buf: &mut ScreenBuffer,
    r: Rect,
    toks: &[augment::PtecToken],
    lens: &[u32],
    shared: &std::collections::HashSet<u32>,
) -> usize {
    let (mut x, mut row) = (r.x, 0usize);
    for (i, t) in toks.iter().enumerate() {
        let w = crate::term::str_width(t.text.as_str()).min(r.w.saturating_sub(1)).max(1);
        if x + w > r.x + r.w {
            row += 1;
            x = r.x;
        }
        if row >= r.h {
            let more = format!(" +{} more", toks.len() - i);
            buf.put_str(r.x + r.w.saturating_sub(more.len()), r.y + r.h - 1, more.len(), &more, Style::new(FG_DIM, BG_PANEL, ATTR_BOLD));
            return r.h;
        }
        let fg = lens.get(i).map_or(FG_TITAN, |&l| order_fg(l));
        let attr = if shared.contains(&t.tok_id) { ATTR_REV } else { 0 };
        buf.put_str(x, r.y + row, w, &t.text, Style::new(fg, BG_PANEL, attr));
        x += w + 1;
    }
    row + 1
}

/// Two bars on one shared scale so the received and sent figures read relative to each other.
fn pair_bars(a: u64, b: u64, cells: usize) -> (String, String) {
    let m = a.max(b).max(1) as f64;
    (bar(a as f64 / m, cells), bar(b as f64 / m, cells))
}

fn render_flow(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize) {
    let w = buf.width;
    let half = w / 2;
    let flow_h = 1usize;
    let rem_h = h.saturating_sub(flow_h);
    let top_h = (rem_h * 11 / 20).max(8);
    let bot_h = rem_h.saturating_sub(top_h);
    let py = y + flow_h;

    buf.draw_box_double(Rect::new(0, py, half, top_h), "BEFORE AUGMENTATION (Raw Turn Tokens)", FG_CYAN, FG_TITAN, BG_PANEL);
    buf.draw_box_double(Rect::new(half, py, w - half, top_h), "AFTER AUGMENTATION (Raw + Injected Context)", FG_AMBER, FG_TITAN, BG_PANEL);
    buf.draw_box_double(Rect::new(0, py + top_h, w, bot_h), "TOKEN FLOW CONTRAST (Before vs After Augmentation)", FG_OK, FG_TITAN, BG_PANEL);

    let Some(e) = app.selected_entry() else {
        buf.put_str(2, py + 1, half.saturating_sub(4), "No event selected (j/k in View 1 or 2).", Style::new(FG_DIM, BG_PANEL, 0));
        return;
    };
    let index = artichoke_ro::infini_cached(&app.snap.store_dir);
    let ix = index.as_deref();
    let (rt, rl, rs) = flow_tokens(&e.query, 512, ix);
    let (st, sl, ss) = flow_tokens(&e.payload, 4096, ix);
    let rset: std::collections::HashSet<u32> = rt.iter().map(|t| t.tok_id).collect();
    let sset: std::collections::HashSet<u32> = st.iter().map(|t| t.tok_id).collect();
    let shared_n = rset.intersection(&sset).count() as u64;
    let after_unique = rset.union(&sset).count() as u64;
    let after_tokens = rs.tokens + ss.tokens;
    let after_bytes = rs.bytes + ss.bytes;
    let ptok = augment::parse_ptok_records(&e.payload);

    // Top 1-row Token Flow pipeline strip: BEFORE -> xksm Augmentation -> AFTER
    let flow_strip = format!(
        " FLOW #{}: [BEFORE: {} raw tok ({})] ─▶ [xksm {}: +{} aug tok] ─▶ [AFTER: {} total tok ({})]",
        e.seq,
        fmt_commas(rs.tokens),
        fmt_bytes(rs.bytes),
        e.inspection.sig.label(),
        fmt_commas(ss.tokens),
        fmt_commas(after_tokens),
        fmt_bytes(after_bytes),
    );
    buf.fill_rect(Rect::new(0, y, w, 1), FG_CYAN, BG_BANNER);
    buf.put_str(0, y, w, &trunc_ellipsis(&flow_strip, w), Style::new(FG_CYAN, BG_BANNER, ATTR_BOLD));

    // Header lines inside each top pane (concise, zero clipping at 120 cols)
    let lw = half.saturating_sub(4);
    let rw = (w - half).saturating_sub(4);
    let lhdr = format!(
        "#{} {} -> {} | {} tok ({} uniq, {})",
        e.seq, e.harness, e.event, rs.tokens, rs.unique, fmt_bytes(rs.bytes)
    );
    let rhdr = format!(
        "{} | +{} -> {} tok ({} uniq, {}) | {} ptok",
        e.inspection.sig.label(),
        ss.tokens,
        after_tokens,
        after_unique,
        fmt_bytes(after_bytes),
        ptok.len()
    );
    buf.put_str(2, py + 1, lw, &trunc_ellipsis(&lhdr, lw), Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD));
    buf.put_str(half + 2, py + 1, rw, &trunc_ellipsis(&rhdr, rw), Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));

    let legend = "Order: red OOV | dim 1w | cyan 2w | yellow 3/4w | green 5+w | rev=shared";
    buf.put_str(2, py + 2, lw, &trunc_ellipsis(legend, lw), Style::new(FG_DIM, BG_PANEL, 0));
    buf.put_str(half + 2, py + 2, rw, &trunc_ellipsis(legend, rw), Style::new(FG_DIM, BG_PANEL, 0));

    let chip_h = top_h.saturating_sub(4);
    if rt.is_empty() {
        buf.put_str(2, py + 3, lw, "(no raw query tokens captured in ring slot)", Style::new(FG_DIM, BG_PANEL, 0));
    } else {
        draw_chips(buf, Rect::new(2, py + 3, lw, chip_h), &rt, &rl, &sset);
    }

    // Right pane: AFTER augmentation = preserved raw prefix + [+AUGMENTED TAIL] + injected tokens
    let rec_rows = if ptok.is_empty() { 0 } else { (ptok.len() + 1).min(chip_h / 2) };
    let after_chip_h = chip_h.saturating_sub(rec_rows);
    if st.is_empty() && rt.is_empty() {
        buf.put_str(half + 2, py + 3, rw, "(no tokens)", Style::new(FG_DIM, BG_PANEL, 0));
    } else if st.is_empty() {
        buf.put_str(half + 2, py + 3, rw, "(unchanged -- no augmentation injected on this event)", Style::new(FG_DIM, BG_PANEL, 0));
    } else {
        let mut ay = py + 3;
        let a_lim = py + 3 + after_chip_h;
        if !rt.is_empty() && ay + 2 < a_lim {
            let prefix_h = (after_chip_h / 3).clamp(1, 3);
            let used = draw_chips(buf, Rect::new(half + 2, ay, rw, prefix_h), &rt, &rl, &sset);
            ay += used;
            if ay < a_lim {
                let marker = format!("──▶ [+AUGMENTED TAIL: +{} tok ({})] ──", ss.tokens, e.inspection.sig.label());
                buf.put_str(half + 2, ay, rw, &trunc_ellipsis(&marker, rw), Style::new(FG_OK, BG_PANEL, ATTR_BOLD));
                ay += 1;
            }
        }
        if ay < a_lim {
            draw_chips(buf, Rect::new(half + 2, ay, rw, a_lim - ay), &st, &sl, &rset);
        }
    }

    if rec_rows > 0 {
        let ry = py + 3 + chip_h - rec_rows;
        buf.put_str(half + 2, ry, rw, &trunc_ellipsis("PER-TOKEN N-GRAM RECORDS (tok | k | gram | occ | mem)", rw), Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD));
        let gw = rw.saturating_sub(36).clamp(10, 32);
        for (i, p) in ptok.iter().take(rec_rows - 1).enumerate() {
            let line = format!(
                "tok {:>4} | {:>2}w | {} | {:>5} | #{}",
                p.token,
                p.k,
                pad_left(&p.gram, gw),
                fmt_compact(p.occ),
                p.mem_id
            );
            buf.put_str(half + 2, ry + 1 + i, rw, &trunc_ellipsis(&line, rw), Style::new(order_fg(p.k), BG_PANEL, 0));
        }
    }

    // Bottom Before vs After Contrast Table
    let iw = w.saturating_sub(4);
    let cells = ((iw.saturating_sub(64)) / 2).clamp(6, 28);
    let by = py + top_h + 1;
    let head = format!(
        "{:<20} {:>9} {:>9} {:>9}   {:<c$}   {:<c$}",
        "METRIC (this event)", "BEFORE", "AFTER", "DELTA", "before", "after", c = cells
    );
    buf.put_str(2, by, iw, &trunc_ellipsis(&head, iw), Style::new(FG_AMBER, BG_PANEL, ATTR_BOLD));
    let delta_s = |a: u64, b: u64| -> String {
        if b >= a {
            format!("+{}", fmt_compact(b - a))
        } else {
            format!("-{}", fmt_compact(a - b))
        }
    };
    let rows: [(&str, u64, u64, u32); 10] = [
        ("Total tokens", rs.tokens, after_tokens, FG_TITAN),
        ("Unique tokens", rs.unique, after_unique, FG_TITAN),
        ("Payload bytes", rs.bytes, after_bytes, FG_TITAN),
        ("OOV (k=0)", rs.order[0], rs.order[0] + ss.order[0], FG_RED),
        ("1-gram (uni)", rs.order[1], rs.order[1] + ss.order[1], FG_DIM),
        ("M-Gram 2w (bi)", rs.order[2], rs.order[2] + ss.order[2], FG_CYAN),
        ("M-Gram 3w (tri)", rs.order[3], rs.order[3] + ss.order[3], FG_AMBER),
        ("M-Gram 4w (quad)", rs.order[4], rs.order[4] + ss.order[4], FG_AMBER),
        ("Infini (k>=5)", rs.order[5], rs.order[5] + ss.order[5], FG_OK),
        ("Shared overlap", shared_n, shared_n, FG_CYAN),
    ];
    let avail = bot_h.saturating_sub(2);
    let mut line_no = 1usize;
    for (name, a, b, fg) in rows {
        if line_no >= avail {
            break;
        }
        let (ba, bb) = pair_bars(a, b, cells);
        let l = format!(
            "{:<20} {:>9} {:>9} {:>9}   {}   {}",
            name, fmt_commas(a), fmt_commas(b), delta_s(a, b), ba, bb
        );
        buf.put_str(2, by + line_no, iw, &trunc_ellipsis(&l, iw), Style::new(fg, BG_PANEL, 0));
        line_no += 1;
    }

    // Whole-ring before vs after sparklines
    if line_no + 3 < avail {
        let aug: Vec<&TimelineEntry> = app.entries.iter().filter(|x| x.inspection.sig.is_augmented()).collect();
        let (mut ra, mut sa) = (Vec::new(), Vec::new());
        for x in aug.iter().rev() {
            let b_tok = augment::tokenize_pteca(&x.query, 512).len() as u32;
            let a_tok = b_tok + augment::tokenize_pteca(&x.payload, 4096).len() as u32;
            ra.push(b_tok);
            sa.push(a_tok);
        }
        let (rsum, ssum): (u64, u64) = (ra.iter().map(|&v| v as u64).sum(), sa.iter().map(|&v| v as u64).sum());
        let ptok_ev = aug.iter().filter(|x| x.inspection.sig == AugSignature::PerTokenNgram).count();
        let mx = ra.iter().chain(sa.iter()).copied().max().unwrap_or(1).max(1);
        let sp = |v: &[u32]| -> String {
            const G: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
            v.iter().map(|&x| if x == 0 { ' ' } else { G[((x as u64 * 7) / mx as u64) as usize] }).collect()
        };
        let l0 = format!(
            "RING ({} augmented, {} per-token): BEFORE {} tok ─▶ AFTER {} tok (+{} tok)",
            aug.len(), ptok_ev, fmt_commas(rsum), fmt_commas(ssum), fmt_commas(ssum.saturating_sub(rsum))
        );
        buf.put_str(2, by + line_no + 1, iw, &trunc_ellipsis(&l0, iw), Style::new(FG_CYAN, BG_PANEL, ATTR_BOLD));
        buf.put_str(2, by + line_no + 2, iw, &trunc_ellipsis(&format!("before/event {}", sp(&ra)), iw), Style::new(FG_CYAN, BG_PANEL, 0));
        buf.put_str(2, by + line_no + 3, iw, &trunc_ellipsis(&format!("after/event  {}  (shared scale, max {} tok)", sp(&sa), mx), iw), Style::new(FG_AMBER, BG_PANEL, 0));
    }
}

/// View 7: Closed-Loop Input/Output Token Optimizer & PTECA Observable Output-Stream Recurrence Monitor.
fn render_opt_loop(buf: &mut ScreenBuffer, app: &AppState, y: usize, h: usize) {
    let w = buf.width;
    let th = &app.snap.hdr;
    let half = (w / 2).max(32);
    let bot_h = (h / 2).clamp(9, 14).min(h.saturating_sub(6));
    let top_h = h.saturating_sub(bot_h);

    buf.draw_box_double(
        Rect::new(0, y, half, top_h),
        "INPUT OPTIMIZER (LLMLingua-2 + Obs Masking + Prefetch)",
        FG_CYAN,
        FG_TITAN,
        BG_PANEL,
    );
    buf.draw_box_double(
        Rect::new(half, y, w.saturating_sub(half), top_h),
        "OUTPUT OPTIMIZER (Budget Classifier B*(q) + Reuse)",
        FG_AMBER,
        FG_TITAN,
        BG_PANEL,
    );
    buf.draw_box_double(
        Rect::new(0, y + top_h, w, bot_h),
        "PTECA OBSERVABLE OUTPUT-STREAM RECURRENCE & LOOP MONITOR (5 Signals + Safety Gate)",
        if th.opt_rec_reassess > 0 || th.opt_rec_intervene > 0 { FG_AMBER } else { FG_OK },
        FG_TITAN,
        BG_PANEL,
    );

    // Top-Left: Input Optimizer telemetry
    let lw = half.saturating_sub(4);
    let comp_ratio = if th.opt_compress_kept_tokens > 0 {
        th.opt_compress_orig_tokens as f64 / th.opt_compress_kept_tokens as f64
    } else {
        1.0
    };
    let comp_save = if th.opt_compress_orig_tokens > 0 {
        100.0 * (1.0 - (th.opt_compress_kept_tokens as f64 / th.opt_compress_orig_tokens as f64))
    } else {
        0.0
    };
    let obs_save = if th.opt_obs_orig_bytes > 0 {
        100.0 * (1.0 - (th.opt_obs_condensed_bytes as f64 / th.opt_obs_orig_bytes as f64))
    } else {
        0.0
    };
    let pref_hit = if th.opt_prefetch_staged > 0 {
        100.0 * (th.opt_prefetch_promoted as f64 / th.opt_prefetch_staged as f64)
    } else {
        0.0
    };
    let in_rows: [(String, u32, u32); 9] = [
        ("STATISTICAL COMPRESSION  U(t_i) = aR + bN + gI + dC - lD".to_string(), FG_CYAN, ATTR_BOLD),
        (
            format!(
                "  Calls: {} | Tokens: {} -> {} ({:.2}x, {:.1}% saved)",
                fmt_commas(th.opt_compress_calls),
                fmt_compact(th.opt_compress_orig_tokens),
                fmt_compact(th.opt_compress_kept_tokens),
                comp_ratio,
                comp_save.max(0.0)
            ),
            FG_TITAN,
            0,
        ),
        (
            format!(
                "  Protected constraints/negation/numbers: {} tok (never deleted by predictability)",
                fmt_commas(th.opt_compress_protected_tokens)
            ),
            FG_OK,
            0,
        ),
        ("TOOL OBSERVATION MASKING (JetBrains / Microsoft ACON)".to_string(), FG_CYAN, ATTR_BOLD),
        (
            format!(
                "  Masked calls: {} | {} -> {} ({:.1}% cut; lossless in Artichoke mem_XXXXXX)",
                fmt_commas(th.opt_obs_calls),
                fmt_bytes(th.opt_obs_orig_bytes),
                fmt_bytes(th.opt_obs_condensed_bytes),
                obs_save.max(0.0)
            ),
            FG_TITAN,
            0,
        ),
        ("DEMAND-PAGED PREDICTIVE PREFETCH (0 cloud tokens staged)".to_string(), FG_CYAN, ATTR_BOLD),
        (
            format!(
                "  Staged RAM: {} | Promoted: {} ({:.1}%) | Discarded locally: {}",
                fmt_commas(th.opt_prefetch_staged),
                fmt_commas(th.opt_prefetch_promoted),
                pref_hit,
                fmt_commas(th.opt_prefetch_discarded)
            ),
            FG_TITAN,
            0,
        ),
        (
            "  CLI: xksm compress | xksm condense | xksm stream --recurrence".to_string(),
            FG_DIM,
            0,
        ),
        (
            format!(
                "  Index base: infini.idx {} tok | mgrams {} | vocab {}",
                fmt_compact(app.snap.slabs.infini_tokens),
                fmt_compact(app.snap.slabs.mgrams_bi + app.snap.slabs.mgrams_tri + app.snap.slabs.mgrams_quad),
                fmt_compact(app.snap.slabs.vocab_words)
            ),
            FG_DIM,
            0,
        ),
    ];
    let mut ly = y + 1;
    let ly_lim = y + top_h.saturating_sub(1);
    for (txt, fg, attr) in &in_rows {
        if ly >= ly_lim {
            break;
        }
        ly += buf.put_wrapped(Rect::new(2, ly, lw, ly_lim - ly), txt, Style::new(*fg, BG_PANEL, *attr));
    }

    // Top-Right: Output Optimizer (Budget Classifier B*(q) + Reuse)
    let rw = w.saturating_sub(half).saturating_sub(4);
    let b_tot = (th.opt_budget_low + th.opt_budget_med + th.opt_budget_high).max(1);
    let low_frac = th.opt_budget_low as f64 / b_tot as f64;
    let med_frac = th.opt_budget_med as f64 / b_tot as f64;
    let high_frac = th.opt_budget_high as f64 / b_tot as f64;
    let bw = rw.saturating_sub(36).clamp(6, 20);
    let out_rows: [(String, u32, u32, bool); 9] = [
        ("ADAPTIVE REASONING BUDGET  B*(q) = min_b { b : P_hat >= tau }".to_string(), FG_AMBER, ATTR_BOLD, false),
        (
            format!(
                "LOW  (  512 tok): {:>5} [{}] {:>5}",
                fmt_compact(th.opt_budget_low),
                bar(low_frac, bw),
                fmt_pct(th.opt_budget_low, b_tot)
            ),
            FG_OK,
            0,
            true,
        ),
        (
            format!(
                "MED  (2,048 tok): {:>5} [{}] {:>5}",
                fmt_compact(th.opt_budget_med),
                bar(med_frac, bw),
                fmt_pct(th.opt_budget_med, b_tot)
            ),
            FG_CYAN,
            0,
            true,
        ),
        (
            format!(
                "HIGH (8,192 tok): {:>5} [{}] {:>5}",
                fmt_compact(th.opt_budget_high),
                bar(high_frac, bw),
                fmt_pct(th.opt_budget_high, b_tot)
            ),
            FG_AMBER,
            0,
            true,
        ),
        ("HISTORICAL REASONING REUSE & BF16 d1 CALIBRATION".to_string(), FG_AMBER, ATTR_BOLD, false),
        (
            format!(
                "Verified prior-solution reuse hits: {} (skips redundant CoT)",
                fmt_commas(th.opt_budget_reuse_hits)
            ),
            FG_OK,
            0,
            false,
        ),
        (
            "Retries auto-escalate tier; outcomes calibrate KV beta priors".to_string(),
            FG_TITAN,
            0,
            false,
        ),
        (
            "CLI: xksm budget [--tau 0.80] [--retries N] <query>".to_string(),
            FG_DIM,
            0,
            true,
        ),
        (
            "Audit: xksm ledger-check (SHA-256 chain & 0 plaintext)".to_string(),
            FG_DIM,
            0,
            true,
        ),
    ];
    let mut ry = y + 1;
    let ry_lim = y + top_h.saturating_sub(1);
    for (txt, fg, attr, fixed) in &out_rows {
        if ry >= ry_lim {
            break;
        }
        if *fixed {
            buf.put_str(half + 2, ry, rw, &trunc_ellipsis(txt, rw), Style::new(*fg, BG_PANEL, *attr));
            ry += 1;
        } else {
            ry += buf.put_wrapped(Rect::new(half + 2, ry, rw, ry_lim - ry), txt, Style::new(*fg, BG_PANEL, *attr));
        }
    }

    // Bottom: 5-Signal PTECA Observable Output-Stream Recurrence Monitor (fits 80x24 with zero clipping)
    let iw = w.saturating_sub(4);
    let rec_tot = th.opt_rec_continue + th.opt_rec_warn + th.opt_rec_reassess + th.opt_rec_intervene;
    let rec_rows: [(String, u32, u32); 6] = [
        (
            format!(
                "VERDICTS ({}): CONT {} | WARN {} | REASSESS {} | INTERVENE {}",
                fmt_commas(rec_tot),
                fmt_commas(th.opt_rec_continue),
                fmt_commas(th.opt_rec_warn),
                fmt_commas(th.opt_rec_reassess),
                fmt_commas(th.opt_rec_intervene)
            ),
            if th.opt_rec_intervene > 0 || th.opt_rec_reassess > 0 { FG_AMBER } else { FG_OK },
            ATTR_BOLD,
        ),
        (
            format!(
                "[1] Repeat Span: max {} tok (>=8 warn, >=12 loop) | [2] Span Cos: 24t SIMD (>=0.85)",
                fmt_commas(th.opt_rec_longest_repeat)
            ),
            if th.opt_rec_longest_repeat >= 12 { FG_RED } else if th.opt_rec_longest_repeat >= 8 { FG_AMBER } else { FG_TITAN },
            0,
        ),
        (
            format!(
                "[3] Tool Loops (0 env): {} | [4] Disproven Hits: {} | [5] Stagnant: 1024b Bloom",
                fmt_commas(th.opt_rec_tool_loops),
                fmt_commas(th.opt_rec_disproven_hits)
            ),
            if th.opt_rec_tool_loops > 0 || th.opt_rec_disproven_hits > 0 { FG_RED } else { FG_TITAN },
            0,
        ),
        (
            "SAFETY GATE: INTERVENE requires completion proof OR validated recovery; else REASSESS.".to_string(),
            FG_CYAN,
            ATTR_BOLD,
        ),
        (
            "VISIBILITY BOUNDARY: Observable API stream only; no billed-token recovery or private CoT.".to_string(),
            FG_AMBER,
            0,
        ),
        (
            "CLI: xksm recurrence [--completion] [--recovery] [--failed TEXT] < stream.txt".to_string(),
            FG_DIM,
            0,
        ),
    ];
    let by_lim = y + h.saturating_sub(1);
    for (by, (txt, fg, attr)) in (y + top_h + 1..).zip(rec_rows.iter()) {
        if by >= by_lim {
            break;
        }
        buf.put_str(2, by, iw, &trunc_ellipsis(txt, iw), Style::new(*fg, BG_PANEL, *attr));
    }
}

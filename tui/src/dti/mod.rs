//! Embedded zero-dependency Deep Token Inspection & Closed-Loop Optimization module for xksm-tui.
//!
//! Integrates all 6 passive read-only inspection views from `dti-v` (Live Stream, Token Dossier,
//! KV-Cache Safety, Memory Telemetry, Export & Help, Token Flow) PLUS View 7 (Opt & Recurrence:
//! LLMLingua-2 statistical compression, JetBrains/ACON observation masking, demand-paged prefetch,
//! adaptive reasoning-budget B*(q), and the 5-signal safety-gated PTECA recurrence monitor).

pub mod artichoke_ro;
pub mod augment;
pub mod buffer;
pub mod fmt_human;
pub mod render;
pub mod simd;

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use crate::term::{Key, Rect, Screen};
use augment::{KvPrefixAuditor, TimelineEntry};
use buffer::ScreenBuffer;
use render::{render_app, visibility_legend, AppState, View, HARNESS_FILTERS};

pub struct DtiPanel {
    pub app: AppState,
}

impl DtiPanel {
    pub fn load(art_dir: &Path) -> Self {
        Self {
            app: build_state(art_dir),
        }
    }

    pub fn refresh(&mut self, art_dir: &Path) {
        if self.app.paused {
            return;
        }
        self.force_refresh(art_dir);
    }

    pub fn force_refresh(&mut self, art_dir: &Path) {
        let prev_view = self.app.view;
        let prev_sel = self.app.selected;
        let prev_mem = self.app.selected_mem_idx;
        let prev_aug = self.app.aug_only;
        let prev_har = self.app.harness_filter_idx;
        let prev_paused = self.app.paused;
        let prev_note = self.app.status_note.clone();

        self.app = build_state(art_dir);
        self.app.view = prev_view;
        self.app.aug_only = prev_aug;
        self.app.harness_filter_idx = prev_har;
        self.app.paused = prev_paused;
        let lim = self.app.visible_indices().len().saturating_sub(1);
        self.app.selected = prev_sel.min(lim);
        self.app.selected_mem_idx = prev_mem;
        self.app.status_note = prev_note;
    }

    pub fn set_view(&mut self, view: View) {
        self.app.view = view;
    }

    pub fn draw(&self, scr: &mut Screen, area: Rect) {
        if area.w == 0 || area.h == 0 {
            return;
        }
        let mut buf = ScreenBuffer::new(area.w as usize, area.h as usize);
        render_app(&mut buf, &self.app);
        buf.blit_to_screen(scr, area);
    }

    /// Handle Tab 9 (`Inspect`) keystrokes; returns an optional status note for xksm-tui's bar.
    pub fn handle_key(&mut self, key: Key, art_dir: &Path) -> Option<String> {
        let app = &mut self.app;
        match key {
            Key::Right | Key::Char('v') => {
                app.view = match app.view {
                    View::Timeline => View::Dossier,
                    View::Dossier => View::KvAudit,
                    View::KvAudit => View::ShmTelemetry,
                    View::ShmTelemetry => View::Export,
                    View::Export => View::TokenFlow,
                    View::TokenFlow => View::OptLoop,
                    View::OptLoop => View::Timeline,
                };
                Some(format!("inspect view {}/7", app.view.index()))
            }
            Key::Left | Key::Char('V') => {
                app.view = match app.view {
                    View::Timeline => View::OptLoop,
                    View::Dossier => View::Timeline,
                    View::KvAudit => View::Dossier,
                    View::ShmTelemetry => View::KvAudit,
                    View::Export => View::ShmTelemetry,
                    View::TokenFlow => View::Export,
                    View::OptLoop => View::TokenFlow,
                };
                Some(format!("inspect view {}/7", app.view.index()))
            }
            Key::Char('O') => {
                app.view = View::OptLoop;
                Some("inspect view 7/7: Opt & Recurrence".into())
            }
            Key::Char('F') => {
                app.view = View::TokenFlow;
                Some("inspect view 6/7: Token Flow (Before vs After)".into())
            }
            Key::Up | Key::Char('k') => {
                app.selected = app.selected.saturating_sub(1);
                app.selected_mem_idx = 0;
                None
            }
            Key::Down | Key::Char('j') => {
                let lim = app.visible_indices().len().saturating_sub(1);
                if app.selected < lim {
                    app.selected += 1;
                    app.selected_mem_idx = 0;
                }
                None
            }
            Key::PgUp => {
                app.selected = app.selected.saturating_sub(10);
                app.selected_mem_idx = 0;
                None
            }
            Key::PgDn => {
                let lim = app.visible_indices().len().saturating_sub(1);
                app.selected = (app.selected + 10).min(lim);
                app.selected_mem_idx = 0;
                None
            }
            Key::Char('[') => {
                app.selected_mem_idx = app.selected_mem_idx.saturating_sub(1);
                None
            }
            Key::Char(']') => {
                if let Some(e) = app.selected_entry() {
                    let n = e.inspection.memories.len();
                    if n > 1 {
                        app.selected_mem_idx = (app.selected_mem_idx + 1) % n;
                    }
                }
                None
            }
            Key::Char(' ') => {
                app.paused = !app.paused;
                let msg = if app.paused { "Inspect paused" } else { "Inspect live" };
                app.status_note = msg.to_string();
                Some(msg.into())
            }
            Key::Char('f') => {
                app.aug_only = !app.aug_only;
                app.selected = 0;
                app.selected_mem_idx = 0;
                let msg = if app.aug_only { "Augmented only" } else { "All events" };
                app.status_note = msg.to_string();
                Some(msg.into())
            }
            Key::Char('h') => {
                app.harness_filter_idx = (app.harness_filter_idx + 1) % HARNESS_FILTERS.len();
                app.selected = 0;
                app.selected_mem_idx = 0;
                let msg = format!("Inspect harness: {}", app.harness_filter());
                app.status_note = msg.clone();
                Some(msg)
            }
            Key::Char('e') => {
                let p = Path::new("dti-v-export.jsonl");
                let msg = match export_redacted_jsonl(app, p) {
                    Ok(n) => format!("Exported {n} redacted events -> dti-v-export.jsonl"),
                    Err(err) => format!("Export error: {err}"),
                };
                app.status_note = msg.clone();
                Some(msg)
            }
            Key::Enter => {
                if app.view == View::Timeline {
                    app.view = View::Dossier;
                    Some("inspect view 2/7: Token Dossier".into())
                } else if app.view == View::Dossier {
                    app.view = View::TokenFlow;
                    Some("inspect view 6/7: Token Flow".into())
                } else {
                    None
                }
            }
            Key::Esc => {
                if app.view != View::Timeline {
                    app.view = View::Timeline;
                    Some("inspect view 1/7: Live Stream".into())
                } else {
                    None
                }
            }
            Key::Char('r') => {
                self.force_refresh(art_dir);
                let msg = format!("Inspect reloaded #{}", self.app.snap.hdr.hook_seq);
                self.app.status_note = msg.clone();
                Some(msg)
            }
            _ => None,
        }
    }
}

pub fn build_state(art_dir: &Path) -> AppState {
    let snap = artichoke_ro::load_snapshot(art_dir);
    let entries: Vec<TimelineEntry> = snap
        .events
        .iter()
        .map(TimelineEntry::from_hook_event)
        .collect();
    let auditor = KvPrefixAuditor::default();
    let _ = visibility_legend();
    AppState {
        view: View::Timeline,
        snap,
        entries,
        auditor,
        selected: 0,
        selected_mem_idx: 0,
        paused: false,
        aug_only: false,
        harness_filter_idx: 0,
        show_help: false,
        status_note: String::new(),
        trace_path: None,
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn hex_sha256(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = std::fmt::Write::write_fmt(&mut s, format_args!("{b:02x}"));
    }
    s
}

fn export_redacted_jsonl(app: &AppState, out_path: &Path) -> io::Result<usize> {
    let mut f = File::create(out_path)?;
    for e in &app.entries {
        let (blen, btoks, phase, bsha) = match e.block {
            Some(b) => (b.len, b.tokens, b.phase_name(), hex_sha256(&b.sha256)),
            None => (e.chars_injected, 0, "legacy", String::new()),
        };
        writeln!(
            f,
            "{{\"seq\":{},\"timestamp_us\":{},\"harness\":\"{}\",\"event\":\"{}\",\"session\":\"{}\",\"phase\":\"{}\",\"augmentation\":\"{}\",\"verdict\":\"{}\",\"memories\":{},\"block_len\":{},\"block_tokens\":{},\"block_sha256\":\"{}\",\"asc_id_locked\":{},\"kv_delta_skips\":{}}}",
            e.seq,
            e.timestamp_us,
            json_escape(&e.harness),
            json_escape(&e.event),
            json_escape(&e.session),
            phase,
            json_escape(e.inspection.sig.label()),
            json_escape(e.inspection.verdict.label()),
            e.memories_injected,
            blen,
            btoks,
            bsha,
            e.inspection.asc_id_locked,
            e.kv_delta_skips
        )?;
    }
    Ok(app.entries.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_all_seven_dti_views_at_80x24_and_120x30() {
        let dir = Path::new("/nonexistent-dti-xksm-test");
        let mut panel = DtiPanel::load(dir);
        let views = [
            View::Timeline,
            View::Dossier,
            View::KvAudit,
            View::ShmTelemetry,
            View::Export,
            View::TokenFlow,
            View::OptLoop,
        ];
        for (w, h) in [(80u16, 24u16), (120u16, 30u16)] {
            for &v in &views {
                panel.set_view(v);
                let mut scr = Screen::headless(w, h);
                let area = scr.area();
                panel.draw(&mut scr, area);
                let txt = scr.dump();
                assert!(!txt.trim().is_empty(), "view {:?} empty at {}x{}", v, w, h);
                if v == View::OptLoop {
                    assert!(txt.contains("INPUT OPTIMIZER"), "missing INPUT OPTIMIZER");
                    assert!(txt.contains("OUTPUT OPTIMIZER"), "missing OUTPUT OPTIMIZER");
                    assert!(txt.contains("SAFETY GATE"), "missing SAFETY GATE");
                    assert!(txt.contains("VISIBILITY BOUNDARY"), "missing VISIBILITY BOUNDARY");
                }
            }
        }
        assert_eq!(json_escape("a\"b\\c\n\x07"), "a\\\"b\\\\c\\n\\u0007");
    }
}

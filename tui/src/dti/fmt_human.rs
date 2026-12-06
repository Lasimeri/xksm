//! Human-readable telemetry formatting helpers (zero external crates).
//!
//! Converts raw counters, microsecond epochs, latencies, byte sizes, percentages,
//! and UTF-8 strings into crisp, immediately scannable operator telemetry.

use std::time::{SystemTime, UNIX_EPOCH};
use crate::term::char_width;

/// Format an unsigned integer with thousands commas (e.g. `23476685` -> `"23,476,685"`).
pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let len = s.len();
    if len <= 3 {
        return s;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Compact count for narrow table columns (e.g. `840` -> `"840"`, `2340` -> `"2.3k"`, `23476685` -> `"23.5M"`).
pub fn fmt_compact(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}G", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.0}k", n as f64 / 1_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

/// Adaptive human-readable latency from microseconds (`811 us`, `14.2 ms`, `1.91 s`).
pub fn fmt_duration_us(us: u64) -> String {
    if us < 1_000 {
        format!("{us} us")
    } else if us < 10_000 {
        format!("{:.2} ms", us as f64 / 1_000.0)
    } else if us < 1_000_000 {
        format!("{:.1} ms", us as f64 / 1_000.0)
    } else {
        format!("{:.2} s", us as f64 / 1_000_000.0)
    }
}

/// Human-readable binary byte size (`512 B`, `10.3 KiB`, `182.4 MiB`, `1.25 GiB`).
pub fn fmt_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Percentage formatted cleanly (`"73.4%"`, `"0.0%"` when denominator is 0).
pub fn fmt_pct(num: u64, den: u64) -> String {
    if den == 0 {
        "0.0%".to_string()
    } else {
        format!("{:.1}%", (num as f64 * 100.0) / den as f64)
    }
}

/// Render an ASCII/Unicode progress bar of width `cells` (e.g. `"██████░░░░"`).
pub fn bar(frac: f64, cells: usize) -> String {
    let clamped = frac.clamp(0.0, 1.0);
    let filled = ((clamped * cells as f64).round() as usize).min(cells);
    let mut s = String::with_capacity(cells * 3);
    for i in 0..cells {
        s.push(if i < filled { '█' } else { '░' });
    }
    s
}

/// Truncate UTF-8 text to at most `max_chars` visible characters, appending `…` cleanly on cut.
pub fn trunc_ellipsis(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let clean: String = s
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let count: usize = clean.chars().map(char_width).sum();
    if count <= max_chars {
        return clean;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out = String::new();
    let mut width = 0;
    for c in clean.chars() {
        let cw = char_width(c);
        if width + cw > max_chars - 1 { break; }
        out.push(c);
        width += cw;
    }
    out.push('…');
    out
}

/// Word-boundary text wrapper using Unicode display widths (`UnicodeWidthChar`), preserving
/// explicit newlines and hard-wrapping unbroken tokens so lines NEVER exceed `max_cols` columns.
pub fn wrap_text(s: &str, max_cols: usize) -> Vec<String> {
    if max_cols == 0 {
        return Vec::new();
    }
    let display_w = |w: &str| -> usize {
        w.chars()
            .map(char_width)
            .sum()
    };
    let push_hard_wrapped = |word: &str, out: &mut Vec<String>| -> (String, usize) {
        let mut chunk = String::new();
        let mut cw = 0usize;
        for ch in word.chars() {
            let w = char_width(ch);
            if w == 0 || w > max_cols {
                continue;
            }
            if cw + w > max_cols {
                out.push(core::mem::take(&mut chunk));
                cw = 0;
            }
            chunk.push(ch);
            cw += w;
        }
        (chunk, cw)
    };

    let mut out = Vec::new();
    for raw_line in s.split('\n') {
        let clean: String = raw_line
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        if clean.trim().is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        for word in clean.split_whitespace() {
            let ww = display_w(word);
            if cur_w == 0 {
                if ww <= max_cols {
                    cur.push_str(word);
                    cur_w = ww;
                } else {
                    let (rem, rw) = push_hard_wrapped(word, &mut out);
                    cur = rem;
                    cur_w = rw;
                }
            } else if cur_w + 1 + ww <= max_cols {
                cur.push(' ');
                cur.push_str(word);
                cur_w += 1 + ww;
            } else {
                out.push(core::mem::take(&mut cur));
                if ww <= max_cols {
                    cur.push_str(word);
                    cur_w = ww;
                } else {
                    let (rem, rw) = push_hard_wrapped(word, &mut out);
                    cur = rem;
                    cur_w = rw;
                }
            }
        }
        if cur_w > 0 {
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Left-align `s` into exactly `cols` visible characters (truncating with `…` if needed).
pub fn pad_left(s: &str, cols: usize) -> String {
    let t = trunc_ellipsis(s, cols);
    let len = t.chars().count();
    if len >= cols {
        return t;
    }
    let mut out = String::with_capacity(t.len() + (cols - len));
    out.push_str(&t);
    for _ in 0..(cols - len) {
        out.push(' ');
    }
    out
}

/// Right-align `s` into exactly `cols` visible characters (truncating with `…` if needed).
pub fn pad_right(s: &str, cols: usize) -> String {
    let t = trunc_ellipsis(s, cols);
    let len = t.chars().count();
    if len >= cols {
        return t;
    }
    let mut out = String::with_capacity(t.len() + (cols - len));
    for _ in 0..(cols - len) {
        out.push(' ');
    }
    out.push_str(&t);
    out
}

/// Current wall-clock time in Unix microseconds.
pub fn now_unix_us() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

/// Convert Unix seconds to `(year, month, day, hour, minute, second)` UTC (Howard Hinnant algorithm).
fn unix_to_utc(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32, hh, mm, ss)
}

/// Format a microsecond Unix timestamp as human-readable UTC (`2026-12-05 16:40:26 UTC`).
pub fn fmt_timestamp_utc(ts_us: i64) -> String {
    if ts_us <= 0 {
        return "not recorded".to_string();
    }
    let (y, m, d, hh, mm, ss) = unix_to_utc(ts_us / 1_000_000);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02} UTC")
}

/// Format a microsecond Unix timestamp as a short relative age (`just now`, `14s ago`, `5m ago`, `2h ago`).
pub fn fmt_relative_age(ts_us: i64, now_us: i64) -> String {
    if ts_us <= 0 {
        return "-".to_string();
    }
    let delta_s = (now_us - ts_us) / 1_000_000;
    if delta_s < 0 {
        return "now".to_string();
    }
    if delta_s < 3 {
        "now".to_string()
    } else if delta_s < 60 {
        format!("{delta_s}s ago")
    } else if delta_s < 3600 {
        format!("{}m ago", delta_s / 60)
    } else if delta_s < 86_400 {
        format!("{}h ago", delta_s / 3600)
    } else {
        format!("{}d ago", delta_s / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_formatters_behave_accurately() {
        assert_eq!(fmt_commas(0), "0");
        assert_eq!(fmt_commas(999), "999");
        assert_eq!(fmt_commas(1_234_567), "1,234,567");
        assert_eq!(fmt_compact(840), "840");
        assert_eq!(fmt_compact(2_340), "2.3k");
        assert_eq!(fmt_compact(23_476_685), "23.5M");
        assert_eq!(fmt_duration_us(811), "811 us");
        assert_eq!(fmt_duration_us(14_250), "14.2 ms");
        assert_eq!(fmt_duration_us(1_910_000), "1.91 s");
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(10 * 1024), "10.0 KiB");
        assert_eq!(fmt_bytes(128 * 1024 * 1024), "128.0 MiB");
        assert_eq!(fmt_pct(47, 64), "73.4%");
        assert_eq!(trunc_ellipsis("abcdef", 4), "abc…");
        assert_eq!(fmt_timestamp_utc(0), "not recorded");
        assert_eq!(fmt_timestamp_utc(1_700_000_000_000_000), "2023-11-14 22:13:20 UTC");
        assert_eq!(fmt_relative_age(1_000_000_000, 1_015_000_000), "15s ago");
        let w = wrap_text("alpha beta gamma delta", 10);
        assert_eq!(w, vec!["alpha beta", "gamma", "delta"]);
        let w2 = wrap_text("superlongunbrokentoken", 8);
        assert_eq!(w2, vec!["superlon", "gunbroke", "ntoken"]);
        assert_eq!(pad_left("hi", 5), "hi   ");
        assert_eq!(pad_right("42", 5), "   42");
    }
}

//! Declarative metadata and editing logic for all 20 persistent fields in
//! ~/.config/xks-memory/config.ini (exact match with include/xksm.h and src/core/config.c).
use crate::store::Config;

pub const CONFIG_FIELD_COUNT: usize = 20;

pub struct ConfigFieldMeta {
    pub key: &'static str,
    pub range: &'static str,
    pub desc: &'static str,
}

pub const CONFIG_FIELDS: [ConfigFieldMeta; CONFIG_FIELD_COUNT] = [
    ConfigFieldMeta {
        key: "turn_recall_min",
        range: "1..20",
        desc: "Minimum memories injected per agent turn",
    },
    ConfigFieldMeta {
        key: "turn_recall_max",
        range: "1..32",
        desc: "Maximum memories injected per agent turn",
    },
    ConfigFieldMeta {
        key: "turn_recall_k",
        range: "0..32 (0=dyn)",
        desc: "Fixed K override (0 = dynamic scaling)",
    },
    ConfigFieldMeta {
        key: "turn_recall_budget",
        range: "400..32000",
        desc: "Character budget for injected recall block",
    },
    ConfigFieldMeta {
        key: "turn_recall_floor",
        range: "0.000..1.000",
        desc: "Minimum fused RRF score floor for injection",
    },
    ConfigFieldMeta {
        key: "turn_recall_cooldown",
        range: "0..50",
        desc: "Turns before the same memory may re-inject",
    },
    ConfigFieldMeta {
        key: "max_per_session",
        range: "0..16",
        desc: "Maximum recalled memories from a single session",
    },
    ConfigFieldMeta {
        key: "mmr_max_cos",
        range: "0.00..1.00",
        desc: "MMR cosine similarity ceiling for deduplication",
    },
    ConfigFieldMeta {
        key: "recency_days",
        range: "0.0..3650.0",
        desc: "Recency half-life in days (0 = disabled)",
    },
    ConfigFieldMeta {
        key: "cross_harness",
        range: "off|project|all",
        desc: "Cross-harness recall visibility scope",
    },
    ConfigFieldMeta {
        key: "recall_code",
        range: "0|1",
        desc: "Include code-heavy turns alongside verbal turns",
    },
    ConfigFieldMeta {
        key: "threads",
        range: "1..128 (0=auto)",
        desc: "Recall scan worker pool threads (auto up to 64C)",
    },
    ConfigFieldMeta {
        key: "embed_threads",
        range: "1..128 (0=auto)",
        desc: "Semantic build worker threads (auto up to 128T)",
    },
    ConfigFieldMeta {
        key: "cache_percent",
        range: "5..50",
        desc: "Tier-1 RAM record cache (% of active memories)",
    },
    ConfigFieldMeta {
        key: "auto_rebuild_threshold",
        range: "50..50000",
        desc: "Unembedded memories before automatic SVD rebuild",
    },
    ConfigFieldMeta {
        key: "github_repo",
        range: "OWNER/REPO",
        desc: "Private GitHub repo for encrypted backup & sync",
    },
    ConfigFieldMeta {
        key: "backup_schedule",
        range: "off|hourly|daily|weekly",
        desc: "Automatic scheduled encrypted backup cadence",
    },
    ConfigFieldMeta {
        key: "cache_mb",
        range: "0..65536 MiB (256)",
        desc: "Host RAM memory buffer ceiling in MiB (0 = unlimited)",
    },
    ConfigFieldMeta {
        key: "l3_buffer_mb",
        range: "1..32 MiB (8)",
        desc: "Strict L3 cache hot vector working-set cap (avoids L3 eviction)",
    },
    ConfigFieldMeta {
        key: "ngram_residency",
        range: "ram|disk (always F16)",
        desc: "Context-enhancing F16 n-gram table residency (never Q4)",
    },
];

pub const CROSS_HARNESS_VALS: [&str; 3] = ["off", "project", "all"];
pub const BACKUP_SCHEDULE_VALS: [&str; 4] = ["off", "hourly", "daily", "weekly"];
pub const NGRAM_RESIDENCY_VALS: [&str; 2] = ["ram", "disk"];

fn cycle_str(cur: &str, vals: &[&str], dir: i32) -> String {
    let idx = vals.iter().position(|&v| v == cur).unwrap_or(0) as i32;
    let next = (idx + dir).rem_euclid(vals.len() as i32) as usize;
    vals[next].to_string()
}

pub fn format_field(cfg: &Config, idx: usize) -> String {
    match idx {
        0 => cfg.turn_recall_min.to_string(),
        1 => cfg.turn_recall_max.to_string(),
        2 => {
            if cfg.turn_recall_k == 0 {
                "0 (dynamic)".into()
            } else {
                cfg.turn_recall_k.to_string()
            }
        }
        3 => format!("{} chars", cfg.turn_recall_budget),
        4 => format!("{:.4}", cfg.turn_recall_floor),
        5 => cfg.turn_recall_cooldown.to_string(),
        6 => cfg.max_per_session.to_string(),
        7 => format!("{:.2}", cfg.mmr_max_cos),
        8 => {
            if cfg.recency_days <= 0.0 {
                "0.0 (off)".into()
            } else {
                format!("{:.1} d", cfg.recency_days)
            }
        }
        9 => {
            if cfg.cross_harness.is_empty() {
                "off".into()
            } else {
                cfg.cross_harness.clone()
            }
        }
        10 => {
            if cfg.recall_code != 0 {
                "1 (on)".into()
            } else {
                "0 (verbal only)".into()
            }
        }
        11 => cfg.threads.to_string(),
        12 => cfg.embed_threads.to_string(),
        13 => format!("{} %", cfg.cache_percent),
        14 => cfg.auto_rebuild_threshold.to_string(),
        15 => {
            if cfg.github_repo.is_empty() {
                "(not set)".into()
            } else {
                cfg.github_repo.clone()
            }
        }
        16 => {
            if cfg.backup_schedule.is_empty() {
                "off".into()
            } else {
                cfg.backup_schedule.clone()
            }
        }
        17 => {
            if cfg.cache_mb == 0 {
                "0 (unlimited)".into()
            } else {
                format!("{} MiB", cfg.cache_mb)
            }
        }
        18 => format!("{} MiB (strict L3)", cfg.l3_buffer_mb),
        19 => format!(
            "{} (F16)",
            if cfg.ngram_residency == "disk" { "disk" } else { "ram" }
        ),
        _ => String::new(),
    }
}

pub fn raw_value_for_edit(cfg: &Config, idx: usize) -> String {
    match idx {
        0 => cfg.turn_recall_min.to_string(),
        1 => cfg.turn_recall_max.to_string(),
        2 => cfg.turn_recall_k.to_string(),
        3 => cfg.turn_recall_budget.to_string(),
        4 => format!("{:.4}", cfg.turn_recall_floor),
        5 => cfg.turn_recall_cooldown.to_string(),
        6 => cfg.max_per_session.to_string(),
        7 => format!("{:.2}", cfg.mmr_max_cos),
        8 => format!("{:.1}", cfg.recency_days),
        9 => cfg.cross_harness.clone(),
        10 => cfg.recall_code.to_string(),
        11 => cfg.threads.to_string(),
        12 => cfg.embed_threads.to_string(),
        13 => cfg.cache_percent.to_string(),
        14 => cfg.auto_rebuild_threshold.to_string(),
        15 => cfg.github_repo.clone(),
        16 => cfg.backup_schedule.clone(),
        17 => cfg.cache_mb.to_string(),
        18 => cfg.l3_buffer_mb.to_string(),
        19 => cfg.ngram_residency.clone(),
        _ => String::new(),
    }
}

pub fn is_text_field(idx: usize) -> bool {
    idx == 15
}

pub fn is_toggle_or_enum(idx: usize) -> bool {
    matches!(idx, 9 | 10 | 16 | 19)
}

pub fn step_field(cfg: &mut Config, idx: usize, dir: i32) {
    let s = dir.signum();
    if s == 0 {
        return;
    }
    match idx {
        0 => {
            cfg.turn_recall_min = (cfg.turn_recall_min + s).clamp(1, 20);
            if cfg.turn_recall_max < cfg.turn_recall_min {
                cfg.turn_recall_max = cfg.turn_recall_min;
            }
        }
        1 => {
            cfg.turn_recall_max = (cfg.turn_recall_max + s).clamp(cfg.turn_recall_min, 32);
        }
        2 => cfg.turn_recall_k = (cfg.turn_recall_k + s).clamp(0, 32),
        3 => cfg.turn_recall_budget = (cfg.turn_recall_budget + s * 200).clamp(400, 32000),
        4 => {
            let v = ((cfg.turn_recall_floor + f64::from(s) * 0.001) * 10000.0).round() / 10000.0;
            cfg.turn_recall_floor = v.clamp(0.0, 1.0);
        }
        5 => cfg.turn_recall_cooldown = (cfg.turn_recall_cooldown + s).clamp(0, 50),
        6 => cfg.max_per_session = (cfg.max_per_session + s).clamp(0, 16),
        7 => {
            let v = ((cfg.mmr_max_cos + f64::from(s) * 0.05) * 100.0).round() / 100.0;
            cfg.mmr_max_cos = v.clamp(0.0, 1.0);
        }
        8 => {
            let step = if cfg.recency_days >= 100.0 { 30.0 } else { 5.0 };
            let v = ((cfg.recency_days + f64::from(s) * step) * 10.0).round() / 10.0;
            cfg.recency_days = v.clamp(0.0, 3650.0);
        }
        9 => cfg.cross_harness = cycle_str(&cfg.cross_harness, &CROSS_HARNESS_VALS, s),
        10 => cfg.recall_code = i32::from(cfg.recall_code == 0),
        11 => cfg.threads = (cfg.threads + s).clamp(1, 128),
        12 => cfg.embed_threads = (cfg.embed_threads + s).clamp(1, 128),
        13 => cfg.cache_percent = (cfg.cache_percent + s * 5).clamp(5, 50),
        14 => cfg.auto_rebuild_threshold = (cfg.auto_rebuild_threshold + s * 50).clamp(50, 50000),
        15 => {}
        16 => cfg.backup_schedule = cycle_str(&cfg.backup_schedule, &BACKUP_SCHEDULE_VALS, s),
        17 => {
            let step = if cfg.cache_mb >= 4096 || (cfg.cache_mb == 4096 && s > 0) {
                1024
            } else if cfg.cache_mb >= 512 || (cfg.cache_mb == 512 && s > 0) {
                256
            } else {
                32
            };
            cfg.cache_mb = (cfg.cache_mb + s * step).clamp(0, 65536);
        }
        18 => cfg.l3_buffer_mb = (cfg.l3_buffer_mb + s).clamp(1, 32),
        19 => cfg.ngram_residency = cycle_str(&cfg.ngram_residency, &NGRAM_RESIDENCY_VALS, s),
        _ => {}
    }
}

pub fn apply_field_text(cfg: &mut Config, idx: usize, raw: &str) -> Result<(), String> {
    let v = raw.trim();
    match idx {
        0 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 1..20")?;
            cfg.turn_recall_min = n.clamp(1, 20);
            if cfg.turn_recall_max < cfg.turn_recall_min {
                cfg.turn_recall_max = cfg.turn_recall_min;
            }
        }
        1 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 1..32")?;
            cfg.turn_recall_max = n.clamp(cfg.turn_recall_min, 32);
        }
        2 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 0..32")?;
            cfg.turn_recall_k = n.clamp(0, 32);
        }
        3 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 400..32000")?;
            cfg.turn_recall_budget = n.clamp(400, 32000);
        }
        4 => {
            let f: f64 = v.parse().map_err(|_| "expected float 0.0..1.0")?;
            if !f.is_finite() {
                return Err("non-finite float".into());
            }
            cfg.turn_recall_floor = f.clamp(0.0, 1.0);
        }
        5 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 0..50")?;
            cfg.turn_recall_cooldown = n.clamp(0, 50);
        }
        6 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 0..16")?;
            cfg.max_per_session = n.clamp(0, 16);
        }
        7 => {
            let f: f64 = v.parse().map_err(|_| "expected float 0.0..1.0")?;
            if !f.is_finite() {
                return Err("non-finite float".into());
            }
            cfg.mmr_max_cos = f.clamp(0.0, 1.0);
        }
        8 => {
            let f: f64 = v.parse().map_err(|_| "expected float 0.0..3650.0")?;
            if !f.is_finite() {
                return Err("non-finite float".into());
            }
            cfg.recency_days = f.clamp(0.0, 3650.0);
        }
        9 => {
            if !CROSS_HARNESS_VALS.contains(&v) {
                return Err("cross_harness must be off, project, or all".into());
            }
            cfg.cross_harness = v.to_string();
        }
        10 => {
            cfg.recall_code = match v {
                "0" | "false" | "off" => 0,
                "1" | "true" | "on" => 1,
                _ => return Err("recall_code must be 0 or 1".into()),
            };
        }
        11 => {
            if v == "auto" || v == "0" {
                let (r, _) = crate::store::Store::auto_threads();
                cfg.threads = r;
            } else {
                let n: i32 = v.parse().map_err(|_| "expected 1..128 or auto")?;
                cfg.threads = n.clamp(1, 128);
            }
        }
        12 => {
            if v == "auto" || v == "0" {
                let (_, e) = crate::store::Store::auto_threads();
                cfg.embed_threads = e;
            } else {
                let n: i32 = v.parse().map_err(|_| "expected 1..128 or auto")?;
                cfg.embed_threads = n.clamp(1, 128);
            }
        }
        13 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 5..50")?;
            cfg.cache_percent = n.clamp(5, 50);
        }
        14 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 50..50000")?;
            cfg.auto_rebuild_threshold = n.clamp(50, 50000);
        }
        15 => {
            if v.len() >= 255 {
                return Err("github_repo too long (max 254 chars)".into());
            }
            cfg.github_repo = v.to_string();
        }
        16 => {
            if !BACKUP_SCHEDULE_VALS.contains(&v) {
                return Err("backup_schedule must be off, hourly, daily, or weekly".into());
            }
            cfg.backup_schedule = v.to_string();
        }
        17 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 0..65536 MiB")?;
            cfg.cache_mb = n.clamp(0, 65536);
        }
        18 => {
            let n: i32 = v.parse().map_err(|_| "expected integer 1..32 MiB")?;
            cfg.l3_buffer_mb = n.clamp(1, 32);
        }
        19 => {
            if !NGRAM_RESIDENCY_VALS.contains(&v) {
                return Err("ngram_residency must be ram or disk".into());
            }
            cfg.ngram_residency = v.to_string();
        }
        _ => {}
    }
    Ok(())
}

pub fn field_changed(cur: &Config, saved: &Config, idx: usize) -> bool {
    match idx {
        0 => cur.turn_recall_min != saved.turn_recall_min,
        1 => cur.turn_recall_max != saved.turn_recall_max,
        2 => cur.turn_recall_k != saved.turn_recall_k,
        3 => cur.turn_recall_budget != saved.turn_recall_budget,
        4 => (cur.turn_recall_floor - saved.turn_recall_floor).abs() > 1e-9,
        5 => cur.turn_recall_cooldown != saved.turn_recall_cooldown,
        6 => cur.max_per_session != saved.max_per_session,
        7 => (cur.mmr_max_cos - saved.mmr_max_cos).abs() > 1e-9,
        8 => (cur.recency_days - saved.recency_days).abs() > 1e-9,
        9 => cur.cross_harness != saved.cross_harness,
        10 => cur.recall_code != saved.recall_code,
        11 => cur.threads != saved.threads,
        12 => cur.embed_threads != saved.embed_threads,
        13 => cur.cache_percent != saved.cache_percent,
        14 => cur.auto_rebuild_threshold != saved.auto_rebuild_threshold,
        15 => cur.github_repo != saved.github_repo,
        16 => cur.backup_schedule != saved.backup_schedule,
        17 => cur.cache_mb != saved.cache_mb,
        18 => cur.l3_buffer_mb != saved.l3_buffer_mb,
        19 => cur.ngram_residency != saved.ngram_residency,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    #[test]
    fn all_17_fields_step_and_format() {
        let mut cfg = Store::default_config();
        for idx in 0..CONFIG_FIELD_COUNT {
            let before = format_field(&cfg, idx);
            assert!(!before.is_empty(), "empty format for field {idx}");
            step_field(&mut cfg, idx, 1);
            step_field(&mut cfg, idx, -1);
        }
        assert!(apply_field_text(&mut cfg, 15, "acme/my-private-memories").is_ok());
        assert_eq!(cfg.github_repo, "acme/my-private-memories");
        assert!(apply_field_text(&mut cfg, 9, "project").is_ok());
        assert_eq!(cfg.cross_harness, "project");
        assert!(apply_field_text(&mut cfg, 16, "weekly").is_ok());
        assert_eq!(cfg.backup_schedule, "weekly");
        assert!(apply_field_text(&mut cfg, 16, "bogus").is_err());
    }
}

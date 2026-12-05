/* config.c: persistent user configuration (~/.config/xks-memory/config.ini) shared by
 * libxksm, CLI hooks, MCP server, and the Rust TUI. Supports auto-core scaling up to
 * 64 cores / 128 hardware threads and code-aware hook recall. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int clamp_int(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static double clamp_dbl(double v, double lo, double hi, double def)
{
    if (!isfinite(v))
        return def;
    return v < lo ? lo : (v > hi ? hi : v);
}

void xksm_auto_threads(int *recall_out, int *embed_out)
{
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1)
        ncpu = XKSM_THREADS_DEFAULT;
    if (ncpu > XKSM_THREADS_MAX)
        ncpu = XKSM_THREADS_MAX;
    /* Embedding build scales across all hardware threads up to 128 (64C/128T).
     * Recall scans use physical cores (ncpu / 2 when SMT present, clamped 1..64) for lowest L3 latency. */
    int embed = (int)ncpu;
    int recall = ncpu >= 4 ? (int)(ncpu / 2) : (int)ncpu;
    if (recall < 1)
        recall = 1;
    if (recall > 64)
        recall = 64;
    if (recall_out)
        *recall_out = recall;
    if (embed_out)
        *embed_out = embed;
}

void xksm_config_defaults(xksm_config *cfg)
{
    if (!cfg)
        return;
    memset(cfg, 0, sizeof *cfg);
    cfg->turn_recall_min = 1;
    cfg->turn_recall_max = 8;
    cfg->turn_recall_k = 0;
    cfg->turn_recall_budget = 4800;
    cfg->turn_recall_floor = 0.008;
    cfg->turn_recall_cooldown = 0;
    cfg->max_per_session = 2;
    cfg->mmr_max_cos = 0.90;
    cfg->recency_days = 30.0;
    snprintf(cfg->cross_harness, sizeof cfg->cross_harness, "off");
    cfg->recall_code = 1;
    xksm_auto_threads(&cfg->threads, &cfg->embed_threads);
    cfg->cache_percent = XKSM_CACHE_PCT_DEFAULT;
    cfg->cache_mb = XKSM_CACHE_MB_DEFAULT;
    cfg->l3_buffer_mb = XKSM_L3_MB_DEFAULT;
    snprintf(cfg->ngram_residency, sizeof cfg->ngram_residency, "disk");
    cfg->auto_rebuild_threshold = 500;
    cfg->github_repo[0] = 0;
    snprintf(cfg->backup_schedule, sizeof cfg->backup_schedule, "off");
}

xksm_status xksm_config_path(char *buf, size_t cap)
{
    if (!buf || cap < 32)
        return XKSM_EINVAL;
    const char *explicit_p = getenv("XKSM_CONFIG");
    if (explicit_p && *explicit_p) {
        int n = snprintf(buf, cap, "%s", explicit_p);
        return (n > 0 && (size_t)n < cap) ? XKSM_OK : XKSM_EINVAL;
    }
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) {
        int n = snprintf(buf, cap, "%s/xks-memory/config.ini", xdg);
        return (n > 0 && (size_t)n < cap) ? XKSM_OK : XKSM_EINVAL;
    }
    const char *home = getenv("HOME");
    if (!home || !*home)
        return XKSM_ENOTFOUND;
    int n = snprintf(buf, cap, "%s/.config/xks-memory/config.ini", home);
    return (n > 0 && (size_t)n < cap) ? XKSM_OK : XKSM_EINVAL;
}

static void trim_ws(char *s)
{
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1]))
        s[--n] = 0;
    size_t i = 0;
    while (s[i] && isspace((unsigned char)s[i]))
        ++i;
    if (i > 0)
        memmove(s, s + i, n - i + 1);
}

static void apply_kv(xksm_config *c, const char *k, const char *v)
{
    if (!strcmp(k, "turn_recall_min"))
        c->turn_recall_min = clamp_int(atoi(v), 1, 20);
    else if (!strcmp(k, "turn_recall_max"))
        c->turn_recall_max = clamp_int(atoi(v), 1, 32);
    else if (!strcmp(k, "turn_recall_k"))
        c->turn_recall_k = clamp_int(atoi(v), 0, 32);
    else if (!strcmp(k, "turn_recall_budget"))
        c->turn_recall_budget = clamp_int(atoi(v), 400, 32000);
    else if (!strcmp(k, "turn_recall_floor"))
        c->turn_recall_floor = clamp_dbl(atof(v), 0.0, 1.0, 0.008);
    else if (!strcmp(k, "turn_recall_cooldown"))
        c->turn_recall_cooldown = clamp_int(atoi(v), 0, 50);
    else if (!strcmp(k, "max_per_session"))
        c->max_per_session = clamp_int(atoi(v), 0, 16);
    else if (!strcmp(k, "mmr_max_cos"))
        c->mmr_max_cos = clamp_dbl(atof(v), 0.0, 1.0, 0.90);
    else if (!strcmp(k, "recency_days"))
        c->recency_days = clamp_dbl(atof(v), 0.0, 3650.0, 30.0);
    else if (!strcmp(k, "cross_harness")) {
        if (!strcmp(v, "off") || !strcmp(v, "project") || !strcmp(v, "all"))
            snprintf(c->cross_harness, sizeof c->cross_harness, "%s", v);
    } else if (!strcmp(k, "recall_code")) {
        c->recall_code = (!strcmp(v, "0") || !strcmp(v, "false") || !strcmp(v, "off")) ? 0 : 1;
    } else if (!strcmp(k, "threads")) {
        int val = !strcmp(v, "auto") ? 0 : atoi(v);
        if (val <= 0) {
            int r = 4;
            xksm_auto_threads(&r, NULL);
            c->threads = r;
        } else {
            c->threads = clamp_int(val, 1, XKSM_THREADS_MAX);
        }
    } else if (!strcmp(k, "embed_threads")) {
        int val = !strcmp(v, "auto") ? 0 : atoi(v);
        if (val <= 0) {
            int e = 4;
            xksm_auto_threads(NULL, &e);
            c->embed_threads = e;
        } else {
            c->embed_threads = clamp_int(val, 1, XKSM_THREADS_MAX);
        }
    } else if (!strcmp(k, "cache_percent"))
        c->cache_percent = clamp_int(atoi(v), XKSM_CACHE_PCT_MIN, XKSM_CACHE_PCT_MAX);
    else if (!strcmp(k, "cache_mb"))
        c->cache_mb = clamp_int(atoi(v), 0, 65536);
    else if (!strcmp(k, "cache_mode")) {
        if (!strcmp(v, "expanded")) {
            /* Expanded Q4-KV/record RAM cache: 4 GiB floor, dynamic up to 16 GiB (host RAM / 4). */
            long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
            int target_mb = XKSM_CACHE_EXPANDED_MIN_MB;
            if (pages > 0 && psz > 0) {
                uint64_t host_mb = ((uint64_t)pages * (uint64_t)psz) >> 20;
                int dyn = (int)(host_mb / 4ull);
                if (dyn > target_mb)
                    target_mb = dyn;
            }
            if (target_mb > XKSM_CACHE_EXPANDED_MAX_MB)
                target_mb = XKSM_CACHE_EXPANDED_MAX_MB;
            if (c->cache_mb < XKSM_CACHE_EXPANDED_MIN_MB)
                c->cache_mb = target_mb;
            else if (c->cache_mb > XKSM_CACHE_EXPANDED_MAX_MB)
                c->cache_mb = XKSM_CACHE_EXPANDED_MAX_MB;
        }
    }
    else if (!strcmp(k, "l3_buffer_mb"))
        c->l3_buffer_mb = clamp_int(atoi(v), XKSM_L3_MB_MIN, XKSM_L3_MB_MAX);
    else if (!strcmp(k, "ngram_residency")) {
        if (!strcmp(v, "ram") || !strcmp(v, "disk"))
            snprintf(c->ngram_residency, sizeof c->ngram_residency, "%s", v);
    } else if (!strcmp(k, "auto_rebuild_threshold"))
        c->auto_rebuild_threshold = clamp_int(atoi(v), 50, 50000);
    else if (!strcmp(k, "github_repo"))
        snprintf(c->github_repo, sizeof c->github_repo, "%s", v);
    else if (!strcmp(k, "backup_schedule"))
        snprintf(c->backup_schedule, sizeof c->backup_schedule, "%s", v);
}

xksm_status xksm_config_load_file(xksm_config *cfg)
{
    if (!cfg)
        return XKSM_EINVAL;
    xksm_config_defaults(cfg);
    char path[4096];
    if (xksm_config_path(path, sizeof path) != XKSM_OK)
        return XKSM_OK;
    FILE *f = fopen(path, "rb");
    if (!f)
        return XKSM_OK;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        trim_ws(line);
        if (!line[0] || line[0] == '#' || line[0] == ';' || line[0] == '[')
            continue;
        char *eq = strchr(line, '=');
        if (!eq)
            continue;
        *eq = 0;
        char *k = line;
        char *v = eq + 1;
        trim_ws(k);
        trim_ws(v);
        apply_kv(cfg, k, v);
    }
    fclose(f);
    if (cfg->turn_recall_max < cfg->turn_recall_min)
        cfg->turn_recall_max = cfg->turn_recall_min;
    return XKSM_OK;
}

xksm_status xksm_config_load(xksm_config *cfg)
{
    xksm_status rc = xksm_config_load_file(cfg);
    if (rc != XKSM_OK)
        return rc;
    const char *e;
    if ((e = getenv("XKSM_TURN_K_MIN")) && *e) apply_kv(cfg, "turn_recall_min", e);
    if ((e = getenv("XKSM_TURN_RECALL_MIN")) && *e) apply_kv(cfg, "turn_recall_min", e);
    if ((e = getenv("XKSM_TURN_K_MAX")) && *e) apply_kv(cfg, "turn_recall_max", e);
    if ((e = getenv("XKSM_TURN_RECALL_MAX")) && *e) apply_kv(cfg, "turn_recall_max", e);
    if ((e = getenv("XKSM_TURN_RECALL_K")) && *e) apply_kv(cfg, "turn_recall_k", e);
    if ((e = getenv("XKSM_TURN_CHARS")) && *e) apply_kv(cfg, "turn_recall_budget", e);
    if ((e = getenv("XKSM_TURN_RECALL_BUDGET")) && *e) apply_kv(cfg, "turn_recall_budget", e);
    if ((e = getenv("XKSM_TURN_RECALL_FLOOR")) && *e) apply_kv(cfg, "turn_recall_floor", e);
    if ((e = getenv("XKSM_INJECT_COOLDOWN")) && *e) apply_kv(cfg, "turn_recall_cooldown", e);
    if ((e = getenv("XKSM_TURN_RECALL_COOLDOWN")) && *e) apply_kv(cfg, "turn_recall_cooldown", e);
    if ((e = getenv("XKSM_MAX_PER_SESSION")) && *e) apply_kv(cfg, "max_per_session", e);
    if ((e = getenv("XKSM_MMR_MAX_COS")) && *e) apply_kv(cfg, "mmr_max_cos", e);
    if ((e = getenv("XKSM_RECENCY_DAYS")) && *e) apply_kv(cfg, "recency_days", e);
    if ((e = getenv("XKSM_CROSS_HARNESS")) && *e) apply_kv(cfg, "cross_harness", e);
    if ((e = getenv("XKSM_RECALL_CODE")) && *e) apply_kv(cfg, "recall_code", e);
    if ((e = getenv("XKSM_THREADS")) && *e) apply_kv(cfg, "threads", e);
    if ((e = getenv("XKSM_EMBED_THREADS")) && *e) apply_kv(cfg, "embed_threads", e);
    if ((e = getenv("XKSM_CACHE_PERCENT")) && *e) apply_kv(cfg, "cache_percent", e);
    if ((e = getenv("XKSM_CACHE_MB")) && *e) apply_kv(cfg, "cache_mb", e);
    if ((e = getenv("XKSM_CACHE_MODE")) && *e) apply_kv(cfg, "cache_mode", e);
    if ((e = getenv("XKSM_L3_MB")) && *e) apply_kv(cfg, "l3_buffer_mb", e);
    if ((e = getenv("XKSM_NGRAM_MODE")) && *e) apply_kv(cfg, "ngram_residency", e);
    if ((e = getenv("XKSM_REBUILD_THRESHOLD")) && *e) apply_kv(cfg, "auto_rebuild_threshold", e);
    if ((e = getenv("XKSM_GITHUB_REPO")) && *e) apply_kv(cfg, "github_repo", e);
    if (cfg->turn_recall_max < cfg->turn_recall_min)
        cfg->turn_recall_max = cfg->turn_recall_min;
    return XKSM_OK;
}

xksm_status xksm_config_save(const xksm_config *cfg)
{
    if (!cfg)
        return XKSM_EINVAL;
    char path[4096], dir[4096], tmp[4200];
    xksm_status rc = xksm_config_path(path, sizeof path);
    if (rc != XKSM_OK)
        return rc;
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash && slash > dir) {
        *slash = 0;
        if (!xksm__mkdir_p(dir))
            return XKSM_EIO;
    }

    int th = cfg->threads;
    int eth = cfg->embed_threads;
    if (th <= 0 || eth <= 0) {
        int ar = 4, ae = 4;
        xksm_auto_threads(&ar, &ae);
        if (th <= 0) th = ar;
        if (eth <= 0) eth = ae;
    }

    char out[2048];
    int n = snprintf(out, sizeof out,
                     "# XKS-Memory configuration (Artichoke v0.6.0, edited by xksm-tui or user)\n"
                     "turn_recall_min = %d\n"
                     "turn_recall_max = %d\n"
                     "turn_recall_k = %d\n"
                     "turn_recall_budget = %d\n"
                     "turn_recall_floor = %.4f\n"
                     "turn_recall_cooldown = %d\n"
                     "max_per_session = %d\n"
                     "mmr_max_cos = %.2f\n"
                     "recency_days = %.1f\n"
                     "cross_harness = %s\n"
                     "recall_code = %d\n"
                     "threads = %d\n"
                     "embed_threads = %d\n"
                     "cache_percent = %d\n"
                     "cache_mb = %d\n"
                     "l3_buffer_mb = %d\n"
                     "ngram_residency = %s\n"
                     "auto_rebuild_threshold = %d\n"
                     "github_repo = %s\n"
                     "backup_schedule = %s\n",
                     clamp_int(cfg->turn_recall_min, 1, 20),
                     clamp_int(cfg->turn_recall_max, 1, 32),
                     clamp_int(cfg->turn_recall_k, 0, 32),
                     clamp_int(cfg->turn_recall_budget, 400, 32000),
                     clamp_dbl(cfg->turn_recall_floor, 0.0, 1.0, 0.008),
                     clamp_int(cfg->turn_recall_cooldown, 0, 50),
                     clamp_int(cfg->max_per_session, 0, 16),
                     clamp_dbl(cfg->mmr_max_cos, 0.0, 1.0, 0.90),
                     clamp_dbl(cfg->recency_days, 0.0, 3650.0, 30.0),
                     cfg->cross_harness[0] ? cfg->cross_harness : "off",
                     cfg->recall_code ? 1 : 0,
                     clamp_int(th, 1, XKSM_THREADS_MAX),
                     clamp_int(eth, 1, XKSM_THREADS_MAX),
                     clamp_int(cfg->cache_percent, XKSM_CACHE_PCT_MIN, XKSM_CACHE_PCT_MAX),
                     clamp_int(cfg->cache_mb, 0, 65536),
                     clamp_int(cfg->l3_buffer_mb > 0 ? cfg->l3_buffer_mb : XKSM_L3_MB_DEFAULT,
                               XKSM_L3_MB_MIN, XKSM_L3_MB_MAX),
                     (!strcmp(cfg->ngram_residency, "ram")) ? "ram" : "disk",
                     clamp_int(cfg->auto_rebuild_threshold, 50, 50000),
                     cfg->github_repo,
                     cfg->backup_schedule[0] ? cfg->backup_schedule : "off");
    if (n <= 0 || (size_t)n >= sizeof out)
        return XKSM_EIO;

    int fd = xksm__open_temp(path, tmp, sizeof tmp);
    if (fd < 0)
        return XKSM_EIO;
    size_t off = 0;
    while (off < (size_t)n) {
        ssize_t w = write(fd, out + off, (size_t)n - off);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            unlink(tmp);
            return XKSM_EIO;
        }
        off += (size_t)w;
    }
    if (close(fd) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        return XKSM_EIO;
    }
    return XKSM_OK;
}

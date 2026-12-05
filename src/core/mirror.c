/* mirror.c: readable file tree of agent sessions backed by zero-SQLite Artichoke. */
#define _DEFAULT_SOURCE
#include "internal.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PATHMAX = 4096 };

static void local_stamp(int64_t us, const char *fmt, char *out, size_t cap)
{
    time_t s = (time_t)(us / 1000000);
    struct tm tm;
    localtime_r(&s, &tm);
    strftime(out, cap, fmt, &tm);
}

static int turn_parts(const char *uri, char *h, size_t hc, char *sid, size_t sc, char *role,
                      size_t rc, int64_t *us)
{
    if (strncmp(uri, "xksm-turn://", 12))
        return 0;
    const char *p = uri + 12, *a = strchr(p, '/'), *b = a ? strchr(a + 1, '/') : NULL,
               *c = b ? strchr(b + 1, '/') : NULL;
    if (!a || !b || !c || a == p || b == a + 1 || c == b + 1)
        return 0;
    int nh = snprintf(h, hc, "%.*s", (int)(a - p), p);
    int ns = snprintf(sid, sc, "%.*s", (int)(b - a - 1), a + 1);
    int nr = snprintf(role, rc, "%.*s", (int)(c - b - 1), b + 1);
    if (nh < 0 || (size_t)nh >= hc || ns < 0 || (size_t)ns >= sc || nr < 0 || (size_t)nr >= rc)
        return 0;
    *us = strtoll(c + 1, NULL, 10);
    return 1;
}

static int safe_part(const char *s)
{
    if (!*s || !strcmp(s, ".") || !strcmp(s, ".."))
        return 0;
    for (; *s; ++s)
        if (*s == '/' || *s == '\\' || (unsigned char)*s < 0x20)
            return 0;
    return 1;
}

static int kv_str(xksm *x, const char *key, char *out, size_t cap)
{
    size_t n = 0;
    if (xksm_kv_get(x, key, out, cap - 1, &n) != XKSM_OK)
        return 0;
    out[n < cap - 1 ? n : cap - 1] = 0;
    return 1;
}

static int write_file(const char *path, const char *data, size_t n)
{
    char tmp[PATHMAX + 128];
    int fd = xksm__open_temp(path, tmp, sizeof tmp);
    if (fd < 0)
        return 0;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, data + off, n - off);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            unlink(tmp);
            return 0;
        }
        if (w == 0) {
            close(fd);
            unlink(tmp);
            return 0;
        }
        off += (size_t)w;
    }
    if (fsync(fd) != 0) {
        close(fd);
        unlink(tmp);
        return 0;
    }
    if (close(fd) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

static void write_session_md(xksm *x, const char *dir, const char *h, const char *sid)
{
    xksm_session_info si;
    if (art_session_get(x->art, h, sid, &si) != XKSM_OK)
        return;
    char a[48], b[48], path[PATHMAX], md[PATHMAX + 512];
    local_stamp(si.first_us, "%Y-%m-%d %H:%M:%S %z", a, sizeof a);
    local_stamp(si.last_us, "%Y-%m-%d %H:%M:%S %z", b, sizeof b);
    int n = snprintf(md, sizeof md,
                     "# %s session %s\n\n- first turn: %s\n- last turn: %s\n- turns: %lld\n- working directory: %s\n",
                     h, sid, a, b, (long long)si.turns, si.cwd ? si.cwd : "-");
    free(si.harness);
    free(si.id);
    free(si.cwd);
    int pn = snprintf(path, sizeof path, "%s/session.md", dir);
    if (n > 0 && pn > 0 && (size_t)pn < sizeof path)
        write_file(path, md, (size_t)n < sizeof md ? (size_t)n : sizeof md - 1);
}

static xksm_status mirror_turn_ex(xksm *x, const char *root, xksm_id source, int write_md,
                                  char *out_dir, size_t out_dir_cap, char *out_h, size_t out_h_cap,
                                  char *out_sid, size_t out_sid_cap)
{
    if (!x || !x->art || !root || !*root)
        return XKSM_EINVAL;
    if (out_dir && out_dir_cap)
        out_dir[0] = 0;

    char uri[4096];
    xksm_status rc = art_source_info(x->art, source, uri, sizeof uri, NULL);
    if (rc != XKSM_OK)
        return rc;

    void *body = NULL;
    size_t blen = 0;
    int has_body = 0;
    uint8_t sha[32];
    rc = art_source_body(x->art, source, &body, &blen, &has_body, sha);
    if (rc != XKSM_OK)
        return rc;

    char h[64], sid[256], role[32], dkey[400], dname[512], dir[PATHMAX], path[PATHMAX], rel[PATHMAX],
        fkey[64];
    int64_t us = 0;
    if (!turn_parts(uri, h, sizeof h, sid, sizeof sid, role, sizeof role, &us) ||
        !safe_part(h) || !safe_part(sid) || !safe_part(role)) {
        free(body);
        return XKSM_EINVAL;
    }

    int dkn = snprintf(dkey, sizeof dkey, "mirror:dir:%s:%s", h, sid);
    if (dkn < 0 || (size_t)dkn >= sizeof dkey) {
        free(body);
        return XKSM_EINVAL;
    }
    if (!kv_str(x, dkey, dname, sizeof dname)) {
        int64_t first = us;
        xksm_session_info si;
        if (art_session_get(x->art, h, sid, &si) == XKSM_OK) {
            first = si.first_us;
            free(si.harness);
            free(si.id);
            free(si.cwd);
        }
        char stamp[32];
        local_stamp(first, "%Y-%m-%d_%H%M%S", stamp, sizeof stamp);
        int dnn = snprintf(dname, sizeof dname, "%s_%s", stamp, sid);
        if (dnn < 0 || (size_t)dnn >= sizeof dname) {
            free(body);
            return XKSM_EINVAL;
        }
        xksm_status ks = xksm_kv_put(x, dkey, dname, (size_t)dnn);
        if (ks != XKSM_OK) {
            free(body);
            return ks;
        }
    }

    char stamp[40];
    local_stamp(us, "%Y-%m-%d_%H-%M-%S", stamp, sizeof stamp);
    int dn = snprintf(dir, sizeof dir, "%s/%s/%s", root, h, dname);
    int rn = snprintf(rel, sizeof rel, "%s/%s/%s.%03d_%s_%02x%02x%02x%02x.md", h, dname, stamp,
                      (int)((us / 1000) % 1000), role, sha[0], sha[1], sha[2], sha[3]);
    int pn = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (dn < 0 || (size_t)dn >= sizeof dir || rn < 0 || (size_t)rn >= sizeof rel || pn < 0 ||
        (size_t)pn >= sizeof path) {
        free(body);
        return XKSM_EINVAL;
    }

    int ok = xksm__mkdir_p(dir) && write_file(path, (const char *)(body ? body : ""), has_body ? blen : 0u);
    if (ok && has_body && blen > 0)
        art_telem_record_io(x->art, 0ull, (uint64_t)blen);
    free(body);
    if (!ok)
        return xksm__fail(x, XKSM_EIO, "mirror: cannot write %s: %s", path, strerror(errno));

    char cur[PATHMAX];
    if (!kv_str(x, "mirror:root", cur, sizeof cur) || strcmp(cur, root)) {
        xksm_status ks = xksm_kv_put(x, "mirror:root", root, strlen(root));
        if (ks != XKSM_OK)
            return ks;
    }
    snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)source);
    xksm_status ks = xksm_kv_put(x, fkey, rel, (size_t)rn);
    if (ks != XKSM_OK)
        return ks;
    if (write_md)
        write_session_md(x, dir, h, sid);
    else if (out_dir && out_dir_cap && out_h && out_h_cap && out_sid && out_sid_cap) {
        snprintf(out_dir, out_dir_cap, "%s", dir);
        snprintf(out_h, out_h_cap, "%s", h);
        snprintf(out_sid, out_sid_cap, "%s", sid);
    }
    return XKSM_OK;
}

xksm_status xksm_mirror_turn(xksm *x, const char *root, xksm_id source)
{
    return mirror_turn_ex(x, root, source, 1, NULL, 0, NULL, 0, NULL, 0);
}

static void sanitize_ns(const char *ns, char *out, size_t cap)
{
    size_t j = 0;
    if (!ns || !*ns)
        ns = "default";
    for (size_t i = 0; ns[i] && j + 1 < cap; ++i) {
        unsigned char c = (unsigned char)ns[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.')
            out[j++] = (char)c;
        else
            out[j++] = '_';
    }
    if (j == 0 && cap > 1)
        out[j++] = '_';
    out[j] = 0;
}

xksm_status xksm_mirror_memory(xksm *x, const char *root, xksm_id mem_id)
{
    if (!x || !x->art || !root || !*root || mem_id <= 0)
        return XKSM_EINVAL;
    xksm_memory m;
    xksm_status rc = xksm_memory_get(x, mem_id, &m);
    if (rc != XKSM_OK)
        return rc;
    if (m.source_id != 0) {
        xksm_memory_free(&m);
        return XKSM_OK; /* turn/source-backed memories are mirrored by source */
    }
    char ns_safe[64], stamp[40], dir[PATHMAX], rel[PATHMAX], path[PATHMAX];
    sanitize_ns(m.ns, ns_safe, sizeof ns_safe);
    int64_t ts = m.event_us != XKSM_TIME_NONE ? m.event_us : m.created_us;
    local_stamp(ts, "%Y-%m-%d_%H-%M-%S", stamp, sizeof stamp);
    int dn = snprintf(dir, sizeof dir, "%s/notes/%s", root, ns_safe);
    int rn = snprintf(rel, sizeof rel, "notes/%s/%s.%03d_id%lld_%02x%02x%02x%02x.md", ns_safe,
                      stamp, (int)(((ts / 1000) % 1000 + 1000) % 1000), (long long)m.id,
                      m.checksum[0], m.checksum[1], m.checksum[2], m.checksum[3]);
    int pn = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (dn < 0 || (size_t)dn >= sizeof dir || rn < 0 || (size_t)rn >= sizeof rel || pn < 0 ||
        (size_t)pn >= sizeof path) {
        xksm_memory_free(&m);
        return XKSM_EINVAL;
    }
    char hdr[512];
    int hl = snprintf(hdr, sizeof hdr,
                      "<!-- xksm-memory: ns=%s category=%d event_us=%lld importance=%.4f pinned=%d -->\n",
                      m.ns ? m.ns : "default", (int)m.category, (long long)ts, m.importance,
                      m.pinned ? 1 : 0);
    if (hl <= 0 || (size_t)hl >= sizeof hdr) {
        xksm_memory_free(&m);
        return XKSM_EINVAL;
    }
    size_t total = (size_t)hl + m.text_len;
    char *buf = malloc(total + 1);
    if (!buf) {
        xksm_memory_free(&m);
        return XKSM_ENOMEM;
    }
    memcpy(buf, hdr, (size_t)hl);
    if (m.text_len)
        memcpy(buf + hl, m.text, m.text_len);
    buf[total] = 0;
    int ok = xksm__mkdir_p(dir) && write_file(path, buf, total);
    free(buf);
    if (ok) {
        art_telem_record_io(x->art, 0ull, (uint64_t)total);
        char cur[PATHMAX];
        if (!kv_str(x, "mirror:root", cur, sizeof cur) || strcmp(cur, root))
            (void)xksm_kv_put(x, "mirror:root", root, strlen(root));
        char mkey[64];
        snprintf(mkey, sizeof mkey, "mirror:mem:%lld", (long long)m.id);
        (void)xksm_kv_put(x, mkey, rel, (size_t)rn);
    }
    xksm_memory_free(&m);
    return ok ? XKSM_OK : xksm__fail(x, XKSM_EIO, "mirror: cannot write %s", path);
}

typedef struct sess_rec {
    char *dir;
    char h[64];
    char sid[256];
} sess_rec;

xksm_status xksm_mirror_rebuild(xksm *x, const char *root, size_t *written)
{
    if (written)
        *written = 0;
    if (!x || !x->art || !root)
        return XKSM_EINVAL;

    xksm_id *ids = NULL;
    size_t n = 0;
    xksm_status rc = art_source_ids_with_prefix(x->art, "xksm-turn://", 1, &ids, &n);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "mirror rebuild: %s", art_errmsg(x->art));

    sess_rec *srecs = NULL;
    size_t nsr = 0, srcap = 0, done = 0;
    int in_txn = 0;
    if (n > 0 && art_begin(x->art) == XKSM_OK)
        in_txn = 1;

    for (size_t i = 0; rc == XKSM_OK && i < n; ++i) {
        char dir[PATHMAX], h[64], sid[256];
        xksm_status s = mirror_turn_ex(x, root, ids[i], 0, dir, sizeof dir, h, sizeof h, sid, sizeof sid);
        if (s == XKSM_OK) {
            ++done;
            int seen = 0;
            for (size_t k = 0; k < nsr; ++k)
                if (!strcmp(srecs[k].h, h) && !strcmp(srecs[k].sid, sid)) { seen = 1; break; }
            if (!seen && dir[0]) {
                if (nsr == srcap) {
                    size_t nc = srcap ? 2 * srcap : 64;
                    sess_rec *ns = realloc(srecs, sizeof *ns * nc);
                    if (!ns) { rc = XKSM_ENOMEM; break; }
                    srecs = ns;
                    srcap = nc;
                }
                size_t dl = strlen(dir);
                srecs[nsr].dir = malloc(dl + 1);
                if (!srecs[nsr].dir) { rc = XKSM_ENOMEM; break; }
                memcpy(srecs[nsr].dir, dir, dl + 1);
                snprintf(srecs[nsr].h, sizeof srecs[nsr].h, "%s", h);
                snprintf(srecs[nsr].sid, sizeof srecs[nsr].sid, "%s", sid);
                ++nsr;
            }
        } else if (s != XKSM_EINVAL) {
            rc = s;
        }
    }
    for (size_t k = 0; rc == XKSM_OK && k < nsr; ++k)
        write_session_md(x, srecs[k].dir, srecs[k].h, srecs[k].sid);
    if (in_txn) {
        if (rc == XKSM_OK)
            rc = art_commit(x->art);
        else
            art_rollback(x->art);
    }
    /* Also mirror all standalone (source_id == 0) active memories into notes/<ns>/...md */
    if (rc == XKSM_OK) {
        xksm_id *mids = NULL;
        size_t nm = 0;
        if (xksm_memory_ids(x, NULL, 0, 0, &mids, &nm) == XKSM_OK) {
            for (size_t i = 0; i < nm; ++i) {
                xksm_memory mm;
                if (xksm_memory_get(x, mids[i], &mm) == XKSM_OK) {
                    int standalone = (mm.source_id == 0);
                    xksm_memory_free(&mm);
                    if (standalone && xksm_mirror_memory(x, root, mids[i]) == XKSM_OK)
                        ++done;
                }
            }
            free(mids);
        }
    }
    for (size_t k = 0; k < nsr; ++k)
        free(srecs[k].dir);
    free(srecs);
    free(ids);
    if (written)
        *written = rc == XKSM_OK ? done : 0;
    return rc;
}

/* ---- Crash-proof plain-text .md <-> DB bidirectional reconciliation ---------------------- */

typedef struct md_file_ent {
    char *path;
    char *rel;
    uint64_t size;
} md_file_ent;

typedef struct md_list {
    md_file_ent *items;
    size_t count, cap;
    uint64_t total_bytes;
} md_list;

static void md_list_free(md_list *l)
{
    for (size_t i = 0; i < l->count; ++i) {
        free(l->items[i].path);
        free(l->items[i].rel);
    }
    free(l->items);
    memset(l, 0, sizeof *l);
}

static int md_list_push(md_list *l, const char *path, const char *rel, uint64_t sz)
{
    if (l->count == l->cap) {
        size_t nc = l->cap ? l->cap * 2u : 256u;
        md_file_ent *ni = realloc(l->items, nc * sizeof *ni);
        if (!ni)
            return 0;
        l->items = ni;
        l->cap = nc;
    }
    size_t pl = strlen(path), rl = strlen(rel);
    char *pc = malloc(pl + 1), *rc = malloc(rl + 1);
    if (!pc || !rc) {
        free(pc);
        free(rc);
        return 0;
    }
    memcpy(pc, path, pl + 1);
    memcpy(rc, rel, rl + 1);
    l->items[l->count++] = (md_file_ent){pc, rc, sz};
    l->total_bytes += sz;
    return 1;
}

static int skip_md_dir(const char *name)
{
    return name[0] == '.' || !strcmp(name, "backups") || !strcmp(name, "exports");
}

static void walk_md_tree(const char *root, const char *rel_dir, md_list *out)
{
    char dir[PATHMAX];
    int dn = rel_dir[0] ? snprintf(dir, sizeof dir, "%s/%s", root, rel_dir)
                        : snprintf(dir, sizeof dir, "%s", root);
    if (dn < 0 || (size_t)dn >= sizeof dir)
        return;
    DIR *d = opendir(dir);
    if (!d)
        return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *name = e->d_name;
        if (!strcmp(name, ".") || !strcmp(name, ".."))
            continue;
        char rel[PATHMAX], full[PATHMAX];
        int rn = rel_dir[0] ? snprintf(rel, sizeof rel, "%s/%s", rel_dir, name)
                            : snprintf(rel, sizeof rel, "%s", name);
        int fn = snprintf(full, sizeof full, "%s/%s", root, rel);
        if (rn < 0 || (size_t)rn >= sizeof rel || fn < 0 || (size_t)fn >= sizeof full)
            continue;
        struct stat st;
        if (lstat(full, &st) != 0)
            continue;
        if (S_ISDIR(st.st_mode)) {
            if (!rel_dir[0] && skip_md_dir(name))
                continue;
            if (name[0] == '.')
                continue;
            walk_md_tree(root, rel, out);
        } else if (S_ISREG(st.st_mode)) {
            size_t nl = strlen(name);
            if (nl > 3 && !strcmp(name + nl - 3, ".md") && strcmp(name, "session.md") != 0)
                (void)md_list_push(out, full, rel, (uint64_t)(st.st_size > 0 ? st.st_size : 0));
        }
    }
    closedir(d);
}

static int64_t parse_iso_utc(const char *s, size_t n)
{
    char t[48];
    if (n < 19 || n >= sizeof t)
        return 0;
    memcpy(t, s, n);
    t[n] = 0;
    struct tm tm = {0};
    if (sscanf(t, "%4d-%2d-%2dT%2d:%2d:%2d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday, &tm.tm_hour,
               &tm.tm_min, &tm.tm_sec) != 6)
        return 0;
    tm.tm_year -= 1900;
    tm.tm_mon -= 1;
    size_t i = 19;
    int64_t frac = 0;
    if (i < n && t[i] == '.') {
        ++i;
        int64_t scale = 100000;
        while (i < n && t[i] >= '0' && t[i] <= '9') {
            frac += (int64_t)(t[i] - '0') * scale;
            scale /= 10;
            ++i;
        }
    }
    int64_t off_sec = 0;
    if (i < n && (t[i] == '+' || t[i] == '-')) {
        int sign = t[i] == '+' ? 1 : -1;
        ++i;
        if (n - i >= 5 && t[i + 2] == ':') {
            int hh = (t[i] - '0') * 10 + (t[i + 1] - '0');
            int mm = (t[i + 3] - '0') * 10 + (t[i + 4] - '0');
            off_sec = (int64_t)sign * ((int64_t)hh * 3600 + (int64_t)mm * 60);
        } else if (n - i >= 4) {
            int hh = (t[i] - '0') * 10 + (t[i + 1] - '0');
            int mm = (t[i + 2] - '0') * 10 + (t[i + 3] - '0');
            off_sec = (int64_t)sign * ((int64_t)hh * 3600 + (int64_t)mm * 60);
        }
    }
    return ((int64_t)timegm(&tm) - off_sec) * 1000000 + frac;
}

static char *read_file_all(const char *path, size_t *len_out)
{
    *len_out = 0;
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || st.st_size < 0) {
        fclose(f);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = sz ? fread(buf, 1, sz, f) : 0;
    fclose(f);
    buf[got] = 0;
    *len_out = got;
    return buf;
}

static void read_session_cwd(const char *root, const char *harness, const char *sdir,
                             char *out, size_t cap)
{
    out[0] = 0;
    char p[PATHMAX];
    int n = snprintf(p, sizeof p, "%s/%s/%s/session.md", root, harness, sdir);
    if (n < 0 || (size_t)n >= sizeof p)
        return;
    FILE *f = fopen(p, "rb");
    if (!f)
        return;
    char line[PATHMAX];
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "- working directory: ", 21)) {
            char *v = line + 21;
            size_t vl = strlen(v);
            while (vl > 0 && (v[vl - 1] == '\n' || v[vl - 1] == '\r'))
                v[--vl] = 0;
            if (vl > 0 && strcmp(v, "-") != 0)
                snprintf(out, cap, "%s", v);
            break;
        }
    }
    fclose(f);
}

static int is_trace_role_name(const char *role)
{
    return !strcmp(role, "tool_use") || !strcmp(role, "tool_result") || !strcmp(role, "thinking");
}

xksm_status xksm_md_sync(xksm *x, const char *root, uint32_t build_trigger,
                         xksm_md_sync_report *rep)
{
    if (!x || !x->art || !root || !*root)
        return XKSM_EINVAL;
    double t0 = xksm__now_s();
    int64_t start_us = xksm__now_us();
    xksm_md_sync_report r = {0};

    art_telem_update_build(x->art, 1u, 1u, build_trigger, 0ull, 0ull, start_us, 0ull, 0ull, 0ull);
    md_list files = {0};
    walk_md_tree(root, "", &files);
    r.md_files = files.count;
    r.md_bytes = files.total_bytes;

    uint64_t bytes_done = 0;
    for (size_t i = 0; i < files.count; ++i) {
        const md_file_ent *fe = &files.items[i];
        size_t flen = 0;
        char *data = read_file_all(fe->path, &flen);
        if (!data) {
            r.errors++;
            continue;
        }
        bytes_done += (uint64_t)flen;
        art_telem_record_io(x->art, (uint64_t)flen, 0ull);

        if (!strncmp(data, "<!-- xksm-memory: ", 18)) {
            /* Standalone note / memory file */
            char *nl = memchr(data, '\n', flen);
            char ns[64] = "default";
            int cat = XKSM_CAT_EPISODIC, pin = 0;
            long long ev_us = 0;
            double imp = 0.5;
            if (nl) {
                *nl = 0;
                const char *p;
                if ((p = strstr(data, "ns=")) != NULL)
                    sscanf(p + 3, "%63s", ns);
                if ((p = strstr(data, "category=")) != NULL)
                    sscanf(p + 9, "%d", &cat);
                if ((p = strstr(data, "event_us=")) != NULL)
                    sscanf(p + 9, "%lld", &ev_us);
                if ((p = strstr(data, "importance=")) != NULL)
                    sscanf(p + 11, "%lf", &imp);
                if ((p = strstr(data, "pinned=")) != NULL)
                    sscanf(p + 7, "%d", &pin);
                const char *body = nl + 1;
                size_t blen = flen - (size_t)(body - data);
                xksm_memory_in in = {0};
                in.ns = ns;
                in.category = (cat >= 0 && cat <= XKSM_CAT_ARCHIVAL) ? (xksm_category)cat
                                                                      : XKSM_CAT_EPISODIC;
                in.text = body;
                in.text_len = blen;
                in.event_us = ev_us > 0 ? (int64_t)ev_us : xksm__now_us();
                in.importance = (imp >= 0.0 && imp <= 1.0) ? imp : 0.5;
                xksm_id mid = 0;
                xksm_status s = xksm_memory_add(x, &in, &mid);
                if (s == XKSM_OK) {
                    r.ingested_from_md++;
                    (void)pin;
                } else if (s == XKSM_EXISTS) {
                    r.skipped_existing++;
                } else {
                    r.errors++;
                }
            }
        } else {
            /* Turn file: <harness>/<YYYY-MM-DD_HHMMSS>_<sid>/<stamp>_<role>_<sha8>.md */
            const char *s1 = strchr(fe->rel, '/');
            const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
            const char *nl = memchr(data, '\n', flen);
            int handled = 0;
            if (s1 && s2 && nl && (size_t)(s1 - fe->rel) < 48) {
                char har[64], sdir[320], sid[320], role[32];
                snprintf(har, sizeof har, "%.*s", (int)(s1 - fe->rel), fe->rel);
                snprintf(sdir, sizeof sdir, "%.*s", (int)(s2 - s1 - 1), s1 + 1);
                /* Extract full session id after YYYY-MM-DD_HHMMSS_ prefix (18 chars) */
                if (strlen(sdir) > 18 && sdir[4] == '-' && sdir[7] == '-' && sdir[10] == '_' &&
                    sdir[17] == '_')
                    snprintf(sid, sizeof sid, "%s", sdir + 18);
                else
                    snprintf(sid, sizeof sid, "%s", sdir);
                /* Parse header line: "<ISO8601> | <role> | session <sid8>" */
                char hline[256];
                size_t hl = (size_t)(nl - data);
                if (hl < sizeof hline) {
                    memcpy(hline, data, hl);
                    hline[hl] = 0;
                    char *p1 = strstr(hline, " | ");
                    char *p2 = p1 ? strstr(p1 + 3, " | session ") : NULL;
                    if (p1 && p2 && (size_t)(p2 - (p1 + 3)) < sizeof role) {
                        snprintf(role, sizeof role, "%.*s", (int)(p2 - (p1 + 3)), p1 + 3);
                        int64_t ev_us = parse_iso_utc(hline, (size_t)(p1 - hline));
                        if (ev_us <= 0)
                            ev_us = xksm__now_us();
                        char uri[640], ns[80];
                        snprintf(uri, sizeof uri, "xksm-turn://%s/%s/%s/%lld", har, sid, role,
                                 (long long)ev_us);
                        if (is_trace_role_name(role))
                            snprintf(ns, sizeof ns, "%s-trace", har);
                        else
                            snprintf(ns, sizeof ns, "%s", har);
                        xksm_import_opts io = {0};
                        io.ns = ns;
                        io.category = XKSM_CAT_EPISODIC;
                        io.format = XKSM_FMT_TEXT;
                        io.event_us = ev_us;
                        xksm_import_result ir;
                        xksm_status s = xksm_import_buffer(x, uri, data, flen, &io, &ir);
                        if (s == XKSM_OK) {
                            r.ingested_from_md++;
                            char cwd[PATHMAX];
                            read_session_cwd(root, har, sdir, cwd, sizeof cwd);
                            (void)xksm_session_touch(x, har, sid, cwd[0] ? cwd : NULL, ev_us);
                            char fkey[64];
                            snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)ir.source_id);
                            (void)xksm_kv_put(x, fkey, fe->rel, strlen(fe->rel));
                        } else if (s == XKSM_EXISTS) {
                            r.skipped_existing++;
                        } else {
                            r.errors++;
                        }
                        handled = 1;
                    }
                }
            }
            if (!handled && flen > 0) {
                /* Arbitrary plain-text .md file inside XKS-memories */
                char uri[PATHMAX + 16];
                snprintf(uri, sizeof uri, "file://%s", fe->path);
                xksm_import_opts io = {0};
                io.ns = "documents";
                io.category = XKSM_CAT_SEMANTIC;
                io.format = XKSM_FMT_MARKDOWN;
                io.event_us = xksm__now_us();
                xksm_import_result ir;
                xksm_status s = xksm_import_buffer(x, uri, data, flen, &io, &ir);
                if (s == XKSM_OK)
                    r.ingested_from_md++;
                else if (s == XKSM_EXISTS)
                    r.skipped_existing++;
                else
                    r.errors++;
            }
        }
        free(data);

        if ((i & 255u) == 255u || i + 1u == files.count) {
            double dt = xksm__now_s() - t0;
            uint64_t ops_s = dt > 1e-6 ? (uint64_t)((double)(i + 1u) / dt) : 0ull;
            uint64_t kib_s = dt > 1e-6 ? (uint64_t)(((double)bytes_done / 1024.0) / dt) : 0ull;
            art_telem_update_build(x->art, 1u, 2u, build_trigger, (uint64_t)(i + 1u),
                                   (uint64_t)files.count, start_us, 0ull, ops_s, kib_s);
        }
    }

    /* Reverse pass: ensure every active DB turn/note has its plain-text .md file on disk */
    xksm_id *sids = NULL;
    size_t nsids = 0;
    if (art_source_ids_with_prefix(x->art, "xksm-turn://", 1, &sids, &nsids) == XKSM_OK) {
        for (size_t i = 0; i < nsids; ++i) {
            char fkey[64], rel[PATHMAX], full[PATHMAX];
            snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)sids[i]);
            int have = 0;
            if (kv_str(x, fkey, rel, sizeof rel)) {
                int fn = snprintf(full, sizeof full, "%s/%s", root, rel);
                struct stat st;
                if (fn > 0 && (size_t)fn < sizeof full && stat(full, &st) == 0 && st.st_size > 0)
                    have = 1;
            }
            if (!have && xksm_mirror_turn(x, root, sids[i]) == XKSM_OK)
                r.written_to_md++;
        }
        free(sids);
    }
    xksm_id *mids = NULL;
    size_t nmids = 0;
    if (xksm_memory_ids(x, NULL, 0, 0, &mids, &nmids) == XKSM_OK) {
        for (size_t i = 0; i < nmids; ++i) {
            xksm_memory mm;
            if (xksm_memory_get(x, mids[i], &mm) == XKSM_OK) {
                int standalone = (mm.source_id == 0);
                xksm_memory_free(&mm);
                if (standalone) {
                    char mkey[64], rel[PATHMAX], full[PATHMAX];
                    snprintf(mkey, sizeof mkey, "mirror:mem:%lld", (long long)mids[i]);
                    int have = 0;
                    if (kv_str(x, mkey, rel, sizeof rel)) {
                        int fn = snprintf(full, sizeof full, "%s/%s", root, rel);
                        struct stat st;
                        if (fn > 0 && (size_t)fn < sizeof full && stat(full, &st) == 0 &&
                            st.st_size > 0)
                            have = 1;
                    }
                    if (!have && xksm_mirror_memory(x, root, mids[i]) == XKSM_OK)
                        r.written_to_md++;
                }
            }
        }
        free(mids);
    }

    (void)xksm_kv_put(x, "mirror:root", root, strlen(root));
    r.md_files += r.written_to_md;
    r.seconds = xksm__now_s() - t0;
    uint64_t synced = r.md_files > r.errors ? (r.md_files - r.errors) : 0ull;
    art_telem_update_md_sync(x->art, (uint64_t)r.md_files, r.md_bytes, synced, (uint64_t)r.errors,
                             xksm__now_us());
    md_list_free(&files);
    if (rep)
        *rep = r;
    return XKSM_OK;
}

static void unlink_source_file(xksm *x, xksm_id source)
{
    char fkey[64], rel[PATHMAX], root[PATHMAX], path[2 * PATHMAX];
    snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)source);
    if (!kv_str(x, fkey, rel, sizeof rel) || !kv_str(x, "mirror:root", root, sizeof root))
        return;
    int pn = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (pn > 0 && (size_t)pn < sizeof path)
        unlink(path);
    xksm_kv_delete(x, fkey);
}

xksm_status xksm_mirror_prune(xksm *x, xksm_id source)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    if (art_source_has_active_memory(x->art, source))
        return XKSM_OK;
    unlink_source_file(x, source);
    char uri[64];
    if (art_source_info(x->art, source, uri, sizeof uri, NULL) == XKSM_OK &&
        strncmp(uri, "xksm-turn://", 12) == 0)
        (void)art_source_delete(x->art, source);
    return XKSM_OK;
}

void xksm__mirror_forget(xksm *x, const char *harness, const char *id, const xksm_id *sources,
                         size_t n)
{
    for (size_t i = 0; i < n; ++i)
        unlink_source_file(x, sources[i]);
    char dkey[400], dname[512], root[PATHMAX], dir[2 * PATHMAX], md[2 * PATHMAX + 16];
    int dkn = snprintf(dkey, sizeof dkey, "mirror:dir:%s:%s", harness, id);
    if (dkn < 0 || (size_t)dkn >= sizeof dkey)
        return;
    if (!kv_str(x, dkey, dname, sizeof dname) || !kv_str(x, "mirror:root", root, sizeof root))
        return;
    int dn = snprintf(dir, sizeof dir, "%s/%s/%s", root, harness, dname);
    if (dn > 0 && (size_t)dn < sizeof dir) {
        int mn = snprintf(md, sizeof md, "%s/session.md", dir);
        if (mn > 0 && (size_t)mn < sizeof md)
            unlink(md);
        rmdir(dir);
    }
    xksm_kv_delete(x, dkey);
}

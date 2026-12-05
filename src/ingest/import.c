/* import.c: explicit import of text, Markdown, JSON, JSONL and CSV: source row (original
 * bytes) plus one memory per chunk or record, in one transaction. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "sha256.h"
#include "structured.h"

#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct span {
    size_t off, len;
} span;

typedef struct spans {
    span *v;
    size_t n, cap;
} spans;

static int push(spans *s, size_t off, size_t len)
{
    if (s->n == s->cap) {
        size_t cap = s->cap ? 2 * s->cap : 64;
        span *v = realloc(s->v, cap * sizeof *v);
        if (!v)
            return 0;
        s->v = v;
        s->cap = cap;
    }
    s->v[s->n++] = (span){off, len};
    return 1;
}

static int ws(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static int all_ws(const char *b, size_t s, size_t e)
{
    for (; s < e; ++s)
        if (!ws(b[s]))
            return 0;
    return 1;
}

/* Markdown ATX heading: up to 3 spaces, then '#' */
static int heading(const char *b, size_t s, size_t e)
{
    size_t i = s;
    while (i < e && i - s < 3 && b[i] == ' ')
        ++i;
    return i < e && b[i] == '#';
}

/* emit [s, e), cutting pieces of at most max bytes at whitespace (or a UTF-8 boundary) */
static int emit(spans *out, const char *b, size_t s, size_t e, size_t max)
{
    while (e - s > max) {
        size_t cut = s + max;
        size_t w = cut;
        while (w > s + max / 2 && !ws(b[w - 1]))
            --w;
        if (w > s + max / 2)
            cut = w;
        else
            while (cut > s + 1 && ((unsigned char)b[cut] & 0xC0) == 0x80)
                --cut; /* never split a code point */
        if (!all_ws(b, s, cut) && !push(out, s, cut - s))
            return 0;
        s = cut;
    }
    if (e > s && !all_ws(b, s, e) && !push(out, s, e - s))
        return 0;
    return 1;
}

/* Paragraphs (runs of non-blank lines) packed up to target bytes; a Markdown heading
 * always starts a new chunk; pieces never exceed 2 x target. */
static int chunk(const char *b, size_t n, size_t target, size_t max_chunk, int markdown, spans *out)
{
    size_t max = 2 * target;
    if (max > max_chunk)
        max = max_chunk;
    if (target > max)
        target = max;
    size_t cs = 0, ce = 0;      /* current chunk */
    int have = 0;
    size_t ps = 0, pe = 0;      /* current paragraph */
    int in_para = 0, para_head = 0;

    for (size_t ls = 0; ls <= n;) {
        size_t le = ls;
        while (le < n && b[le] != '\n')
            ++le;
        int blank = ls >= n || all_ws(b, ls, le);
        int head = !blank && markdown && heading(b, ls, le);

        /* close the paragraph on a blank line, at the end, or before a heading */
        if (in_para && (blank || head)) {
            if (have && !para_head && pe - cs <= target) {
                ce = pe;
            } else {
                if (have && !emit(out, b, cs, ce, max))
                    return 0;
                cs = ps;
                ce = pe;
                have = 1;
            }
            in_para = 0;
        }
        if (!blank) {
            if (!in_para) {
                ps = ls;
                para_head = head;
                in_para = 1;
            }
            pe = le;
        }
        if (le >= n)
            break;
        ls = le + 1;
    }
    if (in_para) { /* file ended inside a paragraph */
        if (have && !para_head && pe - cs <= target)
            ce = pe;
        else {
            if (have && !emit(out, b, cs, ce, max))
                return 0;
            cs = ps;
            ce = pe;
            have = 1;
        }
    }
    return !have || emit(out, b, cs, ce, max);
}

static int ends_with(const char *s, const char *suffix)
{
    size_t a = strlen(s), b = strlen(suffix);
    if (b > a)
        return 0;
    for (size_t i = 0; i < b; ++i) {
        char c = s[a - b + i];
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
        if (c != suffix[i])
            return 0;
    }
    return 1;
}

xksm_status xksm_import_buffer(xksm *x, const char *uri, const void *data, size_t len,
                               const xksm_import_opts *opts, xksm_import_result *res)
{
    if (!x || !uri || (!data && len) || !opts || !res)
        return XKSM_EINVAL;
    if (!data)
        data = "";
    memset(res, 0, sizeof *res);
    if (XKSM_MAX_SOURCE && len > XKSM_MAX_SOURCE)
        return xksm__fail(x, XKSM_EINVAL, "%s: %zu bytes; limit %zu", uri, len, XKSM_MAX_SOURCE);
    if (!xksm__utf8_valid(data, len))
        return xksm__fail(x, XKSM_EINVAL, "%s: not valid UTF-8 text", uri);
    if ((unsigned)opts->category > XKSM_CAT_ARCHIVAL)
        return xksm__fail(x, XKSM_EINVAL, "category %d out of range", (int)opts->category);

    xksm_format fmt = opts->format;
    if (fmt == XKSM_FMT_AUTO)
        fmt = ends_with(uri, ".md") || ends_with(uri, ".markdown") ? XKSM_FMT_MARKDOWN
              : ends_with(uri, ".json")                            ? XKSM_FMT_JSON
              : ends_with(uri, ".jsonl") || ends_with(uri, ".ndjson") ? XKSM_FMT_JSONL
              : ends_with(uri, ".csv")                             ? XKSM_FMT_CSV
                                                                   : XKSM_FMT_TEXT;
    if (fmt < XKSM_FMT_TEXT || fmt > XKSM_FMT_CSV)
        return xksm__fail(x, XKSM_EINVAL, "format %d not supported", (int)fmt);
    size_t target = opts->chunk_target ? opts->chunk_target : 1024;
    size_t hlen = opts->header ? strlen(opts->header) : 0;
    if (hlen > 1024 || (hlen && !xksm__utf8_valid((const unsigned char *)opts->header, hlen)))
        return xksm__fail(x, XKSM_EINVAL, "header longer than 1024 bytes or not UTF-8");
    if (target < 64 || (XKSM_MAX_SOURCE && target > XKSM_MAX_SOURCE))
        return xksm__fail(x, XKSM_EINVAL, "chunk_target %zu below 64", target);

    static const char *const kind_name[] = {"text", "text", "markdown", "json", "jsonl", "csv"};
    uint8_t sum[32];
    xksm__sha256(data, len, sum);
    spans sp = {0};
    xksm_records recs = {0};
    const char *text = data; /* where the memory text of each span lives */
    int structured = fmt >= XKSM_FMT_JSON;
    size_t *rec_of = NULL;   /* structured: record index of each span */
    char *hbuf = NULL;       /* header + chunk */
    size_t hcap = 0;
    size_t max_chunk = (XKSM_MAX_TEXT ? XKSM_MAX_TEXT : ((size_t)16 << 20)) - hlen;
    if (structured) {
        int kind = fmt == XKSM_FMT_JSON ? XKSM_ST_JSON : fmt == XKSM_FMT_JSONL ? XKSM_ST_JSONL
                                                                         : XKSM_ST_CSV;
        int pr = xksm__structured(data, len, kind, &recs);
        if (pr == 0) {
            size_t line = 1, col = 1;
            for (size_t i = 0; i < recs.err_off && i < len; ++i) {
                if (((const char *)data)[i] == 0x0A) {
                    ++line;
                    col = 1;
                } else if ((((const unsigned char *)data)[i] & 0xC0) != 0x80) {
                    ++col; /* columns count code points */
                }
            }
            xksm_status e = xksm__fail(x, XKSM_EINVAL, "%s: %s at line %zu, column %zu", uri,
                                       recs.err, line, col);
            xksm__records_free(&recs);
            return e;
        }
        int ok = pr == 1;
        size_t max = 2 * target;
        if (max > max_chunk)
            max = max_chunk;
        size_t rec_cap = 0;
        for (size_t r = 0; ok && r < recs.n; ++r) {
            size_t before = sp.n;
            ok = emit(&sp, recs.arena, recs.v[r].txt_off, recs.v[r].txt_off + recs.v[r].txt_len, max);
            if (ok && sp.n > before) {
                if (sp.cap > rec_cap) {
                    size_t *nr = realloc(rec_of, sizeof *nr * sp.cap);
                    ok = nr != NULL;
                    if (ok) {
                        rec_of = nr;
                        rec_cap = sp.cap;
                    }
                }
                if (ok) {
                    for (size_t k = before; k < sp.n; ++k)
                        rec_of[k] = r;
                }
            }
        }
        if (!ok) {
            xksm__records_free(&recs);
            free(sp.v);
            free(rec_of);
            return XKSM_ENOMEM;
        }
        text = recs.arena;
    } else if (!chunk(data, len, target, max_chunk, fmt == XKSM_FMT_MARKDOWN, &sp)) {
        free(sp.v);
        return XKSM_ENOMEM;
    }

    xksm_status rc = XKSM_OK;
    int64_t now = xksm__now_us();
    if ((rc = art_begin(x->art)) != XKSM_OK) {
        rc = xksm__fail(x, rc, "begin: %s", art_errmsg(x->art));
        goto out;
    }
    /* identical source already stored: report it, write nothing */
    {
        int64_t existing_sid = 0;
        if (art_source_find_sha256(x->art, sum, &existing_sid) == XKSM_EXISTS) {
            res->source_id = existing_sid;
            (void)art_commit(x->art);
            rc = XKSM_EXISTS;
            goto out;
        }
    }

    {
        int64_t sid = 0;
        rc = art_source_put_ex(x->art, 0, kind_name[fmt], uri, len ? data : "", len, 1, sum, now,
                               &sid);
        if (rc != XKSM_OK)
            goto art_error;
        res->source_id = sid;
    }

    for (size_t i = 0; i < sp.n; ++i) {
        xksm_memory_in in = {0};
        in.ns = opts->ns;
        in.category = opts->category;
        in.text = text + sp.v[i].off;
        in.event_us = opts->event_us;
        in.text_len = sp.v[i].len;
        in.source_id = res->source_id;
        if (structured) { /* provenance: the raw record */
            in.source_off = (int64_t)recs.v[rec_of[i]].src_off;
            in.source_len = (int64_t)recs.v[rec_of[i]].src_len;
        } else {
            in.source_off = (int64_t)sp.v[i].off;
            in.source_len = (int64_t)sp.v[i].len;
        }
        xksm_id id;
        if (hlen) { /* header + chunk */
            size_t need = hlen + sp.v[i].len;
            if (need > hcap) {
                char *nb = realloc(hbuf, need);
                if (!nb) {
                    art_rollback(x->art);
                    rc = XKSM_ENOMEM;
                    memset(res, 0, sizeof *res);
                    goto out;
                }
                hbuf = nb;
                hcap = need;
            }
            memcpy(hbuf, opts->header, hlen);
            memcpy(hbuf + hlen, in.text, sp.v[i].len);
            in.text = hbuf;
            in.text_len = need;
        }
        xksm_status s = xksm__memory_add_in_txn(x, &in, &id, now);
        if (s == XKSM_OK)
            ++res->added;
        else if (s == XKSM_EXISTS)
            ++res->duplicates;
        else { /* EINVAL here would be a chunker bug: refuse the whole import */
            art_rollback(x->art);
            rc = s;
            memset(res, 0, sizeof *res);
            goto out;
        }
    }
    res->chunks = sp.n;
    if ((rc = art_commit(x->art)) != XKSM_OK)
        goto art_error;
    xksm__cache_records_delta(x, (int64_t)res->added);
    goto out;

art_error:
    rc = xksm__fail(x, rc == XKSM_OK ? XKSM_EIO : rc, "import %s: %s", uri, art_errmsg(x->art));
    art_rollback(x->art);
    memset(res, 0, sizeof *res);
out:
    free(sp.v);
    free(rec_of);
    xksm__records_free(&recs);
    free(hbuf);
    return rc;
}

xksm_status xksm_import_file(xksm *x, const char *path, const xksm_import_opts *opts,
                             xksm_import_result *res)
{
    if (!x || !path || !opts || !res)
        return XKSM_EINVAL;
    memset(res, 0, sizeof *res);
    FILE *f = fopen(path, "rb");
    if (!f)
        return xksm__fail(x, XKSM_EIO, "open %s failed", path);
    struct stat sb;
    if (fstat(fileno(f), &sb) == 0) {
        if (S_ISDIR(sb.st_mode)) {
            fclose(f);
            return xksm__fail(x, XKSM_EIO, "read %s failed (directory)", path);
        }
        if (S_ISREG(sb.st_mode)) {
            if (XKSM_MAX_SOURCE && (uint64_t)sb.st_size > XKSM_MAX_SOURCE) {
                fclose(f);
                return xksm__fail(x, XKSM_EINVAL, "%s: larger than %zu bytes", path,
                                  XKSM_MAX_SOURCE);
            }
            size_t sz = (size_t)sb.st_size;
            char *buf = malloc(sz ? sz : 1);
            if (!buf) {
                fclose(f);
                return XKSM_ENOMEM;
            }
            size_t got = sz ? fread(buf, 1, sz, f) : 0;
            int err = ferror(f);
            fclose(f);
            xksm_status rc = err ? xksm__fail(x, XKSM_EIO, "read %s failed", path)
                                 : xksm_import_buffer(x, path, buf, got, opts, res);
            free(buf);
            return rc;
        }
    }
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap);
    xksm_status rc = XKSM_OK;
    while (buf) {
        if (n == cap) {
            if (XKSM_MAX_SOURCE && cap > XKSM_MAX_SOURCE) {
                rc = xksm__fail(x, XKSM_EINVAL, "%s: larger than %zu bytes", path,
                                XKSM_MAX_SOURCE);
                break;
            }
            char *nb = realloc(buf, cap * 2);
            if (!nb) {
                free(buf);
                buf = NULL;
                break;
            }
            buf = nb;
            cap *= 2;
        }
        size_t got = fread(buf + n, 1, cap - n, f);
        n += got;
        if (got == 0) {
            if (ferror(f)) /* e.g. a directory: EISDIR */
                rc = xksm__fail(x, XKSM_EIO, "read %s failed", path);
            break;
        }
    }
    fclose(f);
    if (!buf)
        return XKSM_ENOMEM;
    if (rc == XKSM_OK)
        rc = xksm_import_buffer(x, path, buf, n, opts, res);
    free(buf);
    return rc;
}

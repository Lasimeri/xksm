/* memory.c: add / get / delete of memory records backed by zero-SQLite Artichoke. */
#include "../scheduler/scheduler.h"
#include "crypto.h"
#include "internal.h"
#include "sha256.h"

#include <stdlib.h>
#include <string.h>

int xksm__utf8_valid(const uint8_t *s, size_t n)
{
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80) { ++i; continue; }
        size_t need;
        uint8_t lo = 0x80, hi = 0xBF;
        if (c < 0xC2) return 0;
        else if (c < 0xE0) need = 1;
        else if (c < 0xF0) {
            need = 2;
            if (c == 0xE0) lo = 0xA0;
            if (c == 0xED) hi = 0x9F;
        } else if (c < 0xF5) {
            need = 3;
            if (c == 0xF0) lo = 0x90;
            if (c == 0xF4) hi = 0x8F;
        } else return 0;
        if (n - i <= need) return 0;
        if (s[i + 1] < lo || s[i + 1] > hi) return 0;
        for (size_t k = 2; k <= need; ++k)
            if ((s[i + k] & 0xC0u) != 0x80u) return 0;
        i += need + 1;
    }
    return 1;
}

static int is_space(uint8_t c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static char *normalize(const char *text, size_t n, size_t *out_len)
{
    const uint8_t *s = (const uint8_t *)text;
    size_t a = 0, b = n;
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    char *out = malloc(b - a + 1);
    if (!out)
        return NULL;
    size_t o = 0;
    for (size_t i = a; i < b; ++i) {
        if (s[i] == '\r' && i + 1 < b && s[i + 1] == '\n')
            continue;
        out[o++] = (char)s[i];
    }
    out[o] = 0;
    *out_len = o;
    return out;
}

xksm_status xksm__memory_add_in_txn(xksm *x, const xksm_memory_in *in, xksm_id *id_out,
                                    int64_t now)
{
    *id_out = 0;
    if (!in->text)
        return xksm__fail(x, XKSM_EINVAL, "text is NULL");
    if ((unsigned)in->category > XKSM_CAT_ARCHIVAL)
        return xksm__fail(x, XKSM_EINVAL, "category %d out of range", (int)in->category);
    double imp = in->importance == 0.0 ? 0.5 : in->importance;
    if (!(imp >= 0.0 && imp <= 1.0))
        return xksm__fail(x, XKSM_EINVAL, "importance must be in 0..1");
    if (in->text_len > (size_t)UINT32_MAX || (XKSM_MAX_TEXT && in->text_len > XKSM_MAX_TEXT))
        return xksm__fail(x, XKSM_EINVAL, "text is %zu bytes; exceeds record width", in->text_len);
    if (!xksm__utf8_valid((const uint8_t *)in->text, in->text_len))
        return xksm__fail(x, XKSM_EINVAL, "text is not valid UTF-8");
    const char *ns = (in->ns && in->ns[0]) ? in->ns : "default";
    size_t nslen = strlen(ns);
    if (nslen > 256 || !xksm__utf8_valid((const uint8_t *)ns, nslen))
        return xksm__fail(x, XKSM_EINVAL, "invalid namespace");

    size_t norm_len = 0;
    char *norm = normalize(in->text, in->text_len, &norm_len);
    if (!norm)
        return XKSM_ENOMEM;
    if (norm_len == 0) {
        free(norm);
        return xksm__fail(x, XKSM_EINVAL, "text is empty after trimming");
    }

    int64_t ev_us = (in->event_us == 0 || in->event_us == XKSM_TIME_NONE) ? XKSM_TIME_NONE
                                                                           : in->event_us;
    int64_t id = 0;
    xksm_status rc = art_memory_add_ex(x->art, 0, ns, in->category, XKSM_STATE_ACTIVE, norm,
                                       norm_len, now, now, ev_us, imp, 0, in->source_id,
                                       in->source_id ? in->source_off : 0,
                                       in->source_id ? in->source_len : 0, &id);
    free(norm);
    if (rc == XKSM_EXISTS) {
        *id_out = id;
        return XKSM_EXISTS;
    }
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "memory add: %s", art_errmsg(x->art));

    (void)art_event_append(x->art, id, now, "add", NULL);
    *id_out = id;
    return XKSM_OK;
}

xksm_status xksm_memory_add(xksm *x, const xksm_memory_in *in, xksm_id *id_out)
{
    if (!x || !x->art || !in || !id_out)
        return XKSM_EINVAL;
    *id_out = 0;
    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "begin: %s", art_errmsg(x->art));
    int64_t now = xksm__now_us();
    rc = xksm__memory_add_in_txn(x, in, id_out, now);
    if (rc == XKSM_OK) {
        rc = art_commit(x->art);
        if (rc == XKSM_OK) {
            xksm__cache_records_delta(x, 1);
            art_telem_record_io(x->art, 0ull, (uint64_t)in->text_len);
            /* Actively sync RAM cache with newly written memory */
            xksm_memory warm;
            if (xksm_memory_get(x, *id_out, &warm) == XKSM_OK)
                xksm_memory_free(&warm);
            /* Auto-mirror standalone memories to plain-text .md when mirror:root is active */
            if (in->source_id == 0) {
                const char *me = getenv("XKSM_MIRROR");
                if (!me || strcmp(me, "0") != 0) {
                    char mroot[4096];
                    size_t mlen = 0;
                    if (xksm_kv_get(x, "mirror:root", mroot, sizeof mroot - 1, &mlen) == XKSM_OK &&
                        mlen > 0) {
                        mroot[mlen < sizeof mroot ? mlen : sizeof mroot - 1] = 0;
                        (void)xksm_mirror_memory(x, mroot, *id_out);
                    }
                }
            }
        }
    } else if (rc == XKSM_EXISTS) {
        (void)art_commit(x->art);
    } else {
        art_rollback(x->art);
    }
    return rc;
}

xksm_status xksm_memory_add_batch(xksm *x, const xksm_memory_in *in, size_t n, xksm_id *ids,
                                  xksm_status *item_status)
{
    if (!x || !x->art || (!in && n) || (!ids && n) || (!item_status && n))
        return XKSM_EINVAL;
    if (n == 0)
        return XKSM_OK;
    for (size_t i = 0; i < n; ++i) {
        ids[i] = 0;
        item_status[i] = XKSM_EINVAL;
    }
    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "batch begin: %s", art_errmsg(x->art));
    int64_t now = xksm__now_us();
    int64_t added = 0;
    for (size_t i = 0; i < n; ++i) {
        xksm_id id = 0;
        xksm_status s = xksm__memory_add_in_txn(x, &in[i], &id, now);
        if (s == XKSM_OK || s == XKSM_EXISTS || s == XKSM_EINVAL) {
            ids[i] = id;
            item_status[i] = s;
            if (s == XKSM_OK)
                ++added;
        } else {
            art_rollback(x->art);
            for (size_t j = 0; j < n; ++j)
                ids[j] = 0;
            return s;
        }
    }
    rc = art_commit(x->art);
    if (rc != XKSM_OK) {
        for (size_t j = 0; j < n; ++j)
            ids[j] = 0;
        return xksm__fail(x, rc, "batch commit: %s", art_errmsg(x->art));
    }
    if (added)
        xksm__cache_records_delta(x, added);
    return XKSM_OK;
}

xksm_status xksm_memory_get(xksm *x, xksm_id id, xksm_memory *out)
{
    if (!x || !x->art || id <= 0 || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    double t0 = x->sched ? xksm__now_s() : 0.0;
    xksm_status crc = XKSM_OK;
    if (xksm__cache_get(x, id, out, &crc)) {
        if (x->sched)
            xksm__sched_record(x->sched, XKSM_STAGE_CACHE_GET, (xksm__now_s() - t0) * 1e6, 1u);
        return crc;
    }
    /* Capture before the read: a refresh during cache admission must not label an
     * older record with a generation committed after that read. */
    int64_t read_generation = art_change_counter(x->art);
    xksm_status rc = art_memory_get(x->art, id, out);
    if (rc == XKSM_OK) {
        uint8_t chk[32], chk3[64];
        xksm__sha256(out->text, out->text_len, chk);
        xksm__sha3_512(out->text, out->text_len, chk3);
        if (memcmp(chk, out->checksum, 32) != 0 || memcmp(chk3, out->sha3_512, 64) != 0) {
            xksm_memory_free(out);
            return xksm__fail(x, XKSM_ECORRUPT, "memory %lld: digest mismatch", (long long)id);
        }
        xksm__cache_put(x, out, read_generation);
        art_telem_record_io(x->art, (uint64_t)out->text_len, 0ull);
    } else if (rc != XKSM_ENOTFOUND) {
        return xksm__fail(x, rc, "memory get %lld: %s", (long long)id, art_errmsg(x->art));
    }
    if (x->sched)
        xksm__sched_record(x->sched, XKSM_STAGE_CACHE_GET, (xksm__now_s() - t0) * 1e6, 1u);
    return rc;
}

void xksm_memory_free(xksm_memory *m)
{
    if (!m)
        return;
    free(m->ns);
    free(m->text);
    memset(m, 0, sizeof *m);
}

xksm_status xksm_memory_delete(xksm *x, xksm_id id)
{
    if (!x || !x->art || id <= 0)
        return XKSM_EINVAL;
    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "delete begin: %s", art_errmsg(x->art));
    rc = art_memory_delete(x->art, id);
    if (rc == XKSM_ENOTFOUND) {
        art_rollback(x->art);
        return XKSM_ENOTFOUND;
    }
    if (rc != XKSM_OK) {
        art_rollback(x->art);
        return xksm__fail(x, rc, "delete %lld: %s", (long long)id, art_errmsg(x->art));
    }
    (void)art_event_append(x->art, id, xksm__now_us(), "delete", NULL);
    rc = art_commit(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "delete commit: %s", art_errmsg(x->art));
    xksm__cache_evict(x, id);
    xksm__cache_records_delta(x, -1);
    return XKSM_OK;
}

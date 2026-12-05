/* http_server.c: Zero-dependency C17 local loopback HTTP API (127.0.0.1 only).
 *
 * Endpoints:
 *   GET  /health                          -> JSON health + version + d1 SIMD tier
 *   GET  /stats                           -> JSON store/cache/L3 metrics
 *   GET  /recall?q=...&limit=N&as_of=US   -> JSON hybrid recall with explicit as_of temporal filter
 *   POST /remember                        -> ingests request body as episodic memory
 *   POST /supersede?old_id=ID             -> supersedes old_id with request body */
#define _POSIX_C_SOURCE 200809L
#include "xksm.h"
#include "../core/internal.h"
#include "../d1/d1_runner.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static volatile sig_atomic_t g_http_stop = 0;

static void on_sigint(int sig)
{
    (void)sig;
    g_http_stop = 1;
}

static void send_json(int fd, int code, const char *status, const char *body, size_t blen)
{
    char hdr[256];
    int hl = snprintf(hdr, sizeof hdr,
                      "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                      code, status, blen);
    if (hl > 0) {
        (void)!write(fd, hdr, (size_t)hl);
        if (blen)
            (void)!write(fd, body, blen);
    }
}

static size_t url_decode(const char *src, size_t slen, char *dst, size_t cap)
{
    size_t w = 0;
    for (size_t i = 0; i < slen && w + 1u < cap; ++i) {
        if (src[i] == '+') {
            dst[w++] = ' ';
        } else if (src[i] == '%' && i + 2u < slen &&
                   isxdigit((unsigned char)src[i + 1u]) && isxdigit((unsigned char)src[i + 2u])) {
            char hx[3] = {src[i + 1u], src[i + 2u], 0};
            dst[w++] = (char)strtol(hx, NULL, 16);
            i += 2u;
        } else {
            dst[w++] = src[i];
        }
    }
    dst[w] = '\0';
    return w;
}

static int query_param(const char *qs, const char *key, char *out, size_t cap)
{
    if (!qs)
        return 0;
    size_t kl = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg = amp ? (size_t)(amp - p) : strlen(p);
        if (seg > kl && memcmp(p, key, kl) == 0 && p[kl] == '=') {
            url_decode(p + kl + 1u, seg - kl - 1u, out, cap);
            return 1;
        }
        if (!amp)
            break;
        p = amp + 1u;
    }
    return 0;
}

static size_t json_esc(const char *s, size_t n, char *dst, size_t cap)
{
    size_t w = 0;
    for (size_t i = 0; i < n && w + 6u < cap; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { dst[w++] = '\\'; dst[w++] = (char)c; }
        else if (c == '\n') { dst[w++] = '\\'; dst[w++] = 'n'; }
        else if (c == '\r') { dst[w++] = '\\'; dst[w++] = 'r'; }
        else if (c == '\t') { dst[w++] = '\\'; dst[w++] = 't'; }
        else if (c < 0x20u) { dst[w++] = ' '; }
        else { dst[w++] = (char)c; }
    }
    dst[w] = '\0';
    return w;
}

static void handle_client(xksm *x, int cfd)
{
    char req[65536];
    ssize_t n = read(cfd, req, sizeof req - 1u);
    if (n <= 0)
        return;
    req[n] = '\0';

    char method[16] = {0}, target[4096] = {0};
    if (sscanf(req, "%15s %4095s", method, target) != 2) {
        send_json(cfd, 400, "Bad Request", "{\"error\":\"malformed request\"}", 29);
        return;
    }
    const char *body = strstr(req, "\r\n\r\n");
    size_t blen = body ? (size_t)(req + n - (body + 4)) : 0u;
    body = body ? body + 4 : "";

    char *qs = strchr(target, '?');
    if (qs)
        *qs++ = '\0';

    if (!strcmp(method, "GET") && !strcmp(target, "/health")) {
        char out[256];
        int l = snprintf(out, sizeof out,
                         "{\"status\":\"ok\",\"version\":\"%s\",\"d1_simd\":\"%s\"}",
                         xksm_version(), d1_simd_name());
        send_json(cfd, 200, "OK", out, l > 0 ? (size_t)l : 0u);
        return;
    }

    if (!strcmp(method, "GET") && !strcmp(target, "/stats")) {
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        char out[512];
        int l = snprintf(out, sizeof out,
                         "{\"records\":%lld,\"resident\":%u,\"capacity\":%u,"
                         "\"cache_bytes\":%zu,\"cache_limit\":%zu,\"l3_bytes\":%zu,"
                         "\"hits\":%llu,\"misses\":%llu,\"evictions\":%llu}",
                         (long long)ci.records, ci.resident, ci.capacity,
                         ci.bytes, ci.byte_limit, xksm__cache_l3_bytes(x),
                         (unsigned long long)ci.hits, (unsigned long long)ci.misses,
                         (unsigned long long)ci.evictions);
        send_json(cfd, 200, "OK", out, l > 0 ? (size_t)l : 0u);
        return;
    }

    if (!strcmp(method, "GET") && !strcmp(target, "/recall")) {
        char q[2048] = {0}, lim_s[32] = {0}, asof_s[64] = {0};
        if (!query_param(qs, "q", q, sizeof q) || !q[0]) {
            send_json(cfd, 400, "Bad Request", "{\"error\":\"missing q\"}", 21);
            return;
        }
        xksm_hybrid_opts ho = {0};
        ho.limit = query_param(qs, "limit", lim_s, sizeof lim_s) ? (size_t)atoi(lim_s) : 5u;
        if (ho.limit == 0 || ho.limit > 50u) ho.limit = 5u;
        if (query_param(qs, "as_of", asof_s, sizeof asof_s) && asof_s[0])
            ho.as_of_us = strtoll(asof_s, NULL, 10);

        xksm_hybrid_result r = {0};
        if (xksm_semantic_recall(x, q, NULL, &ho, &r) != XKSM_OK) {
            send_json(cfd, 500, "Internal Server Error", "{\"error\":\"recall failed\"}", 25);
            return;
        }
        size_t cap = 65536u;
        char *out = malloc(cap);
        if (!out) { xksm_hybrid_free(&r); return; }
        size_t off = (size_t)snprintf(out, cap, "{\"count\":%zu,\"hits\":[", r.count);
        for (size_t i = 0; i < r.count && off + 1024u < cap; ++i) {
            xksm_memory m;
            if (xksm_memory_get(x, r.hits[i].id, &m) != XKSM_OK)
                continue;
            char esc[2048];
            size_t tlen = m.text_len > 500u ? 500u : m.text_len;
            json_esc(m.text, tlen, esc, sizeof esc);
            off += (size_t)snprintf(out + off, cap - off,
                                    "%s{\"id\":%lld,\"score\":%.6f,\"text\":\"%s\"}",
                                    i ? "," : "", (long long)m.id, r.hits[i].score, esc);
            xksm_memory_free(&m);
        }
        off += (size_t)snprintf(out + off, cap - off, "]}");
        xksm_hybrid_free(&r);
        send_json(cfd, 200, "OK", out, off);
        free(out);
        return;
    }

    if (!strcmp(method, "POST") && !strcmp(target, "/remember")) {
        if (!blen) {
            send_json(cfd, 400, "Bad Request", "{\"error\":\"empty body\"}", 22);
            return;
        }
        xksm_memory_in in = {0};
        in.ns = "http";
        in.category = XKSM_CAT_EPISODIC;
        in.text = body;
        in.text_len = blen;
        xksm_id id = 0;
        if (xksm_memory_add(x, &in, &id) != XKSM_OK) {
            send_json(cfd, 500, "Internal Server Error", "{\"error\":\"add failed\"}", 22);
            return;
        }
        char out[96];
        int l = snprintf(out, sizeof out, "{\"id\":%lld,\"status\":\"stored\"}", (long long)id);
        send_json(cfd, 200, "OK", out, l > 0 ? (size_t)l : 0u);
        return;
    }

    if (!strcmp(method, "POST") && !strcmp(target, "/supersede")) {
        char oid_s[32] = {0};
        if (!query_param(qs, "old_id", oid_s, sizeof oid_s) || !blen) {
            send_json(cfd, 400, "Bad Request", "{\"error\":\"need old_id and body\"}", 32);
            return;
        }
        xksm_id old_id = strtoll(oid_s, NULL, 10), new_id = 0;
        xksm_memory_in in = {0};
        in.ns = "http";
        in.category = XKSM_CAT_EPISODIC;
        in.text = body;
        in.text_len = blen;
        if (xksm_memory_supersede(x, old_id, &in, 0, &new_id) != XKSM_OK) {
            send_json(cfd, 500, "Internal Server Error", "{\"error\":\"supersede failed\"}", 28);
            return;
        }
        char out[128];
        int l = snprintf(out, sizeof out, "{\"old_id\":%lld,\"new_id\":%lld,\"status\":\"superseded\"}",
                         (long long)old_id, (long long)new_id);
        send_json(cfd, 200, "OK", out, l > 0 ? (size_t)l : 0u);
        return;
    }

    send_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}", 21);
}

int xksm_http_serve(xksm *x, uint16_t port)
{
    if (!x || port == 0)
        return -1;
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0)
        return -1;
    int one = 1;
    (void)setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* strictly 127.0.0.1 */
    if (bind(sfd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(sfd, 16) != 0) {
        close(sfd);
        return -1;
    }
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);
    fprintf(stderr, "xksm HTTP API listening on http://127.0.0.1:%u (loopback only)\n", port);
    while (!g_http_stop) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0)
            continue;
        handle_client(x, cfd);
        close(cfd);
    }
    close(sfd);
    return 0;
}

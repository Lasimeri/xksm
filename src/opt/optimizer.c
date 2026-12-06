/* optimizer.c: Closed-Loop Input/Output Token Optimization & Adaptive Reasoning Budget Engine.
 *
 * Pure C17 zero-dependency implementation using Artichoke's existing statistical indexes
 * (infini.idx v2 SA-IS, vocab.f16, mgrams.f16, lex.inv, kv.bin) plus optional BF16 d1 GGUF
 * classification (d1_decide_choice):
 *   1. xksm_compress_context(): query-conditioned token retention mask
 *      U(t_i) = alpha*R_i + beta*N_i + gamma*I_i + delta*C_i - lambda*D_i,
 *      with I_i = -log2 P_infini(t_i | t_<i) and hard protection for safety/negation/entities.
 *   2. xksm_condense_observation(): JetBrains/ACON observation masking with lossless Artichoke
 *      storage (mem_XXXXXX handle recoverable via MCP).
 *   3. xksm_estimate_budget() & xksm_opt_record_outcome(): Token-Budget-Aware classifier
 *      B*(q) = min_b { b : P_hat(success | q, b) >= tau } over {512, 2048, 8192} with
 *      historical reasoning reuse, online KV calibration, escalation, and optional BF16 d1.
 *   4. xksm_analyze_recurrence(): one-shot PTECA 5-signal observable output-stream recurrence
 *      analyzer with explicit safety gating and visibility boundary. */
#define _POSIX_C_SOURCE 200809L

#include "artichoke.h"
#include "artichoke_simd.h"
#include "internal.h"

#include "../d1/d1_runner.h"
#include "../vector/kernels.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Branchless ASCII lower-alnum LUT matching infini.idx tokenization */
static const uint8_t k_tok_lut[256] = {
    ['0'] = '0', ['1'] = '1', ['2'] = '2', ['3'] = '3', ['4'] = '4', ['5'] = '5', ['6'] = '6',
    ['7'] = '7', ['8'] = '8', ['9'] = '9', ['_'] = '_',
    ['a'] = 'a', ['b'] = 'b', ['c'] = 'c', ['d'] = 'd', ['e'] = 'e', ['f'] = 'f', ['g'] = 'g',
    ['h'] = 'h', ['i'] = 'i', ['j'] = 'j', ['k'] = 'k', ['l'] = 'l', ['m'] = 'm', ['n'] = 'n',
    ['o'] = 'o', ['p'] = 'p', ['q'] = 'q', ['r'] = 'r', ['s'] = 's', ['t'] = 't', ['u'] = 'u',
    ['v'] = 'v', ['w'] = 'w', ['x'] = 'x', ['y'] = 'y', ['z'] = 'z',
    ['A'] = 'a', ['B'] = 'b', ['C'] = 'c', ['D'] = 'd', ['E'] = 'e', ['F'] = 'f', ['G'] = 'g',
    ['H'] = 'h', ['I'] = 'i', ['J'] = 'j', ['K'] = 'k', ['L'] = 'l', ['M'] = 'm', ['N'] = 'n',
    ['O'] = 'o', ['P'] = 'p', ['Q'] = 'q', ['R'] = 'r', ['S'] = 's', ['T'] = 't', ['U'] = 'u',
    ['V'] = 'v', ['W'] = 'w', ['X'] = 'x', ['Y'] = 'y', ['Z'] = 'z',
};

typedef struct tok_span {
    size_t off;
    size_t len;
    uint32_t tok_id;
    float score;
    float info_bits;
    uint8_t is_protected;
    uint8_t is_redundant;
    uint8_t keep;
} tok_span;

static inline uint32_t hash4_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint64_t h = 1469598103934665603ull;
    h = (h ^ a) * 1099511628211ull;
    h = (h ^ b) * 1099511628211ull;
    h = (h ^ c) * 1099511628211ull;
    h = (h ^ d) * 1099511628211ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h;
}

static inline void bloom_set_1024(uint64_t b[16], uint32_t h)
{
    uint32_t i1 = h & 1023u;
    uint32_t i2 = (h >> 10) & 1023u;
    b[i1 >> 6] |= 1ull << (i1 & 63u);
    b[i2 >> 6] |= 1ull << (i2 & 63u);
}

static inline int bloom_has_1024(const uint64_t b[16], uint32_t h)
{
    uint32_t i1 = h & 1023u;
    uint32_t i2 = (h >> 10) & 1023u;
    return ((b[i1 >> 6] & (1ull << (i1 & 63u))) != 0ull) &&
           ((b[i2 >> 6] & (1ull << (i2 & 63u))) != 0ull);
}

/* Constraint & safety-critical token classifier: protects negations, safety mandates,
 * numbers, paths, file:line anchors, and error/status keywords from statistical deletion. */
static float constraint_score(const char *s, size_t n, int *hard_protect)
{
    *hard_protect = 0;
    if (!s || n == 0u)
        return 0.0f;

    int has_digit = 0, has_upper = 0, has_lower = 0, has_path_sym = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9')
            has_digit = 1;
        else if (c >= 'A' && c <= 'Z')
            has_upper = 1;
        else if (c >= 'a' && c <= 'z')
            has_lower = 1;
        else if (c == '/' || c == ':' || c == '.' || c == '_' || c == '-')
            has_path_sym = 1;
    }

    if (has_digit) {
        *hard_protect = 1;
        return 1.0f;
    }
    if (has_path_sym && n >= 3u) {
        *hard_protect = 1;
        return 0.95f;
    }
    if (has_upper && !has_lower && n >= 2u) { /* ALL_CAPS macro / status */
        *hard_protect = 1;
        return 0.90f;
    }

    char lw[32];
    size_t wl = n < sizeof(lw) - 1u ? n : sizeof(lw) - 1u;
    for (size_t i = 0; i < wl; ++i) {
        unsigned char c = (unsigned char)s[i];
        lw[i] = (char)((c >= 'A' && c <= 'Z') ? (c + 32) : c);
    }
    lw[wl] = '\0';

    static const char *const k_protected[] = {
        "not",      "never",    "must",     "no",       "none",     "only",     "except",
        "unless",   "without",  "forbidden","required", "strict",   "error",    "fail",
        "failed",   "fatal",    "warning",  "critical", "crash",    "panic",    "abort",
        "undefined","null",     "zero",     "false",    "true",     "dont",     "cannot",
        "cant",     "wont",     "shouldnt", "mustnt",   "always",   "before",   "after",
        "exit",     "return",   "assert",   "check",    "guard",    "lock",     "atomic",
        NULL,
    };
    for (size_t k = 0; k_protected[k]; ++k) {
        if (!strcmp(lw, k_protected[k])) {
            *hard_protect = 1;
            return 1.0f;
        }
    }
    return 0.0f;
}

static void tokenize_words(const char *s, size_t n, uint32_t **ids_out, size_t *count_out)
{
    size_t cap = 64u, cnt = 0u;
    uint32_t *ids = malloc(cap * sizeof *ids);
    if (!ids) {
        *ids_out = NULL;
        *count_out = 0u;
        return;
    }
    size_t i = 0;
    while (i < n) {
        while (i < n && !k_tok_lut[(uint8_t)s[i]])
            ++i;
        size_t st = i;
        while (i < n && k_tok_lut[(uint8_t)s[i]])
            ++i;
        if (i > st) {
            if (cnt == cap) {
                size_t nc = cap * 2u;
                uint32_t *ni = realloc(ids, nc * sizeof *ni);
                if (!ni)
                    break;
                ids = ni;
                cap = nc;
            }
            size_t wl = (i - st) > 64u ? 64u : (i - st);
            ids[cnt++] = art_infini_tok_id(s + st, wl);
        }
    }
    *ids_out = ids;
    *count_out = cnt;
}

static int cmp_idx_by_score_desc(const void *pa, const void *pb)
{
    const tok_span *const *a = (const tok_span *const *)pa;
    const tok_span *const *b = (const tok_span *const *)pb;
    if ((*a)->score != (*b)->score)
        return (*a)->score < (*b)->score ? 1 : -1;
    return (*a)->off < (*b)->off ? -1 : 1;
}

/* ---- 1. Query-Conditioned Statistical Prompt Compression (LLMLingua-2 approximation) ---- */

xksm_status xksm_compress_context(xksm *db, const char *query, const char *candidate,
                                  size_t candidate_len, const xksm_compress_opts *opts,
                                  xksm_compress_result *out)
{
    if (!db || !db->art || !candidate || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);

    double target_ratio = (opts && opts->target_ratio > 0.0) ? opts->target_ratio : 0.45;
    if (target_ratio < 0.10)
        target_ratio = 0.10;
    if (target_ratio > 1.0)
        target_ratio = 1.0;
    double alpha = (opts && opts->alpha_rel > 0.0) ? opts->alpha_rel : 0.30;
    double beta = (opts && opts->beta_nov > 0.0) ? opts->beta_nov : 0.20;
    double gamma = (opts && opts->gamma_info > 0.0) ? opts->gamma_info : 0.25;
    double delta = (opts && opts->delta_const > 0.0) ? opts->delta_const : 0.35;
    double lambda = (opts && opts->lambda_dup > 0.0) ? opts->lambda_dup : 0.35;

    if (candidate_len == 0u) {
        out->text = calloc(1, 1);
        out->compression_ratio = 1.0;
        return out->text ? XKSM_OK : XKSM_ENOMEM;
    }

    /* Split candidate into whitespace-delimited surface tokens preserving paths/numbers/punctuation */
    size_t cap = 128u, n_toks = 0u;
    tok_span *toks = calloc(cap, sizeof *toks);
    uint32_t *tids = calloc(cap, sizeof *tids);
    if (!toks || !tids) {
        free(toks);
        free(tids);
        return XKSM_ENOMEM;
    }
    size_t pos = 0u;
    while (pos < candidate_len) {
        while (pos < candidate_len && isspace((unsigned char)candidate[pos]))
            ++pos;
        size_t st = pos;
        while (pos < candidate_len && !isspace((unsigned char)candidate[pos]))
            ++pos;
        if (pos == st)
            break;
        if (n_toks == cap) {
            size_t nc = cap * 2u;
            tok_span *nt = realloc(toks, nc * sizeof *nt);
            uint32_t *ni = nt ? realloc(tids, nc * sizeof *ni) : NULL;
            if (!nt || !ni) {
                free(nt ? nt : toks);
                free(ni ? ni : tids);
                return XKSM_ENOMEM;
            }
            toks = nt;
            tids = ni;
            cap = nc;
        }
        size_t wl = pos - st;
        size_t hl = wl > 64u ? 64u : wl;
        uint32_t tid = art_infini_tok_id(candidate + st, hl);
        toks[n_toks] = (tok_span){st, wl, tid, 0.0f, 0.0f, 0u, 0u, 0u};
        tids[n_toks] = tid;
        n_toks++;
    }

    if (n_toks == 0u) {
        free(toks);
        free(tids);
        out->text = calloc(1, 1);
        out->compression_ratio = 1.0;
        return out->text ? XKSM_OK : XKSM_ENOMEM;
    }

    /* Build query token Bloom & optional F32 query centroid vector (vocab.f16) */
    uint64_t q_bloom[16] = {0};
    size_t dim = art_vocab_dim(db->art);
    if (dim > 256u)
        dim = 0u;
    float qvec[256] = {0};
    int has_qvec = 0;
    if (query && *query) {
        size_t qn = strlen(query);
        uint32_t *qids = NULL;
        size_t qcnt = 0u;
        tokenize_words(query, qn, &qids, &qcnt);
        for (size_t i = 0; i < qcnt; ++i)
            bloom_set_1024(q_bloom, qids[i]);
        free(qids);
        if (dim > 0u && xksm_semantic_embed(db, query, qn, qvec, dim) == XKSM_OK)
            has_qvec = 1;
    }

    /* Build active-context 4-gram & token Bloom for exact contextual redundancy (D_i) */
    uint64_t ctx_tok_bloom[16] = {0};
    uint64_t ctx_4g_bloom[16] = {0};
    if (opts && opts->active_ctx && opts->active_ctx_len > 0u) {
        uint32_t *cids = NULL;
        size_t ccnt = 0u;
        tokenize_words(opts->active_ctx, opts->active_ctx_len, &cids, &ccnt);
        for (size_t i = 0; i < ccnt; ++i) {
            bloom_set_1024(ctx_tok_bloom, cids[i]);
            if (i >= 3u)
                bloom_set_1024(ctx_4g_bloom, hash4_u32(cids[i - 3u], cids[i - 2u], cids[i - 1u], cids[i]));
        }
        free(cids);
    }

    /* Score every token t_i: U(t_i) = alpha*R_i + beta*N_i + gamma*I_i + delta*C_i - lambda*D_i */
    uint64_t seen_tok_bloom[16] = {0};
    uint64_t seen_4g_bloom[16] = {0};
    uint16_t f16buf[256];
    float f32buf[256];
    double sum_bits = 0.0;
    size_t n_prot = 0u;

    for (size_t i = 0; i < n_toks; ++i) {
        const char *w = candidate + toks[i].off;
        size_t wl = toks[i].len;
        uint32_t tid = tids[i];

        /* R_i: Current task relevance (exact query hit or F16 vocab cosine to query) */
        double r_i = bloom_has_1024(q_bloom, tid) ? 1.0 : 0.0;
        if (r_i == 0.0 && has_qvec && dim > 0u) {
            size_t cl = wl > 64u ? 64u : wl;
            if (art_vocab_lookup_f16(db->art, w, cl, f16buf, dim)) {
                art_f16_to_f32_vec(f16buf, f32buf, dim);
                float c = xksm__dot_f32(f32buf, qvec, dim);
                if (c > 0.0f)
                    r_i = (double)c;
            }
        }

        /* I_i: Statistical information content = -log2 P_infini(t_i | t_<i) */
        double bits = 12.0;
        art_infini_lm lm;
        if (art_infini_lm_at(db->art, tids, n_toks, i, &lm) && lm.prob > 1e-6) {
            bits = -log2(lm.prob);
            if (bits < 0.0)
                bits = 0.0;
            if (bits > 16.0)
                bits = 16.0;
        } else {
            bits = 14.0; /* unseen OOV token carries high self-information */
        }
        toks[i].info_bits = (float)bits;
        sum_bits += bits;
        double i_norm = bits / 16.0;

        /* N_i: Information novelty (first occurrence vs repeated token) */
        int seen_in_cand = bloom_has_1024(seen_tok_bloom, tid);
        int seen_in_ctx = bloom_has_1024(ctx_tok_bloom, tid);
        double n_i = (!seen_in_cand && !seen_in_ctx) ? 1.0 : (seen_in_ctx ? 0.15 : 0.35);
        bloom_set_1024(seen_tok_bloom, tid);

        /* C_i: Constraint importance (hard protection overrides predictability) */
        int hard_p = 0;
        double c_i = (double)constraint_score(w, wl, &hard_p);
        if (hard_p) {
            toks[i].is_protected = 1u;
            n_prot++;
        }

        /* D_i: Contextual redundancy (exact 4-gram span repeat in active_ctx or earlier candidate) */
        double d_i = 0.0;
        if (i >= 3u) {
            uint32_t h4 = hash4_u32(tids[i - 3u], tids[i - 2u], tids[i - 1u], tid);
            if (bloom_has_1024(ctx_4g_bloom, h4)) {
                d_i = 1.0;
                toks[i].is_redundant = 1u;
            } else if (bloom_has_1024(seen_4g_bloom, h4)) {
                d_i = 0.85;
                toks[i].is_redundant = 1u;
            }
            bloom_set_1024(seen_4g_bloom, h4);
        } else if (seen_in_ctx) {
            d_i = 0.50;
        }

        toks[i].score = (float)(alpha * r_i + beta * n_i + gamma * i_norm + delta * c_i - lambda * d_i);
    }

    /* Select kept tokens: ALL protected tokens kept unconditionally + top remaining up to budget */
    size_t want = (size_t)ceil((double)n_toks * target_ratio);
    if (want < 1u)
        want = 1u;
    if (want > n_toks)
        want = n_toks;

    tok_span **order = malloc(n_toks * sizeof *order);
    if (!order) {
        free(toks);
        free(tids);
        return XKSM_ENOMEM;
    }
    size_t kept = 0u, rem = 0u;
    for (size_t i = 0; i < n_toks; ++i) {
        if (toks[i].is_protected) {
            toks[i].keep = 1u;
            kept++;
        } else {
            order[rem++] = &toks[i];
        }
    }
    if (rem > 0u)
        qsort(order, rem, sizeof *order, cmp_idx_by_score_desc);
    for (size_t i = 0; i < rem && kept < want; ++i) {
        /* Never keep an exact redundant span when non-redundant tokens still exist */
        if (order[i]->is_redundant && order[i]->score < 0.15f)
            continue;
        order[i]->keep = 1u;
        kept++;
    }
    /* If redundancy filter dropped below want, backfill highest-scoring remaining tokens */
    for (size_t i = 0; i < rem && kept < want; ++i) {
        if (!order[i]->keep) {
            order[i]->keep = 1u;
            kept++;
        }
    }
    free(order);

    /* Reconstruct compressed outbound text in original order */
    size_t out_cap = candidate_len + 64u;
    char *buf = malloc(out_cap);
    if (!buf) {
        free(toks);
        free(tids);
        return XKSM_ENOMEM;
    }
    size_t ol = 0u;
    size_t red_dropped = 0u;
    int prev_dropped = 0;
    for (size_t i = 0; i < n_toks; ++i) {
        if (!toks[i].keep) {
            if (toks[i].is_redundant)
                red_dropped++;
            prev_dropped = 1;
            continue;
        }
        if (ol > 0u) {
            if (prev_dropped && ol + 5u < out_cap) {
                memcpy(buf + ol, " ... ", 5u);
                ol += 5u;
            } else if (ol + 1u < out_cap) {
                buf[ol++] = ' ';
            }
        }
        prev_dropped = 0;
        if (ol + toks[i].len + 1u > out_cap) {
            size_t nc = out_cap * 2u + toks[i].len + 16u;
            char *nb = realloc(buf, nc);
            if (!nb)
                break;
            buf = nb;
            out_cap = nc;
        }
        memcpy(buf + ol, candidate + toks[i].off, toks[i].len);
        ol += toks[i].len;
    }
    buf[ol] = '\0';

    out->text = buf;
    out->text_len = ol;
    out->orig_tokens = n_toks;
    out->kept_tokens = kept;
    out->protected_tokens = n_prot;
    out->redundant_dropped = red_dropped;
    out->compression_ratio = kept > 0u ? (double)n_toks / (double)kept : (double)n_toks;
    out->mean_surprisal = sum_bits / (double)n_toks;

    art_telem_record_opt_compress(db->art, (uint64_t)n_toks, (uint64_t)kept, (uint64_t)n_prot);
    free(toks);
    free(tids);
    return XKSM_OK;
}

void xksm_compress_free(xksm_compress_result *r)
{
    if (!r)
        return;
    free(r->text);
    memset(r, 0, sizeof *r);
}

/* ---- 2. Tool-Output Observation Masking & Condensation (JetBrains / ACON) --------------- */

static int line_contains_ci(const char *s, size_t n, const char *needle)
{
    size_t nl = strlen(needle);
    if (nl == 0u || nl > n)
        return 0;
    for (size_t i = 0; i + nl <= n; ++i) {
        size_t j = 0;
        while (j < nl) {
            unsigned char a = (unsigned char)s[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (a >= 'A' && a <= 'Z')
                a = (unsigned char)(a + 32);
            if (b >= 'A' && b <= 'Z')
                b = (unsigned char)(b + 32);
            if (a != b)
                break;
            ++j;
        }
        if (j == nl)
            return 1;
    }
    return 0;
}

/* Detect file:line pattern such as src/engine.c:184 or foo.rs:42:9 */
static int extract_location(const char *line, size_t n, char *out, size_t cap)
{
    for (size_t i = 0; i < n; ++i) {
        if (line[i] != ':')
            continue;
        if (i == 0u || i + 1u >= n || !isdigit((unsigned char)line[i + 1u]))
            continue;
        size_t st = i;
        int has_dot = 0;
        while (st > 0u) {
            unsigned char c = (unsigned char)line[st - 1u];
            if (isalnum(c) || c == '_' || c == '-' || c == '/' || c == '.') {
                if (c == '.')
                    has_dot = 1;
                --st;
            } else {
                break;
            }
        }
        if (!has_dot || st == i)
            continue;
        size_t en = i + 1u;
        while (en < n && isdigit((unsigned char)line[en]))
            ++en;
        size_t len = en - st;
        if (len >= 4u && len < cap) {
            memcpy(out, line + st, len);
            out[len] = '\0';
            return 1;
        }
    }
    return 0;
}

static size_t count_rough_tokens(const char *s, size_t n)
{
    size_t c = 0u, i = 0u;
    while (i < n) {
        while (i < n && isspace((unsigned char)s[i]))
            ++i;
        if (i >= n)
            break;
        ++c;
        while (i < n && !isspace((unsigned char)s[i]))
            ++i;
    }
    return c;
}

xksm_status xksm_condense_observation(xksm *db, const char *raw_output, size_t raw_len,
                                      const xksm_condense_opts *opts, xksm_condense_result *out)
{
    if (!db || !db->art || !raw_output || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);

    const char *tool = (opts && opts->tool_name && *opts->tool_name) ? opts->tool_name : "tool";
    const char *ns = (opts && opts->ns && *opts->ns) ? opts->ns : "observations";
    int exit_code = opts ? opts->exit_code : -1;
    int store_full = opts ? opts->store_full : 1;
    size_t max_chars = (opts && opts->max_chars >= 128u) ? opts->max_chars : 600u;

    /* 1. Retain lossless raw observation in Artichoke so nothing is ever lost */
    xksm_id full_id = 0;
    if (store_full && raw_len > 0u) {
        xksm_memory_in in = {0};
        in.ns = ns;
        in.category = XKSM_CAT_EPISODIC;
        in.text = raw_output;
        in.text_len = raw_len;
        in.importance = 0.55;
        xksm_status sr = xksm_memory_add(db, &in, &full_id);
        if (sr != XKSM_OK && sr != XKSM_EXISTS)
            full_id = 0;
    }

    /* 2. Single-pass structured extraction with FNV-1a unique error/warning dedup */
    uint64_t err_hashes[128];
    uint64_t warn_hashes[128];
    size_t n_err = 0u, n_warn = 0u;
    char primary_err[220] = {0};
    char first_loc[160] = {0};
    char summary_line[220] = {0};
    int saw_pass = 0, saw_fail = 0;

    size_t pos = 0u;
    while (pos < raw_len) {
        size_t st = pos;
        while (pos < raw_len && raw_output[pos] != '\n')
            ++pos;
        size_t ln = pos - st;
        if (pos < raw_len)
            ++pos;
        /* trim trailing CR and leading spaces */
        while (ln > 0u && (raw_output[st + ln - 1u] == '\r' || raw_output[st + ln - 1u] == ' '))
            --ln;
        while (ln > 0u && (raw_output[st] == ' ' || raw_output[st] == '\t')) {
            ++st;
            --ln;
        }
        if (ln == 0u)
            continue;
        const char *line = raw_output + st;

        if (!first_loc[0])
            (void)extract_location(line, ln, first_loc, sizeof first_loc);

        int is_trailer = line_contains_ci(line, ln, "ninja: build stopped") ||
                         line_contains_ci(line, ln, "subcommand failed") ||
                         line_contains_ci(line, ln, "make: ***");
        int is_err = !is_trailer && (line_contains_ci(line, ln, "error:") ||
                                     line_contains_ci(line, ln, "undefined reference") ||
                                     line_contains_ci(line, ln, "failed") ||
                                     line_contains_ci(line, ln, "fatal:") ||
                                     line_contains_ci(line, ln, "panic") ||
                                     line_contains_ci(line, ln, "assertion"));
        int is_warn = !is_err && !is_trailer && line_contains_ci(line, ln, "warning:");
        int is_sum = line_contains_ci(line, ln, "passed") || line_contains_ci(line, ln, "summary") ||
                     line_contains_ci(line, ln, "total ") || line_contains_ci(line, ln, "finished ");
        if (is_trailer)
            saw_fail = 1;
        if (is_err) {
            saw_fail = 1;
            uint64_t h = xksm__fnv64(line, ln);
            int dup = 0;
            for (size_t k = 0; k < n_err; ++k)
                if (err_hashes[k] == h) {
                    dup = 1;
                    break;
                }
            if (!dup) {
                if (n_err < 128u)
                    err_hashes[n_err] = h;
                n_err++;
                if (!primary_err[0]) {
                    size_t cp = ln < sizeof(primary_err) - 1u ? ln : sizeof(primary_err) - 1u;
                    memcpy(primary_err, line, cp);
                    primary_err[cp] = '\0';
                }
            }
        } else if (is_warn) {
            uint64_t h = xksm__fnv64(line, ln);
            int dup = 0;
            for (size_t k = 0; k < n_warn; ++k)
                if (warn_hashes[k] == h) {
                    dup = 1;
                    break;
                }
            if (!dup) {
                if (n_warn < 128u)
                    warn_hashes[n_warn] = h;
                n_warn++;
            }
        } else if (is_sum) {
            if (line_contains_ci(line, ln, "passed") || line_contains_ci(line, ln, "0 failed"))
                saw_pass = 1;
            size_t cp = ln < sizeof(summary_line) - 1u ? ln : sizeof(summary_line) - 1u;
            memcpy(summary_line, line, cp);
            summary_line[cp] = '\0';
        }
    }

    const char *status = "OK";
    if ((exit_code > 0) || saw_fail)
        status = "FAILED";
    else if (n_warn > 0u)
        status = "WARN";
    else if (saw_pass)
        status = "PASSED";

    char *dg = malloc(max_chars + 256u);
    if (!dg)
        return XKSM_ENOMEM;
    size_t dl = 0u;
    dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl, "Observation (%s): %s", tool, status);
    if (exit_code >= 0)
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl, "\nExit code: %d", exit_code);
    if (n_err > 0u || n_warn > 0u)
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl,
                               "\nUnique errors: %zu | Unique warnings: %zu", n_err, n_warn);
    if (primary_err[0])
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl, "\nPrimary: %s", primary_err);
    if (first_loc[0])
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl, "\nLocation: %s", first_loc);
    if (summary_line[0])
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl, "\nSummary: %s", summary_line);
    if (full_id > 0)
        dl += (size_t)snprintf(dg + dl, max_chars + 256u - dl,
                               "\nFull observation: mem_%06lld (recoverable via xksm MCP)",
                               (long long)full_id);
    if (dl > max_chars) {
        dl = xksm__utf8_cut(dg, dl, max_chars);
        dg[dl] = '\0';
    }

    size_t orig_toks = count_rough_tokens(raw_output, raw_len);
    size_t cond_toks = count_rough_tokens(dg, dl);
    out->digest = dg;
    out->digest_len = dl;
    out->full_mem_id = full_id;
    out->orig_bytes = raw_len;
    out->orig_tokens = orig_toks;
    out->condensed_tokens = cond_toks;
    out->unique_errors = (uint32_t)n_err;
    out->unique_warnings = (uint32_t)n_warn;
    out->reduction_pct = (orig_toks > 0u && orig_toks > cond_toks)
                             ? (100.0 * (double)(orig_toks - cond_toks) / (double)orig_toks)
                             : 0.0;

    art_telem_record_opt_obs(db->art, (uint64_t)raw_len, (uint64_t)dl);
    return XKSM_OK;
}

void xksm_condense_free(xksm_condense_result *r)
{
    if (!r)
        return;
    free(r->digest);
    memset(r, 0, sizeof *r);
}

/* ---- 3. Adaptive Reasoning-Budget Classification + Historical Reuse --------------------- */

typedef struct budget_hist {
    uint64_t succ[3];
    uint64_t total[3];
} budget_hist;

static void load_budget_hist(xksm *db, budget_hist *h)
{
    memset(h, 0, sizeof *h);
    /* Calibrated Beta priors (virtual counts) so cold stores start sensible */
    h->succ[0] = 6;
    h->total[0] = 10; /* 0.60 base prior for LOW */
    h->succ[1] = 8;
    h->total[1] = 10; /* 0.80 base prior for MED */
    h->succ[2] = 9;
    h->total[2] = 10; /* 0.90 base prior for HIGH */
    char v[160] = {0};
    size_t vl = 0;
    if (xksm_kv_get(db, "opt:budget_outcomes", v, sizeof(v) - 1u, &vl) == XKSM_OK && vl > 0u) {
        unsigned long long s0, t0, s1, t1, s2, t2;
        if (sscanf(v, "%llu %llu %llu %llu %llu %llu", &s0, &t0, &s1, &t1, &s2, &t2) == 6) {
            h->succ[0] += (uint64_t)s0;
            h->total[0] += (uint64_t)t0;
            h->succ[1] += (uint64_t)s1;
            h->total[1] += (uint64_t)t1;
            h->succ[2] += (uint64_t)s2;
            h->total[2] += (uint64_t)t2;
        }
    }
}

static inline double sigmoid_d(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

xksm_status xksm_opt_record_outcome(xksm *db, xksm_budget_tier tier, int success,
                                    uint32_t tokens_used, xksm_id solution_mem_id)
{
    if (!db || !db->art)
        return XKSM_EINVAL;
    unsigned ti = (unsigned)tier;
    if (ti > 2u)
        ti = 2u;

    unsigned long long s[3] = {0, 0, 0}, t[3] = {0, 0, 0};
    char v[160] = {0};
    size_t vl = 0;
    if (xksm_kv_get(db, "opt:budget_outcomes", v, sizeof(v) - 1u, &vl) == XKSM_OK && vl > 0u)
        (void)sscanf(v, "%llu %llu %llu %llu %llu %llu", &s[0], &t[0], &s[1], &t[1], &s[2], &t[2]);
    t[ti]++;
    if (success)
        s[ti]++;
    int n = snprintf(v, sizeof v, "%llu %llu %llu %llu %llu %llu", s[0], t[0], s[1], t[1], s[2],
                     t[2]);
    xksm_status rc = xksm_kv_put(db, "opt:budget_outcomes", v, (size_t)n);

    if (success && solution_mem_id > 0) {
        char sk[64], sv[32];
        snprintf(sk, sizeof sk, "opt:verified_sol:%lld", (long long)solution_mem_id);
        int sn = snprintf(sv, sizeof sv, "%u", tokens_used);
        (void)xksm_kv_put(db, sk, sv, (size_t)sn);
    }
    return rc;
}

xksm_status xksm_estimate_budget(xksm *db, const char *query, const xksm_budget_opts *opts,
                                 xksm_budget_result *out)
{
    if (!db || !db->art || !query || !*query || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);

    double tau = (opts && opts->tau > 0.0 && opts->tau < 1.0) ? opts->tau : 0.80;
    uint32_t retries = opts ? opts->prior_retries : 0u;
    size_t qlen = strlen(query);

    /* 1. Infini-gram query surprisal + structural complexity features */
    uint32_t *qids = NULL;
    size_t qcnt = 0u;
    tokenize_words(query, qlen, &qids, &qcnt);
    double sum_bits = 0.0;
    for (size_t i = 0; i < qcnt; ++i) {
        art_infini_lm lm;
        if (art_infini_lm_at(db->art, qids, qcnt, i, &lm) && lm.prob > 1e-6) {
            double b = -log2(lm.prob);
            sum_bits += b > 16.0 ? 16.0 : (b < 0.0 ? 0.0 : b);
        } else {
            sum_bits += 14.0;
        }
    }
    double mean_bits = qcnt > 0u ? (sum_bits / (double)qcnt) : 12.0;
    free(qids);

    double complex_hits = 0.0;
    static const char *const k_hard_kw[] = {
        "architecture", "refactor", "prove",     "optimize",  "concurrent", "race",
        "deadlock",     "kernel",   "compiler",  "algorithm", "integrate",  "redesign",
        "security",     "crypt",    "assembly",  "simd",      "distributed","migrate",
        NULL,
    };
    for (size_t k = 0; k_hard_kw[k]; ++k)
        if (line_contains_ci(query, qlen, k_hard_kw[k]))
            complex_hits += 0.14;
    double len_term = (double)qcnt / 60.0;
    if (len_term > 0.35)
        len_term = 0.35;
    double surp_term = (mean_bits / 16.0) * 0.45;
    double complexity = len_term + surp_term + (complex_hits > 0.45 ? 0.45 : complex_hits);
    if (complexity > 1.0)
        complexity = 1.0;

    /* 2. Historical reasoning reuse lookup (check top semantic/hybrid hit + verified marker) */
    xksm_id reuse_id = 0;
    double reuse_cos = 0.0;
    int reuse_verified = 0;
    if (opts && opts->skip_recall) {
        if (opts->hint_reuse_id > 0) {
            char sk[64], sv[32];
            size_t svl = 0;
            snprintf(sk, sizeof sk, "opt:verified_sol:%lld", (long long)opts->hint_reuse_id);
            reuse_id = opts->hint_reuse_id;
            reuse_cos = opts->hint_reuse_cos;
            if (xksm_kv_get(db, sk, sv, sizeof(sv) - 1u, &svl) == XKSM_OK)
                reuse_verified = 1;
        }
    } else {
        xksm_hybrid_opts ho = {0};
        ho.ns = opts ? opts->ns : NULL;
        ho.limit = 5;
        xksm_hybrid_result hr = {0};
        if (xksm_semantic_recall(db, query, NULL, &ho, &hr) == XKSM_OK) {
            for (size_t i = 0; i < hr.count; ++i) {
                char sk[64], sv[32];
                size_t svl = 0;
                snprintf(sk, sizeof sk, "opt:verified_sol:%lld", (long long)hr.hits[i].id);
                int ver = (xksm_kv_get(db, sk, sv, sizeof(sv) - 1u, &svl) == XKSM_OK);
                double sc = hr.hits[i].vector_score > 0.0 ? hr.hits[i].vector_score
                                                          : (hr.hits[i].lexical_rank > 0 ? 0.65 : 0.0);
                if (ver && sc >= reuse_cos) {
                    reuse_id = hr.hits[i].id;
                    reuse_cos = sc;
                    reuse_verified = 1;
                } else if (!reuse_verified && sc > reuse_cos) {
                    reuse_id = hr.hits[i].id;
                    reuse_cos = sc;
                }
            }
            xksm_hybrid_free(&hr);
        } else {
            /* Fallback to lexical search when semantic model is not built yet */
            xksm_search_opts so = {0};
            so.ns = opts ? opts->ns : NULL;
            so.limit = 5;
            xksm_search_result sr = {0};
            if (xksm_search(db, query, &so, &sr) == XKSM_OK && sr.count > 0u) {
                for (size_t i = 0; i < sr.count; ++i) {
                    char sk[64], sv[32];
                    size_t svl = 0;
                    snprintf(sk, sizeof sk, "opt:verified_sol:%lld", (long long)sr.hits[i].id);
                    if (xksm_kv_get(db, sk, sv, sizeof(sv) - 1u, &svl) == XKSM_OK) {
                        reuse_id = sr.hits[i].id;
                        reuse_cos = 0.88;
                        reuse_verified = 1;
                        break;
                    }
                }
                xksm_search_free(&sr);
            }
        }
    }

    /* 3. Calibrated P_hat(success | q, b) for b in {512, 2048, 8192} */
    budget_hist bh;
    load_budget_hist(db, &bh);
    double prior[3] = {
        (double)bh.succ[0] / (double)bh.total[0],
        (double)bh.succ[1] / (double)bh.total[1],
        (double)bh.succ[2] / (double)bh.total[2],
    };
    double reuse_boost = reuse_verified ? 0.50 : (reuse_cos >= 0.78 ? 0.28 : 0.0);
    double p_stat[3];
    p_stat[0] = sigmoid_d(2.0 * (prior[0] - 0.5) + 3.2 * reuse_boost - 3.6 * complexity + 0.85);
    p_stat[1] = sigmoid_d(2.0 * (prior[1] - 0.5) + 1.8 * reuse_boost - 1.9 * complexity + 1.45);
    p_stat[2] = sigmoid_d(2.0 * (prior[2] - 0.5) + 0.8 * reuse_boost - 0.6 * complexity + 2.25);

    /* 4. Optional BF16 d1 GGUF decision classifier (zero F16C, AVX2+FMA3/SSE3) */
    int used_d1 = 0;
    const char *d1p = (opts && opts->d1_model && *opts->d1_model)
                          ? opts->d1_model
                          : ((opts && opts->no_env_d1) ? NULL : getenv("XKSM_D1_MODEL"));
    if (d1p && *d1p) {
        d1_model *dm = NULL;
        d1_tok *dt = NULL;
        if (d1_open(d1p, &dm) == 0 && d1_tok_open(dm, &dt) == 0) {
            static const char *const k_keys[3] = {"A", "B", "C"};
            static const char *const k_descs[3] = {
                "LOW (512 tokens): known procedure or directly reusable prior solution",
                "MEDIUM (2048 tokens): partial prior evidence, moderate multi-step synthesis",
                "HIGH (8192 tokens): novel or complex problem requiring deep reasoning",
            };
            float probs[3] = {0.33f, 0.34f, 0.33f};
            int nth = (opts && opts->d1_threads > 0) ? opts->d1_threads : 4;
            if (d1_decide_choice(dm, dt, query,
                                 "Classify minimum reasoning token budget tier for this task.",
                                 k_keys, k_descs, 3u, probs, nth) == 0) {
                /* Convert class distribution P(needs <= b) into cumulative success estimates */
                double d1_cum[3] = {
                    (double)probs[0],
                    (double)(probs[0] + probs[1]),
                    (double)(probs[0] + probs[1] + probs[2]),
                };
                for (int b = 0; b < 3; ++b)
                    p_stat[b] = 0.60 * d1_cum[b] + 0.40 * p_stat[b];
                used_d1 = 1;
            }
        }
        d1_tok_close(dt);
        d1_close(dm);
    }

    /* Enforce monotonicity: higher budget never lowers P(success) */
    if (p_stat[1] < p_stat[0])
        p_stat[1] = p_stat[0];
    if (p_stat[2] < p_stat[1])
        p_stat[2] = p_stat[1];

    /* 5. B*(q) = min_b { b : P_hat(success | q, b) >= tau } + retry escalation */
    xksm_budget_tier tier = XKSM_BUDGET_HIGH;
    if (p_stat[0] >= tau)
        tier = XKSM_BUDGET_LOW;
    else if (p_stat[1] >= tau)
        tier = XKSM_BUDGET_MEDIUM;

    int escalated = 0;
    if (retries > 0u && tier < XKSM_BUDGET_HIGH) {
        unsigned nt = (unsigned)tier + (retries > 2u ? 2u : retries);
        if (nt > 2u)
            nt = 2u;
        tier = (xksm_budget_tier)nt;
        escalated = 1;
    }

    static const uint32_t k_budgets[3] = {512u, 2048u, 8192u};
    out->tier = tier;
    out->token_budget = k_budgets[(unsigned)tier];
    out->p_success[0] = p_stat[0];
    out->p_success[1] = p_stat[1];
    out->p_success[2] = p_stat[2];
    out->complexity_score = complexity;
    out->mean_surprisal = mean_bits;
    out->reuse_mem_id = (reuse_verified || reuse_cos >= 0.78) ? reuse_id : 0;
    out->reuse_cos = reuse_cos;
    out->used_d1 = used_d1;
    out->escalated = escalated;
    snprintf(out->reason, sizeof out->reason,
             "B*(q)=%u (tau=%.2f, P=[%.2f,%.2f,%.2f], cmplx=%.2f%s%s%s)", out->token_budget, tau,
             p_stat[0], p_stat[1], p_stat[2], complexity, out->reuse_mem_id ? ", reuse" : "",
             used_d1 ? ", d1-bf16" : ", stat", escalated ? ", escalated" : "");

    art_telem_record_opt_budget(db->art, (uint32_t)tier, out->reuse_mem_id > 0 ? 1ull : 0ull);
    return XKSM_OK;
}

/* ---- 4. One-Shot PTECA Output-Stream Recurrence Analyzer -------------------------------- */

xksm_status xksm_analyze_recurrence(xksm *db, const char *stream_text, size_t len,
                                    const char *failed_attempt, int has_completion_evidence,
                                    int has_validated_recovery, xksm_recurrence_report *out)
{
    if (!db || !db->art || !out || (!stream_text && len > 0u))
        return XKSM_EINVAL;
    xksm_stream *s = NULL;
    xksm_status rc = xksm_stream_open(db, &s);
    if (rc != XKSM_OK)
        return rc;
    if (failed_attempt && *failed_attempt)
        xksm_stream_record_failed_attempt(s, failed_attempt, strlen(failed_attempt));
    if (len > 0u)
        rc = xksm_stream_feed(s, stream_text, len, NULL, NULL);
    if (rc == XKSM_OK)
        rc = xksm_stream_finish(s, NULL, NULL);
    xksm_stream_check_recurrence(s, has_completion_evidence, has_validated_recovery, out);
    xksm_stream_close(s);
    return rc;
}

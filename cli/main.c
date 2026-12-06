/* xksm: command-line front end to libxksm. */
#define _POSIX_C_SOURCE 200809L
#include "harness.h"
#include "xksm.h"
#include "../src/core/internal.h"
#include "../src/d1/d1_runner.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int usage(FILE *out, int code)
{
    fputs("usage: xksm init [store]                create or migrate a store\n"
          "       xksm info [store]                versions, record count, cache state\n"
          "       xksm import <store> <file>...    import the named text/Markdown files\n"
          "       xksm search [store] [--since T] [--before T] [--as-of T] <words>...   best 10 memories\n"
          "       xksm semantic [store]            build the semantic model and memory vectors\n"
          "       xksm port [store] <file>         record the semantic port in the store\n"
          "       xksm recall [store] [--since T] [--before T] [--as-of T] [--budget-ms N]\n"
          "                   [--recency-days D] <words>...\n"
          "       xksm ngram-recall [--mode bt|full] [--ns NS] [--session S] [--cwd D] [--limit K] <words>...\n"
          "lifecycle, temporal validity, consolidation & adaptive scheduler (Phases 7 & 12):\n"
          "       xksm supersede [store] <OLD_ID> [--effective T] <TEXT...>\n"
          "       xksm lineage [store] <ID>        validity window and supersession chain\n"
          "       xksm state [store] <ID> active|archived|expired\n"
          "       xksm consolidate [store] [--ns NS] [--min-cos F] [--expire-working-days D] [--apply]\n"
          "       xksm sched [store] [--calibrate] per-stage EWMA cost model and SIMD crossover\n"
          "       xksm lex-rebuild [store]         rebuild lex.inv inverted index and clear tail scan\n"
          "       xksm vec-quant [store]           rebuild rotated Q4 (64 B/vec) + 1-bit binary vector slabs\n"
          "backup, CNSA 2.0 encrypted backup/export, sync, diagnostics:\n"
          "       xksm backup [--to DIR] [--split-mb N] [--verify DIR] [--github [OWNER/REPO]]\n"
          "                   [--encrypt [--pq-pub F | --pq-key F | --key-file F | --passphrase-file F]]\n"
          "                   [--gen-pq-key PREFIX] [--gen-key FILE] [--schedule hourly|daily|weekly|off]\n"
          "       xksm restore <DIR | FILE | --github OWNER/REPO | --from-jsonl FILE> [--replace | --merge]\n"
          "       xksm merge <DIR | FILE | --github OWNER/REPO> [--pq-key F | --key-file F | --passphrase-file F]\n"
          "       xksm sync [--github OWNER/REPO] [--encrypt] [--pq-pub F | --pq-key F | --key-file F]\n"
          "       xksm export --format jsonl|md|tree|db [--to PATH] [--encrypt ...]\n"
          "       xksm export --decrypt --from FILE --to PATH [--pq-key F | --key-file F | --passphrase-file F]\n"
          "       xksm doctor                      check binary, store permissions, integrity, harnesses\n"
          "       xksm setup [claude|agy|omp|cursor|all]  wire installed agent harness configs\n"
          "agent harnesses (Claude Code, AGY, omp, Cursor; docs/AGENTS_INTEGRATION.md):\n"
          "       xksm hook [--harness H]          Claude Code / AGY / Cursor hook (stdin: hook JSON)\n"
          "       xksm stream [--harness H] [--session S] [--recurrence]  stream stdin tokens -> JSONL\n"
          "closed-loop token optimization, PTECA recurrence & ledger audit:\n"
          "       xksm compress [--query Q] [--ratio R] [--active-ctx C] [--json] [TEXT...]  U(t_i) compression\n"
          "       xksm condense [--tool T] [--exit-code N] [--no-store] [--json] < raw_out   observation masking\n"
          "       xksm budget [--tau F] [--retries N] [--d1-model PATH] [--json] <QUERY...>  B*(q) classifier\n"
          "       xksm recurrence [--completion] [--recovery] [--failed S] [--json] < stream   5-signal loop check\n"
          "       xksm ledger-check [FILE.jsonl|DIR]...  verify .ledger SHA-256 chain & prefix invariance\n"
          "       xksm turn --harness H --session S --role R [--cwd D] [--time-us T] < text\n"
          "       xksm context --harness H [--session S] [--cwd D] [--turn] [--k N] [--chars N]\n"
          "                    [--since T] [--before T] [--recency-days D] [--cross-harness off|project|all]\n"
          "       xksm explain [--harness H] [--session S] [--cwd D] [--turn] [--since T] [QUERY...]\n"
          "       xksm transcripts [--harness H] [FILE...]   backfill transcripts (Claude Code / AGY)\n"
          "       xksm sessions [HARNESS]          recorded sessions, most recent first\n"
          "       xksm forget HARNESS SESSION      delete every memory of a session\n"
          "       xksm pause HARNESS on|off        stop or resume logging\n"
          "       xksm mcp [--harness H]           MCP server over stdio\n"
          "       xksm mirror                      rewrite the session files under ~/XKS-memories\n"
          "       xksm verify                      recompute every SHA-256 and SHA3-512 hash\n"
          "       xksm version | --version | --help\n",
          out);
    return code;
}

static int ends_with(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}

static int looks_like_store_arg(const char *arg)
{
    if (!strcmp(arg, ":memory:") || ends_with(arg, ".art") || ends_with(arg, ".xksm"))
        return 1;
    struct stat sb;
    if (stat(arg, &sb) != 0)
        return 0;
    if (S_ISDIR(sb.st_mode)) {
        char probe[4200];
        int n = snprintf(probe, sizeof probe, "%s/super.0", arg);
        return n > 0 && (size_t)n < sizeof probe && stat(probe, &sb) == 0;
    }
    return S_ISREG(sb.st_mode);
}

static int file_exists_or_mem(const char *path)
{
    if (!strcmp(path, ":memory:"))
        return 1;
    struct stat sb;
    return stat(path, &sb) == 0;
}

static int open_or_report(const char *path, xksm **x)
{
    xksm_status s = xksm_open(path, x);
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: %s (status %d)\n", xksm_errmsg(*x), (int)s);
        xksm_close(*x);
        return 1;
    }
    return 0;
}

static int open_existing_or_report(const char *path, xksm **x)
{
    if (!file_exists_or_mem(path)) {
        fprintf(stderr, "xksm: store not found: %s\n", path);
        return 1;
    }
    return open_or_report(path, x);
}

static int cmd_semantic(xksm *x)
{
    xksm_semantic_report r;
    if (xksm_semantic_build(x, NULL, &r) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("semantic model: %zu memories (%zu embedded), %zu tokens, vocabulary %zu, %llu pairs, "
           "PPMI nnz %llu\n",
           r.memories, r.embedded, r.tokens, r.vocab, (unsigned long long)r.pairs,
           (unsigned long long)r.nnz);
    printf("svd on %s\n", r.gpu_used ? r.device : "CPU");
    printf("seconds: tokens %.3f  cooc %.3f  ppmi %.3f  svd %.3f  embed %.3f  store %.3f  total %.3f\n",
           r.t_tokens, r.t_cooc, r.t_ppmi, r.t_svd, r.t_embed, r.t_store, r.t_total);
    return 0;
}

/* recall = 1: the default setup (hybrid: BM25 + port-expanded vector scan, RRF) */
static int cmd_search(xksm *x, int nwords, char **words, int recall)
{
    char q[XKSM_MAX_QUERY + 1];
    size_t o = 0;
    int64_t after_us = 0, before_us = 0, as_of_us = 0;
    uint64_t budget_us = 0;
    double recency_days = 0.0;
    for (int i = 0; i < nwords; ++i) {
        if (!strcmp(words[i], "--since") && i + 1 < nwords) {
            if (!xksm_cli_parse_time_spec(words[++i], &after_us)) {
                fprintf(stderr, "xksm: invalid --since '%s'\n", words[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(words[i], "--before") && i + 1 < nwords) {
            if (!xksm_cli_parse_time_spec(words[++i], &before_us)) {
                fprintf(stderr, "xksm: invalid --before '%s'\n", words[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(words[i], "--as-of") && i + 1 < nwords) {
            if (!xksm_cli_parse_time_spec(words[++i], &as_of_us)) {
                fprintf(stderr, "xksm: invalid --as-of '%s'\n", words[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(words[i], "--budget-ms") && i + 1 < nwords) {
            double ms = strtod(words[++i], NULL);
            if (ms > 0.0)
                budget_us = (uint64_t)(ms * 1000.0);
            continue;
        }
        if (!strcmp(words[i], "--recency-days") && i + 1 < nwords) {
            recency_days = strtod(words[++i], NULL);
            continue;
        }
        size_t l = strlen(words[i]);
        if (o + l + 2 > sizeof q) {
            fprintf(stderr, "xksm: query longer than %d bytes\n", XKSM_MAX_QUERY);
            return 1;
        }
        if (o)
            q[o++] = (char)0x20;
        memcpy(q + o, words[i], l);
        o += l;
    }
    q[o] = 0;
    if (!o) {
        fprintf(stderr, "xksm: query is required\n");
        return 2;
    }
    if (recall || after_us || before_us || budget_us || recency_days > 0.0) {
        xksm_hybrid_opts ho = {0};
        ho.after_us = after_us;
        ho.before_us = before_us;
        ho.recency_half_life_days = recency_days;
        ho.as_of_us = as_of_us;
        ho.budget_us = budget_us;
        if (!recall)
            ho.w_lexical = 1.0;
        xksm_hybrid_result h;
        xksm_status st = recall ? xksm_semantic_recall(x, q, NULL, &ho, &h)
                                : xksm_hybrid_search(x, q, NULL, NULL, 0, &ho, &h);
        if (st != XKSM_OK) {
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
            return 1;
        }
        for (size_t i = 0; i < h.count; ++i) {
            xksm_memory m = {0};
            const char *snip = h.hits[i].snippet;
            if (!snip && xksm_memory_get(x, h.hits[i].id, &m) == XKSM_OK)
                snip = m.text;
            printf("%2zu. memory %lld  score %.4f  (lexical rank %zu, vector rank %zu)\n    %.200s\n",
                   i + 1, (long long)h.hits[i].id, h.hits[i].score, h.hits[i].lexical_rank,
                   h.hits[i].vector_rank, snip ? snip : "");
            xksm_memory_free(&m);
        }
        if (!h.count)
            printf("no matches\n");
        xksm_hybrid_free(&h);
        return 0;
    }
    xksm_search_opts so = {0};
    so.as_of_us = as_of_us;
    xksm_search_result r;
    xksm_status s = xksm_search(x, q, as_of_us ? &so : NULL, &r);
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    for (size_t i = 0; i < r.count; ++i) {
        xksm_memory m = {0};
        const char *snip = r.hits[i].snippet;
        if (!snip && xksm_memory_get(x, r.hits[i].id, &m) == XKSM_OK)
            snip = m.text;
        printf("%2zu. memory %lld  score %.3f\n    %.200s\n", i + 1, (long long)r.hits[i].id,
               r.hits[i].score, snip ? snip : "");
        xksm_memory_free(&m);
    }
    if (!r.count)
        printf("no matches\n");
    xksm_search_free(&r);
    return 0;
}

static const char *state_name(xksm_state st)
{
    switch (st) {
    case XKSM_STATE_ACTIVE:
        return "active";
    case XKSM_STATE_CONSOLIDATED:
        return "consolidated";
    case XKSM_STATE_SUPERSEDED:
        return "superseded";
    case XKSM_STATE_ARCHIVED:
        return "archived";
    case XKSM_STATE_EXPIRED:
        return "expired";
    default:
        return "unknown";
    }
}

static int cmd_supersede(xksm *x, int narg, char **args)
{
    if (narg < 2) {
        fprintf(stderr, "usage: xksm supersede [store] <OLD_ID> [--effective T] <TEXT...>\n");
        return 2;
    }
    xksm_id old_id = strtoll(args[0], NULL, 10);
    if (old_id <= 0) {
        fprintf(stderr, "xksm: invalid memory id '%s'\n", args[0]);
        return 2;
    }
    int64_t eff_us = 0;
    size_t cap = 4096, len = 0;
    char *txt = malloc(cap);
    if (!txt)
        return 1;
    txt[0] = 0;
    for (int i = 1; i < narg; ++i) {
        if (!strcmp(args[i], "--effective") && i + 1 < narg) {
            if (!xksm_cli_parse_time_spec(args[++i], &eff_us)) {
                fprintf(stderr, "xksm: invalid --effective '%s'\n", args[i]);
                free(txt);
                return 2;
            }
            continue;
        }
        size_t l = strlen(args[i]);
        while (len + l + 2 > cap) {
            cap *= 2;
            char *nt = realloc(txt, cap);
            if (!nt) {
                free(txt);
                return 1;
            }
            txt = nt;
        }
        if (len)
            txt[len++] = ' ';
        memcpy(txt + len, args[i], l);
        len += l;
        txt[len] = 0;
    }
    if (!len) {
        fprintf(stderr, "xksm: replacement text is required\n");
        free(txt);
        return 2;
    }
    xksm_memory_in in = {0};
    in.text = txt;
    in.text_len = len;
    xksm_id new_id = 0;
    xksm_status rc = xksm_memory_supersede(x, old_id, &in, eff_us, &new_id);
    free(txt);
    if (rc != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("superseded memory %lld -> %lld\n", (long long)old_id, (long long)new_id);
    return 0;
}

static int cmd_lineage(xksm *x, const char *id_s)
{
    xksm_id id = strtoll(id_s, NULL, 10);
    if (id <= 0) {
        fprintf(stderr, "xksm: invalid memory id '%s'\n", id_s);
        return 2;
    }
    xksm_memory m = {0};
    if (xksm_memory_get(x, id, &m) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    xksm_memory_lineage lin = {0};
    if (xksm_memory_lineage_get(x, id, &lin) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        xksm_memory_free(&m);
        return 1;
    }
    printf("memory %lld: ns=%s state=%s valid_from_us=%lld valid_until_us=%lld "
           "superseded_by=%lld consolidated_to=%lld\n",
           (long long)m.id, m.ns ? m.ns : "", state_name(m.state), (long long)lin.valid_from_us,
           (long long)lin.valid_until_us, (long long)lin.superseded_by,
           (long long)lin.consolidated_to);
    xksm_id *chain = NULL;
    size_t n = 0;
    if (xksm_memory_chain(x, id, &chain, &n) == XKSM_OK && n > 0) {
        printf("chain (%zu):", n);
        for (size_t i = 0; i < n; ++i)
            printf(" %s%lld", i ? "-> " : "", (long long)chain[i]);
        printf("\n");
        free(chain);
    }
    xksm_memory_free(&m);
    return 0;
}

static int cmd_state(xksm *x, const char *id_s, const char *st_s)
{
    xksm_id id = strtoll(id_s, NULL, 10);
    if (id <= 0) {
        fprintf(stderr, "xksm: invalid memory id '%s'\n", id_s);
        return 2;
    }
    xksm_state st;
    if (!strcmp(st_s, "active"))
        st = XKSM_STATE_ACTIVE;
    else if (!strcmp(st_s, "archived"))
        st = XKSM_STATE_ARCHIVED;
    else if (!strcmp(st_s, "expired"))
        st = XKSM_STATE_EXPIRED;
    else {
        fprintf(stderr, "xksm: state must be active, archived, or expired\n");
        return 2;
    }
    if (xksm_memory_set_state(x, id, st, 0) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("memory %lld -> %s\n", (long long)id, state_name(st));
    return 0;
}

static int cmd_consolidate(xksm *x, int narg, char **args)
{
    xksm_consolidate_opts co = {0};
    co.dry_run = 1; /* safe dry-run unless --apply is passed */
    for (int i = 0; i < narg; ++i) {
        if (!strcmp(args[i], "--ns") && i + 1 < narg)
            co.ns = args[++i];
        else if (!strcmp(args[i], "--min-cos") && i + 1 < narg)
            co.min_cos = strtof(args[++i], NULL);
        else if (!strcmp(args[i], "--min-age-days") && i + 1 < narg)
            co.min_age_days = strtod(args[++i], NULL);
        else if (!strcmp(args[i], "--expire-working-days") && i + 1 < narg)
            co.expire_working_days = strtod(args[++i], NULL);
        else if (!strcmp(args[i], "--max") && i + 1 < narg)
            co.max_candidates = (size_t)strtoull(args[++i], NULL, 10);
        else if (!strcmp(args[i], "--apply"))
            co.dry_run = 0;
        else {
            fprintf(stderr, "usage: xksm consolidate [store] [--ns NS] [--min-cos F] "
                            "[--min-age-days D] [--expire-working-days D] [--max N] [--apply]\n");
            return 2;
        }
    }
    xksm_consolidate_report rep = {0};
    if (xksm_consolidate_auto(x, &co, &rep) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("consolidate (%s): scanned %zu, clusters %zu, consolidated %zu, expired %zu (%.3fs)\n",
           co.dry_run ? "dry-run" : "applied", rep.scanned, rep.clusters, rep.consolidated,
           rep.expired, rep.seconds);
    return 0;
}

static int cmd_sched(xksm *x, int do_calibrate)
{
    xksm_sched_stats st = {0};
    xksm_status rc = do_calibrate ? xksm_sched_calibrate(x, &st) : xksm_sched_get_stats(x, &st);
    if (rc != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("scheduler (%s): crossover=%llu slots, threads=%u (recommended %u), lex_tail=%llu "
           "(rebuild_recommended=%d), cache_hit=%.1f%% (rec_pct=%d%%), last_query=%.1f us, "
           "last_plan=0x%02x\n",
           st.calibrated ? "calibrated" : "default",
           (unsigned long long)st.serial_vec_crossover_slots, st.configured_vec_threads,
           st.recommended_vec_threads, (unsigned long long)st.lex_tail_slots,
           st.recommend_lex_rebuild, st.cache_hit_rate * 100.0, st.recommended_cache_percent,
           st.last_query_us, st.last_plan_flags);
    printf("  %-14s %8s %8s %12s %12s %12s\n", "stage", "calls", "skips", "ewma_us", "last_us",
           "items");
    for (int i = 0; i < XKSM_STAGE_COUNT; ++i) {
        const xksm_stage_metrics *m = &st.stages[i];
        printf("  %-14s %8llu %8llu %12.1f %12.1f %12llu\n", m->name ? m->name : "?",
               (unsigned long long)m->calls, (unsigned long long)m->skips, m->ewma_us, m->last_us,
               (unsigned long long)m->items);
    }
    return 0;
}

static int cmd_import(xksm *x, int nfiles, char **files)
{
    xksm_import_opts o = {0};
    o.category = XKSM_CAT_PROJECT;
    int failed = 0;
    size_t added = 0, dups = 0, chunks = 0;
    for (int i = 0; i < nfiles; ++i) {
        xksm_import_result r;
        xksm_status s = xksm_import_file(x, files[i], &o, &r);
        if (s == XKSM_OK) {
            printf("%s: source %lld, %zu chunks, %zu new, %zu duplicate\n", files[i],
                   (long long)r.source_id, r.chunks, r.added, r.duplicates);
            added += r.added;
            dups += r.duplicates;
            chunks += r.chunks;
        } else if (s == XKSM_EXISTS) {
            printf("%s: already stored as source %lld\n", files[i], (long long)r.source_id);
        } else {
            fprintf(stderr, "%s\n", xksm_errmsg(x)); /* message names the file */
            failed = 1;
        }
    }
    printf("total: %zu chunks, %zu new memories, %zu duplicates\n", chunks, added, dups);
    return failed;
}

int main(int argc, char **argv)
{
    umask(077); /* stores, WAL files and index snapshots are private to the user */
    if (argc < 2)
        return usage(stderr, 2);

    const char *cmd = argv[1];
    if (argc == 2 && (!strcmp(cmd, "version") || !strcmp(cmd, "--version") || !strcmp(cmd, "-V"))) {
        int rt = 0, et = 0;
        xksm_auto_threads(&rt, &et);
        printf("xksm %s (artichoke-v1, zero-sqlite), schema %d, simd %s, auto-threads %d/%d (max %d)\n",
               xksm_version(), XKSM_SCHEMA_VERSION, xksm_simd_name(), rt, et, XKSM_THREADS_MAX);
        return 0;
    }
    if (argc == 2 && (!strcmp(cmd, "--help") || !strcmp(cmd, "-h") || !strcmp(cmd, "help")))
        return usage(stdout, 0);

    /* Agent-harness & store-operation commands */
    {
        const char *har = argc >= 4 && !strcmp(argv[2], "--harness") ? argv[3] : NULL;
        if (!strcmp(cmd, "hook"))
            return xksm_cli_hook(har);
        if (!strcmp(cmd, "stream"))
            return xksm_cli_stream(argc - 2, argv + 2);
        if (!strcmp(cmd, "mcp"))
            return xksm_cli_mcp(har);
        if (!strcmp(cmd, "turn"))
            return xksm_cli_turn(argc - 2, argv + 2);
        if (!strcmp(cmd, "context"))
            return xksm_cli_context(argc - 2, argv + 2);
        if (!strcmp(cmd, "explain"))
            return xksm_cli_explain(argc - 2, argv + 2);
        if (!strcmp(cmd, "transcripts"))
            return xksm_cli_transcripts(argc - 2, argv + 2);
        if (!strcmp(cmd, "verify") && argc == 2)
            return xksm_cli_verify();
        if (!strcmp(cmd, "mirror") && argc == 2)
            return xksm_cli_mirror();
        if (!strcmp(cmd, "sync-md") && argc == 2)
            return xksm_cli_sync_md();
        if (!strcmp(cmd, "login-build") || !strcmp(cmd, "rebuild-from-md"))
            return xksm_cli_login_build(argc - 2, argv + 2);
        if (!strcmp(cmd, "sessions"))
            return xksm_cli_sessions(argc >= 3 ? argv[2] : NULL);
        if (!strcmp(cmd, "forget") && argc == 4)
            return xksm_cli_forget(argv[2], argv[3]);
        if (!strcmp(cmd, "pause") && argc == 4)
            return xksm_cli_pause(argv[2], argv[3]);
        if (!strcmp(cmd, "backup"))
            return xksm_cli_backup(argc - 2, argv + 2);
        if (!strcmp(cmd, "restore"))
            return xksm_cli_restore(argc - 2, argv + 2);
        if (!strcmp(cmd, "merge"))
            return xksm_cli_merge(argc - 2, argv + 2);
        if (!strcmp(cmd, "sync"))
            return xksm_cli_sync(argc - 2, argv + 2);
        if (!strcmp(cmd, "export"))
            return xksm_cli_export(argc - 2, argv + 2);
        if (!strcmp(cmd, "doctor") && argc == 2)
            return xksm_cli_doctor();
        if (!strcmp(cmd, "setup"))
            return xksm_cli_setup(argc - 2, argv + 2);
    }

    char def_store[4096];
    xksm *x = NULL;

    if (!strcmp(cmd, "init") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 1)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_or_report(sp, &x))
            return 1;
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        xksm_engine_info ei;
        xksm_engine_stats(x, &ei);
        printf("store %s: engine %s, schema %d (library %s, simd %s), %lld memories, "
               "vectors %llu (%.2f MiB F16, quant %s), threads %d/%d, RAM buffer %.0f MiB (on-disk unlimited)\n",
               sp, ei.engine, xksm_schema_version(x), xksm_version(), ei.simd,
               (long long)ci.records, (unsigned long long)ei.vec_count,
               (double)ei.vec_slab_bytes / (1024.0 * 1024.0),
               xksm_vector_has_quant(x) ? "q4+bin" : "f16-only", xksm_get_threads(x),
               xksm_get_embed_threads(x), (double)ci.byte_limit / (1024.0 * 1024.0));
        xksm_close(x);
        return 0;
    }
    if (!strcmp(cmd, "info") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        xksm_engine_info ei;
        xksm_engine_stats(x, &ei);
        xksm_telemetry tm = {0};
        (void)xksm_telemetry_get(x, &tm);
        printf("store %s: engine %s, schema %d (library %s, simd %s), %lld memories, "
               "db_tokens %llu, vectors %llu (%.2f MiB F16, quant %s), "
               "vocab %llu (%llu uni + %llu bg, %llu tokens), "
               "ngrams F16 %.2f MiB (%llu/%llu buckets, %llu tokens, %s), "
               "lex %.2f MiB, disk %.2f MiB (unlimited), "
               "threads %d/%d, L3 buffer %.0f MiB, RAM buffer %.0f MiB\n",
               sp, ei.engine, xksm_schema_version(x), xksm_version(), ei.simd,
               (long long)ci.records, (unsigned long long)tm.db_tokens_total,
               (unsigned long long)ei.vec_count,
               (double)ei.vec_slab_bytes / (1024.0 * 1024.0),
               xksm_vector_has_quant(x) ? "q4+bin" : "f16-only", (unsigned long long)ei.vocab_words,
               (unsigned long long)tm.vocab_unigrams, (unsigned long long)tm.vocab_bigrams,
               (unsigned long long)tm.vocab_tokens_total,
               (double)tm.ngram_bytes / (1024.0 * 1024.0),
               (unsigned long long)tm.ngram_active_buckets, (unsigned long long)tm.ngram_buckets,
               (unsigned long long)tm.ngram_tokens_total,
               tm.ngram_in_ram ? "ram" : "disk", (double)ei.lex_bytes / (1024.0 * 1024.0),
               (double)ei.total_disk_bytes / (1024.0 * 1024.0), xksm_get_threads(x),
               xksm_get_embed_threads(x), (double)tm.l3_budget_bytes / (1024.0 * 1024.0),
               (double)ci.byte_limit / (1024.0 * 1024.0));
        xksm_close(x);
        return 0;
    }
    if (!strcmp(cmd, "semantic") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_semantic(x);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "port") && (argc == 3 || argc == 4)) {
        const char *sp = argc == 4 ? argv[2] : def_store;
        const char *pf = argc == 4 ? argv[3] : argv[2];
        if (argc == 3 && !xksm_cli_default_store(def_store, sizeof def_store, 1)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_or_report(sp, &x))
            return 1;
        int rc = xksm_semantic_port_set(x, pf) != XKSM_OK;
        if (rc)
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        else
            printf("port %s recorded in %s\n", pf, sp);
        xksm_close(x);
        return rc;
    }
    if ((!strcmp(cmd, "search") || !strcmp(cmd, "recall")) && argc >= 3) {
        int has_store = argc >= 4 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_search(x, argc - w_start, argv + w_start, !strcmp(cmd, "recall"));
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "supersede") && argc >= 4) {
        int has_store = argc >= 5 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_supersede(x, argc - w_start, argv + w_start);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "lineage") && (argc == 3 || argc == 4)) {
        int has_store = argc == 4 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        const char *id_s = has_store ? argv[3] : argv[2];
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_lineage(x, id_s);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "state") && (argc == 4 || argc == 5)) {
        int has_store = argc == 5 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_state(x, argv[w_start], argv[w_start + 1]);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "consolidate") && argc >= 2) {
        int has_store = argc >= 3 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_consolidate(x, argc - w_start, argv + w_start);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "sched") && argc >= 2) {
        int has_store = argc >= 3 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        int do_cal = 0;
        for (int i = w_start; i < argc; ++i) {
            if (!strcmp(argv[i], "--calibrate"))
                do_cal = 1;
            else {
                fprintf(stderr, "usage: xksm sched [store] [--calibrate]\n");
                return 2;
            }
        }
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_sched(x, do_cal);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "lex-rebuild") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        xksm_engine_info before_ei = {0}, after_ei = {0};
        xksm_engine_stats(x, &before_ei);
        int rc = xksm_lex_rebuild(x) != XKSM_OK;
        if (rc)
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        else {
            xksm_engine_stats(x, &after_ei);
            printf("lex.inv rebuilt: indexed %llu -> %llu slots, tail %llu -> %llu (%.2f MiB)\n",
                   (unsigned long long)before_ei.lex_indexed_slots,
                   (unsigned long long)after_ei.lex_indexed_slots,
                   (unsigned long long)before_ei.lex_tail_slots,
                   (unsigned long long)after_ei.lex_tail_slots,
                   (double)after_ei.lex_bytes / (1024.0 * 1024.0));
        }
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "vec-quant") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = xksm_vector_rebuild_quant(x) != XKSM_OK;
        if (rc)
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        else {
            xksm_engine_info ei = {0};
            xksm_engine_stats(x, &ei);
            printf("vectors quantized: %llu slots (Q4 64 B/vec + 1-bit binary 16 B/vec, ready=%s)\n",
                   (unsigned long long)ei.memories_slots,
                   xksm_vector_has_quant(x) ? "yes" : "no");
        }
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "ngram-recall"))
        return xksm_cli_ngram_recall(argc - 2, argv + 2);
    if (!strcmp(cmd, "compress"))
        return xksm_cli_compress(argc - 2, argv + 2);
    if (!strcmp(cmd, "condense"))
        return xksm_cli_condense(argc - 2, argv + 2);
    if (!strcmp(cmd, "budget"))
        return xksm_cli_budget(argc - 2, argv + 2);
    if (!strcmp(cmd, "recurrence"))
        return xksm_cli_recurrence(argc - 2, argv + 2);
    if (!strcmp(cmd, "ledger-check"))
        return xksm_cli_ledger_check(argc - 2, argv + 2);
    if (!strcmp(cmd, "serve")) {
        uint16_t port = 8765u;
        const char *store = NULL;
        for (int i = 2; i < argc; ++i) {
            if ((!strcmp(argv[i], "--http") || !strcmp(argv[i], "--port")) && i + 1 < argc) {
                const char *v = argv[++i];
                const char *colon = strrchr(v, ':');
                int p = atoi(colon ? colon + 1 : v);
                if (p > 0 && p <= 65535)
                    port = (uint16_t)p;
            } else if (argv[i][0] != '-') {
                store = argv[i];
            }
        }
        char def_p[4096];
        if (!store) {
            if (!xksm_cli_default_store(def_p, sizeof def_p, 0)) {
                fprintf(stderr, "xksm: cannot locate default store\n");
                return 1;
            }
            store = def_p;
        }
        if (open_or_report(store, &x))
            return 1;
        int rc = xksm_http_serve(x, port);
        xksm_close(x);
        return rc != 0 ? 1 : 0;
    }
    if (!strcmp(cmd, "d1-decide") && argc >= 5) {
        const char *mpath = argv[2], *state = argv[3], *q = argv[4];
        d1_model *dm = NULL;
        d1_tok *dt = NULL;
        if (d1_open(mpath, &dm) != 0 || d1_tok_open(dm, &dt) != 0) {
            fprintf(stderr, "xksm: cannot load BF16 d1 model %s\n", mpath);
            d1_tok_close(dt);
            d1_close(dm);
            return 1;
        }
        float py = 0.0f;
        int rc = d1_decide_noul(dm, dt, state, q, &py, 8);
        d1_tok_close(dt);
        d1_close(dm);
        if (rc != 0)
            return 1;
        printf("{\"type\":\"noul\",\"p_yes\":%.6f,\"decision\":\"%s\",\"simd\":\"%s\"}\n",
               py, py >= 0.5f ? "yes" : "no", d1_simd_name());
        return 0;
    }
    if (!strcmp(cmd, "d1-worker") && argc >= 3) {
        /* Background d1 decision worker (Phase 0.8 F2 + T3):
         *   1. Drains async per-hook correction queues (<harness>:d1_correct_q), writing
         *      model-free d1:corr:<id> weights into KV so query-time recall stays model-free.
         *   2. For substantive memories (p_yes >= 0.72), checks top older same-namespace
         *      candidates (cos >= 0.75) for direct temporal supersession/contradiction and
         *      marks superseded older memories via xksm_memory_set_state + lineage.idx
         *      (disable with --no-supersede; drain queues only with --queue-only). */
        const char *mpath = argv[2];
        const char *query = "architecture cache memory";
        int limit = 16;
        int queue_only = 0;
        int do_supersede = 1;
        const char *inst =
            "Is this text substantive technical explanation or knowledge worth recalling, "
            "rather than a raw compiler log, ls file listing, or tool status wrapper?";
        int pos = 0;
        for (int ai = 3; ai < argc; ++ai) {
            if (!strcmp(argv[ai], "--queue-only")) {
                queue_only = 1;
            } else if (!strcmp(argv[ai], "--no-supersede")) {
                do_supersede = 0;
            } else if (!strcmp(argv[ai], "--supersede")) {
                do_supersede = 1;
            } else {
                if (pos == 0) {
                    if (queue_only && argv[ai][0] >= '0' && argv[ai][0] <= '9')
                        limit = atoi(argv[ai]);
                    else
                        query = argv[ai];
                } else if (pos == 1) {
                    limit = atoi(argv[ai]);
                } else if (pos == 2) {
                    inst = argv[ai];
                }
                ++pos;
            }
        }
        if (limit < 1) limit = 1;
        if (limit > 64) limit = 64;
        char def_p[4096];
        if (!xksm_cli_default_store(def_p, sizeof def_p, 0) || open_or_report(def_p, &x))
            return 1;
        /* In --queue-only mode, check whether any queue key exists before loading the 3.4 GiB GGUF. */
        static const char *const q_harnesses[] = {"claude-code", "agy", "omp", "codex", "cursor"};
        if (queue_only) {
            int any_q = 0;
            for (size_t hi = 0; hi < sizeof q_harnesses / sizeof q_harnesses[0]; ++hi) {
                char qk[128];
                size_t got = 0;
                uint8_t probe[8];
                snprintf(qk, sizeof qk, "%s:d1_correct_q", q_harnesses[hi]);
                if (xksm_kv_get(x, qk, probe, sizeof probe, &got) == XKSM_OK && got > 0) {
                    any_q = 1;
                    break;
                }
            }
            if (!any_q) {
                printf("d1-worker: 0 queued items (fast idle exit)\n");
                xksm_close(x);
                return 0;
            }
        }
        d1_model *dm = NULL;
        d1_tok *dt = NULL;
        if (d1_open(mpath, &dm) != 0 || d1_tok_open(dm, &dt) != 0) {
            fprintf(stderr, "xksm: cannot load BF16 d1 model %s\n", mpath);
            d1_tok_close(dt);
            d1_close(dm);
            xksm_close(x);
            return 1;
        }
        size_t scored = 0, superseded = 0;
        const char *sup_inst =
            "Does the NEWER statement directly supersede, replace, or contradict the OLDER claim?";
        /* Helper macro for T3 temporal supersession check on one newly scored substantive memory */
#define D1_CHECK_SUPERSEDE(MEM_VAR, STATE_STR, PY_VAL)                                             \
    do {                                                                                           \
        if (do_supersede && (PY_VAL) >= 0.72f && (MEM_VAR).state == XKSM_STATE_ACTIVE &&           \
            (MEM_VAR).ns && *(MEM_VAR).ns) {                                                       \
            xksm_hybrid_opts sho = {0};                                                            \
            sho.ns = (MEM_VAR).ns;                                                                 \
            sho.limit = 4u;                                                                        \
            xksm_hybrid_result shr = {0};                                                          \
            if (xksm_semantic_recall(x, (STATE_STR), NULL, &sho, &shr) == XKSM_OK) {               \
                size_t checked_old = 0;                                                            \
                for (size_t sj = 0; sj < shr.count && checked_old < 2u; ++sj) {                    \
                    if (shr.hits[sj].id <= 0 || shr.hits[sj].id >= (MEM_VAR).id ||                 \
                        shr.hits[sj].vector_score < 0.75)                                          \
                        continue;                                                                  \
                    xksm_memory om;                                                                \
                    if (xksm_memory_get(x, shr.hits[sj].id, &om) != XKSM_OK)                       \
                        continue;                                                                  \
                    if (om.state == XKSM_STATE_ACTIVE) {                                           \
                        char cmp_st[1024];                                                         \
                        size_t ol = om.text_len < 420u ? om.text_len : 420u;                       \
                        size_t nl = (MEM_VAR).text_len < 420u ? (MEM_VAR).text_len : 420u;         \
                        snprintf(cmp_st, sizeof cmp_st, "OLDER: %.*s\nNEWER: %.*s", (int)ol,        \
                                 om.text, (int)nl, (MEM_VAR).text);                                \
                        float psup = 0.0f;                                                         \
                        if (d1_decide_noul(dm, dt, cmp_st, sup_inst, &psup, 8) == 0) {             \
                            char vk[48];                                                           \
                            float pval = 1.0f - psup;                                              \
                            snprintf(vk, sizeof vk, "d1:valid:%lld", (long long)om.id);            \
                            (void)xksm_kv_put(x, vk, &pval, sizeof pval);                          \
                            if (psup >= 0.82f) {                                                   \
                                int64_t eff = (MEM_VAR).event_us != XKSM_TIME_NONE                 \
                                                  ? (MEM_VAR).event_us                             \
                                                  : (MEM_VAR).created_us;                          \
                                if (xksm_memory_set_state(x, om.id, XKSM_STATE_SUPERSEDED, eff) == \
                                    XKSM_OK) {                                                     \
                                    art_lineage_rec lrec = {0};                                    \
                                    xksm_memory_lineage cur_l = {0};                               \
                                    if (xksm_memory_lineage_get(x, om.id, &cur_l) == XKSM_OK) {    \
                                        lrec.valid_from_us = cur_l.valid_from_us;                  \
                                        lrec.consolidated_to = cur_l.consolidated_to;              \
                                    }                                                              \
                                    lrec.valid_until_us = eff;                                     \
                                    lrec.superseded_by = (MEM_VAR).id;                             \
                                    (void)art_lineage_set(x->art, om.id, &lrec);                   \
                                    printf("d1-worker [T3] superseded id=%lld -> %lld "            \
                                           "(p_sup=%.4f)\n",                                       \
                                           (long long)om.id, (long long)(MEM_VAR).id, psup);       \
                                    ++superseded;                                                  \
                                }                                                                  \
                            }                                                                      \
                            ++checked_old;                                                         \
                        }                                                                          \
                    }                                                                              \
                    xksm_memory_free(&om);                                                         \
                }                                                                                  \
                xksm_hybrid_free(&shr);                                                            \
            }                                                                                      \
        }                                                                                          \
    } while (0)

        /* Phase 0.8 F2: drain async per-hook correction queues (<harness>:d1_correct_q) first */
        {
            typedef struct d1_corr_item {
                int64_t mem_id;
                char query[192];
            } d1_corr_item;
            d1_corr_item qbuf[64];
            for (size_t hi = 0; hi < sizeof q_harnesses / sizeof q_harnesses[0] && scored < (size_t)limit;
                 ++hi) {
                char qk[128];
                snprintf(qk, sizeof qk, "%s:d1_correct_q", q_harnesses[hi]);
                size_t got = 0;
                if (xksm_kv_get(x, qk, qbuf, sizeof qbuf, &got) != XKSM_OK || got < sizeof qbuf[0] ||
                    got > sizeof qbuf)
                    continue;
                size_t qn = got / sizeof qbuf[0], qi = 0;
                for (; qi < qn && scored < (size_t)limit; ++qi) {
                    xksm_memory m;
                    if (xksm_memory_get(x, qbuf[qi].mem_id, &m) != XKSM_OK)
                        continue;
                    char state[1024];
                    size_t sl = m.text_len < sizeof state - 1u ? m.text_len : sizeof state - 1u;
                    memcpy(state, m.text, sl);
                    state[sl] = '\0';
                    float py = 0.5f;
                    if (d1_decide_noul(dm, dt, state, inst, &py, 8) == 0) {
                        char ck[48];
                        snprintf(ck, sizeof ck, "d1:corr:%lld", (long long)m.id);
                        (void)xksm_kv_put(x, ck, &py, sizeof py);
                        printf("d1-worker [queue:%s] id=%lld p_yes=%.4f\n", q_harnesses[hi],
                               (long long)m.id, py);
                        ++scored;
                        D1_CHECK_SUPERSEDE(m, state, py);
                    }
                    xksm_memory_free(&m);
                }
                if (qi >= qn)
                    (void)xksm_kv_delete(x, qk);
                else if (qi > 0)
                    (void)xksm_kv_put(x, qk, qbuf + qi, (qn - qi) * sizeof qbuf[0]);
            }
        }
        xksm_hybrid_opts ho = {0};
        ho.limit = (size_t)limit;
        xksm_hybrid_result hr = {0};
        if (!queue_only && scored < (size_t)limit &&
            xksm_semantic_recall(x, query, NULL, &ho, &hr) == XKSM_OK) {
            for (size_t i = 0; i < hr.count && scored < (size_t)limit; ++i) {
                xksm_memory m;
                if (xksm_memory_get(x, hr.hits[i].id, &m) != XKSM_OK)
                    continue;
                char state[1024];
                size_t sl = m.text_len < sizeof state - 1u ? m.text_len : sizeof state - 1u;
                memcpy(state, m.text, sl);
                state[sl] = '\0';
                float py = 0.5f;
                if (d1_decide_noul(dm, dt, state, inst, &py, 8) == 0) {
                    char ck[48];
                    snprintf(ck, sizeof ck, "d1:corr:%lld", (long long)m.id);
                    (void)xksm_kv_put(x, ck, &py, sizeof py);
                    printf("d1-worker id=%lld p_yes=%.4f\n", (long long)m.id, py);
                    ++scored;
                    D1_CHECK_SUPERSEDE(m, state, py);
                }
                xksm_memory_free(&m);
            }
            xksm_hybrid_free(&hr);
        }
#undef D1_CHECK_SUPERSEDE
        printf("d1-worker: scored %zu memories, superseded %zu (simd=%s)\n", scored, superseded,
               d1_simd_name());
        d1_tok_close(dt);
        d1_close(dm);
        xksm_close(x);
        return 0;
    }
    if (!strcmp(cmd, "import") && argc >= 4) {
        if (open_or_report(argv[2], &x))
            return 1;
        int rc = cmd_import(x, argc - 3, argv + 3);
        xksm_close(x);
        return rc;
    }
    return usage(stderr, 2);
}

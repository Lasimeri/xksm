/* test_pteca.c: End-to-end verification of PTECA multi-order F16 n-grams (bi/tri/quad),
 * dynamic variable-length Infini-gram suffix array (infini.idx), structured MCP recall
 * (mode: ngram_bt & ngram_full), generation-stage PostGen per-token enhancement, and
 * telemetry.bin v3 counters (injected vs recalled per-token embeddings). */
#define _POSIX_C_SOURCE 200809L

#include "artichoke.h"
#include "xksm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int fail(const char *msg)
{
    fprintf(stderr, "FAIL test_pteca: %s\n", msg);
    return 1;
}

static int run_cmd_capture(const char *cmd, const char *stdin_data, char *out, size_t out_cap)
{
    char in_path[512], out_path[512], full[2048];
    snprintf(in_path, sizeof in_path, "/tmp/xksm_pteca_in_%d.tmp", (int)getpid());
    snprintf(out_path, sizeof out_path, "/tmp/xksm_pteca_out_%d.tmp", (int)getpid());
    FILE *fi = fopen(in_path, "wb");
    if (!fi)
        return -1;
    if (stdin_data)
        fwrite(stdin_data, 1, strlen(stdin_data), fi);
    fclose(fi);
    snprintf(full, sizeof full, "%s < '%s' > '%s' 2>&1", cmd, in_path, out_path);
    int rc = system(full);
    FILE *fo = fopen(out_path, "rb");
    size_t n = 0;
    if (fo) {
        n = fread(out, 1, out_cap - 1u, fo);
        fclose(fo);
    }
    out[n] = 0;
    unlink(in_path);
    unlink(out_path);
    if (rc == -1)
        return -1;
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

static int rm_rf_cmd(const char *dir)
{
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    return system(cmd);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: test_pteca <xksm_bin> <work_dir>\n");
        return 2;
    }
    const char *xksm_bin = argv[1];
    const char *work_dir = argv[2];
    (void)rm_rf_cmd(work_dir);
    if (mkdir(work_dir, 0700) != 0)
        return fail("mkdir work_dir");

    char store_path[1024];
    snprintf(store_path, sizeof store_path, "%s/pteca.art", work_dir);

    xksm *x = NULL;
    if (xksm_open(store_path, &x) != XKSM_OK)
        return fail("xksm_open");

    static const char *const corpus[] = {
        "Implement a persistent distributed state machine scheduler architecture design for artichoke.",
        "The persistent distributed state machine scheduler architecture design uses mvcc commits.",
        "Orthogonal rotated four bit quantization kernel with hamming prefilter fits inside l3 cache.",
        "Orthogonal rotated four bit quantization kernel preserves cosine similarity across vectors.",
        "Dynamic variable length infinigram suffix array lookup runs in logarithmic time per token.",
        "Dynamic variable length infinigram suffix array matches arbitrary long recurring sequences.",
        "Central nervous system neuropharmacology receptor binding kinetics and synaptic plasticity.",
        "Central nervous system pathways modulate attention heads during structured recall passes.",
        "Rust terminal interface monitors live hook payloads and per token embedding telemetry.",
        "Rust terminal interface enforces zero dead code and zero conflicting keybinds across tabs.",
        "ChaCha20 Poly1305 authenticated encryption paired with ML KEM 1024 post quantum key wrap.",
        "ChaCha20 Poly1305 stream cipher runs on x86_64 avx2 lanes without external libraries.",
        "Per token contextual augmentation fuses bigram trigram quadgram and infinigram evidence.",
        "Per token contextual augmentation operates across prefill reasoning and output stages.",
        "Plain text markdown files under XKS memories synchronize crash safely with atomic rename.",
        "Plain text markdown mirror never feeds recall directly because database slabs serve queries.",
        "Okapi BM25 inverted index combines with rotated vector search via reciprocal rank fusion.",
        "Over tokenized transformer multi order lookup enriches every token before attention begins.",
        "Forward looking active retrieval inspects generated reasoning tokens for next turn grounding.",
        "Real time information needs detection prioritizes rare technical identifiers in agent turns.",
    };
    const size_t n_corp = sizeof corpus / sizeof corpus[0];
    xksm_id ids[32] = {0};
    for (size_t i = 0; i < n_corp; ++i) {
        xksm_memory_in in = {0};
        in.ns = "omp";
        in.category = XKSM_CAT_SEMANTIC;
        in.text = corpus[i];
        in.text_len = strlen(corpus[i]);
        in.event_us = 1796400000000000ll + (int64_t)i * 1000000ll;
        xksm_status st = xksm_memory_add(x, &in, &ids[i]);
        if (st != XKSM_OK && st != XKSM_EXISTS)
            return fail("xksm_memory_add");
    }

    xksm_semantic_opts so = {0};
    so.dim = 16;
    so.min_count = 1;
    xksm_semantic_report rep = {0};
    if (xksm_semantic_build(x, &so, &rep) != XKSM_OK)
        return fail("xksm_semantic_build");

    /* 1. Verify mgrams.f16 (bi/tri/quad F16) and infini.idx populated */
    xksm_telemetry tm = {0};
    if (xksm_telemetry_get(x, &tm) != XKSM_OK)
        return fail("xksm_telemetry_get");
    if (tm.mgram_bigrams == 0 || tm.mgram_trigrams == 0 || tm.mgram_quadgrams == 0) {
        fprintf(stderr, "mgram counts: bi=%llu tri=%llu quad=%llu\n",
                (unsigned long long)tm.mgram_bigrams, (unsigned long long)tm.mgram_trigrams,
                (unsigned long long)tm.mgram_quadgrams);
        return fail("mgrams.f16 missing bi/tri/quad entries");
    }
    if (tm.ngram_precision_bits != 16u || tm.mgram_bytes == 0)
        return fail("mgrams precision != 16 or mgram_bytes == 0");
    if (tm.infini_tokens_indexed == 0 || tm.infini_docs_indexed != n_corp || tm.infini_bytes == 0) {
        fprintf(stderr, "infini: toks=%llu docs=%llu bytes=%llu\n",
                (unsigned long long)tm.infini_tokens_indexed,
                (unsigned long long)tm.infini_docs_indexed, (unsigned long long)tm.infini_bytes);
        return fail("infini.idx not built");
    }

    /* 2. Verify structured recall mode XKSM_NGRAM_MODE_BT (bigrams + trigrams ONLY) */
    xksm_ngram_opts no_bt = {0};
    no_bt.mode = XKSM_NGRAM_MODE_BT;
    no_bt.ns = "omp";
    no_bt.limit = 5;
    xksm_ngram_result res_bt = {0};
    if (xksm_ngram_recall(x, "persistent distributed state machine scheduler architecture design",
                          &no_bt, &res_bt) != XKSM_OK)
        return fail("xksm_ngram_recall BT");
    if (res_bt.count == 0)
        return fail("BT recall returned 0 hits");
    if (res_bt.hits[0].id != ids[0] && res_bt.hits[0].id != ids[1])
        return fail("BT recall top hit mismatch");
    if (res_bt.hits[0].quad_hits != 0 || res_bt.hits[0].infini_hits != 0 ||
        res_bt.hits[0].infini_max_len > 3u)
        return fail("BT mode leaked quad or infini hits");
    if (res_bt.hits[0].bi_hits == 0 || res_bt.hits[0].tri_hits == 0)
        return fail("BT mode missing bigram or trigram hits");
    xksm_ngram_free(&res_bt);

    /* 3. Verify structured recall mode XKSM_NGRAM_MODE_FULL (bi + tri + quad + dynamic Infini-gram) */
    xksm_ngram_opts no_full = {0};
    no_full.mode = XKSM_NGRAM_MODE_FULL;
    no_full.ns = "omp";
    no_full.limit = 5;
    xksm_ngram_result res_full = {0};
    if (xksm_ngram_recall(x, "persistent distributed state machine scheduler architecture design",
                          &no_full, &res_full) != XKSM_OK)
        return fail("xksm_ngram_recall FULL");
    if (res_full.count == 0)
        return fail("FULL recall returned 0 hits");
    if (res_full.hits[0].id != ids[0] && res_full.hits[0].id != ids[1])
        return fail("FULL recall top hit mismatch");
    if (res_full.hits[0].quad_hits == 0 || res_full.hits[0].infini_hits == 0)
        return fail("FULL mode missing quad or infini hits");
    if (res_full.max_infini_len < 6u || res_full.hits[0].infini_max_len < 6u) {
        fprintf(stderr, "expected dynamic infini_max_len >= 6, got %u\n", res_full.max_infini_len);
        return fail("dynamic infini-gram did not match >= 6-token sequence");
    }
    if (res_full.per_tok_embeds_recalled == 0)
        return fail("FULL mode per_tok_embeds_recalled == 0");
    xksm_ngram_free(&res_full);

    /* Close handle before spawning CLI subprocess tests on same store */
    xksm_close(x);
    x = NULL;

    /* 4. Verify CLI `xksm ngram-recall --mode bt` and `--mode full` + MCP `recall` modes + PostGen hook */
    char cmd[2048];
    char out[16384];
    snprintf(cmd, sizeof cmd,
             "XKSM_STORE='%s' XKSM_HOME='%s' '%s' ngram-recall --mode bt --ns omp "
             "'orthogonal rotated four bit quantization kernel'",
             store_path, work_dir, xksm_bin);
    if (run_cmd_capture(cmd, NULL, out, sizeof out) != 0 ||
        strstr(out, "mode=ngram_bt") == NULL || strstr(out, "quantization kernel") == NULL) {
        fprintf(stderr, "CLI bt output:\n%s\n", out);
        return fail("CLI xksm ngram-recall --mode bt failed");
    }

    snprintf(cmd, sizeof cmd,
             "XKSM_STORE='%s' XKSM_HOME='%s' '%s' ngram-recall --mode full --ns omp "
             "'dynamic variable length infinigram suffix array'",
             store_path, work_dir, xksm_bin);
    if (run_cmd_capture(cmd, NULL, out, sizeof out) != 0 ||
        strstr(out, "mode=ngram_full") == NULL || strstr(out, "max_k=6") == NULL) {
        fprintf(stderr, "CLI full output:\n%s\n", out);
        return fail("CLI xksm ngram-recall --mode full failed");
    }

    /* 5. Verify MCP JSON-RPC tools/list + recall mode=ngram_bt + recall mode=ngram_full */
    const char *mcp_req =
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}\n"
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"recall\","
        "\"arguments\":{\"query\":\"persistent distributed state machine scheduler\",\"mode\":\"ngram_bt\",\"limit\":3}}}\n"
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"recall\","
        "\"arguments\":{\"query\":\"persistent distributed state machine scheduler architecture design\",\"mode\":\"ngram_full\",\"limit\":3}}}\n";
    snprintf(cmd, sizeof cmd, "XKSM_STORE='%s' XKSM_HOME='%s' '%s' mcp --harness omp", store_path,
             work_dir, xksm_bin);
    if (run_cmd_capture(cmd, mcp_req, out, sizeof out) != 0)
        return fail("MCP invocation failed");
    if (strstr(out, "ngram_bt") == NULL || strstr(out, "ngram_full") == NULL ||
        strstr(out, "bi+tri only") == NULL || strstr(out, "bi+tri+quad+infini") == NULL) {
        fprintf(stderr, "MCP output:\n%s\n", out);
        return fail("MCP recall ngram_bt / ngram_full verification failed");
    }

    /* 6. Verify KV-cache-safe append-only delta augmentation (Turn 1 emits canonical delta,
     * Turn 2 skips already-cached IDs without prefix invalidation, PreCompact resets ledger) */
    const char *preturn_json =
        "{\"hook_event_name\":\"PreTurn\",\"session_id\":\"kv-sess-1\",\"cwd\":\"/tmp\","
        "\"prompt\":\"persistent distributed state machine scheduler architecture design\"}";
    snprintf(cmd, sizeof cmd,
             "XKSM_STORE='%s' XKSM_HOME='%s' XKSM_INJECT_COOLDOWN=8 XKSM_TURN_MIN_COS=0.10 "
             "XKSM_TURN_MIN_BM25=0.0 '%s' hook --harness omp",
             store_path, work_dir, xksm_bin);
    if (run_cmd_capture(cmd, preturn_json, out, sizeof out) != 0 ||
        strstr(out, "append-only-delta") == NULL) {
        fprintf(stderr, "Turn 1 PreTurn output:\n%s\n", out);
        return fail("Turn 1 PreTurn missing kv-cache=\"append-only-delta\"");
    }
    /* Turn 2 with same query: already-cached IDs skipped (KV-cache delta skip, zero bloat) */
    if (run_cmd_capture(cmd, preturn_json, out, sizeof out) != 0)
        return fail("Turn 2 PreTurn failed");
    /* PreCompact clears session KV ledger so post-compaction re-hydrates cleanly */
    const char *compact_json =
        "{\"hook_event_name\":\"PreCompact\",\"session_id\":\"kv-sess-1\",\"cwd\":\"/tmp\"}";
    if (run_cmd_capture(cmd, compact_json, out, sizeof out) != 0)
        return fail("PreCompact hook failed");
    if (run_cmd_capture(cmd, preturn_json, out, sizeof out) != 0 ||
        strstr(out, "append-only-delta") == NULL) {
        fprintf(stderr, "Post-compact PreTurn output:\n%s\n", out);
        return fail("Post-compact PreTurn did not re-hydrate delta");
    }

    /* 7. Verify generation-stage PostGen hook + telemetry v3 counters (injected vs recalled per-token embeds) */
    const char *postgen_json =
        "{\"hook_event_name\":\"PostGen\",\"session_id\":\"pteca-s1\",\"cwd\":\"/tmp\","
        "\"generated_text\":\"persistent distributed state machine scheduler architecture design "
        "uses orthogonal rotated four bit quantization kernel\"}";
    snprintf(cmd, sizeof cmd, "XKSM_STORE='%s' XKSM_HOME='%s' '%s' hook --harness omp", store_path,
             work_dir, xksm_bin);
    if (run_cmd_capture(cmd, postgen_json, out, sizeof out) != 0)
        return fail("PostGen hook failed");

    if (xksm_open(store_path, &x) != XKSM_OK)
        return fail("reopen store after hooks");
    memset(&tm, 0, sizeof tm);
    if (xksm_telemetry_get(x, &tm) != XKSM_OK)
        return fail("telemetry after PostGen");
    if (tm.pteca_tokens_generated == 0 || tm.pteca_per_tok_embeds_injected == 0 ||
        tm.pteca_per_tok_embeds_recalled == 0 || tm.infini_max_match_len < 6u ||
        tm.pteca_kv_prefix_preserved == 0 || tm.pteca_kv_delta_skips == 0) {
        fprintf(stderr,
                "telemetry: gen_tok=%llu inj_emb=%llu rec_emb=%llu max_k=%llu kv_pres=%llu kv_skip=%llu\n",
                (unsigned long long)tm.pteca_tokens_generated,
                (unsigned long long)tm.pteca_per_tok_embeds_injected,
                (unsigned long long)tm.pteca_per_tok_embeds_recalled,
                (unsigned long long)tm.infini_max_match_len,
                (unsigned long long)tm.pteca_kv_prefix_preserved,
                (unsigned long long)tm.pteca_kv_delta_skips);
        return fail("telemetry v3 PTECA / KV-cache counters not incremented");
    }

    xksm_hook_event hevs[16];
    size_t n_hevs = 0;
    if (xksm_hook_events_read(x, hevs, 16, &n_hevs) != XKSM_OK || n_hevs == 0)
        return fail("hook ring empty after PostGen");
    int found_postgen = 0;
    for (size_t i = 0; i < n_hevs; ++i) {
        if (strcmp(hevs[i].event, "PostGen") == 0 && hevs[i].per_tok_injected > 0 &&
            hevs[i].per_tok_recalled > 0 && hevs[i].infini_hits > 0) {
            found_postgen = 1;
            break;
        }
    }
    if (!found_postgen)
        return fail("PostGen event missing per-token telemetry in hook ring");

    xksm_close(x);
    (void)rm_rf_cmd(work_dir);
    printf("PASS test_pteca: mgrams(bi=%llu tri=%llu quad=%llu F16) infini(tok=%llu max_k=%llu) "
           "pteca(gen=%llu inj_emb=%llu rec_emb=%llu kv_pres=%llu kv_skip=%llu) mcp(ngram_bt+ngram_full) PostGen=OK\n",
           (unsigned long long)tm.mgram_bigrams, (unsigned long long)tm.mgram_trigrams,
           (unsigned long long)tm.mgram_quadgrams, (unsigned long long)tm.infini_tokens_indexed,
           (unsigned long long)tm.infini_max_match_len,
           (unsigned long long)tm.pteca_tokens_generated,
           (unsigned long long)tm.pteca_per_tok_embeds_injected,
           (unsigned long long)tm.pteca_per_tok_embeds_recalled,
           (unsigned long long)tm.pteca_kv_prefix_preserved,
           (unsigned long long)tm.pteca_kv_delta_skips);
    return 0;
}

/* test_optimizer.c: ground-truth tests for the Closed-Loop Input/Output Token Optimizer
 * and 5-Signal PTECA Observable Output-Stream Recurrence & Loop Detection Engine. */
#define _POSIX_C_SOURCE 200809L
#include "xksm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        ++g_checks;                                                                               \
        if (!(cond)) {                                                                            \
            ++g_fails;                                                                            \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                     \
        }                                                                                         \
    } while (0)

static void rm_tree(const char *dir)
{
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    (void)system(cmd);
}

static void add_mem(xksm *x, const char *ns, const char *txt, xksm_id *out_id)
{
    xksm_memory_in in = {0};
    in.ns = ns;
    in.text = txt;
    in.text_len = strlen(txt);
    xksm_id id = 0;
    xksm_status st = xksm_memory_add(x, &in, &id);
    CHECK(st == XKSM_OK && id > 0, "xksm_memory_add succeeded");
    if (out_id)
        *out_id = id;
}

int main(int argc, char **argv)
{
    const char *store_path = (argc >= 2) ? argv[1] : "/tmp/xksm_test_optimizer.art";
    rm_tree(store_path);

    xksm *x = NULL;
    CHECK(xksm_open(store_path, &x) == XKSM_OK && x != NULL, "open fresh optimizer store");
    if (!x)
        return 1;

    /* Seed corpus for infini.idx, semantic vectors, prefetch, and verified prior-solution reuse */
    xksm_id sol_id = 0, mem_a = 0, mem_b = 0;
    add_mem(x, "solutions",
            "Verified fix for undefined reference to art_init in src/engine.c:184: link libxksm.a "
            "after object files in CMakeLists.txt and ensure artichoke_store.c is listed.",
            &sol_id);
    add_mem(x, "notes",
            "quartz harbor protocol keeps the ledger frozen across requests without breaking KV "
            "prefix stability or mutating prior prompt bytes.",
            &mem_a);
    add_mem(x, "notes",
            "crimson turbine scheduler adapts vector scan worker count based on EWMA latency "
            "and measured crossover slots.",
            &mem_b);
    add_mem(x, "notes",
            "observation masking stores raw compiler output losslessly in Artichoke while "
            "sending only compact error digests across the cloud API boundary.",
            NULL);
    add_mem(x, "notes",
            "art_init and libxksm linker order in CMakeLists.txt must link artichoke_store.c "
            "after object files to avoid undefined reference errors.",
            NULL);
    add_mem(x, "notes",
            "quartz harbor protocol and crimson turbine scheduler both preserve KV cache "
            "prefix stability during streaming retrieval and worker adaptation.",
            NULL);
    add_mem(x, "notes",
            "demand paged semantic prefetch loads high utility memories into local RAM "
            "without consuming cloud API tokens until boundary promotion.",
            NULL);
    add_mem(x, "notes",
            "infini gram suffix array index supports exact multi order n-gram probabilities "
            "and lossless observation recovery through Artichoke handles.",
            NULL);

    xksm_semantic_opts so = {0};
    so.dim = 16u;
    so.min_count = 1u;
    xksm_semantic_report sr = {0};
    CHECK(xksm_semantic_build(x, &so, &sr) == XKSM_OK, "build semantic + infini.idx");

    /* ==== 1. Statistical Query-Conditioned Prompt Compression (LLMLingua-2 style) ============ */
    {
        const char *active =
            "The build log reported progress across twenty modules and routine status updates "
            "repeated across many turns without changing the compilation flags.";
        char candidate[4096];
        snprintf(candidate, sizeof candidate,
                 "%s %s %s "
                 "CRITICAL: do NOT delete or never drop safety constraint port 4096 at "
                 "src/engine.c:184 with undefined reference to art_init must remain intact. "
                 "%s %s",
                 active, active, active, active, active);

        xksm_compress_opts co = {0};
        co.target_ratio = 0.35;
        co.active_ctx = active;
        co.active_ctx_len = strlen(active);
        xksm_compress_result cr = {0};
        CHECK(xksm_compress_context(x, "undefined reference art_init src/engine.c:184", candidate,
                                    strlen(candidate), &co, &cr) == XKSM_OK,
              "xksm_compress_context returns OK");
        CHECK(cr.orig_tokens >= 60u, "candidate has >= 60 tokens");
        CHECK(cr.kept_tokens < cr.orig_tokens, "compression dropped redundant tokens");
        CHECK(cr.compression_ratio >= 1.8, "compression ratio >= 1.8x on redundant context");
        CHECK(cr.protected_tokens >= 4u, "protected critical constraints/negations/numbers/paths");
        CHECK(cr.text && strstr(cr.text, "NOT") != NULL, "hard protection preserved negation NOT");
        CHECK(cr.text && strstr(cr.text, "never") != NULL, "hard protection preserved never");
        CHECK(cr.text && strstr(cr.text, "4096") != NULL, "hard protection preserved number 4096");
        CHECK(cr.text && strstr(cr.text, "src/engine.c:184") != NULL,
              "hard protection preserved file:line path");
        CHECK(cr.text && strstr(cr.text, "art_init") != NULL,
              "query-relevant identifier art_init retained");
        xksm_compress_free(&cr);
    }

    /* ==== 2. Tool-Output Observation Masking (JetBrains / ACON) ============================== */
    {
        /* Build a realistic ~8,000-token compiler output with repeated progress + unique errors */
        size_t cap = 128u * 1024u, len = 0;
        char *big = malloc(cap);
        CHECK(big != NULL, "alloc synthetic 8k-token compiler log");
        if (big) {
            for (int i = 0; i < 420 && len + 256 < cap; ++i) {
                len += (size_t)snprintf(
                    big + len, cap - len,
                    "[%3d/420] Building C object CMakeFiles/xksm.dir/src/mod_%03d.c.o "
                    "-O3 -DNDEBUG -std=c17 -Wall -Wextra -Werror\n",
                    i + 1, i + 1);
            }
            len += (size_t)snprintf(
                big + len, cap - len,
                "src/engine.c:184:12: error: undefined reference to art_init\n"
                "src/engine.c:184:12: error: undefined reference to art_init\n"
                "src/cache.c:42:5: warning: unused variable tmp_slot\n"
                "src/engine.c:219:9: error: incompatible pointer type in art_open\n"
                "src/opt.c:91:3: error: missing return statement in non-void function\n"
                "ninja: build stopped: subcommand failed.");

            xksm_condense_opts oo = {0};
            oo.tool_name = "Build";
            oo.exit_code = 2;
            oo.store_full = 1;
            xksm_condense_result orr = {0};
            CHECK(xksm_condense_observation(x, big, len, &oo, &orr) == XKSM_OK,
                  "xksm_condense_observation returns OK");
            CHECK(orr.orig_tokens >= 3000u, "raw compiler output >= 3000 tokens");
            CHECK(orr.reduction_pct >= 90.0, "observation masking achieves >= 90% token reduction");
            CHECK(orr.unique_errors == 3u, "deduplicated exactly 3 unique errors");
            CHECK(orr.unique_warnings == 1u, "counted 1 unique warning");
            CHECK(orr.full_mem_id > 0, "stored full lossless output in Artichoke");
            CHECK(orr.digest && strstr(orr.digest, "FAILED") != NULL, "digest reports FAILED");
            CHECK(orr.digest && strstr(orr.digest, "Exit code: 2") != NULL, "digest reports exit 2");
            CHECK(orr.digest && strstr(orr.digest, "src/engine.c:184") != NULL,
                  "digest extracts primary file:line location");
            CHECK(orr.digest && strstr(orr.digest, "mem_") != NULL,
                  "digest embeds recoverable mem_XXXXXX handle");

            /* Verify 100% lossless recovery from Artichoke */
            xksm_memory recovered = {0};
            CHECK(xksm_memory_get(x, orr.full_mem_id, &recovered) == XKSM_OK,
                  "lossless full observation recovered via xksm_memory_get");
            CHECK(recovered.text_len == len && memcmp(recovered.text, big, len) == 0,
                  "recovered full observation is byte-for-byte identical to original");
            xksm_memory_free(&recovered);
            xksm_condense_free(&orr);
            free(big);
        }
    }

    /* ==== 3. Demand-Paged Predictive Prefetch (MemGPT + AgentFold + PTECA) =================== */
    {
        xksm_stream *s = NULL;
        CHECK(xksm_stream_open(x, &s) == XKSM_OK && s != NULL, "open xksm_stream for prefetch");
        const char *stream_txt =
            "investigating why the quartz harbor protocol keeps the ledger frozen across requests "
            "while the crimson turbine scheduler adapts vector scan worker count";
        CHECK(xksm_stream_feed(s, stream_txt, strlen(stream_txt), NULL, NULL) == XKSM_OK,
              "feed stream text");
        CHECK(xksm_stream_finish(s, NULL, NULL) == XKSM_OK, "finish stream");
        size_t staged = xksm_stream_prefetch_stage(s);
        CHECK(staged >= 1u, "speculative local prefetch staged >= 1 candidate (0 cloud tokens)");

        xksm_id already[1] = {mem_a};
        xksm_prefetch_item items[8];
        size_t promoted = xksm_stream_prefetch_commit(s, 0.5f, already, 1u, items, 8u);
        CHECK(promoted >= 1u, "selective transmission gate promoted unseen candidate");
        for (size_t i = 0; i < promoted; ++i) {
            CHECK(items[i].mem_id != mem_a, "already-sent memory filtered out at boundary");
            CHECK(items[i].promoted == 1, "promoted flag set");
        }
        xksm_stream_close(s);
    }

    /* ==== 4. Adaptive Reasoning-Budget Classification B*(q) + Historical Reuse =============== */
    {
        /* Record verified prior solution outcome for sol_id */
        CHECK(xksm_opt_record_outcome(x, XKSM_BUDGET_LOW, 1, 320u, sol_id) == XKSM_OK,
              "record verified LOW-budget outcome with sol_id");

        /* Query matching verified prior solution -> reuse hit + LOW (512) */
        xksm_budget_opts bo = {0};
        bo.tau = 0.80;
        xksm_budget_result br_reuse = {0};
        CHECK(xksm_estimate_budget(
                  x,
                  "undefined reference to art_init in src/engine.c:184 link libxksm.a CMakeLists.txt",
                  &bo, &br_reuse) == XKSM_OK,
              "estimate budget on known solved problem");
        CHECK(br_reuse.reuse_mem_id == sol_id, "reused verified prior solution mem_id");
        CHECK(br_reuse.tier == XKSM_BUDGET_LOW && br_reuse.token_budget == 512u,
              "known verified solution selects LOW (512) budget");
        CHECK(br_reuse.p_success[0] <= br_reuse.p_success[1] + 1e-6 &&
                  br_reuse.p_success[1] <= br_reuse.p_success[2] + 1e-6,
              "P_hat(success | q, b) is monotonic across LOW <= MED <= HIGH");

        /* Novel complex problem -> higher budget (MED or HIGH), zero reuse */
        xksm_budget_result br_novel = {0};
        CHECK(xksm_estimate_budget(
                  x,
                  "architect distributed consensus protocol with Byzantine fault tolerance across "
                  "heterogeneous RDMA clusters, prove linearizability under network partitions, "
                  "and derive formal TLA+ invariants for lock-free ring recovery",
                  &bo, &br_novel) == XKSM_OK,
              "estimate budget on novel complex task");
        CHECK(br_novel.token_budget >= 2048u, "novel complex task gets >= 2048 budget");

        /* Retry escalation: prior_retries > 0 promotes tier */
        bo.prior_retries = 1u;
        xksm_budget_result br_esc = {0};
        CHECK(xksm_estimate_budget(
                  x,
                  "undefined reference to art_init in src/engine.c:184 link libxksm.a CMakeLists.txt",
                  &bo, &br_esc) == XKSM_OK,
              "estimate budget with prior_retries=1");
        CHECK(br_esc.escalated == 1 && br_esc.tier > XKSM_BUDGET_LOW,
              "retry escalation promotes LOW -> MED/HIGH");
    }

    /* ==== 5. 5-Signal PTECA Observable Output-Stream Recurrence & Safety Gate ================ */
    {
        /* 5a. False-positive control: legitimate novel reasoning -> CONTINUE */
        const char *novel_stream =
            "First we inspect the ring header magic bytes and validate the atomic version counter. "
            "Next we map the suffix array slice read-only with MADV_RANDOM and verify alignment. "
            "Third we compute FNV-1a hashes for incoming tokens and binary-search the sorted index. "
            "Fourth we assemble the structured observation digest and verify SHA-256 integrity. "
            "Finally we run the sanitizer suite under ASan, UBSan, and TSan to confirm zero races.";
        xksm_recurrence_report rr_ok = {0};
        CHECK(xksm_analyze_recurrence(x, novel_stream, strlen(novel_stream), NULL, 0, 0, &rr_ok) ==
                  XKSM_OK,
              "analyze legitimate novel reasoning stream");
        CHECK(rr_ok.verdict == XKSM_REC_CONTINUE, "legitimate novel reasoning returns CONTINUE");
        CHECK(strstr(rr_ok.visibility_note, "Observable API stream only") != NULL,
              "explicit visibility boundary reported");

        /* 5b. Sustained loop WITHOUT completion/recovery proof -> MUST cap at REASSESS! */
        const char *loop_chunk =
            "We should inspect src/engine.c line 184 again to see why art_init failed to link "
            "because the linker order might still be wrong when building libxksm static archive. ";
        char loop_stream[4096];
        snprintf(loop_stream, sizeof loop_stream, "%s%s%s%s%s", loop_chunk, loop_chunk, loop_chunk,
                 loop_chunk, loop_chunk);

        xksm_stream *s = NULL;
        CHECK(xksm_stream_open(x, &s) == XKSM_OK && s != NULL, "open stream for 5-signal test");
        xksm_stream_record_failed_attempt(
            s, "inspect src/engine.c line 184 linker order wrong when building libxksm static",
            78u);
        xksm_stream_record_tool_call(s, "bash", "cmake --build build", 0xdeadbeef1234ull);
        xksm_stream_record_tool_call(s, "bash", "cmake --build build", 0xdeadbeef1234ull);
        xksm_stream_record_tool_call(s, "bash", "cmake --build build", 0xdeadbeef1234ull);
        CHECK(xksm_stream_feed(s, loop_stream, strlen(loop_stream), NULL, NULL) == XKSM_OK,
              "feed looping output stream");
        CHECK(xksm_stream_finish(s, NULL, NULL) == XKSM_OK, "finish looping stream");

        xksm_recurrence_report rr_gated = {0};
        xksm_stream_check_recurrence(s, 0, 0, &rr_gated);
        CHECK(rr_gated.longest_repeat_len >= 12u, "Signal 1: longest repeated token span >= 12");
        CHECK(rr_gated.span_sem_sim >= 0.85f, "Signal 2: successive span semantic cosine >= 0.85");
        CHECK(rr_gated.repeated_tool_calls >= 2u, "Signal 3: repeated tool calls with 0 env change");
        CHECK(rr_gated.disproven_hits >= 1u, "Signal 4: re-proposed disproven hypothesis detected");
        CHECK(rr_gated.stagnant_spans >= 2u, "Signal 5: stagnant spans with no new state detected");
        CHECK(rr_gated.signals_fired >= 4u, "corroborating signals_fired >= 4/5");
        CHECK(rr_gated.verdict == XKSM_REC_REASSESS,
              "STRICT SAFETY GATE: caps at REASSESS when completion/recovery absent");
        CHECK(rr_gated.safety_gate_blocked == 1, "safety_gate_blocked == 1 when unvalidated");

        /* 5c. Same sustained loop WITH validated recovery path -> INTERVENE allowed! */
        xksm_recurrence_report rr_int = {0};
        xksm_stream_check_recurrence(s, 0, 1, &rr_int);
        CHECK(rr_int.verdict == XKSM_REC_INTERVENE,
              "VALIDATED RECOVERY: allows INTERVENE when recovery path validated");
        CHECK(rr_int.safety_gate_blocked == 0, "safety_gate_blocked == 0 when validated");
        xksm_stream_close(s);
    }

    /* ==== 6. Verify all 21 lock-free telemetry counters updated in telemetry.bin ============= */
    {
        xksm_telemetry tm = {0};
        CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK, "xksm_telemetry_get returns OK");
        CHECK(tm.opt_compress_calls >= 1u && tm.opt_compress_kept_tokens < tm.opt_compress_orig_tokens,
              "telemetry recorded compression savings");
        CHECK(tm.opt_obs_calls >= 1u && tm.opt_obs_condensed_bytes < tm.opt_obs_orig_bytes,
              "telemetry recorded observation masking savings");
        CHECK(tm.opt_prefetch_staged >= 1u && tm.opt_prefetch_promoted >= 1u,
              "telemetry recorded prefetch staging and promotion");
        CHECK(tm.opt_budget_low >= 1u && tm.opt_budget_reuse_hits >= 1u,
              "telemetry recorded budget tier + prior reuse hit");
        CHECK(tm.opt_rec_continue >= 1u && tm.opt_rec_reassess >= 1u && tm.opt_rec_intervene >= 1u,
              "telemetry recorded recurrence verdicts across CONTINUE/REASSESS/INTERVENE");
        CHECK(tm.opt_rec_longest_repeat >= 12u && tm.opt_rec_tool_loops >= 1u &&
                  tm.opt_rec_disproven_hits >= 1u,
              "telemetry recorded recurrence max repeat, tool loops, and disproven hits");
    }

    xksm_close(x);
    rm_tree(store_path);
    printf("test_optimizer: %d/%d checks passed\n", g_checks - g_fails, g_checks);
    return g_fails ? 1 : 0;
}

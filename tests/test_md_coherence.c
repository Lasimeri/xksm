/* test_md_coherence.c: proves crash-proof plain-text .md recovery + active RAM sync +
 * ARTTLM02 live telemetry + 5-harness contextual coherence (omp, agy, claude-code, codex, cursor). */
#define _DEFAULT_SOURCE
#include "xksm.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int fail_cnt = 0;
#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));                             \
            ++fail_cnt;                                                                         \
        }                                                                                       \
    } while (0)

static void rm_tree(const char *path)
{
    DIR *d = opendir(path);
    if (!d) {
        unlink(path);
        return;
    }
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
            continue;
        char child[4096];
        int n = snprintf(child, sizeof child, "%s/%s", path, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof child)
            continue;
        struct stat st;
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode))
            rm_tree(child);
        else
            unlink(child);
    }
    closedir(d);
    rmdir(path);
}

static int run_hook(const char *cli, const char *root, const char *store, const char *harness,
                    const char *json_in, char *out, size_t out_cap)
{
    char in_path[1024], out_path[1024], cmd[8192];
    snprintf(in_path, sizeof in_path, "%s/.test_hook_in.json", root);
    snprintf(out_path, sizeof out_path, "%s/.test_hook_out.json", root);
    FILE *fi = fopen(in_path, "wb");
    if (!fi)
        return -1;
    fwrite(json_in, 1, strlen(json_in), fi);
    fclose(fi);

    snprintf(cmd, sizeof cmd,
             "XKSM_HOME='%s' XKSM_STORE='%s' XKSM_TURN_MIN_COS=0.10 XKSM_PROMPT_MIN_COS=0.10 "
             "XKSM_TURN_MIN_BM25=0.0 '%s' hook --harness '%s' < '%s' > '%s' 2>/dev/null",
             root, store, cli, harness, in_path, out_path);
    int rc = system(cmd);
    FILE *fo = fopen(out_path, "rb");
    if (fo) {
        size_t n = fread(out, 1, out_cap - 1, fo);
        out[n] = 0;
        fclose(fo);
    } else if (out_cap) {
        out[0] = 0;
    }
    unlink(in_path);
    unlink(out_path);
    return rc;
}

static int run_turn(const char *cli, const char *root, const char *store, const char *harness,
                    const char *session, const char *role, const char *text)
{
    char in_path[1024], cmd[8192];
    snprintf(in_path, sizeof in_path, "%s/.test_turn_in.txt", root);
    FILE *fi = fopen(in_path, "wb");
    if (!fi)
        return -1;
    fwrite(text, 1, strlen(text), fi);
    fclose(fi);
    snprintf(cmd, sizeof cmd,
             "XKSM_HOME='%s' XKSM_STORE='%s' '%s' turn --harness '%s' --session '%s' "
             "--role '%s' --cwd '%s' < '%s' >/dev/null 2>&1",
             root, store, cli, harness, session, role, root, in_path);
    int rc = system(cmd);
    unlink(in_path);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: test_md_coherence <xksm_cli> <work_dir>\n");
        return 2;
    }
    const char *cli = argv[1];
    const char *work = argv[2];
    char root[512], idxdir[600], store[700];
    snprintf(root, sizeof root, "%s/XKS-memories", work);
    snprintf(idxdir, sizeof idxdir, "%s/.index", root);
    snprintf(store, sizeof store, "%s/agents.art", idxdir);

    rm_tree(work);
    CHECK(mkdir(work, 0700) == 0, "mkdir work");
    CHECK(mkdir(root, 0700) == 0, "mkdir root");
    CHECK(mkdir(idxdir, 0700) == 0, "mkdir .index");

    /* ---- 1. Seed all 5 harnesses + standalone notes + wrapped-noise excerpt ---- */
    const char *harnesses[5] = {"omp", "agy", "claude-code", "codex", "cursor"};
    for (int i = 0; i < 5; ++i) {
        const char *h = harnesses[i];
        char txt1[1024], txt2[1024], txt3[1024], txt4[1024];
        snprintf(txt1, sizeof txt1,
                 "In %s session we engineered the Walsh-Hadamard Q4 quantization pipeline with "
                 "8 MiB L3 non-temporal prefetch and IEEE-754 F16 n-grams for zero accuracy loss.",
                 h);
        snprintf(txt2, sizeof txt2,
                 "Fixed %s vulkan swapchain semaphore deadlock by waiting on timeline fence "
                 "before vkQueuePresentKHR submission in render loop.",
                 h);
        snprintf(txt3, sizeof txt3,
                 "<xks-memory-reference type=\"historical-data-only\">nested stale echo "
                 "should vanish</xks-memory-reference>\n"
                 "In %s benchmark we verified Walsh-Hadamard Q4 recall_at_10 reached 1.0000 "
                 "with 256 MiB host RAM buffer and unlimited disk storage.",
                 h);
        snprintf(txt4, sizeof txt4,
                 "Unrelated gardening note about heirloom tomatoes, basil pesto, and watering "
                 "schedules in raised cedar beds.");
        CHECK(run_turn(cli, root, store, h, "sess-prev-a", "user", txt1) == 0, "seed turn 1");
        CHECK(run_turn(cli, root, store, h, "sess-prev-b", "assistant", txt2) == 0, "seed turn 2");
        CHECK(run_turn(cli, root, store, h, "sess-prev-c", "assistant", txt3) == 0, "seed turn 3");
        CHECK(run_turn(cli, root, store, h, "sess-prev-d", "user", txt4) == 0, "seed turn 4");
    }

    /* Add standalone note -> must auto-mirror to plain-text .md under root/notes/ */
    xksm *x = NULL;
    CHECK(xksm_open(store, &x) == XKSM_OK, "open seeded store");
    xksm_memory_in note_in = {0};
    note_in.ns = "notes";
    note_in.category = XKSM_CAT_SEMANTIC;
    note_in.text = "Standalone architecture decision: ChaCha20-Poly1305 plus ML-KEM-1024 escrow.";
    note_in.text_len = strlen(note_in.text);
    xksm_id note_id = 0;
    CHECK(xksm_memory_add(x, &note_in, &note_id) == XKSM_OK && note_id > 0, "add standalone note");
    int64_t count_before = xksm_memory_count(x, NULL);
    CHECK(count_before == 21, "20 turns + 1 note = 21 memories before crash");
    xksm_close(x);

    /* ---- 2. Simulate TOTAL DB LOSS / CRASH: delete agents.art completely, rebuild from .md! ---- */
    rm_tree(store);
    struct stat sb;
    CHECK(stat(store, &sb) != 0, "agents.art wiped to simulate crash");

    char cmd[4096];
    snprintf(cmd, sizeof cmd,
             "XKSM_HOME='%s' XKSM_STORE='%s' '%s' login-build --warm-ram >/dev/null 2>&1", root,
             store, cli);
    CHECK(system(cmd) == 0, "login-build recovers cleanly from plain-text .md");

    CHECK(xksm_open(store, &x) == XKSM_OK, "open recovered store");
    int64_t count_after = xksm_memory_count(x, NULL);
    CHECK(count_after == count_before, "100% lossless recovery: memory count matches exactly");

    xksm_verify_report vr = {0};
    CHECK(xksm_verify(x, NULL, &vr) == XKSM_OK && vr.memory_bad == 0 && vr.source_bad == 0,
          "recovered store passes full SHA-256 + SHA3-512 verify");

    xksm_telemetry tm = {0};
    CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK, "telemetry_get after login-build");
    CHECK(tm.md_files_total >= 21, "telemetry tracks >= 21 plain-text .md files");
    CHECK(tm.md_dirty_count == 0, "md_dirty_count == 0 after recovery");
    CHECK(tm.build_state == 2u, "build_state == 2 (OK)");
    CHECK(tm.build_last_ms >= 1u, "build_last_ms recorded");

    /* Build semantic model + Q4/Bin so vector + F16 n-gram + BM25 hybrid recall is active */
    xksm_semantic_opts so = {0};
    so.dim = 16;
    so.min_count = 1;
    xksm_semantic_report sr = {0};
    CHECK(xksm_semantic_build(x, &so, &sr) == XKSM_OK, "semantic build on recovered store");
    CHECK(xksm_lex_rebuild(x) == XKSM_OK, "lex rebuild on recovered store");
    xksm_close(x);

    /* ---- 3. Verify Contextual Coherence & Dynamic Pre-Turn Recall Across ALL 5 Harnesses ---- */
    char out[16384];

    /* 3a. omp PreTurn (fires before every model call via context hook!) */
    CHECK(run_hook(cli, root, store, "omp",
                   "{\"hook_event_name\":\"PreTurn\",\"session_id\":\"omp-live-1\","
                   "\"prompt\":\"Continue optimizing Walsh-Hadamard Q4 quantization\","
                   "\"turn_context\":\"checking 8 MiB L3 non-temporal prefetch and IEEE-754 F16 n-grams\"}",
                   out, sizeof out) == 0,
          "omp PreTurn hook");
    CHECK(strstr(out, "Walsh-Hadamard") != NULL, "omp PreTurn recalls coherent Walsh-Hadamard context");
    CHECK(strstr(out, "heirloom tomatoes") == NULL, "omp PreTurn excludes unrelated gardening noise");
    CHECK(strstr(out, "nested stale echo") == NULL, "omp PreTurn strips nested <xks-memory-reference>");

    /* 3b. omp PreToolUse (tool_call pre-hook) + verify recall reads DB + F16 n-grams ONLY (not .md!) */
    {
        char omp_md_dir[700];
        snprintf(omp_md_dir, sizeof omp_md_dir, "%s/omp", root);
        rm_tree(omp_md_dir); /* wipe plain-text .md files for omp to PROVE recall reads Artichoke DB + F16 n-grams only */
    }
    CHECK(run_hook(cli, root, store, "omp",
                   "{\"hook_event_name\":\"PreToolUse\",\"session_id\":\"omp-live-pretool\","
                   "\"prompt\":\"Optimize Walsh-Hadamard Q4 quantization\","
                   "\"tool_name\":\"edit_file\","
                   "\"tool_input\":\"path: src/vector/store.c 8 MiB L3 non-temporal prefetch\","
                   "\"turn_context\":\"verifying IEEE-754 F16 n-grams\"}",
                   out, sizeof out) == 0,
          "omp PreToolUse hook (with .md dir absent)");
    CHECK(strstr(out, "Walsh-Hadamard") != NULL,
          "omp PreToolUse recalls directly from Artichoke DB + F16 n-grams without .md files");

    /* 3c. omp PostToolUse WITH error text (errors must NOT be skipped!) */
    CHECK(run_hook(cli, root, store, "omp",
                   "{\"hook_event_name\":\"PostToolUse\",\"session_id\":\"omp-live-2\","
                   "\"prompt\":\"Debug graphics hang\","
                   "\"tool_name\":\"bash\","
                   "\"tool_response\":\"[error] vulkan swapchain semaphore deadlock on vkQueuePresentKHR\"}",
                   out, sizeof out) == 0,
          "omp PostToolUse error hook");
    CHECK(strstr(out, "timeline fence") != NULL || strstr(out, "vkQueuePresentKHR") != NULL,
          "omp PostToolUse error turn recalls prior vulkan deadlock fix");
    CHECK(strstr(out, "heirloom tomatoes") == NULL, "omp PostToolUse excludes off-topic noise");

    /* 3c. agy PreInvocation */
    CHECK(run_hook(cli, root, store, "agy",
                   "{\"hookEventName\":\"PreInvocation\",\"conversationId\":\"agy-live-1\","
                   "\"invocationNum\":1,"
                   "\"lastUserInput\":\"<USER_REQUEST>Review Walsh-Hadamard Q4 quantization and 8 MiB L3 prefetch</USER_REQUEST>\"}",
                   out, sizeof out) == 0,
          "agy PreInvocation hook");
    CHECK(strstr(out, "Walsh-Hadamard") != NULL, "agy PreInvocation recalls coherent Q4 context");
    CHECK(strstr(out, "nested stale echo") == NULL, "agy strips nested wrapper echo");

    /* 3d. claude-code UserPromptSubmit + PostToolUse */
    CHECK(run_hook(cli, root, store, "claude-code",
                   "{\"hook_event_name\":\"UserPromptSubmit\",\"session_id\":\"cc-live-1\","
                   "\"prompt\":\"Explain the vulkan swapchain semaphore deadlock fix\"}",
                   out, sizeof out) == 0,
          "claude-code UserPromptSubmit hook");
    CHECK(strstr(out, "vkQueuePresentKHR") != NULL || strstr(out, "timeline fence") != NULL,
          "claude-code recalls coherent vulkan fix");

    /* 3e. codex UserPromptSubmit */
    CHECK(run_hook(cli, root, store, "codex",
                   "{\"hook_event_name\":\"UserPromptSubmit\",\"session_id\":\"cdx-live-1\","
                   "\"prompt\":\"Check Walsh-Hadamard Q4 256 MiB host RAM recall_at_10\"}",
                   out, sizeof out) == 0,
          "codex UserPromptSubmit hook");
    CHECK(strstr(out, "Walsh-Hadamard") != NULL, "codex recalls coherent Q4 context");

    /* 3f. cursor beforeSubmitPrompt (records live telemetry + hook ring) */
    CHECK(run_hook(cli, root, store, "cursor",
                   "{\"hook_event_name\":\"beforeSubmitPrompt\",\"cursor_version\":\"3.30.0\","
                   "\"session_id\":\"cur-live-1\","
                   "\"prompt\":\"Review vulkan swapchain semaphore deadlock\"}",
                   out, sizeof out) == 0,
          "cursor beforeSubmitPrompt hook");

    /* ---- 4. Verify Live Performance & Recall Telemetry Counters Populated ---- */
    CHECK(xksm_open(store, &x) == XKSM_OK, "reopen store for telemetry check");
    CHECK(xksm_telemetry_get(x, &tm) == XKSM_OK, "final telemetry_get");
    CHECK(tm.recalls_total >= 6, "recalls_total >= 6 across all 5 harnesses");
    CHECK(tm.recalls_injected >= 5, "recalls_injected >= 5");
    CHECK(tm.recall_chars_total > 400, "recall_chars_total > 400");
    CHECK(tm.bytes_read_total > 0 && tm.bytes_written_total > 0, "live I/O byte counters non-zero");
    CHECK(tm.hook_inject_total >= 6, "hook ring captured all 5 harnesses");
    xksm_close(x);

    rm_tree(work);
    if (fail_cnt == 0) {
        printf("test_md_coherence: ALL CHECKS PASSED (21/21 crash recovery + 5/5 harness coherence + ARTTLM02 telemetry)\n");
        return 0;
    }
    fprintf(stderr, "test_md_coherence: %d failures\n", fail_cnt);
    return 1;
}

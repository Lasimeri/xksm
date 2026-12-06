/* harness.h: agent-harness and store-operations commands of the xksm CLI (see harness.c). */
#ifndef XKSM_CLI_HARNESS_H
#define XKSM_CLI_HARNESS_H

#include "xksm.h"

#include <stddef.h>

/* Resolve default store path ($XKSM_STORE, else $XKSM_HOME/.index/agents.xksm, else
 * ~/XKS-memories/.index/agents.xksm). If create_dirs != 0, creates parent dirs mode 0700. */
int xksm_cli_default_store(char *out, size_t cap, int create_dirs);

/* Parse relative ("30m", "24h", "7d", "2w"), ISO-8601 / "YYYY-MM-DD", or unix us/s into UTC us. */
int xksm_cli_parse_time_spec(const char *spec, int64_t *out_us);

int xksm_cli_hook(const char *harness);
int xksm_cli_stream(int argc, char **argv);
int xksm_cli_turn(int argc, char **argv);
int xksm_cli_context(int argc, char **argv);
int xksm_cli_ngram_recall(int argc, char **argv);
int xksm_cli_explain(int argc, char **argv);
int xksm_cli_transcripts(int argc, char **argv);
int xksm_cli_sessions(const char *harness);
int xksm_cli_forget(const char *harness, const char *session);
int xksm_cli_pause(const char *harness, const char *arg);
int xksm_cli_mcp(const char *harness);
int xksm_cli_mirror(void);
int xksm_cli_sync_md(void);
int xksm_cli_login_build(int argc, char **argv);
int xksm_cli_verify(void);
int xksm_cli_backup(int argc, char **argv);
int xksm_cli_restore(int argc, char **argv);
int xksm_cli_merge(int argc, char **argv);
int xksm_cli_sync(int argc, char **argv);
int xksm_cli_export(int argc, char **argv);
int xksm_cli_doctor(void);
int xksm_cli_setup(int argc, char **argv);
int xksm_cli_compress(int argc, char **argv);
int xksm_cli_condense(int argc, char **argv);
int xksm_cli_budget(int argc, char **argv);
int xksm_cli_recurrence(int argc, char **argv);
int xksm_cli_ledger_check(int argc, char **argv);

#endif

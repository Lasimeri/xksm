# Agent harness integration

How XKS-Memory records and recalls turns across AI coding harnesses: Claude Code, Antigravity
CLI (`agy`), `omp`, Codex CLI (`codex`), Cursor (3.30+), and any custom tool that can run a CLI command.
Source: `cli/harness.c`, `src/core/session.c`, `src/core/config.c`, `integrations/`.

## 1. Model

- **Harness:** a named agent program, `[a-z0-9._-]{1,48}`: `claude-code`, `agy`, `omp`,
  `codex`, `cursor`, or any custom harness name.
- **Session:** one conversation of a harness, identified by the harness's own session id.
- **Turn:** one Artichoke `sources.idx` + `sources.slab` entry with URI
  `xksm-turn://HARNESS/SESSION/ROLE/TIME_US`, plus one memory per chunk (~1 KiB, split at
  paragraphs). Every chunk carries the turn's exact time in `event_us` (microseconds) inside
  `meta_hot.idx` and dual `SHA-256 || SHA3-512` digests in `hashes.idx`.
- **Roles:** `user`, `assistant`, `note` are stored in namespace `HARNESS` (dialogue);
  `tool_use`, `tool_result`, `thinking` are stored in `HARNESS-trace`. Automatic recall
  searches only the dialogue namespace of the same harness by default (`cross_harness = off`),
  or optionally `project` / `all` via `~/.config/xks-memory/config.ini` or `XKSM_CROSS_HARNESS`
  (never mixing `*-trace`).
- **Header:** the first line of each turn is
  `2026-12-04T10:35:03.123-06:00 | role | session 1a2b3c4d`: exact local time with UTC offset.
- **Registry:** `sessions.idx` tracks `(harness, id, first_us, last_us, turns, cwd)`, updated
  on every stored turn.

## 2. Storage location and privacy

| Item | Path |
|---|---|
| Root | `$XKSM_HOME`, else `~/XKS-memories` (mode `700`) |
| Store | `$XKSM_STORE`, else `ROOT/.index/agents.art/` (Artichoke zero-SQLite MVCC directory store, mode `700` dir / `600` slabs, unlimited on-disk growth: `super.0`/`super.1` SHA3-512 superblocks, `meta_hot.idx`, `meta_ext.idx`, `hashes.idx`, `vectors.f16`, `vectors.q4`, `vectors.q4n`, `vectors.bin`, `vocab.f16`, `ngrams.f16`, `mgrams.f16`, `infini.idx`, `text.slab`, `sources.{idx,slab}`, `source_meta.slab`, `lex.inv`, `lineage.idx`, `telemetry.bin`, `cache.shm`, `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock`) |
| Config | `~/.config/xks-memory/config.ini` (shared across CLI, hooks, MCP, and `xksm-tui` Tab 8) |
| Session mirrors | `ROOT/HARNESS/YYYY-MM-DD_HHMMSS_SESSION/`: `session.md` and one `YYYY-MM-DD_HH-MM-SS.mmm_ROLE_SHA8.md` per turn (mode `600`). Rebuilt via `xksm mirror`; disabled with `XKSM_MIRROR=0`; audited via `xksm verify`. |
| Local backups | `ROOT/.backups/` (mode `700`): single-file `.art` (`ARTARC01` + `SHA3-512` trailer, mode `600`) snapshots written by `xksm backup` or `xksm-tui` Tab `6 Backup, CNSA 2.0 & Sync`. |
| Exports | `ROOT/.exports/` (mode `700`): plain or CNSA 2.0 encrypted exports (`jsonl`, `md`, `tree`, `db`, mode `600`, plus `.sha3-512` sidecars). |
| Application | `$PREFIX/share/xks-memory/` (installed files only, never memory data). |

All wrapper scripts (`xksm-hook`, `xksm-run`, `xksm-agy-hook`, `xksm-agy-mcp`,
`xksm-codex-hook`, `xksm-codex-mcp`, `xksm-cursor-hook`, `xks-memory.ts`) resolve the binary in
order: `$XKSM_BIN`, the install prefix stamped by `tools/install.sh`, `~/.local/bin/xksm`, and
`PATH`. Custom `--prefix` installs work reliably even when `$PREFIX/bin` is not on `PATH`.

## 3. Persistent configuration (`~/.config/xks-memory/config.ini`)

Every hook, CLI invocation, MCP server, and `xksm-tui` loads `~/.config/xks-memory/config.ini`
on startup. Environment variables always override `config.ini` values. Edit directly or
interactively inside `xksm-tui` Tab `8 Config & Tuning`:

| `config.ini` key | Env override | Purpose |
|---|---|---|
| `turn_recall_min` | `XKSM_TURN_K_MIN` | Minimum dynamic per-turn recall hits (default `1`) |
| `turn_recall_max` | `XKSM_TURN_K_MAX` | Maximum dynamic per-turn recall hits (default `8`) |
| `turn_recall_k` | `XKSM_TURN_RECALL_K` | Pin fixed per-turn recall hit count (`0` = dynamic scaling) |
| `turn_recall_budget` | `XKSM_TURN_CHARS` | Character budget ceiling for injected turn context (default `4096`) |
| `turn_recall_floor` | `XKSM_TURN_RECALL_FLOOR` | Minimum fused RRF score floor for mid-turn recall (default `0.0500`) |
| `turn_recall_cooldown` | `XKSM_INJECT_COOLDOWN` | Per-session repeat-injection cooldown in turns (`0` = off, default `0`) |
| `mmr_max_cos` | `XKSM_MMR_MAX_COS` | MMR cosine near-duplicate suppression threshold (default `0.95`) |
| `recency_days` | `XKSM_RECENCY_DAYS` | Temporal recency weighting horizon in days (default `30`) |
| `cross_harness` | `XKSM_CROSS_HARNESS` | `off` (strict isolation), `project` (same `cwd`), or `all` (dialogue across harnesses) |
| `recall_code` | `XKSM_RECALL_CODE` | `1` (default) recalls verbal + own-harness code-bearing `-trace` memories with preserved indentation; `0` verbal only |
| `threads` | `XKSM_THREADS` | Recall worker pool threads (`1..128`, auto-scaled to physical cores) |
| `embed_threads` | `XKSM_EMBED_THREADS` | Embedding worker pool threads (`1..128`, auto-scaled to hardware threads) |
| `cache_percent` | `XKSM_CACHE_PERCENT` | Tier-1 RAM record cache share (`5..50`, default `25`) |
| `cache_mb` | `XKSM_CACHE_MB` | Host RAM memory buffer ceiling in MiB (`0` = unlimited, default `256`, expandable to `4096..16384`) |
| `l3_buffer_mb` | `XKSM_L3_MB` | Strict L3 cache hot vector buffer cap in MiB (`1..32`, default `8`; cold overflow streams NTA) |
| `ngram_residency` | `XKSM_NGRAM_MODE` | Context-enhancing F16 n-gram table residency: `disk` (default, mmap F16) or `ram` (heap copy; never Q4) |
| `auto_rebuild_threshold` | `XKSM_AUTO_REBUILD_THRESHOLD` | Unembedded memory delta triggering background semantic rebuild (default `250`) |
| `github_repo` | `XKSM_GITHUB_REPO` | Private GitHub repository for CNSA 2.0 backup and `xksm sync` |
| `backup_schedule` | `XKSM_BACKUP_SCHEDULE` | Automated backup cadence (`hourly\|daily\|weekly\|off`) |

Note: the legacy `max_per_session = 2` bottleneck was removed in `v1.0.0` so multi-turn recall is no longer artificially capped per session. Phase 18 intelligent per-token augmentation (`per-token-ngram`) runs alongside dual-pool recall using branchless stopword/timestamp gates, L2-normalized dual-cosine filtering (`XKSM_PTOK_MIN_LOCAL_COS=0.22`, `XKSM_PTOK_MIN_TURN_COS=0.24`), `+-240..360 B` aligned micro-spans tagged with `[full: mem_XXXXXX]` (`XKSM_PTOK_SLICE=1`), cross-block + once-per-session KV dedup (`ptok_session_seen`, reset on `PreCompact`), `B*(q)` adaptive ceilings (`LOW <= 600 B`, `MED <= 1,600 B`, `HIGH <= 3,000 B`), and tiered injection (`XKSM_PTOK_TIER_MODE=gloss|demand`).

## 4. Claude Code

Plugin: `integrations/claude-code/plugin` (marketplace at `integrations/claude-code`),
auto-registered by `tools/install.sh` or wired in one keypress via `xksm-tui` Tab
`7 Harnesses & Setup`.

| Hook | Mode | What `xksm hook` does |
|---|---|---|
| `UserPromptSubmit` | sync (20 s) | Imports new transcript lines (bounded at 8 MiB, `XKSM_INGEST_BUDGET`), applies the corpus-scaled cosine + BM25 relevance gate (`XKSM_PROMPT_MIN_COS` default 0.50, `XKSM_TURN_HI_COS` default 0.78), enforces per-session cap + MMR + recency + `cross_harness`, dynamically scales recalled earlier turns across `[1..10]` hits and `[1200..6000]` chars, stores and folds in the prompt to `vectors.f16`. |
| `PostToolUse` | sync (20 s) | Imports transcript increment, builds a live turn query from prompt + stripped tool call/result, enforces relevance gate (`turn_recall_floor` / `turn_recall_cooldown`), dynamically scales emitted turns across `[turn_recall_min..turn_recall_max]` and `turn_recall_budget`, emits `hookSpecificOutput.additionalContext`. |
| `PreCompact` | **sync (15 s)** | Synchronously clears the session cooldown tracker in `kv.bin` before compaction finishes (preventing a race with the next turn) and imports the transcript tail. |
| `Stop` | async (300 s) | Imports remaining transcript tail, stores `last_assistant_message` if absent, and runs background `vocab.f16` rebuild checks. |
| `SessionEnd` | sync (10 s) | Imports the final transcript tail. |

MCP server (`xksm mcp --harness claude-code`, launched by `scripts/xksm-run`):

| Tool | Arguments | Result |
|---|---|---|
| `recall` | `query`, `limit` (8), `scope`: `dialogue`, `all` (+ trace), `all-harnesses`, optional `since` / `before` | hybrid `lex.inv` BM25 + F16 VEX vector recall |
| `search` | `query`, `limit`, `scope` | exact word search (native `lex.inv` Okapi BM25) |
| `remember` | `text` | stores a timestamped note immediately |
| `sessions` | `limit` | recorded sessions with turns and time ranges |
| `stats` | | Artichoke store size, F16 SIMD tier, L3 working set, coverage, and logging state |

Backfill: `xksm transcripts` imports `~/.claude/projects/*/*.jsonl`.

## 5. Antigravity CLI (`agy`)

Native plugin: `integrations/agy/` (`plugin.json`, `hooks.json`, `mcp_config.json`,
`scripts/xksm-agy-hook`, `scripts/xksm-agy-mcp`, `skills/xks-memory/SKILL.md`), installed
atomically to `~/.gemini/config/plugins/xks-memory/` by `tools/install.sh` (or `xksm-tui` Tab 7)
and validated with `agy plugin validate --strict --json`.

| Event | What `xksm hook --harness agy` does |
|---|---|
| `PreInvocation` | Ingests new lines from `transcriptPath` (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`; resets cooldown on `CHECKPOINT`), stores new `lastUserInput`, builds a live turn query, recalls prior `agy` memories (or cross-harness when enabled in `config.ini`), folds in new turns, and emits `{"injectSteps":[{"systemMessage":{"systemMessage":"..."}}]}` (or `{}`). |
| `PostToolUse` | Ingests the latest transcript increment and folds in new turns; returns `{}`. |
| `Stop` | Ingests remaining transcript tail, runs semantic maintenance, returns `{"decision":"allow"}`. |

MCP server (`mcp_config.json`): invokes `./scripts/xksm-agy-mcp mcp --harness agy`, resolving
`$XKSM_BIN` -> stamped prefix -> `~/.local/bin/xksm` -> `PATH`.

Backfill: `xksm transcripts --harness agy`.

## 6. omp

`integrations/omp/xks-memory.ts` + `integrations/omp/mcp.json`. `tools/install.sh` (unless
`--no-omp`, or via `xksm-tui` Tab 7) symlinks `xks-memory.ts` into `~/.omp/agent/hooks/pre/`
and every existing `~/.omp/profiles/*/agent/hooks/pre/`, and performs a **non-clobbering JSON
merge** of `xks-memory` into each directory's `mcp.json`.

| Event | Action |
|---|---|
| `before_agent_start` | Sync `xksm hook --harness omp` (`UserPromptSubmit`): anchors prompt, recalls prior turns, records cooldown, stores prompt, returns persisted hidden message. |
| `tool_result` | Sync `xksm hook --harness omp` (`PostToolUse`): live turn query from prompt + tool name/args/output, returns `{ additionalContext }` at turn tail (provider cache reuse unverified). |
| `session_compact` | Sync `xksm hook --harness omp` (`PreCompact`): clears cooldown and arms one-shot post-compaction restore. |
| `context` | Appends transient recall at the message tail when applicable; provider cache reuse is not observed. |
| `message_end` | Async storage of assistant text, thinking, tool calls, and tool results with exact timestamps. |
| `agent_end` | Async `xksm hook --harness omp` (`Stop`) for off-path semantic rebuild checks. |

`XKSM_OMP_DISABLE=1` disables the extension cleanly.

## 7. Codex CLI (`codex`)

`integrations/codex/` (`hooks.json`, `scripts/xksm-codex-hook`, `scripts/xksm-codex-mcp`,
`README.md`) is installed to `$PREFIX/share/xks-memory/codex/` by `tools/install.sh` (unless
`--no-codex`) or wired via `xksm setup codex` / `xksm-tui` Tab `7 Harnesses & Setup`:

- Non-clobbering JSON merge into `~/.codex/hooks.json` (`mode 0600`) wiring `UserPromptSubmit`,
  `PreToolUse`, `PostToolUse`, `PreCompact`, `Stop`, and `SessionEnd` to `xksm hook --harness codex`.
- Captures prompts, assistant replies (`codex`), and `PostToolUse` code/tool outputs (`codex-trace`)
  with strict harness isolation and code-preserving hook recall (`recall_code = 1`).
- Registers stdio MCP server `xks-memory` via `codex mcp add xks-memory -- ~/.local/bin/xksm mcp --harness codex`.
- Backfill prior Codex sessions from `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`:
  `xksm transcripts --harness codex`.

## 8. Cursor (3.30+)

`integrations/cursor/` (`hooks.json`, `scripts/xksm-cursor-hook`, `README.md`) is installed to
`$PREFIX/share/xks-memory/cursor/` by `tools/install.sh` (unless `--no-cursor`) with the
installed `xksm` path stamped into both `scripts/xksm-cursor-hook` and `hooks.json`.

Wire automatically from `xksm setup cursor` or `xksm-tui` Tab `7 Harnesses & Setup` (non-clobbering
merge into `~/.cursor/hooks.json` for `beforeSubmitPrompt`, `postToolUse`, `preCompact`, `stop`,
and `sessionEnd` in `cursor` / `cursor-trace`). Optionally add `xksm mcp --harness cursor` to
`~/.cursor/mcp.json`.

## 9. Any other harness

```sh
printf '%s' "$text"   | xksm turn --harness NAME --session ID --role ROLE [--cwd DIR] [--time-us T]
printf '%s' "$prompt" | xksm context --harness NAME [--session ID] [--turn] [--k N] [--chars N] [--since TS] [--before TS]
```

## 10. Management and diagnostics

| Command | Effect |
|---|---|
| `xksm setup --status` | prints live CLI, hook, MCP, pause, and memory counts across all 5 harnesses (`claude-code`, `agy`, `omp`, `codex`, `cursor`) |
| `xksm setup --test [HARNESS\|all]` | runs a live non-polluting hook smoke test against an isolated scratch Artichoke store with millisecond timing |
| `xksm setup [HARNESS\|all]` / `--unwire` | wires or cleanly removes hooks + MCP non-clobberingly (never touches memories) |
| `xksm doctor` | checks binary, 4-tier F16 SIMD tier, Artichoke store permissions, `config.ini`, integrity, and installed hooks |
| `xksm explain` | traces candidate scores (`vcos`, `eff_cos`, `bm25`, `rrf`), gate PASS/DROP, per-session cap, MMR, and dynamic `k_dyn` |
| `xksm sessions [HARNESS]` | lists sessions, newest first |
| `xksm forget HARNESS SESSION` | physical zero-overwrite secure-deletes every memory in `text.slab`, clears vector/meta slots, removes session mirrors |
| `xksm pause HARNESS on\|off` | pauses or resumes logging (`XKSM_PAUSE=1` pauses all harnesses for one process) |
| `xksm backup` / `--github` / `--schedule` | single-file `.art` (`ARTARC01` + `SHA3-512`) backup, default post-quantum `ML-KEM-1024 + ChaCha20-Poly1305` GitHub backup with private `-keys` escrow, and scheduled backups |
| `xksm restore` / `xksm merge` / `xksm sync` | restore or idempotently merge plain/encrypted `.art` backups, or run one-command bi-directional private GitHub sync |
| `xksm export --format jsonl\|md\|tree\|db [--encrypt]` | plain or CNSA 2.0 encrypted export to disk (plus `--decrypt`) with `.sha3-512` digest sidecar |
| `artichoke port\|verify-parity\|inspect\|bench` | standalone SQLite->Artichoke migration, 4-stage parity proof, inspection, and throughput benchmark |
| `xksm-tui` | complete 9-tab self-sufficient terminal interface (`1 Sessions` .. `8 Config` + `9 Inspect` 7-view Deep Token Inspection `dti-v`) |

## 10. Embedding upkeep and threads

- **Fold-in:** new memories are embedded immediately from zero-copy `vocab.f16` into
  `vectors.f16` via `xksm_semantic_update` (examining only memories above a watermark).
- **Auto-rebuild:** the async `Stop` hook rebuilds `vocab.f16` and `vectors.f16` once the store
  reaches 200 memories and thereafter at `auto_rebuild_threshold` growth (default +25 %,
  guarded by a 120 s lock).
- **Threads:** two 4-core POSIX thread pools per process: recall (F16 VEX scans, port
  expansion) and embedding (co-occurrence, PPMI, SVD, memory vectors). Native `lex.inv` BM25
  runs concurrently on a background thread. Tune via `config.ini` (`threads`, `embed_threads`) or
  `XKSM_THREADS` / `XKSM_EMBED_THREADS` (1..128); set `XKSM_SERIAL_RECALL=1` to run recall
  branches sequentially.

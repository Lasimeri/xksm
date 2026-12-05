# XKS-Memory

Local-first long-term memory for AI coding agents and language models. XKS-Memory stores
session turns and documents, builds lexical and semantic indexes on the host, and can inject
retrieved context through agent hooks or MCP. GitHub backup and sync are explicit operations.

- **Artichoke Zero-SQLite Engine (`v0.6.0`):** Pure C17 library `libxksm` (`include/xksm.h`)
  backed by **Artichoke**, a custom on-disk vectorized semantic database (`agents.art/`) with
  double-buffered 4 KiB MVCC ping-pong superblocks (`super.0`/`super.1`) authenticated by FIPS
  202 `SHA3-512`, tiered memory governance (**strict `8 MiB` L3 hot vector buffer** so peer
  workloads never evict hot cache lines, **`256 MiB` host RAM buffer** for record cache +
  optional F16 n-grams, and **unlimited on-disk storage**), orthogonal-rotated Q4 (`64 B/vec`)
  + 1-bit binary (`16 B/vec`) KV vector slabs paired with canonical IEEE-754 F16 (`vectors.f16`),
  native Okapi BM25 inverted index (`lex.inv`), cross-process real-time telemetry (`telemetry.bin`),
  and physical zero-overwrite secure-delete on `text.slab`. Runtime binaries (`xksm`, `xksm-tui`,
  `libxksm.a`) have **zero SQLite dependency** (`ldd` clean; static `musl` Linux builds need no
  SQLite amalgamation).
- **Adaptive F16 / Rotated Q4 / 1-Bit Binary VEX SIMD Dispatch:** Runtime CPUID selects
  `avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> portable C17 `scalar`. Vector scans automatically
  use **exact F16 directly** wherever F16 outperforms Q4 (`< 8,192` slots, non-AVX2 CPUs,
  `dim != 128`, `limit > 512`, or `XKSM_FORCE_F16`), switch to **2-round RWHT Orthogonal-Rotated
  Q4 (`vpmaddubsw`) -> exact F16 top-K rescore** on `8,192..500,000` slots (`1.90x` faster on 8T
  at `1.0000` Recall@10, `1.19e-07` max diff), and engage **3-stage 1-bit Binary (`popcntll`) ->
  Q4 -> exact F16** above `500,000` slots, while streaming cold overflow beyond the `8 MiB` L3
  window via non-temporal prefetch (`_MM_HINT_NTA`).
- **Real Dynamic F16 N-Gram Embeddings (`64 MiB` Base -> Auto-Doubling 2x, Never Q4):** Recurring
  non-stop word bigrams (`w1\x1fw2`) scale dynamically with vocabulary size (`32,768 + vocab/3`,
  no fixed 32k cap; `98,936` bigrams on the live `171k` store) via PPMI + rSVD inside `vocab.f16`,
  and FastText-style character `3..5`-gram subword embeddings (`ngrams.f16`, **`64.00 MiB` base** =
  `262,144` buckets x `128` IEEE-754 F16, dynamically doubling `64 -> 128 -> 256 MiB+` whenever
  active bucket fill exceeds `75%`; live store auto-scaled to **`128.00 MiB`**, `281,624/524,288`
  buckets = `53.7%` fill, **`232.03M` character n-gram tokens**) are trained via 6-epoch SGD directly
  against real rSVD word vectors. Context-enhancing F16 n-grams live optionally in **pinned Host RAM
  (`ngram_residency = ram`) or on-disk mmap (`ngram_residency = disk`)**, always stay in **IEEE-754
  F16** (never Q4), and actively enhance both in-vocab content words and OOV identifiers. All database
  slabs, embeddings, vocabulary, bigrams, and n-grams grow dynamically as memories are added.
- **Post-Quantum Backups & Sync (ML-KEM-1024 + ChaCha20-Poly1305):** Pure C17 zero-dependency
  `ML-KEM-1024` (FIPS 203, Category 5) + `ChaCha20-Poly1305` (RFC 8439, AVX2 8-block SIMD) +
  `SHA3-512` (`XKSMENC3` container) over single-file `.art`
  archive snapshots (`ARTARC01` + `SHA3-512` trailer), with zero-password GitHub private key
  escrow (`<owner>/<repo>-keys`), bi-directional `xksm sync`, encrypted disk exports, and
  automated backup scheduling.
- **Plain-Text `.md` Mirrors & Login Rebuild Service:** Every logged turn
  and standalone note is persisted atomically (`temp + fsync + rename`) as plain-text `.md` inside
  `~/XKS-memories` and actively synced with Host RAM and Artichoke (`xksm sync-md` / `xksm login-build`).
  `tools/install.sh` installs and attempts to enable `systemd --user xksm-login-build.service` (`WantedBy=default.target`)
  to run the login build when the user service is enabled.
- **Agents (Hook-Based Pre-Call Recall):** Claude Code plugin (hooks + MCP), Antigravity
  CLI (`agy`) native plugin (`PreInvocation` + MCP + skill), `omp` extension (`before_agent_start` +
  error-inclusive `tool_result` + every-turn `context` `PreTurn` + MCP), Codex CLI hooks + MCP,
  Cursor 3.30+ hooks, and generic CLI commands for any other harness. Supported hooks read current
  input and recent conversation context, strips nested wrappers, cuts at coherent boundaries, and
  returns a dynamically sized `<xks-memory-reference>` block before model execution.
- **Interfaces (Pure x86_64):** `xksm` CLI, standalone `artichoke` SQLite->Artichoke migration &
  parity tool, and the complete **9-tab self-sufficient Rust TUI** (`xksm-tui`, zero third-party
  crates, zero `allow(dead_code)`, zero Clippy warnings, zero SQLite linkage) featuring:
  - **Tab 4 `Engine`**: real-time `8 MiB` L3 / `256 MiB` RAM / live `/proc` Host RAM / Unlimited
    Disk gauges, `GFLOP/s` & `Mvec/s` scan throughput, rolling Read/Write I/O rates, Recall
    statistics (hit rate, verbal/code pools, MMR & gate drops, avg chars, 32-sample Scan/Recall/Hook
    sparklines), F16 n-gram `RAM <-> Disk` `N` toggle, and live **DB Build & Login Service Monitor**.
  - **Tab 6 `Backup`**: paired **`[1] Backup & Encrypt`** and **`[2] Decrypt & Import`** sub-pages
    (`Left`/`Right`/`Space`) for symmetric `XKSMENC3` encryption, `.enc` decryption, file/dir import,
    local/GitHub `-keys` escrow restore, merge, and `.md` sync.
  - **Tab 9 `Hooks`**: live cross-process Hook Injection Monitor inspecting every hook's exact
    injected context payload across all harnesses.

## Structured n-gram recall

The current development tree adds word bigram, trigram, and quadgram F16 tables
(`mgrams.f16`) and an Infini-Gram suffix index (`infini.idx`). The CLI exposes structured
retrieval with `ngram-recall --mode bt` (bigrams and trigrams) or `--mode full` (also
quadgrams and Infini-Grams); the MCP recall tool accepts `ngram_bt` and `ngram_full`.

```sh
xksm ngram-recall --mode bt persistent memory retrieval
xksm ngram-recall --mode full persistent memory retrieval
```

Hook integration adds retrieved text to supported harness context at lifecycle boundaries.
It does not modify model weights or the provider KV cache, and it does not establish that
context is injected into every generated model token. The development plan and remaining
work are in [docs/PTECA_NGRAM_PLAN.md](docs/PTECA_NGRAM_PLAN.md).

## Quickstart (3 steps)

```sh
git clone https://github.com/Lasimeri/xksm && cd xksm
tools/install.sh                 # 1. check deps, build Release, run full tests, install & wire harnesses
xksm doctor                      # 2. verify binary, F16 SIMD tier, store permissions, and agent hooks
xksm backup --github             # 3. optional: CNSA 2.0 encrypted private GitHub backup + -keys escrow
```

Upgrading from an older SQLite store (`agents.xksm`)? Migrate and mathematically verify parity:

```sh
artichoke port ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art
artichoke verify-parity ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art --queries 100
```

Or launch `xksm-tui` directly and drive every workflow (migration, real-time Engine/N-Gram/Q4
telemetry, live Hook Injection monitoring, harness setup, CNSA 2.0 backup/sync, config tuning)
from its 9 interactive tabs with zero LLM setup required.

Uninstall cleanly at any time (never touches your memories in `~/XKS-memories`):

```sh
tools/install.sh --uninstall
```

## Contents

1. [Supported agents](#supported-agents)
2. [Working today](#working-today)
3. [How it works](#how-it-works)
4. [Install and requirements](#install-and-requirements)
5. [Migration from SQLite (`artichoke`)](#migration-from-sqlite-artichoke)
6. [CNSA 2.0 backup, restore, sync, and export](#cnsa-20-backup-restore-sync-and-export)
7. [Persistent configuration (`config.ini`)](#persistent-configuration-configini)
8. [The 9-tab terminal interface (`xksm-tui`)](#the-9-tab-terminal-interface-xksm-tui)
9. [Recall accuracy](#recall-accuracy)
10. [Benchmarks](#benchmarks)
11. [Privacy and data](#privacy-and-data)
12. [Build and test](#build-and-test)
13. [Documentation](#documentation)

## Supported agents

| Agent | Integration | Installed by `tools/install.sh` | Namespaces |
|---|---|---|---|
| **Claude Code** | Plugin (`hooks.json`: `UserPromptSubmit`, `PostToolUse`, sync `PreCompact`, async `Stop`, `SessionEnd` + MCP server) | Auto-registered (`--no-claude` to skip) | `claude-code`, `claude-code-trace` |
| **Antigravity CLI (`agy`)** | Native plugin (`integrations/agy/`: `PreInvocation`, `PostToolUse`, `Stop`, `xksm-agy-mcp`, `SKILL.md`) | Atomic staged install + `--strict` validate (`--no-agy` to skip) | `agy`, `agy-trace` |
| **omp** | Extension (`xks-memory.ts`: `before_agent_start`, `tool_result`, `session_compact`, `context`, `message_end`, `agent_end` + MCP) | Auto-linked across all profiles + non-clobbering `mcp.json` merge (`--no-omp` to skip) | `omp`, `omp-trace` |
| **Codex CLI** | Native hooks (`~/.codex/hooks.json`: `UserPromptSubmit`, `PostToolUse`, `PreCompact`, `Stop`, `SessionEnd` + `codex mcp` + `xksm transcripts --harness codex`) | Non-clobbering `~/.codex/hooks.json` merge + `codex mcp add` (`--no-codex` to skip) | `codex`, `codex-trace` |
| **Cursor (3.30+)** | Hooks (`integrations/cursor/hooks.json` + `xksm-cursor-hook`: `beforeSubmitPrompt`, `postToolUse`, `preCompact`, `stop`, `sessionEnd`) | Installed to `$PREFIX/share/xks-memory/cursor/` (`--no-cursor` to skip) | `cursor`, `cursor-trace` |
| **Any other harness** | Generic CLI (`xksm turn`, `xksm context --turn`, `xksm mcp --harness NAME`) | Always available via `xksm` | `NAME`, `NAME-trace` |

## Working today

| Area | What it does |
|---|---|
| Artichoke storage | Zero-SQLite MVCC directory database (`agents.art/`): `super.0`/`super.1` 4 KiB SHA3-512 ping-pong superblocks, `meta_hot.idx` (64 B cache-line records), `meta_ext.idx` (16 B source ranges), `hashes.idx` (96 B `SHA-256 \|\| SHA3-512`), `vectors.f16` (canonical 64 B aligned F16), `vectors.q4` + `vectors.q4n` (64+4 B orthogonal-rotated Q4), `vectors.bin` (16 B 1-bit codes), `vocab.f16` (unigrams and word bigrams), `ngrams.f16` (dynamic F16 char `3..5`-gram buckets, RAM or Disk), `text.slab` (physical zero-overwrite delete), `lex.inv` (native Okapi BM25), `lineage.idx` (Phase 7 temporal validity), `telemetry.bin` (cross-process atomic telemetry + 64-event hook injection ring), `sources.{idx,slab}`, `source_meta.slab`, `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock`. |
| Memory hierarchy | Strict **`8 MiB` L3 hot vector buffer** (`l3_buffer_mb = 8`, `123,361` hot Q4+Q4n slots with `_MM_HINT_T0`; cold overflow streamed with `_MM_HINT_NTA` to prevent L3 eviction), **`256 MiB` host RAM buffer** (`cache_mb = 256` for CLOCK record cache + optional pinned F16 n-grams), and **unlimited on-disk storage** (`XKSM_MAX_SOURCE = 0`, `XKSM_MAX_TEXT = 0`). |
| Adaptive SIMD & Q4 KV | Runtime CPUID (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`). Uses **F16 direct** where F16 outperforms Q4 (`< 8,192` slots, non-AVX2, `dim != 128`, `limit > 512`, `XKSM_FORCE_F16`); **RWHT Q4 (`vpmaddubsw`) -> exact F16 rescore** on `8k..500k` slots (`0.315 ms` 8T on `133.8k` slots, `1.90x` speedup, `Recall@10 = 1.0000`, max diff `1.19e-07`); **3-stage Binary (`popcntll`) -> Q4 -> exact F16** above `500k` slots. |
| Real F16 N-Grams | Word bigrams (`w1\x1fw2`, dynamic capacity) trained natively in PPMI + rSVD inside `vocab.f16`, plus FastText-style character `3..5`-grams (`ngrams.f16`, 6-epoch SGD against real rSVD word vectors). Always **IEEE-754 F16** (never Q4), configurable `ngram_residency = ram \| disk`, actively enhancing both in-vocab content words (`0.85` vocab + `0.15` F16 subword) and OOV compounds. |
| Native Okapi BM25 | On-disk `lex.inv` inverted index (`unicode61`+`_` tokenizer, lexicographically sorted dictionary, delta-varint `(slot, tf)` postings, binary-searched `term*` prefix expansion, O(1) live delta tail, `MATCH_ANY`/`MATCH_ALL`/`MATCH_RAW` with `AND`/`OR`/`NOT`/phrases/parens, 16-token `[bracket]` snippets). `5.7x` faster than SQLite FTS5 (`1.022 ms` vs `5.842 ms`). |
| Lifecycle & Scheduler | Phase 7 temporal validity (`--as-of`, `supersede`, `lineage`, `state`, `consolidate`) and Phase 12 7-stage EWMA cost scheduler (`xksm sched --calibrate`, branchless code-ident port skip, `budget_us`, `Stop`-hook `lex.inv` auto-rebuild). |
| Post-quantum backup & sync | Pure C17 `ML-KEM-1024` (FIPS 203) + `ChaCha20-Poly1305` (RFC 8439, AVX2) + `SHA3-512` (`XKSMENC3`) wrapping single-file `.art` snapshots (`ARTARC01` + `SHA3-512` trailer). Supports `xksm backup`, `xksm restore`, `xksm sync`, `xksm merge`, `xksm export --format jsonl\|md\|tree\|db --encrypt`, zero-password GitHub private `-keys` escrow, and `--schedule hourly\|daily\|weekly\|off`. |
| Persistent config | `~/.config/xks-memory/config.ini` (20 parameters) shared across CLI, hooks, MCP, and `xksm-tui` Tab `8 Config` (environment variables override `config.ini`). |
| Migration & parity | Standalone `artichoke` tool (the ONLY binary linking `libsqlite3`, opened strictly read-only): `port`, 4-stage `verify-parity`, `inspect`, and `bench`. |
| 9-Tab Rust TUI | `xksm-tui`: zero external crates (std only, MSRV 1.75), zero SQLite linkage, real-time 200 ms polling of `super.0/1` + `telemetry.bin`, live Engine gauges/sparklines (L3/RAM/Disk/Q4/F16 N-Grams), and **Tab 9 `Hooks`** Live Hook Injection Monitor displaying verbatim injected payloads from every harness. |

## How it works

```
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ AGENT HARNESSES (this machine, isolated namespaces; opt-in cross_harness = project|all)  ║
║ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐ ┌───────────────────────┐ ║
║ │ Claude Code      │ │ AGY plugin       │ │ omp extension    │ │ Cursor / Generic CLI  │ ║
║ │ hooks + MCP      │ │ PreInvocation+MCP│ │ hooks + MCP      │ │ xksm hook / turn      │ ║
║ └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘ └───────────┬───────────┘ ║
╚══════════╪════════════════════╪════════════════════╪═══════════════════════╪═════════════╝
           ▼                    ▼                    ▼                       ▼
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ xksm CLI + libxksm + xksm-tui (C17 + Rust std, ZERO SQLite, 2x4-core pools, config.ini)  ║
║ 4-Tier F16 VEX SIMD: avx2+fma+f16c -> sse3+f16c -> sse3 -> scalar | SHA-NI + AVX2 AEAD   ║
║ ┌──────────────────────────────────────┐  ┌────────────────────────────────────────────┐ ║
║ │ store a turn (flock serialized)      │  │ recall for a turn (lock-free MVCC)         │ ║
║ │ exact time, role, session, chunk     │  │ native lex.inv BM25 (1.022 ms, 5.7x FTS5)  │ ║
║ │ SHA-256 + SHA3-512, F16 fold-in      │  │ + F16 VEX scan (0.442 ms, 56.06 GFLOP/s)   │ ║
║ │ live mirror to session .md files     │  │ RRF k=60, MMR, recency, per-session cap    │ ║
║ └──────────────────┬───────────────────┘  └─────────────────────┬──────────────────────┘ ║
║                    ▼                                            ▼                        ║
║ ┌──────────────────────────────────────────────────────────────────────────────────────┐ ║
║ │ ~/XKS-memories/.index/agents.art/ (Artichoke MVCC, SHA3-512 super.0/super.1, 330 MiB)│ ║
║ │  meta_hot.idx (64B) | vectors.f16 (L3-resident) | lex.inv | vocab.f16 | hashes.idx   │ ║
║ │  text.slab (zero-overwrite delete) | sources.{idx,slab} | sessions.idx | kv.bin      │ ║
║ │ ~/XKS-memories/.backups/*.art (ARTARC01 + ML-KEM-1024 + ChaCha20-Poly1305 + SHA3)    │ ║
║ └──────────────────────────────────────────────────────────────────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
  offline, once (optional): tools/port_build + embedding model -> semantic port (.port)
  legacy migration (optional): artichoke port agents.xksm agents.art && artichoke verify-parity
```

## Install and requirements

Runtime requirements (zero SQLite needed for `libxksm`, `xksm`, or `xksm-tui`):
- C17 compiler (`gcc` or `clang`)
- CMake >= 3.20
- Optional: Ninja, **Rust / Cargo >= 1.75** for `xksm-tui` (zero external crates, offline
  build; if Cargo is missing or < 1.75, `tools/install.sh` warns and installs `xksm` with
  `-DXKSM_TUI=OFF`)
- Optional: `libsqlite3-dev` / `sqlite-devel` **only** if building the standalone `artichoke`
  SQLite->Artichoke migration tool (`-DXKSM_ARTICHOKETOOL=ON`, auto-detected when SQLite headers
  are present)
- Optional: OpenCL headers/ICD for opt-in GPU rSVD

```sh
sudo pacman -S --needed base-devel cmake ninja rust                # Arch, CachyOS (+ sqlite for artichoke port)
sudo apt install build-essential cmake ninja-build cargo           # Ubuntu 24.04+, Debian 12/13+ (+ libsqlite3-dev for artichoke port)
sudo dnf install gcc cmake ninja-build cargo                       # Fedora (+ sqlite-devel for artichoke port)
```

Installer options:

```sh
tools/install.sh --check                      # verify build requirements only
tools/install.sh                              # build, run all tests, install to ~/.local, wire agents
tools/install.sh --backfill                   # also import existing Claude Code and AGY transcripts
tools/install.sh --port FILE                  # also record an offline semantic port in the store
tools/install.sh --prefix /opt/xksm --no-test # custom prefix (stamped into wrappers, works off PATH)
tools/install.sh --uninstall                  # remove binaries, libs, plugin links; keeps ~/XKS-memories
```

Static zero-glibc Linux x86_64 builds (`musl`, no SQLite amalgamation required):

```sh
tools/build-static-linux.sh
```

What gets installed:

| Path | Contents |
|---|---|
| `$PREFIX/bin/xksm`, `$PREFIX/bin/xksm-tui` | Zero-SQLite CLI and 9-tab terminal interface |
| `$PREFIX/bin/artichoke` | Optional standalone SQLite->Artichoke migration, parity, inspect, and benchmark CLI |
| `$PREFIX/share/xks-memory/claude-code/` | Claude Code marketplace + plugin |
| `$PREFIX/share/xks-memory/agy/`, `~/.gemini/config/plugins/xks-memory/` | AGY native plugin (hooks, MCP wrapper, skill) |
| `$PREFIX/share/xks-memory/omp/` | `omp` extension (`xks-memory.ts`) and MCP template |
| `$PREFIX/share/xks-memory/cursor/` | Cursor 3.30+ hooks config, wrapper, and guide |
| `$PREFIX/lib/libxksm.a`, `$PREFIX/include/xksm.h` | Zero-SQLite static C library and public C ABI header |
| `~/.config/xks-memory/config.ini` | Persistent shared configuration for CLI, hooks, MCP, and TUI |
| `~/XKS-memories/` (`$XKSM_HOME`) | Your private data (mode `700`), never inside the repo or prefix |

## Migration from SQLite (`artichoke`)

`artichoke` is the **only** binary in the workspace that links `libsqlite3`, and it opens source
`.xksm` SQLite databases strictly read-only (`SQLITE_OPEN_READONLY`).

```sh
artichoke port <src.xksm> <dst_dir>                         # lossless port into Artichoke store directory
artichoke verify-parity <src.xksm> <dst_dir> [--queries N]  # 4-stage mathematical parity proof
artichoke inspect <dst_dir>                                 # superblocks, slab sizes, SHA3-512, counts
artichoke bench <dst_dir> [--queries N] [--threads T]       # F16 VEX vector + BM25 throughput benchmark
```

Measured lossless port on Ryzen 7 5800X (`96,910` real memories, `53,773` sources, `55,112` KV
entries, `154` sessions): `7.12s` total (`lex.inv` built in `0.60s`), `0` mismatches across all
4 parity stages. You can also run migration and parity verification interactively from `xksm-tui`
Tab `5 Store & Migration`.

## CNSA 2.0 backup, restore, sync, and export

Artichoke snapshots pack the entire consistent MVCC store into a single `.art` archive
(`ARTARC01` header + authenticated `SHA3-512` trailer, mode `600`) and wrap it in a pure C17
post-quantum `XKSMENC3` container (`ML-KEM-1024` FIPS 203 Category 5 + `ChaCha20-Poly1305` RFC 8439
+ `SHA3-512`).

```sh
xksm backup                                                   # atomic .art snapshot in ~/XKS-memories/.backups/
xksm backup /path/to/snapshot.art                             # atomic snapshot to an explicit path
xksm backup --verify /path/to/snapshot.art                    # verify ARTARC01 SHA3-512 + every memory digest
xksm backup --github                                          # CNSA 2.0 encrypted GitHub backup + private -keys escrow
xksm backup --schedule hourly|daily|weekly|off                # automated scheduled backups
xksm restore /path/to/snapshot.art                            # restore snapshot and rebuild mirrors
xksm restore --github                                         # zero-password recovery via gh auth login + -keys escrow
xksm sync                                                     # bi-directional private GitHub sync
xksm merge /path/to/other.art                                 # idempotent merge (dedup by ns + SHA-256)
xksm export --format jsonl|md|tree|db --to PATH --encrypt     # CNSA 2.0 encrypted disk export (+ .sha3-512 sidecar)
xksm export --decrypt --from FILE --to PATH                   # decrypt an encrypted export
```

Details and full recovery walkthrough: [docs/INSTALL.md](docs/INSTALL.md).

## Persistent configuration (`config.ini`)

`~/.config/xks-memory/config.ini` is loaded by `xksm`, all agent hooks, `xksm mcp`, and
`xksm-tui` Tab `8 Config & Tuning`. Environment variables always override `config.ini` for
per-command testing.

Supported keys (20 parameters):
`turn_recall_min`, `turn_recall_max`, `turn_recall_k`, `turn_recall_budget`,
`turn_recall_floor`, `turn_recall_cooldown`, `max_per_session`, `mmr_max_cos`, `recency_days`,
`cross_harness` (`off|project|all`), `recall_code` (`0|1`), `threads`, `embed_threads`,
`cache_percent`, `cache_mb` (default `256` MiB host RAM buffer), `l3_buffer_mb` (default `8` MiB
vector prefetch window), `ngram_residency` (`ram|disk`, default `disk`, always F16),
`auto_rebuild_threshold`, `github_repo`, `backup_schedule`.

## The 9-tab terminal interface (`xksm-tui`)

`xksm-tui [STORE]` (default: `$XKSM_STORE`, else `~/XKS-memories/.index/agents.art`;
`xksm-tui --version` prints binary, library, and active F16 SIMD tier). Zero external Rust
crates (std only, MSRV 1.75), zero SQLite linkage, real-time 200 ms polling of `super.0`/`super.1`
and `telemetry.bin`, and background worker threads for slow operations. Every operational workflow
lives inside the TUI so zero LLM setup is ever needed:

| Tab | Capabilities |
|---|---|
| `1 Sess` | Harness filter, live turn preview, full detail with live `SHA-256` + `SHA3-512` checks, forget session, Markdown export |
| `2 Recall` | Hybrid recall or native BM25 search, time bounds (`--since`/`--before`), cross-harness toggle, sort order, `E` Explain Gate trace (`vcos`, `bm25`, `rrf`, PASS/DROP reasons) |
| `3 Mems` | Namespace browser with vector coverage, newest-first paging, `SHA-256` + `SHA3-512` verification, delete (zero-overwrite), import (text/MD/JSON/JSONL/CSV) |
| `4 Engine` | Real-time updating visual dashboard: **`8 MiB` L3 hot buffer**, **`256 MiB` Host RAM buffer**, and **Unlimited Disk** gauges; **Q4/Bin/F16 KV Vector DB** counters + 32-sample scan latency sparkline; **F16 N-Gram usage** (subwords, bigrams, OOV rescues, live `N` RAM/Disk residency toggle); `Q` Q4+Bin rebuild, `B` semantic rebuild, `L` `lex.inv` rebuild, `T` live bench |
| `5 Store` | Store metadata, permissions, SQLite (`.xksm`) -> Artichoke (`.art/`) migration wizard, full `SHA-256` + `SHA3-512` Verify, Mirror rebuild, `xksm doctor` diagnostics |
| `6 Backup` | Local `.art` & GitHub CNSA 2.0 backups (`ML-KEM-1024 + ChaCha20-Poly1305 + SHA3-512`), `-keys` private escrow status, bi-directional sync, encrypted disk export wizard (`jsonl\|md\|tree\|db`), ML-KEM-1024 key manager, backup scheduler, restore & merge |
| `7 Agents` | One-key install, wire, test, pause/resume, and uninstall for Claude Code, AGY, `omp`, Codex CLI, and Cursor |
| `8 Config` | Live interactive editor for `~/.config/xks-memory/config.ini` covering all 20 persistent keys (including `cache_mb`, `l3_buffer_mb`, and `ngram_residency`) |
| `9 Hooks` | Real-time **Live Hook Injection Monitor** (`telemetry.bin` 64-event cross-process ring): live feed of every hook injection across `agy`, `claude-code`, `omp`, `codex`, and `cursor`, latency sparkline, harness filter (`h`), and scrollable verbatim injected context payload inspector |

## Recall accuracy

Ground truth: 50 private questions over 2,856 real notes (25 term queries, 25 paraphrase
queries; `benchmarks/eval_retrieval.c`). One question equals 0.04 recall resolution.

Current engine (function words dropped from ANY lexical queries):

| Configuration | Term r@1 | Term r@10 | Term MRR | Para r@1 | Para r@10 | Para MRR |
|---|---|---|---|---|---|---|
| BM25 only | 0.880 | 1.000 | 0.923 | 0.280 | 0.480 | **0.322** |
| Hybrid, no port | 0.880 | 1.000 | 0.920 | 0.240 | 0.400 | 0.272 |
| **Hybrid + port v2, every word (default)** | 0.800 | 1.000 | 0.860 | 0.160 | **0.520** | 0.251 |

Reference comparison (stop words kept, same 50-question set):

| Configuration | Model at query time | Term MRR | Para MRR | Para r@10 |
|---|---|---|---|---|
| nomic-embed-text-v2-moe Q4_0, vectors only | yes | 1.000 | 0.321 | 0.600 |
| nomic + BM25 hybrid | yes | 0.980 | 0.404 | 0.560 |
| BM25 only | no | 0.923 | 0.224 | 0.440 |
| Word-vector table only | no | 0.887 | 0.192 | 0.320 |
| Hybrid + port v2, every word | no | 0.860 | 0.213 | 0.480 |

Artichoke F16 VEX vector parity vs F32 ground truth (96,893 active 128-dim vectors, 100 queries):
`max |dcos| = 0.000189`, `Recall@10 = 0.9960`. Native `lex.inv` Okapi BM25 top-10 overlap vs
SQLite FTS5: `94.0%`.

## Benchmarks

AMD Ryzen 7 5800X (8 cores, 32 MiB L3 cache), 32 GB RAM, NVMe.

### v0.6.0 Artichoke ground truth (`133,801`..`169,111` real memories, `D = 128`, Ryzen 7 5800X)

| Metric | Measured Result | Notes / Parity |
|---|---|---|
| Live `8T` Vector Scan (`133,801` slots, Q4 -> exact F16) | **`0.315 ms/query`** (`p95 0.426 ms`) | **`1.90x` faster** than exact F16 (`0.599 ms`), **`Recall@10 = 1.0000` (`200/200`)**, max diff `1.19e-07` |
| Live `1T` Vector Scan (`133,801` slots, Q4 -> exact F16) | **`0.904 ms/query`** (`p95 0.991 ms`) | **`1.75x` faster** than exact F16 (`1.580 ms`), **`Recall@10 = 1.0000` (`200/200`)**, max diff `1.19e-07` |
| Tiered Memory Budgets | **`8 MiB` L3 hot** / **`256 MiB` Host RAM** / **Unlimited Disk** | Cold Q4 overflow beyond `8 MiB` streams NTA (`_MM_HINT_NTA`); `ngrams.f16` (`8.00 MiB`) stays IEEE-754 F16 in RAM or Disk |
| Full `xksm semantic` Rebuild (`169,111` memories, `26.6 M` tokens) | **`10.489 s`** total (`3.636 s` CPU rSVD) | `229,204` vocab (`196,436` unigrams + `32,768` word bigrams) + `32,768`-bucket F16 `ngrams.f16` + `F16`/`Q4`/`Bin` slabs |
| Native Okapi BM25 (`lex.inv`, `171,402` slots, `0` tail) | **`1.022 ms/query`** (`5.7x` faster than FTS5) | `42.51 MiB` on disk, `94.0%` top-10 overlap vs SQLite FTS5 |
| Live Agent Hook Recall (`xksm setup --test all`) | **`6.2 ms` (`agy`)**, **`6.5 ms` (`claude-code`/`codex`/`cursor`)** | Includes transcript delta check, F16 n-gram + Q4 hybrid recall, and `telemetry.bin` ring recording |
| ChaCha20-Poly1305 AEAD (`XKSMENC3`, AVX2 8-block) | **`1.37 GB/s`** (1T, 100% OpenSSL parity) | Pure RFC 8439 AEAD; paired with FIPS 203 `ML-KEM-1024` + FIPS 202 `SHA3-512` |
| Lossless SQLite -> Artichoke port (`96,910` memories) | `7.12 s` total (`lex.inv` in `0.60 s`) | `0` mismatches across all 4 parity stages (`-22.6%` disk vs SQLite) |

### Additional measured engine baselines ([reports/](reports/))

| Operation | Measured result |
|---|---|
| Word-vector table build, 150,973 memories (18.7 M tokens, 152,574 vocab) | 11.02 s on 4 embedding threads (22.31 s on 1 thread) |
| RAM cache hit | 0.12 to 0.20 us |
| SHA-256 (SHA-NI) | 2.369 GB/s (6.0x scalar) |

## Privacy and data

- Local-first: zero background telemetry, zero accounts, zero network access during normal
  operation. The only network commands are explicit `xksm backup --github`, `xksm restore --github`,
  and `xksm sync`, which verify every target GitHub repository (including `<owner>/<repo>-keys`)
  is private before pushing and encrypt payloads with `ML-KEM-1024 + ChaCha20-Poly1305 +
  SHA3-512` by default.
- Store directories, slabs, `.art` backups, and exports are created mode `600` inside mode-`700`
  directories.
- Deleting a memory or forgetting a session performs true physical zero-overwrite secure-delete
  on `text.slab`, clears metadata/vector slots, removes mirror files, and updates the MVCC
  superblock atomically.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build --output-on-failure
```

Verification suite includes:
- C17 unit & integration tests (Artichoke MVCC storage, F16 VEX 4-tier SIMD parity, native
  `lex.inv` BM25, post-quantum `ML-KEM-1024`/`ChaCha20-Poly1305`/`SHA3-512`, SHA-256, `config.ini`,
  memory, cache, import, structured, agents, hybrid, linalg, semantic, backup/merge/export,
  optional OpenCL) plus `cli_harness`
- AddressSanitizer + UndefinedBehaviorSanitizer (`build-asan`) and ThreadSanitizer (`build-tsan`),
  zero `-Werror` warnings
- Rust TUI unit tests (`tui_unit`), Clippy (`cargo clippy --offline --locked -- -D warnings`),
  and headless golden + regression screen suite (`xksm-tui`)
- End-to-end isolated installer smoke test (`tests/install_smoke.sh`) and full clean-clone /
  tarball release check (`tools/release-check.sh`)

Contributor guidelines: [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Cross-distro install, static `musl` build, `artichoke` migration, CNSA 2.0 backup/restore/sync/export, uninstall |
| [docs/EMBEDDING.md](docs/EMBEDDING.md) | Count-based semantic model (`vocab.f16`), F16 VEX SIMD, native `lex.inv` BM25, offline semantic port, hybrid recall |
| [docs/AGENTS_INTEGRATION.md](docs/AGENTS_INTEGRATION.md) | Claude Code, AGY, omp, Cursor, generic CLI, `agents.art/` layout, `config.ini`, thread pools |
| [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | Architectural decisions D1-D36 with ground-truth measurements |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module map, Artichoke layout, invariants, and test coverage |
| [ROADMAP.md](ROADMAP.md) | Phases and verification state |
| [CHANGELOG.md](CHANGELOG.md) | Release history through `0.6.0` |

## Scope

XKS-Memory processes only what you or your configured agent harness hands to it. It does not
watch arbitrary files, capture network traffic, or read anything outside its explicit inputs.
License: MIT.

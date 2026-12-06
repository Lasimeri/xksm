# Installing, migrating, backing up, and recovering XKS-Memory

XKS-Memory is built from source (or packaged as a zero-glibc static `musl` Linux binary via
`tools/build-static-linux.sh`). Everything below starts from a clone of the repository; the
same steps rebuild a machine whose local copy was lost.

## 1. What lives where

| What | Where | Recoverable from |
|---|---|---|
| The program (C library, `xksm` CLI, `xksm-tui`, optional `artichoke` tool, agent integrations) | this repository; installed to `~/.local` (or `--prefix DIR`) | a clone of the repository (this guide) |
| Configuration | `~/.config/xks-memory/config.ini` (shared across CLI, hooks, MCP, and `xksm-tui` Tab 8) | recreated with defaults or edited in `xksm-tui` Tab `8 Config & Tuning` |
| Your memories | `~/XKS-memories/` (`$XKSM_HOME`, mode `700`): `.index/agents.art/` is the zero-SQLite Artichoke MVCC authoritative store (`super.0`/`super.1`, `meta_hot.idx`, `meta_ext.idx`, `hashes.idx`, `vectors.f16`, `vectors.q4`, `vectors.q4n`, `vectors.bin`, `vocab.f16`, `ngrams.f16`, `mgrams.f16`, `infini.idx`, `text.slab`, `sources.{idx,slab}`, `source_meta.slab`, `lex.inv`, `lineage.idx`, `telemetry.bin`, `cache.shm`, `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock`), with unlimited on-disk growth; `HARNESS/DATE_SESSION/*.md` are readable mirrors of each turn; `.backups/` holds single-file `.art` snapshots (mode `600`); `.exports/` holds plain or CNSA 2.0 encrypted disk exports (mode `600`) | a verified `.art` backup (`xksm backup` or `xksm backup --github` + `-keys` escrow); never in the repository |
| The semantic port (optional) | the `.port` file recorded in the store (`xksm port`), typically outside both | a copy of the file, or rebuilt (section 7) |

## 2. Requirements

Runtime binaries (`libxksm.a`, `xksm`, `xksm-tui`) have **zero SQLite dependency** (`ldd` clean).

| Needed | Version | Why |
|---|---|---|
| C compiler | C17 (`gcc`, `clang`) | `libxksm`, `xksm`, `artichoke`, and TUI POSIX shim (`termshim.c`) |
| CMake | 3.20 or newer | build |
| Ninja | optional | faster builds; otherwise the default generator |
| Rust (`cargo`) | optional, **MSRV >= 1.75** | `xksm-tui` (zero external crates, zero SQLite linkage, offline build; older Cargo automatically falls back to `-DXKSM_TUI=OFF`) |
| SQLite development files (`libsqlite3`) | **optional** | ONLY needed if building the standalone `artichoke` SQLite->Artichoke migration tool (`artichoke port` / `verify-parity`, opened strictly read-only) |
| `gh` CLI | optional | private GitHub CNSA 2.0 encrypted backup, `-keys` escrow, restore, and `xksm sync` |
| OpenCL | optional | opt-in GPU path of the word-vector table build (`gpu = 1` or `2`) |

`tools/install.sh --check` probes every requirement and prints distro package commands:

```sh
sudo pacman -S --needed base-devel cmake ninja rust                # Arch, CachyOS (+ sqlite for artichoke migration tool)
sudo apt install build-essential cmake ninja-build cargo           # Ubuntu 22.04/24.04+, Debian 12/13+ (+ libsqlite3-dev for artichoke)
sudo dnf install gcc cmake ninja-build cargo                       # Fedora (+ sqlite-devel for artichoke)
```

**Static zero-glibc Linux x86_64 binaries (`musl`):** because `libxksm`, `xksm`, and `xksm-tui`
have zero SQLite dependency, static Linux builds need no SQLite amalgamation:

```sh
tools/build-static-linux.sh
```

**Host-CPU portability:** `libxksm` selects 4-tier F16 VEX SIMD at runtime via CPUID
(`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`), plus SHA-NI -> `scalar` for SHA-256 and
AVX2 8-block SIMD -> `scalar` for RFC 8439 ChaCha20-Poly1305. No specialized accelerator hardware is required.
Windows is not supported.

## 3. Install from a fresh clone

```sh
git clone https://github.com/Lasimeri/xksm
cd xksm
git checkout v1.0.0              # a release tag, or stay on main
tools/install.sh
```

`tools/install.sh` checks requirements, builds in `build-install/` (Release, clearing stale
CMake caches automatically across upgrades), runs the full test suite (nothing is installed if
any test fails; `--no-test` skips tests and builds only runtime targets), installs to
`~/.local` (`--prefix DIR` for custom paths), stamps `$PREFIX/bin/xksm` into wrapper scripts so
custom prefixes work even off `PATH`, creates `~/XKS-memories` (mode `700`), and wires
installed harnesses:

- `--no-claude`: skip Claude Code plugin registration
- `--no-agy`: skip atomic AGY plugin install (`~/.gemini/config/plugins/xks-memory`)
- `--no-omp`: skip `omp` hook symlinks and non-clobbering `mcp.json` merge
- `--no-cursor`: skip installing Cursor 3.30+ hook files to `$PREFIX/share/xks-memory/cursor/`
- `--backfill`: import existing Claude Code and AGY transcripts after install
- `--port FILE`: record an offline semantic port file in the store
- `--uninstall`: cleanly remove binaries, headers, libraries, share files, and plugin links
  while **never touching** `~/XKS-memories`

Re-running `tools/install.sh` upgrades cleanly in place; your memories are never touched. You
can also wire, pause, or uninstall any harness interactively from `xksm-tui` Tab
`7 Harnesses & Setup`.

Check the installation:

```sh
xksm version                     # xksm 1.0.0
xksm doctor                      # binary, F16 SIMD tier, store permissions, and agent hooks
xksm verify                      # recompute every SHA-256 + SHA3-512 of the store
xksm-tui                         # 9-tab self-sufficient terminal interface (with Engine & 7-view Inspect monitor)
```

## 4. Migrating from a legacy SQLite store (`artichoke`)

If you are upgrading from `v0.5.0` or earlier (`~/XKS-memories/.index/agents.xksm`), migrate
losslessly using the standalone `artichoke` tool (the ONLY binary linking `libsqlite3`, opened
strictly read-only):

```sh
artichoke port ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art
artichoke verify-parity ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art --queries 100
artichoke inspect ~/XKS-memories/.index/agents.art
artichoke bench ~/XKS-memories/.index/agents.art --queries 100 --threads 4
```

Measured on Ryzen 7 5800X (`96,910` real memories, `53,773` sources, `55,112` KV entries, `154`
sessions): `artichoke port` completes in `7.12s` (`lex.inv` built in `0.60s`), reducing disk
footprint from `426.41 MiB` (SQLite) to `330.23 MiB` (`-22.6%`), with `0` mismatches across all
4 parity stages.

You can also run the full SQLite -> Artichoke migration and verification wizard interactively
from `xksm-tui` Tab `5 Store & Migration`.

## 5. CNSA 2.0 backup, scheduling, and encrypted disk export

Artichoke packs a consistent lock-free MVCC snapshot into a single-file `.art` archive
(`ARTARC01` + FIPS 202 `SHA3-512` trailer, mode `600`). Remote backups and encrypted exports
wrap the payload in the pure C17 post-quantum `XKSMENC3` container (`ML-KEM-1024` FIPS 203
Category 5 + `ChaCha20-Poly1305` RFC 8439 + `SHA3-512`).

```sh
# Local single-file .art snapshots (mode 600)
xksm backup                                                   # ~/XKS-memories/.backups/<timestamp>.art
xksm backup /backup/agents-2026-12-04.art                     # explicit destination path
xksm backup --verify /backup/agents-2026-12-04.art            # verify ARTARC01 SHA3-512 + every memory hash

# Private GitHub CNSA 2.0 backup + zero-password -keys escrow (requires gh auth login)
xksm backup --github                                          # encrypts with ML-KEM-1024 + ChaCha20-Poly1305
                                                              # auto-provisions private <owner>/<repo>-keys escrow

# Automated scheduled backups
xksm backup --schedule hourly                                 # hourly | daily | weekly | off

# Plain or CNSA 2.0 encrypted disk exports (+ .sha3-512 digest sidecar)
xksm export --format jsonl --to /backup/mem.jsonl.enc --encrypt
xksm export --format md    --to /backup/mem.md.enc    --encrypt
xksm export --format tree  --to /backup/mem-tree.enc  --encrypt
xksm export --format db    --to /backup/mem.art.enc   --encrypt
xksm export --decrypt --from /backup/mem.art.enc --to /backup/mem.art
```

Every backup, key management, escrow, export, and scheduling action is also available inside
`xksm-tui` Tab `6 Backup, CNSA 2.0 & Sync`.

## 6. Restore, merge, and bi-directional sync

Recover cleanly on a brand-new machine with zero memorized passphrases:

```sh
# Zero-password recovery from private GitHub backup + <owner>/<repo>-keys escrow
gh auth login
xksm restore --github                                         # pulls keys from -keys, decrypts, restores agents.art/, rebuilds mirrors
xksm verify                                                   # verify SHA-256 + SHA3-512 across all memories and mirrors
```

Or restore / merge from a local `.art` snapshot, or run bi-directional sync across machines:

```sh
xksm restore /backup/agents-2026-12-04.art                    # restore local .art snapshot + rebuild mirrors
xksm merge /backup/other-machine.art                          # idempotent dedup merge by (namespace, SHA-256)
xksm sync                                                     # bi-directional CNSA 2.0 GitHub sync
```

Without any backup snapshot, earlier sessions can still be reconstructed from local agent
transcripts:

```sh
xksm transcripts                 # Claude Code (~/.claude/projects/*/*.jsonl)
xksm transcripts --harness agy   # AGY (~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl)
```

## 7. Persistent configuration (`~/.config/xks-memory/config.ini`)

Tune recall, diversity, thread pools, cache sizing, GitHub repo, and backup scheduling once in
`~/.config/xks-memory/config.ini` (or live in `xksm-tui` Tab `8 Config & Tuning`). All CLI
commands, hooks, MCP servers, and the TUI share this file; environment variables always take
precedence over `config.ini`.

Supported keys (19 parameters):
`turn_recall_min`, `turn_recall_max`, `turn_recall_k`, `turn_recall_budget`,
`turn_recall_floor`, `turn_recall_cooldown`, `mmr_max_cos`, `recency_days`,
`cross_harness` (`off|project|all`), `recall_code` (`0|1`), `threads`, `embed_threads`,
`cache_percent`, `cache_mb` (`256` MiB default, expandable to `4096..16384` MiB), `l3_buffer_mb` (`8` MiB strict L3 hot
vector buffer), `ngram_residency` (`disk|ram`, always IEEE-754 F16), `auto_rebuild_threshold`,
`github_repo`, `backup_schedule`. Systemd user units installed by `tools/install.sh`:
`xksm-login-build.service` (enabled on login) and optional `xksm-d1-worker.{service,timer}`.

## 8. The semantic port (optional)

Recall works out of the box without a port: native `lex.inv` Okapi BM25 on the typed words plus
the store's own `vocab.f16` word-vector table. A semantic port adds offline word-relation
expansion. If you have a saved port file, attach it with:

```sh
xksm port ~/XKS-memories/.index/agents.art /path/to/xksm-port-nomic-f32-v2.port
```

To rebuild a port file once offline (requires a local `llama.cpp` build and an embedding GGUF):

```sh
cmake -S . -B build -DXKSM_LLAMA_DIR=/path/to/llama.cpp -DXKSM_LLAMA_BUILD=/path/to/llama.cpp/build
cmake --build build --target port_build
tools/port_words.sh words.txt /usr/share/doc /usr/share/man
build/port_build MODEL.f32.gguf ~/XKS-memories/.index/agents.art OUT.port --words=words.txt REPO_DIR...
xksm port ~/XKS-memories/.index/agents.art OUT.port
```

Details: [EMBEDDING.md](EMBEDDING.md) section 5. No neural model ever runs at query time.

## 9. Agent harnesses

- **Claude Code:** registered automatically by `tools/install.sh` (or `xksm-tui` Tab 7).
  Manually: `claude plugin marketplace add ~/.local/share/xks-memory/claude-code` and
  `claude plugin install xks-memory@xks-memory`.
- **Antigravity CLI (`agy`):** installed atomically to `~/.gemini/config/plugins/xks-memory/`
  by `tools/install.sh` and checked with `agy plugin validate --strict`. Uses
  `scripts/xksm-agy-mcp` so MCP works even when `$PREFIX/bin` is not on `PATH`.
- **omp:** auto-wired by `tools/install.sh` (`hooks/pre/xks-memory.ts` symlink +
  non-clobbering JSON merge of `xks-memory` into `mcp.json` across `~/.omp/agent/` and any
  existing `~/.omp/profiles/*/agent/`). Existing sibling MCP servers are never overwritten.
- **Cursor (3.30+):** installed to `$PREFIX/share/xks-memory/cursor/`; see
  `integrations/cursor/README.md` (or use `xksm-tui` Tab 7) to wire `~/.cursor/hooks.json`.

Details: [AGENTS_INTEGRATION.md](AGENTS_INTEGRATION.md).

## 10. Building by hand, testing, and release verification

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Sanitizer builds (TUI skipped automatically):

```sh
cmake -S . -B build-asan -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all" && cmake --build build-asan && ctest --test-dir build-asan
cmake -S . -B build-tsan -DCMAKE_C_FLAGS=-fsanitize=thread && cmake --build build-tsan && ctest --test-dir build-tsan
```

Isolated installer smoke test and full release verification (never touches your real install
or memories):

```sh
tests/install_smoke.sh
tools/release-check.sh
tools/release-check.sh --tag v1.0.0 https://github.com/Lasimeri/xksm
```

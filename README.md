# XKS-Memory (`xksm`)

Local-first, zero-SQLite long-term memory engine for AI coding agents and language models.
`xksm` stores conversation turns, tool outputs, and notes as plain-text `.md` mirrors and
indexes them into **Artichoke**, a custom on-disk vectorized semantic database (`agents.art/`)
written in pure C17. At every agent hook or MCP call, `xksm` recalls relevant prior memories
using a two-tier context-heuristic cache (`8 MiB` L3-hot + `256 MiB` RAM), adaptive SIMD
vector search, native Okapi BM25, and multi-order / Infini-gram n-gram matching.

---

## 1. Execution Flow

```
╔═ 1. INGEST & PERSISTENCE ══════════════════════════════════════════════════════════════════╗
║  Agent hook / CLI / MCP  ──▶  src/memory/memory.c + src/core/mirror.c                      ║
║                                  ├─▶ ~/XKS-memories/<harness>/<session>/*.md (atomic)      ║
║                                  └─▶ agents.art/ (MVCC super.0/super.1 + SHA3-512)         ║
║                                        ├─ meta_hot.idx, meta_ext.idx, hashes.idx, text.slab║
║                                        ├─ lex.inv (Okapi BM25 inverted index)              ║
║                                        ├─ vectors.f16 / vectors.q4 / vectors.bin           ║
║                                        └─ vocab.f16 / ngrams.f16 / mgrams.f16 / infini.idx ║
╚════════════════════════════════════════════════════════════════════════════════════════════╝
                                            │
                       Login rebuild: xksm-login-build.service (systemd --user)
                       `xksm login-build --warm-ram` syncs .md <-> Artichoke
                                            ▼
╔═ 2. TURN / HOOK RECALL (cli/harness.c: turn_context_eval + ptok_inject) ═══════════════════╗
║  Incoming prompt / tool call / generated text                                              ║
║       │                                                                                    ║
║       ▼                                                                                    ║
║  ┌─ Two-Tier Context-Heuristic Cache (src/cache/cache.c) ───────────────────────────────┐  ║
║  │ xksm__cache_set_context(): 64-bit token Bloom fingerprint (tok_sig64)                │  ║
║  │ Tier-0 L3-hot (<= 8 MiB) <-- promote/demote --> Tier-1 RAM buffer (<= 256 MiB)       │  ║
║  │ xksm__cache_recall_hot(): cached-first hits (popcount overlap, generation-checked)   │  ║
║  └──────────────────┬───────────────────────────────────────────────┬───────────────────┘  ║
║                     │ (main thread: uncached semantic + BM25)       │ (pthread: parallel)  ║
║                     ▼                                               ▼                      ║
║  ┌─ Hybrid Recall (src/retrieval/hybrid.c) ┐     ┌─ Disk N-Gram Worker (ngram_recall.c) ┐  ║
║  │ Q4-first SIMD scan (AVX2/SSE3/scalar):  │     │ Strictly F16 N-gram repair on NVMe:  │  ║
║  │   All memories: Rotated Q4 -> F16 rescor│     │   vocab.f16 + ngrams.f16 + mgrams.f16│  ║
║  │   >500k: 1-bit Binary -> Q4 -> F16      │     │   + infini.idx + live tail tier      │  ║
║  │ + Okapi BM25 (artichoke_lex.c) + RRF    │     │ Generation-guarded, serial fallback  │  ║
║  └──────────────────┬──────────────────────┘     └──────────────────┬───────────────────┘  ║
║                     └───────────────────────┬───────────────────────┘                      ║
║                                             ▼                                              ║
║  ┌─ Per-Token N-Gram Augmentation (Phase 18: stream.c + cli/harness.c: ptok_*) ─────────┐  ║
║  │ 1. Anchor & Dual-Cosine Gate: stopword/timestamp LUT + L2 ptok_vec_cos + echo filter │  ║
║  │ 2. Micro-Span Slicing: +-240..360 B aligned spans + [full: mem_XXXXXX] + U(t_i) trim │  ║
║  │ 3. KV Session Ledger & B*(q): once-per-session dedup, LOW<=600/MED<=1600/HIGH<=3000B │  ║
║  │ 4. Tiered Injection: aligned span (>=0.40), gloss/demand (0.26..0.40), drop (<0.26)  │  ║
║  └──────────────────────────────────────────┬───────────────────────────────────────────┘  ║
║                                             ▼                                              ║
║                       <xks-memory-reference> block injected into agent                     ║
╚════════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Core Subsystems and Code Map

Every runtime binary (`xksm`, `xksm-tui`, `libxksm.a`) is pure C17 + zero-dependency Rust
(for the TUI) with zero SQLite linkage.

| Subsystem | Source Files | Responsibility |
|---|---|---|
| **Artichoke Engine** | `src/artichoke/artichoke_store.c`, `artichoke_simd.c`, `artichoke_lex.c`, `artichoke_infini.c` | On-disk MVCC storage (`super.0`/`super.1` with SHA3-512), dense metadata/text/vector slabs, Okapi BM25 inverted index (`lex.inv`), adaptive F16 / Rotated Q4 / 1-bit Binary SIMD scans (`AVX2+FMA+F16C -> SSE3+F16C -> SSE3 -> scalar`), dynamic F16 n-gram tables (`ngrams.f16`, `mgrams.f16`), reversed-token Infini-gram suffix array (`infini.idx`) + live tail tier, and lock-free `telemetry.bin` SHM. |
| **Two-Tier Heuristic Cache** | `src/cache/cache.c`, `src/core/internal.h`, `src/core/xksm.c` | Software-budgeted Tier-0 L3-hot cache (`8 MiB` default, `l3_buffer_mb`) + Tier-1 RAM buffer (`256 MiB` default, `cache_mb`). Computes a 64-bit token Bloom fingerprint per record and per active turn; scores eviction candidates via branchless `popcount` overlap so turn-relevant entries survive and promote to Tier-0 while unrelated entries evict first. Validates store generation on every read to reject stale/deleted records. |
| **Hybrid & N-Gram Retrieval** | `src/retrieval/hybrid.c`, `lexical.c`, `ngram_recall.c`, `stream.c` | Reciprocal Rank Fusion (RRF) combining semantic cosine similarity, Okapi BM25, recency decay, and multi-order n-gram / Infini-gram scores. `stream.c` (`xksm_stream_*`) provides incremental per-token matching and fused F16 context-vector stepping. |
| **Semantic Embeddings** | `src/semantic/semantic.c`, `port.c`, `src/vector/*` | Host-local PPMI + randomized SVD word/bigram embeddings (`vocab.f16`) fused with character 3..5-gram SGD subword embeddings (`ngrams.f16`, strictly IEEE-754 F16, never Q4) and multi-order word n-grams (`mgrams.f16`). |
| **Memory Lifecycle & Mirrors** | `src/memory/memory.c`, `lifecycle.c`, `src/core/mirror.c`, `session.c` | Deduplicated ingestion, supersession lineage (`supersede` / `lineage`), state transitions, consolidation, physical zero-overwrite secure delete on `text.slab`, and atomic (`temp + fsync + rename`) plain-text `.md` mirroring in `~/XKS-memories/`. |
| **Post-Quantum Crypto & Backup** | `src/core/crypto.c`, `backup.c`, `sha256.c`, `verify.c` | Pure C17 FIPS 203 `ML-KEM-1024` + RFC 8439 `ChaCha20-Poly1305` (AVX2 8-block SIMD) + FIPS 202 `SHA3-512` (`XKSMENC3` container) over `.art` snapshots (`ARTARC01`), with private GitHub `<owner>/<repo>-keys` escrow. |
| **Closed-Loop Token Optimizer** | `src/opt/optimizer.c`, `src/retrieval/stream.c` | Statistical prompt compression `U(t_i)` protecting constraints/negation/numbers, JetBrains/ACON tool observation masking, calibrated `B*(q)` reasoning budget classification (`512` / `2,048` / `8,192`), speculative prefetch staging, and 5-signal PTECA output recurrence detection. |
| **Zero-F16C BF16 `d1` Runner** | `src/d1/d1_gguf.c`, `d1_tok.c`, `d1_forward.c`, `d1_kernels.c` | Pure C17 zero-copy GGUF BF16 loader, GPT-2 byte-level BPE tokenizer, 24-layer LFM3 forward pass, and BLIS-packed AVX2+FMA3 BF16->FP32 shift-convert kernels (`201.3 tok/s`, zero F16C, SSE3 fallback) for async garbage-vs-signal calibration (`xksm d1-decide`, `xksm d1-worker`). |
| **Harnesses, Hooks, HTTP & MCP** | `cli/harness.c`, `cli/main.c`, `src/api/http_server.c` | Pre-hook / post-hook / tool-hook handlers for Claude Code, Antigravity (`agy`), `omp` (with immutable KV-safe context ledger), Codex CLI, and Cursor; JSON-RPC MCP stdio server; local loopback HTTP API (`xksm serve --http`); dual-pool (verbal + code) budget allocation; concurrent disk n-gram worker; Phase 18 intelligent per-token micro-span augmentation. |
| **9-Tab Terminal UI (`dti-v`)** | `tui/src/main.rs`, `store.rs`, `ffi.rs`, `config_ui.rs`, `term.rs`, `dti/` | Zero-crate Rust TUI linked directly to `libxksm.a`: live Engine/L3/RAM/Disk/SIMD/Infini-Gram telemetry, memory browser, session manager, config editor, encrypted backup/restore/decrypt workflows, and Tab 9 (`9 Inspect`) 7-view Deep Token Inspection (`Live`, `Dossier`, `KV`, `Telem`, `Exp`, `Flow`, `Opt/Rec`). |

---

## 2a. N-Gram vs. M-Gram Delineation

`xksm` distinguishes retrospective **N-grams** (lookup keys) from predictive **M-grams** (lookup values):

| Property | N-gram ($G_n = (t_{i-n+1}, \dots, t_i)$) | M-gram ($G_m = (t_{i+1}, \dots, t_{i+m})$) |
|---|---|---|
| **Computational role** | Context identification (**lookup key**) | Associated continuation (**lookup value**) |
| **Direction** | Retrospective (preceding tokens) | Predictive (following tokens) |
| **Primary application** | Pattern recognition, retrieval | Drafting, continuation, augmentation |
| **Probability** | Context occurrence $C(G_n)$ | Conditional continuation $P(G_m \mid G_n) = C(G_n \oplus G_m) / C(G_n)$ |
| **On-disk mapping** | `vocab.f16` (1/2-gram), `ngrams.f16` (char 3..5), `mgrams.f16` (word 2/3/4-gram keys; legacy filename), `infini.idx` suffix key | `infini.idx` (`art_infini_lm_at` continuations $G_m \mid G_n$) and retrieved augmentation spans |

---

## 3. Memory and Storage Governance

`xksm` separates explicitly accounted software buffers from unlimited on-disk storage:

| Tier | Default Budget | Config / Env | What It Governs |
|---|---|---|---|
| **Tier-0 L3-Hot** | `8 MiB` (`1..32 MiB`) | `l3_buffer_mb` / `XKSM_L3_MB` | Software-budgeted hot Q4 vector prefetch window (`art_set_l3_budget`) and Tier-0 hot token/record cache (`xksm__cache_set_l3_limit`). |
| **Tier-1 Host RAM** | `256 MiB` (configurable to `4..16 GiB`, `0` = uncapped) | `cache_mb` / `XKSM_CACHE_MB` | Explicitly accounted per-handle record cache (`cache.c`) + cross-process `cache.shm` shared-memory slab. |
| **On-Disk Artichoke DB** | Unlimited (NVMe / SSD) | `~/XKS-memories/.index/agents.art/` | Authoritative binary slabs (`vectors.*`, `text.slab`, `lex.inv`, `vocab.f16`, `ngrams.f16`, `mgrams.f16`, `infini.idx`), mapped via `mmap` and served through the OS page cache. |
| **F16 N-Gram Residency** | `disk` (default) or `ram` | `ngram_residency` | Controls whether `ngrams.f16` / `mgrams.f16` stay NVMe disk-mapped (enabling concurrent `turn_ngram_worker` recall and uncapped dynamic growth) or are copied into RAM. **Q4 Database with F16 N-Gram Repair:** all memory vectors scan at Q4 (`vectors.q4`, or Binary -> Q4 above `500k`) so all n-grams (uni, bi, tri, quad, char `3..5`-gram, and Infini-gram) stay strictly **IEEE-754 F16** (never Q4) to repair Q4 quantization accuracy loss during recall. |

### Login Build User Service
`tools/install.sh` installs and enables `~/.config/systemd/user/xksm-login-build.service`
(`WantedBy=default.target`), which runs:
```sh
xksm login-build --warm-ram
```
on login to reconcile plain-text `.md` mirrors in `~/XKS-memories/` with the on-disk
Artichoke database and update derived indexes.

---

## 4. CLI Command Reference

### Store, Indexes, and Diagnostics
| Command | Function |
|---|---|
| `xksm init [store]` | Initialize an Artichoke store (`~/XKS-memories/.index/agents.art` by default). |
| `xksm info [store]` | Print schema version, record count, and cache capacity. |
| `xksm doctor` | Verify installed binaries, SIMD tier, store permissions, indexes, and agent hooks. |
| `xksm verify` | Cryptographically verify Artichoke superblocks, slabs, and hashes. |
| `xksm semantic [store]` | Build or update PPMI+rSVD word/bigram vectors (`vocab.f16`) and F16 n-grams. |
| `xksm lex-rebuild [store]` | Rebuild the native Okapi BM25 inverted index (`lex.inv`). |
| `xksm vec-quant [store]` | Rebuild orthogonal-rotated Q4 and 1-bit binary vector slabs from canonical F16. |
| `xksm sync-md` | Reconcile plain-text `.md` files in `~/XKS-memories/` with Artichoke. |
| `xksm login-build [--warm-ram] [--realtime]` | Full login sync + index update + optional RAM warmup / real-time dynamic expansion (invoked by systemd user service). |
| `xksm stream [--harness H] [--session S]` | Real-time per-token streaming Infini-gram + PTECA recurrence processor (`JSONL` per committed token). |
| `xksm opt` | Inspect closed-loop token optimizer telemetry (`U(t_i)`, observation masking, `B*(q)` distribution, recurrence). |
| `xksm d1-decide` / `xksm d1-worker` | Run zero-F16C AVX2+FMA3 BF16 `d1` relevance classification or drain the async correction queue. |
| `xksm serve --http 127.0.0.1:PORT` | Local loopback HTTP API (`/health`, `/stats`, `/recall`, `/search`, `/remember`, `/supersede`, `as_of`). |

### Search, Recall, and Inspection
| Command | Function |
|---|---|
| `xksm recall <query> [opts]` | Hybrid semantic + BM25 + recency recall. |
| `xksm search <query> [opts]` | Lexical / hybrid search across stored memories. |
| `xksm ngram-recall <query> [opts]` | Structured multi-order n-gram recall (`hybrid`, `ngram_bt`, `ngram_full` with Infini-gram). |
| `xksm explain <query>` | Show score breakdown (semantic, lexical, recency, n-gram) for a query. |
| `xksm context <query>` | Preview the exact formatted `<xks-memory-reference>` block for a query. |
| `xksm sessions` | List recorded agent sessions and turn counts. |
| `xksm transcripts` | Inspect or export session transcripts. |

### Lifecycle, Lineage, and Governance
| Command | Function |
|---|---|
| `xksm import <file> <ns>` | Import text/markdown documents into a namespace. |
| `xksm supersede <old_id> <text>` | Record a newer memory that supersedes an older ID while preserving lineage. |
| `xksm lineage <id>` | Display the full supersession chain for a memory ID. |
| `xksm state <id> <state>` | Transition memory lifecycle state. |
| `xksm consolidate` | Run memory consolidation pass. |
| `xksm forget <harness> <session>` | Securely delete a session (physical zero-overwrite on `text.slab` + mirror prune). |
| `xksm pause <harness> <0\|1>` | Pause or resume hook ingestion/recall for a harness. |
| `xksm sched` | Inspect or run the cost-aware maintenance scheduler. |

### Agent Harnesses, MCP, and Backup
| Command | Function |
|---|---|
| `xksm setup [harness\|--test all]` | Wire or verify hooks and MCP registrations (`claude`, `agy`, `omp`, `codex`, `cursor`). |
| `xksm hook <harness> <event>` | Execute a harness hook (reads event JSON on stdin, emits hook JSON on stdout). |
| `xksm mcp` | Run the stdio MCP server exposing `recall`, `search`, `remember`, `supersede`, `forget`, `sessions`, `stats`. |
| `xksm turn <harness> <args>` | Log a turn directly from any custom script or harness. |
| `xksm backup [--github\|--out file]` | Create an ML-KEM-1024 + ChaCha20-Poly1305 encrypted `.art` snapshot. |
| `xksm restore <source>` | Decrypt and restore an encrypted backup snapshot. |
| `xksm sync` / `xksm merge` / `xksm export` | Bi-directional encrypted sync, store merge, or plain export. |

---

## 5. Key Environment Knobs

| Variable | Default | Effect |
|---|---|---|
| `XKSM_HOME` | `~/XKS-memories` | Root directory for plain-text `.md` mirrors and `.index/agents.art/`. |
| `XKSM_L3_MB` | `8` (`1..32`) | Tier-0 L3-hot vector prefetch and hot record cache budget in MiB. |
| `XKSM_CACHE_MB` | `256` (up to `4096..16384`) | Tier-1 RAM record cache byte ceiling in MiB (`0` = uncapped). |
| `XKSM_PARALLEL_NGRAM` | `1` (on disk stores) | Set `0` to disable the concurrent disk n-gram worker thread in hooks. |
| `XKSM_PTOK_MIN_K` | `3` | Minimum token length for per-token n-gram anchor matching. |
| `XKSM_PTOK_MAX_OCC` | `8` | Maximum corpus occurrences for per-token n-gram anchors (drops boilerplate). |
| `XKSM_PTOK_SLICE` | `1` | `1` = token-aligned micro-spans (`+-240..360 B` + `[full: mem_XXXXXX]`); `0` = legacy complete memories (`>= 2,048 B` floor). |
| `XKSM_PTOK_TIER_MODE` | `gloss` | Tier-2 confidence (`0.26..0.40`) policy: `gloss` (`<= 120 B` 1-line summary) or `demand` (`0 B` local stage, promote on recurrence). |
| `XKSM_PTOK_CROSS_DEDUP` | `1` | Exclude `mem_id`s already emitted by `hook-context` or verified reasoning reuse (`0` disables). |
| `XKSM_PTOK_SESSION_DEDUP` | `1` | Persist `ptok_session_seen` in Artichoke KV so same-session turns never re-inject resident spans (reset on compaction). |
| `XKSM_PTOK_MIN_LOCAL_COS` / `MIN_TURN_COS` | `0.22` / `0.24` | Dual-cosine anti-polysemy floors (`ptok_vec_cos()` L2-normalized span + turn similarity). |
| `XKSM_PTOK_CHARS` | adaptive `B*(q)` | Explicit byte cap override; when unset, coupled to `B*(q)` (`LOW <= 600 B`, `MED <= 1,600 B`, `HIGH <= 3,000 B`). |
| `XKSM_FORCE_F16` | unset | Force exact F16 vector scans regardless of store size. |

---

## 6. Install, Build, and Test

### One-Command Source Install
```sh
git clone https://github.com/Lasimeri/xksm.git XKS-Memory
cd XKS-Memory
tools/install.sh
xksm doctor
```
`tools/install.sh` checks build tools (`cc`, `cmake`, `cargo`), compiles Release binaries into
`build-install/`, runs the full `ctest` suite (aborting install on any failure), installs
`xksm`, `xksm-tui`, and `artichoke` to `~/.local/bin`, wires installed agent harnesses, and
enables `xksm-login-build.service`. Pass `--no-test`, `--prefix DIR`, or `--no-<harness>` to
customize.

### Manual Build and Sanitizer Verification
```sh
# Release build + full test suite
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j8

# ASan + UBSan
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DXKSM_TUI=OFF \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all"
cmake --build build-asan -j && ctest --test-dir build-asan --output-on-failure -j8

# ThreadSanitizer
cmake -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DXKSM_TUI=OFF \
  -DCMAKE_C_FLAGS="-fsanitize=thread"
cmake --build build-tsan -j && TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan --output-on-failure -j8
```

### Legacy SQLite Migration
```sh
artichoke port ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art
artichoke verify-parity ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art --queries 100
```

---

## 7. Documentation Index
- [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) -- architectural invariants and Artichoke storage format
- [docs/EMBEDDING.md](docs/EMBEDDING.md) -- PPMI+rSVD, F16 subword n-grams, and SIMD quantization math
- [docs/AGENTS_INTEGRATION.md](docs/AGENTS_INTEGRATION.md) -- hook contracts, dual-pool recall, and MCP schema
- [docs/INSTALL.md](docs/INSTALL.md) -- cross-distro build, systemd user service, and uninstall
- [docs/CONTEXT_CACHE_TODO.md](docs/CONTEXT_CACHE_TODO.md) -- active two-tier cache and concurrency roadmap
- [docs/INFINI_UNBOUNDED_TODO.md](docs/INFINI_UNBOUNDED_TODO.md) -- unbounded Infini-gram and disk-only n-gram roadmap

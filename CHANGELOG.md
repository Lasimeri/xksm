# Changelog

## 1.0.0 - 2026-12-06

**Production v1.0.0 Release: Phase 18 Intelligent Per-Token Augmentation & KV-Cache Preservation (`-95.0%` Live KV Bloat Reduction), Closed-Loop Token Optimizer (`U(t_i)` Prompt Compression + JetBrains/ACON Tool Observation Masking + `B*(q)` Adaptive Reasoning Budget + 5-Signal PTECA Recurrence), Integrated 7-View Deep Token Inspection (`dti-v`) in TUI Tab 9 (`9 Inspect`), Cross-Process `cache.shm` Slab & `4 GiB` Real-Time Dynamic DB Expansion, Uncapped Session Recall Defaults, and BLIS-Packed AVX2+FMA3 BF16 `d1` Runner (`201.3 tok/s`).**

### Major Changes Since `v0.9.0`

- **Phase 18: Intelligent Per-Token Augmentation & KV-Cache Preservation (`d89b9fc`, `cli/harness.c`, `tests/cli_harness.sh`)**:
  - **Pillar 1 (Information-Theoretic Anchor Gate & Dual-Cosine Filter):** Consumes `stream.c` unigram frequency (`uni_occ`), Infini-gram probability (`inf_prob`), and per-position cosine (`mem_cos[i]`); filters stopwords, timestamps, and boilerplate via branchless LUTs; enforces L2-normalized `ptok_vec_cos()` (fixing cosine collapse on unnormalized `xksm_semantic_embed()` vectors) across both local span alignment (`span_cos >= 0.22`) and span-blended turn alignment (`eff_turn >= 0.24`); blocks zero-information verbatim prompt echoes; ranks via composite `local * turn * log2(1 + k) * IDF * recency`.
  - **Pillar 2 (Token-Neighborhood Micro-Span Alignment & Slicing):** Locates the exact matched `k`-gram byte offset inside each memory, snaps a tight `+-240..360 B` line/sentence micro-span tagged with `[full: mem_XXXXXX]` for lossless MCP retrieval, builds on-the-fly 128-dim `vocab.f16` span vectors, passes spans `> 320 B` through `xksm_compress_context()`, and preserves legacy complete-memory mode via `XKSM_PTOK_SLICE=0` (`>= 2,048 B` floor).
  - **Pillar 3 (KV-Cache Session Ledger & `B*(q)` Adaptive Budget):** Excludes `hook-context` `shown_ids` and verified `reuse_id` (`XKSM_PTOK_CROSS_DEDUP=1`), persists once-per-session `ptok_session_seen` in Artichoke KV (reset on `PreCompact` / compaction), caps every anchor to `<= 1` span, and couples payload ceilings to `xksm_estimate_budget()` (`LOW <= 600 B`, `0 B` on verified reuse; `MED <= 1,600 B`; `HIGH <= 3,000 B`).
  - **Pillar 4 (Tiered Confidence Injection):** High confidence (`>= 0.40`) emits aligned micro-spans; medium confidence (`0.26..0.40`) emits compact `<= 120 B` micro-glosses (`XKSM_PTOK_TIER_MODE=gloss`) or stages silently at `0 B` (`XKSM_PTOK_TIER_MODE=demand`) and promotes on entity recurrence; low confidence drops silently.
  - **Live 180k+ Store Interleaved CoW Verdict (`2567b2f` vs `d89b9fc`, 6 `PreTurn` probes):** Total payload cut from `27,500 B` (`66` hits) to `1,381 B` (`2` surgical hits), a **`-95.0%`** KV bloat reduction with `100.0%` elimination of stopword/timestamp noise and same-session repeat spam.
- **Closed-Loop Token Optimizer & 5-Signal PTECA Recurrence (`bd5aea9`, `2567b2f`, `src/opt/optimizer.c`, `src/retrieval/stream.c`)**:
  - Added model-free statistical prompt compression `U(t_i) = a*R + b*N + g*I + d*C - l*D` protecting constraints, negation, identifiers, and numbers; JetBrains/ACON tool observation masking retaining complete outputs in Artichoke while transmitting compact structured summaries (`95.9%` live cut observed in Tab 9); calibrated `B*(q) = min_b { b : P_hat(success | q, b) >= tau }` budget classifier (`LOW 512` / `MED 2,048` / `HIGH 8,192`); predictive speculative evidence prefetch cache; and 5-signal PTECA output recurrence detection.
  - Added `xksm opt` CLI inspection/benchmark subcommand and full `test_optimizer` suite.
- **Integrated 7-View Deep Token Inspection (`dti-v`) in TUI Tab 9 (`bd5aea9`, `cce7fb3`, `tui/src/dti/`)**:
  - Upgraded Tab 9 (`9 Inspect`) with all 7 passive read-only `dti-v` views (`1 Live`, `2 Dossier`, `3 KV`, `4 Telem`, `5 Exp`, `6 Flow`, `7 Opt/Rec`), `ARTTLM01` v4 hook-ring decoding (`Aug 64/64`), per-token micro-span F16 vector decoding, RFC 8259 redacted JSONL export (`0` plaintext leaks), and `--dump-tab opt` CLI verification.
- **Cross-Process `cache.shm` Slab, `4 GiB` RAM Cache & Real-Time Dynamic Expansion (`bfbc426`, `2567b2f`)**:
  - Added cross-process `cache.shm` shared-memory slab, unlocked `4 GiB` (`4096 MiB`) RAM cache capacity (up to `16 GiB` expanded mode), added `xksm login-build --realtime` dynamic slot-delta expansion (`art_infini_indexed_slots()`), and integrated BLIS-packed AVX2+FMA3 BF16 `d1` kernels (`201.3 tok/s`, zero F16C) with systemd user units `xksm-d1-worker.{service,timer}`.
- **Uncapped Session Recall Defaults (`d58a206`, `src/core/config.c`, `cli/harness.c`)**:
  - Removed the `max_per_session = 2` bottleneck and updated recall defaults (`turn_recall_min = 1`, `turn_recall_max = 8`, `turn_recall_budget = 4096`, `turn_recall_floor = 0.05`, `turn_recall_cooldown = 0`, `mmr_max_cos = 0.95`, `auto_rebuild_threshold = 250`).

## 0.9.0 - 2026-12-05

**Unbounded Linear-Time SA-IS Infini-Gram Engine (`infini.idx` v2), Full PTECA Cache-Safe Immutable Context Ledger (`omp` + Hook Event v4 + `.ledger` Hash Audit + `xksm stream`), Zero-F16C AVX2+FMA3 BF16 `d1` CPU Decision Runner, Calibrated `d1` Garbage Filter (`T_d1 = 0.72`), Model-Free Adaptive Retrieval Controller, Expanded `4..16 GiB` Q4 Cache Mode, Uncapped Ingest with `65,536`-Token Log-Decay Outbound Injection, and Local Loopback HTTP API.**

### Architecture & Features Since `v0.7.0`

- **Unbounded Linear-Time SA-IS Infini-Gram Suffix Array (`src/artichoke/artichoke_infini.c`, `infini.idx` v2)**:
  - Replaced depth-32 bounded multi-key quicksort with in-tree linear $O(N)$ integer-alphabet SA-IS (`sais_core`) over 2-pass 16-bit LSB radix coordinate compression.
  - Added FNV-1a 64 content-hash document deduplication in `corpus_collect` and `indexed_slots` snapshot metadata in v2 `art_infini_hdr` (`max_match_cap = 0`) so deduplicated trailing slots never leak into the live tail tier.
  - Eliminated `[32]` stack depth arrays in `view_walk`, `art_infini_match`, and `art_infini_lm_at` ($O(1)$ `walk_res` stack frame), replaced fixed 32-token windows with heap-grown rings in `src/retrieval/stream.c` and `cli/harness.c`, and applied `posix_madvise(POSIX_MADV_RANDOM)` to `infini.idx`, `ngrams.f16`, and `mgrams.f16`.
  - Measured on a 24,000,755-token / 176,269-doc store copy (3 reps): `3.526 / 3.364 / 3.174 s` build (median `3.364 s`), `501.1..502.1 MiB` peak RSS, `187 MiB` v2 `infini.idx`, and `1.13 / 1.15 us` average unbounded NVMe match latency.
- **PTECA Cache-Safe Immutable Append-Only Context Ledger & Telemetry (`PTECA_CACHE_TODO.md`)**:
  - `integrations/omp/xks-memory.ts`: persisted per-session immutable context ledger (`$XKSM_HOME/.ledger/omp/<session>.state.json`) re-inserts every frozen `xks-memory` block byte-identically after its anchor message, appends new evidence only at the tail, resets cleanly on `session_compact`, hooks `message_update` deltas to async `PostGen`, and logs hash-only audit lines (zero plaintext) to `$XKSM_HOME/.ledger/omp/<session>.jsonl`. Verified by `tests/omp_ledger.mjs` (CTest `omp_ledger`).
  - Hook Event v4 (`include/xksm.h`, `tui/src/ffi.rs`, `src/artichoke/artichoke_store.c`): added `block_len`, `block_tokens`, `phase`, and `block_sha256[32]` (`payload[1552]`, struct exact `2048 B` compile-time asserted in C & Rust) with automatic `telemetry.bin` v3->v4 shm upgrade.
  - Added `xksm stream [--harness H] [--session S]` CLI (`120-180 ns/token` JSONL per committed token), append-only hash-only hook ledger `$XKSM_HOME/.ledger/<harness>/<session>.jsonl`, and AGY `PreInvocation` `ptok_inject` consumption of `PostGen` pending evidence.
- **Zero-F16C BF16 `d1` Decision Runner & Calibrated Augmentation (`src/d1/`, `cli/main.c`, `cli/harness.c`)**:
  - Integrated zero-copy GGUF BF16 loader (`d1_gguf.c`), GPT-2 byte-level BPE tokenizer (`d1_tok.c`), 24-layer LFM3 non-causal forward pass (`d1_forward.c`), and weight-stationary AVX2+FMA3 BF16->FP32 shift-convert kernels (`d1_kernels.c`, `431.7 GFLOP/s` 8T GEMM, SSE3 fallback, zero F16C requirement).
  - Added `xksm d1-decide` and `xksm d1-worker`, calibrated garbage-vs-signal threshold `T_d1 = 0.72` (`XKSM_D1_PTOK_THRESH`, `d1:corr:<id>` model-free KV gate), and async per-hook correction queue (`<harness>:d1_correct_q`, drained by `xksm d1-worker`).
- **Adaptive Retrieval Controller, Expanded Cache, Uncapped Ingest, & Loopback HTTP API**:
  - Model-free query feature classifier in `turn_context_eval` adapts short-identifier cosine threshold and n-gram fusion weight while strictly honoring explicit `recall_code=0`.
  - Expanded Q4/record cache mode (`cache_mode = expanded` / `XKSM_CACHE_MODE=expanded`, dynamic `4..16 GiB` scaling while preserving `256 MiB` default).
  - Uncapped trace ingest (`XKSM_TRACE_MAX` default `0`, uncapped `tok_sig64`) and `65,536`-token outbound cap with octave exponential decay `2^(-((tok - 8192) / 8192))` above `8,192` tokens.
  - Local loopback HTTP API (`src/api/http_server.c`, `xksm serve --http 127.0.0.1:PORT`): `/health`, `/stats`, `/recall`, `/search`, `/remember`, `/supersede` (auto-hides old ID), and `as_of` temporal queries.
- **Concurrency Hardening**:
  - Fixed ThreadSanitizer-detected data race in `art_simd_detect()` (`src/artichoke/artichoke_simd.c`) by converting `static int cached` to `static _Atomic int cached`.
  - Verification: Release `32/32` PASS, ASan+UBSan `7/7` PASS, TSan `8/8` PASS, `cargo clippy -- -D warnings` `0` warnings.

## 0.7.0 - 2026-12-05

**Two-Tier Context-Heuristic Cache (`8 MiB` L3-Hot + `256 MiB` RAM), Q4-All-Memory Recall with Strictly F16 Multi-Order & Infini-Gram N-Grams, Per-Token Augmentation (`xksm_stream_*`), Concurrent Disk N-Gram Retrieval, Post-Quantum ChaCha20-Poly1305 Backups, 5-Harness Dual-Pool Recall, and Inline-Inspector 9-Tab `xksm-tui`.**

### Commit-by-Commit Summary Since `v0.6.0`
- `68c6aa0` -- Native Codex CLI hooks & MCP integration; refreshed Claude Code, AGY, and `omp` hook setup.
- `3664bfd` -- End-user hook status, live self-test (`xksm setup --test`), unwire, Codex rollout backfill & TUI Tab 7, and GitHub backup schedule config persistence.
- `6f0ce68`, `207e181` -- Delineated verbal and code RRF ranking pools with work-conserving quotas, dual-section recall emission, guarded headers, and reserved code char budget.
- `f1bb511` -- Hardened Artichoke XFS `fsync` durability, fixed `omp` base context attribution/revive, and stabilized `xksm-tui` recency goldens.
- `eee697c` -- Framed hook recall as historical data, dropped thinking/boilerplate noise, throttled `omp` `tool_result`, and enabled cross-harness code pool.
- `e6b3ad9` -- Phase 7 memory lifecycle & supersession lineage + Phase 12 cost-aware scheduler + pure C17 `ML-KEM-1024` + `ChaCha20-Poly1305` (zero AES-256).
- `45b3c5c`, `0510ee1` -- Multi-order F16 n-grams (`mgrams.f16` bi/tri/quad), reversed-token Infini-gram suffix array (`infini.idx`), structured `xksm ngram-recall`, expanded `telemetry.bin` v3, and expanded TUI.
- `58e05f9`, `456be78` -- Improved agent recall hooks, corrected cache telemetry, and clarified pre-tool recall display.
- `a0f4274` -- `xksm-tui` Tab 4 Live Hook Monitor selection follows the newest hook automatically.
- `c27208f` -- Infini-gram live tail tier: memories newer than `infini.idx` are matched immediately.
- `c2cf7e3`, `5e0759d` -- Real-time per-token augmentation of streamed text (`xksm_stream_*`) and PTECA cache-safe roadmap.
- `1427799` -- Per-token n-gram memory injection, unigram counts, and Infini-gram LM (`art_infini_lm_at`).
- `d56661d` -- Per-token block quality gates (`XKSM_PTOK_MIN_K=3`, `XKSM_PTOK_MAX_OCC=8`, FNV-1a 64 body dedup); TUI Tab 4 displays gates and Infini-gram tail tier.
- `bfb1c89` -- Cross-handle cache generation validation (`art_change_counter`), disk-default F16 n-grams, and parallel disk n-gram worker checkpoint.
- `0.7.0` release finalization -- Two-tier `8 MiB` L3-hot + `256 MiB` RAM context-heuristic cache (`tok_sig64` 64-bit Bloom + branchless `popcount` retention, `xksm__cache_recall_hot`), default concurrent disk n-gram worker, Q4-first memory recall keeping all n-grams strictly F16, inline bottom-half Hook Payload Inspector under Tab 4 Live Hook Monitor (zero modal overlay, zero Rust compiler warnings), and reworked `README.md`.

### Detailed Architecture Highlights (0.7.0)

- **Strict Tiered Memory Hierarchy (`8 MiB` L3 / `256 MiB` Host RAM / Unlimited Disk)**:
  - `l3_buffer_mb = 8` (`XKSM_L3_BYTES_DEFAULT = 8 MiB`, env `XKSM_L3_MB`): hard-caps the hot L3 Q4+Q4n working set at `<= 8 MiB` (`123,361` hot slots at `68 B/slot`) using `_MM_HINT_T0` prefetch + `POSIX_MADV_WILLNEED`, while cold overflow slots beyond `8 MiB` stream via non-temporal `_MM_HINT_NTA` + `POSIX_MADV_SEQUENTIAL` so cold scans cannot evict the `8 MiB` hot set from CPU L3 cache.
  - `cache_mb = 256` (`XKSM_CACHE_BYTES_DEFAULT = 256 MiB`, env `XKSM_CACHE_MB`): fixed `256 MiB` Host RAM buffer for cached hot records and query state.
  - Unlimited on-disk storage (`XKSM_MAX_SOURCE = 0`, `XKSM_MAX_TEXT = 0`): default live store root moved to `~/XKS-memories/.index/agents.art`.
- **Adaptive RWHT Orthogonal-Rotated Q4 + 1-Bit Binary KV Vector Database (`src/vector/quant.c`, `src/vector/store.c`, `src/artichoke/artichoke_store.c`)**:
  - Deterministic `128x128` Randomized Walsh-Hadamard Transform (`RWHT`, exact orthonormal `Q = H * D`, zero matrix storage, `O(D log D)` butterfly) applied to pack `vectors.q4` (`64 B/vec` symmetric int4), `vectors.q4n` (`4 B/vec` F32 norm), and `vectors.bin` (`16 B/vec` 1-bit sign).
  - AVX2 `vpmaddubsw` + `vpmaddwd` Q4 dot-product kernel + F16 exact rescoring of top candidates (`max(limit * 4, ceil(512 / nw), 128)` per worker so 1T and multi-thread lock identical `Recall@10`).
  - Automatic F16/Q4 crossover: uses F16 VEX scan whenever F16 outperforms Q4 (`active <= 32,768`), and switches transparently to L3-bounded Q4 + F16 exact rescoring above `32,768` vectors (`XKSM_VEC_SCAN=auto|f16|q4|bin`).
- **Active Context-Enhancing Dynamic F16 N-Grams (`64 MiB` Base -> Auto-Doubling 2x) & Dynamic Bigrams (`src/semantic/semantic.c`)**:
  - `ngrams.f16` starts at **`64.00 MiB` base** (`262,144` buckets x `128` IEEE-754 F16) and **grows dynamically by 2x (`64 -> 128 -> 256 MiB+`)** whenever active bucket fill exceeds `75%` as memories and vocabulary grow; stored **strictly in IEEE-754 F16 (never Q4)** and persists exact `active_buckets` and `total_ngram_tokens` in `art_ngram_hdr`.
  - Word bigrams (`w1\x1fw2` in `vocab.f16`) scale dynamically (`32,768 + vocab/3`, no fixed 32k cap); all vector slabs (`vectors.f16`/`q4`/`q4n`/`bin`), `vocab.f16`, `ngrams.f16`, and `lex.inv` grow dynamically as memories are added.
  - Optional residency via `ngram_residency = ram|disk` (`XKSM_NGRAM_MODE`, default `ram`), bit-identical (`memcmp == 0`) in both modes, actively fused on every embed (`0.85*vocab + 0.15*norm(ngram)` + OOV + bigrams).
  - Exact database & n-gram token inventory (`db_tokens_total`, `vocab_tokens_total`, `bigram_tokens_total`, `ngram_active_buckets`, `ngram_tokens_total`, `ngram_base_bytes`) exposed in `xksm_telemetry`, `xksm info`, and the redesigned 4-panel Tab `4 Engine` dashboard.
- **5-Harness Pre-Tool & Pre-Turn Dynamic Recall (DB + F16 N-Grams Only)**:
  - `omp` (`integrations/omp/xks-memory.ts`, stamped to all `~/.omp` profiles) now wires `tool_call` (`PreToolUse`, `4000 ms` non-blocking guard), `context` (`PreTurn` before every model call), `before_agent_start` (`UserPromptSubmit`), and error-inclusive `tool_result` (`PostToolUse`).
  - Recall reads strictly from Artichoke DB + F16 n-grams (never opens or reads plain-text `.md` files during recall; proved in `test_md_coherence` by deleting `.md` files before `omp PreToolUse`).
- **Cross-Process Lock-Free Telemetry & Hook Injection Ring (`telemetry.bin`, `cli/harness.c`)**:
  - `135,168 B` shared `mmap` file (`4096 B` `ARTTLM01` atomic counter header + `64 x 2048 B` lock-free ring buffer).
  - Records every vector scan (`f16` / `q4` / `bin`), scan latency, F16 n-gram embed/word/OOV/bigram hit counters, and verbatim hook injected payloads (up to `1623` UTF-8 bytes) across all harnesses (`agy`, `claude-code`, `omp`, `codex`, `cursor`, `context`).
- **Real-Time 9-Tab `xksm-tui` (`tui/`)**:
  - **Zero `#[allow(dead_code)]`** anywhere in the Rust codebase; passes `cargo clippy --all-targets -- -D warnings` with `0` warnings.
  - Upgraded **Tab 4 `4 Engine`**: dual-row 50/50 live `200 ms` monitoring dashboard with memory tiers (`L3 Hot Q4 / 8 MiB`, `Host RAM Buf / 256 MiB`, live `/proc` Process RSS + Host Avail RAM, `Disk Unlimited`, Plain-Text `.md` sync parity), real-time performance metrics (`GFLOP/s`, `Mvec/s`, rolling Read/Write I/O data rates, Recall hit rate / verbal vs code / MMR & gate drops / avg chars, 32-sample Scan/Recall/Hook sparklines, F16 n-gram `RAM <-> Disk` `N` toggle), and the live **DB Build & Login Service Monitor** (`build_state`, `phase 1..6`, progress bar, `items/s`, `KiB/s`, `systemd --user xksm-login-build.service` status, `M` `.md` sync, `R` full `.md -> DB` rebuild).
  - Upgraded **Tab 6 `6 Backup`**: paired **`[1] Backup & Encrypt`** and **`[2] Decrypt & Import`** sub-pages (`Left`/`Right`/`Space` switches pages) pairing ML-KEM-1024 + ChaCha20-Poly1305 encrypted backup/export/GitHub escrow with one-key `.enc` decryption (`D`), file/directory import (`I`), local/GitHub restore (`r`/`G`), merge (`m`), and `.md` sync (`M`).
  - New **Tab 9 `9 Hooks` (Live Hook Injection Monitor)**: real-time harness-filterable (`h`) event stream with latency sparkline and scrollable verbatim injected payload inspector (`Enter`/`Right`).
  - Upgraded **Tab 8 `8 Config`**: 20-key `config.ini` editor adding `cache_mb`, `l3_buffer_mb`, `ngram_residency`, and `max_per_session` / cache tuning.
  - Compact 80-column tab header (`74 <= 78` chars); verified with `25/25` Rust unit tests and `53/53` golden + `10/10` regression checks.
- **Zero-Data-Loss Plain-Text `.md` Source of Truth & Login Rebuild Service (`src/core/mirror.c`, `integrations/systemd/xksm-login-build.service`)**:
  - Every logged memory (harness turns AND standalone notes/CLI/MCP writes) is persisted atomically (`temp + fsync + rename`) as plain-text `.md` inside `~/XKS-memories` and actively synced with the Host RAM cache and Artichoke DB.
  - New CLI commands `xksm sync-md` and `xksm login-build [--force-rebuild] [--warm-ram]` (alias `rebuild-from-md`) reconcile `.md <-> DB`, auto-recover from total DB loss/crash, build semantic + F16 n-grams + RWHT Q4/Bin + `lex.inv`, and warm the `256 MiB` RAM cache + `8 MiB` L3 hot Q4 tail.
  - `tools/install.sh` automatically installs and enables `~/.config/systemd/user/xksm-login-build.service` (`WantedBy=default.target`) so every login after a restart or crash rebuilds/syncs the database and warms RAM.
- **5-Harness Pre-Turn Dynamic Recall & Contextual Coherence (`cli/harness.c`, `integrations/omp/xks-memory.ts`)**:
  - `omp` `context` hook now runs `PreTurn` before every model call using recent turn + conversation context (zero self-echo, append-only KV-cache safe); `tool_result` no longer skips error outputs; mid-turn queries across all 5 harnesses (`omp`, `agy`, `claude-code`, `codex`, `cursor`) stay anchored to both active step and prompt goal; `sanitize_excerpt()` + `coherent_cut()` strip nested `<xks-memory-reference>` wrappers and prevent mid-word truncation; verified by `test_md_coherence` (`21/21` crash recovery + `5/5` harness coherence).
- **Pure x86_64 Focus**: streamlined build, SIMD dispatch, and documentation strictly for x86_64 host CPUs.

## 0.6.0 - 2026-12-04

**Artichoke** zero-SQLite on-disk vectorized semantic database, 4-tier runtime F16 VEX SIMD
dispatch, native on-disk Okapi BM25 inverted index (`lex.inv`), standalone `artichoke`
migration & parity proof tool, single-file `.art` CNSA 2.0 snapshots, persistent `config.ini`,
and the complete 8-tab self-sufficient Rust TUI (`xksm-tui`).

- **Artichoke Zero-SQLite On-Disk Vectorized Semantic Database (`src/artichoke/`)**:
  - Completely replaces SQLite in runtime `libxksm.a`, `xksm`, and `xksm-tui`: runtime binaries
    have **zero SQLite linkage** (`ldd` clean) and static `musl` Linux builds require no SQLite
    amalgamation.
  - Directory layout (`~/XKS-memories/.index/agents.art/` or user-specified store path):
    - `super.0` / `super.1`: double-buffered 4 KiB MVCC ping-pong superblocks authenticated by
      FIPS 202 `SHA3-512` (zero-syscall cross-process generation monitoring via `mmap` and
      automatic torn-write rollback).
    - `meta_hot.idx`: 64-byte exact cache-line per-memory hot record (`id`, `ns_id`, `category`,
      `state`, `pinned`, `has_vec`, `text_off`, `text_len`, `importance`, timestamps,
      `source_id`).
    - `meta_ext.idx`: 16-byte cold source byte-range array (`source_off`, `source_len`).
    - `hashes.idx`: 96-byte cryptographic digest array (`SHA-256[32] || SHA3-512[64]` per
      memory).
    - `vectors.f16` (+ `vec_<id>.f16` for secondary models): 64-byte cache-line-aligned dense
      IEEE-754 F16 vector slabs.
    - `text.slab`: append-only UTF-8 memory texts with true physical zero-overwrite
      secure-delete on `forget`/`delete`.
    - `sources.idx`, `sources.slab`, `source_meta.slab`: immutable source evidence records and
      bodies.
    - `vocab.f16`: zero-copy `mmap` open-addressed F16 semantic vocabulary hash table + PC1 +
      SIF parameters.
    - `lex.inv`: native on-disk Okapi BM25 inverted index (`unicode61`+`_` tokenizer,
      lexicographically sorted dictionary, delta-varint `(slot, tf)` postings, binary-searched
      `term*` prefix expansion, live delta tail for O(1) instant inserts,
      `MATCH_ANY`/`MATCH_ALL`/`MATCH_RAW` with `AND`/`OR`/`NOT`/phrases/parens, 16-token
      `[bracket]` snippets).
    - `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock` (`flock` writer
      serialization; lock-free MVCC readers).
- **4-Tier Runtime F16 VEX SIMD Dispatch (`src/artichoke/artichoke_simd.c`)**:
  - Runtime CPUID dispatch selects `avx2+fma+f16c` (256-bit VEX `vcvtph2ps` + 4-way unrolled
    `vfmadd231ps` + 4-row simultaneous `art_dot4_f16_f32` + software prefetch) -> `sse3+f16c` ->
    `sse3` -> portable C17 `scalar`.
  - **Measured Ryzen 7 5800X ground truth (`96,910` real memories / `96,893` active 128-dim
    vectors)**:
    - On-disk size: `330.23 MiB` vs `426.41 MiB` SQLite (`-22.6%`).
    - Active F16 working set: `24.22 MiB` vectors + `6.05 MiB` `meta_hot` = `30.27 MiB` (fits
      inside Ryzen 7 5800X 32 MiB L3 cache).
    - Vector scan throughput: `0.442 ms/query` (`56.06 GFLOP/s`) on 4 threads, `1.500 ms/query`
      (`16.53 GFLOP/s`) on 1 thread.
    - F32 ground-truth vs F16 VEX parity: `max |dcos| = 0.000189`, `Recall@10 = 0.9960` over
      100 queries.
    - Native Okapi BM25 (`lex.inv`): `1.022 ms/query` vs `5.842 ms/query` SQLite FTS5 (`5.7x`
      faster), `94.0%` top-10 overlap.
- **Standalone `artichoke` Migration & Parity Tool (`tools/artichoke_port.c`)**:
  - The ONLY binary linking `libsqlite3` (opened strictly read-only).
  - Commands: `artichoke port <src.xksm> <dst_dir>`, `artichoke verify-parity <src.xksm>
    <dst_dir> [--queries N]` (4-stage mathematical parity proof), `artichoke inspect <dst_dir>`,
    and `artichoke bench <dst_dir> [--queries N] [--threads T]`.
  - Measured lossless port: `7.12s` total (`lex.inv` built in `0.60s`), `0` mismatches across
    `96,910` memories, `53,773` sources, `55,112` KV entries, `154` sessions.
- **Single-File `.art` Backups & CNSA 2.0 Integration**:
  - Consistent MVCC snapshots serialize into single-file `.art` archives (`ARTARC01` +
    `SHA3-512` trailer) consumed transparently by `xksm backup`, `xksm restore`, `xksm sync`,
    `xksm merge`, `xksm export --format jsonl|md|tree|db --encrypt`, zero-password GitHub
    private `-keys` escrow, and `xksm backup --schedule hourly|daily|weekly|off`.
- **Persistent Configuration (`~/.config/xks-memory/config.ini`, `src/core/config.c`)**:
  - Shared across CLI, hooks, MCP, and `xksm-tui` (env vars override `config.ini`):
    `turn_recall_min`, `turn_recall_max`, `turn_recall_k`, `turn_recall_budget`,
    `turn_recall_floor`, `turn_recall_cooldown`, `max_per_session`, `mmr_max_cos`,
    `recency_days`, `cross_harness` (`off|project|all`), `threads`, `embed_threads`,
    `cache_percent`, `auto_rebuild_threshold`, `github_repo`, `backup_schedule`.
- **Complete 8-Tab Self-Sufficient Rust TUI (`xksm-tui`, `0.6.0`)**:
  - Zero external Rust crates (std only, MSRV 1.75), zero SQLite linkage.
  - Expanded from 6 to 8 tabs so zero LLM setup is ever needed: `1 Sessions`,
    `2 Recall & Explain` (time bounds, cross-harness, `E` Explain Gate), `3 Memories`
    (`SHA-256` + `SHA3-512`), `4 Semantic & Engine` (Artichoke F16 SIMD tier, L3 residency,
    slab breakdown, BM25 rebuild, semantic rebuild/port), `5 Store & Migration`
    (SQLite->Artichoke port wizard, Verify, Mirror, Doctor), `6 Backup, CNSA 2.0 & Sync`
    (local/GitHub backup, `-keys` escrow, sync, disk export wizard, key manager, scheduler,
    restore/merge), `7 Harnesses & Setup` (one-key install/wire/pause/uninstall for Claude
    Code, AGY, `omp`, Cursor), and `8 Config & Tuning` (live editor for
    `~/.config/xks-memory/config.ini`).

## 0.5.0 - 2026-12-04

Post-quantum encryption (`ML-KEM-1024 + ChaCha20-Poly1305 + SHA3-512`), Schema v5
per-memory and per-archive `SHA3-512` integrity, seamless zero-password GitHub key escrow,
encrypted disk exports, bi-directional `xksm sync`, scheduled backups, retrieval diversity +
recency/time-range + cross-harness recall + `xksm explain`, and static zero-glibc Linux builds.

- **NSA CNSA 2.0 Post-Quantum Crypto (`src/core/crypto.c`, zero third-party deps)**:
  - Pure C17 **NIST FIPS 202** (`SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256`, `HMAC-SHA3-512`,
    `PBKDF2-HMAC-SHA3-512`), **RFC 8439** (`ChaCha20-Poly1305` with runtime x86_64
    `AVX2` 8-block SIMD acceleration and constant-time scalar fallback), and **NIST FIPS 203** (`ML-KEM-1024`
    Category 5 KeyGen/Encaps/Decaps with constant-time implicit rejection, cross-verified
    bit-for-bit against OpenSSL 4.1.0).
  - `XKSMENC3` chunked 64 KiB authenticated streaming file container supporting ML-KEM-1024
    asymmetric, PBKDF2-HMAC-SHA3-512 passphrase, and raw 256-bit keyfile modes.
- **Schema v5 per-memory & per-archive `SHA3-512`**:
  - Automatic v4 -> v5 migration adds `memory.sha3_512` (64 bytes) and backfills existing rows.
  - `xksm verify` recomputes and validates both SHA-256 and SHA3-512 for every memory; backups
    write and verify `SHA3-512SUMS` + `db_sha3_512` in `manifest.txt`.
- **Seamless GitHub Encrypted Backup, Disk Export, `xksm sync`, & `--schedule`**:
  - `xksm backup --github` encrypts with `ML-KEM-1024 + ChaCha20-Poly1305` by default (zero
    plaintext mirrors in backup repo, `--plain` to opt out), auto-provisioning a separate strictly
    private key-escrow repo (`<owner>/<repo>-keys`, `isPrivate: true`) so `gh auth login &&
    xksm restore --github` recovers seamlessly after total local data loss with zero passwords.
  - Encrypted disk export (`xksm export --format jsonl|md|tree|db --to PATH --encrypt` and
    `xksm export --decrypt --from FILE --to PATH`) with `.sha3-512` digest sidecars.
  - Bi-directional `xksm sync`, top-level `xksm merge`, and `xksm backup --schedule <hourly|daily|weekly|off>`.
- **Retrieval Quality & Observability**:
  - Per-session cap (`XKSM_MAX_PER_SESSION`, default `2`) + MMR cosine vector dedup
    (`XKSM_MMR_MAX_COS`, default `0.90`).
  - Time-range filtering (`--since` / `--before` on CLI & MCP `recall`) and recency weighting
    (`XKSM_RECENCY_DAYS`, default `30`).
  - Opt-in cross-harness recall (`XKSM_CROSS_HARNESS=off|project|all`, excluding `*-trace`).
  - `xksm explain` gate/diversity debugger showing exact candidate scores and PASS/DROP reasons.
- **Fixes & Portable Distribution**:
  - Fixed `xksm doctor` `omp` hook path detection (`~/.omp/agent/hooks/pre/xks-memory.ts`) and
    warning summary tally (`[INFO]` for optional uninstalled harnesses).
  - Added `XKSM_SQLITE_AMALGAMATION` CMake option and `tools/build-static-linux.sh` for 100%
    statically linked `musl` Linux `x86_64` binaries with zero glibc version coupling.

## 0.4.1 - 2026-12-04

Precision recall gating and bounded dynamic per-turn memory recall scaling across all agent
harnesses (`claude-code`, `agy`, `omp`, `cursor`, and CLI `xksm context`).

- **Dynamic per-turn recall sizing**: replaced static hit and character caps in
  `turn_context_block()` with bounded monotonic scaling relative to eligible gate-passing
  recalled memory count (`ncand`, after active-session exclusion):
  - Mid-turn defaults: `[XKSM_TURN_K_MIN=1..XKSM_TURN_K_MAX=8]` hits and
    `[900..XKSM_TURN_CHARS=4800]` chars.
  - Prompt-turn defaults: `[XKSM_RECALL_K_MIN=1..XKSM_RECALL_K_MAX=10]` hits and
    `[1200..XKSM_CONTEXT_CHARS=6000]` chars (clamped `<= 9500`).
  - Explicit `--k N` or `XKSM_TURN_RECALL_K` / `XKSM_RECALL_K` pins `k_min = k_max` for
    backward compatibility.
- **Corpus-scaled cosine + BM25 relevance gate**: enforced on both prompt turns
  (`XKSM_PROMPT_MIN_COS=0.50`) and mid-turns (`XKSM_TURN_MIN_COS=0.55`, pure-vector override
  `XKSM_TURN_HI_COS=0.78`, `XKSM_TURN_MIN_BM25` auto-scaled `15.0 / 6.0 / 0.0` by
  `built_memories`), removing unconditional BM25 bypass when vector embeddings exist.
- **Opt-in cooldown & signal cleanup**: disabled per-session injection cooldown by default
  (`XKSM_INJECT_COOLDOWN=0`, set `> 0` to opt in), stripped generic tool scaffolding/names/line
  numbers from `build_turn_query()`, and added same-project `cwd` affinity boost (`+0.06`
  cosine, excluding `/`, `/tmp`, and plain `$HOME`).

## 0.4.0 - 2026-12-04

Pure host-CPU SIMD engine, live-safe backup/restore/merge & enforced-private GitHub backup,
cross-distro installer & uninstaller, and hardened MSRV 1.75 Rust TUI with Tab 6 Backup.

- **Pure host-CPU SIMD dispatch**: runtime CPUID selection across `avx2+fma` -> `ssse3+sse3`
  -> `scalar` for vector scans, square-lattice int8 dots, and rSVD linear algebra; new public
  API `xksm_simd_name()` in `include/xksm.h`. Removed obsolete specialized co-processor
  backend plans; zero special hardware required.
- **Live-safe backup, restore, merge & diagnostics**:
  - New C ABI calls `xksm_backup()` (atomic WAL-free snapshot via `VACUUM INTO` with
    `sqlite3_backup` fallback, mode `0600`, SHA-256 report) and `xksm_merge_from()` (idempotent
    deduplicated merge by `(namespace, sha256)`).
  - New CLI commands: `xksm backup [DEST]`, `xksm backup --verify FILE`,
    `xksm backup --github` (creates/updates an enforced-private GitHub backup repo),
    `xksm restore SRC [DEST]`, `xksm merge SRC`, and `xksm doctor`.
- **C core hardening**: eliminated concurrent schema migration races, fixed thread-pool
  condition variable cleanup, hardened SHA-256/header C++ and NULL-input edge cases, and
  verified zero `-Werror` diagnostics across Release, ASan+UBSan, and TSan suites.
- **Rust TUI (`0.4.0`, MSRV 1.75, zero third-party crates)**:
  - Locked `tui/Cargo.lock` at `version = 3` and set `rust-version = "1.75"`; zero warnings
    under `cargo clippy --offline --locked --all-targets -- -D warnings`.
  - Added portable C17 POSIX shim `tui/src/termshim.c` (compiled into `libtermshim.a` with
    `-Werror` by `tui/build.rs`) handling `termios` raw mode, `TIOCGWINSZ`, `wcwidth`,
    `localtime_r`, `chmod`, and async-signal-safe `SIGTERM`/`SIGHUP`/`SIGQUIT` terminal restore.
  - Added Tab `6 Backup` (`B` local backup to `$XKSM_HOME/.backups/`, `V` verify backup,
    `M` merge from backup, `X` export session to `$XKSM_HOME/.exports/` with sanitized filenames
    and explicit `chmod 0600`, plus `xksm backup --github` guidance).
  - Displayed active host-CPU SIMD tier on Tab `5 Store`, added empty-store onboarding box,
    exact item counts in destructive confirmation prompts, cursor-aware input editing
    (`Left`/`Right`/`Home`/`End`/`Delete`/`Ctrl-W`), and background worker threads for slow
    operations (`b` build, `V` verify, `B` backup) with live elapsed time.
  - Fixed all verified bugs and panics: `XKSM_ENOTFOUND = 5` (was `2`), `Ctrl-W` multi-byte
    UTF-8 whitespace panic, delete-last-row OOB panic, `fmt_time` edge-value slice panics,
    stdin EOF / `POLLHUP` 100 % CPU busy-spin, `80x20` Help overlay border overflow, 6-tab
    right-border clipping, tab (`\t`) wrapping width mismatch, right-edge pending-wrap in
    `Screen::flush`, split multi-byte UTF-8 input across `read()` boundaries, bounded
    `detail_scroll`, auto-creation of missing `.index/` parent directory (`0700`), `reload_snap()`
    after every local mutation, `--version`/`-V`, and unknown `-x` option rejection.
- **Cross-distro installer, tools & integrations**:
  - `tools/install.sh`: added `--uninstall` (never touches `~/XKS-memories`), `--no-omp`,
    `--no-cursor`, option-value validation, `trap` temp cleanup, `CFLAGS`/`LDFLAGS`/`pkg-config`
    honoring in SQLite >= 3.42 probe with Debian 12 / Ubuntu 22.04 guidance, Cargo MSRV 1.75
    graceful fallback (`-DXKSM_TUI=OFF`), stale CMake cache invalidation, targeted `--no-test`
    build, POSIX pre-0.2 migration with `chmod 600`, atomic staged AGY plugin install with
    `agy plugin validate --strict`, auto-wired `omp` hooks + non-clobbering `mcp.json` merge,
    prefix stamping into wrapper scripts for off-`PATH` prefixes, surfaced Claude Code stderr,
    and explicit `export PATH` snippet.
  - `integrations/agy/`: added `scripts/xksm-agy-mcp` wrapper so AGY MCP works off `PATH`
    (validated with `agy plugin validate --strict --json`).
  - `integrations/claude-code/`: made `PreCompact` hook synchronous (`timeout: 15`) so cooldown
    reset cannot race the next turn.
  - `integrations/cursor/`: added dedicated Cursor 3.30+ hooks package (`hooks.json`,
    `scripts/xksm-cursor-hook`, `README.md`).
  - `tools/release-check.sh`: fixed silent TUI assertion bypass, added `--tag`/tool checks,
    Clippy, `xksm doctor`, backup/verify/restore, upgrade-in-place, and `--uninstall` checks.
  - `tools/port_words.sh` & `tools/port_build.c`: added `.zst`/`.xz` man-page support,
    POSIX-safe binary check, `DT_UNKNOWN` `lstat()` fallback, and `fwrite()`/`fclose()` checks.
  - Added `tests/install_smoke.sh` and extended `tests/xksm-tui.sh` with 5 regression suites.

## 0.3.0 - 2026-12-03

Per-turn vocab-vector context injection across agentic turns and native Antigravity CLI (`agy`) integration.

- Per-turn vocab-vector recall during inference (`cli/harness.c`): every agentic turn synthesizes a live turn query from recent tool/step activity anchored by the active prompt and queries the store's pre-calculated vocabulary vectors (`xksm_semantic_recall`: `semantic_vocab` + optional semantic port + int8 square-lattice scan + BM25 RRF) strictly within the active harness's namespace (`exclude_session = current`).
- Session-scoped injection cooldown tracker in `kv` (`<harness>:injected:<session>`, `XKSM_INJECT_COOLDOWN`, default 8 turns) prevents duplicate token bloat across consecutive steps while clearing automatically on compaction (`PreCompact` or AGY `CHECKPOINT` transcript entries) so compacted context is restored on the very next turn. Mid-loop turns gate on relevance (`XKSM_TURN_MIN_COS`, default 0.20; `XKSM_TURN_RECALL_K`, default 3; `XKSM_TURN_CHARS`, default 2400).
- Native Antigravity CLI (`agy`) plugin (`integrations/agy/`: `plugin.json`, `hooks.json`, `mcp_config.json`, `scripts/xksm-agy-hook`, `skills/xks-memory/SKILL.md`), validated with `agy plugin validate --strict`, installed to `~/.gemini/config/plugins/xks-memory/` by `tools/install.sh` (`--no-agy` to skip), and version-locked at CMake configure time.
- AGY hook lifecycle (`PreInvocation` injecting `injectSteps.systemMessage` on every agentic turn, `PostToolUse`, `PostInvocation`, `SessionStart`, `Stop` returning `{"decision":"allow"}`), AGY `transcript.jsonl` ingestion (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`, `CHECKPOINT`), and `xksm transcripts --harness agy` backfill from `~/.gemini/antigravity-cli/brain`.
- Claude Code plugin (`0.3.0`): `hooks.json` routes through `scripts/xksm-hook` and runs `PostToolUse` synchronously so per-turn `hookSpecificOutput.additionalContext` reaches inference on every tool step; `PreCompact` resets the session cooldown.
- Cursor 3.30 hook support in `cli/harness.c`: payloads with non-empty `cursor_version` automatically isolate under harness `cursor` (`beforeSubmitPrompt`, `postToolUse`, `stop`, `sessionEnd`, `preCompact`).
- Generic CLI: `xksm context --harness H [--session S] [--turn] [--k N] [--chars N]` exposes deduplicated per-turn recall to any harness.

## 0.2.0 - 2026-11-06

First tagged release, source only (no binaries). Install: `tools/install.sh` (docs/INSTALL.md).
The library, CLI, terminal interface and Claude Code plugin share one version.

- Repository created: license, project documents, directory layout.
- Phase 1: research notes, source matrix, design decisions D1-D11.
- Phase 2: CMake build, `libxksm` C ABI (`include/xksm.h`), schema v1 (source, memory, external-content FTS5 with secure-delete, change log), ordered migrations with refusal of newer stores, `xksm init|info|version`, schema test.
- Checksums: SHA-256 (32-byte schema columns) with a run-time-selected SHA-NI kernel and a portable scalar kernel; FIPS and OpenSSL cross-checked; benchmark `bench_sha256`. SHA-512 (CPU and batched CUDA) was built, measured and replaced; measurements kept in `reports/sha512-2026-11-06.md`.
- Memory API: `xksm_memory_add` (RFC 3629 UTF-8 validation, CRLF and whitespace normalization, SHA-256 checksum, per-namespace dedup returning `XKSM_EXISTS`), `xksm_memory_get`, `xksm_memory_free`, `xksm_memory_delete` (one transaction; change log keeps id and action only). Test proves deleted text leaves the database file and WAL.
- Cached prepared statements; `xksm_memory_add_batch` (one transaction, per-item status, all-or-nothing on I/O failure); `bench_insert`; measurements and FTS5 cost ablation in `reports/insert-2026-11-06.md`.
- Tier-1 RAM record cache: capacity 25 % of the records (ceil(records / 4)), read-through, CLOCK eviction, delete propagation, `xksm_cache_stats`; `bench_get`; `reports/cache-2026-11-06.md`.
- Explicit import: `xksm_import_file`, `xksm_import_buffer`, `xksm import <store> <file>...`; text and Markdown chunking (paragraph packing to 1024 bytes, headings start chunks, UTF-8 safe splits), source dedup by SHA-256, provenance byte ranges, one transaction per import; real-text measurements in `reports/insert-2026-11-06.md`.
- Optional RAM ceiling for the record cache: `xksm_cache_set_byte_limit` (off by default); stats report bytes in use.
- Record cache size settable from 5 % to 50 % of the records (`xksm_cache_set_percent`, default 25 %).
- Vector kernels (f32 AVX2/FMA, square-lattice int8 AVX2, scalar references) and `bench_vector`; lattice scan + exact rerank measured 2.90x to 3.09x faster than the exact scan at recall@10 1.0 on placeholder data.
- CPU worker pool (POSIX threads), settable 1 to 128 (`xksm_set_threads`, `xksm_get_threads`); parallel exact and square-lattice top-k; `bench_threads`; suite clean under ThreadSanitizer.
- Lexical search: `xksm_search`, `xksm search <store> <words>...`; quoted terms, ANY/ALL/RAW modes, BM25 order with id tiebreak, active memories only, namespace and category filters, snippets; two-stage filtering (2.0x at p50); `bench_search`; `reports/search-2026-11-06.md`.
- Vector store: schema v2 (`memory_vec`, migrated from v1), `xksm_vector_put`, `xksm_vector_search` (lattice scan on the worker pool, exact rerank, filters, deletion propagates). Fixed a data race in lazy CPUID dispatch found by ThreadSanitizer.
- Roadmap phase 16: Claude Code integration (hook + MCP tool) as the final goal.
- Hybrid retrieval: `xksm_hybrid_search` (reciprocal rank fusion, k = 60, list weights, per-hit ranks and scores from each list).
- Benchmarks: `bench_wiki` (MediaWiki XML slice import), `eval_retrieval` (recall@k and MRR against a ground-truth query set); first quality baseline in `reports/retrieval-quality-2026-11-06.md`.
- Semantic model without a neural network (`xksm_semantic_build`, `xksm_semantic_embed`, `xksm semantic`): PPMI + randomized SVD + SIF; schema v3; evaluation modes `vec` and `hybrid` in `eval_retrieval`.
- OpenCL GPU backend for the semantic model's randomized SVD (auto-detected; CPU fallback); `bench_semantic`; LeakSanitizer suppression for OpenCL driver allocations (`tests/lsan.supp`).
- Comparison harness `embed_llama` (llama.cpp GGUF embedding models, opt-in) and `eval_retrieval` modes `qvec` / `qhybrid`; measured against nomic-embed-text-v2-moe Q4_0 in `reports/semantic-2026-11-06.md`.
- `static_gguf`: static embeddings from a GGUF model's token table (own GGUF parser, Q6_K dequantization, Unigram tokenizer verified against llama.cpp), row-error comparison between GGUF files; measured in `reports/semantic-2026-11-06.md`.
- Distillation tool `distill_llama` (static token table from a llama.cpp embedding model, one forward pass per token on the GPU), All-but-the-Top and nearest-neighbour probes in `static_gguf`; measured: no gain on this task, reasons in `reports/semantic-2026-11-06.md`.
- `relate_llama`: query expansion with an embedding model restricted to the store vocabulary; `eval_retrieval` mode `xhybrid` (lexical on original queries, vectors on expanded ones).
- Semantic port: `tools/port_build` (offline, GPU) and model-free expansion `xksm_semantic_port_load` / `xksm_semantic_embed_expanded` with script and code buckets; vector-backend interface (`src/vector/backend.h`).
- Semantic build runs on the CPU by default: pool-parallel AVX2/FMA Gram, CholQR2 and projections (SVD 3.320 s -> 0.449 s on a Ryzen 7 5800X, retrieval identical); the OpenCL GPU path is opt-in (`gpu` = 1 or 2).
- Default recall setup: `xksm_semantic_recall` and `xksm recall` (hybrid: BM25 on the typed query + RRF with the vector scan over the port-expanded query, every content word); `xksm_semantic_port_set` / `xksm port` record the port in the store (kept across rebuilds); option `unknown_only` replaces `known_too`.
- docs/EMBEDDING.md: complete reference of the embedding and recall system; tools/port_words.sh: reproducible local word list for the port.
- Import of JSON, JSONL and CSV (records rendered as `path: value` lines, strict parsing with line and column errors, provenance per record).
- Agent harness memory (D24): Claude Code plugin (hooks + MCP server), omp extension, generic `xksm turn` / `xksm context`, `xksm transcripts` backfill, session registry (`xksm sessions`, `xksm forget`, `xksm pause`); every turn stored with exact time, role and session, embedded at once; schema 4 (kv, session).
- Mapped index snapshots for vectors and port targets (D25): UserPromptSubmit 0.17 to 0.18 s on 150,951 memories.
- Function words dropped from ANY lexical queries (D26): BM25 5.4x faster on large stores, paraphrase MRR up 18 to 44 %.
- `xksm-tui` terminal interface (D27); `tools/install.sh` installs the application to ~/.local with memories kept in ~/.local/share/xksm; README rewritten with benchmark and accuracy tables.
- Two 4-core pools (recall, embedding); parallel co-occurrence and PPMI, counting-sort CSR, concurrent BM25 + vector branches in recall (D28): table build 17.18 -> 11.02 s on 150,973 memories, recall 0.16-0.18 -> 0.14 s; omp MCP server config (integrations/omp/mcp.json).
- `xksm-tui`: Memories view (every namespace, newest first, paged), help overlay, 5 s auto-refresh with live counts, notes, file import (never into a harness namespace), session export to Markdown (mode 600); library `xksm_memory_count` (live, across processes) and `xksm_memory_ids`; fixed: MCP `stats` and the rebuild decision used a per-process counter that missed other processes' inserts.
- `xksm-tui` 0.2.0: no terminal crates (D29): own raw-mode, input and diff-rendering layer in `tui/src/term.rs`; 35 % less CPU than the ratatui build on the same session.
- Memories in `~/XKS-memories` (D30): `.index/agents.xksm` plus one folder per session with `session.md` and a file per turn, written live; `xksm mirror`; forget and delete remove the files; `tools/install.sh` moves stores from the old location.
- Live updates (D31): `xksm_change_counter` (library); `xksm-tui` polls it every 200 ms and reloads every list on screen (selection kept, new rows marked `+`, statistics from a per-change snapshot); async `PostToolUse` hook stores tool calls and results during a turn (plugin 0.2.0).
- `xksm-tui` test harness: headless screen + `--script` / `--snapshot` key-script runner; `tests/xksm-tui.sh` (golden screens, UTF-8 and C locale); unit tests of the terminal layer (`cargo test`); CMake builds and tests the TUI against the same tree's library (`XKSM_TUI`, off in sanitizer builds).
- Integrity (D32): `xksm_sha256_digest`, `xksm_source_sha256`, `xksm_file_matches`, `xksm_verify`, `XKSM_ECORRUPT`; `xksm verify`; the TUI shows and re-checks the SHA-256 of an open memory, its source and its session file, `V` verifies the store. Turn lists newest first, search `o` newest / best first.
- Release setup: one version for the library, CLI, TUI and plugin, enforced at configure time; `tools/install.sh` checks requirements (SQLite >= 3.42 with FTS5 by a compiled probe), runs the tests before installing, works without Ninja, installs the TUI built by CMake; `tools/release-check.sh` (install from a clean clone or a release tarball into a scratch prefix, locally); `docs/INSTALL.md` (install and recovery).

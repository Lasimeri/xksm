# Roadmap

States: `todo`, `wip`, `done (verified: <how>)`.

| Phase | Deliverable | State |
|---|---|---|
| 0 | Repository, license, project documents | done |
| 1 | Research notes, source matrix, design decisions | done (verified: historical Phase 1 FTS5 baseline in `docs/RESEARCH.md`, later superseded by Artichoke `lex.inv` in v0.6.0) |
| 2 | CMake build, `libxksm` C ABI (`include/xksm.h`), versioned storage format | done (verified: ctest schema/store checks, `-Werror` zero diagnostics) |
| 3 | Persistent storage, explicit import (text, Markdown, JSON, JSONL, CSV), chunking, dual hashing (`SHA-256` + `SHA3-512`), dedup, RAM cache | done (verified: `test_memory`, `test_cache`, `test_import`, `test_structured` incl. 3,000 mutations under ASan+UBSan; SHA-256 SHA-NI 2.369 GB/s; PDF and opt-in Latin-1 transcoding remain optional future work) |
| 4 | Native on-disk Okapi BM25 inverted index (`lex.inv`), structured filters, stop-word drop | done (v0.6.0; verified: `test_lexical`, `1.022 ms/query` vs `5.842 ms/query` SQLite FTS5 (`5.7x` faster), `94.0%` top-10 overlap on 96,910 real memories) |
| 5 | Model-free semantic embeddings (PPMI + rSVD + SIF -> `vocab.f16`, word bigrams, active F16 subword `ngrams.f16` in RAM or Disk, adaptive RWHT Q4 + 1-bit Binary + F16 slabs under `8 MiB` L3 / `256 MiB` RAM / unlimited disk) | done (v0.6.0-v0.7.0; verified: `test_vector`, `test_vecstore`, `test_vec_quant`, `test_ngrams`, `test_linalg`, `test_semantic`, `test_ocl`, ASan+UBSan `7/7`, TSan `5/5`; F16 n-grams never Q4, RAM/Disk bit-identical (`memcmp == 0`), active fusion `0.85*vocab + 0.15*ngram` + OOV + bigrams; automatic F16/Q4 crossover with `8 MiB` L3 NTA cold streaming) |
| 6 | Hybrid retrieval, RRF (`k = 60`), per-session cap, MMR cosine dedup, recency weighting, time bounds, opt-in cross-harness recall, `xksm explain` | done (v0.5.0-v0.6.0; verified: `test_hybrid`, `cli_harness`, `xksm explain`, TUI Tab `2 Recall & Explain`) |
| 7 | Consolidation, correction, supersession, forgetting | done (verified: `test_lifecycle`, ASan+UBSan, TSan; lazy `lineage.idx` 32B/slot zero-migration slab, atomic `xksm_memory_supersede`/`consolidate`/`set_state`/`chain`, point-in-time `as_of_us` across lexical+vector+hybrid pre/post `lex.inv` rebuild, SIMD cosine `xksm_consolidate_auto`, CLI `supersede`/`lineage`/`state`/`consolidate`, MCP `supersede`/`forget`/`as_of`) |
| 8 | Context assembly, local loopback HTTP API (`xksm serve --http`), llama.cpp offline port integration | done (v1.0.0; verified: bounded dynamic per-turn context assembly + Phase 18 micro-span augmentation, local loopback HTTP API `src/api/http_server.c` with `/health`, `/stats`, `/recall`, `/search`, `/remember`, `/supersede`, `as_of`, and offline `.port` expansion) |
| 9 | Complete 9-tab real-time self-sufficient Rust TUI (`xksm-tui`, std only, zero crates, zero SQLite, portable C17 `termshim.c`, MSRV 1.75) | done (v1.0.0; verified: all 9 tabs incl. `4 Engine` real-time L3/RAM/Disk + Q4 + F16 n-gram + build monitor, `8 Config` editor, and `9 Inspect` 7-view Deep Token Inspection `dti-v` backed by lock-free `ARTTLM01` v4 `telemetry.bin`; zero Clippy warnings, `tui_unit` + `xksm-tui` 100% PASS) |
| 10 | Pure host-CPU 4-tier F16 VEX + AVX2 Q4/Binary SIMD dispatch (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`), SHA-NI, AVX2 8-block ChaCha20-Poly1305 | done (v0.6.0-v0.7.0; verified: runtime CPUID parity across all 4 tiers + RWHT Q4/Bin SIMD kernels; strict `8 MiB` L3 `_MM_HINT_T0` hot tail + `_MM_HINT_NTA` cold overflow streaming; zero specialized hardware required) |
| 11 | Optional GPU acceleration (OpenCL rSVD done; future CUDA backend optional) | wip: OpenCL GPU rSVD done (opt-in, `test_ocl` parity `2.52e-07`); CUDA optional future |
| 12 | Worker pools, tiered caches (`8 MiB` L3 / `256 MiB` RAM / unlimited disk), cost scheduler | done (verified: `test_scheduler`, `test_vec_quant`, ASan+UBSan, TSan; 7-stage EWMA cost model, branchless 256-byte LUT code-identifier classifier skipping port expansion, persisted hardware F16 SIMD serial-vs-parallel crossover calibration `N*`, cost-gated dispatch + soft `budget_us`, Tier-1 `256 MiB` RAM cache + `8 MiB` L3 hot Q4 cap, `Stop`-hook `lex.inv` tail watchdog, CLI `sched`/`lex-rebuild`) |
| 13 | Post-quantum encryption (`ML-KEM-1024 + ChaCha20-Poly1305 + SHA3-512`, `XKSMENC3`), single-file `.art` (`ARTARC01`) backup/restore/sync/merge/export, zero-password `-keys` GitHub escrow, scheduled backups, static `musl` Linux builds | done (v0.5.0-v0.6.0; verified: `test_crypto`, `test_backup`, `cli_harness`, `tools/build-static-linux.sh`, `tools/install.sh` + `--uninstall`, `tests/install_smoke.sh`, `tools/release-check.sh`) |
| 14 | Artichoke zero-SQLite on-disk vectorized semantic database & standalone `artichoke` migration/parity tool | done (v0.6.0-v0.7.0; verified: zero SQLite in `libxksm`/`xksm`/`xksm-tui`; live store converted in `~/XKS-memories/.index/agents.art` with `vectors.f16`/`q4`/`q4n`/`bin`, `vocab.f16` + bigrams, `ngrams.f16`, `lex.inv`, `telemetry.bin`) |
| 15 | Persistent configuration (`~/.config/xks-memory/config.ini`) & documentation overhaul | done (v0.6.0-v0.7.0: shared 20-key `config.ini` across CLI, hooks, MCP, and TUI Tab 8; complete human-readable documentation pass) |
| 16 | Agent harness integrations (Claude Code, AGY, omp, Codex, Cursor 3.30+, generic CLI) + live hook payload telemetry | done (verified: Claude Code plugin, AGY native plugin strict-validated, `omp` auto-wired hooks + non-clobbering MCP merge, Codex/Cursor 3.30+ hooks, live `telemetry.bin` payload capture monitored in TUI Tab `9 Hooks`) |
| 17 | Adaptive retrieval controller, closed-loop token optimizer, explicit temporal memory semantics (validity, supersession, "as of"), local loopback HTTP API, zero-F16C BF16 `d1` worker | done (v1.0.0; verified: closed-loop `src/opt/optimizer.c`, `cache.shm` cross-process slab, BLIS BF16 `d1` runner/worker `201.3 tok/s`, temporal `lineage.idx`, and `src/api/http_server.c` shipped in `v1.0.0`; optional external `omp-gpu` `D.3` live-proxy evidence remains post-1.0) |
| 18 | Intelligent Per-Token Augmentation & KV-Cache Preservation (eliminate stopword/polysemy bloat, switch from whole-memory dumps to token-neighborhood aligned micro-spans, once-per-session dedup, and `B*(q)` adaptive caps) | done (verified: Options 1-4 implemented in `cli/harness.c`; Release `33/33` incl. `cli_harness` `185/185`, ASan+UBSan `31/31`, TSan `31/31`, Clippy `0` warnings; live 180k+ store CoW BEFORE/AFTER `27,500 B` -> `1,381 B` (`-95.0%`), `100%` stopword/timestamp & same-session repeat elimination; Option 5 contextual `d1` remains optional future enhancement) |

PDF import is planned after Phase 3 and depends on choosing a permissively licensed extractor.

---

## Phase 18: Intelligent Per-Token Augmentation & KV-Cache Preservation Options

### Current Bottlenecks Diagnosed (`cli/harness.c:1342-1821`, `src/retrieval/stream.c:389-449`)
1. **Discarded per-token signals:** `stream.c` already computes `a.uni_occ`, `a.inf_prob` ($P_{\text{infini}}(t_i \mid t_{<i})$), `a.ctx_cos`, and `a.mem_cos[i]`, yet `ptok_cb` gates only on `matched_len >= 3 && occurrences <= 8` and `ptok_rank` sorts by `(k DESC, occ ASC, cos DESC)` with no cosine floor.
2. **Stopword / low-IDF triggering:** Function-word 3-grams occurring `<= 8` times across 180k+ memories fire off-domain memories.
3. **Polysemy blindness:** Lexical n-gram hits are not gated against both local token-position context and global turn/workspace topic vectors, letting homonyms hijack slots.
4. **Whole-memory dumping & oversized ceiling:** `XKSM_PTOK_CHARS` defaults to `65,536` bytes (`~16,384` tokens), decay only engages past `8,192` tokens, and `ptok_format` dumps entire raw memories (`complete memory or nothing`).
5. **Same-session re-injection spam & fail-open static `d1` gate:** With `turn_recall_cooldown = 0`, repeated `PreInvocation` calls inside a turn re-inject identical `mem_id`s already present in the KV prefix; `ptok_format` does not exclude `mem_id`s already emitted by `hook-context`; `d1:corr:<id>` is fail-open on unlabeled memories and query-independent.

### Optimization Options

#### Option 1: Information-Theoretic Anchor Gate + Dual-Cosine Filtering (Pure C17 SIMD, `< 0.5 ms`, Zero LLM)
- **Content + Surprisal Trigger:** Require the matched $k$-gram to contain `>= 2` content tokens (branchless stopword LUT filter, length `>= 3`, or technical identifiers with `_`, `/`, `.`, or digits) AND anchor surprisal $I_i = -\log_2 P_{\text{infini}}(t_i \mid t_{<i}) \ge T_I$ or anchor rarity `a.uni_occ <= max_uni`.
- **Dual-Cosine Gate (Anti-Polysemy):** Require BOTH local token-position alignment (`a.mem_cos[i] >= T_local`, e.g. `0.28`) AND global turn/workspace alignment (`cos(vec(mem_id), vec(turn_query + cwd)) >= T_turn`, e.g. `0.24`).
- **Composite Ranking Score:** Replace lexicographic `(k, occ, cos)` ordering in `ptok_rank` with:
  $$\text{Score}(t_i, m) = \text{cos}_{\text{local}}(t_i, m) \cdot \text{cos}_{\text{turn}}(q, m) \cdot \log_2(1 + k) \cdot \text{IDF}_{\text{gram}} \cdot \text{recency}(m)$$

#### Option 2: True Token-Neighborhood Micro-Span Alignment & Slicing (Pure C17 SIMD, `~1-2 ms`, `-85% to -95%` KV Bloat)
- **Local Span Extraction:** Locate the exact byte offset of the matched $k$-gram inside `mem.text` and extract only a tight `±240..360 B` window snapped to line/sentence boundaries, tagged with `mem_XXXXXX` for lossless on-demand MCP retrieval.
- **Span-to-Span Vector Alignment:** Build an on-the-fly 128-dim local vector for the `±16`-token candidate window directly from `vocab.f16` (AVX2 sum, `< 20 us`/candidate) and gate on `cos(local_prompt_window_at_pos, local_mem_window_at_match)` instead of smeared whole-document centroids.
- **`U(t_i)` Compression Fallback:** Pass any surviving span exceeding `320 B` through `xksm_compress_context()` (`src/opt/optimizer.c`) conditioned on the matched token + surrounding clause, preserving hard constraints, numbers, and symbols.

#### Option 3: KV-Cache-Aware Session Ledger + Adaptive `B*(q)` Budget Scaling
- **Once-Per-Session Delta Dedup:** Persist emitted `ptok` `mem_id`s per session in Artichoke KV (`ptok_session_seen`, reset on compaction/shrink) so mid-turn `PreInvocation` calls never re-inject memories already resident in the immutable KV prefix.
- **Cross-Block Deduplication:** Pass `hook-context` emitted `shown_ids` from `turn_context_eval()` into `ptok_inject()` so `per-token-ngram` never duplicates memories already emitted on the same turn.
- **`B*(q)` Coupled Ceilings:** Replace the static `65,536 B` `XKSM_PTOK_CHARS` default with adaptive ceilings driven by `xksm_estimate_budget()`:
  - `LOW (512)`: max `1..2` token anchors, `<= 600 B` total (`0` on verified reuse hit).
  - `MED (2,048)`: max `3` token anchors, `<= 1,600 B` total.
  - `HIGH (8,192)`: max `5` token anchors, `<= 3,000 B` total.
  - Hard per-anchor cap: at most `1` best-aligned span per qualifying token position.

#### Option 4: Tiered Injection (Micro-Gloss vs Aligned Span vs Demand-Paged Pointer)
- **High Confidence (`dual_cos >= 0.45` + rare technical anchor):** Emit the `240..360 B` aligned micro-span anchored to the token.
- **Medium Confidence (`0.28 <= dual_cos < 0.45`):** Emit either a compact 1-line micro-gloss (`<= 120 B` + `mem_XXXXXX` pointer) or stage locally via `xksm_stream_prefetch_stage()` (`0` cloud tokens) and promote only if the entity recurs on the next step.
- **Low Confidence (`< 0.28`):** Drop silently (`0` bytes emitted).

#### Option 5: Contextual BF16 `d1` Span Verification (Zero-Latency Async On `PostGen`, Opt-In Sync On `PreTurn`)
- **Async `PostGen` Queue (Zero User-Perceived Latency):** Have `xksm d1-worker` (`201.3 tok/s` AVX2+FMA3 BF16, zero F16C) score pending extracted micro-spans against the exact `(token_ngram, local_prompt_clause)` pair via `d1_decide_noul`, caching `(hash(gram + turn_ctx), mem_id) -> p_yes` in KV for O(1) lookup on the next pre-hook.
- **Opt-In Sync Gate (`XKSM_D1_PTOK_SYNC=1`):** On `UserPromptSubmit` only (never mid-turn tool loops), verify the top `2..3` micro-spans live (`~400-700 ms` total) before emission.

### Target Profiles & Acceptance Gates

| Profile | Modules Combined | Target Sync Overhead | Target Payload / Turn | Acceptance Gate |
|---|---|---|---|---|
| **Recommended Default (Model-Free C17)** | Options `1 + 2 + 3` | `< 1.5 ms` | `0 .. 1,600 B` (`-90%` to `-98%` vs `65 KiB` cap) | `0` stopword-only triggers, `0` same-session duplicate `mem_id` re-injections, `>= 0` KV prefix breaks (`cachewatch`), Release + ASan + TSan 100% PASS |
| **Tightest KV-Cache Mode** | Options `1 + 2 + 3 + 4` | `< 1.5 ms` | `0 .. 800 B` | Mid-confidence hits emit `<= 120 B` micro-gloss or stage locally (`0` cloud tokens) until confirmed |
| **Maximum Precision Hybrid** | Options `1 + 2 + 3 + 4 + 5` | `< 1.5 ms` sync (`d1` async) | `0 .. 1,200 B` | Contextual `d1_decide_noul` precision audited on live replay corpus via TUI Tab 9 View 6/7 |

### Measured Verification (Options 1-4 Implemented in `cli/harness.c`)
- **Live 180k+ Memory Store Interleaved CoW Probe (6 `PreTurn` probes, BEFORE `2567b2f` vs AFTER Phase 18):**
  - `1_kv_t1` (first turn, technical query): `3,001 B` (`17` hits) -> `699 B` (`1` aligned micro-span, `cos=0.67`, `-76.7%`)
  - `2_kv_t2` (repeat turn, same session): `3,001 B` (`17` hits) -> `0 B` (`0` hits, `-100.0%` via once-per-session KV ledger)
  - `3_stop_ts` (stopwords + ISO timestamp): `15,634 B` (`26` hits) -> `0 B` (`0` hits, `-100.0%` garbage eliminated)
  - `4_v1_release` (general release prompt): `526 B` (off-domain) -> `0 B` (`0` hits, `-100.0%`)
  - `5_tech_shm` (`ring buffer with atomic`): `1,113 B` (off-domain `qwen` curl) -> `0 B` (`0` hits, `-100.0%`)
  - `6_tech_d1` (`d1_bf16_infer` / `src/d1`): `4,225 B` (`4` hits) -> `682 B` (`1` aligned micro-span, `cos=0.48`, `-83.9%`)
  - **Total across 6 probes:** `27,500 B` (`66` hits) -> `1,381 B` (`2` surgical hits), **`-95.0%`** KV payload reduction.
- **Gates:** Release CTest `33/33` (`33.35 s`, `cli_harness` `185/185`), ASan+UBSan `31/31` (`50.88 s`), TSan `31/31` (`100.06 s`), `cargo clippy --all-targets -- -D warnings` `0` warnings.
- **Key Fixes Landed:** True L2-normalized `ptok_vec_cos()` for unnormalized `xksm_semantic_embed()` vectors, zero-information verbatim prompt echo filter, span-blended `eff_turn` scoring, `XKSM_PTOK_SLICE=0` legacy budget floor (`>= 2,048 B`), and `XKSM_PTOK_TIER_MODE=gloss|demand` Tier-2 recurrence promotion.

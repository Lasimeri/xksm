# XKS-Memory PTECA Architecture & Detailed Implementation Plan
## Per-Token External Contextual Augmentation (Multi-Order Bi / Tri / Quad / Dynamic Infini-Gram Engine)

- **Date:** 2026-12-05
- **Target System:** Pure x86_64 C17 (`libxksm` / Artichoke zero-SQLite MVCC) + Rust `xksm-tui` (zero external crates, zero `allow(dead_code)`) + 5 Agent Harnesses (`omp`, `agy`, `claude-code`, `codex`, `cursor`)
- **Live Store:** `~/XKS-memories/.index/agents.art` (`171,263+` memories, `8 MiB` L3 hot Q4 / `256 MiB` Host RAM / Unlimited Disk, `64 MiB` base dynamic F16 n-grams)

---

## 1. Research Foundation (Synthesized From Primary Papers)

Every mechanism in this plan adapts verified mechanisms from primary literature into a provider-independent, zero-model-weight-modification, pure C17 host-CPU architecture:

| Paper / Source | Core Mechanism Extracted | Concrete XKS-Memory / Artichoke Adaptation |
|---|---|---|
| **Over-Tokenized Transformer** (`arXiv:2501.16975`, Huang et al. 2025; Image 1 & 2) | Per-token multi-order over-encoding `x_i = E_1(t_i) + E_2(t_{i-1}, t_i) + E_3(t_{i-2}, t_{i-1}, t_i) + E_4(...)` before transformer attention, active across prefill, reasoning, and final output | Multi-order IEEE-754 F16 n-gram embedding slabs (`vocab.f16` unigrams + dynamic word bigrams, trigrams, quadgrams + `ngrams.f16` `64 MiB` base dynamic 2x subword F16 table) fused per-token on every input and generated token |
| **Infini-gram** (`arXiv:2401.17377`, Liu et al. 2024; Image 1 & 3) | Suffix array over tokenized corpus enabling exact unbounded variable-length `k_i`-gram matching, occurrence counting, and document retrieval in milliseconds | Memory-mapped tokenized suffix array (`infini.idx`: `uint32_t` token stream + `uint32_t` memory-id map + sorted suffix array) inside Artichoke supporting exact `O(k_i log N)` longest-suffix variable-length matching per token position |
| **Infini-gram mini** (`arXiv:2506.12229`, Xu et al. 2025) | Compact byte/token FM-index (`0.44x` raw corpus size) enabling tokenizer-independent exact substring matching across arbitrary provider tokenizers | Complementing token-level suffix array with tokenizer-agnostic character/subword F16 n-grams (`ngrams.f16`, `64 MiB` base -> auto-2x) and normalized lowercase token IDs so `omp`, `agy`, `claude-code`, `codex`, and `cursor` share one provider-independent index |
| **REPLUG** (`arXiv:2301.12652`, Shi et al. 2023) | Retrieval-augmented black-box LMs: treat the LLM as frozen/unmodified and prepend retrieved contextual evidence directly into the API request | Harness-level pre-call context injection (`<xks-memory-reference>`) strictly sourced from Artichoke DB + F16 n-grams (never reading plaintext `.md` files during recall) |
| **In-Context RALM** (`arXiv:2302.00083`, Ram et al. 2023) | Retrieval stride `s` trading off retrieval frequency vs compute during sequential generation; smaller strides yield higher accuracy by tracking immediate generation context | Per-turn and per-step retrieval stride across `omp` (`before_agent_start`, `tool_call`, `tool_result`, `context`, `message_end`, `turn_end`), `agy` (`PreInvocation`), `claude-code`, `codex`, and `cursor`, plus active generated-token re-indexing between reasoning/tool/output steps |
| **FLARE** (`arXiv:2305.06983`, Jiang et al. 2023) | Forward-looking active retrieval: inspect newly generated text/reasoning and actively retrieve external context to ground the next generation step | Generation-stage per-token n-gram extraction on assistant/reasoning/tool-output messages (`message_end` / `turn_end` / `PostToolUse`) seeding forward-looking multi-order queries for the immediately following model invocation |
| **DRAGIN** (`arXiv:2403.10081`, Su et al. 2024) | Real-time Information Needs Detection (RIND): dynamically detect high-entropy/novel terms across the full context window rather than only the last few words | IDF / entropy-weighted per-token scoring + bidirectional n-gram lookup over the full known prompt + recent conversation + generated turn tokens |
| **LLMLingua-2** (`arXiv:2403.12968`, Pan et al. 2024) | Token-importance-based prompt compression preserving high-information tokens within tight context budgets | Bounded dynamic context budget (`[cap_min..cap_max]`), `sanitize_excerpt()` wrapper stripping, `coherent_cut()` boundary snapping, and MMR cosine dedup so injected context maximizes signal per token |
| **Oh My Pi (`omp`) Hook API** (`can1357/oh-my-pi`, verified in `~/.local/bin/omp`) | Lifecycle hooks: `before_agent_start`, `tool_call` (`emitToolCall` -> `{ additionalContext }`), `tool_result`, `context` (`emitContext` -> `{ messages }`), `message_end`, `turn_end`, `session_compact`, `agent_end` | Full ingest + pre-tool + pre-model-call + post-generation loop wired in `integrations/omp/xks-memory.ts` across all `~/.omp` profiles |

---

## 2. Mathematical & Structural Specification

### 2.1 Per-Token Multi-Order Lookup Keys (Ingest & Generation)
For every tokenized position `t_i` (both incoming prompt/tool tokens and newly generated reasoning/assistant tokens), construct four independent contextual lookup keys (plus bidirectional lookahead when full input is available):

```text
B_i = (t_{i-1}, t_i)                     [Bigram,   order 2, weight w_2 = 0.15]
T_i = (t_{i-2}, t_{i-1}, t_i)            [Trigram,  order 3, weight w_3 = 0.25]
Q_i = (t_{i-3}, t_{i-2}, t_{i-1}, t_i)   [Quadgram, order 4, weight w_4 = 0.30]
I_i = (t_{i-k_i+1}, ..., t_i)            [Dynamic Infini-gram, k_i >= 2, weight w_inf = 0.30]
```

And compute the per-token multi-order F16 context-enhanced embedding (Over-Tokenized Transformer style):
```text
x_i = E_1(t_i) + a_sub * E_sub(t_i) + a_2 * E_2(B_i) + a_3 * E_3(T_i) + a_4 * E_4(Q_i)
```
All embedding tables (`vocab.f16`, `ngrams.f16`, `mgrams.f16`) remain strictly **IEEE-754 F16 (NEVER Q4)** so multi-order phrase & subword precision is preserved while Q4 + 1-Bit Binary accelerates large-scale vector pre-screening under the strict `8 MiB` L3 hot cap.

### 2.2 Contextual Fusion & Ranking Formula
For every candidate memory `d` surfaced by per-token multi-order lookup:
```text
S_i(d) = w_2 * R_2(d) + w_3 * R_3(d) + w_4 * R_4(d) + w_inf * R_inf(d)
S'_i(d) = S_i(d) * F(d) * C(d)
```
- `R_2, R_3, R_4`: IDF-weighted normalized match relevance for bigrams, trigrams, and quadgrams.
- `R_inf`: length- and rarity-weighted dynamic infini-gram match relevance (`log2(1 + k_i) / log2(2 + occurrences)`).
- `F(d)`: freshness / recency decay (`exp(-ln(2) * age_days / recency_half_life_days)`) + active state validity.
- `C(d)`: task compatibility (same-project CWD boost + F16 multi-order embedding cosine similarity).
- Default normalized fusion weights: `w_2 = 0.15`, `w_3 = 0.25`, `w_4 = 0.30`, `w_inf = 0.30`.

### 2.3 On-Disk Artichoke Binary Slabs (100% Dynamic Growth, Zero Fixed Ceilings)
1. **`ngrams.f16`** (`ARTNGR01`, `64 B` header + F16 table):
   - Starts at **`64.00 MiB` base** (`262,144` buckets x `128d` F16), auto-doubling 2x (`64 -> 128 -> 256 MiB+`) whenever active bucket fill exceeds `75%`.
   - Stores character 3..5-gram F16 embeddings trained via 6-epoch SGD + exact `active_buckets` and `total_ngram_tokens`.
2. **`mgrams.f16`** (`ARTMGR01`, `128 B` header + open-addressed F16 multi-order word n-gram hash table):
   - Stores dynamically scaled **Word Bigrams (order 2)**, **Word Trigrams (order 3)**, and **Word Quadgrams (order 4)** with exact corpus frequency (`count`), IDF weight, and unit-normalized **IEEE-754 F16** 128-dim phrase embeddings (derived from real rSVD word vectors + contextual co-occurrence).
   - Grows dynamically with corpus size (`cap = base + vocab_unigrams`, power-of-2 hash table, zero fixed ceiling).
   - Optionally pinned in Host RAM or zero-copy `mmap` on disk (follows `ngram_residency = ram|disk`, always F16).
3. **`infini.idx`** (`ARTINF01`, `128 B` header + compact tokenized corpus + sorted suffix array + memory-ID offset map):
   - Tokenized corpus array `uint32_t tok[N]` (interned 32-bit FNV-1a/vocab token IDs across all active memories),
   - Memory-ID mapping `uint32_t doc[N]` (or compact `doc_starts[M+1]` binary-searched in `O(log M)` for `0.25x` overhead!),
   - Sorted suffix array `uint32_t sa[N]` built in `O(N log N)` via parallel radix/prefix-doubling or 2-key radix + quicksort over token spans (bounded match depth `MAX_INFINI_LEN = 32` tokens so suffix sorting runs in `< 1.5 s` on 23M tokens!).
   - Query time per token position: `O(k_i log N)` exact longest-suffix match returning `(matched_length, occurrences, top_memory_ids[])`!
   - Grows dynamically on rebuild (`xksm semantic` / `xksm login-build`) and supports incremental delta matching on newly added memories!

---

## 3. Extremely Detailed Phased To-Do List

### Phase A: Audit & Fix ALL Conflicting Keybinds in `xksm-tui`
- [ ] **A1.** Audit every global keybind (`key()` lines 4013-4052) against every tab-local handler (`sessions_key`, `recall_key`, `memories_key`, `engine_key`, `hooks_key`, `store_key`, `backup_key`, `harnesses_key`, `config_key`).
- [ ] **A2.** Fix **Conflict 1**: Guard global `Key::Char('R')` with `if !matches!(a.tab, Tab::Engine | Tab::Backup)` so Tab 4 `R` (`login-build --force-rebuild`) and Tab 6 `R` (`Restore`) are NEVER swallowed by global reload.
- [ ] **A3.** Fix **Conflict 2**: Unify Tab 6 Page 1 & Page 2 keybinds so `m` = Merge and `M` = `sync-md` consistently on BOTH pages; ensure `r` = Restore and `G` = GitHub Restore have zero ambiguity.
- [ ] **A4.** Fix **Conflict 3**: Update `HELP` overlay and every tab's footer hint bar to accurately show non-conflicting keybinds (incl. `F5` / `r` reload, Tab 4 `Q` vs `q`, Tab 6 `Left`/`Right`/`Space` page toggle, Tab 9 `h` filter).
- [ ] **A5.** Add Rust unit test `no_global_vs_tab_keybind_conflicts` in `tui/src/main.rs` asserting mathematically that no global key handler shadows any tab-local keybind without an explicit tab exclusion guard.

### Phase B: Multi-Order Bi / Tri / Quad F16 N-Gram Embeddings (`mgrams.f16`) & Dynamic Infini-Gram Index (`infini.idx`)
- [ ] **B1.** Define binary headers `art_mgram_hdr` (`ARTMGR01`, `_Static_assert == 128`) and `art_infini_hdr` (`ARTINF01`, `_Static_assert == 128`) in `src/artichoke/artichoke_internal.h`.
- [ ] **B2.** Implement dynamic multi-order word n-gram extraction & F16 persistence (`art_mgrams_write`, `art_mgrams_lookup`, `art_mgrams_embed`) supporting **Order 2 (Bigrams)**, **Order 3 (Trigrams)**, and **Order 4 (Quadgrams)** in `src/artichoke/artichoke_store.c` and `src/semantic/semantic.c`:
  - Dynamic capacity scaling with corpus size (no fixed ceiling),
  - F16 embeddings stored strictly in IEEE-754 F16 (never Q4),
  - Per-order counts (`bigram_count`, `trigram_count`, `quadgram_count`) and token totals (`bigram_tokens`, `trigram_tokens`, `quadgram_tokens`) persisted in `art_mgram_hdr`.
- [ ] **B3.** Implement compact dynamic **Infini-gram Suffix Index (`infini.idx`)** in `src/artichoke/artichoke_infini.c` (wired into `CMakeLists.txt` & `art_db`):
  - Indexes the entire active tokenized corpus into `uint32_t tok[N]`, `uint64_t doc_starts[M+1]` + `int64_t doc_ids[M]`, and `uint32_t sa[N]` sorted lexicographically up to `32` tokens deep,
  - Supports `art_infini_match(db, const uint32_t *toks, size_t ntoks, size_t pos, art_infini_hit *out)`: finds the **longest matching dynamic `k_i`-gram suffix** ending at position `pos` (bidirectional/forward lookahead optional), returning `matched_len`, `occurrences`, and up to `K` distinct `mem_id`s in `O(k_i log N)`,
  - Zero-copy `mmap` read-only on query, atomic write + reload on build, dynamic growth with corpus size.
- [ ] **B4.** Upgrade `sem_embed_text()` (warm, cold, and expanded paths in `src/semantic/semantic.c`) to perform **real Over-Tokenized multi-order F16 embedding fusion**:
  `x_i = E_1(t_i) + 0.15*E_sub(t_i) + 0.45*E_2(B_i) + 0.60*E_3(T_i) + 0.75*E_4(Q_i)`
  recording exact per-token embedded/recalled multi-order counters atomically in `telemetry.bin`.

### Phase C: Structured N-Gram Recall Engine & MCP `recall` Tool Integration
- [ ] **C1.** Implement public C API `xksm_ngram_recall()` in `include/xksm.h` + `src/retrieval/ngram_recall.c`:
  - Supports selectable structured recall modes:
    - `XKSM_NGRAM_MODE_BT` (**Bigrams + Trigrams ONLY**: intentional structured lookup over $B_i$ and $T_i$ with normalized weights `w_2 = 0.375, w_3 = 0.625`, pure DB + F16 n-grams),
    - `XKSM_NGRAM_MODE_FULL` (**Full PTECA Multi-Order**: Bi + Tri + Quad + Dynamic Infini-gram with normalized fusion `S'_i(d) = (w_2 R_2 + w_3 R_3 + w_4 R_4 + w_inf R_inf) * F(d) * C(d)` using `0.15 / 0.25 / 0.30 / 0.30` weights, bidirectional context, and recency/compatibility weighting).
  - Returns per-hit structured metadata: `mem_id`, fused `score`, `bi_hits`, `tri_hits`, `quad_hits`, `infini_hits`, `infini_max_len`, `infini_occ`, `per_tok_embeds_matched`, and clean excerpt.
- [ ] **C2.** Upgrade MCP `recall` tool (`cli/harness.c` `xksm_cli_mcp`) to accept optional `mode` parameter (`"hybrid"` default | `"ngram_bt"` bigrams+trigrams only | `"ngram_full"` bi+tri+quad+infinigram structured recall) AND expose a dedicated CLI subcommand `xksm ngram-recall [--mode bt|full] [--harness H] [--limit K] <query>`.
- [ ] **C3.** Update MCP `recall` tool JSON schema (`tools/list` in `cli/harness.c`) so every LLM harness (`agy`, `claude-code`, `omp`, `codex`, `cursor`) discovers `mode: "hybrid" | "ngram_bt" | "ngram_full"` natively.

### Phase D: Real-Time Per-Token Ingest & Generation-Stage Context Enhancement Across Harnesses
- [ ] **D1.** Upgrade `turn_context_eval()` in `cli/harness.c` to run **PTECA Per-Token Multi-Order Contextual Fusion** alongside hybrid BM25 + Q4->F16 vector recall:
  - Tokenizes the turn (prompt + recent context + tool input/output), executes per-token `(B_i, T_i, Q_i, I_i)` lookup against `mgrams.f16` + `ngrams.f16` + `infini.idx`,
  - Boosts/merges high-specificity tri/quad/infini-gram memory hits via RRF + `S'_i(d)` before final MMR dedup & dynamic budget selection,
  - Actively counts & records **injected per-token embeddings** and **recalled per-token embeddings** into `telemetry.bin`.
- [ ] **D2.** Wire **Generation-Stage Per-Token Enhancement** (`PostGen` / `turn_end` / `message_end` / `PostToolUse`):
  - Add `PostGen` event handling in `cli/harness.c`: when the harness streams/finishes generated assistant or reasoning tokens, `xksm hook` runs per-token multi-order n-gram extraction on the generated tokens, records `pteca_tokens_generated` + `pteca_per_tok_embeds_injected` + `pteca_per_tok_embeds_recalled`, folds the generated turn into Artichoke's live vectors/Q4/Bin immediately, and caches high-signal forward-looking context keys (FLARE/DRAGIN style) for the immediately following pre-reasoning/pre-tool/output invocation!
- [ ] **D3.** Upgrade `integrations/omp/xks-memory.ts` (and stamp to all 4 `~/.omp` profiles) to wire:
  - `before_agent_start` (Ingest / Prefill per-token recall),
  - `tool_call` (`PreToolUse`, `4000 ms` non-blocking guard),
  - `tool_result` (`PostToolUse`, including errors),
  - `context` (`PreTurn` before every model call with full bidirectional recent message context),
  - `message_end` / `turn_end` (Generation-stage per-token indexing + forward-looking context refresh across reasoning & primary output tokens!).

### Phase E: Per-Token Embedding & Multi-Order Telemetry (`telemetry.bin` v3 + `xksm-tui` Tab 4 & Tab 9)
- [ ] **E1.** Expand `art_telem_hdr` (still exact `4096 B`, `_Static_assert == 4096`, seamless in-place v2 -> v3 upgrade preserving all counters) and `xksm_telemetry` with:
  - `mgram_bigrams`, `mgram_trigrams`, `mgram_quadgrams`, `mgram_bytes`
  - `trigram_tokens_total`, `quadgram_tokens_total`
  - `infini_tokens_indexed`, `infini_bytes`, `infini_queries_total`, `infini_max_match_len`
  - `pteca_tokens_ingested`, `pteca_tokens_generated`
  - `pteca_per_tok_embeds_injected`, `pteca_per_tok_embeds_recalled`
  - `pteca_bi_hits`, `pteca_tri_hits`, `pteca_quad_hits`, `pteca_infini_hits`
- [ ] **E2.** Display ALL per-token multi-order n-gram & PTECA telemetry cleanly in `xksm-tui` Tab 4 (`4 Engine`, zero clipped lines, zero `#[allow(dead_code)]`, zero Clippy warnings) and show per-hook per-token bi/tri/quad/infini hits in Tab 9 (`9 Hooks`).

### Phase F: Comprehensive Automated Testing, Live Store Rebuild & Full Verification
- [ ] **F1.** Add `tests/test_pteca.c` (wired into `CMakeLists.txt` + ASan+UBSan + TSan) proving:
  - Bi-, Tri-, Quad-, and Dynamic Infini-gram training, dynamic growth, and exact variable-length `k_i >= 5` matching,
  - Structured MCP `recall` tool `mode: "ngram_bt"` (bigrams + trigrams only) AND `mode: "ngram_full"` (bi + tri + quad + infini-gram),
  - Per-token ingest & generation-stage `PostGen` enhancement and exact `pteca_per_tok_embeds_injected` / `pteca_per_tok_embeds_recalled` telemetry counters,
  - Strict DB + F16 n-gram context sourcing (never reading `.md` files).
- [ ] **F2.** Verify `tui_unit` (incl. `no_global_vs_tab_keybind_conflicts`), regenerate & pass `53/53` TUI goldens + `10/10` regressions, pass Release CTest (`29/29`), ASan+UBSan, TSan, Clippy `--all-targets -- -D warnings`.
- [ ] **F3.** Install live (`tools/install.sh --no-test`), rebuild `~/XKS-memories/.index/agents.art` (`xksm semantic && xksm lex-rebuild`) to generate live `mgrams.f16` (bi/tri/quad F16) + `infini.idx` (dynamic infini-gram suffix array) + `128 MiB` dynamic `ngrams.f16`, benchmark live latency & recall, verify `xksm doctor` (`0 failed, 0 warnings`), `ZERO_DEAD_CODE_ALLOW=PASS`, `ZERO_ARM_AUDIT=PASS`, `ZERO_AES_REPO_AUDIT=PASS`, and update all project docs.

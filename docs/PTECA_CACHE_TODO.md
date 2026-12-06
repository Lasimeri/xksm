# Per-token n-gram context augmentation: cache-safe to-do

Source: the "PER-TOKEN N-GRAM CONTEXT AUGMENTATION" plan (external harness, append-only prompt
cache preservation). Design rule: per-token retrieval runs in real time; model-visible injection
happens only at request boundaries, as new blocks appended after an identical prefix.

Split (agreed 2026-12-05 between the two sessions): xksm owns boxes 01 and 03; dti-v
(`/media/1TB-NVMe/dti-v`, Stage P) owns box 04 verification. The two sessions talk through
Claude Code messaging and the installed `xksm` (MCP `recall` / `remember`).

## State against the image

| Box | Element | State |
|---|---|---|
| 01 | Input / canonical history | done: hooks receive prompt, tool input, recent turns |
| 01 | Tokenize new suffix | partial: xksm tokenizer (`[a-z0-9_]` runs); provider tokenizer not used |
| 01 | Multi-order n-gram engine | done: 2/3/4-gram + longest suffix (`infini.idx` + live tail tier, c27208f) |
| 01 | Rank + serialize | done: RRF + MMR + gates + dynamic budget (`cli/harness.c` turn_context_eval) |
| 01 | Immutable request ledger | done: `integrations/omp/xks-memory.ts` persisted per-session ledger (X.1, verified by `tests/omp_ledger.mjs`) |
| 01 | Append-only cache guard | done: frozen blocks re-inserted byte-identically after anchor; new evidence only at tail (X.1/X.2) |
| 01 | Append new context block | done: Claude Code, Codex, AGY, and omp persisted ledger |
| 02 | Stable prefix, variable tail | X.1/X.2 verified locally (`tests/omp_ledger.mjs`, 7 calls + restart + compact); external provider verification by dti-v (D.1) |
| 03 | Stream observer | done: omp `message_update` delta observer + `message_end` / `turn_end` + `xksm stream` CLI (X.5, T.4) |
| 03 | Incremental token adapter | done: `src/retrieval/stream.c` arbitrary-chunk boundary-safe incremental tokenizer (`test_stream.c`) |
| 03 | Per-token lookup + fusion | done: `xksm_stream_*` unbounded infini-gram + fused F16 SIMD `art_ctx_step_f16` + `ptok_inject` |
| 03 | Sidecar augmentation | done: `ptok_collect` / `ptok_pending_put` / `ptok_inject` across Claude Code, omp, Codex, AGY (X.6, T.1-T.3) |
| 03 | Raw stream -> canonical record | done: every turn stored with exact time and dual hashes |
| 03 | Pending evidence -> next boundary | done: `<harness>:ptok_pending:<session>` + `gen_cue` consumed once on next pre-hook (X.6, T.2-T.3) |
| 04 | Cache invariant P_k / S_k / R_k | xksm emits hash-only `.ledger/<harness>/<session>.jsonl` + Hook Event v4 (X.3, X.4); dti-v verifies externally |

## xksm (this repo)

- [x] X.0a Infini-gram live tail tier: the newest memories (up to 500 between rebuilds) are
      matched at once; 92,160 oracle checks, 0 failures (c27208f).
- [x] X.0b TUI tab 4 hook monitor follows the newest hook (a0f4274).
Priority order (user decision 2026-12-05 11:25): X.5 first, then X.1, X.2, X.3, X.4, X.6, X.7, X.8, X.9.
- [x] X.5 Every generated token augmented in real time (user requirement 2026-12-05 11:23):
      `src/retrieval/stream.c` incremental token adapter + unbounded infini-gram + dual-path
      `art_ctx_step_f16` (AVX2+FMA3+F16C, SSE3+F16C, SSE3, scalar, `_Atomic` race-free dispatch),
      `omp` `message_update` delta observer in `integrations/omp/xks-memory.ts`, and `xksm stream`
      CLI. Verified by `test_stream` and `cli_harness`.
- [x] X.5b Provider-aware n-grams: superseded 2026-12-05 11:35 by unified `[a-z0-9_]` per-token
      heuristics (see section below).
- [x] X.1 omp `context` ledger: implemented in `integrations/omp/xks-memory.ts` (`$XKSM_HOME/.ledger/omp/<session>.state.json`);
      each injected block created once, re-inserted byte-identically after its anchor message on
      every later call; new evidence only at the tail; cleared on `session_compact`; survives
      restarts. Verified by `tests/omp_ledger.mjs`.
- [x] X.2 Every agentic turn gets its own recall block: default `turn_recall_cooldown = 0` in
      `cli/harness.c`; cache safety enforced by X.1 frozen anchors + tail append.
- [x] X.3 Per-call hash log for dti-v (P.10): `$XKSM_HOME/.ledger/<harness>/<session>.jsonl`
      emitted by both `integrations/omp/xks-memory.ts` (message digests, chain digest, `prefix_ok`,
      block positions/lengths/digests) and `cli/harness.c` (`ledger_append_hook`). Hashes only,
      zero plaintext (verified in `tests/omp_ledger.mjs` and `tests/cli_harness.sh`).
- [x] X.4 Hook event v4 (P.11): `block_len`, `block_tokens`, `phase`, `block_sha256[32]` added
      after `kv_delta_skips` in `include/xksm.h` and `tui/src/ffi.rs`; `payload` `1596 -> 1552 B`;
      struct remains `2048 B` (compile-time asserted in C & Rust); `telemetry.bin` auto-upgrades
      to v4 cleanly in `src/artichoke/artichoke_store.c`.
- [x] X.6 Pending-evidence queue: `ptok_pending_put` / `ptok_pending_take` (`<harness>:ptok_pending:<session>`)
      wired across Claude Code, omp, Codex, and AGY (`PreInvocation` + `PostGen` + `Stop`).
- [x] X.7 Telemetry + TUI tab 4: `infini_tail_*` and `pteca_kv_ledger_*` wired in `xksm_telemetry`
      and displayed in `tui/src/main.rs` Tab 4 (`0` Rust warnings, `cargo clippy -- -D warnings` clean).
- [x] X.8 Tests: `tests/omp_ledger.mjs` replays `structuredClone` over 7 calls + restart +
      compaction reset (CTest `omp_ledger` PASS); `tests/test_optimizer.c` verifies 5-signal
      observable output-stream recurrence detection, strict safety gate (`REASSESS` cap without
      completion/recovery proof, `INTERVENE` with validated recovery), and visibility boundaries
      (`74/74` PASS); Release `33/33`, ASan+UBSan, TSan, Clippy `0` warnings.
- [x] X.9 Land directly on `main` (branch `pteca-live-cache` left untouched per user instruction)
      and install binaries via `tools/install.sh`.

## dti-v integration & external Box 04 verification

- [x] D.0 Native `dti-v` integration into `xksm` + `xksm-tui`: all 6 original `dti-v` views
      (Live Stream, Token Dossier + F16 Unpack, KV-Cache Audit, Telemetry & Slab Residency,
      Redacted Export & Keybinds, Token Flow Before/After) plus View 7 (`Opt & Recurrence`)
      integrated into `xksm-tui` Tab 9 `Inspect` (zero external crates, `0` Clippy warnings,
      `45/45` Rust unit tests, `57/57` goldens + `11/11` regressions), plus `xksm ledger-check`
      CLI verifying `.ledger` SHA-256 chain integrity and zero plaintext.
- [x] D.1 Verified box 04 from outside against real provider wire counters via
      `dti-v/tools/cachewatch.c` (`tcc -Wall -Werror`) across 27 recent sessions (`4,261` turn
      pairs, `1,837` live XKS-Memory injection markers):
      - `claude-code` (`10` files, `1,750` pairs): `1,730 OK`, **`0 LOSS`**, `20 SHRINK`
        (compaction/long-gap resets), `637` injections (`98.6%` cache hit on active sessions).
      - `omp` (`8` files, `164` pairs): `163 OK`, **`0 LOSS`**, `1 SHRINK`, `6` injections
        (`100.0%` cache hit on active sessions).
      - `codex` (`9` files, `2,347` pairs): `2,288 OK`, **`0 LOSS`**, `59 SHRINK`, `1,194`
        injections.
      - Plus upgraded `xksm ledger-check` (`cli/harness.c`) to verify BOTH `omp` message ledgers
        and XKS-Memory hook ledgers (`block_sha256` + `chain_sha256` + `prefix_ok` + zero
        plaintext leaks) and added `flock(LOCK_EX)` in `ledger_append_hook` so parallel subagent
        hooks serialize their SHA-256 chain updates cleanly (`agy` live session ledgers verified
        `285/285` and `38/38` `VERDICT: PASS`, `0` breaks, `0` leaks).
- [x] D.2 Decode the X.3 `.ledger` log (`xksm ledger-check`) and X.4 Hook Event v4 fields
      (`tui/src/dti/artichoke_ro.rs` decodes v2/v3/v4 SHM + 21 `opt_*` telemetry counters).
- [ ] D.3 Evidence run on `omp-gpu` with X.1 active (P.12): deferred -- local `127.0.0.1:18097`
      SSH tunnel to `omp-gpu` returned `Connection reset by peer` (remote server offline during
      2026-12-06 verification); re-run when `omp-gpu` is serving.

## Not in scope (stated by the image)

Decode-time injection: no standard client hook mutates active decoding, so model-visible feedback
stays at request boundaries unless a provider exposes decode-time control. Likewise, PTECA
output-stream recurrence detection sees the observable API stream only; it cannot recover
already-billed tokens or inspect opaque private provider reasoning.

## Per-token n-gram memory injection (user direction 2026-12-05 11:35; supersedes X.5b)

Per-token heuristics only: the same `[a-z0-9_]` word tokens and 2/3/4/dynamic-k n-grams for every
harness and provider; no provider- or model-specific tokenizers.

- [x] T.1 `ptok_block` in `cli/harness.c`: complete-memory injection with n-gram labels, budget
      skip without truncation, current session exclusion, heap-grown unbounded token ring,
      `XKSM_PTOK_MIN_K=3`, `XKSM_PTOK_MAX_OCC=8`, FNV-1a 64 body dedup, and calibrated `d1` gate.
- [x] T.2 Generation side: `Stop`, `PostGen` (omp, AGY, Claude Code), and `TurnEnd` collect
      matches into `<harness>:ptok_pending:<session>` and record non-blocking `PostGen`
      recurrence telemetry.
- [x] T.3 Pre-hooks (`UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PreTurn`, AGY `PreInvocation`)
      emit pending + turn matches as one appended block and clear pending once injected.
- [x] T.4 `xksm stream [--harness H] [--session S] [--recurrence]`: stdin -> one JSON line per
      committed token plus optional 5-signal recurrence report (`cli/harness.c`, `tests/cli_harness.sh`).
- [x] T.5 Tests (`tests/cli_harness.sh` 168/168, `tests/test_optimizer.c` 74/74): complete-memory
      injection, n-gram labels, budget skip without truncation, Stop->prompt pending carry-over,
      `XKSM_PTOK_MIN_K`, `XKSM_PTOK_MAX_OCC`, body dedup, `xksm stream --recurrence`, `xksm compress`,
      `xksm condense`, `xksm budget`, `xksm recurrence`, `xksm ledger-check`; Release `33/33`,
      ASan+UBSan, TSan.
- [x] T.6 Install and measure live hook latency (3-round interleaved `benchmarks/out/cache_tier_baseline.txt`,
      15 calls/tier on 178,010-memory copy: `4 GiB` mean `100.00 ms`, p50 `97.35 ms`, p95 `117.58 ms`;
      `16 GiB` mean `97.12 ms`, p50 `93.68 ms`, p95 `134.12 ms`).

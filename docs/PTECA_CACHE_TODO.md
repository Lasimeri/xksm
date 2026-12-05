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
| 01 | Immutable request ledger | todo (X.1) |
| 01 | Append-only cache guard | todo (X.2) |
| 01 | Append new context block | partial: persisted for Claude Code, Codex, omp tool hooks; omp `context` is transient (X.1) |
| 02 | Stable prefix, variable tail | depends on X.1/X.2; verified by dti-v (D.1) |
| 03 | Stream observer | partial: omp `message_end` / `turn_end` only; no per-delta stream (X.5) |
| 03 | Incremental token adapter | todo (X.5) |
| 03 | Per-token lookup + fusion | partial: `PostGen` runs n-gram recall on whole generated text (X.5) |
| 03 | Sidecar augmentation | todo (X.6) |
| 03 | Raw stream -> canonical record | done: every turn stored with exact time and dual hashes |
| 03 | Pending evidence -> next boundary | partial: `gen_cue` kv feeds the next query; no queued hit list (X.6) |
| 04 | Cache invariant P_k / S_k / R_k | dti-v verifies; xksm emits the evidence (X.3, X.4) |

## xksm (this repo)

- [x] X.0a Infini-gram live tail tier: the newest memories (up to 500 between rebuilds) are
      matched at once; 92,160 oracle checks, 0 failures (c27208f).
- [x] X.0b TUI tab 4 hook monitor follows the newest hook (a0f4274).
Priority order (user decision 2026-12-05 11:25): X.5 first, then X.1, X.2, X.3, X.4, X.6, X.7, X.8, X.9.
- [ ] X.5 Every generated token augmented in real time (user requirement 2026-12-05 11:23):
      stream observer on omp `message_update` deltas (and Claude Code / Codex transcript tails),
      incremental token adapter (retokenize the unstable trailing span, commit stable tokens),
      per-token 2/3/4/dynamic-n lookup on each committed token, each token's context record
      (n-gram keys, matched memories, F16 embedding) stored and shown live; hits queued for X.6.
      Kernels dual-path, both measured against scalar and kept only if faster: AVX2+FMA3
      (F16C convert + FMA dot / batched suffix compares) and SSE3 (+F16C where present), via the
      existing runtime CPUID dispatch. Budget: per-token cost below the stream's token interval.
      Model-visible delivery stays at the next request boundary (provider decoding is closed);
      decode-time injection would need a llama.cpp change on the rack, only if the user asks.
- [ ] X.5b Provider-aware n-grams (user requirement 2026-12-05 11:30): per hook, detect the
      provider and model from the payload/transcript (Claude Code `message.model`, Codex
      rollout `model`, omp model id, agy), pick its token type (llama.cpp rack: exact BPE via
      the server's /tokenize, Qwen family; OpenAI: o200k/cl100k BPE; Anthropic: no public
      tokenizer, so xksm word tokens + byte-level estimate, stated as approximate), and read
      the context the provider was given (prompt, history, injected blocks). Map provider tokens
      onto xksm n-grams (span alignment by byte offsets) so recall keys come from the provider's
      own token boundaries; retrieve against xksm memories and inject the augmentation in the
      pre-hook of the next request (append-only, X.1). Per-provider token type recorded in
      telemetry and the hook event.
- [ ] X.1 omp `context` ledger: each injected block created once, re-inserted byte-identically
      after its anchor message on every later call; new evidence only at the tail; cleared on
      compaction; persisted per session so a restart keeps the prefix.
- [ ] X.2 Every agentic turn gets its own recall block (user decision 2026-12-05): recall runs on
      every model call and injects what is relevant at that turn, with no once-per-session
      suppression. Cache safety comes from X.1 alone: earlier blocks stay frozen in place, the
      new block is appended at the tail. A memory recalled again later appears again in a new
      tail block; earlier blocks are never moved or rewritten.
- [ ] X.3 Per-call hash log for dti-v (P.10): `$XKSM_HOME/.ledger/omp/<session>.jsonl`, one line
      per model call: message digests, chain digest, prefix check, injected block positions,
      lengths and digests. Hashes only, no text.
- [ ] X.4 Hook event v4 (P.11): `block_len`, `block_tokens`, `phase`, `block_sha256[32]` after
      `kv_delta_skips`; payload 1596 -> 1552 B; event stays 2048 B; `tui/src/ffi.rs` mirror.
- [ ] X.6 Pending-evidence queue: hits from X.5 appended as one new block at the next legal
      request boundary (tool result or next prompt), deduplicated against the ledger.
- [ ] X.7 Telemetry + TUI tab 4: tail tier (docs, tokens, build us, hits) and ledger (prefix ok /
      breaks / reused / new / bytes) rows.
- [ ] X.8 Tests: node harness replaying omp's emitContext (structuredClone) over many calls,
      asserting request k is a byte prefix of request k+1; ASan, TSan, Clippy; then install.
- [ ] X.9 Merge branch `pteca-live-cache` onto `main` (other agents commit there), docs update.

## dti-v (other session, Stage P)

- [ ] D.1 Verify box 04 from outside: P_k identical, S_k frozen, R_k original on call k+1, tied
      to provider cache counters (`tools/cachewatch.c`).
- [ ] D.2 Decode the X.3 log and the X.4 event fields; check omp custom-message serialization is
      byte-stable across calls (needed for X.1 to hold).
- [ ] D.3 Evidence run on omp-gpu with X.1 active (P.12); alert only on injection-caused breaks.

## Not in scope (stated by the image)

Decode-time injection: no standard client hook mutates active decoding, so model-visible feedback
stays at request boundaries unless a provider exposes decode-time control.

## Per-token n-gram memory injection (user direction 2026-12-05 11:35; supersedes X.5b)

Per-token heuristics only: the same `[a-z0-9_]` word tokens and 2/3/4/dynamic-k n-grams for every
harness and provider; no provider- or model-specific tokenizers.

- [ ] T.1 `ptok_block` in `cli/harness.c`: run the stream (`xksm_stream_*`) over the turn's own
      text; for every token whose n-gram (k >= 2) matches stored memories, inject the COMPLETE
      memory, labelled with the matching n-gram, k, occurrences, token position, memory id,
      time and namespace. A memory that does not fit the remaining hook budget is skipped,
      never cut. Current session excluded; each memory once per block.
- [ ] T.2 Generation side: `Stop` (Claude Code `last_assistant_message`), `PostGen` (omp),
      Codex/agy turn ends run the stream over generated text and store the matched memory ids as
      pending evidence (`<harness>:ptok_pending:<session>`).
- [ ] T.3 Pre-hooks (prompt, pre-tool, post-tool, PreTurn) emit the pending evidence plus the
      turn's own matches as one appended block after the regular recall block; pending cleared
      once injected. Append-only: earlier blocks never change.
- [ ] T.4 `xksm stream [--harness H] [--session S]`: stdin -> one JSON line per token (monitoring,
      dti-v).
- [ ] T.5 Tests (cli_harness.sh): complete-memory injection, n-gram labels, budget skip without
      truncation, pending carry-over from Stop to the next prompt; full ctest, ASan, TSan.
- [ ] T.6 Install, measure hook latency, tell the dti-v session the install time (cachewatch on
      Claude Code transcripts from then on).

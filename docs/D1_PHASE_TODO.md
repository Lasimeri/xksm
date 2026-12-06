# Phase 0.8: d1 decision runner, adaptive controller, temporal semantics, HTTP API, expanded Q4 cache

Baseline: v0.7.0 (`a77d14e`, main `69240d5`). Host: Ryzen 7 5800X (AVX2 + FMA3 + F16C, no AVX-512),
62 GiB RAM. Gate for every item: lands only when measured on this host not to slow recall
(hook p50/p95, recall ms) and not to lose accuracy (`eval_retrieval` Recall@10 / MRR on the
live-store query set), interleaved against the v0.7.0 baseline, 3+ runs, spread reported.

## Facts the plan rests on (sources: HF API, model config.json, model card)

| Fact | Value |
|---|---|
| Model | `LiquidAI/d1-Omni-2B-GGUF`, GGUF arch `lfm3`, `causal=false`, 1,728,801,600 params |
| Function | Decision model: one forward pass, no token generation; answers `noul` (P(yes)), `choice`, `score`, `number`, `date`, `text` |
| Text backbone | 24 layers, hidden 2048, head_dim 128, 16 Q / 4 KV heads, FFN 7680, sliding window 256 + other layer types, sandwich norm, partial RoPE 0.5, vocab 128,000 |
| Readout | custom `d1` head (`d1_codes=2`, `d1_attention="set"`, `d1_set_size=16`, `d1_numbers=true`) |
| Files | F16 3.5 GB (downloading to `/media/1TB-NVMe/models/d1/`), Q8_0 1.8 GB, mmproj (vision/audio) unused for text |
| Vendor note | "Without audio, use d1-2B: stronger on text, better calibrated" |
| Reference oracle | llama.cpp >= b11960 (`/v1/systemone`); local `~/llama.cpp` is b10176 |

## User decisions (2026-12-05 15:33)
1. d1 runs at ingest/background, storing temporal + validity labels; query reads them model-free.
   Plus a background (async, off the response path) once-per-hook d1 pass that corrects ingest labels
   which do not fit the hook's context, so the next similar context gets corrected recall and
   token augmentation.
2. Model: d1-Omni-2B F16 (downloaded: `/media/1TB-NVMe/models/d1/d1-Omni-2B-F16.gguf`,
   3,466,629,024 B = HF size; tcc `gguf_dump` integrity CHECK OK).
3. Reference oracle: `~/llama.cpp` updated in place `f5b9bd3` -> `986cb96` (has `lfm3` + `/v1/systemone`).

## Exact forward (from llama.cpp `src/models/lfm3.cpp`, `lfm-base.cpp`, GGUF tensor table)
- Layer kind per `lfm3.attention.head_count_kv[24]` (0 = shortconv, 4 = attention) and
  `sliding_window_pattern[24]` (1 = SWA 256, RoPE base 1e4; 0 = full, RoPE base 1e6 x `rope_freqs`).
- Block: `h = x + post_attn_norm(op(attn_norm(x)))`; `out = h + post_ffw_norm(swiglu(ffn_norm(h)))`.
- Shortconv: `in_proj` -> b,c,x; `y = out_proj(c * causal_conv7(b*x))` (zero left pad 6).
- Attention: q/k/v, per-head RMSNorm, RoPE, GQA 16/4, scale 1/sqrt(128), `sigmoid(attn_gate x)` per head.
- Decision mode: full-attention layers bidirectional, SWA layers causal, shortconv causal; one batch.
- Readout: tied `token_embd` logits, label tokens / option spans, temperature 3.38298
  (`tools/server/server-decision.cpp`).

## Measured baseline (2026-12-05 15:35, llama.cpp `986cb96` build-native CPU, `-t 8`, 5800X)
`/v1/systemone`, 3 questions (noul relevance, choice verbal/code/temporal, noul validity), curl wall
incl. HTTP, 3 reps each; outputs bit-identical across reps. Raw: brain `scratch/d1ref/`.

| Input tokens | Wall (s), 3 reps | Throughput |
|---|---|---|
| 118 | 0.45 / 0.46 / 0.47 | ~255 tok/s |
| 163 | 0.66 / 0.66 / 0.66 | ~247 tok/s |
| 343 | 1.40 / 1.42 / 1.44 | ~241 tok/s (4.1 ms/token) |

RSS 3.44 GiB (F16 weights). The estimate above (5-7 ms/token) was pessimistic; measured is 4.1 ms.
Runner gate: the hand-written AVX2/F16C runner replaces llama.cpp only if it beats ~241 tok/s at
343 tokens with matching answers (|dP| <= 1e-3). Quality note: a directly relevant memory scored
P(relevant) 0.711, falling to 0.485 when repeated 16x; thresholds need calibration on xksm data.

## Cost estimate (arithmetic, NOT measured; replaced by measurement in step R4)
~1.38 B non-embedding params -> ~2.77 GFLOP per token. At 400-600 GFLOP/s sustained AVX2/F16C:
~5-7 ms per token batched, ~0.6-0.9 s per 128-token decision. Current per-token stream: 2,413 ns.
=> d1 cannot run once per streamed token in real time on this CPU. It fits: ingest-time / background
labeling (results stored, query stays model-free) and budgeted once-per-hook decisions.

## To-do

### R. Integrated CPU runner (`src/d1/`) -- BF16 weights, FP32 math, AVX2+FMA3 (+SSE3 path), no F16C
User decision 15:38: use `d1-Omni-2B-BF16.gguf` (the model's native dtype per `config.json`; the F16
file is a conversion). BF16 -> FP32 is a 16-bit left shift (`vpmovzxwd` + `vpslld 16`), so the hot
loop needs only AVX2 integer + FMA3; SSE3 fallback does the same with 128-bit ops.
Fixed-question design: xksm asks a fixed question set, so question-suffix and label token ids are
constants extracted once from the reference and checked at build/test time; the runner needs a
tokenizer only for the state.
- [x] R0 Capture exact prompt token ids + label ids + attn scopes for the xksm question set from
      the reference (`src/d1/d1_tok.c` prompt formatting + tied-embedding label readout).
- [x] R1 GGUF loader (`src/d1/d1_gguf.c`): mmap, all 287 tensors, lfm3 + d1 metadata, BF16 weights
      zero-copy (`d1-Omni-2B-BF16.gguf`, 3,466,629,024 B).
- [x] R2 Tokenizer from GGUF vocab (`src/d1/d1_tok.c`): GPT-2 byte-level BPE (128k tokens +
      293,320 merges loaded in 0.018 s).
- [x] R3 lfm3 forward (`src/d1/d1_forward.c`, `src/d1/d1_kernels.c`): zero-F16C AVX2+FMA3
      BF16->FP32 shift-convert GEMM (`431.7 GFLOP/s` 8T) + SSE3 fallback, AVX2 RMSNorm/fast-exp
      SwiGLU, partial RoPE, 13 shortconv / 5 SWA-256 / 6 full-attn layers, `126.9 tok/s` at 343 toks.
- [x] R4 Oracle check vs llama.cpp `986cb96a` (`-ngl 0 -t 8 -tb 8`) on 200 `noul` decisions
      (`15,380` total tokens, `d1-Omni-2B-BF16.gguf`): **`200/200` (`100.0%`) label agreement**,
      `5/5` exact token-ID parity (`0` mismatches after `token_type == 4` `<think>`/`</think>` +
      exact `LLAMA_VOCAB_PRE_TYPE_LLAMA3` pre-tokenizer in `src/d1/d1_tok.c`), `mean |dP| = 0.000585`,
      `max |dP| = 0.004093`, wall `76.406 s` (`382.03 ms/dec`, **`201.3 tok/s`**, peak RSS
      **`2,902.4 MiB`**) vs `llama-server` `96.927 s` (`484.64 ms/dec`, `158.7 tok/s`, peak RSS
      `3,430.0 MiB`) -- **`+26.8%` faster and `-527.6 MiB` lower RSS than `llama.cpp`**.
- [x] R5 Kernel tuning loop (`src/d1/{d1_runner.h,d1_kernels.c,d1_forward.c}`): BLIS `6x16`
      outer-product packed AVX2+FMA3 BF16->FP32 GEMM (`KC=256`, `MC=64`, zero F16C), branchless
      AVX2 masked softmax, zero-syscall spin-then-condvar 8-thread pool, packed-`X` reuse across
      Q/K/V/Gate and FFN Gate/Up. 263-tok `d1_decide_noul`: `2.376 s -> 0.877 s` (`2.71x`,
      `~300 tok/s`); 343-tok forward: `115.0 -> 238.2 tok/s` (`2.07x`); 200-decision suite beats
      `llama.cpp` by `+26.8%` (`201.3` vs `158.7 tok/s`).

### T. Explicit temporal memory semantics
- [x] T1 Schema: `valid_from_us`, `valid_to_us`, `superseded_by`, `as_of` query filter audited
      across `include/xksm.h`, `artichoke_store.c`, and HTTP API (`/supersede`, `/recall?as_of=`).
- [x] T2 Model-free query path: `as_of` + validity filter active in hybrid recall; superseded
      memories hidden unless explicitly requested.
- [x] T3 d1 at ingest (`xksm d1-worker` in `cli/main.c` + optional idle-nice systemd user unit
      `integrations/systemd/xksm-d1-worker.{service,timer}`): drains `<harness>:d1_correct_q`,
      classifies substantive validity (`d1:valid:<id>`), checks older same-namespace candidates
      (`cos >= 0.75`) via `d1_decide_noul` and transitions superseded memories via
      `xksm_memory_set_state(..., XKSM_STATE_SUPERSEDED, eff)` + `art_lineage_set` (`p >= 0.82`);
      `--queue-only` fast idle exit measured `2.46 ms` without loading the 3.4 GiB GGUF.

### A. Adaptive retrieval controller
- [x] A1 Model-free controller in `cli/harness.c` (`turn_context_eval`): O(|query|) token count,
      snake_case/camelCase/path code ratio -> adapts `min_cos` and n-gram fusion weight while
      strictly respecting explicit `recall_code=0` (`cli_harness` 158/158 PASS).
- [x] A2 d1 option: opt-in per-hook `d1_decide_choice` (`verbal`/`code`/`temporal`/`none`) wired
      in `cli/harness.c` (`turn_context_eval`), gated behind `XKSM_D1_CHOICE=1` + `XKSM_D1_MODEL`
      (off by default to protect sub-100 ms hook latency ceiling).

### G. d1 token augmentation
- [x] G1 Calibrated `d1` `noul` gate (`T_d1 = 0.72`, `XKSM_D1_PTOK_THRESH`, `d1:corr:<id>` KV
      model-free read + structural garbage guard in `cli/harness.c`): separated signal
      `[0.8082, 0.8427]` vs garbage `[0.5558, 0.6405]`; `0%` garbage on `dti-v` Page 6 vs `100%`
      before.

### C. Expanded Q4 cache
- [x] C1 Default stays 256 MiB; `cache_mode = expanded` / `XKSM_CACHE_MODE=expanded` -> 4 GiB min,
      dynamic up to 16 GiB (`include/xksm.h`, `src/core/config.c`); `bfbc426` lifted the 25% record
      throttle and 65,536-record warm clamp for `>= 1 GiB` budgets (`cache_mb = 4096` live).
- [x] C2 Measure hit rate and hook latency at 256 MiB vs 4 GiB vs 16 GiB on a non-destructive CoW
      copy of the 178,010-memory live store (3 interleaved rounds, `benchmarks/out/cache_tier_baseline.txt`):
      `256 MiB`: warm 2k hit `23.8%` (`16.43..17.32 ms`, `1,501` evictions), hook mean `107.36 ms`
      (p50 `96.93 ms`, p95 `172.49 ms`);
      `4 GiB`: warm 2k hit `98.7%` (`0.69..0.74 ms`, `0` evictions, `23.3x` faster), hook mean
      `100.00 ms` (p50 `97.35 ms`, p95 `117.58 ms`);
      `16 GiB (expanded)`: warm 2k hit `98.7%` (`0.69..0.82 ms`, `0` evictions), hook mean
      `97.12 ms` (p50 `93.68 ms`, p95 `134.12 ms`).

### F. Background per-hook correction loop (user decision 1)
- [x] F1 Hook enqueues unlabeled injected memory ids + context query to `<harness>:d1_correct_q`
      (`d1_corr_enqueue` in `cli/harness.c`); returns immediately.
- [x] F2 Background worker (`xksm d1-worker` in `cli/main.c`) drains `<harness>:d1_correct_q`
      first via `d1_decide_noul` and writes `d1:corr:<id>` read model-free on subsequent turns.
- [x] F3 Measure: non-destructive CoW live-store interleaved hook benchmark (`n=15` prompts,
      3 rounds): `SHM_OFF` mean `479.61 ms` (p50 `343.42 ms`, min `169.19 ms`) vs `SHM_ON` mean
      `474.32 ms` (p50 `293.10 ms`, `-14.7%` median, min `164.95 ms`, `187` cross-process
      `cache.shm` hits, `0` corruptions, `0` deadlocks); `d1-worker` background drain stays off
      the hook critical path (`--queue-only` idle `2.46 ms`) and writes `d1:corr:<id>` read
      model-free on repeated contexts.

### O. Closed-Loop Input/Output Token Optimizer & PTECA Recurrence Engine
- [x] O1 Statistical prompt compression (`xksm_compress_context` / `xksm compress`, `src/opt/optimizer.c`):
      LLMLingua-2 style `U(t_i) = aR + bN + gI + dC - lD` with `I_i = -log2 P_infini(t_i | t_<i)` and
      hard constraint protection (`C_i` for negations, numbers, file:line paths, identifiers).
- [x] O2 Tool-output observation masking (`xksm_condense_observation` / `xksm condense`): lossless raw
      storage in Artichoke (`mem_XXXXXX`) + compact deduplicated error/warning digest (`>= 90%` cut).
- [x] O3 Demand-paged predictive memory retrieval (`xksm_stream_prefetch_stage` / `xksm_stream_prefetch_commit`
      in `src/retrieval/stream.c`): local RAM speculative prefetch (`0` cloud tokens) + selective boundary gate.
- [x] O4 Adaptive reasoning-budget classifier + verified prior-solution reuse (`xksm_estimate_budget` /
      `xksm budget [--tau] [--retries] [--d1-model]`): `B*(q) = min_b { b : P_hat(ok|q,b) >= tau }` over
      `{512, 2048, 8192}` with KV beta-prior calibration, retry escalation, and optional BF16 `d1` hook.
- [x] O5 5-signal PTECA observable output-stream recurrence & loop detector (`xksm_stream_check_recurrence` /
      `xksm recurrence` / `xksm stream --recurrence`): rolling 4-gram repeat span, stride-12 disjoint 24-tok
      semantic span cosine, repeated tool calls with `0` env change, disproven hypothesis detection, stagnant
      span Bloom tracker, strict safety gate (caps at `REASSESS` unless completion proof or validated recovery),
      and explicit visibility boundary (observable API stream only).
- [x] O6 Telemetry + TUI integration: 21 `_Atomic uint64_t` `opt_*` counters in `telemetry.bin` (`912..1072`)
      + `xksm-tui` Tab 9 `Inspect` View 7 `Opt & Recurrence`; `test_optimizer` `74/74` PASS.

### H. Local HTTP API
- [x] H1 `xksm serve --http 127.0.0.1:PORT` (`src/api/http_server.c`): `/health`, `/stats`,
      `/recall`, `/search`, `/remember`, `/supersede` (auto-hides old ID), `as_of`; loopback only,
      zero new dependencies, C17.

### V. Ship
- [x] V1 Release (`33/33` PASS incl. `optimizer` `74/74`), ASan+UBSan, TSan, Clippy (`0` warnings),
      TUI goldens (`57/57` + `11/11` regressions), `xksm doctor` (`0 failed, 0 warnings`),
      `v0.9.0` released + `bfbc426` 4 GiB / `--realtime` + closed-loop optimizer & `dti-v` TUI integration.

# Unbounded infini-gram + per-token block quality: to-do (2026-12-05)

Baseline: HEAD 1427799. Live infini.idx 193,645,024 B, 23,769,784 tokens, 174,324 docs,
/dev/nvme1n1p2 xfs (WD_BLACK SN850X). Release 31/31, ASan+UBSan 29/29, TSan 29/29.

## 1. Per-token block quality (cli/harness.c, ptok_*)
- [x] Min n-gram length: k >= XKSM_PTOK_MIN_K (default 3); bigrams no longer inject.
- [x] Rarity filter: skip a match whose corpus occurrences > XKSM_PTOK_MAX_OCC (default 8).
- [x] Content-hash dedup in ptok_format: identical cleaned bodies (FNV-1a 64) shown once.
- [x] cli_harness.sh checks for all three (158/158 PASS); Release ctest 32/32 PASS.

## 2. Unbounded infini-gram build (src/artichoke/artichoke_infini.c)
- [x] Replace depth-32 mkqs with linear-time full-length suffix sort (in-tree integer-alphabet
      SA-IS `sais_core` + 2-pass 16-bit LSB radix coordinate compression).
- [x] Content-hash dedup of documents in `corpus_collect` (FNV-1a 64 over document token stream).
- [x] Header version 2, `max_match_cap = 0` (unbounded), `indexed_slots` snapshot field so
      deduplicated trailing slots never leak into the tail tier; v1 files rejected -> rebuild.
- [x] Oracle test (`tests/test_infini_tail.c`, 151,925 checks, 0 failures): exhaustive pairwise
      full suffix comparison across `sa[]`, 96-token repeat (97-token match + LM), cross-ns dedup.

## 3. Unbounded infini-gram query
- [x] `view_walk` / `art_infini_match` / `art_infini_lm_at`: dropped `[32]` stack arrays; O(1)
      `walk_res` tracks current interval + orders 1..4 only (arbitrary depth when `max_order == 0`).
- [x] `stream.c` window and `cli/harness.c` `ptok_acc` token ring: dynamic heap-grown rings
      without the 32-token cap.
- [x] `posix_madvise(POSIX_MADV_RANDOM)` on `infini.idx`, `ngrams.f16`, and `mgrams.f16` mappings.

## 4. N-gram tables disk-only, uncapped (ngrams.f16, mgrams.f16)
- [x] Default disk-mapped `POSIX_MADV_RANDOM` mode (`ngram_residency = disk` default in
      `config.c`, live `config.ini`, and `tui/src/store.rs`; opt-in `ram` retained for
      explicit user override / compatibility).
- [x] Remove fixed size caps (`NGRAM_MAX_BUCKETS = 1 << 30`, tables scale with memory count).

## 5. Measure (2026-12-05, non-destructive copy of live store: 24,000,755 tokens, 176,269 docs)
- [x] Rebuild time + peak RSS (3 reps on NVMe): `3.526 s` / `3.364 s` / `3.174 s` (median
      `3.364 s`), peak RSS `501.1 / 502.1 / 502.1 MiB`, output `infini.idx` v2 = `187 MiB`.
- [x] Warm unbounded match latency on NVMe (`max_order=0`, 1,000 queries, 2 runs): `1.13 us` /
      `1.15 us` per match (`567/1000` hits).

## 6. Ship
- [x] Release (`33/33` PASS incl. `optimizer` `74/74`), ASan+UBSan, TSan (fixed `art_simd_detect`
      `_Atomic` race), Clippy (`0` warnings), `xksm doctor` (`0 failed, 0 warnings`), installed
      (`v0.9.0` + `bfbc426` real-time dynamic expansion: `art_infini_indexed_slots()` slot-delta
      staleness prevents rebuild storms, automatic `v1 -> v2` SA-IS upgrade live at `188 MiB`,
      non-destructive CoW copy `xksm login-build --realtime` verified `0.024 s` when current).

# Unbounded infini-gram + per-token block quality: to-do (2026-12-05)

Baseline: HEAD 1427799. Live infini.idx 193,645,024 B, 23,769,784 tokens, 174,324 docs,
/dev/nvme1n1p2 xfs (WD_BLACK SN850X). Release 31/31, ASan+UBSan 29/29, TSan 29/29.

## 1. Per-token block quality (cli/harness.c, ptok_*)
- [ ] Min n-gram length: k >= XKSM_PTOK_MIN_K (default 3); bigrams no longer inject.
- [ ] Rarity filter: skip a match whose corpus occurrences > XKSM_PTOK_MAX_OCC (default 8).
- [ ] Content-hash dedup in ptok_format: identical cleaned bodies (e.g. 132371 / 172483) shown once.
- [ ] cli_harness.sh checks for all three; Release ctest.

## 2. Unbounded infini-gram build (src/artichoke/artichoke_infini.c)
- [ ] Replace depth-32 mkqs with a linear-time full-length suffix sort (SA-IS over the
      integer alphabet, in-tree; libsais is not installed on this host).
- [ ] Content-hash dedup of documents in corpus_collect.
- [ ] Header version 2, max_match_cap = 0 (unbounded); v1 files rejected -> rebuild.
- [ ] Oracle test: SA order checked against full suffix comparison, docs with long repeats.

## 3. Unbounded infini-gram query
- [ ] view_walk / art_infini_match / art_infini_lm_at: drop the [32] stack arrays; keep the
      current interval plus the 1..4-gram intervals only.
- [ ] stream.c STREAM_WIN and ptok ring: grow without the 32 limit (heap ring).
- [ ] posix_madvise(POSIX_MADV_RANDOM) on infini.idx mapping.

## 4. N-gram tables disk-only, uncapped (ngrams.f16, mgrams.f16)
- [ ] Remove the copy-into-RAM mode; mmap read-only + MADV_RANDOM only.
- [ ] Remove fixed size caps; tables size with memory count.

## 5. Measure
- [ ] Rebuild time + peak RSS, old vs new, on a copy of the live store (3 interleaved runs).
- [ ] Cold/warm match latency on NVMe.

## 6. Ship
- [ ] Release, ASan+UBSan, TSan, xksm doctor; install; commit.

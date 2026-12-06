# Context-sensitive cache work

## Baseline and constraints

- The current 8 MiB setting selects a recent Q4 vector range for prefetch. It is not
  a software-managed hardware L3 allocation and cannot guarantee L3 residency.
- The record cache is per handle and uses CLOCK. A login-build process exits after
  warming its own cache, so later hook processes cannot reuse those heap entries.
- The login service syncs and updates on-disk indexes. Its recorded 434.5 MiB peak
  is not evidence of a 256 MiB whole-process limit.
- Hooks produce a complete response at a request boundary. Sending a first partial
  response while disk retrieval continues requires a supported streaming protocol;
  do not claim this for single-response hook interfaces.
- Cache budgets cover explicitly accounted allocations, not the kernel page cache,
  other processes, hardware cache lines, or model-provider KV caches.

## Work

- [x] Trace the installed login service, vector prefetch and record cache ownership.
- [x] Reject per-handle cached records after a store generation change; test a
      deletion from a second handle. This conservative policy also invalidates on
      unrelated commits and does not make the cache cross-process.
- [x] Measure baseline cache hits, eviction, disk retrieval and hook latency with
      repeatable interleaved workloads and preserve raw results
      (`benchmarks/out/cache_tier_baseline.txt`, 2026-12-05, 3 interleaved rounds on a
      non-destructive CoW copy of the 178,010-memory live store:
      `256 MiB`: 44,503 recs resident / 52.73 MiB / 1,501 evictions / warm 2k lookup
      `16.43..17.32 ms` (p50 `5.70..6.03 us`, `23.8%` hit), hook mean `107.36 ms`
      (p50 `96.93 ms`, p95 `172.49 ms`);
      `4 GiB` (`cache_mb = 4096`, unlocked in `bfbc426`): 178,010/178,010 recs resident /
      192.41 MiB / `0` evictions / warm 2k lookup `0.69..0.74 ms` (p50 `0.29..0.30 us`,
      `98.7%` hit, `23.3x` faster than 256 MiB), hook mean `100.00 ms` (p50 `97.35 ms`,
      p95 `117.58 ms`);
      `16 GiB` (`expanded`): 178,010/178,010 recs resident / `0` evictions / warm 2k lookup
      `0.69..0.82 ms` (`98.7%` hit), hook mean `97.12 ms` (p50 `93.68 ms`, p95 `134.12 ms`)).
- [x] Define bounded shared cache ownership, cross-process invalidation and recovery;
      enforce 8 MiB hot and configurable total explicitly accounted software budgets:
      implemented POSIX `mmap`-backed `<store>/cache.shm` (`ARTSHM01` v1, mode `0600` private,
      `2048` slots x `4096 B` = `8,392,704 B` 2-way set-associative hot slab) in
      `src/cache/cache.c`, with per-slot C11 atomic CAS lock (`(pid << 32) | 1`), dead-PID crash
      recovery (`kill(pid, 0) == -1 && errno == ESRCH`), FNV-1a 64-bit checksum validation,
      and Artichoke `generation` invalidation on every read (`XKSM_SHM_CACHE=0` to disable).
- [x] Implement turn-relevance-aware admission, promotion and eviction without
      exposing stale, deleted, or cross-session-excluded memories (two-tier 8 MiB
      L3-hot + configurable RAM heuristic cache in `src/cache/cache.c`, 64-bit token
      Bloom signature + branchless popcount retention score, verified in `test_cache`).
- [x] Retrieve hot entries and disk n-grams concurrently; merge and deduplicate
      results, enforce time and output budgets, and preserve retrieval correctness.
      Cached-first hot hits (`xksm__cache_recall_hot`) are pulled first and fused
      while `turn_ngram_worker` runs concurrently by default on disk-backed stores
      (`XKSM_PARALLEL_NGRAM=0` to disable). Changed generations force a serial retry.
- [x] Use incremental emission only where the receiving harness supports it (`xksm stream` CLI
      emits per-token JSONL; `omp` `message_update` feeds incremental spans to `PostGen`);
      single-response hooks return one merged append-only block at the request boundary.
- [x] Default F16 n-gram data to disk mappings with `POSIX_MADV_RANDOM` and avoid a transient RAM
      copy at open.
- [x] Verify login index rebuild, recovery, and service status without destructive
      live-store tests (`systemctl --user status xksm-login-build.service`: enabled,
      `status=0/SUCCESS`, `434.5 MiB` peak, `18.355 s` CPU; non-destructive CoW copy
      `xksm login-build --realtime`: `rc=0`, wall `0.024 s` when up to date; `bfbc426`
      real-time dynamic DB expansion verified under Release/ASan/TSan).
- [x] Add cross-process shared-cache accounting and concurrency tests (`tests/test_cache.c`
      `246/246` PASS: `0600` perms, `fork()` cross-process warm `shm_hits`, cross-process delete
      generation invalidation, FNV-64 payload corruption recovery, reaped dead-PID lock-steal
      recovery; `tests/test_concurrency.c` `59/59` PASS; verified under Release, ASan+UBSan,
      and TSan; non-destructive CoW live-store hook benchmark recorded `187` cross-process
      `cache.shm` hits with `-14.7%` median latency reduction, `0` corruptions, `0` deadlocks).

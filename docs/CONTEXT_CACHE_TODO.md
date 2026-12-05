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
- [ ] Measure baseline cache hits, eviction, disk retrieval and hook latency with
      repeatable interleaved workloads and preserve raw results.
- [ ] Define bounded shared cache ownership, cross-process invalidation and recovery;
      enforce 8 MiB hot and 256 MiB total explicitly accounted software budgets.
- [x] Implement turn-relevance-aware admission, promotion and eviction without
      exposing stale, deleted, or cross-session-excluded memories (two-tier 8 MiB
      L3-hot + 256 MiB RAM heuristic cache in `src/cache/cache.c`, 64-bit token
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
- [ ] Verify login index rebuild, recovery, and service status without destructive
      live-store tests.
- [ ] Add cache accounting, telemetry, cross-process and concurrency tests (per-handle `test_cache`
      and `test_concurrency` pass under Release/ASan/TSan; cross-process shared-cache accounting
      and warm/cold baseline spread remain open).

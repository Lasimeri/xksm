# Design decisions

Each entry: source, concept, adaptation, implementation, limitations, alternatives, reason.
"Historical" marks a concept documented in S1/S2; everything else is a modern engineering
choice.

## D1. SQLite is the authoritative store (superseded in v0.6.0 by D34 Artichoke)

- Source: S3. Modern. Historical design for `v0.1.0`-`v0.5.0`; replaced in `v0.6.0` by
  **Artichoke** (D34), removing `libsqlite3` completely from runtime `libxksm`, `xksm`, and
  `xksm-tui` (only standalone `artichoke` links `libsqlite3` read-only for lossless migration).
- Implementation (historical): one database file per memory store, WAL journal, every mutation in a
  transaction, `PRAGMA user_version` for the schema version, ordered migrations in C.
- Limitations: one writer at a time; large vector data is kept outside it (D3).
- Alternatives: custom log-structured store (later adopted as Artichoke in D34 once vector +
  BM25 + hook latency bottlenecks were measured on 96,910+ real memories), LMDB (no full-text
  search).
- Reason: transactional, portable, public domain, FTS5 built in for phases 1-16.

## D2. Lexical retrieval with FTS5 external content (superseded in v0.6.0 by D34 `lex.inv`)

- Source: S4. Modern. Historical design for `v0.1.0`-`v0.5.0`; replaced in `v0.6.0` by native
  on-disk Okapi BM25 `lex.inv` (D34: `1.022 ms/query` vs `5.842 ms/query` FTS5, `5.7x` faster,
  `94.0%` top-10 overlap, exact `unicode61`+`_` tokenizer parity).
- Implementation: `memory_fts` is an external-content FTS5 table over `memory.text`, kept in
  sync by triggers, tokenizer `unicode61` with `_` as a token character, ranked by `bm25()`.
  The query layer quotes non-bareword identifiers.
- Limitations: no substring search inside tokens (a trigram table can be added later).
- Alternatives: Tantivy (S7, Rust; the core is C), own inverted index.
- Reason: already inside the authoritative store, rebuildable with `'rebuild'`.

## D3. Vectors in a separate flat file, exact search first

- Modern.
- Implementation: f32 row-major file keyed by memory ID and embedding model ID; exact
  cosine and inner product with a CPU kernel; ANN (IVF) after exact search is measured.
- Limitations: exact search is O(N d) per query.
- Alternatives: vectors as SQLite BLOBs (slower scans), FAISS (S6, evaluated in phase 5).
- Reason: contiguous memory for host-CPU SIMD kernels; rebuildable from SQLite-held
  embeddings.

## D4. Working memory in front of persistent memory (historical)

- Source: S2, two retention tiers per site.
- Adaptation: working memory lives in RAM with a time bound and is never authoritative;
  persistent categories live in SQLite; archive is an optional third tier.

## D5. Processing stages as plugins (historical)

- Source: S2, plugin analysis engines.
- Implementation: ingestion and consolidation are ordered arrays of `xksm_stage`
  (name, function pointer, cost counter). New stages need no change to the pipeline code.

## D6. Federated retrieval and fusion (historical + S5)

- Source: S2, query fan-out and aggregation; S5 for the fusion rule.
- Implementation: lexical, vector, temporal and structured retrievers each return a ranked
  list; reciprocal rank fusion, score(d) = sum over lists of 1 / (k + rank(d)), default
  k = 60 (S5), per-list weights configurable. Each result keeps its per-list ranks so the
  interface can show why it was retrieved.

## D7. Cost-based stage and backend selection (historical)

- Source: S2, rule count versus throughput.
- Implementation: cost = transfer + dispatch + execution + aggregation, each coefficient
  measured on the running machine; a backend is used only when its total cost beats the
  CPU path.

## D8. Language split

- Core, CLI, optional OpenCL bridge, TUI POSIX terminal shim: C17.
  Interface: Rust TUI linking `libxksm` through `include/xksm.h`, std only, MSRV 1.75 (D29, D33).
- Reason: project direction; a C ABI is the narrowest stable boundary for every consumer.

## D9. Deletion

- Source: S4 (`'secure-delete'`), S3 (`PRAGMA secure_delete`).
- Implementation: delete row and its FTS entry in one transaction with FTS5 secure-delete
  on, then remove its vector rows and evict caches before returning.
- Limitation: no guarantee of physical erasure on SSDs, snapshots or backups.

## D10. Embeddings are external and optional

- Modern. Embeddings come from a user-run local model (for example a llama.cpp server on
  127.0.0.1); with no model, semantic retrieval is reported as unavailable, never faked.

## D11. Token counts

- Use the model's tokenizer when an integration provides it; otherwise an estimate that is
  labelled as an estimate in every output.

## D12. Checksums are SHA-256

- Modern. `source.sha256` (dedup key) and `memory.checksum` are 32-byte SHA-256 digests.
- CPU: `src/core/sha256.c`, portable scalar C plus an x86 SHA-NI kernel
  (`sha256rnds2`/`sha256msg1`/`sha256msg2`) selected at run time by CPUID. On the Ryzen 7
  5800X: SHA-NI median 2.369 GB/s, scalar 0.395 GB/s, OpenSSL 2.356 GB/s
  (`reports/sha256-2026-11-06.md`). Every CPU without SHA-NI uses the scalar kernel.
- SHA-512 was built and measured first (`reports/sha512-2026-11-06.md`: CPU 0.577 GB/s, a
  batched CUDA kernel 10.77 GB/s end to end, bound by the host-to-device copy) and then
  replaced: the 5800X has no SHA-512 instructions, SHA-256 is 4.1x faster on its CPU, and
  32-byte digests are smaller (measured store sizes in the SHA-512 report).
- Every host CPU runs natively: SHA-NI when present, portable scalar C otherwise. No
  specialized co-processor is required.
- The file-level source hash is a plain serial SHA-256 so it matches `sha256sum`.

## D13. Tier-1 RAM record cache: 5 % to 50 % of the records, default 25 %

- Project direction: capacity = ceil(records * percent / 100), percent settable from 5 to
  50 (`xksm_cache_set_percent`, clamped), default 25; recomputed on every add and delete.
- Implementation: `src/cache/cache.c`. Read-through on `xksm_memory_get`, CLOCK eviction
  (entries enter unreferenced, so a one-time scan is evicted before re-read records),
  open-addressing index with Fibonacci hashing and backward-shift deletion, one allocation
  per entry; `xksm_memory_delete` evicts before returning. `xksm_cache_stats` exposes
  records, capacity, resident, hits, misses and evictions.
- Measured: hit p50 0.12 to 0.20 us against 3.6 to 3.7 us for a SQLite read
  (`reports/cache-2026-11-06.md`).
- Optional byte ceiling (`xksm_cache_set_byte_limit`, off by default, project decision):
  with a ceiling the cache holds min(25 % of records, what fits); entries are charged blob
  + entry + index slots, and `xksm_cache_stats` reports bytes and the ceiling.
- Limitation without a ceiling: RAM grows with the store. At about 400 bytes per cached record (estimate),
  25 % of 100 million records is about 10 GB.

## D14. Vector scan on the square lattice Z^n, exact rerank

- Project direction: evaluate an accelerated square-lattice representation for vector
  retrieval.
- Implementation: `src/vector/kernels.c`. Each unit vector is stored as int8 lattice
  coordinates (scale = max|x| / 127, codes in [-127, 127]) plus one float scale; the scan
  uses AVX2 `vpsignb` + `vpmaddubsw` + `vpmaddwd` (scalar fallback); the best 100
  candidates are rescored exactly in f32.
- Measured (`reports/vector-lattice-2026-11-06.md`, 100,000 clustered placeholder vectors,
  one thread): 2.90x to 3.09x faster than the exact f32 AVX2 scan at recall@10 = 1.0000;
  4x smaller scanned index.
- Open: real embeddings, threads, 4-bit codes, batched queries, NVMe-resident rerank rows.

## D15. CPU worker pool: default 8 threads, up to 128

- Project direction: 8 worker threads by default, settable 1 to 128 (`xksm_set_threads`,
  clamped); the Ryzen 7 5800X has 8 cores and 16 hardware threads.
- Implementation: `src/core/pool.c`, persistent POSIX threads; the caller is worker 0;
  one broadcast per dispatch, completion counted under the mutex. POSIX threads instead of
  C11 `<threads.h>`: with GCC 16 and glibc, ThreadSanitizer does not intercept
  `thrd_create`/`mtx_lock` (it crashed at the first instrumented function of each worker),
  so the C11 version could not be verified; the pthread version passes the whole suite
  under ThreadSanitizer.
- Parallel scans split the rows into one contiguous slice per worker, each with its own
  top-k heap, merged by the caller; results are identical for 1 to 128 workers (tested).
- Measured: 4 threads are the fastest for the lattice scan on this host; 8 are 15 to 24 %
  slower; the exact f32 scan does not scale (memory-bound).

## D16. Lexical search: quoted terms, BM25, two-stage filtering

- Source: S4. Modern.
- `xksm_search`: each whitespace-separated term is double-quoted (embedded quotes doubled),
  joined by OR (`XKSM_MATCH_ANY`, default) or AND (`XKSM_MATCH_ALL`); a trailing `*` is a
  prefix search; `XKSM_MATCH_RAW` passes FTS5 syntax through and reports syntax errors as
  `XKSM_EINVAL`. Only active memories are returned. Order: BM25, then id (deterministic).
- Default ANY because BM25 already ranks memories matching more terms first and recall
  matters for context assembly; ALL is the precise mode.
- Two stages: FTS5 ranks alone (top W = max(4 x limit, 64)), the W rows are filtered by
  point lookups, W grows fourfold if too few survive while more matches exist; snippets
  only for the final hits. Measured 2.0x faster than joining every match at p50 (ANY),
  identical results (`reports/search-2026-11-06.md`).

## D17. Vector store: one vector per (memory, model) in SQLite, derived RAM index

- Schema v2 (`memory_vec`, first migration on top of real v1 stores): unit-normalized f32
  for the exact rerank plus the int8 square-lattice code and scale; deleted with its memory
  (foreign key, cascade). A model keeps one dimension; mixing is refused.
- The RAM index (ids, codes, scales, vectors in contiguous arrays) is derived: loaded on the
  first search for a model, dropped on any put or delete.
- `xksm_vector_search`: lattice top-R (default 100) on the worker pool, exact rerank, then
  the active / namespace / category filter, widening R fourfold while too few survive.
- Embeddings are supplied by the caller; choosing and wiring a local embedding model is a
  separate, open decision.
- Concurrency fix found by ThreadSanitizer: the lazily resolved CPUID dispatch in
  `kernels.c` and `sha256.c` was a data race when first used inside a parallel scan; both
  are C11 atomics now (relaxed, a plain load on x86).

## D18. Pure host-CPU SIMD dispatch (supersedes earlier specialized-card plans)

- Decision updated in `v0.4.0` (2026-12-04): XKS-Memory targets pure host-CPU execution with
  zero specialized accelerator hardware required. Runtime CPUID dispatch selects across three
  tiers: `avx2+fma` -> `ssse3+sse3` -> `scalar` (reported by `xksm_simd_name()`), covering
  square-lattice int8 scans, exact f32 rerank, and rSVD linear algebra, alongside SHA-NI /
  scalar SHA-256.
- An earlier 2026-11-06 draft explored offloading vector scans to specialized co-processor
  cards; those plans were retired in `v0.4.0` so any standard desktop, laptop, or server runs
  the full engine out of the box with zero proprietary drivers or cross-toolchains.
- Optional OpenCL GPU rSVD (`backends/opencl/`) stays opt-in and is never required.

## D19. Hybrid retrieval by reciprocal rank fusion (implements D6)

- `xksm_hybrid_search`: lexical and vector lists, each to depth 50 by default, fused with
  score = sum of w / (k + rank), k = 60, weights 1 and 1 by default; a list with weight 0,
  or with no input, is not run. Ties ordered by id.
- Every hit keeps its lexical and vector rank and score (0 = absent from that list) and
  the lexical snippet: the per-result explanation the interface shows.
- Verified: identical to an independent recomputation from the two component searches on
  50 random queries (`tests/test_hybrid.c`).

## D20. Semantic vectors without a neural model

- Project direction: no embedding model; a heuristic semantic embedding written from
  scratch in C, f32, with the GPU through OpenCL.
- Method (research: Levy, Goldberg, Dagan 2015; Krebs, Paperno 2016; Arora, Liang, Ma 2017;
  Halko, Martinsson, Tropp 2011): PPMI with context distribution smoothing over a
  harmonic-window co-occurrence matrix built from the store's own memories, randomized
  truncated SVD, word vectors (U + V) Sigma^0.5, SIF memory vectors minus the first
  principal component. Random indexing (incremental, no SVD) was considered and not chosen:
  lower accuracy in the literature.
- Persisted (schema v3: `semantic_vocab`, `semantic_meta`) so queries embed into the same
  space; memory vectors are stored under `xksm-semantic` in `memory_vec`.
- Measured: `reports/semantic-2026-11-06.md`. Limits: words absent from the corpus carry no
  signal; morphology and synonyms need subword composition and general text respectively.
- GPU: the whole randomized SVD also runs in OpenCL (built when OpenCL is found; opt-in
  since 2026-11-06 with `opts.gpu` = 1 or 2); measured 7.8x to 11.3x over the first CPU
  code. OpenCL rather
  than CUDA for portability across vendors (project rule).

## D21. Semantic port: word relations computed once by a model, used without it

- Project direction: multilingual and code support, maximum retrieval precision, size no
  concern; the model only builds data offline, everything at query time runs on the host CPU
  behind a vector-backend interface (`src/vector/backend.h`) with runtime CPUID SIMD dispatch
  (`avx2+fma` -> `ssse3+sse3` -> `scalar`), verified against the scalar reference.
- Port file (`tools/port_build`): whole-word vectors from the FP32 embedding model with a
  bucket per word (Unicode script; code identifiers from the store and named repositories);
  relations are only formed inside one bucket, so a multilingual model cannot return
  translations, and code relates only to code.
- Default (project decision 2026-11-06, best balance of term MRR and paraphrase recall;
  no neural model at query time): hybrid, BM25 on the typed query + vector scan with every
  content word expanded (port v2 on the 50-query set: term MRR 0.860, paraphrase MRR 0.213,
  paraphrase recall@10 0.480; vector side alone: term 0.855, paraphrase
  MRR 0.277, recall@10 0.440); `unknown_only` expands only words the store lacks
  (term precision preserved, no paraphrase gain). `xksm_semantic_port_set` records the port
  path in the store; `xksm_semantic_recall` / `xksm recall` is the default retrieval path.
  Measured in `reports/semantic-2026-11-06.md`.
- Known gap: CJK words are not word-marked in the model vocabulary (82 Han, 19 kana keys);
  they need another word source.

## D22. Semantic build on the CPU by default (AVX2/FMA)

- Project direction: memory embedding runs on the host CPU by default with runtime CPUID
  dispatch (`avx2+fma` -> `ssse3+sse3` -> `scalar`); optional OpenCL GPU rSVD stays opt-in
  behind the same verified interface.
- CholQR2 (80 % of the SVD) is reformulated as on the GPU: Gram Y^T Y over the worker pool,
  f32 FMA partials per 256-row chunk summed in double in a fixed order (deterministic), then
  R^-1 and Y R^-1 as a parallel GEMM instead of a row-serial triangular solve. The final
  projections U = Q U_B and V = Bt U_B / sigma use the same GEMM. AVX2/FMA kernels are
  selected by CPUID; the plain C fallback runs the same arithmetic and is tested too.
- Measured on the Ryzen 7 5800X, 2,856-memory store (vocabulary 16,972, nnz 1,912,601):
  SVD 3.320 s -> 0.449 s (7.39x), whole build 3.891 s -> 1.008 s; the RTX 3090 Ti takes
  0.339 s. Retrieval metrics are identical to the previous model.

## D23. Structured import: JSON, JSONL, CSV as rendered records

- A record (JSON top-level array element or whole document; JSONL line; CSV data row under
  its header) becomes text lines `path: value` (`a.b[2].c: text`; CSV: header name, empty
  header = `column N`). Strings are unescaped (surrogate pairs to UTF-8, lone surrogates
  refused, `\u0000` to a space), numbers and booleans kept as written, null and empty
  values omitted. Indexing sees words, not syntax; provenance points at the raw record.
- Strict grammar (RFC 8259, RFC 4180), nesting limit 256; any error refuses the whole
  import with line and column, like every import (one transaction).
- Records longer than 2 x chunk_target are split like text; every piece keeps the record's
  provenance.
- Verified: test_structured 68 checks, including 3,000 random mutations of valid inputs
  (accepted 549, refused 2,378, 0 partial imports or unexpected statuses) under ASan/UBSan.

## D24. Agent harness memory: every turn, per harness, exact time

- Project direction: every turn of Claude Code (and later omp, other harnesses) is logged
  into XKS-Memory and embedded for retrieval, with its exact date and time, segregated per
  harness with session management, installed as its own application with the memories
  outside the repository.
- A turn is a source (`xksm-turn://HARNESS/SESSION/ROLE/TIME_US`) with one memory per chunk;
  dialogue and trace (tool calls, results, thinking) are separate namespaces; recall into a
  prompt uses the dialogue namespace of the same harness and skips the current session.
- Claude Code: plugin (hooks + MCP server); omp: extension; others: `xksm turn` / `xksm
  context`. Verified in Claude Code 2.1.316 and omp 18.17.0 (recall crossed sessions).
- Schema 4: `kv` (state such as transcript offsets) and `session` (registry).
- Reference: docs/AGENTS_INTEGRATION.md.

## D25. Derived indexes as memory-mapped snapshots

- Each hook is a short process; rebuilding the vector index from 150,934 SQLite rows took
  0.211 s per call and the port targets 470 MB of copies. The index is now a mapped snapshot
  (`.vidx-<model hash>`) plus a RAM tail of rows appended after it, and the port targets are
  square-lattice int8 codes in a mapped `.ptgt` with exact f32 rerank on the port in place.
- Destructive changes bump a vector epoch and remove the snapshots at once (a deleted memory's
  vector must not survive on disk); appends never rewrite the snapshot.
- Measured: index load 0.031 s (6.8x); port expansion identical to f32 on all 642 expansions
  of the evaluation set; UserPromptSubmit 0.17 to 0.18 s from 0.63 to 0.66 s.

## D26. Function words dropped from ANY lexical queries

- In ANY mode a query of mostly function words matched nearly every memory (BM25 then ranks
  all of them): 0.212 s on 150,951 memories. A fixed English list (no length rule, so `rm`,
  `db`, `io` stay) is dropped when the query has other terms; ALL and RAW are unchanged;
  `XKSM_KEEP_STOPWORDS=1` restores the old behaviour.
- Measured: 0.039 s; term MRR unchanged in every mode; paraphrase MRR BM25 0.224 to 0.322,
  hybrid 0.206 to 0.272, default 0.213 to 0.251. The gain was not predicted: the data showed
  the function words were distorting BM25 rankings of paraphrase questions.

## D27. Terminal interface in Rust

- Crate `tui/` over the C ABI (first built on ratatui; replaced by D29); safe wrapper copies every C
  allocation into owned values. Views: sessions and turns, search (recall or words, three
  scopes), embedding state and coverage with rebuild, store and logging state.

## D28. Two 4-core pools: embedding and recall run on separate cores

- Project direction: multi-core embedding and recall, 4 cores each (the 5800X has 8).
- Each handle has a recall pool (vector scans, port expansion) and an embedding pool (table
  build), 4 workers each by default (`xksm_set_threads`, `xksm_set_embed_threads`,
  `XKSM_THREADS`, `XKSM_EMBED_THREADS`), so a build never takes recall's cores.
- Co-occurrence is partitioned by the first word of each pair (worker w owns a % nw == w):
  every pair is summed in the serial order, so pair weights are bit-identical with no locks;
  PPMI rows stay within one partition. The CSR build sorts triplets with a two-pass stable
  counting sort instead of qsort (16.95 M triplets).
- Recall runs BM25 in a thread on a second read-only connection while the vector branch runs
  on the calling thread; the fusion is unchanged.
- Measured (150,973 memories): build 17.18 s (8 threads, before) -> 11.02 s on 4 threads
  (cooc 4.65 -> 2.07 s, PPMI 3.68 -> 0.80 s), pairs 20,764,528 and non-zeros 16,951,298
  identical; 1-thread control 22.31 s. Recall 0.16 to 0.18 s -> 0.14 s, output identical.
  The recall pool's size made no difference (4 vs 8 threads: 0.147 to 0.151 vs 0.146 to
  0.153 s): its parallel part is milliseconds; the gain came from running the two branches
  concurrently. Evaluation metrics after a rebuild: identical.

## D29. The terminal interface uses no terminal crates

- Project rule: ratatui is never used, in any project. Its backend crate (crossterm) went
  with it: the crate now has no dependencies at all.
- `tui/src/term.rs` is the whole terminal layer: raw mode through `tcgetattr` /
  `cfmakeraw` / `tcsetattr` (restored on exit and on panic), the size through
  `ioctl(TIOCGWINSZ)` each frame, input through `poll` + `read` with an own decoder (CSI and
  SS3 keys, UTF-8; a lone ESC followed by a key in the same read is Esc then that key),
  output through a double-buffered cell grid (character, `wcwidth` display width, colour,
  bold) that writes only the changed cells, in one write per frame, and only when something
  changed.
- Measured, the same scripted session (search, scrolling, every view), interleaved, 2 runs
  each, 200 x 50 terminal, 150,982-memory store: CPU 0.61 / 0.61 s vs 0.94 / 0.95 s with
  ratatui (35 % less, library work included); peak RSS 188,668 to 189,048 KB vs 187,536 to
  187,848 KB (mappings of the store dominate); terminal output 89,916 / 89,923 bytes vs
  88,644 / 88,630 (1.4 % more: each style change writes a full SGR reset).

## D30. Memories in ~/XKS-memories: one search index plus a folder per session

- Project direction: the memory store lives in the home directory under `XKS-memories`, every
  memory under its session id and time; chosen layout (of three offered): per-session folders
  plus one index.
- `ROOT = $XKSM_HOME`, else `~/XKS-memories` (mode 700). The SQLite index (`.index/agents.xksm`,
  `$XKSM_STORE` overrides) stays authoritative for search, so recall is unchanged.
  `ROOT/HARNESS/YYYY-MM-DD_HHMMSS_SESSION/` (local start time) holds `session.md` and one file
  per turn, `YYYY-MM-DD_HH-MM-SS.mmm_ROLE_SHA8.md` (local time sorts chronologically; the
  content hash separates turns of the same millisecond), mode 600, holding exactly the stored
  turn. Files are written as each turn is stored; `xksm mirror` rewrites the tree from the
  index.
- Every path written is recorded in the index (`kv`): forgetting a session removes its files
  and folder; deleting the last memory of a turn removes its file and source
  (`xksm_mirror_prune`, used by the TUI).
- Migration of the existing store: `mv` on one filesystem (inodes kept, so processes holding
  the store open kept working), then `xksm mirror`: 3,901 memories and 2,341 turn sources
  before and after, 2,341 turn files and 7 session folders written in 0.44 s; `tools/install.sh`
  performs the same move for a store at the old location.

## D31. Live updates: the viewer polls a change counter; the hooks write after every tool

- Project direction: the TUI shows new notes and memories in real time, including the session
  that is running.
- Two gaps closed. The viewer re-read only the session list (every 5 s, skipped while a popup
  was open) and never an open turn list; and the Claude Code hooks wrote at turn boundaries
  only, so a long turn reached the store at its end.
- Change detection: `xksm_change_counter` = `PRAGMA data_version` (moves on every commit by
  another connection, any process) combined with the handle's own `sqlite3_total_changes64`.
  One prepared statement per poll; the TUI polls every 200 ms (the key wait of its loop).
  Rejected: file mtimes (WAL checkpoints and resets make them ambiguous), a fixed timer reload
  (costs work when nothing changed and still lags), inotify (Linux only, and a WAL write is not
  a commit).
- On a change everything on screen is reloaded with the selection kept by memory id; a
  selection on the newest end follows new rows; new rows are marked. Statistics come from a
  snapshot taken at the change, not from SQL on every frame. The next poll waits four times the
  last reload's duration, so a bulk writer elsewhere keeps the viewer under a fifth busy.
- Hooks: an async `PostToolUse` hook imports the transcript increment after every tool (the
  offset in `kv` and the dedup keys make repeated or overlapping calls store nothing twice).
- Measured (Ryzen 7 5800X): a turn written by another process is on screen 185 ms after the
  write (tmux 200x50, a 4,141-turn session open); idle CPU 0 ticks in 10 s, 10 writes in 10 s
  cost 1 tick (10 ms); the PostToolUse hook imported 600,700 transcript bytes (88 memories)
  in 0.08 s wall, and returns in under 0.01 s with nothing new.
- Verification: `tests/xksm-tui.sh` (ctest `xksm-tui`) runs a headless key script against
  a fixture store, with another process writing a turn into the open session, and compares 19
  screens (text and styled runs) byte for byte, in a UTF-8 and in the C locale (37 compared).

## D32. Integrity is checkable from the outside, and every memory list is newest first

- Project direction: verify that memories are properly hashed, show each memory's hash when
  it is opened in the TUI; new memories listed first.
- Hashes: `memory.checksum` = SHA-256 of the stored (normalized) text, `source.sha256` =
  SHA-256 of the source body (unique), a session file holds exactly its source's body and its
  name carries the first 8 hex digits of that hash. Public calls: `xksm_sha256_digest`,
  `xksm_source_sha256`, `xksm_file_matches`, `xksm_verify` (one read snapshot, writers keep
  running) and `xksm verify`; new status `XKSM_ECORRUPT`.
- Checked independently (OpenSSL SHA-256, a tcc program, not the engine's code) on a snapshot
  of the live store: 4,376 memories, 2,619 sources, 2,619 session files, 0 mismatches; a copy
  with one text and one body changed behind the library: both found (memory 1, source 2,619).
  `xksm verify` on the live store: 4,409 memories, 2,641 sources, 2,641 files, all match,
  0.024 s. Tests: FIPS 180-2 "abc", every kind of tamper (appended byte, removed file,
  changed text, changed body) with the first id, repair by `xksm mirror`.
- TUI: the open memory shows its SHA-256, its source's SHA-256 and size and its session file,
  each recomputed on opening and at every live update (green verified, red MISMATCH /
  DIFFERS / MISSING); `V` in the Store view verifies the whole store.
- Order: the turns of an open session are newest first (the latest on top, where live turns
  arrive, the selection following them), as the Sessions and Memories views already were
  (event time, then id: tested with ties and out-of-order inserts); search stays best first,
  `o` sorts it newest first.
- Addendum (same day): a live viewer that waits for a key shows nothing live. The Sessions
  view now shows the selected session's turns from the start (no Enter needed), the
  selection on the newest session follows a session that starts, moving the selection
  updates the preview, and the Memories view previews the selected namespace the same way.
  Golden test: three screens before any key (start, a turn written into the newest session
  arrives on top marked `+`, a new session is followed). Real store copy, tmux, untouched: a
  turn written by another process is the top row 206 ms after the write.

## D33. v0.4.0 release hardening: host-CPU SIMD, live-safe backup & merge, portable TUI shim

- **Pure host-CPU SIMD (`xksm_simd_name()`):** runtime CPUID selects `avx2+fma` ->
  `ssse3+sse3` -> `scalar`, guaranteeing fast local execution on both modern AVX2 hosts and
  older SSSE3/non-x86 hosts without specialized hardware.
- **Live-safe backup & idempotent merge (`xksm_backup`, `xksm_merge_from`):** copying a live
  WAL database with plain `cp` risks torn snapshots. `xksm_backup` uses atomic `VACUUM INTO`
  (with `sqlite3_backup` fallback), enforces mode `0600`, and computes a SHA-256 digest.
  `xksm_merge_from` merges active memories, sources, sessions, and compatible vectors
  idempotently by `(namespace, sha256)`. `xksm backup --github` enforces a private GitHub
  repository before pushing.
- **Portable TUI (`tui/src/termshim.c`, MSRV 1.75, `Cargo.lock` v3):** moved OS-specific
  `termios`, `TIOCGWINSZ`, `poll`/`read`, `wcwidth`, `localtime_r`, `chmod`, and
  `SIGTERM`/`SIGHUP` signal-safe terminal restore into a small C17 static archive compiled by
  `tui/build.rs` with `-Werror`. Kept zero third-party Rust crates while eliminating hardcoded
  Linux x86_64 struct layouts and supporting Ubuntu 24.04 LTS (`cargo 1.75`) out of the box.
- **Cross-distro installer & harness polish:** `tools/install.sh` validates SQLite >= 3.42
  and Cargo >= 1.75 (falling back to `-DXKSM_TUI=OFF`), stamps `$PREFIX/bin/xksm` into wrapper
  scripts (`xksm-agy-mcp`, `xksm-hook`, `xksm-run`, `xksm-cursor-hook`, `xks-memory.ts`),
  installs AGY atomically with `--strict` validation, non-clobberingly merges `omp`
  `mcp.json`, makes Claude Code `PreCompact` synchronous, and supports `--uninstall` without
  ever touching `~/XKS-memories`.

## D34. Artichoke zero-SQLite on-disk vectorized semantic database (`v0.6.0`)

- **Supersedes:** D1 (SQLite store), D2 (FTS5), D17 (SQLite `memory_vec` BLOBs), D25 (separate
  `.vidx-*`/`.svoc` sidecars), and D31 SQLite `PRAGMA data_version` polling.
- **Problem:** Even with `.vidx` and `.svoc` mmap workarounds, SQLite imposed B-tree overhead,
  WAL/FTS5 bloat (`426.41 MiB` for `96,910` memories), `5.842 ms/query` FTS5 latency,
  `libsqlite3` runtime coupling (requiring SQLite amalgamation for static `musl` builds and
  blocking Debian 12 / Ubuntu 22.04 stock packages), and syscall polling for cross-process live
  updates.
- **Implementation (`src/artichoke/`):**
  - Directory store (`~/XKS-memories/.index/agents.art/`):
    - `super.0` / `super.1`: double-buffered 4 KiB MVCC ping-pong superblocks authenticated by
      FIPS 202 `SHA3-512` (zero-syscall cross-process generation monitoring via `mmap`;
      automatic torn-write rollback).
    - `meta_hot.idx`: 64-byte exact cache-line per-memory hot record (`id`, `ns_id`,
      `category`, `state`, `pinned`, `has_vec`, `text_off`, `text_len`, `importance`,
      timestamps, `source_id`).
    - `meta_ext.idx`: 16-byte cold source byte-range array (`source_off`, `source_len`).
    - `hashes.idx`: 96-byte cryptographic digest array (`SHA-256[32] || SHA3-512[64]`).
    - `vectors.f16` (+ `vec_<id>.f16`): 64-byte cache-line-aligned dense IEEE-754 F16 slabs.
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
      serialization; readers are lock-free MVCC).
  - **4-tier runtime F16 VEX SIMD dispatch (`artichoke_simd.c`):** `avx2+fma+f16c` (256-bit
    VEX `vcvtph2ps` + 4-way unrolled `vfmadd231ps` + 4-row simultaneous `art_dot4_f16_f32` +
    software prefetch) -> `sse3+f16c` -> `sse3` -> portable C17 `scalar`.
  - **Zero SQLite at runtime:** `libxksm.a`, `xksm`, and `xksm-tui` are `ldd`-clean of
    `libsqlite3`. Only standalone `artichoke` (`tools/artichoke_port.c`: `port`,
    `verify-parity`, `inspect`, `bench`) links `libsqlite3`, opened strictly read-only.
- **Measured ground truth (Ryzen 7 5800X, `96,910` real memories / `96,893` active 128-dim
  vectors):**
  - Disk footprint: `330.23 MiB` vs `426.41 MiB` SQLite (`-22.6%`).
  - L3 working set: `24.22 MiB` (`vectors.f16`) + `6.05 MiB` (`meta_hot.idx`) = `30.27 MiB`
    (fits inside Ryzen 7 5800X `32 MiB` L3 cache).
  - Vector scan throughput: `0.442 ms/query` (`56.06 GFLOP/s`) on 4 threads; `1.500 ms/query`
    (`16.53 GFLOP/s`) on 1 thread.
  - F16 VEX vs F32 ground-truth parity (100 queries): `max |dcos| = 0.000189`, `Recall@10 =
    0.9960`.
  - Native Okapi BM25 (`lex.inv`): `1.022 ms/query` vs `5.842 ms/query` SQLite FTS5 (`5.7x`
    faster), `94.0%` top-10 overlap.
  - Lossless port: `7.12s` total (`lex.inv` built in `0.60s`), `0` mismatches across `96,910`
    memories, `53,773` sources, `55,112` KV entries, `154` sessions.

## D35. NSA CNSA 2.0 post-quantum crypto, `.art` archives, and `-keys` escrow (`v0.5.0`-`v0.6.0`)

- **Crypto (`src/core/crypto.c`, zero external crypto libraries):** Pure C17 NIST FIPS 202
  (`SHA3-256`, `SHA3-512`, `SHAKE128/256`, `HMAC/PBKDF2-HMAC-SHA3-512`), RFC 8439
  (`ChaCha20-Poly1305` with runtime `AVX2` 8-block SIMD / constant-time scalar fallback), and NIST FIPS 203
  (`ML-KEM-1024` Category 5 KeyGen/Encaps/Decaps with constant-time implicit rejection) in the
  chunked authenticated `XKSMENC3` container.
- **Single-file `.art` snapshots (`ARTARC01`):** Consistent MVCC Artichoke snapshots serialize
  to a single `.art` archive authenticated by a `SHA3-512` trailer, feeding seamlessly into
  `xksm backup`, `xksm restore`, `xksm sync`, `xksm merge`, `xksm export --format
  jsonl|md|tree|db --encrypt`, and `xksm backup --schedule hourly|daily|weekly|off`.
- **Zero-password GitHub private escrow:** `xksm backup --github` encrypts by default and
  provisions a separate strictly private `<owner>/<repo>-keys` repository, allowing full
  recovery on a clean host via `gh auth login && xksm restore --github` with zero memorized
  passphrases.

## D36. Persistent `config.ini` and complete 9-tab real-time Rust TUI (`v0.6.0`-`v0.7.0`)

- **Shared configuration (`src/core/config.c`):** `~/.config/xks-memory/config.ini` persists
  all 20 tuning parameters (including `cache_mb = 256`, `l3_buffer_mb = 8`, `ngram_residency = ram`,
  `turn_recall_*`, `max_per_session`, `mmr_max_cos`, `recency_days`, `cross_harness`, `threads`,
  `embed_threads`, `cache_percent`, `auto_rebuild_threshold`, `github_repo`, `backup_schedule`)
  across CLI, hooks, MCP, and TUI, with environment variables overriding `config.ini`.
- **9-tab Rust TUI (`tui/`, zero external crates, MSRV 1.75, zero SQLite linkage):**
  `1 Sess`, `2 Recall`, `3 Mems`, `4 Engine`, `5 Store`, `6 Backup`, `7 Agents`, `8 Config`,
  and `9 Hooks`. Header fits `74 <= 78` columns on 80-column terminals.

## D37. Strict `8 MiB` L3 buffer, `256 MiB` Host RAM cache, and Unlimited Disk (`v0.7.0`)

- **Why `8 MiB` L3:** A full 32 MiB CPU L3 cache is shared across all active cores, OS pages,
  host applications, and adjacent memory slabs. Attempting to occupy 24-32 MiB of L3 causes
  constant conflict evictions. Hard-capping the hot Q4+Q4n working set at `l3_buffer_mb = 8`
  (`XKSM_L3_BYTES_DEFAULT = 8 MiB`, `123,361` hot slots at `68 B/slot`) preserves L3 residency
  for the newest working set.
- **Enforcement (`src/artichoke/artichoke_store.c`, `src/vector/store.c`):**
  `art_set_l3_budget()` applies `POSIX_MADV_WILLNEED` to the newest `<= 8 MiB` tail of
  `vectors.q4`/`vectors.q4n` and `POSIX_MADV_SEQUENTIAL` to older overflow slots. Inside
  `vec_scan_q4_worker()`, hot slots (`s >= hot_start`) prefetch with temporal locality 3
  (`_MM_HINT_T0`), while cold overflow slots (`s < hot_start`) stream via non-temporal
  locality 0 (`_MM_HINT_NTA`) so scanning cold history cannot evict the `8 MiB` hot tail.
- **Host RAM & Disk:** Tier-1 Host RAM buffer defaults to `cache_mb = 256` (`256 MiB`);
  on-disk storage defaults to unlimited (`XKSM_MAX_SOURCE = 0`, `XKSM_MAX_TEXT = 0`) under
  `~/XKS-memories/.index/agents.art`.

## D38. Adaptive RWHT Orthogonal-Rotated Q4 + 1-Bit Binary KV Vector Engine (`v0.7.0`)

- **Orthogonal rotation (`src/vector/quant.c`):** Each 128-dim unit vector passes through a
  deterministic `128x128` Randomized Walsh-Hadamard Transform (`RWHT`, exact orthonormal
  `Q = H * D`, zero stored matrix, `O(D log D)` butterfly) to crush outlier coordinates before
  symmetric 4-bit quantization (`vectors.q4`, `64 B/vec` + `vectors.q4n`, `4 B/vec`) and 1-bit
  sign packing (`vectors.bin`, `16 B/vec`).
- **Adaptive crossover (`src/vector/store.c`):** Where F16 outperforms Q4 (`active <= 32,768`),
  `XKSM_VEC_SCAN=auto` stays on the F16 VEX slab. Above `32,768` vectors, it scans rotated Q4
  via AVX2 `vpmaddubsw`/`vpmaddwd` and exact-rescores the top candidate shortlist against
  `vectors.f16` (per-worker floor `max(limit * 4, ceil(512 / nw), 128)` so 1T and multi-thread
  produce identical `Recall@10`).

## D39. Active Context-Enhancing F16 N-Grams (Never Q4) & Live `telemetry.bin` (`v0.7.0`)

- **Strictly F16 & Dynamic `64 MiB` Base Growth (`ngrams.f16`):** Character 3-5-gram subword
  embeddings start at **`64.00 MiB` base** (`262,144` buckets x `128` IEEE-754 F16) and
  dynamically double (`64 -> 128 -> 256 MiB+`) whenever active bucket fill crosses `75%` as
  memories accumulate; kept strictly in F16 and NEVER quantized to Q4, persisting exact
  `active_buckets` and `total_ngram_tokens` in `art_ngram_hdr`. Word bigrams scale dynamically
  (`32,768 + vocab/3`) in `vocab.f16`, and all Artichoke vector/Q4/Bin/BM25 slabs grow dynamically.
- **DB + F16 N-Gram Exclusive Recall & `omp` `tool_call` Pre-Hook:** Injected context comes
  strictly from Artichoke DB + F16 n-grams (never reads plain-text `.md` files during recall).
  `omp` wires `tool_call` (`PreToolUse`, non-blocking `4000 ms` guard) alongside `before_agent_start`,
  error-inclusive `tool_result`, and every-turn `context` (`PreTurn`).
- **RAM or Disk residency (`ngram_residency = ram|disk`):** Loads the `8.00 MiB` F16 table into
  Host RAM (`ram`) or maps it zero-copy from disk (`disk`), bit-identical (`memcmp == 0`) across
  both modes and toggleable live via `N` in TUI Tab 4.
- **Active fusion on every embed:** In-vocab content words (`len >= 4`, non-stop) blend
  `0.85 * vocab_f16 + 0.15 * norm(ngram_f16)`; OOV words (`len >= 3`) contribute
  `0.85 * norm(ngram_f16)`; adjacent word bigrams contribute `0.50 * sif * bigram_f16`.
- **Lock-free cross-process `telemetry.bin` (v2):** `4096 B` `ARTTLM01` v2 atomic header
  (real-time throughput `GFLOP/s`/`Mvec/s`, read/write byte counters, recall hit/verbal/code/MMR/gate
  stats, plain-text `.md` sync parity, and live 6-phase DB build progress) + `64 x 2048 B` hook
  injection ring (`135,168 B` total) feeds Tab `4 Engine` and Tab `9 Hooks` without locks.

## D40. Plain-Text `.md` Source of Truth, `systemd --user` Login Build & 5-Harness Coherence (`v0.7.0`)

- **Zero-data-loss durability (`src/core/mirror.c`):** Every logged turn AND standalone memory
  is written atomically (`temp + fsync + rename`) as plain-text `.md` under `~/XKS-memories`
  and actively synced with the Host RAM cache and Artichoke DB. `xksm login-build --warm-ram`
  (wired into `systemd --user xksm-login-build.service` on `default.target`) verifies/rebuilds
  the entire DB from `.md` on every login after restart or crash, streams live progress to
  Tab `4 Engine`, and warms `256 MiB` Host RAM + `8 MiB` L3.
- **Paired Backup & Decrypt TUI (`tui/src/main.rs`):** Tab `6 Backup` pairs
  `[1] Backup & Encrypt` with `[2] Decrypt & Import` (`Left`/`Right`/`Space`) for symmetric
  `XKSMENC3` encryption, decryption, GitHub `-keys` escrow restore, file/dir import, and `.md`
  reconciliation, with zero `#[allow(dead_code)]` across the entire Rust crate.
- **Every-turn contextual coherence (`cli/harness.c`, `integrations/omp/xks-memory.ts`):**
  Every harness (`omp` `before_agent_start`/`tool_result`/`context` `PreTurn`, `agy`
  `PreInvocation`, `claude-code`, `codex`, `cursor`) reads the current turn plus recent context
  before model execution, strips nested wrappers (`sanitize_excerpt`), snaps cuts to coherent
  boundaries (`coherent_cut`), and scales recall count/budget dynamically by candidate density
  and semantic relevance. Pure x86_64 host-CPU target.

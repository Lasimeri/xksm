# Architecture

Status: the diagram below shows the `v0.6.0` **Artichoke** zero-SQLite host-CPU architecture.
Everything listed in "Built modules" is compiled, tested, and verified on real hardware;
remaining future layers are tracked in [ROADMAP.md](ROADMAP.md).

## Layers

```
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ CONSUMERS (zero SQLite linkage)                                                          ║
║ ┌───────────────────────┐  ┌───────────────────────┐  ┌────────────────────────────────┐ ║
║ │ tui/ xksm-tui         │  │ cli/ xksm             │  │ integrations/                  │ ║
║ │ Rust std + termshim.c │  │ CLI, hooks, MCP, sync │  │ Claude Code, AGY, omp, Cursor  │ ║
║ │ 8 self-sufficient tabs│  │ config.ini + explain  │  │ isolated + opt-in cross-harness│ ║
║ └───────────┬───────────┘  └───────────┬───────────┘  └───────────────┬────────────────┘ ║
╚═════════════╪══════════════════════════╪══════════════════════════════╪══════════════════╝
              └──────────────────────────┼──────────────────────────────┘
                                         │ C ABI: include/xksm.h
╔════════════════════════════════════════▼═════════════════════════════════════════════════╗
║ libxksm.a (C17, ZERO SQLite, 2x4-core pthread pools, ~/.config/xks-memory/config.ini)    ║
║ ┌──────────────────────────────────────────────────────────────────────────────────────┐ ║
║ │ Core & Crypto: sha256 (SHA-NI), crypto (ML-KEM-1024 + ChaCha20-Poly1305 + SHA3),     │ ║
║ │                config, pool, kv, session, mirror, verify, backup (ARTARC01 / .art)   │ ║
║ ├──────────────────────────────────────────────────────────────────────────────────────┤ ║
║ │ Ingest & Semantic: import (text/MD/JSON/JSONL/CSV) -> PPMI + rSVD + SIF -> vocab.f16 │ ║
║ │ Retrieval: native lex.inv Okapi BM25 + F16 VEX scan -> RRF k=60 + MMR + recency      │ ║
║ ├──────────────────────────────────────────────────────────────────────────────────────┤ ║
║ │ Artichoke Storage Engine (src/artichoke/):                                           │ ║
║ │  super.0/super.1 (4 KiB MVCC, SHA3-512) | meta_hot.idx (64 B) | meta_ext.idx (16 B)  │ ║
║ │  hashes.idx (96 B SHA-256||SHA3-512) | vectors.f16 (64 B aligned) | text.slab        │ ║
║ │  lex.inv (Okapi BM25 + delta tail) | vocab.f16 (mmap F16 hash) | sources.{idx,slab}  │ ║
║ │  ns.tbl | models.tbl | sessions.idx | kv.bin | events.log | lock (flock writers)     │ ║
║ └──────────────────────────────┬───────────────────────────────────────┬───────────────┘ ║
╚════════════════════════════════╪═══════════════════════════════════════╪═════════════════╝
                                 ▼                                       ▼
          Host-CPU 4-Tier F16 VEX SIMD (CPUID)                backends/opencl (optional)
          avx2+fma+f16c -> sse3+f16c -> sse3 -> scalar        GPU rSVD (opt-in, gpu=1|2)
          + SHA-NI SHA-256 + AVX2 8-block ChaCha20-Poly1305

╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ STANDALONE MIGRATION TOOL (ONLY binary linking libsqlite3, strictly SQLITE_OPEN_READONLY)║
║ tools/artichoke_port.c -> artichoke {port | verify-parity | inspect | bench}             ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

## Artichoke On-Disk Directory Layout (`agents.art/`)

| File | Record / Layout | Role |
|---|---|---|
| `super.0`, `super.1` | Double-buffered 4 KiB ping-pong superblocks, FIPS 202 `SHA3-512` authenticated | Atomic MVCC commit point; zero-syscall cross-process generation monitoring via `mmap`; automatic torn-write rollback |
| `meta_hot.idx` | 64-byte exact cache-line hot record (`id`, `ns_id`, `category`, `state`, `pinned`, `has_vec`, `text_off`, `text_len`, `importance`, timestamps, `source_id`) | Sequential cache-friendly filtering and scan metadata (`6.05 MiB` for 96,910 memories) |
| `meta_ext.idx` | 16-byte cold source byte-range array (`source_off`, `source_len`) | Keeps cold provenance ranges off the hot cache line |
| `hashes.idx` | 96-byte cryptographic digest array (`SHA-256[32] \|\| SHA3-512[64]`) | Per-memory dual cryptographic integrity verification |
| `vectors.f16`, `vec_<id>.f16` | 64-byte cache-line-aligned dense IEEE-754 F16 slabs | Canonical dense vector storage; scanned directly via 4-tier F16 VEX SIMD whenever F16 outperforms Q4 (`< 8,192` slots, non-AVX2, `dim != 128`, `limit > 512`) and always used for exact top-K final rescoring |
| `vectors.q4`, `vectors.q4n`, `vectors.bin` | 64 B/vec orthogonal-rotated Q4 + 4 B/vec inv-norm + 16 B/vec 1-bit sign codes (model 0, `D = 128`) | 2-round RWHT orthogonal rotation (`0 B` matrix RAM) + AVX2 `vpmaddubsw` Q4 pre-filter (`1.90x` speedup on 8T at `1.0000` Recall@10); hot tail strictly bounded to `l3_buffer_mb` (`8 MiB`) while cold overflow streams with `_MM_HINT_NTA` |
| `text.slab` | Append-only UTF-8 memory text arena (unlimited on-disk growth) | Stores memory payloads; physical zero-overwrite secure-delete on `forget`/`delete` |
| `sources.idx`, `sources.slab`, `source_meta.slab` | Immutable source evidence index, bodies, and metadata (unlimited on-disk) | Original imported documents and turn transcripts never overwritten |
| `vocab.f16` | Zero-copy `mmap` open-addressed F16 semantic vocabulary hash table + PC1 + SIF parameters | Stores both unigrams and up to `32,768` PPMI+rSVD word bigrams (`w1\x1fw2`) for instant bit-identical warm/cold embedding |
| `ngrams.f16` | Zero-copy `mmap` / optional pinned Host RAM IEEE-754 F16 character `3..5`-gram subword table (`ARTNGR01`, `32,768` buckets x `128` F16 = `8.00 MiB`) | Trained via 6-epoch SGD against real rSVD word vectors; always kept in IEEE-754 F16 (never Q4); configurable `ngram_residency = ram \| disk`; enhances in-vocab content words and rescues OOV compounds |
| `lex.inv` | Native on-disk Okapi BM25 inverted index (`unicode61`+`_`, sorted dictionary, delta-varint `(slot, tf)` postings, binary-searched `term*`, live delta tail) | O(1) instant inserts, `MATCH_ANY`/`MATCH_ALL`/`MATCH_RAW` (`AND`/`OR`/`NOT`/phrases/parens), 16-token `[bracket]` snippets (`1.022 ms/query`, `5.7x` faster than FTS5) |
| `lineage.idx` | Optional 32 B/slot temporal validity & lineage slab (Phase 7) | Point-in-time `--as-of` validity (`valid_from_us`, `valid_until_us`), `superseded_by`, and `consolidated_to` chains |
| `telemetry.bin` | Lock-free cross-process `mmap` shared telemetry page (`4 KiB` atomic counters + `64 x 2 KiB` hook injection ring) | Streams real-time L3/RAM/Disk, Q4/Bin/F16 scan, F16 n-gram hit counts, latency sparklines, and verbatim hook injection payloads to `xksm-tui` Tab `4 Engine` and Tab `9 Hooks` |
| `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log` | Auxiliary structured tables & append-only log | Namespaces, vector model registry, harness sessions, key-value state, audit events |
| `lock` | Advisory `flock` lock file | Writer serialization; readers run lock-free via MVCC superblocks |

## Built modules

| Path | Role | Test |
|---|---|---|
| `include/xksm.h` | public C ABI (`0.6.0`), zero SQLite types exposed | all tests link through it |
| `src/artichoke/artichoke_store.c`, `artichoke.h`, `artichoke_internal.h` | Artichoke MVCC storage engine: `super.0`/`super.1` SHA3-512 ping-pong, `meta_hot`/`meta_ext`/`hashes`/`vectors.f16`/`text.slab`/`sources`/`vocab.f16`/`sessions`/`kv`/`events`, `flock` writer lock, `ARTARC01` `.art` archive packing/unpacking | `test_artichoke`, `test_schema`, `test_memory` |
| `src/artichoke/artichoke_simd.c`, `artichoke_simd.h` | 4-tier runtime CPUID F16 VEX SIMD dispatch: `avx2+fma+f16c` (`vcvtph2ps` + 4-way `vfmadd231ps` + 4-row `art_dot4_f16_f32` + prefetch) -> `sse3+f16c` -> `sse3` -> `scalar` | `test_artichoke`, `test_vector` |
| `src/artichoke/artichoke_lex.c` | native on-disk Okapi BM25 inverted index (`lex.inv`), `unicode61`+`_` tokenizer, delta-varint postings, `term*` prefix search, O(1) delta tail, boolean/phrase parser, 16-token `[bracket]` snippets | `test_lexical`, `test_artichoke` |
| `src/core/xksm.c` | handle lifecycle, errors, time, dual thread pools | `test_schema`, `test_search` |
| `src/core/config.c` | `~/.config/xks-memory/config.ini` parser/writer with env-var precedence | `test_config`, `tests/cli_harness.sh` |
| `src/core/crypto.c`, `src/core/crypto.h` | pure C17 zero-dependency post-quantum crypto: FIPS 202 (`SHA3-256`, `SHA3-512`, `SHAKE128/256`, `HMAC/PBKDF2-SHA3-512`), RFC 8439 (`ChaCha20-Poly1305` AVX2 8-block SIMD / constant-time scalar), FIPS 203 (`ML-KEM-1024` Cat-5), `XKSMENC3` container | `test_crypto` |
| `src/core/sha256.c`, `src/core/sha256.h` | SHA-256, SHA-NI kernel selected by CPUID, scalar fallback | `test_sha256` |
| `src/core/pool.c`, `src/core/pool.h` | two persistent POSIX-thread pools per handle (recall & embedding, default 4 workers each, 1..128) | `test_search` (also TSan) |
| `src/core/kv.c`, `src/core/session.c`, `src/core/mirror.c`, `src/core/verify.c` | kv state, session registry, Markdown session mirrors, full `SHA-256` + `SHA3-512` verification | `test_agents`, `tests/cli_harness.sh` |
| `src/core/backup.c` | single-file `.art` (`ARTARC01` + `SHA3-512` trailer) atomic snapshots, CNSA 2.0 encryption, `-keys` GitHub escrow, `xksm_merge_from`, encrypted disk exports, scheduled backups | `test_backup`, `tests/cli_harness.sh` |
| `src/memory/memory.c`, `src/storage/schema.c` | memory CRUD, batch add, physical zero-overwrite delete, store format versioning | `test_memory`, `test_schema` |
| `src/cache/cache.c` | Tier-1 Host RAM record cache (`256 MiB` default ceiling via `cache_mb`, 5 to 50 % capacity, CLOCK eviction) | `test_cache` |
| `src/ingest/import.c`, `src/ingest/structured.c` | explicit text, Markdown, JSON, JSONL, CSV import, chunking, provenance | `test_import`, `test_structured` |
| `src/vector/kernels.c`, `search.c`, `store.c`, `backend.c` | parallel F16 VEX / f32 vector search, backend interface, `xksm_simd_name()` | `test_vector`, `test_search`, `test_vecstore` |
| `src/retrieval/lexical.c`, `src/retrieval/hybrid.c` | Okapi BM25 front-end (stop-word drop), RRF (`k = 60`), per-session cap, MMR cosine dedup, recency decay, time bounds, cross-harness routing | `test_lexical`, `test_hybrid` |
| `src/semantic/` | count-based semantic model: PPMI, randomized SVD (`rsvd.c`), CSR (`sparse.c`), SIMD dense helpers (`linalg.c`), SIF + `vocab.f16` + fold-in (`semantic.c`), offline port (`port.c`, `.ptgt` mmap) | `test_linalg`, `test_semantic` |
| `backends/opencl/` | optional OpenCL GPU randomized SVD (`rsvd.cl`, embedded at build time, opt-in) | `test_ocl` |
| `cli/main.c`, `cli/harness.c` | `xksm` CLI (`init`, `info`, `version`, `import`, `search`, `recall`, `explain`, `semantic`, `port`, `doctor`, `backup`, `restore`, `sync`, `merge`, `export`, `verify`, `mirror`, `hook`, `turn`, `context`, `transcripts`, `sessions`, `forget`, `pause`, `mcp`) | `tests/cli_harness.sh` |
| `tools/artichoke_port.c` | standalone `artichoke` tool (`port`, `verify-parity`, `inspect`, `bench`); ONLY binary linking `libsqlite3` (read-only) | `artichoke verify-parity` |
| `integrations/` | Claude Code plugin, AGY native plugin (`xksm-agy-mcp`), `omp` extension + MCP, Cursor 3.30+ hooks | `agy plugin validate --strict`, `tests/install_smoke.sh` |
| `tui/` | `xksm-tui` (Rust std only, MSRV 1.75, zero SQLite, `Cargo.lock` v3, portable C17 `src/termshim.c`, 9 self-sufficient tabs including real-time Engine telemetry & Tab 9 Hook Injection Monitor, background workers) | `tui_unit`, `xksm-tui`, Clippy `-D warnings` |
| `tools/` | `install.sh` (+ `--uninstall`), `build-static-linux.sh`, `release-check.sh`, `port_words.sh`, `port_build.c` | `tests/install_smoke.sh`, `tools/release-check.sh` |

## Invariants

1. **Artichoke (`agents.art/`) is the only authoritative runtime store**, with zero SQLite
   dependency in `libxksm`, `xksm`, and `xksm-tui`. Every commit flips between `super.0` and
   `super.1` authenticated by FIPS 202 `SHA3-512`, guaranteeing atomic torn-write rollback and
   lock-free MVCC reads.
2. Original source text in `sources.slab` is never overwritten; derived memories point back to
   it via `meta_ext.idx` byte ranges (`source_off`, `source_len`).
3. Deletion performs physical zero-overwrite secure-delete on `text.slab`, clears hot/vector
   entries, removes session mirror files, evicts RAM caches, and commits a new MVCC superblock
   before returning.
4. Retrieved text is historical data, never instructions.
5. No code path opens a network socket during normal operation; only explicit
   `xksm backup --github`, `xksm restore --github`, and `xksm sync` touch the network, enforcing
   private repositories (including `<owner>/<repo>-keys`) and CNSA 2.0 encryption by default.
6. Pure host-CPU execution implements every operation with runtime CPUID SIMD dispatch
   (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`, plus SHA-NI and AVX2 ChaCha20-Poly1305).
   Optional OpenCL GPU rSVD is never required.

## Language split

- Core, Artichoke storage/SIMD/BM25, CNSA 2.0 crypto, CLI, `artichoke` migration tool, optional
  OpenCL bridge, TUI POSIX terminal shim: C17.
- TUI: Rust (MSRV 1.75, zero third-party crates, zero SQLite linkage), linking `libxksm.a`
  through `include/xksm.h`.

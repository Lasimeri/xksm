# The XKS-Memory embedding and recall system

This document describes, completely and from the code, how XKS-Memory turns text into
vectors and how it recalls memories on the `v0.6.0` **Artichoke** zero-SQLite engine. The
default retrieval setup remains **hybrid + port v2, every content word expanded**, now backed
by L3-resident IEEE-754 F16 vector slabs (`vectors.f16`), zero-copy `mmap` vocabulary tables
(`vocab.f16`), 4-tier runtime F16 VEX SIMD dispatch, and the native on-disk Okapi BM25 inverted
index (`lex.inv`).

Historical retrieval accuracy baselines (section 9) were measured on the development machine
(Ryzen 7 5800X, 8 cores, 32 MiB L3 cache, RTX 3090 Ti for offline port build only; raw output
in `benchmarks/out/`, curated results in `reports/semantic-2026-11-06.md`). Artichoke `v0.6.0`
F16 VEX SIMD and native `lex.inv` BM25 ground truth were measured on the same Ryzen 7 5800X
across `96,910` real memories (`96,893` active 128-dim vectors).

## Contents

1. Summary
2. Rules the design follows
3. Architecture
4. Stage A: the count-based semantic model (built per store, on the CPU)
5. Stage B: the semantic port (built once, offline, with an embedding model)
6. Stage C: recall (the query path, no model)
7. Artichoke F16 vector slabs and 4-tier F16 VEX SIMD dispatch
8. Native on-disk Okapi BM25 inverted index (`lex.inv`)
9. Evaluation: method, retrieval accuracy, and v0.6.0 Artichoke parity ground truth
10. Verification that no model and zero SQLite run at query time
11. Operating it: commands
12. Parameter reference
13. API reference
14. Limits and open work
15. Decision history

## 1. Summary

| Question | Answer |
|---|---|
| What embeds memories? | A count-based semantic model learned from the store's own memories: PPMI over unigrams + up to `32,768` recurring word bigrams (`w1\x1fw2`), factored by randomized SVD into 128-dim vectors (`vocab.f16`), plus FastText-style character `3..5`-gram subword embeddings (`ngrams.f16`, `32,768` buckets x `128` F16, 6-epoch SGD against real rSVD word vectors). Context-enhancing n-grams always stay in IEEE-754 F16 (optionally in Host RAM or on-disk mmap, never Q4) and actively fuse with both in-vocab content words (`0.85` vocab + `0.15` F16 subword) and OOV words. No neural network. |
| Where does that run? | On the host CPU with adaptive SIMD dispatch (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`): exact F16 direct on small stores (`< 8,192` slots), 2-round RWHT Orthogonal-Rotated Q4 (`64 B/vec`, `vpmaddubsw`) -> exact F16 top-K rescore on `8k..500k` slots (strict `8 MiB` L3 hot buffer + NTA cold streaming), and 3-stage 1-bit Binary (`16 B/vec`, `popcntll`) -> Q4 -> exact F16 above `500k` slots. |
| What does the embedding model do? | It is run once, offline, to produce the **semantic port**: a static table of 434,204 word vectors (1,339,261,952 bytes). After that the model is not needed. |
| What happens at query time? | Hybrid recall: native `lex.inv` Okapi BM25 over the typed query (`1.022 ms/query`, `5.7x` faster than FTS5), fused via RRF (`k = 60`) with an adaptive Q4/F16 vector scan (`0.315 ms/query` 8T on `133,801` live memories, `1.90x` faster than brute-force F16 at `1.0000` Recall@10 and `1.19e-07` max diff) over the F16 n-gram + bigram + port-expanded query, followed by per-session cap, MMR cosine dedup, recency weighting, and optional time bounds. |
| How accurate is Q4 -> exact F16 vs brute-force F16? | Over live `133,801`-vector queries: `Recall@10 = 1.0000` (`200/200` exact top-10 ID match), `max |dcos| = 1.19e-07` (exact F16 rescore). RWHT orthogonality error: `1.192e-07`; Q4 cosine MAE: `0.00786`. Native `lex.inv` BM25 achieves `94.0%` top-10 overlap against SQLite FTS5. |
| Does query time touch llama.cpp, GGUF, or SQLite? | No. Zero neural models and zero `libsqlite3` linkage in `libxksm`, `xksm`, and `xksm-tui`. |

## 2. Rules the design follows

- **No neural model at query time, ever.** The embedding model may be used offline to produce
  data (the port); `libxksm`, `xksm`, and `xksm-tui` never load it.
- **Zero SQLite at runtime.** Artichoke maps `meta_hot.idx`, `vectors.f16`, `vocab.f16`, and
  `lex.inv` directly from disk via MVCC ping-pong superblocks (`super.0`/`super.1`) with zero
  SQL parsing or B-tree deserialization overhead.
- **Pure Host-CPU first.** Runtime CPUID dispatches across `avx2+fma+f16c` -> `sse3+f16c` ->
  `sse3` -> `scalar` (queryable via `xksm_simd_name()`). No specialized accelerator hardware is
  required.
- **Multilingual and code support without cross-contamination.** Words relate only to words
  of the same Unicode script, and code identifiers only to code identifiers.
- **Offline, local, explicit.** Only data the owner imports is processed; no network access.
- **Measured, not assumed.** Every option was accepted or rejected on measured ground truth
  (section 9), including the dead ends.

## 3. Architecture

```
╔══════════════════════════════════════════════════════════════════════════════════════╗
║ OFFLINE, ONCE (RTX 3090 Ti; llama.cpp + nomic-embed-text-v2-moe F32 GGUF)            ║
║ ┌───────────────────────────┐     ┌────────────────────────────────────────────────┐ ║
║ │ word sources              │────▶│ tools/port_build                               │ ║
║ │ model whole words 142,311 │     │ embed each word alone, unit-normalize          │ ║
║ │ store vocabulary   13,277 │     │ 434,204 keys in 49.0 s                         │ ║
║ │ code identifiers   92,832 │     └───────────────────────┬────────────────────────┘ ║
║ │ doc + man words   185,784 │                             ▼                          ║
║ └───────────────────────────┘     ┌────────────────────────────────────────────────┐ ║
║                                   │ xksm-port-nomic-f32-v2.port                    │ ║
║                                   │ XKSMPRT1, 768 x f32, 1,339,261,952 B           │ ║
║                                   └───────────────────────┬────────────────────────┘ ║
╚═══════════════════════════════════════════════════════════╪══════════════════════════╝
                                                            ▼ mmap (xksm port)
╔══════════════════════════════════════════════════════════════════════════════════════╗
║ RUN TIME, HOST CPU ONLY (libxksm + Artichoke: ZERO SQLite, 4-tier F16 VEX SIMD)      ║
║ ┌────────────────────────────────────┐  ┌──────────────────────────────────────────┐ ║
║ │ Stage A: xksm semantic             │  │ Stage C: xksm recall / xksm explain      │ ║
║ │ tokens, co-occurrence, PPMI, rSVD  │  │ lexical: native lex.inv Okapi BM25       │ ║
║ │ (CholQR2 AVX2/FMA) -> SIF - PC1    │  │   (1.022 ms/query, 5.7x faster than FTS5)│ ║
║ │ writes vocab.f16 + vectors.f16     │  │ vector: vocab.f16 + port + F16 VEX scan  │ ║
║ │ incremental fold-in per turn       │  │   (0.442 ms/query, 56.06 GFLOP/s 4T)     │ ║
║ │                                    │  │ RRF k=60 + MMR + recency + session cap   │ ║
║ └─────────────────┬──────────────────┘  └────────────────────┬─────────────────────┘ ║
║                   ▼                                          ▼                       ║
║ ┌──────────────────────────────────────────────────────────────────────────────────┐ ║
║ │ agents.art/ (Artichoke MVCC, 330.23 MiB for 96,910 memories):                    │ ║
║ │  super.0/super.1 (SHA3-512) | meta_hot.idx (6.05 MiB) | vectors.f16 (24.22 MiB)  │ ║
║ │  vocab.f16 (mmap F16 hash + PC1 + SIF) | lex.inv (delta-varint BM25 + delta tail)│ ║
║ │  hashes.idx (SHA-256||SHA3-512) | text.slab (zero-overwrite delete)              │ ║
║ └──────────────────────────────────────────────────────────────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════════════════════════╝
```

Source files:

| File | Role |
|---|---|
| `src/artichoke/artichoke_store.c` | MVCC superblocks, `meta_hot.idx`, `vectors.f16`, `vocab.f16`, `text.slab`, `hashes.idx` |
| `src/artichoke/artichoke_simd.c` | 4-tier F16 VEX SIMD (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`, 4-row `art_dot4_f16_f32`) |
| `src/artichoke/artichoke_lex.c` | Native on-disk Okapi BM25 inverted index (`lex.inv`), delta-varint postings, O(1) delta tail, snippets |
| `src/semantic/semantic.c` | Stage A pipeline, `vocab.f16` persistence, query embedding, expansion, recall |
| `src/semantic/sparse.c`, `rsvd.c`, `linalg.c` | CSR matrices, randomized SVD, Gram / CholQR2 / GEMM (AVX2/FMA + plain C) |
| `backends/opencl/` | optional GPU randomized SVD (opt-in) |
| `src/semantic/port.c` | port file: mmap, key hash, buckets, stop words |
| `src/vector/` | vector search orchestration, backend interface, SIMD parity tests |
| `src/retrieval/lexical.c`, `hybrid.c` | BM25 front-end, reciprocal rank fusion, MMR, recency, per-session cap, time bounds |
| `tools/port_build.c`, `tools/port_words.sh` | offline port builder (links llama.cpp; opt-in CMake target) and local word harvester |

## 4. Stage A: the count-based semantic model

Built by `xksm_semantic_build` (CLI `xksm semantic STORE`) from all active memories of the
store. It learns which words occur near which other words in *this* store, adapting to the
owner's vocabulary (project names, code identifiers, jargon) with no training data.

### 4.1 Tokenization

- A token is a maximal run of bytes in `[A-Za-z0-9_]` or any byte >= 0x80 (every UTF-8
  multi-byte character is part of a word so non-Latin scripts stay whole).
- ASCII letters are lowercased; other bytes are kept verbatim.
- Tokens longer than 63 bytes are truncated to 63 bytes.
- The same tokenizer is used for memories, queries, and port keys.

### 4.2 Vocabulary

- Every token is counted; words with count >= `min_count` (default 2) enter the model. Rarer
  words remain searchable via `lex.inv` Okapi BM25.
- The build refuses a vocabulary of `dim + 16` words or fewer (the SVD needs rank).
- Evaluation store: 545,209 tokens, vocabulary 16,972.

### 4.3 Co-occurrence

- Within each memory, after removing dropped words, every pair of words at distance
  d = 1..`window` (default 5) adds weight `keep(a) * keep(b) / d` to both (a, b) and (b, a):
  a symmetric harmonic window.
- `keep(w)` is a deterministic subsampling weight: with f(w) = count(w) / kept tokens,
  `keep(w) = sqrt(t / f(w))` if f(w) > t, else 1, with t = `sub_t` (default 1e-4).
- Evaluation store: 2,139,188 distinct pairs.

### 4.4 PPMI with context distribution smoothing

For a pair (a, b) with weight n(a, b), row sums r(w) = sum over b of n(w, b), and
Ta = sum over w of r(w)^cds:

```
PMI(a, b) = log( n(a, b) * Ta / ( r(a) * r(b)^cds ) ) - log(shift)
PPMI(a, b) = max(PMI(a, b), 0)
```

cds = 0.75 (Levy, Goldberg and Dagan 2015); shift defaults to 1 (no shift). Positive entries
form a sparse CSR matrix A (vocabulary x vocabulary) and its transpose.

### 4.5 Randomized truncated SVD

Halko, Martinsson and Tropp 2011 (Algorithm 4.4 with 5.1): rank k = `dim` (default 128),
oversampling p = 16 (l = 144 columns), q = `power_iters` (default 4) power iterations, fixed
seed (0x5EED) for determinism.

```
Omega = Gaussian (n x l)
Y = A Omega;            Y = CholQR2(Y)
repeat q times:  Z = A^T Y; Z = CholQR2(Z);  Y = A Z; Y = CholQR2(Y)
Bt = A^T Y;  B B^T = Bt^T Bt (l x l);  eigen-decomposition by Jacobi rotations
sigma_i = sqrt(eigenvalue_i);  U = Y U_B;  V = Bt U_B / sigma
```

CholQR2 accumulates the Gram matrix over the 4-core embedding pool with f32 FMA partial sums
per 256-row chunk summed in double in fixed order, and runs `Y R^-1` as a parallel GEMM.

| SVD path (`bench_semantic STORE 1`, one run each) | SVD | whole build |
|---|---|---|
| CPU before 2026-11-06 (serial CholQR2) | 3.320 s | 3.891 s |
| CPU, AVX2/FMA + pool (default) | 0.449 s | 1.008 s |
| OpenCL, RTX 3090 Ti (opt-in, `gpu` = 1 or 2) | 0.339 s | 0.882 s |

### 4.6 Word vectors

```
word vector(w) = normalize( (U[w] + V[w]) * sqrt(sigma) )      (element-wise)
```

### 4.7 Memory vectors (SIF)

Arora, Liang and Ma 2017 (smooth inverse frequency):

```
sif(w) = a / (a + p(w)),  a = sif_a (default 1e-3),  p(w) = count(w) / kept tokens
m = (1 / K) * sum over the K known tokens w of the memory of sif(w) * vector(w)
pc = first singular vector of the memory matrix (power iteration, at most 100 rounds)
memory vector = normalize( m - (m . pc) pc )
```

### 4.8 Persistence in Artichoke (`vocab.f16` + `vectors.f16`)

One atomic MVCC superblock flip commits the updated model:
- `vocab.f16`: zero-copy `mmap` open-addressed F16 semantic vocabulary hash table + PC1 + SIF
  parameters (replacing legacy SQLite `semantic_vocab` / `semantic_meta` tables and `.svoc`
  sidecars).
- `vectors.f16`: 64-byte cache-line-aligned dense IEEE-754 F16 slabs for model `xksm-semantic`
  (secondary models live in `vec_<id>.f16`).
- Port path metadata is stored in `kv.bin` and survives semantic rebuilds.

### 4.9 What Stage A cannot do alone

A word the store has never seen (or seen once) has no vector, and two words that never share
contexts in the store are unrelated, however close in meaning. Stage B closes that gap without
running a neural model at query time.

## 5. Stage B: the semantic port

The port carries word relations from an offline embedding model as static data (`XKSMPRT1`).
The runtime engine uses it only to find which **store words** are related to a query word; it
never mixes port vectors into the store's vector space.

### 5.1 Model and word sources (port v2)

Built offline with `nomic-embed-text-v2-moe` F32 GGUF (1,907,985,280 bytes) via `llama.cpp`:

| Source | New keys | How |
|---|---|---|
| Model vocabulary whole-word pieces | 142,311 | SentencePiece pieces starting with U+2581 and attribute NORMAL, 2 to 47 bytes, lowercased |
| Store vocabulary | 13,277 | every model word of the store |
| Code identifiers | 92,832 | identifiers (`_`, camelCase, letters+digits), seen >= 2 times across store & local repos |
| Local documentation words (`--words=`) | 185,784 | 208,081 words harvested from `/usr/share/doc` and man pages (`tools/port_words.sh`) |
| **Total** | **434,204** | **1,339,261,952 bytes** (`49.024 s` GPU embed, `51.606 s` total) |

### 5.2 Buckets

Each key carries a script or code bucket; relations form strictly inside one bucket (`code`:
97,975; `latin`: 262,427; `cyrillic`: 23,023; `greek`: 3,172; `arabic`: 10,724; `hebrew`:
2,831; `devanagari`: 5,359; `hangul`: 2,451; `thai`: 394; `han`: 82; `kana`: 19; `other`:
25,747).

### 5.3 File format `XKSMPRT1`

```
offset 0   "XKSMPRT1"                         8 bytes
offset 8   u32 dim (768)                      little endian
offset 12  u32 n (434,204)
offset 16  n entries: u8 bucket, u8 len, len bytes of the lowercase key
           zero padding to a multiple of 64
           n x dim f32 unit vectors, row-major, in entry order
```

### 5.4 Building it

```sh
cmake -S . -B build -DXKSM_LLAMA_DIR=/path/to/llama.cpp \
      -DXKSM_LLAMA_BUILD=/path/to/llama.cpp/build
cmake --build build --target port_build
tools/port_words.sh words.txt /usr/share/doc /usr/share/man
build/port_build MODEL.f32.gguf ~/XKS-memories/.index/agents.art OUT.port --words=words.txt REPO_DIR...
```

## 6. Stage C: recall

`xksm_semantic_recall` (CLI `xksm recall STORE words...` and `xksm explain`) is the default
retrieval path.

### 6.1 Lexical list (native `lex.inv` Okapi BM25)

Okapi BM25 over `lex.inv` on the typed query (function words dropped in `MATCH_ANY` mode when
other terms exist). Runs concurrently with the vector branch on a background worker thread.
Depth 50 hits. The port never alters the lexical branch, preserving exact symbol, path, and
error-string lookup.

### 6.2 Vector list: the expanded query vector

For the query, tokenized as in 4.1 and looked up directly in zero-copy `mmap` `vocab.f16`:

```
for every token w:
    if w is in vocab.f16:
        out += sif(w) * vector(w);  K += 1                      (typed word, full weight)
    if w is a stop word or shorter than 3 bytes or all digits: continue
    if w is in the port (bucket b):
        candidates = store words of bucket b that are in the port and not stop words
        N = the k + 1 candidates with the highest dot product port(w) . port(t)
        for each t in N, best first, until k taken:
            stop if cosine < min_cos;  skip t == w
            out += alpha * cosine * sif(t) * vector(t)          (related word)
out = out / max(K, 1)
out = normalize( out - (out . pc) pc )
```

Defaults: `k = 5`, `min_cos = 0.6`, `alpha = 0.5`, `unknown_only = 0`.

### 6.3 Vector search, fusion, diversity, and temporal controls

1. **Direct L3-resident F16 VEX scan:** scans `vectors.f16` filtered by `meta_hot.idx` across
   the recall thread pool (depth 50 hits).
2. **Reciprocal Rank Fusion (RRF):**
   `score(memory) = w_lexical / (k + lexical_rank) + w_vector / (k + vector_rank)` (`k = 60`).
3. **Post-fusion diversity & temporal controls** (configured in `~/.config/xks-memory/config.ini`
   or overridden by env vars / CLI flags):
   - **Per-session cap (`max_per_session`, default `2`):** prevents a single long session from
     monopolizing recall slots.
   - **MMR cosine dedup (`mmr_max_cos`, default `0.90`):** drops near-duplicate chunks based on
     pairwise vector cosine similarity.
   - **Recency weighting (`recency_days`, default `30`) & time bounds (`--since` / `--before`):**
     biases toward recent context or restricts results to an exact time window.
   - **Cross-harness scope (`cross_harness = off|project|all`):** opt-in recall across harnesses
     (excluding `*-trace`).
4. **Explainability:** `xksm explain` and `xksm-tui` Tab `2 Recall & Explain` (`E`) print exact
   candidate `vcos`, `eff_cos`, `bm25`, `rrf`, and PASS/DROP reasons.

### 6.4 Fallback

If no query word is in `vocab.f16` and none expands via the port, recall returns the lexical
list alone without error. Without a port, recall uses `vocab.f16` directly; without a built
semantic table, recall returns native `lex.inv` BM25 alone.

## 7. Artichoke F16 vector slabs and 4-tier F16 VEX SIMD dispatch

In `v0.6.0`, Artichoke replaces legacy SQLite `memory_vec` BLOBs and separate `.vidx-*`
sidecar files with direct 64-byte cache-line-aligned dense IEEE-754 F16 slabs (`vectors.f16`)
paired with 64-byte `meta_hot.idx` records:

- **L3 Cache Residency:** for `96,910` real memories (`96,893` active 128-dim vectors), the
  entire hot scan working set is `24.22 MiB` (`vectors.f16`) + `6.05 MiB` (`meta_hot.idx`) =
  `30.27 MiB`, fitting cleanly inside the Ryzen 7 5800X `32 MiB` L3 cache.
- **4-Tier Runtime CPUID Dispatch (`src/artichoke/artichoke_simd.c`):**
  1. `avx2+fma+f16c`: 256-bit VEX `vcvtph2ps` hardware half-to-float conversion + 4-way
     unrolled `vfmadd231ps` + 4-row simultaneous `art_dot4_f16_f32` + software prefetch.
  2. `sse3+f16c`: 128-bit F16C conversion + SSE3 dot accumulation.
  3. `sse3`: SSE3 arithmetic with software F16 unpack.
  4. `scalar`: portable C17 IEEE-754 F16 reference path.
- **Measured Ryzen 7 5800X Throughput (`96,893` active 128-dim vectors):**
  - 4 threads: `0.442 ms/query` (`56.06 GFLOP/s`).
  - 1 thread: `1.500 ms/query` (`16.53 GFLOP/s`).
  - Accuracy vs F32 ground truth (100 queries): `max |dcos| = 0.000189`, `Recall@10 = 0.9960`.

Optional OpenCL GPU rSVD (`backends/opencl/`, `opts.gpu = 1` or `2`, sigma diff `2.52e-07`)
remains opt-in and is never required.

## 8. Native on-disk Okapi BM25 inverted index (`lex.inv`)

`src/artichoke/artichoke_lex.c` replaces SQLite FTS5 with a purpose-built on-disk inverted
index directly inside `agents.art/`:

- **Tokenizer:** exact `unicode61`+`_` parity with the legacy FTS5 tokenizer.
- **On-disk layout:** lexicographically sorted term dictionary + delta-varint `(slot, tf)`
  postings lists + binary-searched `term*` prefix expansion.
- **Live Delta Tail:** new inserts append in `O(1)` without rebuilding `lex.inv`; full
  compaction rebuilds `lex.inv` over `96,910` real memories in `0.60s`.
- **Query engine:** `MATCH_ANY`, `MATCH_ALL`, and `MATCH_RAW` supporting `AND`, `OR`, `NOT`,
  quoted phrases, and parentheses, plus 16-token `[bracket]` snippets.
- **Measured Ryzen 7 5800X Ground Truth (`96,910` real memories):** `1.022 ms/query` vs
  `5.842 ms/query` SQLite FTS5 (`5.7x` faster), with `94.0%` top-10 overlap.

## 9. Evaluation: method, retrieval accuracy, and v0.6.0 Artichoke parity

### 9.1 Historical retrieval accuracy (50-question set, 2,856 real notes)

25 **term** queries + 25 **paraphrase** queries (`benchmarks/eval_retrieval.c`, resolution 0.04
per query):

| Configuration | model at query time | term MRR | term r@10 | para MRR | para r@10 |
|---|---|---|---|---|---|
| BM25 only (stop words dropped in ANY) | no | 0.923 | 1.000 | **0.322** | 0.480 |
| Hybrid, no port (stop words dropped) | no | 0.920 | 1.000 | 0.272 | 0.400 |
| **Port v2, every word, hybrid (default, stop words dropped)** | **no** | **0.860** | **1.000** | **0.251** | **0.520** |
| BM25 only (stop words kept) | no | 0.923 | 1.000 | 0.224 | 0.440 |
| Stage A vectors only | no | 0.887 | 0.960 | 0.192 | 0.320 |
| Port v2, every word, hybrid (stop words kept) | no | 0.860 | 1.000 | 0.213 | 0.480 |
| nomic Q4_0 neural embeddings | yes | 1.000 | | 0.321 | 0.600 |
| nomic Q4_0 + BM25 hybrid | yes | 0.980 | | 0.404 | 0.560 |
| Static nomic token vectors (pooled) | no | 0.403 | | 0.044 | 0.080 |
| Distilled static word vectors | no | 0.352 | | 0.023 | |

### 9.2 v0.6.0 Artichoke parity & throughput (Ryzen 7 5800X, `96,910` real memories)

| Metric | Measured Result |
|---|---|
| Store size on disk | `330.23 MiB` vs `426.41 MiB` SQLite (`-22.6%`) |
| Active L3 working set | `24.22 MiB` (`vectors.f16`) + `6.05 MiB` (`meta_hot.idx`) = `30.27 MiB` (< `32 MiB` L3) |
| F16 VEX vector scan (4T / 1T) | `0.442 ms/query` (`56.06 GFLOP/s`) / `1.500 ms/query` (`16.53 GFLOP/s`) |
| F16 VEX vs F32 parity (100 queries) | `max \|dcos\| = 0.000189`, `Recall@10 = 0.9960` |
| Native `lex.inv` Okapi BM25 | `1.022 ms/query` vs `5.842 ms/query` SQLite FTS5 (`5.7x` faster), `94.0%` top-10 overlap |
| Lossless port + 4-stage parity proof | `7.12s` total (`lex.inv` `0.60s`), `0` mismatches (`96,910` memories, `53,773` sources, `55,112` KV, `154` sessions) |

## 10. Verification that no model and zero SQLite run at query time

- `ldd build/xksm` and `ldd build/xksm-tui`: zero `libsqlite3`, zero `libllama`, zero `libggml`
  linkage (`artichoke` is the sole migration binary linking `libsqlite3` read-only).
- `strace -f -e trace=openat,open,execve,socket,connect build/xksm recall STORE ...`: zero
  attempts on any `.gguf`, `libllama`, `libggml`, `nvidia`, or SQLite files; zero `socket` or
  `connect` syscalls.

## 11. Operating it

```sh
xksm init notes.art
xksm import notes.art file.md ...                                 # explicit files only
xksm semantic notes.art                                           # Stage A -> vocab.f16 + vectors.f16
xksm port notes.art /path/xksm-port-nomic-f32-v2.port             # once per store
xksm recall notes.art how is old data evicted                     # hybrid BM25 + F16 VEX recall
xksm explain notes.art how is old data evicted                    # inspect candidate scores & gate
xksm search notes.art cache eviction                              # native lex.inv BM25 only
artichoke bench notes.art --queries 100 --threads 4               # benchmark F16 VEX + BM25
```

- Rebuild Stage A after significant imports (or trigger from `xksm-tui` Tab `4 Semantic & Engine`);
  the port path is preserved across rebuilds.
- `XKSM_EXP_DEBUG=1` prints every port expansion (`query word -> store word, cosine`) to stderr.

## 12. Parameter reference

| Parameter | Default | Where | Meaning |
|---|---|---|---|
| `dim` | 128 | `xksm_semantic_opts` | SVD rank, vector dimension |
| `window` | 5 | same | co-occurrence window (harmonic) |
| `min_count` | 2 | same | minimum word count to enter `vocab.f16` |
| `cds` | 0.75 | same | context distribution smoothing exponent |
| `shift` | 1 (none) | same | PMI shift (log shift subtracted) |
| `sub_t` | 1e-4 | same | subsampling threshold |
| `sif_a` | 1e-3 | same | SIF smoothing constant |
| `power_iters` | 4 | same | rSVD power iterations (oversampling fixed 16) |
| `gpu` | 0 (CPU) | same | 1 require OpenCL GPU, 2 GPU when available, -1 CPU |
| `k` | 5 | `xksm_expand_opts` | related store words per query word |
| `min_cos` | 0.6 | same | minimum port cosine |
| `alpha` | 0.5 | same | weight of a related word relative to a typed word |
| `unknown_only` | 0 | same | 1 = expand only words the store lacks |
| `limit` / `depth` | 10 / 50 | `xksm_hybrid_opts` | fused hits returned / per-list candidate depth |
| `k` (RRF) / weights | 60 / `1, 1` | same | RRF constant and lexical/vector weights |
| `max_per_session` | 2 | `config.ini` / `XKSM_MAX_PER_SESSION` | max hits from any single session |
| `mmr_max_cos` | 0.90 | `config.ini` / `XKSM_MMR_MAX_COS` | MMR cosine dedup threshold |
| `recency_days` | 30 | `config.ini` / `XKSM_RECENCY_DAYS` | temporal recency decay horizon |
| `threads` / `embed_threads` | 4 / 4 (1..128) | `config.ini` / `XKSM_THREADS` / `XKSM_EMBED_THREADS` | separate recall and embedding worker pools |

## 13. API reference (`include/xksm.h`)

```c
xksm_status xksm_semantic_build(xksm *db, const xksm_semantic_opts *opts,
                                xksm_semantic_report *rep);
xksm_status xksm_semantic_update(xksm *db, xksm_semantic_report *rep);
xksm_status xksm_semantic_embed(xksm *db, const char *text, size_t len, float *out, size_t dim);
size_t      xksm_semantic_dim(xksm *db);
xksm_status xksm_semantic_port_load(xksm *db, const char *path);   /* this handle only */
xksm_status xksm_semantic_port_set(xksm *db, const char *path);    /* load + record in store */
xksm_status xksm_semantic_embed_expanded(xksm *db, const char *text, size_t len,
                                         const xksm_expand_opts *opts, float *out, size_t dim,
                                         size_t *expanded);
xksm_status xksm_semantic_recall(xksm *db, const char *text, const xksm_expand_opts *xo,
                                 const xksm_hybrid_opts *ho, xksm_hybrid_result *out);
void        xksm_hybrid_free(xksm_hybrid_result *r);
```

## 14. Limits and open work

- **Query-set resolution:** 25 paraphrase queries in the historical eval set; a larger held-out
  set is needed before further tuning of `k`, `min_cos`, or `alpha`.
- **CJK:** the offline port vocabulary has minimal Han/kana whole-word coverage (82 Han, 19
  kana); CJK requires a dedicated segmenter or word list.
- **Paraphrase ceiling:** static word expansion cannot bridge completely disjoint phrasings as
  far as a live neural encoder, which remains excluded at query time by design.
- **x86_64 Host-CPU SIMD Tiers:** x86_64 covers 4 runtime-dispatched tiers (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`).

## 15. Decision history

| Date | Decision | Evidence |
|---|---|---|
| 2026-11-06 | No neural embedding model in the engine; count-based PPMI + rSVD + SIF in C, GPU opt-in | D20 |
| 2026-11-06 | Static and distilled model vectors rejected (para MRR 0.044, 0.023); offline bucketed port adopted | D21, section 9 |
| 2026-11-06 | Stage A on CPU with AVX2/FMA by default; GPU opt-in | D22, section 4.5 |
| 2026-12-04 | Diversity (per-session cap, MMR), recency decay, time bounds, cross-harness opt-in, `xksm explain` | v0.5.0 |
| 2026-12-04 | Artichoke zero-SQLite MVCC engine (`vectors.f16`, `vocab.f16`, `lex.inv`, 4-tier F16 VEX SIMD) | D34, section 9.2 |

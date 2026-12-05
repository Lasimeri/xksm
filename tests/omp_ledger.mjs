#!/usr/bin/env node
/* omp_ledger.mjs: PTECA X.1 / X.2 / X.3 / X.8 verification harness.
 * Replays omp's emitContext (structuredClone) across multi-turn calls, simulated process
 * restart, and session_compact, asserting:
 *   1. Request k is a strict byte-identical prefix of request k+1 across every turn.
 *   2. Earlier injected blocks stay frozen after their anchor messages; fresh evidence appends only at tail.
 *   3. Persisted ledger state survives a restart and preserves the prefix.
 *   4. session_compact resets the ledger cleanly.
 *   5. $XKSM_HOME/.ledger/omp/<session>.jsonl records hashes only (zero plaintext) with prefix_ok: true.
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..");
const binPath = process.argv[2] || process.env.XKSM_BIN || join(repoRoot, "build-ptok", "xksm");

const workHome = mkdtempSync(join(tmpdir(), "xksm-omp-ledger-"));
process.env.XKSM_HOME = workHome;
process.env.XKSM_BIN = binPath;
process.env.XKSM_TURN_MIN_COS = "0.05";
process.env.XKSM_PROMPT_MIN_COS = "0.05";
process.env.XKSM_TURN_MIN_BM25 = "0.0";

function seedTurn(session, role, text) {
  const r = spawnSync(
    binPath,
    ["turn", "--harness", "omp", "--session", session, "--role", role, "--cwd", "/tmp/proj"],
    { input: text, encoding: "utf8", env: process.env },
  );
  assert.equal(r.status, 0, `seed turn failed: ${r.stderr}`);
}

try {
  /* Seed distinct prior omp sessions so every turn has relevant historical evidence */
  const secrets = [
    "SECRET_ALPHA_PHRASE artichoke suffix array unbounded SA-IS linear sort verification",
    "SECRET_BRAVO_PHRASE quantized q4 vector scan avx2 fma3 throughput calibration",
    "SECRET_CHARLIE_PHRASE append only context ledger prefix preservation hash chain",
    "SECRET_DELTA_PHRASE per token ngram augmentation budget exponential decay cutoff",
  ];
  seedTurn("prior-s1", "assistant", secrets[0]);
  seedTurn("prior-s2", "assistant", secrets[1]);
  seedTurn("prior-s3", "assistant", secrets[2]);
  seedTurn("prior-s4", "assistant", secrets[3]);

  /* Import the real omp extension (Node native TS execution) */
  const mod = await import(join(repoRoot, "integrations", "omp", "xks-memory.ts"));
  const xksMemory = mod.default;
  assert.equal(typeof xksMemory, "function", "xks-memory.ts must export default function");

  function makeHarness() {
    const handlers = new Map();
    const pi = {
      on(ev, fn) {
        if (!handlers.has(ev)) handlers.set(ev, []);
        handlers.get(ev).push(fn);
      },
    };
    xksMemory(pi);
    return {
      emit(ev, payload, ctx) {
        let out;
        for (const fn of handlers.get(ev) || []) {
          const r = fn(structuredClone(payload), ctx);
          if (r !== undefined) out = r;
        }
        return out;
      },
    };
  }

  const sessId = "omp-live-ledger-test-01";
  const ctx = {
    cwd: "/tmp/proj",
    sessionManager: { getSessionId: () => sessId },
  };

  let h = makeHarness();
  const canonical = [];
  const emittedReqs = [];

  const turnMsgs = [
    { role: "user", content: "Check artichoke suffix array unbounded SA-IS linear sort", timestamp: 1001 },
    { role: "assistant", content: [{ type: "text", text: "Inspecting quantized q4 vector scan avx2 fma3 throughput" }], timestamp: 1002 },
    { role: "user", content: "Verify append only context ledger prefix preservation hash chain", timestamp: 1003 },
    { role: "assistant", content: [{ type: "text", text: "Evaluating per token ngram augmentation budget exponential decay" }], timestamp: 1004 },
    { role: "user", content: "Re-check artichoke suffix array unbounded SA-IS linear sort and hash chain", timestamp: 1005 },
  ];

  /* Replay 5 turns with structuredClone; assert request k is a strict byte prefix of request k+1 */
  for (let t = 0; t < turnMsgs.length; ++t) {
    canonical.push(turnMsgs[t]);
    const res = h.emit("context", { messages: canonical }, ctx);
    const out = res?.messages ? res.messages : structuredClone(canonical);
    emittedReqs.push(out);
    if (t > 0) {
      const prev = emittedReqs[t - 1];
      assert.ok(out.length >= prev.length, `turn ${t}: out.length ${out.length} < prev.length ${prev.length}`);
      for (let i = 0; i < prev.length; ++i) {
        assert.equal(
          JSON.stringify(out[i]),
          JSON.stringify(prev[i]),
          `turn ${t}: byte prefix divergence at message index ${i}`,
        );
      }
    }
  }

  /* Verify at least 2 distinct frozen xks-memory blocks exist in the assembled sequence */
  const lastBeforeRestart = emittedReqs[emittedReqs.length - 1];
  const injectedBlocks = lastBeforeRestart.filter((m) => m.customType === "xks-memory");
  assert.ok(injectedBlocks.length >= 2, `expected >= 2 frozen blocks, got ${injectedBlocks.length}`);

  /* Simulate process restart (fresh extension instance, empty RAM maps) -> Call 6 */
  h = makeHarness();
  canonical.push({
    role: "assistant",
    content: [{ type: "text", text: "Post-restart check of quantized q4 vector scan avx2 fma3" }],
    timestamp: 1006,
  });
  const afterRestart = h.emit("context", { messages: canonical }, ctx)?.messages;
  assert.ok(afterRestart && afterRestart.length > lastBeforeRestart.length, "restart must append new turn");
  for (let i = 0; i < lastBeforeRestart.length; ++i) {
    assert.equal(
      JSON.stringify(afterRestart[i]),
      JSON.stringify(lastBeforeRestart[i]),
      `post-restart byte prefix divergence at index ${i}`,
    );
  }

  /* Compaction resets ledger cleanly -> Call 7 */
  h.emit(
    "session_compact",
    { compactionEntry: { summary: "Summary of artichoke suffix array unbounded SA-IS work" } },
    ctx,
  );
  const compactedMsgs = [{ role: "user", content: "Continue after compaction on artichoke suffix array", timestamp: 2001 }];
  const afterCompact = h.emit("context", { messages: compactedMsgs }, ctx)?.messages;
  assert.ok(afterCompact && afterCompact.length <= 2, `compaction must clear old blocks, got ${afterCompact?.length}`);

  /* Inspect hash-only JSONL audit log: zero plaintext leakage, prefix_ok: true on sequential calls */
  const logPath = join(workHome, ".ledger", "omp", `${sessId}.jsonl`);
  const rawLog = readFileSync(logPath, "utf8");
  for (const needle of ["SECRET_ALPHA_PHRASE", "SECRET_BRAVO_PHRASE", "SECRET_CHARLIE_PHRASE", "SECRET_DELTA_PHRASE", "artichoke suffix array"]) {
    assert.equal(rawLog.includes(needle), false, `hash-only audit log leaked plaintext: ${needle}`);
  }
  const lines = rawLog.trim().split("\n").map((l) => JSON.parse(l));
  assert.ok(lines.length >= 7, `expected >= 7 audit lines, got ${lines.length}`);
  const ompLines = lines.filter((l) => Array.isArray(l.msg_digests));
  assert.equal(ompLines.length, 7, `expected 7 omp context audit lines, got ${ompLines.length}`);
  for (const l of ompLines) {
    assert.equal(l.prefix_ok, true, `expected prefix_ok=true at call ${l.call}`);
    assert.match(l.chain_sha256, /^[0-9a-f]{64}$/);
  }
  /* Verify call 6 (post-restart) reused all blocks from before restart */
  assert.ok(ompLines[5].reused >= 2, `expected post-restart reused >= 2, got ${ompLines[5].reused}`);
  assert.equal(ompLines[6].reused, 0, `expected post-compact reused == 0, got ${ompLines[6].reused}`);

  console.log(
    `omp_ledger: PASS (${ompLines.length} calls, ${injectedBlocks.length} frozen blocks preserved across restart, compaction reset OK, 0 plaintext bytes in .ledger)`,
  );
} finally {
  rmSync(workHome, { recursive: true, force: true });
}

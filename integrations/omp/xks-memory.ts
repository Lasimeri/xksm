/**
 * XKS-Memory for omp (including omp-gpu): every turn of every omp session is stored in the local
 * Artichoke store (harness "omp", separate from Claude Code, AGY, Codex, Cursor, and every other
 * harness) with its exact time, and pre-calculated F16 vocab-vector + Okapi BM25 recall injects
 * context-relevant earlier omp verbal and code turns (`recall_code=1`) on every agentic turn
 * (prompt start, every tool completion, and post-compaction recovery) with optional session
 * cooldown deduplication and automatic compaction reset. Nothing leaves the machine.
 *
 * Install: copy (or link) this file to ~/.omp/agent/hooks/pre/xks-memory.ts (default profile)
 * or ~/.omp/profiles/<name>/agent/hooks/pre/ (named profile, e.g. gpu for omp-gpu).
 * Needs the xksm binary: $XKSM_BIN, ~/.local/bin/xksm, or xksm on PATH.
 *
 * Events (omp extension API):
 *   before_agent_start  runs `xksm hook --harness omp` (UserPromptSubmit): anchors the prompt,
 *                       recalls prior omp turns via pre-calculated vocab.f16 + port, records
 *                       injected IDs into session kv cooldown, stores the prompt, and returns a
 *                       persisted non-displayed message.
 *   tool_result         runs `xksm hook --harness omp` (PostToolUse) on every tool completion:
 *                       builds a live turn query (anchored prompt + tool name + bounded args &
 *                       result), surfaces fresh prior omp turns outside cooldown above the
 *                       relevance gate, and returns `{ additionalContext }` (appended at turn
 *                       tail; provider cache reuse is not observable here).
 *   session_compact     runs `xksm hook --harness omp` (PreCompact): clears session cooldown in
 *                       kv and arms a one-shot post-compaction context restore.
 *   context             appends transient recall before eligible model calls; fires after
 *                       `session_compact` if an LLM call runs before a new prompt or tool
 *                       result, appending restored prior omp turns at the message tail.
 *   message_end         asynchronously stores assistant text, thinking, tool calls, and tool
 *                       results with each message's exact timestamp.
 *   agent_end           asynchronously runs `xksm hook --harness omp` (Stop) so vocab-table
 *                       rebuilds happen off the interactive critical path.
 *
 * Environment: XKSM_OMP_DISABLE=1 disables this extension; XKSM_BIN, XKSM_HOME, XKSM_STORE,
 * XKSM_RECALL_K_MIN, XKSM_RECALL_K_MAX, XKSM_RECALL_K, XKSM_CONTEXT_CHARS, XKSM_TURN_K_MIN,
 * XKSM_TURN_K_MAX, XKSM_TURN_RECALL_K, XKSM_TURN_CHARS, XKSM_PROMPT_MIN_COS, XKSM_TURN_MIN_COS,
 * XKSM_TURN_HI_COS, XKSM_TURN_MIN_BM25, XKSM_INJECT_COOLDOWN as for the CLI.
 */
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join } from "node:path";

const HARNESS = "omp";
const HOOK_TIMEOUT_MS = 20000;
const PRE_TOOL_TIMEOUT_MS = 4000;
const TOOL_SIGNAL_LIMIT = 600;
const TOOL_INPUT_LIMIT = 450;
const TURN_CTX_LIMIT = 900;
const STAMPED_XKSM_BIN = "";
const SKIP_TOOL_RECALL = new Set([
  "todo",
  "ask",
  "yield",
  "context_notes",
  "new_context",
  "wait",
  "checkpoint",
  "rewind",
]);

function stripInjectedRefs(s: string): string {
  if (!s) return "";
  return s
    .replace(/<xks-memory-reference[\s\S]*?<\/xks-memory-reference>/g, " ")
    .replace(/<SYSTEM_MESSAGE>[\s\S]*?<\/SYSTEM_MESSAGE>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractRecentContext(messages: any, maxChars = TURN_CTX_LIMIT): {
  prompt: string;
  turnCtx: string;
  tailSig: string;
} {
  if (!Array.isArray(messages) || messages.length === 0) {
    return { prompt: "", turnCtx: "", tailSig: "" };
  }
  let latestPrompt = "";
  const parts: string[] = [];
  let tailSig = "";
  for (let i = messages.length - 1; i >= 0 && parts.length < 4; --i) {
    const m = messages[i];
    if (!m || typeof m !== "object") continue;
    if (m.customType === "xks-memory") continue;
    const role = typeof m.role === "string" ? m.role : "";
    let body = "";
    if (typeof m.content === "string") {
      body = stripInjectedRefs(m.content);
    } else if (Array.isArray(m.content)) {
      const segs: string[] = [];
      for (const b of m.content) {
        if (!b || typeof b !== "object") continue;
        if (b.type === "text" && typeof b.text === "string") {
          const t = stripInjectedRefs(b.text);
          if (t) segs.push(t);
        } else if (b.type === "toolCall" && typeof b.name === "string") {
          segs.push(`${b.name} ${renderArgs(b.arguments, "", 200)}`.trim());
        }
      }
      body = segs.join(" ").trim();
    }
    if (!body) continue;
    if (!tailSig) tailSig = `${i}:${role}:${body.slice(0, 96)}`;
    if (role === "user" && !latestPrompt) latestPrompt = boundText(body, 500);
    parts.push(boundText(body, 320));
  }
  const turnCtx = boundText(parts.join(" | "), maxChars);
  return { prompt: latestPrompt, turnCtx, tailSig };
}

function xksmBinary(): string | null {
  const candidates = [process.env.XKSM_BIN, STAMPED_XKSM_BIN, `${homedir()}/.local/bin/xksm`];
  for (const c of candidates) if (c && existsSync(c)) return c;
  const which = spawnSync("sh", ["-c", "command -v xksm"], { encoding: "utf8" });
  const p = which.stdout?.trim();
  return p ? p : null;
}

const BIN = process.env.XKSM_OMP_DISABLE === "1" ? null : xksmBinary();

/** session id: the session manager's id, else the session file name, else one per process */
const processSession = `omp-${process.pid}-${Date.now()}`;
function sessionId(ctx: any): string {
  const sm = ctx?.sessionManager;
  try {
    const id = sm?.getSessionId?.();
    if (typeof id === "string" && id) return id;
    const file = sm?.getSessionFile?.();
    if (typeof file === "string" && file) return basename(file).replace(/\.jsonl$/, "");
  } catch {
    /* fall through */
  }
  return processSession;
}

/** store one turn asynchronously (the store serialises concurrent writers) */
function store(role: string, session: string, cwd: string | undefined, text: string, ms?: number) {
  if (!BIN || !text) return;
  const args = ["turn", "--harness", HARNESS, "--session", session, "--role", role];
  if (cwd) args.push("--cwd", cwd);
  if (typeof ms === "number" && Number.isFinite(ms)) args.push("--time-us", String(Math.round(ms * 1000)));
  const child = spawn(BIN, args, { stdio: ["pipe", "ignore", "ignore"] });
  child.on("error", () => {});
  child.stdin.on("error", () => {});
  child.stdin.end(text);
}

/** invoke `xksm hook --harness omp` synchronously and extract hookSpecificOutput.additionalContext */
function callHookSync(payload: Record<string, unknown>, timeoutMs = HOOK_TIMEOUT_MS): string {
  if (!BIN) return "";
  try {
    const r = spawnSync(BIN, ["hook", "--harness", HARNESS], {
      input: JSON.stringify(payload),
      encoding: "utf8",
      timeout: timeoutMs,
    });
    if (r.status !== 0 || !r.stdout) return "";
    const raw = r.stdout.trim();
    if (!raw) return "";
    const parsed = JSON.parse(raw);
    const ctx = parsed?.hookSpecificOutput?.additionalContext;
    return typeof ctx === "string" ? ctx.trim() : "";
  } catch {
    return "";
  }
}

/** invoke `xksm hook --harness omp` asynchronously (for Stop maintenance) */
function callHookAsync(payload: Record<string, unknown>) {
  if (!BIN) return;
  const child = spawn(BIN, ["hook", "--harness", HARNESS], { stdio: ["pipe", "ignore", "ignore"] });
  child.on("error", () => {});
  child.stdin.on("error", () => {});
  child.stdin.end(JSON.stringify(payload));
}

function textOf(content: any): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => b && b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("\n");
}

function renderArgs(args: any, prefix = "", limit = Infinity): string {
  if (args === null || args === undefined) return "";
  if (typeof args !== "object") return `${prefix || "value"}: ${String(args)}\n`;
  let out = "";
  for (const [k, v] of Object.entries(args)) {
    if (out.length >= limit) break;
    const path = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === "object") out += renderArgs(v, path, limit - out.length);
    else if (v !== null && v !== undefined && v !== "") out += `${path}: ${String(v)}\n`;
  }
  return out.length > limit ? out.slice(0, limit) : out;
}

function boundText(s: string, limit: number): string {
  if (!s) return "";
  return s.length > limit ? s.slice(0, limit) : s;
}

/* ---- Append-only immutable context ledger (PTECA X.1 / X.2 / X.3) --------------------------
 * Every injected block is created once, keyed by its anchor message index & digest, persisted
 * per session under $XKSM_HOME/.ledger/omp/<session>.state.json, and re-inserted byte-identically
 * after its anchor message on every subsequent `context` call so request k is a strict byte
 * prefix of request k+1. A separate hash-only JSONL audit log (.jsonl, zero text) records every
 * call's message digests, chain digest, prefix_ok verdict, and block positions/lengths/digests. */

interface LedgerBlock {
  anchorIdx: number;
  anchorDigest: string;
  message: Record<string, unknown>;
  len: number;
  sha256: string;
}

interface SessionLedger {
  version: 1;
  call: number;
  lastMsgDigests: string[];
  lastChain: string;
  blocks: LedgerBlock[];
}

function stableJson(v: unknown): string {
  if (v === null || typeof v !== "object") return JSON.stringify(v);
  if (Array.isArray(v)) return "[" + v.map(stableJson).join(",") + "]";
  const keys = Object.keys(v as Record<string, unknown>).sort();
  return (
    "{" +
    keys
      .map((k) => JSON.stringify(k) + ":" + stableJson((v as Record<string, unknown>)[k]))
      .join(",") +
    "}"
  );
}

function sha256Hex(s: string): string {
  return createHash("sha256").update(s, "utf8").digest("hex");
}

function sanitizeSessionTok(s: string): string {
  const clean = (s || "unknown").replace(/[^A-Za-z0-9._-]/g, "_").replace(/\.\.+/g, "_");
  return clean || "unknown";
}

function ledgerDir(): string {
  const root = process.env.XKSM_HOME || join(homedir(), "XKS-memories");
  const dir = join(root, ".ledger", HARNESS);
  try {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
  } catch {
    /* ignore */
  }
  return dir;
}

function ledgerStatePath(session: string): string {
  return join(ledgerDir(), `${sanitizeSessionTok(session)}.state.json`);
}

function ledgerLogPath(session: string): string {
  return join(ledgerDir(), `${sanitizeSessionTok(session)}.jsonl`);
}

function emptyLedger(): SessionLedger {
  return { version: 1, call: 0, lastMsgDigests: [], lastChain: "0".repeat(64), blocks: [] };
}

function loadLedger(cache: Map<string, SessionLedger>, session: string): SessionLedger {
  const hit = cache.get(session);
  if (hit) return hit;
  try {
    const p = ledgerStatePath(session);
    if (existsSync(p)) {
      const parsed = JSON.parse(readFileSync(p, "utf8"));
      if (parsed && parsed.version === 1 && Array.isArray(parsed.blocks)) {
        const L: SessionLedger = {
          version: 1,
          call: typeof parsed.call === "number" ? parsed.call : 0,
          lastMsgDigests: Array.isArray(parsed.lastMsgDigests) ? parsed.lastMsgDigests : [],
          lastChain: typeof parsed.lastChain === "string" ? parsed.lastChain : "0".repeat(64),
          blocks: parsed.blocks,
        };
        cache.set(session, L);
        return L;
      }
    }
  } catch {
    /* fall through to empty ledger */
  }
  const L = emptyLedger();
  cache.set(session, L);
  return L;
}

function saveLedger(session: string, L: SessionLedger) {
  try {
    const p = ledgerStatePath(session);
    const tmp = `${p}.tmp.${process.pid}`;
    writeFileSync(tmp, JSON.stringify(L), { mode: 0o600 });
    renameSync(tmp, p);
  } catch {
    /* non-fatal */
  }
}

function clearLedger(cache: Map<string, SessionLedger>, session: string) {
  cache.delete(session);
  try {
    const p = ledgerStatePath(session);
    if (existsSync(p)) unlinkSync(p);
  } catch {
    /* non-fatal */
  }
}

function appendLedgerAudit(
  session: string,
  entry: {
    ts_ms: number;
    call: number;
    msg_count: number;
    msg_digests: string[];
    chain_sha256: string;
    prefix_ok: boolean;
    reused: number;
    fresh: number;
    reused_bytes: number;
    blocks: Array<{ anchor_idx: number; pos: number; len: number; sha256: string }>;
  },
) {
  try {
    appendFileSync(ledgerLogPath(session), JSON.stringify(entry) + "\n", { mode: 0o600 });
  } catch {
    /* non-fatal */
  }
}

export default function xksMemory(pi: any) {
  if (!BIN) return;

  /** one-shot post-compaction restore summaries keyed by session id */
  const compactRestore = new Map<string, string>();
  /** cache last user prompt & assistant step per session for coherent mid-turn queries */
  const sessionPrompt = new Map<string, string>();
  const sessionRecent = new Map<string, string>();
  /** immutable append-only context ledger per session (persisted across restarts) */
  const sessionLedgers = new Map<string, SessionLedger>();
  /** real-time message_update delta buffer per session */
  const streamBuf = new Map<string, string>();

  pi.on("before_agent_start", (event: any, ctx: any) => {
    const prompt: string = typeof event?.prompt === "string" ? event.prompt : "";
    const cwd: string = typeof ctx?.cwd === "string" ? ctx.cwd : "";
    const session = sessionId(ctx);
    compactRestore.delete(session);
    const cleanPrompt = stripInjectedRefs(prompt);
    if (cleanPrompt) sessionPrompt.set(session, boundText(cleanPrompt, 600));
    const recentCtx = sessionRecent.get(session) || "";
    let context = "";
    let kind = "prompt";
    if (cleanPrompt) {
      context = callHookSync({
        hook_event_name: "UserPromptSubmit",
        session_id: session,
        cwd,
        prompt: cleanPrompt,
        turn_context: recentCtx,
      });
    } else if (event?.reason === "revive" && cwd) {
      kind = "revive";
      context = callHookSync({
        hook_event_name: "PreTurn",
        session_id: session,
        cwd,
        prompt: sessionPrompt.get(session) || basename(cwd) || cwd,
        tool_name: "revive",
        tool_input: `cwd: ${cwd}`,
        turn_context: recentCtx,
      });
    }
    if (!context) return;
    return {
      message: {
        customType: "xks-memory",
        content: context,
        display: false,
        attribution: "agent",
        details: { harness: HARNESS, session, kind, mode: "hook-context" },
      },
    };
  });

  /** Pre-tool-invocation hook: fires right BEFORE every omp tool execution (`emitToolCall`).
   * Queries Artichoke DB + F16 n-grams (never plaintext .md) and returns `{ additionalContext }`
   * without ever blocking tool execution on error or timeout. */
  pi.on("tool_call", (event: any, ctx: any) => {
    try {
      const session = sessionId(ctx);
      const toolName = typeof event?.toolName === "string" ? event.toolName : "";
      if (!toolName) return;
      const toolInput = boundText(renderArgs(event?.input, "", TOOL_INPUT_LIMIT), TOOL_INPUT_LIMIT);
      const context = callHookSync(
        {
          hook_event_name: "PreToolUse",
          session_id: session,
          cwd: typeof ctx?.cwd === "string" ? ctx.cwd : "",
          prompt: sessionPrompt.get(session) || "",
          tool_name: toolName,
          tool_input: toolInput,
          turn_context: sessionRecent.get(session) || "",
        },
        PRE_TOOL_TIMEOUT_MS,
      );
      if (!context) return;
      return { additionalContext: context };
    } catch {
      return;
    }
  });

  pi.on("tool_result", (event: any, ctx: any) => {
    const session = sessionId(ctx);
    compactRestore.delete(session);
    const toolName = typeof event?.toolName === "string" ? event.toolName : "";
    if (!toolName || SKIP_TOOL_RECALL.has(toolName)) return;
    const inpPath = typeof event?.input?.path === "string" ? event.input.path : "";
    if (inpPath.startsWith("xd://mcp__")) return;
    const toolInput = boundText(renderArgs(event?.input, "", TOOL_INPUT_LIMIT), TOOL_INPUT_LIMIT);
    const rawResp = stripInjectedRefs(textOf(event?.content));
    const toolResp = boundText((event?.isError ? "[error] " : "") + rawResp, TOOL_SIGNAL_LIMIT);
    if (!toolInput && !toolResp) return;
    const context = callHookSync({
      hook_event_name: "PostToolUse",
      session_id: session,
      cwd: typeof ctx?.cwd === "string" ? ctx.cwd : "",
      prompt: sessionPrompt.get(session) || "",
      tool_name: toolName,
      tool_input: toolInput,
      tool_response: toolResp,
      turn_context: sessionRecent.get(session) || "",
    });
    if (!context) return;
    return { additionalContext: context };
  });

  pi.on("session_compact", (event: any, ctx: any) => {
    const session = sessionId(ctx);
    clearLedger(sessionLedgers, session);
    streamBuf.delete(session);
    callHookSync({
      hook_event_name: "PreCompact",
      session_id: session,
      cwd: typeof ctx?.cwd === "string" ? ctx.cwd : "",
    });
    const summary =
      typeof event?.compactionEntry?.summary === "string"
        ? boundText(stripInjectedRefs(event.compactionEntry.summary), TOOL_SIGNAL_LIMIT)
        : "";
    compactRestore.set(session, summary);
  });

  /** Fires right before EVERY model call in omp: maintains the immutable append-only context
   * ledger (X.1/X.2/X.3) so every earlier injected block is re-inserted byte-identically after
   * its anchor message and fresh turn evidence is appended only at the tail. */
  pi.on("context", (event: any, ctx: any) => {
    if (!Array.isArray(event?.messages) || event.messages.length === 0) return;
    const session = sessionId(ctx);
    const cwd = typeof ctx?.cwd === "string" ? ctx.cwd : "";

    const extracted = extractRecentContext(event.messages, TURN_CTX_LIMIT);
    if (extracted.prompt) sessionPrompt.set(session, extracted.prompt);
    if (extracted.turnCtx) sessionRecent.set(session, extracted.turnCtx);

    const hasCompact = compactRestore.has(session);
    const summary = hasCompact ? compactRestore.get(session) || "" : "";
    if (hasCompact) {
      compactRestore.delete(session);
      clearLedger(sessionLedgers, session);
    }

    const ledger = loadLedger(sessionLedgers, session);
    const canonMsgs: any[] = event.messages;
    const canonDigests = canonMsgs.map((m) => sha256Hex(stableJson(m)));

    /* Validate existing frozen blocks against their canonical anchors (prune on external rewind) */
    let validCount = 0;
    for (const b of ledger.blocks) {
      if (b.anchorIdx < canonMsgs.length && canonDigests[b.anchorIdx] === b.anchorDigest) {
        validCount++;
      } else {
        break;
      }
    }
    if (validCount < ledger.blocks.length) {
      ledger.blocks = ledger.blocks.slice(0, validCount);
    }

    const reusedCount = ledger.blocks.length;
    let reusedBytes = 0;
    for (const b of ledger.blocks) reusedBytes += b.len;

    const tailIdx = canonMsgs.length - 1;
    const alreadyAnchoredAtTail =
      ledger.blocks.length > 0 && ledger.blocks[ledger.blocks.length - 1].anchorIdx === tailIdx;

    let freshCount = 0;
    const sig = hasCompact ? `compact:${summary.slice(0, 64)}` : extracted.tailSig;
    if (!alreadyAnchoredAtTail && sig) {
      const context = callHookSync({
        hook_event_name: "PreTurn",
        session_id: session,
        cwd,
        prompt: extracted.prompt || sessionPrompt.get(session) || "",
        tool_name: hasCompact ? "compaction" : "",
        tool_response: hasCompact ? summary : "",
        turn_context: extracted.turnCtx,
      });
      if (context) {
        const frozenMsg: Record<string, unknown> = {
          role: "custom",
          customType: "xks-memory",
          content: context,
          display: false,
          attribution: "agent",
          details: {
            harness: HARNESS,
            session,
            kind: hasCompact ? "post-compact" : "pre-turn",
            mode: "hook-context-ledger",
            anchorIdx: tailIdx,
          },
          timestamp: Date.now(),
        };
        const msgDigest = sha256Hex(stableJson(frozenMsg));
        ledger.blocks.push({
          anchorIdx: tailIdx,
          anchorDigest: canonDigests[tailIdx],
          message: frozenMsg,
          len: Buffer.byteLength(context, "utf8"),
          sha256: msgDigest,
        });
        freshCount = 1;
      }
    }

    /* Assemble outMessages: canonical messages with frozen ledger blocks re-inserted after anchors */
    const blockByAnchor = new Map<number, LedgerBlock>();
    for (const b of ledger.blocks) blockByAnchor.set(b.anchorIdx, b);

    const outMessages: any[] = [];
    const outDigests: string[] = [];
    const blockAudit: Array<{ anchor_idx: number; pos: number; len: number; sha256: string }> = [];
    for (let i = 0; i < canonMsgs.length; ++i) {
      outMessages.push(canonMsgs[i]);
      outDigests.push(canonDigests[i]);
      const blk = blockByAnchor.get(i);
      if (blk) {
        const pos = outMessages.length;
        outMessages.push(blk.message);
        outDigests.push(blk.sha256);
        blockAudit.push({ anchor_idx: i, pos, len: blk.len, sha256: blk.sha256 });
      }
    }

    /* Verify strict prefix preservation against previous call (hashes only) */
    let prefixOk = true;
    if (ledger.lastMsgDigests.length > 0) {
      if (outDigests.length < ledger.lastMsgDigests.length) {
        prefixOk = false;
      } else {
        for (let i = 0; i < ledger.lastMsgDigests.length; ++i) {
          if (outDigests[i] !== ledger.lastMsgDigests[i]) {
            prefixOk = false;
            break;
          }
        }
      }
    }

    ledger.call += 1;
    ledger.lastMsgDigests = outDigests;
    ledger.lastChain = sha256Hex(`${ledger.lastChain}:${outDigests.join(",")}`);
    saveLedger(session, ledger);

    appendLedgerAudit(session, {
      ts_ms: Date.now(),
      call: ledger.call,
      msg_count: outMessages.length,
      msg_digests: outDigests,
      chain_sha256: ledger.lastChain,
      prefix_ok: prefixOk,
      reused: reusedCount,
      fresh: freshCount,
      reused_bytes: reusedBytes,
      blocks: blockAudit,
    });

    if (ledger.blocks.length === 0) return;
    return { messages: outMessages };
  });

  /** Real-time generation stream observer (PTECA X.5): incrementally feeds committed token
   * spans from omp `message_update` deltas to PostGen so pending evidence warms mid-generation. */
  pi.on("message_update", (event: any, ctx: any) => {
    const delta =
      typeof event?.delta === "string"
        ? event.delta
        : typeof event?.assistantMessageEvent?.delta === "string"
          ? event.assistantMessageEvent.delta
          : "";
    if (!delta) return;
    const session = sessionId(ctx);
    const acc = (streamBuf.get(session) || "") + delta;
    if (acc.length >= 128) {
      const cut = acc.lastIndexOf(" ");
      if (cut > 32) {
        const committed = stripInjectedRefs(acc.slice(0, cut));
        streamBuf.set(session, acc.slice(cut + 1));
        if (committed) {
          callHookAsync({
            hook_event_name: "PostGen",
            session_id: session,
            cwd: typeof ctx?.cwd === "string" ? ctx.cwd : "",
            generated_text: boundText(committed, 800),
          });
        }
        return;
      }
    }
    streamBuf.set(session, acc.length > 1024 ? acc.slice(-1024) : acc);
  });

  pi.on("message_end", (event: any, ctx: any) => {
    const m = event?.message;
    if (!m || typeof m !== "object") return;
    const session = sessionId(ctx);
    const cwd = typeof ctx?.cwd === "string" ? ctx.cwd : "";
    const ms = typeof m.timestamp === "number" ? m.timestamp : Date.now();
    if (m.role === "assistant" && Array.isArray(m.content)) {
      const segs: string[] = [];
      const genParts: string[] = [];
      for (const b of m.content) {
        if (b?.type === "text" && b.text) {
          store("assistant", session, cwd, b.text, ms);
          const clean = stripInjectedRefs(b.text);
          if (clean) {
            segs.push(boundText(clean, 300));
            genParts.push(boundText(clean, 800));
          }
        } else if (b?.type === "thinking" && b.thinking) {
          store("thinking", session, cwd, b.thinking, ms);
          const clean = stripInjectedRefs(b.thinking);
          if (clean) genParts.push(boundText(clean, 600));
        } else if (b?.type === "toolCall" && b.name) {
          store("tool_use", session, cwd, `tool call: ${b.name}\n${renderArgs(b.arguments)}`, ms);
          segs.push(`${b.name} ${renderArgs(b.arguments, "", 160)}`.trim());
        }
      }
      if (segs.length) sessionRecent.set(session, boundText(segs.join(" | "), TURN_CTX_LIMIT));
      /* Generation-stage PTECA per-token n-gram extraction & forward-looking cue refresh */
      if (genParts.length) {
        callHookAsync({
          hook_event_name: "PostGen",
          session_id: session,
          cwd,
          generated_text: boundText(genParts.join("\n"), 1600),
        });
      }
    } else if (m.role === "toolResult") {
      const t = textOf(m.content);
      if (t) store("tool_result", session, cwd, (m.isError ? "[error] " : "") + t, ms);
    }
    /* user messages: stored at before_agent_start via `xksm hook --harness omp` */
  });

  pi.on("turn_end", (event: any, ctx: any) => {
    const session = sessionId(ctx);
    const cwd = typeof ctx?.cwd === "string" ? ctx.cwd : "";
    const txt = stripInjectedRefs(textOf(event?.message?.content));
    if (!txt) return;
    callHookAsync({
      hook_event_name: "PostGen",
      session_id: session,
      cwd,
      generated_text: boundText(txt, 1400),
    });
  });

  pi.on("agent_end", (_event: any, ctx: any) => {
    const session = sessionId(ctx);
    callHookAsync({
      hook_event_name: "Stop",
      session_id: session,
      cwd: typeof ctx?.cwd === "string" ? ctx.cwd : "",
    });
  });
}

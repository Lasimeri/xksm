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
 *                       tail so KV-cache prefixes stay intact).
 *   session_compact     runs `xksm hook --harness omp` (PreCompact): clears session cooldown in
 *                       kv and arms a one-shot post-compaction context restore.
 *   context             no-op on normal turns (zero copy, zero KV-cache perturbation); fires once
 *                       after `session_compact` if an LLM call runs before a new prompt or tool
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
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { basename } from "node:path";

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

export default function xksMemory(pi: any) {
  if (!BIN) return;

  /** one-shot post-compaction restore summaries keyed by session id */
  const compactRestore = new Map<string, string>();
  /** remember the latest turn tail already handled by before_agent_start/tool_result/context */
  const lastInjectedTail = new Map<string, string>();
  /** cache last user prompt & assistant step per session for coherent mid-turn queries */
  const sessionPrompt = new Map<string, string>();
  const sessionRecent = new Map<string, string>();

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
      lastInjectedTail.set(session, `prompt:${cleanPrompt.slice(0, 96)}`);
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
        details: { harness: HARNESS, session, kind, kvCacheSafe: true, mode: "append-only-delta" },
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
      if (!toolName || SKIP_TOOL_RECALL.has(toolName)) return;
      const inpPath = typeof event?.input?.path === "string" ? event.input.path : "";
      if (inpPath.startsWith("xd://mcp__")) return;
      const toolInput = boundText(renderArgs(event?.input, "", TOOL_INPUT_LIMIT), TOOL_INPUT_LIMIT);
      if (!toolInput) return;
      const sig = `pretool:${toolName}:${toolInput.slice(0, 80)}`;
      if (lastInjectedTail.get(session) === sig) return;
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
      lastInjectedTail.set(session, sig);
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
    lastInjectedTail.set(session, `tool:${toolName}:${toolResp.slice(0, 80)}`);
    if (!context) return;
    return { additionalContext: context };
  });

  pi.on("session_compact", (event: any, ctx: any) => {
    const session = sessionId(ctx);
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
    lastInjectedTail.delete(session);
  });

  /** Fires right before EVERY model call in omp: guarantees every agentic turn receives dynamic,
   * contextually coherent recall grounded in the turn + recent conversation context. */
  pi.on("context", (event: any, ctx: any) => {
    if (!Array.isArray(event?.messages) || event.messages.length === 0) return;
    const session = sessionId(ctx);
    const cwd = typeof ctx?.cwd === "string" ? ctx.cwd : "";
    const lastMsg = event.messages[event.messages.length - 1];
    /* If an xks-memory message was just injected at the very tail of this turn, do not duplicate. */
    if (lastMsg && lastMsg.customType === "xks-memory") return;

    const extracted = extractRecentContext(event.messages, TURN_CTX_LIMIT);
    if (extracted.prompt) sessionPrompt.set(session, extracted.prompt);
    if (extracted.turnCtx) sessionRecent.set(session, extracted.turnCtx);

    const hasCompact = compactRestore.has(session);
    const summary = hasCompact ? compactRestore.get(session) || "" : "";
    if (hasCompact) compactRestore.delete(session);

    const sig = hasCompact ? `compact:${summary.slice(0, 64)}` : extracted.tailSig;
    if (!sig || (!hasCompact && lastInjectedTail.get(session) === sig)) return;
    /* Also avoid double-firing immediately after tool_result already attached additionalContext */
    if (
      !hasCompact &&
      lastMsg?.role === "toolResult" &&
      (lastInjectedTail.get(session) || "").startsWith("tool:")
    ) {
      lastInjectedTail.set(session, sig);
      return;
    }

    const context = callHookSync({
      hook_event_name: "PreTurn",
      session_id: session,
      cwd,
      prompt: extracted.prompt || sessionPrompt.get(session) || "",
      tool_name: hasCompact ? "compaction" : "",
      tool_response: hasCompact ? summary : "",
      turn_context: extracted.turnCtx,
    });
    lastInjectedTail.set(session, sig);
    if (!context) return;
    /* Append-only delta at message tail ONLY: never mutate, filter, or rewrite any earlier
     * message in event.messages[0..N-1] so cloud/harness KV prefix caches hit 100%. */
    return {
      messages: [
        ...event.messages,
        {
          role: "custom",
          customType: "xks-memory",
          content: context,
          display: false,
          attribution: "agent",
          details: {
            harness: HARNESS,
            session,
            kind: hasCompact ? "post-compact" : "pre-turn",
            kvCacheSafe: true,
            mode: "append-only-delta",
          },
          timestamp: Date.now(),
        },
      ],
    };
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

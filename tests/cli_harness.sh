#!/bin/sh
# cli_harness.sh: end to end test of the agent-harness commands of the xksm CLI on a scratch
# Artichoke store (zero SQLite): Claude Code hook events (UserPromptSubmit, Stop, PostToolUse,
# PreCompact), AGY PreInvocation/Stop, Cursor hooks, code-aware hook recall (recall_code=1),
# harness segregation, generic turn/context/explain, pause, forget, MCP server, CNSA 2.0
# encrypted backup/restore/merge/sync/export, and doctor.
# usage: cli_harness.sh XKSM_BINARY SCRATCH_DIR
set -u
X=$1
D=$2
mkdir -p "$D"
XKSM_STORE=$D/cli_harness.art
XKSM_HOME=$D/cli_home
XKSM_CONFIG=$D/cli_config.ini
export XKSM_HOME
export XKSM_STORE
export XKSM_CONFIG
# file names carry local time: pin the zone (a POSIX string: no tz database needed), so the
# expected names do not depend on the machine running the test
TZ=UTC0
export TZ
rm -rf "$D/cli_harness.art" "$D/cli_harness.art."* "$D/cli_home" "$D/cli_config.ini" "$D/restored_jsonl.art" "$D/does_not_exist.art"
fails=0
checks=0
check() { # check NAME EXPECTED ACTUAL
    checks=$((checks + 1))
    if [ "$2" != "$3" ]; then
        fails=$((fails + 1))
        echo "FAIL: $1: expected [$2], got [$3]"
    fi
}

# Zero-SQLite store inspection helpers via xksm export --format jsonl
dump_store() {
    "$X" export --format jsonl 2>/dev/null
}
count_ns() {
    dump_store | grep -c "\"namespace\":\"$1\"" || true
}
count_text() {
    dump_store | grep -c "$1" || true
}
count_ns_text() {
    dump_store | grep "\"namespace\":\"$1\"" | grep -c "$2" || true
}
event_us_of() {
    dump_store | grep "$1" | head -n 1 | sed -n 's/.*"event_us":\([0-9-]*\).*/\1/p'
}

T=$D/cli_s1.jsonl
cat > "$T" <<'EOF'
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:03.250Z","message":{"role":"user","content":"alpha placeholder question about lattice cache eviction"}}
{"type":"assistant","sessionId":"sess-one","timestamp":"2026-11-05T14:02:05.500Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"placeholder reasoning beta"},{"type":"tool_use","id":"t1","name":"Read","input":{"file_path":"/tmp/placeholder.c","limit":40}}]}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"placeholder file body gamma"}]}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.100Z","isMeta":true,"message":{"role":"user","content":"meta line never stored"}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.200Z","message":{"role":"user","content":"<system-reminder>plumbing never stored</system-reminder>"}}
{"type":"assistant","sessionId":"sess-one","timestamp":"2026-11-05T14:02:09.750Z","message":{"role":"assistant","content":[{"type":"text","text":"placeholder answer: the lattice cache eviction uses CLOCK"}]}}
EOF

printf '{"session_id":"sess-one","transcript_path":"%s","cwd":"/tmp/p1","hook_event_name":"UserPromptSubmit","prompt":"alpha placeholder question about lattice cache eviction"}' "$T" | "$X" hook > /dev/null
check "hook exit" 0 $?
printf '{"session_id":"sess-one","transcript_path":"%s","cwd":"/tmp/p1","hook_event_name":"Stop","stop_hook_active":false,"last_assistant_message":"placeholder answer: the lattice cache eviction uses CLOCK"}' "$T" | "$X" hook > /dev/null
check "dialogue memories" 2 "$(count_ns claude-code)"
check "trace memories" 3 "$(count_ns claude-code-trace)"
check "reply stored once" 1 "$(count_text 'placeholder answer')"
check "meta and plumbing skipped" 0 "$(count_text 'never stored')"
check "exact event time" 1793887329750000 "$(event_us_of 'placeholder answer')"
check "tool call rendered" 1 "$(count_text 'tool call: Read.*file_path: /tmp/placeholder.c')"

# readable session files: one folder per session, session.md, one file per stored turn
sd=$(find "$XKSM_HOME/claude-code" -mindepth 1 -maxdepth 1 -type d -name "*_sess-one" 2>/dev/null | head -n 1)
check "session folder" 1 "$( [ -n "$sd" ] && [ -f "$sd/session.md" ] && echo 1 || echo 0)"
check "one file per turn" 5 "$(find "$sd" -name "*_*_*.md" ! -name session.md | wc -l | tr -d ' ')"
check "reply file holds the text" 1 "$(grep -l 'placeholder answer: the lattice cache eviction uses CLOCK' "$sd"/*_assistant_*.md | wc -l | tr -d ' ')"
check "turn file time and role in its name" 1 "$(ls "$sd" | grep -c -E '^2026-11-05_14-02-09\.750_assistant_[0-9a-f]{8}\.md$')"
check "file mode 600" 600 "$(stat -c %a "$(ls "$sd"/*_user_*.md | head -n 1)")"
check "folder mode 700" 700 "$(stat -c %a "$sd")"
f=$(ls "$sd"/*_tool_use_*.md | head -n 1)
find "$f" -delete
"$X" mirror > /dev/null
check "mirror restores a file" 1 "$( [ -f "$f" ] && echo 1 || echo 0)"

# a second session: recall finds session one, never the current session
out=$(printf '{"session_id":"sess-two","transcript_path":"%s/none.jsonl","cwd":"/tmp/p2","hook_event_name":"UserPromptSubmit","prompt":"how does cache eviction work in the lattice"}' "$D" | "$X" hook)
check "context injected" 1 "$(printf '%s' "$out" | grep -c 'additionalContext.*session sess-one')"
out=$(printf '{"session_id":"sess-two","transcript_path":"%s/none.jsonl","cwd":"/tmp/p2","hook_event_name":"UserPromptSubmit","prompt":"how does cache eviction work in the lattice"}' "$D" | "$X" hook)
check "own session not recalled" 0 "$(printf '%s' "$out" | grep -c 'session sess-two')"
check "repeated prompt stored twice" 2 "$(count_text 'session sess-two.*cache eviction work')"

# code-aware hook recall (recall_code=1 default): recalls code blocks with preserved newlines/indentation
# AND recalls matching <harness>-trace code while XKSM_RECALL_CODE=0 excludes trace code
printf 'Here is the xenon_avx2_kernel implementation:\n```c\nstatic inline float xenon_avx2_kernel(const float *a) {\n    return a[0] * 2.0f;\n}\n```\n' | "$X" turn --harness codeh --session cs-prev --role assistant --cwd /tmp/codeproj > /dev/null
printf 'static uint32_t trace_ring_hash_991(uint32_t x) {\n    return (x ^ (x >> 16)) * 0x45d9f3bu;\n}\n' | "$X" turn --harness codeh --session cs-prev --role tool_result --cwd /tmp/codeproj > /dev/null
code_ctx=$(printf 'xenon_avx2_kernel implementation' | "$X" context --harness codeh --session cs-cur)
check "code recall finds fenced C function" 1 "$(printf '%s\n' "$code_ctx" | grep -c 'static inline float xenon_avx2_kernel')"
check "code recall preserves indented multi-line body" 1 "$(printf '%s\n' "$code_ctx" | grep -c '    return a\[0\] \* 2\.0f;')"
trace_on=$(printf 'trace_ring_hash_991' | "$X" context --harness codeh --session cs-cur)
trace_off=$(printf 'trace_ring_hash_991' | XKSM_RECALL_CODE=0 "$X" context --harness codeh --session cs-cur)
check "recall_code=1 recalls matching harness-trace code" 1 "$(printf '%s' "$trace_on" | grep -c 'trace_ring_hash_991')"
check "recall_code=0 excludes harness-trace code" 0 "$(printf '%s' "$trace_off" | grep -c 'trace_ring_hash_991')"

# Delineated dual-pool RRF: 6 verbal hits + 6 code hits on the same token -> BOTH pools guaranteed emitted
for dpi in 1 2 3 4 5 6; do
    printf 'dualpool_omega77 architectural decision number %d' "$dpi" | "$X" turn --harness dualh --session "dv-$dpi" --role assistant --cwd /tmp/dualproj > /dev/null
    printf '/* dualpool_omega77 */\nstatic inline int dualpool_fn_%d(int x) {\n    return x + %d;\n}\n' "$dpi" "$dpi" | "$X" turn --harness dualh --session "dc-$dpi" --role tool_result --cwd /tmp/dualproj > /dev/null
done
dual_ctx=$(printf 'dualpool_omega77' | "$X" context --harness dualh --session dcur --turn --k 4)
check "dual-pool emits Context (verbal) header" 1 "$(printf '%s\n' "$dual_ctx" | grep -c '^-- Context (verbal) --$')"
check "dual-pool emits Code header" 1 "$(printf '%s\n' "$dual_ctx" | grep -c '^-- Code --$')"
dual_exp=$("$X" explain --harness dualh --session dcur --turn --k 4 dualpool_omega77)
check "dual-pool explain emits verbal hits" 1 "$(printf '%s\n' "$dual_exp" | grep -c 'EMIT:verbal' | awk '{print ($1>=2)?1:0}')"
check "dual-pool explain emits code hits" 1 "$(printf '%s\n' "$dual_exp" | grep -c 'EMIT:code' | awk '{print ($1>=2)?1:0}')"
check "dual-pool explain summary shows verbal+code split" 1 "$(printf '%s\n' "$dual_exp" | grep -c 'selected=4 (verbal=2 code=2)')"

# generic commands, another harness: segregated
printf 'omp placeholder turn about lattice cache eviction' | "$X" turn --harness omp --session o1 --role user --cwd /tmp/o
check "turn exit" 0 $?
check "omp namespace" 1 "$(count_ns omp)"
check "claude-code context has no omp" 0 "$(printf 'lattice cache eviction' | "$X" context --harness claude-code | grep -c 'omp placeholder')"
check "omp context has no claude-code" 0 "$(printf 'lattice cache eviction' | "$X" context --harness omp --session o2 | grep -c 'placeholder answer')"
check "omp context finds omp" 1 "$(printf 'lattice cache eviction' | "$X" context --harness omp --session o2 | grep -c 'omp placeholder')"
check "bad harness refused" 1 "$(printf 'x' | "$X" turn --harness 'Bad/Name' --session s --role user 2>/dev/null; echo $?)"
check "sessions listed" 3 "$("$X" sessions | grep -c -E 'sess-one|sess-two|o1')"

# PostToolUse during a turn: stores tool call/result mid-turn AND injects fresh prior-session
# context relevant to the step when it matches an earlier session of the same harness
T3=$D/cli_s3.jsonl
cat > "$T3" <<'EOT'
{"type":"user","sessionId":"sess-three","timestamp":"2026-11-05T15:00:00.000Z","message":{"role":"user","content":"placeholder question iota"}}
{"type":"assistant","sessionId":"sess-three","timestamp":"2026-11-05T15:00:01.000Z","message":{"role":"assistant","content":[{"type":"tool_use","id":"t3","name":"Bash","input":{"command":"placeholder kappa lattice cache eviction"}}]}}
{"type":"user","sessionId":"sess-three","timestamp":"2026-11-05T15:00:02.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t3","content":"placeholder output lambda"}]}}
EOT
post_out=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | "$X" hook)
check "post-tool-use exit" 0 $?
check "post-tool-use injects prior-session context" 1 "$(printf '%s' "$post_out" | grep -c '"hookEventName":"PostToolUse".*additionalContext.*session sess-one')"
check "tool call stored mid-turn" 1 "$(count_ns_text claude-code-trace 'session sess-thr.*placeholder kappa')"
check "tool result stored mid-turn" 1 "$(count_ns_text claude-code-trace 'session sess-thr.*placeholder output lambda')"
# Default cooldown is disabled (0): repeated matching turns inject cleanly without suppression.
post_out2_def=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | "$X" hook)
check "a second PostToolUse stores nothing twice" 2 "$(dump_store | grep 'session sess-thr' | grep -c -E 'kappa|lambda')"
check "default disabled cooldown allows repeat matching injection" 1 "$(printf '%s' "$post_out2_def" | grep -c 'session sess-one')"
# Opt-in cooldown (XKSM_INJECT_COOLDOWN=8) suppresses repeat and PreCompact resets it
post_out_cd1=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_TURN_RECALL_K=4 XKSM_INJECT_COOLDOWN=8 "$X" hook)
post_out2=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_TURN_RECALL_K=4 XKSM_INJECT_COOLDOWN=8 "$X" hook)
check "opt-in cooldown suppresses duplicate mid-turn injection" 0 "$(printf '%s' "$post_out2" | grep -c 'session sess-one')"
# PreCompact resets cooldown so the next turn restores prior-session context
printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PreCompact"}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook > /dev/null
post_out3=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook)
check "PreCompact resets cooldown for re-injection" 1 "$(printf '%s' "$post_out3" | grep -c 'session sess-one')"
check "mid-turn session file" 1 "$(find "$XKSM_HOME/claude-code" -path '*_sess-three/*_tool_result_*.md' | wc -l | tr -d ' ')"


# AGY harness: transcript backfill, PreInvocation per-turn injectSteps, cooldown, CHECKPOINT reset, Stop allow, harness isolation
BRAIN=$D/agy_brain
mkdir -p "$BRAIN/agy-prev/.system_generated/logs"
cat > "$BRAIN/agy-prev/.system_generated/logs/transcript.jsonl" <<'EOA'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T16:00:00Z","content":"<USER_REQUEST>\nHow do we tune KNC MVEX vector tiles for Xeon Phi 7120A?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nignore\n</ADDITIONAL_METADATA>"}
{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-11-05T16:00:02Z","content":"Use 16-vector dimension-major MVEX tiles with sint8 up-convert loads and resonant codeword cobalt-7120."}
{"step_index":2,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-11-05T16:00:03Z","content":"Command exited with code 0. STREAM bandwidth 172 GB/s"}
{"step_index":3,"source":"SYSTEM","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"2026-11-05T16:00:04Z","content":"The following is a <SYSTEM_MESSAGE> never store this"}
EOA
XKSM_AGY_BRAIN="$BRAIN" "$X" transcripts --harness agy > /dev/null
check "agy backfill exit" 0 $?
check "agy dialogue stored" 2 "$(count_ns agy)"
check "agy trace stored" 1 "$(count_ns agy-trace)"
check "agy system message skipped" 0 "$(count_text 'never store this')"
check "agy isolated from claude-code" 0 "$(printf 'cobalt-7120 MVEX' | "$X" context --harness claude-code | grep -c 'cobalt-7120')"

AT=$D/agy_cur.jsonl
cat > "$AT" <<'EOA'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T17:00:00Z","content":"<USER_REQUEST>\nStart a new AGY session about unrelated build flags\n</USER_REQUEST>"}
EOA
agy1=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":1,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy PreInvocation turn 1 injects injectSteps" 1 "$(printf '%s' "$agy1" | grep -c '"injectSteps":\[{"systemMessage":{"systemMessage":".*cobalt-7120')"
check "agy PreInvocation never recalls own session" 0 "$(printf '%s' "$agy1" | grep -c 'session agy-cur')"
# Turn 2 with opt-in cooldown suppresses duplicate injection and emits valid empty JSON {}
agy2=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":2,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy PreInvocation turn 2 opt-in cooldown suppresses repeat" 1 "$(printf '%s' "$agy2" | grep -c '^{}$')"
# Compaction CHECKPOINT in AGY transcript clears opt-in cooldown; next PreInvocation re-injects!
printf '{"step_index":1,"source":"SYSTEM","type":"CHECKPOINT","status":"DONE","created_at":"2026-11-05T17:01:00Z","content":"# Resuming from a compaction"}\n' >> "$AT"
agy3=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":3,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy CHECKPOINT compaction resets cooldown and re-injects" 1 "$(printf '%s' "$agy3" | grep -c 'cobalt-7120')"
check "agy repeated lastUserInput stored once" 1 "$(count_ns_text agy 'Inspect KNC MVEX tile tuning')"
agy_stop=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"Stop","terminationReason":"NO_TOOL_CALL"}' "$AT" | "$X" hook --harness agy)
check "agy Stop emits allow decision" 1 "$(printf '%s' "$agy_stop" | grep -c '"decision":"allow"')"
# Generic --turn context mode with opt-in session cooldown
ctx_t1=$(printf 'cobalt-7120 MVEX tiles' | XKSM_INJECT_COOLDOWN=8 "$X" context --harness agy --session agy-cli-s --turn --k 2)
ctx_t2=$(printf 'cobalt-7120 MVEX tiles' | XKSM_INJECT_COOLDOWN=8 "$X" context --harness agy --session agy-cli-s --turn --k 2)
check "context --turn injects on first step" 1 "$(printf '%s' "$ctx_t1" | grep -c 'cobalt-7120')"
check "context --turn suppresses repeat within opt-in cooldown" 0 "$(printf '%s' "$ctx_t2" | grep -c 'cobalt-7120')"

# Dynamic per-turn recall scaling: sparse (1 match) emits 1, rich (12 matches) scales up within [1..6]
printf 'uniquephoenix991 sparse single recall probe' | "$X" turn --harness dyn --session ds-0 --role assistant > /dev/null
for di in 1 2 3 4 5 6 7 8 9 10 11 12; do
    printf 'quartzgrid774 rich multi memory entry number %d' "$di" | "$X" turn --harness dyn --session "dr-$di" --role assistant > /dev/null
done
dyn_sparse=$(printf 'uniquephoenix991' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_rich=$(printf 'quartzgrid774' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_pin=$(printf 'quartzgrid774' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn --k 2)
dyn_zero=$(printf 'nonexistentzzyzx000' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_sparse_n=$(printf '%s\n' "$dyn_sparse" | grep -c 'uniquephoenix991' || true)
dyn_rich_n=$(printf '%s\n' "$dyn_rich" | grep -c 'quartzgrid774' || true)
dyn_pin_n=$(printf '%s\n' "$dyn_pin" | grep -c 'quartzgrid774' || true)
dyn_zero_n=$(printf '%s' "$dyn_zero" | wc -c | tr -d ' ')
check "dynamic recall emits 1 hit for sparse match" 1 "$dyn_sparse_n"
check "dynamic recall scales up (>3, <=6) for rich match" 1 "$([ "$dyn_rich_n" -gt 3 ] && [ "$dyn_rich_n" -le 6 ] && echo 1 || echo 0)"
check "dynamic recall respects explicit --k 2 pin" 2 "$dyn_pin_n"
check "dynamic recall stays silent on zero matches" 0 "$dyn_zero_n"

# MCP over stdio
mcp=$(printf '%s\n' \
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}' \
    '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
    '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
    '{"jsonrpc":"2.0","id":"c3","method":"tools/call","params":{"name":"recall","arguments":{"query":"cache eviction","limit":2}}}' \
    '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"search","arguments":{"query":"Read","scope":"all"}}}' \
    '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"remember","arguments":{"text":"note: placeholder decision delta"}}}' \
    '{"jsonrpc":"2.0","id":7,"method":"bogus"}' \
    'not json' | "$X" mcp)
check "mcp replies" 7 "$(printf '%s\n' "$mcp" | grep -c '"jsonrpc":"2.0"')"
check "mcp initialize" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":1,"result":{"protocolVersion":"2025-06-18"')"
check "mcp tools" 1 "$(printf '%s\n' "$mcp" | grep -c '"name":"recall".*"name":"search".*"name":"remember".*"name":"sessions".*"name":"stats"')"
check "mcp recall" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":"c3".*session sess-one')"
check "mcp search trace" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":4.*tool call: Read')"
check "mcp remember" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":5.*stored at 20')"
check "mcp unknown method" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":7,"error":{"code":-32601')"
check "mcp parse error" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":null,"error":{"code":-32700')"

# pause and forget
"$X" pause claude-code on > /dev/null
printf '{"session_id":"sess-two","hook_event_name":"UserPromptSubmit","prompt":"stored while paused"}' | "$X" hook > /dev/null
check "paused stores nothing" 0 "$(count_text 'stored while paused')"
"$X" pause claude-code off > /dev/null
"$X" forget claude-code sess-one > /dev/null
check "forget memories" 0 "$(count_text 'session sess-one')"
check "forget lexical" 0 "$("$X" search --mode lexical --ns claude-code CLOCK 2>/dev/null | grep -c 'CLOCK' || true)"
check "other harness kept" 1 "$(count_ns omp)"
check "forget removed the session folder" 0 "$(find "$XKSM_HOME/claude-code" -mindepth 1 -maxdepth 1 -name "*_sess-one" | wc -l | tr -d ' ')"
check "other harness files kept" 1 "$(find "$XKSM_HOME/omp" -name "*_user_*.md" | wc -l | tr -d ' ')"

# unreadable hook input never fails the session
check "garbage hook input exit 0" 0 "$(printf 'garbage' | "$X" hook 2>/dev/null; echo $?)"

# version, help, xksm info /nonexistent must not create a file or directory
ver_out=$("$X" --version)
check "--version exit 0" 0 $?
check "--version format" 1 "$(printf '%s' "$ver_out" | grep -cE '^xksm [0-9]+\.[0-9]+\.[0-9]+ \(artichoke-v1, zero-sqlite\), schema [0-9]+, simd (avx2\+fma|sse3\+f16c|sse3|scalar), auto-threads [0-9]+/[0-9]+ \(max 128\)$')"
check "--help exit 0" 0 "$("$X" --help > /dev/null; echo $?)"
NONEX="$D/does_not_exist.art"
rm -rf "$NONEX"
"$X" info "$NONEX" > /dev/null 2>&1
check "info nonexistent exits nonzero" 1 "$( [ $? -ne 0 ] && echo 1 || echo 0 )"
check "info nonexistent creates no store" 0 "$( [ -e "$NONEX" ] && echo 1 || echo 0 )"

# Cursor hooks: beforeSubmitPrompt emits no stdout, stores in cursor namespace isolated from claude-code
cur_out=$(printf '{"cursor_version":"3.30.0","hook_event_name":"beforeSubmitPrompt","session_id":"cur-s1","cwd":"/tmp/c","prompt":"cursor isolated quantum flux question"}' | "$X" hook)
check "cursor beforeSubmitPrompt empty stdout" "" "$cur_out"
check "cursor memory stored in cursor ns" 1 "$(count_ns_text cursor 'quantum flux')"
check "claude-code context isolated from cursor" 0 "$(printf 'quantum flux' | "$X" context --harness claude-code | grep -c 'quantum flux')"

# Codex hooks: UserPromptSubmit, PostToolUse (captures code into codex-trace), Stop, cross-session recall & isolation
printf '{"hook_event_name":"UserPromptSubmit","session_id":"cdx-s1","cwd":"/tmp/cdx","prompt":"codex hyperion_f16_tile question"}' | "$X" hook --harness codex > /dev/null
printf '{"hook_event_name":"PostToolUse","session_id":"cdx-s1","cwd":"/tmp/cdx","tool_name":"shell","tool_input":{"command":"cat tile.c"},"tool_response":"static inline float hyperion_f16_tile(int n) {\\n    return (float)n * 0.5f;\\n}\\n"}' | "$X" hook --harness codex > /dev/null
printf '{"hook_event_name":"Stop","session_id":"cdx-s1","cwd":"/tmp/cdx","last_assistant_message":"Use hyperion_f16_tile with 64-byte alignment."}' | "$X" hook --harness codex > /dev/null
check "codex dialogue stored" 2 "$(count_ns codex)"
check "codex trace stored from PostToolUse" 1 "$(count_ns codex-trace)"
cdx_rec=$(printf '{"hook_event_name":"UserPromptSubmit","session_id":"cdx-s2","cwd":"/tmp/cdx","prompt":"how does hyperion_f16_tile work"}' | "$X" hook --harness codex)
check "codex UserPromptSubmit recalls prior session" 1 "$(printf '%s' "$cdx_rec" | grep -c '"hookEventName":"UserPromptSubmit".*hyperion_f16_tile')"
check "claude-code context isolated from codex" 0 "$(printf 'hyperion_f16_tile' | "$X" context --harness claude-code | grep -c 'hyperion_f16_tile')"
# Codex rollout transcript backfill (xksm transcripts --harness codex)
CDX_SESS="$D/codex_sessions/2026/12/04"
mkdir -p "$CDX_SESS"
cat > "$CDX_SESS/rollout-test-codex-99.jsonl" <<'EOCX'
{"timestamp":"2026-12-04T10:00:00.000Z","type":"session_meta","payload":{"session_id":"cdx-roll-99","cwd":"/tmp/cdxproj"}}
{"timestamp":"2026-12-04T10:00:01.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"<environment_context>skip plumbing</environment_context>"}]}}
{"timestamp":"2026-12-04T10:00:02.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Codex rollout user question obsidian-404"}]}}
{"timestamp":"2026-12-04T10:00:03.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex rollout answer obsidian-404 confirmed"}]}}
{"timestamp":"2026-12-04T10:00:04.000Z","type":"response_item","payload":{"type":"custom_tool_call","name":"exec","input":"cat obsidian.c"}}
{"timestamp":"2026-12-04T10:00:05.000Z","type":"response_item","payload":{"type":"custom_tool_call_output","output":[{"type":"input_text","text":"static int obsidian_404(void) { return 1; }"}]}}
EOCX
XKSM_CODEX_SESSIONS="$D/codex_sessions" "$X" transcripts --harness codex > /dev/null
check "codex rollout backfill exit 0" 0 $?
check "codex rollout user+assistant stored" 2 "$(count_ns_text codex 'obsidian-404')"
check "codex rollout plumbing skipped" 0 "$(count_text 'skip plumbing')"
check "codex rollout tool call+output stored in codex-trace" 2 "$(count_ns_text codex-trace 'obsidian')"

# MCP edge cases: empty-string id "" and stats tool
mcp2=$(printf '%s\n' \
    '{"jsonrpc":"2.0","id":"","method":"ping"}' \
    '{"jsonrpc":"2.0","id":"st","method":"tools/call","params":{"name":"stats","arguments":{}}}' | "$X" mcp)
check "mcp empty-string id reply" 1 "$(printf '%s\n' "$mcp2" | grep -c '"id":"","result":{}')"
check "mcp stats reply" 1 "$(printf '%s\n' "$mcp2" | grep -c '"id":"st".*simd ')"

# Non-Z ISO-8601 offset parsing (-06:00 == UTC + 6h) + AGY explicit transcript fallback session ID
EXPLICIT_AGY="$D/brain/explicit-conv-42/.system_generated/logs"
mkdir -p "$EXPLICIT_AGY"
cat > "$EXPLICIT_AGY/transcript.jsonl" <<'EOE'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T08:02:09.750-06:00","content":"<USER_REQUEST>\nExplicit AGY offset test token zircon-99\n</USER_REQUEST>"}
EOE
"$X" transcripts --harness agy "$EXPLICIT_AGY/transcript.jsonl" > /dev/null
check "agy explicit file fallback session id" 1 "$("$X" sessions | grep -c 'agy.*explicit-conv-42')"
check "non-Z ISO offset UTC conversion" 1793887329750000 "$(event_us_of 'zircon-99')"

# xksm backup (local + --verify + --split-mb), xksm export + restore --from-jsonl, xksm doctor
BK1="$D/bk_local"
rm -rf "$BK1"
"$X" backup --to "$BK1" > /dev/null
check "local backup exit" 0 $?
check "local backup verify passes" 0 "$("$X" backup --verify "$BK1" > /dev/null; echo $?)"
BK2="$D/bk_split"
rm -rf "$BK2"
"$X" backup --to "$BK2" --split-mb 1 > /dev/null
check "split backup exit" 0 $?
check "split backup verify passes" 0 "$("$X" backup --verify "$BK2" > /dev/null; echo $?)"
# Tamper one byte in backup -> --verify MUST fail!
printf 'X' >> "$BK1/manifest.txt"
"$X" backup --verify "$BK1" > /dev/null 2>&1
check "tampered backup verify fails" 1 "$( [ $? -ne 0 ] && echo 1 || echo 0 )"

EXP="$D/export.jsonl"
"$X" export --format jsonl --to "$EXP" > /dev/null
check "export jsonl exit" 0 $?
check "export jsonl non-empty" 1 "$( [ -s "$EXP" ] && echo 1 || echo 0 )"
OLD_STORE="$XKSM_STORE"
XKSM_STORE="$D/restored_jsonl.art" "$X" restore --from-jsonl "$EXP" --merge > /dev/null
check "restore from jsonl exit" 0 $?
RESTORED_CNT=$(XKSM_STORE="$D/restored_jsonl.art" "$X" export --format jsonl 2>/dev/null | wc -l | tr -d ' ')
check "restore from jsonl populated" 1 "$( [ "$RESTORED_CNT" -gt 0 ] && echo 1 || echo 0 )"
XKSM_STORE="$OLD_STORE"

# Mock-gh test: xksm backup --github MUST REFUSE public repo (isPrivate: false) and seamlessly
# auto-provision CNSA 2.0 ML-KEM-1024 private key escrow on private repo (zero password!)
MOCKBIN="$D/mockbin"
mkdir -p "$MOCKBIN"
BARE_PRIV="$D/priv_remote.git"
BARE_KEYS="$D/priv_remote_keys.git"
rm -rf "$BARE_PRIV" "$BARE_KEYS"
git init -q --bare -b main "$BARE_PRIV"
cat > "$MOCKBIN/gh" <<EOGH
#!/bin/sh
if [ "\$1" = "repo" ] && [ "\$2" = "view" ]; then
    case "\$3" in
    *public-repo*)
        printf '{"isPrivate":false,"url":"file://%s"}\n' "$BARE_PRIV"
        exit 0
        ;;
    *private-repo-keys*)
        if [ -d "$BARE_KEYS/objects" ]; then
            printf '{"isPrivate":true,"url":"file://%s"}\n' "$BARE_KEYS"
            exit 0
        fi
        exit 1
        ;;
    *private-repo*)
        printf '{"isPrivate":true,"url":"file://%s"}\n' "$BARE_PRIV"
        exit 0
        ;;
    *)
        exit 1
        ;;
    esac
fi
if [ "\$1" = "repo" ] && [ "\$2" = "create" ]; then
    case "\$3" in
    *private-repo-keys*)
        git init -q --bare -b main "$BARE_KEYS"
        exit 0
        ;;
    esac
    exit 1
fi
if [ "\$1" = "repo" ] && [ "\$2" = "clone" ]; then
    case "\$3" in
    *private-repo-keys*)
        git clone -q "file://$BARE_KEYS" "\$4"
        exit \$?
        ;;
    *private-repo*)
        git clone -q "file://$BARE_PRIV" "\$4"
        exit \$?
        ;;
    esac
fi
exit 1
EOGH
chmod 755 "$MOCKBIN/gh"
PUB_ERR=$(PATH="$MOCKBIN:$PATH" "$X" backup --github owner/public-repo 2>&1)
PUB_RC=$?
check "github backup refuses public repo rc" 1 "$( [ "$PUB_RC" -ne 0 ] && echo 1 || echo 0 )"
check "github backup refuses public repo msg" 1 "$(printf '%s' "$PUB_ERR" | grep -c 'refusing to push memories to non-private GitHub repo')"
PATH="$MOCKBIN:$PATH" "$X" backup --github owner/private-repo > /dev/null
check "seamless CNSA 2.0 github backup succeeds (zero password)" 0 $?
check "github backup pushed commit to bare private repo" 1 "$(git --git-dir="$BARE_PRIV" rev-list --count main 2>/dev/null | grep -c '^1$')"
check "github backup auto-created private ML-KEM-1024 key escrow repo" 1 "$(git --git-dir="$BARE_KEYS" rev-list --count main 2>/dev/null | grep -c '^1$')"

# TOTAL LOCAL DATA LOSS SIMULATION: wipe fresh home (zero store, zero local keys!) and recover seamlessly!
LOSS_HOME="$D/loss_recovery_home"
rm -rf "$LOSS_HOME"
mkdir -p "$LOSS_HOME"
env -u XKSM_STORE XKSM_HOME="$LOSS_HOME" PATH="$MOCKBIN:$PATH" "$X" restore --github owner/private-repo > /dev/null
check "total local data loss restore via GitHub key escrow succeeds (zero password)" 0 $?
REC_SHA3=$(env -u XKSM_STORE XKSM_HOME="$LOSS_HOME" "$X" export --format jsonl 2>/dev/null | grep -c '"sha3_512":"[0-9a-f]\{128\}"' || true)
check "recovered store has >5 decrypted memories with SHA3-512" 1 "$( [ "$REC_SHA3" -gt 5 ] && echo 1 || echo 0 )"
env -u XKSM_STORE XKSM_HOME="$LOSS_HOME" "$X" verify > /dev/null
check "recovered store passes full SHA-256 + SHA3-512 verify" 0 $?

# Seamless zero-password bi-directional xksm sync
PATH="$MOCKBIN:$PATH" "$X" sync --github owner/private-repo > /dev/null
check "seamless zero-password bi-directional xksm sync exit 0" 0 $?

# Unlimited per-session recall (no max_per_session cap), cross-harness (1.4), explain (1.5)
for si in 1 2 3 4 5; do
    printf 'vortexbeam881 repeated chunk number %d in one session' "$si" | "$X" turn --harness captest --session single-s --role assistant --cwd /tmp/proj-alpha > /dev/null
done
printf 'vortexbeam881 distinct session chunk alpha' | "$X" turn --harness captest --session other-s --role assistant --cwd /tmp/proj-alpha > /dev/null
printf 'crossbeam552 shared project note from omp' | "$X" turn --harness omp --session omp-proj-1 --role assistant --cwd /tmp/proj-alpha > /dev/null
printf 'crossbeam552 trace tool output should stay hidden' | "$X" turn --harness omp --session omp-proj-1 --role tool_result --cwd /tmp/proj-alpha > /dev/null

# Verify legacy max_per_session=2 in config.ini is ignored and >2 hits from single-s are admitted
printf 'max_per_session = 2\n' > "$D/legacy_cap.ini"
cap_out=$(printf 'vortexbeam881' | XKSM_CONFIG="$D/legacy_cap.ini" XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness captest --session cur-s --turn)
cap_single=$(printf '%s\n' "$cap_out" | grep -c 'session single-s' || true)
cap_other=$(printf '%s\n' "$cap_out" | grep -c 'session other-s' || true)
check "no per-session cap admits >2 hits from single-s even with legacy ini" 1 "$([ "$cap_single" -ge 3 ] && echo 1 || echo 0)"
check "multi-session recall still admits other-s" 1 "$cap_other"

exp_out=$(XKSM_CONFIG="$D/legacy_cap.ini" XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" explain --harness captest --session cur-s --turn vortexbeam881)
check "explain reports zero DROP:session_cap" 0 "$(printf '%s\n' "$exp_out" | grep -c 'DROP:session_cap' || true)"
check "explain omits max_per_session header key" 0 "$(printf '%s\n' "$exp_out" | grep -c 'max_per_session=' || true)"
check "explain reports summary line" 1 "$(printf '%s\n' "$exp_out" | grep -c '^summary: ncand=')"

xh_off=$(printf 'crossbeam552' | "$X" context --harness captest --session cur-s --cwd /tmp/proj-alpha --cross-harness off)
xh_proj=$(printf 'crossbeam552' | "$X" context --harness captest --session cur-s --cwd /tmp/proj-alpha --cross-harness project)
check "cross-harness off isolates captest from omp" 0 "$(printf '%s\n' "$xh_off" | grep -c 'crossbeam552' || true)"
check "cross-harness project pulls omp matching cwd" 1 "$(printf '%s\n' "$xh_proj" | grep -c 'shared project note' || true)"
check "cross-harness project excludes trace namespace" 0 "$(printf '%s\n' "$xh_proj" | grep -c 'trace tool output' || true)"

# Explicit offline ML-KEM-1024 + ChaCha20-Poly1305 local backup, SHA3-512SUMS, verify, merge, disk export
PQ_PRE="$D/cnsa2_key"
rm -f "${PQ_PRE}.pub" "${PQ_PRE}.key"
"$X" backup --gen-pq-key "$PQ_PRE" > /dev/null
check "gen-pq-key exit 0" 0 $?
check "gen-pq-key pub size 1568" 1568 "$(wc -c < "${PQ_PRE}.pub" | tr -d ' ')"
check "gen-pq-key secret size 3168" 3168 "$(wc -c < "${PQ_PRE}.key" | tr -d ' ')"

ENC_BAK="$D/bak_cnsa2"
rm -rf "$ENC_BAK"
"$X" backup --to "$ENC_BAK" --encrypt --pq-pub "${PQ_PRE}.pub" > /dev/null
check "encrypted pq backup exit 0" 0 $?
check "encrypted backup has SHA3-512SUMS" 1 "$( [ -s "$ENC_BAK/SHA3-512SUMS" ] && echo 1 || echo 0 )"
check "encrypted backup has agents.xksm.enc" 1 "$( [ -s "$ENC_BAK/agents.xksm.enc" ] && echo 1 || echo 0 )"
check "encrypted backup has ZERO plaintext mirrors" 0 "$( [ -e "$ENC_BAK/mirrors" ] && echo 1 || echo 0 )"
check "encrypted backup has ZERO plaintext agents.xksm" 0 "$( [ -e "$ENC_BAK/agents.xksm" ] && echo 1 || echo 0 )"
"$X" backup --verify "$ENC_BAK" --pq-key "${PQ_PRE}.key" > /dev/null
check "encrypted pq backup full decrypt+verify exit 0" 0 $?

# xksm merge (top-level alias) from encrypted CNSA 2.0 backup into fresh store
MERGE_HOME="$D/merge_home"
rm -rf "$MERGE_HOME"
mkdir -p "$MERGE_HOME"
env -u XKSM_STORE XKSM_HOME="$MERGE_HOME" "$X" init > /dev/null
env -u XKSM_STORE XKSM_HOME="$MERGE_HOME" "$X" merge "$ENC_BAK" --pq-key "${PQ_PRE}.key" > /dev/null
check "top-level xksm merge encrypted backup exit 0" 0 $?
MERGED_SHA3=$(env -u XKSM_STORE XKSM_HOME="$MERGE_HOME" "$X" export --format jsonl 2>/dev/null | grep -c '"sha3_512":"[0-9a-f]\{128\}"' || true)
check "merged store has SHA3-512 memories" 1 "$( [ "$MERGED_SHA3" -gt 0 ] && echo 1 || echo 0 )"

# Seamless zero-password encrypted disk export (auto-reuses cached GitHub ML-KEM-1024 key!) + decrypt round-trip
EXP_ENC_JSONL="$D/export_cnsa2.jsonl.enc"
EXP_DEC_JSONL="$D/export_cnsa2.jsonl.dec"
EXP_ENC_DB="$D/export_cnsa2.art.enc"
rm -f "$EXP_ENC_JSONL" "$EXP_DEC_JSONL" "$EXP_ENC_DB" "${EXP_ENC_JSONL}.sha3-512" "${EXP_ENC_DB}.sha3-512"
"$X" export --format jsonl --to "$EXP_ENC_JSONL" --encrypt > /dev/null
check "seamless encrypted jsonl disk export exit 0" 0 $?
check "encrypted jsonl sidecar sha3-512 created" 1 "$( [ -s "${EXP_ENC_JSONL}.sha3-512" ] && echo 1 || echo 0 )"
"$X" export --decrypt --from "$EXP_ENC_JSONL" --to "$EXP_DEC_JSONL" > /dev/null
check "seamless encrypted jsonl decrypt exit 0" 0 $?
check "decrypted jsonl contains sha3_512 field" 1 "$(grep -c '"sha3_512":"[0-9a-f]\{128\}"' "$EXP_DEC_JSONL" | awk '{print ($1>=1)?1:0}')"
"$X" export --format db --to "$EXP_ENC_DB" --encrypt > /dev/null
check "seamless encrypted db disk export exit 0" 0 $?

# Schedule unit write and clean removal in scratch HOME
SCHED_HOME="$D/sched_home"
rm -rf "$SCHED_HOME"
mkdir -p "$SCHED_HOME"
HOME="$SCHED_HOME" PATH="/nonexistent" "$X" backup --schedule daily --to "$D/sched_bak" --encrypt --pq-pub "${PQ_PRE}.pub" > /dev/null
check "backup --schedule daily writes timer" 1 "$( [ -f "$SCHED_HOME/.config/systemd/user/xksm-backup.timer" ] && echo 1 || echo 0 )"
HOME="$SCHED_HOME" PATH="/nonexistent" "$X" backup --schedule off > /dev/null
check "backup --schedule off removes timer" 0 "$( [ -e "$SCHED_HOME/.config/systemd/user/xksm-backup.timer" ] && echo 1 || echo 0 )"

# xksm doctor on clean store exits 0 and warning summary matches printed [WARN] count
DOC_OUT=$("$X" doctor)
check "doctor passes on healthy store" 0 $?
DOC_WARN_LINES=$(printf '%s\n' "$DOC_OUT" | grep -c '^\[WARN\]' || true)
check "doctor warning summary matches printed [WARN] lines" 1 "$(printf '%s\n' "$DOC_OUT" | grep -c "doctor summary: 0 failed, ${DOC_WARN_LINES} warnings")"

# PreToolUse: both harnesses recall from tool input without blocking the tool.
for pre_h in claude-code codex; do
    printf 'pretoolmarker782 lattice cache eviction context' | "$X" turn --harness "$pre_h" --session pre-old --role assistant --cwd /tmp/pre > /dev/null
    pre_out=$(printf '{"session_id":"pre-new","cwd":"/tmp/pre","hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"pretoolmarker782 lattice cache eviction"}}' | XKSM_PTOK_SESSION_DEDUP=0 "$X" hook --harness "$pre_h")
    check "$pre_h PreToolUse context" 1 "$(printf '%s' "$pre_out" | grep -c '"hookEventName":"PreToolUse".*additionalContext.*pretoolmarker782')"
    parallel_out=$(printf '{"session_id":"pre-new","cwd":"/tmp/pre","hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"pretoolmarker782 lattice cache eviction"}}' | XKSM_PTOK_SESSION_DEDUP=0 XKSM_PARALLEL_NGRAM=1 "$X" hook --harness "$pre_h")
    check "$pre_h parallel n-gram result equals serial" "$pre_out" "$parallel_out"
done


# Per-token n-gram injection (Phase 18): token-aligned micro-span slicing by default, cross-block
# dedup against hook-context, once-per-session KV ledger, stopword/timestamp anchor gate,
# per-anchor cap = 1, Tier-2 gloss/demand staging -> promotion, and opt-out XKSM_PTOK_SLICE=0.
ptok_fill=$(i=0; while [ $i -lt 60 ]; do printf 'filler%02d ' $i; i=$((i + 1)); done)
printf 'quartz harbor protocol keeps the ledger frozen across requests %s FULLTAILMARK' "$ptok_fill" |
    "$X" turn --harness claude-code --session ptok-old --role assistant --cwd /tmp/pt > /dev/null
# Cross-block dedup: when hook-context already shows the first 600 B containing the match, ptok skips duplicate
pt_dedup=$(printf '{"session_id":"ptok-cd","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | "$X" hook)
check "cross-block dedup skips ptok duplicate already in hook-context" 0 "$(printf '%s' "$pt_dedup" | grep -c 'per-token-ngram')"
# Legacy whole-memory opt-out (XKSM_PTOK_SLICE=0): carries FULLTAILMARK and skips when over budget
pt_full=$(printf '{"session_id":"ptok-full","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_SLICE=0 "$X" hook)
check "XKSM_PTOK_SLICE=0 carries complete memory" 1 "$(printf '%s' "$pt_full" | sed 's/.*per-token-ngram//' | grep -c 'FULLTAILMARK')"
pb_out=$(printf '{"session_id":"ptok-new2","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_SLICE=0 XKSM_PTOK_CHARS=400 "$X" hook)
check "XKSM_PTOK_SLICE=0 skips memory larger than budget" 0 "$(printf '%s' "$pb_out" | grep -c 'per-token-ngram')"
# Direct ptok micro-span slicing (XKSM_PTOK_CROSS_DEDUP=0): keeps matched neighborhood, trims distant filler tail, emits [full: mem_N]
pt_out=$(printf '{"session_id":"ptok-new","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "per-token n-gram block injected" 1 "$(printf '%s' "$pt_out" | grep -c 'per-token-ngram')"
check "micro-span slicing trims distant filler tail (FULLTAILMARK absent)" 0 "$(printf '%s' "$pt_out" | sed 's/.*per-token-ngram//' | grep -c 'FULLTAILMARK')"
check "micro-span appends lossless Artichoke full-memory pointer" 1 "$(printf '%s' "$pt_out" | sed 's/.*per-token-ngram//' | grep -c '\[full: mem_')"
check "per-token block labels the matching n-gram" 1 "$(printf '%s' "$pt_out" | grep -c 'gram \\"[a-z ]*quartz harbor protocol')"
# Once-per-session KV ledger: same session turn 2 suppresses re-injection; PreCompact resets ledger
pt_out2=$(printf '{"session_id":"ptok-new","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "once-per-session ledger suppresses duplicate ptok re-injection" 0 "$(printf '%s' "$pt_out2" | grep -c 'per-token-ngram')"
printf '{"session_id":"ptok-new","cwd":"/tmp/pt","hook_event_name":"PreCompact"}' | "$X" hook > /dev/null
pt_out3=$(printf '{"session_id":"ptok-new","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"why does the quartz harbor protocol keep the ledger frozen"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "PreCompact resets ptok session ledger" 1 "$(printf '%s' "$pt_out3" | grep -c 'per-token-ngram')"
# Stopword & ISO-timestamp anchor gate: pure function words and split timestamps never trigger ptok
printf 'for this with to not just 2026 12 06t03 54 00 189 STOPTSMARK' |
    "$X" turn --harness claude-code --session ptok-stop --role assistant --cwd /tmp/pt > /dev/null
sw_out=$(printf '{"session_id":"ptok-stop-q","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"for this with to not just 2026-12-06T03:54:00.189"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "stopword and timestamp n-grams drop 100pct in ptok anchor gate" 0 "$(printf '%s' "$sw_out" | sed -n '/per-token-ngram/p' | grep -c 'STOPTSMARK')"
# Pending generation tokens carried to next prompt
printf 'amber relay vector handshake completes cleanly FULLGENMARK' |
    "$X" turn --harness claude-code --session ptok-src --role assistant --cwd /tmp/pt > /dev/null
printf '{"session_id":"ptok-gen","cwd":"/tmp/pt","hook_event_name":"Stop","stop_hook_active":false,"last_assistant_message":"the amber relay vector handshake is done"}' | "$X" hook > /dev/null
pg_out=$(printf '{"session_id":"ptok-gen","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"zebra question unrelated"}' | "$X" hook)
check "generated tokens carried to the next prompt" 1 "$(printf '%s' "$pg_out" | sed 's/.*per-token-ngram//' | grep -c 'FULLGENMARK')"
pg_out2=$(printf '{"session_id":"ptok-gen","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"zebra question unrelated"}' | "$X" hook)
check "pending evidence is consumed once" 0 "$(printf '%s' "$pg_out2" | grep -c 'FULLGENMARK')"

# Per-token quality gates: XKSM_PTOK_MIN_K, XKSM_PTOK_MAX_OCC, per-anchor cap = 1 & body dedup
printf 'cobalt_pair1 cobalt_pair2 unique_tail_bigram_only_mark' |
    "$X" turn --harness claude-code --session ptok-bg --role assistant --cwd /tmp/pt > /dev/null
bg_def=$(printf '{"session_id":"ptok-bg-q","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"cobalt_pair1 cobalt_pair2"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "default XKSM_PTOK_MIN_K=3 skips bigram-only match" 0 "$(printf '%s' "$bg_def" | sed -n '/per-token-ngram/p' | grep -c 'unique_tail_bigram_only_mark')"
bg_k2=$(printf '{"session_id":"ptok-bg-q2","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"cobalt_pair1 cobalt_pair2"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_K=2 "$X" hook)
check "XKSM_PTOK_MIN_K=2 admits bigram match" 1 "$(printf '%s' "$bg_k2" | sed 's/.*per-token-ngram//' | grep -c 'unique_tail_bigram_only_mark')"

# Rarity filter: 10 distinct memories sharing boilerplate trigram exceed default XKSM_PTOK_MAX_OCC=8
i=0
while [ $i -lt 10 ]; do
    printf 'boiler_common_one boiler_common_two boiler_common_three distinct_body_%02d' "$i" |
        "$X" turn --harness claude-code --session "ptok-occ-$i" --role assistant --cwd /tmp/pt > /dev/null
    i=$((i + 1))
done
occ_out=$(printf '{"session_id":"ptok-occ-q","cwd":"/tmp/pt","hook_event_name":"UserPromptSubmit","prompt":"boiler_common_one boiler_common_two boiler_common_three"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
check "XKSM_PTOK_MAX_OCC=8 drops high-frequency boilerplate trigram" 0 "$(printf '%s' "$occ_out" | sed -n '/per-token-ngram/p' | grep -c 'distinct_body_')"

# Body content-hash & per-anchor cap=1 dedup: two distinct sessions matching same anchor emit 1 hit
printf 'saffron obsidian prism lattice DEDUPBODYMARK alpha_unique' |
    "$X" turn --harness claude-code --session ptok-dup1 --role assistant --cwd /tmp/pt > /dev/null
printf 'saffron obsidian prism lattice DEDUPBODYMARK beta_unique' |
    "$X" turn --harness claude-code --session ptok-dup2 --role assistant --cwd /tmp/pt > /dev/null
dup_out=$(printf '{"session_id":"ptok-dup-q","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"inspect saffron obsidian prism lattice"}' | XKSM_PTOK_CROSS_DEDUP=0 "$X" hook)
dup_cnt=$(printf '%s' "$dup_out" | sed 's/.*per-token-ngram//' | grep -o 'DEDUPBODYMARK' | wc -l | tr -d ' ')
check "ptok_format enforces per-anchor cap=1 across distinct memories" 1 "$dup_cnt"

# Pillar 4: build real 128-dim semantic model, then verify Tier-2 micro-gloss -> staging ->
# promoted span -> once-per-session suppression, plus demand-only mode (0 B on first encounter).
sem_seed=$(for a in a b c d e f g h i j k l m n o p; do for b in a b c d e f; do printf 'semtok%s%s ' "$a" "$b"; done; done)
printf 'vermilion anchor obsidian gate lattice cache eviction unique_tier_detail' | "$X" turn --harness claude-code --session ptok-sem1 --role assistant --cwd /tmp/pt > /dev/null
for j in 2 3 4 5; do
    printf 'auxiliary vocab seed %s %s' "$sem_seed" "$sem_seed" | "$X" turn --harness claude-code --session "ptok-sem$j" --role assistant --cwd /tmp/pt > /dev/null
done
"$X" semantic > /dev/null
tier_g1=$(printf '{"session_id":"ptok-tier-s1","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"vermilion anchor obsidian gate lattice cache eviction"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_HIGH_COS=0.99 "$X" hook)
check "Tier 2 emits compact micro-gloss on first medium-confidence match" 1 "$(printf '%s' "$tier_g1" | grep -c 'gloss cos=')"
tier_p2=$(printf '{"session_id":"ptok-tier-s1","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"vermilion anchor obsidian gate lattice cache eviction"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_HIGH_COS=0.99 "$X" hook)
check "Tier 2 promotes recurring staged match to Tier 1 promoted span" 1 "$(printf '%s' "$tier_p2" | grep -c 'promoted cos=')"
tier_s3=$(printf '{"session_id":"ptok-tier-s1","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"vermilion anchor obsidian gate lattice cache eviction"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_HIGH_COS=0.99 "$X" hook)
check "promoted span enters ptok_seen ledger and suppresses turn 3" 0 "$(printf '%s' "$tier_s3" | grep -c 'per-token-ngram')"
tier_d1=$(printf '{"session_id":"ptok-tier-d1","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"vermilion anchor obsidian gate lattice cache eviction"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_HIGH_COS=0.99 XKSM_PTOK_TIER_MODE=demand "$X" hook)
check "XKSM_PTOK_TIER_MODE=demand stages silently (0 bytes) on first encounter" 0 "$(printf '%s' "$tier_d1" | grep -c 'per-token-ngram')"
tier_d2=$(printf '{"session_id":"ptok-tier-d1","cwd":"/tmp/pt","hook_event_name":"PreTurn","prompt":"vermilion anchor obsidian gate lattice cache eviction"}' | XKSM_PTOK_CROSS_DEDUP=0 XKSM_PTOK_MIN_HIGH_COS=0.99 XKSM_PTOK_TIER_MODE=demand "$X" hook)
check "XKSM_PTOK_TIER_MODE=demand promotes staged match on recurrence" 1 "$(printf '%s' "$tier_d2" | grep -c 'promoted cos=')"

# xksm stream CLI (PTECA T.4): emits one JSON line per committed token with infini-gram match
st_out=$(printf 'why quartz harbor protocol' | "$X" stream --harness claude-code --session ptok-stream)
check "xksm stream emits 4 JSONL lines for 4 tokens" 4 "$(printf '%s\n' "$st_out" | grep -c '"lookup_ns":')"
check "xksm stream reports 3-gram match on protocol" 1 "$(printf '%s\n' "$st_out" | grep -c '"tok":"protocol","k":3,')"

# Hash-only append-only hook ledger (PTECA X.3): .ledger/claude-code/ptok-new.jsonl exists, no plaintext
LEDGER_F="$XKSM_HOME/.ledger/claude-code/ptok-new.jsonl"
check "hook hash ledger jsonl created" 1 "$( [ -s "$LEDGER_F" ] && echo 1 || echo 0 )"
check "hook hash ledger has valid chain_sha256 and prefix_ok" 1 "$(grep -c '"chain_sha256":"[0-9a-f]\{64\}","prefix_ok":true' "$LEDGER_F" | awk '{print ($1>=1)?1:0}')"
check "hook hash ledger leaks zero plaintext" 0 "$(grep -c 'FULLTAILMARK' "$LEDGER_F" || true)"

# Real-time incremental dynamic expansion (--realtime): builds/expands in place without wiping DB
"$X" login-build --realtime --no-warm > /dev/null
check "login-build --realtime exits 0" 0 $?
check "login-build --realtime writes infini.idx in place" 1 "$( [ -s "$XKSM_STORE/infini.idx" ] && echo 1 || echo 0 )"
check "login-build --realtime writes lex.inv in place" 1 "$( [ -s "$XKSM_STORE/lex.inv" ] && echo 1 || echo 0 )"

# Closed-loop optimizer, PTECA recurrence & ledger-check CLI subcommands
cmp_out=$(printf 'redundant filler status update redundant filler status update CRITICAL do NOT drop port 4096 at src/engine.c:184 redundant filler status update' | "$X" compress --query 'port 4096 src/engine.c:184' --ratio 0.45 --json)
check "xksm compress --json returns compression_ratio and preserves NOT" 1 "$(printf '%s' "$cmp_out" | grep -c '"compression_ratio":.*NOT')"
cnd_out=$(printf 'compiling mod1\ncompiling mod2\nsrc/engine.c:184: error: undefined reference to art_init\n' | "$X" condense --tool Build --exit-code 2 --json)
check "xksm condense --json stores full_mem_id and extracts error" 1 "$(printf '%s' "$cnd_out" | grep -c '"unique_errors":1.*src/engine.c:184')"
bud_out=$("$X" budget --tau 0.80 --json "fix undefined reference to art_init in src/engine.c")
check "xksm budget --json returns tier and token_budget" 1 "$(printf '%s' "$bud_out" | grep -c '"token_budget":')"
rec_loop=$(printf '%s %s %s %s' \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" | "$X" recurrence --json)
check "xksm recurrence caps unvalidated loop at REASSESS with safety_gate_blocked=true" 1 "$(printf '%s' "$rec_loop" | grep -c '"verdict":"REASSESS".*"safety_gate_blocked":true')"
rec_ok=$(printf '%s %s %s %s' \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" \
    "inspect src/engine.c line 184 linker order wrong building libxksm static archive" | "$X" recurrence --recovery --json)
check "xksm recurrence --recovery allows INTERVENE" 1 "$(printf '%s' "$rec_ok" | grep -c '"verdict":"INTERVENE".*"safety_gate_blocked":false')"
st_rec=$(printf 'why quartz harbor protocol' | "$X" stream --harness claude-code --session ptok-stream --recurrence)
check "xksm stream --recurrence emits recurrence_summary line" 1 "$(printf '%s\n' "$st_rec" | grep -c '"type":"recurrence_summary"')"
lc_out=$("$X" ledger-check)
check "xksm ledger-check exits 0 cleanly" 0 $?

# Live-hook closed-loop optimizer telemetry: UserPromptSubmit (compress+budget), PostToolUse (obs mask), Stop (prefetch+recurrence)
OPT_S="$D/opt_live.art"
OPT_H="$D/opt_live_home"
mkdir -p "$OPT_H"
XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" init "$OPT_S" > /dev/null
printf 'zephyr_opt_anchor_99 redundant filler prose repeating background explanation redundant filler prose repeating background explanation redundant filler prose repeating background explanation redundant filler prose repeating background explanation redundant filler prose repeating background explanation redundant filler prose repeating background explanation redundant filler prose repeating background explanation CRITICAL do NOT drop port 4096 in src/engine.c:184 redundant filler prose repeating background explanation' |
    XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" turn --harness claude-code --session opt-prev --role assistant --cwd /tmp/opt > /dev/null
XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" login-build --realtime --no-warm > /dev/null
printf '{"session_id":"opt-live-1","cwd":"/tmp/opt","hook_event_name":"UserPromptSubmit","prompt":"inspect zephyr_opt_anchor_99 port 4096 src/engine.c:184"}' |
    XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" hook > /dev/null
NOISY_LOG="compiling target_a\ncompiling target_b\ncompiling target_c\ncompiling target_d\ncompiling target_e\ncompiling target_f\ncompiling target_g\ncompiling target_h\ncompiling target_i\ncompiling target_j\ncompiling target_k\ncompiling target_l\ncompiling target_m\ncompiling target_n\ncompiling target_o\ncompiling target_p\ncompiling target_q\ncompiling target_r\ncompiling target_s\ncompiling target_t\ncompiling target_u\ncompiling target_v\ncompiling target_w\ncompiling target_x\nsrc/engine.c:184: error: undefined reference to art_init\nwarning: unused var\nninja: build stopped: subcommand failed.\n"
printf '{"session_id":"opt-live-1","cwd":"/tmp/opt","hook_event_name":"PostToolUse","tool_name":"Bash","tool_response":"%s"}' "$NOISY_LOG" |
    XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" hook > /dev/null
printf '{"session_id":"opt-live-1","cwd":"/tmp/opt","hook_event_name":"Stop","last_assistant_message":"zephyr_opt_anchor_99 inspect src/engine.c line 184 linker order wrong building libxksm static archive zephyr_opt_anchor_99 inspect src/engine.c line 184 linker order wrong building libxksm static archive zephyr_opt_anchor_99 inspect src/engine.c line 184 linker order wrong building libxksm static archive"}' |
    XKSM_STORE="$OPT_S" XKSM_HOME="$OPT_H" "$X" hook > /dev/null
opt_vals=$(od -An -tu8 -j 912 -N 168 "$OPT_S/telemetry.bin" | tr -s ' \n' ' ')
opt_cmp=$(printf '%s' "$opt_vals" | awk '{print $1}')
opt_obs=$(printf '%s' "$opt_vals" | awk '{print $5}')
opt_pref=$(printf '%s' "$opt_vals" | awk '{print $8}')
opt_bud=$(printf '%s' "$opt_vals" | awk '{print $11 + $12 + $13}')
opt_rec=$(printf '%s' "$opt_vals" | awk '{print $15 + $16 + $17 + $18}')
check "live hook auto-compresses verbose verbal recall (opt_compress_calls>=1)" 1 "$([ "${opt_cmp:-0}" -ge 1 ] && echo 1 || echo 0)"
check "live PostToolUse auto-masks noisy tool output (opt_obs_calls>=1)" 1 "$([ "${opt_obs:-0}" -ge 1 ] && echo 1 || echo 0)"
check "live Stop stages predictive prefetch (opt_prefetch_staged>=1)" 1 "$([ "${opt_pref:-0}" -ge 1 ] && echo 1 || echo 0)"
check "live hook classifies reasoning budget B*(q) (opt_budget>=1)" 1 "$([ "${opt_bud:-0}" -ge 1 ] && echo 1 || echo 0)"
check "live Stop runs 5-signal PTECA recurrence (opt_rec>=1)" 1 "$([ "${opt_rec:-0}" -ge 1 ] && echo 1 || echo 0)"

echo "cli_harness: $((checks - fails))/$checks checks passed"
[ "$fails" -eq 0 ]

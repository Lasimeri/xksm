#!/bin/sh
# xksm-tui.sh: headless golden and regression test of xksm-tui (8-tab Artichoke control center).
# Builds the fixture store with the CLI, runs the key scripts in tests/tui and compares every
# screen (text + styled runs) byte for byte with tests/tui/golden (in UTF-8 and C locales plus
# 79x19 small screen), then runs targeted regression checks covering all 8 tabs, --dump-tab,
# 80x20 Help overlay borders, delete-last-row clamping, NO_COLOR=1, empty-store onboarding,
# Tab 2 explain overlay, Tab 4 lex.inv + artichoke bench, Tab 5 mirror + doctor, Tab 6 backup +
# CNSA 2.0 ML-KEM-1024 keygen, Tab 7 4-harness pause toggle, and Tab 8 live config.ini editor.
# usage: xksm-tui.sh XKSM_TUI XKSM_CLI SCRATCH_DIR   (UPDATE=1 rewrites the golden files)
set -u
abs() { case $1 in /*) echo "$1" ;; *) echo "$(pwd)/$1" ;; esac; }
T=$(abs "$1")
XKSM_CLI=$(abs "$2")
D=$(abs "$3")
G=$(cd "$(dirname "$0")/tui" && pwd)
ART_BIN=$(dirname "$XKSM_CLI")/artichoke
export XKSM_CLI TZ=UTC XKSM_HOME=root
[ -x "$ART_BIN" ] && export XKSM_ARTICHOKE="$ART_BIN"
# session files are written (into ./root of each run) so the integrity screens have files
unset XKSM_STORE NO_COLOR XKSM_MIRROR
mkdir -p "$D"
fails=0
run() { # run NAME LOCALE SIZE SCRIPT
    w=$D/$1
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg/xks-memory"
    printf 'recency_days = 0\n' > "$w/xdg/xks-memory/config.ini"
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=$2 XKSM_STORE=fixture.xksm "$T" --script "$G/$4" --snapshot snap --size "$3" fixture.xksm > /dev/null) ||
        { echo "FAIL: $1: the run itself failed"; fails=$((fails + 1)); return; }
}
run utf8 C.UTF-8 200x50 golden.script
run c C 200x50 golden.script
run small C.UTF-8 79x19 small.script
if [ "${UPDATE-}" = 1 ] && [ "$fails" = 0 ]; then
    find "$G/golden" -name '*.txt' -type f -delete
    cp "$D"/utf8/snap/*.txt "$D"/small/snap/*.txt "$G/golden/"
    echo "xksm-tui: golden files rewritten ($(ls "$G/golden" | wc -l | tr -d ' '))"
    exit 0
fi
n=0
for f in "$G"/golden/*.txt; do
    b=$(basename "$f")
    for r in utf8 c small; do
        [ -f "$D/$r/snap/$b" ] || continue
        n=$((n + 1))
        if ! cmp -s "$f" "$D/$r/snap/$b"; then
            fails=$((fails + 1))
            echo "FAIL: $r/$b differs from the golden file:"
            diff "$f" "$D/$r/snap/$b" | head -n 20
        fi
    done
done
want=$(($(ls "$G"/golden/*.txt | wc -l) * 2 - 1))
[ "$n" = "$want" ] || { echo "FAIL: $n screens compared, expected $want"; fails=$((fails + 1)); }

# ---- regression checks (v0.5.0 8-tab control center) --------------------------------------
reg_ok=0
reg_total=0

check_reg() { # check_reg NAME
    reg_total=$((reg_total + 1))
    if "$@"; then
        reg_ok=$((reg_ok + 1))
    else
        echo "FAIL: regression $1"
        fails=$((fails + 1))
    fi
}

# 1. 80x20 Help overlay fits inside borders + 8-tab header does not clip right border
reg_help_80x20() {
    w=$D/reg_help80
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" << 'EOF'
Snap:header
?
Snap:help
Esc
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 80x20 fixture.xksm > /dev/null) || return 1
    grep -q '6 Backup' "$w/snap/header.txt" || return 1
    grep -q '8 Config' "$w/snap/header.txt" || return 1
    # row 2 of header box must end with right border '│' (not clipped by separator)
    sed -n '2p' "$w/snap/header.txt" | grep -q '│$' || return 1
    # help overlay at 80x20 must keep bottom box corner intact on line 19 (0-based row 18)
    sed -n '19p' "$w/snap/help.txt" | grep -q '└.*┘' || return 1
    grep -q 'Config' "$w/snap/help.txt" || return 1
}

# 2. Delete-last-row clamping (no OOB panic after deleting last item in turns/search/memories)
reg_delete_last() {
    w=$D/reg_dellast
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" << 'EOF'
3
Enter
End
d
y
Down
Enter
Esc
Snap:after-del
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 120x30 fixture.xksm > /dev/null) || return 1
    grep -q 'deleted' "$w/snap/after-del.txt" || return 1
}

# 3. NO_COLOR=1 clean run across tabs 4..8
reg_no_color() {
    w=$D/reg_nocolor
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    printf '4\nSnap:engine\n5\nSnap:store\n6\nSnap:backup\n7\nSnap:harnesses\n8\nSnap:config\n' > "$w/s.script"
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        NO_COLOR=1 LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 120x30 fixture.xksm > /dev/null) || return 1
    grep -q 'artichoke-v1' "$w/snap/engine.txt" || return 1
    grep -q 'SIMD ' "$w/snap/store.txt" || return 1
    grep -q 'Backup & Encrypt' "$w/snap/backup.txt" || return 1
    grep -q 'claude-code' "$w/snap/harnesses.txt" || return 1
    grep -q 'turn_recall_min' "$w/snap/config.txt" || return 1
}

# 4. Empty-store onboarding box
reg_empty_onboarding() {
    w=$D/reg_empty
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    printf 'Snap:empty\n' > "$w/s.script"
    (cd "$w" && "$XKSM_CLI" init empty.xksm > /dev/null &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=empty.xksm "$T" --script s.script --snapshot snap --size 100x26 empty.xksm > /dev/null) || return 1
    grep -q 'Welcome to XKS-Memory (0 memories stored)' "$w/snap/empty.txt" || return 1
    grep -q 'xksm backup --github' "$w/snap/empty.txt" || return 1
}

# 5. Tab 6 Backup: local live-safe backup (B) + verify backup (V) + ML-KEM-1024 keygen (k) + encrypted backup (b)
reg_backup_tab() {
    w=$D/reg_backup
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" << 'EOF'
6
B
Snap:after-backup
V
Snap:after-verify
k
Esc
Snap:after-keygen
b
Esc
Snap:after-enc
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 140x32 fixture.xksm > /dev/null) || return 1
    grep -q 'backup written to ' "$w/snap/after-backup.txt" || return 1
    grep -q 'agents-.*\.xksm' "$w/snap/after-backup.txt" || return 1
    grep -q 'backup verified ' "$w/snap/after-verify.txt" || return 1
    grep -q 'Page 1: Backup & Encrypt' "$w/snap/after-verify.txt" || return 1
    [ -f "$w/xdg/xks-memory/pq.pub" ] || return 1
    [ -f "$w/xdg/xks-memory/pq.key" ] || return 1
    grep -q 'PQ keypair: READY' "$w/snap/after-keygen.txt" || return 1
    grep -q 'CNSA2-ENC' "$w/snap/after-enc.txt" || return 1
}

# 6. --dump-tab supports all 9 unified tabs (including aliases hooks, inspect, dti, opt, recurrence, flow)
reg_dump_tab() {
    w=$D/reg_dumptab
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/xdg"
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        printf 'lattice cache eviction\n' | XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        XKSM_STORE=fixture.art "$XKSM_CLI" context --harness agy --session sess-dti-1 --cwd /tmp/placeholder-project --cross-harness all > /dev/null) || return 1
    for tab in sessions recall search memories engine embedding store backup harnesses config hooks inspect dti opt recurrence flow; do
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
            LC_ALL=C.UTF-8 "$T" --dump-tab "$tab" --size 120x28 "$w/fixture.art" > "$w/dump-$tab.txt" || return 1
        grep -q '1 Sess' "$w/dump-$tab.txt" || return 1
        grep -q '4 Engine' "$w/dump-$tab.txt" || return 1
        grep -q '9 Inspect' "$w/dump-$tab.txt" || return 1
    done
    grep -q 'L3 Hot Q4' "$w/dump-engine.txt" || return 1
    grep -q 'L3 Hot Q4' "$w/dump-embedding.txt" || return 1
    grep -q 'Query' "$w/dump-recall.txt" || return 1
    grep -q 'Query' "$w/dump-search.txt" || return 1
    grep -q 'config.ini Fields (19 parameters)' "$w/dump-config.txt" || return 1
    if grep -q 'max_per_session' "$w/dump-config.txt"; then return 1; fi
    grep -q 'Live Hook Monitor' "$w/dump-hooks.txt" || return 1
    grep -q 'LIVE TOKEN & CONTEXT AUGMENTATION STREAM' "$w/dump-inspect.txt" || return 1
    grep -q 'agy' "$w/dump-inspect.txt" || return 1
    grep -q 'Hook Context' "$w/dump-inspect.txt" || return 1
    if grep -q 'Augmented: 0/' "$w/dump-inspect.txt"; then return 1; fi
    if LC_ALL=C grep -q "$(printf '\357\277\275')" "$w/dump-inspect.txt"; then return 1; fi
    grep -q 'LIVE TOKEN & CONTEXT AUGMENTATION STREAM' "$w/dump-dti.txt" || return 1
    grep -q 'PTECA OBSERVABLE OUTPUT-STREAM RECURRENCE' "$w/dump-opt.txt" || return 1
    grep -q 'SAFETY GATE:' "$w/dump-recurrence.txt" || return 1
    grep -q 'BEFORE AUGMENTATION' "$w/dump-flow.txt" || return 1
    grep -q 'lattice' "$w/dump-flow.txt" || return 1
}

# 7. Tab 2 explain overlay + Tab 4 lex.inv rebuild & artichoke bench + Tab 5 mirror & doctor
reg_explain_engine_store() {
    w=$D/reg_ops
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" << 'EOF'
2
/
Text:lattice cache eviction
Enter
E
Snap:explain
Esc
4
L
Snap:after-lex
T
Snap:bench
Esc
5
W
Snap:after-mirror
D
Snap:doctor
Esc
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.art "$T" --script s.script --snapshot snap --size 140x32 fixture.art > /dev/null) || return 1
    grep -q 'DECISION' "$w/snap/explain.txt" || return 1
    grep -q 'rebuilt BM25 lex.inv' "$w/snap/after-lex.txt" || return 1
    grep -q 'artichoke bench' "$w/snap/bench.txt" || return 1
    grep -q 'mirror rebuilt' "$w/snap/after-mirror.txt" || return 1
    grep -q 'doctor summary' "$w/snap/doctor.txt" || return 1
}

# 8. Tab 7 Harnesses pause toggle + Tab 8 Config interactive edit & atomic save
reg_harnesses_and_config() {
    w=$D/reg_hc
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" << 'EOF'
7
p
Snap:paused
p
Snap:resumed
8
Right
Right
a
s
Snap:saved
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.art "$T" --script s.script --snapshot snap --size 140x32 fixture.art > /dev/null) || return 1
    grep -q 'PAUSED' "$w/snap/paused.txt" || return 1
    grep -q 'ACTIVE' "$w/snap/resumed.txt" || return 1
    [ -f "$w/xdg/xks-memory/config.ini" ] || return 1
    grep -q '^turn_recall_min = 3$' "$w/xdg/xks-memory/config.ini" || return 1
    grep -q '\[SAVED\]' "$w/snap/saved.txt" || return 1
}

# 9. Unified Tab 4 (4 Eng+Hook): L3 8MiB / RAM 256MiB / Recall dedup / Multi-Order F16 N-Grams / Live Hook Monitor & Payload Inspector
reg_engine_and_hooks_tab() {
    w=$D/reg_eh
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/eh.script" <<'EOF'
4
Snap:overview
Enter
Snap:payload
Left
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        printf 'lattice cache eviction\n' | XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        XKSM_STORE=fixture.art "$XKSM_CLI" context --harness agy --session sess-live-1 > /dev/null &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.art "$T" --script eh.script --snapshot snap --size 160x36 fixture.art > /dev/null &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.art "$T" --dump-tab hooks --size 160x36 fixture.art > "$w/dump-hooks-alias.txt") || return 1
    grep -q 'L3 Hot Q4' "$w/snap/overview.txt" || return 1
    grep -q 'Host RAM Buf' "$w/snap/overview.txt" || return 1
    grep -q 'Recall dedup' "$w/snap/overview.txt" || return 1
    grep -q 'F16 Char NG' "$w/snap/overview.txt" || return 1
    grep -q 'N-Gram 2/3/4' "$w/snap/overview.txt" || return 1
    grep -q 'Infini N->M' "$w/snap/overview.txt" || return 1
    grep -q 'Per-Tok Embed' "$w/snap/overview.txt" || return 1
    grep -q 'PTECA Hits' "$w/snap/overview.txt" || return 1
    grep -q 'Q4+Bin KV DB' "$w/snap/overview.txt" || return 1
    grep -q 'Scan Tput' "$w/snap/overview.txt" || return 1
    grep -q 'I/O Data Rate' "$w/snap/overview.txt" || return 1
    grep -q 'Recall Stats' "$w/snap/overview.txt" || return 1
    grep -q 'Live Hook Monitor' "$w/snap/overview.txt" || return 1
    grep -q 'agy' "$w/snap/overview.txt" || return 1
    grep -q 'Hook Payload #' "$w/snap/payload.txt" || return 1
    grep -q 'Per-Tok Emb: INJ' "$w/snap/payload.txt" || return 1
    grep -q 'KV-Delta Skips:' "$w/snap/payload.txt" || return 1
    grep -q 'lattice cache eviction' "$w/snap/payload.txt" || return 1
    grep -q 'Live Hook Monitor' "$w/dump-hooks-alias.txt" || return 1
}

# 9b. Tab 4 hook monitor follows the newest hook on row 0; a hook selected below row 0 stays put
reg_hooks_follow_newest() {
    w=$D/reg_hf
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/hf.script" <<'EOF'
4
Snap:one
Exec:printf 'two quartz hook\n' | "$XKSM_CLI" context --harness agy --session sess-follow-2 > /dev/null
Sync
Snap:followed
Down
Exec:printf 'three quartz hook\n' | "$XKSM_CLI" context --harness agy --session sess-follow-3 > /dev/null
Sync
Snap:pinned
EOF
    env_run() { XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" XKSM_STORE=fixture.art "$@"; }
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        printf 'one quartz hook\n' | env_run "$XKSM_CLI" context --harness agy --session sess-follow-1 > /dev/null &&
        XKSM_CLI="$XKSM_CLI" LC_ALL=C.UTF-8 env_run "$T" --script hf.script --snapshot snap --size 160x36 fixture.art > /dev/null) || return 1
    sel() { grep -E '> #[0-9]+ ' "$w/snap/$1.txt"; }
    [ "$(sel one | wc -l)" = 1 ] || return 1
    sel one | grep -q 'one quartz' || return 1
    sel followed | grep -q 'two quartz' || return 1
    sel pinned | grep -q 'one quartz' || return 1
    grep -q 'three quartz' "$w/snap/pinned.txt" || return 1
}

# 10. Tab 6 paired [1] Backup & Encrypt <-> [2] Decrypt & Import sub-pages
reg_backup_paired_pages() {
    w=$D/reg_bp
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap" "$w/xdg"
    cat > "$w/s.script" <<'EOF'
6
Snap:page1
Right
Snap:page2
Left
Snap:back1
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.art &&
        XDG_CONFIG_HOME="$w/xdg" XKSM_CONFIG="$w/xdg/xks-memory/config.ini" \
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.art "$T" --script s.script --snapshot snap --size 140x32 fixture.art > /dev/null) || return 1
    grep -q 'Page 1: Backup & Encrypt' "$w/snap/page1.txt" || return 1
    grep -q 'Page 2: Decrypt & Import' "$w/snap/page2.txt" || return 1
    grep -q 'Decrypt (.enc):' "$w/snap/page2.txt" || return 1
    grep -q 'Page 1: Backup & Encrypt' "$w/snap/back1.txt" || return 1
}

check_reg reg_help_80x20
check_reg reg_delete_last
check_reg reg_no_color
check_reg reg_empty_onboarding
check_reg reg_backup_tab
check_reg reg_dump_tab
check_reg reg_explain_engine_store
check_reg reg_harnesses_and_config
check_reg reg_engine_and_hooks_tab
check_reg reg_hooks_follow_newest
check_reg reg_backup_paired_pages

echo "xksm-tui: $((n - fails + reg_total - reg_ok))/$n golden screens + $reg_ok/$reg_total regressions passed"
[ "$fails" = 0 ]

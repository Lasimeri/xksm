#!/bin/sh
# install.sh: build XKS-Memory from source, test it, and install it as its own application,
# separate from this repository. Works from a fresh clone; nothing pre-compiled is used.
# Memories live in ~/XKS-memories ($XKSM_HOME): .index/agents.art (Artichoke store) and one
# folder per session with a file per turn; never in the repository or the install prefix.
#   tools/install.sh [OPTIONS]
#     --prefix DIR   install prefix (default ~/.local): DIR/bin/xksm, DIR/bin/xksm-tui, ...
#     --no-claude    do not register the Claude Code plugin
#     --no-agy       do not install the AGY plugin (~/.gemini/config/plugins/xks-memory)
#     --no-omp       do not wire the omp extension and MCP server (~/.omp/)
#     --no-codex     do not install Codex hooks (~/.codex/hooks.json) and MCP server
#     --no-cursor    do not install the Cursor integration files
#     --no-test      skip the test suite and build only xksm (and xksm-tui if enabled)
#     --port FILE    record a semantic port (tools/port_build output) in the store
#     --backfill     import the existing Claude Code (and AGY if present) transcripts
#     --check        only check the build requirements and exit
#     --uninstall    remove installed binaries, headers, libs, and plugin links (never touches memories)
set -eu
prefix="$HOME/.local"
claude_reg=1
agy_reg=1
omp_reg=1
codex_reg=1
cursor_reg=1
run_tests=1
port=""
backfill=0
check_only=0
uninstall=0

need_val() {
    if [ "$1" -lt 2 ] || [ -z "${2-}" ]; then
        echo "install.sh: $3 requires a value (see --help)" >&2
        exit 2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
    --prefix) need_val $# "${2-}" "$1"; prefix=$2; shift 2 ;;
    --no-claude) claude_reg=0; shift ;;
    --no-agy) agy_reg=0; shift ;;
    --no-omp) omp_reg=0; shift ;;
    --no-codex) codex_reg=0; shift ;;
    --no-cursor) cursor_reg=0; shift ;;
    --no-test) run_tests=0; shift ;;
    --port) need_val $# "${2-}" "$1"; port=$2; shift 2 ;;
    --backfill) backfill=1; shift ;;
    --check) check_only=1; shift ;;
    --uninstall) uninstall=1; shift ;;
    -h | --help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

have() { command -v "$1" > /dev/null 2>&1; }
root="${XKSM_HOME:-$HOME/XKS-memories}"

# ---- uninstall (never touches memories in $root) ------------------------------------------
if [ "$uninstall" = 1 ]; then
    echo "== uninstall XKS-Memory from $prefix"
    rm -f "$prefix/bin/xksm" "$prefix/bin/xksm-tui" "$prefix/bin/artichoke" "$prefix/lib/libxksm.a" "$prefix/include/xksm.h"
    rm -rf "$prefix/share/xks-memory" "$prefix/share/doc/xks_memory"
    if [ "$agy_reg" = 1 ] && [ -e "$HOME/.gemini/config/plugins/xks-memory" ]; then
        rm -rf "$HOME/.gemini/config/plugins/xks-memory"
        echo "removed AGY plugin: $HOME/.gemini/config/plugins/xks-memory"
    fi
    if [ "$omp_reg" = 1 ]; then
        for ad in "$HOME/.omp/agent" "$HOME"/.omp/profiles/*/agent; do
            [ -d "$ad" ] || continue
            if [ -L "$ad/hooks/pre/xks-memory.ts" ] || [ -f "$ad/hooks/pre/xks-memory.ts" ]; then
                rm -f "$ad/hooks/pre/xks-memory.ts"
                echo "removed omp hook: $ad/hooks/pre/xks-memory.ts"
            fi
            if [ -f "$ad/mcp.json" ]; then
                if have jq; then
                    tmp_mcp="$ad/mcp.json.xksm-rm.$$"
                    if jq 'del(.mcpServers["xks-memory"])' "$ad/mcp.json" > "$tmp_mcp" 2>/dev/null; then
                        mv "$tmp_mcp" "$ad/mcp.json"
                    else
                        rm -f "$tmp_mcp"
                    fi
                elif have node; then
                    node -e '
                        const fs = require("fs");
                        const p = process.argv[1];
                        const d = JSON.parse(fs.readFileSync(p, "utf8"));
                        if (d && d.mcpServers && Object.prototype.hasOwnProperty.call(d.mcpServers, "xks-memory")) {
                            delete d.mcpServers["xks-memory"];
                            fs.writeFileSync(p + ".tmp", JSON.stringify(d, null, 2) + "\n");
                            fs.renameSync(p + ".tmp", p);
                        }
                    ' "$ad/mcp.json" 2>/dev/null || true
                fi
            fi
        done
    fi
    if [ "$codex_reg" = 1 ] && have codex; then
        codex mcp remove xks-memory > /dev/null 2>&1 || true
    fi
    if [ "$claude_reg" = 1 ] && have claude; then
        claude plugin uninstall xks-memory@xks-memory 2>&1 || true
    fi
    echo "== uninstall complete; memories preserved untouched in $root"
    exit 0
fi

src=$(cd "$(dirname "$0")/.." && pwd)
build="$src/build-install"
probe=""
cleanup() {
    [ -n "${probe-}" ] && [ -d "$probe" ] && rm -rf "$probe"
}
trap cleanup EXIT INT TERM

# ---- requirements -------------------------------------------------------------------------
missing=""
cc=""
for c in "${CC-}" cc gcc clang; do
    if [ -n "$c" ] && have "$c"; then cc=$c; break; fi
done
[ -n "$cc" ] || missing="$missing c-compiler"
have cmake || missing="$missing cmake"
if have cmake; then
    v=$(cmake --version | sed -n 's/^cmake version \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
    set -- $v
    if [ "${1:-0}" -lt 3 ] || { [ "${1:-0}" -eq 3 ] && [ "${2:-0}" -lt 20 ]; }; then
        echo "cmake $1.$2 is too old: 3.20 or newer is needed" >&2
        missing="$missing cmake>=3.20"
    fi
fi

# Runtime xksm is 100% zero-SQLite (Artichoke engine). SQLite headers are optional and only
# enable building the standalone `artichoke` SQL-to-Artichoke migration CLI.
sqlite_ok=0
sv="absent (optional, migration CLI skipped)"
probe=$(mktemp -d "${TMPDIR:-/tmp}/xksm-probe.XXXXXX")
if [ -n "$cc" ]; then
    cat > "$probe/p.c" << 'EOF'
#include <sqlite3.h>
#include <stdio.h>
int main(void) { printf("%s\n", sqlite3_libversion()); return 0; }
EOF
    pkg_cflags=""
    pkg_libs="-lsqlite3"
    if have pkg-config && pkg-config --exists sqlite3 2>/dev/null; then
        pkg_cflags=$(pkg-config --cflags sqlite3 2>/dev/null || true)
        pkg_libs=$(pkg-config --libs sqlite3 2>/dev/null || echo "-lsqlite3")
    fi
    # shellcheck disable=SC2086
    if "$cc" ${CFLAGS-} $pkg_cflags -o "$probe/p" "$probe/p.c" ${LDFLAGS-} $pkg_libs > /dev/null 2>&1; then
        if sv=$("$probe/p"); then
            sqlite_ok=1
        fi
    fi
fi

# Cargo MSRV >= 1.75 check: gracefully disable xksm-tui if missing or too old
build_tui=0
cargo_desc=""
if have cargo; then
    cv=$(cargo --version | sed -n 's/^cargo \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
    set -- $cv
    cmaj=${1:-0}
    cmin=${2:-0}
    if [ "$cmaj" -gt 1 ] || { [ "$cmaj" -eq 1 ] && [ "$cmin" -ge 75 ]; }; then
        build_tui=1
        cargo_desc=", $(cargo --version)"
    else
        echo "note: $(cargo --version) is older than MSRV 1.75: building without xksm-tui (-DXKSM_TUI=OFF)"
        echo "      (install Rust >= 1.75 via rustup or your distro to enable xksm-tui)"
    fi
else
    echo "note: cargo not found: the terminal interface xksm-tui will not be built (-DXKSM_TUI=OFF)"
fi

have ninja || echo "note: ninja not found: using the default CMake generator"
if [ -n "$missing" ]; then
    echo "missing:$missing" >&2
    id=$( (. /etc/os-release 2> /dev/null && echo "${ID:-} ${ID_LIKE:-}") || true)
    case " $id " in
    *" arch "* | *" cachyos "* | *" manjaro "*) echo "install with: sudo pacman -S --needed base-devel cmake ninja rust" >&2 ;;
    *" debian "* | *" ubuntu "*) echo "install with: sudo apt install build-essential cmake ninja-build cargo" >&2 ;;
    *" fedora "* | *" rhel "*) echo "install with: sudo dnf install gcc cmake ninja-build cargo" >&2 ;;
    *) echo "install a C compiler, CMake >= 3.20, and optionally ninja, sqlite3-dev (for migration CLI), and cargo (>= 1.75)" >&2 ;;
    esac
    exit 1
fi
echo "== requirements: $cc, $(cmake --version | head -n 1), Artichoke zero-SQLite (optional SQLite port: $sv)$cargo_desc"
[ "$check_only" = 1 ] && exit 0

# ---- build, test, install -------------------------------------------------------------------
gen=""
want_gen="Unix Makefiles"
if have ninja; then
    gen="-G Ninja"
    want_gen="Ninja"
fi
want_tui="OFF"
[ "$build_tui" = 1 ] && want_tui="ON"

# invalidate stale CMake/Ninja cache when generator, XKSM_TUI, or source path changed
if [ -f "$build/CMakeCache.txt" ]; then
    cached_gen=$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$build/CMakeCache.txt" | head -n 1)
    cached_tui=$(sed -n 's/^XKSM_TUI:BOOL=//p' "$build/CMakeCache.txt" | head -n 1)
    cached_src=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$build/CMakeCache.txt" | head -n 1)
    if [ "$cached_gen" != "$want_gen" ] || [ "$cached_tui" != "$want_tui" ] || [ "$cached_src" != "$src" ]; then
        echo "== clearing stale CMake cache in $build (generator=$want_gen, XKSM_TUI=$want_tui)"
        rm -rf "$build/CMakeCache.txt" "$build/CMakeFiles" "$build/build.ninja" "$build/rules.ninja"
    fi
fi

echo "== build ($build, Release, XKSM_TUI=$want_tui)"
# shellcheck disable=SC2086
cmake -S "$src" -B "$build" $gen -DCMAKE_BUILD_TYPE=Release -DXKSM_TUI="$want_tui" > /dev/null
if [ "$run_tests" = 1 ]; then
    cmake --build "$build" --parallel
    echo "== test"
    if ! ctest --test-dir "$build" --output-on-failure > "$build/test.log" 2>&1; then
        tail -n 40 "$build/test.log" >&2
        echo "tests failed: nothing installed (full log: $build/test.log)" >&2
        exit 1
    fi
    tail -n 3 "$build/test.log" | sed -n 1p
else
    if [ "$build_tui" = 1 ]; then
        cmake --build "$build" --parallel --target xksm_cli artichoke_cli xksm xksm_tui
    else
        cmake --build "$build" --parallel --target xksm_cli artichoke_cli xksm
    fi
fi

echo "== install to $prefix"
cmake --install "$build" --prefix "$prefix" > /dev/null
bin="$prefix/bin/xksm"
"$bin" version
[ -x "$prefix/bin/artichoke" ] && echo "artichoke migration CLI installed: $prefix/bin/artichoke"
[ -x "$prefix/bin/xksm-tui" ] && echo "xksm-tui installed: $prefix/bin/xksm-tui"

# ---- Auto-core scaling configuration (scales up to 64 cores / 128 threads) ----------------
ncpu=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
[ "$ncpu" -lt 1 ] 2>/dev/null && ncpu=4
[ "$ncpu" -gt 128 ] 2>/dev/null && ncpu=128
embed_th="$ncpu"
if [ "$ncpu" -ge 4 ]; then
    recall_th=$((ncpu / 2))
else
    recall_th="$ncpu"
fi
[ "$recall_th" -lt 1 ] && recall_th=1
[ "$recall_th" -gt 64 ] && recall_th=64
cfg_dir="${XDG_CONFIG_HOME:-$HOME/.config}/xks-memory"
cfg_file="$cfg_dir/config.ini"
mkdir -p "$cfg_dir" && chmod 700 "$cfg_dir"
if [ ! -f "$cfg_file" ]; then
    cat > "$cfg_file" << CFGEOF
# XKS-Memory configuration (auto-scaled by install.sh for $ncpu logical CPUs)
turn_recall_min = 1
turn_recall_max = 8
turn_recall_k = 0
cache_mb = 256
l3_buffer_mb = 8
ngram_residency = disk
turn_recall_budget = 4096
turn_recall_floor = 0.0500
turn_recall_cooldown = 0
mmr_max_cos = 0.95
recency_days = 30.0
cross_harness = off
recall_code = 1
threads = $recall_th
embed_threads = $embed_th
cache_percent = 25
auto_rebuild_threshold = 250
github_repo =
backup_schedule = off
CFGEOF
    chmod 600 "$cfg_file"
    echo "== auto-core scaling configured: $cfg_file ($ncpu CPUs -> threads=$recall_th, embed_threads=$embed_th, recall_code=1)"
else
    echo "== existing config preserved: $cfg_file (edit anytime via xksm-tui Tab 8)"
fi

# ensure Codex integration files are installed in $prefix/share/xks-memory/codex/
if [ "$codex_reg" = 1 ] && [ -d "$src/integrations/codex" ]; then
    mkdir -p "$prefix/share/xks-memory/codex/scripts"
    cp -f "$src/integrations/codex/hooks.json" "$prefix/share/xks-memory/codex/hooks.json"
    cp -f "$src/integrations/codex/README.md" "$prefix/share/xks-memory/codex/README.md"
    cp -f "$src/integrations/codex/scripts/xksm-codex-hook" "$prefix/share/xks-memory/codex/scripts/xksm-codex-hook"
    cp -f "$src/integrations/codex/scripts/xksm-codex-mcp" "$prefix/share/xks-memory/codex/scripts/xksm-codex-mcp"
    chmod +x "$prefix/share/xks-memory/codex/scripts/xksm-codex-hook" "$prefix/share/xks-memory/codex/scripts/xksm-codex-mcp"
fi

# ensure Cursor integration files are installed in $prefix/share/xks-memory/cursor/
if [ "$cursor_reg" = 1 ] && [ -d "$src/integrations/cursor" ]; then
    mkdir -p "$prefix/share/xks-memory/cursor/scripts"
    cp -f "$src/integrations/cursor/hooks.json" "$prefix/share/xks-memory/cursor/hooks.json"
    cp -f "$src/integrations/cursor/README.md" "$prefix/share/xks-memory/cursor/README.md"
    cp -f "$src/integrations/cursor/scripts/xksm-cursor-hook" "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook"
    chmod +x "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook"
fi

# stamp the installed $prefix/bin/xksm path into wrapper scripts so non-default --prefix works off PATH
esc_sed() { printf '%s' "$1" | sed 's/[&|\\]/\\&/g'; }
bin_esc=$(esc_sed "$bin")
stamp_script() {
    f=$1
    [ -f "$f" ] || return 0
    tmp="$f.stamp.$$"
    sed "s|^STAMPED_XKSM_BIN=\"\"$|STAMPED_XKSM_BIN=\"$bin_esc\"|; s|^const STAMPED_XKSM_BIN = \"\";$|const STAMPED_XKSM_BIN = \"$bin_esc\";|" "$f" > "$tmp"
    mv "$tmp" "$f"
    case "$f" in
    *.ts) ;;
    *) chmod +x "$f" ;;
    esac
}
stamp_script "$prefix/share/xks-memory/claude-code/plugin/scripts/xksm-hook"
stamp_script "$prefix/share/xks-memory/claude-code/plugin/scripts/xksm-run"
stamp_script "$prefix/share/xks-memory/agy/scripts/xksm-agy-hook"
stamp_script "$prefix/share/xks-memory/agy/scripts/xksm-agy-mcp"
stamp_script "$prefix/share/xks-memory/codex/scripts/xksm-codex-hook"
stamp_script "$prefix/share/xks-memory/codex/scripts/xksm-codex-mcp"
stamp_script "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook"
stamp_script "$prefix/share/xks-memory/omp/xks-memory.ts"
if [ -f "$prefix/share/xks-memory/codex/hooks.json" ]; then
    cdx_hook_esc=$(esc_sed "$prefix/share/xks-memory/codex/scripts/xksm-codex-hook")
    tmp_cdx="$prefix/share/xks-memory/codex/hooks.json.stamp.$$"
    sed "s|~/.local/share/xks-memory/codex/scripts/xksm-codex-hook|$cdx_hook_esc|g" \
        "$prefix/share/xks-memory/codex/hooks.json" > "$tmp_cdx"
    mv "$tmp_cdx" "$prefix/share/xks-memory/codex/hooks.json"
fi
if [ -f "$prefix/share/xks-memory/cursor/hooks.json" ]; then
    cur_hook_esc=$(esc_sed "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook")
    tmp_ch="$prefix/share/xks-memory/cursor/hooks.json.stamp.$$"
    sed "s|~/.local/share/xks-memory/cursor/scripts/xksm-cursor-hook|$cur_hook_esc|g" \
        "$prefix/share/xks-memory/cursor/hooks.json" > "$tmp_ch"
    mv "$tmp_ch" "$prefix/share/xks-memory/cursor/hooks.json"
fi

# ---- memory root & pre-0.2 migration ------------------------------------------------------
mkdir -p "$root/.index" && chmod 700 "$root" "$root/.index"
old="${XDG_DATA_HOME:-$HOME/.local/share}/xksm"
if [ -f "$old/agents.xksm" ] && [ ! -e "$root/.index/agents.xksm" ]; then
    echo "== move the memories from $old to $root/.index"
    for f in "$old"/agents.xksm*; do
        [ -e "$f" ] || continue
        dst="$root/.index/$(basename "$f")"
        [ ! -e "$dst" ] && mv "$f" "$dst"
    done
    chmod 600 "$root/.index"/agents.xksm* 2>/dev/null || true
    "$bin" mirror
fi
if [ -f "$root/.index/agents.xksm" ] && [ ! -d "$root/.index/agents.art" ] && [ -x "$prefix/bin/artichoke" ]; then
    echo "note: legacy SQLite store detected at $root/.index/agents.xksm"
    echo "      port it losslessly to Artichoke with:"
    echo "        artichoke port $root/.index/agents.xksm $root/.index/agents.art"
    echo "        artichoke verify-parity $root/.index/agents.xksm $root/.index/agents.art"
fi
if [ -n "$port" ]; then
    echo "== record port $port"
    store="$root/.index/agents.art"
    "$bin" init "$store" > /dev/null
    "$bin" port "$store" "$port"
fi

# ---- Claude Code plugin -------------------------------------------------------------------
if [ "$claude_reg" = 1 ] && have claude; then
    echo "== register and refresh the Claude Code plugin"
    out_file="$probe/claude.out"
    claude plugin marketplace add "$prefix/share/xks-memory/claude-code" > "$out_file" 2>&1 || true
    claude plugin marketplace update xks-memory > "$out_file" 2>&1 || true
    # Always refresh installed cache so plugin.json/hooks/scripts match the newly installed version
    claude plugin uninstall xks-memory@xks-memory > "$out_file" 2>&1 || true
    if ! claude plugin install xks-memory@xks-memory > "$out_file" 2>&1; then
        if ! claude plugin update xks-memory@xks-memory > "$out_file" 2>&1; then
            echo "warning: Claude Code plugin install/update reported an error:" >&2
            cat "$out_file" >&2
        fi
    fi
elif [ "$claude_reg" = 1 ]; then
    echo "claude CLI not found: register later with"
    echo "  claude plugin marketplace add $prefix/share/xks-memory/claude-code"
    echo "  claude plugin install xks-memory@xks-memory"
fi

# ---- AGY plugin (atomic staged install + strict validation) -------------------------------
if [ "$agy_reg" = 1 ] && { have agy || [ -d "$HOME/.gemini/config" ]; }; then
    echo "== install the AGY plugin (~/.gemini/config/plugins/xks-memory)"
    agy_parent="$HOME/.gemini/config/plugins"
    agy_dst="$agy_parent/xks-memory"
    agy_stage="$agy_parent/.xks-memory.staging.$$"
    agy_old="$agy_parent/.xks-memory.old.$$"
    mkdir -p "$agy_parent"
    rm -rf "$agy_stage" "$agy_old"
    cp -a "$prefix/share/xks-memory/agy" "$agy_stage"
    chmod +x "$agy_stage/scripts/xksm-agy-hook" "$agy_stage/scripts/xksm-agy-mcp"
    if have agy; then
        if ! agy plugin validate "$agy_stage" --strict > /dev/null; then
            echo "error: staged AGY plugin failed strict validation; leaving existing install untouched" >&2
            rm -rf "$agy_stage"
            exit 1
        fi
    fi
    if [ -e "$agy_dst" ]; then
        mv "$agy_dst" "$agy_old"
    fi
    if mv "$agy_stage" "$agy_dst"; then
        rm -rf "$agy_old"
    else
        [ -e "$agy_old" ] && mv "$agy_old" "$agy_dst"
        rm -rf "$agy_stage"
        echo "error: failed to swap AGY plugin into $agy_dst" >&2
        exit 1
    fi
fi

# ---- omp wiring (non-clobbering JSON merge into mcp.json + hook symlinks) -----------------
merge_omp_mcp() {
    mcp_file=$1
    xksm_cmd=$2
    if [ ! -f "$mcp_file" ]; then
        cat > "$mcp_file" << EOF
{
  "\$schema": "https://raw.githubusercontent.com/can1357/oh-my-pi/main/packages/coding-agent/src/config/mcp-schema.json",
  "mcpServers": {
    "xks-memory": {
      "command": "$xksm_cmd",
      "args": ["mcp", "--harness", "omp"]
    }
  }
}
EOF
        return 0
    fi
    tmp_mcp="$mcp_file.xksm.$$"
    if have jq; then
        if jq --arg cmd "$xksm_cmd" \
            '.mcpServers = ((.mcpServers // {}) + {"xks-memory": {"command": $cmd, "args": ["mcp", "--harness", "omp"]}})' \
            "$mcp_file" > "$tmp_mcp"; then
            mv "$tmp_mcp" "$mcp_file"
            return 0
        fi
        rm -f "$tmp_mcp"
    fi
    if have node; then
        if node -e '
            const fs = require("fs");
            const p = process.argv[1];
            const cmd = process.argv[2];
            const out = process.argv[3];
            const data = JSON.parse(fs.readFileSync(p, "utf8"));
            if (!data.mcpServers || typeof data.mcpServers !== "object" || Array.isArray(data.mcpServers)) {
                data.mcpServers = {};
            }
            data.mcpServers["xks-memory"] = { command: cmd, args: ["mcp", "--harness", "omp"] };
            fs.writeFileSync(out, JSON.stringify(data, null, 2) + "\n");
        ' "$mcp_file" "$xksm_cmd" "$tmp_mcp"; then
            mv "$tmp_mcp" "$mcp_file"
            return 0
        fi
        rm -f "$tmp_mcp"
    fi
    # C17 fallback (compiled once into $probe): inserts or updates "xks-memory" without clobbering sibling keys
    if [ ! -x "$probe/merge_mcp" ]; then
        cat > "$probe/merge_mcp.c" << 'CEOF'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_escaped(FILE *f, const char *s) {
    for (; *s; ++s) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 1;
    fseek(in, 0, SEEK_END);
    long sz = ftell(in);
    fseek(in, 0, SEEK_SET);
    if (sz < 0) { fclose(in); return 1; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(in); return 1; }
    size_t n = fread(buf, 1, (size_t)sz, in);
    fclose(in);
    buf[n] = '\0';

    FILE *out = fopen(argv[3], "wb");
    if (!out) { free(buf); return 1; }

    /* If xks-memory already exists, replace its command string in place; otherwise inject inside mcpServers. */
    char *existing = strstr(buf, "\"xks-memory\"");
    if (existing) {
        char *cmd_k = strstr(existing, "\"command\"");
        char *q1 = cmd_k ? strchr(cmd_k + 9, '"') : NULL;
        char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
        if (q1 && q2) {
            fwrite(buf, 1, (size_t)(q1 + 1 - buf), out);
            write_escaped(out, argv[2]);
            fwrite(q2, 1, n - (size_t)(q2 - buf), out);
            free(buf);
            return fclose(out) == 0 ? 0 : 1;
        }
    }
    char *ms = strstr(buf, "\"mcpServers\"");
    char *brace = ms ? strchr(ms + 12, '{') : NULL;
    if (brace) {
        char *after = brace + 1;
        while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
        int empty = (*after == '}');
        fwrite(buf, 1, (size_t)(brace + 1 - buf), out);
        fprintf(out, "\n    \"xks-memory\": {\n      \"command\": \"");
        write_escaped(out, argv[2]);
        fprintf(out, "\",\n      \"args\": [\"mcp\", \"--harness\", \"omp\"]\n    }%s", empty ? "\n" : ",");
        fwrite(brace + 1, 1, n - (size_t)(brace + 1 - buf), out);
        free(buf);
        return fclose(out) == 0 ? 0 : 1;
    }
    /* No mcpServers key yet: insert before the final closing brace. */
    char *last = strrchr(buf, '}');
    if (last) {
        char *p = last;
        while (p > buf && (p[-1] == ' ' || p[-1] == '\t' || p[-1] == '\n' || p[-1] == '\r')) p--;
        int has_entries = (p > buf && p[-1] != '{');
        fwrite(buf, 1, (size_t)(p - buf), out);
        fprintf(out, "%s\n  \"mcpServers\": {\n    \"xks-memory\": {\n      \"command\": \"", has_entries ? "," : "");
        write_escaped(out, argv[2]);
        fprintf(out, "\",\n      \"args\": [\"mcp\", \"--harness\", \"omp\"]\n    }\n  }\n}\n");
        free(buf);
        return fclose(out) == 0 ? 0 : 1;
    }
    fclose(out);
    free(buf);
    return 1;
}
CEOF
        "$cc" -std=c17 -O2 -Wall -Wextra -Werror -o "$probe/merge_mcp" "$probe/merge_mcp.c" || return 1
    fi
    if "$probe/merge_mcp" "$mcp_file" "$xksm_cmd" "$tmp_mcp"; then
        mv "$tmp_mcp" "$mcp_file"
        return 0
    fi
    rm -f "$tmp_mcp"
    echo "warning: could not merge xks-memory into $mcp_file; add it manually from $prefix/share/xks-memory/omp/mcp.json" >&2
    return 0
}

if [ "$omp_reg" = 1 ] && { have omp || [ -d "$HOME/.omp" ]; }; then
    echo "== wire omp extension and MCP server"
    omp_dirs=""
    if [ -d "$HOME/.omp/agent" ] || have omp; then
        mkdir -p "$HOME/.omp/agent"
        omp_dirs="$HOME/.omp/agent"
    fi
    for pd in "$HOME"/.omp/profiles/*/agent; do
        [ -d "$pd" ] || continue
        omp_dirs="$omp_dirs
$pd"
    done
    printf '%s\n' "$omp_dirs" | while IFS= read -r ad; do
        [ -n "$ad" ] || continue
        mkdir -p "$ad/hooks/pre"
        ln -sf "$prefix/share/xks-memory/omp/xks-memory.ts" "$ad/hooks/pre/xks-memory.ts"
        merge_omp_mcp "$ad/mcp.json" "$bin"
        echo "  wired omp dir: $ad"
    done
fi

# ---- Codex CLI hooks (~/.codex/hooks.json) and MCP server ---------------------------------
if [ "$codex_reg" = 1 ] && { have codex || [ -d "$HOME/.codex" ]; }; then
    echo "== wire Codex hooks (~/.codex/hooks.json) and MCP server"
    mkdir -p "$HOME/.codex" && chmod 700 "$HOME/.codex"
    cdx_src="$prefix/share/xks-memory/codex/hooks.json"
    cdx_dst="$HOME/.codex/hooks.json"
    if [ -f "$cdx_dst" ] && have jq; then
        tmp_cdx="$cdx_dst.xksm.$$"
        # Non-clobbering merge: remove any prior xksm-codex-hook entries, then append fresh v0.6.0 hooks
        if jq --slurpfile fresh "$cdx_src" '
            .hooks = (.hooks // {}) |
            reduce ($fresh[0].hooks | keys[]) as $ev (.;
                .hooks[$ev] = (
                    ((.hooks[$ev] // []) | map(select((.hooks // []) | all((.command // "") | contains("xksm-codex-hook") | not))))
                    + $fresh[0].hooks[$ev]
                )
            )
        ' "$cdx_dst" > "$tmp_cdx"; then
            mv "$tmp_cdx" "$cdx_dst"
            chmod 600 "$cdx_dst"
        else
            rm -f "$tmp_cdx"
            cp -f "$cdx_src" "$cdx_dst" && chmod 600 "$cdx_dst"
        fi
    else
        cp -f "$cdx_src" "$cdx_dst" && chmod 600 "$cdx_dst"
    fi
    if have codex; then
        codex mcp remove xks-memory > /dev/null 2>&1 || true
        if ! codex mcp add xks-memory -- "$bin" mcp --harness codex > /dev/null 2>&1; then
            echo "warning: codex mcp add xks-memory failed; add manually with: codex mcp add xks-memory -- $bin mcp --harness codex" >&2
        fi
    fi
    echo "  wired codex hooks: $cdx_dst"
fi

# ---- systemd --user login build, plain-text .md sync & RAM warmup service ------------------
if [ -f "$src/integrations/systemd/xksm-login-build.service" ]; then
    sd_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$sd_dir"
    sed "s|%h/.local/bin/xksm|$bin|g" "$src/integrations/systemd/xksm-login-build.service" > "$sd_dir/xksm-login-build.service"
    chmod 644 "$sd_dir/xksm-login-build.service"
    echo "== installed systemd user service: $sd_dir/xksm-login-build.service"
    if have systemctl; then
        systemctl --user daemon-reload > /dev/null 2>&1 || true
        if systemctl --user enable xksm-login-build.service > /dev/null 2>&1; then
            echo "  enabled xksm-login-build.service (runs on every login after restart/crash)"
        fi
    fi
fi

# ---- optional systemd --user background BF16 d1 correction/temporal worker -----------------
if [ -f "$src/integrations/systemd/xksm-d1-worker.service" ] && [ -f "$src/integrations/systemd/xksm-d1-worker.timer" ]; then
    sd_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$sd_dir"
    sed "s|%h/.local/bin/xksm|$bin|g" "$src/integrations/systemd/xksm-d1-worker.service" > "$sd_dir/xksm-d1-worker.service"
    cp -f "$src/integrations/systemd/xksm-d1-worker.timer" "$sd_dir/xksm-d1-worker.timer"
    chmod 644 "$sd_dir/xksm-d1-worker.service" "$sd_dir/xksm-d1-worker.timer"
    echo "== installed optional systemd user units: xksm-d1-worker.{service,timer}"
    if have systemctl; then
        systemctl --user daemon-reload > /dev/null 2>&1 || true
        if [ -f "$cfg_dir/d1.env" ] && systemctl --user enable --now xksm-d1-worker.timer > /dev/null 2>&1; then
            echo "  enabled xksm-d1-worker.timer (d1.env detected; idle-nice queue drain)"
        fi
    fi
fi

if [ "$backfill" = 1 ]; then
    echo "== backfill Claude Code transcripts"
    "$bin" transcripts
    if [ -d "$HOME/.gemini/antigravity-cli/brain" ]; then
        echo "== backfill AGY transcripts"
        "$bin" transcripts --harness agy
    fi
fi

case ":$PATH:" in
*":$prefix/bin:"*) ;;
*)
    echo "note: $prefix/bin is not on PATH. Add it to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "  export PATH=\"$prefix/bin:\$PATH\""
    ;;
esac
echo "== done: application in $prefix/share/xks-memory, memories in $root (private, 700)"

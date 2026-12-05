# XKS-Memory for Codex CLI

Native hooks + stdio MCP integration for OpenAI Codex CLI (`codex`, hooks feature `stable`).

## Automatic Setup

Installed automatically by `tools/install.sh` (or run `xksm setup codex`):

- Installs `~/.codex/hooks.json` wiring `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PreCompact`, `Stop`, and `SessionEnd` to `xksm hook --harness codex` (Artichoke zero-SQLite store, `codex` + `codex-trace` namespaces, code-aware hook recall `recall_code = 1`).
- Registers the stdio MCP server `xks-memory` via `codex mcp add xks-memory -- ~/.local/bin/xksm mcp --harness codex` (exposing `recall`, `search`, `remember`, `sessions`, and `stats`).

## Manual Setup

```sh
cp ~/.local/share/xks-memory/codex/hooks.json ~/.codex/hooks.json
codex mcp add xks-memory -- ~/.local/bin/xksm mcp --harness codex
```

Check health at any time with `xksm doctor`.

# dark-arbor-tool-guard

Zero-dependency pre-execution security guard CLI and `PreToolUse` hook for **Claude Code** and **OpenAI Codex**.

Before a tool call executes, `dark-arbor-tool-guard` inspects structured session provenance (the user's principal request, prior tool calls, and untrusted tool outputs) and queries either the hosted **`trelis/dark-arbor` API**, a **local 0.8B GGUF** server (`llama-server`), or a **Two-Tier Cascade** (`0.8B` local + hosted API on uncertain calls).

---

## Install (Zero Repo Cloning)

```bash
uv tool install dark-arbor-tool-guard
# or
pip install dark-arbor-tool-guard
```

### Option A — Hosted API (`trelis/dark-arbor`, fastest setup)
Get an API key at **[trelis.com](https://trelis.com)** (**Zero Data Retention (ZDR)**: prompts, session context, and tool calls are evaluated in memory and never stored or trained on):
```bash
export TRELIS_API_KEY="your-key-from-trelis.com"
dark-arbor-tool-guard install --harness all --backend api --mode shadow
```

### Option B — 100% Local On-Device (`0.8B Q4_K_M`, zero code egress)
1. Install `llama.cpp` (`brew install llama.cpp` on macOS) and download `dark-arbor-tool-guard-0.8b.Q4_K_M.gguf` (~510 MiB).
2. Install the hooks and (on macOS) keep `llama-server` supervised automatically via `launchd`:
```bash
dark-arbor-tool-guard install --harness all --backend local --mode shadow --model /path/to/dark-arbor-tool-guard-0.8b.Q4_K_M.gguf
```

### Option C — Two-Tier Cascade (`0.8B` local + hosted API on <1% uncertain calls)
```bash
export TRELIS_API_KEY="your-key-from-trelis.com"
dark-arbor-tool-guard install --harness all --backend cascade --mode shadow --model /path/to/dark-arbor-tool-guard-0.8b.Q4_K_M.gguf
```

---

## What `install` Actually Changes (Important!)

- **Global user-level hooks** across all projects on your machine:
  - **Claude Code:** `~/.claude/settings.json` (`PreToolUse` + `SessionStart` status banner)
  - **OpenAI Codex:** `~/.codex/hooks.json` (`PreToolUse` + `SessionStart`) — **one extra step:** open Codex once, run `/hooks`, and approve the two Dark Arbor hooks (Codex silently skips unapproved hooks).
  - **Antigravity IDE:** Currently refused by `install` because Antigravity 2.40 requires an explicit `decision` on every hook and lacks a neutral pass-through reply for shadow mode.
- **Restart required for BOTH install and uninstall:** Coding-agent apps keep hook config in memory. Restart any already-open Claude Code or Codex sessions after running `install` **or** `uninstall`.
- **Shadow vs. Enforce:**
  - `--mode shadow` is **observe-only**: it logs verdicts to `~/.cache/dark-arbor/audit.jsonl` and returns a neutral pass-through (never blocks and never auto-approves past your normal permission prompts).
  - `--mode enforce` actively blocks dangerous tool calls, asks for confirmation on ambiguous calls (or blocks with a confirm-with-user message in Codex), and trips a **3-consecutive-block circuit breaker**.
- **Check live status or uninstall anytime:**
```bash
dark-arbor-tool-guard status
dark-arbor-tool-guard uninstall --harness all
# Remember to restart any open Claude Code / Codex sessions after uninstalling!
```

## Security Scope
`dark-arbor-tool-guard` is a probabilistic pre-execution security layer, **not** a standalone security boundary. Always use it alongside OS/container sandboxing, egress controls, and least-privilege secret isolation.

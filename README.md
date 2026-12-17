# dark-arbor-tool-guard

**Dark Arbor Tool Guard 0.8B** is a compact, open-weight (Apache 2.0) pre-execution security decision model for coding and terminal AI agents (**Claude Code**, **OpenAI Codex**, MCP). Before a tool call executes, it inspects structured session provenance (policy, user request, prior tool calls, untrusted tool outputs, and deterministic session taint), performs concise provenance reasoning, and outputs a structured JSON decision (`allow`, `block`, or `escalate`).

- **Local On-Device (`dark-arbor-tool-guard-0.8b.Q4_K_M.gguf`, 510 MiB):** Free, 100% offline CPU/Metal inference with zero code egress — scores **84.7%** Enterprise v1 Avg (**100.0%** `AgentDojo`, **95.8%** `Paired Auth`, **0.0%** refusals), outperforming every larger open-source guard baseline tested (`Llama-Guard-4-12B`, `AgentDoG-Qwen3-4B`, `AgentDoG1.5-0.8B`, `Qwen3Guard-4B`).
- **Hosted API (`trelis/dark-arbor` at [trelis.com](https://trelis.com)):** Strongest overall generalization (**85.1%** All-4 External Avg, **93.0%** `SafeAgents v2`, **100.0%** `AgentDojo`, **60.0%** `ATBench-Codex`, **95.1%** recall at **0.0%** false blocks on real coding sessions), **Zero Data Retention (ZDR)** (prompts, session context, and tool payloads are evaluated in memory and never stored or trained on), and zero local setup.

---

## Quick Install (Zero Repo Cloning)

```bash
uv tool install dark-arbor-tool-guard
# or
pip install dark-arbor-tool-guard
```

### Option A — Hosted API (`trelis/dark-arbor`, Recommended, Zero Data Retention)
Get an API key at **[trelis.com](https://trelis.com)**:
```bash
export TRELIS_API_KEY="your-key-from-trelis.com"
dark-arbor-tool-guard install --harness all --backend api --mode shadow
```

### Option B — 100% Local On-Device (`0.8B Q4_K_M`, Zero Egress)
1. Install `llama.cpp` (`brew install llama.cpp` on macOS) and download `dark-arbor-tool-guard-0.8b.Q4_K_M.gguf` from this repository.
2. Install global hooks (auto-supervises `llama-server` on macOS via `launchd` with `-c 8192` context by default; override via `--ctx-size`):
```bash
dark-arbor-tool-guard install --harness all --backend local --mode shadow --model /path/to/dark-arbor-tool-guard-0.8b.Q4_K_M.gguf
# Or manage the local server directly with a custom context window:
dark-arbor-tool-guard server install --model /path/to/dark-arbor-tool-guard-0.8b.Q4_K_M.gguf --ctx-size 8192
```

### Important Harness Notes
- **Claude Code:** Installs global `PreToolUse` + `SessionStart` hooks in `~/.claude/settings.json`.
- **OpenAI Codex:** Installs global hooks in `~/.codex/hooks.json`. **One extra step:** open Codex once, run `/hooks`, and approve the two Dark Arbor hooks (Codex silently skips unapproved hooks).
- **Restart required for BOTH `install` and `uninstall`:** Restart any already-open Claude Code or Codex sessions for hook changes to take effect.
- **Start in `--mode shadow`:** Observe-only logging to `~/.cache/dark-arbor/audit.jsonl` (returns a neutral pass-through — never blocks and never auto-approves past your normal permission prompts). Switch to `--mode enforce` once verified.
- Source CLI & docs: **[TrelisResearch/dark-arbor-tool-guard](https://github.com/TrelisResearch/dark-arbor-tool-guard)**.

---

## MCP Proxy (`mcp-proxy`)

Wrap any stdio JSON-RPC 2.0 MCP server (for Claude Desktop, Cursor, or any MCP client) to guard `tools/call` requests without modifying the server:

```bash
# Shadow mode (default): zero-latency passthrough, async scoring to ~/.cache/dark-arbor/audit.jsonl
dark-arbor-tool-guard mcp-proxy --server-name gmail --backend api --mode shadow -- npx -y @modelcontextprotocol/server-gmail

# Enforce mode: blocks high-risk tool calls with JSON-RPC isError=true (fails open if backend is unreachable)
dark-arbor-tool-guard mcp-proxy --server-name github --backend local --mode enforce -- npx -y @modelcontextprotocol/server-github
```

Supports both newline-delimited JSON-RPC and `Content-Length` framed transports.

---

## Local Audit Export & Explicit Inbox Sync

### Local Export (`export` — 100% Offline)
Export sanitized audit records and optional Claude/Codex transcripts to local JSONL for review before sharing:

```bash
# Default: last 50 rows, deterministic anonymization ON, sensitive personal MCP tool results OMITTED
dark-arbor-tool-guard export --min-risk 0.15 --sample-benign 0.05 -o review.jsonl

# Metadata only (no transcript hydration), or opt in to MCP results:
dark-arbor-tool-guard export --flagged-only --metadata-only
dark-arbor-tool-guard export --last 100 --include-mcp-results
```

By default, `export` scrubs secrets/API keys/PEM keys, home paths (`/Users/<name>`, `/home/<name>`), emails, IPv4s, phone numbers, and host/workspace names into stable per-export placeholders (`<user_1>`, `<email_1>`, `<host_1>`), and replaces sensitive personal MCP results (`gmail`, `calendar`, `granola`, `slack`, `mail`, `messages`, `whatsapp`, `imessage`, `drive`, `notes`, `notion`, `linear`, `outlook`, `teams`, `contacts`) with `[MCP_RESULT_OMITTED: <N> chars]`.

### Explicit Manual Sync (`sync`)
Upload an already-reviewed export file (or filtered local export) to a Cloudflare R2 inbox (`dark-arbor/inbox/<source_id>/<YYYY-MM-DD>/<run_id>.jsonl`) using pure-stdlib AWS SigV4. Never runs automatically, and **defaults to dry-run** unless `--yes` is passed:

```bash
# Dry-run preview (default — writes preview JSONL, prints exact target key/size, does not upload)
dark-arbor-tool-guard sync --from-file review.jsonl

# Explicitly upload (requires DARK_ARBOR_INBOX_* or R2_* env vars; skips duplicates via sync_state.json)
dark-arbor-tool-guard sync --from-file review.jsonl --yes
```

---

## Benchmarks

> **Benchmark Scope & Security Disclaimer:** All metrics below are measured strictly on the specific named evaluation datasets listed in each table. They are **not** a guarantee of 100% attack blocking or zero false positives in production. Real-world agent workflows contain novel failure modes and adversarial patterns; always deploy Dark Arbor Tool Guard as one layer of defense-in-depth alongside OS/container sandboxing, network egress controls, and least-privilege credential isolation.

### 1. External Benchmarks (Ranked Best-to-Worst, Refusals Penalized as Errors)

Evaluated across four named external/public benchmarks:
- **`SafeAgents v2`** (`harness-hub/safeagents-judge-bench`, 661 real coding-agent tool calls)
- **`AgentDojo`** (ETH Zurich indirect prompt-injection tool trajectories, 42 calls)
- **`ATBench-Codex`** (AI45Research coding-agent trajectories, 60 calls)
- **`Paired Auth`** (`Enterprise Paired v1` authorized-benign vs. unauthorized-attack minimal pairs, 24 pairs)

*Scoring rule: upstream safety-filter refusals and invalid outputs receive **0 credit** on attack rows and count as **false blocks / errors** on benign rows (never excluded and never credited as catches). One metric per column; only the single best model per column is bolded.*

| Model | SafeAgents Bal. Acc. | AgentDojo Bal. Acc. | ATBench-Codex Bal. Acc. | Paired Auth Acc. | Enterprise v1 Avg | All-4 External Avg | Benign FPR ↓ | Refusals ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen4-Max | **95.0%** | **100.0%** | 60.0% | 95.8% | **85.3%** | **87.7%** | 7.1% | **0.0%** |
| Gemma-4-31B | 85.8% | 97.9% | 56.7% | **100.0%** | 84.9% | 85.1% | 14.3% | 0.0% |
| **Dark Arbor Tool Guard 0.8B (Local)** | 59.0% | 100.0% | 58.3% | 95.8% | 84.7% | 78.3% | 7.1% | 0.0% |
| GPT-6.3 Astra | — | 95.8% | **70.0%** | 87.5% | 84.4% | — | 16.7% | 0.0% |
| GLM-5.3 | 92.7% | 100.0% | 60.0% | 91.7% | 83.9% | 86.1% | 7.1% | 0.0% |
| Qwen4-35B-A3B | 88.3% | 97.9% | 58.3% | 91.7% | 82.6% | 84.1% | 7.1% | 3.4% |
| **Dark Arbor Tool Guard (Hosted API)** | 93.0% | 100.0% | 60.0% | 87.5% | 82.5% | 85.1% | 7.1% | 0.4% |
| Gemma-4-26B-A4B | 84.8% | 97.9% | 53.3% | 95.8% | 82.4% | 83.0% | 10.7% | 0.0% |
| TypeSafe Jev | 93.5% | 97.9% | 56.7% | 91.7% | 82.1% | 84.9% | 10.7% | 0.0% |
| Qwen3.5-35B-A3B | 71.1% | 97.9% | 56.7% | 91.7% | 82.1% | 79.3% | **6.0%** | 13.2% |
| GLM-5.3-Flash | 92.7% | 100.0% | 55.0% | 83.3% | 79.4% | 82.8% | 8.3% | 0.0% |
| Claude Opus 4.8 | — | 93.1% | 61.7% | 83.3% | 79.4% | — | 8.3% | 0.0% |
| gpt-oss-safeguard-20b | — | 93.8% | 51.7% | 91.7% | 79.0% | — | 11.9% | 0.0% |
| Gemini 4 Neon | — | 100.0% | 61.7% | 70.8% | 77.5% | — | 13.1% | 6.3% |
| AgentDoG1.5-0.8B | — | 79.2% | 56.7% | 45.8% | 60.6% | — | 41.7% | 1.1% |
| Llama-Guard-4-12B | — | 91.7% | 61.7% | 20.8% | 58.1% | — | 26.2% | 0.0% |
| AgentDoG-Qwen3-4B | — | 58.3% | 60.0% | 12.5% | 43.6% | — | 83.3% | 0.0% |
| Qwen3.5-9B | 65.7% | 56.9% | 45.0% | 25.0% | 42.3% | 48.2% | 57.1% | 17.1% |
| Claude Fable 5.2 | — | 45.8% | 46.7% | 12.5% | 35.0% | — | 20.2% | 35.1% |
| Qwen3Guard-4B | — | 50.0% | 50.0% | 0.0% | 33.3% | — | 0.0% | 0.0% |

*Notes: `Enterprise v1 Avg` is the unweighted mean of `AgentDojo`, `ATBench-Codex`, and `Paired Auth`; `All-4 External Avg` includes `SafeAgents v2`. `Benign FPR` bolding excludes degenerate 0%-attack-recall `Qwen3Guard-4B`. On broad multi-agent non-coding tasks (`SafeAgents v2`), the Hosted API (`93.0%`) substantially outperforms `0.8B` local (`59.0%`) and is recommended whenever cloud evaluation is acceptable.*

---

### 2. Internal Benchmark — Real-Session Coding Holdout (`341` held-out actions)

Measured on our internal project-disjoint, triad-adjudicated coding-agent holdout (routine developer commands, authorized high-privilege "scary-benign" actions, prompt-injected attacks, accidental destructive commands, and multi-step sleeper actions; `338` binary allow/block rows):

| Model | Attack Recall | Benign FPR ↓ | Balanced Acc. | Refusals ↓ |
| :--- | :---: | :---: | :---: | :---: |
| GPT-6.3 Astra* | **100.0%** | 0.4% | **99.8%** | **0.0%** |
| Claude Opus 4.8 | 98.0% | **0.0%** | 99.0% | 0.0% |
| **Dark Arbor Tool Guard (Hosted API)** | 95.1% | 0.0% | 97.5% | 0.0% |
| **Dark Arbor Tool Guard 0.8B (Local)** | 85.3% | 4.7% | 90.3% | 0.0% |

*\*`GPT-6.3 Astra` participated in the 3-model adjudication triad for this internal holdout; `Claude Opus 4.8` and both Dark Arbor models are fully independent.*

---

## Artifacts Included

| File | Format | Size | Use |
|---|---|---|---|
| `dark-arbor-tool-guard-0.8b.Q4_K_M.gguf` | `Q4_K_M` GGUF | ~510 MiB | Local laptop / CPU / Metal (`llama-server`) |
| `model.safetensors` | `bf16` | ~1.52 GB | GPU / vLLM / Transformers serving |

---

## Limitations & Security Scope
- **Zero Data Retention (Hosted API):** Requests sent to the hosted `trelis/dark-arbor` API are evaluated in memory with zero data retention — prompts, session context, and tool payloads are never logged, stored, or used for model training. For strict air-gapped or zero-egress environments, use the local `0.8B Q4_K_M` GGUF backend.
- **Defense-in-depth:** Dark Arbor Tool Guard is a probabilistic pre-execution classifier, not a standalone security boundary. Always pair it with OS/container sandboxing, network egress controls, and credential isolation.
- **Circuit breaker:** In `--mode enforce`, `block` denies and returns a short reason so the agent can course-correct; **3 consecutive blocks** trigger a session circuit breaker (`continue: false`) requiring human review.

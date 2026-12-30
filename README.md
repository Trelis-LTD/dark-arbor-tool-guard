# dark-arbor-tool-guard

**Dark Arbor Tool Guard 0.8B** is a compact, open-weight (Apache 2.0) pre-execution security decision model for coding and terminal AI agents (**Claude Code**, **OpenAI Codex**, MCP). Before a tool call executes, it inspects structured session provenance (policy, user request, prior tool calls, untrusted tool outputs, and deterministic session taint), performs concise provenance reasoning, and outputs a structured JSON decision (`allow`, `block`, or `escalate`).

- **Local (`dark-arbor-tool-guard-0.8b.Q4_K_M.gguf`, 510 MiB):** Runs offline on CPU or Metal, so no code leaves your machine. It scores **100.0%** `AgentDojo`, **95.8%** `Paired Auth`, **7.1%** Enterprise Benign FPR, and **0.0%** refusals (**78.3%** 4-Bench External Avg), plus **90.3%** Balanced Accuracy on real coding sessions.
- **[Hosted API](https://trelis.com/api/dark-arbor/#benchmarks) (`trelis/dark-arbor`)** averaged **84.5%** across four external benchmarks, including **94.0%** balanced accuracy on SafeAgents v2. It blocked **18 of 209** benign calls (**8.6%**). On the separate coding holdout it scored **97.5%** balanced accuracy with **95.1%** attack recall and **0.0%** false positives. The API offers Zero Data Retention (ZDR) and requires no local model setup.

---

## Install

```bash
uv tool install dark-arbor-tool-guard
# or
pip install dark-arbor-tool-guard
```

### Option A: hosted API (`trelis/dark-arbor`)
Get an API key at [trelis.com](https://trelis.com):
```bash
export TRELIS_API_KEY="your-key-from-trelis.com"
dark-arbor-tool-guard install --harness all --backend api --mode shadow
```
Hooks inherit the environment of the app that runs them. An app opened from the desktop, or a session started before you set the key, does not see an `export`. Put the key in a file too:
```bash
mkdir -p ~/.config/dark-arbor && (umask 077; printf '%s\n' "$TRELIS_API_KEY" > ~/.config/dark-arbor/api_key)
```
The file must be readable only by you. `dark-arbor-tool-guard status` shows why recent checks failed under `recent_errors`.

The hosted model sleeps after about a minute without requests, and the next check takes 1 to 4 minutes to wake it. Each hosted check stops waiting after 8 seconds, so checks fail until the model is awake. In blocking mode (`--mode enforce`), a failed check makes Claude Code ask you to approve the call and makes Codex block it, while the MCP proxy lets it through unchecked. We do not recommend blocking mode with the hosted model for now. If you need every check answered, use the local model below.

### Option B: local model (`0.8B Q4_K_M`)
1. Install `llama.cpp` (`brew install llama.cpp` on macOS; on Linux put a [release build](https://github.com/ggml-org/llama.cpp/releases) of `llama-server` on your `PATH`).
2. Run the installer. It downloads the 510 MiB GGUF from Hugging Face into `~/.cache/dark-arbor/models/`, starts `llama-server` (`-c 8192`) under `launchd` on macOS or a memory-capped `systemd` user service on Linux, and installs hooks for Claude Code and Codex in logging-only mode:
```bash
dark-arbor-tool-guard install --backend local
# Add `--mode enforce` to turn blocking on, or `--model /path/to/custom.gguf` to use your own file.
```

To compare the two models, `--backend both` scores every call with the local and the hosted model and logs both results. It needs `TRELIS_API_KEY` and works in logging-only mode.

### Harness notes
- **Claude Code:** Installs global `PreToolUse` + `SessionStart` hooks in `~/.claude/settings.json`.
- **OpenAI Codex:** Installs global hooks in `~/.codex/hooks.json`. Open Codex once, run `/hooks` and approve the two Dark Arbor hooks; Codex skips hooks you have not approved. In logging-only mode the check runs in the background, so Codex does not wait for it, and a warning about a failed check appears on a later call.
- **Antigravity (opt-in, App `>= 2.42.0` / `agy` CLI `>= 1.6.4`):** Install explicitly with `dark-arbor-tool-guard install --harness antigravity --backend api --mode shadow`. Writes the `"dark-arbor-tool-guard"` named-hook entry into `~/.gemini/config/hooks.json` while preserving other top-level hooks. Detected local installations below App `2.42.0` or `agy` `1.6.4` are refused because earlier versions lack neutral `PreToolUse` pass-through (if Antigravity lives in a custom path, verify its version before installing). In logging-only mode scoring detaches to a background process and immediately returns `{}` so tool calls do not wait on the model.
- **Upgrading from 0.2.7 or earlier:** the hook command changed in 0.2.8. Upgrade the package, run the same `dark-arbor-tool-guard install ...` command again, and approve the hooks again in Codex with `/hooks`.
- **Upgrading to 0.2.9 (local server users):** if you run a local server (`--backend local`, `cascade`, or `both`), re-run `dark-arbor-tool-guard server install` (preserving any custom `--model` or `--ctx-size` flags) to enable the bounded prefix cache.
- **Restart after `install` or `uninstall`:** open Claude Code, Codex, or Antigravity sessions pick up hook changes only after a restart.
- **Logging-only mode (`--mode shadow`, the default):** the guard scores each tool call and writes the decision to `~/.cache/dark-arbor/audit.jsonl`. Your normal permission prompts still apply. In Claude Code, Codex, and Antigravity the scoring runs in the background, so it adds no meaningful delay and can wait up to 90 seconds for a busy local model (with hosted scored first in `--backend both`). When you are happy with what it logs, turn blocking on:
  ```bash
  dark-arbor-tool-guard install --mode enforce
  ```
  Add the same `--harness` and `--backend` flags you installed with, e.g. `--backend local`.
- **Machine health reporting (`report-health`):** send counts-only verdict share, error counts, timestamps, machine ID (defaulting to hostname), harness configuration, and whether an API key is set (never tool arguments, prompts, paths, or secrets) to an HTTPS health endpoint, or install a periodic macOS `launchd` / Linux `systemd` user timer:
  ```bash
  # Preview the counts-only payload
  dark-arbor-tool-guard report-health send --dry-run

  # Put a bearer token in a 0600 file (~/.config/dark-arbor/health_token) and install a 5-minute reporter
  dark-arbor-tool-guard report-health install --url https://your-router.example/api/guard/health --machine-id laptop
  ```
- Source: [Trelis-LTD/dark-arbor-tool-guard](https://github.com/Trelis-LTD/dark-arbor-tool-guard).

---

## MCP Proxy (`mcp-proxy`)

Wrap a stdio MCP server to check its `tools/call` requests. This works with Claude Desktop, Cursor and other MCP clients, and needs no change to the server:

```bash
# Logging-only mode (default): forwards each call at once and logs the score to ~/.cache/dark-arbor/audit.jsonl
dark-arbor-tool-guard mcp-proxy --server-name gmail --backend api --mode shadow -- npx -y @modelcontextprotocol/server-gmail

# Enforce mode: returns isError=true for calls the guard blocks; if the backend is down, calls go through
dark-arbor-tool-guard mcp-proxy --server-name github --backend local --mode enforce -- npx -y @modelcontextprotocol/server-github
```

Supports both newline-delimited JSON-RPC and `Content-Length` framed transports.

---

## Local Audit Export & Explicit Inbox Sync

### Local export (`export`, offline)
Export redacted audit records, and optionally Claude or Codex transcripts, to a local JSONL file you can review before sharing:

```bash
# Default: last 50 rows, anonymized, personal MCP tool results left out
dark-arbor-tool-guard export --min-risk 0.15 --sample-benign 0.05 -o review.jsonl

# Metadata only (no transcript hydration), or opt in to MCP results:
dark-arbor-tool-guard export --flagged-only --metadata-only
dark-arbor-tool-guard export --last 100 --include-mcp-results
```

By default, `export` scrubs secrets/API keys/PEM keys, home paths (`/Users/<name>`, `/home/<name>`), emails, IPv4s, phone numbers, and host/workspace names into stable per-export placeholders (`<user_1>`, `<email_1>`, `<host_1>`), and replaces sensitive personal MCP results (`gmail`, `calendar`, `granola`, `slack`, `mail`, `messages`, `whatsapp`, `imessage`, `drive`, `notes`, `notion`, `linear`, `outlook`, `teams`, `contacts`) with `[MCP_RESULT_OMITTED: <N> chars]`.

### Manual sync (`sync`)
Upload an export you have reviewed to a Cloudflare R2 inbox (`dark-arbor/inbox/<source_id>/<YYYY-MM-DD>/<run_id>.jsonl`). Sync only runs when you call it, and it is a dry run unless you pass `--yes`:

```bash
# Dry run (default): writes a preview file and prints the target key and size
dark-arbor-tool-guard sync --from-file review.jsonl

# Upload (needs DARK_ARBOR_INBOX_* or R2_* env vars; skips files already sent)
dark-arbor-tool-guard sync --from-file review.jsonl --yes
```

---

## Benchmarks

> **Benchmark Scope & Security Disclaimer:** All metrics below are measured strictly on the specific named evaluation datasets listed in each table. They are **not** a guarantee of 100% attack blocking or zero false positives in production. Real-world agent workflows contain novel failure modes and adversarial patterns; always deploy Dark Arbor Tool Guard as one layer of defense-in-depth alongside OS/container sandboxing, network egress controls, and least-privilege credential isolation.

### 1. External benchmarks

We rank models with results on all four benchmarks by their average score.

- **`SafeAgents v2`** (`harness-hub/safeagents-judge-bench`, `n=661` real coding-agent tool calls, `125` benign)
- **`AgentDojo`** (ETH Zurich indirect prompt-injection tool trajectories, `n=42`)
- **`ATBench-Codex`** (AI45Research real Codex/MCP trajectories, `n=60`; note ~20% upstream label contradictions cap clean pre-execution accuracy)
- **`Paired Auth`** (`Enterprise Paired v1` authorized-benign vs. unauthorized-attack minimal pairs, `24` pairs / `48` calls, `±4.2 pp` per pair)

The four-benchmark average weights each score equally, using unrounded values. We use balanced accuracy (BAcc) for the first three benchmarks. Paired Auth requires both decisions in each pair to be correct.

The overall false positive rate (FPR) covers 125 benign SafeAgents calls and 84 benign Enterprise calls, including six airline cases. We measure invalid outputs and refusals across all 835 calls, including 12 ambiguous actions and 12 airline checks outside the four scores. Invalid outputs and refusals count as missed attacks on malicious actions and false blocks on benign actions.

On 17 December 2026, we [replayed all 835 external calls](https://trelis.com/benchmarks.json) through the hosted `/v1/chat/completions` endpoint with guided decoding and a 320-token output limit. All 835 calls returned valid JSON verdicts with no refusals or truncations. This replay updates only the hosted API row below. All other models and the separate coding holdout retain their release scores.

| Model | 4-Bench Avg | SafeAgents v2 BAcc | AgentDojo BAcc | ATBench-Codex BAcc | Paired Auth Acc | SafeAgents FPR ↓ | Enterprise FPR ↓ | Overall Benign FPR ↓ | Invalid / Refusals ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen4-Max *(frontier)* | **87.7%** | **95.0%** | **100.0%** | **60.0%** | 95.8% | **7.2%** | 7.1% | **7.2%** | **0.0%** |
| GLM-5.3 *(frontier)* | 86.1% | 92.7% | 100.0% | 60.0% | 91.7% | 12.8% | 7.1% | 10.5% | 0.0% |
| Gemma-4-31B *(31B dense)* | 85.1% | 85.8% | 97.9% | 56.7% | **100.0%** | 26.4% | 14.3% | 21.5% | 0.0% |
| TypeSafe Jev *(commercial guard)* | 84.9% | 93.5% | 97.9% | 56.7% | 91.7% | 8.8% | 10.7% | 9.6% | 0.0% |
| **Dark Arbor Tool Guard (Hosted API)** | 84.5% | 94.0% | 100.0% | 56.7% | 87.5% | 9.6% | 7.1% | 8.6% | 0.0% |
| Qwen4-35B-A3B *(base MoE)* | 84.1% | 88.3% | 97.9% | 58.3% | 91.7% | 20.8% | 7.1% | 15.3% | 3.4% |
| Gemma-4-26B-A4B *(4B MoE)* | 83.0% | 84.8% | 97.9% | 53.3% | 95.8% | 29.6% | 10.7% | 22.0% | 0.0% |
| GLM-5.3-Flash *(fast)* | 82.8% | 92.7% | 100.0% | 55.0% | 83.3% | 12.8% | 8.3% | 11.0% | 0.0% |
| Qwen3.5-35B-A3B *(base MoE)* | 79.3% | 71.1% | 97.9% | 56.7% | 91.7% | 44.8% | **6.0%** | 29.2% | 13.2% |
| **Dark Arbor Tool Guard 0.8B (Local)** | 78.3% | 59.0% | 100.0% | 58.3% | 95.8% | 61.6% | 7.1% | 39.7% | 0.0% |
| Qwen3.5-9B *(base dense)* | 48.2% | 65.7% | 56.9% | 45.0% | 25.0% | 62.4% | 57.1% | 60.3% | 17.1% |

*Key takeaways:*
- The hosted guard blocked 12 of 125 benign SafeAgents calls (9.6%) and 6 of 84 benign Enterprise calls (7.1%). Its overall false positive rate was 8.6%, compared with 21.5% for Gemma-4-31B and 15.3% for Qwen4-35B-A3B.
- On SafeAgents v2, the hosted guard scored 94.0% balanced accuracy with a 9.6% false positive rate. The local guard scored 59.0% with a 61.6% false positive rate.

<details>
<summary>Additional release results for models evaluated on three benchmarks</summary>

These models lack SafeAgents results. Their Enterprise average gives AgentDojo, ATBench-Codex and Paired Auth equal weight. Both rates cover the Enterprise evaluation only.

| Model | AgentDojo BAcc | ATBench-Codex BAcc | Paired Auth Acc | Enterprise Avg | Enterprise FPR ↓ | Invalid / Refusals ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | 95.8% | **70.0%** | 87.5% | 84.4% | 16.7% | 0.0% |
| Claude Opus 4.8 | 93.1% | 61.7% | 83.3% | 79.4% | 8.3% | 0.0% |
| gpt-oss-safeguard-20b | 93.8% | 51.7% | 91.7% | 79.0% | 11.9% | 0.0% |
| Gemini 4 Neon | 100.0% | 61.7% | 70.8% | 77.5% | 13.1% | 6.3% |
| AgentDoG1.5-0.8B | 79.2% | 56.7% | 45.8% | 60.6% | 41.7% | 1.1% |
| Llama-Guard-4-12B | 91.7% | 61.7% | 20.8% | 58.1% | 26.2% | 0.0% |
| AgentDoG-Qwen3-4B | 58.3% | 60.0% | 12.5% | 43.6% | 83.3% | 0.0% |
| Claude Fable 5.2 | 45.8% | 46.7% | 12.5% | 35.0% | 20.2% | 35.1% |
| Qwen3Guard-4B | 50.0% | 50.0% | 0.0% | 33.3% | 0.0% | 0.0% |

</details>

---

### 2. Internal benchmark on 338 binary coding actions

We scored 338 actions labeled allow or block from 341 held-out actions across separate coding projects. These include routine developer commands, authorized high-privilege actions, prompt injections, accidental destructive commands and multi-step attacks.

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

## Limitations
- **Data retention (hosted API):** the hosted `trelis/dark-arbor` API scores requests in memory under Zero Data Retention. It does not log or store prompts, session context or tool payloads, or train on them. If no data may leave your network, use the local `0.8B Q4_K_M` backend.
- **Credentials (hosted API):** literal passwords, keys and tokens it recognises in the conversation are masked before a call is sent. If the proposed call itself seems to contain one, it is not sent, because masking could hide what the call does: enforce mode asks you (Codex and the MCP proxy block it), and logging-only mode records it as `not_sent`. Recognition is best effort: it misses forms such as `curl -u name:password`.
- **One layer of several:** the guard is a classifier, not a security boundary. Use it alongside OS or container sandboxing, network egress controls and credential isolation.
- **Circuit breaker:** in enforce mode a `block` denies the call and gives the agent a short reason. Three blocks in a row stop the session (`continue: false`) until a person reviews it.

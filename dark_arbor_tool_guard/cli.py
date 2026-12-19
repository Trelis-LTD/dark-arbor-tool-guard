"""1-command installer and status CLI for Dark Arbor Tool Guard across Claude Code, Codex and Antigravity.

Usage:
  dark-arbor-tool-guard install --harness all --backend api --mode shadow
  dark-arbor-tool-guard install --harness claude --backend local --mode shadow --model PATH.gguf [--ctx-size 8192]
  dark-arbor-tool-guard server install --model PATH.gguf [--ctx-size 8192]
  dark-arbor-tool-guard export --min-risk 0.15 --sample-benign 0.05
  dark-arbor-tool-guard sync --from-file export.jsonl [--yes]
  dark-arbor-tool-guard mcp-proxy --server-name gmail --mode shadow -- <command> [args...]
  dark-arbor-tool-guard status
  dark-arbor-tool-guard uninstall --harness all

Where hooks go: Claude ~/.claude/settings.json, Codex ~/.codex/hooks.json (approve once with /hooks
inside Codex), Antigravity ~/.gemini/config/hooks.json, legacy Gemini CLI ~/.gemini/settings.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard import export as guard_export
from dark_arbor_tool_guard import server
from dark_arbor_tool_guard.hook import ANTIGRAVITY_HOOK_NAME, BACKENDS, HARNESSES, _state_path, hook_config, hosted_api_key, main as hook_main
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy

MARKER = "dark_arbor_tool_guard.hook"
MARKERS = ("dark_arbor_tool_guard.hook", "dark_arbor_guard.hook", "guard.hook")
DEFAULT_HARNESSES = ("claude", "codex")  # "all"; Antigravity refused (see below), legacy gemini opt-in

ANTIGRAVITY_REFUSAL = (
    "Antigravity is not installed: in Antigravity 2.40 every PreToolUse hook must return a decision "
    "(allow|deny|ask|force_ask|deny_unless_prior_grant) and there is no neutral answer. A reply without one "
    "was treated as a deny and blocked every tool call, and 'allow' auto-approves past the user's review settings."
)


def _load(path: Path) -> dict[str, Any]:
    """Read a hook config, refusing anything we would have to coerce (never rewrite a file we don't understand)."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc}); fix or move it, then retry") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level")
    hooks = data.get("hooks", {})
    if not isinstance(hooks, dict) or not all(isinstance(v, list) for v in hooks.values()):
        raise ValueError(f"{path}: expected \"hooks\" to map event names to lists")
    return data


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _without_ours(groups: list[Any]) -> list[Any]:
    """Drop only our handlers; keep the user's handlers even when they share a matcher group with ours."""
    out = []
    for g in groups:
        handlers = g.get("hooks") if isinstance(g, dict) else None
        if isinstance(handlers, list):
            kept = [h for h in handlers if not any(m in json.dumps(h) for m in MARKERS)]
            if kept or not handlers:
                out.append({**g, "hooks": kept})
        elif not any(m in json.dumps(g) for m in MARKERS):
            out.append(g)
    return out


def _remove_legacy_codex_line(config_path: Path, *, dry_run: bool) -> int:
    """Earlier installers wrote a `pre_tool_hook` line to config.toml, which Codex ignores."""
    if not config_path.is_file():
        return 0
    lines = config_path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not any(m in ln for m in MARKERS) and not ln.strip().startswith(("# dark-arbor-tool-guard", "# dark-arbor-guard"))]
    if len(kept) != len(lines) and not dry_run:
        config_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return len(lines) - len(kept)


def install_harnesses(
    harnesses: list[str],
    *,
    backend: str = "api",
    mode: str = "shadow",
    max_strikes: int = 3,
    home: Path | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    root = home or Path.home()
    if "antigravity" in harnesses:
        raise ValueError(ANTIGRAVITY_REFUSAL)
    # Phase 1: read and validate every file, so one bad file leaves nothing half-installed.
    planned = []
    for h in harnesses:
        cfg = hook_config(h, backend=backend, mode=mode, max_strikes=max_strikes)
        path = root / cfg["path"]
        data = _load(path)
        hooks = data.setdefault("hooks", {})
        for event, entries in cfg["events"].items():
            hooks[event] = _without_ours(hooks.get(event, [])) + entries
        planned.append((h, path, data, cfg))
    out: list[dict[str, Any]] = []
    for h, path, data, cfg in planned:
        if not dry_run:
            _save(path, data)
        res = {"harness": h, "path": str(path), "events": sorted(cfg["events"]), "dry_run": dry_run}
        if h == "codex":
            res["legacy_lines_removed"] = _remove_legacy_codex_line(root / ".codex" / "config.toml", dry_run=dry_run)
            res["next_step"] = "Open Codex and approve the Dark Arbor hooks with /hooks (Codex skips untrusted hooks)."
        out.append(res)
    return out


def uninstall_harnesses(harnesses: list[str], *, home: Path | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
    root = home or Path.home()
    out: list[dict[str, Any]] = []
    for h in harnesses:
        path = root / hook_config(h)["path"]
        removed = 0
        if h == "antigravity":  # clean up an entry from a pre-release install
            data = json.loads(path.read_text(encoding="utf-8") or "{}") if path.is_file() else {}
            removed = int(isinstance(data, dict) and data.pop(ANTIGRAVITY_HOOK_NAME, None) is not None)
        else:
            data = _load(path)
            hooks = data.get("hooks", {})
            for event, groups in hooks.items():
                kept = _without_ours(groups)
                removed += sum(json.dumps(groups).count(m) - json.dumps(kept).count(m) for m in MARKERS)
                hooks[event] = kept
        if removed and not dry_run:
            _save(path, data)
        res = {"harness": h, "path": str(path), "removed": removed, "dry_run": dry_run}
        if h == "codex":
            res["legacy_lines_removed"] = _remove_legacy_codex_line(root / ".codex" / "config.toml", dry_run=dry_run)
        if removed:
            res["next_step"] = "Restart any open coding-agent sessions/apps so hook removal takes effect."
        out.append(res)
    return out


def _last_calls() -> dict[str, float]:
    """Latest audit timestamp per harness: 'installed' is not 'running' (Codex skips unapproved hooks)."""
    last: dict[str, float] = {}
    audit_path = _state_path() / "audit.jsonl"
    if audit_path.is_file():
        for ln in audit_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            h = row.get("harness", "claude")  # rows before the harness field were Claude-only
            last[h] = max(last.get(h, 0.0), float(row.get("ts", 0.0)))
    return last


def guard_status(home: Path | None = None) -> dict[str, Any]:
    root = home or Path.home()
    last = _last_calls()
    harnesses: dict[str, Any] = {}
    for h in HARNESSES:
        path = root / hook_config(h)["path"]
        text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
        m = re.search(r"(?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook[^\"]*--mode (\w+)", text)
        b = re.search(r"(?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook[^\"]*--backend (\w+)", text)
        harnesses[h] = {"installed": MARKER in text, "mode": m.group(1) if m else None,
                        "backend": b.group(1) if b else None, "last_call": last.get(h),
                        # Before 0.2.8 the command could import code from the project folder.
                        "reinstall_needed": bool(re.search(r"-m (?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook", text))}
    audit_path = _state_path() / "audit.jsonl"
    rows = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if audit_path.is_file() else []
    # A failed call is logged as "escalate", which looks like a verdict: count failures separately.
    failed = sum(1 for ln in rows[-50:] if re.search(r'"layer": "\w[^"]*_error"', ln))
    recent = []
    for ln in rows[-50:]:
        try:
            recent.append(json.loads(ln))
        except ValueError:
            continue
    errors = Counter(str(r.get("error") or r.get("category")) for r in recent if str(r.get("layer", "")).endswith("_error"))
    url = server.local_url()
    return {
        "installed": {h: v["installed"] for h, v in harnesses.items()},
        "harnesses": harnesses,
        "api_key_set": bool(hosted_api_key()),
        "local_url": url,
        "local_server": "live" if server.server_is_live(url) else "unreachable",
        "server_agent_installed": server.server_agent_installed(root),
        "audit_events": len(rows),
        "recent_calls": len(rows[-50:]),
        "recent_calls_failed": failed,
        "recent_errors": dict(errors),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dark-arbor-tool-guard", description="Install and manage Dark Arbor Tool Guard hooks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inst = sub.add_parser("install", help="Install pre-execution guard hooks.")
    p_inst.add_argument("--harness", choices=(*HARNESSES, "all"), default="all")
    p_inst.add_argument("--backend", choices=BACKENDS, default="api")
    p_inst.add_argument("--mode", choices=("enforce", "shadow"), default="shadow")
    p_inst.add_argument("--max-strikes", type=int, default=3)
    p_inst.add_argument("--model", type=Path, help="Local GGUF path (auto-downloads 0.8B Q4_K_M if omitted on --backend local).")
    p_inst.add_argument("--ctx-size", type=int, default=server.DEFAULT_CTX_SIZE,
                        help=f"Context window size for llama-server (default: {server.DEFAULT_CTX_SIZE}).")
    p_inst.add_argument("--dry-run", action="store_true")

    p_un = sub.add_parser("uninstall", help="Remove Dark Arbor Tool Guard hooks.")
    p_un.add_argument("--harness", choices=(*HARNESSES, "all"), default="all")
    p_un.add_argument("--dry-run", action="store_true")

    sub.add_parser("status", help="Show installed hooks, local server liveness and audit event count.")

    p_srv = sub.add_parser("server", help="Manage the supervised local llama-server (launchd or systemd).")
    p_srv.add_argument("action", choices=("install", "uninstall"))
    p_srv.add_argument("--model", type=Path)
    p_srv.add_argument("--ctx-size", type=int, default=server.DEFAULT_CTX_SIZE,
                       help=f"Context window size for llama-server (default: {server.DEFAULT_CTX_SIZE}).")
    p_srv.add_argument("--dry-run", action="store_true")

    p_hk = sub.add_parser("hook", help="Run hook directly (stdin -> stdout).")
    p_hk.add_argument("hook_args", nargs=argparse.REMAINDER)

    p_exp = sub.add_parser("export", help="Locally export sanitized audit logs + optional transcripts to JSONL.")
    p_exp.add_argument("--last", type=int, default=50, help="Export the last N matching rows (default: 50).")
    p_exp.add_argument("--all", action="store_true", dest="export_all", help="Export all matching rows.")
    p_exp.add_argument("--flagged-only", action="store_true", help="Only export block/escalate (or >= --min-risk) rows.")
    p_exp.add_argument("--min-risk", type=float, default=None, help="Treat rows with p_block+p_escalate >= FLOAT as flagged.")
    p_exp.add_argument("--sample-benign", type=float, default=None, help="Deterministically sample this fraction of benign rows.")
    p_exp.add_argument("--anonymize", action=argparse.BooleanOptionalAction, default=True,
                       help="Deterministically scrub secrets, emails, paths, IPs, phones, hosts (default: on).")
    p_exp.add_argument("--include-mcp-results", action="store_true", default=False,
                       help="Include sensitive personal MCP tool result contents (default: omitted).")
    p_exp.add_argument("--metadata-only", action="store_true", default=False,
                       help="Export audit metadata only without hydrating Claude/Codex transcripts.")
    p_exp.add_argument("-o", "--output", type=Path, default=None, help="Output JSONL path.")
    p_exp.add_argument("--audit-file", type=Path, default=None, help="Override audit.jsonl path.")

    p_sync = sub.add_parser("sync", help="Explicitly preview (default dry-run) or upload sanitized JSONL to R2 inbox.")
    p_sync.add_argument("--from-file", type=Path, default=None, help="Upload an already-reviewed export JSONL file.")
    p_sync.add_argument("--last", type=int, default=None, help="Limit inline export to the last N matching rows.")
    p_sync.add_argument("--all", action="store_true", dest="export_all", help="Export all matching rows.")
    p_sync.add_argument("--flagged-only", action="store_true", help="Only include flagged rows.")
    p_sync.add_argument("--min-risk", type=float, default=None, help="Minimum p_block+p_escalate risk threshold.")
    p_sync.add_argument("--sample-benign", type=float, default=None, help="Deterministic benign sampling fraction.")
    p_sync.add_argument("--anonymize", action=argparse.BooleanOptionalAction, default=True,
                        help="Deterministically scrub secrets/PII during inline export (default: on).")
    p_sync.add_argument("--include-mcp-results", action="store_true", default=False,
                        help="Include sensitive personal MCP tool results during inline export (default: omitted).")
    p_sync.add_argument("--metadata-only", action="store_true", default=False, help="Skip transcript hydration.")
    p_sync.add_argument("--audit-file", type=Path, default=None, help="Override audit.jsonl path.")
    p_sync.add_argument("--source-id", type=str, default=None, help="Source identifier (default: DARK_ARBOR_SOURCE_ID or hostname).")
    p_sync.add_argument("--yes", action="store_true", default=False, help="Actually upload to R2 (without --yes, runs dry-run).")
    p_sync.add_argument("--state-file", type=Path, default=None, help="Override sync_state.json path.")

    p_mcp = sub.add_parser("mcp-proxy", help="Transparent stdio JSON-RPC 2.0 MCP proxy with Dark Arbor Tool Guard.")
    p_mcp.add_argument("--server-name", required=True, help="Logical MCP server name (recorded in audit logs).")
    p_mcp.add_argument("--backend", choices=("api", "local", "cascade"), default="api")
    p_mcp.add_argument("--mode", choices=("shadow", "enforce"), default="shadow")
    p_mcp.add_argument("--model", type=str, default=None, help="Optional local model path or identifier.")
    p_mcp.add_argument("server_cmd", nargs=argparse.REMAINDER, help="Real MCP server command after `--`.")

    args = ap.parse_args(argv)
    if args.cmd == "hook":
        return hook_main(args.hook_args)
    if args.cmd == "export":
        summary = guard_export.export_audit(
            output=args.output,
            audit_file=args.audit_file,
            last=args.last,
            export_all=args.export_all,
            flagged_only=args.flagged_only,
            min_risk=args.min_risk,
            sample_benign=args.sample_benign,
            anonymize=args.anonymize,
            include_mcp_results=args.include_mcp_results,
            metadata_only=args.metadata_only,
        )
        print(guard_export.format_export_summary(summary, output_path=Path(summary["output_path"]), byte_size=summary["bytes"]))
        return 0
    if args.cmd == "sync":
        try:
            res = guard_export.sync_inbox(
                from_file=args.from_file,
                source_id=args.source_id,
                yes=args.yes,
                state_file=args.state_file,
                audit_file=args.audit_file,
                last=args.last,
                export_all=args.export_all or (args.last is None),
                flagged_only=args.flagged_only,
                min_risk=args.min_risk,
                sample_benign=args.sample_benign,
                anonymize=args.anonymize,
                include_mcp_results=args.include_mcp_results,
                metadata_only=args.metadata_only,
            )
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
            ap.exit(1, f"error: {exc}\n")
        print(guard_export.format_sync_summary(res))
        return 0
    if args.cmd == "mcp-proxy":
        cmd = list(args.server_cmd or [])
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            ap.error("mcp-proxy requires a server command after `--`")
        proxy = MCPGuardProxy(
            server_name=args.server_name,
            command=cmd,
            backend=args.backend,
            mode=args.mode,
            model=args.model,
        )
        return proxy.run()
    if args.cmd == "status":
        print(json.dumps(guard_status(), indent=2, sort_keys=True))
        return 0
    if args.cmd == "server":
        try:
            if args.action == "uninstall":
                res: Any = server.uninstall_server(dry_run=args.dry_run)
            else:
                res = server.install_server(args.model, ctx_size=args.ctx_size, dry_run=args.dry_run)
        except (OSError, RuntimeError, ValueError) as exc:
            ap.exit(1, f"error: {exc}\n")
        print(json.dumps(res, indent=2))
        return 0
    if args.harness != "all":
        targets = [args.harness]
    else:  # uninstall "all" also cleans the legacy Gemini CLI hook
        targets = list(DEFAULT_HARNESSES) if args.cmd == "install" else list(HARNESSES)
    hook_args = dict(backend=args.backend, mode=args.mode, max_strikes=args.max_strikes) if args.cmd == "install" else {}
    try:
        if args.cmd == "install":
            if args.backend == "both" and args.mode == "enforce":
                ap.error("--backend both only compares the models; use api, local or cascade to enforce")
            if args.model and args.backend == "api":
                ap.error("--model only applies to the local and cascade backends")
            install_harnesses(targets, **hook_args, dry_run=True)  # validate every config file first
            res = []
            if args.model or args.backend != "api":
                # Auto-download default 0.8B GGUF when --model is omitted and bring server up before writing hooks.
                res.append(server.install_server(args.model, ctx_size=args.ctx_size, dry_run=args.dry_run))
            res = install_harnesses(targets, **hook_args, dry_run=args.dry_run) + res
            print(json.dumps(res, indent=2))
            return 0
        res = uninstall_harnesses(targets, dry_run=args.dry_run)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        ap.exit(1, f"error: {exc}\nNothing was changed.\n")
    if args.harness == "all":
        try:
            res.append(server.uninstall_server(dry_run=args.dry_run))
        except (OSError, RuntimeError) as exc:
            print(json.dumps(res, indent=2))
            ap.exit(1, f"error: the hooks were removed, but the local server was not: {exc}\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

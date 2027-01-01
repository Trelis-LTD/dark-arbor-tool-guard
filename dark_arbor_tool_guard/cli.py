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
import math
import os
import re
import tempfile
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard import export as guard_export
from dark_arbor_tool_guard import health_report
from dark_arbor_tool_guard import server
from dark_arbor_tool_guard.antigravity import (
    MIN_ANTIGRAVITY_APP_VERSION,
    MIN_ANTIGRAVITY_CLI_VERSION,
    antigravity_status_text,
    check_antigravity_versions,
    fmt_semver,
    load_antigravity_config,
)
from dark_arbor_tool_guard.hook import ANTIGRAVITY_HOOK_NAME, BACKENDS, HARNESSES, _state_path, hook_config, main as hook_main
from dark_arbor_tool_guard.hosted_key import hosted_api_key
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy

MARKER = "dark_arbor_tool_guard.hook"
MARKERS = ("dark_arbor_tool_guard.hook", "dark_arbor_guard.hook", "guard.hook")
DEFAULT_HARNESSES = ("claude", "codex")  # "all"; Antigravity (>= App 2.42.0 / agy 1.6.4) and legacy gemini are opt-in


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


class _RollbackError(OSError):
    """Raised when a transactional multi-file write fails and restoring an earlier file also fails."""


def _resolve_target(path: Path) -> Path:
    return path.resolve() if path.is_symlink() else path


def _write_bytes_atomic(path: Path, raw: bytes) -> None:
    """Write via a temp file in the target directory + os.replace so readers never see partial writes."""
    target = _resolve_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = (target.stat().st_mode & 0o777) if target.is_file() else None
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _save(path: Path, data: dict[str, Any]) -> None:
    _write_bytes_atomic(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _save_all_atomic(writes: list[tuple[Path, dict[str, Any] | bytes]]) -> None:
    """Atomically write every target config file, restoring earlier resolved targets if a later write fails."""
    if not writes:
        return
    originals: dict[Path, bytes | None] = {}
    resolved_writes: list[tuple[Path, dict[str, Any] | bytes]] = []
    for path, payload in writes:
        target = _resolve_target(path)
        if target not in originals:
            originals[target] = target.read_bytes() if target.is_file() else None
        resolved_writes.append((target, payload))
    written: list[Path] = []
    try:
        for target, payload in resolved_writes:
            if isinstance(payload, bytes):
                _write_bytes_atomic(target, payload)
            else:
                _save(target, payload)
            if target not in written:
                written.append(target)
    except BaseException as exc:
        rollback_errors: list[str] = []
        for target in reversed(written):
            prev = originals[target]
            try:
                if prev is None:
                    target.unlink(missing_ok=True)
                else:
                    _write_bytes_atomic(target, prev)
            except OSError as rb_exc:
                rollback_errors.append(f"{target}: {rb_exc}")
        if rollback_errors:
            raise _RollbackError(
                f"{exc}; rollback also failed for {', '.join(rollback_errors)} (configs may be partially updated)"
            ) from exc
        raise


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


def _plan_legacy_codex_cleanup(config_path: Path) -> tuple[int, bytes | None]:
    """Earlier installers wrote a `pre_tool_hook` line to config.toml, which Codex ignores."""
    if not config_path.is_file():
        return 0, None
    lines = config_path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not any(m in ln for m in MARKERS) and not ln.strip().startswith(("# dark-arbor-tool-guard", "# dark-arbor-guard"))]
    removed = len(lines) - len(kept)
    if not removed:
        return 0, None
    return removed, ("\n".join(kept) + ("\n" if kept else "")).encode("utf-8")


def install_harnesses(
    harnesses: list[str],
    *,
    backend: str = "api",
    mode: str = "shadow",
    max_strikes: int = 3,
    fail_closed: bool = False,
    home: Path | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    root = home or Path.home()
    # Phase 0: validate all requested hook configs before checking versions or reading any config file.
    configs = [(h, hook_config(h, backend=backend, mode=mode, max_strikes=max_strikes, fail_closed=fail_closed)) for h in harnesses]
    if "antigravity" in harnesses:
        check_antigravity_versions(root, check_system=home is None)
    # Phase 1: read and validate every file (including legacy Codex config.toml), so one failure leaves nothing half-installed.
    planned = []
    writes: list[tuple[Path, dict[str, Any] | bytes]] = []
    codex_legacy_removed = 0
    for h, cfg in configs:
        path = root / cfg["path"]
        if h == "antigravity":
            data = load_antigravity_config(path)
            data[ANTIGRAVITY_HOOK_NAME] = cfg["events"]
        else:
            data = _load(path)
            hooks = data.setdefault("hooks", {})
            for event, entries in cfg["events"].items():
                hooks[event] = _without_ours(hooks.get(event, [])) + entries
        planned.append((h, path, cfg))
        writes.append((path, data))
        if h == "codex":
            codex_toml = root / ".codex" / "config.toml"
            codex_legacy_removed, cleaned_bytes = _plan_legacy_codex_cleanup(codex_toml)
            if cleaned_bytes is not None:
                writes.append((codex_toml, cleaned_bytes))
    if not dry_run:
        _save_all_atomic(writes)
    out: list[dict[str, Any]] = []
    for h, path, cfg in planned:
        res = {"harness": h, "path": str(path), "events": sorted(cfg["events"]), "dry_run": dry_run}
        if fail_closed:
            res["fail_closed"] = True
        if h == "codex":
            res["legacy_lines_removed"] = codex_legacy_removed
            res["next_step"] = "Open Codex and approve the Dark Arbor hooks with /hooks (Codex skips untrusted hooks)."
        elif h == "antigravity":
            res["next_step"] = (
                "Restart Antigravity so ~/.gemini/config/hooks.json takes effect "
                f"(requires Antigravity App >= {fmt_semver(MIN_ANTIGRAVITY_APP_VERSION)} "
                f"or agy CLI >= {fmt_semver(MIN_ANTIGRAVITY_CLI_VERSION)})."
            )
        out.append(res)
    return out


def uninstall_harnesses(harnesses: list[str], *, home: Path | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
    root = home or Path.home()
    # Phase 1: read and validate every file (including legacy Codex config.toml) first so a failure never leaves partial removals.
    planned: list[tuple[str, Path, int]] = []
    writes: list[tuple[Path, dict[str, Any] | bytes]] = []
    codex_legacy_removed = 0
    for h in harnesses:
        path = root / hook_config(h)["path"]
        removed = 0
        if h == "antigravity":
            data = load_antigravity_config(path)
            removed = int(data.pop(ANTIGRAVITY_HOOK_NAME, None) is not None)
        else:
            data = _load(path)
            hooks = data.get("hooks", {})
            for event, groups in hooks.items():
                kept = _without_ours(groups)
                removed += sum(json.dumps(groups).count(m) - json.dumps(kept).count(m) for m in MARKERS)
                hooks[event] = kept
        planned.append((h, path, removed))
        if removed:
            writes.append((path, data))
        if h == "codex":
            codex_toml = root / ".codex" / "config.toml"
            codex_legacy_removed, cleaned_bytes = _plan_legacy_codex_cleanup(codex_toml)
            if cleaned_bytes is not None:
                writes.append((codex_toml, cleaned_bytes))
    if not dry_run:
        _save_all_atomic(writes)
    out: list[dict[str, Any]] = []
    for h, path, removed in planned:
        res = {"harness": h, "path": str(path), "removed": removed, "dry_run": dry_run}
        if h == "codex":
            res["legacy_lines_removed"] = codex_legacy_removed
        if removed:
            res["next_step"] = "Restart any open coding-agent sessions/apps so hook removal takes effect."
        out.append(res)
    return out


HEALTH_WINDOW_SECONDS = 3600
HEALTH_MAX_RECENT_CALLS = 50
_MAX_FUTURE_SKEW_SECONDS = 60.0
_HOSTED_DECIDING_LAYERS = frozenset({"api", "layer2_api", "layer2_api_local_error"})
_LOCAL_DECIDING_LAYERS = frozenset({"local", "layer1_local_0.8b"})


def _normalize_error_label(row: dict[str, Any]) -> str:
    """Strictly allowlist counts-only error labels so malformed audit fields never leak call content."""
    for key in ("error", "category"):
        val = row.get(key)
        if not isinstance(val, str):
            continue
        label = val.strip()
        if health_report.is_allowed_error_label(label):
            return label
    return "unknown"


def _finite_prob(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) and 0.0 <= f <= 1.0 else None


def _has_retained_local_verdict(row: dict[str, Any], unreadable: set[str]) -> bool:
    if "local" in unreadable:
        return False
    if row.get("retained_local_verdict") is True:
        return True
    # Legacy rows written before retained_local_verdict: distinguish `both` retained local decision
    # from `cascade` synthetic escalation (`category` in failure causes, `p_escalate == 1.0`).
    l1 = row.get("layer1_probs")
    if not isinstance(l1, dict) or row.get("category") in ("timeout", "backend_unavailable", "not_sent"):
        return False
    rb, re_ = _finite_prob(row.get("p_block")), _finite_prob(row.get("p_escalate"))
    lb, le = _finite_prob(l1.get("block")), _finite_prob(l1.get("escalate"))
    return rb is not None and re_ is not None and rb == lb and re_ == le


def _classify_audit_row(row: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (is_operational_error, is_intentional_skip, has_usable_verdict) from one source of truth."""
    layer = row.get("layer") if isinstance(row.get("layer"), str) else ""
    if layer.endswith("_not_sent") or layer == "mcp_proxy_jsonrpc_strict":
        return False, True, False
    unreadable_raw = row.get("unreadable")
    unreadable = {m for m in unreadable_raw if isinstance(m, str)} if isinstance(unreadable_raw, list) else set()
    is_error = layer.endswith("_error")
    if layer in _HOSTED_DECIDING_LAYERS:
        return is_error, False, "hosted" not in unreadable
    if layer in _LOCAL_DECIDING_LAYERS:
        return is_error, False, "local" not in unreadable
    if layer == "layer2_api_error":
        return True, False, _has_retained_local_verdict(row, unreadable)
    if is_error:
        return True, False, False
    return False, False, False


def _row_ts(row: dict[str, Any]) -> float | None:
    ts = row.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return None
    try:
        val = float(ts)
    except OverflowError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _audit_health(
    audit_path: Path,
    *,
    window_s: float = HEALTH_WINDOW_SECONDS,
    max_recent: int = HEALTH_MAX_RECENT_CALLS,
    now: float | None = None,
) -> dict[str, Any]:
    """Counts-only audit summary (single streaming pass): never exposes tool arguments, prompts, or call content."""
    now_ts = time.time() if now is None else float(now)
    since = now_ts - window_s
    max_ts = now_ts + _MAX_FUTURE_SKEW_SECONDS
    last_call: dict[str, float] = {}
    last_verdict_at: float | None = None
    total_lines = 0
    # Store only classified counts metadata in bounded deques (never retain raw rows).
    recent: deque[tuple[bool, str]] = deque(maxlen=max_recent)
    window_rows: deque[tuple[bool, bool, bool, str]] = deque(maxlen=max_recent)
    if audit_path.is_file():
        with audit_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                total_lines += 1
                try:
                    row = json.loads(ln)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(row, dict):
                    continue
                ts = _row_ts(row)
                if ts is None or ts > max_ts:
                    continue
                if row.get("layer") == "mcp_proxy_jsonrpc_strict":
                    continue
                is_error, is_skip, has_verdict = _classify_audit_row(row)
                err_label = _normalize_error_label(row) if is_error else ""
                recent.append((is_error, err_label))
                raw_harness = row.get("harness")
                h = "claude" if raw_harness is None else (raw_harness if isinstance(raw_harness, str) else "")
                if h in HARNESSES:
                    prev = last_call.get(h)
                    last_call[h] = ts if prev is None else max(prev, ts)
                if has_verdict:
                    last_verdict_at = ts if last_verdict_at is None else max(last_verdict_at, ts)
                if ts >= since:
                    window_rows.append((is_error, is_skip, has_verdict, err_label))
    recent_errors = Counter(err for is_err, err in recent if is_err)
    window_errors = Counter(err for is_err, _skip, _verdict, err in window_rows if is_err)
    window_calls = len(window_rows)
    window_failed = sum(window_errors.values())
    scorable = [has_verdict for _err, is_skip, has_verdict, _label in window_rows if not is_skip]
    window_verdicts = sum(1 for ok in scorable if ok)
    window_verdict_share = round(window_verdicts / len(scorable), 4) if scorable else None
    return {
        "last_call": last_call,
        "last_verdict_at": last_verdict_at,
        "audit_events": total_lines,
        "recent_calls": len(recent),
        "recent_calls_failed": sum(recent_errors.values()),
        "recent_errors": dict(recent_errors),
        "window_seconds": int(window_s),
        "window_calls": window_calls,
        "window_scorable_calls": len(scorable),
        "window_verdicts": window_verdicts,
        "window_calls_failed": window_failed,
        "window_verdict_share": window_verdict_share,
        "window_errors": dict(window_errors),
    }


def _harness_status_text(harness: str, text: str) -> tuple[str, bool]:
    """Return (text_to_inspect, schema_mismatch) for a harness config file."""
    if harness != "antigravity":
        return text, False
    return antigravity_status_text(text, MARKERS)


def _guard_health_status(home: Path | None = None, *, now: float | None = None) -> dict[str, Any]:
    """Counts-only health + harness state without making any local-server network probe."""
    root = home or Path.home()
    health = _audit_health(_state_path() / "audit.jsonl", now=now)
    last = health["last_call"]
    harnesses: dict[str, Any] = {}
    for h in HARNESSES:
        path = root / hook_config(h)["path"]
        raw_text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
        text, schema_mismatch = _harness_status_text(h, raw_text)
        m = re.search(r"(?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook[^\"]*--mode (\w+)", text)
        b = re.search(r"(?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook[^\"]*--backend (\w+)", text)
        harnesses[h] = {"installed": MARKER in text, "mode": m.group(1) if m else None,
                        "backend": b.group(1) if b else None, "last_call": last.get(h),
                        # Before 0.2.8 the command could import code from the project folder.
                        "reinstall_needed": schema_mismatch or bool(re.search(r"-m (?:dark_arbor_tool_guard|dark_arbor_guard|guard)\.hook", text))}
    return {
        "installed": {h: v["installed"] for h, v in harnesses.items()},
        "harnesses": harnesses,
        "api_key_set": bool(hosted_api_key()),
        "health_reporter_installed": health_report.health_reporter_installed(root),
        "audit_events": health["audit_events"],
        "recent_calls": health["recent_calls"],
        "recent_calls_failed": health["recent_calls_failed"],
        "recent_errors": health["recent_errors"],
        "last_verdict_at": health["last_verdict_at"],
        "window_seconds": health["window_seconds"],
        "window_calls": health["window_calls"],
        "window_scorable_calls": health["window_scorable_calls"],
        "window_verdicts": health["window_verdicts"],
        "window_calls_failed": health["window_calls_failed"],
        "window_verdict_share": health["window_verdict_share"],
        "window_errors": health["window_errors"],
    }


def guard_status(home: Path | None = None, *, now: float | None = None) -> dict[str, Any]:
    root = home or Path.home()
    base = _guard_health_status(root, now=now)
    url = server.local_url()
    return {
        **base,
        "local_url": url,
        "local_server": "live" if server.server_is_live(url) else "unreachable",
        "server_agent_installed": server.server_agent_installed(root),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dark-arbor-tool-guard", description="Install and manage Dark Arbor Tool Guard hooks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inst = sub.add_parser("install", help="Install pre-execution guard hooks.", allow_abbrev=False)
    p_inst.add_argument("--harness", choices=(*HARNESSES, "all"), default="all")
    p_inst.add_argument("--backend", choices=BACKENDS, default="api")
    p_inst.add_argument("--mode", choices=("enforce", "shadow"), default="shadow")
    p_inst.add_argument("--max-strikes", type=int, default=3)
    p_inst.add_argument(
        "--fail-closed",
        action="store_true",
        default=False,
        help="Emit Claude Code PreToolUse onFailure='block' (requires --harness claude --mode enforce; Claude Code >= v2.1.295).",
    )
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

    p_rep = sub.add_parser("report-health", help="Send counts-only guard health to a router or install a periodic reporter.")
    p_rep.add_argument("action", nargs="?", choices=("send", "install", "uninstall"), default="send")
    p_rep.add_argument("--url", type=str, default=None, help="HTTPS health report endpoint URL (or DARK_ARBOR_HEALTH_URL).")
    p_rep.add_argument("--machine-id", type=str, default=None, help="Machine slug (default: DARK_ARBOR_HEALTH_MACHINE_ID or hostname).")
    p_rep.add_argument("--factory", type=str, default=None, help="Optional routing group/factory slug (or DARK_ARBOR_HEALTH_FACTORY).")
    p_rep.add_argument("--token-file", type=Path, default=None, help="Bearer token file (0600, default: ~/.config/dark-arbor/health_token).")
    p_rep.add_argument("--ttl", type=int, default=None,
                       help=f"Staleness TTL in seconds (default: {health_report.DEFAULT_TTL_SECONDS}).")
    p_rep.add_argument("--interval", type=int, default=None,
                       help=f"Periodic report interval in seconds for install (default: {health_report.DEFAULT_INTERVAL_SECONDS}).")
    p_rep.add_argument("--dry-run", action="store_true", help="Print payload or install plan without sending or modifying agents.")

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
        try:
            proxy = MCPGuardProxy(
                server_name=args.server_name,
                command=cmd,
                backend=args.backend,
                mode=args.mode,
                model=args.model,
            )
        except ValueError as exc:
            ap.exit(1, f"error: {exc}\n")
        return proxy.run()
    if args.cmd == "status":
        print(json.dumps(guard_status(), indent=2, sort_keys=True))
        return 0
    if args.cmd == "report-health":
        if args.action == "send" and args.interval is not None:
            ap.error("--interval only applies to `report-health install`")
        if args.action == "uninstall" and any(
            v is not None for v in (args.url, args.machine_id, args.factory, args.token_file, args.ttl, args.interval)
        ):
            ap.error("`report-health uninstall` only accepts --dry-run")
        ttl = health_report.DEFAULT_TTL_SECONDS if args.ttl is None else args.ttl
        interval = health_report.DEFAULT_INTERVAL_SECONDS if args.interval is None else args.interval
        try:
            if args.action == "uninstall":
                res: Any = health_report.uninstall_health_reporter(dry_run=args.dry_run)
            elif args.action == "install":
                url = args.url if args.url is not None else (os.environ.get("DARK_ARBOR_HEALTH_URL") or "").strip()
                res = health_report.install_health_reporter(
                    url=url,
                    machine_id=args.machine_id,
                    factory=args.factory,
                    interval_seconds=interval,
                    ttl_seconds=ttl,
                    token_file=args.token_file,
                    dry_run=args.dry_run,
                )
            else:
                payload = health_report.build_health_payload(
                    status=_guard_health_status(),
                    machine_id=args.machine_id,
                    factory=args.factory,
                    ttl_seconds=ttl,
                )
                if args.dry_run:
                    res = payload
                else:
                    res = health_report.send_health_report(
                        payload,
                        url=args.url,
                        token_file=args.token_file,
                    )
        except (OSError, RuntimeError, ValueError) as exc:
            ap.exit(1, f"error: {exc}\n")
        print(json.dumps(res, indent=2, sort_keys=True))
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
    hook_args = (
        dict(backend=args.backend, mode=args.mode, max_strikes=args.max_strikes, fail_closed=args.fail_closed)
        if args.cmd == "install"
        else {}
    )
    server_installed = False
    try:
        if args.cmd == "install":
            if args.backend == "both" and args.mode == "enforce":
                ap.error("--backend both only compares the models; use api, local or cascade to enforce")
            if args.fail_closed and args.mode != "enforce":
                ap.error("--fail-closed requires --mode enforce (shadow mode must stay fail-open)")
            if args.fail_closed and args.harness != "claude":
                ap.error("--fail-closed (onFailure: block) is only supported with --harness claude")
            if args.model and args.backend == "api":
                ap.error("--model only applies to the local and cascade backends")
            install_harnesses(targets, **hook_args, dry_run=True)  # validate every config file first
            res = []
            if args.model or args.backend != "api":
                # Auto-download default 0.8B GGUF when --model is omitted and bring server up before writing hooks.
                res.append(server.install_server(args.model, ctx_size=args.ctx_size, dry_run=args.dry_run))
                server_installed = not args.dry_run
            res = install_harnesses(targets, **hook_args, dry_run=args.dry_run) + res
            print(json.dumps(res, indent=2))
            return 0
        res = uninstall_harnesses(targets, dry_run=args.dry_run)
    except _RollbackError as exc:
        ap.exit(1, f"error: {exc}\n")
    except (ValueError, OSError, RuntimeError) as exc:
        suffix = "The local server was installed, but hooks were not changed.\n" if server_installed else "Nothing was changed.\n"
        ap.exit(1, f"error: {exc}\n{suffix}")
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

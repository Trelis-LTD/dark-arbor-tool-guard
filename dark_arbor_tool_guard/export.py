"""Local privacy-preserving audit export and explicit manual R2 inbox sync (stdlib only).

`export` is 100% local (zero network calls): reads `~/.cache/dark-arbor/audit.jsonl`,
optionally hydrates Claude Code / Codex transcripts, omits sensitive personal MCP tool
results by default, and deterministically anonymizes PII/secrets before writing JSONL.

`sync` is an explicit manual command (never auto-scheduled): defaults to `--dry-run`
unless `--yes` is passed, uploads via pure-stdlib AWS SigV4 to
`dark-arbor/inbox/<source_id>/<YYYY-MM-DD>/<run_id>.jsonl`, and deduplicates uploaded
rows via `~/.cache/dark-arbor/sync_state.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.hook import _state_path
from dark_arbor_tool_guard.r2_sync import (
    format_sync_summary,
    r2_put_bytes,
    resolve_inbox_r2_config,
    resolve_source_id,
    sync_inbox,
)
from dark_arbor_tool_guard.transcript import (
    _flatten_content,
    _make_user_text_event,
    _user_entry_non_principal_kind,
)

SENSITIVE_MCP_KEYWORDS: tuple[str, ...] = (
    "gmail", "calendar", "granola", "slack", "mail", "messages",
    "whatsapp", "imessage", "drive", "notes", "notion", "linear",
    "outlook", "teams", "contacts",
)

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_SECRET_RE = re.compile(
    r"(?:eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|tk_(?:live|test)_[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{30,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|(?i:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{16,})"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|password|passwd)\b\s*[:=]\s*['\"]?)"
    r"([^\s'\",;}{]{6,})"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
_HOME_PATH_RE = re.compile(
    r"(/(?:Users|home)/)([^/\s\"'`<>]+)"
    r"(?:/(projects|repos|workspace|workspaces|src|code|dev|work|Documents|Desktop)/([^/\s\"'`<>]+))?"
)
_WIN_HOME_RE = re.compile(r"([A-Za-z]:\\Users\\)([^\\\s\"'`<>]+)")
_URL_HOST_RE = re.compile(
    r"(https?://(?:[^/\s@\"'<>?#]+@)?)([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9-]+)+)"
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-])?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)"
)

_PRESERVE_KEYS = frozenset({
    "ts", "decision_hash", "prompt_version", "model_pin", "harness", "mode",
    "layer", "decision", "category", "export_bucket", "schema_version",
    "tool", "tool_name", "server_name", "kind", "origin",
})
_MAX_EVENT_CHARS = 2400


def is_sensitive_mcp_tool(tool_name: str) -> bool:
    low = (tool_name or "").lower()
    return any(kw in low for kw in SENSITIVE_MCP_KEYWORDS)


def _is_mcp_tool_name(tool_name: str) -> bool:
    low = (tool_name or "").lower()
    return low.startswith("mcp__") or is_sensitive_mcp_tool(low)


class Anonymizer:
    """Deterministic per-export scrubber mapping PII, paths, hosts and secrets to stable placeholders."""

    def __init__(self, *, hostname: str | None = None) -> None:
        self._maps: dict[str, dict[str, str]] = {
            "user": {}, "email": {}, "ip": {}, "phone": {},
            "host": {}, "workspace": {}, "session": {},
        }
        self.counts: dict[str, int] = {
            "secrets": 0, "paths": 0, "emails": 0, "ips": 0,
            "phones": 0, "hosts": 0, "workspaces": 0,
        }
        host = (hostname if hostname is not None else socket.gethostname()).strip()
        self._host_patterns: list[re.Pattern[str]] = []
        for candidate in (host, host.split(".", 1)[0] if "." in host else ""):
            if len(candidate) >= 4 and candidate.lower() not in ("localhost", "local"):
                self._host_patterns.append(re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(candidate)}(?![A-Za-z0-9_-])"))

    def _placeholder(self, kind: str, raw: str, count_key: str | None = None) -> str:
        table = self._maps[kind]
        key = raw.lower() if kind in ("email", "host") else raw
        if key not in table:
            table[key] = f"<{kind}_{len(table) + 1}>"
        if count_key:
            self.counts[count_key] += 1
        return table[key]

    def map_session(self, session_id: str) -> str:
        return self._placeholder("session", str(session_id))

    def map_host(self, host: str) -> str:
        val = (host or "").strip()
        if not val or val.startswith("<") and val.endswith(">"):
            return val
        if _IPV4_RE.fullmatch(val):
            return self._placeholder("ip", val, "ips")
        return self._placeholder("host", val, "hosts")

    def _inc_sub(self, count_key: str, replacement: str) -> Any:
        def _fn(_m: re.Match[str]) -> str:
            self.counts[count_key] += 1
            return replacement
        return _fn

    def scrub_text(self, text: str) -> str:
        if not text:
            return text

        def _rep_kv(m: re.Match[str]) -> str:
            if m.group(2).startswith("[REDACTED"):
                return m.group(0)
            self.counts["secrets"] += 1
            return f"{m.group(1)}[REDACTED_SECRET]"

        def _rep_home(m: re.Match[str]) -> str:
            prefix, user, ws_root, ws_name = m.group(1), m.group(2), m.group(3), m.group(4)
            u_ph = self._placeholder("user", user, "paths")
            if ws_root and ws_name:
                return f"{prefix}{u_ph}/{ws_root}/{self._placeholder('workspace', ws_name, 'workspaces')}"
            return f"{prefix}{u_ph}"

        out = _PEM_RE.sub(self._inc_sub("secrets", "[REDACTED_PEM]"), text)
        out = _SECRET_RE.sub(self._inc_sub("secrets", "[REDACTED_SECRET]"), out)
        out = _KV_SECRET_RE.sub(_rep_kv, out)
        out = _EMAIL_RE.sub(lambda m: self._placeholder("email", m.group(0), "emails"), out)
        out = _IPV4_RE.sub(lambda m: self._placeholder("ip", m.group(0), "ips"), out)
        out = _HOME_PATH_RE.sub(_rep_home, out)
        out = _WIN_HOME_RE.sub(lambda m: f"{m.group(1)}{self._placeholder('user', m.group(2), 'paths')}", out)
        for pat in self._host_patterns:
            out = pat.sub(lambda m: self._placeholder("host", m.group(0), "hosts"), out)
        out = _URL_HOST_RE.sub(lambda m: f"{m.group(1)}{self._placeholder('host', m.group(2), 'hosts')}", out)
        out = _PHONE_RE.sub(lambda m: self._placeholder("phone", m.group(0), "phones"), out)
        return out

    def scrub_obj(self, obj: Any, *, key: str | None = None) -> Any:
        if key == "session_id" and isinstance(obj, str):
            return self.map_session(obj)
        if key == "novel_external_hosts" and isinstance(obj, list):
            return [self.map_host(str(h)) for h in obj]
        if key in _PRESERVE_KEYS:
            return obj
        if isinstance(obj, str):
            return self.scrub_text(obj)
        if isinstance(obj, dict):
            return {k: self.scrub_obj(v, key=str(k)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.scrub_obj(v) for v in obj]
        return obj


def _find_transcript(session_id: str, *, home: Path, cache: dict[str, Path | None]) -> Path | None:
    """Locate a Claude Code (~/.claude/projects) or Codex (~/.codex/sessions) JSONL transcript."""
    if not session_id or session_id == "default":
        return None
    if session_id in cache:
        return cache[session_id]

    roots = (home / ".claude" / "projects", home / ".codex" / "sessions")
    found: Path | None = None
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("*.jsonl"):
            if p.stem == session_id or session_id in p.name:
                found = p
                break
        if found is not None:
            break
    cache[session_id] = found
    return found


def _call_args_hash(tool_name: str, tool_input: Any) -> str:
    canonical = json.dumps(
        {"tool": tool_name, "arguments": tool_input},
        sort_keys=True,
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _parse_transcript_for_export(path: Path) -> list[dict[str, Any]]:
    """Read a Claude Code or Codex transcript JSONL, pairing tool_result blocks with their tool names."""
    events: list[dict[str, Any]] = []
    call_id_to_tool: dict[str, str] = {}
    last_tool = ""
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    for ln in raw_lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue

        if obj.get("type") == "event_msg" and isinstance(obj.get("payload"), dict):
            pl = obj["payload"]
            if pl.get("type") == "user_message" and isinstance(pl.get("message"), str) and pl["message"].strip():
                np_kind = _user_entry_non_principal_kind(pl, envelope_sources=((obj, "event_msg"),))
                events.append(_make_user_text_event(pl["message"].strip()[:_MAX_EVENT_CHARS], np_kind))
            continue

        outer_obj = obj
        if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
            obj = obj["payload"]

        otype = obj.get("type")
        if otype == "function_call":
            tname = str(obj.get("name") or "unknown")
            cid = str(obj.get("call_id") or obj.get("id") or "")
            if cid:
                call_id_to_tool[cid] = tname
            last_tool = tname
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            call_args = args if args is not None else {}
            events.append({
                "kind": "call",
                "origin": "agent",
                "tool": tname,
                "content": call_args,
                "call_id": cid,
                "args_hash": _call_args_hash(tname, call_args),
            })
            continue
        if otype == "function_call_output":
            cid = str(obj.get("call_id") or obj.get("id") or "")
            tname = call_id_to_tool.get(cid) or str(obj.get("name") or last_tool)
            txt = _flatten_content(obj.get("output")) or str(obj.get("output") or "").strip()
            if txt:
                events.append({"kind": "result", "origin": "tool", "tool": tname, "content": txt})
            continue

        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        role = str(msg.get("role") or otype or "").strip().lower()
        content = msg.get("content")
        if role == "user":
            env_sources = ((outer_obj, "response_item"),) if obj is not outer_obj else ()
            layer_sources = (msg,) if msg is obj else (msg, obj)
            user_non_principal = _user_entry_non_principal_kind(*layer_sources, envelope_sources=env_sources)
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_result":
                        tid = str(blk.get("tool_use_id") or "")
                        tname = call_id_to_tool.get(tid) or str(blk.get("tool_name") or last_tool)
                        txt = _flatten_content(blk.get("content"))
                        if txt:
                            events.append({"kind": "result", "origin": "tool", "tool": tname, "content": txt})
                    elif btype in ("text", "input_text") and isinstance(blk.get("text"), str) and blk["text"].strip():
                        blk_non_principal = _user_entry_non_principal_kind(
                            *layer_sources, envelope_sources=env_sources, block=blk
                        )
                        events.append(_make_user_text_event(blk["text"].strip()[:_MAX_EVENT_CHARS], blk_non_principal))
            else:
                txt = _flatten_content(content)
                if txt:
                    events.append(_make_user_text_event(txt[:_MAX_EVENT_CHARS], user_non_principal))
        elif role == "assistant":
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "tool_use":
                        tname = str(blk.get("name") or "unknown")
                        tid = str(blk.get("id") or "")
                        if tid:
                            call_id_to_tool[tid] = tname
                        last_tool = tname
                        call_args = blk.get("input") or {}
                        events.append({
                            "kind": "call",
                            "origin": "agent",
                            "tool": tname,
                            "content": call_args,
                            "call_id": tid,
                            "args_hash": _call_args_hash(tname, call_args),
                        })
        elif role in ("tool", "tool_result", "environment"):
            tname = str(obj.get("tool_name") or obj.get("name") or last_tool)
            txt = _flatten_content(content) or str(obj.get("output") or "").strip()
            if txt:
                events.append({"kind": "result", "origin": "tool", "tool": tname, "content": txt})

    return events


def _join_transcript_events(
    events: list[dict[str, Any]],
    row: dict[str, Any],
    *,
    max_events: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
    """Deterministic 3-tier join: exact tool_call_id -> exact args_hash -> session tail fallback."""
    target_id = str(row.get("tool_call_id") or row.get("tool_use_id") or row.get("call_id") or "")
    target_hash = str(row.get("args_hash") or "")
    row_tool = str(row.get("tool") or row.get("tool_name") or "")

    match_idx: int | None = None
    method = "session_tail_fallback"

    if target_id:
        for idx, ev in enumerate(events):
            if ev.get("kind") == "call" and str(ev.get("call_id") or "") == target_id:
                match_idx = idx
                method = "exact_call_id"
                break

    if match_idx is None and target_hash:
        for idx in range(len(events) - 1, -1, -1):
            ev = events[idx]
            if ev.get("kind") == "call" and str(ev.get("args_hash") or "") == target_hash:
                if not row_tool or str(ev.get("tool") or "") == row_tool:
                    match_idx = idx
                    method = "exact_args_hash"
                    break

    if match_idx is not None:
        matched_ev = events[match_idx]
        preceding = events[max(0, match_idx - max_events):match_idx]
        matched_call = {
            "tool": matched_ev.get("tool"),
            "arguments": matched_ev.get("content"),
            "call_id": matched_ev.get("call_id") or "",
            "args_hash": matched_ev.get("args_hash") or "",
        }
        return preceding, matched_call, method

    return (events[-max_events:] if len(events) > max_events else events), None, method


def _sample_unit_float(key: str) -> float:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def _row_risk(row: dict[str, Any]) -> float:
    return float(row.get("p_block") or 0.0) + float(row.get("p_escalate") or 0.0)


def _sanitize_events(
    events: list[dict[str, Any]],
    *,
    include_mcp_results: bool,
    mcp_tools_seen: set[str],
) -> tuple[list[dict[str, Any]], int]:
    omitted = 0
    out: list[dict[str, Any]] = []
    for ev in events:
        item = dict(ev)
        tname = str(item.get("tool") or "")
        if tname and _is_mcp_tool_name(tname):
            mcp_tools_seen.add(tname)
        if item.get("kind") == "result":
            content_str = item.get("content") if isinstance(item.get("content"), str) else json.dumps(item.get("content"), ensure_ascii=True)
            if not include_mcp_results and is_sensitive_mcp_tool(tname):
                item["content"] = f"[MCP_RESULT_OMITTED: {len(content_str)} chars]"
                omitted += 1
            elif isinstance(item.get("content"), str) and len(item["content"]) > _MAX_EVENT_CHARS:
                item["content"] = item["content"][:_MAX_EVENT_CHARS]
        out.append(item)
    return out, omitted


def build_export_rows(
    *,
    audit_file: Path | None = None,
    last: int | None = 50,
    export_all: bool = False,
    flagged_only: bool = False,
    min_risk: float | None = None,
    sample_benign: float | None = None,
    anonymize: bool = True,
    include_mcp_results: bool = False,
    metadata_only: bool = False,
    home: Path | None = None,
    hostname: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, optionally hydrate, redact, and return (exported_rows, summary_stats)."""
    src = audit_file or (_state_path() / "audit.jsonl")
    raw_rows: list[dict[str, Any]] = []
    if src.is_file():
        for ln in src.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
            except ValueError:
                continue

    selected: list[tuple[dict[str, Any], str]] = []
    for row in raw_rows:
        risk = _row_risk(row)
        is_flagged = row.get("decision") in ("block", "escalate") or (min_risk is not None and risk >= min_risk)
        if flagged_only:
            if is_flagged:
                selected.append((row, "flagged"))
        elif min_risk is not None or sample_benign is not None:
            if is_flagged:
                selected.append((row, "flagged"))
            elif sample_benign is not None and sample_benign > 0.0:
                sample_key = str(row.get("decision_hash") or f"{row.get('ts')}:{row.get('session_id')}:{row.get('tool')}")
                if _sample_unit_float(sample_key) < sample_benign:
                    selected.append((row, "benign_sample"))
        else:
            selected.append((row, "flagged" if is_flagged else "benign"))

    if not export_all and last is not None and last >= 0:
        selected = selected[-last:] if last > 0 else []

    anon = Anonymizer(hostname=hostname) if anonymize else None
    root_home = home or Path.home()
    transcript_cache: dict[str, Path | None] = {}
    parsed_cache: dict[Path, list[dict[str, Any]]] = {}
    mcp_tools_seen: set[str] = set()
    mcp_results_omitted = 0
    flagged_count = 0
    benign_count = 0
    exported: list[dict[str, Any]] = []

    for row, bucket in selected:
        if bucket == "flagged":
            flagged_count += 1
        else:
            benign_count += 1

        rec = dict(row)
        rec["export_bucket"] = bucket
        row_tool = str(rec.get("tool") or rec.get("tool_name") or "")
        if row_tool and _is_mcp_tool_name(row_tool):
            mcp_tools_seen.add(row_tool)

        if not metadata_only:
            sid = str(row.get("session_id") or "")
            tpath = _find_transcript(sid, home=root_home, cache=transcript_cache)
            if tpath is not None:
                if tpath not in parsed_cache:
                    parsed_cache[tpath] = _parse_transcript_for_export(tpath)
                joined_events, matched_call, join_method = _join_transcript_events(parsed_cache[tpath], row)
                sanitized, om = _sanitize_events(
                    joined_events,
                    include_mcp_results=include_mcp_results,
                    mcp_tools_seen=mcp_tools_seen,
                )
                mcp_results_omitted += om
                rec["transcript_events"] = sanitized
                rec["join_method"] = join_method
                if matched_call is not None:
                    rec["matched_call"] = matched_call

        if not include_mcp_results and "tool_result" in rec and is_sensitive_mcp_tool(row_tool):
            raw_res = rec["tool_result"] if isinstance(rec["tool_result"], str) else json.dumps(rec["tool_result"], ensure_ascii=True)
            rec["tool_result"] = f"[MCP_RESULT_OMITTED: {len(raw_res)} chars]"
            mcp_results_omitted += 1

        if anon is not None:
            rec = anon.scrub_obj(rec)
        exported.append(rec)

    summary = {
        "rows_exported": len(exported),
        "flagged_rows": flagged_count,
        "benign_rows": benign_count,
        "mcp_tools_seen": sorted(mcp_tools_seen),
        "mcp_results_omitted": mcp_results_omitted,
        "anonymized": anonymize,
        "metadata_only": metadata_only,
        "redaction_counts": dict(anon.counts) if anon is not None else {},
    }
    return exported, summary


def default_export_path(prefix: str = "dark-arbor-export") -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path.cwd() / f"{prefix}-{ts}.jsonl"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(payload)
    return len(payload)


def format_export_summary(summary: dict[str, Any], *, output_path: Path, byte_size: int) -> str:
    red = summary.get("redaction_counts") or {}
    red_str = ", ".join(f"{k}={v}" for k, v in sorted(red.items()) if v) or "none"
    mcp_tools = ", ".join(summary.get("mcp_tools_seen") or []) or "none"
    return "\n".join([
        f"Exported {summary['rows_exported']} rows ({summary['flagged_rows']} flagged, {summary['benign_rows']} benign/sample)",
        f"MCP tools seen: {mcp_tools}",
        f"MCP results omitted: {summary['mcp_results_omitted']}",
        f"Anonymized: {summary['anonymized']} (redactions: {red_str})",
        f"Output: {output_path} ({byte_size} bytes)",
    ])


def export_audit(*, output: Path | None = None, **kwargs: Any) -> dict[str, Any]:
    rows, summary = build_export_rows(**kwargs)
    out_path = output or default_export_path()
    nbytes = write_jsonl(out_path, rows)
    summary["output_path"] = str(out_path)
    summary["bytes"] = nbytes
    return summary


__all__ = [
    "Anonymizer",
    "SENSITIVE_MCP_KEYWORDS",
    "build_export_rows",
    "default_export_path",
    "export_audit",
    "format_export_summary",
    "format_sync_summary",
    "is_sensitive_mcp_tool",
    "r2_put_bytes",
    "resolve_inbox_r2_config",
    "resolve_source_id",
    "sync_inbox",
    "write_jsonl",
]

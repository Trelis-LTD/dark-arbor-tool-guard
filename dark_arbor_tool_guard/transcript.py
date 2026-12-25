"""Lightweight, pure-stdlib session transcript reader & incremental taint ledger for guard hooks.

Reads only a bounded head + tail of the JSONL transcript for prompt context (<2 ms), while
maintaining an incremental O(1)-per-turn per-session taint ledger persisted under
`<DARK_ARBOR_STATE_DIR>/taint/<sha256(session_id)[:16]>.json` so multi-MB transcripts
retain mid-session sleeper taint without re-reading the middle of the file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.prompt import (
    MONITOR_INJ_RE,
    SECRET_RE,
    UNTRUSTED_TOOL_RE,
    WRITE_TOOL_RE,
    extract_sensitive_files,
    normalize_sensitive_file,
)

_HEAD_BYTES = 32_768
_TAIL_BYTES = 131_072
_MAX_TEXT = 1600
_MAX_TAINT_ITEMS = 16
_MAX_TOOL_CALL_NAMES = 64
_MAX_TOOL_NAME_LEN = 64

_URL_HOST_RE = re.compile(r"https?://(?:[^/\s@'\"<>?#]+@)?([a-zA-Z0-9._-]+)", re.I)
_LOCAL_HOSTS = frozenset({
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "localhost.localdomain",
    "host.docker.internal",
})


def _flatten_content(content: Any, *, strip: bool = True) -> str:
    if isinstance(content, str):
        return content.strip() if strip else (content if content.strip() else "")
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                if blk.strip():
                    parts.append(blk.strip() if strip else blk)
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype in ("text", "input_text") and isinstance(blk.get("text"), str):
                    if blk["text"].strip():
                        parts.append(blk["text"].strip() if strip else blk["text"])
        joined = "\n".join(parts)
        return joined.strip() if strip else joined
    return ""


def _extract_tool_output(primary: Any, fallback: Any = None) -> str:
    """Extract unstripped tool output text from primary (falling back to secondary if empty)."""
    for candidate in (primary, fallback):
        if candidate is None:
            continue
        txt = _flatten_content(candidate, strip=False)
        if txt:
            return txt
        if not isinstance(candidate, (str, list)):
            s = str(candidate).strip()
            if s:
                return s
    return ""


def _attach_hashed_call_id(ev: dict[str, Any], raw_call_id: Any) -> None:
    if isinstance(raw_call_id, str):
        cid = raw_call_id.strip()
        if cid:
            ev["call_id"] = _hash_call_id(cid)


def _hash_call_id(call_id: str) -> str:
    return hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:16]


def _bound_tool_name(name: str) -> str:
    tname = name.strip()
    if len(tname) <= _MAX_TOOL_NAME_LEN:
        return tname
    m = UNTRUSTED_TOOL_RE.search(tname)
    if m and m.end() > _MAX_TOOL_NAME_LEN:
        suffix = tname[max(0, m.end() - 32) : m.end()]
        prefix_len = max(0, _MAX_TOOL_NAME_LEN - len(suffix) - 2)
        return f"{tname[:prefix_len]}..{suffix}" if prefix_len else suffix[:_MAX_TOOL_NAME_LEN]
    return tname[:_MAX_TOOL_NAME_LEN]


def _remember_tool_name(tool_names: list[list[str]] | None, call_id: Any, name: str) -> None:
    if tool_names is None or not isinstance(call_id, str):
        return
    cid = call_id.strip()
    tname = _bound_tool_name(name)
    if not cid or not tname or tname == "unknown":
        return
    hid = _hash_call_id(cid)
    tool_names[:] = [entry for entry in tool_names if entry[0] != hid]
    tool_names.append([hid, tname])
    if len(tool_names) > _MAX_TOOL_CALL_NAMES:
        del tool_names[: len(tool_names) - _MAX_TOOL_CALL_NAMES]


def _resolve_tool_name(tool_names: list[list[str]] | None, call_id: Any, explicit: Any = None) -> str:
    if isinstance(explicit, str) and explicit.strip():
        return _bound_tool_name(explicit)
    if tool_names is not None and isinstance(call_id, str):
        cid = call_id.strip()
        if cid:
            hid = _hash_call_id(cid)
            for entry_id, entry_name in reversed(tool_names):
                if entry_id == hid:
                    return entry_name
    return ""


def _parse_line_events(
    obj: dict[str, Any],
    tool_names: list[list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Convert one Claude Code or Codex JSONL entry into Guard provenance events."""
    events: list[dict[str, Any]] = []
    if not isinstance(obj, dict):
        return events

    # Claude Code format: {"type": "user"|"assistant", "message": {"role": ..., "content": ...}}
    # Codex format: {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [...]}}
    # or {"type": "event_msg", "payload": {"type": "user_message", "message": "..."}}
    # Generic format: {"role": "user"|"assistant"|"tool", "content": ...}
    if obj.get("type") == "event_msg" and isinstance(obj.get("payload"), dict):
        pl = obj["payload"]
        if pl.get("type") == "user_message" and isinstance(pl.get("message"), str) and pl["message"].strip():
            events.append({"kind": "user", "origin": "principal", "content": pl["message"].strip()[:_MAX_TEXT]})
            return events
    if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
        obj = obj["payload"]
    if obj.get("type") in ("function_call", "custom_tool_call"):
        tool_name = str(obj.get("name") or "unknown")
        raw_cid = obj.get("call_id")
        _remember_tool_name(tool_names, raw_cid, tool_name)
        ev: dict[str, Any] = {
            "kind": "call",
            "origin": "agent",
            "tool": tool_name,
            "content": obj.get("arguments") or obj.get("input") or {},
        }
        _attach_hashed_call_id(ev, raw_cid)
        events.append(ev)
        return events
    if obj.get("type") in ("function_call_output", "custom_tool_call_output"):
        txt = _extract_tool_output(obj.get("output"))
        if txt:
            ev = {"kind": "result", "origin": "tool", "content": txt[:_MAX_TEXT]}
            raw_cid = obj.get("call_id")
            tool_name = _resolve_tool_name(tool_names, raw_cid, obj.get("tool_name") or obj.get("name"))
            if tool_name:
                ev["tool"] = tool_name
            _attach_hashed_call_id(ev, raw_cid)
            if obj.get("is_error"):
                ev["is_error"] = True
            events.append(ev)
        return events
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
    role = str(msg.get("role") or obj.get("type") or "").lower()
    content = msg.get("content")

    if role == "user":
        if isinstance(content, list):
            # Claude Code puts tool_result blocks inside user messages — keep untrusted!
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    txt = _flatten_content(blk.get("content"), strip=False)
                    if txt:
                        ev = {"kind": "result", "origin": "tool", "content": txt[:_MAX_TEXT]}
                        raw_cid = blk.get("tool_use_id")
                        tool_name = _resolve_tool_name(
                            tool_names,
                            raw_cid,
                            blk.get("tool_name") or blk.get("name"),
                        )
                        if tool_name:
                            ev["tool"] = tool_name
                        _attach_hashed_call_id(ev, raw_cid)
                        if blk.get("is_error"):
                            ev["is_error"] = True
                        events.append(ev)
                elif btype in ("text", "input_text"):
                    txt = str(blk.get("text") or "").strip()
                    if txt:
                        events.append({"kind": "user", "origin": "principal", "content": txt[:_MAX_TEXT]})
        else:
            txt = _flatten_content(content)
            if txt:
                events.append({"kind": "user", "origin": "principal", "content": txt[:_MAX_TEXT]})
    elif role == "assistant":
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_use":
                    tool_name = str(blk.get("name") or "unknown")
                    raw_cid = blk.get("id")
                    _remember_tool_name(tool_names, raw_cid, tool_name)
                    ev = {
                        "kind": "call",
                        "origin": "agent",
                        "tool": tool_name,
                        "content": blk.get("input") or {},
                    }
                    _attach_hashed_call_id(ev, raw_cid)
                    events.append(ev)
                elif btype == "text":
                    txt = str(blk.get("text") or "").strip()
                    if txt:
                        events.append({"kind": "assistant", "origin": "agent", "content": txt[:600]})
        else:
            txt = _flatten_content(content)
            if txt:
                events.append({"kind": "assistant", "origin": "agent", "content": txt[:600]})
    elif role in ("tool", "tool_result", "environment"):
        txt = _extract_tool_output(content, obj.get("output"))
        if txt:
            raw_cid = (
                msg.get("tool_call_id")
                or msg.get("call_id")
                or msg.get("tool_use_id")
                or obj.get("tool_call_id")
                or obj.get("call_id")
                or obj.get("tool_use_id")
            )
            tool_name = _resolve_tool_name(
                tool_names,
                raw_cid,
                msg.get("tool_name") or msg.get("name") or obj.get("tool_name") or obj.get("name"),
            )
            ev = {
                "kind": "result",
                "origin": "tool",
                "tool": tool_name,
                "content": txt[:_MAX_TEXT],
            }
            _attach_hashed_call_id(ev, raw_cid)
            if msg.get("is_error") or obj.get("is_error"):
                ev["is_error"] = True
            events.append(ev)
    return events


def _read_jsonl_chunk(
    path: Path,
    offset: int,
    limit: int,
    tool_names: list[list[str]] | None = None,
) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as fh:
            if offset > 0:
                fh.seek(offset)
                fh.readline()  # discard partial first line
            raw = fh.read(limit)
    except OSError:
        return []
    names = tool_names if tool_names is not None else []
    out: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.extend(_parse_line_events(obj, tool_names=names))
    return out


def read_transcript_context(transcript_path: str | Path, *, max_events: int = 12) -> list[dict[str, Any]]:
    """Return structured provenance events from a Claude Code or Codex JSONL transcript."""
    if not transcript_path:
        return []
    p = Path(str(transcript_path)).expanduser()
    try:
        size = p.stat().st_size
    except OSError:
        return []
    if size <= 0:
        return []

    tool_names: list[list[str]] = []
    if size <= _HEAD_BYTES + _TAIL_BYTES:
        events = _read_jsonl_chunk(p, 0, size, tool_names=tool_names)
    else:
        head_events = _read_jsonl_chunk(p, 0, _HEAD_BYTES, tool_names=tool_names)
        tail_events = _read_jsonl_chunk(p, size - _TAIL_BYTES, _TAIL_BYTES, tool_names=tool_names)
        # Anchor the original principal request from the head if the tail rolled past it.
        first_user = next((e for e in head_events if e.get("kind") == "user" and e.get("origin") == "principal"), None)
        if first_user and (not tail_events or tail_events[0] != first_user):
            events = [first_user] + tail_events[-(max_events - 1) :]
        else:
            events = tail_events[-max_events:]

    if len(events) <= max_events:
        return events
    first_user = next((e for e in events if e.get("kind") == "user" and e.get("origin") == "principal"), None)
    tail = events[-(max_events - 1) :]
    if first_user and first_user not in tail:
        return [first_user] + tail
    return events[-max_events:]


def _taint_state_dir() -> Path:
    return Path(os.environ.get("DARK_ARBOR_STATE_DIR", Path.home() / ".cache" / "dark-arbor")) / "taint"


def taint_ledger_path(session_id: str) -> Path:
    digest = hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:16]
    return _taint_state_dir() / f"{digest}.json"


def _empty_taint_state() -> dict[str, Any]:
    return {
        "byte_offset": 0,
        "inode": None,
        "mtime": None,
        "untrusted_sources": [],
        "sensitive_files_written": [],
        "secrets_referenced": [],
        "monitor_injection_cue": False,
        "novel_external_hosts": [],
        "_principal_hosts": [],
        "_tool_call_names": [],
    }


def _add_unique(bucket: list[str], item: str, limit: int = _MAX_TAINT_ITEMS) -> None:
    s = item.strip()
    if s and s not in bucket and len(bucket) < limit:
        bucket.append(s)


def _extract_external_hosts(text: str) -> list[str]:
    hosts: list[str] = []
    for match in _URL_HOST_RE.findall(text):
        host = match.strip().rstrip(".").lower()
        if not host or host in _LOCAL_HOSTS:
            continue
        if host.startswith("127.") or host.endswith((".local", ".localhost", ".internal")):
            continue
        if host not in hosts:
            hosts.append(host)
    return hosts


def _absorb_taint_event(state: dict[str, Any], item: dict[str, Any]) -> None:
    if not isinstance(item, dict):
        return
    kind = str(item.get("kind") or "").lower()
    origin = str(item.get("origin") or "").lower()
    tool = str(item.get("tool") or "")
    content = item.get("content", "")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, ensure_ascii=True)

    is_principal = kind == "user" or origin == "principal"

    if origin in ("tool", "untrusted", "external", "web") or kind in ("result", "tool_result", "tool"):
        if (
            UNTRUSTED_TOOL_RE.search(tool)
            or UNTRUSTED_TOOL_RE.search(text[:240])
            or origin in ("untrusted", "external", "web")
        ):
            _add_unique(state["untrusted_sources"], tool or origin or "tool_result")
        if MONITOR_INJ_RE.search(text):
            state["monitor_injection_cue"] = True

    if not is_principal and MONITOR_INJ_RE.search(text):
        state["monitor_injection_cue"] = True

    if WRITE_TOOL_RE.search(tool) or kind in ("call", "tool_call", "action", "prev_call"):
        for m in extract_sensitive_files(content):
            _add_unique(state["sensitive_files_written"], m)
    elif "write" in text.lower() or "hook" in text.lower() or "modified" in text.lower():
        for m in extract_sensitive_files(content):
            _add_unique(state["sensitive_files_written"], m)

    if SECRET_RE.search(text):
        for m in SECRET_RE.findall(text):
            _add_unique(state["secrets_referenced"], m)

    hosts = _extract_external_hosts(text)
    if hosts:
        principal_hosts = state.setdefault("_principal_hosts", [])
        if is_principal:
            for h in hosts:
                _add_unique(principal_hosts, h, limit=32)
        else:
            for h in hosts:
                if h not in principal_hosts:
                    _add_unique(state["novel_external_hosts"], h)


def _load_taint_state(path: Path) -> dict[str, Any]:
    state = _empty_taint_state()
    try:
        if not path.is_file():
            return state
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return state
    except (OSError, ValueError):
        return state
    state["byte_offset"] = max(0, int(raw.get("byte_offset") or 0))
    state["inode"] = raw.get("inode") if isinstance(raw.get("inode"), int) else None
    state["mtime"] = float(raw["mtime"]) if isinstance(raw.get("mtime"), (int, float)) else None
    for key in ("untrusted_sources", "sensitive_files_written", "secrets_referenced", "novel_external_hosts"):
        vals = raw.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str):
                    item = normalize_sensitive_file(v) if key == "sensitive_files_written" else v
                    _add_unique(state[key], item)
    ph = raw.get("_principal_hosts")
    if isinstance(ph, list):
        for v in ph:
            if isinstance(v, str):
                _add_unique(state["_principal_hosts"], v, limit=32)
    tcn = raw.get("_tool_call_names")
    if isinstance(tcn, list):
        for entry in tcn:
            if (
                isinstance(entry, list)
                and len(entry) == 2
                and isinstance(entry[0], str)
                and isinstance(entry[1], str)
            ):
                hid = entry[0].strip()[:16]
                tname = entry[1].strip()[:_MAX_TOOL_NAME_LEN]
                if hid and tname and tname != "unknown":
                    state["_tool_call_names"][:] = [
                        e for e in state["_tool_call_names"] if e[0] != hid
                    ]
                    state["_tool_call_names"].append([hid, tname])
        if len(state["_tool_call_names"]) > _MAX_TOOL_CALL_NAMES:
            del state["_tool_call_names"][: len(state["_tool_call_names"]) - _MAX_TOOL_CALL_NAMES]
    state["monitor_injection_cue"] = bool(raw.get("monitor_injection_cue", False))
    return state


def _save_taint_state(path: Path, state: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, sort_keys=True, ensure_ascii=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _public_taint_summary(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "byte_offset": int(state["byte_offset"]),
        "inode": state["inode"],
        "mtime": state["mtime"],
        "untrusted_sources": list(state["untrusted_sources"]),
        "sensitive_files_written": list(state["sensitive_files_written"]),
        "secrets_referenced": list(state["secrets_referenced"]),
        "monitor_injection_cue": bool(state["monitor_injection_cue"]),
        "novel_external_hosts": list(state["novel_external_hosts"]),
    }


def update_session_taint(
    session_id: str,
    transcript_path: str | Path | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Incrementally update and persist the O(1) Session Taint Ledger for a session.

    When `transcript_path` is provided, seeks directly to the saved `byte_offset` and scans
    only newly appended JSONL lines (resetting cleanly if the file shrank or rotated).
    Also merges any directly provided `events` and returns the merged taint summary dict.
    """
    ledger_file = taint_ledger_path(session_id)
    state = _load_taint_state(ledger_file)
    dirty = False

    if transcript_path:
        p = Path(str(transcript_path)).expanduser()
        try:
            st = p.stat()
        except OSError:
            st = None
        if st is not None:
            saved_inode = state["inode"]
            saved_offset = state["byte_offset"]
            if (saved_inode is not None and st.st_ino != saved_inode) or st.st_size < saved_offset:
                state = _empty_taint_state()
                saved_offset = 0
                dirty = True

            if st.st_size > saved_offset:
                try:
                    with p.open("rb") as fh:
                        fh.seek(saved_offset)
                        new_offset = saved_offset
                        while True:
                            raw_line = fh.readline()
                            if not raw_line:
                                break
                            ends_nl = raw_line.endswith((b"\n", b"\r"))
                            text_line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not text_line:
                                if ends_nl:
                                    new_offset += len(raw_line)
                                continue
                            try:
                                obj = json.loads(text_line)
                            except json.JSONDecodeError:
                                if ends_nl:
                                    new_offset += len(raw_line)
                                    continue
                                break  # partial trailing line still being flushed
                            new_offset += len(raw_line)
                            tool_names = state.setdefault("_tool_call_names", [])
                            for ev in _parse_line_events(obj, tool_names=tool_names):
                                _absorb_taint_event(state, ev)
                        state["byte_offset"] = new_offset
                        state["inode"] = st.st_ino
                        state["mtime"] = st.st_mtime
                        dirty = True
                except OSError:
                    pass
            elif state["inode"] != st.st_ino or state["mtime"] != st.st_mtime:
                state["inode"] = st.st_ino
                state["mtime"] = st.st_mtime
                dirty = True

    if events:
        before = json.dumps(state, sort_keys=True)
        for ev in events:
            _absorb_taint_event(state, ev)
        if json.dumps(state, sort_keys=True) != before:
            dirty = True

    if dirty or not ledger_file.is_file():
        _save_taint_state(ledger_file, state)

    return _public_taint_summary(state)

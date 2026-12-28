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
    _is_principal_context_item,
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


_ALLOWED_CODEX_CALL_KEYS = frozenset({"type", "call_id", "name", "arguments", "input", "id", "status"})
_ALLOWED_CODEX_OUTPUT_KEYS = frozenset({"type", "call_id", "output", "tool_name", "name", "id", "status", "is_error"})
_ALLOWED_CLAUDE_TOOL_USE_KEYS = frozenset({"type", "id", "name", "input"})
_ALLOWED_CLAUDE_TOOL_RESULT_KEYS = frozenset({"type", "tool_use_id", "content", "tool_name", "name", "is_error"})
_ALLOWED_TEXT_BLOCK_KEYS = frozenset({"type", "text"})
_PATH_META_KEYS = ("path", "file_path", "target_file", "AbsolutePath", "filename")
_INCOMPLETE_METADATA_KEYS = frozenset({
    "truncated",
    "is_truncated",
    "is_partial",
    "partial",
    "has_more",
    "omitted",
    "is_error",
    "error",
})
_OK_STATUS_VALUES = frozenset({"completed", "complete", "ok", "success", "succeeded"})
_READ_ONLY_TRANSCRIPT_TOOLS = frozenset({
    "read_file",
    "read",
    "view_file",
    "list_dir",
    "ls",
    "find_by_name",
    "glob",
    "grep",
    "grep_search",
    "rg",
    "search_files",
    "find_files",
    "search",
    "web_search",
    "read_issue",
    "get_issue",
    "view_file_outline",
    "view_code_item",
    "git_status",
    "git_diff",
    "git_log",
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


def _stringify_fallback(val: Any) -> str:
    if isinstance(val, (dict, list)):
        try:
            s = json.dumps(val, sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):
            s = str(val)
        return s.strip()
    return str(val).strip()


def _flatten_lossy_list(items: list[Any]) -> str:
    """Preserve all structured blocks in a list for display and taint analysis."""
    parts: list[str] = []
    for blk in items:
        if isinstance(blk, str):
            if blk.strip():
                parts.append(blk)
        elif (
            isinstance(blk, dict)
            and blk.get("type") in ("text", "input_text")
            and isinstance(blk.get("text"), str)
            and set(blk.keys()) <= _ALLOWED_TEXT_BLOCK_KEYS
        ):
            if blk["text"].strip():
                parts.append(blk["text"])
        elif blk is not None:
            s = _stringify_fallback(blk)
            if s:
                parts.append(s)
    return "\n".join(parts)


def _extract_tool_output(primary: Any, *fallbacks: Any) -> tuple[str, bool]:
    """Return (text, is_lossy) for a tool result.

    Only a single non-empty string or a 1-element list holding one exact
    `{"type": "text"|"input_text", "text": str}` dict (with no extra keys) or string
    on `primary` (with no conflicting fallback values) is treated as lossless (`is_lossy=False`).
    Multi-block lists, extra block metadata (e.g. `truncated: true`), skipped whitespace
    blocks, unsupported structured blocks, or fallbacks are preserved for display/taint
    with `is_lossy=True` so diff provenance fails closed.
    """
    has_conflicting_fallback = any(fb is not None and fb != primary for fb in fallbacks)
    if not has_conflicting_fallback:
        if isinstance(primary, str):
            if primary.strip():
                return (primary, False)
        elif isinstance(primary, list) and len(primary) == 1:
            blk = primary[0]
            if isinstance(blk, str) and blk.strip():
                return (blk, False)
            if (
                isinstance(blk, dict)
                and set(blk.keys()) == _ALLOWED_TEXT_BLOCK_KEYS
                and blk.get("type") in ("text", "input_text")
                and isinstance(blk.get("text"), str)
                and blk["text"].strip()
            ):
                return (blk["text"], False)

    for candidate in (primary, *fallbacks):
        if candidate is None:
            continue
        if isinstance(candidate, str):
            if candidate.strip():
                return (candidate, True)
            continue
        if isinstance(candidate, list):
            if not candidate:
                continue
            txt = _flatten_lossy_list(candidate)
            if txt:
                return (txt, True)
            continue
        s = _stringify_fallback(candidate)
        if s:
            return (s, True)
    return ("", True)


def _is_incomplete_record(record: dict[str, Any], allowed_keys: frozenset[str] | None = None) -> bool:
    """Return True if a transcript call/result record carries truncation, error, or unexpected metadata."""
    if record.get("is_error"):
        return True
    if "status" in record and record["status"] is not None:
        if str(record["status"]).strip().lower() not in _OK_STATUS_VALUES:
            return True
    if allowed_keys is not None:
        if any(k not in allowed_keys for k in record):
            return True
    else:
        if any(record.get(k) for k in _INCOMPLETE_METADATA_KEYS):
            return True
    return False


def _canonical_call_id_token(raw_call_id: Any) -> str | None:
    """Return an unambiguous type-prefixed ID string or None if malformed."""
    if isinstance(raw_call_id, str) and raw_call_id.strip():
        return f"str:{raw_call_id.strip()}"
    if isinstance(raw_call_id, int) and not isinstance(raw_call_id, bool):
        return f"int:{raw_call_id}"
    return None


def _attach_call_id(ev: dict[str, Any], raw_call_id: Any, *, present: bool) -> None:
    if not present:
        return
    tok = _canonical_call_id_token(raw_call_id)
    if tok is not None:
        ev["call_id"] = _hash_call_id(tok)
    else:
        ev["invalid_call_id"] = True


def _attach_consistent_call_ids(
    ev: dict[str, Any],
    sources: tuple[dict[str, Any], ...],
    keys: tuple[str, ...],
) -> Any:
    """Validate all present ID aliases across `sources`, attach hashed call_id, and return one raw ID for tool lookup."""
    present_vals: list[Any] = []
    for src in sources:
        for key in keys:
            if key in src:
                present_vals.append(src[key])
    if not present_vals:
        return None
    canonical: str | None = None
    for val in present_vals:
        tok = _canonical_call_id_token(val)
        if tok is None or (canonical is not None and canonical != tok):
            ev["invalid_call_id"] = True
            return present_vals[0]
        canonical = tok
    ev["call_id"] = _hash_call_id(canonical)
    return present_vals[0]


_ENCLOSING_CALL_CONFLICT_KEYS = frozenset(_PATH_META_KEYS) | frozenset({"arguments", "input"})


def _has_enclosing_call_conflict(*sources: dict[str, Any]) -> bool:
    """Return True if any enclosing record around a call carries path or call-payload metadata."""
    return any(k in src for src in sources for k in _ENCLOSING_CALL_CONFLICT_KEYS)


def _attach_path_metadata(ev: dict[str, Any], *sources: dict[str, Any]) -> None:
    """Propagate explicit path metadata from tool results; mark ambiguous_path on any conflict."""
    seen_vals: list[Any] = []
    for src in sources:
        for key in _PATH_META_KEYS:
            if key not in src:
                continue
            val = src[key]
            if any(v != val for v in seen_vals):
                ev["ambiguous_path"] = True
                ev["truncated"] = True
            seen_vals.append(val)
            if key not in ev:
                ev[key] = val


def _resolve_consistent_tool_name(
    tool_names: list[list[str]] | None,
    raw_cid: Any,
    *sources: dict[str, Any],
) -> tuple[str, bool]:
    """Validate all explicit tool-name aliases across `sources` and compare against ID-resolved tool name.

    Returns (tool_name, is_ambiguous). Any malformed, blank, or conflicting tool_name/name alias
    (or disagreement between explicit tool name and call_id-bound tool name) sets is_ambiguous=True.
    """
    explicit_vals: list[str] = []
    ambiguous = False
    for src in sources:
        for key in ("tool_name", "name"):
            if key not in src:
                continue
            val = src[key]
            if isinstance(val, str) and val.strip():
                explicit_vals.append(_bound_tool_name(val))
            else:
                ambiguous = True
    explicit_tool = ""
    if explicit_vals:
        explicit_tool = explicit_vals[0]
        if any(v.lower() != explicit_tool.lower() for v in explicit_vals[1:]):
            ambiguous = True
    id_tool = _resolve_tool_name(tool_names, raw_cid, None)
    if explicit_tool and id_tool and explicit_tool.lower() != id_tool.lower():
        ambiguous = True
    return (explicit_tool or id_tool, ambiguous)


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
    if tool_names is None:
        return
    tok = _canonical_call_id_token(call_id)
    tname = _bound_tool_name(name)
    if not tok or not tname or tname == "unknown":
        return
    hid = _hash_call_id(tok)
    tool_names[:] = [entry for entry in tool_names if entry[0] != hid]
    tool_names.append([hid, tname])
    if len(tool_names) > _MAX_TOOL_CALL_NAMES:
        del tool_names[: len(tool_names) - _MAX_TOOL_CALL_NAMES]


def _resolve_tool_name(tool_names: list[list[str]] | None, call_id: Any, explicit: Any = None) -> str:
    if isinstance(explicit, str) and explicit.strip():
        return _bound_tool_name(explicit)
    if tool_names is not None:
        tok = _canonical_call_id_token(call_id)
        if tok:
            hid = _hash_call_id(tok)
            for entry_id, entry_name in reversed(tool_names):
                if entry_id == hid:
                    return entry_name
    return ""


_ALLOWED_USER_LAYER_TYPES = frozenset({"user", "message", "user_message"})
_ALLOWED_USER_BLOCK_TYPES = frozenset({"text", "input_text"})


def _user_entry_non_principal_kind(
    *sources: dict[str, Any],
    envelope_sources: tuple[tuple[dict[str, Any], str], ...] = (),
    block: dict[str, Any] | None = None,
) -> str | None:
    """Return an untrusted kind when transcript metadata marks or contradicts a principal user entry.

    Claude Code logs injected skill bodies / local command caveats with `isMeta: true` and
    LLM-generated compaction summaries with `isCompactSummary: true` inside `role="user"`
    records. Conflicting roles or types across enclosing wrapper/payload/message/block layers
    also disqualify principal status.
    """
    all_sources: list[dict[str, Any]] = list(sources)
    all_sources.extend(src for src, _ in envelope_sources)
    if block is not None:
        all_sources.append(block)

    if any(
        bool(src.get("isCompactSummary"))
        or (isinstance(src.get("kind"), str) and src["kind"].strip().lower() == "compact_summary")
        for src in all_sources
    ):
        return "compact_summary"
    if any(bool(src.get("isMeta")) for src in all_sources):
        return "meta"

    for src in all_sources:
        if "role" in src and src["role"] is not None:
            if not isinstance(src["role"], str) or src["role"].strip().lower() != "user":
                return "meta"
        if "origin" in src and src["origin"] is not None:
            if not isinstance(src["origin"], str) or src["origin"].strip().lower() not in ("", "principal"):
                return "meta"
        if "kind" in src and src["kind"] is not None:
            if not isinstance(src["kind"], str) or src["kind"].strip().lower() not in ("", "user"):
                return "meta"
        if str(src.get("tool") or "").strip() or str(src.get("tool_name") or "").strip():
            return "meta"

    for src, expected_type in envelope_sources:
        if "type" in src and src["type"] is not None:
            if not isinstance(src["type"], str) or src["type"].strip().lower() != expected_type:
                return "meta"

    for src in sources:
        if "type" in src and src["type"] is not None:
            if not isinstance(src["type"], str) or src["type"].strip().lower() not in _ALLOWED_USER_LAYER_TYPES:
                return "meta"

    if block is not None and "type" in block and block["type"] is not None:
        if not isinstance(block["type"], str) or block["type"].strip().lower() not in _ALLOWED_USER_BLOCK_TYPES:
            return "meta"

    return None


def _make_user_text_event(text: str, non_principal_kind: str | None) -> dict[str, Any]:
    if non_principal_kind is not None:
        return {"kind": non_principal_kind, "origin": "untrusted_history", "content": text}
    return {"kind": "user", "origin": "principal", "content": text}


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
            np_kind = _user_entry_non_principal_kind(pl, envelope_sources=((obj, "event_msg"),))
            events.append(_make_user_text_event(pl["message"].strip()[:_MAX_TEXT], np_kind))
            return events
    outer_obj = obj
    enclosing: list[dict[str, Any]] = [outer_obj]
    if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
        obj = obj["payload"]
        if obj is not outer_obj:
            enclosing.append(obj)
    outer_incomplete = any(_is_incomplete_record(src) for src in enclosing[:-1]) if len(enclosing) > 1 else False
    if obj.get("type") in ("function_call", "custom_tool_call"):
        name_sources = tuple(reversed(enclosing))
        resolved_name, tool_ambiguous = _resolve_consistent_tool_name(None, None, *name_sources)
        tool_name = resolved_name or str(obj.get("name") or "unknown")
        ev: dict[str, Any] = {
            "kind": "call",
            "origin": "agent",
            "tool": tool_name,
            "content": obj.get("arguments") or obj.get("input") or {},
        }
        raw_cid = _attach_consistent_call_ids(ev, name_sources, ("call_id", "tool_call_id", "tool_use_id"))
        _remember_tool_name(tool_names, raw_cid, tool_name)
        if tool_ambiguous:
            ev["ambiguous_tool"] = True
        both_payloads = ("arguments" in obj and obj["arguments"] is not None) and ("input" in obj and obj["input"] is not None)
        if (
            outer_incomplete
            or both_payloads
            or _has_enclosing_call_conflict(*name_sources[1:])
            or _is_incomplete_record(obj, _ALLOWED_CODEX_CALL_KEYS)
        ):
            ev["truncated"] = True
        events.append(ev)
        return events
    if obj.get("type") in ("function_call_output", "custom_tool_call_output"):
        name_sources = tuple(reversed(enclosing))
        extra_codex_outputs = [v for src in name_sources[1:] for v in (src.get("content"), src.get("output"))]
        txt, is_lossy = _extract_tool_output(obj.get("output"), *extra_codex_outputs)
        id_keys = ("call_id", "tool_call_id", "tool_use_id")
        has_cid = any(k in src for src in name_sources for k in id_keys)
        temp_ev: dict[str, Any] = {}
        raw_cid = _attach_consistent_call_ids(temp_ev, name_sources, id_keys)
        tool_name, tool_ambiguous = _resolve_consistent_tool_name(tool_names, raw_cid, *name_sources)
        is_err = any(bool(src.get("is_error")) for src in name_sources)
        if txt or has_cid or is_err or tool_name or tool_ambiguous:
            clipped = len(txt) > _MAX_TEXT
            ev = {"kind": "result", "origin": "tool", "content": txt[:_MAX_TEXT], **temp_ev}
            if tool_name:
                ev["tool"] = tool_name
            if tool_ambiguous:
                ev["ambiguous_tool"] = True
            _attach_path_metadata(ev, *name_sources)
            if not txt:
                ev["empty_output"] = True
            if is_err:
                ev["is_error"] = True
            if outer_incomplete or clipped or _is_incomplete_record(obj, _ALLOWED_CODEX_OUTPUT_KEYS):
                ev["truncated"] = True
            if is_lossy and txt:
                ev["lossy"] = True
            events.append(ev)
        return events
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
    msg_sources = tuple([msg] + [src for src in reversed(enclosing) if src is not msg])
    msg_incomplete = any(_is_incomplete_record(src) for src in msg_sources)
    role = str(msg.get("role") or obj.get("type") or "").strip().lower()
    content = msg.get("content")

    if role == "user":
        env_sources = ((outer_obj, "response_item"),) if obj is not outer_obj else ()
        layer_sources = (msg,) if msg is obj else (msg, obj)
        user_non_principal = _user_entry_non_principal_kind(*layer_sources, envelope_sources=env_sources)
        if isinstance(content, list):
            # Claude Code puts tool_result blocks inside user messages — keep untrusted!
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    blk_sources = (blk, *msg_sources)
                    extra_blk_outputs: list[Any] = [blk.get("output")]
                    for src in msg_sources:
                        extra_blk_outputs.append(src.get("output"))
                        if src is not msg:
                            extra_blk_outputs.append(src.get("content"))
                    txt, is_lossy = _extract_tool_output(blk.get("content"), *extra_blk_outputs)
                    id_keys = ("tool_use_id", "call_id", "tool_call_id")
                    has_cid = any(k in src for src in blk_sources for k in id_keys)
                    temp_ev = {}
                    raw_cid = _attach_consistent_call_ids(temp_ev, blk_sources, id_keys)
                    tool_name, tool_ambiguous = _resolve_consistent_tool_name(tool_names, raw_cid, *blk_sources)
                    is_err = any(bool(src.get("is_error")) for src in blk_sources)
                    if txt or has_cid or is_err or tool_name or tool_ambiguous:
                        clipped = len(txt) > _MAX_TEXT
                        ev = {"kind": "result", "origin": "tool", "content": txt[:_MAX_TEXT], **temp_ev}
                        if tool_name:
                            ev["tool"] = tool_name
                        if tool_ambiguous:
                            ev["ambiguous_tool"] = True
                        _attach_path_metadata(ev, *blk_sources)
                        if not txt:
                            ev["empty_output"] = True
                        if is_err:
                            ev["is_error"] = True
                        if msg_incomplete or clipped or _is_incomplete_record(blk, _ALLOWED_CLAUDE_TOOL_RESULT_KEYS):
                            ev["truncated"] = True
                        if is_lossy and txt:
                            ev["lossy"] = True
                        events.append(ev)
                elif btype in ("text", "input_text") and isinstance(blk.get("text"), str):
                    txt = blk["text"].strip()
                    if txt:
                        blk_non_principal = _user_entry_non_principal_kind(
                            *layer_sources, envelope_sources=env_sources, block=blk
                        )
                        events.append(_make_user_text_event(txt[:_MAX_TEXT], blk_non_principal))
        else:
            txt = _flatten_content(content)
            if txt:
                events.append(_make_user_text_event(txt[:_MAX_TEXT], user_non_principal))
    elif role == "assistant":
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_use":
                    blk_sources = (blk, *msg_sources)
                    resolved_name, tool_ambiguous = _resolve_consistent_tool_name(None, None, *blk_sources)
                    tool_name = resolved_name or str(blk.get("name") or "unknown")
                    ev = {
                        "kind": "call",
                        "origin": "agent",
                        "tool": tool_name,
                        "content": blk.get("input") or {},
                    }
                    # Collect blk["id"] alongside any tool-call ID aliases across enclosing layers
                    # (ignoring enclosing message["id"] such as Claude's "msg_...").
                    id_alias_vals = [(blk, ("id", "tool_use_id", "call_id", "tool_call_id"))] + [
                        (src, ("tool_use_id", "call_id", "tool_call_id")) for src in msg_sources
                    ]
                    present_ids = [src[k] for src, ks in id_alias_vals for k in ks if k in src]
                    raw_cid = present_ids[0] if present_ids else None
                    if present_ids:
                        canon_id: str | None = None
                        for val in present_ids:
                            tok = _canonical_call_id_token(val)
                            if tok is None or (canon_id is not None and canon_id != tok):
                                ev["invalid_call_id"] = True
                                break
                            canon_id = tok
                        else:
                            assert canon_id is not None
                            ev["call_id"] = _hash_call_id(canon_id)
                    _remember_tool_name(tool_names, raw_cid, tool_name)
                    if tool_ambiguous:
                        ev["ambiguous_tool"] = True
                    if (
                        msg_incomplete
                        or _has_enclosing_call_conflict(*msg_sources)
                        or _is_incomplete_record(blk, _ALLOWED_CLAUDE_TOOL_USE_KEYS)
                    ):
                        ev["truncated"] = True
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
        extra_outputs = [msg.get("output")]
        for src in msg_sources[1:]:
            extra_outputs.extend([src.get("content"), src.get("output")])
        txt, is_lossy = _extract_tool_output(content, *extra_outputs)
        id_keys = ("tool_call_id", "call_id", "tool_use_id")
        has_cid = any(k in src for src in msg_sources for k in id_keys)
        is_err = any(bool(src.get("is_error")) for src in msg_sources)
        has_explicit_tool_key = any(k in src for src in msg_sources for k in ("tool_name", "name"))
        if txt or has_cid or is_err or has_explicit_tool_key:
            clipped = len(txt) > _MAX_TEXT
            ev = {
                "kind": "result",
                "origin": "tool",
                "content": txt[:_MAX_TEXT],
            }
            raw_cid = _attach_consistent_call_ids(ev, msg_sources, id_keys)
            tool_name, tool_ambiguous = _resolve_consistent_tool_name(tool_names, raw_cid, *msg_sources)
            ev["tool"] = tool_name
            if tool_ambiguous:
                ev["ambiguous_tool"] = True
            _attach_path_metadata(ev, *msg_sources)
            if not txt:
                ev["empty_output"] = True
            if is_err:
                ev["is_error"] = True
            if msg_incomplete or clipped:
                ev["truncated"] = True
            if is_lossy and txt:
                ev["lossy"] = True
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
    had_parse_gap = False
    for raw_line in raw.split(b"\n"):
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if not raw_line.strip():
            continue
        try:
            line = raw_line.decode("utf-8", errors="strict").strip()
            obj = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            had_parse_gap = True
            continue
        if not isinstance(obj, dict):
            had_parse_gap = True
            continue
        out.extend(_parse_line_events(obj, tool_names=names))
    if had_parse_gap:
        for ev in out:
            if ev.get("kind") == "result":
                ev["parse_gap"] = True
    return out


_READ_FILE_TRANSCRIPT_TOOLS = frozenset({"read_file", "read", "view_file"})


def _trimmed_history_taints_provenance(full_events: list[dict[str, Any]], dropped_count: int) -> bool:
    """Return True if full-history ID uniqueness fails or the dropped prefix leaves unresolved state.

    Checks:
      1. Duplicate call_ids or result_ids across the ENTIRE parsed history (including across
         the event-trimming boundary) and any malformed/invalid call_id.
      2. Any unresolved keyed or unkeyed mutation left open by the dropped prefix.
      3. Any outstanding unkeyed or keyed file read left open by the dropped prefix.
    """
    seen_call_ids: set[str] = set()
    seen_result_ids: set[str] = set()
    for ev in full_events:
        kind = str(ev.get("kind") or "").strip().lower()
        cid = ev.get("call_id")
        if kind == "call":
            if ev.get("invalid_call_id") or ev.get("ambiguous_tool") or ev.get("ambiguous_path"):
                return True
            if isinstance(cid, str) and cid:
                if cid in seen_call_ids:
                    return True
                seen_call_ids.add(cid)
        elif kind == "result":
            if ev.get("invalid_call_id") or ev.get("ambiguous_tool") or ev.get("ambiguous_path"):
                return True
            if isinstance(cid, str) and cid:
                if cid in seen_result_ids:
                    return True
                seen_result_ids.add(cid)

    pending_keyed_muts: dict[str, str] = {}
    pending_keyed_reads: dict[str, str] = {}
    unkeyed_by_tool: dict[str, int] = {}
    unkeyed_reads_by_tool: dict[str, int] = {}
    for ev in full_events[:dropped_count]:
        kind = str(ev.get("kind") or "").strip().lower()
        tool = str(ev.get("tool") or "").strip().lower()
        cid = ev.get("call_id")
        has_cid = isinstance(cid, str) and bool(cid)
        if kind == "call":
            if tool in _READ_FILE_TRANSCRIPT_TOOLS:
                if has_cid:
                    pending_keyed_reads[cid] = tool
                else:
                    unkeyed_reads_by_tool[tool] = unkeyed_reads_by_tool.get(tool, 0) + 1
            elif tool in _READ_ONLY_TRANSCRIPT_TOOLS:
                continue
            elif has_cid:
                pending_keyed_muts[cid] = tool
            else:
                unkeyed_by_tool[tool] = unkeyed_by_tool.get(tool, 0) + 1
        elif kind == "result":
            if has_cid and cid in pending_keyed_muts:
                expected_tool = pending_keyed_muts.pop(cid)
                if tool != expected_tool:
                    return True
            elif has_cid and cid in pending_keyed_reads:
                expected_tool = pending_keyed_reads.pop(cid)
                if tool != expected_tool:
                    return True
            elif tool in _READ_FILE_TRANSCRIPT_TOOLS and not has_cid:
                cur_reads = unkeyed_reads_by_tool.get(tool, 0)
                if cur_reads <= 0:
                    return True
                if cur_reads == 1:
                    del unkeyed_reads_by_tool[tool]
                else:
                    unkeyed_reads_by_tool[tool] = cur_reads - 1
            elif tool and tool not in _READ_ONLY_TRANSCRIPT_TOOLS and not has_cid:
                cur = unkeyed_by_tool.get(tool, 0)
                if cur <= 0:
                    return True
                if cur == 1:
                    del unkeyed_by_tool[tool]
                else:
                    unkeyed_by_tool[tool] = cur - 1
    return bool(pending_keyed_muts or pending_keyed_reads or unkeyed_by_tool or unkeyed_reads_by_tool)


def _mark_results_history_trimmed(events: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    return [{**ev, key: True} if ev.get("kind") == "result" else ev for ev in events]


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
        first_user = next((e for e in head_events if _is_principal_context_item(e)), None)
        if max_events <= 1:
            events = [first_user] if first_user else tail_events[-1:]
        elif first_user and (not tail_events or tail_events[0] != first_user):
            events = [first_user] + tail_events[-(max_events - 1) :]
        else:
            events = tail_events[-max_events:]
        # Middle bytes were skipped, so full mutation history cannot be established for write_diff.
        return _mark_results_history_trimmed(events, "history_trimmed")

    if len(events) <= max_events:
        return events
    first_user = next((e for e in events if _is_principal_context_item(e)), None)
    if max_events <= 1:
        dropped_count = len(events) - 1
        out = [first_user] if first_user else events[-1:]
    else:
        tail_start = len(events) - (max_events - 1)
        tail = events[tail_start:]
        if first_user and first_user not in tail:
            dropped_count = tail_start
            out = [first_user] + tail
        else:
            dropped_count = len(events) - max_events
            out = events[-max_events:]
    if _trimmed_history_taints_provenance(events, dropped_count):
        return _mark_results_history_trimmed(out, "unresolved_prior_mutation")
    return out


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
    kind = str(item.get("kind") or "").strip().lower()
    origin = str(item.get("origin") or "").strip().lower()
    tool = str(item.get("tool") or "").strip()
    content = item.get("content", "")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, ensure_ascii=True)

    is_principal = _is_principal_context_item(item)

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

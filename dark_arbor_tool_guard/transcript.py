"""Lightweight, pure-stdlib session transcript reader & incremental taint ledger for guard hooks.

Reads only a bounded head + tail of the JSONL transcript for prompt context (<2 ms), while
event normalization (`transcript_events.py`) and the incremental O(1)-per-turn taint ledger
(`taint_ledger.py`) are split into sibling modules and re-exported here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.hex_payload_provenance import retain_uncommitted_pty_events
from dark_arbor_tool_guard.provenance import _is_principal_context_item
from dark_arbor_tool_guard.taint_ledger import (
    _LOCAL_HOSTS,
    _MAX_TAINT_ITEMS,
    _URL_HOST_RE,
    _absorb_taint_event,
    _add_unique,
    _empty_taint_state,
    _extract_external_hosts,
    _load_taint_state,
    _public_taint_summary,
    _save_taint_state,
    _taint_state_dir,
    taint_ledger_path,
    update_session_taint,
)
from dark_arbor_tool_guard.transcript_events import (
    _ALLOWED_CLAUDE_TOOL_RESULT_KEYS,
    _ALLOWED_CLAUDE_TOOL_USE_KEYS,
    _ALLOWED_CODEX_CALL_KEYS,
    _ALLOWED_CODEX_OUTPUT_KEYS,
    _ALLOWED_TEXT_BLOCK_KEYS,
    _ALLOWED_USER_BLOCK_TYPES,
    _ALLOWED_USER_LAYER_TYPES,
    _ENCLOSING_CALL_CONFLICT_KEYS,
    _INCOMPLETE_METADATA_KEYS,
    _MAX_TEXT,
    _MAX_TOOL_CALL_NAMES,
    _MAX_TOOL_NAME_LEN,
    _OK_STATUS_VALUES,
    _PATH_META_KEYS,
    _attach_call_id,
    _attach_consistent_call_ids,
    _attach_path_metadata,
    _bound_tool_name,
    _canonical_call_id_token,
    _extract_tool_output,
    _flatten_content,
    _flatten_lossy_list,
    _has_enclosing_call_conflict,
    _hash_call_id,
    _is_incomplete_record,
    _make_user_text_event,
    _parse_line_events,
    _remember_tool_name,
    _resolve_consistent_tool_name,
    _resolve_tool_name,
    _stringify_fallback,
    _user_entry_non_principal_kind,
)

_HEAD_BYTES = 32_768
_TAIL_BYTES = 131_072
_READ_FILE_TRANSCRIPT_TOOLS = frozenset({"read_file", "read", "view_file"})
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
        # Anchor the original principal request from the head if the tail rolled past it,
        # and retain recent PTY events from the dropped tail prefix so pending PTY chunks survive.
        first_user = next((e for e in head_events if _is_principal_context_item(e)), None)
        if max_events <= 1:
            events = [first_user] if first_user else tail_events[-1:]
        elif first_user and (not tail_events or tail_events[0] != first_user):
            cutoff = max(0, len(tail_events) - (max_events - 1))
            keep_tail = tail_events[cutoff:]
            dropped_pty = [
                e for e in retain_uncommitted_pty_events(tail_events, cutoff=cutoff)
                if e is not first_user
            ]
            events = [first_user] + dropped_pty + keep_tail
        else:
            cutoff = max(0, len(tail_events) - max_events)
            keep_tail = tail_events[cutoff:]
            dropped_pty = retain_uncommitted_pty_events(tail_events, cutoff=cutoff)
            events = dropped_pty + keep_tail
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
            dropped_pty = [
                e for e in retain_uncommitted_pty_events(events, cutoff=dropped_count)
                if e is not first_user
            ]
            out = [first_user] + dropped_pty + tail
        else:
            dropped_count = len(events) - max_events
            dropped_pty = retain_uncommitted_pty_events(events, cutoff=dropped_count)
            out = dropped_pty + events[-max_events:]
    out_ids = {id(ev) for ev in out}
    dropped_principal = any(_is_principal_context_item(ev) and id(ev) not in out_ids for ev in events)
    if _trimmed_history_taints_provenance(events, dropped_count):
        out = _mark_results_history_trimmed(out, "unresolved_prior_mutation")
    if dropped_principal:
        out = [
            {**ev, "principal_history_trimmed": True}
            if not _is_principal_context_item(ev) and ev.get("kind") in ("result", "meta", "skill", "memory", "file", "untrusted")
            else ev
            for ev in out
        ]
    return out

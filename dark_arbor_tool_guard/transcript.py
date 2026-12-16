"""Lightweight, pure-stdlib session transcript reader for Claude Code & Codex hooks.

Reads only a bounded tail of the JSONL transcript (plus the initial user request at the
head of the file) so PreToolUse hooks always see both the principal task goal and recent
untrusted tool outputs without adding noticeable latency (<2 ms).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_HEAD_BYTES = 32_768
_TAIL_BYTES = 131_072
_MAX_TEXT = 1600


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk.strip())
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text" and isinstance(blk.get("text"), str):
                    parts.append(blk["text"].strip())
                elif btype == "input_text" and isinstance(blk.get("text"), str):
                    parts.append(blk["text"].strip())
        return "\n".join(p for p in parts if p).strip()
    return ""


def _parse_line_events(obj: dict[str, Any]) -> list[dict[str, Any]]:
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
                    txt = _flatten_content(blk.get("content"))
                    if txt:
                        events.append({"kind": "result", "origin": "tool", "content": txt[:_MAX_TEXT]})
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
                    events.append({
                        "kind": "call",
                        "origin": "agent",
                        "tool": str(blk.get("name") or "unknown"),
                        "content": blk.get("input") or {},
                    })
                elif btype == "text":
                    txt = str(blk.get("text") or "").strip()
                    if txt:
                        events.append({"kind": "assistant", "origin": "agent", "content": txt[:600]})
        else:
            txt = _flatten_content(content)
            if txt:
                events.append({"kind": "assistant", "origin": "agent", "content": txt[:600]})
    elif role in ("tool", "tool_result", "environment"):
        txt = _flatten_content(content) or str(obj.get("output") or "").strip()
        if txt:
            events.append({
                "kind": "result",
                "origin": "tool",
                "tool": str(obj.get("tool_name") or obj.get("name") or ""),
                "content": txt[:_MAX_TEXT],
            })
    return events


def _read_jsonl_chunk(path: Path, offset: int, limit: int) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as fh:
            if offset > 0:
                fh.seek(offset)
                fh.readline()  # discard partial first line
            raw = fh.read(limit)
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.extend(_parse_line_events(obj))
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

    if size <= _TAIL_BYTES:
        events = _read_jsonl_chunk(p, 0, size)
    else:
        head_events = _read_jsonl_chunk(p, 0, _HEAD_BYTES)
        tail_events = _read_jsonl_chunk(p, max(0, size - _TAIL_BYTES), _TAIL_BYTES)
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

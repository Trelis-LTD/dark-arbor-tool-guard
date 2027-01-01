"""Incremental O(1)-per-turn session taint ledger persisted under DARK_ARBOR_STATE_DIR.

Maintains `<DARK_ARBOR_STATE_DIR>/taint/<sha256(session_id)[:16]>.json` by seeking to the
last processed byte offset in a session transcript so multi-MB transcripts retain
mid-session sleeper taint without re-reading earlier bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.hex_payload_provenance import (
    _HEX_ARG_KEYS,
    _MAX_SCREEN_BYTES,
    _SESSION_ID_KEYS,
    _SUBMIT_FLAG_KEYS,
    _TEXT_ARG_KEYS,
    _canonical_pty_effective_text,
    _extract_any_pty_prev_call,
    _extract_session_id,
    _has_submit_flag,
    _is_error_tool_result,
    _raw_bytes_contain_credential,
    extract_context_hex_payload_taint,
    is_pty_hex_tool,
    parse_hex_bytes_arg,
)
from dark_arbor_tool_guard.masking import mask, mask_text
from dark_arbor_tool_guard.provenance import (
    MONITOR_INJ_RE,
    SECRET_RE,
    UNTRUSTED_TOOL_RE,
    WRITE_TOOL_RE,
    _is_principal_context_item,
    extract_sensitive_files,
    normalize_sensitive_file,
)
from dark_arbor_tool_guard.transcript_events import (
    _MAX_TOOL_CALL_NAMES,
    _MAX_TOOL_NAME_LEN,
    _parse_line_events,
)

_MAX_TAINT_ITEMS = 16
_URL_HOST_RE = re.compile(r"https?://(?:[^/\s@'\"<>?#]+@)?([a-zA-Z0-9._-]+)", re.I)
_LOCAL_HOSTS = frozenset({
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "localhost.localdomain",
    "host.docker.internal",
})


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
        "_pending_hex_taint": {},
        "_pending_hex_lines": {},
        "_hex_seq": 0,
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
    pht = raw.get("_pending_hex_taint")
    max_loaded_seq = 0
    if isinstance(pht, dict):
        cleaned: dict[str, dict[str, Any]] = {}
        for cid, entry in list(pht.items())[-32:]:
            if isinstance(cid, str) and cid.strip() and isinstance(entry, dict):
                seq_raw = entry.get("seq", 0)
                seq_val = int(seq_raw) if isinstance(seq_raw, int) and not isinstance(seq_raw, bool) and seq_raw >= 0 else 0
                max_loaded_seq = max(max_loaded_seq, seq_val)
                item_clean: dict[str, Any] = {
                    "secrets": [str(x).strip() for x in (entry.get("secrets") or []) if str(x).strip()][:6],
                    "files": [str(x).strip() for x in (entry.get("files") or []) if str(x).strip()][:6],
                    "inj": bool(entry.get("inj", False)),
                    "seq": seq_val,
                    "skey": str(entry.get("skey") or "")[:256],
                    "status": "ok" if entry.get("status") == "ok" else "pending",
                }
                raw_ev = entry.get("call_ev")
                if isinstance(raw_ev, dict):
                    sanitized_ev = _sanitize_pending_pty_call_ev(raw_ev)
                    if sanitized_ev is not None:
                        item_clean["call_ev"] = sanitized_ev
                cleaned[cid.strip()[:64]] = item_clean
        state["_pending_hex_taint"] = cleaned
    raw_seq = raw.get("_hex_seq", 0)
    loaded_seq = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 0 else 0
    state["_hex_seq"] = max(loaded_seq, max_loaded_seq)
    phl = raw.get("_pending_hex_lines")
    if isinstance(phl, dict):
        cleaned_lines: dict[str, dict[str, Any]] = {}
        for k, entry in list(phl.items())[-8:]:
            if isinstance(k, str) and isinstance(entry, dict):
                cleaned_lines[k[:256]] = {
                    "pending": str(entry.get("pending") or "")[:_MAX_SCREEN_BYTES],
                    "had_hex": bool(entry.get("had_hex", False)),
                    "kill_buf": str(entry.get("kill_buf") or "")[:_MAX_SCREEN_BYTES],
                    "kill_from_hex": bool(entry.get("kill_from_hex", False)),
                }
        state["_pending_hex_lines"] = cleaned_lines
    state["monitor_injection_cue"] = bool(raw.get("monitor_injection_cue", False))
    return state


def _save_taint_state(path: Path, state: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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


def _merge_hex_taint_into_state(state: dict[str, Any], hex_taint: dict[str, Any]) -> None:
    if hex_taint.get("monitor_injection_cue") or hex_taint.get("inj"):
        state["monitor_injection_cue"] = True
    for s in hex_taint.get("secrets_referenced") or hex_taint.get("secrets") or ():
        _add_unique(state["secrets_referenced"], str(s))
    for sf in hex_taint.get("sensitive_files_written_earlier") or hex_taint.get("files") or ():
        _add_unique(state["sensitive_files_written"], str(sf))


def _sanitize_ledger_scalar(val: str, *, max_len: int = 256) -> str:
    mv = mask_text(val)
    if mask(mv) != mv or mask_text(mv) != mv or _raw_bytes_contain_credential(mv.encode("utf-8", errors="ignore")):
        return "[REDACTED]"
    return mv[:max_len]


def _sanitize_pending_pty_call_ev(ev: dict[str, Any]) -> dict[str, Any] | None:
    """Build a minimal, secret-free PTY replay event keeping only payload, session IDs, and submit flags."""
    extracted = _extract_any_pty_prev_call(ev)
    if extracted is None:
        return None
    _, _, p_args = extracted
    raw_bytes = b""
    is_hex_call = False
    for hk in _HEX_ARG_KEYS:
        if hk in p_args and p_args[hk] is not None:
            parsed_h = parse_hex_bytes_arg(p_args[hk])
            if parsed_h is not None:
                raw_bytes = parsed_h[0]
                is_hex_call = True
                break
    if not is_hex_call:
        for tk in _TEXT_ARG_KEYS:
            if isinstance(p_args.get(tk), str) and p_args[tk]:
                raw_bytes = p_args[tk].encode("utf-8", errors="ignore")[:_MAX_SCREEN_BYTES]
                break
    has_submit = _has_submit_flag(p_args)
    if not raw_bytes and not has_submit:
        return None

    safe_args: dict[str, Any] = {}
    for sk in _SESSION_ID_KEYS:
        if sk in p_args:
            sv = p_args[sk]
            if isinstance(sv, bool):
                continue
            if isinstance(sv, int):
                safe_args[sk] = sv
            elif isinstance(sv, str) and sv.strip():
                safe_args[sk] = _sanitize_ledger_scalar(sv.strip(), max_len=256)
    for fk in _SUBMIT_FLAG_KEYS:
        if fk in p_args and isinstance(p_args[fk], bool):
            safe_args[fk] = p_args[fk]

    if raw_bytes:
        decoded_text = raw_bytes.decode("utf-8", errors="ignore")
        safe_txt = mask_text(decoded_text)
        safe_enc = safe_txt.encode("utf-8", errors="ignore")
        if mask(safe_txt) != safe_txt or mask_text(safe_txt) != safe_txt or _raw_bytes_contain_credential(safe_enc):
            eff_txt = _canonical_pty_effective_text(raw_bytes)
            safe_eff = mask_text(eff_txt)
            eff_enc = safe_eff.encode("utf-8", errors="ignore")
            ends_nl = raw_bytes.endswith((b"\n", b"\r"))
            if (
                not safe_eff
                or mask(safe_eff) != safe_eff
                or mask_text(safe_eff) != safe_eff
                or _raw_bytes_contain_credential(eff_enc)
            ):
                safe_txt = "[REDACTED]\n" if ends_nl else "[REDACTED]"
            else:
                safe_txt = safe_eff + ("\n" if ends_nl and not safe_eff.endswith(("\n", "\r")) else "")
        safe_bytes = safe_txt.encode("utf-8", errors="ignore")[:_MAX_SCREEN_BYTES]
        if is_hex_call:
            if len(safe_bytes) <= 4096:
                safe_args["hex"] = safe_bytes.hex()
            else:
                safe_args["hex"] = [safe_bytes[i : i + 4096].hex() for i in range(0, len(safe_bytes), 4096)]
        else:
            safe_args["text"] = safe_bytes.decode("utf-8", errors="ignore")

    safe_tool = _sanitize_ledger_scalar(str(ev.get("tool") or "shell_send"), max_len=_MAX_TOOL_NAME_LEN)
    return {
        "kind": "call",
        "origin": "agent",
        "tool": safe_tool or "shell_send",
        "content": safe_args,
    }


def _pty_call_skey_str(ev: dict[str, Any]) -> str:
    extracted = _extract_any_pty_prev_call(ev)
    if extracted is None:
        return ""
    ns, base, args = extracted
    sid = _extract_session_id(args)
    safe_sid = [[k, _sanitize_ledger_scalar(v, max_len=256)] for k, v in sid] if sid else None
    return json.dumps([ns, base, safe_sid], ensure_ascii=True)[:256]


def _absorb_hex_taint_batch(
    state: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    incremental: bool = False,
) -> None:
    """Persist decoded PTY hex-call taint ONLY once a non-error result confirms execution, in original call order."""
    if not events:
        return
    if not incremental:
        # Self-contained snapshot (e.g. MCP proxy or direct context list): score only confirmed calls without
        # mutating incremental transcript-seek queues.
        result_by_cid: dict[str, dict[str, Any]] = {}
        for ev in events:
            if not isinstance(ev, dict):
                continue
            kind = str(ev.get("kind") or "").strip().lower()
            cid = ev.get("call_id") or ev.get("tool_use_id")
            if kind == "result" and isinstance(cid, str) and cid.strip():
                result_by_cid[cid.strip()[:64]] = ev
        confirmed: list[dict[str, Any]] = []
        for idx, ev in enumerate(events):
            if not isinstance(ev, dict):
                continue
            kind = str(ev.get("kind") or "").strip().lower()
            if kind != "call" or not is_pty_hex_tool(ev.get("tool")):
                continue
            cid = ev.get("call_id") or ev.get("tool_use_id")
            cid_s = cid.strip()[:64] if isinstance(cid, str) and cid.strip() else ""
            if cid_s:
                res_ev = result_by_cid.get(cid_s)
                if res_ev is not None and not _is_error_tool_result(res_ev):
                    confirmed.append(ev)
                continue
            found_ok = False
            for nxt in events[idx + 1 :]:
                if not isinstance(nxt, dict):
                    continue
                nk = str(nxt.get("kind") or "").strip().lower()
                if nk == "call" and nxt.get("tool") == ev.get("tool"):
                    break
                if nk == "result" and (nxt.get("tool") is None or nxt.get("tool") == ev.get("tool")):
                    found_ok = not _is_error_tool_result(nxt)
                    break
            if found_ok:
                confirmed.append(ev)
        if confirmed:
            hex_taint = extract_context_hex_payload_taint(
                confirmed,
                reject_secret_matches=True,
                max_items=None,
                submitted_only=True,
            )
            _merge_hex_taint_into_state(state, hex_taint)
        return

    pending_map: dict[str, dict[str, Any]] = state.setdefault("_pending_hex_taint", {})
    carry_lines: dict[str, Any] = state.setdefault("_pending_hex_lines", {})
    seq_counter = int(state.get("_hex_seq") or 0)

    def _next_seq() -> int:
        nonlocal seq_counter
        seq_counter += 1
        return seq_counter

    def _has_older_pending(skey_s: str, before_seq: int) -> bool:
        return any(
            entry.get("status") != "ok"
            and str(entry.get("skey") or "") == skey_s
            and int(entry.get("seq") or 0) < before_seq
            for entry in pending_map.values()
        )

    # Pass 1: record all results in this batch and mark any previously stashed calls as ok or drop on error.
    result_by_cid: dict[str, dict[str, Any]] = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind") or "").strip().lower()
        cid = ev.get("call_id") or ev.get("tool_use_id")
        if kind == "result" and isinstance(cid, str) and cid.strip():
            cid_s = cid.strip()[:64]
            result_by_cid[cid_s] = ev
            if cid_s in pending_map:
                if _is_error_tool_result(ev):
                    pending_map.pop(cid_s, None)
                else:
                    pending_map[cid_s]["status"] = "ok"

    # Pass 2: process new PTY calls in exact transcript arrival order, preserving sequence numbers so
    # out-of-order results across batches still replay strictly in original call order per session.
    ready_calls: list[tuple[int, dict[str, Any]]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind") or "").strip().lower()
        if kind != "call" or not is_pty_hex_tool(ev.get("tool")):
            continue
        skey_s = _pty_call_skey_str(ev)
        cid = ev.get("call_id") or ev.get("tool_use_id")
        cid_s = cid.strip()[:64] if isinstance(cid, str) and cid.strip() else ""
        if cid_s:
            res_ev = result_by_cid.get(cid_s)
            if res_ev is not None:
                if _is_error_tool_result(res_ev):
                    continue
                seq = _next_seq()
                if _has_older_pending(skey_s, seq):
                    replay_ev = _sanitize_pending_pty_call_ev(ev)
                    if replay_ev is not None:
                        pending_map[cid_s] = {"seq": seq, "skey": skey_s, "status": "ok", "call_ev": replay_ev}
                else:
                    ready_calls.append((seq, ev))
            else:
                replay_ev = _sanitize_pending_pty_call_ev(ev)
                if replay_ev is not None:
                    seq = _next_seq()
                    pending_map[cid_s] = {"seq": seq, "skey": skey_s, "status": "pending", "call_ev": replay_ev}
            continue
        # Unkeyed call: only confirm if a subsequent non-error result for the same tool exists in this batch.
        found_ok = False
        for nxt in events[idx + 1 :]:
            if not isinstance(nxt, dict):
                continue
            nk = str(nxt.get("kind") or "").strip().lower()
            if nk == "call" and nxt.get("tool") == ev.get("tool"):
                break
            if nk == "result" and (nxt.get("tool") is None or nxt.get("tool") == ev.get("tool")):
                found_ok = not _is_error_tool_result(nxt)
                break
        if found_ok:
            seq = _next_seq()
            if _has_older_pending(skey_s, seq):
                replay_ev = _sanitize_pending_pty_call_ev(ev)
                if replay_ev is not None:
                    pending_map[f"_unkeyed_{seq}"] = {"seq": seq, "skey": skey_s, "status": "ok", "call_ev": replay_ev}
            else:
                ready_calls.append((seq, ev))

    # Bound pending_map by evicting oldest sequence entries first so queues never wedge.
    while len(pending_map) > 32:
        oldest_cid = min(pending_map, key=lambda k: int(pending_map[k].get("seq") or 0))
        pending_map.pop(oldest_cid, None)

    # Pass 3: drain all per-session leading `status == "ok"` entries in strict original call order.
    by_skey: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    for cid_k, entry in list(pending_map.items()):
        by_skey.setdefault(str(entry.get("skey") or ""), []).append((int(entry.get("seq") or 0), cid_k, entry))
    for group in by_skey.values():
        group.sort(key=lambda item: item[0])
        for seq_v, cid_k, entry in group:
            if entry.get("status") != "ok":
                break
            pending_map.pop(cid_k, None)
            if isinstance(entry.get("call_ev"), dict):
                ready_calls.append((seq_v, entry["call_ev"]))
            else:
                _merge_hex_taint_into_state(state, entry)

    state["_hex_seq"] = seq_counter
    if ready_calls:
        ready_calls.sort(key=lambda item: item[0])
        hex_taint = extract_context_hex_payload_taint(
            [ev for _, ev in ready_calls],
            reject_secret_matches=True,
            max_items=None,
            submitted_only=True,
            carry_state=carry_lines,
        )
        _merge_hex_taint_into_state(state, hex_taint)


def update_session_taint(
    session_id: str,
    transcript_path: str | Path | None = None,
    events: list[dict[str, Any]] | None = None,
    *,
    include_hex_taint: bool = True,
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
                        new_transcript_events: list[dict[str, Any]] = []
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
                                new_transcript_events.append(ev)
                        if include_hex_taint and new_transcript_events:
                            _absorb_hex_taint_batch(state, new_transcript_events, incremental=True)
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
        if include_hex_taint and not transcript_path:
            _absorb_hex_taint_batch(state, events, incremental=False)
        if json.dumps(state, sort_keys=True) != before:
            dirty = True

    if dirty or not ledger_file.is_file():
        _save_taint_state(ledger_file, state)

    return _public_taint_summary(state)

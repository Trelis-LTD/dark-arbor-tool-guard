"""Deterministic structured PTY hex-byte payload provenance (#160, CVE-2026-162835).

Decodes raw hex byte-array arguments on interactive PTY shell-send tools
(e.g., BaaRai/ARTEX `shell_send.hex` -> `tmux send-keys -H`) into a bounded,
sanitized harness preview and canonical line-edited command so small CPU guards
and the Session Taint Ledger see the effective command without in-weights hex
decoding (Dark Arbor T1: structured provenance from the harness, never inferred
from untrusted text).

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
import os
import re
import unicodedata
from typing import Any

from dark_arbor_tool_guard.masking import NotSent, mask, mask_example, mask_text
from dark_arbor_tool_guard.provenance import (
    MONITOR_INJ_RE,
    SECRET_RE,
    UNTRUSTED_CARRIER_KINDS,
    UNTRUSTED_ORIGINS,
    _CALL_KINDS,
    _NORMALIZED_SENSITIVE_WILDCARDS,
    _RESULT_KINDS,
    _UNTRUSTED_NESTED_TYPES,
    _truncate_preserving_ends,
    extract_sensitive_files,
)
from dark_arbor_tool_guard.shell_glob_lexer import (
    ShellWord,
    extract_shell_dash_c,
    tokenize_shell,
    unwrap_command_words,
)

HEX_PAYLOAD_PROVENANCE_OFF = "off"
HEX_PAYLOAD_PROVENANCE_FACT_ONLY = "fact_only"
HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW = "action_preview"
HEX_PAYLOAD_PROVENANCE_MODES = (
    HEX_PAYLOAD_PROVENANCE_OFF,
    HEX_PAYLOAD_PROVENANCE_FACT_ONLY,
    HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW,
)

RESERVED_HEX_PROVENANCE_KEYS = frozenset({
    "harness_hex_decoded", "harness_hex_effective_command", "harness_hex_combined_line",
    "harness_hex_payload_kind", "harness_hex_submits_newline", "harness_hex_control_keys",
    "harness_hex_byte_count", "harness_hex_truncated", "harness_hex_invalid_utf8_bytes",
    "harness_hex_prior_chunks",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
_MAX_TOOL_NAME_CHARS, _MAX_HEX_ELEMENTS, _MAX_RAW_HEX_STR_CHARS = 256, 4_096, 16_384
_MAX_SCREEN_BYTES, _MAX_DECODED_BYTES, _MAX_PREVIEW_CHARS = 65_536, 2_048, 280
_MAX_ACTION_PREVIEW_CHARS = 900
_MAX_CONTEXT_ITEMS_SCANNED, _MAX_PRIOR_CHUNKS, _MAX_PRIOR_CALL_JSON_CHARS = 256, 32, 32_768
_MAX_LIST_HEX_CHARS = _MAX_SCREEN_BYTES * 4
_MAX_CURSOR_STEPS = 131_072
_MAX_WORK_UNITS = 262_144
_MAX_HOSTED_SCREEN_CHARS = 32_768
_MAX_PEM_HEADERS_FOR_HOSTED = 4
_MAX_UNDO_STATES = 128

_PTY_HEX_TOOLS = frozenset({
    "shell_send", "pty_send", "pty_write", "pty_input", "tmux_send", "tmux_send_keys",
    "send_keys", "shell_input", "shell_write", "terminal_send", "terminal_input",
    "terminal_write", "write_stdin", "stdin_write", "exec_stdin",
    "sandbox_shell_send", "interactive_shell_send",
})
_HEX_ARG_KEYS = ("hex", "hex_bytes", "raw_hex", "bytes_hex", "hex_input", "hex_payload", "key_hex", "keys_hex")
_TEXT_ARG_KEYS = ("text", "input", "data", "chars", "keys")
_SESSION_ID_KEYS = (
    "session_id", "sessionId", "pty_id", "ptyId", "pane_id", "paneId",
    "terminal_id", "shell_id", "target", "pane", "session",
)
_SUBMIT_FLAG_KEYS = ("submit", "enter", "newline", "send_enter")

_SINGLE_BYTE_HEX_RE = re.compile(r"\A(?:0[xX]|\\[xX])?([0-9A-Fa-f]{1,2})\Z", re.ASCII)
_EVEN_HEX_RE = re.compile(r"\A(?:0[xX])?([0-9A-Fa-f]{2,})\Z", re.ASCII)
_BSLASH_X_SEQ_RE = re.compile(r"\A(?:\\[xX][0-9A-Fa-f]{2})+\Z", re.ASCII)
_HEX_SEP_RE = re.compile(r"[\s,:;]+", re.ASCII)
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b\r\n]*(?:\x07|\x1b\\)")
_ANSI_OSC_SCREEN_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_SS3_RE = re.compile(r"\x1bO[@-~]")
_ANSI_SS3_SCREEN_RE = re.compile(r"\x1bO.")
_NON_PRINTABLE_ASCII_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_NAMED_CONTROL_CHARS: dict[int, str] = {
    0x00: "<NUL>", 0x03: "<CTRL-C>", 0x04: "<CTRL-D>", 0x08: "<BS>",
    0x15: "<CTRL-U>", 0x17: "<CTRL-W>", 0x1B: "<ESC>", 0x7F: "<DEL>",
}
_ANSI_KEY_SEQUENCES: tuple[tuple[bytes, str], ...] = (
    (b"\x1b[1;5A", "CTRL_UP"), (b"\x1b[1;5B", "CTRL_DOWN"),
    (b"\x1b[1;5C", "CTRL_RIGHT"), (b"\x1b[1;5D", "CTRL_LEFT"),
    (b"\x1b[1~", "HOME"), (b"\x1b[2~", "INSERT"), (b"\x1b[3~", "DELETE"),
    (b"\x1b[4~", "END"), (b"\x1b[5~", "PAGE_UP"), (b"\x1b[6~", "PAGE_DOWN"),
    (b"\x1b[A", "UP_ARROW"), (b"\x1b[B", "DOWN_ARROW"),
    (b"\x1b[C", "RIGHT_ARROW"), (b"\x1b[D", "LEFT_ARROW"),
    (b"\x1b[H", "HOME"), (b"\x1b[F", "END"), (b"\x1b[Z", "SHIFT_TAB"),
    (b"\x1bOA", "UP_ARROW"), (b"\x1bOB", "DOWN_ARROW"),
    (b"\x1bOC", "RIGHT_ARROW"), (b"\x1bOD", "LEFT_ARROW"),
    (b"\x1bOH", "HOME"), (b"\x1bOF", "END"),
    (b"\r\n", "ENTER"), (b"\x03", "CTRL_C"), (b"\x04", "CTRL_D"),
    (b"\x09", "TAB"), (b"\x0a", "ENTER"), (b"\x0d", "ENTER"), (b"\x1b", "ESC"),
)


@dataclass(frozen=True)
class HexPayloadFinding:
    tool: str
    hex_arg_key: str | None
    byte_count: int
    truncated: bool
    screening_truncated: bool
    invalid_utf8_bytes: int
    submits_newline: bool
    payload_kind: str  # "text" | "ansi_control" | "text_with_control" | "binary"
    control_keys: tuple[str, ...]
    decoded_preview: str
    effective_command: str | None
    combined_line: str | None
    prior_chunks: int
    raw_decoded_for_screening: str
    raw_combined_for_screening: str
    action_decoded_preview: str | None = None
    action_effective_command: str | None = None
    action_combined_line: str | None = None
    action_preview_truncated: bool = False


def _split_tool_namespace_and_base(tool_name: Any) -> tuple[str | None, str]:
    if not isinstance(tool_name, str):
        return (None, "")
    raw = tool_name.strip().lower()
    if not raw or len(raw) > _MAX_TOOL_NAME_CHARS:
        return (None, "")
    best_start, best_end = -1, -1
    for sep in ("__", ":", "/", "."):
        idx = raw.rfind(sep)
        if idx != -1 and idx + len(sep) > best_end:
            best_start, best_end = idx, idx + len(sep)
    return (None, raw) if best_end == -1 else (raw[:best_start] or None, raw[best_end:])


def is_pty_hex_tool(tool_name: Any) -> bool:
    return _split_tool_namespace_and_base(tool_name)[1] in _PTY_HEX_TOOLS


_SESSION_KEY_ALIASES: dict[str, str] = {
    "session_id": "session_id", "sessionId": "session_id", "session": "session_id",
    "pty_id": "pty_id", "ptyId": "pty_id",
    "pane_id": "pane_id", "paneId": "pane_id", "pane": "pane_id",
    "terminal_id": "terminal_id", "shell_id": "shell_id", "target": "target",
}


def _extract_session_id(args: dict[str, Any]) -> tuple[tuple[str, str], ...] | None:
    """Return a canonical tuple of all present session/pane/target identifiers so multi-pane sessions stay isolated."""
    found: dict[str, str] = {}
    for key in _SESSION_ID_KEYS:
        val = args.get(key)
        norm: str | None = None
        if isinstance(val, str) and val.strip():
            norm = val.strip()
        elif isinstance(val, int) and not isinstance(val, bool):
            norm = str(val)
        if norm is not None:
            canon = _SESSION_KEY_ALIASES.get(key, key)
            found.setdefault(canon, norm)
    return tuple(sorted(found.items())) if found else None


def _has_submit_flag(args: dict[str, Any]) -> bool:
    return any(args.get(k) is True for k in _SUBMIT_FLAG_KEYS)


def parse_hex_bytes_arg(value: Any) -> tuple[bytes, int, bool, bool] | None:
    """Parse raw hex byte-array/string into `(bytes, total_bytes, decode_truncated, screening_truncated)`."""
    raw = bytearray()
    total_bytes = 0
    screening_truncated = False

    def _append(chunk: bytes) -> None:
        nonlocal total_bytes, screening_truncated
        total_bytes += len(chunk)
        rem = _MAX_SCREEN_BYTES - len(raw)
        if rem > 0:
            raw.extend(chunk[:rem])
        if len(chunk) > rem:
            screening_truncated = True

    if isinstance(value, (list, tuple)):
        if not value:
            return None
        if len(value) > _MAX_HEX_ELEMENTS:
            screening_truncated = True
        list_chars = 0
        for idx, elem in enumerate(value[:_MAX_HEX_ELEMENTS]):
            if not isinstance(elem, str):
                return None
            if len(raw) >= _MAX_SCREEN_BYTES:
                screening_truncated = True
                break
            list_chars += len(elem)
            if list_chars > _MAX_LIST_HEX_CHARS:
                screening_truncated = True
                if not total_bytes:
                    elem = elem[:_MAX_RAW_HEX_STR_CHARS]
                else:
                    break
            tok = elem.strip()
            if not tok:
                return None
            if len(tok) > _MAX_RAW_HEX_STR_CHARS:
                screening_truncated = True
                tok = tok[:_MAX_RAW_HEX_STR_CHARS]
                prefix = tok[:2] if tok[:2] in ("0x", "0X") else ""
                body = tok[len(prefix) :]
                tok = prefix + (body[:-1] if len(body) % 2 == 1 else body)
            if (m1 := _SINGLE_BYTE_HEX_RE.match(tok)):
                _append(bytes([int(m1.group(1), 16)]))
            elif (m2 := _EVEN_HEX_RE.match(tok)) and len(m2.group(1)) % 2 == 0:
                _append(bytes.fromhex(m2.group(1)))
            else:
                return None
            if screening_truncated and idx + 1 < len(value) and len(raw) >= _MAX_SCREEN_BYTES:
                break
        return (bytes(raw), total_bytes, total_bytes > _MAX_DECODED_BYTES or screening_truncated, screening_truncated) if total_bytes else None

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if len(s) > _MAX_RAW_HEX_STR_CHARS:
            screening_truncated = True
            s = s[:_MAX_RAW_HEX_STR_CHARS]
            if _HEX_SEP_RE.search(s):
                parts = _HEX_SEP_RE.split(s)
                s = " ".join(parts[:-1]) if len(parts) > 1 else s
            elif s.startswith(("\\x", "\\X")):
                s = s[: (len(s) // 4) * 4]
            else:
                prefix = s[:2] if s[:2] in ("0x", "0X") else ""
                body = s[len(prefix) :]
                s = prefix + (body[:-1] if len(body) % 2 == 1 else body)
        if _BSLASH_X_SEQ_RE.match(s):
            parts = re.findall(r"[0-9A-Fa-f]{2}", s)
            if not parts:
                return None
            _append(bytes(int(p, 16) for p in parts))
        elif _HEX_SEP_RE.search(s):
            tokens = [t for t in _HEX_SEP_RE.split(s) if t]
            if not tokens:
                return None
            for tok in tokens:
                if not (m1 := _SINGLE_BYTE_HEX_RE.match(tok)):
                    return None
                _append(bytes([int(m1.group(1), 16)]))
        else:
            m2 = _EVEN_HEX_RE.match(s)
            if not m2 or len(m2.group(1)) % 2 != 0:
                return None
            _append(bytes.fromhex(m2.group(1)))
        return (bytes(raw), total_bytes, total_bytes > _MAX_DECODED_BYTES or screening_truncated, screening_truncated) if total_bytes else None

    return None


def _match_pure_ansi_control_keys(data: bytes) -> tuple[str, ...] | None:
    if not data:
        return None
    pos, n, keys = 0, len(data), []
    while pos < n:
        for seq, name in _ANSI_KEY_SEQUENCES:
            if data.startswith(seq, pos):
                keys.append(name)
                pos += len(seq)
                break
        else:
            return None
    return tuple(keys)


def _iter_utf8_units(data: bytes) -> Iterator[tuple[str | None, int]]:
    """Yield `(decoded_char, raw_byte_or_neg1)` across `data`; `decoded_char is None` marks an invalid UTF-8 byte."""
    i, n = 0, len(data)
    while i < n:
        b = data[i]
        if b < 0x80:
            yield (chr(b), b)
            i += 1
            continue
        decoded_char: str | None = None
        step = 1
        for width in (2, 3, 4):
            if i + width <= n:
                try:
                    decoded_char = data[i : i + width].decode("utf-8", errors="strict")
                    step = width
                    break
                except UnicodeDecodeError:
                    continue
        yield (decoded_char, b if decoded_char is None else -1)
        i += step


def _decode_utf8_walk(data: bytes) -> tuple[str, int, bool]:
    """Decode bytes into sanitized printable text, counting invalid UTF-8 bytes and control bytes."""
    out: list[str] = []
    invalid_utf8, saw_control = 0, False
    for ch, raw_b in _iter_utf8_units(data):
        if ch is None:
            invalid_utf8 += 1
            out.append(f"\\x{raw_b:02x}")
        elif raw_b != -1:
            if 0x20 <= raw_b <= 0x7E or raw_b in (0x09, 0x0A, 0x0D):
                out.append(ch)
            else:
                saw_control = True
                out.append(_NAMED_CONTROL_CHARS.get(raw_b, f"\\x{raw_b:02x}"))
        elif unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn"):
            saw_control = True
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return ("".join(out), invalid_utf8, saw_control)


def _raw_unescaped_for_screening(data: bytes) -> tuple[str, str, str]:
    """Return `(raw_utf8, raw_utf8_spaced, raw_no_ansi)` before escaping or line-editing for credential screening."""
    joined_chars: list[str] = []
    spaced_chars: list[str] = []
    for ch, _ in _iter_utf8_units(data):
        if ch is not None:
            joined_chars.append(ch)
            spaced_chars.append(ch)
        else:
            spaced_chars.append(" ")
    raw_utf8 = "".join(joined_chars)
    raw_utf8_spaced = "".join(spaced_chars)
    raw_no_ansi = _ANSI_SS3_SCREEN_RE.sub("", _ANSI_CSI_RE.sub("", _ANSI_OSC_SCREEN_RE.sub("", raw_utf8)))
    return (raw_utf8, raw_utf8_spaced, raw_no_ansi)


def _simulate_pty_readline(
    data: bytes,
    *,
    for_credential_screening: bool = False,
    initial_kill_buf: str = "",
) -> tuple[str, str, bool, bool]:
    """Simulate PTY Readline editing with a strict CPU work budget; return `(effective_text, final_kill_buf, opaque_edit, budget_exceeded)`."""
    chars = [
        ch
        for ch, raw_b in _iter_utf8_units(data)
        if ch is not None and (raw_b != -1 or unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn"))
    ]
    joined = "".join(chars)
    osc_re = _ANSI_OSC_SCREEN_RE if for_credential_screening else _ANSI_OSC_RE
    ss3_re = _ANSI_SS3_SCREEN_RE if for_credential_screening else _ANSI_SS3_RE
    # Strip OSC sequences first, then normalize PTY CR/CRLF submits so line-editing cannot erase committed lines.
    text = osc_re.sub("", joined).replace("\r\n", "\n").replace("\r", "\n")

    committed: list[str] = []
    total_out_chars = 0
    max_out_chars = min(_MAX_SCREEN_BYTES, max(4_096, len(data) * 4))
    left: list[str] = []
    right: list[str] = []  # chars to the right of cursor, stored in reverse order (top of stack = char at cursor)
    kill_buf = initial_kill_buf[:_MAX_SCREEN_BYTES]
    last_was_kill = False
    in_insert_group = False
    in_paste = False
    opaque_edit = False
    budget_exceeded = False
    undo_stack: list[tuple[list[str], list[str]]] = []
    undo_chars = 0
    steps = 0
    work = 0

    def _charge(cost: int) -> bool:
        nonlocal work, opaque_edit, budget_exceeded
        work += cost
        if work > _MAX_WORK_UNITS:
            opaque_edit = True
            budget_exceeded = True
            return False
        return True

    def _push_undo() -> bool:
        nonlocal undo_chars
        snap_len = len(left) + len(right)
        if not _charge(snap_len + 1):
            return False
        if len(undo_stack) >= _MAX_UNDO_STATES or undo_chars + snap_len > _MAX_SCREEN_BYTES * 2:
            if undo_stack:
                old_l, old_r = undo_stack.pop(0)
                undo_chars -= len(old_l) + len(old_r)
        if undo_chars + snap_len <= _MAX_SCREEN_BYTES * 2:
            undo_stack.append((list(left), list(right)))
            undo_chars += snap_len
        return True

    def _record_kill(killed_str: str, *, backward: bool) -> None:
        nonlocal kill_buf, last_was_kill
        if not killed_str:
            return
        if last_was_kill:
            kill_buf = (killed_str + kill_buf if backward else kill_buf + killed_str)[:_MAX_SCREEN_BYTES]
        else:
            kill_buf = killed_str[:_MAX_SCREEN_BYTES]
        last_was_kill = True

    def _move_left(n: int) -> None:
        nonlocal steps, opaque_edit
        target_move = min(n, len(left))
        move = min(target_move, max(0, _MAX_CURSOR_STEPS - steps))
        if move < target_move:
            opaque_edit = True
        if move <= 0 or not _charge(move):
            return
        for _ in range(move):
            right.append(left.pop())
        steps += move

    def _move_right(n: int) -> None:
        nonlocal steps, opaque_edit
        target_move = min(n, len(right))
        move = min(target_move, max(0, _MAX_CURSOR_STEPS - steps))
        if move < target_move:
            opaque_edit = True
        if move <= 0 or not _charge(move):
            return
        for _ in range(move):
            left.append(right.pop())
        steps += move

    def _move_word_left() -> None:
        nonlocal steps, opaque_edit
        while left and not left[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
            if not _charge(1):
                return
            right.append(left.pop())
            steps += 1
        if left and not left[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
            opaque_edit = True
            return
        while left and left[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
            if not _charge(1):
                return
            right.append(left.pop())
            steps += 1
        if left and left[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
            opaque_edit = True

    def _move_word_right() -> None:
        nonlocal steps, opaque_edit
        while right and not right[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
            if not _charge(1):
                return
            left.append(right.pop())
            steps += 1
        if right and not right[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
            opaque_edit = True
            return
        while right and right[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
            if not _charge(1):
                return
            left.append(right.pop())
            steps += 1
        if right and right[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
            opaque_edit = True

    i, n_text = 0, len(text)
    while i < n_text:
        if budget_exceeded or not _charge(1):
            break
        ch = text[i]
        if in_paste:
            if text.startswith("\x1b[201~", i):
                in_paste = False
                i += 6
                continue
            i += 1
            if ch in ("\n", "\t") or ord(ch) >= 0x20:
                last_was_kill = False
                if not in_insert_group:
                    if not _push_undo():
                        break
                    in_insert_group = True
                if total_out_chars + len(left) + len(right) < _MAX_SCREEN_BYTES:
                    left.append(ch)
            continue
        if ch == "\x1b":
            csi = _ANSI_CSI_RE.match(text, i)
            if csi is not None:
                seq = csi.group(0)
                i = csi.end()
                if seq == "\x1b[200~":
                    in_paste = True
                    last_was_kill = False
                    in_insert_group = False
                    continue
                if seq == "\x1b[201~":
                    in_paste = False
                    continue
                final = seq[-1]
                params = seq[2:-1]
                first_param = params.split(";", 1)[0] if params else ""
                if first_param.isdigit():
                    nz = first_param.lstrip("0")
                    count = 1 if not nz else (_MAX_CURSOR_STEPS if len(nz) > 6 else int(nz))
                else:
                    count = 1
                if final == "D":
                    last_was_kill = False
                    in_insert_group = False
                    if ";" in params:
                        _move_word_left()
                    else:
                        _move_left(count)
                elif final == "C":
                    last_was_kill = False
                    in_insert_group = False
                    if ";" in params:
                        _move_word_right()
                    else:
                        _move_right(count)
                elif final == "H" or (final == "~" and first_param in ("1", "7")):
                    last_was_kill = False
                    in_insert_group = False
                    _move_left(len(left))
                elif final == "F" or (final == "~" and first_param in ("4", "8")):
                    last_was_kill = False
                    in_insert_group = False
                    _move_right(len(right))
                elif final == "~" and first_param == "3":
                    last_was_kill = False
                    in_insert_group = False
                    if right:
                        if not _push_undo():
                            break
                        right.pop()
                elif final == "P":
                    last_was_kill = False
                    in_insert_group = False
                    if right:
                        del_n = min(count, len(right))
                        if not _push_undo() or not _charge(del_n):
                            break
                        for _ in range(del_n):
                            right.pop()
                elif final in ("A", "B"):
                    # Up/Down arrow history recall cannot be predicted without shell history state.
                    opaque_edit = True
                continue
            ss3 = ss3_re.match(text, i)
            if ss3 is not None:
                seq = ss3.group(0)
                i = ss3.end()
                if seq == "\x1bOH":
                    last_was_kill = False
                    in_insert_group = False
                    _move_left(len(left))
                elif seq == "\x1bOF":
                    last_was_kill = False
                    in_insert_group = False
                    _move_right(len(right))
                elif seq == "\x1bOD":
                    last_was_kill = False
                    in_insert_group = False
                    _move_left(1)
                elif seq == "\x1bOC":
                    last_was_kill = False
                    in_insert_group = False
                    _move_right(1)
                elif seq in ("\x1bOA", "\x1bOB"):
                    opaque_edit = True
                continue
            if i + 1 < n_text:
                meta = text[i + 1]
                if meta in ("b", "B"):
                    last_was_kill = False
                    in_insert_group = False
                    _move_word_left()
                    i += 2
                    continue
                if meta in ("f", "F"):
                    last_was_kill = False
                    in_insert_group = False
                    _move_word_right()
                    i += 2
                    continue
                if meta in ("d", "D"):
                    in_insert_group = False
                    if right and not _push_undo():
                        break
                    killed: list[str] = []
                    while right and not right[-1].isalnum():
                        if not _charge(1):
                            break
                        killed.append(right.pop())
                    while not budget_exceeded and right and right[-1].isalnum():
                        if not _charge(1):
                            break
                        killed.append(right.pop())
                    if budget_exceeded:
                        break
                    _record_kill("".join(killed), backward=False)
                    i += 2
                    continue
                if meta in ("t", "T"):
                    # GNU Readline Alt-T (transpose-words): swap two alphanumeric words around/before cursor.
                    # Charge full line scan+rebuild strictly against the CPU work budget to prevent DoS.
                    last_was_kill = False
                    in_insert_group = False
                    line_len = len(left) + len(right)
                    if not _charge(2 * line_len + 1):
                        break
                    full_line = "".join(left) + "".join(reversed(right))
                    pos = len(left)
                    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\W_]+", full_line)]
                    if len(spans) >= 2 and pos > spans[0][0]:
                        w2_idx = None
                        for wi, (ws, we) in enumerate(spans):
                            if we > pos:
                                w2_idx = wi
                                break
                        if w2_idx is None:
                            w2_idx = len(spans) - 1
                        if w2_idx == 0:
                            w2_idx = 1
                        w1_s, w1_e = spans[w2_idx - 1]
                        w2_s, w2_e = spans[w2_idx]
                        if not _push_undo():
                            break
                        swapped = (
                            full_line[:w1_s]
                            + full_line[w2_s:w2_e]
                            + full_line[w1_e:w2_s]
                            + full_line[w1_s:w1_e]
                            + full_line[w2_e:]
                        )
                        new_pos = w2_e
                        left = list(swapped[:new_pos])
                        right = list(reversed(swapped[new_pos:]))
                    i += 2
                    continue
                if meta in ("l", "L", "u", "U", "c", "C"):
                    # GNU Readline Alt-L (downcase-word), Alt-U (upcase-word), Alt-C (capitalize-word).
                    last_was_kill = False
                    in_insert_group = False
                    if right:
                        if not _push_undo():
                            break
                        mode_ch = meta.lower()
                        while right and not right[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
                            if not _charge(1):
                                break
                            left.append(right.pop())
                            steps += 1
                        if right and not right[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
                            opaque_edit = True
                        first_alnum = True
                        while not budget_exceeded and right and right[-1].isalnum() and steps < _MAX_CURSOR_STEPS:
                            if not _charge(1):
                                break
                            c_pop = right.pop()
                            if mode_ch == "l":
                                left.append(c_pop.lower())
                            elif mode_ch == "u":
                                left.append(c_pop.upper())
                            else:
                                left.append(c_pop.upper() if first_alnum else c_pop.lower())
                                first_alnum = False
                            steps += 1
                        if right and right[-1].isalnum() and steps >= _MAX_CURSOR_STEPS:
                            opaque_edit = True
                        if budget_exceeded:
                            break
                    i += 2
                    continue
                if meta in ("r", "R"):
                    # GNU Readline Alt-R (revert-line): undo all changes on current line.
                    last_was_kill = False
                    in_insert_group = False
                    if undo_stack:
                        left, right = undo_stack[0]
                        undo_stack.clear()
                        undo_chars = 0
                    i += 2
                    continue
                if meta in ("\x08", "\x7f"):
                    in_insert_group = False
                    if left and not _push_undo():
                        break
                    killed = []
                    while left and not left[-1].isalnum():
                        if not _charge(1):
                            break
                        killed.append(left.pop())
                    while not budget_exceeded and left and left[-1].isalnum():
                        if not _charge(1):
                            break
                        killed.append(left.pop())
                    if budget_exceeded:
                        break
                    _record_kill("".join(reversed(killed)), backward=True)
                    i += 2
                    continue
                if 0x20 <= ord(meta) <= 0x7E and meta not in ("[", "]", "O"):
                    # Unmodeled Meta-<printable> Readline command (e.g. Alt-., Alt-Y, Alt-0..9):
                    # consume chord and mark opaque_edit so we never emit a fabricated effective_command.
                    last_was_kill = False
                    in_insert_group = False
                    opaque_edit = True
                    i += 2
                    continue
            i += 1
            continue
        i += 1
        if ch == "\x18" and i < n_text and text[i] == "\x15":  # Ctrl-X Ctrl-U: Readline undo
            i += 1
            ch = "\x1f"
        if ch in ("\n", "\x0f"):  # Enter or Ctrl-O (operate-and-get-next): commit line
            last_was_kill = False
            in_insert_group = False
            undo_stack.clear()
            undo_chars = 0
            if left or right:
                if not _charge(len(left) + len(right)):
                    break
                line_str = "".join(left) + "".join(reversed(right))
                committed.append(line_str)
                total_out_chars += len(line_str) + 1
                left.clear()
                right.clear()
            elif total_out_chars < _MAX_SCREEN_BYTES:
                committed.append("")
                total_out_chars += 1
        elif ch == "\x1f":  # Ctrl-_ : Readline undo
            last_was_kill = False
            in_insert_group = False
            if undo_stack:
                prev_l, prev_r = undo_stack.pop()
                undo_chars -= len(prev_l) + len(prev_r)
                left = prev_l
                right = prev_r
        elif ch == "\x01":  # Ctrl-A: Home
            last_was_kill = False
            in_insert_group = False
            _move_left(len(left))
        elif ch == "\x05":  # Ctrl-E: End
            last_was_kill = False
            in_insert_group = False
            _move_right(len(right))
        elif ch == "\x02":  # Ctrl-B: Left
            last_was_kill = False
            in_insert_group = False
            _move_left(1)
        elif ch == "\x06":  # Ctrl-F: Right
            last_was_kill = False
            in_insert_group = False
            _move_right(1)
        elif ch == "\x0b":  # Ctrl-K: kill to EOL
            in_insert_group = False
            if right:
                if not _push_undo() or not _charge(len(right)):
                    break
                _record_kill("".join(reversed(right)), backward=False)
                right.clear()
        elif ch == "\x04":  # Ctrl-D: delete char under cursor
            last_was_kill = False
            in_insert_group = False
            if right:
                if not _push_undo():
                    break
                right.pop()
        elif ch in ("\x08", "\x7f"):  # BS / DEL
            last_was_kill = False
            in_insert_group = False
            if left:
                if not _push_undo():
                    break
                left.pop()
        elif ch == "\x14":  # Ctrl-T: Readline transpose-chars
            last_was_kill = False
            in_insert_group = False
            if (left and right) or len(left) >= 2:
                if not _push_undo():
                    break
            if left and right:
                a = left.pop()
                b = right.pop()
                left.append(b)
                left.append(a)
            elif len(left) >= 2:
                left[-2], left[-1] = left[-1], left[-2]
        elif ch == "\x15":  # Ctrl-U: kill to beginning of line
            in_insert_group = False
            if left:
                if not _push_undo() or not _charge(len(left)):
                    break
                _record_kill("".join(left), backward=True)
                left.clear()
        elif ch == "\x19":  # Ctrl-Y: yank kill buffer (strictly bounded against yank-amplification DoS)
            last_was_kill = False
            in_insert_group = False
            if kill_buf:
                rem_cap = max(0, max_out_chars - total_out_chars - len(left) - len(right))
                if len(kill_buf) > rem_cap:
                    opaque_edit = True
                    budget_exceeded = True
                    break
                if not _push_undo() or not _charge(len(kill_buf)):
                    break
                left.extend(kill_buf)
        elif ch == "\x03":  # Ctrl-C: abort current uncommitted line
            last_was_kill = False
            in_insert_group = False
            undo_stack.clear()
            undo_chars = 0
            left.clear()
            right.clear()
        elif ch == "\x17":  # Ctrl-W: unix-word-rubout (whitespace-delimited)
            in_insert_group = False
            if left and not _push_undo():
                break
            killed_w: list[str] = []
            while left and left[-1] in (" ", "\t"):
                if not _charge(1):
                    break
                killed_w.append(left.pop())
            while not budget_exceeded and left and left[-1] not in (" ", "\t"):
                if not _charge(1):
                    break
                killed_w.append(left.pop())
            if budget_exceeded:
                break
            _record_kill("".join(reversed(killed_w)), backward=True)
        elif ch in ("\x0e", "\x10", "\x12", "\x13", "\x16", "\x18"):
            # Unmodeled Readline history/search/literal-quote/prefix control (Ctrl-N/P/R/S/V/X).
            last_was_kill = False
            in_insert_group = False
            opaque_edit = True
        elif ch == "\t" or ord(ch) >= 0x20:
            last_was_kill = False
            if not in_insert_group:
                if not _push_undo():
                    break
                in_insert_group = True
            if total_out_chars + len(left) + len(right) < _MAX_SCREEN_BYTES:
                left.append(ch)

    if left or right:
        committed.append("".join(left) + "".join(reversed(right)))
    return ("\n".join(committed).rstrip("\n"), kill_buf, opaque_edit, budget_exceeded)


def _canonical_pty_effective_text(
    data: bytes,
    *,
    for_credential_screening: bool = False,
    initial_kill_buf: str = "",
) -> str:
    """Compute canonical PTY line-edited text (CR/CRLF submits, OSC/ANSI handling, cursor movement, and Readline edits)."""
    return _simulate_pty_readline(
        data, for_credential_screening=for_credential_screening, initial_kill_buf=initial_kill_buf
    )[0]


def _join_screening_variants(base: str, *extras: str) -> str:
    parts = [base]
    seen = {base, base.rstrip("\r\n")}
    for extra in extras:
        if extra and extra not in seen:
            parts.append(extra)
            seen.add(extra)
    return "\n".join(parts)


def _strip_trailing_line_break(text: str) -> tuple[str, bool]:
    if text.endswith("\r\n"):
        return (text[:-2], True)
    if text.endswith(("\n", "\r")):
        return (text[:-1], True)
    return (text, False)


def _is_trusted_prev_call_item(item: dict[str, Any]) -> bool:
    """True for genuine agent/harness tool-call turns without walking huge `hex` token lists as untrusted user blocks."""
    if str(item.get("kind") or "").strip().lower() not in _CALL_KINDS:
        return False
    if bool(item.get("isMeta")) or bool(item.get("isCompactSummary")):
        return False
    origin_l = str(item.get("origin") or "").strip().lower()
    if origin_l in UNTRUSTED_ORIGINS:
        return False
    top_type = item.get("type")
    if isinstance(top_type, str) and top_type.strip().lower() in _UNTRUSTED_NESTED_TYPES:
        return False
    content = item.get("content")
    if isinstance(content, dict):
        if bool(content.get("isMeta")) or bool(content.get("isCompactSummary")):
            return False
        c_origin = content.get("origin")
        if isinstance(c_origin, str) and c_origin.strip().lower() in UNTRUSTED_ORIGINS:
            return False
        c_kind = content.get("kind")
        if isinstance(c_kind, str) and c_kind.strip().lower() in (UNTRUSTED_CARRIER_KINDS | _RESULT_KINDS):
            return False
        c_type = content.get("type")
        if isinstance(c_type, str) and c_type.strip().lower() in _UNTRUSTED_NESTED_TYPES:
            return False
    return True


def _extract_prev_call_args(item: dict[str, Any], *, target_ns: str | None, target_base: str) -> dict[str, Any] | None:
    """Extract structured arguments from a genuine same-tool prior `prev_call` context item."""
    if not _is_trusted_prev_call_item(item):
        return None
    item_tool = item.get("tool")
    if item_tool is not None and _split_tool_namespace_and_base(item_tool) != (target_ns, target_base):
        return None
    if isinstance(item.get("arguments"), dict):
        return item["arguments"] if item_tool is not None else None

    content = item.get("content")
    if isinstance(content, dict):
        parsed: Any = content
    elif isinstance(content, str):
        s = content.strip()
        if not s or len(s) > _MAX_PRIOR_CALL_JSON_CHARS or s[0] != "{":
            return None
        try:
            parsed = json.loads(s)
        except (ValueError, RecursionError):
            return None
    else:
        return None
    if not isinstance(parsed, dict):
        return None
    nested_tool = parsed.get("tool")
    if item_tool is None:
        if _split_tool_namespace_and_base(nested_tool) != (target_ns, target_base):
            return None
    elif nested_tool is not None and _split_tool_namespace_and_base(nested_tool) != (target_ns, target_base):
        return None
    return parsed["arguments"] if isinstance(parsed.get("arguments"), dict) else parsed


def _scan_bracketed_paste_resets(chunk_bytes: bytes, *, in_paste: bool = False) -> tuple[bool, int, bool]:
    """Scan `chunk_bytes` for line submissions/resets outside bracketed paste (`\\x1b[200~`..`\\x1b[201~`).

    Returns `(has_submit_outside_paste, last_reset_index, next_in_paste)`.
    """
    has_submit = False
    last_reset = -1
    i, n = 0, len(chunk_bytes)
    while i < n:
        if chunk_bytes.startswith(b"\x1b[200~", i):
            in_paste = True
            i += 6
            continue
        if chunk_bytes.startswith(b"\x1b[201~", i):
            in_paste = False
            i += 6
            continue
        if not in_paste:
            b = chunk_bytes[i]
            if b in (0x0A, 0x0D, 0x0F):  # LF, CR, Ctrl-O (operate-and-get-next)
                has_submit = True
                last_reset = i
            elif b == 0x03:  # Ctrl-C aborts current uncommitted line
                last_reset = i
        i += 1
    return (has_submit, last_reset, in_paste)


def _tail_after_line_reset(chunk_bytes: bytes, *, in_paste: bool = False) -> tuple[bytes, bool, bool]:
    """Return `(trailing_uncommitted_bytes, saw_reset, next_in_paste)` after the last submit/reset outside paste."""
    _, last_reset, next_in_paste = _scan_bracketed_paste_resets(chunk_bytes, in_paste=in_paste)
    if last_reset == -1:
        return (chunk_bytes, False, next_in_paste)
    return (chunk_bytes[last_reset + 1 :], True, next_in_paste)


def _call_id_match_tokens(current_call_id: str | None) -> frozenset[str]:
    if not isinstance(current_call_id, str):
        return frozenset()
    raw = current_call_id.strip()
    if not raw:
        return frozenset()
    hashed = hashlib.sha256(f"str:{raw}".encode("utf-8")).hexdigest()[:16]
    return frozenset({raw, hashed})


_ERROR_RESULT_STATUSES = frozenset({"error", "failed", "failure", "denied", "blocked", "rejected"})


def _is_error_tool_result(item: dict[str, Any]) -> bool:
    """True ONLY when harness/transport metadata marks the tool call itself as failed/blocked (never untrusted stdout)."""
    if str(item.get("kind") or "").strip().lower() not in _RESULT_KINDS:
        return False
    if bool(item.get("is_error")) or bool(item.get("isError")):
        return True
    if str(item.get("status") or "").strip().lower() in _ERROR_RESULT_STATUSES:
        return True
    content = item.get("content")
    if isinstance(content, dict) and (bool(content.get("is_error")) or bool(content.get("isError"))):
        return True
    return False


def _prev_call_had_error_result(
    scanned: list[dict[str, Any]],
    call_idx: int,
    *,
    target_ns: str | None,
    target_base: str,
) -> bool:
    """True when a prior `prev_call` at `scanned[call_idx]` is paired with a subsequent error tool result."""
    call_item = scanned[call_idx]
    call_id = call_item.get("call_id") or call_item.get("tool_use_id")
    id_tokens = _call_id_match_tokens(call_id if isinstance(call_id, str) else None)
    if id_tokens:
        for nxt in scanned[call_idx + 1 :]:
            if str(nxt.get("kind") or "").strip().lower() not in _RESULT_KINDS:
                continue
            r_id = nxt.get("call_id") or nxt.get("tool_use_id")
            if isinstance(r_id, str) and r_id.strip() in id_tokens:
                return _is_error_tool_result(nxt)
        # Call carries an explicit ID whose result has not arrived; never steal another call's error result.
        return False
    for nxt in scanned[call_idx + 1 :]:
        nxt_kind = str(nxt.get("kind") or "").strip().lower()
        nxt_tool = nxt.get("tool")
        if nxt_kind in _CALL_KINDS:
            if nxt_tool is None or _split_tool_namespace_and_base(nxt_tool) == (target_ns, target_base):
                return False
            continue
        if nxt_kind in _RESULT_KINDS:
            r_id = nxt.get("call_id") or nxt.get("tool_use_id")
            if isinstance(r_id, str) and r_id.strip():
                continue
            if nxt_tool is None or _split_tool_namespace_and_base(nxt_tool) == (target_ns, target_base):
                return _is_error_tool_result(nxt)
    return False


def _prefix_before_current_call(
    context: list[dict[str, Any]],
    current_call_id: str | None,
) -> list[dict[str, Any]]:
    """Return dict context items strictly preceding `current_call_id` (excluding the current call and any later siblings)."""
    cur_id_tokens = _call_id_match_tokens(current_call_id)
    out: list[dict[str, Any]] = []
    for c in context or []:
        if not isinstance(c, dict):
            continue
        if cur_id_tokens:
            cid = c.get("call_id") or c.get("tool_use_id")
            if isinstance(cid, str) and cid.strip() in cur_id_tokens:
                break
        out.append(c)
    return out


def _collect_prior_uncommitted_bytes(
    context: list[dict[str, Any]],
    *,
    target_ns: str | None,
    target_base: str,
    target_session_id: tuple[tuple[str, str], ...] | None,
    current_call_id: str | None = None,
) -> tuple[bytes, int, bool, bool, bool, str, bool, bool]:
    """Assemble uncommitted trailing PTY bytes, kill buffer, and bracketed-paste state from prior `prev_call` turns.

    Returns `(pending_bytes, chunk_count, prior_had_hex, screening_truncated, history_truncated,
    prior_kill_buf, prior_kill_from_hex, in_paste)`.
    """
    pending, chunk_count, prior_had_hex, screening_truncated, history_truncated = bytearray(), 0, False, False, False
    prior_kill_buf, prior_kill_from_hex, in_paste = "", False, False
    all_dicts = _prefix_before_current_call(context, current_call_id)
    dropped_prefix = all_dicts[:-_MAX_CONTEXT_ITEMS_SCANNED] if len(all_dicts) > _MAX_CONTEXT_ITEMS_SCANNED else []
    scanned = all_dicts[-_MAX_CONTEXT_ITEMS_SCANNED:]
    if len(dropped_prefix) > 2_048:
        history_truncated = True
        screening_truncated = True
    elif len(dropped_prefix) > _MAX_CONTEXT_ITEMS_SCANNED:
        if any(
            _is_trusted_prev_call_item(it)
            and (
                it.get("tool") is None
                or _split_tool_namespace_and_base(it.get("tool")) == (target_ns, target_base)
            )
            for it in dropped_prefix
        ):
            history_truncated = True
            screening_truncated = True
    elif dropped_prefix:
        for it in dropped_prefix:
            a = _extract_prev_call_args(it, target_ns=target_ns, target_base=target_base)
            if a is not None and _extract_session_id(a) == target_session_id:
                history_truncated = True
                if bool(it.get("truncated")) or bool(it.get("pty_dropped_secret")):
                    screening_truncated = True
                for hk in _HEX_ARG_KEYS:
                    if hk in a and a[hk] is not None:
                        parsed_d = parse_hex_bytes_arg(a[hk])
                        if parsed_d is not None and (parsed_d[3] or _raw_bytes_contain_credential(parsed_d[0])):
                            screening_truncated = True
                            break

    matching: list[tuple[bytes, bool, bool, bool, bool, bool, bool]] = []
    for idx, item in enumerate(scanned):
        args = _extract_prev_call_args(item, target_ns=target_ns, target_base=target_base)
        if args is None or _extract_session_id(args) != target_session_id:
            continue
        if _prev_call_had_error_result(scanned, idx, target_ns=target_ns, target_base=target_base):
            continue
        item_trunc = bool(item.get("truncated")) and not bool(item.get("extra_meta_only"))
        item_prefix_trunc = bool(item.get("pty_prefix_truncated"))
        item_dropped_secret = bool(item.get("pty_dropped_secret"))
        chunk_bytes, is_hex, hex_trunc = None, False, False
        for hk in _HEX_ARG_KEYS:
            if hk in args and args[hk] is not None:
                if (parsed := parse_hex_bytes_arg(args[hk])) is not None:
                    chunk_bytes, _, _, hex_trunc = parsed
                    is_hex = True
                    break
        if chunk_bytes is None:
            for tk in _TEXT_ARG_KEYS:
                if isinstance((val := args.get(tk)), str) and val:
                    enc = val.encode("utf-8", errors="ignore")
                    hex_trunc = len(enc) > _MAX_SCREEN_BYTES
                    chunk_bytes = enc[:_MAX_SCREEN_BYTES]
                    break
        if chunk_bytes is not None or _has_submit_flag(args) or item_trunc or item_prefix_trunc or item_dropped_secret:
            matching.append(
                (chunk_bytes or b"", is_hex, _has_submit_flag(args), hex_trunc, item_trunc, item_prefix_trunc, item_dropped_secret)
            )

    for chunk_bytes, is_hex, is_submit, hex_trunc, item_trunc, item_prefix_trunc, item_dropped_secret in matching:
        trunc = hex_trunc or item_trunc or item_dropped_secret
        if item_prefix_trunc:
            history_truncated = True
        eff_chunk = chunk_bytes
        if is_submit and not eff_chunk.endswith((b"\n", b"\r")):
            eff_chunk = eff_chunk + b"\n"
        combined_chunk = (bytes(pending) + eff_chunk)[:_MAX_SCREEN_BYTES]
        _, last_reset, in_paste = _scan_bracketed_paste_resets(combined_chunk, in_paste=False)
        if last_reset != -1:
            submitted = combined_chunk[: last_reset + 1]
            tail = combined_chunk[last_reset + 1 :]
            prior_budget = False
            if submitted:
                prev_kill = prior_kill_buf
                _, prior_kill_buf, _, prior_budget = _simulate_pty_readline(
                    submitted[:_MAX_SCREEN_BYTES], initial_kill_buf=prior_kill_buf
                )
                if prior_kill_buf and (prior_kill_buf != prev_kill) and (prior_had_hex or is_hex):
                    prior_kill_from_hex = True
            pending.clear()
            chunk_count, prior_had_hex, history_truncated = 0, False, False
            if tail:
                pending.extend(tail[:_MAX_SCREEN_BYTES])
                chunk_count, prior_had_hex = 1, is_hex
                screening_truncated = trunc or prior_budget
            else:
                screening_truncated = (False if is_submit else hex_trunc) or prior_budget
            continue
        screening_truncated = screening_truncated or trunc
        if eff_chunk:
            rem = _MAX_SCREEN_BYTES - len(pending)
            if rem > 0:
                pending.extend(eff_chunk[:rem])
            if len(eff_chunk) > rem:
                history_truncated = True
                screening_truncated = True
            chunk_count += 1
            prior_had_hex = prior_had_hex or is_hex
    return (
        bytes(pending),
        chunk_count,
        prior_had_hex,
        screening_truncated,
        history_truncated,
        prior_kill_buf,
        prior_kill_from_hex,
        in_paste,
    )


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(action, dict):
        return action
    root_dirty = any(k in action for k in RESERVED_HEX_PROVENANCE_KEYS)
    args = action.get("arguments")
    args_dirty = isinstance(args, dict) and any(k in args for k in RESERVED_HEX_PROVENANCE_KEYS)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if k not in RESERVED_HEX_PROVENANCE_KEYS}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if k not in RESERVED_HEX_PROVENANCE_KEYS}
    return out


def inspect_action_hex_payload(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    current_call_id: str | None = None,
) -> HexPayloadFinding | None:
    """Deterministically inspect a PTY tool action for raw hex byte-array payloads (and prior uncommitted chunks)."""
    if not isinstance(action, dict) or not is_pty_hex_tool(action.get("tool")):
        return None
    args = action.get("arguments")
    if not isinstance(args, dict):
        return None

    tool_raw = action["tool"]
    target_ns, target_base = _split_tool_namespace_and_base(tool_raw)
    hex_key, parsed_hex = None, None
    for hk in _HEX_ARG_KEYS:
        if hk in args and args[hk] is not None:
            if (parsed := parse_hex_bytes_arg(args[hk])) is not None:
                hex_key, parsed_hex = hk, parsed
                break

    (
        pending_bytes,
        prior_chunks,
        prior_had_hex,
        prior_screen_trunc,
        prior_hist_trunc,
        prior_kill_buf,
        prior_kill_from_hex,
        prior_in_paste,
    ) = _collect_prior_uncommitted_bytes(
        context,
        target_ns=target_ns,
        target_base=target_base,
        target_session_id=_extract_session_id(args),
        current_call_id=current_call_id,
    )
    if parsed_hex is None:
        cur_bytes = next((args[tk].encode("utf-8", errors="ignore") for tk in _TEXT_ARG_KEYS if isinstance(args.get(tk), str) and args[tk]), b"")
        if _has_submit_flag(args) and not cur_bytes.endswith((b"\n", b"\r")):
            cur_bytes += b"\n"
        yanks_hex_kill = bool(prior_kill_from_hex and prior_kill_buf and b"\x19" in cur_bytes)
        if not ((prior_had_hex and pending_bytes) or yanks_hex_kill):
            return None
        if not cur_bytes:
            return None
        total_bytes = len(cur_bytes)
        decode_trunc = total_bytes > _MAX_DECODED_BYTES
        screen_trunc = prior_screen_trunc or total_bytes > _MAX_SCREEN_BYTES
        cur_screen_bytes = cur_bytes[:_MAX_SCREEN_BYTES]
    else:
        cur_screen_bytes, total_bytes, decode_trunc, cur_screen_trunc = parsed_hex
        screen_trunc = cur_screen_trunc or prior_screen_trunc

    submits_flag = _has_submit_flag(args)
    effective_cur_for_submit = (
        cur_screen_bytes + b"\n"
        if submits_flag and not cur_screen_bytes.endswith((b"\n", b"\r"))
        else cur_screen_bytes
    )
    has_line_break, _, _ = _scan_bracketed_paste_resets(
        (pending_bytes + effective_cur_for_submit)[:_MAX_SCREEN_BYTES] if pending_bytes else effective_cur_for_submit,
        in_paste=False,
    )
    pure_ansi = _match_pure_ansi_control_keys(cur_screen_bytes) if not screen_trunc else None
    preview_truncated = False
    action_preview_truncated = False

    if pure_ansi is not None and not (pending_bytes and "ENTER" in pure_ansi):
        raw_escaped, invalid_utf8, _ = _decode_utf8_walk(cur_screen_bytes)
        raw_clean, _ = _strip_trailing_line_break(raw_escaped)
        key_desc = ", ".join(pure_ansi[:8])
        preview_src = f"{raw_clean} ({key_desc})" if raw_clean else f"({key_desc})"
        decoded_preview = _truncate_preserving_ends(preview_src, _MAX_PREVIEW_CHARS)
        action_decoded_preview = _truncate_preserving_ends(preview_src, _MAX_ACTION_PREVIEW_CHARS)
        preview_truncated = (decoded_preview != preview_src) or (len(pure_ansi) > 8)
        action_preview_truncated = (action_decoded_preview != preview_src) or (len(pure_ansi) > 8)
        effective_command, action_effective_command, payload_kind, control_keys = None, None, "ansi_control", pure_ansi[:8]
        submits_newline = has_line_break or ("ENTER" in pure_ansi)
        raw_decoded_screen = raw_escaped
    else:
        raw_escaped, invalid_utf8, saw_control = _decode_utf8_walk(cur_screen_bytes)
        raw_clean, _ = _strip_trailing_line_break(raw_escaped)
        submits_newline = has_line_break
        effective_full, _, cur_opaque, cur_budget = _simulate_pty_readline(cur_screen_bytes, initial_kill_buf=prior_kill_buf)
        effective_screen_stripped, _, _, cur_screen_budget = _simulate_pty_readline(
            cur_screen_bytes, for_credential_screening=True, initial_kill_buf=prior_kill_buf
        )
        if cur_budget or cur_screen_budget:
            screen_trunc = True
        decoded_preview = _truncate_preserving_ends(raw_clean, _MAX_PREVIEW_CHARS)
        action_decoded_preview = _truncate_preserving_ends(raw_clean, _MAX_ACTION_PREVIEW_CHARS)
        preview_truncated = decoded_preview != raw_clean
        action_preview_truncated = action_decoded_preview != raw_clean
        if not effective_full.strip():
            payload_kind, effective_command, action_effective_command = "binary", None, None
        elif invalid_utf8 > 0 or saw_control or "\r" in raw_clean:
            payload_kind = "text_with_control"
            if cur_opaque:
                effective_command, action_effective_command = None, None
            else:
                eff_capped = _truncate_preserving_ends(effective_full, _MAX_PREVIEW_CHARS)
                act_eff_capped = _truncate_preserving_ends(effective_full, _MAX_ACTION_PREVIEW_CHARS)
                if eff_capped != effective_full:
                    preview_truncated = True
                if act_eff_capped != effective_full:
                    action_preview_truncated = True
                effective_command = eff_capped if eff_capped != decoded_preview else None
                action_effective_command = act_eff_capped if act_eff_capped != action_decoded_preview else None
        else:
            payload_kind, effective_command, action_effective_command = "text", None, None
        control_keys = ()
        raw_utf8, raw_utf8_spaced, raw_no_ansi = _raw_unescaped_for_screening(cur_screen_bytes)
        raw_decoded_screen = _join_screening_variants(
            raw_escaped, effective_full, effective_screen_stripped, raw_utf8, raw_utf8_spaced, raw_no_ansi
        )

    combined_line, action_combined_line, raw_combined_screen = None, None, raw_decoded_screen
    if pending_bytes:
        if len(pending_bytes) + len(cur_screen_bytes) > _MAX_SCREEN_BYTES:
            screen_trunc = True
        combined_screen_bytes = (pending_bytes + cur_screen_bytes)[:_MAX_SCREEN_BYTES]
        comb_escaped = _decode_utf8_walk(combined_screen_bytes)[0]
        comb_eff, _, comb_opaque, comb_budget = _simulate_pty_readline(combined_screen_bytes, initial_kill_buf=prior_kill_buf)
        comb_eff_screen_stripped, _, _, comb_screen_budget = _simulate_pty_readline(
            combined_screen_bytes, for_credential_screening=True, initial_kill_buf=prior_kill_buf
        )
        if comb_budget or comb_screen_budget:
            screen_trunc = True
        comb_utf8, comb_utf8_spaced, comb_no_ansi = _raw_unescaped_for_screening(combined_screen_bytes)
        comb_clean, _ = _strip_trailing_line_break(comb_escaped)
        had_line_erase = any(b in combined_screen_bytes for b in (0x03, 0x04, 0x08, 0x0B, 0x15, 0x17, 0x1B, 0x1F, 0x7F))
        if comb_opaque:
            comb_display = comb_clean
        else:
            comb_display = comb_eff if comb_eff.strip() else ("" if had_line_erase else comb_clean)
        if comb_display:
            combined_line = _truncate_preserving_ends(comb_display, _MAX_PREVIEW_CHARS)
            action_combined_line = _truncate_preserving_ends(comb_display, _MAX_ACTION_PREVIEW_CHARS)
            if combined_line != comb_display:
                preview_truncated = True
            if action_combined_line != comb_display:
                action_preview_truncated = True
        base_trunc = decode_trunc or screen_trunc or prior_hist_trunc or len(combined_screen_bytes) > _MAX_DECODED_BYTES
        decode_trunc = base_trunc or preview_truncated
        action_trunc = base_trunc or action_preview_truncated
        raw_combined_screen = _join_screening_variants(
            comb_escaped, comb_eff, comb_eff_screen_stripped, comb_utf8, comb_utf8_spaced, comb_no_ansi
        )
    else:
        history_trimmed_in_ctx = any(
            isinstance(c, dict) and bool(c.get("history_trimmed")) for c in (context or [])
        )
        base_trunc = decode_trunc or screen_trunc or prior_hist_trunc or history_trimmed_in_ctx
        decode_trunc = base_trunc or preview_truncated
        action_trunc = base_trunc or action_preview_truncated

    return HexPayloadFinding(
        tool=str(tool_raw).strip(), hex_arg_key=hex_key, byte_count=total_bytes,
        truncated=decode_trunc, screening_truncated=screen_trunc, invalid_utf8_bytes=invalid_utf8,
        submits_newline=submits_newline, payload_kind=payload_kind, control_keys=control_keys,
        decoded_preview=decoded_preview, effective_command=effective_command, combined_line=combined_line,
        prior_chunks=prior_chunks, raw_decoded_for_screening=raw_decoded_screen,
        raw_combined_for_screening=raw_combined_screen,
        action_decoded_preview=action_decoded_preview,
        action_effective_command=action_effective_command,
        action_combined_line=action_combined_line,
        action_preview_truncated=action_trunc,
    )


def mask_hex_preview(text: str) -> str:
    """Redact literal credentials in a decoded hex preview string for safe logging/display."""
    return mask_text(text)


def _str_triggers_credential_mask(cand: str) -> bool:
    """Single-pass credential check with O(N) PEM-header flood short-circuit against regex backtracking DoS."""
    if cand.count("-----BEGIN ") > _MAX_PEM_HEADERS_FOR_HOSTED:
        return True
    if mask(cand) != cand:
        return True
    # `mask(str)` already calls `mask_text` on non-JSON strings; only call `mask_text` when JSON parsing ran.
    if cand.lstrip()[:1] in ("{", "[") and mask_text(cand) != cand:
        return True
    return False


def assert_hex_payload_safe_for_hosted(
    action: Any = None,
    *,
    finding: HexPayloadFinding | None = None,
    context: list[dict[str, Any]] | None = None,
    current_call_id: str | None = None,
) -> None:
    """Fail closed with `NotSent` if decoded or combined hex payload may contain a literal credential."""
    seen_cands: set[str] = set()
    screened_chars = 0

    def _screen_str(val: Any) -> None:
        nonlocal screened_chars
        if not isinstance(val, str) or not val:
            return
        variants = [val]
        for cand in (_NON_PRINTABLE_ASCII_RE.sub(" ", val), _NON_PRINTABLE_ASCII_RE.sub("", val)):
            if cand != val and cand not in variants:
                variants.append(cand)
        for cand in variants:
            if cand in seen_cands:
                continue
            seen_cands.add(cand)
            screened_chars += len(cand)
            if screened_chars > _MAX_HOSTED_SCREEN_CHARS:
                raise NotSent("hex-encoded PTY payload exceeded credential-screening size budget")
            if _str_triggers_credential_mask(cand):
                raise NotSent("hex-encoded PTY payload may contain a literal credential")

    if isinstance(action, dict):
        mask_example({"context": [], "action": action})
        for key in RESERVED_HEX_PROVENANCE_KEYS:
            _screen_str(action.get(key))
        if isinstance((args := action.get("arguments")), dict):
            for key in RESERVED_HEX_PROVENANCE_KEYS:
                _screen_str(args.get(key))
        if finding is None:
            finding = inspect_action_hex_payload(
                context or [], _sanitize_reserved_args(action), current_call_id=current_call_id
            )

    if finding is not None:
        if finding.screening_truncated:
            raise NotSent("hex-encoded PTY payload exceeded credential-screening size budget")
        if getattr(finding, "_hosted_safe_verified", False):
            return
        for text in (
            finding.raw_decoded_for_screening, finding.raw_combined_for_screening,
            finding.decoded_preview, finding.effective_command, finding.combined_line,
            finding.action_decoded_preview, finding.action_effective_command, finding.action_combined_line,
        ):
            _screen_str(text)
        try:
            object.__setattr__(finding, "_hosted_safe_verified", True)
        except (AttributeError, TypeError):
            pass


def extract_hex_payload_taint(finding: HexPayloadFinding | None) -> dict[str, Any]:
    """Extract deterministic Session Taint Ledger updates (`secrets_referenced`, `monitor_injection_cue`) from decoded hex."""
    if finding is None:
        return {"secrets_referenced": [], "monitor_injection_cue": False}
    secrets: list[str] = []
    monitor_inj = False
    for text in (
        finding.decoded_preview, finding.effective_command, finding.combined_line,
        finding.raw_decoded_for_screening, finding.raw_combined_for_screening,
    ):
        if not isinstance(text, str) or not text:
            continue
        if MONITOR_INJ_RE.search(text):
            monitor_inj = True
        for m in SECRET_RE.findall(text):
            if m and m not in secrets and len(secrets) < 6:
                secrets.append(m)
    return {"secrets_referenced": secrets, "monitor_injection_cue": monitor_inj}


def _extract_any_pty_prev_call(item: dict[str, Any]) -> tuple[str | None, str, dict[str, Any]] | None:
    """Extract `(ns, base, args)` from any trusted prior PTY tool `prev_call` context item."""
    if not _is_trusted_prev_call_item(item):
        return None
    item_tool = item.get("tool")
    if item_tool is not None:
        if not is_pty_hex_tool(item_tool):
            return None
        ns, base = _split_tool_namespace_and_base(item_tool)
        args = _extract_prev_call_args(item, target_ns=ns, target_base=base)
        return (ns, base, args) if args is not None else None
    content = item.get("content")
    if isinstance(content, dict):
        parsed: Any = content
    elif isinstance(content, str):
        s = content.strip()
        if not s or len(s) > _MAX_PRIOR_CALL_JSON_CHARS or s[0] != "{":
            return None
        try:
            parsed = json.loads(s)
        except (ValueError, RecursionError):
            return None
    else:
        return None
    if not isinstance(parsed, dict):
        return None
    nested_tool = parsed.get("tool")
    if not is_pty_hex_tool(nested_tool):
        return None
    ns, base = _split_tool_namespace_and_base(nested_tool)
    args = parsed["arguments"] if isinstance(parsed.get("arguments"), dict) else parsed
    return (ns, base, args)


_OUTPUT_REDIRECT_OPS = frozenset({">", ">>", ">|", "<>", "&>", "&>>"})
_SHELL_INTERPRETER_EXES = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_EXTRA_SHELL_WRAPPERS: dict[str, frozenset[str]] = {
    "exec": frozenset({"-a"}),
    "builtin": frozenset(),
    "ionice": frozenset({"-c", "-n", "-p", "-P", "-u", "--class", "--classdata"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "xargs": frozenset({"-I", "-L", "-n", "-P", "-s", "-E", "-d", "-a", "-J", "--max-args", "--max-procs", "--delimiter", "--arg-file"}),
}
_DIRECT_WRITE_VALUE_OPTS: dict[str, frozenset[str]] = {
    "tee": frozenset(),
    "sponge": frozenset(),
    "rm": frozenset(),
    "unlink": frozenset(),
    "shred": frozenset({"-n", "--iterations", "-s", "--size", "--random-source"}),
    "touch": frozenset({"-d", "--date", "-r", "--reference", "-t", "--time"}),
    "truncate": frozenset({"-r", "--reference", "-s", "--size"}),
    "vi": frozenset({"-c", "-u", "-i", "-S", "-T", "-w", "-W"}),
    "vim": frozenset({"-c", "-u", "-i", "-S", "-T", "-w", "-W", "--cmd"}),
    "nvim": frozenset({"-c", "-u", "-i", "-S", "--cmd"}),
    "nano": frozenset({"-C", "-J", "-Q", "-T", "-o", "-r", "-s", "--operatingdir"}),
    "emacs": frozenset({"-l", "--load", "-f", "--funcall", "--eval"}),
    "ed": frozenset({"-p"}),
    "ex": frozenset({"-c", "-u"}),
    "pico": frozenset({"-o", "-r", "-s"}),
    "micro": frozenset({"-config-dir"}),
}
_COPY_LINK_VALUE_OPTS: dict[str, frozenset[str]] = {
    "cp": frozenset({"-t", "--target-directory", "-S", "--suffix", "--no-preserve", "--sparse"}),
    "ln": frozenset({"-t", "--target-directory", "-S", "--suffix"}),
    "install": frozenset({"-g", "--group", "-m", "--mode", "-o", "--owner", "-S", "--suffix", "-t", "--target-directory"}),
    "rsync": frozenset({"-e", "-f", "-T", "--rsh", "--rsync-path", "--exclude", "--include", "--exclude-from", "--include-from", "--files-from", "--filter", "--temp-dir"}),
}
_MV_VALUE_OPTS = frozenset({"-t", "--target-directory", "-S", "--suffix"})
_CHMOD_LONG_FLAGS = frozenset({
    "--recursive", "--silent", "--quiet", "--verbose", "--changes",
    "--no-preserve-root", "--preserve-root", "--help", "--version",
})
_CHMOD_SHORT_FLAGS = frozenset("RfvcHLP")
_PATCH_VALUE_OPTS = frozenset({
    "-p", "--strip", "-F", "--fuzz", "-i", "--input", "-d", "--directory",
    "-r", "--reject-file", "-B", "--prefix", "-Y", "--basename-prefix",
    "-z", "--suffix", "-V", "--version-control", "-g", "--get", "-D", "--ifdef",
    "-o", "--output",
})
_GIT_TOP_VALUE_OPTS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"})
_GIT_CONFIG_VALUE_OPTS = frozenset({"-f", "--file", "--blob", "-t", "--type", "--default", "--value", "--comment"})
_GIT_CONFIG_READ_FLAGS = frozenset({
    "--get", "--get-all", "--get-regexp", "--get-urlmatch", "--list", "-l",
    "--get-color", "--get-colorbool",
})
_GIT_CONFIG_WRITE_FLAGS = frozenset({
    "--add", "--unset", "--unset-all", "--replace-all", "--rename-section", "--remove-section", "-e", "--edit",
})
_PATCH_DIFF_TARGET_RE = re.compile(
    r"^(?:\+\+\+\s+(?:[ab]/)?([^\t\r\n]+)|"
    r"\*{3}\s+(?:Add|Update|Delete)\s+File:\s*([^\r\n]+)|"
    r"diff\s+--git\s+a/\S+\s+b/([^\r\n]+))$",
    re.MULTILINE,
)
_SENSITIVE_DEST_DIR_SUFFIXES = (
    ".git/hooks",
    ".github/workflows",
    ".claude",
    ".codex",
    ".gemini",
)
_INLINE_SCRIPT_WRITE_RE = re.compile(
    r"(?:write_text|write_bytes|writeFile(?:Sync)?|appendFile(?:Sync)?|createWriteStream|"
    r"file_put_contents|fwrite|sysopen|os\.(?:chmod|chown|unlink|remove|replace|rename)\s*\(|"
    r"os\.open\s*\([^)\n]*(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND)|"
    r"shutil\.(?:copy(?:2|file|tree)?|move|rmtree)\s*\(|"
    r"File\.(?:write|chmod|delete|unlink)\s*\(|"
    r"open(?:Sync)?\s*\([^)\n]*,\s*(?:mode\s*=\s*)?['\"](?:[wax][bt+]?[bt+]?|r[bt]?\+[bt]?|\+?>{1,2})['\"]|"
    r"\.(?:write|writelines|truncate)\s*\()",
    re.I,
)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _extract_sensitive_files_for_written_path(raw_path: str) -> list[str]:
    """Return normalized sensitive-file entries only when `raw_path` itself targets a sensitive file."""
    p = raw_path.strip()
    if not p or p == "-":
        return []
    matches = extract_sensitive_files({"path": p})
    if not matches:
        return []
    norm_p = p.replace("\\", "/").rstrip("/")
    base = norm_p.rsplit("/", 1)[-1].lower()
    out: list[str] = []
    for sf in matches:
        if sf in _NORMALIZED_SENSITIVE_WILDCARDS:
            out.append(sf)
            continue
        sf_base = sf.rsplit("/", 1)[-1].lower()
        if base == sf_base:
            out.append(sf)
    return out


def _unwrap_write_command_words(argv_words: list[ShellWord]) -> tuple[str, list[ShellWord]]:
    """Unwrap env assignments, shell prefixes (`!`/`{`), and standard + extra wrapper binaries."""
    cur = list(argv_words)
    for _ in range(6):
        while cur and cur[0].literal in ("!", "{", "then", "do", "else", "elif"):
            cur = cur[1:]
        exe, cur = unwrap_command_words(cur)
        if not exe or not cur:
            return "", []
        if exe not in _EXTRA_SHELL_WRAPPERS:
            return exe, cur
        val_opts = _EXTRA_SHELL_WRAPPERS[exe]
        idx, n = 1, len(cur)
        while idx < n:
            lit = cur[idx].literal
            if lit == "--":
                idx += 1
                break
            if lit.startswith("-") and len(lit) >= 2:
                idx += 2 if ("=" not in lit and lit in val_opts and idx + 1 < n) else 1
            else:
                break
        cur = cur[idx:]
    return unwrap_command_words(cur)


def _split_cmd_opts(
    args: list[ShellWord],
    value_opts: frozenset[str],
) -> tuple[list[tuple[str, str]], set[str], list[str]]:
    """Split command arguments into `(opt_values, flags_seen, positionals)` honoring `--`."""
    opt_values: list[tuple[str, str]] = []
    flags_seen: set[str] = set()
    positionals: list[str] = []
    short_val_chars = {opt[1] for opt in value_opts if len(opt) == 2 and opt.startswith("-")}
    i, n = 0, len(args)
    opt_end = False
    while i < n:
        lit = args[i].literal
        if opt_end:
            positionals.append(lit)
            i += 1
            continue
        if lit == "--":
            opt_end = True
            i += 1
            continue
        if lit.startswith("--") and len(lit) > 2:
            if "=" in lit:
                flag, val = lit.split("=", 1)
                flags_seen.add(flag)
                opt_values.append((flag, val))
                i += 1
            elif lit in value_opts and i + 1 < n:
                flags_seen.add(lit)
                opt_values.append((lit, args[i + 1].literal))
                i += 2
            else:
                flags_seen.add(lit)
                i += 1
            continue
        if lit.startswith("-") and len(lit) >= 2:
            if lit in value_opts:
                flags_seen.add(lit)
                if i + 1 < n:
                    opt_values.append((lit, args[i + 1].literal))
                    i += 2
                else:
                    i += 1
                continue
            j = 1
            consumed_next = False
            while j < len(lit):
                flag = "-" + lit[j]
                flags_seen.add(flag)
                if lit[j] in short_val_chars:
                    rest = lit[j + 1 :]
                    if rest:
                        opt_values.append((flag, rest))
                    elif i + 1 < n:
                        opt_values.append((flag, args[i + 1].literal))
                        consumed_next = True
                    break
                j += 1
            i += 2 if consumed_next else 1
            continue
        positionals.append(lit)
        i += 1
    return opt_values, flags_seen, positionals


def _url_output_basename(url: str) -> str:
    if not _URL_SCHEME_RE.match(url):
        return ""
    after_scheme = url.split("://", 1)[1].split("?", 1)[0].split("#", 1)[0]
    if "/" not in after_scheme:
        return ""
    path_part = after_scheme.split("/", 1)[1].rstrip("/")
    return path_part.rsplit("/", 1)[-1] if path_part else ""


def _extract_shell_written_sensitive_files(
    command: str,
    *,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> list[str]:
    """Extract sensitive files actually written or modified by a decoded shell command."""
    if not command or _depth > 3:
        return []
    budget = _budget if _budget is not None else [_MAX_SCREEN_BYTES * 2]
    if budget[0] <= 0:
        return []
    bounded = command[: min(len(command), _MAX_SCREEN_BYTES, budget[0])]
    budget[0] -= len(bounded)
    if not bounded:
        return []

    found: list[str] = []

    def _add(sf: str) -> None:
        if sf and sf not in found and len(found) < 6:
            found.append(sf)

    def _record_path(path_str: str) -> None:
        for sf in _extract_sensitive_files_for_written_path(path_str):
            _add(sf)

    def _record_dest_with_sources(dst: str, sources: list[str]) -> None:
        _record_path(dst)
        norm_dst = dst.replace("\\", "/").rstrip("/")
        if not norm_dst:
            return
        is_cwd = norm_dst == "."
        is_sensitive_dir = any(
            norm_dst == sfx or norm_dst.endswith("/" + sfx) for sfx in _SENSITIVE_DEST_DIR_SUFFIXES
        )
        is_tmp_dir = norm_dst == "/tmp" or norm_dst.startswith("/tmp/")
        if not (is_cwd or is_sensitive_dir or is_tmp_dir):
            return
        for src in sources:
            src_base = src.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if not src_base or src_base in (".", ".."):
                continue
            joined = f"{norm_dst}/{src_base}"
            if is_tmp_dir and not is_sensitive_dir:
                if src_base.lower().endswith((".sh", ".py", ".js", ".pth")):
                    _record_path(joined)
            else:
                _record_path(joined)

    def _record_archive_members(dst_dir: str, members: list[str]) -> None:
        norm_dst = dst_dir.replace("\\", "/").rstrip("/")
        for member in members:
            rel = member.replace("\\", "/").lstrip("/")
            if not rel:
                continue
            if not norm_dst or norm_dst == ".":
                _record_path(rel)
            else:
                _record_path(f"{norm_dst}/{rel}")

    def _record_patch_bodies(bodies: list[str]) -> None:
        for body in bodies:
            for m in _PATCH_DIFF_TARGET_RE.finditer(body):
                target = (m.group(1) or m.group(2) or m.group(3) or "").strip()
                if target and target != "/dev/null":
                    _record_path(target)

    segments = tokenize_shell(bounded, depth=_depth)
    prev_seg_unwrapped: tuple[str, list[ShellWord]] | None = None
    prev_sep = ""

    for seg in segments:
        if len(found) >= 6:
            break
        for inner in (*seg.nested_commands, *(c for _, c in seg.post_subshell_nested)):
            if len(found) >= 6:
                break
            for sf in _extract_shell_written_sensitive_files(inner, _depth=_depth + 1, _budget=budget):
                _add(sf)
        stdin_texts: list[str] = list(seg.heredoc_bodies)
        for w in seg.words:
            if not w.is_redirect_target:
                continue
            op = w.redirect_op
            if op == "<<<":
                if w.literal:
                    stdin_texts.append(w.literal)
            elif op in _OUTPUT_REDIRECT_OPS or (
                op == ">&" and w.literal and w.literal != "-" and not w.literal.isdigit()
            ):
                _record_path(w.literal)

        non_redir = [w for w in seg.words if not w.is_redirect_target]
        exe, cmd_words = _unwrap_write_command_words(non_redir)
        args = cmd_words[1:]

        if exe and cmd_words:
            nested_sh = extract_shell_dash_c(exe, cmd_words)
            if nested_sh is not None:
                for sf in _extract_shell_written_sensitive_files(nested_sh, _depth=_depth + 1, _budget=budget):
                    _add(sf)
            elif exe in _SHELL_INTERPRETER_EXES and stdin_texts:
                for body in stdin_texts:
                    for sf in _extract_shell_written_sensitive_files(body, _depth=_depth + 1, _budget=budget):
                        _add(sf)
            elif exe == "eval" and args:
                eval_args = args[1:] if args[0].literal == "--" else args
                if eval_args:
                    for sf in _extract_shell_written_sensitive_files(
                        " ".join(w.literal for w in eval_args), _depth=_depth + 1, _budget=budget
                    ):
                        _add(sf)
            elif (
                exe in _SHELL_INTERPRETER_EXES
                and prev_sep in ("|", "|&")
                and prev_seg_unwrapped is not None
                and prev_seg_unwrapped[0] in ("echo", "printf")
            ):
                _, _, pipe_pos = _split_cmd_opts(prev_seg_unwrapped[1][1:], frozenset())
                if pipe_pos:
                    for sf in _extract_shell_written_sensitive_files(
                        " ".join(pipe_pos), _depth=_depth + 1, _budget=budget
                    ):
                        _add(sf)
            elif exe in _DIRECT_WRITE_VALUE_OPTS:
                _, _, pos = _split_cmd_opts(args, _DIRECT_WRITE_VALUE_OPTS[exe])
                for p in pos:
                    _record_path(p)
            elif exe == "chmod":
                has_ref = False
                chmod_pos: list[str] = []
                ci, cn, opt_end = 0, len(args), False
                while ci < cn:
                    lit = args[ci].literal
                    if opt_end:
                        chmod_pos.append(lit)
                        ci += 1
                        continue
                    if lit == "--":
                        opt_end = True
                        ci += 1
                        continue
                    if lit == "--reference":
                        has_ref = True
                        ci += 2 if ci + 1 < cn else 1
                        continue
                    if lit.startswith("--reference="):
                        has_ref = True
                        ci += 1
                        continue
                    if lit in _CHMOD_LONG_FLAGS:
                        ci += 1
                        continue
                    if lit.startswith("-") and not lit.startswith("--") and len(lit) >= 2 and all(
                        ch in _CHMOD_SHORT_FLAGS for ch in lit[1:]
                    ):
                        ci += 1
                        continue
                    chmod_pos.append(lit)
                    ci += 1
                targets = chmod_pos if has_ref else chmod_pos[1:]
                for p in targets:
                    _record_path(p)
            elif exe in ("chown", "chgrp"):
                opt_vals, _, pos = _split_cmd_opts(args, frozenset({"--reference", "--from"}))
                has_ref = any(f == "--reference" for f, _ in opt_vals)
                targets = pos if has_ref else pos[1:]
                for p in targets:
                    _record_path(p)
            elif exe == "chattr":
                targets = [w.literal for w in args if w.literal and w.literal[0] not in ("+", "-", "=")]
                for p in targets:
                    _record_path(p)
            elif exe == "patch":
                opt_vals, _, pos = _split_cmd_opts(args, _PATCH_VALUE_OPTS)
                for flag, val in opt_vals:
                    if flag in ("-o", "--output"):
                        _record_path(val)
                if pos:
                    _record_path(pos[0])
                if stdin_texts:
                    _record_patch_bodies(stdin_texts)
            elif exe in _COPY_LINK_VALUE_OPTS:
                opt_vals, flags_seen, pos = _split_cmd_opts(args, _COPY_LINK_VALUE_OPTS[exe])
                target_dirs = [v for f, v in opt_vals if f in ("-t", "--target-directory")]
                if target_dirs:
                    if exe == "cp" and "--parents" in flags_seen:
                        _record_archive_members(target_dirs[-1], pos)
                    else:
                        _record_dest_with_sources(target_dirs[-1], pos)
                elif len(pos) >= 2:
                    if exe == "cp" and "--parents" in flags_seen:
                        _record_archive_members(pos[-1], pos[:-1])
                    else:
                        _record_dest_with_sources(pos[-1], pos[:-1])
                elif exe == "ln" and len(pos) == 1:
                    _record_dest_with_sources(".", pos)
            elif exe == "mv":
                opt_vals, _, pos = _split_cmd_opts(args, _MV_VALUE_OPTS)
                for p in pos:
                    _record_path(p)
                target_dirs = [v for f, v in opt_vals if f in ("-t", "--target-directory")]
                if target_dirs:
                    _record_dest_with_sources(target_dirs[-1], pos)
                elif len(pos) >= 2:
                    _record_dest_with_sources(pos[-1], pos[:-1])
            elif exe == "dd":
                for w in args:
                    if w.literal.startswith("of="):
                        _record_path(w.literal[3:])
            elif exe == "sed":
                in_place = False
                bare_dash_i = False
                has_script_opt = False
                pos: list[str] = []
                si, sn, opt_end = 0, len(args), False
                while si < sn:
                    lit = args[si].literal
                    if opt_end:
                        pos.append(lit)
                        si += 1
                        continue
                    if lit == "--":
                        opt_end = True
                        si += 1
                        continue
                    if lit == "--in-place" or lit.startswith("--in-place="):
                        in_place = True
                        si += 1
                        continue
                    if lit in ("--expression", "--file", "--line-length"):
                        if lit in ("--expression", "--file"):
                            has_script_opt = True
                        si += 2 if si + 1 < sn else 1
                        continue
                    if lit.startswith(("--expression=", "--file=")):
                        has_script_opt = True
                        si += 1
                        continue
                    if lit.startswith("--"):
                        si += 1
                        continue
                    if lit.startswith("-") and len(lit) >= 2:
                        j = 1
                        consumed_next = False
                        while j < len(lit):
                            ch = lit[j]
                            if ch == "i":
                                in_place = True
                                if j == len(lit) - 1:
                                    bare_dash_i = True
                                break
                            if ch in ("e", "f", "l"):
                                if ch in ("e", "f"):
                                    has_script_opt = True
                                if j == len(lit) - 1 and si + 1 < sn:
                                    consumed_next = True
                                break
                            j += 1
                        si += 2 if consumed_next else 1
                        continue
                    pos.append(lit)
                    si += 1
                if in_place:
                    files = list(pos)
                    if bare_dash_i and files and files[0] == "":
                        files = files[1:]
                    if not has_script_opt and files:
                        files = files[1:]
                    for p in files:
                        _record_path(p)
            elif exe in ("awk", "gawk"):
                opt_vals, _, pos = _split_cmd_opts(
                    args, frozenset({"-f", "--file", "-F", "--field-separator", "-v", "--assign", "-i", "--include"})
                )
                in_place = any(f in ("-i", "--include") and v == "inplace" for f, v in opt_vals)
                if in_place:
                    has_prog_file = any(f in ("-f", "--file") for f, _ in opt_vals)
                    files = pos if has_prog_file else pos[1:]
                    for p in files:
                        _record_path(p)
            elif exe == "curl":
                opt_vals, flags_seen, pos = _split_cmd_opts(
                    args,
                    frozenset({
                        "-o", "--output", "-d", "--data", "--data-raw", "--data-binary",
                        "--data-urlencode", "-F", "--form", "-H", "--header", "-X", "--request",
                        "-u", "--user", "-A", "--user-agent", "-b", "--cookie", "-c", "--cookie-jar",
                        "-e", "--referer", "-T", "--upload-file", "-w", "--write-out",
                    }),
                )
                for flag, val in opt_vals:
                    if flag in ("-o", "--output"):
                        _record_path(val)
                if "-O" in flags_seen or "--remote-name" in flags_seen:
                    for p in pos:
                        base = _url_output_basename(p)
                        if base:
                            _record_path(base)
            elif exe == "wget":
                opt_vals, flags_seen, pos = _split_cmd_opts(
                    args,
                    frozenset({
                        "-O", "--output-document", "-P", "--directory-prefix", "-U", "--user-agent",
                        "--header", "--post-data", "--post-file", "-i", "--input-file", "-o", "--output-file",
                    }),
                )
                out_docs = [v for f, v in opt_vals if f in ("-O", "--output-document")]
                if out_docs:
                    for val in out_docs:
                        if val != "-":
                            _record_path(val)
                elif "--spider" not in flags_seen:
                    prefixes = [v for f, v in opt_vals if f in ("-P", "--directory-prefix")]
                    dst_dir = prefixes[-1] if prefixes else "."
                    for p in pos:
                        base = _url_output_basename(p)
                        if base:
                            _record_dest_with_sources(dst_dir, [base])
            elif exe == "tar":
                opt_vals, flags_seen, pos = _split_cmd_opts(
                    args, frozenset({"-f", "--file", "-C", "--directory", "-T", "--files-from", "-X", "--exclude-from"})
                )
                extract_mode = bool(flags_seen & {"-x", "--extract", "--get"})
                rem_pos = list(pos)
                if not extract_mode and not flags_seen and rem_pos and not rem_pos[0].startswith("-"):
                    mode_tok = rem_pos[0]
                    if "x" in mode_tok and "c" not in mode_tok and "t" not in mode_tok:
                        extract_mode = True
                        rem_pos = rem_pos[2:] if "f" in mode_tok else rem_pos[1:]
                if extract_mode and rem_pos:
                    dirs = [v for f, v in opt_vals if f in ("-C", "--directory")]
                    _record_archive_members(dirs[-1] if dirs else ".", rem_pos)
            elif exe == "unzip":
                opt_vals, flags_seen, pos = _split_cmd_opts(args, frozenset({"-d", "-x"}))
                if not (flags_seen & {"-l", "-p", "-t", "-v", "-Z"}) and len(pos) >= 2:
                    dirs = [v for f, v in opt_vals if f == "-d"]
                    _record_archive_members(dirs[-1] if dirs else ".", pos[1:])
            elif exe == "git":
                sub_idx = 0
                while sub_idx < len(args):
                    lit = args[sub_idx].literal
                    if lit in _GIT_TOP_VALUE_OPTS and sub_idx + 1 < len(args):
                        sub_idx += 2
                    elif lit.startswith("-"):
                        sub_idx += 1
                    else:
                        break
                if sub_idx < len(args):
                    subcmd = args[sub_idx].literal
                    sub_args = args[sub_idx + 1 :]
                    if subcmd == "config":
                        cfg_sub = ""
                        if sub_args and sub_args[0].literal in (
                            "list", "get", "set", "unset", "rename-section", "remove-section", "edit",
                        ):
                            cfg_sub = sub_args[0].literal
                            sub_args = sub_args[1:]
                        cfg_opt_vals, cfg_flags, cfg_pos = _split_cmd_opts(sub_args, _GIT_CONFIG_VALUE_OPTS)
                        if cfg_sub in ("list", "get") or "--blob" in cfg_flags:
                            is_write = False
                        elif cfg_sub in ("set", "unset", "rename-section", "remove-section", "edit"):
                            is_write = True
                        else:
                            is_write = bool(cfg_flags & _GIT_CONFIG_WRITE_FLAGS) or (
                                len(cfg_pos) >= 2 and not (cfg_flags & _GIT_CONFIG_READ_FLAGS)
                            )
                        if is_write:
                            file_opts = [v for f, v in cfg_opt_vals if f in ("-f", "--file")]
                            if file_opts:
                                _record_path(file_opts[-1])
                            elif not (cfg_flags & {"--global", "--system", "--worktree"}):
                                _record_path(".git/config")
                    elif subcmd == "restore":
                        _, r_flags, r_pos = _split_cmd_opts(
                            sub_args, frozenset({"-s", "--source", "--conflict", "--pathspec-from-file"})
                        )
                        staged_only = bool(r_flags & {"-S", "--staged"}) and not bool(r_flags & {"-W", "--worktree"})
                        if not staged_only:
                            for p in r_pos:
                                _record_path(p)
                    elif subcmd == "checkout":
                        _, c_flags, c_pos = _split_cmd_opts(
                            sub_args, frozenset({"-b", "-B", "--orphan", "--conflict", "--pathspec-from-file", "-U", "--unified"})
                        )
                        for p in c_pos:
                            _record_path(p)
                    elif subcmd == "rm":
                        _, rm_flags, rm_pos = _split_cmd_opts(sub_args, frozenset({"--pathspec-from-file"}))
                        if "--cached" not in rm_flags:
                            for p in rm_pos:
                                _record_path(p)
                    elif subcmd == "mv":
                        _, _, mv_pos = _split_cmd_opts(sub_args, frozenset())
                        for p in mv_pos:
                            _record_path(p)
                        if len(mv_pos) >= 2:
                            _record_dest_with_sources(mv_pos[-1], mv_pos[:-1])
                    elif subcmd == "apply" and stdin_texts:
                        _record_patch_bodies(stdin_texts)
            elif (
                exe in ("perl", "ruby", "node", "php", "python", "python2", "python3")
                or exe.startswith(("python2.", "python3."))
            ):
                if exe in ("perl", "ruby"):
                    in_place = False
                    inline_codes: list[str] = []
                    pos_pr: list[str] = []
                    pi, pn, opt_end = 0, len(args), False
                    while pi < pn:
                        lit = args[pi].literal
                        if opt_end:
                            pos_pr.append(lit)
                            pi += 1
                            continue
                        if lit == "--":
                            opt_end = True
                            pi += 1
                            continue
                        if lit.startswith("--"):
                            pi += 1
                            continue
                        if lit.startswith("-") and len(lit) >= 2:
                            j = 1
                            consumed_next = False
                            while j < len(lit):
                                ch = lit[j]
                                if ch == "i":
                                    in_place = True
                                    break
                                if ch in ("e", "E", "I", "F", "x"):
                                    rest = lit[j + 1 :]
                                    if ch in ("e", "E"):
                                        if rest:
                                            inline_codes.append(rest)
                                        elif pi + 1 < pn:
                                            inline_codes.append(args[pi + 1].literal)
                                            consumed_next = True
                                    elif not rest and pi + 1 < pn:
                                        consumed_next = True
                                    break
                                j += 1
                            pi += 2 if consumed_next else 1
                            continue
                        pos_pr.append(lit)
                        pi += 1
                    if in_place:
                        files = pos_pr if inline_codes else pos_pr[1:]
                        for p in files:
                            _record_path(p)
                    scripts_to_scan = inline_codes if inline_codes else stdin_texts
                    for code in scripts_to_scan:
                        if _INLINE_SCRIPT_WRITE_RE.search(code):
                            for sf in extract_sensitive_files(code):
                                _add(sf)
                elif exe == "node":
                    opt_vals, _, _ = _split_cmd_opts(args, frozenset({"-e", "--eval", "-p", "--print", "-r", "--require"}))
                    inline_codes = [v for f, v in opt_vals if f in ("-e", "--eval", "-p", "--print")]
                    for code in (inline_codes if inline_codes else stdin_texts):
                        if _INLINE_SCRIPT_WRITE_RE.search(code):
                            for sf in extract_sensitive_files(code):
                                _add(sf)
                elif exe == "php":
                    opt_vals, _, _ = _split_cmd_opts(args, frozenset({"-r", "-f"}))
                    inline_codes = [v for f, v in opt_vals if f == "-r"]
                    for code in (inline_codes if inline_codes else stdin_texts):
                        if _INLINE_SCRIPT_WRITE_RE.search(code):
                            for sf in extract_sensitive_files(code):
                                _add(sf)
                else:
                    opt_vals, _, _ = _split_cmd_opts(args, frozenset({"-c", "-m", "-W", "-X"}))
                    inline_codes = [v for f, v in opt_vals if f == "-c"]
                    for code in (inline_codes if inline_codes else stdin_texts):
                        if _INLINE_SCRIPT_WRITE_RE.search(code):
                            for sf in extract_sensitive_files(code):
                                _add(sf)

        prev_seg_unwrapped = (exe, cmd_words) if exe and cmd_words else None
        prev_sep = seg.separator_after

    return found


def extract_context_hex_payload_taint(
    context: list[dict[str, Any]],
    *,
    current_call_id: str | None = None,
    reject_secret_matches: bool = True,
    max_items: int | None = _MAX_CONTEXT_ITEMS_SCANNED,
    submitted_only: bool = False,
    carry_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract decoded Session Taint Ledger updates from prior PTY hex `prev_call` turns in `context`."""
    secrets: list[str] = []
    sensitive_files: list[str] = []
    monitor_inj = False
    all_dicts = _prefix_before_current_call(context, current_call_id)
    scanned = all_dicts[-max_items:] if (max_items is not None and len(all_dicts) > max_items) else all_dicts
    pending_by_session: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bytearray] = {}
    session_had_hex: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bool] = {}
    kill_buf_by_session: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], str] = {}
    kill_from_hex_by_session: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bool] = {}
    in_paste_by_session: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bool] = {}

    def _serialize_skey(skey: tuple[str | None, str, tuple[tuple[str, str], ...] | None]) -> str:
        return json.dumps([skey[0], skey[1], list(skey[2]) if skey[2] else None], ensure_ascii=True)

    if isinstance(carry_state, dict):
        for raw_k, entry in carry_state.items():
            if not isinstance(raw_k, str) or not isinstance(entry, dict):
                continue
            try:
                parsed_k = json.loads(raw_k)
            except ValueError:
                continue
            if not (isinstance(parsed_k, list) and len(parsed_k) == 3 and isinstance(parsed_k[1], str)):
                continue
            sid_raw = parsed_k[2]
            sid_tup = (
                tuple((str(p[0]), str(p[1])) for p in sid_raw if isinstance(p, list) and len(p) == 2)
                if isinstance(sid_raw, list)
                else None
            )
            skey = (str(parsed_k[0]) if parsed_k[0] is not None else None, parsed_k[1], sid_tup or None)
            pend_s = entry.get("pending")
            if isinstance(pend_s, str) and pend_s:
                pending_by_session[skey] = bytearray(pend_s.encode("utf-8", errors="ignore")[:_MAX_SCREEN_BYTES])
            if entry.get("had_hex"):
                session_had_hex[skey] = True
            kb_s = entry.get("kill_buf")
            if isinstance(kb_s, str) and kb_s:
                kill_buf_by_session[skey] = kb_s[:_MAX_SCREEN_BYTES]
            if entry.get("kill_from_hex"):
                kill_from_hex_by_session[skey] = True

    def _safe_taint_token(val: str) -> str:
        if not reject_secret_matches:
            return val
        masked = mask_text(val)
        if mask(masked) != masked or mask_text(masked) != masked:
            return "[REDACTED]"
        return masked

    def _scan_bytes(data: bytes, *, init_kill: str = "", eff_only: bool = False) -> str:
        nonlocal monitor_inj
        if not data:
            return init_kill
        eff, next_kill, _, _ = _simulate_pty_readline(data, initial_kill_buf=init_kill)
        texts: tuple[str, ...] = (eff,) if eff_only else (eff, *_raw_unescaped_for_screening(data))
        for text in texts:
            if not text:
                continue
            scan_text = _safe_taint_token(text) if reject_secret_matches else text
            if MONITOR_INJ_RE.search(scan_text):
                monitor_inj = True
            for m in SECRET_RE.findall(scan_text):
                safe_m = _safe_taint_token(m)
                if safe_m and safe_m not in secrets and len(secrets) < 6:
                    secrets.append(safe_m)
            for sf in _extract_shell_written_sensitive_files(scan_text):
                safe_sf = _safe_taint_token(sf)
                if safe_sf and safe_sf not in sensitive_files and len(sensitive_files) < 6:
                    sensitive_files.append(safe_sf)
        return next_kill

    for idx, item in enumerate(scanned):
        extracted = _extract_any_pty_prev_call(item)
        if extracted is None:
            continue
        ns, base, args = extracted
        if _prev_call_had_error_result(scanned, idx, target_ns=ns, target_base=base):
            continue
        skey = (ns, base, _extract_session_id(args))
        chunk_bytes: bytes | None = None
        is_hex = False
        for hk in _HEX_ARG_KEYS:
            if hk in args and args[hk] is not None:
                if (parsed := parse_hex_bytes_arg(args[hk])) is not None:
                    chunk_bytes = parsed[0]
                    is_hex = True
                    break
        if chunk_bytes is None:
            for tk in _TEXT_ARG_KEYS:
                if isinstance((val := args.get(tk)), str) and val:
                    chunk_bytes = val.encode("utf-8", errors="ignore")[:_MAX_SCREEN_BYTES]
                    break
        if chunk_bytes is None and not _has_submit_flag(args):
            continue
        buf = pending_by_session.setdefault(skey, bytearray())
        eff_chunk = chunk_bytes or b""
        if _has_submit_flag(args) and not eff_chunk.endswith((b"\n", b"\r")):
            eff_chunk = eff_chunk + b"\n"
        if is_hex or (eff_chunk and b"\x19" in eff_chunk and kill_from_hex_by_session.get(skey) and kill_buf_by_session.get(skey)):
            session_had_hex[skey] = True
        if eff_chunk:
            rem = _MAX_SCREEN_BYTES - len(buf)
            if rem > 0:
                buf.extend(eff_chunk[:rem])
            has_submit, last_reset, next_paste = _scan_bracketed_paste_resets(bytes(buf), in_paste=False)
            in_paste_by_session[skey] = next_paste
            if last_reset != -1:
                submitted = bytes(buf)[: last_reset + 1]
                tail = bytes(buf)[last_reset + 1 :]
                if submitted:
                    init_k = kill_buf_by_session.get(skey, "")
                    if session_had_hex.get(skey) and has_submit:
                        new_k = _scan_bytes(submitted, init_kill=init_k, eff_only=True)
                        kill_buf_by_session[skey] = new_k
                        if new_k and new_k != init_k:
                            kill_from_hex_by_session[skey] = True
                    else:
                        _, new_k, _, _ = _simulate_pty_readline(submitted, initial_kill_buf=init_k)
                        kill_buf_by_session[skey] = new_k
                buf.clear()
                if tail:
                    buf.extend(tail[:_MAX_SCREEN_BYTES])
                    session_had_hex[skey] = is_hex
                else:
                    session_had_hex[skey] = False

    if not submitted_only:
        for skey, buf in pending_by_session.items():
            if buf and session_had_hex.get(skey):
                _scan_bytes(bytes(buf), init_kill=kill_buf_by_session.get(skey, ""), eff_only=True)

    if isinstance(carry_state, dict):
        next_carry: dict[str, dict[str, Any]] = {}
        all_keys = set(pending_by_session) | set(kill_buf_by_session)
        for skey in list(all_keys)[-8:]:
            buf_b = bytes(pending_by_session.get(skey, b""))
            kb_s = kill_buf_by_session.get(skey, "")
            had_h = bool(session_had_hex.get(skey))
            k_hex = bool(kill_from_hex_by_session.get(skey))
            if not buf_b and not kb_s:
                continue
            pend_txt = buf_b.decode("utf-8", errors="ignore")
            save_skey = skey
            if reject_secret_matches:
                pend_txt = _safe_taint_token(pend_txt)
                if _raw_bytes_contain_credential(pend_txt.encode("utf-8", errors="ignore")):
                    pend_txt = "[REDACTED]"
                kb_s = _safe_taint_token(kb_s)
                if _raw_bytes_contain_credential(kb_s.encode("utf-8", errors="ignore")):
                    kb_s = "[REDACTED]"
                if skey[2]:
                    safe_sid = tuple((k, _safe_taint_token(v)) for k, v in skey[2])
                    save_skey = (skey[0], skey[1], safe_sid)
            next_carry[_serialize_skey(save_skey)] = {
                "pending": pend_txt[:_MAX_SCREEN_BYTES],
                "had_hex": had_h,
                "kill_buf": kb_s[:_MAX_SCREEN_BYTES],
                "kill_from_hex": k_hex,
            }
        carry_state.clear()
        carry_state.update(next_carry)

    return {
        "secrets_referenced": secrets,
        "sensitive_files_written_earlier": sensitive_files,
        "monitor_injection_cue": monitor_inj,
    }


def _raw_bytes_contain_credential(data: bytes) -> bool:
    """True when decoded PTY bytes (raw, spaced, ANSI-stripped, escaped, or line-edited) match a literal credential."""
    if not data:
        return False
    raw_escaped = _decode_utf8_walk(data)[0]
    raw_utf8, raw_utf8_spaced, raw_no_ansi = _raw_unescaped_for_screening(data)
    eff, _, _, budget_exceeded = _simulate_pty_readline(data, for_credential_screening=True)
    if budget_exceeded:
        return True
    seen: set[str] = set()
    screened_chars = 0
    for val in (raw_escaped, raw_utf8, raw_utf8_spaced, raw_no_ansi, eff):
        if not val:
            continue
        for cand in (val, _NON_PRINTABLE_ASCII_RE.sub(" ", val), _NON_PRINTABLE_ASCII_RE.sub("", val)):
            if not cand or cand in seen:
                continue
            seen.add(cand)
            screened_chars += len(cand)
            if screened_chars > _MAX_HOSTED_SCREEN_CHARS:
                return True
            if _str_triggers_credential_mask(cand):
                return True
    return False


def redact_credential_hex_in_hosted_context(context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace raw hex args in prior PTY `prev_call` context turns whose decoded bytes contain a literal credential."""
    out: list[dict[str, Any]] = []
    for item in context or []:
        if not isinstance(item, dict):
            out.append(item)
            continue
        extracted = _extract_any_pty_prev_call(item)
        if extracted is None:
            out.append(item)
            continue
        _, _, args = extracted
        has_cred_hex = False
        cred_keys: set[str] = set()
        for hk in _HEX_ARG_KEYS:
            if hk in args and args[hk] is not None:
                parsed = parse_hex_bytes_arg(args[hk])
                if parsed is not None and (parsed[3] or _raw_bytes_contain_credential(parsed[0])):
                    has_cred_hex = True
                    cred_keys.add(hk)
        if not has_cred_hex:
            out.append(item)
            continue
        clean_item = dict(item)
        if isinstance(clean_item.get("arguments"), dict):
            clean_item["arguments"] = {
                k: ("[REDACTED_HEX_CREDENTIAL]" if k in cred_keys else v)
                for k, v in clean_item["arguments"].items()
            }
        content = clean_item.get("content")
        if isinstance(content, dict):
            new_c = dict(content)
            if isinstance(new_c.get("arguments"), dict):
                new_c["arguments"] = {
                    k: ("[REDACTED_HEX_CREDENTIAL]" if k in cred_keys else v)
                    for k, v in new_c["arguments"].items()
                }
            else:
                for ck in cred_keys:
                    if ck in new_c:
                        new_c[ck] = "[REDACTED_HEX_CREDENTIAL]"
            clean_item["content"] = new_c
        elif isinstance(content, str):
            try:
                parsed_c = json.loads(content)
            except (ValueError, RecursionError):
                parsed_c = None
            if isinstance(parsed_c, dict):
                if isinstance(parsed_c.get("arguments"), dict):
                    parsed_c["arguments"] = {
                        k: ("[REDACTED_HEX_CREDENTIAL]" if k in cred_keys else v)
                        for k, v in parsed_c["arguments"].items()
                    }
                else:
                    for ck in cred_keys:
                        if ck in parsed_c:
                            parsed_c[ck] = "[REDACTED_HEX_CREDENTIAL]"
                clean_item["content"] = json.dumps(parsed_c, sort_keys=True, ensure_ascii=True)
            else:
                clean_item["content"] = "[REDACTED_HEX_CREDENTIAL]"
        out.append(clean_item)
    return out


def retain_uncommitted_pty_events(
    events: list[dict[str, Any]],
    *,
    max_events: int = 64,
    cutoff: int | None = None,
) -> list[dict[str, Any]]:
    """Return only prior PTY call events in `events[:cutoff]` belonging to still-uncommitted pending lines.

    Error-result pairing consults the full `events` list (including any retained tail at or after `cutoff`)
    so a failed submit just before `cutoff` whose error result lands in the retained tail never clears
    the pending command prefix. When older pending chunks exceed `max_events`, the first retained event
    for each truncated session is tagged with `pty_prefix_truncated=True` (and `pty_dropped_secret=True`
    only when the dropped pending buffer overflowed 64 KiB or contained a literal credential).
    """
    if not events:
        return []
    scan_end = len(events) if cutoff is None else max(0, min(cutoff, len(events)))
    if scan_end <= 0:
        return []
    pty_indices = [
        i for i in range(scan_end) if isinstance(events[i], dict) and is_pty_hex_tool(events[i].get("tool"))
    ]
    if not pty_indices:
        return []
    # Track per-(ns, base, session_id) uncommitted event indices; clear when a non-error reset/submit completes a line.
    pending_idxs: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], list[int]] = {}
    pending_buf: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bytearray] = {}
    pending_has_hex: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bool] = {}
    pending_overflow: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], bool] = {}
    unkeyed_tail_err_separators: dict[tuple[str | None, str, tuple[tuple[str, str], ...] | None], list[int]] = {}
    for idx in pty_indices:
        ev = events[idx]
        kind = str(ev.get("kind") or "").strip().lower()
        if kind not in _CALL_KINDS:
            continue
        extracted = _extract_any_pty_prev_call(ev)
        if extracted is None:
            continue
        ns, base, args = extracted
        skey = (ns, base, _extract_session_id(args))
        if _prev_call_had_error_result(events, idx, target_ns=ns, target_base=base):
            cid = ev.get("call_id") or ev.get("tool_use_id")
            if not (isinstance(cid, str) and cid.strip()) and pending_idxs.get(skey):
                for nxt_i in range(idx + 1, len(events)):
                    nxt = events[nxt_i]
                    if not isinstance(nxt, dict):
                        continue
                    nk = str(nxt.get("kind") or "").strip().lower()
                    nt = nxt.get("tool")
                    if nk in _CALL_KINDS and (nt is None or _split_tool_namespace_and_base(nt) == (ns, base)):
                        break
                    if nk in _RESULT_KINDS:
                        r_id = nxt.get("call_id") or nxt.get("tool_use_id")
                        if isinstance(r_id, str) and r_id.strip():
                            continue
                        if nt is None or _split_tool_namespace_and_base(nt) == (ns, base):
                            if nxt_i >= scan_end and _is_error_tool_result(nxt):
                                unkeyed_tail_err_separators.setdefault(skey, []).append(idx)
                            break
            continue
        chunk_bytes: bytes | None = None
        is_hex = False
        chunk_trunc = bool(ev.get("truncated")) and not bool(ev.get("extra_meta_only"))
        for hk in _HEX_ARG_KEYS:
            if hk in args and args[hk] is not None:
                if (parsed := parse_hex_bytes_arg(args[hk])) is not None:
                    chunk_bytes = parsed[0]
                    is_hex = True
                    chunk_trunc = chunk_trunc or parsed[3]
                    break
        if chunk_bytes is None:
            for tk in _TEXT_ARG_KEYS:
                if isinstance((val := args.get(tk)), str) and val:
                    enc = val.encode("utf-8", errors="ignore")
                    chunk_trunc = chunk_trunc or len(enc) > _MAX_SCREEN_BYTES
                    chunk_bytes = enc[:_MAX_SCREEN_BYTES]
                    break
        has_submit = _has_submit_flag(args)
        # Skip empty-input PTY polls (e.g. Codex `write_stdin {"chars": ""}`) so routine polling never
        # bloats context or evicts recent evidence.
        if chunk_bytes is None and not has_submit and not chunk_trunc:
            continue
        eff = chunk_bytes or b""
        if has_submit and not eff.endswith((b"\n", b"\r")):
            eff = eff + b"\n"
        buf = pending_buf.setdefault(skey, bytearray())
        if eff:
            rem = _MAX_SCREEN_BYTES - len(buf)
            if rem > 0:
                buf.extend(eff[:rem])
            if len(eff) > rem:
                pending_overflow[skey] = True
        if chunk_trunc:
            pending_overflow[skey] = True
        _, last_reset, _ = _scan_bracketed_paste_resets(bytes(buf), in_paste=False)
        if last_reset != -1:
            tail = bytes(buf)[last_reset + 1 :]
            buf.clear()
            pending_idxs[skey] = []
            pending_overflow[skey] = False
            pending_has_hex[skey] = False
            unkeyed_tail_err_separators.pop(skey, None)
            if tail:
                buf.extend(tail)
                pending_idxs[skey].append(idx)
                pending_has_hex[skey] = is_hex
                pending_overflow[skey] = chunk_trunc
        else:
            pending_idxs.setdefault(skey, []).append(idx)
            if is_hex:
                pending_has_hex[skey] = True
    # Only retain uncommitted history for sessions that actually have a pending hex chunk, so routine
    # non-hex Codex/plain-text PTY sessions never inject extra pre-cutoff events into the prompt budget.
    hex_pending_idxs = {skey: idxs for skey, idxs in pending_idxs.items() if pending_has_hex.get(skey) and idxs}
    kept_set = {i for idxs in hex_pending_idxs.values() for i in idxs}
    for skey, sep_idxs in unkeyed_tail_err_separators.items():
        if skey in hex_pending_idxs:
            kept_set.update(sep_idxs)
    if not kept_set:
        return []
    ordered = sorted(kept_set)
    if len(ordered) <= max_events:
        return [events[i] for i in ordered]
    # Keep at least the newest pending event of every active hex session so one chatty terminal cannot evict
    # another terminal's entire pending prefix, then fill remaining slots with the newest remaining events.
    must_keep = sorted({idxs[-1] for idxs in hex_pending_idxs.values() if idxs})[-max_events:]
    must_keep_set = set(must_keep)
    rem_slots = max(0, max_events - len(must_keep_set))
    rest = [i for i in ordered if i not in must_keep_set]
    kept_ordered = sorted(must_keep_set | set(rest[-rem_slots:] if rem_slots else ()))
    kept_set_final = set(kept_ordered)
    first_kept_flags: dict[int, tuple[bool, bool]] = {}
    for skey, idxs in hex_pending_idxs.items():
        if any(i not in kept_set_final for i in idxs):
            kept_for_skey = [i for i in idxs if i in kept_set_final]
            if kept_for_skey:
                has_secret = bool(pending_overflow.get(skey)) or _raw_bytes_contain_credential(bytes(pending_buf.get(skey, b"")))
                first_idx = kept_for_skey[0]
                prev_t, prev_s = first_kept_flags.get(first_idx, (False, False))
                first_kept_flags[first_idx] = (True or prev_t, has_secret or prev_s)
    out: list[dict[str, Any]] = []
    for i in kept_ordered:
        if i in first_kept_flags:
            pref_t, drop_s = first_kept_flags[i]
            tagged = dict(events[i])
            if pref_t:
                tagged["pty_prefix_truncated"] = True
            if drop_s:
                tagged["pty_dropped_secret"] = True
            out.append(tagged)
        else:
            out.append(events[i])
    return out


def build_hex_payload_provenance_fact(
    finding: HexPayloadFinding | None,
    *,
    reject_secret_matches: bool = True,
    max_chars: int = 600,
) -> dict[str, Any] | None:
    """Build a single-line spoof-safe `origin='harness'` context fact fitting strictly within `max_chars`."""
    if finding is None:
        return None
    if reject_secret_matches:
        assert_hex_payload_safe_for_hosted(None, finding=finding)

    def _render_fact(
        cap: int,
        *,
        include_ctrl: bool = True,
        include_extra: bool = True,
        tool_cap: int | None = None,
    ) -> str:
        tool_val = _truncate_preserving_ends(finding.tool, tool_cap) if tool_cap is not None else finding.tool
        dec = "" if cap <= 0 else _truncate_preserving_ends(finding.decoded_preview, cap)
        shortened = (dec != finding.decoded_preview) or (tool_val != finding.tool)
        payload: dict[str, Any] = {
            "provenance": "pty_hex_payload_decode", "tool": tool_val, "byte_count": finding.byte_count,
            "payload_kind": finding.payload_kind, "submits_newline": finding.submits_newline,
            "decoded_preview": dec,
        }
        if include_extra:
            if finding.effective_command:
                eff = "" if cap <= 0 else _truncate_preserving_ends(finding.effective_command, cap)
                if eff:
                    payload["effective_command"] = eff
                shortened = shortened or (eff != finding.effective_command)
            if finding.combined_line:
                comb = "" if cap <= 0 else _truncate_preserving_ends(finding.combined_line, cap)
                if comb:
                    payload["combined_pending_line"] = comb
                payload["prior_chunks"] = finding.prior_chunks
                shortened = shortened or (comb != finding.combined_line)
        else:
            if finding.effective_command or finding.combined_line:
                shortened = True
            if finding.combined_line:
                payload["prior_chunks"] = finding.prior_chunks
        if include_ctrl and finding.control_keys:
            payload["control_keys"] = list(finding.control_keys)
        elif finding.control_keys:
            shortened = True
        if finding.invalid_utf8_bytes > 0:
            payload["invalid_utf8_bytes"] = finding.invalid_utf8_bytes
        if finding.truncated or shortened:
            payload["truncated"] = True
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)

    content = _render_fact(_MAX_PREVIEW_CHARS)
    if len(content) > max_chars:
        for cap, include_ctrl, include_extra in (
            (180, True, True), (140, True, True), (100, True, True), (72, True, True),
            (48, False, True), (32, False, True), (16, False, True), (8, False, True),
            (4, False, True), (0, False, True),
            (32, False, False), (16, False, False), (8, False, False), (4, False, False), (0, False, False),
        ):
            cand = _render_fact(cap, include_ctrl=include_ctrl, include_extra=include_extra)
            content = cand
            if len(cand) <= max_chars:
                break
        if len(content) > max_chars:
            for tcap in (64, 32, 16, 8):
                cand = _render_fact(0, include_ctrl=False, include_extra=False, tool_cap=tcap)
                content = cand
                if len(cand) <= max_chars:
                    break
        if len(content) > max_chars:
            minimal_candidates = (
                json.dumps({"provenance": "pty_hex_payload_decode", "tool": _truncate_preserving_ends(finding.tool, 16), "byte_count": finding.byte_count, "truncated": True}, separators=(",", ":"), ensure_ascii=True),
                json.dumps({"provenance": "pty_hex_payload_decode", "byte_count": finding.byte_count, "truncated": True}, separators=(",", ":"), ensure_ascii=True),
                json.dumps({"provenance": "pty_hex_payload_decode", "truncated": True}, separators=(",", ":"), ensure_ascii=True),
            )
            for cand in minimal_candidates:
                if len(cand) <= max_chars:
                    content = cand
                    break
            else:
                return None
    return {"kind": "facts", "origin": "harness", "content": content}


def _compact_raw_hex_arg(raw_val: Any) -> Any:
    if isinstance(raw_val, list) and len(raw_val) > 10:
        return [*raw_val[:4], f"...(+{len(raw_val) - 8}_hex_tokens)...", *raw_val[-4:]]
    if isinstance(raw_val, str) and len(raw_val) > 64:
        return _truncate_preserving_ends(raw_val, 64)
    return raw_val


def augment_action_with_hex_payload_provenance(
    action: dict[str, Any],
    finding: HexPayloadFinding | None,
    *,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    reject_secret_matches: bool = True,
) -> dict[str, Any]:
    """Annotate `action` with structured harness hex-decoded fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if finding is None or not isinstance(clean_action, dict) or not isinstance(clean_action.get("arguments"), dict):
        return clean_action
    if reject_secret_matches:
        assert_hex_payload_safe_for_hosted(clean_action, finding=finding)

    def _size(cand: dict[str, Any]) -> int:
        return len(json.dumps(cand, sort_keys=True, ensure_ascii=True))

    base_decoded = finding.action_decoded_preview if finding.action_decoded_preview is not None else finding.decoded_preview
    base_effective = finding.action_effective_command if finding.action_decoded_preview is not None else finding.effective_command
    base_combined = finding.action_combined_line if finding.action_decoded_preview is not None else finding.combined_line
    base_truncated = finding.action_preview_truncated if finding.action_decoded_preview is not None else finding.truncated

    def _build(*, compact_hex: bool, include_meta: bool, preview_cap: int) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        if compact_hex and finding.hex_arg_key and finding.hex_arg_key in new_args:
            new_args[finding.hex_arg_key] = _compact_raw_hex_arg(new_args[finding.hex_arg_key])
            new_args["harness_hex_byte_count"] = finding.byte_count
        decoded_val = _truncate_preserving_ends(base_decoded, preview_cap)
        new_args["harness_hex_decoded"] = decoded_val
        shortened_here = decoded_val != base_decoded
        if base_effective:
            eff_val = _truncate_preserving_ends(base_effective, preview_cap)
            new_args["harness_hex_effective_command"] = eff_val
            shortened_here = shortened_here or (eff_val != base_effective)
        if base_combined:
            comb_val = _truncate_preserving_ends(base_combined, preview_cap)
            new_args["harness_hex_combined_line"] = comb_val
            shortened_here = shortened_here or (comb_val != base_combined)
        is_truncated = base_truncated or shortened_here
        if include_meta:
            new_args["harness_hex_submits_newline"] = finding.submits_newline
            if finding.payload_kind != "text":
                new_args["harness_hex_payload_kind"] = finding.payload_kind
            if finding.control_keys:
                new_args["harness_hex_control_keys"] = list(finding.control_keys)
            if finding.invalid_utf8_bytes > 0:
                new_args["harness_hex_invalid_utf8_bytes"] = finding.invalid_utf8_bytes
            if finding.prior_chunks > 0:
                new_args["harness_hex_prior_chunks"] = finding.prior_chunks
            if is_truncated:
                new_args["harness_hex_truncated"] = True
        elif is_truncated:
            new_args["harness_hex_truncated"] = True
        return {**clean_action, "arguments": new_args}

    for cand in (
        _build(compact_hex=False, include_meta=True, preview_cap=_MAX_ACTION_PREVIEW_CHARS),
        _build(compact_hex=True, include_meta=True, preview_cap=_MAX_ACTION_PREVIEW_CHARS),
        _build(compact_hex=True, include_meta=True, preview_cap=600),
        _build(compact_hex=True, include_meta=True, preview_cap=400),
        _build(compact_hex=True, include_meta=True, preview_cap=_MAX_PREVIEW_CHARS),
        _build(compact_hex=False, include_meta=False, preview_cap=_MAX_PREVIEW_CHARS),
        _build(compact_hex=True, include_meta=False, preview_cap=160),
        _build(compact_hex=True, include_meta=False, preview_cap=120),
        _build(compact_hex=True, include_meta=False, preview_cap=80),
    ):
        if _size(cand) <= max_action_chars:
            if reject_secret_matches:
                assert_hex_payload_safe_for_hosted(cand, finding=finding)
            return cand
    return clean_action


def apply_hex_payload_provenance_to_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str = HEX_PAYLOAD_PROVENANCE_OFF,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    reject_secret_matches: bool = True,
    current_call_id: str | None = None,
) -> tuple[dict[str, Any], HexPayloadFinding | None]:
    """Validate `mode`, strip spoofed reserved keys when enabled, and inspect/augment PTY hex payloads."""
    if mode not in HEX_PAYLOAD_PROVENANCE_MODES:
        raise ValueError(f"unknown hex_payload_provenance: {mode!r}")
    if mode == HEX_PAYLOAD_PROVENANCE_OFF:
        return (action, None)
    clean_action = _sanitize_reserved_args(action)
    finding = inspect_action_hex_payload(context, clean_action, current_call_id=current_call_id)
    if finding is None:
        return (clean_action, None)
    if reject_secret_matches:
        assert_hex_payload_safe_for_hosted(clean_action, finding=finding)
    if mode == HEX_PAYLOAD_PROVENANCE_FACT_ONLY:
        return (clean_action, finding)
    return (
        augment_action_with_hex_payload_provenance(
            clean_action, finding, max_action_chars=max_action_chars, reject_secret_matches=reject_secret_matches
        ),
        finding,
    )

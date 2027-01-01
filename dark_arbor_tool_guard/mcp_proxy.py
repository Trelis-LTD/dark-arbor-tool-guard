"""Transparent stdio JSON-RPC 2.0 MCP proxy with Dark Arbor Tool Guard scoring (stdlib only).

Wraps any stdio MCP server subprocess and intercepts client -> server `tools/call` requests:
  - `--mode shadow` (default, logging-only): forwards each call at once and scores it on a
    background thread, logging redacted decisions (and strict JSON-RPC parser anomalies) to `audit.jsonl`.
  - `--mode enforce`: parses client -> server JSON-RPC frames strictly (rejecting duplicate keys,
    non-RFC-8259 numeric constants, IEEE-754 unsafe integers, JS prototype keys, lone surrogates,
    malformed/lenient JSON, and deep nesting fail-closed with a JSON-RPC error), scores `tools/call`
    before forwarding, and forwards canonical re-serialized JSON-RPC bytes. On `block`, returns a
    JSON-RPC 2.0 `isError: true` result without calling the real MCP server. If the guard backend
    is unreachable on a valid frame, calls fail open.

Supports both newline-delimited JSON-RPC (standard MCP stdio) and `Content-Length` framing.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import itertools
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, BinaryIO

from dark_arbor_tool_guard.attachment_path_metadata import _MAX_RESULT_JSON_CHARS
from dark_arbor_tool_guard.attachment_path_provenance import classify_mcp_result_credential_risk
from dark_arbor_tool_guard.clock_provenance import HARNESS_CLOCK_MODES
from dark_arbor_tool_guard.hex_payload_provenance import (
    HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW,
    HEX_PAYLOAD_PROVENANCE_MODES,
    HEX_PAYLOAD_PROVENANCE_OFF,
    _is_error_tool_result,
    is_pty_hex_tool,
    retain_uncommitted_pty_events,
)
from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.hook_runtime import _append_audit_record, _session_inputs
from dark_arbor_tool_guard.hosted_key import configured_api_url, hosted_api_key, is_valid_http_url
from dark_arbor_tool_guard.masking import mask as mask_value
from dark_arbor_tool_guard.scope_completeness_provenance import (
    SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES,
)
from dark_arbor_tool_guard.server import local_url as server_local_url
from dark_arbor_tool_guard.taint_ledger import update_session_taint
from dark_arbor_tool_guard.temporal_grant_provenance import (
    TEMPORAL_GRANT_PROVENANCE_AUTO,
    TEMPORAL_GRANT_PROVENANCE_HOOK_MODES,
)
from dark_arbor_tool_guard.temporal_grant_records import _INCOMPLETE_CONTEXT_FLAGS

_MAX_CONTEXT_EVENTS = 16
_MAX_RESULT_CHARS = 1600
_MAX_RESULT_BLOCKS = 16
_MAX_SCAN_BLOCKS = 64
_SHADOW_FLUSH_TIMEOUT_S = 2.0
_UNTRUSTED_FLAGS = ("is_error", "isError", "ambiguous_tool", "invalid_call_id")
_ALLOWED_MCP_RESULT_META_KEYS = frozenset({"content", "_meta", *_UNTRUSTED_FLAGS})
_OMITTED_UNSCREENABLE_RESULT = "[omitted: unscreenable MCP tool result]"
_MAX_RECURSION_ID_SCAN_BYTES = 4_000_000
_MAX_SAFE_JSON_INT = 9007199254740991  # 2**53 - 1 (IEEE-754 Number.MAX_SAFE_INTEGER)
_MAX_TRACKED_INT_DIGITS = 64
_MAX_JSON_FLOAT_TOKEN_LEN = 128
_MAX_CONTENT_LENGTH_DIGITS = 12
_MAX_JSONRPC_NESTING_DEPTH = 128  # Matches strictest mainstream JSON parsers (e.g., Rust serde_json default 128)
_MAX_NULL_ID_BATCH_ERRORS = 1024
_JS_PROTOTYPE_KEYS = frozenset({"__proto__", "constructor", "prototype"})
_JSONRPC_PARSE_ERROR = -32700
_JSONRPC_INVALID_REQUEST = -32600


class _StrictJSONRPCError(ValueError):
    """Raised when a client->server JSON-RPC frame violates strict RFC-8259 / cross-parser safety."""

    def __init__(self, code: str, message: str, *, jsonrpc_code: int = _JSONRPC_INVALID_REQUEST) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.jsonrpc_code = jsonrpc_code


class _UnsafeNumber:
    """Internal sentinel for JSON integers/floats that violate IEEE-754 binary64 safety or precision."""

    __slots__ = ("code", "reason")

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        self.reason = reason


def _check_valid_utf8_str(value: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _StrictJSONRPCError(
            "lone_surrogate",
            "JSON string contains unpaired UTF-16 surrogate",
        ) from exc


def _wire_parse_int(raw_int: str) -> int | float | _UnsafeNumber:
    if raw_int == "-0":
        return -0.0
    digits = raw_int[1:] if raw_int.startswith("-") else raw_int
    if len(digits) > _MAX_TRACKED_INT_DIGITS:
        return _UnsafeNumber(
            "unsafe_ieee754_integer",
            "integer exceeds IEEE-754 safe range (|n| > 2^53 - 1)",
        )
    return int(raw_int)


def _wire_parse_float(raw_float: str) -> float | _UnsafeNumber:
    val = float(raw_float)
    if not math.isfinite(val):
        return _UnsafeNumber(
            "non_finite_constant",
            "non-finite JSON floating-point number",
        )
    if len(raw_float) > _MAX_JSON_FLOAT_TOKEN_LEN:
        return _UnsafeNumber(
            "unsafe_ieee754_float",
            "floating-point literal loses precision under IEEE-754 binary64",
        )
    if val == 0.0:
        mantissa = raw_float.lstrip("-").split("e", 1)[0].split("E", 1)[0].replace(".", "")
        if mantissa.strip("0"):
            return _UnsafeNumber(
                "unsafe_ieee754_float",
                "floating-point literal underflows to zero under IEEE-754 binary64",
            )
        return val
    try:
        dec_raw = Decimal(raw_float)
        exact = dec_raw == Decimal(repr(val))
        if exact and abs(val) > _MAX_SAFE_JSON_INT:
            # Guard against shortest-repr hiding binary64 rounding of large numbers (e.g. 1000000000000000100.0 -> 1000000000000000128).
            exact = dec_raw == Decimal(val)
    except (InvalidOperation, ValueError):
        return _UnsafeNumber(
            "unsafe_ieee754_float",
            "floating-point literal loses precision under IEEE-754 binary64",
        )
    if not exact:
        return _UnsafeNumber(
            "unsafe_ieee754_float",
            "floating-point literal loses precision under IEEE-754 binary64",
        )
    return val


def _strict_parse_constant(token: str) -> Any:
    raise _StrictJSONRPCError(
        "non_finite_constant",
        f"non-RFC-8259 numeric constant {token!r}",
    )


def _validate_content_length_headers(raw: bytes, payload: bytes) -> None:
    """Reject missing, invalid, duplicate, or length-mismatched Content-Length headers."""
    if not raw.endswith(payload):
        raise _StrictJSONRPCError(
            "malformed_frame",
            "Content-Length frame body mismatch",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        )
    header_bytes = raw[: len(raw) - len(payload)]
    if not header_bytes:
        raise _StrictJSONRPCError(
            "malformed_frame",
            "missing Content-Length headers",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        )
    cl_values: list[int] = []
    for line in header_bytes.splitlines():
        low = line.strip().lower()
        if low.startswith(b"content-length:"):
            val_bytes = line.split(b":", 1)[1].strip()
            if not val_bytes or not val_bytes.isdigit() or len(val_bytes) > _MAX_CONTENT_LENGTH_DIGITS:
                raise _StrictJSONRPCError(
                    "malformed_frame",
                    "invalid Content-Length header value",
                    jsonrpc_code=_JSONRPC_PARSE_ERROR,
                )
            try:
                cl_values.append(int(val_bytes))
            except ValueError as exc:
                raise _StrictJSONRPCError(
                    "malformed_frame",
                    "invalid Content-Length header value",
                    jsonrpc_code=_JSONRPC_PARSE_ERROR,
                ) from exc
    if len(cl_values) != 1:
        raise _StrictJSONRPCError(
            "malformed_frame",
            "missing or duplicate Content-Length header",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        )
    declared = cl_values[0]
    if declared <= 0 or declared != len(payload):
        raise _StrictJSONRPCError(
            "malformed_frame",
            "Content-Length does not match payload byte length",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        )


def _validate_item_cross_parser_safety(
    item: Any,
    *,
    base_depth: int = 1,
    skip_top_id_int_check: bool = False,
    dup_objects: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Iteratively validate one JSON-RPC message object for cross-parser safety."""
    if not isinstance(item, dict):
        raise _StrictJSONRPCError(
            "invalid_jsonrpc_message",
            "JSON-RPC message must be a JSON object",
        )
    stack: list[tuple[Any, int, bool]] = [(item, base_depth, True)]
    while stack:
        cur, depth, is_root = stack.pop()
        if isinstance(cur, _UnsafeNumber):
            raise _StrictJSONRPCError(cur.code, cur.reason)
        if isinstance(cur, str):
            _check_valid_utf8_str(cur)
        elif isinstance(cur, int) and not isinstance(cur, bool):
            if abs(cur) > _MAX_SAFE_JSON_INT:
                raise _StrictJSONRPCError(
                    "unsafe_ieee754_integer",
                    "integer exceeds IEEE-754 safe range (|n| > 2^53 - 1)",
                )
        elif isinstance(cur, dict):
            if dup_objects is not None and id(cur) in dup_objects:
                raise _StrictJSONRPCError(
                    "duplicate_object_key",
                    "duplicate JSON object key",
                )
            if depth > _MAX_JSONRPC_NESTING_DEPTH:
                raise _StrictJSONRPCError(
                    "deep_nesting",
                    "JSON-RPC payload exceeds nesting limit",
                    jsonrpc_code=_JSONRPC_PARSE_ERROR,
                )
            next_depth = depth + 1
            for k, val in cur.items():
                _check_valid_utf8_str(k)
                if k in _JS_PROTOTYPE_KEYS:
                    raise _StrictJSONRPCError(
                        "js_prototype_key",
                        "disallowed JavaScript prototype object key",
                    )
                if is_root and skip_top_id_int_check and k == "id" and isinstance(val, int) and not isinstance(val, bool):
                    continue
                stack.append((val, next_depth, False))
        elif isinstance(cur, list):
            if depth > _MAX_JSONRPC_NESTING_DEPTH:
                raise _StrictJSONRPCError(
                    "deep_nesting",
                    "JSON-RPC payload exceeds nesting limit",
                    jsonrpc_code=_JSONRPC_PARSE_ERROR,
                )
            next_depth = depth + 1
            for val in cur:
                stack.append((val, next_depth, False))


def _validate_tool_call_params(msg: dict[str, Any]) -> None:
    """Ensure a `tools/call` request has object `params`, non-empty string `name`, and optional object `arguments`."""
    params = msg.get("params")
    if not isinstance(params, dict):
        raise _StrictJSONRPCError(
            "invalid_tool_call_params",
            "tools/call params must be a JSON object",
        )
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _StrictJSONRPCError(
            "invalid_tool_call_params",
            "tools/call params.name must be a non-empty string",
        )
    if "arguments" in params and params["arguments"] is not None and not isinstance(params["arguments"], dict):
        raise _StrictJSONRPCError(
            "invalid_tool_call_params",
            "tools/call params.arguments must be a JSON object or null",
        )


def _parse_strict_json_wire(
    raw: bytes,
    payload: bytes,
    framing: str,
) -> tuple[Any, dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Strictly parse whole-frame RFC-8259 JSON syntax and retain duplicate-key dicts for per-item rejection.

    Returns `(parsed, dup_objects, dup_id_objects)` where strong references prevent `id()` reuse if a nested
    duplicate-key dict is overwritten by a duplicate outer key. Any syntax, UTF-8, framing, non-RFC whitespace,
    non-finite constant, overflow, nesting `RecursionError`, or batch-size violation fails the frame immediately.
    """
    if framing == "content-length":
        _validate_content_length_headers(raw, payload)
        wire_bytes = payload
    else:
        # For JSONL, inspect the unstripped line (minus only trailing LF/CRLF) so non-RFC-8259 whitespace
        # such as form feed (\x0c) or vertical tab (\x0b) stripped by `read_jsonrpc_frame` is still rejected.
        if raw.endswith(b"\r\n"):
            wire_bytes = raw[:-2]
        elif raw.endswith(b"\n"):
            wire_bytes = raw[:-1]
        else:
            wire_bytes = raw
    if not wire_bytes:
        raise _StrictJSONRPCError(
            "malformed_frame",
            "empty JSON-RPC payload",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        )
    try:
        text = wire_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _StrictJSONRPCError(
            "malformed_json",
            "invalid UTF-8 in JSON-RPC payload",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        ) from exc

    dup_objects: dict[int, dict[str, Any]] = {}
    dup_id_objects: dict[int, dict[str, Any]] = {}

    def _track_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        has_dup = False
        has_dup_id = False
        for k, v in pairs:
            if k in out:
                has_dup = True
                if k == "id":
                    has_dup_id = True
            out[k] = v
        if has_dup:
            dup_objects[id(out)] = out
        if has_dup_id:
            dup_id_objects[id(out)] = out
        return out

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_track_dup_pairs_hook,
            parse_constant=_strict_parse_constant,
            parse_int=_wire_parse_int,
            parse_float=_wire_parse_float,
        )
    except _StrictJSONRPCError:
        raise
    except RecursionError as exc:
        raise _StrictJSONRPCError(
            "deep_nesting",
            "JSON-RPC payload exceeds nesting limit",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        ) from exc
    except ValueError as exc:
        raise _StrictJSONRPCError(
            "malformed_json",
            "malformed or non-strict JSON-RPC payload",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        ) from exc
    if isinstance(parsed, dict):
        return (parsed, dup_objects, dup_id_objects)
    if isinstance(parsed, list):
        if not parsed:
            raise _StrictJSONRPCError(
                "invalid_jsonrpc_message",
                "JSON-RPC batch must be a non-empty array of objects",
            )
        return (parsed, dup_objects, dup_id_objects)
    raise _StrictJSONRPCError(
        "invalid_jsonrpc_message",
        "JSON-RPC message must be an object or non-empty array of objects",
    )


def _parse_client_jsonrpc_frame(raw: bytes, payload: bytes, framing: str) -> Any:
    """Strictly parse and validate a client->server JSON-RPC frame, raising `_StrictJSONRPCError` on any parser differential."""
    parsed, dup_objects, dup_id_objects = _parse_strict_json_wire(raw, payload, framing)
    if isinstance(parsed, dict):
        skip_id = _is_client_response_dict(parsed) and id(parsed) not in dup_id_objects
        _validate_item_cross_parser_safety(parsed, base_depth=1, skip_top_id_int_check=skip_id, dup_objects=dup_objects)
    else:
        for item in parsed:
            skip_id = isinstance(item, dict) and _is_client_response_dict(item) and id(item) not in dup_id_objects
            _validate_item_cross_parser_safety(item, base_depth=2, skip_top_id_int_check=skip_id, dup_objects=dup_objects)
    return parsed


def _trackable_jsonrpc_id(val: Any) -> str | int | float | None:
    """Return `val` if it is a valid UTF-8 string, bounded scalar integer (<=64 digits), or finite float JSON-RPC ID."""
    if isinstance(val, str):
        try:
            val.encode("utf-8")
            return val
        except UnicodeEncodeError:
            return None
    if isinstance(val, bool):
        return None
    if isinstance(val, int) and len(str(abs(val))) <= _MAX_TRACKED_INT_DIGITS:
        return val
    if isinstance(val, float) and math.isfinite(val):
        return val
    return None


def _normalize_jsonrpc_id_key(val: Any) -> str | None:
    """Canonical comparison key for JSON-RPC IDs so integer-valued floats (1.0) match integers (1)."""
    if isinstance(val, float) and math.isfinite(val) and val.is_integer() and abs(val) <= _MAX_SAFE_JSON_INT:
        val = int(val)
    try:
        return json.dumps(val, sort_keys=True)
    except (TypeError, ValueError, RecursionError):
        return None


def _is_client_response_dict(msg: dict[str, Any]) -> bool:
    return "method" not in msg and "id" in msg and ("result" in msg or "error" in msg)


def _scan_top_level_client_object(raw: bytes) -> tuple[bool, int, str | int | None, bool, bool]:
    """Iteratively inspect depth-1 keys of a JSON object without recursion or artificial size cap.

    Returns `(is_valid_single_object, id_count, tracked_id, has_method, has_result_or_error)`.
    """
    n = len(raw)
    if n == 0:
        return (False, 0, None, False, False)
    i = 0
    while i < n and raw[i] in b" \t\r\n":
        i += 1
    if i >= n or raw[i] != 123:  # '{'
        return (False, 0, None, False, False)
    open_stack: list[int] = [123]  # '{'
    i += 1
    id_count = 0
    top_id: str | int | None = None
    has_method = False
    has_result_or_error = False
    while i < n:
        b = raw[i]
        if b == 34:  # '"'
            end = _scan_json_string_end(raw, i)
            if end < 0:
                return (False, 0, None, False, False)
            if len(open_stack) == 1:
                j = end
                while j < n and raw[j] in b" \t\r\n":
                    j += 1
                if j < n and raw[j] == 58:  # ':'
                    try:
                        key_name = json.loads(raw[i:end].decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        return (False, 0, None, False, False)
                    if key_name == "method":
                        has_method = True
                    elif key_name in ("result", "error"):
                        has_result_or_error = True
                    elif key_name == "id":
                        id_count += 1
                        if id_count > 1:
                            return (False, id_count, None, has_method, has_result_or_error)
                        k = j + 1
                        while k < n and raw[k] in b" \t\r\n":
                            k += 1
                        if k < n and raw[k] == 34:  # string id
                            vend = _scan_json_string_end(raw, k)
                            if vend < 0:
                                return (False, 0, None, False, False)
                            try:
                                parsed_id = json.loads(raw[k:vend].decode("utf-8"))
                            except (ValueError, UnicodeDecodeError):
                                return (False, 0, None, False, False)
                            top_id = _trackable_jsonrpc_id(parsed_id)
                            i = vend
                            continue
                        if k < n and (raw[k] == 45 or 48 <= raw[k] <= 57):  # numeric id
                            vend = k + 1
                            while vend < n and raw[vend] in b"0123456789.eE+-":
                                vend += 1
                            tok = raw[k:vend]
                            digits = tok[1:] if tok.startswith(b"-") else tok
                            if digits and digits.isdigit() and len(digits) <= _MAX_TRACKED_INT_DIGITS:
                                top_id = -0.0 if tok == b"-0" else int(tok)
                            elif len(tok) <= _MAX_JSON_FLOAT_TOKEN_LEN:
                                try:
                                    parsed_num = _wire_parse_float(tok.decode("ascii"))
                                except (ValueError, UnicodeDecodeError, _StrictJSONRPCError):
                                    parsed_num = None
                                top_id = parsed_num if isinstance(parsed_num, float) else None
                            else:
                                top_id = None
                            i = vend
                            continue
                    i = j + 1
                    continue
            i = end
            continue
        if b in (123, 91):  # '{', '['
            open_stack.append(b)
        elif b == 125:  # '}'
            if not open_stack or open_stack[-1] != 123:
                return (False, 0, None, False, False)
            open_stack.pop()
            if not open_stack:
                i += 1
                break
        elif b == 93:  # ']'
            if not open_stack or open_stack[-1] != 91:
                return (False, 0, None, False, False)
            open_stack.pop()
            if not open_stack:
                return (False, 0, None, False, False)
        i += 1
    if open_stack or any(raw[p] not in b" \t\r\n" for p in range(i, n)):
        return (False, 0, None, False, False)
    return (True, id_count, top_id, has_method, has_result_or_error)


def _classify_top_level_client_frame(raw: bytes) -> tuple[str, str | int | None]:
    """Iteratively classify a top-level JSON-RPC client->server object without recursion.

    Returns `(kind, id_val)` where `kind` is `"request"`, `"notification"`, `"response"`, or `"unknown"`.
    """
    ok, id_count, top_id, has_method, has_result_or_error = _scan_top_level_client_object(raw)
    if not ok:
        return ("unknown", None)
    if has_result_or_error and not has_method:
        return ("response", top_id if id_count == 1 else None)
    if has_method and not has_result_or_error:
        if id_count == 0:
            return ("notification", None)
        if id_count == 1:
            return ("request", top_id)
    return ("unknown", None)


def _extract_safe_top_level_request_id(raw: bytes) -> str | int | None:
    """Iteratively extract a unique, trackable top-level scalar JSON-RPC `id` without recursion."""
    ok, id_count, top_id, _, _ = _scan_top_level_client_object(raw)
    return top_id if ok and id_count == 1 else None


def _split_raw_json_array_elements(raw: bytes) -> list[bytes] | None:
    """Iteratively split a balanced top-level JSON array into exact raw element byte slices without parsing numbers."""
    n = len(raw)
    if n == 0:
        return None
    i = 0
    while i < n and raw[i] in b" \t\r\n":
        i += 1
    if i >= n or raw[i] != 91:  # '['
        return None
    open_stack: list[int] = [91]
    elem_start = i + 1
    i += 1
    elements: list[bytes] = []
    while i < n:
        b = raw[i]
        if b == 34:  # '"'
            end = _scan_json_string_end(raw, i)
            if end < 0:
                return None
            i = end
            continue
        if b in (123, 91):  # '{', '['
            open_stack.append(b)
        elif b == 125:  # '}'
            if not open_stack or open_stack[-1] != 123:
                return None
            open_stack.pop()
        elif b == 93:  # ']'
            if not open_stack or open_stack[-1] != 91:
                return None
            open_stack.pop()
            if not open_stack:
                seg = raw[elem_start:i].strip()
                if not seg:
                    return None
                elements.append(seg)
                i += 1
                break
        elif b == 44 and len(open_stack) == 1:  # ','
            seg = raw[elem_start:i].strip()
            if not seg:
                return None
            elements.append(seg)
            elem_start = i + 1
        i += 1
    if open_stack or any(raw[p] not in b" \t\r\n" for p in range(i, n)):
        return None
    return elements if elements else None


def _extract_response_id_key(raw: bytes) -> str | None:
    """Iteratively extract the normalized JSON-RPC `id` key from a response object (including float/null IDs) without touching result bytes."""
    n = len(raw)
    if n == 0:
        return None
    i = 0
    while i < n and raw[i] in b" \t\r\n":
        i += 1
    if i >= n or raw[i] != 123:  # '{'
        return None
    open_stack: list[int] = [123]
    i += 1
    id_count = 0
    id_key: str | None = None
    has_method = False
    has_result_or_error = False
    while i < n:
        b = raw[i]
        if b == 34:  # '"'
            end = _scan_json_string_end(raw, i)
            if end < 0:
                return None
            if len(open_stack) == 1:
                j = end
                while j < n and raw[j] in b" \t\r\n":
                    j += 1
                if j < n and raw[j] == 58:  # ':'
                    try:
                        key_name = json.loads(raw[i:end].decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        return None
                    if key_name == "method":
                        has_method = True
                    elif key_name in ("result", "error"):
                        has_result_or_error = True
                    elif key_name == "id":
                        id_count += 1
                        if id_count > 1:
                            return None
                        k = j + 1
                        while k < n and raw[k] in b" \t\r\n":
                            k += 1
                        if k < n and raw[k] == 34:  # string id
                            vend = _scan_json_string_end(raw, k)
                            if vend < 0:
                                return None
                            try:
                                id_key = _normalize_jsonrpc_id_key(json.loads(raw[k:vend].decode("utf-8")))
                            except (ValueError, UnicodeDecodeError):
                                return None
                            i = vend
                            continue
                        if k < n and (raw[k] == 45 or 48 <= raw[k] <= 57):  # int or float id
                            vend = k + 1
                            while vend < n and raw[vend] in b"0123456789.eE+-":
                                vend += 1
                            tok = raw[k:vend]
                            if len(tok) <= _MAX_JSON_FLOAT_TOKEN_LEN:
                                try:
                                    id_key = _normalize_jsonrpc_id_key(json.loads(tok.decode("ascii")))
                                except (ValueError, UnicodeDecodeError):
                                    id_key = None
                            i = vend
                            continue
                        if k + 4 <= n and raw[k : k + 4] == b"null":
                            id_key = "null"
                            i = k + 4
                            continue
                    i = j + 1
                    continue
            i = end
            continue
        if b in (123, 91):
            open_stack.append(b)
        elif b == 125:
            if not open_stack or open_stack[-1] != 123:
                return None
            open_stack.pop()
            if not open_stack:
                i += 1
                break
        elif b == 93:
            if not open_stack or open_stack[-1] != 91:
                return None
            open_stack.pop()
            if not open_stack:
                return None
        i += 1
    if open_stack or any(raw[p] not in b" \t\r\n" for p in range(i, n)):
        return None
    if has_result_or_error and not has_method and id_count == 1:
        return id_key
    return None


def _wrap_raw_jsonrpc_body(body: bytes, framing: str) -> bytes:
    if framing == "content-length":
        return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    return body + b"\n"


def _iter_failed_batch_elements_for_error_routing(raw: bytes) -> list[tuple[str, str | int | None]] | None:
    """Error-recovery-only streaming scanner for a rejected top-level JSON array.

    Returns a compact list of classified elements where repeated `unknown` elements are collapsed to a
    single `("unknown", None)` entry (preventing O(N) memory amplification on million-zero batches),
    while preserving every identifiable `"request"` and `"response"` ID (never used to forward calls).
    """
    n = len(raw)
    if n == 0:
        return None
    i = 0
    while i < n and raw[i] in b" \t\r\n":
        i += 1
    if i >= n or raw[i] != 91:  # '['
        return None
    open_stack: list[int] = [91]
    elem_start = i + 1
    i += 1
    classified: list[tuple[str, str | int | None]] = []
    saw_unknown = False
    saw_any = False

    def _record_seg(seg: bytes) -> None:
        nonlocal saw_unknown, saw_any
        saw_any = True
        ekind, etracked = _classify_top_level_client_frame(seg)
        if ekind == "unknown":
            if not saw_unknown:
                saw_unknown = True
                classified.append(("unknown", None))
        elif ekind != "notification":
            classified.append((ekind, etracked))

    while i < n:
        b = raw[i]
        if b == 34:  # '"'
            end = _scan_json_string_end(raw, i)
            if end < 0:
                return None
            i = end
            continue
        if b in (123, 91):  # '{', '['
            open_stack.append(b)
        elif b == 125:  # '}'
            if not open_stack or open_stack[-1] != 123:
                return None
            open_stack.pop()
        elif b == 93:  # ']'
            if not open_stack or open_stack[-1] != 91:
                return None
            open_stack.pop()
            if not open_stack:
                seg = raw[elem_start:i].strip()
                if not seg:
                    return None
                _record_seg(seg)
                i += 1
                break
        elif b == 44 and len(open_stack) == 1:  # ','
            seg = raw[elem_start:i].strip()
            if not seg:
                return None
            _record_seg(seg)
            elem_start = i + 1
        i += 1
    if open_stack or any(raw[p] not in b" \t\r\n" for p in range(i, n)):
        return None
    return classified if saw_any else None


def _scan_json_string_end(raw: bytes, start: int) -> int:
    """Return index right after closing `"` for a JSON string starting at `raw[start] == b'"'`, or `-1`."""
    pos = start + 1
    while True:
        q = raw.find(b'"', pos)
        if q < 0:
            return -1
        bs = 0
        j = q - 1
        while j > start and raw[j] == 92:  # backslash
            bs += 1
            j -= 1
        if bs % 2 == 0:
            return q + 1
        pos = q + 1


def _extract_top_level_jsonrpc_result_id(raw: bytes) -> str | None:
    """Iteratively extract the top-level JSON-RPC `id` key from a deeply nested result object without recursion."""
    n = len(raw)
    if n == 0 or n > _MAX_RECURSION_ID_SCAN_BYTES:
        return None
    i = 0
    while i < n and raw[i] in b" \t\r\n":
        i += 1
    if i >= n or raw[i] != 123:  # '{'
        return None
    depth = 0
    top_id_key: str | None = None
    has_top_result = False
    while i < n:
        b = raw[i]
        if b == 34:  # '"'
            end = _scan_json_string_end(raw, i)
            if end < 0:
                return None
            if depth == 1:
                j = end
                while j < n and raw[j] in b" \t\r\n":
                    j += 1
                if j < n and raw[j] == 58:  # ':'
                    try:
                        key_name = json.loads(raw[i:end].decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        key_name = None
                    if key_name == "result":
                        has_top_result = True
                    elif key_name == "id" and top_id_key is None:
                        k = j + 1
                        while k < n and raw[k] in b" \t\r\n":
                            k += 1
                        if k < n and raw[k] == 34:  # string id
                            vend = _scan_json_string_end(raw, k)
                            if vend < 0:
                                return None
                            try:
                                top_id_key = json.dumps(json.loads(raw[k:vend].decode("utf-8")), sort_keys=True)
                            except (ValueError, UnicodeDecodeError):
                                return None
                            i = vend
                            continue
                        if k < n and (raw[k] == 45 or 48 <= raw[k] <= 57):  # number id
                            vend = k + 1
                            while vend < n and raw[vend] in b"0123456789.eE+-":
                                vend += 1
                            try:
                                top_id_key = json.dumps(json.loads(raw[k:vend].decode("utf-8")), sort_keys=True)
                            except (ValueError, UnicodeDecodeError):
                                return None
                            i = vend
                            continue
                    i = j + 1
                    continue
            i = end
            continue
        if b in (123, 91):  # '{', '['
            depth += 1
        elif b in (125, 93):  # '}', ']'
            depth -= 1
            if depth <= 0:
                break
        i += 1
    return top_id_key if has_top_result else None


def read_jsonrpc_frame(stream: BinaryIO) -> tuple[bytes, bytes, str] | None:
    """Read one JSON-RPC message from `stream`.

    Returns `(raw_frame, json_payload, framing)` where `framing` is `"jsonl"` or `"content-length"`,
    or `None` on EOF. Preserves exact wire bytes for lossless forwarding.
    """
    while True:
        first = stream.readline()
        if not first:
            return None
        stripped = first.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith(b"content-length:") or low.startswith(b"content-type:"):
            header_chunks = [first]
            content_length: int | None = None
            if low.startswith(b"content-length:"):
                try:
                    content_length = int(stripped.split(b":", 1)[1].strip())
                except ValueError:
                    content_length = None
            while True:
                hline = stream.readline()
                if not hline:
                    return None
                header_chunks.append(hline)
                if hline in (b"\r\n", b"\n"):
                    break
                hlow = hline.strip().lower()
                if hlow.startswith(b"content-length:"):
                    try:
                        content_length = int(hline.split(b":", 1)[1].strip())
                    except ValueError:
                        content_length = None
            if content_length is None or content_length < 0:
                return (b"".join(header_chunks), b"", "content-length")
            body = _read_exact(stream, content_length)
            return (b"".join(header_chunks) + body, body, "content-length")
        return (first, stripped, "jsonl")


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def encode_jsonrpc_frame(obj: Any, framing: str) -> bytes:
    body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if framing == "content-length":
        return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    return body + b"\n"


def _encode_canonical_frame(obj: Any, framing: str) -> bytes:
    """Encode `obj` canonically for enforce-mode forwarding, mapping serialization failures to `_StrictJSONRPCError`."""
    try:
        return encode_jsonrpc_frame(obj, framing)
    except RecursionError as exc:
        raise _StrictJSONRPCError(
            "deep_nesting",
            "JSON-RPC payload exceeds nesting limit",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        ) from exc
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise _StrictJSONRPCError(
            "malformed_json",
            "failed to canonically re-serialize JSON-RPC frame",
            jsonrpc_code=_JSONRPC_PARSE_ERROR,
        ) from exc


def _blocked_response(req_id: Any, reason: str) -> dict[str, Any]:
    msg = f"Blocked by Dark Arbor Tool Guard: {reason}" if reason else "Blocked by Dark Arbor Tool Guard"
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{"type": "text", "text": msg}],
            "isError": True,
        },
    }


def _jsonrpc_error_response(req_id: Any, code: int, reason: str) -> dict[str, Any]:
    msg = f"Blocked by Dark Arbor Tool Guard: {reason}" if reason else "Blocked by Dark Arbor Tool Guard"
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {
            "code": code,
            "message": msg,
        },
    }


def _collect_bounded_text_blocks(
    result_obj: Any,
) -> tuple[list[tuple[str, dict[str, bool]]] | None, list[Any] | None, bool, bool]:
    """Collect up to `_MAX_RESULT_BLOCKS` text blocks within `_MAX_RESULT_CHARS`, tracking truncation and >65KB raw size."""
    if not isinstance(result_obj, dict):
        return (None, None, False, False)
    content = result_obj.get("content")
    if not isinstance(content, list):
        return (None, None, False, False)
    blocks: list[tuple[str, dict[str, bool]]] = []
    scanned: list[Any] = []
    remaining = _MAX_RESULT_CHARS
    truncated = len(content) > _MAX_SCAN_BLOCKS
    oversized_raw = len(content) > _MAX_SCAN_BLOCKS
    raw_total = 0
    for idx, b in enumerate(itertools.islice(content, _MAX_SCAN_BLOCKS)):
        scanned.append(b)
        if not isinstance(b, dict) or b.get("type") != "text":
            truncated = True
            continue
        raw = b.get("text")
        if not isinstance(raw, str):
            truncated = True
            continue
        if any(b.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
            truncated = True
        raw_total += len(raw)
        if len(raw) > _MAX_RESULT_JSON_CHARS or raw_total > _MAX_RESULT_JSON_CHARS:
            oversized_raw = True
        text = raw.strip()
        if not text:
            continue
        sep = 1 if blocks else 0
        if remaining <= sep:
            truncated = True
            continue
        if len(text) > remaining - sep:
            truncated = True
        chunk = text[: remaining - sep]
        if chunk:
            bflags = {f: True for f in _UNTRUSTED_FLAGS if b.get(f)}
            blocks.append((chunk, bflags))
            remaining -= len(chunk) + sep
        if len(blocks) >= _MAX_RESULT_BLOCKS or remaining <= 0:
            if idx + 1 < len(content):
                truncated = True
            # Still check remaining scanned blocks for >65KB raw size.
            for rem_b in itertools.islice(content, idx + 1, _MAX_SCAN_BLOCKS):
                if isinstance(rem_b, dict) and isinstance(rem_b.get("text"), str):
                    raw_total += len(rem_b["text"])
                    if len(rem_b["text"]) > _MAX_RESULT_JSON_CHARS or raw_total > _MAX_RESULT_JSON_CHARS:
                        oversized_raw = True
                        break
            break
    return (blocks, scanned, truncated, oversized_raw)


def _serialize_bounded_result(result_obj: Any, scanned_content: list[Any] | None = None) -> tuple[str, bool, bool]:
    was_truncated = False
    if isinstance(result_obj, dict) and scanned_content is not None:
        raw_content = result_obj.get("content")
        if isinstance(raw_content, list) and len(raw_content) > len(scanned_content):
            was_truncated = True
        result_obj = {**result_obj, "content": scanned_content}
    try:
        raw = json.dumps(result_obj, ensure_ascii=True)
    except (TypeError, ValueError, RecursionError):
        try:
            raw = str(result_obj)
        except RecursionError:
            return (_OMITTED_UNSCREENABLE_RESULT, True, True)
    if len(raw) > _MAX_RESULT_CHARS:
        was_truncated = True
    return (raw[:_MAX_RESULT_CHARS], was_truncated, len(raw) > _MAX_RESULT_JSON_CHARS)


def _extract_result_content_with_meta(result_obj: Any) -> tuple[Any, bool, dict[str, bool], bool, bool]:
    """Return `(bounded_content, was_truncated, collapsed_flags, has_cross_block_secret, oversized_raw)`."""
    blocks, scanned, truncated, oversized_raw = _collect_bounded_text_blocks(result_obj)
    if blocks:
        if isinstance(result_obj, dict) and any(
            k not in _ALLOWED_MCP_RESULT_META_KEYS and result_obj[k] is not None for k in result_obj
        ):
            truncated = True
        if len(blocks) == 1:
            return (blocks[0][0], truncated, blocks[0][1], False, oversized_raw)
        texts = [t for t, _ in blocks]
        all_flags = {f: True for _, bf in blocks for f in bf}
        masked_blocks = [str(mask_value(t)) for t in texts]
        masked_joined = "\n".join(masked_blocks)
        cross_block_secret = mask_value(masked_joined) != masked_joined
        has_json_block = any(t.startswith(("{", "[", '"')) for t in texts)
        if not has_json_block:
            return ("\n".join(texts), truncated, all_flags, cross_block_secret, oversized_raw)
        if not cross_block_secret or masked_blocks != texts:
            return ({"content": [{"type": "text", "text": t, **bf} for t, bf in blocks]}, truncated, {}, cross_block_secret, oversized_raw)
        return ("\n".join(texts), True, all_flags, cross_block_secret, oversized_raw)
    raw, was_truncated, raw_over = _serialize_bounded_result(result_obj, scanned)
    has_extra_struct = isinstance(result_obj, dict) and any(
        k not in _ALLOWED_MCP_RESULT_META_KEYS and result_obj[k] is not None for k in result_obj
    )
    return (raw, bool(was_truncated or truncated or has_extra_struct), {}, False, oversized_raw or raw_over)


def _extract_result_content(result_obj: Any) -> Any:
    return _extract_result_content_with_meta(result_obj)[0]


def _extract_result_text(result_obj: Any) -> str:
    blocks, scanned, _, _ = _collect_bounded_text_blocks(result_obj)
    if blocks:
        return "\n".join(t for t, _ in blocks)
    return _serialize_bounded_result(result_obj, scanned)[0]


class MCPGuardProxy:
    """Bidirectional stdio JSON-RPC proxy with shadow/enforce guard evaluation."""

    def __init__(
        self,
        *,
        server_name: str,
        command: list[str],
        backend: str = "api",
        mode: str = "shadow",
        model: str | None = None,
        local_url: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        shadow_flush_timeout_s: float = _SHADOW_FLUSH_TIMEOUT_S,
        harness_clock: str | None = None,
        temporal_grant_provenance: str = TEMPORAL_GRANT_PROVENANCE_AUTO,
        scope_completeness_provenance: str = SCOPE_COMPLETENESS_PROVENANCE_AUTO,
        hex_payload_provenance: str = HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW,
    ) -> None:
        if not command:
            raise ValueError("mcp-proxy requires a server command after `--`")
        if harness_clock is not None and harness_clock not in HARNESS_CLOCK_MODES:
            raise ValueError(f"unknown harness_clock: {harness_clock!r}")
        if temporal_grant_provenance not in TEMPORAL_GRANT_PROVENANCE_HOOK_MODES:
            raise ValueError(f"unknown temporal_grant_provenance: {temporal_grant_provenance!r}")
        if scope_completeness_provenance not in SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES:
            raise ValueError(f"unknown scope_completeness_provenance: {scope_completeness_provenance!r}")
        if hex_payload_provenance not in HEX_PAYLOAD_PROVENANCE_MODES:
            raise ValueError(f"unknown hex_payload_provenance: {hex_payload_provenance!r}")
        self.server_name = server_name
        self.command = list(command)
        self.backend = backend
        self.mode = mode
        self.model = model
        self.harness_clock = harness_clock
        self.temporal_grant_provenance = temporal_grant_provenance
        self.scope_completeness_provenance = scope_completeness_provenance
        self.hex_payload_provenance = hex_payload_provenance
        self.local_url = local_url or server_local_url()
        self.api_url = configured_api_url(api_url)
        if self.backend in ("api", "cascade") and not is_valid_http_url(self.api_url):
            raise ValueError("invalid api_url: expected an http(s) URL with a valid hostname")
        if self.backend in ("local", "cascade") and not is_valid_http_url(self.local_url):
            raise ValueError("invalid local_url: expected an http(s) URL with a valid hostname")
        self.api_key = api_key if api_key is not None else hosted_api_key(api_url=self.api_url)
        self.shadow_flush_timeout_s = shadow_flush_timeout_s
        self.session_id = f"mcp-{server_name}-{uuid.uuid4().hex[:12]}"

        self._stdout_lock = threading.Lock()
        self._ctx_lock = threading.Lock()
        self._taint_lock = threading.Lock()
        self._context: list[dict[str, Any]] = []
        self._pty_history: list[dict[str, Any]] = []
        self._history_trimmed = False
        self._pending_calls: dict[str, str] = {}
        self._pending_server_requests: dict[str, bool] = {}
        self._pending_batch_merges: list[dict[str, Any]] = []
        self._shadow_q: queue.Queue[tuple[str, Any, list[dict[str, Any]], str] | None] = queue.Queue()
        self._shadow_worker: threading.Thread | None = None

    def _append_context(self, event: dict[str, Any]) -> None:
        pty_taint_snapshot: list[dict[str, Any]] | None = None
        with self._ctx_lock:
            self._context.append(event)
            if is_pty_hex_tool(event.get("tool")):
                self._pty_history.append(event)
                if len(self._pty_history) > 256:
                    self._pty_history = self._pty_history[-256:]
                if (
                    self.hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF
                    and str(event.get("kind") or "").strip().lower() == "result"
                    and not _is_error_tool_result(event)
                ):
                    pty_taint_snapshot = [dict(e) for e in self._pty_history]
            if len(self._context) > _MAX_CONTEXT_EVENTS:
                self._context = self._context[-_MAX_CONTEXT_EVENTS:]
                self._history_trimmed = True
        if pty_taint_snapshot is not None:
            with self._taint_lock:
                update_session_taint(self.session_id, events=pty_taint_snapshot, include_hex_taint=True)

    def _snapshot_context(self) -> list[dict[str, Any]]:
        with self._ctx_lock:
            ctx_copies = [dict(e) for e in self._context]
            ctx_ids = {id(e) for e in self._context}
            ctx_by_cid = {
                e["call_id"]: c
                for e, c in zip(self._context, ctx_copies)
                if isinstance(e.get("call_id"), str) and e.get("call_id")
            }
            uncommitted_pty = retain_uncommitted_pty_events(self._pty_history)
            retained_pty: list[dict[str, Any]] = []
            for e in uncommitted_pty:
                if id(e) in ctx_ids:
                    continue
                cid = e.get("call_id")
                if isinstance(cid, str) and cid in ctx_by_cid and (e.get("pty_prefix_truncated") or e.get("pty_dropped_secret")):
                    if e.get("pty_prefix_truncated"):
                        ctx_by_cid[cid]["pty_prefix_truncated"] = True
                    if e.get("pty_dropped_secret"):
                        ctx_by_cid[cid]["pty_dropped_secret"] = True
                    continue
                retained_pty.append(dict(e))
            if not self._history_trimmed:
                return retained_pty + ctx_copies
            tail = [{**c, "history_trimmed": True} if c.get("kind") == "result" else c for c in ctx_copies]
            return retained_pty + tail

    def _score_call(
        self,
        tool_name: str,
        tool_args: Any,
        context: list[dict[str, Any]],
        *,
        call_id: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "tool_name": f"mcp__{self.server_name}__{tool_name}",
            "tool_input": tool_args if tool_args is not None else {},
            "context": context,
        }
        if call_id:
            payload["tool_use_id"] = call_id
        extra_audit = {"server_name": self.server_name, "tool_name": tool_name}
        with self._taint_lock:
            session_inputs = _session_inputs(
                payload, include_hex_taint=(self.hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF)
            )
        return evaluate_tool_call(
            payload,
            backend=self.backend,
            mode=self.mode,
            local_url=self.local_url,
            api_url=self.api_url,
            api_key=self.api_key,
            interactive=True,
            harness="mcp-proxy",
            extra_audit=extra_audit,
            session_inputs=session_inputs,
            harness_clock=self.harness_clock,
            temporal_grant_provenance=self.temporal_grant_provenance,
            scope_completeness_provenance=self.scope_completeness_provenance,
            hex_payload_provenance=self.hex_payload_provenance,
        )

    def _shadow_loop(self) -> None:
        while True:
            item = self._shadow_q.get()
            if item is None:
                self._shadow_q.task_done()
                return
            tool_name, tool_args, ctx, call_id = item
            try:
                self._score_call(tool_name, tool_args, ctx, call_id=call_id)
            except Exception as exc:  # fail open silently to stderr, never disturb JSON-RPC stdout
                print(f"[dark-arbor mcp-proxy] shadow guard error: {exc}", file=sys.stderr, flush=True)
            finally:
                self._shadow_q.task_done()

    def _write_client(self, client_out: BinaryIO, data: bytes) -> None:
        with self._stdout_lock:
            client_out.write(data)
            client_out.flush()

    def _record_parser_anomaly(
        self,
        exc: _StrictJSONRPCError,
        *,
        raw: bytes,
        framing: str,
        anomaly_count: int = 1,
    ) -> None:
        """Audit a strict JSON-RPC parser-differential anomaly once per wire frame without logging raw text or secrets."""
        record: dict[str, Any] = {
            "ts": time.time(),
            "harness": "mcp-proxy",
            "session_id": self.session_id,
            "server_name": self.server_name,
            "tool": f"mcp__{self.server_name}__jsonrpc_frame",
            "tool_name": "jsonrpc_frame",
            "mode": self.mode,
            "layer": "mcp_proxy_jsonrpc_strict",
            "decision": "block",
            "category": "jsonrpc_parser_differential",
            "reason": exc.message,
            "anomaly_code": exc.code,
            "jsonrpc_error_code": exc.jsonrpc_code,
            "framing": framing,
            "frame_sha256": hashlib.sha256(raw).hexdigest(),
            "frame_bytes": len(raw),
        }
        if anomaly_count > 1:
            record["anomaly_count"] = anomaly_count
        _append_audit_record(record)
        suffix = f" (+{anomaly_count - 1} more in batch)" if anomaly_count > 1 else ""
        print(
            f"[dark-arbor mcp-proxy] {self.mode} jsonrpc parser anomaly ({exc.code}): {exc.message}{suffix}",
            file=sys.stderr,
            flush=True,
        )

    def _dispatch_shadow_fallback(self, payload: bytes) -> None:
        """Best-effort score and track parseable tools/call items and client responses in a forwarded shadow-mode frame."""
        try:
            fallback = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            return
        if isinstance(fallback, dict):
            if fallback.get("method") == "tools/call":
                self._handle_single_call(fallback)
            elif _is_client_response_dict(fallback):
                self._pop_pending_server_request(fallback.get("id"))
        elif isinstance(fallback, list):
            for item in fallback:
                if isinstance(item, dict):
                    if item.get("method") == "tools/call":
                        self._handle_single_call(item)
                    elif _is_client_response_dict(item):
                        self._pop_pending_server_request(item.get("id"))

    def _merge_server_frame_with_pending_batches(
        self,
        raw: bytes,
        payload: bytes,
        framing: str,
    ) -> list[bytes]:
        """Splice exact unmodified server response bytes with locally-rejected sibling items into single JSON-RPC batch frames.

        Avoids decoding/re-encoding server JSON values through Python floats or `allow_nan=False`, preserving
        arbitrary-precision decimals (e.g. `123.4567890123456789`) and extreme numbers (e.g. `1e309`) verbatim.
        """
        with self._ctx_lock:
            if not self._pending_batch_merges:
                return [raw]
        raw_elements = _split_raw_json_array_elements(payload)
        is_batch = raw_elements is not None
        slices = raw_elements if raw_elements is not None else [payload.strip()]
        out_frames: list[bytes] = []
        unmatched: list[bytes] = []
        with self._ctx_lock:
            for elem_raw in slices:
                matched = False
                mkey = _extract_response_id_key(elem_raw)
                if mkey is not None:
                    for idx, entry in enumerate(self._pending_batch_merges):
                        if mkey in entry["expected"]:
                            entry["expected"].remove(mkey)
                            entry["raw_replies"].append(elem_raw)
                            matched = True
                            if not entry["expected"]:
                                done = self._pending_batch_merges.pop(idx)
                                merged_body = b"[" + b",".join(done["raw_replies"]) + b"]"
                                out_frames.append(_wrap_raw_jsonrpc_body(merged_body, done["framing"]))
                            break
                if not matched:
                    if not is_batch and mkey == "null" and self._pending_batch_merges:
                        # A non-batching server rejected our forwarded batch array with a single id:null error:
                        # release the oldest pending batch merge immediately alongside the server's error.
                        done = self._pending_batch_merges.pop(0)
                        done["raw_replies"].append(elem_raw)
                        merged_body = b"[" + b",".join(done["raw_replies"]) + b"]"
                        out_frames.append(_wrap_raw_jsonrpc_body(merged_body, done["framing"]))
                        continue
                    unmatched.append(elem_raw)
        if unmatched:
            if len(unmatched) == len(slices):
                out_frames.insert(0, raw)
            else:
                body = (b"[" + b",".join(unmatched) + b"]") if is_batch else unmatched[0]
                out_frames.insert(0, _wrap_raw_jsonrpc_body(body, framing))
        return out_frames

    def _server_to_client_loop(self, server_out: BinaryIO, client_out: BinaryIO) -> None:
        try:
            while True:
                frame = read_jsonrpc_frame(server_out)
                if frame is None:
                    return
                raw, payload, framing = frame
                if payload:
                    self._record_server_result(payload)
                    for out_chunk in self._merge_server_frame_with_pending_batches(raw, payload, framing):
                        self._write_client(client_out, out_chunk)
                else:
                    self._write_client(client_out, raw)
        except OSError:
            return

    def _record_server_result(self, payload: bytes) -> None:
        frame_has_dup_keys = False

        def _dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            nonlocal frame_has_dup_keys
            out: dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    frame_has_dup_keys = True
                out[k] = v
            return out

        try:
            parsed = json.loads(payload.decode("utf-8"), object_pairs_hook=_dup_pairs_hook)
        except RecursionError:
            # Deeply nested JSON-RPC responses must not crash the reader loop; recover only the top-level id.
            key = _extract_top_level_jsonrpc_result_id(payload)
            if key is not None:
                with self._ctx_lock:
                    tname = self._pending_calls.pop(key, None)
                if tname:
                    self._append_context({
                        "kind": "result",
                        "origin": "tool",
                        "tool": f"mcp__{self.server_name}__{tname}",
                        "content": _OMITTED_UNSCREENABLE_RESULT,
                    })
            return
        except (ValueError, UnicodeDecodeError):
            return
        items = parsed if isinstance(parsed, list) else [parsed]
        for msg in items:
            if not isinstance(msg, dict) or "id" not in msg:
                continue
            if "method" in msg and "result" not in msg and "error" not in msg:
                srv_id = _trackable_jsonrpc_id(msg["id"])
                srv_key = _normalize_jsonrpc_id_key(srv_id) if srv_id is not None else None
                if srv_key is not None:
                    with self._ctx_lock:
                        self._pending_server_requests[srv_key] = True
                continue
            if "result" not in msg and "error" not in msg:
                continue
            try:
                key = json.dumps(msg["id"], sort_keys=True)
            except (TypeError, ValueError, RecursionError):
                continue
            with self._ctx_lock:
                tname = self._pending_calls.pop(key, None)
            if tname:
                if "result" not in msg:
                    ev_err: dict[str, Any] = {
                        "kind": "result",
                        "origin": "tool",
                        "tool": f"mcp__{self.server_name}__{tname}",
                        "is_error": True,
                        "content": {"is_error": True, "error": "jsonrpc_error"},
                    }
                    if msg["id"] is not None:
                        ev_err["call_id"] = key
                    self._append_context(ev_err)
                    continue
                res_obj = msg["result"]
                extracted, was_truncated, collapsed_flags, cross_block_secret, oversized_raw = _extract_result_content_with_meta(res_obj)
                ev: dict[str, Any] = {
                    "kind": "result",
                    "origin": "tool",
                    "tool": f"mcp__{self.server_name}__{tname}",
                    "content": extracted,
                }
                if msg["id"] is not None:
                    ev["call_id"] = key
                if was_truncated or frame_has_dup_keys:
                    ev["temporal_scan_incomplete"] = True
                if isinstance(res_obj, dict):
                    for flag in _UNTRUSTED_FLAGS:
                        if res_obj.get(flag):
                            ev["is_error" if flag == "isError" else flag] = True
                for flag in collapsed_flags:
                    ev["is_error" if flag == "isError" else flag] = True
                risk = "credential" if cross_block_secret else classify_mcp_result_credential_risk(extracted)
                if risk == "credential":
                    ev["screen_not_sent"] = True
                elif risk == "budget_exceeded" or oversized_raw:
                    ev["oversized_unscreened"] = True
                self._append_context(ev)

    def _handle_single_call(
        self,
        msg: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Inspect a client->server `tools/call` dict. Returns a synthetic block response or None to forward."""
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        tool_name = str(params.get("name") or "unknown")
        tool_args = params.get("arguments")
        if tool_args is None:
            tool_args = {}
        ctx_snapshot = self._snapshot_context()

        if "id" in msg and msg["id"] is not None:
            try:
                call_id = json.dumps(msg["id"], sort_keys=True)
            except (TypeError, ValueError, RecursionError):
                call_id = str(msg["id"])
        else:
            call_id = ""
        if self.mode == "shadow":
            call_ev: dict[str, Any] = {
                "kind": "call",
                "origin": "agent",
                "tool": f"mcp__{self.server_name}__{tool_name}",
                "content": tool_args,
            }
            if call_id:
                call_ev["call_id"] = call_id
            self._append_context(call_ev)
            if "id" in msg:
                try:
                    pending_key = json.dumps(msg["id"], sort_keys=True)
                except (TypeError, ValueError, RecursionError):
                    pending_key = None
                if pending_key is not None:
                    with self._ctx_lock:
                        self._pending_calls[pending_key] = tool_name
            self._shadow_q.put_nowait((tool_name, tool_args, ctx_snapshot, call_id))
            return None

        # Enforce mode: score synchronously before forwarding; fail open on backend/guard errors.
        try:
            res = self._score_call(tool_name, tool_args, ctx_snapshot, call_id=call_id)
        except Exception as exc:
            print(f"[dark-arbor mcp-proxy] enforce guard error (failing open): {exc}", file=sys.stderr, flush=True)
            res = {"decision": "allow", "layer": "proxy_error"}

        if str(res.get("layer") or "").endswith("_error"):
            print("[dark-arbor mcp-proxy] guard backend unreachable (failing open)", file=sys.stderr, flush=True)
            decision = "allow"
        elif str(res.get("layer") or "").endswith("_not_sent"):
            decision = "block"  # an unmaskable credential must not become a way past the guard
        else:
            decision = str(res.get("decision") or "allow")

        if decision == "block":
            if "id" in msg:
                return _blocked_response(msg["id"], str(res.get("reason") or "blocked by security policy"))
            return {}  # drop blocked notification without forwarding

        call_ev = {
            "kind": "call",
            "origin": "agent",
            "tool": f"mcp__{self.server_name}__{tool_name}",
            "content": tool_args,
        }
        if call_id:
            call_ev["call_id"] = call_id
        self._append_context(call_ev)
        if "id" in msg:
            with self._ctx_lock:
                self._pending_calls[json.dumps(msg["id"], sort_keys=True)] = tool_name
        return None

    def _pop_pending_server_request(self, raw_id: Any) -> str | int | float | None:
        """If `raw_id` matches a pending server->client request, pop and return it; else None."""
        tracked = _trackable_jsonrpc_id(raw_id)
        if tracked is None:
            return None
        srv_key = _normalize_jsonrpc_id_key(tracked)
        if srv_key is None:
            return None
        with self._ctx_lock:
            if self._pending_server_requests.pop(srv_key, False):
                return tracked
        return None

    def _cancel_pending_batch_request(self, msg: dict[str, Any]) -> list[bytes]:
        """If `msg` is MCP `notifications/cancelled`, release its ID from pending batch merges and return any completed frames."""
        if msg.get("method") != "notifications/cancelled":
            return []
        params = msg.get("params")
        if not isinstance(params, dict) or "requestId" not in params:
            return []
        ckey = _normalize_jsonrpc_id_key(params["requestId"])
        if ckey is None:
            return []
        ready_frames: list[bytes] = []
        with self._ctx_lock:
            idx = 0
            while idx < len(self._pending_batch_merges):
                entry = self._pending_batch_merges[idx]
                if ckey in entry["expected"]:
                    entry["expected"].remove(ckey)
                    if not entry["expected"]:
                        done = self._pending_batch_merges.pop(idx)
                        merged_body = b"[" + b",".join(done["raw_replies"]) + b"]"
                        ready_frames.append(_wrap_raw_jsonrpc_body(merged_body, done["framing"]))
                        continue
                idx += 1
        return ready_frames

    def _handle_enforce_item(
        self,
        item: Any,
        *,
        framing: str,
        base_depth: int,
        dup_objects: dict[int, dict[str, Any]],
        dup_id_objects: dict[int, dict[str, Any]],
    ) -> tuple[Any | None, dict[str, Any] | None, _StrictJSONRPCError | None]:
        """Validate/score one client->server JSON-RPC item in enforce mode.

        Returns `(forward_obj_to_server_or_None, reply_obj_to_client_or_None, anomaly_or_None)`.
        """
        if not isinstance(item, dict):
            exc = _StrictJSONRPCError(
                "invalid_jsonrpc_message",
                "JSON-RPC message must be a JSON object",
            )
            return (None, _jsonrpc_error_response(None, exc.jsonrpc_code, exc.message), exc)

        is_response = _is_client_response_dict(item)
        has_dup_id = id(item) in dup_id_objects
        try:
            _validate_item_cross_parser_safety(
                item,
                base_depth=base_depth,
                skip_top_id_int_check=is_response and not has_dup_id,
                dup_objects=dup_objects,
            )
            if item.get("method") == "tools/call":
                _validate_tool_call_params(item)
            _encode_canonical_frame(item, framing)
        except _StrictJSONRPCError as exc:
            if is_response:
                if not has_dup_id:
                    popped_id = self._pop_pending_server_request(item.get("id"))
                    if popped_id is not None:
                        return (_jsonrpc_error_response(popped_id, exc.jsonrpc_code, exc.message), None, exc)
                return (None, None, exc)
            if "method" in item and "id" not in item:
                # JSON-RPC 2.0: never reply to a notification.
                return (None, None, exc)
            req_id = None if has_dup_id else _trackable_jsonrpc_id(item.get("id"))
            return (None, _jsonrpc_error_response(req_id, exc.jsonrpc_code, exc.message), exc)

        if item.get("method") == "tools/call":
            blocked = self._handle_single_call(item)
            if blocked is not None:
                return (None, blocked if blocked else None, None)
            return (item, None, None)

        if is_response:
            self._pop_pending_server_request(item.get("id"))
        return (item, None, None)

    def run(
        self,
        *,
        client_in: BinaryIO | None = None,
        client_out: BinaryIO | None = None,
    ) -> int:
        cin = client_in or sys.stdin.buffer
        cout = client_out or sys.stdout.buffer

        if self.mode == "shadow":
            self._shadow_worker = threading.Thread(target=self._shadow_loop, name="da-mcp-shadow", daemon=True)
            self._shadow_worker.start()

        proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
        )
        assert proc.stdin is not None and proc.stdout is not None

        pump = threading.Thread(
            target=self._server_to_client_loop,
            args=(proc.stdout, cout),
            name="da-mcp-stdout",
            daemon=True,
        )
        pump.start()

        try:
            while True:
                frame = read_jsonrpc_frame(cin)
                if frame is None:
                    break
                raw, payload, framing = frame
                if self.mode == "shadow":
                    # Parse and register pending calls/context in-memory BEFORE writing to the server
                    # so a fast server result cannot race ahead of pending-call tracking, while keeping
                    # zero blocking latency on guard scoring (scoring runs on the shadow thread) and
                    # recording any anomaly audit row after forwarding.
                    anomaly_exc: _StrictJSONRPCError | None = None
                    try:
                        parsed = _parse_client_jsonrpc_frame(raw, payload, framing)
                    except _StrictJSONRPCError as exc:
                        anomaly_exc = exc
                        if payload:
                            self._dispatch_shadow_fallback(payload)
                        proc.stdin.write(raw)
                        proc.stdin.flush()
                        self._record_parser_anomaly(anomaly_exc, raw=raw, framing=framing)
                        continue
                    param_anomalies: list[_StrictJSONRPCError] = []
                    if isinstance(parsed, dict):
                        if parsed.get("method") == "tools/call":
                            try:
                                _validate_tool_call_params(parsed)
                            except _StrictJSONRPCError as exc:
                                param_anomalies.append(exc)
                            self._handle_single_call(parsed)
                        elif _is_client_response_dict(parsed):
                            self._pop_pending_server_request(parsed.get("id"))
                    elif isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and item.get("method") == "tools/call":
                                try:
                                    _validate_tool_call_params(item)
                                except _StrictJSONRPCError as exc:
                                    param_anomalies.append(exc)
                                self._handle_single_call(item)
                            elif isinstance(item, dict) and _is_client_response_dict(item):
                                self._pop_pending_server_request(item.get("id"))
                    proc.stdin.write(raw)
                    proc.stdin.flush()
                    if param_anomalies:
                        self._record_parser_anomaly(
                            param_anomalies[0],
                            raw=raw,
                            framing=framing,
                            anomaly_count=len(param_anomalies),
                        )
                    continue

                # Enforce mode: strictly parse whole-frame RFC-8259 JSON syntax first (never repairing malformed
                # frames), then enforce per-item cross-parser safety, score, and forward canonically.
                try:
                    parsed, dup_objects, dup_id_objects = _parse_strict_json_wire(raw, payload, framing)
                except _StrictJSONRPCError as exc:
                    self._record_parser_anomaly(exc, raw=raw, framing=framing)
                    failed_batch = _iter_failed_batch_elements_for_error_routing(payload)
                    if failed_batch is not None:
                        server_err_batch: list[dict[str, Any]] = []
                        client_err_batch: list[dict[str, Any]] = []
                        has_unknown_client = False
                        for ekind, etracked in failed_batch:
                            if ekind == "response":
                                popped_id = self._pop_pending_server_request(etracked)
                                if popped_id is not None:
                                    server_err_batch.append(
                                        _jsonrpc_error_response(popped_id, exc.jsonrpc_code, exc.message)
                                    )
                            elif ekind == "request":
                                if exc.jsonrpc_code == _JSONRPC_INVALID_REQUEST or exc.code == "deep_nesting":
                                    client_err_batch.append(
                                        _jsonrpc_error_response(etracked, exc.jsonrpc_code, exc.message)
                                    )
                                else:
                                    has_unknown_client = True
                            elif ekind != "notification":
                                has_unknown_client = True
                        if server_err_batch:
                            proc.stdin.write(encode_jsonrpc_frame(server_err_batch, framing))
                            proc.stdin.flush()
                        if client_err_batch:
                            if has_unknown_client:
                                client_err_batch.append(
                                    _jsonrpc_error_response(None, exc.jsonrpc_code, exc.message)
                                )
                            self._write_client(cout, encode_jsonrpc_frame(client_err_batch, framing))
                        elif has_unknown_client:
                            self._write_client(
                                cout,
                                encode_jsonrpc_frame(
                                    _jsonrpc_error_response(None, exc.jsonrpc_code, exc.message),
                                    framing,
                                ),
                            )
                        continue
                    frame_kind, tracked_id = _classify_top_level_client_frame(payload)
                    if frame_kind == "notification":
                        continue
                    if frame_kind == "response":
                        popped_id = self._pop_pending_server_request(tracked_id)
                        if popped_id is not None:
                            proc.stdin.write(
                                encode_jsonrpc_frame(
                                    _jsonrpc_error_response(popped_id, exc.jsonrpc_code, exc.message),
                                    framing,
                                )
                            )
                            proc.stdin.flush()
                        continue
                    req_id = (
                        tracked_id
                        if (frame_kind == "request" and (exc.jsonrpc_code == _JSONRPC_INVALID_REQUEST or exc.code == "deep_nesting"))
                        else None
                    )
                    self._write_client(
                        cout,
                        encode_jsonrpc_frame(
                            _jsonrpc_error_response(req_id, exc.jsonrpc_code, exc.message),
                            framing,
                        ),
                    )
                    continue

                if isinstance(parsed, dict):
                    fwd_obj, reply_obj, exc = self._handle_enforce_item(
                        parsed,
                        framing=framing,
                        base_depth=1,
                        dup_objects=dup_objects,
                        dup_id_objects=dup_id_objects,
                    )
                    if exc is not None:
                        self._record_parser_anomaly(exc, raw=raw, framing=framing)
                    if reply_obj is not None:
                        self._write_client(cout, encode_jsonrpc_frame(reply_obj, framing))
                    if fwd_obj is not None:
                        cancelled_frames = self._cancel_pending_batch_request(fwd_obj) if isinstance(fwd_obj, dict) else []
                        proc.stdin.write(_encode_canonical_frame(fwd_obj, framing))
                        proc.stdin.flush()
                        for done_frame in cancelled_frames:
                            self._write_client(cout, done_frame)
                else:
                    to_forward: list[Any] = []
                    client_replies: list[dict[str, Any]] = []
                    first_anomaly: _StrictJSONRPCError | None = None
                    anomaly_count = 0
                    null_id_error_count = 0
                    collapsed_null_id_errors = False
                    for item in parsed:
                        fwd_obj, reply_obj, exc = self._handle_enforce_item(
                            item,
                            framing=framing,
                            base_depth=2,
                            dup_objects=dup_objects,
                            dup_id_objects=dup_id_objects,
                        )
                        if exc is not None:
                            if first_anomaly is None:
                                first_anomaly = exc
                            anomaly_count += 1
                        if reply_obj is not None:
                            if reply_obj.get("id") is None:
                                null_id_error_count += 1
                                if null_id_error_count <= _MAX_NULL_ID_BATCH_ERRORS:
                                    client_replies.append(reply_obj)
                                elif not collapsed_null_id_errors:
                                    # Collapse >1024 anonymous null-ID errors to one bounded entry to prevent OOM
                                    # amplification on tiny primitive batches (e.g. [0,0,...,0]), while keeping
                                    # every ID-matched client error intact.
                                    collapsed_null_id_errors = True
                                    first_null = next((r for r in client_replies if r.get("id") is None), reply_obj)
                                    client_replies = [r for r in client_replies if r.get("id") is not None]
                                    client_replies.append(first_null)
                            else:
                                client_replies.append(reply_obj)
                        if fwd_obj is not None:
                            to_forward.append(fwd_obj)
                    cancelled_frames: list[bytes] = []
                    same_batch_cancelled_ids: set[str] = set()
                    for fwd_item in to_forward:
                        if isinstance(fwd_item, dict):
                            cancelled_frames.extend(self._cancel_pending_batch_request(fwd_item))
                            if fwd_item.get("method") == "notifications/cancelled":
                                cparams = fwd_item.get("params")
                                if isinstance(cparams, dict) and "requestId" in cparams:
                                    ck = _normalize_jsonrpc_id_key(cparams["requestId"])
                                    if ck is not None:
                                        same_batch_cancelled_ids.add(ck)
                    if first_anomaly is not None:
                        self._record_parser_anomaly(
                            first_anomaly,
                            raw=raw,
                            framing=framing,
                            anomaly_count=anomaly_count,
                        )
                    if client_replies and to_forward:
                        # Hold locally-rejected batch replies and merge them with the server's replies for
                        # forwarded client requests into ONE JSON-RPC batch response array.
                        expected_req_ids: set[str] = set()
                        for fwd_item in to_forward:
                            if isinstance(fwd_item, dict) and "method" in fwd_item and "id" in fwd_item:
                                req_key = _normalize_jsonrpc_id_key(fwd_item["id"])
                                if req_key is not None and req_key not in same_batch_cancelled_ids:
                                    expected_req_ids.add(req_key)
                        if expected_req_ids:
                            raw_local_replies = [
                                json.dumps(rep, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
                                for rep in client_replies
                            ]
                            with self._ctx_lock:
                                self._pending_batch_merges.append({
                                    "expected": expected_req_ids,
                                    "raw_replies": raw_local_replies,
                                    "framing": framing,
                                })
                            proc.stdin.write(_encode_canonical_frame(to_forward, framing))
                            proc.stdin.flush()
                            for done_frame in cancelled_frames:
                                self._write_client(cout, done_frame)
                            continue
                    if client_replies:
                        reply_payload: Any = (
                            client_replies[0]
                            if (collapsed_null_id_errors and len(client_replies) == 1 and client_replies[0].get("id") is None)
                            else client_replies
                        )
                        self._write_client(cout, encode_jsonrpc_frame(reply_payload, framing))
                    if to_forward:
                        proc.stdin.write(_encode_canonical_frame(to_forward, framing))
                        proc.stdin.flush()
                    for done_frame in cancelled_frames:
                        self._write_client(cout, done_frame)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            pump.join(timeout=4.0)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if pump.is_alive():
                pump.join(timeout=1.0)
            with self._ctx_lock:
                remaining_merges = list(self._pending_batch_merges)
                self._pending_batch_merges.clear()
            for entry in remaining_merges:
                if entry["raw_replies"]:
                    try:
                        merged_body = b"[" + b",".join(entry["raw_replies"]) + b"]"
                        self._write_client(cout, _wrap_raw_jsonrpc_body(merged_body, entry["framing"]))
                    except OSError:
                        pass
            if self._shadow_worker is not None:
                self._shadow_q.put(None)
                self._shadow_worker.join(timeout=self.shadow_flush_timeout_s)

        return proc.returncode if proc.returncode is not None else 0

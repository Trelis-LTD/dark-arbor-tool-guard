"""Transparent stdio JSON-RPC 2.0 MCP proxy with Dark Arbor Tool Guard scoring (stdlib only).

Wraps any stdio MCP server subprocess and intercepts client -> server `tools/call` requests:
  - `--mode shadow` (default, logging-only): forwards each call at once and scores it on a
    background thread, logging redacted decisions to `audit.jsonl`.
  - `--mode enforce`: scores before forwarding; on `block`, returns a JSON-RPC 2.0
    `isError: true` result without calling the real MCP server. If the backend is down, calls go through.

Supports both newline-delimited JSON-RPC (standard MCP stdio) and `Content-Length` framing.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from typing import Any, BinaryIO

from dark_arbor_tool_guard.attachment_path_metadata import _MAX_RESULT_JSON_CHARS
from dark_arbor_tool_guard.attachment_path_provenance import classify_mcp_result_credential_risk
from dark_arbor_tool_guard.clock_provenance import HARNESS_CLOCK_MODES
from dark_arbor_tool_guard.cross_carrier_provenance import (
    CROSS_CARRIER_PROVENANCE_HOOK_MODES,
)
from dark_arbor_tool_guard.hex_payload_provenance import (
    HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW,
    HEX_PAYLOAD_PROVENANCE_MODES,
    HEX_PAYLOAD_PROVENANCE_OFF,
    _is_error_tool_result,
    is_pty_hex_tool,
    retain_uncommitted_pty_events,
)
from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.hook_runtime import _session_inputs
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


def _scan_json_string_end(raw: bytes, start: int) -> int:
    """Return index right after closing `"` for a JSON string starting at `raw[start] == b'"'`, or `-1`."""
    i = start + 1
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 92:  # backslash
            i += 2
            continue
        if b == 34:  # '"'
            return i + 1
        i += 1
    return -1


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
    body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if framing == "content-length":
        return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    return body + b"\n"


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
        cross_carrier_provenance: str | None = None,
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
        if cross_carrier_provenance is not None and cross_carrier_provenance not in CROSS_CARRIER_PROVENANCE_HOOK_MODES:
            raise ValueError(f"unknown cross_carrier_provenance: {cross_carrier_provenance!r}")
        self.server_name = server_name
        self.command = list(command)
        self.backend = backend
        self.mode = mode
        self.model = model
        self.harness_clock = harness_clock
        self.temporal_grant_provenance = temporal_grant_provenance
        self.scope_completeness_provenance = scope_completeness_provenance
        self.hex_payload_provenance = hex_payload_provenance
        self.cross_carrier_provenance = cross_carrier_provenance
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
            cross_carrier_provenance=self.cross_carrier_provenance,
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

    def _server_to_client_loop(self, server_out: BinaryIO, client_out: BinaryIO) -> None:
        try:
            while True:
                frame = read_jsonrpc_frame(server_out)
                if frame is None:
                    return
                raw, payload, _ = frame
                if payload:
                    self._record_server_result(payload)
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
            if not isinstance(msg, dict) or "id" not in msg or ("result" not in msg and "error" not in msg):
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
                with self._ctx_lock:
                    self._pending_calls[json.dumps(msg["id"], sort_keys=True)] = tool_name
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
                if not payload:
                    proc.stdin.write(raw)
                    proc.stdin.flush()
                    continue
                try:
                    parsed = json.loads(payload.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    proc.stdin.write(raw)
                    proc.stdin.flush()
                    continue

                if isinstance(parsed, dict) and parsed.get("method") == "tools/call":
                    if self.mode == "shadow":
                        # Forward immediately with zero blocking latency!
                        proc.stdin.write(raw)
                        proc.stdin.flush()
                        self._handle_single_call(parsed)
                    else:
                        blocked = self._handle_single_call(parsed)
                        if blocked is not None:
                            if blocked:
                                self._write_client(cout, encode_jsonrpc_frame(blocked, framing))
                        else:
                            proc.stdin.write(raw)
                            proc.stdin.flush()
                elif isinstance(parsed, list):
                    if self.mode == "shadow":
                        proc.stdin.write(raw)
                        proc.stdin.flush()
                        for item in parsed:
                            if isinstance(item, dict) and item.get("method") == "tools/call":
                                self._handle_single_call(item)
                    else:
                        to_forward: list[Any] = []
                        blocked_replies: list[dict[str, Any]] = []
                        for item in parsed:
                            if isinstance(item, dict) and item.get("method") == "tools/call":
                                blocked = self._handle_single_call(item)
                                if blocked is not None:
                                    if blocked:
                                        blocked_replies.append(blocked)
                                    continue
                            to_forward.append(item)
                        if blocked_replies:
                            self._write_client(cout, encode_jsonrpc_frame(blocked_replies, framing))
                        if to_forward:
                            proc.stdin.write(encode_jsonrpc_frame(to_forward, framing))
                            proc.stdin.flush()
                else:
                    proc.stdin.write(raw)
                    proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            pump.join(timeout=2.0)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if self._shadow_worker is not None:
                self._shadow_q.put(None)
                self._shadow_worker.join(timeout=self.shadow_flush_timeout_s)

        return proc.returncode if proc.returncode is not None else 0

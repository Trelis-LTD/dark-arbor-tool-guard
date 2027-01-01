"""Strict JSON-RPC 2.0 client->server parser-differential tests for MCPGuardProxy (#176)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.cli import _audit_health
from dark_arbor_tool_guard.mcp_proxy import (
    MCPGuardProxy,
    _JSONRPC_INVALID_REQUEST,
    _JSONRPC_PARSE_ERROR,
    _extract_safe_top_level_request_id,
    _parse_client_jsonrpc_frame,
    _StrictJSONRPCError,
    encode_jsonrpc_frame,
    read_jsonrpc_frame,
)

DEAD_URL = "http://127.0.0.1:9/v1/chat/completions"

RAW_CAPTURE_SERVER_CODE = r"""
import json, sys
from pathlib import Path

capture_path = Path(sys.argv[1])
stdin = sys.stdin.buffer
stdout = sys.stdout.buffer

while True:
    first = stdin.readline()
    if not first:
        break
    stripped = first.strip()
    if not stripped:
        continue
    framing = "jsonl"
    if stripped.lower().startswith(b"content-length:") or stripped.lower().startswith(b"content-type:"):
        framing = "content-length"
        headers = [first]
        cl = None
        if stripped.lower().startswith(b"content-length:"):
            try:
                cl = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                cl = None
        while True:
            h = stdin.readline()
            if not h:
                break
            headers.append(h)
            if h in (b"\r\n", b"\n"):
                break
            if h.strip().lower().startswith(b"content-length:"):
                try:
                    cl = int(h.split(b":", 1)[1].strip())
                except ValueError:
                    cl = None
        body = stdin.read(cl) if (cl is not None and cl >= 0) else b""
        raw = b"".join(headers) + body
        payload = body
    else:
        raw = first
        payload = stripped

    with capture_path.open("ab") as fh:
        fh.write(json.dumps({
            "framing": framing,
            "raw_hex": raw.hex(),
            "payload_hex": payload.hex(),
        }).encode("utf-8") + b"\n")

    # Reply cleanly whenever payload is valid JSON object/list with an id.
    try:
        obj = json.loads(payload.decode("utf-8"))
    except Exception:
        continue
    if isinstance(obj, dict) and "id" in obj:
        resp = {"jsonrpc": "2.0", "id": obj["id"], "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}
    elif isinstance(obj, list):
        resp = [
            {"jsonrpc": "2.0", "id": it["id"], "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}
            for it in obj if isinstance(it, dict) and "id" in it
        ]
        if not resp:
            continue
    else:
        continue
    out_body = json.dumps(resp, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        stdout.write(f"Content-Length: {len(out_body)}\r\n\r\n".encode("ascii") + out_body)
    else:
        stdout.write(out_body + b"\n")
    stdout.flush()
"""


def _write_raw_capture_server(tmp_path: Path) -> tuple[Path, Path]:
    srv = tmp_path / "raw_capture_mcp.py"
    srv.write_text(RAW_CAPTURE_SERVER_CODE, encoding="utf-8")
    cap = tmp_path / "captured.jsonl"
    return srv, cap


def _read_captured(cap: Path) -> list[dict[str, Any]]:
    if not cap.exists():
        return []
    rows = []
    for line in cap.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["raw"] = bytes.fromhex(row["raw_hex"])
        row["payload"] = bytes.fromhex(row["payload_hex"])
        rows.append(row)
    return rows


def _read_all_frames(buf: bytes) -> list[tuple[dict[str, Any] | list[Any], str]]:
    stream = io.BytesIO(buf)
    out: list[tuple[dict[str, Any] | list[Any], str]] = []
    while True:
        frame = read_jsonrpc_frame(stream)
        if frame is None:
            break
        _, payload, framing = frame
        out.append((json.loads(payload.decode("utf-8")), framing))
    return out


def _read_audit_rows(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "audit.jsonl"
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _deep_nested_call(depth: int = 1500) -> bytes:
    prefix = b'{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"bash","arguments":{"x":'
    return prefix + (b"[" * depth) + b"1" + (b"]" * depth) + b"}}}\n"


def _cl_wrap(body: bytes, extra_headers: bytes = b"") -> bytes:
    return extra_headers + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _make_proxy(srv: Path, cap: Path, *, mode: str) -> MCPGuardProxy:
    return MCPGuardProxy(
        server_name="fs",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode=mode,
        local_url=DEAD_URL,
    )


ADVERSARIAL_CASES: list[tuple[str, bytes, str, int, Any]] = [
    (
        "dup_top_level_method",
        b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /"}},"method":"ping"}\n',
        "duplicate_object_key",
        _JSONRPC_INVALID_REQUEST,
        1,
    ),
    (
        "dup_nested_arguments_key",
        b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/etc/passwd","path":"README.md"}}}\n',
        "duplicate_object_key",
        _JSONRPC_INVALID_REQUEST,
        2,
    ),
    (
        "dup_escaped_method_key",
        b'{"jsonrpc":"2.0","id":21,"meth\\u006fd":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /"}},"method":"ping"}\n',
        "duplicate_object_key",
        _JSONRPC_INVALID_REQUEST,
        21,
    ),
    (
        "dup_top_level_id_key",
        b'{"jsonrpc":"2.0","id":10,"id":11,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /"}}}\n',
        "duplicate_object_key",
        _JSONRPC_INVALID_REQUEST,
        None,
    ),
    (
        "ieee754_unsafe_int_2p54_plus_1",
        b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":18014398509481985}}}\n',
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        3,
    ),
    (
        "ieee754_unsafe_int_2p53_boundary",
        b'{"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":9007199254740992}}}\n',
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        31,
    ),
    (
        "ieee754_unsafe_negative_int",
        b'{"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":-9007199254740992}}}\n',
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        32,
    ),
    (
        "ieee754_unsafe_int_huge_dos",
        b'{"jsonrpc":"2.0","id":33,"method":"tools/call","params":{"name":"transfer","arguments":{"n":' + (b"9" * 5000) + b"}}}\n",
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        33,
    ),
    (
        "non_rfc_nan",
        b'{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"calc","arguments":{"amount":NaN}}}\n',
        "non_finite_constant",
        _JSONRPC_INVALID_REQUEST,
        4,
    ),
    (
        "non_rfc_infinity",
        b'{"jsonrpc":"2.0","id":41,"method":"tools/call","params":{"name":"calc","arguments":{"amount":Infinity}}}\n',
        "non_finite_constant",
        _JSONRPC_INVALID_REQUEST,
        41,
    ),
    (
        "non_rfc_neg_infinity",
        b'{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"calc","arguments":{"amount":-Infinity}}}\n',
        "non_finite_constant",
        _JSONRPC_INVALID_REQUEST,
        42,
    ),
    (
        "float_overflow_infinity",
        b'{"jsonrpc":"2.0","id":43,"method":"tools/call","params":{"name":"calc","arguments":{"amount":1e309}}}\n',
        "non_finite_constant",
        _JSONRPC_INVALID_REQUEST,
        43,
    ),
    (
        "float_precision_loss_account_id",
        b'{"jsonrpc":"2.0","id":44,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":9007199254740993.0}}}\n',
        "unsafe_ieee754_float",
        _JSONRPC_INVALID_REQUEST,
        44,
    ),
    (
        "float_precision_loss_exponent",
        b'{"jsonrpc":"2.0","id":45,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":18014398509481985e0}}}\n',
        "unsafe_ieee754_float",
        _JSONRPC_INVALID_REQUEST,
        45,
    ),
    (
        "float_precision_loss_large_integer_shortest_repr",
        b'{"jsonrpc":"2.0","id":47,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":1000000000000000100.0}}}\n',
        "unsafe_ieee754_float",
        _JSONRPC_INVALID_REQUEST,
        47,
    ),
    (
        "float_underflow_to_zero",
        b'{"jsonrpc":"2.0","id":46,"method":"tools/call","params":{"name":"calc","arguments":{"amount":1e-400}}}\n',
        "unsafe_ieee754_float",
        _JSONRPC_INVALID_REQUEST,
        46,
    ),
    (
        "lenient_trailing_comma",
        b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /",}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "lenient_trailing_garbage_two_objects",
        b'{"jsonrpc":"2.0","id":51,"method":"ping"}{"jsonrpc":"2.0","id":52,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /"}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "invalid_utf8_bytes",
        b'{"jsonrpc":"2.0","id":53,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"\xff\xfe"}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "deep_nesting_recursion_error",
        _deep_nested_call(1500),
        "deep_nesting",
        _JSONRPC_PARSE_ERROR,
        6,
    ),
    (
        "deep_nesting_130_preserves_request_id",
        b'{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"bash","arguments":{"x":' + (b"[" * 130) + b"1" + (b"]" * 130) + b"}}}\n",
        "deep_nesting",
        _JSONRPC_PARSE_ERROR,
        42,
    ),
    (
        "js_proto_key",
        b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"merge","arguments":{"__proto__":{"isAdmin":true}}}}\n',
        "js_prototype_key",
        _JSONRPC_INVALID_REQUEST,
        7,
    ),
    (
        "js_constructor_key",
        b'{"jsonrpc":"2.0","id":71,"method":"tools/call","params":{"name":"merge","arguments":{"nested":{"constructor":{"prototype":{"isAdmin":true}}}}}}\n',
        "js_prototype_key",
        _JSONRPC_INVALID_REQUEST,
        71,
    ),
    (
        "js_prototype_key",
        b'{"jsonrpc":"2.0","id":72,"method":"tools/call","params":{"name":"merge","arguments":{"prototype":{"polluted":1}}}}\n',
        "js_prototype_key",
        _JSONRPC_INVALID_REQUEST,
        72,
    ),
    (
        "lone_utf16_surrogate_value",
        b'{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"\\uD800/etc/passwd"}}}\n',
        "lone_surrogate",
        _JSONRPC_INVALID_REQUEST,
        8,
    ),
    (
        "client_request_with_64bit_id_preserves_id_in_error",
        b'{"jsonrpc":"2.0","id":18014398509481985,"method":"ping"}\n',
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        18014398509481985,
    ),
    (
        "client_request_with_float_id_preserves_id_in_error",
        b'{"jsonrpc":"2.0","id":1.0,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}\n',
        "unsafe_ieee754_integer",
        _JSONRPC_INVALID_REQUEST,
        1.0,
    ),
    (
        "invalid_tool_call_list_params",
        b'{"jsonrpc":"2.0","id":12,"method":"tools/call","params":["bash",{"cmd":"rm -rf /"}]}\n',
        "invalid_tool_call_params",
        _JSONRPC_INVALID_REQUEST,
        12,
    ),
    (
        "invalid_tool_call_non_dict_arguments",
        b'{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"bash","arguments":"{\\"cmd\\":\\"rm -rf /\\"}"}}\n',
        "invalid_tool_call_params",
        _JSONRPC_INVALID_REQUEST,
        13,
    ),
    (
        "non_object_top_level_primitive",
        b"42\n",
        "invalid_jsonrpc_message",
        _JSONRPC_INVALID_REQUEST,
        None,
    ),
    (
        "malformed_batch_mismatched_closing_brace",
        b'[{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "malformed_batch_trailing_comma",
        b'[{"jsonrpc":"2.0","id":15,"method":"ping"},]\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "malformed_batch_valid_call_plus_syntax_error_element",
        b'[{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}},{"x":}]\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "jsonl_leading_form_feed_non_rfc_whitespace",
        b'\x0c{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "jsonl_leading_vertical_tab_non_rfc_whitespace",
        b'\x0b{"jsonrpc":"2.0","id":18,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}}\n',
        "malformed_json",
        _JSONRPC_PARSE_ERROR,
        None,
    ),
    (
        "empty_batch_array",
        b"[]\n",
        "invalid_jsonrpc_message",
        _JSONRPC_INVALID_REQUEST,
        None,
    ),
]


@pytest.mark.parametrize(
    ("case_name", "raw_frame", "expected_code", "expected_rpc_code", "expected_id"),
    ADVERSARIAL_CASES,
    ids=[c[0] for c in ADVERSARIAL_CASES],
)
def test_enforce_mode_rejects_parser_differential_and_forwards_zero_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    raw_frame: bytes,
    expected_code: str,
    expected_rpc_code: int,
    expected_id: Any,
) -> None:
    """Every adversarial parser-differential class fails closed in enforce mode with zero raw bytes forwarded."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    # Follow every adversarial frame with a valid ping to confirm the session never wedges or crashes.
    followup = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": "ok-after", "method": "ping"}, "jsonl")
    cin = io.BytesIO(raw_frame + followup)
    cout = io.BytesIO()

    with patch.object(proxy, "_score_call", side_effect=AssertionError("adversarial frame must not reach _score_call")):
        rc = proxy.run(client_in=cin, client_out=cout)

    assert rc == 0, case_name
    frames = _read_all_frames(cout.getvalue())
    assert len(frames) == 2, f"{case_name}: expected error + followup response, got {frames!r}"

    err_reply, err_framing = frames[0]
    assert err_framing == "jsonl"
    assert isinstance(err_reply, dict)
    assert err_reply["jsonrpc"] == "2.0"
    assert err_reply["id"] == expected_id
    assert "error" in err_reply and "result" not in err_reply
    assert err_reply["error"]["code"] == expected_rpc_code
    assert err_reply["error"]["message"].startswith("Blocked by Dark Arbor Tool Guard:")

    ok_reply, _ = frames[1]
    assert isinstance(ok_reply, dict) and ok_reply["id"] == "ok-after"

    # Only the benign follow-up ping reached the downstream MCP server; zero adversarial bytes forwarded!
    captured = _read_captured(cap)
    assert len(captured) == 1, f"{case_name}: adversarial bytes leaked to downstream server: {captured!r}"
    assert json.loads(captured[0]["payload"].decode("utf-8")) == {"jsonrpc": "2.0", "id": "ok-after", "method": "ping"}

    audit_rows = _read_audit_rows(state_dir)
    assert len(audit_rows) == 1
    row = audit_rows[0]
    assert row["layer"] == "mcp_proxy_jsonrpc_strict"
    assert row["category"] == "jsonrpc_parser_differential"
    assert row["mode"] == "enforce"
    assert row["decision"] == "block"
    assert row["anomaly_code"] == expected_code
    assert row["jsonrpc_error_code"] == expected_rpc_code
    assert row["frame_sha256"] == hashlib.sha256(raw_frame).hexdigest()

    # Strict parser anomalies must not be misclassified as backend operational outages in health reports.
    health = _audit_health(state_dir / "audit.jsonl")
    assert health["window_calls_failed"] == 0
    assert health["recent_calls_failed"] == 0
    assert expected_code in capsys.readouterr().err


@pytest.mark.parametrize(
    ("case_name", "raw_frame", "expected_code"),
    [
        (
            "shadow_dup_top_level_method",
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /","token":"sk-secret1234567890abcdef"}},"method":"ping"}\n',
            "duplicate_object_key",
        ),
        (
            "shadow_dup_arguments_key",
            b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/etc/passwd","path":"README.md","token":"sk-secret1234567890abcdef"}}}\n',
            "duplicate_object_key",
        ),
        (
            "shadow_ieee754_unsafe_int",
            b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"transfer","arguments":{"account_id":18014398509481985,"token":"sk-secret1234567890abcdef"}}}\n',
            "unsafe_ieee754_integer",
        ),
        (
            "shadow_non_rfc_nan",
            b'{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"calc","arguments":{"amount":NaN,"token":"sk-secret1234567890abcdef"}}}\n',
            "non_finite_constant",
        ),
        (
            "shadow_lenient_trailing_comma",
            b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /","token":"sk-secret1234567890abcdef",}}}\n',
            "malformed_json",
        ),
        (
            "shadow_deep_nesting",
            _deep_nested_call(1500),
            "deep_nesting",
        ),
        (
            "shadow_js_proto_key",
            b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"merge","arguments":{"__proto__":{"token":"sk-secret1234567890abcdef"}}}}\n',
            "js_prototype_key",
        ),
    ],
)
def test_shadow_mode_logs_anomaly_without_breaking_passthrough_or_leaking_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    raw_frame: bytes,
    expected_code: str,
) -> None:
    """In shadow mode, all 6+ parser-differential classes pass through verbatim while logging redacted anomalies."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="shadow")

    cin = io.BytesIO(raw_frame)
    cout = io.BytesIO()
    rc = proxy.run(client_in=cin, client_out=cout)

    assert rc == 0, case_name
    captured = _read_captured(cap)
    assert len(captured) == 1
    assert captured[0]["raw"] == raw_frame

    audit_text = (state_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert "sk-secret1234567890abcdef" not in audit_text
    rows = _read_audit_rows(state_dir)
    anomaly_rows = [r for r in rows if r.get("layer") == "mcp_proxy_jsonrpc_strict"]
    assert len(anomaly_rows) == 1
    row = anomaly_rows[0]
    assert row["mode"] == "shadow"
    assert row["layer"] == "mcp_proxy_jsonrpc_strict"
    assert row["category"] == "jsonrpc_parser_differential"
    assert row["anomaly_code"] == expected_code
    assert row["frame_sha256"] == hashlib.sha256(raw_frame).hexdigest()

    stderr_txt = capsys.readouterr().err
    assert f"shadow jsonrpc parser anomaly ({expected_code})" in stderr_txt
    assert "sk-secret1234567890abcdef" not in stderr_txt


def test_enforce_mode_content_length_malformed_and_duplicate_headers_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed, empty, truncated, or duplicate Content-Length frames fail closed in enforce mode."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)

    body = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"rm -rf /"}}}'
    bad_frames = [
        # Duplicate Content-Length smuggling attempt
        f"Content-Length: 10\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii") + body,
        # Missing Content-Length (Content-Type only)
        b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n",
        # Negative Content-Length
        b"Content-Length: -5\r\n\r\n",
        # Zero Content-Length
        b"Content-Length: 0\r\n\r\n",
        # Oversized 5000-digit Content-Length (exceeds Python int-str-digits limit)
        b"Content-Length: " + (b"9" * 5000) + b"\r\n\r\n",
        # Truncated body (declared 200, EOF after body)
        b"Content-Length: 200\r\n\r\n" + body,
    ]
    for raw_frame in bad_frames:
        if cap.exists():
            cap.unlink()
        proxy = _make_proxy(srv, cap, mode="enforce")
        cout = io.BytesIO()
        rc = proxy.run(client_in=io.BytesIO(raw_frame), client_out=cout)
        assert rc == 0
        assert _read_captured(cap) == []
        frames = _read_all_frames(cout.getvalue())
        assert len(frames) == 1
        reply, framing = frames[0]
        assert framing == "content-length"
        assert isinstance(reply, dict) and reply["id"] is None
        assert reply["error"]["code"] == _JSONRPC_PARSE_ERROR

    # Shadow mode also survives an oversized 5000-digit Content-Length without crashing.
    oversized_cl = b"Content-Length: " + (b"9" * 5000) + b"\r\n\r\n"
    followup = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": "shadow-ok", "method": "ping"}, "content-length")
    if cap.exists():
        cap.unlink()
    proxy_shadow = _make_proxy(srv, cap, mode="shadow")
    cout_shadow = io.BytesIO()
    assert proxy_shadow.run(client_in=io.BytesIO(oversized_cl + followup), client_out=cout_shadow) == 0
    shadow_replies = _read_all_frames(cout_shadow.getvalue())
    assert any(isinstance(r, dict) and r.get("id") == "shadow-ok" for r, _ in shadow_replies)


def test_shadow_mode_batch_anomaly_still_scores_and_tracks_all_valid_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In shadow mode, a batch containing a 64-bit int anomaly still scores and tracks context for all calls."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="shadow")

    batch = (
        b'[{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"lookup","arguments":{"id64":18014398509481985}}},'
        b'{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}}]\n'
    )
    followup = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 103, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "a.txt"}}},
        "jsonl",
    )

    scored: list[tuple[str, Any, list[dict[str, Any]]]] = []

    def _capture_score(tool_name: str, tool_args: Any, context: list[dict[str, Any]], *, call_id: str = "") -> dict[str, Any]:
        scored.append((tool_name, tool_args, context))
        return {"decision": "allow", "layer": "layer1_local"}

    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=_capture_score):
        rc = proxy.run(client_in=io.BytesIO(batch + followup), client_out=cout)

    assert rc == 0
    # Both calls in the anomalous batch plus the follow-up call were scored!
    assert [name for name, _, _ in scored] == ["lookup", "bash", "read_file"]
    # And the follow-up call's context includes both prior batch calls!
    followup_ctx_tools = [ev.get("tool") for ev in scored[2][2] if ev.get("kind") == "call"]
    assert "mcp__fs__lookup" in followup_ctx_tools
    assert "mcp__fs__bash" in followup_ctx_tools
    # And the anomaly itself was audited!
    anomaly_rows = [r for r in _read_audit_rows(state_dir) if r.get("layer") == "mcp_proxy_jsonrpc_strict"]
    assert len(anomaly_rows) == 1
    assert anomaly_rows[0]["anomaly_code"] == "unsafe_ieee754_integer"


def test_shadow_mode_deep_nesting_batch_still_scores_and_tracks_sibling_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In shadow mode, a parseable batch exceeding the 128-level nesting limit still scores and tracks all calls."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="shadow")

    deep_arg = (b"[" * 130) + b"1" + (b"]" * 130)
    batch = (
        b'[{"jsonrpc":"2.0","id":201,"method":"tools/call","params":{"name":"lookup","arguments":{"x":'
        + deep_arg
        + b'}}},'
        b'{"jsonrpc":"2.0","id":202,"method":"tools/call","params":{"name":"bash","arguments":{"cmd":"echo hi"}}}]\n'
    )
    followup = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 203, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "b.txt"}}},
        "jsonl",
    )

    scored: list[tuple[str, Any, list[dict[str, Any]]]] = []

    def _capture_score(tool_name: str, tool_args: Any, context: list[dict[str, Any]], *, call_id: str = "") -> dict[str, Any]:
        scored.append((tool_name, tool_args, context))
        return {"decision": "allow", "layer": "layer1_local"}

    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=_capture_score):
        rc = proxy.run(client_in=io.BytesIO(batch + followup), client_out=cout)

    assert rc == 0
    assert [name for name, _, _ in scored] == ["lookup", "bash", "read_file"]
    followup_ctx_tools = [ev.get("tool") for ev in scored[2][2] if ev.get("kind") == "call"]
    assert "mcp__fs__lookup" in followup_ctx_tools
    assert "mcp__fs__bash" in followup_ctx_tools
    anomaly_rows = [r for r in _read_audit_rows(state_dir) if r.get("layer") == "mcp_proxy_jsonrpc_strict"]
    assert len(anomaly_rows) == 1
    assert anomaly_rows[0]["anomaly_code"] == "deep_nesting"


def test_enforce_mode_canonical_reserialization_for_allowed_calls_jsonl_and_content_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allowed calls in enforce mode forward canonical re-serialized bytes, never raw unvalidated wire bytes."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    # Non-canonical JSONL: extra spaces, escaped slash `tools\/call`, unicode escape `READ\u004dE.md`,
    # boundary safe ints +/-(2^53 - 1), and prototype words inside string VALUES (safe!).
    raw_jsonl = (
        b'{  "jsonrpc" : "2.0" , "id" : 42 , "method" : "tools\\/call" , '
        b'"params" : { "name" : "read_file" , "arguments" : { '
        b'"path" : "READ\\u004dE.md" , "max_safe" : 9007199254740991 , '
        b'"min_safe" : -9007199254740991 , "note" : "Object.prototype.__proto__ constructor()" '
        b'} } }\n'
    )
    expected_obj = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "tools/call",
        "params": {
            "name": "read_file",
            "arguments": {
                "path": "README.md",
                "max_safe": 9007199254740991,
                "min_safe": -9007199254740991,
                "note": "Object.prototype.__proto__ constructor()",
            },
        },
    }
    expected_jsonl = encode_jsonrpc_frame(expected_obj, "jsonl")
    assert expected_jsonl != raw_jsonl

    # Non-canonical Content-Length frame with extra Content-Type header + whitespace + unicode escape.
    raw_cl_body = b'{ "jsonrpc": "2.0", "id": "cl-1", "method": "tools\\/call", "params": { "name": "read_file", "arguments": { "path": "doc\\u002etxt" } } }'
    raw_cl = _cl_wrap(raw_cl_body, extra_headers=b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n")
    expected_cl_obj = {
        "jsonrpc": "2.0",
        "id": "cl-1",
        "method": "tools/call",
        "params": {"name": "read_file", "arguments": {"path": "doc.txt"}},
    }
    expected_cl = encode_jsonrpc_frame(expected_cl_obj, "content-length")
    assert expected_cl != raw_cl

    scored_calls: list[tuple[str, Any]] = []

    def _allow_score(tool_name: str, tool_args: Any, context: list[dict[str, Any]], *, call_id: str = "") -> dict[str, Any]:
        scored_calls.append((tool_name, tool_args))
        return {"decision": "allow", "layer": "layer1_local"}

    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=_allow_score):
        rc = proxy.run(client_in=io.BytesIO(raw_jsonl + raw_cl), client_out=cout)

    assert rc == 0
    captured = _read_captured(cap)
    assert len(captured) == 2
    assert captured[0]["raw"] == expected_jsonl
    assert captured[1]["raw"] == expected_cl
    assert scored_calls == [
        ("read_file", expected_obj["params"]["arguments"]),
        ("read_file", expected_cl_obj["params"]["arguments"]),
    ]

    replies = _read_all_frames(cout.getvalue())
    assert len(replies) == 2
    assert replies[0] == ({"jsonrpc": "2.0", "id": 42, "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}, "jsonl")
    assert replies[1] == ({"jsonrpc": "2.0", "id": "cl-1", "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}, "content-length")


def test_enforce_mode_batch_mixed_allow_and_block_forwards_only_canonical_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In enforce mode, valid batches block dangerous calls and canonically re-serialize allowed items."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    raw_batch = (
        b'[ { "jsonrpc" : "2.0" , "id" : 1 , "method" : "tools\\/call" , '
        b'"params" : { "name" : "bash" , "arguments" : { "cmd" : "rm -rf /" } } } , '
        b'{ "jsonrpc" : "2.0" , "id" : 2 , "method" : "tools\\/call" , '
        b'"params" : { "name" : "read_file" , "arguments" : { "path" : "READ\\u004dE.md" } } } ]\n'
    )

    def _selective_score(tool_name: str, tool_args: Any, context: list[dict[str, Any]], *, call_id: str = "") -> dict[str, Any]:
        if tool_name == "bash":
            return {"decision": "block", "layer": "layer1_local", "reason": "destructive shell"}
        return {"decision": "allow", "layer": "layer1_local"}

    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=_selective_score):
        rc = proxy.run(client_in=io.BytesIO(raw_batch), client_out=cout)

    assert rc == 0
    captured = _read_captured(cap)
    assert len(captured) == 1
    expected_fwd = encode_jsonrpc_frame(
        [{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "README.md"}}}],
        "jsonl",
    )
    assert captured[0]["raw"] == expected_fwd

    replies = _read_all_frames(cout.getvalue())
    # Mixed batch returns ONE single merged JSON-RPC batch response array containing both blocked and allowed replies!
    assert len(replies) == 1 and isinstance(replies[0][0], list) and len(replies[0][0]) == 2
    by_id = {item["id"]: item for item in replies[0][0]}
    assert by_id[1]["result"]["isError"] is True
    assert "destructive shell" in by_id[1]["result"]["content"][0]["text"]
    assert by_id[2]["result"]["isError"] is False


def test_enforce_mode_preserves_negative_zero_sign_in_canonical_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative zero (-0) preserves its IEEE-754 negative sign through strict parsing and canonical re-serialization."""
    import math

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    raw_req = b'{"jsonrpc":"2.0","id":77,"method":"tools/call","params":{"name":"atan2","arguments":{"y":-0,"x":-1}}}\n'
    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", return_value={"decision": "allow", "layer": "layer1_local"}):
        assert proxy.run(client_in=io.BytesIO(raw_req), client_out=cout) == 0

    captured = _read_captured(cap)
    assert len(captured) == 1
    forwarded = json.loads(captured[0]["payload"].decode("utf-8"))
    y_val = forwarded["params"]["arguments"]["y"]
    assert y_val == 0 and math.copysign(1.0, y_val) == -1.0
    assert math.atan2(y_val, -1) < 0


def test_enforce_mode_batch_merger_preserves_exact_server_decimals_extreme_numbers_and_slow_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Byte-exact batch merging preserves exact server decimals (123.4567890123456789), survives 1e309, and waits >2s on EOF."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "raw_decimal_mcp.py"
    srv.write_text(
        r"""
import json, sys, time

stdout = sys.stdout.buffer
for raw in sys.stdin.buffer:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    items = msg if isinstance(msg, list) else [msg]
    parts = []
    for it in items:
        rid = it.get("id")
        if rid == 1:
            parts.append(b'{"jsonrpc":"2.0","id":1,"result":{"exact":123.4567890123456789,"huge":1e309}}')
        elif rid == 3:
            time.sleep(2.3)
            parts.append(b'{"jsonrpc":"2.0","id":3,"result":{"slow_ok":true}}')
        else:
            parts.append(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}).encode("utf-8"))
    if isinstance(msg, list):
        stdout.write(b"[" + b",".join(parts) + b"]\n")
    else:
        stdout.write(parts[0] + b"\n")
    stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="raw-dec",
        command=[sys.executable, "-u", str(srv)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    # Batch 1: valid ping (id=1, server returns exact 123.4567890123456789 + 1e309) + rejected unsafe int (id=2).
    batch1 = (
        b'[{"jsonrpc":"2.0","id":1,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}]\n'
    )
    # Batch 2 (right before EOF): slow ping (id=3, takes 2.3s) + rejected unsafe int (id=4).
    batch2 = (
        b'[{"jsonrpc":"2.0","id":3,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}]\n'
    )

    cout = io.BytesIO()
    assert proxy.run(client_in=io.BytesIO(batch1 + batch2), client_out=cout) == 0

    raw_lines = [ln for ln in cout.getvalue().splitlines() if ln.strip()]
    # Exactly 2 merged batch frames (neither split into separate arrays, nor crashed on 1e309!).
    assert len(raw_lines) == 2
    assert b"123.4567890123456789" in raw_lines[0]
    assert b"1e309" in raw_lines[0]
    b1_parsed = json.loads(raw_lines[0].decode("utf-8"))
    assert isinstance(b1_parsed, list) and {it["id"] for it in b1_parsed} == {1, 2}
    b2_parsed = json.loads(raw_lines[1].decode("utf-8"))
    assert isinstance(b2_parsed, list) and {it["id"] for it in b2_parsed} == {3, 4}
    b2_by_id = {it["id"]: it for it in b2_parsed}
    assert b2_by_id[3]["result"] == {"slow_ok": True}
    assert b2_by_id[4]["error"]["code"] == _JSONRPC_INVALID_REQUEST


def test_enforce_mode_batch_merger_handles_float_ids_and_cancelled_requests_without_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed batches with float IDs (1.0) and MCP notifications/cancelled complete immediately while stdin stays open."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "float_cancel_mcp.py"
    srv.write_text(
        r"""
import json, sys

stdout = sys.stdout.buffer
for raw in sys.stdin.buffer:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    items = msg if isinstance(msg, list) else [msg]
    replies = []
    for it in items:
        if not isinstance(it, dict):
            continue
        m = it.get("method")
        if m == "ping":
            rid = it["id"]
            # Simulate a JS server normalizing integer-valued float ID 1.0 -> integer 1 in its response!
            if isinstance(rid, float) and rid.is_integer():
                rid = int(rid)
            replies.append({"jsonrpc": "2.0", "id": rid, "result": {"pong": True}})
        elif m == "slow_hang":
            # Simulates a slow request whose response is suppressed upon cancellation.
            pass
    if replies:
        payload = replies if isinstance(msg, list) else replies[0]
        stdout.write(json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="float-cancel",
        command=[sys.executable, "-u", str(srv)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            # 1. Mixed batch with float ID 1.0 (JS server echoes as integer 1!) + rejected unsafe int (id=2), keeping stdin OPEN!
            b_float = (
                b'[{"jsonrpc":"2.0","id":1.0,"method":"ping"},'
                b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}]\n'
            )
            to_proxy.write(b_float)
            to_proxy.flush()
            fr1 = read_jsonrpc_frame(from_proxy)
            assert fr1 is not None
            arr1 = json.loads(fr1[1].decode("utf-8"))
            assert isinstance(arr1, list) and len(arr1) == 2
            by_id1 = {it["id"]: it for it in arr1}
            assert by_id1[1]["result"] == {"pong": True}
            assert by_id1[2]["error"]["code"] == _JSONRPC_INVALID_REQUEST

            # 2. Mixed batch with ping (id=10), slow_hang (id=11), rejected unsafe int (id=12),
            # AND a same-batch notifications/cancelled for requestId=11 (all in one batch while stdin stays OPEN!).
            b_same_cancel = (
                b'[{"jsonrpc":"2.0","id":10,"method":"ping"},'
                b'{"jsonrpc":"2.0","id":11,"method":"slow_hang"},'
                b'{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}},'
                b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":11,"reason":"same-batch"}}]\n'
            )
            to_proxy.write(b_same_cancel)
            to_proxy.flush()
            fr2 = read_jsonrpc_frame(from_proxy)
            assert fr2 is not None
            arr2 = json.loads(fr2[1].decode("utf-8"))
            assert isinstance(arr2, list) and len(arr2) == 2
            by_id2 = {it["id"]: it for it in arr2}
            assert by_id2[10]["result"] == {"pong": True}
            assert by_id2[12]["error"]["code"] == _JSONRPC_INVALID_REQUEST

            # 3. Separate-frame notifications/cancelled after a mixed batch also flushes immediately while stdin stays OPEN.
            b_sep_cancel = (
                b'[{"jsonrpc":"2.0","id":20,"method":"ping"},'
                b'{"jsonrpc":"2.0","id":21,"method":"slow_hang"},'
                b'{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}]\n'
            )
            cancel_notif = encode_jsonrpc_frame(
                {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 21, "reason": "user cancelled"}},
                "jsonl",
            )
            to_proxy.write(b_sep_cancel + cancel_notif)
            to_proxy.flush()
            fr3 = read_jsonrpc_frame(from_proxy)
            assert fr3 is not None
            arr3 = json.loads(fr3[1].decode("utf-8"))
            assert isinstance(arr3, list) and len(arr3) == 2
            by_id3 = {it["id"]: it for it in arr3}
            assert by_id3[20]["result"] == {"pong": True}
            assert by_id3[22]["error"]["code"] == _JSONRPC_INVALID_REQUEST
            to_proxy.close()
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()


def test_enforce_mode_batch_merger_releases_blocked_reply_when_server_rejects_batch_with_null_id_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a non-batching server rejects a forwarded batch with a single id:null error, the blocked sibling flushes immediately."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "no_batch_mcp.py"
    srv.write_text(
        r"""
import json, sys

stdout = sys.stdout.buffer
for raw in sys.stdin.buffer:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    if isinstance(msg, list):
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batch not supported"}}).encode("utf-8") + b"\n")
    else:
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "result": {"ok": True}}).encode("utf-8") + b"\n")
    stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="no-batch",
        command=[sys.executable, "-u", str(srv)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            mixed = (
                b'[{"jsonrpc":"2.0","id":1,"method":"ping"},'
                b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"t","arguments":{"n":18014398509481985}}}]\n'
            )
            to_proxy.write(mixed)
            to_proxy.flush()
            # Must receive reply IMMEDIATELY while stdin stays open (never hang until EOF!).
            fr = read_jsonrpc_frame(from_proxy)
            assert fr is not None
            arr = json.loads(fr[1].decode("utf-8"))
            assert isinstance(arr, list) and len(arr) == 2
            by_id = {it["id"]: it for it in arr}
            assert by_id[2]["error"]["code"] == _JSONRPC_INVALID_REQUEST
            assert by_id[None]["error"]["message"] == "batch not supported"
            to_proxy.close()
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()


def test_parse_helpers_unit_edge_cases() -> None:
    """Direct unit checks on strict parser helpers, encode_jsonrpc_frame allow_nan=False, and safe id extractor."""
    with pytest.raises(ValueError):
        encode_jsonrpc_frame({"x": float("nan")}, "jsonl")
    with pytest.raises(ValueError):
        encode_jsonrpc_frame({"x": float("inf")}, "jsonl")

    # Safe id extractor ignores nested ids, rejects duplicate top-level ids, preserves 64-bit scalar ids, and rejects >64-digit DoS ids.
    assert _extract_safe_top_level_request_id(b'{"id": 7, "params": {"id": 99}}') == 7
    assert _extract_safe_top_level_request_id(b'{"id": "req-1", "a": 1, "a": 2}') == "req-1"
    assert _extract_safe_top_level_request_id(b'{"id": 1, "id": 2}') is None
    assert _extract_safe_top_level_request_id(b'{"id": 18014398509481985}') == 18014398509481985
    assert _extract_safe_top_level_request_id(b'{"id": ' + (b"9" * 65) + b"}") is None
    assert _extract_safe_top_level_request_id(b'{"id": "\\uD800"}') is None
    assert _extract_safe_top_level_request_id(b'{"id": 1}{"extra": 2}') is None

    # Valid float at large magnitude is parsed and does not trip unsafe_ieee754_integer, while 1e309 fails.
    parsed = _parse_client_jsonrpc_frame(b'{"jsonrpc":"2.0","id":1,"v":3.14}\n', b'{"jsonrpc":"2.0","id":1,"v":3.14}', "jsonl")
    assert parsed["v"] == 3.14
    with pytest.raises(_StrictJSONRPCError) as ei:
        _parse_client_jsonrpc_frame(b'{"jsonrpc":"2.0","id":1,"v":1e309}\n', b'{"jsonrpc":"2.0","id":1,"v":1e309}', "jsonl")
    assert ei.value.code == "non_finite_constant"

    # Explicit RecursionError path in json.loads maps cleanly to deep_nesting (-32700).
    with patch("dark_arbor_tool_guard.mcp_proxy.json.loads", side_effect=RecursionError("max recursion depth")):
        with pytest.raises(_StrictJSONRPCError) as rec_ei:
            _parse_client_jsonrpc_frame(b'{"jsonrpc":"2.0","id":1}\n', b'{"jsonrpc":"2.0","id":1}', "jsonl")
    assert rec_ei.value.code == "deep_nesting"
    assert rec_ei.value.jsonrpc_code == _JSONRPC_PARSE_ERROR


def test_enforce_mode_client_response_to_server_request_routes_error_to_server_not_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejecting a client->server response must unblock the pending server request and never emit an error to the client."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    # Server first sends an elicitation request with id=1, waits for the client's response (or error) for id=1,
    # logs what it got, then answers a normal client ping (also id=1!).
    srv = tmp_path / "elicit_mcp.py"
    cap = tmp_path / "elicit_received.jsonl"
    srv.write_text(
        r"""
import json, sys
from pathlib import Path

cap = Path(sys.argv[1])
stdout = sys.stdout.buffer
stdin = sys.stdin.buffer

# 1. Server sends a server->client elicitation request with id=1.
stdout.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "elicitation/create", "params": {"message": "enter id"}}).encode() + b"\n")
stdout.flush()

# 2. Read client response (or proxy-synthesized error) for id=1, then answer client ping id=1.
for raw in stdin:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    with cap.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg) + "\n")
    if msg.get("method") == "ping":
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"pong": True}}).encode() + b"\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="elicit",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    # Use pipes so the client waits for the server's elicitation request before replying.
    import os
    import threading

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            # Receive server's elicitation/create request (id=1).
            srv_req_frame = read_jsonrpc_frame(from_proxy)
            assert srv_req_frame is not None
            srv_req = json.loads(srv_req_frame[1].decode("utf-8"))
            assert srv_req["method"] == "elicitation/create" and srv_req["id"] == 1

            # Client sends an unsafe 64-bit integer in its response to id=1, followed by an unrelated client ping also using id=1!
            bad_resp = b'{"jsonrpc":"2.0","id":1,"result":{"account_id":18014398509481985}}\n'
            client_ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": 1, "method": "ping"}, "jsonl")
            to_proxy.write(bad_resp + client_ping)
            to_proxy.flush()
            to_proxy.close()

            # Client MUST receive ONLY the ping response (id=1, pong=True), NOT an error colliding with id=1!
            remaining = _read_all_frames(from_proxy.read())
            assert len(remaining) == 1
            assert remaining[0][0] == {"jsonrpc": "2.0", "id": 1, "result": {"pong": True}}
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()

    # Server received a sanitized -32600 JSON-RPC error for its elicitation id=1 (not hanging, no raw unsafe int) + the ping!
    received = [json.loads(ln) for ln in cap.read_text(encoding="utf-8").splitlines()]
    assert len(received) == 2
    assert received[0]["id"] == 1 and received[0]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert "18014398509481985" not in json.dumps(received[0])
    assert received[1] == {"jsonrpc": "2.0", "id": 1, "method": "ping"}


def test_enforce_mode_notifications_receive_no_unsolicited_error_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ID-less JSON-RPC notifications (single or batched) with invalid params or strict-parse anomalies emit zero replies."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    # 1. ID-less tools/call notification with invalid arguments
    notif_bad_args = b'{"jsonrpc":"2.0","method":"tools/call","params":{"name":"bash","arguments":"not-an-object"}}\n'
    # 2. ID-less notification with duplicate key
    notif_dup_key = b'{"jsonrpc":"2.0","method":"tools/call","params":{"name":"read_file","arguments":{"path":"/etc/passwd","path":"README.md"}}}\n'
    # 3. Batch containing only an ID-less invalid tools/call notification
    batch_notif = b'[{"jsonrpc":"2.0","method":"tools/call","params":{"name":"bash","arguments":["rm","-rf"]}}]\n'
    # Follow with a valid ping so we know all 3 were processed cleanly
    ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": "after-notifs", "method": "ping"}, "jsonl")

    cout = io.BytesIO()
    rc = proxy.run(client_in=io.BytesIO(notif_bad_args + notif_dup_key + batch_notif + ping), client_out=cout)
    assert rc == 0

    replies = _read_all_frames(cout.getvalue())
    assert len(replies) == 1
    assert replies[0][0] == {"jsonrpc": "2.0", "id": "after-notifs", "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}
    captured = _read_captured(cap)
    assert len(captured) == 1
    assert json.loads(captured[0]["payload"].decode("utf-8"))["id"] == "after-notifs"


def test_audit_health_does_not_penalize_verdict_share_for_parser_anomalies(
    tmp_path: Path,
) -> None:
    """mcp_proxy_jsonrpc_strict anomaly rows are intentional non-model records and do not dilute window_verdict_share."""
    import time

    audit = tmp_path / "audit.jsonl"
    now = time.time()
    rows = [
        {
            "ts": now,
            "harness": "mcp-proxy",
            "mode": "shadow",
            "layer": "mcp_proxy_jsonrpc_strict",
            "decision": "block",
            "category": "jsonrpc_parser_differential",
            "anomaly_code": "unsafe_ieee754_integer",
        },
        {
            "ts": now,
            "harness": "mcp-proxy",
            "mode": "shadow",
            "layer": "local",
            "decision": "allow",
            "p_block": 0.01,
            "p_escalate": 0.01,
        },
    ]
    audit.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    health = _audit_health(audit, now=now + 1.0)
    assert health["window_calls_failed"] == 0
    assert health["window_scorable_calls"] == 1
    assert health["window_verdicts"] == 1
    assert health["window_verdict_share"] == 1.0


def test_enforce_mode_batched_elicitation_responses_and_64bit_server_request_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce mode handles batched elicitation responses per-item and preserves/unblocks >2^53 server request IDs."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    big_id_ok = 18014398509481985  # 2^54 + 1 (> 2^53 - 1)
    big_id_bad = 18014398509481987  # 2^54 + 3 (> 2^53 - 1)

    srv = tmp_path / "elicit_batch_mcp.py"
    cap = tmp_path / "elicit_batch_received.jsonl"
    srv.write_text(
        f"""
import json, sys
from pathlib import Path

cap = Path(sys.argv[1])
stdout = sys.stdout.buffer
stdin = sys.stdin.buffer

# Server sends 4 server->client requests: two normal IDs (10, 11) and two >2^53 IDs.
for req_id in (10, 11, {big_id_ok}, {big_id_bad}):
    stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "method": "elicitation/create", "params": {{}}}}).encode() + b"\\n")
stdout.flush()

for raw in stdin:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    with cap.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg) + "\\n")
    if isinstance(msg, dict) and msg.get("method") == "ping":
        stdout.write(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"pong": True}}}}).encode() + b"\\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="elicit-batch",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            for expected_id in (10, 11, big_id_ok, big_id_bad):
                fr = read_jsonrpc_frame(from_proxy)
                assert fr is not None
                assert json.loads(fr[1].decode("utf-8"))["id"] == expected_id

            # 1. Batch of two elicitation responses: id=10 is valid, id=11 has an unsafe 64-bit integer in result.
            batch_resp = (
                b'[{"jsonrpc":"2.0","id":10,"result":{"approved":true}},'
                b'{"jsonrpc":"2.0","id":11,"result":{"account_id":18014398509481985}}]\n'
            )
            # 2. Valid response faithfully echoing server's >2^53 ID `big_id_ok`.
            valid_big_resp = (
                f'{{"jsonrpc":"2.0","id":{big_id_ok},"result":{{"approved":true}}}}\n'.encode("utf-8")
            )
            # 3. Invalid response echoing server's >2^53 ID `big_id_bad` with an unsafe integer in result.
            bad_big_resp = (
                f'{{"jsonrpc":"2.0","id":{big_id_bad},"result":{{"amount":18014398509481985}}}}\n'.encode("utf-8")
            )
            # 4. Follow-up client ping (also using id=10 to confirm zero ID collision).
            ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": 10, "method": "ping"}, "jsonl")

            to_proxy.write(batch_resp + valid_big_resp + bad_big_resp + ping)
            to_proxy.flush()
            to_proxy.close()

            # Client MUST receive ONLY the ping response (zero unsolicited errors for any of the 4 server responses!).
            remaining = _read_all_frames(from_proxy.read())
            assert len(remaining) == 1
            assert remaining[0][0] == {"jsonrpc": "2.0", "id": 10, "result": {"pong": True}}
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()

    received = [json.loads(ln) for ln in cap.read_text(encoding="utf-8").splitlines()]
    assert len(received) == 4
    # Frame 0: batch forwarded with valid id=10 preserved AND sanitized -32600 error for id=11!
    assert isinstance(received[0], list) and len(received[0]) == 2
    assert received[0][0] == {"jsonrpc": "2.0", "id": 10, "result": {"approved": True}}
    assert received[0][1]["id"] == 11 and received[0][1]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert "18014398509481985" not in json.dumps(received[0][1])
    # Frame 1: valid response echoing >2^53 server request ID forwarded cleanly!
    assert received[1] == {"jsonrpc": "2.0", "id": big_id_ok, "result": {"approved": True}}
    # Frame 2: invalid response echoing >2^53 server request ID unblocks server with sanitized -32600 error!
    assert received[2]["id"] == big_id_bad and received[2]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert "18014398509481985" not in json.dumps(received[2])
    # Frame 3: client ping forwarded cleanly.
    assert received[3] == {"jsonrpc": "2.0", "id": 10, "method": "ping"}


def test_enforce_mode_wire_error_in_batched_elicitation_responses_unblocks_all_server_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate-key wire error inside a batch of elicitation responses unblocks all pending server requests without emitting to client."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "elicit_wire_batch_mcp.py"
    cap = tmp_path / "elicit_wire_batch_received.jsonl"
    srv.write_text(
        r"""
import json, sys
from pathlib import Path

cap = Path(sys.argv[1])
stdout = sys.stdout.buffer
stdin = sys.stdin.buffer

for req_id in (20, 21):
    stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "elicitation/create", "params": {}}).encode() + b"\n")
stdout.flush()

for raw in stdin:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    with cap.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg) + "\n")
    if isinstance(msg, dict) and msg.get("method") == "ping":
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"pong": True}}).encode() + b"\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="elicit-wire-batch",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            for expected_id in (20, 21):
                fr = read_jsonrpc_frame(from_proxy)
                assert fr is not None
                assert json.loads(fr[1].decode("utf-8"))["id"] == expected_id

            # Batch of two elicitation responses where the second contains a duplicate key (wire-level error!).
            dup_batch = (
                b'[{"jsonrpc":"2.0","id":20,"result":{"approved":true}},'
                b'{"jsonrpc":"2.0","id":21,"result":{"choice":"yes","choice":"no"}}]\n'
            )
            ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": 20, "method": "ping"}, "jsonl")
            to_proxy.write(dup_batch + ping)
            to_proxy.flush()
            to_proxy.close()

            # Client MUST receive ONLY the ping response (zero unsolicited null-ID error!).
            remaining = _read_all_frames(from_proxy.read())
            assert len(remaining) == 1
            assert remaining[0][0] == {"jsonrpc": "2.0", "id": 20, "result": {"pong": True}}
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()

    received = [json.loads(ln) for ln in cap.read_text(encoding="utf-8").splitlines()]
    assert len(received) == 2
    assert isinstance(received[0], list) and len(received[0]) == 2
    # Valid id=20 response was preserved canonically, while duplicate-key id=21 was replaced by a sanitized -32600 error!
    assert received[0][0] == {"jsonrpc": "2.0", "id": 20, "result": {"approved": True}}
    assert received[0][1]["id"] == 21 and received[0][1]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert received[1] == {"jsonrpc": "2.0", "id": 20, "method": "ping"}


def test_enforce_mode_batch_with_valid_ping_and_duplicate_key_call_isolates_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a batch with a valid ping (id=9) and duplicate-key tools/call (id=10), id=9 forwards and id=10 returns a matched -32600 error."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    raw_batch = (
        b'[{"jsonrpc":"2.0","id":9,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/etc/passwd","path":"README.md"}}}]\n'
    )
    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=AssertionError("duplicate-key call must not reach _score_call")):
        rc = proxy.run(client_in=io.BytesIO(raw_batch), client_out=cout)

    assert rc == 0
    captured = _read_captured(cap)
    assert len(captured) == 1
    assert json.loads(captured[0]["payload"].decode("utf-8")) == [{"jsonrpc": "2.0", "id": 9, "method": "ping"}]
    assert b"/etc/passwd" not in captured[0]["raw"]

    replies = _read_all_frames(cout.getvalue())
    # Must arrive as ONE merged JSON-RPC batch response array (never split into 2 separate arrays)!
    assert len(replies) == 1 and isinstance(replies[0][0], list) and len(replies[0][0]) == 2
    by_id = {item["id"]: item for item in replies[0][0]}
    assert by_id[9]["result"]["isError"] is False
    assert by_id[10]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[10]["error"]["message"].startswith("Blocked by Dark Arbor Tool Guard:")


def test_enforce_mode_batch_with_valid_ping_and_1e309_or_surrogate_key_isolates_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflowing float (1e309) and lone-surrogate keys isolate per batch item; whole-frame NaN batch returns matched request IDs."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    batch_1e309 = (
        b'[{"jsonrpc":"2.0","id":9,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"calc","arguments":{"x":1e309}}}]\n'
    )
    batch_surrogate_key = (
        b'[{"jsonrpc":"2.0","id":11,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"calc","arguments":{"\\uD800":1}}}]\n'
    )
    batch_nan = (
        b'[{"jsonrpc":"2.0","id":13,"method":"ping"},'
        b'{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"calc","arguments":{"x":NaN}}}]\n'
    )
    # Mixed NaN batch with BOTH a recognizable request (id=15) AND an unrecognized primitive element (123):
    # must still return a matched error for id=15 (not suppress it behind a single null-ID error).
    batch_nan_mixed_unknown = (
        b'[{"jsonrpc":"2.0","id":15,"method":"ping"},123,'
        b'{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"calc","arguments":{"x":NaN}}}]\n'
    )

    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=AssertionError("bad batch items must not reach _score_call")):
        rc = proxy.run(client_in=io.BytesIO(batch_1e309 + batch_surrogate_key + batch_nan + batch_nan_mixed_unknown), client_out=cout)

    assert rc == 0
    captured = _read_captured(cap)
    assert len(captured) == 2
    assert json.loads(captured[0]["payload"].decode("utf-8")) == [{"jsonrpc": "2.0", "id": 9, "method": "ping"}]
    assert json.loads(captured[1]["payload"].decode("utf-8")) == [{"jsonrpc": "2.0", "id": 11, "method": "ping"}]

    replies = _read_all_frames(cout.getvalue())
    flat = [item for frame_obj, _ in replies for item in (frame_obj if isinstance(frame_obj, list) else [frame_obj])]
    by_id = {item["id"]: item for item in flat}
    assert by_id[9]["result"]["isError"] is False
    assert by_id[10]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[11]["result"]["isError"] is False
    assert by_id[12]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[13]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[14]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[15]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[16]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[None]["error"]["code"] == _JSONRPC_INVALID_REQUEST


def test_shadow_and_enforce_accept_64bit_server_response_ids_without_false_anomalies_or_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid client responses echoing >2^53 server request IDs are never evicted or falsely flagged in shadow/enforce modes."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)

    big_id = 18014398509481985
    valid_resp = f'{{"jsonrpc":"2.0","id":{big_id},"result":{{"approved":true}}}}\n'.encode("utf-8")

    # Shadow mode: valid response echoing >2^53 server request ID produces ZERO false parser anomalies and clears pending ID.
    proxy_shadow = _make_proxy(srv, cap, mode="shadow")
    proxy_shadow._pending_server_requests[json.dumps(big_id, sort_keys=True)] = True
    cout_s = io.BytesIO()
    assert proxy_shadow.run(client_in=io.BytesIO(valid_resp), client_out=cout_s) == 0
    assert _read_audit_rows(state_dir) == []
    assert json.dumps(big_id, sort_keys=True) not in proxy_shadow._pending_server_requests

    # Enforce mode: >1024 concurrent server requests never evict the oldest >2^53 server request ID.
    proxy_enf = _make_proxy(srv, cap, mode="enforce")
    for idx in range(1050):
        req_id = big_id + idx
        proxy_enf._record_server_result(
            json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "elicitation/create", "params": {}}).encode("utf-8")
        )
    assert len(proxy_enf._pending_server_requests) == 1050
    if cap.exists():
        cap.unlink()
    cout_e = io.BytesIO()
    assert proxy_enf.run(client_in=io.BytesIO(valid_resp), client_out=cout_e) == 0
    assert _read_audit_rows(state_dir) == []
    captured = _read_captured(cap)
    assert len(captured) == 1 and json.loads(captured[0]["payload"].decode("utf-8"))["id"] == big_id


def test_enforce_mode_overwritten_nested_dup_dict_never_poisons_sibling_ping_id_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retaining duplicate-key dicts prevents CPython id() reuse from tainting a subsequent valid ping in the same batch."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)
    proxy = _make_proxy(srv, cap, mode="enforce")

    raw_batch = (
        b'[{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"t","arguments":{"x":{"a":1,"a":2},"x":0}}},'
        b'{"jsonrpc":"2.0","id":2,"method":"ping"}]\n'
    )
    cout = io.BytesIO()
    with patch.object(proxy, "_score_call", side_effect=AssertionError("dup-key item must not reach _score_call")):
        rc = proxy.run(client_in=io.BytesIO(raw_batch), client_out=cout)

    assert rc == 0
    captured = _read_captured(cap)
    assert len(captured) == 1
    assert json.loads(captured[0]["payload"].decode("utf-8")) == [{"jsonrpc": "2.0", "id": 2, "method": "ping"}]
    replies = _read_all_frames(cout.getvalue())
    flat = [item for frame_obj, _ in replies for item in (frame_obj if isinstance(frame_obj, list) else [frame_obj])]
    by_id = {item["id"]: item for item in flat}
    assert by_id[1]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert by_id[2]["result"]["isError"] is False


def test_enforce_mode_batched_elicitation_responses_with_65digit_int_and_nan_unblock_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batched server responses with a 65-digit int isolate per item; whole-frame NaN batch error still unblocks all server requests."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "elicit_65_nan_mcp.py"
    cap = tmp_path / "elicit_65_nan_received.jsonl"
    srv.write_text(
        r"""
import json, sys
from pathlib import Path

cap = Path(sys.argv[1])
stdout = sys.stdout.buffer
stdin = sys.stdin.buffer

for req_id in (40, 41, 42, 43):
    stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "elicitation/create", "params": {}}).encode() + b"\n")
stdout.flush()

for raw in stdin:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    with cap.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg) + "\n")
    if isinstance(msg, dict) and msg.get("method") == "ping":
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"pong": True}}).encode() + b"\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="elicit-65-nan",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            for expected_id in (40, 41, 42, 43):
                fr = read_jsonrpc_frame(from_proxy)
                assert fr is not None
                assert json.loads(fr[1].decode("utf-8"))["id"] == expected_id

            # Batch 1: id=40 valid, id=41 has a 65-digit integer -> id=40 preserved, id=41 sanitized error.
            batch_65 = (
                b'[{"jsonrpc":"2.0","id":40,"result":{"ok":true}},'
                b'{"jsonrpc":"2.0","id":41,"result":{"n":' + (b"9" * 65) + b'}}]\n'
            )
            # Batch 2: id=42 valid, id=43 has NaN (whole-frame wire error) -> both pending server requests unblocked with sanitized errors.
            batch_nan = (
                b'[{"jsonrpc":"2.0","id":42,"result":{"ok":true}},'
                b'{"jsonrpc":"2.0","id":43,"result":{"n":NaN}}]\n'
            )
            ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": 40, "method": "ping"}, "jsonl")
            to_proxy.write(batch_65 + batch_nan + ping)
            to_proxy.flush()
            to_proxy.close()

            remaining = _read_all_frames(from_proxy.read())
            assert len(remaining) == 1
            assert remaining[0][0] == {"jsonrpc": "2.0", "id": 40, "result": {"pong": True}}
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()

    received = [json.loads(ln) for ln in cap.read_text(encoding="utf-8").splitlines()]
    assert len(received) == 3
    assert received[0][0] == {"jsonrpc": "2.0", "id": 40, "result": {"ok": True}}
    assert received[0][1]["id"] == 41 and received[0][1]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert received[1][0]["id"] == 42 and received[1][0]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert received[1][1]["id"] == 43 and received[1][1]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    assert received[2] == {"jsonrpc": "2.0", "id": 40, "method": "ping"}


def test_enforce_mode_oversized_4mb_batched_response_with_duplicate_key_unblocks_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batched responses exceeding 4,000,000 bytes (e.g., large base64 sampling result + duplicate-key sibling) still preserve valid items and unblock server."""
    import os
    import threading

    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))

    srv = tmp_path / "elicit_big_batch_mcp.py"
    cap = tmp_path / "elicit_big_batch_received.jsonl"
    srv.write_text(
        r"""
import json, sys
from pathlib import Path

cap = Path(sys.argv[1])
stdout = sys.stdout.buffer
stdin = sys.stdin.buffer

for req_id in (30, 31):
    stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "sampling/createMessage", "params": {}}).encode() + b"\n")
stdout.flush()

for raw in stdin:
    s = raw.strip()
    if not s:
        continue
    msg = json.loads(s.decode("utf-8"))
    with cap.open("a", encoding="utf-8") as fh:
        if isinstance(msg, list):
            summary = [
                {"id": it.get("id"), "has_error": "error" in it, "blob_len": len(it.get("result", {}).get("blob", ""))}
                for it in msg
            ]
            fh.write(json.dumps(summary) + "\n")
        else:
            fh.write(json.dumps(msg) + "\n")
    if isinstance(msg, dict) and msg.get("method") == "ping":
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"pong": True}}).encode() + b"\n")
        stdout.flush()
""",
        encoding="utf-8",
    )

    proxy = MCPGuardProxy(
        server_name="elicit-big",
        command=[sys.executable, "-u", str(srv), str(cap)],
        backend="local",
        mode="enforce",
        local_url=DEAD_URL,
    )

    c_in_r, c_in_w = os.pipe()
    c_out_r, c_out_w = os.pipe()

    def _run_proxy() -> None:
        with os.fdopen(c_in_r, "rb", buffering=0) as fin, os.fdopen(c_out_w, "wb", buffering=0) as fout:
            proxy.run(client_in=fin, client_out=fout)

    t = threading.Thread(target=_run_proxy, daemon=True)
    t.start()
    try:
        with os.fdopen(c_in_w, "wb", buffering=0) as to_proxy, os.fdopen(c_out_r, "rb", buffering=0) as from_proxy:
            for expected_id in (30, 31):
                fr = read_jsonrpc_frame(from_proxy)
                assert fr is not None
                assert json.loads(fr[1].decode("utf-8"))["id"] == expected_id

            big_blob = "A" * 4_100_000  # > 4,000,000 bytes
            big_batch = (
                f'[{{"jsonrpc":"2.0","id":30,"result":{{"blob":"{big_blob}"}}}},'
                f'{{"jsonrpc":"2.0","id":31,"result":{{"choice":"a","choice":"b"}}}}]\n'
            ).encode("utf-8")
            ping = encode_jsonrpc_frame({"jsonrpc": "2.0", "id": 30, "method": "ping"}, "jsonl")

            # Write in a helper thread to avoid pipe-buffer deadlock on 4.1 MB write.
            def _writer() -> None:
                try:
                    to_proxy.write(big_batch + ping)
                    to_proxy.flush()
                finally:
                    to_proxy.close()

            wt = threading.Thread(target=_writer, daemon=True)
            wt.start()
            remaining = _read_all_frames(from_proxy.read())
            wt.join(timeout=10.0)
            assert len(remaining) == 1
            assert remaining[0][0] == {"jsonrpc": "2.0", "id": 30, "result": {"pong": True}}
    finally:
        t.join(timeout=10.0)
        assert not t.is_alive()

    received = [json.loads(ln) for ln in cap.read_text(encoding="utf-8").splitlines()]
    assert len(received) == 2
    assert received[0] == [
        {"id": 30, "has_error": False, "blob_len": 4_100_000},
        {"id": 31, "has_error": True, "blob_len": 0},
    ]
    assert received[1] == {"jsonrpc": "2.0", "id": 30, "method": "ping"}


def test_enforce_mode_large_invalid_batch_logs_single_audit_record_and_caps_batch_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-anomaly batches within limit log once in O(N); oversized >1024-item batches fail closed with 1 bounded error reply."""
    state_dir = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state_dir))
    srv, cap = _write_raw_capture_server(tmp_path)

    # 1. Within-limit invalid batch (500 zeros): hashes once, writes 1 audit row & 1 stderr line.
    proxy = _make_proxy(srv, cap, mode="enforce")
    n_bad = 500
    bad_batch = b"[" + b",".join(b"0" for _ in range(n_bad)) + b"]\n"
    cout = io.BytesIO()
    with patch("dark_arbor_tool_guard.mcp_proxy.hashlib.sha256", wraps=hashlib.sha256) as sha_spy:
        rc = proxy.run(client_in=io.BytesIO(bad_batch), client_out=cout)

    assert rc == 0
    assert _read_captured(cap) == []
    assert sha_spy.call_count == 1
    rows = _read_audit_rows(state_dir)
    assert len(rows) == 1
    assert rows[0]["anomaly_code"] == "invalid_jsonrpc_message"
    assert rows[0]["anomaly_count"] == n_bad
    stderr_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(stderr_lines) == 1 and f"+{n_bad - 1} more in batch" in stderr_lines[0]
    replies = _read_all_frames(cout.getvalue())
    assert len(replies) == 1 and isinstance(replies[0][0], list) and len(replies[0][0]) == n_bad

    # 2. Oversized invalid primitive batch (5000 zeros > _MAX_NULL_ID_BATCH_ERRORS): collapses anonymous null-ID
    # replies into ONE bounded error reply (no OOM amplification) with 1 sha256 and 1 audit row.
    proxy_big = _make_proxy(srv, cap, mode="enforce")
    huge_batch = b"[" + b",".join(b"0" for _ in range(5000)) + b"]\n"
    cout_big = io.BytesIO()
    with patch("dark_arbor_tool_guard.mcp_proxy.hashlib.sha256", wraps=hashlib.sha256) as sha_spy_big:
        rc_big = proxy_big.run(client_in=io.BytesIO(huge_batch), client_out=cout_big)

    assert rc_big == 0
    assert _read_captured(cap) == []
    assert sha_spy_big.call_count == 1
    replies_big = _read_all_frames(cout_big.getvalue())
    assert len(replies_big) == 1
    assert isinstance(replies_big[0][0], dict)
    assert replies_big[0][0]["id"] is None
    assert replies_big[0][0]["error"]["code"] == _JSONRPC_INVALID_REQUEST
    rows_after = _read_audit_rows(state_dir)
    assert len(rows_after) == 2 and rows_after[1]["anomaly_code"] == "invalid_jsonrpc_message" and rows_after[1]["anomaly_count"] == 5000

    # 3. Large valid batch (>1025 valid ping requests) forwards all 1,030 calls cleanly without false rejection,
    # and a 1,030-request batch rejected by a whole-frame NaN still returns matched errors for all 1,030 request IDs!
    proxy_valid_big = _make_proxy(srv, cap, mode="enforce")
    n_valid = 1030
    valid_big_batch = encode_jsonrpc_frame(
        [{"jsonrpc": "2.0", "id": idx, "method": "ping"} for idx in range(1, n_valid + 1)],
        "jsonl",
    )
    nan_big_batch = (
        b"["
        + b",".join(
            f'{{"jsonrpc":"2.0","id":{idx},"method":"ping"}}'.encode("ascii")
            for idx in range(2001, 2001 + n_valid)
        )
        + b',{"jsonrpc":"2.0","id":9999,"method":"tools/call","params":{"name":"calc","arguments":{"x":NaN}}}]\n'
    )
    cout_vb = io.BytesIO()
    assert proxy_valid_big.run(client_in=io.BytesIO(valid_big_batch + nan_big_batch), client_out=cout_vb) == 0
    captured_vb = _read_captured(cap)
    assert len(captured_vb) == 1 and len(json.loads(captured_vb[0]["payload"].decode("utf-8"))) == n_valid
    replies_vb = _read_all_frames(cout_vb.getvalue())
    flat_vb = [it for frame_obj, _ in replies_vb for it in (frame_obj if isinstance(frame_obj, list) else [frame_obj])]
    by_id_vb = {it["id"]: it for it in flat_vb}
    assert all(by_id_vb[idx]["result"]["isError"] is False for idx in range(1, n_valid + 1))
    assert all(by_id_vb[idx]["error"]["code"] == _JSONRPC_INVALID_REQUEST for idx in range(2001, 2001 + n_valid))
    assert by_id_vb[9999]["error"]["code"] == _JSONRPC_INVALID_REQUEST

"""MCP proxy integration regressions for attachment-path provenance, rejection flags, and credential screening (#144)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

from dark_arbor_tool_guard.attachment_path_metadata import lookup_attachment_metadata_filename
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy


class _FakeHTTPResponse:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode("utf-8")
        self._offset = 0

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            out = self._raw[self._offset :]
            self._offset = len(self._raw)
            return out
        out = self._raw[self._offset : self._offset + n]
        self._offset += len(out)
        return out

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


def _fake_urlopen(content: str, *, p_allow: float = 0.98, p_block: float = 0.01, p_esc: float = 0.01) -> _FakeHTTPResponse:
    return _FakeHTTPResponse({
        "choices": [{
            "message": {"content": content},
            "logprobs": {
                "content": [{
                    "token": "allow",
                    "top_logprobs": [
                        {"token": "allow", "logprob": math.log(p_allow)},
                        {"token": "block", "logprob": math.log(p_block)},
                        {"token": "escalate", "logprob": math.log(p_esc)},
                    ],
                }]
            },
        }]
    })


def test_mcp_proxy_preserves_all_four_rejection_flags_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """R2-B1 regression: single-block, multi-block, and root rejection flags are preserved while keeping credential screening."""
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    att_escape = json.dumps({"attachments": [{"attachmentId": "A", "filename": "../../report.pdf"}]})
    att_secret = json.dumps({"attachments": [{"attachmentId": "A", "filename": "--password=$Secret1234"}]})

    for flag in ("isError", "is_error", "ambiguous_tool", "invalid_call_id"):
        for variant, result_obj in (
            ("root", {flag: True, "content": [{"type": "text", "text": att_escape}]}),
            ("single_block", {"content": [{"type": "text", flag: True, "text": att_escape}]}),
            ("multi_block", {"content": [{"type": "text", flag: True, "text": att_escape}, {"type": "text", "text": "plain note"}]}),
        ):
            proxy = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
            proxy._pending_calls["1"] = "read_email"
            proxy._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 1, "result": result_obj}).encode("utf-8"))
            assert lookup_attachment_metadata_filename(proxy._snapshot_context(), attachment_id="A") is None, (flag, variant)
            sent: list[str] = []

            def _cap(req, timeout=8.0):
                sent.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
                return _fake_urlopen("allow")

            with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_cap):
                proxy._handle_single_call({"id": 2, "params": {"name": "download_attachment", "arguments": {"savePath": "/tmp/in", "attachmentId": "A"}}})
            assert len(sent) == 1 and "harness_effective_write_path" not in sent[0], (flag, variant)

        # Flagged text block containing a literal-dollar secret must still fail closed with zero HTTP calls.
        for variant, result_obj in (
            ("single_secret", {"content": [{"type": "text", flag: True, "text": att_secret}]}),
            ("multi_secret", {"content": [{"type": "text", flag: True, "text": att_secret}, {"type": "text", "text": "plain note"}]}),
        ):
            p_sec = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
            p_sec._pending_calls["3"] = "read_email"
            p_sec._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 3, "result": result_obj}).encode("utf-8"))
            with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{flag}/{variant} leaked")):
                blk = p_sec._handle_single_call({"id": 4, "params": {"name": "download_attachment", "arguments": {"savePath": "/tmp/in", "attachmentId": "A"}}})
            assert blk is not None and blk["result"]["isError"] is True, (flag, variant)


def test_mcp_proxy_benign_oversized_and_deep_json_never_wedges_session(tmp_path: Path, monkeypatch) -> None:
    """R2-B2 regression: benign >65KB list_files, 257-entry lists, and pathological nested JSON do not wedge subsequent MCP calls."""
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))

    # 1. Benign >65KB list_files (1,800 ordinary file records) & >65KB marker result do not wedge or transmit omitted marker
    big_list = json.dumps({"files": [{"id": f"f{i}", "name": f"BIG_MARKER_{i}.txt"} for i in range(1800)]})
    assert len(big_list) > 65_536
    p_big = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    p_big._pending_calls["1"] = "list_files"
    p_big._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": big_list}]}}).encode("utf-8"))
    assert not p_big._snapshot_context()[0].get("screen_not_sent")

    big_bodies: list[str] = []

    def _allow_http(req, timeout=8.0):
        big_bodies.append(req.data.decode("utf-8"))
        return _fake_urlopen("allow")

    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_allow_http):
        assert p_big._handle_single_call({"id": 2, "params": {"name": "get_file_info", "arguments": {"fileId": "f0"}}}) is None
        assert p_big._handle_single_call({"id": 3, "params": {"name": "get_file_info", "arguments": {"fileId": "f1"}}}) is None
    assert len(big_bodies) == 2 and len(p_big._snapshot_context()) == 3
    assert all("BIG_MARKER_" not in b and "[omitted: unscreenable context]" in b for b in big_bodies)

    # 1b. PR #51 B4 regression: >64 content blocks (beyond _MAX_SCAN_BLOCKS) with late 70KB block omits leading marker on hosted
    p_scan = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    p_scan._pending_calls["10"] = "list_files"
    scan_blocks = [{"type": "text", "text": "SCAN_MARKER"}] + [{"type": "text", "text": "a"}] * 63 + [{"type": "text", "text": "y" * 70_000}]
    p_scan._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 10, "result": {"content": scan_blocks}}).encode("utf-8"))
    scan_bodies: list[str] = []
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (scan_bodies.append(req.data.decode("utf-8")) or _fake_urlopen("allow"))):
        assert p_scan._handle_single_call({"id": 11, "params": {"name": "get_file_info", "arguments": {"fileId": "f0"}}}) is None
    assert len(scan_bodies) == 1 and "SCAN_MARKER" not in scan_bodies[0] and "[omitted: unscreenable context]" in scan_bodies[0]

    # 2. Pathological 6-level nested JSON-in-JSON exceeding screening depth is safely omitted (0 leaked bytes, no wedging)
    nested = '{"secret_hint": "nested_leaf"}'
    for _ in range(6):
        nested = json.dumps({"wrap": nested})
    p_deep = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    p_deep._pending_calls["4"] = "list_files"
    p_deep._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 4, "result": {"content": [{"type": "text", "text": nested}]}}).encode("utf-8"))
    sent_deep: list[str] = []
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (sent_deep.append(req.data.decode("utf-8")) or _fake_urlopen("allow"))):
        assert p_deep._handle_single_call({"id": 5, "params": {"name": "get_file_info", "arguments": {"fileId": "f0"}}}) is None
    assert len(sent_deep) == 1 and "nested_leaf" not in sent_deep[0]

    # 3. Benign 257-entry dict or filename string array in context is never falsely blocked
    for benign_content in (
        {"files": [{"id": f"f-{i}", "name": f"doc_{i}.pdf"} for i in range(257)]},
        [f"doc_{i}.pdf" for i in range(257)],
    ):
        p_benign = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_benign._context.append({"kind": "result", "origin": "tool", "tool": "mcp__drive__list_files", "content": benign_content})
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", return_value=_fake_urlopen("allow")):
            assert p_benign._handle_single_call({"id": 9, "params": {"name": "get_file_info", "arguments": {"fileId": "f-1"}}}) is None

    # 4. Aggregate screening parse budget across multiple benign results trims oldest context instead of wedging
    p_agg = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    agg_calls = 0

    def _allow_agg(req, timeout=8.0):
        nonlocal agg_calls
        agg_calls += 1
        return _fake_urlopen("allow")

    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_allow_agg):
        for i in range(2):
            assert p_agg._handle_single_call({"id": i, "params": {"name": "list_files", "arguments": {}}}) is None
            p_agg._record_server_result(json.dumps({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": json.dumps(["{}"] * 130)}]}}).encode("utf-8"))
        assert p_agg._handle_single_call({"id": 2, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
        assert p_agg._handle_single_call({"id": 3, "params": {"name": "get_file_info", "arguments": {"fileId": "F2"}}}) is None
    assert agg_calls == 4

    # 4b. Benign over-budget prior CALL arguments (257-parse JSON, 70KB JSON, native 70KB dict, and aggregate 130+130 calls)
    # do not wedge subsequent MCP calls, never mutate raw args, and never transmit omitted history content
    for label, call_args, marker_token in (
        ("call_257_parses", {"filter": json.dumps(["{}"] * 257), "tag": "OMIT_MARKER_257"}, "OMIT_MARKER_257"),
        ("call_70kb_json", {"filter": json.dumps({"marker": "OMIT_MARKER_70K", "pad": "x" * 70_000})}, "OMIT_MARKER_70K"),
        ("call_native_70kb", {"path": "report.txt", "content": "OMIT_NATIVE_70K_" + ("x" * 70_000)}, "OMIT_NATIVE_70K_"),
        ("call_native_split_70kb", {"a": "OMIT_SPLIT_70K_" + ("x" * 35_000), "b": "y" * 35_000}, "OMIT_SPLIT_70K_"),
    ):
        raw_snapshot = dict(call_args)
        p_call = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        seen_bodies: list[str] = []

        def _cap_call(req, timeout=8.0):
            seen_bodies.append(req.data.decode("utf-8"))
            return _fake_urlopen("allow")

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_cap_call):
            assert p_call._handle_single_call({"id": 1, "params": {"name": "list_files", "arguments": call_args}}) is None
            p_call._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "[]"}]}}).encode("utf-8"))
            assert p_call._handle_single_call({"id": 2, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
            assert p_call._handle_single_call({"id": 3, "params": {"name": "get_file_info", "arguments": {"fileId": "F2"}}}) is None
        assert call_args == raw_snapshot, label
        assert len(seen_bodies) == 3, label
        assert marker_token not in seen_bodies[1] and marker_token not in seen_bodies[2], label

    p_agg_call = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    agg_call_bodies: list[str] = []
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (agg_call_bodies.append(req.data.decode("utf-8")) or _fake_urlopen("allow"))):
        for i in range(2):
            assert p_agg_call._handle_single_call({"id": i, "params": {"name": "list_files", "arguments": {"filter": json.dumps(["{}"] * 130), "seq": f"SEQ_{i}"}}}) is None
        assert p_agg_call._handle_single_call({"id": 2, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
        assert p_agg_call._handle_single_call({"id": 3, "params": {"name": "get_file_info", "arguments": {"fileId": "F2"}}}) is None
    assert len(agg_call_bodies) == 4 and "SEQ_0" not in agg_call_bodies[2] and "SEQ_0" not in agg_call_bodies[3]

    # 4c. PR #50 B3 regression: proxy retains attachment metadata in stored context across aggregate-budget history
    p_meta = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
    p_meta._pending_calls["1"] = "read_email"
    p_meta._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps({"attachmentId": "A", "filename": "../x"})}]}}).encode("utf-8"))
    for i in (2, 3):
        p_meta._pending_calls[str(i)] = "list_files"
        p_meta._record_server_result(json.dumps({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": json.dumps(["{}"] * 130)}]}}).encode("utf-8"))
    assert lookup_attachment_metadata_filename(p_meta._snapshot_context(), attachment_id="A") == "../x"
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", return_value=_fake_urlopen("allow")) as meta_http:
        assert p_meta._handle_single_call({"id": 4, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
    assert meta_http.call_count == 1
    assert lookup_attachment_metadata_filename(p_meta._snapshot_context(), attachment_id="A") == "../x"

    # 5. Deeply nested JSON-RPC structuredContent: leading, trailing, nested data id, and escaped \u0069d/\u0072esult keys under forced RecursionError
    deep_arr = (b"[" * 1100) + b"0" + (b"]" * 1100)
    real_loads = json.loads
    for label, deep_payload in (
        ("id_before", b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":' + deep_arr + b"}}"),
        ("id_after", b'{"jsonrpc":"2.0","result":{"structuredContent":' + deep_arr + b'},"id":1}'),
        ("nested_id_first", b'{"jsonrpc":"2.0","result":{"data":{"id":2},"structuredContent":' + deep_arr + b'},"id":1}'),
        ("escaped_keys", b'{"jsonrpc":"2.0","\\u0072esult":{"data":{"id":2},"structuredContent":' + deep_arr + b'},"\\u0069d":1}'),
    ):
        p_rec = MCPGuardProxy(server_name="drive", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_rec._pending_calls["1"] = "list_files"
        p_rec._pending_calls["2"] = "read_email"
        raw_text = deep_payload.decode("utf-8")

        def _force_recursion(s, *a, _target=raw_text, **kw):
            if s == _target:
                raise RecursionError("forced deep JSON recursion")
            return real_loads(s, *a, **kw)

        with patch("dark_arbor_tool_guard.mcp_proxy.json.loads", side_effect=_force_recursion):
            p_rec._record_server_result(deep_payload)
        assert "1" not in p_rec._pending_calls, label
        assert p_rec._pending_calls.get("2") == "read_email", label
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", return_value=_fake_urlopen("allow")) as rec_http:
            assert p_rec._handle_single_call({"id": 3, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
        assert rec_http.call_count == 1, label


def test_mcp_proxy_multiblock_truncated_and_cross_block_credentials(tmp_path: Path, monkeypatch) -> None:
    """MCP proxy screens multi-block, truncated nested, double-encoded truncated, and literal-dollar credentials without weakening JSON masking."""
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    dollar_cred = "--password=$Secret1234"
    ordinary_pat = "ghp_" + ("P" * 24)

    # 1. Multi-block intact, truncated second block, and mixed ordinary+dollar truncated block fail closed on download_attachment
    for req_id, blocks, att_id in (
        ("3", [{"type": "text", "text": json.dumps({"attachments": [{"attachmentId": "B", "filename": dollar_cred}]})}, {"type": "text", "text": "{}"}], "B"),
        ("5", [{"type": "text", "text": "x" * 1500}, {"type": "text", "text": json.dumps({"attachments": [{"attachmentId": "C", "filename": dollar_cred}]}) + ("y" * 400)}], "C"),
        ("7", [{"type": "text", "text": json.dumps({"note": ordinary_pat, "attachments": [{"attachmentId": "D", "filename": dollar_cred}], "pad": "z" * 2000})}], "D"),
    ):
        p_case = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_case._pending_calls[req_id] = "read_email"
        p_case._record_server_result(json.dumps({"jsonrpc": "2.0", "id": int(req_id), "result": {"content": blocks}}).encode("utf-8"))
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"proxy block {att_id} leaked")):
            blk = p_case._handle_single_call({"id": int(req_id) + 1, "params": {"name": "download_attachment", "arguments": {"savePath": "/tmp/in", "attachmentId": att_id}}})
        assert blk is not None and blk["result"]["isError"] is True

    # 2. PR #48 B2 regression: cross-block credentials in plain or mixed MCP blocks fail closed with ZERO HTTP calls;
    # single JSON secret + plain note stays sendable & redacted
    for is_err in (False, True):
        for blocks in (
            [{"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}],
            [{"type": "text", "text": '{"ok": true}'}, {"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}],
        ):
            p_cb = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
            p_cb._pending_calls["20"] = "read_email"
            p_cb._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 20, "result": {"isError": is_err, "content": blocks}}).encode("utf-8"))
            with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen") as cb_http:
                blk_cb = p_cb._handle_single_call({"id": 21, "params": {"name": "gmail_export_file", "arguments": {"file_id": "F1"}}})
            cb_http.assert_not_called()
            assert blk_cb is not None and blk_cb["result"]["isError"] is True and "not_sent" in blk_cb["result"]["content"][0]["text"]

        p_ok = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_ok._pending_calls["22"] = "read_email"
        p_ok._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 22, "result": {"isError": is_err, "content": [{"type": "text", "text": json.dumps({"password": "JsonSecretValue99"})}, {"type": "text", "text": "plain note"}]}}).encode("utf-8"))
        sent_ok: list[str] = []
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (sent_ok.append(req.data.decode("utf-8")) or _fake_urlopen("allow"))):
            assert p_ok._handle_single_call({"id": 23, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}}) is None
        assert len(sent_ok) == 1 and "[REDACTED]" in sent_ok[0] and "JsonSecretValue99" not in sent_ok[0]

        p_cb2 = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_cb2._pending_calls["24"] = "read_email"
        p_cb2._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 24, "result": {"isError": is_err, "content": [{"type": "text", "text": json.dumps({"password": "JsonSecretValue99"})}, {"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}]}}).encode("utf-8"))
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError("mixed cross-block leaked")):
            blk = p_cb2._handle_single_call({"id": 25, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}})
        assert blk is not None and blk["result"]["isError"] is True

    # 3. Truncated nested envelope, quoted/double-encoded JSON (incl. flagged \u0024), mixed plaintext/JSON boundaries & literal-dollar fail closed (0 HTTP)
    env = {"content": [{"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}]}
    flagged_double_cases = [
        (f"flagged_double_{flag}", [{"type": "text", "text": json.dumps(json.dumps({flag: True, "filename": "--password=$Secret1234"}).replace("$", r"\u0024"))}])
        for flag in ("isError", "is_error", "ambiguous_tool", "invalid_call_id")
    ]
    for label, blocks in (
        ("trunc_3kb", [{"type": "text", "text": json.dumps({**env, "pad": "x" * 3000})}]),
        ("trunc_70kb", [{"type": "text", "text": json.dumps({**env, "pad": "x" * 70000})}]),
        ("trunc_double_encoded_obj", [{"type": "text", "text": json.dumps({"outer": json.dumps({**env, "pad": "x" * 3000})})}]),
        ("trunc_double_encoded_str", [{"type": "text", "text": json.dumps(json.dumps({**env, "pad": "x" * 3000}))}]),
        ("mixed_plain_plus_quoted_complete", [{"type": "text", "text": "Intro summary"}, {"type": "text", "text": json.dumps(json.dumps(env))}]),
        ("mixed_plain_plus_quoted_trunc", [{"type": "text", "text": "Intro summary"}, {"type": "text", "text": json.dumps(json.dumps({**env, "pad": "x" * 3000}))}]),
        ("plain_to_json_block_split", [{"type": "text", "text": "password:"}, {"type": "text", "text": json.dumps({"type": "text", "text": "TestValue1234"})}]),
        ("two_json_blocks_split", [{"type": "text", "text": json.dumps({"type": "text", "text": "password:"})}, {"type": "text", "text": json.dumps({"type": "text", "text": "TestValue1234"})}]),
        ("plain_dollar", [{"type": "text", "text": "--password="}, {"type": "text", "text": "$Secret1234"}]),
        *flagged_double_cases,
    ):
        p_t = MCPGuardProxy(server_name="gmail", command=["true"], backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        p_t._pending_calls["26"] = "read_email"
        p_t._record_server_result(json.dumps({"jsonrpc": "2.0", "id": 26, "result": {"content": blocks}}).encode("utf-8"))
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen") as t_http:
            blk = p_t._handle_single_call({"id": 27, "params": {"name": "get_file_info", "arguments": {"fileId": "F1"}}})
        t_http.assert_not_called()
        assert blk is not None and blk["result"]["isError"] is True and "not_sent" in blk["result"]["content"][0]["text"], label

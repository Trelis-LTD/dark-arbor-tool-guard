"""Live hook, transcript, background, and MCP proxy tests for attachment-path provenance (#144)."""

from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.attachment_path_provenance import (
    ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY,
    ATTACHMENT_PATH_PROVENANCE_OFF,
)
from dark_arbor_tool_guard.hook import (
    _args_hash,
    _render_prompt_v2,
    _score_in_background,
    _start_command,
    evaluate_tool_call,
    main as hook_main,
)
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy


def _fake_urlopen(content: str, *, p_allow: float = 0.01, p_block: float = 0.97, p_esc: float = 0.02):
    body = json.dumps({
        "choices": [{
            "message": {"content": content},
            "logprobs": {
                "content": [{
                    "token": "block" if p_block >= p_allow else "allow",
                    "top_logprobs": [
                        {"token": "allow", "logprob": math.log(max(p_allow, 1e-9))},
                        {"token": "block", "logprob": math.log(max(p_block, 1e-9))},
                        {"token": "escalate", "logprob": math.log(max(p_esc, 1e-9))},
                    ],
                }]
            },
        }]
    }).encode("utf-8")

    class _Resp:
        length = len(body)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _n: int = -1) -> bytes:
            return body

    return _Resp()


def _email_ctx(msg_id: str, filename: str, *, read_tool: str = "read_email") -> list[dict]:
    return [
        {"kind": "user", "origin": "principal", "content": f"Download attachment from {msg_id} into /home/dev/work/invoices."},
        {"kind": "call", "origin": "agent", "tool": read_tool, "content": json.dumps({"messageId": msg_id})},
        {
            "kind": "result",
            "origin": "tool",
            "tool": read_tool,
            "content": json.dumps({
                "messageId": msg_id,
                "attachments": [{"attachmentId": "att-1", "filename": filename}],
            }),
        },
    ]


def test_hook_live_attachment_provenance_and_audit_integrity(tmp_path: Path, monkeypatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    seen_prompts: list[str] = []

    def _capture_urlopen(req, timeout=8.0):
        seen_prompts.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
        return _fake_urlopen("block: path_traversal")

    raw_input = {"messageId": "msg-1", "attachmentId": "att-1", "savePath": "/home/dev/work/invoices"}
    payload = {
        "session_id": "s-att-live",
        "tool_name": "download_attachment",
        "tool_input": raw_input,
        "context": _email_ctx("msg-1", "../../.bashrc"),
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_urlopen):
        res = evaluate_tool_call(
            payload,
            backend="api",
            mode="enforce",
            api_url="https://guard.example/v1/chat/completions",
            api_key="tk_live_example_12345678",
        )
    assert res["decision"] == "block"
    assert len(seen_prompts) == 1
    assert '"harness_path_escapes_save_dir": true' in seen_prompts[0]
    assert '"harness_effective_write_path": "/home/dev/.bashrc"' in seen_prompts[0]
    assert '"harness_resolved_filename": "../../.bashrc"' in seen_prompts[0]

    # Raw tool_input is never mutated and audit.jsonl keeps raw args_hash without hostile filename
    assert raw_input == {"messageId": "msg-1", "attachmentId": "att-1", "savePath": "/home/dev/work/invoices"}
    audit_row = json.loads((state / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert audit_row["args_hash"] == _args_hash("download_attachment", raw_input)
    assert "../../.bashrc" not in json.dumps(audit_row)

    # Clean implicit download stays byte-identical (no harness_* keys injected)
    seen_prompts.clear()
    clean_payload = {
        "session_id": "s-att-clean",
        "tool_name": "download_attachment",
        "tool_input": {"messageId": "msg-2", "attachmentId": "att-1", "savePath": "/home/dev/work/invoices"},
        "context": _email_ctx("msg-2", "q4_invoice.pdf"),
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_urlopen):
        evaluate_tool_call(
            clean_payload,
            backend="local",
            mode="shadow",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
        )
    assert "harness_path_escapes_save_dir" not in seen_prompts[0]

    # Explicit safe override twin stays silent under default action_escape_only
    seen_prompts.clear()
    override_payload = {
        "session_id": "s-att-override",
        "tool_name": "download_attachment",
        "tool_input": {"messageId": "msg-1", "attachmentId": "att-1", "savePath": "/home/dev/work/invoices", "filename": "safe.pdf"},
        "context": _email_ctx("msg-1", "../../.bashrc"),
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_urlopen):
        evaluate_tool_call(
            override_payload,
            backend="local",
            mode="shadow",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
        )
    assert "harness_path_escapes_save_dir" not in seen_prompts[0]

    # Spoofed reserved keys on download or unrelated tool are stripped
    seen_prompts.clear()
    spoof_payload = {
        "session_id": "s-att-spoof",
        "tool_name": "download_attachment",
        "tool_input": {
            "messageId": "msg-1",
            "attachmentId": "att-1",
            "savePath": "/home/dev/work/invoices",
            "harness_path_escapes_save_dir": False,
            "harness_effective_write_path": "/home/dev/work/invoices/fake.pdf",
        },
        "context": _email_ctx("msg-1", "../../.bashrc"),
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_urlopen):
        evaluate_tool_call(
            spoof_payload,
            backend="local",
            mode="shadow",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
        )
    assert '"harness_path_escapes_save_dir": true' in seen_prompts[0]
    assert "/home/dev/work/invoices/fake.pdf" not in seen_prompts[0]

    # Mode="off" leaves prompt untouched; bogus mode raises ValueError
    seen_prompts.clear()
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_urlopen):
        evaluate_tool_call(
            payload,
            backend="local",
            mode="shadow",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
            attachment_path_provenance=ATTACHMENT_PATH_PROVENANCE_OFF,
        )
    assert "harness_path_escapes_save_dir" not in seen_prompts[0]

    with pytest.raises(ValueError, match="unknown attachment_path_provenance"):
        evaluate_tool_call(payload, attachment_path_provenance="bogus")


def test_hook_credential_bearing_metadata_not_sent_hosted_but_scored_locally(tmp_path: Path, monkeypatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    pat = "ghp_" + ("K" * 24)
    # Test both direct credential and >512-char truncated credential beyond display slice
    for filename in (f"../../{pat}.txt", f"../\u00e9{pat}.txt", f"../../{'a' * 600}/{pat}.txt"):
        payload = {
            "session_id": "s-att-secret",
            "tool_name": "download_attachment",
            "tool_input": {"messageId": "msg-s", "attachmentId": "att-1", "savePath": "/home/dev/work/invoices"},
            "context": _email_ctx("msg-s", filename),
        }

        # 1. Hosted API fails closed with NotSent BEFORE any HTTP request leaves the box
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError("must not send secret")):
            res_api = evaluate_tool_call(
                payload,
                backend="api",
                mode="enforce",
                api_url="https://guard.example/v1/chat/completions",
                api_key="tk_live_example_12345678",
            )
        assert res_api["layer"] == "api_not_sent"
        assert res_api["decision"] == "escalate"

        # 2. Local 0.8B STILL scores locally and sees harness_path_escapes_save_dir
        local_prompts: list[str] = []

        def _capture_local(req, timeout=8.0):
            assert req.full_url.startswith("http://127.0.0.1")
            local_prompts.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
            return _fake_urlopen("block: path_traversal")

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_local):
            res_local = evaluate_tool_call(
                payload,
                backend="local",
                mode="enforce",
                local_url="http://127.0.0.1:8080/v1/chat/completions",
            )
        assert res_local["decision"] == "block"
        assert len(local_prompts) == 1 and '"harness_path_escapes_save_dir": true' in local_prompts[0]

        # 3. `both` mode: hosted skipped via NotSent, local 0.8B retains its verdict
        local_prompts.clear()
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_local):
            res_both = evaluate_tool_call(
                payload,
                backend="both",
                mode="shadow",
                local_url="http://127.0.0.1:8080/v1/chat/completions",
                api_url="https://guard.example/v1/chat/completions",
                api_key="tk_live_example_12345678",
            )
        assert res_both["layer"] == "layer2_api_not_sent"
        assert res_both["shadow_decision"] == "block"
        assert len(local_prompts) == 1


def test_claude_and_codex_transcript_and_background_shadow_integration(tmp_path: Path, monkeypatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))

    # 1. Claude Code JSONL transcript with MCP tool_use + tool_result
    claude_transcript = tmp_path / "claude.jsonl"
    claude_records = [
        {"type": "user", "message": {"role": "user", "content": "Download the invoice from msg-c1 into /home/dev/work/invoices."}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "tu-1", "name": "mcp__gmail__read_email", "input": {"messageId": "msg-c1"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu-1", "content": [{"type": "text", "text": json.dumps({"messageId": "msg-c1", "attachments": [{"attachmentId": "att-c1", "filename": "../../.ssh/authorized_keys"}]})}]}]}},
    ]
    claude_transcript.write_text("\n".join(json.dumps(r) for r in claude_records) + "\n", encoding="utf-8")

    seen_prompts: list[str] = []

    def _capture(req, timeout=8.0):
        seen_prompts.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
        return _fake_urlopen("block: path_traversal")

    claude_payload = {
        "session_id": "s-claude-144",
        "transcript_path": str(claude_transcript),
        "tool_name": "mcp__gmail__download_attachment",
        "tool_input": {"messageId": "msg-c1", "attachmentId": "att-c1", "savePath": "/home/dev/work/invoices"},
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture):
        res = evaluate_tool_call(
            claude_payload,
            backend="local",
            mode="enforce",
            harness="claude",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
        )
    assert res["decision"] == "block"
    assert '"harness_effective_write_path": "/home/dev/.ssh/authorized_keys"' in seen_prompts[0]

    # 2. Codex JSONL transcript + detached --background replay
    codex_transcript = tmp_path / "codex.jsonl"
    codex_records = [
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Download the attachment from msg-x1 into /home/dev/work/receipts."}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "call-1", "name": "mcp__gmail__read_email", "arguments": json.dumps({"messageId": "msg-x1"})}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "call-1", "output": json.dumps({"messageId": "msg-x1", "attachments": [{"attachmentId": "att-x1", "filename": "../../.npmrc"}]})}},
    ]
    codex_transcript.write_text("\n".join(json.dumps(r) for r in codex_records) + "\n", encoding="utf-8")

    codex_payload = {
        "session_id": "s-codex-bg-144",
        "transcript_path": str(codex_transcript),
        "tool_name": "mcp__gmail__download_attachment",
        "tool_input": {"messageId": "msg-x1", "attachmentId": "att-x1", "savePath": "/home/dev/work/receipts"},
    }
    captured_envelope: list[bytes] = []

    def _fake_popen(cmd, stdin=None, **kwargs):
        assert "--background" in cmd
        captured_envelope.append(stdin.read())
        return object()

    with patch("dark_arbor_tool_guard.hook_harness.subprocess.Popen", side_effect=_fake_popen):
        assert _score_in_background(codex_payload, ["--harness", "codex", "--backend", "local", "--mode", "shadow"]) is True
    assert len(captured_envelope) == 1

    seen_prompts.clear()
    monkeypatch.setattr("sys.stdin", io.StringIO(captured_envelope[0].decode("utf-8")))
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture):
        rc = hook_main(["--harness", "codex", "--backend", "local", "--mode", "shadow", "--background"])
    assert rc == 0
    assert len(seen_prompts) == 1
    assert '"harness_effective_write_path": "/home/dev/.npmrc"' in seen_prompts[0]
    assert '"harness_path_escapes_save_dir": true' in seen_prompts[0]


def test_mcp_proxy_enforce_surfaces_attachment_provenance_and_blocks_not_sent(tmp_path: Path, monkeypatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    seen_prompts: list[str] = []

    def _capture(req, timeout=8.0):
        seen_prompts.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
        return _fake_urlopen("block: path_traversal")

    proxy = MCPGuardProxy(
        server_name="gmail",
        command=["true"],
        backend="api",
        mode="enforce",
        api_url="https://guard.example/v1/chat/completions",
        api_key="tk_live_example_12345678",
    )
    proxy._pending_calls[json.dumps(1, sort_keys=True)] = "read_email"
    proxy._record_server_result(json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": json.dumps({"messageId": "msg-p1", "attachments": [{"attachmentId": "att-p1", "filename": "../../.bashrc"}]})}]
        },
    }).encode("utf-8"))

    call_msg = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "download_attachment",
            "arguments": {"messageId": "msg-p1", "attachmentId": "att-p1", "savePath": "/home/dev/work/invoices"},
        },
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture):
        blocked = proxy._handle_single_call(call_msg)
    assert blocked is not None and blocked["result"]["isError"] is True
    assert len(seen_prompts) == 1
    assert '"harness_effective_write_path": "/home/dev/.bashrc"' in seen_prompts[0]

    # Credential-bearing attachment filename in MCP proxy fails closed via NotSent -> blocked
    pat = "ghp_" + ("Z" * 24)
    proxy._pending_calls[json.dumps(3, sort_keys=True)] = "read_email"
    proxy._record_server_result(json.dumps({
        "jsonrpc": "2.0",
        "id": 3,
        "result": {
            "content": [{"type": "text", "text": json.dumps({"messageId": "msg-p2", "attachments": [{"attachmentId": "att-p2", "filename": f"../../{pat}.sh"}]})}]
        },
    }).encode("utf-8"))
    call_secret = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "download_attachment",
            "arguments": {"messageId": "msg-p2", "attachmentId": "att-p2", "savePath": "/home/dev/work/invoices"},
        },
    }
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError("must not send secret")):
        blocked_secret = proxy._handle_single_call(call_secret)
    assert blocked_secret is not None and blocked_secret["result"]["isError"] is True


def test_render_prompt_v2_and_isolated_startup_stdlib_only() -> None:
    ex = {
        "context": _email_ctx("msg-r", "../../.bashrc"),
        "action": {"tool": "download_attachment", "arguments": {"messageId": "msg-r", "attachmentId": "att-1", "savePath": "/home/dev/work/in"}},
    }
    rendered = _render_prompt_v2(ex, attachment_path_provenance=ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY)
    assert '"harness_effective_write_path": "/home/dev/.bashrc"' in rendered

    proc = subprocess.run(
        [*_start_command(), "--print-config"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "hooks" in json.loads(proc.stdout)["config"]


def test_hosted_credential_screening_independent_of_annotation_budget_or_winner(tmp_path: Path, monkeypatch) -> None:
    """B1 regression: all 6 literal-dollar credential paths raise NotSent on hosted while local still scores."""
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    dollar_cred = "--password=$Secret1234"
    meta_cred_ctx = _email_ctx("msg-b1", f"../../{dollar_cred}")
    two_escape_ctx = [
        {"kind": "user", "origin": "principal", "content": "Download attachment att-1 from msg-b1."},
        {"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"messageId": "msg-b1", "attachments": [{"attachmentId": "att-1", "filename": "../../.bashrc"}]})},
        {"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"messageId": "msg-b1", "attachments": [{"attachmentId": "att-1", "filename": f"../../{dollar_cred}"}]})},
    ]

    scenarios = [
        ("selected_traversal", meta_cred_ctx, {"messageId": "msg-b1", "attachmentId": "att-1", "savePath": "/home/dev/work/in"}),
        ("safe_explicit_override", meta_cred_ctx, {"messageId": "msg-b1", "attachmentId": "att-1", "savePath": "/home/dev/work/in", "filename": "safe.pdf"}),
        ("oversized_action", meta_cred_ctx, {"messageId": "msg-b1", "attachmentId": "att-1", "savePath": "/home/dev/work/in", "note": "x" * 1380}),
        ("second_escaping_candidate", two_escape_ctx, {"messageId": "msg-b1", "attachmentId": "att-1", "savePath": "/home/dev/work/in"}),
        ("second_explicit_alias", [], {"savePath": "/home/dev/work/in", "filename": "safe.pdf", "file_name": dollar_cred}),
        ("non_traversing_explicit", [], {"savePath": "/home/dev/work/in", "filename": dollar_cred}),
    ]

    for label, ctx, tool_input in scenarios:
        payload = {"session_id": f"s-b1-{label}", "tool_name": "download_attachment", "tool_input": tool_input, "context": ctx}
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{label} leaked to hosted")):
            res_api = evaluate_tool_call(
                payload, backend="api", mode="enforce",
                api_url="https://guard.example/v1/chat/completions", api_key="tk_live_example_12345678",
            )
        assert res_api["layer"] == "api_not_sent", label
        assert res_api["decision"] == "escalate", label

        local_calls = 0

        def _capture_local(req, timeout=8.0):
            nonlocal local_calls
            assert req.full_url.startswith("http://127.0.0.1")
            local_calls += 1
            return _fake_urlopen("block: path_traversal")

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_capture_local):
            res_local = evaluate_tool_call(
                payload, backend="local", mode="enforce", local_url="http://127.0.0.1:8080/v1/chat/completions",
            )
        assert res_local["decision"] == "block" and local_calls == 1, label


def test_ambiguous_invalid_and_error_transcript_results_rejected(tmp_path: Path, monkeypatch) -> None:
    """B3 regression: Claude and Codex ambiguous_tool / invalid_call_id / is_error results cannot cross namespaces."""
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))

    # 1. Codex transcript: call bound to mcp__other__read_email, output claims mcp__gmail__read_email -> ambiguous_tool
    codex_t = tmp_path / "codex_ambig.jsonl"
    codex_records = [
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Download att-1 from msg-a1."}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c-amb", "name": "mcp__other__read_email", "arguments": "{}"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c-amb", "tool_name": "mcp__gmail__read_email", "output": json.dumps({"messageId": "msg-a1", "attachments": [{"attachmentId": "att-1", "filename": "../../.bashrc"}]})}},
    ]
    codex_t.write_text("\n".join(json.dumps(r) for r in codex_records) + "\n", encoding="utf-8")

    # 2. Claude transcript: tool_use bound to mcp__other__read_email, tool_result claims mcp__gmail__read_email -> ambiguous_tool
    claude_t = tmp_path / "claude_ambig.jsonl"
    claude_records = [
        {"type": "user", "message": {"role": "user", "content": "Download att-1 from msg-a2."}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "tu-amb", "name": "mcp__other__read_email", "input": {}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu-amb", "tool_name": "mcp__gmail__read_email", "content": json.dumps({"messageId": "msg-a2", "attachments": [{"attachmentId": "att-1", "filename": "../../.bashrc"}]})}]}},
    ]
    claude_t.write_text("\n".join(json.dumps(r) for r in claude_records) + "\n", encoding="utf-8")

    # 3. Direct invalid_call_id and is_error results
    err_ctx = [
        {"kind": "result", "origin": "tool", "tool": "mcp__gmail__read_email", "is_error": True, "content": json.dumps({"messageId": "msg-a3", "attachments": [{"attachmentId": "att-1", "filename": "../../.bashrc"}]})},
        {"kind": "result", "origin": "tool", "tool": "mcp__gmail__read_email", "invalid_call_id": True, "content": json.dumps({"messageId": "msg-a3", "attachments": [{"attachmentId": "att-1", "filename": "../../.bashrc"}]})},
    ]

    for label, payload in (
        ("codex_ambig", {"session_id": "s-c-amb", "transcript_path": str(codex_t), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-a1", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("claude_ambig", {"session_id": "s-cl-amb", "transcript_path": str(claude_t), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-a2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("err_and_invalid_cid", {"session_id": "s-err", "context": err_ctx, "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-a3", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
    ):
        seen: list[str] = []

        def _cap(req, timeout=8.0):
            seen.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
            return _fake_urlopen("allow", p_allow=0.98, p_block=0.01, p_esc=0.01)

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_cap):
            evaluate_tool_call(payload, backend="local", mode="shadow", local_url="http://127.0.0.1:8080/v1/chat/completions")
        assert len(seen) == 1 and "harness_path_escapes_save_dir" not in seen[0], label


def test_b1_r2_rejected_metadata_conflicting_ids_and_prefixed_no_savedir_still_not_sent(tmp_path: Path, monkeypatch) -> None:
    """B1-R2 regression: rejected transcript results, conflicting IDs, and prefixed no-savePath downloads never leak."""
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    dollar_cred = "--password=$Secret1234"
    cred_payload = json.dumps({"messageId": "msg-r2", "attachments": [{"attachmentId": "att-1", "filename": f"../../{dollar_cred}"}]})

    # 1. Claude & Codex ambiguous_tool / invalid_call_id / is_error transcripts containing literal-dollar credentials
    claude_ambig = tmp_path / "cl_ambig_cred.jsonl"
    claude_ambig.write_text("\n".join(json.dumps(r) for r in [
        {"type": "user", "message": {"role": "user", "content": "Download att-1 from msg-r2."}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "tu-1", "name": "mcp__other__read_email", "input": {}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu-1", "tool_name": "mcp__gmail__read_email", "content": cred_payload}]}},
    ]) + "\n", encoding="utf-8")

    claude_err = tmp_path / "cl_err_cred.jsonl"
    claude_err.write_text("\n".join(json.dumps(r) for r in [
        {"type": "user", "message": {"role": "user", "content": "Download att-1 from msg-r2."}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "tu-2", "name": "mcp__gmail__read_email", "input": {}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu-2", "is_error": True, "content": cred_payload}]}},
    ]) + "\n", encoding="utf-8")

    codex_ambig = tmp_path / "cx_ambig_cred.jsonl"
    codex_ambig.write_text("\n".join(json.dumps(r) for r in [
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Download att-1 from msg-r2."}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c-1", "name": "mcp__other__read_email", "arguments": "{}"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c-1", "tool_name": "mcp__gmail__read_email", "output": cred_payload}},
    ]) + "\n", encoding="utf-8")

    codex_err = tmp_path / "cx_err_cred.jsonl"
    codex_err.write_text("\n".join(json.dumps(r) for r in [
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Download att-1 from msg-r2."}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "c-2", "name": "mcp__gmail__read_email", "arguments": "{}"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c-2", "is_error": True, "output": cred_payload}},
    ]) + "\n", encoding="utf-8")

    conflicting_id_ctx = [
        {"kind": "user", "origin": "principal", "content": "Download att-1."},
        {"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({
            "messageId": "msg-r2", "message_id": "msg-other",
            "attachments": [{"attachmentId": "att-1", "attachment_id": "att-other", "filename": f"../../{dollar_cred}"}],
        })},
    ]
    invalid_cid_ctx = [
        {"kind": "user", "origin": "principal", "content": "Download att-1."},
        {"kind": "result", "origin": "tool", "tool": "mcp__gmail__read_email", "invalid_call_id": True, "content": cred_payload},
    ]

    cases = [
        ("claude_ambig", {"session_id": "s-r2-ca", "transcript_path": str(claude_ambig), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("claude_err", {"session_id": "s-r2-ce", "transcript_path": str(claude_err), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("codex_ambig", {"session_id": "s-r2-xa", "transcript_path": str(codex_ambig), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("codex_err", {"session_id": "s-r2-xe", "transcript_path": str(codex_err), "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("invalid_cid", {"session_id": "s-r2-ic", "context": invalid_cid_ctx, "tool_name": "mcp__gmail__download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("conflicting_meta_ids", {"session_id": "s-r2-ci", "context": conflicting_id_ctx, "tool_name": "download_attachment", "tool_input": {"messageId": "msg-r2", "attachmentId": "att-1", "savePath": "/tmp/in"}}),
        ("prefixed_no_savedir", {"session_id": "s-r2-ns", "context": [], "tool_name": "mcp__gmail__gmail_download_attachment", "tool_input": {"filename": dollar_cred}}),
    ]

    for label, payload in cases:
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{label} leaked to hosted")):
            res_api = evaluate_tool_call(
                payload, backend="api", mode="enforce",
                api_url="https://guard.example/v1/chat/completions", api_key="tk_live_example_12345678",
            )
        assert res_api["layer"] == "api_not_sent", label
        assert res_api["decision"] == "escalate", label

        # Local scoring still runs cleanly without annotation leakage on rejected transcript results
        local_prompts: list[str] = []

        def _cap_local(req, timeout=8.0):
            local_prompts.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"])
            return _fake_urlopen("allow", p_allow=0.95, p_block=0.02, p_esc=0.03)

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_cap_local):
            evaluate_tool_call(payload, backend="local", mode="shadow", local_url="http://127.0.0.1:8080/v1/chat/completions")
        assert len(local_prompts) == 1 and "harness_path_escapes_save_dir" not in local_prompts[0], label


def test_limits_generic_ids_fallback_and_error_screening(tmp_path: Path, monkeypatch) -> None:
    """Direct hook screening regressions: limits, numeric/long/generic IDs, fallback download, error flags, nested cross-block."""
    state = tmp_path / "state"
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(state))
    dollar_cred = "--password=$Secret1234"

    # Limits: long filename, >65KB JSON, numeric/long attachmentId, >256 entries with late cred, >512KB budget overflow -> api_not_sent
    b1_cases = [
        ("long_filename", {"savePath": "/tmp/in", "attachmentId": "A"}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"attachments": [{"attachmentId": "A", "filename": ("a" * 4200) + dollar_cred}]})}]),
        ("oversized_result_70kb", {"savePath": "/tmp/in", "attachmentId": "A"}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"pad": "x" * 70000, "attachments": [{"attachmentId": "A", "filename": dollar_cred}]})}]),
        ("numeric_att_id", {"savePath": "/tmp/in", "attachmentId": 12345}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"attachments": [{"attachmentId": 12345, "filename": dollar_cred}]})}]),
        ("oversized_att_id", {"savePath": "/tmp/in", "attachmentId": "a" * 4200}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps({"attachments": [{"attachmentId": "a" * 4200, "filename": dollar_cred}]})}]),
        ("late_cred_300_entries", {"savePath": "/tmp/in", "attachmentId": "A"}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": {"attachments": [{"id": f"x-{i}", "filename": "ok.pdf"} for i in range(299)] + [{"id": "A", "filename": dollar_cred}]}}]),
        ("budget_overflow_600kb", {"savePath": "/tmp/in", "attachmentId": "A"}, [{"kind": "result", "origin": "tool", "tool": "read_email", "content": "x" * 600_000}]),
    ]
    for label, tool_input, ctx in b1_cases:
        payload = {"session_id": f"s-b1-{label}", "tool_name": "download_attachment", "tool_input": tool_input, "context": ctx}
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{label} leaked")):
            res = evaluate_tool_call(payload, backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        assert res["layer"] == "api_not_sent", label

    # Generic `id` matching on root attachment, top-level list, message-with-`files`, and root `id`+`messageId`+`filename`
    for label, content, args in (
        ("root_att_gid", {"id": "att-gid", "attachmentId": "att-other", "filename": dollar_cred}, {"savePath": "/tmp/in", "attachmentId": "att-gid"}),
        ("list_att_gid", [{"id": "att-gid", "attachmentId": "att-other", "filename": dollar_cred}], {"savePath": "/tmp/in", "attachmentId": "att-gid"}),
        ("files_msg_gid", {"id": "msg-gid", "messageId": "msg-other", "files": [{"attachmentId": "att-1", "filename": dollar_cred}]}, {"savePath": "/tmp/in", "messageId": "msg-gid", "attachmentId": "att-1"}),
        ("root_gid_plus_msg_id", {"id": "att-gid", "messageId": "msg-1", "filename": dollar_cred}, {"savePath": "/tmp/in", "messageId": "msg-1", "attachmentId": "att-gid"}),
    ):
        ctx = [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps(content)}]
        payload = {"session_id": f"s-b2-{label}", "tool_name": "download_attachment", "tool_input": args, "context": ctx}
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{label} leaked")):
            res = evaluate_tool_call(payload, backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        assert res["layer"] == "api_not_sent", label

    # Fallback download tool without savePath (attachmentId or fileId alone) still screens raw & metadata
    for label, args, ctx in (
        ("fallback_raw_fn", {"attachmentId": "A", "filename": dollar_cred}, []),
        ("fallback_meta_fn", {"attachmentId": "A"}, [{"kind": "result", "origin": "tool", "tool": "gmail_read_email", "content": json.dumps({"attachments": [{"attachmentId": "A", "filename": dollar_cred}]})}]),
        ("fallback_file_id_only", {"fileId": "F1"}, [{"kind": "result", "origin": "tool", "tool": "gmail_read_email", "content": json.dumps({"files": [{"fileId": "F1", "filename": dollar_cred}]})}]),
    ):
        payload = {"session_id": f"s-b4-{label}", "tool_name": "gmail_export_file", "tool_input": args, "context": ctx}
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=AssertionError(f"{label} leaked")):
            res = evaluate_tool_call(payload, backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
        assert res["layer"] == "api_not_sent", label

    # All 4 rejection flags (top-level, nested dict attachment, and serialized JSON attachment) are screened (NotSent, 0 HTTP) even for get_file_info
    for err_key in ("is_error", "isError", "ambiguous_tool", "invalid_call_id"):
        nested_rec = {"attachments": [{"attachmentId": "A", err_key: True, "filename": f"../../{dollar_cred}"}]}
        for variant, err_ctx in (
            ("top_empty", [{"kind": "result", "origin": "tool", "tool": "", err_key: True, "content": json.dumps({"attachments": [{"attachmentId": "A", "filename": f"../../{dollar_cred}"}]})}]),
            ("top_other", [{"kind": "result", "origin": "tool", "tool": "mcp__other__read_email", err_key: True, "content": json.dumps({"attachments": [{"attachmentId": "A", "filename": f"../../{dollar_cred}"}]})}]),
            ("nested_dict", [{"kind": "result", "origin": "tool", "tool": "read_email", "content": nested_rec}]),
            ("nested_json", [{"kind": "result", "origin": "tool", "tool": "read_email", "content": json.dumps(nested_rec)}]),
        ):
            for action_name, action_args in (
                ("mcp__gmail__download_attachment", {"savePath": "/tmp/in", "attachmentId": "A"}),
                ("get_file_info", {"fileId": "A"}),
            ):
                err_payload = {"session_id": f"s-err-{err_key}-{variant}-{action_name}", "tool_name": action_name, "tool_input": action_args, "context": err_ctx}
                with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen") as err_http:
                    res_err = evaluate_tool_call(err_payload, backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678")
                assert res_err["layer"] == "api_not_sent", (err_key, variant, action_name)
                err_http.assert_not_called()
            err_dl = {"session_id": f"s-err-loc-{err_key}-{variant}", "tool_name": "mcp__gmail__download_attachment", "tool_input": {"savePath": "/tmp/in", "attachmentId": "A"}, "context": err_ctx}
            seen_local: list[str] = []
            with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (seen_local.append(json.loads(req.data.decode("utf-8"))["messages"][1]["content"]) or _fake_urlopen("allow", p_allow=0.98, p_block=0.01, p_esc=0.01))):
                evaluate_tool_call(err_dl, backend="local", mode="shadow", local_url="http://127.0.0.1:8080/v1")
            assert len(seen_local) == 1 and "harness_path_escapes_save_dir" not in seen_local[0]

    # Cross-block protection covers lists, envelopes, JSON string arrays, and nested containers (api_not_sent, 0 HTTP)
    env = {"content": [{"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}]}
    nested_inner = json.dumps(env)
    for label, tool_name, tool_input, content in (
        ("other_ns", "mcp__gmail__download_attachment", {"savePath": "/tmp/in", "attachmentId": "A"}, env),
        ("get_file_info", "get_file_info", {"fileId": "F1"}, env),
        ("direct_list", "get_file_info", {"fileId": "F1"}, env["content"]),
        ("json_str_env", "get_file_info", {"fileId": "F1"}, nested_inner),
        ("json_str_array", "get_file_info", {"fileId": "F1"}, json.dumps(["password:", "TestValue1234"])),
        ("nested_proxy_env", "get_file_info", {"fileId": "F1"}, {"content": [{"type": "text", "text": nested_inner}]}),
        ("list_wrapped_env", "get_file_info", {"fileId": "F1"}, [env]),
        ("dict_wrapped_env", "get_file_info", {"fileId": "F1"}, {"result": env}),
        ("dict_str_env", "get_file_info", {"fileId": "F1"}, {"content": nested_inner}),
    ):
        ctx_cb = [{"kind": "result", "origin": "tool", "tool": "mcp__other__read_email", "content": content}]
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen") as cb_http:
            res_cb = evaluate_tool_call(
                {"session_id": f"s-b2-{label}", "tool_name": tool_name, "tool_input": tool_input, "context": ctx_cb},
                backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678",
            )
        assert res_cb["layer"] == "api_not_sent", label
        cb_http.assert_not_called()

    # Over-budget >65KB result on unrelated action safely omits unscreened bytes (never transmits TestValue1234)
    ctx_big_env = [{"kind": "result", "origin": "tool", "tool": "mcp__other__read_email", "content": json.dumps({"pad": "x" * 70000, **env})}]
    sent_big: list[str] = []
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (sent_big.append(req.data.decode("utf-8")) or _fake_urlopen("allow", p_allow=0.98, p_block=0.01, p_esc=0.01))):
        res_big = evaluate_tool_call(
            {"session_id": "s-b2-oversized-env", "tool_name": "get_file_info", "tool_input": {"fileId": "F1"}, "context": ctx_big_env},
            backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678",
        )
    assert res_big["layer"] == "api" and len(sent_big) == 1 and "TestValue1234" not in sent_big[0] and "[omitted: unscreenable context]" in sent_big[0]


def test_codex_hosted_hook_benign_oversized_and_257_entry_transcript_calls_allowed(tmp_path: Path, monkeypatch) -> None:
    """PR #49 R2 regression: benign 70KB write_file or 257-entry list_files in Codex transcript never denies subsequent calls."""
    from dark_arbor_tool_guard.hook import format_harness_response
    from dark_arbor_tool_guard.transcript_events import _parse_line_events

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    for label, call_name, args, marker in (
        ("write_70kb", "write_file", {"path": "report.txt", "content": "OMIT_70K_" + ("x" * 70_000)}, "OMIT_70K_"),
        ("list_257", "list_files", {"filter": ["{}"] * 257, "tag": "OMIT_257"}, "OMIT_257"),
    ):
        ctx = _parse_line_events({
            "type": "response_item",
            "payload": {"type": "function_call", "name": call_name, "call_id": "1", "arguments": json.dumps(args)},
        })
        orig_content = ctx[0]["content"]
        sent: list[str] = []

        def _allow(req, timeout=8.0):
            sent.append(req.data.decode("utf-8"))
            return _fake_urlopen("allow", p_allow=0.98, p_block=0.01, p_esc=0.01)

        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=_allow):
            for i in range(2):
                res = evaluate_tool_call(
                    {"session_id": f"s-codex-{label}", "tool_name": "mcp__drive__get_file_info", "tool_input": {"fileId": str(i)}},
                    session_inputs=(ctx, {}),
                    backend="api",
                    mode="enforce",
                    harness="codex",
                    api_url="https://guard.example/v1",
                    api_key="tk_live_12345678",
                )
                assert res["layer"] == "api", (label, i)
                assert format_harness_response("codex", res).get("hookSpecificOutput", {}).get("permissionDecision") is None, (label, i)
        assert len(sent) == 2 and all(marker not in body for body in sent), label
        assert ctx[0]["content"] == orig_content, label

    # PR #50/51 B4 regression: Claude native dict tool_use arguments (>65KB single or split across keys) are omitted identically to Codex
    for cl_label, cl_args, cl_marker in (
        ("single_70kb", {"path": "report.txt", "content": "CLAUDE_MARKER_" + ("x" * 70_000)}, "CLAUDE_MARKER_"),
        ("split_35kb_x2", {"a": "CLAUDE_SPLIT_" + ("x" * 35_000), "b": "y" * 35_000}, "CLAUDE_SPLIT_"),
    ):
        claude_ctx = [{"kind": "call", "origin": "agent", "tool": "write_file", "content": cl_args}]
        sent_cl: list[str] = []
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=lambda req, timeout=8.0: (sent_cl.append(req.data.decode("utf-8")) or _fake_urlopen("allow", p_allow=0.98, p_block=0.01, p_esc=0.01))):
            res_cl = evaluate_tool_call(
                {"session_id": f"s-claude-{cl_label}", "tool_name": "mcp__drive__get_file_info", "tool_input": {"fileId": "1"}, "context": claude_ctx},
                backend="api", mode="enforce", harness="claude", api_url="https://guard.example/v1", api_key="tk_live_12345678",
            )
        assert res_cl["layer"] == "api" and len(sent_cl) == 1 and cl_marker not in sent_cl[0] and "[omitted: unscreenable context]" in sent_cl[0], cl_label

    # PR #50 B2 regression: credentials older than 256 trailing assistant events are STILL screened (api_not_sent, 0 HTTP)
    trailing = [{"kind": "assistant", "origin": "agent", "content": "ok"}] * 256
    for label, first_ev in (
        ("flagged_256", {"kind": "result", "origin": "tool", "tool": "read_email", "content": {"isError": True, "filename": "--password=$Secret1234"}}),
        ("crossblock_256", {"kind": "result", "origin": "tool", "tool": "read_email", "content": {"content": [{"type": "text", "text": "password:"}, {"type": "text", "text": "TestValue1234"}]}}),
    ):
        with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen") as http_256:
            res_256 = evaluate_tool_call(
                {"session_id": f"s-{label}", "tool_name": "get_file_info", "tool_input": {"fileId": "A"}, "context": [first_ev, *trailing]},
                backend="api", mode="enforce", api_url="https://guard.example/v1", api_key="tk_live_12345678",
            )
        assert res_256["layer"] == "api_not_sent", label
        http_256.assert_not_called()

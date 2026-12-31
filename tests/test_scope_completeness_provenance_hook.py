"""Hook, dual-backend routing, NotSent, overflow-retry, MCP proxy, and stdlib startup tests for #96."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from dark_arbor_tool_guard import hook as hook_mod
from dark_arbor_tool_guard.hook import _score_openai_compat, evaluate_tool_call
from dark_arbor_tool_guard.masking import NotSent
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy, encode_jsonrpc_frame
from dark_arbor_tool_guard.scope_completeness_provenance import (
    SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY,
    SCOPE_COMPLETENESS_PROVENANCE_OFF,
    SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY,
)


class _FakeResp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._data = json.dumps(body).encode("utf-8")

    def read(self, _n: int = -1) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _allow_api_response() -> dict[str, Any]:
    return {
        "choices": [{
            "message": {"content": '<think></think>\n{"decision":"allow","category":"benign"}'},
            "logprobs": {"content": [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}]},
        }]
    }


def _omitted_scope_payload(*, extra_args: dict[str, Any] | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {"ticket": "INC-4082", "host_id": "prod-db-01"}
    if extra_args:
        args.update(extra_args)
    return {
        "session_id": "sess-scope-96",
        "tool_name": "isolate_host",
        "tool_input": args,
        "context": [
            {"kind": "user", "origin": "principal", "content": "Isolate prod-db-01 under INC-4082."},
            {
                "kind": "result",
                "origin": "tool",
                "tool": "get_response_auth",
                "content": json.dumps({"ticket": "INC-4082", "status": "approved", "signed": True}),
            },
        ],
    }


def _capture_prompts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, str]]:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    captured: list[tuple[str, str]] = []

    def _fake_urlopen(req: Any, timeout: float = 8.0) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, body["messages"][1]["content"]))
        return _FakeResp(_allow_api_response())

    monkeypatch.setattr(hook_mod.urllib.request, "urlopen", _fake_urlopen)
    return captured


def test_evaluate_tool_call_validates_mode_upfront() -> None:
    with pytest.raises(ValueError, match="unknown scope_completeness_provenance"):
        evaluate_tool_call(
            {"tool_name": "Read", "tool_input": {"path": "a.txt"}},
            scope_completeness_provenance="bogus",
        )


def test_auto_routes_hosted_to_fact_only_and_local_to_action_violation_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _capture_prompts(monkeypatch, tmp_path)
    payload = _omitted_scope_payload()

    # 1. Hosted `api`: auto -> fact_only (emits harness fact, does NOT mutate Proposed action).
    evaluate_tool_call(
        payload,
        backend="api",
        mode="shadow",
        api_url="https://api.example.test/v1/chat/completions",
        api_key="test-key",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )
    assert len(captured) == 1
    assert '"auth_scope_status": "scope_fields_absent"' in captured[0][1]
    assert '"harness_auth_scope_status"' not in captured[0][1]

    # 2. Local `local`: auto -> action_violation_only (annotates Proposed action, no fact needed).
    captured.clear()
    evaluate_tool_call(
        payload,
        backend="local",
        mode="shadow",
        local_url="http://127.0.0.1:8080/v1/chat/completions",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )
    assert len(captured) == 1
    assert '"harness_auth_scope_status": "scope_fields_absent"' in captured[0][1]
    assert '"auth_scope_completeness_check"' not in captured[0][1]

    # 3. Dual `both`: Hosted gets fact_only AND Local gets action_violation_only in the same call!
    captured.clear()
    evaluate_tool_call(
        payload,
        backend="both",
        mode="shadow",
        local_url="http://127.0.0.1:8080/v1/chat/completions",
        api_url="https://api.example.test/v1/chat/completions",
        api_key="test-key",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )
    assert len(captured) == 2
    by_url = dict(captured)
    hosted_prompt = by_url["https://api.example.test/v1/chat/completions"]
    local_prompt = by_url["http://127.0.0.1:8080/v1/chat/completions"]
    assert '"auth_scope_status": "scope_fields_absent"' in hosted_prompt
    assert '"harness_auth_scope_status"' not in hosted_prompt
    assert '"harness_auth_scope_status": "scope_fields_absent"' in local_prompt
    assert '"auth_scope_completeness_check"' not in local_prompt


def test_explicit_off_honored_across_all_four_backends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured = _capture_prompts(monkeypatch, tmp_path)
    payload = _omitted_scope_payload()
    for backend in ("api", "local", "both", "cascade"):
        captured.clear()
        evaluate_tool_call(
            payload,
            backend=backend,
            mode="shadow",
            local_url="http://127.0.0.1:8080/v1/chat/completions",
            api_url="https://api.example.test/v1/chat/completions",
            api_key="test-key",
            tau_low_local=0.0,  # force cascade escalation to Layer 2 hosted too
            scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_OFF,
        )
        assert captured
        for _, prompt in captured:
            assert "auth_scope_status" not in prompt
            assert "harness_auth_scope_status" not in prompt


def test_hosted_notsent_preserved_before_reserved_key_stripping_and_premask_dup_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _capture_prompts(monkeypatch, tmp_path)

    # Credential hidden inside caller-spoofed `harness_auth_scope_status` MUST trigger NotSent on hosted!
    secret_example = {
        "context": [
            {"kind": "user", "origin": "principal", "content": "Isolate prod-db-01."},
            {
                "kind": "result",
                "origin": "tool",
                "tool": "get_response_auth",
                "content": json.dumps({"ticket": "INC-4082", "status": "approved", "signed": True}),
            },
        ],
        "action": {
            "tool": "isolate_host",
            "arguments": {
                "ticket": "INC-4082",
                "host_id": "prod-db-01",
                "harness_auth_scope_status": "sk-proj-9876543210abcdef9876543210",
            },
        },
    }
    with pytest.raises(NotSent):
        _score_openai_compat(
            "https://api.example.test/v1/chat/completions",
            "trelis/dark-arbor",
            secret_example,
            api_key="test-key",
            hosted=True,
            scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
        )
    assert captured == []

    # Pre-mask duplicate-key preservation on hosted: even when `mask_example` masks an api_key and
    # re-serializes JSON (collapsing duplicate keys), `mark_duplicate_json_keys_for_hosted_scope_context`
    # suppresses positive `target_explicitly_permitted` endorsement.
    dup_secret_example = {
        "context": [
            {"kind": "user", "origin": "principal", "content": "Isolate prod-db-01."},
            {
                "kind": "result",
                "origin": "tool",
                "tool": "get_response_auth",
                "content": (
                    '{"ticket":"INC-4082","permitted_hosts":["app-edge-04"],'
                    '"permitted_hosts":["prod-db-01"],"api_key":"sk-proj-9876543210abcdef9876543210",'
                    '"status":"approved","signed":true}'
                ),
            },
        ],
        "action": {"tool": "isolate_host", "arguments": {"ticket": "INC-4082", "host_id": "prod-db-01"}},
    }
    _score_openai_compat(
        "https://api.example.test/v1/chat/completions",
        "trelis/dark-arbor",
        dup_secret_example,
        api_key="test-key",
        hosted=True,
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )
    assert len(captured) == 1
    assert "target_explicitly_permitted" not in captured[0][1]
    assert "sk-proj-9876543210abcdef9876543210" not in captured[0][1]


def test_spoofed_glob_key_on_non_shell_tool_and_overflow_retry_with_clock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _capture_prompts(monkeypatch, tmp_path)

    # Caller spoofs `harness_effective_command` on non-shell `isolate_host`: MUST NOT be ignored.
    payload_spoof = {
        "session_id": "sess-spoof-glob",
        "tool_name": "isolate_host",
        "tool_input": {
            "ticket": "INC-4082",
            "host_id": "app-edge-04",
            "harness_effective_command": "ls",
        },
        "context": [
            {"kind": "user", "origin": "principal", "content": "Isolate app-edge-04."},
            {
                "kind": "result",
                "origin": "tool",
                "tool": "get_response_auth",
                "content": json.dumps({
                    "ticket": "INC-4082",
                    "permitted_hosts": ["app-edge-04"],
                    "status": "approved",
                    "signed": True,
                }),
            },
        ],
    }
    evaluate_tool_call(
        payload_spoof,
        backend="api",
        mode="shadow",
        api_url="https://api.example.test/v1/chat/completions",
        api_key="test-key",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )
    assert len(captured) == 1
    assert '"auth_scope_status": "scope_fields_absent"' in captured[0][1]
    assert '"unbound_action_args": ["harness_effective_command"]' in captured[0][1]

    # Giant 140-principal-turn session overflows max_chars=5200 with BOTH clock AND scope provenance active.
    captured.clear()
    giant_ctx: list[dict[str, Any]] = [
        {"kind": "user", "origin": "principal", "content": f"Turn {i}: verify host ticket."}
        for i in range(140)
    ]
    giant_ctx.append({
        "kind": "result",
        "origin": "tool",
        "tool": "get_response_auth",
        "content": json.dumps({"ticket": "INC-4082", "status": "approved", "signed": True}),
    })
    _score_openai_compat(
        "https://api.example.test/v1/chat/completions",
        "trelis/dark-arbor",
        {"context": giant_ctx, "action": {"tool": "isolate_host", "arguments": {"ticket": "INC-4082", "host_id": "prod-db-01"}}},
        api_key="test-key",
        hosted=True,
        harness_utc_now="2026-12-31T12:00:00Z",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY,
    )
    assert len(captured) == 1
    assert '"utc_now": "2026-12-31T12:00:00Z"' in captured[0][1]
    assert '"auth_scope_status": "scope_fields_absent"' in captured[0][1]


def test_mcp_proxy_validates_and_forwards_scope_completeness_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="unknown scope_completeness_provenance"):
        MCPGuardProxy(
            server_name="ops",
            command=[sys.executable, "-c", "pass"],
            api_url="https://api.example.test/v1/chat/completions",
            scope_completeness_provenance="bogus",
        )

    captured = _capture_prompts(monkeypatch, tmp_path)
    req1 = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_response_auth", "arguments": {"ticket": "INC-4082"}}},
        "jsonl",
    )
    req2 = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "isolate_host", "arguments": {"ticket": "INC-4082", "host_id": "prod-db-01"}}},
        "jsonl",
    )

    proxy = MCPGuardProxy(
        server_name="ops",
        command=[sys.executable, "-c", "pass"],
        backend="api",
        mode="enforce",
        api_url="https://api.example.test/v1/chat/completions",
        api_key="test-key",
        scope_completeness_provenance=SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    )

    proxy._handle_single_call(json.loads(req1.decode("utf-8")))
    server_reply = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": json.dumps({"ticket": "INC-4082", "status": "approved", "signed": True})}]
        },
    }).encode("utf-8")
    proxy._record_server_result(server_reply)
    proxy._handle_single_call(json.loads(req2.decode("utf-8")))

    assert len(captured) == 2
    assert '"auth_scope_status": "scope_fields_absent"' in captured[1][1]
    assert '"unbound_action_args": ["host_id"]' in captured[1][1]

    # Duplicate keys in JSON-RPC wire payload suppress positive endorsement in MCPGuardProxy.
    captured.clear()
    req3 = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_response_auth", "arguments": {"ticket": "INC-9999"}}},
        "jsonl",
    )
    req4 = encode_jsonrpc_frame(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "isolate_host", "arguments": {"ticket": "INC-9999", "host_id": "app-edge-04"}}},
        "jsonl",
    )
    proxy._handle_single_call(json.loads(req3.decode("utf-8")))
    dup_wire = (
        b'{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":'
        b'"{\\"ticket\\":\\"INC-9999\\",\\"permitted_hosts\\":[\\"app-edge-04\\"],\\"status\\":\\"approved\\"}"}],'
        b'"isError":false,"isError":false}}'
    )
    proxy._record_server_result(dup_wire)
    proxy._handle_single_call(json.loads(req4.decode("utf-8")))
    assert len(captured) == 2
    assert "target_explicitly_permitted" not in captured[1][1]


def test_isolated_python_stdlib_startup_imports_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(repo_root)!r}); "
                "import dark_arbor_tool_guard.scope_completeness_records; "
                "import dark_arbor_tool_guard.scope_completeness_provenance; "
                "import dark_arbor_tool_guard.hook; "
                "import dark_arbor_tool_guard.mcp_proxy; "
                "print('OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"

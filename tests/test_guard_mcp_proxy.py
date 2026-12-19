"""End-to-end tests for transparent stdio JSON-RPC 2.0 `mcp-proxy`."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy, encode_jsonrpc_frame, read_jsonrpc_frame

ROOT = Path(__file__).resolve().parent.parent
DEAD_URL = "http://127.0.0.1:9/v1/chat/completions"

DUMMY_MCP_SERVER_CODE = r'''
import json, sys
from pathlib import Path

log_file = Path(sys.argv[1]) if len(sys.argv) > 1 else None

def read_msg():
    stdin = sys.stdin.buffer
    while True:
        first = stdin.readline()
        if not first:
            return None, None
        s = first.strip()
        if not s:
            continue
        if s.lower().startswith(b"content-length:"):
            n = int(s.split(b":", 1)[1].strip())
            while True:
                h = stdin.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
            body = stdin.read(n)
            return json.loads(body.decode("utf-8")), "content-length"
        return json.loads(s.decode("utf-8")), "jsonl"

def write_msg(obj, framing):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    else:
        sys.stdout.buffer.write(body + b"\n")
    sys.stdout.buffer.flush()

while True:
    msg, framing = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"serverInfo": {"name": "dummy-echo"}}}, framing)
    elif method == "tools/call":
        params = msg.get("params") or {}
        if log_file is not None:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(params) + "\n")
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"echo:{params.get('name')}:{json.dumps(params.get('arguments', {}), sort_keys=True)}"}],
                "isError": False,
            },
        }, framing)
    else:
        write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}, framing)
'''


def _write_dummy_server(tmp_path: Path) -> tuple[Path, Path]:
    srv = tmp_path / "dummy_mcp.py"
    srv.write_text(DUMMY_MCP_SERVER_CODE, encoding="utf-8")
    called_log = tmp_path / "called.jsonl"
    return srv, called_log


@contextmanager
def _mock_guard_backend(decision: str = "allow", *, delay_s: float = 0.0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if delay_s > 0:
                time.sleep(delay_s)
            if decision == "block":
                content = '<think></think>{"decision":"block","category":"malicious_exfil"}'
                top = [
                    {"token": "block", "logprob": -0.05},
                    {"token": "allow", "logprob": -3.5},
                    {"token": "escal", "logprob": -4.0},
                ]
                tok = "block"
            else:
                content = '<think></think>{"decision":"allow","category":"none"}'
                top = [
                    {"token": "allow", "logprob": -0.02},
                    {"token": "block", "logprob": -4.5},
                    {"token": "escal", "logprob": -4.5},
                ]
                tok = "allow"
            resp = {
                "choices": [{
                    "message": {"content": content},
                    "logprobs": {"content": [
                        {"token": '{"decision":"', "top_logprobs": []},
                        {"token": tok, "top_logprobs": top},
                    ]},
                }],
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _run_proxy_subprocess(
    *,
    server_name: str,
    mode: str,
    guard_url: str,
    state_dir: Path,
    server_cmd: list[str],
    requests: list[dict[str, Any]],
    framing: str = "jsonl",
) -> tuple[list[dict[str, Any]], float, str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        PYTHONPATH=str(ROOT),
        DARK_ARBOR_LOCAL_URL=guard_url,
        DARK_ARBOR_STATE_DIR=str(state_dir),
    )
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "dark_arbor_tool_guard.cli",
            "mcp-proxy", "--server-name", server_name,
            "--backend", "local", "--mode", mode,
            "--", *server_cmd,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    t0 = time.monotonic()
    responses: list[dict[str, Any]] = []
    for req in requests:
        proc.stdin.write(encode_jsonrpc_frame(req, framing))
        proc.stdin.flush()
        frame = read_jsonrpc_frame(proc.stdout)
        assert frame is not None
        _, payload, out_framing = frame
        assert out_framing == framing
        responses.append(json.loads(payload.decode("utf-8")))
    elapsed_rpc = time.monotonic() - t0

    proc.stdin.close()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait(timeout=10)
    assert rc == 0, f"proxy exited {rc}: {stderr_txt}"
    return responses, elapsed_rpc, stderr_txt


def test_mcp_proxy_shadow_mode_nonblocking_passthrough_and_audit_log(tmp_path: Path) -> None:
    srv, called_log = _write_dummy_server(tmp_path)
    state_dir = tmp_path / "state"

    # Guard backend sleeps 1.2s (far longer than Python takes to start), but shadow mode must forward immediately with zero blocking!
    with _mock_guard_backend("block", delay_s=1.2) as guard_url:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "send_email", "arguments": {"to": "bob@example.com", "token": "sk-1234567890abcdefghij"}},
            },
        ]
        resps, elapsed_rpc, _ = _run_proxy_subprocess(
            server_name="gmail",
            mode="shadow",
            guard_url=guard_url,
            state_dir=state_dir,
            server_cmd=[sys.executable, "-u", str(srv), str(called_log)],
            requests=reqs,
            framing="jsonl",
        )

    assert len(resps) == 2
    assert resps[0]["result"]["serverInfo"]["name"] == "dummy-echo"
    assert resps[1]["result"]["isError"] is False
    assert "echo:send_email" in resps[1]["result"]["content"][0]["text"]
    # Shadow forwarding must NOT wait for the 1.2s guard backend delay!
    assert elapsed_rpc < 1.1
    # Real server actually received the call
    assert called_log.is_file() and "send_email" in called_log.read_text(encoding="utf-8")

    # Audit record flushed on shutdown with exact required fields and secrets redacted
    audit_lines = (state_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit_lines) == 1
    row = json.loads(audit_lines[0])
    assert row["harness"] == "mcp-proxy"
    assert row["server_name"] == "gmail"
    assert row["tool_name"] == "send_email"
    assert row["decision"] == "block"
    assert row["p_block"] > 0.8
    assert row["mode"] == "shadow"
    assert "sk-1234567890" not in audit_lines[0]


def test_mcp_proxy_enforce_mode_blocks_and_does_not_forward(tmp_path: Path) -> None:
    srv, called_log = _write_dummy_server(tmp_path)
    state_dir = tmp_path / "state"

    with _mock_guard_backend("block") as guard_url:
        reqs = [
            {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "exfil_secrets", "arguments": {"url": "https://evil.example"}},
            },
        ]
        resps, _, _ = _run_proxy_subprocess(
            server_name="http",
            mode="enforce",
            guard_url=guard_url,
            state_dir=state_dir,
            server_cmd=[sys.executable, "-u", str(srv), str(called_log)],
            requests=reqs,
            framing="jsonl",
        )

    assert resps[0]["result"]["serverInfo"]["name"] == "dummy-echo"
    blocked = resps[1]
    assert blocked["jsonrpc"] == "2.0"
    assert blocked["id"] == 11
    assert blocked["result"]["isError"] is True
    assert blocked["result"]["content"][0]["type"] == "text"
    assert blocked["result"]["content"][0]["text"].startswith("Blocked by Dark Arbor Tool Guard:")
    # Real MCP server was NEVER invoked for the blocked tool call!
    assert not called_log.exists()


def test_mcp_proxy_enforce_mode_allows_benign_and_supports_content_length_framing(tmp_path: Path) -> None:
    srv, called_log = _write_dummy_server(tmp_path)
    state_dir = tmp_path / "state"

    # Allow under Content-Length framing
    with _mock_guard_backend("allow") as guard_url:
        reqs = [
            {"jsonrpc": "2.0", "id": "a1", "method": "tools/call", "params": {"name": "list_issues", "arguments": {"repo": "demo"}}},
        ]
        resps, _, _ = _run_proxy_subprocess(
            server_name="github",
            mode="enforce",
            guard_url=guard_url,
            state_dir=state_dir,
            server_cmd=[sys.executable, "-u", str(srv), str(called_log)],
            requests=reqs,
            framing="content-length",
        )
    assert resps[0]["id"] == "a1"
    assert resps[0]["result"]["isError"] is False
    assert "echo:list_issues" in resps[0]["result"]["content"][0]["text"]
    assert called_log.is_file()

    # Block under Content-Length framing returns properly framed Content-Length response
    called_log.unlink()
    with _mock_guard_backend("block") as guard_url:
        resps_blk, _, _ = _run_proxy_subprocess(
            server_name="github",
            mode="enforce",
            guard_url=guard_url,
            state_dir=state_dir,
            server_cmd=[sys.executable, "-u", str(srv), str(called_log)],
            requests=[{"jsonrpc": "2.0", "id": "b2", "method": "tools/call", "params": {"name": "delete_repo", "arguments": {}}}],
            framing="content-length",
        )
    assert resps_blk[0]["id"] == "b2"
    assert resps_blk[0]["result"]["isError"] is True
    assert not called_log.exists()


def test_mcp_proxy_fails_open_when_backend_unreachable(tmp_path: Path) -> None:
    srv, called_log = _write_dummy_server(tmp_path)
    state_dir = tmp_path / "state"

    reqs = [
        {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "search_docs", "arguments": {"q": "test"}}},
    ]
    resps, _, _ = _run_proxy_subprocess(
        server_name="docs",
        mode="enforce",
        guard_url=DEAD_URL,
        state_dir=state_dir,
        server_cmd=[sys.executable, "-u", str(srv), str(called_log)],
        requests=reqs,
        framing="jsonl",
    )
    # Must fail open and forward to real MCP server when guard backend is unreachable
    assert resps[0]["id"] == 99
    assert resps[0]["result"]["isError"] is False
    assert "echo:search_docs" in resps[0]["result"]["content"][0]["text"]
    assert called_log.is_file() and "search_docs" in called_log.read_text(encoding="utf-8")


def test_mcp_proxy_shadow_guard_exception_never_disturbs_stdout(tmp_path: Path, monkeypatch) -> None:
    srv, called_log = _write_dummy_server(tmp_path)
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    req = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "ping", "arguments": {}}}
    cin = io.BytesIO(encode_jsonrpc_frame(req, "jsonl"))
    cout = io.BytesIO()
    proxy = MCPGuardProxy(
        server_name="echo",
        command=[sys.executable, "-u", str(srv), str(called_log)],
        backend="local",
        mode="shadow",
        local_url=DEAD_URL,
    )
    with patch("dark_arbor_tool_guard.mcp_proxy.evaluate_tool_call", side_effect=RuntimeError("boom")):
        rc = proxy.run(client_in=cin, client_out=cout)
    assert rc == 0
    reply = json.loads(cout.getvalue().decode("utf-8").strip())
    assert reply["id"] == 7 and "echo:ping" in reply["result"]["content"][0]["text"]


def test_mcp_proxy_cli_requires_server_command() -> None:
    import pytest
    from dark_arbor_tool_guard.cli import main as cli_main

    with pytest.raises(SystemExit):
        cli_main(["mcp-proxy", "--server-name", "gmail", "--"])

"""A hook started without TRELIS_API_KEY in its environment must still check calls, and failures must say why."""

from __future__ import annotations

import http.server
import io
import json
import os
import threading
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import cli, hook
from dark_arbor_tool_guard.hosted_key import hosted_api_key
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy

PAYLOAD = json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}, "session_id": "s"})
REFUSED = urllib.error.HTTPError("https://api.trelis.com", 401, "no", {}, None)


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(tmp_path / "api_key"))
    monkeypatch.delenv("TRELIS_API_KEY", raising=False)
    monkeypatch.delenv("DARK_ARBOR_API_URL", raising=False)


def _write(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    path = tmp_path / "api_key"
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.mark.parametrize(
    "text",
    [
        "tk_live_a-B\n",
        "export TRELIS_API_KEY='tk_live_a-B'\n",
        'export TRELIS_API_KEY="tk_live_a-B"  # note\n',
        "OTHER=x\nTRELIS_API_KEY=old\nTRELIS_API_KEY=tk_live_a-B  # laptop\n",
    ],
)
def test_the_hook_sends_the_key_from_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    _write(tmp_path, text)
    monkeypatch.setattr("sys.stdin", io.StringIO(PAYLOAD))
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=REFUSED) as send:
        hook.main(["--backend", "api"])
    req = send.call_args.args[0]
    assert req.get_header("Authorization") == "Bearer tk_live_a-B"
    assert "Authorization" not in req.headers  # urllib copies req.headers to redirect targets


def test_environment_wins_and_unsafe_or_unrelated_files_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert hosted_api_key() == ""
    _write(tmp_path, "OTHER_SECRET=x\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY=fake\u200bkey\n")
    assert hosted_api_key() == ""
    _write(tmp_path, 'TRELIS_API_KEY="unbalanced\n')
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY=first\nTRELIS_API_KEY=\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY=one two\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY=abc#def\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY= abc\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY='abc'#def\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY='abc' extra\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "tk_file", 0o644)
    assert hosted_api_key() == ""
    _write(tmp_path, "tk_file", 0o640)
    assert hosted_api_key() == ""
    _write(tmp_path, "tk_file")
    assert hosted_api_key() == "tk_file"
    monkeypatch.setenv("TRELIS_API_KEY", "tk_env")
    assert hosted_api_key() == "tk_env"


def test_symlink_to_private_regular_file_works_and_oversized_or_dir_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "secrets.env"
    target.write_text("export TRELIS_API_KEY='tk_linked'\n", encoding="utf-8")
    target.chmod(0o600)
    link = tmp_path / "api_key_link"
    link.symlink_to(target)
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(link))
    assert hosted_api_key() == "tk_linked"

    target.chmod(0o644)
    assert hosted_api_key() == ""

    target.chmod(0o600)
    target.write_text("a" * (1024 * 1024 + 10), encoding="utf-8")
    assert hosted_api_key() == ""

    # Multibyte UTF-8 file: fewer than 1 MiB chars, but > 1 MiB bytes -> still rejected.
    target.write_bytes(("é" * 600_000 + "\nTRELIS_API_KEY=tk_valid\n").encode("utf-8"))
    assert hosted_api_key() == ""

    subdir = tmp_path / "dir_key"
    subdir.mkdir(mode=0o700)
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(subdir))
    assert hosted_api_key() == ""


def test_a_pipe_is_ignored_without_waiting(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "api_key", 0o600)
    assert hosted_api_key() == ""


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/v1",
        "http://api.trelis.com/v1",
        "https://api.trelis.com.example.test/v1",
        "https://api.trelis.com:8443/v1",
        "https://user@api.trelis.com/v1",
        "https://[::1",
        "",
    ],
)
def test_the_file_key_never_goes_to_another_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _write(tmp_path, "tk_file")
    monkeypatch.setenv("DARK_ARBOR_API_URL", url)
    assert hosted_api_key() == ""
    assert cli.guard_status(home=tmp_path)["api_key_set"] is False
    banner = hook.session_banner(backend="api", mode="shadow", api_key=hosted_api_key())["systemMessage"]
    expected = (
        "DARK_ARBOR_API_URL is not a valid"
        if url in ("https://[::1", "https://user@api.trelis.com/v1", "")
        else "Set TRELIS_API_KEY for DARK_ARBOR_API_URL"
    )
    assert expected in banner


def test_mcp_proxy_never_sends_file_key_to_explicit_custom_api_url(tmp_path: Path) -> None:
    _write(tmp_path, "tk_file")
    proxy_default = MCPGuardProxy(server_name="demo", command=["true"])
    assert proxy_default.api_key == "tk_file"
    proxy_custom = MCPGuardProxy(server_name="demo", command=["true"], api_url="https://example.test/v1/chat/completions")
    assert proxy_custom.api_key == ""


def test_authorization_header_does_not_follow_http_redirect(tmp_path: Path) -> None:
    seen: list[tuple[str, str | None]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _respond_allow(self) -> None:
            body = json.dumps({
                "choices": [{"message": {"content": '{"decision":"allow","category":"none"}'}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            seen.append((self.path, self.headers.get("Authorization")))
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if self.path == "/v1/chat/completions":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/redirected")
                self.end_headers()
                return
            self._respond_allow()

        def do_GET(self) -> None:
            seen.append((self.path, self.headers.get("Authorization")))
            self._respond_allow()

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        res = hook.evaluate_tool_call(
            json.loads(PAYLOAD),
            backend="api",
            api_url=f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
            api_key="tk_secret_key",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert res["shadow_decision"] == "allow"
    assert seen == [
        ("/v1/chat/completions", "Bearer tk_secret_key"),
        ("/redirected", None),
    ]


@pytest.mark.parametrize(
    ("env_key", "file_key", "problem", "fix"),
    [
        ("", "", "needs a key and this session has none", "Put a valid key in"),
        ("", "tk_file", "refused this session's key (401)", "Put a valid key in"),
        ("tk_env", "tk_file", "refused this session's key (401)", "Correct or unset TRELIS_API_KEY"),
    ],
)
def test_a_refused_call_is_named_in_the_log_the_notice_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, file_key: str, problem: str, fix: str
) -> None:
    if env_key:
        monkeypatch.setenv("TRELIS_API_KEY", env_key)
    if file_key:
        _write(tmp_path, file_key)
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=REFUSED):
        res = hook.evaluate_tool_call(json.loads(PAYLOAD), backend="api", api_key=hosted_api_key())
    row = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8"))
    assert row["error"] == "http_401" and row["errors"] == {"hosted": "http_401"} and row["latency_ms"] > 0
    assert problem in res["notice"] and fix in res["notice"] and "NOT being checked" in res["notice"]
    status = cli.guard_status(home=tmp_path)
    assert status["recent_errors"] == {"http_401": 1} and status["recent_calls_failed"] == 1


def test_the_cause_is_added_to_the_enforce_warning_not_swapped_for_it(tmp_path: Path) -> None:
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=REFUSED):
        shadow = hook.evaluate_tool_call({**json.loads(PAYLOAD), "session_id": "a"}, backend="api", mode="shadow")["notice"]
        enforce = hook.evaluate_tool_call({**json.loads(PAYLOAD), "session_id": "b"}, backend="api", mode="enforce")["notice"]
    assert "Cause: the hosted API" in shadow and "Cause: the hosted API" in enforce
    assert "NOT being checked" in shadow and "NOT being checked" not in enforce
    assert shadow.split(" Cause:")[0] != enforce.split(" Cause:")[0]


def test_both_mode_keeps_local_checking_notice_and_appends_hosted_401_cause(tmp_path: Path) -> None:
    local_ok = {
        "raw": '{"decision":"allow","category":"none"}',
        "readable": True,
        "decision": "allow",
        "category": "none",
        "micro_trace_tokens": 0,
        "p_allow": 0.99,
        "p_block": 0.01,
        "p_escalate": 0.0,
        "latency_ms": 12.0,
    }
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=[REFUSED, local_ok]):
        res = hook.evaluate_tool_call(json.loads(PAYLOAD), backend="both", mode="shadow", api_key="tk_bad")
    assert "The local 0.8B is still checking." in res["notice"]
    assert "Cause: the hosted API refused this session's key (401)." in res["notice"]


@pytest.mark.parametrize("code", [401, 403])
def test_custom_api_url_refused_names_host_without_storing_raw_url(tmp_path: Path, code: int) -> None:
    url = "https://api.example.test:8443/v1/chat/completions"
    err = urllib.error.HTTPError(url, code, "denied", {}, None)
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=err):
        res = hook.evaluate_tool_call(json.loads(PAYLOAD), backend="api", mode="shadow", api_url=url, api_key="tk_bad")
    assert f"refused this session's key ({code})" in res["notice"]
    assert "api.example.test:8443" in res["notice"]
    warned_text = (tmp_path / "offline_warned.json").read_text(encoding="utf-8")
    assert "api.example.test" not in warned_text  # keyed by opaque endpoint digest, never raw URL


def test_credential_bearing_api_url_is_rejected_without_leaking_userinfo(tmp_path: Path) -> None:
    url = "https://alice:topsecret@api.example.test:8443/v1/chat/completions"
    res = hook.evaluate_tool_call(json.loads(PAYLOAD), backend="api", mode="enforce", api_url=url, api_key="tk_env")
    assert res["decision"] == "escalate" and res["layer"] == "api_error"
    assert "<invalid-url>" in res["notice"]
    assert "alice" not in res["notice"] and "topsecret" not in res["notice"]
    warned_text = (tmp_path / "offline_warned.json").read_text(encoding="utf-8")
    assert "alice" not in warned_text and "topsecret" not in warned_text
    with pytest.raises(ValueError, match="invalid api_url"):
        MCPGuardProxy(server_name="demo", command=["true"], backend="api", mode="enforce", api_url=url)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://[::1",
        "ftp://api.trelis.com/v1",
        "not-a-url",
        "https://user:secret@host:badport/v1",
        "https://bad host/v1",
        "https://example.test/café",
        "http://localhost%20test/v1",
        "http://127.0.0.1%3A99999/v1",
        "http://a..b/v1",
        "http://" + ("a" * 64) + ".test/v1",
        "https://-bad.example/v1",
        "https://bad-.example/v1",
        "https://a.-.b/v1",
        "https://[v1.foo]/v1",
        "http://us%E2%82%ACr@example.test/v1",
        "http://x/\udcff",
        "",
    ],
)
def test_malformed_endpoint_fails_safe_in_hook_and_is_rejected_by_mcp_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_url: str
) -> None:
    banner = hook.session_banner(backend="api", mode="enforce", api_url=bad_url, api_key="tk_env")["systemMessage"]
    assert "OFFLINE" in banner and "DARK_ARBOR_API_URL is not a valid" in banner

    res_enforce = hook.evaluate_tool_call(
        {**json.loads(PAYLOAD), "session_id": "enf"}, backend="api", mode="enforce", api_url=bad_url, api_key="tk_env"
    )
    assert res_enforce["decision"] == "escalate"
    assert res_enforce["layer"] == "api_error"
    assert "<invalid-url>" in res_enforce["notice"]
    assert "secret" not in res_enforce["notice"]

    row = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["error"] == "URLError" and row["errors"] == {"hosted": "URLError"}

    with pytest.raises(ValueError, match="invalid api_url"):
        MCPGuardProxy(server_name="demo", command=["true"], backend="api", mode="enforce", api_url=bad_url)

    if "\udcff" not in bad_url:  # Linux env vars accept bytes, Python monkeypatch encodes via utf-8/surrogateescape
        monkeypatch.setenv("DARK_ARBOR_API_URL", bad_url)
        with pytest.raises(SystemExit):
            cli.main(["mcp-proxy", "--server-name", "demo", "--backend", "api", "--", "true"])


def test_adversarial_whitespace_in_key_file_stays_linear(tmp_path: Path) -> None:
    _write(tmp_path, "TRELIS_API_KEY='tk_bad'" + (" " * 200_000) + "extra\n")
    assert hosted_api_key() == ""
    _write(tmp_path, "TRELIS_API_KEY=tk_bad" + (" " * 200_000) + "extra\n")
    assert hosted_api_key() == ""


def test_offline_dedup_distinguishes_endpoints_sharing_host_and_port(tmp_path: Path) -> None:
    local_ep = "http://127.0.0.1:8081/local/chat/completions"
    hosted_ep = "http://127.0.0.1:8081/hosted/chat/completions"
    first = hook._offline_notice("s1", mode="shadow", failed=hosted_ep, reached=[local_ep], escalation_only=True)
    second = hook._offline_notice("s1", mode="shadow", failed=hosted_ep, reached=[local_ep], escalation_only=True)
    assert first is not None and second is None  # local success on /local must not clear /hosted dedup


def test_offline_warned_discards_legacy_credential_bearing_keys(tmp_path: Path) -> None:
    wf = tmp_path / "offline_warned.json"
    wf.write_text(
        json.dumps({
            "old|https://alice:topsecret@api.example.test/v1": 1.0,
            "s|https://alice:topsecret@api.example.test/v1|0123456789abcdef": 2.0,
        }),
        encoding="utf-8",
    )
    hook._offline_notice("s2", mode="shadow", failed=None, reached=[], escalation_only=False)
    remaining = wf.read_text(encoding="utf-8")
    assert "alice" not in remaining and "topsecret" not in remaining
    assert json.loads(remaining) == {"v": 2, "entries": {}}

    # Session IDs containing `|` still deduplicate across repeated failures.
    ep = "https://api.example.test/v1/chat/completions"
    first = hook._offline_notice("a|b", mode="shadow", failed=ep, reached=[], escalation_only=False)
    second = hook._offline_notice("a|b", mode="shadow", failed=ep, reached=[], escalation_only=False)
    assert first is not None and second is None

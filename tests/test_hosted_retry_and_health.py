"""Background hosted retries across gateway restarts and counts-only windowed health metrics."""

from __future__ import annotations

import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import cli, hook

CALL = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}}
GOOD_BODY = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"none"}'}}]}).encode()


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(tmp_path / "no-key"))


def _http_err(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.trelis.com/v1/chat/completions", code, "err", {}, io.BytesIO(b""))


def _ok_resp() -> io.BytesIO:
    return io.BytesIO(GOOD_BODY)


# --- Hosted retry behavior ---------------------------------------------------------------


@pytest.mark.parametrize("code", [502, 503, 504])
def test_hosted_retries_transient_5xx_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    monkeypatch.setattr(hook, "_HOSTED_RETRY_BASE_DELAY_S", 0.01)
    monkeypatch.setattr(hook, "_HOSTED_RETRY_MAX_DELAY_S", 0.02)
    monkeypatch.setattr(hook.random, "uniform", lambda a, b: 1.0)
    sleeps: list[float] = []
    monkeypatch.setattr(hook.time, "sleep", sleeps.append)

    with patch("urllib.request.urlopen", side_effect=[_http_err(code), _http_err(code), _ok_resp()]) as send:
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=5.0)

    assert res["shadow_decision"] == "allow"
    assert res["layer"] == "api"
    assert send.call_count == 3
    assert sleeps == [0.01, 0.02]
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer"] == "api" and row["error"] is None and row["errors"] == {}


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: http.client.RemoteDisconnected("closed"),
        lambda: ConnectionResetError("reset"),
        lambda: urllib.error.URLError(ConnectionResetError("reset")),
        lambda: http.client.IncompleteRead(b"partial"),
    ],
)
def test_hosted_retries_dropped_connections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_factory) -> None:
    monkeypatch.setattr(hook, "_HOSTED_RETRY_BASE_DELAY_S", 0.01)
    monkeypatch.setattr(hook.time, "sleep", lambda _: None)

    with patch("urllib.request.urlopen", side_effect=[exc_factory(), _ok_resp()]) as send:
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=5.0)

    assert res["layer"] == "api" and send.call_count == 2


@pytest.mark.parametrize(
    "exc_factory, expected_error",
    [
        (lambda: _http_err(401), "http_401"),
        (lambda: _http_err(403), "http_403"),
        (lambda: _http_err(400), "http_400"),
        (lambda: _http_err(429), "http_429"),
        (lambda: TimeoutError("timed out"), "TimeoutError"),
        (lambda: ConnectionRefusedError("refused"), "ConnectionRefusedError"),
    ],
)
def test_non_retryable_errors_fail_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_factory, expected_error: str
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(hook.time, "sleep", sleeps.append)

    with patch("urllib.request.urlopen", side_effect=exc_factory()) as send:
        hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=30.0)

    assert send.call_count == 1
    assert sleeps == []
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["error"] == expected_error


def test_zero_retry_budget_and_local_backend_never_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(hook.time, "sleep", sleeps.append)

    with patch("urllib.request.urlopen", side_effect=_http_err(502)) as send:
        hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=0.0)
    assert send.call_count == 1 and sleeps == []

    with patch("urllib.request.urlopen", side_effect=_http_err(502)) as send_local:
        hook.evaluate_tool_call(CALL, backend="local", hosted_retry_s=30.0)
    assert send_local.call_count == 1 and sleeps == []


def test_retry_stops_cleanly_when_budget_is_exhausted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_now = [100.0]

    def fake_monotonic() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        fake_now[0] += dt

    monkeypatch.setattr(hook.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(hook.time, "sleep", fake_sleep)
    monkeypatch.setattr(hook.random, "uniform", lambda a, b: 1.0)

    def always_502(*args, **kwargs):
        fake_now[0] += 0.1
        raise _http_err(502)

    with patch("urllib.request.urlopen", side_effect=always_502) as send:
        hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=30.0)

    elapsed = fake_now[0] - 100.0
    assert 20.0 <= elapsed <= 30.0
    assert send.call_count >= 5
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer"] == "api_error" and row["error"] == "http_502"


def test_main_enables_hosted_retry_only_for_background_shadow_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[float] = []

    def fake_eval(payload, **kw):
        captured.append(kw["hosted_retry_s"])
        return {"decision": "allow", "shadow_decision": "allow", "layer": "api"}

    monkeypatch.setattr(hook, "evaluate_tool_call", fake_eval)

    # Claude async shadow hook (installed command uses --local-timeout 25) -> 30 s retry budget
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
    assert hook.main(["--harness", "claude", "--mode", "shadow", "--local-timeout", "25"]) == 0
    # Foreground enforce hook -> 0 s retry budget
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
    assert hook.main(["--harness", "claude", "--mode", "enforce", "--local-timeout", "25"]) == 0
    # Foreground sync shadow hook (default --local-timeout 8) -> 0 s retry budget
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
    assert hook.main(["--harness", "claude", "--mode", "shadow"]) == 0
    # Detached Codex background child -> 30 s retry budget
    bg_in = json.dumps({"payload": CALL, "session_inputs": [[], {}]})
    monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
    assert hook.main(["--harness", "codex", "--mode", "shadow", "--background"]) == 0
    # Explicit CLI override works
    monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
    assert hook.main(["--harness", "codex", "--mode", "shadow", "--background", "--hosted-retry-seconds", "0"]) == 0

    assert captured == [hook.BACKGROUND_HOSTED_RETRY_S, 0.0, 0.0, hook.BACKGROUND_HOSTED_RETRY_S, 0.0]


@pytest.mark.parametrize("bad", ["-1", "61", "nan", "inf", "abc"])
def test_invalid_hosted_retry_seconds_refused(bad: str) -> None:
    with pytest.raises(SystemExit):
        hook.main([f"--hosted-retry-seconds={bad}"])


def test_real_http_gateway_restart_502_window_recovers_in_background_codex(tmp_path: Path) -> None:
    """Simulate a gateway deploy returning 502 for ~1.5 s, then recovering to 200."""
    started = time.monotonic()
    restart_window_s = 1.5
    attempts: list[int] = []

    class RestartingGateway(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if time.monotonic() - started < restart_window_s:
                attempts.append(502)
                body = b"Bad Gateway"
                self.send_response(502)
            else:
                attempts.append(200)
                body = GOOD_BODY
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RestartingGateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        env = {
            **os.environ,
            "DARK_ARBOR_STATE_DIR": str(tmp_path),
            "TRELIS_API_KEY": "k",
            "DARK_ARBOR_API_URL": f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
        }
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-m", "dark_arbor_tool_guard.hook", "--harness", "codex", "--mode", "shadow"],
            input=json.dumps(CALL),
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=10,
        )
        # Foreground Codex hook returned immediately without waiting for the 502 window.
        assert json.loads(proc.stdout) == {}
        assert time.monotonic() - t0 < 1.0

        log = tmp_path / "audit.jsonl"
        deadline = time.monotonic() + 10.0
        rows: list[dict] = []
        while time.monotonic() < deadline:
            if log.is_file():
                rows = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
                if rows:
                    break
            time.sleep(0.05)
        assert len(rows) == 1
        assert rows[0]["layer"] == "api"
        assert rows[0]["error"] is None
        assert rows[0]["errors"] == {}
        assert 502 in attempts and attempts[-1] == 200
    finally:
        srv.shutdown()


# --- Counts-only windowed health summary in status ---------------------------------------


def test_status_reports_windowed_verdict_share_last_verdict_and_error_counts(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    audit = tmp_path / "audit.jsonl"
    rows = [
        # Old failure (>1 h ago): appears in recent_*, excluded from 1 h window_*
        {"ts": now - 7200, "harness": "codex", "layer": "api_error", "error": "http_401", "tool": "Bash", "secret_text": "NEVER_EXPOSE"},
        # Old verdict (>1 h ago)
        {"ts": now - 5400, "harness": "claude", "layer": "api", "decision": "allow"},
        # Recent window (<1 h): 8 verdicts + 2 failures => 0.8 verdict share
        *[{"ts": now - 1200 + i * 10, "harness": "codex", "layer": "api", "decision": "allow"} for i in range(8)],
        {"ts": now - 100, "harness": "codex", "layer": "api_error", "error": "http_502"},
        {"ts": now - 50, "harness": "codex", "layer": "api_error", "error": "http_502"},
        # Intentional secret-masking skip: not an outage, does not advance last_verdict_at
        {"ts": now - 10, "harness": "codex", "layer": "api_not_sent", "category": "not_sent"},
    ]
    audit.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot-json\n")

    st = cli.guard_status(home=tmp_path, now=now)

    assert st["audit_events"] == len(rows) + 1
    assert st["recent_calls"] == len(rows)
    assert st["recent_calls_failed"] == 3
    assert st["recent_errors"] == {"http_401": 1, "http_502": 2}
    assert st["window_seconds"] == 3600
    assert st["window_calls"] == 11
    assert st["window_calls_failed"] == 2
    assert st["window_verdict_share"] == round(9 / 11, 4)
    assert st["window_errors"] == {"http_502": 2}
    assert st["last_verdict_at"] == now - 1200 + 70
    assert "NEVER_EXPOSE" not in json.dumps(st)


def test_status_window_caps_at_50_and_handles_empty_log(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    empty = cli.guard_status(home=tmp_path, now=now)
    assert empty["window_calls"] == 0
    assert empty["window_calls_failed"] == 0
    assert empty["window_verdict_share"] is None
    assert empty["window_errors"] == {}
    assert empty["last_verdict_at"] is None

    # 10 old-in-window failures followed by 50 healthy verdicts => window caps at last 50 (100% healthy)
    rows = [
        *[{"ts": now - 3000 + i, "harness": "codex", "layer": "api_error", "error": "http_502"} for i in range(10)],
        *[{"ts": now - 1000 + i, "harness": "codex", "layer": "api", "decision": "allow"} for i in range(50)],
    ]
    (tmp_path / "audit.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 50
    assert st["window_calls_failed"] == 0
    assert st["window_verdict_share"] == 1.0
    assert st["window_errors"] == {}
    assert st["last_verdict_at"] == now - 1000 + 49

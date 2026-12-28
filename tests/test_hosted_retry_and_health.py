"""Background hosted retries across gateway restarts and counts-only windowed health metrics."""

from __future__ import annotations

import http.client
import io
import json
import os
import signal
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
    errs = [_http_err(code), _http_err(code)]

    with patch("urllib.request.urlopen", side_effect=[*errs, _ok_resp()]) as send:
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=5.0)

    assert res["shadow_decision"] == "allow"
    assert res["layer"] == "api"
    assert send.call_count == 3
    assert sleeps == [0.01, 0.02]
    assert all(e.closed for e in errs)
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
    err = exc_factory()

    with patch("urllib.request.urlopen", side_effect=err) as send:
        hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=30.0)

    assert send.call_count == 1
    assert sleeps == []
    if isinstance(err, urllib.error.HTTPError):
        assert err.closed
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


def test_retry_stops_cleanly_closes_all_errors_and_avoids_synchronized_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    end_times: list[float] = []
    for jitter in (0.5, 1.0):
        fake_now = [100.0]
        errs: list[urllib.error.HTTPError] = []
        timeouts: list[float] = []

        def fake_monotonic() -> float:
            return fake_now[0]

        def fake_sleep(dt: float) -> None:
            assert dt <= hook._HOSTED_RETRY_MAX_DELAY_S
            fake_now[0] += dt

        def always_502(req, timeout):
            timeouts.append(timeout)
            fake_now[0] += 0.1
            e = _http_err(502)
            errs.append(e)
            raise e

        monkeypatch.setattr(hook.time, "monotonic", fake_monotonic)
        monkeypatch.setattr(hook.time, "sleep", fake_sleep)
        monkeypatch.setattr(hook.random, "uniform", lambda a, b, j=jitter: j)

        with patch("urllib.request.urlopen", side_effect=always_502):
            hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=30.0)

        elapsed = fake_now[0] - 100.0
        assert 20.0 <= elapsed <= 30.0
        assert all(e.closed for e in errs)
        assert all(0 < t <= hook.MODEL_TIMEOUT_S for t in timeouts)
        end_times.append(round(elapsed, 2))

    # Different jitter values must not converge to the same tail timestamp.
    assert end_times[0] != end_times[1]
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer"] == "api_error" and row["error"] == "http_502"


def test_oversleep_slow_read_and_tiny_budget_never_exceed_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tiny 1 s budget clamps the initial request timeout to 1 s and refuses a retry after oversleep.
    fake_now = [0.0]
    seen_timeouts: list[float] = []

    def send(req, timeout):
        seen_timeouts.append(timeout)
        raise ConnectionResetError("reset")

    def oversleep(dt: float) -> None:
        fake_now[0] += dt + 1.0  # oversleeps past deadline

    monkeypatch.setattr(hook.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(hook.time, "sleep", oversleep)
    monkeypatch.setattr(hook.random, "uniform", lambda a, b: 0.5)
    monkeypatch.setattr(hook, "_HOSTED_RETRY_BASE_DELAY_S", 0.5)

    with patch("urllib.request.urlopen", side_effect=send):
        hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=1.0)

    assert seen_timeouts == [1.0]

    # Slow response exceeding wall-clock deadline is rejected as timeout rather than accepted late.
    fake_now[0] = 0.0

    def slow_send(req, timeout):
        fake_now[0] += 6.0
        return _ok_resp()

    with patch("urllib.request.urlopen", side_effect=slow_send):
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=1.0)
    assert res["layer"] == "api_error" and res["category"] == "timeout"


def test_real_http_response_truncated_body_retries_and_slow_trickle_obeys_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_sleep = time.sleep

    class _Stream(io.RawIOBase):
        def __init__(self, body_chunks: list[bytes], content_length: int, delay_s: float = 0.0) -> None:
            header = f"HTTP/1.1 200 OK\r\nContent-Length: {content_length}\r\n\r\n".encode()
            self._parts = iter([header, *body_chunks])
            self._delay = delay_s

        def readable(self) -> bool:
            return True

        def readinto(self, b: bytearray) -> int:
            data = next(self._parts, b"")
            if self._delay and len(data) == 1:
                real_sleep(self._delay)
            b[: len(data)] = data
            return len(data)

        def makefile(self, *args: object) -> io.BufferedReader:
            return io.BufferedReader(self)

    # 1. Premature EOF on a real HTTPResponse with missing Content-Length bytes must retry and recover.
    truncated = http.client.HTTPResponse(_Stream([b'{"cho'], content_length=12))
    truncated.begin()
    monkeypatch.setattr(hook, "_HOSTED_RETRY_BASE_DELAY_S", 0.01)
    monkeypatch.setattr(hook.time, "sleep", lambda _: None)
    with patch("urllib.request.urlopen", side_effect=[truncated, _ok_resp()]) as send:
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=5.0)
    assert res["layer"] == "api" and send.call_count == 2

    # 2. Slow byte-by-byte trickle must abort promptly after the deadline via read1(), not wait for all bytes.
    trickle = http.client.HTTPResponse(_Stream([b"x"] * 20, content_length=20, delay_s=0.02))
    trickle.begin()
    t0 = time.monotonic()
    with patch("urllib.request.urlopen", return_value=trickle):
        res = hook.evaluate_tool_call(CALL, backend="api", api_key="k", hosted_retry_s=0.06)
    elapsed = time.monotonic() - t0
    assert res["layer"] == "api_error" and res["category"] == "timeout"
    assert elapsed < 0.15  # aborts right after 60 ms instead of waiting 400 ms for all 20 bytes


def test_both_mode_runs_hosted_first_clamps_local_and_closes_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_now = [10.0]
    seen_retry_budgets: list[float] = []
    seen_local_timeouts: list[float] = []

    def fake_score(url, model, ex, **kw):
        if kw.get("hosted"):
            seen_retry_budgets.append(kw["retry_budget_s"])
            fake_now[0] += 28.0  # leaves 82 s before 10 s audit headroom (120 - 10 - 28 = 82)
            return {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 28_000.0}
        seen_local_timeouts.append(kw["timeout_s"])
        return {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 50.0}

    monkeypatch.setattr(hook.time, "monotonic", lambda: fake_now[0])
    with patch.object(hook, "_score_openai_compat", side_effect=fake_score):
        hook.evaluate_tool_call(CALL, backend="both", api_key="k", local_timeout_s=90.0, hosted_retry_s=30.0)
    assert seen_retry_budgets == [30.0]
    assert seen_local_timeouts == [82.0]

    # When hosted took 112 s (> 120 - 10), local is skipped cleanly and the hosted verdict is kept.
    fake_now[0] = 10.0
    local_called = False

    def exhausted_score(url, model, ex, **kw):
        nonlocal local_called
        if kw.get("hosted"):
            fake_now[0] += 112.0
            return {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 112_000.0}
        local_called = True
        raise AssertionError("local should not be called after hook budget exhaustion")

    with patch.object(hook, "_score_openai_compat", side_effect=exhausted_score):
        res = hook.evaluate_tool_call(CALL, backend="both", api_key="k", local_timeout_s=90.0, hosted_retry_s=30.0)
    assert not local_called
    assert res["shadow_decision"] == "allow" and res["layer"] == "layer2_api_local_error"
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer2_probs"] is not None and row["layer1_probs"] is None and row["errors"] == {"local": "TimeoutError"}

    # Budget exhaustion after hosted FAILURE (even with retries=0) also skips local cleanly.
    fake_now[0] = 10.0
    local_called = False

    def hosted_fail_exhausted(url, model, ex, **kw):
        nonlocal local_called
        if kw.get("hosted"):
            fake_now[0] += 115.0
            raise ConnectionResetError("reset")
        local_called = True
        raise AssertionError("local should not be called after hook budget exhaustion")

    with patch.object(hook, "_score_openai_compat", side_effect=hosted_fail_exhausted):
        res = hook.evaluate_tool_call(CALL, backend="both", api_key="k", local_timeout_s=90.0, hosted_retry_s=0.0, hook_budget_s=120.0)
    assert not local_called and res["layer"] == "layer2_api_error"
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["errors"] == {"hosted": "ConnectionResetError", "local": "TimeoutError"}

    # Cascade mode still clamps hosted retry budget after local waits.
    fake_now[0] = 10.0
    cascade_budgets: list[float] = []

    def cascade_score(url, model, ex, **kw):
        if not kw.get("hosted"):
            fake_now[0] += 100.0  # leaves 10 s before 10 s audit headroom (120 - 10 - 100 = 10)
            return {"raw": "escalate: unsure", "decision": "escalate", "category": "unsure", "p_allow": 0.2, "p_block": 0.0, "p_escalate": 0.8, "latency_ms": 100_000.0}
        cascade_budgets.append(kw["retry_budget_s"])
        return {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 50.0}

    with patch.object(hook, "_score_openai_compat", side_effect=cascade_score):
        hook.evaluate_tool_call(CALL, backend="cascade", api_key="k", hosted_retry_s=30.0)
    assert cascade_budgets == [10.0]

    # HTTPErrors consumed in `both` mode fallback (either hosted or local) must be closed.
    local_err = _http_err(500)
    with patch("urllib.request.urlopen", side_effect=[_ok_resp(), local_err]):
        res = hook.evaluate_tool_call(CALL, backend="both", api_key="k", hosted_retry_s=0.0)
    assert local_err.closed and res["layer"] == "layer2_api_local_error"

    hosted_err = _http_err(500)
    with patch("urllib.request.urlopen", side_effect=[hosted_err, _ok_resp()]):
        res = hook.evaluate_tool_call(CALL, backend="both", api_key="k", hosted_retry_s=0.0)
    assert hosted_err.closed and res["layer"] == "layer2_api_error"


def test_main_and_hook_config_enable_retry_only_for_background_shadow(monkeypatch: pytest.MonkeyPatch) -> None:
    # Installed hook_config explicitly sets --hosted-retry-seconds on Claude async shadow only.
    claude_shadow = hook.hook_config("claude", mode="shadow")["events"]["PreToolUse"][0]["hooks"][0]
    assert claude_shadow["async"] is True and "--hosted-retry-seconds 30" in claude_shadow["command"]
    for harness, mode in (("claude", "enforce"), ("codex", "shadow"), ("codex", "enforce"), ("gemini", "shadow")):
        event = "BeforeTool" if harness == "gemini" else "PreToolUse"
        cmd = hook.hook_config(harness, mode=mode)["events"][event][0]["hooks"][0]["command"]
        assert "--hosted-retry-seconds" not in cmd

    captured: list[float] = []

    def fake_eval(payload, **kw):
        captured.append(kw["hosted_retry_s"])
        return {"decision": "allow", "shadow_decision": "allow", "layer": "api"}

    monkeypatch.setattr(hook, "evaluate_tool_call", fake_eval)
    before_sig = signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
    try:
        # Claude async shadow hook -> explicit 30 s retry budget
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
        assert hook.main(["--harness", "claude", "--mode", "shadow", "--local-timeout", "25", "--hosted-retry-seconds", "30"]) == 0
        # Timeout alone never implies background retry (Claude, Gemini, or failed Codex detach)
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
        assert hook.main(["--harness", "claude", "--mode", "shadow", "--local-timeout", "25"]) == 0
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
        assert hook.main(["--harness", "gemini", "--mode", "shadow", "--local-timeout", "25", "--hosted-retry-seconds", "30"]) == 0
        with patch.object(hook, "_score_in_background", return_value=False):
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
            assert hook.main(["--harness", "codex", "--mode", "shadow", "--local-timeout", "25", "--hosted-retry-seconds", "30"]) == 0
        # Detached Codex/Antigravity background child -> 30 s default, explicit 0 disables, failed detach -> 0 s
        bg_in = json.dumps({"payload": CALL, "session_inputs": [[], {}]})
        monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
        assert hook.main(["--harness", "codex", "--mode", "shadow", "--background"]) == 0
        monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
        assert hook.main(["--harness", "codex", "--mode", "shadow", "--background", "--hosted-retry-seconds", "0"]) == 0
        with patch.object(hook, "_score_in_background", return_value=False):
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CALL)))
            assert hook.main(["--harness", "antigravity", "--mode", "shadow", "--local-timeout", "25", "--hosted-retry-seconds", "30"]) == 0
        monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
        assert hook.main(["--harness", "antigravity", "--mode", "shadow", "--background"]) == 0
        monkeypatch.setattr("sys.stdin", io.StringIO(bg_in))
        assert hook.main(["--harness", "antigravity", "--mode", "shadow", "--background", "--hosted-retry-seconds", "0"]) == 0
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            signal.signal(signal.SIGALRM, before_sig)

    assert captured == [
        hook.BACKGROUND_HOSTED_RETRY_S,
        0.0,
        0.0,
        0.0,
        hook.BACKGROUND_HOSTED_RETRY_S,
        0.0,
        0.0,
        hook.BACKGROUND_HOSTED_RETRY_S,
        0.0,
    ]


@pytest.mark.parametrize("argv", [
    ["--hosted-retry-seconds=-1"],
    ["--hosted-retry-seconds=31"],
    ["--hosted-retry-seconds=nan"],
    ["--hosted-retry-seconds=inf"],
    ["--hosted-retry-seconds=abc"],
    ["--mode", "enforce", "--hosted-retry-seconds", "10"],
])
def test_invalid_or_enforce_hosted_retry_seconds_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        hook.main(argv)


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


def test_status_reports_consistent_verdict_share_and_excludes_skips(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    audit = tmp_path / "audit.jsonl"
    rows = [
        # Old failure (>1 h ago): appears in recent_*, excluded from 1 h window_*
        {"ts": now - 7200, "harness": "codex", "layer": "api_error", "error": "http_401"},
        # Old verdict (>1 h ago)
        {"ts": now - 5400, "harness": "claude", "layer": "api", "decision": "allow"},
        # Recent window (<1 h): 8 usable verdicts + 2 operational failures => 8/10 = 0.8
        *[{"ts": now - 1200 + i * 10, "harness": "codex", "layer": "api", "decision": "allow"} for i in range(8)],
        {"ts": now - 100, "harness": "codex", "layer": "api_error", "error": "http_502"},
        {"ts": now - 50, "harness": "codex", "layer": "api_error", "error": "http_502"},
        # Intentional secret-masking skip: excluded from verdict denominator, not an error, does not advance last_verdict_at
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
    assert st["window_verdict_share"] == 0.8
    assert st["window_errors"] == {"http_502": 2}
    assert st["last_verdict_at"] == now - 1200 + 70


def test_status_verdict_classification_for_skips_unreadable_partial_and_missing_layer(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    audit = tmp_path / "audit.jsonl"

    # Skip-only window: no verdict, no operational failure, None share
    audit.write_text(json.dumps({"ts": now - 10, "layer": "api_not_sent", "category": "not_sent"}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 0
    assert st["window_verdict_share"] is None and st["last_verdict_at"] is None

    # Unreadable hosted answer: not an operational error, but 0% usable verdicts and no last_verdict_at
    audit.write_text(json.dumps({"ts": now - 10, "layer": "api", "unreadable": ["hosted"]}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 0
    assert st["window_verdict_share"] == 0.0 and st["last_verdict_at"] is None

    # Partial failure in `both` where hosted succeeded: operational error recorded AND usable verdict counted
    audit.write_text(json.dumps({"ts": now - 10, "layer": "layer2_api_local_error", "error": "TimeoutError", "unreadable": []}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 1 and st["window_errors"] == {"TimeoutError": 1}
    assert st["window_verdict_share"] == 1.0 and st["last_verdict_at"] == now - 10

    # Symmetric partial failure in `both` where local succeeded and hosted failed: retained local verdict counted
    audit.write_text(json.dumps({"ts": now - 10, "layer": "layer2_api_error", "error": "http_502", "retained_local_verdict": True, "unreadable": []}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 1 and st["window_errors"] == {"http_502": 1}
    assert st["window_verdict_share"] == 1.0 and st["last_verdict_at"] == now - 10

    # Cascade hosted failure (synthetic escalation, no retained local verdict): 0% usable verdicts
    audit.write_text(json.dumps({"ts": now - 10, "layer": "layer2_api_error", "error": "http_502", "category": "backend_unavailable", "layer1_probs": {"allow": 0.4, "block": 0.0, "escalate": 0.6}, "p_block": 0.0, "p_escalate": 1.0}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 1
    assert st["window_verdict_share"] == 0.0 and st["last_verdict_at"] is None

    # Malformed legacy row with empty layer1_probs must NOT pass None == None as a retained verdict
    audit.write_text(json.dumps({"ts": now - 10, "layer": "layer2_api_error", "layer1_probs": {}}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_calls"] == 1 and st["window_calls_failed"] == 1
    assert st["window_verdict_share"] == 0.0 and st["last_verdict_at"] is None

    # Missing layer row: not counted as a verdict
    audit.write_text(json.dumps({"ts": now - 10}) + "\n")
    st = cli.guard_status(home=tmp_path, now=now)
    assert st["window_verdict_share"] == 0.0 and st["last_verdict_at"] is None


def test_status_sanitizes_malformed_errors_timestamps_and_deep_json(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    deep_json = "[" * 2000 + "]" * 2000
    lines = [
        # Malformed error dict, free-form category, and CamelCase-ending-in-Error must never leak private text
        json.dumps({"ts": now - 50, "harness": "codex", "layer": "api_error", "error": {"text": "PRIVATE_DICT"}}),
        json.dumps({"ts": now - 40, "harness": "codex", "layer": "api_error", "error": "PRIVATE FREEFORM TEXT", "category": "PrivateProject42Error"}),
        # Unsupported harness key must not pollute harnesses or leak
        json.dumps({"ts": now - 30, "harness": "PRIVATE_HARNESS", "layer": "api", "decision": "allow"}),
        # Overflowing integer ts, bool ts, negative ts, NaN, future ts, and deep JSON must not crash or distort
        f'{{"ts": {10**400}, "layer": "api"}}',
        json.dumps({"ts": True, "layer": "api"}),
        json.dumps({"ts": -5, "layer": "api"}),
        '{"ts": NaN, "layer": "api"}',
        json.dumps({"ts": now + 99999, "harness": "codex", "layer": "api"}),
        deep_json,
    ]
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")

    st = cli.guard_status(home=tmp_path, now=now)
    serialized = json.dumps(st)
    assert "PRIVATE" not in serialized and "PrivateProject42Error" not in serialized
    assert st["recent_calls"] == 3
    assert st["recent_calls_failed"] == 2
    assert st["recent_errors"] == {"unknown": 2}
    assert st["window_errors"] == {"unknown": 2}
    assert st["last_verdict_at"] == now - 30
    assert st["harnesses"]["codex"]["last_call"] == now - 40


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

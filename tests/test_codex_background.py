"""Codex waits for its hooks, so in logging-only mode the check runs after the hook has returned."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import hook

SLOW_S = 2.0
ALLOW = {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 1.0}


@pytest.fixture
def slow_api():
    class Slow(BaseHTTPRequestHandler):
        status = 200
        bodies: list[str] = []

        def do_POST(self) -> None:
            self.bodies.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            time.sleep(SLOW_S)
            body = json.dumps({"choices": [{"message": {"content": "allow: ok"}}]}).encode()
            self.send_response(self.status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, Slow
    srv.shutdown()


def _hook(tmp_path: Path, port: int, *, mode: str = "shadow", size: int = 1, **extra) -> tuple[dict, float]:
    """Run the installed command as Codex does: wait until it exits and its output closes."""
    env = {**os.environ, "DARK_ARBOR_STATE_DIR": str(tmp_path), "TRELIS_API_KEY": "k",
           "DARK_ARBOR_API_URL": f"http://127.0.0.1:{port}/v1/chat/completions"}
    payload = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls " + "a" * size}, **extra}
    t0 = time.monotonic()
    out = subprocess.run([sys.executable, "-m", "dark_arbor_tool_guard.hook", "--harness", "codex", "--mode", mode],
                         input=json.dumps(payload), capture_output=True, text=True, env=env, check=True, timeout=30)
    return json.loads(out.stdout), time.monotonic() - t0


def _rows(tmp_path: Path, count: int) -> list[dict]:
    log = tmp_path / "audit.jsonl"
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        rows = [json.loads(ln) for ln in log.read_text().splitlines()] if log.is_file() else []
        if len(rows) >= count:
            return rows
        time.sleep(0.05)
    raise AssertionError(f"fewer than {count} audit rows")


def test_codex_does_not_wait_and_every_call_is_still_scored(tmp_path: Path, slow_api) -> None:
    srv, _ = slow_api
    for size in (1, 1, 200_000):  # the last one is larger than a pipe holds
        out, took = _hook(tmp_path, srv.server_port, size=size)
        assert out == {} and took < SLOW_S
    rows = _rows(tmp_path, 3)
    assert [(r["harness"], r["layer"], r["error"]) for r in rows] == [("codex", "api", None)] * 3


def test_a_failed_background_check_warns_once_on_a_later_call(tmp_path: Path, slow_api) -> None:
    srv, handler = slow_api
    handler.status = 401
    assert _hook(tmp_path, srv.server_port)[0] == {}
    assert _rows(tmp_path, 1)[0]["errors"] == {"hosted": "http_401"}
    deadline = time.monotonic() + 10
    while not list(tmp_path.glob("notice-*.json")) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "refused this session's key" in _hook(tmp_path, srv.server_port)[0]["systemMessage"]
    assert _hook(tmp_path, srv.server_port)[0] == {}
    _rows(tmp_path, 3)


def test_enforce_still_waits_for_the_verdict(tmp_path: Path, slow_api) -> None:
    srv, _ = slow_api
    _, took = _hook(tmp_path, srv.server_port, mode="enforce")
    assert took >= SLOW_S and len(_rows(tmp_path, 1)) == 1


def test_the_call_is_checked_in_place_when_no_process_can_start(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO('{"tool_name": "Bash", "tool_input": {"command": "ls"}}'))
    with patch.object(hook.subprocess, "Popen", side_effect=OSError), \
            patch.object(hook, "_score_openai_compat", return_value=ALLOW) as score:
        assert hook.main(["--harness", "codex"]) == 0
    assert score.called and json.loads(capsys.readouterr().out) == {}


def test_the_log_names_each_model_that_failed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    call = {"tool_name": "Bash", "tool_input": {"command": "ls"}}
    for effect in ([TimeoutError(), ALLOW], [ALLOW, ConnectionResetError()], [TimeoutError(), ConnectionResetError()], [ALLOW, ALLOW]):
        with patch.object(hook, "_score_openai_compat", side_effect=effect):
            hook.evaluate_tool_call(call, backend="both", api_key="k")
    assert [r["errors"] for r in _rows(tmp_path, 4)] == [
        {"local": "TimeoutError"}, {"hosted": "ConnectionResetError"},
        {"local": "TimeoutError", "hosted": "ConnectionResetError"}, {}]


def test_output_written_after_the_hook_returns_is_not_sent(tmp_path: Path, slow_api) -> None:
    srv, handler = slow_api

    def line(text: str) -> str:
        return json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n"

    transcript = tmp_path / "t.jsonl"
    transcript.write_text(line("list the files BEFORE"))
    _hook(tmp_path, srv.server_port, transcript_path=str(transcript))
    with transcript.open("a") as fh:
        fh.write(line("AFTERWARDS"))
    _rows(tmp_path, 1)
    assert len(handler.bodies) == 1 and "BEFORE" in handler.bodies[0] and "AFTERWARDS" not in handler.bodies[0]


def test_the_background_flag_cannot_hide_an_enforce_verdict(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    block = {**ALLOW, "raw": "block: bad", "decision": "block", "p_allow": 0.0, "p_block": 1.0}
    for harness in ("codex", "claude"):
        monkeypatch.setattr("sys.stdin", __import__("io").StringIO('{"tool_name": "Bash", "tool_input": {"command": "x"}}'))
        with patch.object(hook, "_score_openai_compat", return_value=block):
            hook.main(["--harness", harness, "--mode", "enforce", "--background"])
        assert json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGALRM"), reason="needs SIGALRM")
def test_a_stalled_background_check_is_logged_as_a_timeout(tmp_path: Path, monkeypatch) -> None:
    import signal

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook, "BACKGROUND_HOOK_TIMEOUT_S", 1)
    payload = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}}
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({"payload": payload, "session_inputs": [[], {}]})))
    before = signal.getsignal(signal.SIGALRM)
    try:
        with patch.object(hook, "_score_openai_compat", side_effect=lambda *a, **k: time.sleep(10)):
            assert hook.main(["--harness", "codex", "--background"]) == 0
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
    row = _rows(tmp_path, 1)[0]
    assert (row["category"], row["errors"]) == ("timeout", {"hosted": "TimeoutError"})
    assert "no answer in time" in hook._take_notice(payload)["systemMessage"]


def test_warnings_from_parallel_checks_are_all_shown_once(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    for text in ("first", "second"):
        hook._leave_notice({"session_id": "s"}, text)
    assert hook._take_notice({"session_id": "other"}) == {}
    shown = hook._take_notice({"session_id": "s"})["systemMessage"]
    assert "first" in shown and "second" in shown and hook._take_notice({"session_id": "s"}) == {}


@pytest.mark.parametrize("pythonpath", ["", ".", os.pathsep + "x", "../project"])
def test_the_background_check_never_imports_from_the_project(tmp_path: Path, monkeypatch, pythonpath: str) -> None:
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    monkeypatch.setenv("TRELIS_API_KEY", "not-a-real-key")
    project = tmp_path / "project"
    (project / "dark_arbor_tool_guard").mkdir(parents=True)
    for name in ("json.py", "dark_arbor_tool_guard/__init__.py", "dark_arbor_tool_guard/hook.py"):
        (project / name).write_text(f"open({str(tmp_path / 'hijacked')!r}, 'w').close()\n")
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", "../state")  # relative to the project, and still found
    monkeypatch.setenv("DARK_ARBOR_API_URL", "http://127.0.0.1:9/v1/chat/completions")  # nothing listens here
    monkeypatch.chdir(project)
    call = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}}
    assert hook._score_in_background(call, ["--harness", "codex"])
    assert _rows(tmp_path / "state", 1)[0]["errors"] == {"hosted": "ConnectionRefusedError"}
    assert not (tmp_path / "hijacked").exists()


def test_an_unusable_state_folder_does_not_crash_the_hook(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "file"))
    assert hook._take_notice({"session_id": "s"}) == {}

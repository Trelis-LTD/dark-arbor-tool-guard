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


def _hook(tmp_path: Path, port: int, *, harness: str = "codex", mode: str = "shadow", size: int = 1, **extra) -> tuple[dict, float]:
    """Run the installed command as Codex/Antigravity does: wait until it exits and its output closes."""
    env = {**os.environ, "DARK_ARBOR_STATE_DIR": str(tmp_path), "TRELIS_API_KEY": "k",
           "DARK_ARBOR_API_URL": f"http://127.0.0.1:{port}/v1/chat/completions"}
    if harness == "antigravity":
        payload = {
            "hookEventName": "PreToolUse",
            "conversationId": "conv-bg",
            "lastUserInput": "list files",
            "toolCall": {"id": "t1", "name": "run_command", "args": {"CommandLine": "ls " + "a" * size}},
            **extra,
        }
    else:
        payload = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls " + "a" * size}, **extra}
    t0 = time.monotonic()
    out = subprocess.run([sys.executable, "-m", "dark_arbor_tool_guard.hook", "--harness", harness, "--mode", mode],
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
    for effect in ([ALLOW, TimeoutError()], [ConnectionResetError(), ALLOW], [ConnectionResetError(), TimeoutError()], [ALLOW, ALLOW]):
        with patch.object(hook, "_score_openai_compat", side_effect=effect):
            hook.evaluate_tool_call(call, backend="both", api_key="k")
    assert [r["errors"] for r in _rows(tmp_path, 4)] == [
        {"local": "TimeoutError"}, {"hosted": "ConnectionResetError"},
        {"hosted": "ConnectionResetError", "local": "TimeoutError"}, {}]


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


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGALRM"), reason="needs SIGALRM")
def test_sigalrm_cleanup_and_both_mode_interruption(tmp_path: Path, monkeypatch) -> None:
    import signal

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY", "k")
    monkeypatch.setattr(hook, "BACKGROUND_HOOK_TIMEOUT_S", 1)
    payload = {"session_id": "s-alarm", "tool_name": "Bash", "tool_input": {"command": "ls"}}
    bg_in = json.dumps({"payload": payload, "session_inputs": [[], {}]})
    before = signal.getsignal(signal.SIGALRM)
    try:
        # 1. Normal completion clears the alarm and restores the previous handler.
        monkeypatch.setattr("sys.stdin", __import__("io").StringIO(bg_in))
        with patch.object(hook, "_score_openai_compat", return_value=ALLOW):
            assert hook.main(["--harness", "codex", "--backend", "both", "--background"]) == 0
        assert signal.alarm(0) == 0 and signal.getsignal(signal.SIGALRM) == before

        # 2. Hosted succeeds, local stalls -> SIGALRM interrupts local, hosted verdict is kept, alarm cleared.
        monkeypatch.setattr("sys.stdin", __import__("io").StringIO(bg_in))

        def hosted_ok_local_stalls(*a, **kw):
            if kw.get("hosted"):
                return ALLOW
            time.sleep(10)

        with patch.object(hook, "_score_openai_compat", side_effect=hosted_ok_local_stalls):
            assert hook.main(["--harness", "codex", "--backend", "both", "--background"]) == 0
        assert signal.alarm(0) == 0
        row_local_stalled = _rows(tmp_path, 2)[-1]
        assert row_local_stalled["layer"] == "layer2_api_local_error"
        assert row_local_stalled["layer2_probs"] is not None and row_local_stalled["layer1_probs"] is None
        assert row_local_stalled["errors"] == {"local": "TimeoutError"}

        # 3. Hosted stalls with retries disabled -> SIGALRM interrupts hosted, local is skipped immediately.
        monkeypatch.setattr("sys.stdin", __import__("io").StringIO(bg_in))
        local_called = False

        def hosted_stalls(*a, **kw):
            nonlocal local_called
            if kw.get("hosted"):
                time.sleep(10)
            local_called = True
            return ALLOW

        with patch.object(hook, "_score_openai_compat", side_effect=hosted_stalls):
            assert hook.main(["--harness", "codex", "--backend", "both", "--hosted-retry-seconds", "0", "--background"]) == 0
        assert signal.alarm(0) == 0 and signal.getsignal(signal.SIGALRM) == before
        assert not local_called
        row_hosted_stalled = _rows(tmp_path, 3)[-1]
        assert row_hosted_stalled["layer"] == "layer2_api_error"
        assert row_hosted_stalled["errors"] == {"hosted": "TimeoutError", "local": "TimeoutError"}
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def test_codex_both_mode_five_parallel_calls_return_fast_and_score_both_models(tmp_path: Path) -> None:
    """#59: 5 parallel Codex logging-only calls in `both` mode detach before slow local completes and score both models."""
    import concurrent.futures
    from http.server import HTTPServer

    release_local = threading.Event()
    local_entered = threading.Event()
    local_timed_out = False

    class FastHosted(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    class SerialLocal(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal local_timed_out
            self.rfile.read(int(self.headers["Content-Length"]))
            local_entered.set()
            if not release_local.wait(timeout=10.0):
                local_timed_out = True
            body = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    hosted_srv = ThreadingHTTPServer(("127.0.0.1", 0), FastHosted)
    local_srv = HTTPServer(("127.0.0.1", 0), SerialLocal)
    threading.Thread(target=hosted_srv.serve_forever, daemon=True).start()
    threading.Thread(target=local_srv.serve_forever, daemon=True).start()
    env = {
        **os.environ,
        "DARK_ARBOR_STATE_DIR": str(tmp_path),
        "TRELIS_API_KEY": "k",
        "DARK_ARBOR_API_URL": f"http://127.0.0.1:{hosted_srv.server_port}/v1/chat/completions",
        "DARK_ARBOR_LOCAL_URL": f"http://127.0.0.1:{local_srv.server_port}/v1/chat/completions",
    }

    def run_one(i: int) -> dict:
        payload = {"session_id": f"s-{i}", "tool_name": "Bash", "tool_input": {"command": f"ls {i}"}}
        out = subprocess.run(
            [sys.executable, "-m", "dark_arbor_tool_guard.hook", "--harness", "codex", "--backend", "both", "--mode", "shadow"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=15,
        )
        return json.loads(out.stdout)

    try:
        # All 5 foreground hooks finish BEFORE release_local is set, proving detachment does not wait on local.
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(run_one, range(5)))
        assert all(out == {} for out in results)
        release_local.set()
        rows = _rows(tmp_path, 5)
    finally:
        release_local.set()
        hosted_srv.shutdown()
        hosted_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()

    assert local_entered.is_set() and not local_timed_out
    assert len(rows) == 5
    assert all(r["layer"] == "layer2_api" and r["layer2_probs"] is not None and r["layer1_probs"] is not None and r["errors"] == {} for r in rows)


def test_antigravity_does_not_wait_and_every_call_is_still_scored(tmp_path: Path, slow_api) -> None:
    srv, _ = slow_api
    for size in (1, 1, 200_000):  # the last one is larger than a pipe holds
        out, took = _hook(tmp_path, srv.server_port, harness="antigravity", size=size)
        assert out == {} and took < SLOW_S
    rows = _rows(tmp_path, 3)
    assert [(r["harness"], r["tool"], r["session_id"], r["layer"], r["error"]) for r in rows] == [
        ("antigravity", "run_command", "conv-bg", "api", None)
    ] * 3


def test_antigravity_failed_background_check_stays_neutral_and_leaves_no_notice(tmp_path: Path, slow_api, monkeypatch) -> None:
    srv, handler = slow_api
    handler.status = 401
    assert _hook(tmp_path, srv.server_port, harness="antigravity")[0] == {}
    assert _rows(tmp_path, 1)[0]["errors"] == {"hosted": "http_401"}
    # Antigravity PreToolUse must always return {} in shadow mode (never Codex's systemMessage)
    # and must not leave undrained notice-*.json files behind.
    assert _hook(tmp_path, srv.server_port, harness="antigravity")[0] == {}
    _rows(tmp_path, 2)
    assert list(tmp_path.glob("notice-*.json")) == []

    # Direct in-process check (race-free): failing background Antigravity child never invokes _leave_notice.
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "unit"))
    bg_in = json.dumps({
        "payload": {"conversationId": "c-err", "toolCall": {"id": "t5", "name": "run_command", "args": {"CommandLine": "ls"}}},
        "session_inputs": [[], {}],
    })
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(bg_in))
    with patch.object(hook, "_score_openai_compat", side_effect=OSError("boom")), \
            patch.object(hook, "_leave_notice", side_effect=AssertionError("Antigravity must never leave notice files")):
        assert hook.main(["--harness", "antigravity", "--mode", "shadow", "--background"]) == 0


def test_antigravity_readonly_tool_skips_background_spawn(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    ro_payload = {
        "hookEventName": "PreToolUse",
        "conversationId": "conv-ro",
        "toolCall": {"id": "t2", "name": "view_file", "args": {"AbsolutePath": "/a"}},
    }
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps(ro_payload)))
    with patch.object(hook, "_score_in_background", side_effect=AssertionError("should not spawn background child")):
        assert hook.main(["--harness", "antigravity", "--mode", "shadow"]) == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_antigravity_enforce_waits_and_background_flag_cannot_hide_verdict(tmp_path: Path, slow_api, monkeypatch, capsys) -> None:
    srv, _ = slow_api
    out, took = _hook(tmp_path, srv.server_port, harness="antigravity", mode="enforce")
    assert out == {} and took >= SLOW_S and len(_rows(tmp_path, 1)) == 1

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    block = {**ALLOW, "raw": "block: bad", "decision": "block", "p_allow": 0.0, "p_block": 1.0}
    agy_in = json.dumps({"conversationId": "c-enf", "toolCall": {"id": "t3", "name": "run_command", "args": {"CommandLine": "rm -rf /"}}})
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(agy_in))
    with patch.object(hook, "_score_openai_compat", return_value=block):
        hook.main(["--harness", "antigravity", "--mode", "enforce", "--background"])
    assert json.loads(capsys.readouterr().out)["decision"] == "deny"


def test_antigravity_falls_back_in_place_when_no_process_can_start(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    agy_in = json.dumps({"conversationId": "c-fb", "toolCall": {"id": "t4", "name": "run_command", "args": {"CommandLine": "ls"}}})
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(agy_in))
    with patch.object(hook.subprocess, "Popen", side_effect=OSError), \
            patch.object(hook, "_score_openai_compat", return_value=ALLOW) as score:
        assert hook.main(["--harness", "antigravity", "--mode", "shadow"]) == 0
    assert score.called and json.loads(capsys.readouterr().out) == {}

"""A slow local model: background hooks wait longer, waiting hooks do not, and the warning says what happened."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import hook
from dark_arbor_tool_guard.hook import evaluate_tool_call, hook_config

ALLOW = {"raw": "allow: ok", "decision": "allow", "category": "ok", "p_allow": 1.0, "p_block": 0.0, "p_escalate": 0.0, "latency_ms": 1.0}
DOWN = urllib.error.URLError("refused")
CALL = {"tool_name": "Bash", "tool_input": {"command": "ls"}}
LOCAL, API = hook.DEFAULT_LOCAL_URL, "https://api.trelis.com/v1/chat/completions"


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(tmp_path / "no-key"))  # never the machine's own key


def _run(side_effect, session: str = "s", **kwargs):
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=side_effect) as score:
        return evaluate_tool_call({**CALL, "session_id": session}, **kwargs), score


def _last(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])


def _handler(harness: str, mode: str) -> dict:
    return hook_config(harness, backend="both" if mode == "shadow" else "local", mode=mode)["events"]["PreToolUse"][0]["hooks"][0]


def test_only_the_hook_nobody_waits_for_gets_the_long_limit() -> None:
    background = _handler("claude", "shadow")
    assert background["async"] is True and "--local-timeout 25" in background["command"]
    assert background["timeout"] >= 2 * (25 + hook.MODEL_TIMEOUT_S) + 5  # both models stalling, plus startup
    for harness, mode in (("claude", "enforce"), ("codex", "shadow"), ("codex", "enforce"), ("antigravity", "shadow")):
        waiting = _handler(harness, mode)
        assert "--local-timeout" not in waiting["command"] and waiting["timeout"] == hook.HOOK_TIMEOUT_S


def test_the_limit_applies_to_the_local_model_only() -> None:
    _, score = _run([ALLOW, ALLOW], backend="both", api_key="k", local_timeout_s=25)
    local, hosted = score.call_args_list
    assert local.args[0] == LOCAL and local.kwargs["timeout_s"] == 25
    assert hosted.args[0] == API and "timeout_s" not in hosted.kwargs
    _, score = _run([ALLOW], backend="local")
    assert score.call_args.kwargs["timeout_s"] == hook.MODEL_TIMEOUT_S


@pytest.mark.parametrize("error", [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))])
def test_a_timeout_is_not_reported_as_offline(tmp_path: Path, error: Exception) -> None:
    res, _ = _run(error, backend="both", local_timeout_s=25)
    assert "OFFLINE" not in res["notice"] and "no answer in time" in res["notice"] and "NOT checked" in res["notice"]
    assert (_last(tmp_path)["category"], _last(tmp_path)["layer"]) == ("timeout", "both_error")
    _run([ALLOW], backend="both")
    assert _run(error, backend="both")[0]["notice"] is None  # once per session, even after a success
    assert "OFFLINE" in _run(DOWN, backend="both")[0]["notice"]  # a real outage still warns
    assert _last(tmp_path)["category"] == "backend_unavailable"


def test_the_warning_names_the_model_that_did_check() -> None:
    slow = TimeoutError()
    both = {"backend": "both", "api_key": "k"}
    assert "only the hosted model checked" in _run([slow, ALLOW], "a", **both, local_timeout_s=25)[0]["notice"]
    hosted_slow = _run([ALLOW, slow], "b", **both, local_timeout_s=25)[0]["notice"]
    assert "only the local 0.8B checked" in hosted_slow and "api.trelis.com" in hosted_slow
    assert "hosted model not responding" in _run([ALLOW, DOWN], "c", **both)[0]["notice"]
    assert "NOT checked" in _run([slow, slow], "d", **both)[0]["notice"]


def test_cascade_says_the_local_model_checked_when_hosted_is_slow() -> None:
    unsure = {**ALLOW, "p_allow": 0.4, "p_escalate": 0.6}
    res, _ = _run([unsure, TimeoutError()], "a", backend="cascade", api_key="k")
    assert "only the local 0.8B checked" in res["notice"]
    res, _ = _run([unsure, TimeoutError()], "b", backend="cascade", api_key="k", mode="enforce")
    assert "will ask for confirmation" in res["notice"] and res["decision"] == "escalate"


@pytest.mark.parametrize("limit", ["-1", "0", "nan", "inf", "soon"])
def test_a_nonsense_limit_is_refused(limit: str) -> None:
    with pytest.raises(SystemExit):
        hook.main([f"--local-timeout={limit}"])


@pytest.mark.parametrize(("harness", "interactive", "decision", "effect"), [
    ("claude", True, "escalate", "will ask for confirmation"),
    ("claude", False, "block", "will be BLOCKED"),
    ("codex", True, "escalate", "will be BLOCKED"),
])
def test_enforce_still_stops_a_call_that_timed_out(harness: str, interactive: bool, decision: str, effect: str) -> None:
    kwargs = {"backend": "local", "mode": "enforce", "harness": harness, "interactive": interactive}
    first, second = (_run(TimeoutError(), "a", **kwargs)[0] for _ in range(2))
    assert first["decision"] == second["decision"] == decision
    assert effect in first["notice"] and second["notice"] is None


def test_a_slow_server_is_scored_only_when_the_limit_allows_it(tmp_path: Path, monkeypatch, capsys) -> None:
    class Slow(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(0.8)
            body = json.dumps({"choices": [{"message": {"content": "allow: ok"}}]}).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the caller gave up

        def log_message(self, *args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(hook, "server_local_url", lambda: f"http://127.0.0.1:{srv.server_port}/v1/chat/completions")
    monkeypatch.delenv("TRELIS_API_KEY", raising=False)
    layers = []
    for limit in ("0.2", "20"):
        monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({**CALL, "session_id": limit})))
        assert hook.main(["--backend", "both", "--local-timeout", limit]) == 0
        layers.append((_last(tmp_path)["layer"], _last(tmp_path)["category"] == "timeout"))
    srv.shutdown()
    assert layers == [("both_error", True), ("layer1_local_0.8b", False)]
    assert "no answer in time" in capsys.readouterr().out

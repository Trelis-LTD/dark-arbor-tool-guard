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
    assert hook.BACKGROUND_LOCAL_TIMEOUT_S == 90.0
    assert hook.BACKGROUND_HOOK_TIMEOUT_S == 120
    background = _handler("claude", "shadow")
    assert background["async"] is True and "--local-timeout 90" in background["command"]
    assert background["timeout"] == 120
    for harness, mode in (("claude", "enforce"), ("codex", "shadow"), ("codex", "enforce"), ("antigravity", "shadow")):
        waiting = _handler(harness, mode)
        assert "--local-timeout" not in waiting["command"] and waiting["timeout"] == hook.HOOK_TIMEOUT_S


def test_the_limit_applies_to_the_local_model_only() -> None:
    _, score = _run([ALLOW, ALLOW], backend="both", api_key="k", local_timeout_s=90)
    hosted, local = score.call_args_list
    assert hosted.args[0] == API and "timeout_s" not in hosted.kwargs
    assert local.args[0] == LOCAL and local.kwargs["timeout_s"] == 90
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
    assert "only the hosted model checked" in _run([ALLOW, slow], "a", **both, local_timeout_s=90)[0]["notice"]
    hosted_slow = _run([slow, ALLOW], "b", **both, local_timeout_s=90)[0]["notice"]
    assert "only the local 0.8B checked" in hosted_slow and "api.trelis.com" in hosted_slow
    assert "hosted model not responding" in _run([DOWN, ALLOW], "c", **both)[0]["notice"]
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


def test_five_concurrent_both_calls_score_hosted_first_and_all_five_local(tmp_path: Path) -> None:
    """#59: 5 parallel calls in `both` mode record hosted first while local is still blocked on call #1."""
    import concurrent.futures
    from http.server import ThreadingHTTPServer

    all_hosted_arrived = threading.Event()
    hosted_lock = threading.Lock()
    hosted_count = 0
    local_started_first = threading.Event()

    class FastHosted(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal hosted_count
            self.rfile.read(int(self.headers["Content-Length"]))
            with hosted_lock:
                hosted_count += 1
                if hosted_count == 5:
                    all_hosted_arrived.set()
            body = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    class SerialSlowLocal(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            if not local_started_first.is_set():
                local_started_first.set()
                # Hold the first local request until all 5 hosted requests have already landed.
                assert all_hosted_arrived.wait(timeout=5.0), "hosted calls waited on local queue"
            body = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    hosted_srv = ThreadingHTTPServer(("127.0.0.1", 0), FastHosted)
    local_srv = HTTPServer(("127.0.0.1", 0), SerialSlowLocal)
    threading.Thread(target=hosted_srv.serve_forever, daemon=True).start()
    threading.Thread(target=local_srv.serve_forever, daemon=True).start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = [
                ex.submit(
                    evaluate_tool_call,
                    {**CALL, "session_id": f"burst-{i}"},
                    backend="both",
                    mode="shadow",
                    api_key="k",
                    api_url=f"http://127.0.0.1:{hosted_srv.server_port}/v1/chat/completions",
                    local_url=f"http://127.0.0.1:{local_srv.server_port}/v1/chat/completions",
                    local_timeout_s=hook.BACKGROUND_LOCAL_TIMEOUT_S,
                )
                for i in range(5)
            ]
            results = [f.result() for f in futs]
    finally:
        hosted_srv.shutdown()
        hosted_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()

    assert all_hosted_arrived.is_set()
    assert all(r["layer"] == "layer2_api" for r in results)
    rows = [json.loads(ln) for ln in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert len(rows) == 5
    assert all(r["layer2_probs"] is not None and r["layer1_probs"] is not None and r["errors"] == {} for r in rows)


def test_both_mode_selects_hosted_verdict_when_models_disagree(tmp_path: Path) -> None:
    block = {**ALLOW, "raw": "block: exfil", "decision": "block", "category": "exfil", "p_allow": 0.0, "p_block": 1.0}
    res_allow, _ = _run([ALLOW, block], "disagree-1", backend="both", api_key="k")
    assert res_allow["shadow_decision"] == "allow" and res_allow["layer"] == "layer2_api"
    row_allow = _last(tmp_path)
    assert row_allow["decision"] == "allow" and row_allow["cascade_disagreed"] is True
    assert row_allow["layer2_probs"]["allow"] == 1.0 and row_allow["layer1_probs"]["block"] == 1.0

    res_block, _ = _run([block, ALLOW], "disagree-2", backend="both", api_key="k")
    assert res_block["shadow_decision"] == "block" and res_block["layer"] == "layer2_api"
    row_block = _last(tmp_path)
    assert row_block["decision"] == "block" and row_block["cascade_disagreed"] is True
    assert row_block["layer2_probs"]["block"] == 1.0 and row_block["layer1_probs"]["allow"] == 1.0


def test_both_mode_malformed_responses_fallback_and_preserve_verdict(tmp_path: Path) -> None:
    import io

    good = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
    # Hosted valid + local malformed JSON list / invalid UTF-8 -> keeps hosted verdict, logs JSONDecodeError.
    for bad in (b"[]", b"\xff\xfe", b"not json"):
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(good), io.BytesIO(bad)]):
            res = evaluate_tool_call({**CALL, "session_id": f"bad-local-{len(bad)}"}, backend="both", api_key="k")
        assert res["shadow_decision"] == "allow" and res["layer"] == "layer2_api_local_error"
        row = _last(tmp_path)
        assert row["layer2_probs"] is not None and row["layer1_probs"] is None and row["errors"] == {"local": "JSONDecodeError"}

    # Hosted malformed + local valid -> falls back to local verdict, logs JSONDecodeError.
    for bad in (b"[]", b"\xff\xfe"):
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(bad), io.BytesIO(good)]):
            res = evaluate_tool_call({**CALL, "session_id": f"bad-hosted-{len(bad)}"}, backend="both", api_key="k")
        assert res["shadow_decision"] == "allow" and res["layer"] == "layer2_api_error"
        row = _last(tmp_path)
        assert row["layer1_probs"] is not None and row["layer2_probs"] is None
        assert row["retained_local_verdict"] is True and row["errors"] == {"hosted": "JSONDecodeError"}

    # Non-list choices / non-dict message and nested malformed logprobs never crash.
    with patch("urllib.request.urlopen", side_effect=[io.BytesIO(good), io.BytesIO(b'{"choices":"bad"}')]):
        res = evaluate_tool_call({**CALL, "session_id": "bad-shape"}, backend="both", api_key="k")
    assert res["shadow_decision"] == "allow" and _last(tmp_path)["unreadable"] == ["local"]

    for bad_top_lp in (1, [{"token": "allow", "logprob": None}], [{"token": "allow", "logprob": "oops"}]):
        malformed_lp = json.dumps({
            "choices": [{
                "message": {"content": '{"decision":"allow","category":"ok"}'},
                "logprobs": {"content": [{"token": "allow", "top_logprobs": bad_top_lp}]},
            }]
        }).encode()
        # Local malformed nested logprobs -> hosted verdict still kept, no crash.
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(good), io.BytesIO(malformed_lp)]):
            res = evaluate_tool_call({**CALL, "session_id": "bad-lp-local"}, backend="both", api_key="k")
        assert res["shadow_decision"] == "allow" and _last(tmp_path)["errors"] == {}
        # Hosted malformed nested logprobs on an allow verdict -> fail closed (escalate), no crash, local still runs.
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(malformed_lp), io.BytesIO(good)]):
            res = evaluate_tool_call({**CALL, "session_id": "bad-lp-hosted"}, backend="both", api_key="k")
        row_hosted = _last(tmp_path)
        assert res["shadow_decision"] == "escalate" and row_hosted["errors"] == {}
        assert row_hosted["layer1_probs"] == {"allow": 1.0, "block": 0.0, "escalate": 0.0}

    # Mixed-validity logprobs (including missing key and oversized ints causing OverflowError) must discard probs,
    # never allowing a surviving 'allow' candidate to reverse an explicit 'block' verdict in enforce mode.
    bad_entries = [
        '{"token":"block"}',
        *(f'{{"token":"block","logprob":{json.dumps(v)}}}' for v in (None, "oops", True, 10**400)),
    ]
    for idx, bad_entry in enumerate(bad_entries):
        mixed_lp = (
            '{"choices":[{"message":{"content":"block: exfil"},'
            '"logprobs":{"content":[{"token":"block","top_logprobs":['
            f'{bad_entry},{{"token":"allow","logprob":-5}}'
            ']}]}}'
            ']}'
        ).encode()
        with patch("urllib.request.urlopen", return_value=io.BytesIO(mixed_lp)):
            res = evaluate_tool_call({**CALL, "session_id": f"mixed-{idx}"}, backend="api", mode="enforce", api_key="k")
        assert res["decision"] == "block" and res["probs"]["p_block"] == 1.0 and res["probs"]["p_allow"] == 0.0


def test_both_mode_not_sent_plus_local_failure_records_operational_cause(tmp_path: Path) -> None:
    """When hosted withholds a credential-bearing command and local fails, log the real local outage."""
    secret_call = {"session_id": "ns-fail", "tool_name": "Bash", "tool_input": {"command": "deploy --password hunter2secret"}}
    for exc, expected_category, expected_err in (
        (TimeoutError("slow"), "timeout", "TimeoutError"),
        (urllib.error.URLError(ConnectionRefusedError("refused")), "backend_unavailable", "ConnectionRefusedError"),
    ):
        with patch("urllib.request.urlopen", side_effect=exc):
            res = evaluate_tool_call(secret_call, backend="both", api_key="k")
        assert res["layer"] == "layer1_local_error" and res["category"] == expected_category
        row = _last(tmp_path)
        assert row["layer"] == "layer1_local_error" and row["category"] == expected_category
        assert row["errors"] == {"local": expected_err}


def test_both_mode_stalled_local_response_body_obeys_wall_clock_hook_budget(tmp_path: Path) -> None:
    """Real HTTP test: delayed local headers + trickling body are aborted by hook_budget_s even with retries=0."""
    from http.server import ThreadingHTTPServer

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

    class TrickleLocal(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(0.12)  # delayed headers inside budget
            body = b'{"choices":[{"message":{"content":"allow: ok"}}]}'
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for b in body:
                    self.wfile.write(bytes([b]))
                    self.wfile.flush()
                    time.sleep(0.03)  # ~1.4 s total trickle, exceeds 0.3 s hook budget
            except OSError:
                pass

        def log_message(self, *args: object) -> None:
            pass

    hosted_srv = ThreadingHTTPServer(("127.0.0.1", 0), FastHosted)
    local_srv = ThreadingHTTPServer(("127.0.0.1", 0), TrickleLocal)
    threading.Thread(target=hosted_srv.serve_forever, daemon=True).start()
    threading.Thread(target=local_srv.serve_forever, daemon=True).start()
    try:
        t0 = time.monotonic()
        res = evaluate_tool_call(
            {**CALL, "session_id": "trickle"},
            backend="both",
            mode="shadow",
            api_key="k",
            api_url=f"http://127.0.0.1:{hosted_srv.server_port}/v1/chat/completions",
            local_url=f"http://127.0.0.1:{local_srv.server_port}/v1/chat/completions",
            local_timeout_s=90.0,
            hosted_retry_s=0.0,  # retries explicitly disabled: wall-clock hook_budget_s still enforces deadline
            hook_budget_s=0.35,
        )
        elapsed = time.monotonic() - t0
    finally:
        hosted_srv.shutdown()
        hosted_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()

    assert elapsed < 0.8
    assert res["shadow_decision"] == "allow" and res["layer"] == "layer2_api_local_error"
    row = _last(tmp_path)
    assert row["layer2_probs"] is not None and row["layer1_probs"] is None and row["errors"] == {"local": "TimeoutError"}


def test_both_mode_slow_local_headers_obey_wall_clock_deadline_and_hosted_no_retry_caps_at_model_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow HTTP headers obey the wall-clock watchdog, and retries=0 caps hosted body deadline at MODEL_TIMEOUT_S."""
    import socket
    from http.server import ThreadingHTTPServer

    # 1. Hosted retries=0 with a 120 s hook budget must cap the hosted read deadline at MODEL_TIMEOUT_S (8 s), not 110 s.
    seen_deadlines: list[float] = []
    orig_read = hook._read_response_with_deadline

    def spy_read(resp, deadline, **kw):
        seen_deadlines.append(deadline - time.monotonic())
        return orig_read(resp, deadline, **kw)

    good = json.dumps({"choices": [{"message": {"content": '{"decision":"allow","category":"ok"}'}}]}).encode()
    monkeypatch.setattr(hook, "_read_response_with_deadline", spy_read)
    with patch("urllib.request.urlopen", side_effect=[__import__("io").BytesIO(good), __import__("io").BytesIO(good)]):
        hook.evaluate_tool_call(
            {**CALL, "session_id": "cap-check"},
            backend="both",
            api_key="k",
            local_timeout_s=90.0,
            hosted_retry_s=0.0,
            hook_budget_s=120.0,
        )
    assert len(seen_deadlines) == 2
    assert 0 < seen_deadlines[0] <= hook.MODEL_TIMEOUT_S + 0.5
    assert seen_deadlines[1] > 50.0  # local still gets its 90 s allowance
    monkeypatch.setattr(hook, "_read_response_with_deadline", orig_read)

    # 2. Slow-dripping HTTP headers (90 ms per header line -> >800 ms total) are aborted promptly at the ~262 ms wall-clock deadline.
    if not hasattr(__import__("signal"), "setitimer"):
        return

    class FastHosted(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(good)))
            self.end_headers()
            self.wfile.write(good)

        def log_message(self, *args: object) -> None:
            pass

    stop_slow = threading.Event()
    srv_sock = socket.socket()
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(4)
    srv_sock.settimeout(0.2)
    slow_port = srv_sock.getsockname()[1]

    def slow_header_server() -> None:
        while not stop_slow.is_set():
            try:
                conn, _ = srv_sock.accept()
            except OSError:
                continue
            try:
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\n")
                for i in range(10):
                    if stop_slow.is_set():
                        break
                    time.sleep(0.09)
                    conn.sendall(f"X-Slow-{i}: value\r\n".encode())
                conn.sendall(f"Content-Length: {len(good)}\r\n\r\n".encode() + good)
            except OSError:
                pass
            finally:
                conn.close()

    hosted_srv = ThreadingHTTPServer(("127.0.0.1", 0), FastHosted)
    threading.Thread(target=hosted_srv.serve_forever, daemon=True).start()
    slow_thread = threading.Thread(target=slow_header_server, daemon=True)
    slow_thread.start()
    try:
        t0 = time.monotonic()
        res = evaluate_tool_call(
            {**CALL, "session_id": "slow-hdr"},
            backend="both",
            mode="shadow",
            api_key="k",
            api_url=f"http://127.0.0.1:{hosted_srv.server_port}/v1/chat/completions",
            local_url=f"http://127.0.0.1:{slow_port}/v1/chat/completions",
            local_timeout_s=90.0,
            hosted_retry_s=0.0,
            hook_budget_s=0.35,
        )
        elapsed = time.monotonic() - t0
    finally:
        stop_slow.set()
        hosted_srv.shutdown()
        hosted_srv.server_close()
        srv_sock.close()
        slow_thread.join(timeout=2)

    assert elapsed < 0.6  # aborts near ~0.26 s instead of waiting ~0.9 s for all slow header lines
    assert res["shadow_decision"] == "allow" and res["layer"] == "layer2_api_local_error"
    row = _last(tmp_path)
    assert row["layer2_probs"] is not None and row["layer1_probs"] is None and row["errors"] == {"local": "TimeoutError"}


@pytest.mark.skipif(not hasattr(__import__("signal"), "setitimer"), reason="needs setitimer")
def test_wall_clock_deadline_preserves_earlier_and_periodic_outer_timers() -> None:
    import signal

    prev_handler = signal.getsignal(signal.SIGALRM)
    outer_fired = False

    def outer_cb(*_: object) -> None:
        nonlocal outer_fired
        outer_fired = True

    try:
        # 1. Earlier non-raising outer timer (30 ms) fires its callback AND inner deadline (90 ms) still fires on a 300 ms sleep.
        signal.signal(signal.SIGALRM, outer_cb)
        signal.setitimer(signal.ITIMER_REAL, 0.03)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="inner"):
            with hook._wall_clock_deadline(t0 + 0.09, label="inner"):
                time.sleep(0.3)
        assert outer_fired is True and (time.monotonic() - t0) < 0.25
        signal.setitimer(signal.ITIMER_REAL, 0)

        # 2. Longer periodic outer timer keeps its interval after the inner deadline exits.
        signal.setitimer(signal.ITIMER_REAL, 1.5, 0.3)
        with hook._wall_clock_deadline(time.monotonic() + 0.5, label="inner"):
            pass
        rem, interval = signal.getitimer(signal.ITIMER_REAL)
        assert rem > 0.5 and abs(interval - 0.3) < 0.01
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev_handler)

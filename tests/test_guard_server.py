"""Tests for Dark Arbor Tool Guard local-server supervision (launchd) and live/offline visibility."""

from __future__ import annotations

import json
import os
import plistlib
import socket
import subprocess
import sys
import threading
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import __version__, server
from dark_arbor_tool_guard.cli import guard_status, install_harnesses, uninstall_harnesses
from dark_arbor_tool_guard.hook import evaluate_tool_call, format_harness_response, session_banner

ALLOW = {"raw": "allow", "p_allow": 0.97, "p_block": 0.01, "p_escalate": 0.02, "latency_ms": 15.0}
DOWN = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))


@pytest.fixture(autouse=True)
def _never_touch_this_machine(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "isolated-state"))
    monkeypatch.setenv("DARK_ARBOR_LOCAL_URL", "http://127.0.0.1:9/v1/chat/completions")
    which = server.shutil.which  # systemd may be missing where the tests run
    monkeypatch.setattr(server.shutil, "which", lambda name: "/bin/systemctl" if name == "systemctl" else which(name))


@contextmanager
def _fake_llama(health_status: int):
    """Tiny stand-in for llama-server's /health endpoint; yields its chat-completions URL."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(health_status if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def health_server():
    with _fake_llama(200) as url:
        yield url


@pytest.fixture
def loading_server():
    """llama-server answers /health with 503 while it is still loading the model."""
    with _fake_llama(503) as url:
        yield url


@pytest.fixture
def non_http_server():
    """Something that is not HTTP squatting on the port."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.sendall(b"SSH-2.0-not-http\r\n")
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/v1/chat/completions"
    sock.close()


DEAD_URL = "http://127.0.0.1:9/v1/chat/completions"
DEAD_PORT = 9


class FakeRunner:
    """Fake launchctl: tracks whether the agent is loaded; bootstrap can fail with given exit codes."""

    def __init__(self, bootstrap_codes=(), loaded=False):
        self.calls: list[list[str]] = []
        self.bootstrap_codes = list(bootstrap_codes)
        self.loaded = loaded

    def __call__(self, cmd, **kw):
        cmd = list(cmd)
        self.calls.append(cmd)
        rc, err = 0, ""
        if cmd[1] == "print":
            rc = 0 if self.loaded else 113
        elif cmd[1] == "bootout":
            rc, self.loaded = (0 if self.loaded else 3), False
        elif cmd[1] == "bootstrap":
            rc = self.bootstrap_codes.pop(0) if self.bootstrap_codes else 0
            if rc:
                err = f"Bootstrap failed: {rc}: Input/output error"
            else:
                self.loaded = True
        return SimpleNamespace(returncode=rc, stdout="", stderr=err)

    def verbs(self):
        return [c[1] for c in self.calls]


def _model(tmp_path: Path) -> Path:
    m = tmp_path / "dark-arbor-tool-guard-0.8b.Q4_K_M.gguf"
    m.write_bytes(b"GGUF")
    return m


# --- server health -----------------------------------------------------------------

def test_server_health_live_and_unreachable(health_server) -> None:
    assert server.server_is_live(health_server) is True
    assert server.server_is_live(DEAD_URL) is False


# --- launchd supervision --------------------------------------------------------------

def test_plist_keeps_server_alive_with_absolute_paths(tmp_path: Path) -> None:
    model = _model(tmp_path)
    pl = server.server_plist(model, llama_server="/opt/homebrew/bin/llama-server", port=18421, log_path=tmp_path / "s.log")
    assert pl["Label"] == server.LABEL
    assert pl["RunAtLoad"] is True and pl["KeepAlive"] is True
    args = pl["ProgramArguments"]
    assert args[0] == "/opt/homebrew/bin/llama-server"
    assert args[args.index("-m") + 1] == str(model.resolve())
    assert args[args.index("--port") + 1] == "18421"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("-c") + 1] == "8192"


def test_plist_and_install_server_support_custom_ctx_size(tmp_path: Path) -> None:
    model = _model(tmp_path)
    pl = server.server_plist(
        model,
        llama_server="/opt/homebrew/bin/llama-server",
        port=18421,
        log_path=tmp_path / "s.log",
        ctx_size=16384,
    )
    args = pl["ProgramArguments"]
    assert args[args.index("-c") + 1] == "16384"

    run = FakeRunner()
    res = server.install_server(
        model,
        home=tmp_path,
        llama_server="/x/llama-server",
        runner=run,
        platform="darwin",
        port=DEAD_PORT,
        ctx_size=12288,
        sleep=lambda s: None,
    )
    assert res["ctx_size"] == 12288
    plist_path = tmp_path / "Library" / "LaunchAgents" / f"{server.LABEL}.plist"
    written = plistlib.loads(plist_path.read_bytes())["ProgramArguments"]
    assert written[written.index("-c") + 1] == "12288"

    with pytest.raises(ValueError):
        server.server_plist(model, llama_server="/x/llama-server", port=18421, log_path=tmp_path / "s.log", ctx_size=0)


def test_cli_passes_default_and_custom_ctx_size(tmp_path: Path, monkeypatch) -> None:
    from dark_arbor_tool_guard.cli import main

    model = _model(tmp_path)
    seen: list[int] = []

    def fake_install_server(m, *, ctx_size=server.DEFAULT_CTX_SIZE, dry_run=False, **kw):
        seen.append(ctx_size)
        return {"installed": True, "ctx_size": ctx_size, "dry_run": dry_run}

    monkeypatch.setenv("HOME", str(tmp_path))
    with patch("dark_arbor_tool_guard.server.install_server", side_effect=fake_install_server):
        assert main(["server", "install", "--model", str(model), "--dry-run"]) == 0
        assert main(["server", "install", "--model", str(model), "--ctx-size", "16384", "--dry-run"]) == 0
        assert main(["install", "--harness", "claude", "--backend", "local", "--model", str(model),
                     "--ctx-size", "4096", "--dry-run"]) == 0
    assert seen == [8192, 16384, 4096]


def test_install_server_writes_plist_and_bootstraps(tmp_path: Path) -> None:
    run = FakeRunner()
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run,
                                platform="darwin", port=DEAD_PORT, sleep=lambda s: None)
    plist_path = tmp_path / "Library" / "LaunchAgents" / f"{server.LABEL}.plist"
    assert res["installed"] is True and Path(res["plist"]) == plist_path
    assert plistlib.loads(plist_path.read_bytes())["KeepAlive"] is True
    # Reinstall-safe: unload any old copy, then load the new one.
    assert run.verbs().index("bootout") < run.verbs().index("bootstrap")
    assert run.calls[-1][:2] == ["launchctl", "bootstrap"] and run.calls[-1][-1] == str(plist_path)
    assert "warning" not in res


def test_install_server_rejects_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        server.install_server(tmp_path / "nope.gguf", home=tmp_path, llama_server="/x/llama-server", runner=FakeRunner(), platform="darwin")


def test_unsupported_platform_leaves_supervision_to_the_user(tmp_path: Path) -> None:
    run = FakeRunner()
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run, platform="win32")
    assert res["installed"] is False and run.calls == []


def test_linux_install_writes_a_memory_capped_unit(tmp_path: Path) -> None:
    calls = []

    def run(cmd, **_kw):
        calls.append(cmd[2:])
        return SimpleNamespace(returncode=3 if "is-active" in cmd else 0, stdout="", stderr="")

    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run,
                                platform="linux", port=DEAD_PORT)
    unit = Path(res["unit"]).read_text()
    assert server.CACHE_RAM_MIB == 64 and server.CTX_CHECKPOINTS == 4
    assert "MemoryMax=1800M" in unit and "Restart=always" in unit
    assert '"--cache-ram" "64"' in unit and '"--ctx-checkpoints" "4"' in unit
    assert unit.startswith(server.UNIT_MARK)
    assert calls[-3:] == [["daemon-reload"], ["enable", server.UNIT], ["restart", server.UNIT]]
    assert server.server_agent_installed(tmp_path)
    assert server.uninstall_server(home=tmp_path, runner=run, platform="linux")["removed"] is True
    assert not Path(res["unit"]).exists()


@pytest.mark.parametrize("health", [200, 404])
def test_linux_never_replaces_another_server_on_the_port(tmp_path: Path, health: int) -> None:
    """A live model server is the user's own: keep it. Anything else on the port is an error."""
    active = lambda cmd, **_kw: SimpleNamespace(returncode=0, stdout="", stderr="")  # noqa: E731

    def install(port: int):
        return server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=active,
                                     platform="linux", port=port)

    install(DEAD_PORT)
    before = server._unit_path(tmp_path).read_text()
    with _fake_llama(health) as url:
        port = int(url.split(":")[2].split("/")[0])
        if health == 200:
            res = install(port)
            assert res["installed"] is False and "already answers" in res["reason"]
        else:
            with pytest.raises(RuntimeError, match="already serving"):
                install(port)
    assert server._unit_path(tmp_path).read_text() == before


def test_cli_reports_a_failed_server_uninstall_without_a_traceback(tmp_path: Path, monkeypatch, capsys) -> None:
    from dark_arbor_tool_guard import cli

    def refuse(**_kw):
        raise RuntimeError("nothing was stopped")

    monkeypatch.setattr(cli.server, "uninstall_server", refuse)
    monkeypatch.setattr(cli, "uninstall_harnesses", lambda *_a, **_kw: [])
    for argv in (["server", "uninstall"], ["uninstall"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 1 and "nothing was stopped" in capsys.readouterr().err


def test_linux_unit_uses_an_absolute_llama_server_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    run = lambda cmd, **_kw: SimpleNamespace(returncode=3 if "is-active" in cmd else 0, stdout="", stderr="")  # noqa: E731
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="bin/llama-server", runner=run,
                                platform="linux", port=DEAD_PORT)
    assert f'ExecStart="{tmp_path}/bin/llama-server"' in Path(res["unit"]).read_text()


def test_linux_unit_follows_a_custom_config_folder(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert server._unit_path(Path.home()) == tmp_path / "cfg" / "systemd" / "user" / server.UNIT
    assert server._unit_path(tmp_path) == tmp_path / ".config" / "systemd" / "user" / server.UNIT


def test_linux_without_a_user_service_manager_gives_the_command_to_run(tmp_path: Path) -> None:
    no_bus = lambda cmd, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="Failed to connect to bus")  # noqa: E731
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=no_bus, platform="linux")
    assert res["installed"] is False and "--cache-ram 64" in res["hint"] and "--ctx-checkpoints 4" in res["hint"]
    assert not server._unit_path(tmp_path).exists()


def test_linux_without_llama_server_gives_the_command_to_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(server.shutil, "which", lambda _name: None)
    run = FakeRunner()
    res = server.install_server(_model(tmp_path), home=tmp_path, runner=run, platform="linux")
    assert res["installed"] is False and "--cache-ram 64" in res["hint"] and run.calls == []


def test_linux_service_failures_and_foreign_units_are_left_safe(tmp_path: Path) -> None:
    def failing(verb):
        return lambda cmd, **_kw: SimpleNamespace(returncode=1 if verb in cmd or "is-active" in cmd else 0, stdout="", stderr="no")

    def install(runner):
        return server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=runner,
                                     platform="linux", port=DEAD_PORT)

    unit = server._unit_path(tmp_path)
    with pytest.raises(RuntimeError, match="restart"):
        install(failing("restart"))
    assert not unit.exists()  # a failed install leaves nothing behind
    install(failing("none"))
    with pytest.raises(RuntimeError, match="could not stop"):
        server.uninstall_server(home=tmp_path, runner=failing("disable"), platform="linux")
    assert unit.exists()
    calls = []

    def stopped(cmd, **_kw):  # our unit exists but is stopped and disabled
        calls.append(cmd[2])
        return SimpleNamespace(returncode=1 if cmd[2] in ("is-active", "is-enabled") or calls.count("restart") else 0, stdout="", stderr="no")

    with pytest.raises(RuntimeError, match="restart"):
        install(stopped)
    assert calls.count("restart") == 1 and {"stop", "disable"} <= set(calls)  # put back as it was, not started
    system = lambda cmd, **_kw: SimpleNamespace(returncode=0, stdout="/etc/systemd/user/x.service", stderr="")  # noqa: E731
    with pytest.raises(RuntimeError, match="already exists at"):
        install(system)
    with pytest.raises(RuntimeError, match="nothing was stopped"):
        server.uninstall_server(home=tmp_path, runner=system, platform="linux")
    unit.write_text("[Unit]\nDescription=someone else\n")
    assert server.server_agent_installed(tmp_path) is False
    with pytest.raises(RuntimeError, match="not created by this installer"):
        install(failing("none"))
    assert server.uninstall_server(home=tmp_path, runner=failing("none"), platform="linux")["removed"] is False
    assert unit.exists()
    with pytest.raises(RuntimeError, match="control characters"):
        server.server_unit(tmp_path / "a\nb.gguf", llama_server="/x/llama-server", port=1)


def test_status_separates_failed_calls_from_verdicts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    install_harnesses(["claude"], backend="both", home=tmp_path)
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=[DOWN, ALLOW]):
        for sid in ("a", "b"):
            evaluate_tool_call({"session_id": sid, "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="local")
    st = guard_status(tmp_path)
    assert (st["recent_calls"], st["recent_calls_failed"]) == (2, 1)
    assert st["harnesses"]["claude"]["backend"] == "both"


def test_uninstall_server_boots_out_and_removes_plist(tmp_path: Path) -> None:
    run = FakeRunner()
    server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run, platform="darwin")
    res = server.uninstall_server(home=tmp_path, runner=run, platform="darwin")
    assert res["removed"] is True
    assert not (tmp_path / "Library" / "LaunchAgents" / f"{server.LABEL}.plist").exists()
    assert "bootout" in run.verbs()


# --- visibility: session banner -------------------------------------------------------

@pytest.mark.parametrize("mode,word", [("shadow", "logging-only mode"), ("enforce", "enforce mode")])
def test_session_banner_live(health_server, mode, word) -> None:
    msg = session_banner(backend="local", mode=mode, local_url=health_server)["systemMessage"]
    assert "live" in msg and word in msg
    assert "never" not in msg


def test_logging_only_banner_gives_the_enforce_command(health_server) -> None:
    shadow = session_banner(backend="local", mode="shadow", local_url=health_server)["systemMessage"]
    assert "`dark-arbor-tool-guard install --harness claude --backend local --mode enforce`" in shadow
    enforce = session_banner(backend="local", mode="enforce", local_url=health_server)["systemMessage"]
    assert "install" not in enforce
    api = session_banner(backend="api", mode="shadow", api_key="k", harness="codex")["systemMessage"]
    assert "`dark-arbor-tool-guard install --harness codex --mode enforce`" in api


def test_session_banner_offline_is_loud() -> None:
    msg = session_banner(backend="local", mode="shadow", local_url=DEAD_URL)["systemMessage"]
    assert "OFFLINE" in msg and "NOT" in msg and "127.0.0.1:9" in msg


# --- visibility: mid-session outage ---------------------------------------------------

def test_banner_for_both_says_hosted_still_checks_when_local_is_down() -> None:
    from dark_arbor_tool_guard.hook import session_banner as banner
    url = "http://127.0.0.1:9/v1/chat/completions"
    assert "hosted model is still checking" in banner(backend="both", mode="shadow", local_url=url, api_key="k")["systemMessage"]
    assert "NOT being checked" in banner(backend="both", mode="shadow", local_url=url)["systemMessage"]


def test_offline_notice_once_per_session_and_rearms_after_recovery(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    call = {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}}

    def run(side_effect):
        with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=side_effect):
            return format_harness_response("claude", evaluate_tool_call(call, backend="local", mode="shadow"))

    first, second = run(DOWN), run(DOWN)
    assert "OFFLINE" in first["systemMessage"]
    assert "systemMessage" not in second  # no nagging on every call
    assert "systemMessage" not in run([ALLOW])  # recovered: re-arms
    assert "OFFLINE" in run(DOWN)["systemMessage"]  # new outage warns again


def test_shadow_offline_notice_still_grants_no_permission(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=DOWN):
        out = format_harness_response("claude", evaluate_tool_call(
            {"session_id": "s2", "tool_name": "Bash", "tool_input": {}}, backend="local", mode="shadow"))
    assert set(out) == {"systemMessage"}


def test_enforce_offline_notice_rides_along_with_ask(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=DOWN):
        out = format_harness_response("claude", evaluate_tool_call(
            {"session_id": "s3", "tool_name": "Bash", "tool_input": {}}, backend="local", mode="enforce"))
    assert out["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert "OFFLINE" in out["systemMessage"]


# --- CLI wiring -----------------------------------------------------------------------

def test_claude_install_adds_session_banner_and_uninstall_removes_it(tmp_path: Path) -> None:
    install_harnesses(["claude"], backend="local", mode="shadow", home=tmp_path)
    hooks = json.loads((tmp_path / ".claude" / "settings.json").read_text())["hooks"]
    banner = hooks["SessionStart"][-1]["hooks"][0]["command"]
    assert "--event session-start" in banner and "--mode shadow" in banner
    uninstall_harnesses(["claude"], home=tmp_path)
    hooks = json.loads((tmp_path / ".claude" / "settings.json").read_text())["hooks"]
    assert hooks["SessionStart"] == [] and hooks["PreToolUse"] == []


def test_status_reports_server_liveness(tmp_path: Path, monkeypatch, health_server) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("DARK_ARBOR_LOCAL_URL", health_server)
    assert guard_status(home=tmp_path)["local_server"] == "live"
    monkeypatch.setenv("DARK_ARBOR_LOCAL_URL", DEAD_URL)
    st = guard_status(home=tmp_path)
    assert st["local_server"] == "unreachable" and st["server_agent_installed"] is False


# --- review follow-ups ------------------------------------------------------------------

def test_server_state_never_raises(non_http_server, loading_server, health_server) -> None:
    assert server.server_state(non_http_server) == "down"  # BadStatusLine, not OSError
    assert server.server_state("127.0.0.1:18421") == "down"  # no scheme -> ValueError
    assert server.server_state(loading_server) == "starting"  # llama-server 503 while loading
    assert server.server_state(health_server) == "live"


def test_session_banner_says_starting_while_model_loads(loading_server) -> None:
    msg = session_banner(backend="local", mode="shadow", local_url=loading_server)["systemMessage"]
    assert "starting" in msg and "OFFLINE" not in msg


def test_session_banner_survives_non_http_listener(non_http_server) -> None:
    assert "OFFLINE" in session_banner(backend="local", mode="shadow", local_url=non_http_server)["systemMessage"]


def test_session_start_event_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(root), DARK_ARBOR_LOCAL_URL=DEAD_URL, DARK_ARBOR_STATE_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, "-m", "dark_arbor_tool_guard.hook", "--backend", "local", "--mode", "shadow",
                        "--event", "session-start"], input="{}", capture_output=True, text=True, cwd=tmp_path, env=env, timeout=30)
    assert p.returncode == 0, p.stderr
    assert "OFFLINE" in json.loads(p.stdout)["systemMessage"]


def test_offline_wording_matches_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=DOWN):
        shadow = evaluate_tool_call({"session_id": "a", "tool_name": "Bash", "tool_input": {}}, backend="local", mode="shadow")
        enforce = evaluate_tool_call({"session_id": "b", "tool_name": "Bash", "tool_input": {}}, backend="local", mode="enforce")
    assert "NOT being checked" in shadow["notice"]
    assert "ask" in enforce["notice"] and "NOT being checked" not in enforce["notice"]


def test_cascade_api_outage_warns_once_and_says_local_still_checks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    flagged = {"raw": "block", "p_allow": 0.1, "p_block": 0.6, "p_escalate": 0.3, "latency_ms": 10.0}

    def score(url, model, ex, **kw):
        if model == "trelis/dark-arbor":
            raise DOWN
        return flagged if ex["action"]["arguments"]["command"] == "bad" else ALLOW

    msgs = []
    for cmd in ["bad", "ok", "bad", "ok"]:  # benign local successes must not re-arm the API warning
        with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=score):
            res = evaluate_tool_call({"session_id": "c", "tool_name": "Bash", "tool_input": {"command": cmd}},
                                     backend="cascade", mode="shadow", api_key="k")
        msgs.append(format_harness_response("claude", res).get("systemMessage"))
    assert msgs[1:] == [None, None, None]
    assert "escalation API" in msgs[0] and "local" in msgs[0] and "NOT being checked" not in msgs[0]


def test_offline_notice_survives_unusable_state_dir(tmp_path: Path, monkeypatch) -> None:
    not_a_dir = tmp_path / "state"
    not_a_dir.write_text("x")
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(not_a_dir))
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=DOWN):
        res = evaluate_tool_call({"session_id": "d", "tool_name": "Bash", "tool_input": {}}, backend="local", mode="shadow")
    assert "OFFLINE" in res["notice"]  # fail loud, not crash


def test_install_server_retries_bootstrap_race(tmp_path: Path) -> None:
    run = FakeRunner(bootstrap_codes=[5, 37, 0], loaded=True)
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run,
                                platform="darwin", port=DEAD_PORT, sleep=lambda s: None)
    assert res["installed"] is True and run.verbs().count("bootstrap") == 3


def test_install_server_reports_launchctl_stderr(tmp_path: Path) -> None:
    run = FakeRunner(bootstrap_codes=[5] * 10)
    with pytest.raises(RuntimeError, match="Input/output error"):
        server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=run,
                              platform="darwin", port=DEAD_PORT, sleep=lambda s: None)


def test_install_server_warns_when_port_already_served_by_something_else(tmp_path: Path, health_server) -> None:
    port = int(health_server.rsplit(":", 1)[1].split("/")[0])
    res = server.install_server(_model(tmp_path), home=tmp_path, llama_server="/x/llama-server", runner=FakeRunner(),
                                platform="darwin", port=port, sleep=lambda s: None)
    assert "already" in res["warning"]


def test_uninstall_server_boots_out_even_without_plist(tmp_path: Path) -> None:
    run = FakeRunner(loaded=True)
    server.uninstall_server(home=tmp_path, runner=run, platform="darwin")
    assert "bootout" in run.verbs()


def test_cli_install_model_preflight_fails_before_touching_settings(tmp_path: Path, monkeypatch) -> None:
    from dark_arbor_tool_guard.cli import main

    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(SystemExit):
        main(["install", "--harness", "claude", "--backend", "local", "--mode", "shadow", "--model", str(tmp_path / "nope.gguf")])
    assert not (tmp_path / ".claude" / "settings.json").exists()
    with pytest.raises(SystemExit):
        main(["install", "--harness", "claude", "--backend", "api", "--model", str(_model(tmp_path))])
    assert not (tmp_path / ".claude" / "settings.json").exists()


def test_install_server_rejects_missing_model_off_macos_too(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        server.install_server(tmp_path / "nope.gguf", home=tmp_path, runner=FakeRunner(), platform="linux")


def test_ensure_local_model_auto_downloads_caches_and_supports_dry_run(tmp_path: Path, monkeypatch) -> None:
    import io

    monkeypatch.delenv("DARK_ARBOR_STATE_DIR", raising=False)
    calls = {"n": 0}

    class _FakeResp(io.BytesIO):
        headers = {"Content-Length": "12"}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=120):
        calls["n"] += 1
        assert server.DEFAULT_GGUF_FILENAME in req.full_url
        assert req.get_header("User-agent") == f"dark-arbor-tool-guard/{__version__}"
        return _FakeResp(b"GGUF_PAYLOAD")

    # Dry-run reports would_download without hitting network or creating file
    p_dry, would_dl = server.ensure_local_model(None, home=tmp_path, dry_run=True, opener=fake_open)
    assert would_dl is True and calls["n"] == 0 and not p_dry.exists()

    # Real download writes file atomically
    p1, did_dl = server.ensure_local_model(None, home=tmp_path, dry_run=False, opener=fake_open)
    assert did_dl is True and calls["n"] == 1 and p1.read_bytes() == b"GGUF_PAYLOAD"

    # Second call reuses cached file without hitting network
    p2, did_dl2 = server.ensure_local_model(None, home=tmp_path, dry_run=False, opener=fake_open)
    assert p2 == p1 and did_dl2 is False and calls["n"] == 1


def test_install_server_without_model_auto_downloads_on_darwin_and_linux(tmp_path: Path, monkeypatch) -> None:
    import io

    monkeypatch.delenv("DARK_ARBOR_STATE_DIR", raising=False)

    class _FakeResp(io.BytesIO):
        headers = {"Content-Length": "8"}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    # Dry-run on darwin succeeds without downloading
    res_dry = server.install_server(
        None, home=tmp_path, llama_server="/x/llama-server", runner=FakeRunner(),
        platform="darwin", port=DEAD_PORT, dry_run=True, opener=lambda *a, **kw: _FakeResp(b"GGUFDATA"),
    )
    assert res_dry["installed"] is True and res_dry["would_download"] is True

    # Real install on darwin downloads and writes plist pointing to cached GGUF
    run = FakeRunner()
    res = server.install_server(
        None, home=tmp_path, llama_server="/x/llama-server", runner=run,
        platform="darwin", port=DEAD_PORT, opener=lambda *a, **kw: _FakeResp(b"GGUFDATA"),
    )
    assert res["installed"] is True and res["downloaded"] is True
    assert Path(res["model"]).read_bytes() == b"GGUFDATA"

    # Linux reuses cached GGUF and returns llama-server hint
    monkeypatch.setattr(server.shutil, "which", lambda _name: None)
    res_lin = server.install_server(None, home=tmp_path, runner=FakeRunner(), platform="linux")
    assert res_lin["installed"] is False and "llama-server -m" in res_lin["hint"] and "8192" in res_lin["hint"]


def test_ensure_local_model_hf_token_is_unredirected(tmp_path: Path, monkeypatch) -> None:
    import io
    import urllib.request

    monkeypatch.delenv("DARK_ARBOR_STATE_DIR", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    captured: list[urllib.request.Request] = []

    class _FakeResp(io.BytesIO):
        headers = {"Content-Length": "4"}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=120):
        captured.append(req)
        return _FakeResp(b"GGUF")

    server.ensure_local_model(None, home=tmp_path, dry_run=False, opener=fake_open)
    assert len(captured) == 1
    req = captured[0]
    assert req.unredirected_hdrs.get("Authorization") == "Bearer hf_test_secret_token"
    assert "Authorization" not in req.headers
    redirected = urllib.request.HTTPRedirectHandler().redirect_request(
        req, None, 302, "Found", {}, "https://cdn-lfs.example/model.gguf",
    )
    assert redirected is not None
    assert redirected.get_header("Authorization") is None


def test_package_version_matches_pyproject_and_lock() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    uv_lock = (root / "uv.lock").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproject
    assert f'version = "{__version__}"' in uv_lock

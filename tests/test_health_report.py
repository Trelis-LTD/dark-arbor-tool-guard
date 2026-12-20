from __future__ import annotations

import json
import os
import plistlib
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from dark_arbor_tool_guard import cli, health_report, server as guard_server


def test_build_health_payload_is_strictly_counts_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("DARK_ARBOR_HEALTH_MACHINE_ID", raising=False)
    monkeypatch.delenv("DARK_ARBOR_HEALTH_FACTORY", raising=False)
    now = 1_800_000_000.0
    rows = [
        {"ts": now - 100, "harness": "codex", "layer": "api", "decision": "allow",
         "tool": "Bash", "command": "SECRET_CMD_DO_NOT_SEND", "prompt": "PRIVATE_PROMPT"},
        {"ts": now - 80, "harness": "codex", "layer": "api_error", "error": "http_401",
         "command": "ANOTHER_SECRET"},
        {"ts": now - 60, "harness": "claude", "layer": "api_not_sent", "category": "not_sent"},
        {"ts": now - 40, "harness": "codex", "layer": "api_error", "error": "FREEFORM PRIVATE LEAK"},
        {"ts": now - 20, "harness": "antigravity", "layer": "api", "decision": "allow"},
    ]
    (tmp_path / "audit.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    st = cli._guard_health_status(home=tmp_path, now=now)
    payload = health_report.build_health_payload(
        status=st, machine_id="Laptop-01", factory="dark-arbor", ttl_seconds=1800, now=now,
    )
    serialized = json.dumps(payload)
    assert "SECRET" not in serialized
    assert "PRIVATE" not in serialized
    assert str(tmp_path) not in serialized
    assert payload["machine_id"] == "laptop-01"
    assert payload["factory"] == "dark-arbor"
    assert payload["ttl_seconds"] == 1800
    assert payload["window_calls"] == 5
    assert payload["window_scorable_calls"] == 4
    assert payload["window_verdicts"] == 2
    assert payload["window_calls_failed"] == 2
    assert payload["window_verdict_share"] == 0.5
    assert payload["window_errors"] == {"http_401": 1, "unknown": 1}
    assert payload["audit_events"] == 5
    assert payload["last_verdict_at"] == "2027-01-15T07:59:40Z"
    assert payload["last_call_at"] == "2027-01-15T07:59:40Z"
    assert set(payload["harnesses"]) == {"antigravity", "claude", "codex", "gemini"}
    for h in payload["harnesses"].values():
        assert set(h) == {"installed", "mode", "backend"}

    # Even if a caller passes untrusted error labels directly into build_health_payload, allowlist strips them.
    untrusted = health_report.build_health_payload(
        status={"window_errors": {"PRIVATE_PROMPT": 3, "http_502": 1}, "harnesses": {"antigravity": {"last_call": 123.0}}},
        machine_id="box-1",
    )
    assert untrusted["window_errors"] == {"http_502": 1}
    assert untrusted["last_call_at"] == "1970-01-01T00:02:03Z"


def test_validate_report_url_rejects_secrets_queries_and_echo() -> None:
    assert health_report.validate_report_url("https://router.example.com/api/guard/health") == "https://router.example.com/api/guard/health"
    assert health_report.validate_report_url("http://127.0.0.1:8787/api/guard/health") == "http://127.0.0.1:8787/api/guard/health"
    assert health_report.validate_report_url("http://localhost:8787/api/guard/health") == "http://localhost:8787/api/guard/health"
    assert health_report.validate_report_url("http://[::1]:8787/api/guard/health") == "http://[::1]:8787/api/guard/health"

    bad_urls = [
        "",
        "http://router.example.com/api/guard/health",
        "ftp://router.example.com/api/guard/health",
        "https://user:pass@router.example.com/api/guard/health",
        "https://router.example.com/api/guard/health?token=SECRET_QUERY",
        "https://router.example.com/api/guard/health#frag",
        "https://router.example.com:SECRET_PORT/api/guard/health",
        "https://[SECRET_HOST]/api/guard/health",
        "https://router.example.com/api/guard/health\nX-Injected: 1",
        "https://router.example.com/api/guard/health ",
        "https://bad_host!/api/guard/health",
        "https:///api/guard/health",
    ]
    for u in bad_urls:
        with pytest.raises(ValueError) as exc_info:
            health_report.validate_report_url(u)
        assert "SECRET" not in str(exc_info.value)


def test_parse_token_text_rejects_unrelated_assignments_and_invalidates_empty_final() -> None:
    # Bare tokens (including trailing '=' / '==' from base64, even all-caps)
    assert health_report._parse_token_text("# comment\nabcDEF123456==\n") == "abcDEF123456=="
    assert health_report._parse_token_text("ABCDEF123456=\n") == "ABCDEF123456="

    # Unrelated assignments (lowercase, single-char, uppercase) must never become bearer tokens
    for raw in ("db_password=private\n", "X=private\n", "UNRELATED_KEY=not-a-health-token\n", "export FOO=bar\n"):
        assert health_report._parse_token_text(raw) == ""

    # Empty final assignment (including tab-separated export) invalidates earlier value (last-wins)
    assert health_report._parse_token_text("DARK_ARBOR_HEALTH_TOKEN=old\nDARK_ARBOR_HEALTH_TOKEN=\n") == ""
    assert health_report._parse_token_text("DARK_ARBOR_HEALTH_TOKEN=old\nexport\tDARK_ARBOR_HEALTH_TOKEN=\n") == ""
    # Malformed quoting in final assignment (space or tab) raises instead of falling back to earlier value
    with pytest.raises(ValueError, match="invalid bearer token syntax"):
        health_report._parse_token_text('DARK_ARBOR_HEALTH_TOKEN=old\nDARK_ARBOR_HEALTH_TOKEN="unclosed\n')
    with pytest.raises(ValueError, match="invalid bearer token syntax"):
        health_report._parse_token_text('DARK_ARBOR_HEALTH_TOKEN=old\nexport\tDARK_ARBOR_HEALTH_TOKEN="unclosed\n')

    # Env priority and last-wins
    text = (
        'export UNRELATED="ignore"\n'
        'export BRIDGE_API_TOKEN="api-tok-1"\n'
        'export BRIDGE_POST_TOKEN="post-tok-1"\n'
        "export BRIDGE_POST_TOKEN='post-tok-2' # inline comment\n"
    )
    assert health_report._parse_token_text(text) == "post-tok-2"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permission and FIFO checks")
def test_load_health_token_posix_security(tmp_path: Path) -> None:
    plain = tmp_path / "plain_token"
    plain.write_text("abcDEF123456==\n")
    plain.chmod(0o600)
    assert health_report.load_health_token(token_file=plain, environ={}) == "abcDEF123456=="

    # Explicit token_file never falls back to env
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="cannot open"):
        health_report.load_health_token(token_file=missing, environ={"DARK_ARBOR_HEALTH_TOKEN": "env-tok"})

    # Rejects group/world-readable file on POSIX
    loose = tmp_path / "loose_token"
    loose.write_text("secret-token-value\n")
    loose.chmod(0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        health_report.load_health_token(token_file=loose, environ={})

    # Rejects FIFO without hanging (O_NONBLOCK + S_ISREG)
    fifo = tmp_path / "token_fifo"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(ValueError, match="regular file"):
        health_report.load_health_token(token_file=fifo, environ={})

    # Rejects oversized file
    big = tmp_path / "big_token"
    big.write_bytes(b"a" * (health_report._MAX_TOKEN_FILE_BYTES + 10))
    big.chmod(0o600)
    with pytest.raises(ValueError, match="exceeds"):
        health_report.load_health_token(token_file=big, environ={})

    # Default file fallback works when env unset
    default_dir = tmp_path / ".config" / "dark-arbor"
    default_dir.mkdir(parents=True)
    default_tok = default_dir / "health_token"
    default_tok.write_text("default-file-token\n")
    default_tok.chmod(0o600)
    assert health_report.load_health_token(home=tmp_path, environ={}) == "default-file-token"


def test_send_health_report_live_http_proxy_bypass_redirect_refusal_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[dict[str, Any]] = []
    redirect_target_hits: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            if self.path == "/api/guard/health":
                received.append({
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(body.decode("utf-8")),
                })
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            elif self.path == "/reject":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":false,"error":"bad"}')
            elif self.path == "/oversized":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":false,"detail":"' + b"x" * (health_report._MAX_RESPONSE_BYTES + 100) + b'"}')
            elif self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/steal")
                self.end_headers()
            elif self.path == "/unauthorized":
                self.send_response(401)
                self.end_headers()
            else:
                redirect_target_hits.append({"auth": self.headers.get("Authorization")})
                self.send_response(200)
                self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            redirect_target_hits.append({"auth": self.headers.get("Authorization")})
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        secret = "super-secret-health-bearer-999"
        monkeypatch.setenv("DARK_ARBOR_HEALTH_TOKEN", secret)
        # Setting http_proxy must NEVER divert loopback HTTP bearer requests to an external proxy.
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

        # Caller injects arbitrary extra keys + freeform error label: transmission boundary MUST strip both!
        dirty_payload = {
            "machine_id": "laptop",
            "measured_at": "2026-12-20T14:40:00Z",
            "window_calls": 10,
            "window_scorable_calls": 10,
            "window_verdicts": 9,
            "window_calls_failed": 1,
            "window_errors": {"http_502": 1, "PRIVATE_PROMPT": 5},
            "secret_command": "rm -rf /",
        }
        res = health_report.send_health_report(
            dirty_payload, url=f"http://127.0.0.1:{port}/api/guard/health",
        )
        assert res["ok"] is True and res["status"] == 200
        assert len(received) == 1
        assert received[0]["auth"] == f"Bearer {secret}"
        sent_body = received[0]["body"]
        assert "secret_command" not in sent_body
        assert sent_body["window_errors"] == {"http_502": 1}

        # Server {"ok": false} raises
        with pytest.raises(RuntimeError, match="rejected by server"):
            health_report.send_health_report(dirty_payload, url=f"http://127.0.0.1:{port}/reject")

        # Oversized HTTP 200 response raises instead of silently succeeding on truncated JSON
        with pytest.raises(RuntimeError, match="exceeded size limit"):
            health_report.send_health_report(dirty_payload, url=f"http://127.0.0.1:{port}/oversized")

        # 302 redirect must be refused and never hit /steal
        with pytest.raises(RuntimeError, match="HTTP 302") as exc_info:
            health_report.send_health_report(dirty_payload, url=f"http://127.0.0.1:{port}/redirect")
        assert secret not in str(exc_info.value)
        assert redirect_target_hits == []

        # 401 error never leaks bearer token
        with pytest.raises(RuntimeError, match="HTTP 401") as exc_info:
            health_report.send_health_report(dirty_payload, url=f"http://127.0.0.1:{port}/unauthorized")
        assert secret not in str(exc_info.value)
    finally:
        server.shutdown()
        server.server_close()


def test_install_and_uninstall_darwin_launchagent_env_ownership_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(health_report, "_domain", lambda: "gui/501")
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[:2] == ["launchctl", "print"]:
            return subprocess.CompletedProcess(cmd, 113, "", "Could not find service")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    cli_bin = str(tmp_path / "dark-arbor-tool-guard")
    tok_file = tmp_path / "custom_token"
    tok_file.write_text("tok\n")
    env = {
        "DARK_ARBOR_HEALTH_FACTORY": "dark-arbor",
        "DARK_ARBOR_HEALTH_TOKEN_FILE": str(tok_file),
    }

    res = health_report.install_health_reporter(
        url="https://router.example.com/api/guard/health",
        machine_id="laptop",
        interval_seconds=300,
        ttl_seconds=1800,
        cli_exe=cli_bin,
        home=tmp_path,
        runner=fake_run,
        platform="darwin",
        sleep=lambda _s: None,
        environ=env,
    )
    assert res["installed"] is True
    assert "warning" not in res
    assert health_report.health_reporter_installed(tmp_path) is True
    plist_path = Path(res["plist"])
    data = plistlib.loads(plist_path.read_bytes())
    assert data["Label"] == health_report.LABEL
    assert data["StartInterval"] == 300
    assert data["RunAtLoad"] is True
    assert data["ProgramArguments"] == [
        os.path.abspath(cli_bin),
        "report-health",
        "--url", "https://router.example.com/api/guard/health",
        "--machine-id", "laptop",
        "--ttl", "1800",
        "--token-file", str(tok_file.resolve()),
        "--factory", "dark-arbor",
    ]

    # Env-only token without a token file warns clearly
    warn_res = health_report.install_health_reporter(
        url="https://router.example.com/api/guard/health",
        machine_id="laptop",
        cli_exe=cli_bin,
        home=tmp_path,
        runner=fake_run,
        platform="darwin",
        dry_run=True,
        environ={"DARK_ARBOR_HEALTH_TOKEN": "shell-only-secret"},
    )
    assert "warning" in warn_res and "shell-only-secret" not in warn_res["warning"]

    # Failed bootstrap rolls back to previous plist bytes and attempts re-bootstrap if previously loaded
    orig_bytes = plist_path.read_bytes()
    rb_calls: list[list[str]] = []
    def fail_bootstrap(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        rb_calls.append(cmd)
        if cmd[:2] == ["launchctl", "bootstrap"]:
            return subprocess.CompletedProcess(cmd, 1, "", "denied")
        if cmd[:2] == ["launchctl", "print"]:
            # First check says loaded; after bootout says absent
            if any(c[:2] == ["launchctl", "bootout"] for c in rb_calls):
                return subprocess.CompletedProcess(cmd, 113, "", "Could not find service")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError, match="rollback incomplete"):
        health_report.install_health_reporter(
            url="https://router.example.com/api/guard/health",
            machine_id="laptop-2",
            cli_exe=cli_bin,
            home=tmp_path,
            runner=fail_bootstrap,
            platform="darwin",
            sleep=lambda _s: None,
            environ=env,
        )
    assert plist_path.read_bytes() == orig_bytes

    # Permission error on launchctl print/bootout must NOT be treated as confirmed absence
    def perm_error(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")

    with pytest.raises(RuntimeError, match="could not unload"):
        health_report.uninstall_health_reporter(
            home=tmp_path, runner=perm_error, platform="darwin", sleep=lambda _s: None,
        )
    assert plist_path.exists()

    # Clean uninstall succeeds
    un = health_report.uninstall_health_reporter(
        home=tmp_path, runner=fake_run, platform="darwin", sleep=lambda _s: None,
    )
    assert un["removed"] is True
    assert not plist_path.exists()
    assert health_report.health_reporter_installed(tmp_path) is False

    # Refuses to overwrite foreign plist
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_bytes(plistlib.dumps({"Label": "other.agent", "ProgramArguments": ["/bin/true"]}))
    with pytest.raises(RuntimeError, match="was not created by dark-arbor-tool-guard"):
        health_report.install_health_reporter(
            url="https://router.example.com/api/guard/health",
            machine_id="laptop",
            cli_exe=cli_bin,
            home=tmp_path,
            runner=fake_run,
            platform="darwin",
            sleep=lambda _s: None,
            environ=env,
        )


def test_install_and_uninstall_linux_systemd_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None)
    calls: list[list[str]] = []

    def fake_ok(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "is-enabled" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "not-found\n", "")
        if "is-active" in cmd:
            return subprocess.CompletedProcess(cmd, 3, "inactive\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    res = health_report.install_health_reporter(
        url="https://router.example.com/api/guard/health",
        machine_id="box-1",
        interval_seconds=300,
        ttl_seconds=1800,
        cli_exe="/usr/local/bin/dark-arbor-tool-guard",
        home=tmp_path,
        runner=fake_ok,
        platform="linux",
        environ={},
    )
    assert res["installed"] is True
    assert health_report.health_reporter_installed(tmp_path) is True
    srv = Path(res["service"]).read_text()
    tmr = Path(res["timer"]).read_text()
    assert srv.startswith(health_report.UNIT_MARK)
    assert '"report-health"' in srv and '"--machine-id" "box-1"' in srv
    assert "OnUnitActiveSec=300s" in tmr
    assert "Persistent=" not in tmr

    # Unavailable user systemd must NOT delete unit files and claim removed
    def no_systemd(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "Failed to connect to bus")

    with pytest.raises(RuntimeError, match="user systemd is unavailable"):
        health_report.uninstall_health_reporter(home=tmp_path, runner=no_systemd, platform="linux")
    assert Path(res["timer"]).exists()

    # Failed disable on uninstall raises instead of claiming removed
    def fail_disable(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "disable" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "cannot stop")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError, match="could not stop"):
        health_report.uninstall_health_reporter(home=tmp_path, runner=fail_disable, platform="linux")
    assert Path(res["timer"]).exists()

    un = health_report.uninstall_health_reporter(home=tmp_path, runner=fake_ok, platform="linux")
    assert un["removed"] is True
    assert not Path(res["service"]).exists()
    assert not Path(res["timer"]).exists()

    # Rollback when systemctl enable fails (previously disabled/inactive timer; disable/stop failures surfaced)
    def fake_fail_rb(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "is-enabled" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "disabled\n", "")
        if "is-active" in cmd:
            return subprocess.CompletedProcess(cmd, 3, "inactive\n", "")
        if "enable" in cmd or "disable" in cmd or "stop" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError, match="rollback incomplete: disable failed: boom; stop failed: boom"):
        health_report.install_health_reporter(
            url="https://router.example.com/api/guard/health",
            machine_id="box-1",
            cli_exe="/usr/local/bin/dark-arbor-tool-guard",
            home=tmp_path,
            runner=fake_fail_rb,
            platform="linux",
            environ={},
        )
    assert not Path(res["service"]).exists()
    assert not Path(res["timer"]).exists()

    # Unknown scheduler states (bus error, rc=0 unexpected output, active=unknown) abort before modifying unit files
    for en_out, ac_out, match in (
        ((1, "", "Failed to connect to bus: No such file or directory"), (3, "inactive\n", ""), "enablement"),
        ((1, "disabled\n", ""), (0, "unexpected\n", ""), "active state"),
        ((1, "disabled\n", ""), (4, "unknown\n", ""), "active state"),
    ):
        def fake_unknown(cmd: list[str], _en: Any = en_out, _ac: Any = ac_out, **_kw: Any) -> subprocess.CompletedProcess[str]:
            if "show-environment" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "is-enabled" in cmd:
                return subprocess.CompletedProcess(cmd, *_en)
            if "is-active" in cmd:
                return subprocess.CompletedProcess(cmd, *_ac)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with pytest.raises(RuntimeError, match=match):
            health_report.install_health_reporter(
                url="https://router.example.com/api/guard/health",
                machine_id="box-1",
                cli_exe="/usr/local/bin/dark-arbor-tool-guard",
                home=tmp_path,
                runner=fake_unknown,
                platform="linux",
                environ={},
            )
        assert not Path(res["service"]).exists()


def test_cli_report_health_dry_run_skips_local_probe_and_rejects_bad_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(guard_server, "server_is_live", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not probe")))

    rc = cli.main(["report-health", "--machine-id", "my-laptop", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["machine_id"] == "my-laptop"
    assert out["window_calls"] == 0
    assert out["window_scorable_calls"] == 0
    assert out["window_verdicts"] == 0
    assert out["window_verdict_share"] is None

    with pytest.raises(SystemExit) as e1:
        cli.main(["report-health", "send", "--interval", "120"])
    assert e1.value.code == 2

    with pytest.raises(SystemExit) as e2:
        cli.main(["report-health", "uninstall", "--url", "https://router.example.com/api/guard/health"])
    assert e2.value.code == 2

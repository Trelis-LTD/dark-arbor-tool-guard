"""A hook started without TRELIS_API_KEY in its environment must still check calls, and failures must say why."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import cli, hook

PAYLOAD = json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}, "session_id": "s"})
REFUSED = urllib.error.HTTPError("https://api.trelis.com", 401, "no", {}, None)


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(tmp_path / "api_key"))
    monkeypatch.delenv("TRELIS_API_KEY", raising=False)


def _write(tmp_path: Path, text: str, mode: int = 0o600) -> None:
    (tmp_path / "api_key").write_text(text)
    (tmp_path / "api_key").chmod(mode)


@pytest.mark.parametrize("text", ["tk_live_a-B\n", "export TRELIS_API_KEY='tk_live_a-B'\n", "OTHER=x\nTRELIS_API_KEY=tk_live_a-B\n"])
def test_the_hook_sends_the_key_from_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    _write(tmp_path, text)
    monkeypatch.setattr("sys.stdin", io.StringIO(PAYLOAD))
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=REFUSED) as send:
        hook.main(["--backend", "api"])
    assert send.call_args.args[0].get_header("Authorization") == "Bearer tk_live_a-B"


def test_environment_wins_and_unsafe_or_unrelated_files_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert hook.hosted_api_key() == ""
    _write(tmp_path, "OTHER_SECRET=x\n")
    assert hook.hosted_api_key() == ""
    _write(tmp_path, "tk_file", 0o644)
    assert hook.hosted_api_key() == ""
    _write(tmp_path, "tk_file")
    assert hook.hosted_api_key() == "tk_file"
    monkeypatch.setenv("TRELIS_API_KEY", "tk_env")
    assert hook.hosted_api_key() == "tk_env"


def test_a_refused_key_is_named_in_the_log_the_notice_and_status(tmp_path: Path) -> None:
    with patch("dark_arbor_tool_guard.hook.urllib.request.urlopen", side_effect=REFUSED):
        res = hook.evaluate_tool_call(json.loads(PAYLOAD), backend="api")
    row = json.loads((tmp_path / "audit.jsonl").read_text())
    assert row["error"] == "http_401" and row["latency_ms"] > 0
    assert "refused this session's key (401)" in res["notice"] and "NOT being checked" in res["notice"]
    status = cli.guard_status(home=tmp_path)
    assert status["recent_errors"] == {"http_401": 1} and status["recent_calls_failed"] == 1

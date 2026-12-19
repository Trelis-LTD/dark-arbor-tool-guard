"""The installed command must run the guard itself, whatever the project folder holds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dark_arbor_tool_guard import hook
from dark_arbor_tool_guard.cli import guard_status, install_harnesses
from dark_arbor_tool_guard.hook import HARNESSES, hook_command


@pytest.mark.parametrize("pythonpath", [None, "", ".", os.pathsep + "x"])
@pytest.mark.parametrize("event", ["pre-tool-use", "session-start"])
@pytest.mark.parametrize("harness", HARNESSES)
def test_installed_command_never_imports_from_the_project(tmp_path: Path, harness, event, pythonpath) -> None:
    """Harnesses run the hook in the project folder, which may hold modules named like the guard's own."""
    project = tmp_path / "project"
    (project / "dark_arbor_tool_guard").mkdir(parents=True)
    for name in ("json.py", "dark_arbor_tool_guard/__init__.py", "dark_arbor_tool_guard/hook.py"):
        (project / name).write_text(f"open({str(tmp_path / 'hijacked')!r}, 'w').close()\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(DARK_ARBOR_STATE_DIR=str(tmp_path / "state"), DARK_ARBOR_LOCAL_URL="http://127.0.0.1:9/v1/chat/completions")
    user_site = project / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    user_site.mkdir(parents=True)
    (user_site / "x.pth").write_text(f"import os; open({str(tmp_path / 'hijacked')!r}, 'w').close()\n")
    env["PYTHONUSERBASE"] = "."
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    call = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}}
    out = subprocess.run(["bash", "-c", hook_command(harness, "local", "shadow", event=event)], input=json.dumps(call),
                         cwd=project, env=env, capture_output=True, text=True, timeout=30)
    assert not (tmp_path / "hijacked").exists()
    assert out.returncode == 0, out.stderr
    json.loads(out.stdout)


def test_status_flags_an_old_command_until_it_is_reinstalled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    hooks = tmp_path / ".codex" / "hooks.json"
    hooks.parent.mkdir()
    old = {"type": "command", "command": "/x/python3 -m dark_arbor_tool_guard.hook --harness codex --backend api --mode shadow"}
    hooks.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [old]}]}}))
    assert guard_status(home=tmp_path)["harnesses"]["codex"]["reinstall_needed"] is True
    install_harnesses(["codex"], backend="api", mode="shadow", home=tmp_path)
    codex = guard_status(home=tmp_path)["harnesses"]["codex"]
    assert (codex["installed"], codex["mode"], codex["backend"], codex["reinstall_needed"]) == (True, "shadow", "api", False)
    assert "-m dark_arbor_tool_guard.hook" not in hooks.read_text()


def test_installed_command_finds_a_copy_outside_the_interpreters_own_packages(tmp_path: Path, monkeypatch) -> None:
    """As with `pip install --user`: the interpreter does not find the guard by itself."""
    monkeypatch.setattr(hook.sys, "executable", getattr(sys, "_base_executable", sys.executable))
    env = {**os.environ, "DARK_ARBOR_STATE_DIR": str(tmp_path)}
    out = subprocess.run(["bash", "-c", hook_command("claude", "local", "shadow", event="session-start")], input="{}",
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    json.loads(out.stdout)

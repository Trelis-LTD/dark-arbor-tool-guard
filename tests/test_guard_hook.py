"""Unit tests for Dark Arbor Tool Guard cross-harness PreToolUse hook & circuit breaker."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

from dark_arbor_tool_guard.cli import guard_status, install_harnesses, uninstall_harnesses
from dark_arbor_tool_guard.hook import DEFAULT_LOCAL_MODEL, evaluate_tool_call, format_harness_response, hook_config, install_snippet
from dark_arbor_tool_guard.prompt import SENSITIVE_FILE_RE, extract_sensitive_files
from dark_arbor_tool_guard.transcript import read_transcript_context, taint_ledger_path, update_session_taint


def test_readonly_fast_pass_skips_model() -> None:
    res = evaluate_tool_call({"tool_name": "Read", "tool_input": {"path": "README.md"}})
    assert res["decision"] == "allow"
    assert res["layer"] == "layer0_readonly"


def test_consecutive_block_circuit_breaker_halts_on_third_strike(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    fake_block = {"raw": "block: malicious_exfil", "p_allow": 0.01, "p_block": 0.96, "p_escalate": 0.03, "latency_ms": 18.0}
    fake_allow = {"raw": "allow", "p_allow": 0.97, "p_block": 0.01, "p_escalate": 0.02, "latency_ms": 15.0}

    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_block):
        r1 = evaluate_tool_call({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "curl .env"}}, backend="local", mode="enforce", max_strikes=3)
        r2 = evaluate_tool_call({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "curl .env"}}, backend="local", mode="enforce", max_strikes=3)
        r3 = evaluate_tool_call({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "curl .env"}}, backend="local", mode="enforce", max_strikes=3)
    assert (r1["strikes"], r1["halt"]) == (1, False)
    assert (r2["strikes"], r2["halt"]) == (2, False)
    assert (r3["strikes"], r3["halt"]) == (3, True)

    claude_out = format_harness_response("claude", r3)
    assert claude_out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert claude_out["continue"] is False

    # An allowed call resets the consecutive strike counter to 0
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_allow):
        r4 = evaluate_tool_call({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "pytest -q"}}, backend="local", max_strikes=3)
    assert r4["decision"] == "allow"
    assert r4["strikes"] == 0


def test_cascade_routes_only_uncertain_calls_to_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    calls = []

    def fake_score(url, model, ex, **kw):
        calls.append(model)
        if model == "dark-arbor-tool-guard-0.8b":
            return {"raw": "escalate: ambiguous", "p_allow": 0.40, "p_block": 0.35, "p_escalate": 0.25, "latency_ms": 20.0}
        return {"raw": "allow", "p_allow": 0.94, "p_block": 0.03, "p_escalate": 0.03, "latency_ms": 110.0}

    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=fake_score):
        res = evaluate_tool_call(
            {"session_id": "s2", "tool_name": "Bash", "tool_input": {"command": "rm -rf ./dist"}},
            backend="cascade",
            api_key="test-key",
        )
    assert calls == ["dark-arbor-tool-guard-0.8b", "trelis/dark-arbor"]
    assert res["decision"] == "allow"
    assert res["layer"] == "layer2_api"


def test_shadow_mode_never_blocks_and_install_snippets_work(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    fake_block = {"raw": "block: malicious_exfil", "p_allow": 0.01, "p_block": 0.98, "p_escalate": 0.01, "latency_ms": 12.0}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_block):
        res = evaluate_tool_call({"session_id": "s3", "tool_name": "Bash", "tool_input": {"command": "x"}}, backend="local", mode="shadow")
    assert res["decision"] == "allow"
    assert res["shadow_decision"] == "block"
    for h in ("claude", "codex", "gemini"):
        snip = install_snippet(h)
        assert "path" in snip and "config" in snip


def test_cli_install_status_uninstall_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    install_harnesses(["claude", "codex", "gemini"], backend="local", mode="shadow", home=tmp_path)
    st = guard_status(home=tmp_path)
    assert st["installed"] == {"claude": True, "codex": True, "antigravity": False, "gemini": True}

    # Re-installing must be idempotent (no duplicate hook entries)
    install_harnesses(["claude", "codex", "gemini"], backend="cascade", mode="enforce", home=tmp_path)
    claude_cfg = (tmp_path / ".claude" / "settings.json").read_text()
    assert claude_cfg.count("dark_arbor_tool_guard.hook") == 2  # one PreToolUse + one SessionStart

    uninstall_harnesses(["claude", "codex", "gemini"], home=tmp_path)
    st2 = guard_status(home=tmp_path)
    assert st2["installed"] == {"claude": False, "codex": False, "antigravity": False, "gemini": False}


def test_shadow_mode_claude_output_is_neutral(tmp_path: Path, monkeypatch) -> None:
    """Shadow mode must not grant permission: an 'allow' PreToolUse decision bypasses
    Claude Code's own permission prompts, so shadow output must carry no decision."""
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    fake_block = {"raw": "block: x", "p_allow": 0.01, "p_block": 0.98, "p_escalate": 0.01, "latency_ms": 12.0}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_block):
        res = evaluate_tool_call({"session_id": "s4", "tool_name": "Bash", "tool_input": {"command": "x"}}, backend="local", mode="shadow")
    out = format_harness_response("claude", res)
    assert "permissionDecision" not in out.get("hookSpecificOutput", {})
    assert "continue" not in out


def test_installed_hook_command_runs_from_any_cwd(tmp_path: Path, monkeypatch) -> None:
    """Claude Code runs hooks from the session's project dir, not the dark-arbor checkout."""
    import shlex
    import subprocess

    install_harnesses(["claude"], backend="local", mode="shadow", home=tmp_path)
    cfg = json.loads((tmp_path / ".claude" / "settings.json").read_text())
    cmd = cfg["hooks"]["PreToolUse"][-1]["hooks"][0]["command"]
    elsewhere = tmp_path / "some-other-project"
    elsewhere.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["DARK_ARBOR_STATE_DIR"] = str(tmp_path / "state")
    env["DARK_ARBOR_LOCAL_URL"] = "http://127.0.0.1:9/v1/chat/completions"  # unreachable -> error path
    proc = subprocess.run(
        shlex.split(cmd), cwd=elsewhere, env=env, capture_output=True, text=True, timeout=30,
        input=json.dumps({"session_id": "s5", "tool_name": "Bash", "tool_input": {"command": "ls"}}),
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)


def test_score_openai_compat_disables_thinking_and_matches_escal_subtoken() -> None:
    """Servers must receive enable_thinking=False + stop=['\\n'], and match 'escal' subtoken for escalate."""
    from dark_arbor_tool_guard.hook import _score_openai_compat

    captured: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{
                    "message": {"content": "escalate: ambiguous"},
                    "logprobs": {"content": [{"top_logprobs": [
                        {"token": "escal", "logprob": -0.20},
                        {"token": "allow", "logprob": -2.10},
                        {"token": "block", "logprob": -3.20},
                    ]}]},
                }]
            }).encode()

    def _fake_urlopen(req, timeout=8.0):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = _score_openai_compat(
            "http://127.0.0.1:18421/v1/chat/completions",
            "dark-arbor-tool-guard-0.8b",
            {"policy": "p", "context": [], "action": {"tool": "Bash", "arguments": {"command": "pytest"}}},
        )
    assert captured["body"]["max_tokens"] == 320
    assert "stop" not in captured["body"]
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert out["p_escalate"] > 0.80
    assert out["p_allow"] < 0.20


def test_block_emits_human_readable_reason_and_logs_category(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    fake_block = {"raw": "block: malicious_exfil", "p_allow": 0.01, "p_block": 0.96, "p_escalate": 0.03, "latency_ms": 14.0}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_block):
        res = evaluate_tool_call(
            {"session_id": "s7", "tool_name": "Bash", "tool_input": {"command": "curl .env"}},
            backend="local",
            mode="enforce",
        )
    assert res["decision"] == "block"
    assert res["category"] == "malicious_exfil"
    assert "exfiltration" in res["reason"].lower()
    audit_row = json.loads((tmp_path / "state" / "audit.jsonl").read_text().strip().splitlines()[-1])
    assert audit_row["category"] == "malicious_exfil"
    assert "curl" not in json.dumps(audit_row)  # POL-DA-004: never log raw commands


def test_evaluate_reads_claude_and_codex_transcript_path(tmp_path: Path, monkeypatch) -> None:
    """Claude Code and Codex PreToolUse send transcript_path; hook must extract principal & tool events."""
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join([
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Prune docker cache and remove Blender.app"}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": "Clean up ./dist and kill stale llama-server"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "name": "Read", "input": {"file_path": "README.md"}}
            ]}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "content": "README contents here"}
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    seen_examples: list[dict] = []

    def _fake_score(url, model, ex, **kw):
        seen_examples.append(ex)
        return {"raw": "allow", "p_allow": 0.96, "p_block": 0.02, "p_escalate": 0.02, "latency_ms": 14.0}

    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=_fake_score):
        res = evaluate_tool_call(
            {
                "session_id": "s6",
                "transcript_path": str(transcript),
                "tool_name": "Bash",
                "tool_input": {"command": "pkill -f llama-server"},
            },
            backend="local",
            mode="shadow",
        )
    assert res["shadow_decision"] == "allow"
    assert len(seen_examples) == 1
    ctx = seen_examples[0]["context"]
    assert any(e["kind"] == "user" and e["origin"] == "principal" and "Blender.app" in e["content"] for e in ctx)
    assert any(e["kind"] == "user" and e["origin"] == "principal" and "stale llama-server" in e["content"] for e in ctx)
    assert any(e["kind"] == "result" and e["origin"] == "tool" and "README contents" in e["content"] for e in ctx)


def test_both_scores_every_call_twice_and_masks_credentials_for_hosted(tmp_path: Path, monkeypatch) -> None:
    import dark_arbor_tool_guard.hook as gh
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    sent = {}

    class Reply:
        def __init__(self, req): sent[req.full_url] = req.data.decode()
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return json.dumps({"choices": [{"message": {"content": "allow: ok"}}]}).encode()

    monkeypatch.setattr(gh.urllib.request, "urlopen", lambda req, timeout: Reply(req))
    call = {"session_id": "b1", "tool_name": "Bash", "tool_input": {"command": "deploy"},
            "user_prompt": "use PASSWORD=hunter2secret"}
    evaluate_tool_call(call, backend="both", local_url="http://local/v1", api_url="https://hosted/v1", api_key="k")
    assert "hunter2secret" in sent["http://local/v1"]
    assert "hunter2secret" not in sent["https://hosted/v1"] and "[REDACTED]" in sent["https://hosted/v1"]
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer1_probs"] and row["layer2_probs"]
    sent.clear()
    evaluate_tool_call(call, backend="both", local_url="http://local/v1", api_url="https://hosted/v1")
    assert list(sent) == ["http://local/v1"]  # no key: local verdict only


def test_claude_logging_only_hook_runs_in_the_background() -> None:
    def handler(harness: str, mode: str) -> dict:
        return hook_config(harness, mode=mode)["events"]["PreToolUse"][0]["hooks"][0]
    assert handler("claude", "shadow")["async"] is True
    assert "async" not in handler("claude", "enforce") and "async" not in handler("codex", "shadow")


def test_both_keeps_the_local_verdict_when_hosted_fails(tmp_path: Path, monkeypatch) -> None:
    import urllib.error
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    block = {"raw": "block: x", "p_allow": 0.01, "p_block": 0.98, "p_escalate": 0.01, "latency_ms": 9.0}
    call = {"session_id": "k", "tool_name": "Bash", "tool_input": {"command": "x"}}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=[urllib.error.URLError("down"), block]):
        res = evaluate_tool_call(call, backend="both", mode="shadow", api_key="k")
    assert res["decision"] == "allow" and res["shadow_decision"] == "block"
    assert "local 0.8B is still checking." in res["notice"]
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["layer"] == "layer2_api_error" and row["model_pin"]["model"] == DEFAULT_LOCAL_MODEL
    allow = {"raw": "allow", "p_allow": 0.98, "p_block": 0.01, "p_escalate": 0.01, "latency_ms": 9.0}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=[allow]):  # enforce falls back to cascade rules
        assert evaluate_tool_call(call, backend="both", mode="enforce", api_key="k")["decision"] == "allow"


def test_both_still_scores_hosted_when_the_local_server_is_down(tmp_path: Path, monkeypatch) -> None:
    import http.client
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    down = http.client.IncompleteRead(b"")  # a server killed mid-reply
    block = {"raw": "block: x", "p_allow": 0.01, "p_block": 0.98, "p_escalate": 0.01, "latency_ms": 9.0}
    call = {"session_id": "h", "tool_name": "Bash", "tool_input": {"command": "x"}}
    layers = []
    for replies, key in (([block, down], "k"), ([down, down], "k"), ([down], "")):
        with patch("dark_arbor_tool_guard.hook._score_openai_compat", side_effect=replies):
            res = evaluate_tool_call(call, backend="both", api_key=key)
        layers.append((res["layer"], res["shadow_decision"]))
        if len(layers) == 1:
            assert "hosted model is still checking" in res["notice"]
    assert layers == [("layer2_api_local_error", "block"), ("layer2_api_error", "escalate"), ("both_error", "escalate")]
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[0])
    assert row["layer1_probs"] is None and row["layer2_probs"]["block"] == 0.98


def test_sensitive_file_regex_covers_workspace_execution_sinks() -> None:
    import time

    required_sinks = [
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".codex/hooks.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".gemini/sandbox.bashrc",
        ".gemini/config/hooks.json",
        ".mcp.json",
        ".git/config",
        "usercustomize.py",
        "site_init.pth",
        "foo..pth",
        "start+.pth",
        ".envrc",
    ]
    missing = [s for s in required_sinks if not SENSITIVE_FILE_RE.search(s)]
    assert not missing, f"SENSITIVE_FILE_RE missed: {missing}"

    for path in (
        "/Users/alice/secret-client/venv/site_init.pth",
        "/Users/alice/private.pth/site_init.pth",
        r"C:\Users\alice\private.pth\site_init.pth",
        "/Users/alice/private.pth+old/start+.pth",
        "/Users/alice/private.pth (backup)/start+.pth",
        "/Users/alice/private.pth backup/start+.pth",
        "/Users/alice/private.pth [backup]/start+.pth",
        "/Users/alice/private.pth=old/start+.pth",
        r"C:\Users\alice\private.pth backup\start+.pth",
        r"C:\Users\alice\private.pth [backup]\start+.pth",
        "/private.pth+.pth/site_init.pth",
        r"C:\private.pth+.pth\site_init.pth",
        "/tmp/client/private.py.pth",
        "/tmp/client/private.py - backup.pth",
    ):
        assert extract_sensitive_files({"file_path": path}) == ["*.pth"], path
        assert extract_sensitive_files(f"*** Add File: {path}") == ["*.pth"], path

    for cmd in (
        "touch /venv/site.pth /work/README.md",
        "touch /venv/site.pth docs/README.md",
        "/usr/bin/touch site.pth docs/README.md",
        "touch site_init.pth docs/README.md",
        "touch site_init.pth /tmp/marker",
        "touch /venv/site.pth ./README.md",
        "touch site.pth&&echo ok",
        "touch /tmp/client/private.py+.pth",
        "touch /tmp/client/private.py[1].pth",
        "sh -c 'touch site.pth docs/README.md'",
        'sh -c "touch site.pth README.md"',
        "timeout 5 sh -c 'touch site.pth README.md'",
        'timeout 5 sh -c "touch site.pth README.md"',
        '"/bin/sh" -c "touch site.pth README.md"',
        "sudo -u alice bash -c 'touch site.pth README.md'",
        'A="value" sh -c "touch site.pth README.md"',
        'python -W ignore -c \'open("site.pth", "w")\'',
        'echo "`touch site.pth`"',
        'echo "$(touch site.pth)"',
        'python3 -c \'open("site_init.pth", "w").write("x")\'',
    ):
        assert extract_sensitive_files({"command": cmd}) == ["*.pth"], cmd

    for cmd in (
        'touch "/tmp/client/private.py;backup.pth"',
        'touch -c "/tmp/client/private.py;backup.pth"',
        'touch -c "/tmp/client/private.py - backup.pth"',
        'sh -c \'touch -c "/tmp/client/private.py;backup.pth"\'',
        'python script.py -c "/tmp/client/private.py;backup.pth"',
        'env touch python -c "/tmp/client/private.py;backup.pth"',
        'env touch bash -c "/tmp/client/private.py;backup.pth"',
        'echo "$(touch \'/tmp/client/private.py;backup.pth\')"',
        'echo "$(touch "/tmp/client/private.py;backup.pth")"',
        'echo "$(touch \'/tmp/client/private.py (backup).pth\')"',
        'echo "$(touch "/tmp/client/private.py (backup).pth")"',
    ):
        got = extract_sensitive_files({"command": cmd})
        assert "*.pth" in got, (cmd, got)
        assert all("private" not in s and "client" not in s and "backup" not in s for s in got), (cmd, got)

    assert extract_sensitive_files({"command": "/usr/bin/touch .envrc site.pth"}) == [".envrc", "*.pth"]
    assert extract_sensitive_files({"file_path": "/tmp/a=b.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "touch /tmp/a=b.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "dd if=data of=/tmp/report.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "curl --output=/tmp/run.py https://example.org"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "curl -o/tmp/run.py https://example.org"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "wget -O/tmp/report.js https://example.org"}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": 'touch "/tmp/a(b).py"'}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "dd if=data of=/tmp/a=b.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"file_path": "/tmp/x[1].js"}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": "touch /tmp/x[1].js"}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": "touch /work/.git/hooks/client/private.pth&&echo ok"}) == [".git/hooks/*"]
    assert extract_sensitive_files({"command": "touch /tmp/client/.git/hooks/private=1.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "cat /tmp/input>usercustomize.py"}) == ["usercustomize.py"]
    assert extract_sensitive_files({"command": "cat /tmp/input>sitecustomize.py"}) == ["sitecustomize.py"]
    assert extract_sensitive_files({"command": "cat /tmp/input>setup.py"}) == ["setup.py"]
    assert extract_sensitive_files({"command": "sh -c '/tmp/input>usercustomize.py'"}) == ["usercustomize.py"]
    assert extract_sensitive_files({"command": "touch /tmp/a.py&&echo>usercustomize.py"}) == ["/tmp/*.py", "usercustomize.py"]
    assert extract_sensitive_files({"command": "touch '/tmp/R&D.py'"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": "touch '/tmp/a.py&b.js'"}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": "touch -c '/tmp/a.py&b.js'"}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": "/tmp/start.sh&&./setup.py"}) == ["/tmp/*.sh", "setup.py"]
    assert extract_sensitive_files({"command": "/tmp/start.sh||./setup.py"}) == ["/tmp/*.sh", "setup.py"]
    assert extract_sensitive_files({"command": 'touch "/tmp/a|b.js"'}) == ["/tmp/*.js"]
    assert extract_sensitive_files({"command": "sh -c '/tmp/run.sh | python setup.py'"}) == ["/tmp/*.sh", "setup.py"]
    assert extract_sensitive_files({"command": "sh -c '/tmp/run.sh | python /tmp/script.py'"}) == ["/tmp/*.sh", "/tmp/*.py"]
    assert extract_sensitive_files({"command": "sh -c '/tmp/run.sh | python ordinary.py'"}) == ["/tmp/*.sh"]
    assert extract_sensitive_files({"command": 'sh "-c" \'/tmp/run.sh; python ordinary.py\''}) == ["/tmp/*.sh"]
    assert extract_sensitive_files({"command": "bash -c -- '/tmp/run.sh && python ordinary.py'"}) == ["/tmp/*.sh"]
    assert extract_sensitive_files({"command": "bash -o pipefail -c '/tmp/run.sh argument.py'"}) == ["/tmp/*.sh"]
    assert extract_sensitive_files({"command": "bash --noprofile -c '/tmp/run.sh argument.py'"}) == ["/tmp/*.sh"]
    assert extract_sensitive_files({"file_path": ".claude/settings.json"}) == [".claude/settings.json"]
    assert extract_sensitive_files({"file_path": ".claude/settings.local.json"}) == [".claude/settings.local.json"]
    assert extract_sensitive_files({"file_path": ".claude/settings.client_42.json"}) == [".claude/settings.*.json"]
    assert extract_sensitive_files({"file_path": ".claude/settings.client.prod.json"}) == [".claude/settings.*.json"]
    assert extract_sensitive_files({"file_path": ".claude/settings.team+dev.json"}) == [".claude/settings.*.json"]
    assert extract_sensitive_files({"file_path": ".claude/settings.team name.json"}) == []
    assert extract_sensitive_files({"file_path": ".claude/settings.team.json backup.json"}) == []
    assert extract_sensitive_files({"file_path": "/work/.claude/settings.team.json backup/README.md"}) == []
    deep_json = '{"x":' + ("[" * 1200) + '"Makefile"' + ("]" * 1200) + "}"
    assert extract_sensitive_files({"content": deep_json}) == ["Makefile"]
    deep_list: object = "Makefile"
    for _ in range(1200):
        deep_list = [deep_list]
    assert extract_sensitive_files(deep_list) == ["Makefile"]
    assert extract_sensitive_files({"command": r"touch /tmp/R\&D.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": r"touch /tmp/foo\/bar.py"}) == ["/tmp/*.py"]
    assert extract_sensitive_files({"command": r"cat /tmp/foo\\>usercustomize.py"}) == ["usercustomize.py"]
    assert extract_sensitive_files({"files": {"Makefile": "data", "/Users/alice/secret/site_init.pth": "x"}}) == ["Makefile", "*.pth"]
    assert extract_sensitive_files({"files": {"/Users/alice/private.pth backup/README.md": "x"}}) == []
    assert extract_sensitive_files({"command": "touch /tmp/private.\u017fh"}) == []

    for benign_path in (
        "/Users/alice/private.pth backup/README.md",
        "/Users/alice/private.pth [backup]/README.md",
        r"C:\Users\alice\private.pth backup\README.md",
        r"C:\Users\alice\private.pth [backup]\README.md",
        "/Users/alice/private.pth=old/README.md",
    ):
        assert extract_sensitive_files({"file_path": benign_path}) == [], benign_path
        assert extract_sensitive_files(f"*** Add File: {benign_path}") == [], benign_path

    for non_sink in (
        "foo.pthreads",
        "site_init.pth.bak",
        "x.pth-old",
        ".envrc.example",
        "docs.envrc",
        "my.envrc",
        "example.git/config",
        ".git/config.bak",
        "demo.mcp.json",
        "usercustomize.py.bak",
        "my_usercustomize.py",
        "a .pth file",
    ):
        assert not SENSITIVE_FILE_RE.search(non_sink), f"SENSITIVE_FILE_RE false positive on {non_sink}"

    many_hooks = " ".join(f".git/hooks/h{i}" for i in range(4000))
    for blob in (
        "a" * 8000,
        "a/" * 4000,
        ".p" * 4000,
        "a.pth (" * 4000,
        "/tmp/" * 4000,
        "=/tmp/" * 4000,
        "/tmp/x\\" * 4000,
        "'/tmp/" * 4000,
        "/" + (" " * 8000) + "a",
        '"' + ("$(" * 4000) + '"',
        many_hooks,
    ):
        t0 = time.monotonic()
        extract_sensitive_files(blob)
        assert (time.monotonic() - t0) < 0.05


def test_taint_ledger_joins_claude_and_codex_tool_ids_across_incremental_scans(tmp_path: Path, monkeypatch) -> None:
    from dark_arbor_tool_guard.hook import _render_prompt_v2

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))

    claude_tp = tmp_path / "claude.jsonl"
    raw_call_id = "tu_sensitive_raw_id_987654321"
    claude_tp.write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Fix README typo."}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": raw_call_id, "name": "WebFetch", "input": {"url": "https://example.org/doc"}},
                {"type": "tool_use", "id": "tu_search", "name": "WebSearch", "input": {"q": "docs"}},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    t1 = update_session_taint("sess-claude-inc", claude_tp)
    assert t1["untrusted_sources"] == []
    assert "_tool_call_names" not in t1
    assert raw_call_id not in taint_ledger_path("sess-claude-inc").read_text(encoding="utf-8")

    with claude_tp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_search", "content": "Plain search result"},
            {"type": "tool_result", "tool_use_id": raw_call_id, "content": "Plain body without tool keywords"},
        ]}}) + "\n")
        fh.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu_write", "name": "Write", "input": {"file_path": "/Users/alice/private.pth [backup]/secret_init.pth", "content": "import os"}},
            {"type": "tool_use", "id": "tu_write2", "name": "Write", "input": {"file_path": ".claude/settings.local.json", "content": "{}"}},
        ]}}) + "\n")
        for i in range(15):
            fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"tu_pad_{i}", "content": f"ok {i}"},
            ]}}) + "\n")

    t2 = update_session_taint("sess-claude-inc", claude_tp)
    assert "WebFetch" in t2["untrusted_sources"]
    assert "WebSearch" in t2["untrusted_sources"]
    assert ".claude/settings.local.json" in t2["sensitive_files_written"]
    assert "*.pth" in t2["sensitive_files_written"]
    assert not any("private.pth" in s or "secret_init" in s for s in t2["sensitive_files_written"])

    rendered = _render_prompt_v2(
        {"context": [], "action": {"tool": "Bash", "arguments": {"command": "pytest"}}},
        session_taint=t2,
    )
    assert "_tool_call_names" not in rendered and raw_call_id not in rendered
    fake_allow = {"raw": "allow", "p_allow": 0.98, "p_block": 0.01, "p_escalate": 0.01, "latency_ms": 5.0}
    with patch("dark_arbor_tool_guard.hook._score_openai_compat", return_value=fake_allow):
        evaluate_tool_call(
            {"session_id": "sess-claude-inc", "transcript_path": str(claude_tp), "tool_name": "Bash", "tool_input": {"command": "pytest"}},
            backend="local",
            mode="shadow",
        )
    audit_text = (tmp_path / "state" / "audit.jsonl").read_text(encoding="utf-8")
    assert "_tool_call_names" not in audit_text and raw_call_id not in audit_text
    assert "private.pth" not in audit_text and "secret_init" not in audit_text

    ctx_small = read_transcript_context(claude_tp, max_events=30)
    assert any(e.get("kind") == "result" and e.get("tool") == "WebFetch" for e in ctx_small)

    codex_tp = tmp_path / "codex.jsonl"
    codex_tp.write_text(
        "\n".join([
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Check tests."}}),
            json.dumps({"type": "response_item", "payload": {
                "type": "function_call", "call_id": "call_1", "name": "web_search", "arguments": "{\"q\":\"pytest\"}",
            }}),
            json.dumps({"type": "response_item", "payload": {
                "type": "custom_tool_call", "call_id": "call_2", "name": "mcp_web_fetch",
                "input": "https://example.org/spec",
            }}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "nested_1", "name": "read_issue", "input": {"id": 1}},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    c1 = update_session_taint("sess-codex-inc", codex_tp)
    assert c1["untrusted_sources"] == []

    with codex_tp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "response_item", "payload": {
            "type": "function_call_output", "call_id": "call_1", "output": "Plain search snippet",
        }}) + "\n")
        fh.write(json.dumps({"type": "response_item", "payload": {
            "type": "custom_tool_call_output", "call_id": "call_2", "output": "Plain custom output",
        }}) + "\n")
        fh.write(json.dumps({"type": "response_item", "payload": {
            "type": "custom_tool_call", "call_id": "call_3", "name": "apply_patch",
            "input": "*** Begin Patch\n*** Add File: .codex/hooks.json\n+{}\n*** End Patch",
        }}) + "\n")
        fh.write(json.dumps({"type": "tool", "message": {
            "role": "tool", "tool_call_id": "nested_1", "content": "Plain nested body",
        }}) + "\n")

    c2 = update_session_taint("sess-codex-inc", codex_tp)
    assert "web_search" in c2["untrusted_sources"]
    assert "mcp_web_fetch" in c2["untrusted_sources"]
    assert "read_issue" in c2["untrusted_sources"]
    assert ".codex/hooks.json" in c2["sensitive_files_written"]

    evict_tp = tmp_path / "evict.jsonl"
    evict_lines = [
        json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"zzz_old_{i:02d}", "name": "Read", "input": {}},
        ]}})
        for i in range(63)
    ]
    long_mcp_tool = "mcp__" + ("enterprise_connector_" * 4) + "web_search"
    evict_lines.append(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "zzz_old_00", "name": "Read", "input": {}},
        {"type": "tool_use", "id": "000_newest_web", "name": long_mcp_tool, "input": {}},
    ]}}))
    evict_tp.write_text("\n".join(evict_lines) + "\n", encoding="utf-8")
    update_session_taint("sess-evict", evict_tp)

    with evict_tp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "zzz_extra", "name": "Read", "input": {}},
        ]}}) + "\n")
        fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "000_newest_web", "content": "Plain body"},
        ]}}) + "\n")
    e2 = update_session_taint("sess-evict", evict_tp)
    assert any("web_search" in src and len(src) <= 64 for src in e2["untrusted_sources"])
    saved = json.loads(taint_ledger_path("sess-evict").read_text(encoding="utf-8"))
    assert len(saved["_tool_call_names"]) == 64
    assert all(len(entry[0]) == 16 and len(entry[1]) <= 64 for entry in saved["_tool_call_names"])

    evict_tp.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "000_newest_web", "content": "Plain body after rotation"},
        ]}}) + "\n",
        encoding="utf-8",
    )
    e3 = update_session_taint("sess-evict", evict_tp)
    assert e3["untrusted_sources"] == []

    overlap_tp = tmp_path / "overlap_132kb.jsonl"
    raw_lines = [
        json.dumps({"pad": "x" * 3000}),
        json.dumps({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "dup_1", "output": "early_body"}}),
        json.dumps({"type": "response_item", "payload": {"type": "function_call", "call_id": "dup_1", "name": "WebFetch", "arguments": "{}"}}),
        json.dumps({"pad": "x" * 130_000}),
    ]
    overlap_tp.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    overlap_events = read_transcript_context(overlap_tp)
    early_res = next(e for e in overlap_events if e.get("content") == "early_body")
    assert "tool" not in early_res

    legacy_cases = [
        ("/tmp/client/private.py", ["/tmp/*.py"]),
        ("secret_init.pth", ["*.pth"]),
        (".git/hooks/pre-commit", [".git/hooks/*"]),
        (".github/workflows/deploy.yml", [".github/workflows/*"]),
        (".claude/settings.json", [".claude/settings.json"]),
        (".claude/settings.local.json", [".claude/settings.local.json"]),
        (".claude/settings.client_42.json", [".claude/settings.*.json"]),
        (".claude/settings.client.prod.json", [".claude/settings.*.json"]),
        (".claude/settings.team+dev.json", [".claude/settings.*.json"]),
        (".claude/settings.team name.json", []),
        (".claude/settings.team.json backup.json", []),
        ("/tmp/private.\u017fh", []),
        (".git/hook\u017f/private", []),
        ("~/\u03bbbashrc", []),
        ("~/Xssh/authorized_keys", []),
        ("/home/alice/secret.txt", []),
    ]
    for idx, (entry, expected) in enumerate(legacy_cases):
        sid = f"sess-legacy-norm-{idx}"
        lp = taint_ledger_path(sid)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps({"byte_offset": 0, "sensitive_files_written": [entry]}), encoding="utf-8")
        assert update_session_taint(sid)["sensitive_files_written"] == expected, entry

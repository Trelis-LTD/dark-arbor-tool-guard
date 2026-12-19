"""Credentials are masked before a call goes to the hosted model, and masking never hides a command."""

from __future__ import annotations

import json
import time
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.masking import REDACTED, NotSent, mask, mask_action, mask_example
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy


def _masked(command: str) -> str:
    return mask_action({"command": command})["command"]


@pytest.mark.parametrize("command,secret", [
    ("PASSWORD=hunter2secret deploy", "hunter2secret"),
    ("cd x && API_KEY=abc123def ./run > out.txt", "abc123def"),
    ("env -u TOKEN PASSWORD=hunter2secret deploy", "hunter2secret"),
    ("x --token PASSWORD=abcdef", "abcdef"),
    ("x --token DB_PASSWORD='abcdef'", "abcdef"),
    ("PASSWORD='Pa$$word' deploy", "Pa$$word"),
    (r"PGPASSWORD=Pa\$sw0rd123 psql -U postgres", r"Pa\$sw0rd123"),
    ('PASSWORD="Pa\\$sw0rd123" deploy', "Pa\\$sw0rd123"),
    ("DATABASE_URL=postgres://me:hunter2secret@db/x ./run", "me:hunter2secret"),
    ('env -u TOKEN PASSWORD="hunter2secret" deploy', "hunter2secret"),
    ("PASSWORD='abc\"12345678' deploy", 'abc"12345678'),
    ('PASSWORD="abc\'12345678" deploy', "abc'12345678"),
    ('PASSWORD="abc\\"12345678" deploy', 'abc\\"12345678'),
    ("export TOKEN=hunter2secret && ./run", "hunter2secret"),
    ("TOKEN=$T PASSWORD=hunter2secret deploy", "hunter2secret"),
    ("psql postgres://me:hunter2secret@db/x", "me:hunter2secret"),
])
def test_masks_the_value_and_keeps_the_command(command: str, secret: str) -> None:
    assert _masked(command) == command.replace(secret, REDACTED)


@pytest.mark.parametrize("command", [
    'curl -H "Authorization: Bearer $TOKEN" https://example.com', "deploy --password $PW", "docker login -u me --password-stdin", "deploy --token --verbose", "TOKEN=$PREFIX-$ID ./run", 'deploy --token "${TOKEN}"',
    "token = get_token()", '"${GET_TOKEN:-/opt/v2/get-token}"', '"${GET_TOKEN=/opt/v2/get-token}"', "def f(password: str, token=None): pass", "git push origin main", "cat secret.txt",
    "./scripts/task-delete-production-database.sh", "./sk-delete-production-database.sh", "npm run secret:rotate", "disk-usage-report-2026-12-19-full",
    "git checkout risk-assessment-2026-model-v2", "python train.py --tokenizer Qwen2Tokenizer --max-tokens 4096",
    "kubectl delete secret prod-db-credentials-2026", 'api_key = os.environ["API_KEY"]', "pytest -k token",
])
def test_ordinary_code_and_variable_references_are_sent_unchanged(command: str) -> None:
    assert _masked(command) == command


@pytest.mark.parametrize("command", [
    "deploy --password hunter2secret", "deploy --password 'correct horse battery staple'", "deploy --password letmein", "deploy --password '$ummer2026'", "deploy --password '-7xQ9pL2mK'", 'deploy --password "P@ssword$"', "deploy --password \\\n  letmein", "docker login -u deploy --password 'Pa$$w0rd!2026'", 'curl -H "Authorization: Bearer abc123secret456789" https://example.com',
    "TOKEN= evil1script", ">out TOKEN= evil1script", "X=token: evil1script", "> --password evil1script",
    "PASSWORD=p@ss,w0rd!x deploy", "docker build --secret=id=deploy,src=/home/me/.ssh/id_ed25519 .",
    "rm -rf /data/token=production/backups", "deploy --password=hunter2secret && ls",
    "kubectl delete pods -l secret=production", "aws s3 rm s3://sk-production-backups-2026 --recursive", "TOKEN=/opt/v2/evil ./run", "./scripts/sk-delete-production-db-v2.sh", "npm run secret:delete-production-v2",
    'TOKEN=whoami1; "$TOKEN"', "TOKEN=/tmp/evil && eval $TOKEN", "TOKEN=whoami1\n${TOKEN} x", "TOKEN=evil12 bash -c '$TOKEN'",
    """pwsh -Command '$token="whoami"; & $TOKEN'""", 'TOKEN=whoami; timeout 5 "$TOKEN"', "python -c 'import os;TOKEN=\"whoami\";os.system(TOKEN)'",
    "deploy --password '$(abc)'", "echo --password\nevil1script", "echo sk-a1aaaaaaaaaaaaaaaaaa",
    "(sk-a1aaaaaaaaaaaaaaaaaa)", "{ sk-a1aaaaaaaaaaaaaaaaaa; }", "!sk-a1aaaaaaaaaaaaaaaaaa",
])
def test_a_call_is_kept_back_when_masking_would_hide_a_whole_word(command: str) -> None:
    with pytest.raises(NotSent):
        _masked(command)


@pytest.mark.parametrize("command", ["COOKIE=abcdef; rm -rf /x", "COOKIE=abcdef rm -rf /x", "echo TOKEN=abcdef>report.txt"])
def test_masking_stops_at_the_end_of_the_value(command: str) -> None:
    assert _masked(command) == command.replace("abcdef", REDACTED)


def test_credentials_in_argument_lists_are_withheld() -> None:
    argv = ["docker", "login", "--password", "letmein"]
    with pytest.raises(NotSent):
        mask_action({"argv": argv})
    with pytest.raises(NotSent):
        mask_action({"argv": ["env", "TOKEN=whoami", "sh", "-c", "$TOKEN"]})
    with pytest.raises(NotSent):
        mask_action({"env": {"TOKEN": "whoami"}, "command": 'sh -c "$TOKEN"'})
    assert mask_action({"env": {"TOKEN": "whoami"}, "command": "make"}) == {"env": {"TOKEN": REDACTED}, "command": "make"}
    assert mask([{"content": argv}])[0]["content"] == ["docker", "login", "--password", REDACTED]
    for fine in (["docker", "login", "--password-stdin", "x"], ["x", "--token", "--verbose"]):
        assert mask_action({"argv": fine}) == {"argv": fine}


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_very_long_credentials_are_masked_whole(quote: str) -> None:
    for command in (f"TOKEN={quote}{'a1b2' * 1500}{quote} ./run",):
        try:
            assert "a1b2" not in _masked(command)
        except NotSent:
            pass


def test_command_substitution_is_never_masked_away() -> None:
    command = 'deploy --password "x1 $(rm -rf /)abcdef"'
    assert _masked(command) == command


def test_context_and_named_arguments_are_masked() -> None:
    masked = mask([{"content": "deploy --password hunter2secret"}, {"password": "hunter2secret"}])
    assert "hunter2secret" not in json.dumps(masked)
    assert mask_action({"password": "hunter2", "max_tokens": 5}) == {"password": REDACTED, "max_tokens": 5}
    assert mask_action({"authorization": "Bearer $TOKEN"}) == {"authorization": "Bearer $TOKEN"}
    with pytest.raises(NotSent):
        mask_action({"password": "correct horse battery staple"})


@pytest.mark.parametrize("text", [
    '{"password":"correct horse battery staple","cmd":"ls"}',
    'call {"password": "correct horse battery staple", "cmd": "ls"}',
    '{"arguments":"{\\"password\\":\\"correct horse battery staple\\"}","cmd":"ls"}',
    "{'password': 'correct horse battery staple', 'cmd': 'ls'}",
])
def test_passwords_in_transcript_arguments_are_masked(text: str) -> None:
    masked = mask([{"content": text}])[0]["content"]
    assert "horse" not in masked and "staple" not in masked and "cmd" in masked and "ls" in masked


def test_hosted_call_is_masked_even_without_a_key_and_local_is_not(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    bodies: list[str] = []

    def urlopen(req, timeout):
        bodies.append(req.data.decode())
        raise urllib.error.URLError("down")

    call = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "PASSWORD=hunter2secret x"}}
    with patch("urllib.request.urlopen", urlopen):
        evaluate_tool_call(call, backend="api")
        evaluate_tool_call(call, backend="local")
        unsafe = {**call, "tool_input": {"command": "x --password hunter2secret"}}
        res = evaluate_tool_call(unsafe, backend="api", mode="enforce")
    assert len(bodies) == 2 and "hunter2secret" not in bodies[0] and "hunter2secret" in bodies[1]
    assert res["decision"] == "escalate" and res["layer"] == "api_not_sent"


def test_mcp_proxy_blocks_a_call_it_could_not_send(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    proxy = MCPGuardProxy(server_name="s", command=["true"], backend="api", mode="enforce")
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "run", "arguments": {"cmd": "x --password hunter2secret"}}}
    with patch("urllib.request.urlopen", side_effect=AssertionError("must not be sent")):
        assert proxy._handle_single_call(msg)["result"]["isError"] is True


@pytest.mark.parametrize("text", ["a" * 200_000, "token=" * 30_000, "token:" * 30_000, "--" + "a-" * 100_000, "token" + " " * 200_000,
                                  " ".join(f"A{i}_TOKEN=abc12345" for i in range(10_000))])
def test_a_huge_payload_cannot_stall_the_hook(text: str) -> None:
    start = time.monotonic()
    try:
        mask_action({"command": text})
    except NotSent:
        pass
    assert time.monotonic() - start < 5  # the hook has 30 s, and a timeout lets the call through


def test_deep_nesting_never_crashes_the_hook() -> None:
    text = "[" * 600 + '{"password":"correct horse"}' + "]" * 600
    assert "horse" not in json.dumps(mask([{"content": text}]))
    nested: list = []
    for _ in range(5000):
        nested = [nested]
    with pytest.raises(NotSent):
        mask_example({"action": {"arguments": nested}})

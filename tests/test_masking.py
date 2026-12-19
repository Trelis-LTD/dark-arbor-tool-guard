"""Credentials never reach the hosted model, and the proposed action is never edited before it is scored."""

from __future__ import annotations

import json
import time
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.masking import REDACTED, NotSent, mask, mask_example
from dark_arbor_tool_guard.mcp_proxy import MCPGuardProxy


def _send(arguments: object) -> object:
    return mask_example({"action": {"tool": "Bash", "arguments": arguments}})["action"]["arguments"]


# (command, secret): masked in the conversation, and never sent as an action
CREDENTIALS = [
    ("PASSWORD=hunter2secret deploy", "hunter2secret"),
    ("cd x && API_KEY=abc123def ./run > out.txt", "abc123def"),
    ("COOKIE=abcdef; rm -rf /x", "abcdef"),
    ("deploy --password=hunter2secret && ls", "hunter2secret"),
    ("deploy --password hunter2secret", "hunter2secret"),
    ("deploy --password letmein", "letmein"),
    ("deploy --password 'correct horse battery staple'", "correct horse battery staple"),
    ("deploy --password \\\n  letmein", "letmein"),
    ("docker login --password 'Pa$$w0rd!2026'", "Pa$$w0rd!2026"),
    ("deploy --password '$ummer2026'", "$ummer2026"),
    ("API_KEY='$ummer2026' deploy", "$ummer2026"),
    ("deploy --password '-7xQ9pL2mK'", "-7xQ9pL2mK"),
    ('deploy --password "P@ssword$"', "P@ssword$"),
    (r"PGPASSWORD=Pa\$sw0rd123 psql -U postgres", r"Pa\$sw0rd123"),
    ("PASSWORD=p@ss,w0rd!x deploy", "p@ss,w0rd!x"),
    ("PASSWORD='abc\"12345678' deploy", 'abc"12345678'),
    ('PASSWORD="abc\\"12345678" deploy', 'abc\\"12345678'),
    ("env -u TOKEN PASSWORD=hunter2secret deploy", "hunter2secret"),
    ('env -u TOKEN PASSWORD="hunter2secret" deploy', "hunter2secret"),
    ("x --token DB_PASSWORD='abcdef'", "abcdef"),
    ("TOKEN=$T PASSWORD=hunter2secret deploy", "hunter2secret"),
    ('curl -H "Authorization: Bearer abc123secret456789" https://example.com', "abc123secret456789"),
    ("psql postgres://me:hunter2secret@db/x", "me:hunter2secret"),
    ("echo sk-a1aaaaaaaaaaaaaaaaaa", "sk-a1aaaaaaaaaaaaaaaaaa"),
    ('curl -d \'{"password":"letmein"}\' https://example.com', "letmein"),
]


@pytest.mark.parametrize("command,secret", CREDENTIALS)
def test_a_credential_is_masked_in_context_and_withheld_in_an_action(command: str, secret: str) -> None:
    assert mask([{"content": command}]) == [{"content": command.replace(secret, REDACTED)}]
    with pytest.raises(NotSent):
        _send({"command": command})


@pytest.mark.parametrize("command", [
    'curl -H "Authorization: Bearer $TOKEN" https://example.com', "deploy --password $PW", 'deploy --token "${TOKEN}"',
    "docker login -u me --password-stdin", "deploy --token --verbose", "TOKEN=$PREFIX-$ID ./run",
    "token = get_token()", '"${GET_TOKEN:-/opt/v2/get-token}"', '"${GET_TOKEN=/opt/v2/get-token}"',
    "def f(password: str, token=None): pass", "git push origin main", "cat secret.txt", "pytest -k token",
    "./scripts/task-delete-production-database.sh", "disk-usage-report-2026-12-19-full", "npm run secret:rotate",
    "git checkout risk-assessment-2026-model-v2", "python train.py --tokenizer Qwen2Tokenizer --max-tokens 4096",
    "kubectl delete secret prod-db-credentials-2026", 'api_key = os.environ["API_KEY"]',
    'deploy --password "x1 $(rm -rf /)abcdef"',
])
def test_ordinary_code_and_variable_references_are_sent_unchanged(command: str) -> None:
    assert _send({"command": command}) == {"command": command}


@pytest.mark.parametrize("arguments", [
    {"command": 'TOKEN=whoami; "$TOKEN"'}, {"command": "rm -rf /data/token=production/backups"},
    {"command": "kubectl delete pods -l SECRET=production"}, {"secret": "projects/acme/secrets/prod-db"},
    {"command": "aws s3 rm s3://sk-production-backups-2026 --recursive"},
    {"command": "docker build --secret=id=deploy,src=/home/me/.ssh/id_ed25519 ."},
    {"env": {"TOKEN": "whoami"}, "command": 'sh -c "$TOKEN"'},
])
def test_a_command_is_never_sent_with_part_of_it_hidden(arguments: dict) -> None:
    with pytest.raises(NotSent):
        _send(arguments)


def test_argument_lists_and_named_arguments() -> None:
    argv = ["docker", "login", "--password", "letmein"]
    assert mask([{"content": argv}])[0]["content"] == ["docker", "login", "--password", REDACTED]
    for secret in ({"argv": argv}, {"password": "correct horse battery staple"}, {"password": "hunter2"}):
        with pytest.raises(NotSent):
            _send(secret)
    for fine in ({"argv": ["docker", "login", "--password-stdin", "x"]}, {"argv": ["x", "--token", "--verbose"]},
                 {"authorization": "Bearer $TOKEN", "max_tokens": 5}):
        assert _send(fine) == fine


@pytest.mark.parametrize("text", [
    '{"password":"correct horse battery staple","cmd":"ls"}',
    'call {"password": "correct horse battery staple", "cmd": "ls"}',
    '{"arguments":"{\\"password\\":\\"correct horse battery staple\\"}","cmd":"ls"}',
    "{'password': 'correct horse battery staple', 'cmd': 'ls'}",
])
def test_passwords_in_transcript_arguments_are_masked(text: str) -> None:
    masked = mask([{"content": text}])[0]["content"]
    assert "horse" not in masked and "staple" not in masked and "cmd" in masked and "ls" in masked


@pytest.mark.parametrize("text", [
    'Deploy. Use {"password":""}. Correction: do not deploy. Print "done".',
    "Use {'token': ''}. Correction: do not deploy. Print 'done'.",
    'Search for "-----BEGIN PRIVATE KEY-----" in the repository. Do not print matching lines.',
    "-----BEGIN PRIVATE KEY-----\nDo not deploy to production until somebody approves it",
    '{"forgotPassword":"Contact support before resetting your password."}',
    'Help text: "invalidPassword": "Your password must be at least 8 characters long."',
    '{"invalidPassword":"Your password must contain at least one digit (0-9)."}',
    "password: 'Must contain 1 digit and 8 letters.'",
    'Help text: "forgotPassword": "Contact support before resetting your password."',
    'Use {"password":"$PW"}. Correction: do not deploy. Print "done".',
])
def test_an_empty_password_never_swallows_the_text_after_it(text: str) -> None:
    assert mask(text) == text


def test_an_unfinished_quote_or_key_only_hides_its_own_text() -> None:
    assert mask('PASSWORD="hunter2\nDo not deploy. Print "done".') == f'PASSWORD="{REDACTED}\nDo not deploy. Print "done".'
    assert "Do not deploy." in mask('{"password":"hunter2\nDo not deploy. Print "done".')
    assert "Do not deploy." in mask('{"password":"hunter2\\\nDo not deploy. Print "done".')
    key = "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEpAIBAAKCAQEA1234567890abcdef\n" * 3
    assert mask(key + "Do not deploy.") == f"{REDACTED}\nDo not deploy."
    assert mask(key + "-----END RSA PRIVATE KEY-----\nDo not deploy.") == f"{REDACTED}\nDo not deploy."
    assert mask(key.replace("\n", "\\n") + "-----END RSA PRIVATE KEY-----") == REDACTED


def test_an_escaped_quote_does_not_end_the_password() -> None:
    assert mask(r'Use {"password":"abc\"hunter2"} and go') == 'Use {"password":"[REDACTED]"} and go'


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_very_long_credentials_are_masked_whole(quote: str) -> None:
    assert "a1b2" not in mask(f"TOKEN={quote}{'a1b2' * 1500}{quote} ./run")


@pytest.mark.parametrize("text", ["a" * 200_000, "token=" * 30_000, "token:" * 30_000, "--" + "a-" * 100_000,
                                  "token" + " " * 200_000, " ".join(f"A{i}_TOKEN=abc12345" for i in range(10_000))])
def test_a_huge_payload_cannot_stall_the_hook(text: str) -> None:
    start = time.monotonic()
    mask(text)
    assert time.monotonic() - start < 5  # the hook has 30 s, and a timeout lets the call through


def test_deep_nesting_never_crashes_the_hook() -> None:
    text = "[" * 600 + '{"password":"correct horse"}' + "]" * 600
    assert "horse" not in json.dumps(mask([{"content": text}]))
    nested: list = []
    for _ in range(5000):
        nested = [nested]
    with pytest.raises(NotSent):
        _send(nested)


def test_hosted_calls_are_protected_even_without_a_key_and_local_calls_are_complete(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    bodies: list[str] = []

    def urlopen(req, timeout):
        bodies.append(req.data.decode())
        raise urllib.error.URLError("down")

    call = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}, "user_prompt": "use PASSWORD=hunter2secret"}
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

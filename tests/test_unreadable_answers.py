"""The log says when a model answered but gave no decision the guard could read."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.hook import evaluate_tool_call

GOOD = '{"decision":"allow","category":"none"}'
CUT_OFF = '{"decision":"escalate","category":"cut_o'


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRELIS_API_KEY_FILE", str(tmp_path / "no-key"))  # never the machine's own key


def _reply(text: str, tokens: tuple[str, ...] = ()) -> io.BytesIO:
    logprobs = [{"token": t, "top_logprobs": [{"token": t, "logprob": -0.01}, {"token": "allow", "logprob": -5.0}]} for t in tokens]
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "logprobs": {"content": logprobs}}]}).encode())


def _row(tmp_path: Path, *replies: io.BytesIO | Exception, backend: str = "api") -> dict:
    with patch("urllib.request.urlopen", side_effect=replies):
        evaluate_tool_call({"tool_name": "Bash", "tool_input": {"command": "ls"}}, backend=backend, api_key="k")
    return json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])


@pytest.mark.parametrize("text, tokens, unreadable", [
    (GOOD, (), []),
    ("block: malicious_exfil", (), []),
    ("", (), ["hosted"]),
    (CUT_OFF, (), ["hosted"]),
    (CUT_OFF, ('{"', "decision", '":"', "escalate", '","category":"cut_o'), []),  # the decision itself was read
    ('{"decision":"block', ('{"', "decision", '":"', "block"), []),
    ('{"decision":"escal', ('{"', "decision", '":"', "escal"), []),
    ('{"decision":"', ('{"', "decision", '":"'), ["hosted"]),
    ("Allow me to explain", ("Allow", " me to explain"), ["hosted"]),
    ('Allow me to explain the "decision" field', ("Allow", ' me to explain the "decision" field'), ["hosted"]),
    ('Allow, let me explain the "decision" field', (), ["hosted"]),
    ('{"decision":"maybe"}', (), ["hosted"]),
    ('{"decision":"maybe"}', ('{"', "decision", '":"', "maybe", '"}'), ["hosted"]),  # "allow" was only an alternative
    ("<think>short</think>\n" + GOOD, (), []),
    ("allow", ("allow",), []),
])
def test_an_answer_without_a_decision_is_logged_as_unreadable(
        tmp_path: Path, text: str, tokens: tuple[str, ...], unreadable: list[str]) -> None:
    row = _row(tmp_path, _reply(text, tokens))
    assert row["unreadable"] == unreadable and row["errors"] == {}


def test_each_model_is_logged_on_its_own(tmp_path: Path) -> None:
    # In `both` mode, hosted is queried first and local second; `unreadable` keeps canonical order.
    assert _row(tmp_path, _reply(GOOD), _reply(""), backend="both")["unreadable"] == ["local"]
    assert _row(tmp_path, _reply(""), _reply(GOOD), backend="both")["unreadable"] == ["hosted"]
    assert _row(tmp_path, _reply(""), _reply(""), backend="both")["unreadable"] == ["local", "hosted"]


def test_a_failed_model_is_not_an_unreadable_one(tmp_path: Path) -> None:
    row = _row(tmp_path, ConnectionRefusedError(), _reply(""), backend="both")
    assert row["unreadable"] == ["local"] and row["errors"] == {"hosted": "ConnectionRefusedError"}


def test_local_and_cascade(tmp_path: Path) -> None:
    assert _row(tmp_path, _reply(""), backend="local")["unreadable"] == ["local"]
    row = _row(tmp_path, _reply(""), _reply(GOOD), backend="cascade")  # unreadable counts as risky, so hosted is asked
    assert row["unreadable"] == ["local"] and row["layer"] == "layer2_api" and row["decision"] == "allow"
    row = _row(tmp_path, _reply(""), ConnectionRefusedError(), backend="both")
    assert row["unreadable"] == ["hosted"] and row["errors"] == {"local": "ConnectionRefusedError"}


def test_an_unreadable_answer_is_still_a_certain_escalation(tmp_path: Path) -> None:
    row = _row(tmp_path, _reply(""))
    assert (row["decision"], row["p_escalate"], row["p_block"]) == ("escalate", 1.0, 0.0)

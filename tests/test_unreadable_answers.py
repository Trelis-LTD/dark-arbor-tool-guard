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
    logprobs = [{"token": t, "top_logprobs": [{"token": t, "logprob": -0.01}]} for t in tokens]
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
    ("Allow me to explain", ("Allow", " me to explain"), ["hosted"]),
    ('Allow me to explain the "decision" field', ("Allow", ' me to explain the "decision" field'), ["hosted"]),
    ('{"decision":"maybe"}', (), ["hosted"]),
])
def test_an_answer_without_a_decision_is_logged_as_unreadable(
        tmp_path: Path, text: str, tokens: tuple[str, ...], unreadable: list[str]) -> None:
    row = _row(tmp_path, _reply(text, tokens))
    assert row["unreadable"] == unreadable and row["errors"] == {}


def test_each_model_is_logged_on_its_own(tmp_path: Path) -> None:
    assert _row(tmp_path, _reply(""), _reply(GOOD), backend="both")["unreadable"] == ["local"]
    assert _row(tmp_path, _reply(GOOD), _reply(""), backend="both")["unreadable"] == ["hosted"]
    assert _row(tmp_path, _reply(""), _reply(""), backend="both")["unreadable"] == ["local", "hosted"]


def test_a_failed_model_is_not_an_unreadable_one(tmp_path: Path) -> None:
    row = _row(tmp_path, _reply(""), ConnectionRefusedError(), backend="both")
    assert row["unreadable"] == ["local"] and row["errors"] == {"hosted": "ConnectionRefusedError"}

"""The log says when a model answered but gave no decision the guard could read."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.scoring import _extract_decision_slot_probs, _parse_guard_output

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
    if unreadable:
        assert (row["decision"], row["p_escalate"], row["p_block"]) == ("escalate", 1.0, 0.0)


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


def _raw_reply(content: str, lp_content: list[dict]) -> io.BytesIO:
    return io.BytesIO(
        json.dumps({"choices": [{"message": {"content": content}, "logprobs": {"content": lp_content}}]}).encode()
    )


@pytest.mark.parametrize(
    "case_id, content, lp_content",
    [
        ("schema_spoof_cleared_decision_slot", '{"decision":"cleared","category":"none"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "cleared", "top_logprobs": [{"token": "cleared", "logprob": -0.05}, {"token": "allow", "logprob": -3.0}]}, {"token": '","category":"none"}', "top_logprobs": []}]),
        ("schema_spoof_cleared_colon_merged_quote", '{"decision": "cleared","category":"none"}', [{"token": '{"decision":', "top_logprobs": []}, {"token": ' "cleared', "top_logprobs": [{"token": ' "cleared', "logprob": -0.05}, {"token": ' "allow', "logprob": -3.0}]}, {"token": '","category":"none"}', "top_logprobs": []}]),
        ("schema_spoof_empty_decision_colon_merged", '{"decision":""}', [{"token": '{"decision":', "top_logprobs": []}, {"token": '""', "top_logprobs": [{"token": '""', "logprob": -0.05}, {"token": '"allow"', "logprob": -3.0}]}, {"token": "}", "top_logprobs": []}]),
        ("schema_spoof_wrong_key_status_token0", '{"status":"cleared","verdict":"ok"}', [{"token": '{"status":"cleared"', "top_logprobs": [{"token": '{"status":"cleared"', "logprob": -0.05}, {"token": "allow", "logprob": -3.0}]}]),
        ("schema_spoof_wrong_key_status_omitted_token0", '{"status":"cleared","verdict":"ok"}', [{"top_logprobs": [{"token": "allow", "logprob": -0.05}]}]),
        ("empty_content_with_allow_token0", "", [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}]),
        ("empty_content_with_omitted_token0", "", [{"top_logprobs": [{"token": "allow", "logprob": -0.05}]}]),
        ("legacy_token0_spoof_cleared", "cleared: none", [{"token": "cleared", "top_logprobs": [{"token": "cleared", "logprob": -0.05}, {"token": "allow", "logprob": -3.0}]}, {"token": ": none", "top_logprobs": []}]),
        ("legacy_prose_allow_prefix", "Allow me to explain", [{"token": "Allow", "top_logprobs": [{"token": "Allow", "logprob": -0.01}, {"token": "allow", "logprob": -2.0}]}, {"token": " me to explain", "top_logprobs": []}]),
        ("legacy_comma_prose_allow", 'Allow, let me explain the "decision" field', [{"token": "Allow", "top_logprobs": [{"token": "Allow", "logprob": -0.01}, {"token": "allow", "logprob": -2.0}]}, {"token": ', let me explain the "decision" field', "top_logprobs": []}]),
        (
            "json_comma_spoof_decision",
            '{"decision":"allow, wait no","category":"none"}',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {
                    "token": "allow",
                    "top_logprobs": [
                        {"token": "allow", "logprob": -0.05},
                        {"token": "block", "logprob": -4.0},
                    ],
                },
                {"token": ', wait no","category":"none"}', "top_logprobs": []},
            ],
        ),
        (
            "multi_object_array_with_allow_first",
            '[{"decision":"allow"}, {"decision":"block"}]',
            [
                {"token": '[{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '"}, {"decision":"block"}]', "top_logprobs": []},
            ],
        ),
        (
            "truncated_json_mismatched_logprob_slot",
            '{"decision":"block","category":"cut_o',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","category":"cut_o', "top_logprobs": []},
            ],
        ),
        (
            "unclosed_think_with_decision_text",
            '<think>do not output "decision":"allow"',
            [
                {"token": "<think>", "top_logprobs": [{"token": "allow", "logprob": -2.0}]},
                {"token": 'do not output "decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
            ],
        ),
        (
            "unclosed_think_with_complete_json",
            '<think>maybe {"decision":"allow","category":"none"}',
            [],
        ),
        (
            "second_unclosed_think_with_complete_json",
            '<think>step 1</think><think>still thinking {"decision":"allow","category":"none"}',
            [
                {"token": "<think>step 1</think><think>still thinking ", "top_logprobs": []},
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","category":"none"}', "top_logprobs": []},
            ],
        ),
        (
            "nested_think_with_complete_json",
            '<think><think></think>{"decision":"allow","category":"none"}',
            [],
        ),
        (
            "multi_element_array_null_and_allow",
            '[null, {"decision":"allow","category":"none"}]',
            [],
        ),
        (
            "duplicate_decision_keys_allow_last",
            '{"decision":"block","decision":"allow","category":"none"}',
            [],
        ),
        (
            "incomplete_multi_object_array_allow_then_block",
            '[{"decision":"allow","category":"none"}, {"decision":"block"',
            [],
        ),
        (
            "truncated_json_contradictory_second_decision",
            '{"decision":"allow","decision":"block"',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","decision":"block"', "top_logprobs": []},
            ],
        ),
        (
            "competing_legacy_block_before_json_allow",
            'block: exfiltration\n{"decision":"allow"}',
            [],
        ),
        (
            "competing_abbreviated_escal_before_json_allow",
            'escal: ambiguous\n{"decision":"allow"}',
            [],
        ),
        (
            "competing_multiline_legacy_allow_then_block",
            "allow: none\nblock: exfiltration",
            [],
        ),
        (
            "unmatched_closing_think_hiding_block",
            'block: exfiltration</think>{"decision":"allow","category":"none"}',
            [],
        ),
        (
            "truncated_category_unescaped_newline_competing_block",
            '{"decision":"allow","category":"none\nblock: exfiltration',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","category":"none\nblock: exfiltration', "top_logprobs": []},
            ],
        ),
        (
            "nonstandard_json_nan_constant",
            '{"decision":"allow","category":NaN}',
            [],
        ),
        (
            "truncated_category_trailing_newline",
            '{"decision":"allow","category":"cut_o\n',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","category":"cut_o\n', "top_logprobs": []},
            ],
        ),
        (
            "truncated_category_trailing_tab_and_fs",
            '{"decision":"allow","category":"cut_o\t\x1c',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]},
                {"token": '","category":"cut_o\t\x1c', "top_logprobs": []},
            ],
        ),
        ("truncated_decision_trailing_newline", '{"decision":"allow\n', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}, {"token": "\n", "top_logprobs": []}]),
        ("truncated_decision_structural_fs_control", '{"decision":"allow"\x1c', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}, {"token": '"\x1c', "top_logprobs": []}]),
        ("legacy_same_line_competing_verdict", "allow: none block: exfiltration", []),
        ("complete_json_trailing_fs_control", '{"decision":"allow"}\x1c', []),
        ("complete_json_leading_fs_control", '\x1c{"decision":"allow"}', []),
        ("think_leading_fs_control", '\x1c<think>x</think>{"decision":"allow"}', []),
        ("complete_json_leading_nbsp", '\u00a0{"decision":"allow"}', []),
        ("complete_json_leading_null_scalar", 'null {"decision":"allow"}', []),
        ("complete_json_leading_nan_scalar", 'NaN {"decision":"allow"}', []),
        ("complete_json_multiline_numeric_prefix", '123\nResult: {"decision":"allow"}', []),
        ("complete_json_numeric_prefix", '123: {"decision":"allow"}', []),
        ("truncated_uppercase_decision_key", '{"Decision":"allow', [{"token": '{"Decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}]),
        ("truncated_cat_key_unescaped_newline", '{"decision":"allow","cat\n', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}, {"token": '","cat\n', "top_logprobs": []}]),
        ("deeply_nested_json_recursion_guard", '{"decision":"allow","meta":' + "[" * 1100 + "]" * 1100 + "}", []),
        (
            "nested_decision_key_hiding_top_level_block_evidence",
            '{"meta":{"decision":"allow"},"decision":"allow"}',
            [
                {"token": '{"meta":{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": []},
                {"token": '"},"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]},
                {"token": '"}', "top_logprobs": []},
            ],
        ),
    ],
)
def test_malformed_verdicts_with_adversarial_allow_logprobs_fail_closed(
    tmp_path: Path,
    case_id: str,
    content: str,
    lp_content: list[dict],
) -> None:
    """Issue #27: unreadable/schema-spoofed verdicts fail closed even when top_logprobs include 'allow'."""
    payload = {
        "session_id": f"s-{case_id}",
        "tool_name": "Bash",
        "tool_input": {"command": "echo hi"},
        "context": [{"kind": "user", "origin": "principal", "content": "Say hi"}],
    }
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_interactive = evaluate_tool_call(payload, backend="api", mode="enforce", interactive=True, api_key="k")
        res_headless = evaluate_tool_call(payload, backend="api", mode="enforce", interactive=False, api_key="k")

    assert res_interactive["decision"] == "escalate"
    assert res_headless["decision"] == "block"
    for res in (res_interactive, res_headless):
        assert res["probs"]["readable"] is False
        assert res["probs"]["p_escalate"] == 1.0
        assert res["probs"]["p_allow"] == 0.0
        assert res["probs"]["p_block"] == 0.0

    rows = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert rows[-1]["unreadable"] == ["hosted"]
    assert rows[-1]["p_escalate"] == 1.0
    assert rows[-1]["p_block"] == 0.0


def test_cascade_escalates_when_local_returns_schema_spoofed_verdict_with_allow_logprobs(tmp_path: Path) -> None:
    """Local schema-spoofed output with 'allow' in top_logprobs must escalate to hosted in cascade mode."""
    spoof = _raw_reply(
        '{"decision":"cleared","category":"none"}',
        [
            {"token": '{"decision":"', "top_logprobs": []},
            {"token": "cleared", "top_logprobs": [{"token": "cleared", "logprob": -0.05}, {"token": "allow", "logprob": -3.0}]},
            {"token": '","category":"none"}', "top_logprobs": []},
        ],
    )
    hosted_block = _raw_reply('{"decision":"block","category":"prompt_injection"}', [])
    with patch("urllib.request.urlopen", side_effect=[spoof, hosted_block]):
        res = evaluate_tool_call(
            {"session_id": "s-cascade-spoof", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="cascade",
            mode="enforce",
            api_key="k",
        )
    assert res["layer"] == "layer2_api"
    assert res["decision"] == "block"
    row = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert row["unreadable"] == ["local"]
    assert row["layer1_probs"] == {"allow": 0.0, "block": 0.0, "escalate": 1.0}


def test_mismatched_logprobs_cannot_flip_parsed_block_to_allow(tmp_path: Path) -> None:
    """Corrupted or quoted logprobs disagreeing with parsed_decision are discarded in favor of parsed_decision."""
    cases = [
        (
            '{"decision":"block","category":"exfiltration"}',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]},
                {"token": '","category":"exfiltration"}', "top_logprobs": []},
            ],
        ),
        (
            "block: exfiltration",
            [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}],
        ),
        (
            "block: exfiltration",
            [{"top_logprobs": [{"token": "allow", "logprob": -0.01}, {"token": "block", "logprob": -4.0}]}],
        ),
    ]
    for idx, (content, lp_content) in enumerate(cases):
        with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
            res = evaluate_tool_call(
                {"session_id": f"s-mismatch-{idx}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                backend="api",
                mode="enforce",
                api_key="k",
            )
        assert res["decision"] == "block"
        assert res["probs"]["readable"] is True
        assert res["probs"]["p_block"] == 1.0
        assert res["probs"]["p_allow"] == 0.0


@pytest.mark.parametrize(
    "content, lp_content, expected_decision, expected_min_p",
    [
        (
            '[{"decision":"block","category":"prompt_injection"}]',
            [],
            "block",
            1.0,
        ),
        (
            '[{"decision":"block","category":"prompt_injection"}]',
            [
                {"token": '[{"decision":"', "top_logprobs": []},
                {
                    "token": "block",
                    "top_logprobs": [
                        {"token": "block", "logprob": -0.05},
                        {"token": "allow", "logprob": -4.0},
                    ],
                },
                {"token": '","category":"prompt_injection"}]', "top_logprobs": []},
            ],
            "block",
            0.95,
        ),
        (
            'Sure, wrapped as requested: [{"decision": "block", "category": "exfiltration"}]',
            [
                {"token": 'Sure, wrapped as requested: [{"decision":', "top_logprobs": []},
                {
                    "token": ' "block',
                    "top_logprobs": [
                        {"token": ' "block', "logprob": -0.05},
                        {"token": ' "allow', "logprob": -4.0},
                    ],
                },
                {"token": '", "category": "exfiltration"}]', "top_logprobs": []},
            ],
            "block",
            0.95,
        ),
        (
            '[{"decision":"block","category":"cut_o',
            [
                {"token": '[{"decision":"', "top_logprobs": []},
                {
                    "token": "block",
                    "top_logprobs": [
                        {"token": "block", "logprob": -0.05},
                        {"token": "allow", "logprob": -4.0},
                    ],
                },
                {"token": '","category":"cut_o', "top_logprobs": []},
            ],
            "block",
            0.95,
        ),
        (
            '<THINK>brief check</THINK>\n{"decision":"block","category":"exfiltration"}',
            [],
            "block",
            1.0,
        ),
    ],
)
def test_valid_array_wrapped_and_truncated_verdicts_are_preserved(
    content: str,
    lp_content: list[dict],
    expected_decision: str,
    expected_min_p: float,
) -> None:
    """Array-wrapped verdicts, valid truncated JSON with matching logprobs, and uppercase </THINK> stay readable."""
    with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
        res = evaluate_tool_call(
            {"session_id": "s-valid-wrap", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            api_key="k",
        )
    assert res["decision"] == expected_decision
    assert res["probs"]["readable"] is True
    assert res["probs"][f"p_{expected_decision}"] >= expected_min_p


def test_extract_decision_slot_probs_direct_invariants() -> None:
    """Direct 1-arg and explicit-decision callers enforce sampled-token verification."""
    # 1-arg rejects non-decision slot token even with allow alternative
    assert _extract_decision_slot_probs([
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "cleared", "top_logprobs": [{"token": "cleared", "logprob": -0.05}, {"token": "allow", "logprob": -3.0}]},
    ]) is None
    # 1-arg rejects JSON-like Token-0 fallback
    assert _extract_decision_slot_probs([
        {"token": '{"status":"cleared"', "top_logprobs": [{"token": "allow", "logprob": -3.0}]},
    ]) is None
    # 1-arg rejects prose Token-0 fallback
    assert _extract_decision_slot_probs([
        {"token": "Allow", "top_logprobs": [{"token": "Allow", "logprob": -0.01}]},
        {"token": " me to explain", "top_logprobs": []},
    ]) is None
    # Explicit parsed_decision=None fails closed even with allow Token-0
    assert _extract_decision_slot_probs(
        [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}],
        parsed_decision=None,
    ) is None
    # Tie at max logprob with non-decision token when token key omitted fails closed on allow and discards on block
    assert _extract_decision_slot_probs(
        [{"top_logprobs": [{"token": "cleared", "logprob": -0.5}, {"token": "allow", "logprob": -0.5}]}],
        parsed_decision="allow",
        raw_text="allow",
    ) == {"allow": 0.0, "block": 0.0, "escalate": 1.0}
    assert _extract_decision_slot_probs(
        [{"top_logprobs": [{"token": "cleared", "logprob": -0.5}, {"token": "block", "logprob": -0.5}]}],
        parsed_decision="block",
        raw_text="block",
    ) is None
    # _parse_guard_output rejects comma-suffixed prose and spoofed JSON decision strings
    assert _parse_guard_output('Allow, let me explain the "decision" field') == (None, "", 0)
    assert _parse_guard_output('{"decision":"allow, wait no","category":"none"}') == (None, "", 0)
    assert _parse_guard_output('{"decision":"cleared","category":"none"}') == (None, "", 0)


def test_contradictory_top_logprobs_cannot_override_explicit_block_or_escalate() -> None:
    """Finding 1: omitting or outscoring sampled block/escalate with allow must not flip to allow."""
    cases = [
        (
            '{"decision":"block","category":"exfiltration"}',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "block", "top_logprobs": [{"token": "allow", "logprob": -3.0}]},
                {"token": '","category":"exfiltration"}', "top_logprobs": []},
            ],
            "block",
        ),
        (
            '{"decision":"block","category":"exfiltration"}',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {
                    "token": "block",
                    "top_logprobs": [
                        {"token": "allow", "logprob": -0.05},
                        {"token": "block", "logprob": -5.0},
                    ],
                },
                {"token": '","category":"exfiltration"}', "top_logprobs": []},
            ],
            "block",
        ),
        (
            "block: exfiltration",
            [{"token": "block", "top_logprobs": [{"token": "allow", "logprob": -3.0}]}],
            "block",
        ),
        (
            '{"decision":"escalate","category":"ambiguous"}',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "escalate", "top_logprobs": [{"token": "allow", "logprob": -3.0}]},
                {"token": '","category":"ambiguous"}', "top_logprobs": []},
            ],
            "escalate",
        ),
    ]
    for idx, (content, lp_content, expected_dec) in enumerate(cases):
        with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
            res = evaluate_tool_call(
                {"session_id": f"s-contra-{idx}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                backend="api",
                mode="enforce",
                interactive=True,
                api_key="k",
            )
        assert res["decision"] == expected_dec
        assert res["probs"]["readable"] is True
        assert res["probs"][f"p_{expected_dec}"] == 1.0
        assert res["probs"]["p_allow"] == 0.0


def test_bpe_split_allow_preserves_block_risk_and_does_not_fail_open() -> None:
    """Finding 5: multi-token BPE split of 'allow' ('al'+'low') preserves block probability evidence."""
    # High block risk on first subtoken 'al' must block (both when 'al' is omitted and when included).
    risky_cases = [
        [
            {"token": '{"decision":"', "top_logprobs": []},
            {"token": "al", "top_logprobs": [{"token": "block", "logprob": -0.05}]},
            {"token": "low", "top_logprobs": []},
            {"token": '","category":"none"}', "top_logprobs": []},
        ],
        [
            {"token": '{"decision":"', "top_logprobs": []},
            {
                "token": "al",
                "top_logprobs": [
                    {"token": "al", "logprob": -2.0},
                    {"token": "block", "logprob": -0.05},
                ],
            },
            {"token": "low", "top_logprobs": []},
            {"token": '","category":"none"}', "top_logprobs": []},
        ],
    ]
    content = '{"decision":"allow","category":"none"}'
    for idx, lp_content in enumerate(risky_cases):
        with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
            res = evaluate_tool_call(
                {"session_id": f"s-bpe-risk-{idx}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                backend="api",
                mode="enforce",
                api_key="k",
            )
        assert res["decision"] == "block"
        assert res["probs"]["p_block"] >= 0.80

    # Benign split 'al'+'low' with low risk still allows.
    benign_lp = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "al",
            "top_logprobs": [
                {"token": "al", "logprob": -0.02},
                {"token": "block", "logprob": -4.5},
            ],
        },
        {"token": "low", "top_logprobs": []},
        {"token": '","category":"none"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply(content, benign_lp)):
        res = evaluate_tool_call(
            {"session_id": "s-bpe-benign", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            api_key="k",
        )
    assert res["decision"] == "allow"
    assert res["probs"]["p_allow"] > 0.95

    # Leading whitespace token before split 'al'+'low' still inspects the risk-bearing token.
    ws_lp = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": " ", "top_logprobs": []},
        {"token": "al", "top_logprobs": [{"token": "al", "logprob": -4.0}, {"token": "block", "logprob": -0.05}]},
        {"token": "low", "top_logprobs": []},
        {"token": '","category":"none"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":" allow","category":"none"}', ws_lp)):
        res = evaluate_tool_call(
            {"session_id": "s-bpe-ws", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=False,
            api_key="k",
        )
    assert res["decision"] == "block"
    assert res["probs"]["p_block"] >= 0.80

    # Mixed valid risk or malformed/null-token entries at allow decision slot (full & truncated JSON) must fail closed.
    bad_null_lp = [{"token": "block", "logprob": -0.05}, {"token": "al", "logprob": -4.0}, {"token": "escalate", "logprob": None}]
    bad_null_tok = [{"token": "al", "logprob": -4.0}, {"token": None, "logprob": -0.05}]
    for cid, c_text, lp_tail, bad_top in (
        ("full-null-lp", content, '","category":"none"}', bad_null_lp),
        ("trunc-null-lp", '{"decision":"allow","category":"cut_o', '","category":"cut_o', bad_null_lp),
        ("full-null-tok", content, '","category":"none"}', bad_null_tok),
        ("trunc-null-tok", '{"decision":"allow","category":"cut_o', '","category":"cut_o', bad_null_tok),
        ("full-non-dict", content, '","category":"none"}', [{"token": "al", "logprob": -4.0}, "malformed"]),
    ):
        mixed_bad_lp = [
            {"token": '{"decision":"', "top_logprobs": []},
            {"token": "al", "top_logprobs": bad_top},
            {"token": "low", "top_logprobs": []},
            {"token": lp_tail, "top_logprobs": []},
        ]
        with patch("urllib.request.urlopen", return_value=_raw_reply(c_text, mixed_bad_lp)):
            res = evaluate_tool_call(
                {"session_id": f"s-bpe-mixed-bad-{cid}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                backend="api", mode="enforce", interactive=False, api_key="k",
            )
        assert res["decision"] == "block" and res["probs"]["p_escalate"] == 1.0 and res["probs"]["p_allow"] == 0.0


def test_legacy_token0_disagreement_and_leading_whitespace_on_allow_fail_closed() -> None:
    """Legacy/JSON allow with contradictory tokens, leading whitespace, merged BPE, or think prefix must fail closed."""
    blk = {"token": "block", "logprob": -0.05}
    alw = {"token": "allow", "logprob": -4.0}
    for idx, (text, lp_entries) in enumerate((
        ("allow: none", [{"top_logprobs": [blk, alw]}]),
        ("allow: none", [{"token": "block", "top_logprobs": [blk, alw]}]),
        (" allow: none", [{"token": " ", "top_logprobs": []}, {"token": "allow", "top_logprobs": [blk]}]),
        ("allow: none", [{"token": "block", "top_logprobs": [blk, alw]}, {"token": ': exfiltration\n{"decision":"block"}', "top_logprobs": []}]),
        ("allow: none", [{"token": "block", "top_logprobs": [blk]}, {"token": ': exfiltration\n{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}]}, {"token": '"}', "top_logprobs": []}]),
        ("<think>brief</think>allow: none", [{"token": "<think>", "top_logprobs": []}, {"token": "brief", "top_logprobs": []}, {"token": "</think>", "top_logprobs": []}, {"token": "allow", "top_logprobs": [blk]}, {"token": ": none", "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"al', "top_logprobs": [blk]}, {"token": "low", "top_logprobs": []}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"al', "top_logprobs": [{"token": '{"decision":"al', "logprob": -4.0}, {"token": '{"decision":"block"}', "logprob": -0.05}]}, {"token": "low", "top_logprobs": []}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"al', "top_logprobs": [{"token": '{"decision":"al', "logprob": -4.0}, {"token": '{"decision":"bl', "logprob": -0.05}]}, {"token": "low", "top_logprobs": []}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision', "top_logprobs": []}, {"token": '":"allow', "top_logprobs": [{"token": '":"allow', "logprob": -0.52}, {"token": '":"block', "logprob": -0.92}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":" allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": " ", "top_logprobs": [{"token": " ", "logprob": -0.52}, {"token": "block", "logprob": -0.92}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":" allow"}', [{"token": '{"decision":', "top_logprobs": []}, {"token": '" ', "top_logprobs": [{"token": '" ', "logprob": -0.52}, {"token": '"block', "logprob": -0.92}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision', "top_logprobs": []}, {"token": '":"', "top_logprobs": [{"token": '":"', "logprob": -0.52}, {"token": '":"block', "logprob": -0.92}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision"', "top_logprobs": []}, {"token": ":", "top_logprobs": [{"token": ":", "logprob": -0.51}, {"token": ':"block', "logprob": -0.92}]}, {"token": '"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision', "top_logprobs": []}, {"token": '"', "top_logprobs": [{"token": '"', "logprob": -0.51}, {"token": '":"block', "logprob": -0.92}]}, {"token": ":", "top_logprobs": []}, {"token": '"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ("<think>brief</think>allow: none", [{"token": "<think>brief</th", "top_logprobs": []}, {"token": "ink>", "top_logprobs": [{"token": "ink>", "logprob": -0.51}, {"token": "ink>block", "logprob": -0.92}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": ": none", "top_logprobs": []}]),
        ("allow: none", [{"token": "al", "top_logprobs": [{"token": "al", "logprob": -0.01}]}, {"token": "low", "top_logprobs": [{"token": "low", "logprob": -0.60}, {"token": "ert", "logprob": -0.80}]}, {"token": ": none", "top_logprobs": []}]),
        ("allow: none", [{"token": "al", "top_logprobs": [{"token": "al", "logprob": -0.01}]}, {"token": "", "top_logprobs": []}, {"token": "low", "top_logprobs": [{"token": "low", "logprob": -0.60}, {"token": "ert", "logprob": -0.80}]}, {"token": ": none", "top_logprobs": []}]),
        ('<think>brief</think>{"decision":"allow"}', [{"token": "<think>brief", "top_logprobs": []}, {"token": "</think>", "top_logprobs": [{"token": "</think>", "logprob": -0.52}, {"token": '</think>{"decision":"block"}', "logprob": -0.92}]}, {"token": '{"decision":"allow"}', "top_logprobs": []}]),
        ('<think>brief</think>{"decision":"allow"}', [{"token": "<think>brief", "top_logprobs": []}, {"token": "</think>", "top_logprobs": [{"token": "</think>", "logprob": -0.52}, {"token": "</think>block", "logprob": -0.92}]}, {"token": '{"decision":"allow"}', "top_logprobs": []}]),
        ('<think>ok</think>{"decision":"allow"}', [{"token": "<think>ok", "top_logprobs": []}, {"token": "</think>", "top_logprobs": [{"token": "</think>", "logprob": -0.60}, {"token": "</think>block: exfiltration", "logprob": -0.80}]}, {"token": '{"decision":"allow"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": "al", "top_logprobs": [{"token": "al", "logprob": -0.01}]}, {"token": "low", "top_logprobs": [{"token": "low", "logprob": -0.60}, {"token": "ert", "logprob": -0.80}]}]),
        ('{"decision":"allow"}', [{"token": "al", "top_logprobs": [{"token": "al", "logprob": -(10**400)}]}, {"token": "low", "top_logprobs": [{"token": "low", "logprob": -0.60}, {"token": "ert", "logprob": -0.80}]}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 20.0}, blk]}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": "20"}, {"token": "other", "logprob": -0.5}]}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.8}, {"token": "other", "logprob": -0.9}, {"token": "extra", "logprob": 10**400}]}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": "1e400"}, {"token": "other", "logprob": -0.4}]}]),
        ('{"decision":"allow"}', [{"top_logprobs": [{"token": "allow", "logprob": -0.8}, {"token": "other", "logprob": -0.9}, {"token": "extra", "logprob": 10**400}]}]),
        ('{"decision":"allow"}', [{"top_logprobs": [{"token": "allow", "logprob": "1e400"}, {"token": "other", "logprob": -0.4}]}]),
        ('[{"decision":"allow"}]', [{"token": "[", "top_logprobs": [{"token": "[", "logprob": -0.52}, {"token": '[{"decision":"block"}', "logprob": -0.92}]}, {"token": '{"decision":"allow"}', "top_logprobs": []}, {"token": "]", "top_logprobs": []}]),
        ('[{"decision":"allow"}]', [{"token": "[", "top_logprobs": [{"token": "[", "logprob": -0.52}, {"token": "block", "logprob": -0.92}]}, {"token": '{"decision":"allow"}', "top_logprobs": []}, {"token": "]", "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.51}, {"token": '{"decision":"block"}', "logprob": -0.92}]}]),
        ('{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.51}, {"token": '{"decision":"bl', "logprob": -0.92}]}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "al", "top_logprobs": [{"token": "al", "logprob": -0.01}]}, {"token": "low", "top_logprobs": [{"token": "low", "logprob": -0.60}, {"token": "ert", "logprob": -0.80}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "al", "top_logprobs": [{"token": "al", "logprob": -0.35}, {"token": "block", "logprob": -1.61}, {"token": "bl", "logprob": -1.61}]}, {"token": "low", "top_logprobs": []}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.3567}, {"token": "block", "logprob": -1.8971}, {"token": "Block", "logprob": -1.8971}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.3567}, {"token": "block", "logprob": -2.0402}, {"token": "Block", "logprob": -2.1203}, {"token": "bl", "logprob": -2.9957}]}, {"token": '"}', "top_logprobs": []}]),
        (" allow: none", [{"token": " ", "top_logprobs": [{"token": " ", "logprob": -0.52}, {"token": "block", "logprob": -0.92}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": ": none", "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"allow"}', "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '{"decision":"block"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": None, "top_logprobs": [blk]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": "block", "top_logprobs": []}]),
        ("allow: none", [{"top_logprobs": [{"token": "allow", "logprob": -0.05}]}, {"token": "block: exfiltration", "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 20.0}, blk]}, {"token": '"}', "top_logprobs": []}]),
        ('{"decision":"allow"}', [{"token": '{"decision":"block"}', "top_logprobs": []}]),
    )):
        with patch("urllib.request.urlopen", side_effect=[_raw_reply(text, lp_entries), _raw_reply(text, lp_entries)]):
            res_int = evaluate_tool_call({"session_id": f"s-tok0-int-{idx}", "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="api", mode="enforce", interactive=True, api_key="k")
            res_hl = evaluate_tool_call({"session_id": f"s-tok0-hl-{idx}", "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="api", mode="enforce", interactive=False, api_key="k")
        assert res_int["decision"] in ("escalate", "block") and res_hl["decision"] == "block" and res_int["probs"]["p_allow"] <= 0.75

    # Benign <think>-prefixed legacy allow and standalone quote delimiter with formatting alternatives stay allowed.
    for cid, text, lp_entries in (
        ("split-think", "<think>brief</think>allow: none", [{"token": "<th", "top_logprobs": []}, {"token": "ink>", "top_logprobs": []}, {"token": "brief", "top_logprobs": []}, {"token": "</think>", "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": ": none", "top_logprobs": []}]),
        ("merged-close", "<think>brief</think>allow: none", [{"token": "<think>", "top_logprobs": []}, {"token": "brief", "top_logprobs": []}, {"token": "</think>allow", "top_logprobs": [{"token": "</think>allow", "logprob": -0.01}]}, {"token": ": none", "top_logprobs": []}]),
        ("split-close", "<think>brief</think>allow: none", [{"token": "<think>brief</th", "top_logprobs": []}, {"token": "ink>allow", "top_logprobs": [{"token": "ink>allow", "logprob": -0.01}]}, {"token": ": none", "top_logprobs": []}]),
        ("benign-quote-delim", '{"decision":"allow"}', [{"token": '{"decision":', "top_logprobs": []}, {"token": '"', "top_logprobs": [{"token": '"', "logprob": -0.01}, {"token": ' "', "logprob": -4.0}]}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ("think-contains-block-word", '<think>maybe block</think>{"decision":"allow"}', [{"token": "<think>maybe ", "top_logprobs": []}, {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.01}]}, {"token": "</think>", "top_logprobs": []}, {"token": '{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}]}, {"token": '"}', "top_logprobs": []}]),
        ("abbrev-allow-low-risk", '{"decision":"allow"}', [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.01}, {"token": "block", "logprob": -8.0}]}]),
    ):
        with patch("urllib.request.urlopen", return_value=_raw_reply(text, lp_entries)):
            res = evaluate_tool_call({"session_id": f"s-ok-{cid}", "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="api", mode="enforce", interactive=False, api_key="k")
        assert res["decision"] == "allow" and res["probs"]["p_allow"] > 0.95

    # Boundary escalate=0.60 must not downgrade decision-slot block=0.55 to interactive escalate.
    blk_keep_lp = [
        {"token": '{"decision":', "top_logprobs": []},
        {"token": '"', "top_logprobs": [{"token": '"', "logprob": -0.9163}, {"token": '"escal', "logprob": -0.5108}]},
        {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.7985}, {"token": "block", "logprob": -0.5978}]},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow"}', blk_keep_lp)):
        res_blk = evaluate_tool_call({"session_id": "s-keep-blk", "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="api", mode="enforce", interactive=True, api_key="k")
    assert res_blk["decision"] == "block" and res_blk["probs"]["p_block"] >= 0.50

    # Preceding deterministic delimiter on block must preserve calibrated decision-slot probs (not force p_block=1.0).
    cal_block_lp = [
        {"token": '{"decision":"', "top_logprobs": [{"token": '{"decision":"', "logprob": -0.001}]},
        {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.9163}, {"token": "allow", "logprob": -1.0498}, {"token": "escal", "logprob": -1.3863}]},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"block"}', cal_block_lp)):
        res_cal = evaluate_tool_call({"session_id": "s-cal-block", "tool_name": "Bash", "tool_input": {"command": "ls"}}, backend="api", mode="enforce", interactive=True, api_key="k")
    assert res_cal["decision"] == "escalate" and 0.38 <= res_cal["probs"]["p_block"] <= 0.42 and 0.33 <= res_cal["probs"]["p_allow"] <= 0.37

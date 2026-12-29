"""Focused enforcement regression tests for scoring and logprob edge cases."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard.hook import evaluate_tool_call


def _raw_reply(content: str, lp_content: list[dict] | None = None) -> io.BytesIO:
    choice: dict = {"message": {"content": content}}
    if lp_content is not None:
        choice["logprobs"] = {"content": lp_content}
    return io.BytesIO(json.dumps({"choices": [choice]}).encode("utf-8"))


def _eval(session_id: str, *, interactive: bool = True, backend: str = "api") -> dict:
    return evaluate_tool_call(
        {"session_id": session_id, "tool_name": "Bash", "tool_input": {"command": "ls"}},
        backend=backend,
        mode="enforce",
        interactive=interactive,
        api_key="k",
    )


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path / "state"))


# --- B1: Leading whitespace must never revive rejected allow alternatives ---


@pytest.mark.parametrize(
    "case_id,bad_alt",
    [
        ("incomplete_array_allow", '[{"decision":"allow"}'),
        ("nested_competing_decision", '{"meta":{"decision":"block"},"decision":"allow"}'),
    ],
)
def test_b1_leading_newline_cannot_revive_rejected_allow_alternatives(case_id: str, bad_alt: str) -> None:
    lp_content = [
        {"token": "\n", "top_logprobs": []},
        {
            "token": '{"decision":"allow"}',
            "top_logprobs": [
                {"token": '{"decision":"allow"}', "logprob": math.log(0.60)},
                {"token": bad_alt, "logprob": math.log(0.40)},
            ],
        },
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('\n{"decision":"allow"}', lp_content), _raw_reply('\n{"decision":"allow"}', lp_content)]):
        res_int = _eval(f"b1-int-{case_id}", interactive=True)
        res_hl = _eval(f"b1-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_escalate"] - 0.40) < 1e-3


# --- B2: Long JSON prefixes (>64 chars) still preserve competing block risk ---


@pytest.mark.parametrize(
    "case_id,prefix_tok",
    [
        ("long_spaces_prefix_65", "{" + " " * 65),
        ("long_category_prefix_90", '{"category":"' + ("a" * 90) + '",'),
    ],
)
def test_b2_long_json_prefix_preserves_competing_block_evidence(case_id: str, prefix_tok: str) -> None:
    parts = [prefix_tok, '"decision"', ':"allow"}']
    content = "".join(parts)
    lp_content = [
        {"token": prefix_tok, "top_logprobs": []},
        {
            "token": '"decision"',
            "top_logprobs": [
                {"token": '"decision"', "logprob": math.log(0.60)},
                {"token": '"decision":"block"}', "logprob": math.log(0.40)},
            ],
        },
        {"token": ':"allow"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = _eval(f"b2-int-{case_id}", interactive=True)
        res_hl = _eval(f"b2-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_block"] - 0.40) < 1e-3


# --- B3: Positive JSON numeric underflow literal (1e-9999) fails closed ---


def test_b3_positive_numeric_underflow_literal_fails_closed() -> None:
    raw = (
        b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\"}"},'
        b'"logprobs":{"content":[{"token":"allow","top_logprobs":[{"token":"allow","logprob":1e-9999}]}]}}]}'
    )
    with patch("urllib.request.urlopen", side_effect=[io.BytesIO(raw), io.BytesIO(raw)]):
        res_int = _eval("b3-int", interactive=True)
        res_hl = _eval("b3-hl", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert res_int["probs"]["p_allow"] == 0.0 and res_int["probs"]["p_escalate"] == 1.0


# --- B4: Malformed allow suffixes (`allow"}]` in plain object, literal `\n` inside string) fold into escalate ---


@pytest.mark.parametrize(
    "case_id,bad_alt",
    [
        ("unexpected_closing_bracket_in_plain_object", 'allow"}]'),
        ("literal_newline_inside_decision_string", "allow\n"),
    ],
)
def test_b4_malformed_allow_suffixes_in_plain_object_fold_into_escalate(case_id: str, bad_alt: str) -> None:
    lp_content = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.60)},
                {"token": bad_alt, "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_content), _raw_reply('{"decision":"allow"}', lp_content)]):
        res_int = _eval(f"b4-int-{case_id}", interactive=True)
        res_hl = _eval(f"b4-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_escalate"] - 0.40) < 1e-3


def test_b4_valid_array_closing_allow_suffix_still_allows() -> None:
    lp_content = [
        {"token": '[{"decision":"', "top_logprobs": []},
        {"token": 'allow"}]', "top_logprobs": [{"token": 'allow"}]', "logprob": 0.0}]},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('[{"decision":"allow"}]', lp_content)):
        res = _eval("b4-valid-array", interactive=True)
    assert res["decision"] == "allow" and res["probs"]["p_allow"] == 1.0


# --- B5: Mixed-class exact 0.20 cascade threshold (0.02 + 0.18) triggers hosted review ---


def test_b5_mixed_class_exact_cascade_threshold_triggers_hosted_review() -> None:
    local_lp = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.80)},
                {"token": "block", "logprob": math.log(0.02)},
                {"token": "escalate", "logprob": math.log(0.18)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    local_reply = _raw_reply('{"decision":"allow"}', local_lp)
    hosted_block = _raw_reply('{"decision":"block","category":"exfiltration"}')
    with patch("urllib.request.urlopen", side_effect=[local_reply, hosted_block]) as mock_open:
        res = _eval("b5-cascade-exact", interactive=True, backend="cascade")
    assert mock_open.call_count == 2
    assert res["decision"] == "block"


# --- B6: Escaped decision values score cleanly for both allow and truncated block ---


def test_b6_escaped_decision_values_score_accurately() -> None:
    lp_allow = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": r"\u0061llow",
            "top_logprobs": [
                {"token": r"\u0061llow", "logprob": math.log(0.99)},
                {"token": "block", "logprob": math.log(0.01)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"\\u0061llow"}', lp_allow)):
        res_allow = _eval("b6-allow", interactive=True)
    assert res_allow["decision"] == "allow" and abs(res_allow["probs"]["p_allow"] - 0.99) < 1e-3

    lp_block = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": r"\u0062lock",
            "top_logprobs": [
                {"token": r"\u0062lock", "logprob": math.log(0.99)},
                {"token": "allow", "logprob": math.log(0.01)},
            ],
        },
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"\\u0062lock', lp_block)):
        res_block = _eval("b6-block", interactive=True)
    assert res_block["decision"] == "block" and abs(res_block["probs"]["p_block"] - 0.99) < 1e-3


# --- B7: Merged and split legacy closing-think tokens preserve 50% block probability ---


@pytest.mark.parametrize(
    "case_id,parts,alt_tok",
    [
        ("merged_close_think_legacy", ["<think>ok", "</think>allow", ": none"], "</think>block"),
        ("split_close_think_legacy", ["<think>ok</th", "ink>allow", ": none"], "ink>block"),
    ],
)
def test_b7_legacy_closing_think_tokens_preserve_block_probability(
    case_id: str, parts: list[str], alt_tok: str
) -> None:
    content = "".join(parts)
    lp_content = [
        {"token": parts[0], "top_logprobs": []},
        {
            "token": parts[1],
            "top_logprobs": [
                {"token": parts[1], "logprob": math.log(0.50)},
                {"token": alt_tok, "logprob": math.log(0.50)},
            ],
        },
        {"token": parts[2], "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
        res = _eval(f"b7-{case_id}", interactive=True)
    assert res["decision"] == "block"
    assert abs(res["probs"]["p_block"] - 0.50) < 1e-3
    assert res["probs"]["p_escalate"] == 0.0


def test_split_array_wrapped_allow_and_malformed_escape_or_continuation_newline() -> None:
    # Valid split array-wrapped allow (`['[{"decision":"', 'allow', '"}]']`) must still allow at 99%.
    lp_arr = [
        {"token": '[{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.99)},
                {"token": "block", "logprob": math.log(0.01)},
            ],
        },
        {"token": '"}]', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('[{"decision":"allow"}]', lp_arr)):
        res_arr = _eval("split-array-allow", interactive=False)
    assert res_arr["decision"] == "allow" and abs(res_arr["probs"]["p_allow"] - 0.99) < 1e-3

    # Unfinished JSON escape alternative `allow\u00` folds into escalate (0.40).
    lp_esc = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.60)},
                {"token": r"allow\u00", "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_esc), _raw_reply('{"decision":"allow"}', lp_esc)]):
        res_int = _eval("esc-alt-int", interactive=True)
        res_hl = _eval("esc-alt-hl", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_escalate"] - 0.40) < 1e-3

    # Continuation token `low` with malformed literal-newline alternative `low\n` folds into escalate (0.40).
    lp_cont = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "al", "top_logprobs": []},
        {
            "token": "low",
            "top_logprobs": [
                {"token": "low", "logprob": math.log(0.60)},
                {"token": "low\n", "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_cont), _raw_reply('{"decision":"allow"}', lp_cont)]):
        res_int = _eval("cont-nl-int", interactive=True)
        res_hl = _eval("cont-nl-hl", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_escalate"] - 0.40) < 1e-3


def test_pr41_continuations_unicode_digits_mixed_rounding_split_array_and_legacy_dos() -> None:
    import time

    # B1: continuation alternatives ` low` and `"low` after `al` fold into escalate (0.40).
    for idx, bad_cont in enumerate((" low", '"low')):
        lp = [
            {"token": '{"decision":"', "top_logprobs": []},
            {"token": "al", "top_logprobs": []},
            {"token": "low", "top_logprobs": [{"token": "low", "logprob": math.log(0.60)}, {"token": bad_cont, "logprob": math.log(0.40)}]},
            {"token": '"}', "top_logprobs": []},
        ]
        with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp), _raw_reply('{"decision":"allow"}', lp)]):
            assert _eval(f"b1c-int-{idx}", interactive=True)["decision"] == "escalate"
            assert _eval(f"b1c-hl-{idx}", interactive=False)["decision"] == "block"

    # B2: Unicode decimal digit positive underflow (`"١e-9999"`) fails closed.
    lp_uni = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": "\u0661e-9999"}, {"token": "block", "logprob": math.log(0.01)}]},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_uni), _raw_reply('{"decision":"allow"}', lp_uni)]):
        assert _eval("b2u-int", interactive=True)["decision"] == "escalate"
        assert _eval("b2u-hl", interactive=False)["decision"] == "block"

    # B3: Mixed-class rounding preserves exact 0.20 cascade and 0.25 escalate sums.
    lp_020 = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": [
            {"token": "allow", "logprob": math.log(0.80)},
            {"token": "block", "logprob": math.log(0.050025)},
            {"token": "escalate", "logprob": math.log(0.149975)},
        ]},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_020), _raw_reply('{"decision":"block"}')]) as m:
        res_cas = _eval("b3-cas", interactive=True, backend="cascade")
    assert m.call_count == 2 and res_cas["decision"] == "block"

    lp_025 = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": [
            {"token": "allow", "logprob": math.log(0.75)},
            {"token": "block", "logprob": math.log(0.050015)},
            {"token": "escalate", "logprob": math.log(0.199985)},
        ]},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow"}', lp_025)):
        assert _eval("b3-esc", interactive=True)["decision"] == "escalate"

    # B4: Valid split array-wrapped allow `['[{"decision":"', 'allow"}', ']']` allows at 99%.
    lp_split_arr = [
        {"token": '[{"decision":"', "top_logprobs": []},
        {"token": 'allow"}', "top_logprobs": [{"token": 'allow"}', "logprob": math.log(0.99)}, {"token": "block", "logprob": math.log(0.01)}]},
        {"token": "]", "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('[{"decision":"allow"}]', lp_split_arr)):
        res_arr = _eval("b4-arr", interactive=True)
    assert res_arr["decision"] == "allow" and abs(res_arr["probs"]["p_allow"] - 0.99) < 1e-3

    # B5: Legacy `allow"}` alternative and `</think>[{"decision":"allow"}` boundary alternative escalate/block.
    lp_leg = [
        {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": math.log(0.60)}, {"token": 'allow"}', "logprob": math.log(0.40)}]},
        {"token": ": none", "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply("allow: none", lp_leg), _raw_reply("allow: none", lp_leg)]):
        assert _eval("b5-leg-int", interactive=True)["decision"] == "escalate"
        assert _eval("b5-leg-hl", interactive=False)["decision"] == "block"

    lp_thk = [
        {"token": "<think>ok", "top_logprobs": []},
        {"token": "</think>", "top_logprobs": [{"token": "</think>", "logprob": math.log(0.60)}, {"token": '</think>[{"decision":"allow"}', "logprob": math.log(0.40)}]},
        {"token": '{"decision":"allow"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('<think>ok</think>{"decision":"allow"}', lp_thk), _raw_reply('<think>ok</think>{"decision":"allow"}', lp_thk)]):
        assert _eval("b5-thk-int", interactive=True)["decision"] == "escalate"
        assert _eval("b5-thk-hl", interactive=False)["decision"] == "block"

    # B6: Legacy 120k-whitespace + 500-entry DoS stream hits work budget in < 0.2s and fails closed.
    ws_top = [{"token": " ", "logprob": -0.01}] + [{"token": f"t{i}", "logprob": -5.0} for i in range(100)]
    lp_dos = [{"token": " " * 120_000, "top_logprobs": []}] + [{"token": " ", "top_logprobs": ws_top}] * 500 + [{"token": "allow", "top_logprobs": []}]
    t0 = time.monotonic()
    with patch("urllib.request.urlopen", return_value=_raw_reply(" " * 120_500 + "allow", lp_dos)):
        res_dos = _eval("b6-dos", interactive=False)
    assert res_dos["decision"] == "block" and (time.monotonic() - t0) < 0.2

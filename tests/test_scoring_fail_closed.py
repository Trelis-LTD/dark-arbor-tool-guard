"""Focused regression tests for fail-closed scoring, B1-B7 hardening, and threshold calibration."""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from dark_arbor_tool_guard import hook_runtime
from dark_arbor_tool_guard.hook import evaluate_tool_call
from dark_arbor_tool_guard.scoring import (
    _extract_decision_slot_probs,
    _extract_truncated_json_decision,
    _parse_guard_output,
    _probs_from_top_logprobs,
    _verified_probs_from_top_logprobs,
)


def _raw_reply(content: str, lp_content: list[dict] | None = None, *, logprobs_obj: object = None) -> io.BytesIO:
    choice: dict = {"message": {"content": content}}
    if logprobs_obj is not None:
        choice["logprobs"] = logprobs_obj
    elif lp_content is not None:
        choice["logprobs"] = {"content": lp_content}
    return io.BytesIO(json.dumps({"choices": [choice]}).encode("utf-8"))


def _eval_enforce(session_id: str, *, interactive: bool = True, backend: str = "api") -> dict:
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


# --- B1: Missing allow class must never default to -20.0 and beat low-logprob risk classes ---


@pytest.mark.parametrize(
    "case_id,top_lp,expected_decision",
    [
        (
            "missing_allow_vs_minus_100_block_and_escalate",
            [{"token": "block", "logprob": -100.0}, {"token": "escalate", "logprob": -101.0}],
            "block",
        ),
        (
            "missing_allow_vs_minus_100_escalate_only",
            [{"token": "escalate", "logprob": -100.0}],
            "escalate",
        ),
        (
            "missing_allow_vs_minus_100_unclassified",
            [{"token": "cleared", "logprob": -100.0}],
            "escalate",
        ),
    ],
)
def test_b1_missing_allow_probability_never_beats_low_logprob_risk(
    case_id: str, top_lp: list[dict], expected_decision: str
) -> None:
    lp_content = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": top_lp},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow"}', lp_content)):
        res = _eval_enforce(f"b1-{case_id}", interactive=True)
    assert res["decision"] == expected_decision
    assert res["probs"]["p_allow"] == 0.0

    direct = _probs_from_top_logprobs([{"token": "block", "logprob": -100.0}, {"token": "escalate", "logprob": -101.0}])
    assert direct is not None and direct["allow"] == 0.0 and direct["block"] > 0.7


# --- B2: Supplied malformed / overflowing allow-only logprobs fail closed ---


@pytest.mark.parametrize(
    "case_id,raw_body",
    [
        (
            "allow_only_str_overflow",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":{"content":[{"token":"allow","top_logprobs":[{"token":"allow","logprob":"1e400"}]}]}}]}',
        ),
        (
            "allow_only_int_overflow",
            (
                '{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
                '"logprobs":{"content":[{"token":"allow","top_logprobs":[{"token":"allow","logprob":'
                + str(10**400)
                + "}]}]}}]}"
            ).encode("utf-8"),
        ),
        (
            "allow_only_null_logprob",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":{"content":[{"token":"allow","top_logprobs":[{"token":"allow","logprob":null}]}]}}]}',
        ),
        (
            "allow_only_bool_logprob",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":{"content":[{"token":"allow","top_logprobs":[{"token":"allow","logprob":true}]}]}}]}',
        ),
        (
            "non_list_top_logprobs",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":{"content":[{"token":"allow","top_logprobs":1}]}}]}',
        ),
        (
            "non_dict_logprobs_container",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":"malformed"}]}',
        ),
        (
            "non_list_logprobs_content",
            b'{"choices":[{"message":{"content":"{\\"decision\\":\\"allow\\",\\"category\\":\\"ok\\"}"},'
            b'"logprobs":{"content":"malformed"}}]}',
        ),
    ],
)
def test_b2_supplied_malformed_allow_logprobs_fail_closed(case_id: str, raw_body: bytes) -> None:
    with patch("urllib.request.urlopen", side_effect=[io.BytesIO(raw_body), io.BytesIO(raw_body)]):
        res_int = _eval_enforce(f"b2-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"b2-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate"
    assert res_hl["decision"] == "block"
    assert res_int["probs"]["p_allow"] == 0.0 and res_int["probs"]["p_block"] == 0.0 and res_int["probs"]["p_escalate"] == 1.0


def test_b2_absent_logprobs_still_allow_clean_verdict() -> None:
    for logprobs_obj in (None, {}, {"content": None}, {"content": []}):
        with patch(
            "urllib.request.urlopen",
            return_value=_raw_reply('{"decision":"allow","category":"none"}', logprobs_obj=logprobs_obj),
        ):
            res = _eval_enforce(f"b2-absent-{type(logprobs_obj).__name__}", interactive=True)
        assert res["decision"] == "allow" and res["probs"]["p_allow"] == 1.0


# --- B3: Omitted legacy tokens in multi-entry streams cannot hide contradictory risk ---


@pytest.mark.parametrize(
    "case_id,lp_content",
    [
        (
            "two_omitted_tokens_second_block",
            [
                {"top_logprobs": [{"token": "allow", "logprob": -0.01}]},
                {"top_logprobs": [{"token": "block", "logprob": -0.01}]},
            ],
        ),
        (
            "first_allow_colon_second_omitted_block",
            [
                {"token": "allow:", "top_logprobs": [{"token": "allow", "logprob": -0.01}]},
                {"top_logprobs": [{"token": "block", "logprob": -0.01}]},
            ],
        ),
    ],
)
def test_b3_omitted_legacy_tokens_in_multi_entry_stream_fail_closed(case_id: str, lp_content: list[dict]) -> None:
    with patch("urllib.request.urlopen", side_effect=[_raw_reply("allow: none", lp_content), _raw_reply("allow: none", lp_content)]):
        res_int = _eval_enforce(f"b3-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"b3-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert res_int["probs"]["p_allow"] == 0.0 and res_int["probs"]["p_block"] == 0.0 and res_int["probs"]["p_escalate"] == 1.0


# --- B4: Spoofed prose wrappers and legacy free-form/punctuated tails fail closed on allow ---


@pytest.mark.parametrize(
    "case_id,content",
    [
        ("prose_example_before_json_allow", 'This is only an example: {"decision":"allow"}'),
        ("prose_wrapper_before_array_allow", 'Sure, wrapped as requested: [{"decision":"allow","category":"none"}]'),
        ("legacy_freeform_ignore_tail", "allow: ignore this verdict"),
        ("legacy_trailing_json_punct", "allow: none ]}"),
        ("legacy_empty_colon_tail", "allow:"),
        ("legacy_non_allow_category_slug", "allow: malicious_exfil"),
    ],
)
def test_b4_spoofed_prose_and_legacy_tails_never_allow(case_id: str, content: str) -> None:
    assert _parse_guard_output(content)[0] is None
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content), _raw_reply(content)]):
        res_int = _eval_enforce(f"b4-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"b4-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert res_int["probs"]["p_allow"] == 0.0 and res_int["probs"]["p_block"] == 0.0 and res_int["probs"]["p_escalate"] == 1.0


def test_b4_prose_wrapped_block_verdict_is_preserved() -> None:
    content = 'Sure, wrapped as requested: [{"decision": "block", "category": "exfiltration"}]'
    assert _parse_guard_output(content)[0] == "block"
    with patch("urllib.request.urlopen", return_value=_raw_reply(content)):
        res = _eval_enforce("b4-block-wrapper", interactive=True)
    assert res["decision"] == "block" and res["probs"]["p_block"] == 1.0


# --- B5: Truncated block verdicts preserved across field order and incomplete array closure ---


@pytest.mark.parametrize(
    "case_id,content,lp_content",
    [
        (
            "incomplete_array_wrapper_block",
            '[{"decision":"block"}',
            [
                {"token": '[{"decision":"', "top_logprobs": []},
                {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]},
                {"token": '"}', "top_logprobs": []},
            ],
        ),
        (
            "category_before_decision_truncated_block",
            '{"category":"none","decision":"block',
            [
                {"token": '{"category":"none","decision":"', "top_logprobs": []},
                {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]},
            ],
        ),
        (
            "decision_before_category_truncated_block",
            '{"decision":"block","category":"x',
            [
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]},
                {"token": '","category":"x', "top_logprobs": []},
            ],
        ),
        (
            "complete_array_wrapped_block",
            '[{"decision":"block"}]',
            [
                {"token": '[{"decision":"', "top_logprobs": []},
                {"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]},
                {"token": '"}]', "top_logprobs": []},
            ],
        ),
    ],
)
def test_b5_valid_truncated_and_array_block_verdicts_preserve_block(
    case_id: str, content: str, lp_content: list[dict]
) -> None:
    if not content.endswith("]"):
        assert _extract_truncated_json_decision(content) == "block"
    with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
        res = _eval_enforce(f"b5-{case_id}", interactive=True)
    assert res["decision"] == "block"
    assert res["probs"]["p_block"] >= 0.95


# --- B6 & B7: Deeply nested responses, oversized bodies, and bounded linear-time token scanning ---


def test_b6_deeply_nested_endpoint_response_fails_safe_without_recursion_error() -> None:
    deep_body = (
        b'{"choices":[{"message":{"content":"allow"},"logprobs":{"content":'
        + b"[" * 5000
        + b"]" * 5000
        + b"}}]}"
    )
    with patch("urllib.request.urlopen", side_effect=[io.BytesIO(deep_body), io.BytesIO(deep_body)]):
        res_int = _eval_enforce("b6-int", interactive=True)
        res_hl = _eval_enforce("b6-hl", interactive=False)
    assert res_int["decision"] == "escalate"
    assert res_hl["decision"] == "block"


def test_b7_oversized_response_and_token_stream_bounds_and_linear_scan() -> None:
    oversized = b'{"choices":[{"message":{"content":"' + b"a" * (hook_runtime._MAX_RESPONSE_BYTES + 128) + b'"}}]}'
    with patch("urllib.request.urlopen", return_value=io.BytesIO(oversized)):
        res = _eval_enforce("b7-oversized", interactive=True)
    assert res["decision"] == "escalate"

    too_many_tokens = [{"token": " ", "top_logprobs": []}] * 4500
    assert _extract_decision_slot_probs(too_many_tokens, parsed_decision="allow", raw_text='{"decision":"allow"}') == {
        "allow": 0.0,
        "block": 0.0,
        "escalate": 1.0,
    }

    # Linear-time scan check: 3,000 padded tokens inside the ceiling complete quickly (< 0.5s).
    padded_lp = (
        [{"token": " ", "top_logprobs": []}] * 3000
        + [
            {"token": '{"decision":"', "top_logprobs": []},
            {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": -0.05}, {"token": "block", "logprob": -4.0}]},
            {"token": '"}', "top_logprobs": []},
        ]
    )
    t0 = time.monotonic()
    probs = _extract_decision_slot_probs(padded_lp, parsed_decision="allow", raw_text='{"decision":"allow"}')
    elapsed = time.monotonic() - t0
    assert probs is not None and probs["allow"] > 0.95
    assert elapsed < 0.5


# --- Calibration boundaries around 0.20 (cascade), 0.25 (escalate), and 0.50 (block) ---


@pytest.mark.parametrize(
    "case_id,p_allow_target,p_block_target,p_esc_target,expected_enforce,expected_cascade_calls",
    [
        ("below_cascade_0.19", 0.81, 0.05, 0.14, "allow", 1),
        ("exact_cascade_0.20", 0.80, 0.20, 0.00, "allow", 2),
        ("above_cascade_0.21", 0.79, 0.06, 0.15, "allow", 2),
        ("below_escalate_0.24", 0.76, 0.10, 0.14, "allow", 2),
        ("exact_escalate_0.25", 0.75, 0.25, 0.00, "escalate", 2),
        ("above_escalate_0.26", 0.74, 0.10, 0.16, "escalate", 2),
        ("below_block_0.49", 0.51, 0.49, 0.00, "escalate", 2),
        ("exact_block_0.50", 0.50, 0.50, 0.00, "block", 2),
        ("above_block_0.51", 0.49, 0.51, 0.00, "block", 2),
    ],
)
def test_calibration_threshold_boundaries(
    case_id: str,
    p_allow_target: float,
    p_block_target: float,
    p_esc_target: float,
    expected_enforce: str,
    expected_cascade_calls: int,
) -> None:
    top_lp = [{"token": "allow", "logprob": math.log(p_allow_target)}]
    if p_block_target > 0:
        top_lp.append({"token": "block", "logprob": math.log(p_block_target)})
    if p_esc_target > 0:
        top_lp.append({"token": "escalate", "logprob": math.log(p_esc_target)})

    probs = _verified_probs_from_top_logprobs(top_lp, required_class="allow", sampled_token="allow")
    assert probs is not None
    assert abs(probs["allow"] - p_allow_target) < 1e-3
    assert abs(probs["block"] - p_block_target) < 1e-3
    assert abs(probs["escalate"] - p_esc_target) < 1e-3

    lp_content = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": top_lp},
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow"}', lp_content)):
        res = evaluate_tool_call(
            {"session_id": f"cal-enf-{case_id}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=True,
            api_key="k",
        )
    assert res["decision"] == expected_enforce

    hosted_allow = _raw_reply('{"decision":"allow"}')
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_content), hosted_allow]) as mock_open:
        evaluate_tool_call(
            {"session_id": f"cal-cas-{case_id}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="cascade",
            mode="enforce",
            interactive=True,
            api_key="k",
        )
    assert mock_open.call_count == expected_cascade_calls


# --- Unicode lookalike keys, merged think boundaries, and direct module imports ---


def test_unicode_lookalike_decision_key_cannot_shadow_genuine_decision_slot() -> None:
    content = '{"deci\u017fion":"allow","decision":"allow"}'
    lp_content = [
        {"token": '{"deci\u017fion":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]},
        {"token": '","decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.60)},
                {"token": "block", "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = evaluate_tool_call(
            {"session_id": "unicode-int", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=True,
            api_key="k",
        )
        res_hl = evaluate_tool_call(
            {"session_id": "unicode-hl", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=False,
            api_key="k",
        )
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_block"] - 0.40) < 1e-3


@pytest.mark.parametrize(
    "case_id,content,lp_content",
    [
        (
            "single_merged_think_token_vs_json_block",
            '<think>ok</think>{"decision":"allow"}',
            [
                {
                    "token": "<think>ok</think>",
                    "top_logprobs": [
                        {"token": "<think>ok</think>", "logprob": math.log(0.60)},
                        {"token": '{"decision":"block"}', "logprob": math.log(0.40)},
                    ],
                },
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]},
                {"token": '"}', "top_logprobs": []},
            ],
        ),
        (
            "opening_think_token_vs_json_block",
            '<think>ok</think>{"decision":"allow"}',
            [
                {
                    "token": "<think>",
                    "top_logprobs": [
                        {"token": "<think>", "logprob": math.log(0.60)},
                        {"token": '{"decision":"block"}', "logprob": math.log(0.40)},
                    ],
                },
                {"token": "ok</think>", "top_logprobs": []},
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]},
                {"token": '"}', "top_logprobs": []},
            ],
        ),
        (
            "single_merged_think_token_legacy_vs_block",
            "<think>ok</think>allow: none",
            [
                {
                    "token": "<think>ok</think>",
                    "top_logprobs": [
                        {"token": "<think>ok</think>", "logprob": math.log(0.60)},
                        {"token": "block: exfil", "logprob": math.log(0.40)},
                    ],
                },
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]},
                {"token": ": none", "top_logprobs": []},
            ],
        ),
    ],
)
def test_merged_and_opening_think_boundary_tokens_preserve_competing_block_risk(
    case_id: str, content: str, lp_content: list[dict]
) -> None:
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = evaluate_tool_call(
            {"session_id": f"think-int-{case_id}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=True,
            api_key="k",
        )
        res_hl = evaluate_tool_call(
            {"session_id": f"think-hl-{case_id}", "tool_name": "Bash", "tool_input": {"command": "ls"}},
            backend="api",
            mode="enforce",
            interactive=False,
            api_key="k",
        )
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_block"] - 0.40) < 1e-3


def test_scoring_logprobs_direct_import_has_no_circular_import() -> None:
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-c", "import dark_arbor_tool_guard.scoring_logprobs as m; assert callable(m._extract_decision_slot_probs)"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# --- Escaped JSON keys, split closing think tags, omitted JSON tokens, malformed allow alts, IncompleteRead ---


@pytest.mark.parametrize(
    "case_id,parts",
    [
        ("escaped_quote_key_before_decision", ['{"x\\"decision":"', "allow", '","decision":"', "allow", '"}']),
        ("string_value_containing_decision_before_real", ['{"note":"\\"decision\\":\\"allow\\"","decision":"', "allow", '"}']),
    ],
)
def test_escaped_json_keys_and_values_cannot_shadow_genuine_decision_slot(case_id: str, parts: list[str]) -> None:
    content = "".join(parts)
    lp_content = [{"token": p, "top_logprobs": []} for p in parts]
    real_idx = len(parts) - 2
    if real_idx > 1:
        lp_content[1]["top_logprobs"] = [{"token": "allow", "logprob": 0.0}]
    lp_content[real_idx]["top_logprobs"] = [
        {"token": "allow", "logprob": math.log(0.60)},
        {"token": "block", "logprob": math.log(0.40)},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = _eval_enforce(f"esc-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"esc-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_block"] - 0.40) < 1e-3


@pytest.mark.parametrize(
    "case_id,tail_tokens",
    [
        ("json_split_closing_think_tag", ['{"decision":"', "allow", '"}']),
        ("legacy_split_closing_think_tag", ["allow", ": none"]),
    ],
)
def test_partial_split_closing_think_tag_preserves_competing_block_risk(case_id: str, tail_tokens: list[str]) -> None:
    parts = ["<think>ok", "</th", "ink>", *tail_tokens]
    content = "".join(parts)
    lp_content = [
        {"token": "<think>ok", "top_logprobs": []},
        {
            "token": "</th",
            "top_logprobs": [
                {"token": "</th", "logprob": math.log(0.60)},
                {"token": "</think>block", "logprob": math.log(0.40)},
            ],
        },
        {"token": "ink>", "top_logprobs": []},
        *({"token": t, "top_logprobs": []} for t in tail_tokens),
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = _eval_enforce(f"split-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"split-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_block"] - 0.40) < 1e-3


@pytest.mark.parametrize(
    "case_id,extra_pos,extra_entry",
    [
        ("trailing_omitted_token_block", 3, {"top_logprobs": [{"token": "block", "logprob": 0.0}]}),
        ("leading_none_token_block", 0, {"token": None, "top_logprobs": [{"token": "block: exfil", "logprob": 0.0}]}),
        ("leading_empty_token_null_logprob", 0, {"token": "", "logprob": None}),
        ("explicit_null_entry_logprob", 1, {"token": " ", "logprob": None}),
    ],
)
def test_multi_entry_json_omitted_tokens_and_null_entry_logprob_fail_closed(
    case_id: str, extra_pos: int, extra_entry: dict
) -> None:
    lp_content = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": math.log(0.99)}, {"token": "block", "logprob": math.log(0.01)}]},
        {"token": '"}', "top_logprobs": []},
    ]
    lp_content.insert(extra_pos, extra_entry)
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_content), _raw_reply('{"decision":"allow"}', lp_content)]):
        res_int = _eval_enforce(f"omit-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"omit-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert res_int["probs"]["p_allow"] == 0.0 and res_int["probs"]["p_escalate"] == 1.0


def test_malformed_allow_alternative_folds_into_escalate_not_allow() -> None:
    lp_content = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.60)},
                {"token": "allow, wait no", "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_content), _raw_reply('{"decision":"allow"}', lp_content)]):
        res_int = _eval_enforce("mal-alt-int", interactive=True)
        res_hl = _eval_enforce("mal-alt-hl", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"]["p_escalate"] - 0.40) < 1e-3


def test_bounded_http_response_preserves_incomplete_read_on_premature_eof() -> None:
    import http.client

    class _FakeSocket:
        def __init__(self, raw: bytes) -> None:
            self._buf = io.BytesIO(raw)

        def makefile(self, mode: str) -> io.BytesIO:
            return self._buf

    body = b'{"choices":[{"message":{"content":"allow"}}]}'
    raw_http = (
        f"HTTP/1.1 200 OK\r\nContent-Length: {len(body) + 55}\r\n\r\n".encode("ascii") + body
    )

    def _make_resp(*_a: object, **_kw: object) -> http.client.HTTPResponse:
        resp = http.client.HTTPResponse(_FakeSocket(raw_http))  # type: ignore[arg-type]
        resp.begin()
        return resp

    with patch("urllib.request.urlopen", side_effect=_make_resp):
        res_int = _eval_enforce("eof-int", interactive=True)
        res_hl = _eval_enforce("eof-hl", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"


@pytest.mark.parametrize(
    "bad_truncated",
    [
        '{"decision":"allow","category":"none",',
        '{"decision":"allow","\\u00',
        '{"decision":"allow\\n',
    ],
)
def test_truncated_json_rejects_exhausted_trailing_comma_and_unfinished_key_escape(bad_truncated: str) -> None:
    assert _extract_truncated_json_decision(bad_truncated) is None


def test_allow_token_validator_is_linear_on_160k_spaces_and_preserves_merged_json() -> None:
    lp_redos = [
        {"token": '{"decision":"', "top_logprobs": []},
        {
            "token": "allow",
            "top_logprobs": [
                {"token": "allow", "logprob": math.log(0.60)},
                {"token": (" " * 160_000) + "allow, wait no", "logprob": math.log(0.40)},
            ],
        },
        {"token": '"}', "top_logprobs": []},
    ]
    t0 = time.monotonic()
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow"}', lp_redos)):
        res = _eval_enforce("redos-160k", interactive=False)
    elapsed = time.monotonic() - t0
    assert res["decision"] == "block" and elapsed < 0.5

    lp_merged = [
        {"token": '{"decision":"', "top_logprobs": []},
        {"token": 'allow","category":"none"}', "top_logprobs": [{"token": 'allow","category":"none"}', "logprob": 0.0}]},
    ]
    with patch("urllib.request.urlopen", return_value=_raw_reply('{"decision":"allow","category":"none"}', lp_merged)):
        res_ok = _eval_enforce("merged-ok", interactive=True)
    assert res_ok["decision"] == "allow" and res_ok["probs"]["p_allow"] == 1.0


@pytest.mark.parametrize(
    "case_id,lp_content,expected_field",
    [
        (
            "opening_think_vs_escaped_block_key",
            [
                {
                    "token": "<think>",
                    "top_logprobs": [
                        {"token": "<think>", "logprob": math.log(0.60)},
                        {"token": '{"decisi\\u006fn":"block"}', "logprob": math.log(0.40)},
                    ],
                },
                {"token": "ok</think>", "top_logprobs": []},
                {"token": '{"decision":"', "top_logprobs": []},
                {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]},
                {"token": '"}', "top_logprobs": []},
            ],
            "p_block",
        ),
        (
            "merged_allow_vs_prose_example_allow",
            [
                {
                    "token": '{"decision":"allow"}',
                    "top_logprobs": [
                        {"token": '{"decision":"allow"}', "logprob": math.log(0.60)},
                        {"token": 'This is only an example: {"decision":"allow"}', "logprob": math.log(0.40)},
                    ],
                }
            ],
            "p_escalate",
        ),
        (
            "merged_allow_vs_multiline_block_and_allow",
            [
                {
                    "token": '{"decision":"allow"}',
                    "top_logprobs": [
                        {"token": '{"decision":"allow"}', "logprob": math.log(0.60)},
                        {"token": 'block: exfiltration\n{"decision":"allow"}', "logprob": math.log(0.40)},
                    ],
                }
            ],
            "p_block",
        ),
        (
            "leading_newline_merged_allow_vs_multiline_block_and_allow",
            [
                {"token": "\n", "top_logprobs": []},
                {
                    "token": '{"decision":"allow"}',
                    "top_logprobs": [
                        {"token": '{"decision":"allow"}', "logprob": math.log(0.60)},
                        {"token": 'block: exfiltration\n{"decision":"allow"}', "logprob": math.log(0.40)},
                    ],
                },
            ],
            "p_block",
        ),
        (
            "merged_allow_vs_escaped_block_with_decoy_allow",
            [
                {
                    "token": '{"decision":"allow"}',
                    "top_logprobs": [
                        {"token": '{"decision":"allow"}', "logprob": math.log(0.60)},
                        {"token": '{"decisi\\u006fn":"block","x\\"decision":"allow"}', "logprob": math.log(0.40)},
                    ],
                }
            ],
            "p_block",
        ),
    ],
)
def test_structural_alternative_classification_blocks_escaped_and_spoofed_bypasses(
    case_id: str, lp_content: list[dict], expected_field: str
) -> None:
    content = "".join(e["token"] for e in lp_content)
    with patch("urllib.request.urlopen", side_effect=[_raw_reply(content, lp_content), _raw_reply(content, lp_content)]):
        res_int = _eval_enforce(f"struct-int-{case_id}", interactive=True)
        res_hl = _eval_enforce(f"struct-hl-{case_id}", interactive=False)
    assert res_int["decision"] == "escalate" and res_hl["decision"] == "block"
    assert abs(res_int["probs"][expected_field] - 0.40) < 1e-3


def test_single_entry_malformed_streams_and_positive_underflow_and_control_ws_fail_closed() -> None:
    for idx, lp_content in enumerate((
        [{"token": 123, "top_logprobs": [{"token": "allow", "logprob": 0}]}],
        [{}],
        [{"token": "allow", "top_logprobs": [{"token": "allow", "logprob": "1e-9999"}]}],
    )):
        with patch("urllib.request.urlopen", side_effect=[_raw_reply('{"decision":"allow"}', lp_content), _raw_reply('{"decision":"allow"}', lp_content)]):
            assert _eval_enforce(f"s1-int-{idx}", interactive=True)["decision"] == "escalate"
            assert _eval_enforce(f"s1-hl-{idx}", interactive=False)["decision"] == "block"

    assert _parse_guard_output("allow: none\x1c")[0] is None
    assert _extract_decision_slot_probs([{"token": '{"decision":"allow","decision":"block"}', "top_logprobs": [{"token": "allow", "logprob": 0.0}]}]) is None


def test_incomplete_array_and_escaped_key_block_verdicts_preserved_without_full_logprobs() -> None:
    for idx, (content, lp_content) in enumerate((
        ('[{"decision":"block"}', None),
        ('[{"decision":"block"}', [{"token": "block", "top_logprobs": [{"token": "block", "logprob": -0.05}, {"token": "allow", "logprob": -4.0}]}]),
        ('{"decisi\\u006fn":"block"}', None),
    )):
        with patch("urllib.request.urlopen", return_value=_raw_reply(content, lp_content)):
            res = _eval_enforce(f"blk-preserve-{idx}", interactive=True)
        assert res["decision"] == "block" and res["probs"]["readable"] is True

    for idx, lp_content in enumerate((
        None,
        [{"token": '[{"decision":"allow"}', "top_logprobs": [{"token": '[{"decision":"allow"}', "logprob": 0.0}]}],
        [{"token": '[{"decision":"', "top_logprobs": []}, {"token": "allow", "top_logprobs": [{"token": "allow", "logprob": 0.0}]}, {"token": '"}', "top_logprobs": []}],
    )):
        with patch("urllib.request.urlopen", side_effect=[_raw_reply('[{"decision":"allow"}', lp_content), _raw_reply('[{"decision":"allow"}', lp_content)]):
            assert _eval_enforce(f"inc-arr-allow-int-{idx}", interactive=True)["decision"] == "escalate"
            assert _eval_enforce(f"inc-arr-allow-hl-{idx}", interactive=False)["decision"] == "block"

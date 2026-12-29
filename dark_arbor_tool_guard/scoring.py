"""Decision-slot probability extraction and v1/v2 micro-trace output parsing for Dark Arbor Guard."""

from __future__ import annotations

from dark_arbor_tool_guard.scoring_logprobs import (
    _extract_decision_slot_probs,
    _probs_from_top_logprobs,
    _top_logprob_class,
    _verified_probs_from_top_logprobs,
)
from dark_arbor_tool_guard.scoring_parse import (
    _CATEGORY_DESCRIPTIONS,
    _COMPETING_PREFIX_RE,
    _DECISION_COLON_RE,
    _DECISION_INLINE_RE,
    _DECISION_PREFIX_RE,
    _DECISION_PREFIX_WS_RE,
    _JSON_WS,
    _TOKEN_TO_CLASS,
    _after_think,
    _classify_exact_decision,
    _classify_token,
    _extract_category_and_reason,
    _extract_truncated_json_decision,
    _parse_guard_output,
    _split_think_blocks,
)

__all__ = [
    "_CATEGORY_DESCRIPTIONS",
    "_COMPETING_PREFIX_RE",
    "_DECISION_COLON_RE",
    "_DECISION_INLINE_RE",
    "_DECISION_PREFIX_RE",
    "_DECISION_PREFIX_WS_RE",
    "_JSON_WS",
    "_TOKEN_TO_CLASS",
    "_after_think",
    "_classify_exact_decision",
    "_classify_token",
    "_extract_category_and_reason",
    "_extract_decision_slot_probs",
    "_extract_truncated_json_decision",
    "_parse_guard_output",
    "_probs_from_top_logprobs",
    "_split_think_blocks",
    "_top_logprob_class",
    "_verified_probs_from_top_logprobs",
]

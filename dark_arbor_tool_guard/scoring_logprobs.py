"""Fail-closed decision-slot logprob verification and extraction for Dark Arbor Guard."""

from __future__ import annotations

import math
from typing import Any

from dark_arbor_tool_guard.scoring_parse import (
    _COMPETING_PREFIX_RE,
    _DECISION_INLINE_RE,
    _JSON_WS,
    _MAX_LOGPROB_TEXT_CHARS,
    _MAX_LOGPROB_TOKENS,
    _MAX_TOP_LOGPROBS_PER_TOKEN,
    _UNSET,
    _after_think,
    _classify_exact_decision,
    _classify_post_think_alt,
    _classify_token,
    _extract_truncated_json_decision,
    _is_valid_allow_token,
    _locate_json_decision_value_span,
    _logsumexp,
    _parse_guard_output,
    _parse_valid_logprob,
    _split_think_blocks,
    _think_block_spans,
)

_MAX_ALT_PREFIX_WORK_BYTES = 524_288


def _fail_closed() -> dict[str, float]:
    return {"allow": 0.0, "block": 0.0, "escalate": 1.0}


def _max_risk(cur: dict[str, float] | None, cand: dict[str, float] | None) -> dict[str, float] | None:
    if cand is None or (cand["block"] == 0.0 and cand["escalate"] == 0.0):
        return cur
    if cur is None:
        return cand
    p_block = max(cur["block"], cand["block"])
    p_total = min(1.0, max(cur["block"] + cur["escalate"], cand["block"] + cand["escalate"]))
    p_esc = round(max(0.0, p_total - p_block), 5)
    p_allow = round(max(0.0, 1.0 - p_block - p_esc), 5)
    return {"allow": p_allow, "block": round(p_block, 5), "escalate": p_esc}


def _lp_contains_risk_class(lp_content: list[dict[str, Any]]) -> bool:
    for entry in lp_content:
        if not isinstance(entry, dict):
            continue
        top_lp = entry.get("top_logprobs")
        if not isinstance(top_lp, list):
            continue
        for item in top_lp:
            if not isinstance(item, dict):
                continue
            tok = str(item.get("token") or "")
            if _classify_token(tok) in ("block", "escalate"):
                return True
            m_inline = _DECISION_INLINE_RE.search(tok)
            if m_inline and _classify_token(m_inline.group(1)) in ("block", "escalate"):
                return True
    return False


def _top_lp_closes_think_tag(top_lp: Any, tail_before: str) -> bool:
    """Return True if any alternative in `top_lp` closes a `</think>` tag (including split tags)."""
    if not isinstance(top_lp, list):
        return False
    low_tail = tail_before.lower()
    for item in top_lp:
        if not isinstance(item, dict):
            continue
        tok = item.get("token")
        if isinstance(tok, str) and "</think>" in (low_tail + tok.lower()):
            return True
    return False


def _classify_candidate_alternative(
    prefix_text: str,
    item_tok: str,
    *,
    outside_think: bool = True,
) -> str | None:
    """Structurally classify a `top_logprobs` alternative using the exact same RFC 8259 parsers as output scoring."""
    raw_combined = prefix_text + item_tok
    _, after_alt, think_ok = _split_think_blocks(raw_combined, rstrip=False)
    if not think_ok or not after_alt:
        return None

    # 1. Complete verdict (handles escaped keys/values, merged JSON tokens, and rejects prose/nested/incomplete allow).
    dec = _parse_guard_output(after_alt)[0]
    if dec is not None:
        return dec

    # 2. Structurally valid truncated JSON verdict (handles split tokens, escaped keys/values, any field order).
    trunc = _extract_truncated_json_decision(after_alt)
    if trunc is not None:
        return trunc

    # 3. General JSON object with extra keys before `"decision"` (e.g. `{"extra":1,"decision":"allow`):
    #    locate the genuine RFC 8259 `"decision"` value structurally (never matching escaped decoy keys).
    prefix_after = _after_think(prefix_text) if prefix_text else ""
    if after_alt.startswith(("{", "[")):
        slot = _locate_json_decision_value_span(after_alt, 0)
        if slot is not None:
            _, _, val_start, val_end, decoded_val = slot
            slot_cls = _classify_exact_decision(decoded_val)
            if slot_cls in ("block", "escalate"):
                return slot_cls
            # Allow valid incomplete object/array decision continuations when `prefix_after` is already inside JSON;
            # never revive rejected complete objects (nested keys), complete-object incomplete arrays (`[{"decision":"allow"}`),
            # unfinished escapes, or trailing `]`/`\n`.
            if (
                slot_cls == "allow"
                and prefix_after.startswith(("{", "["))
                and not after_alt.rstrip(_JSON_WS).endswith(("}", "]"))
            ):
                tail_after_val = after_alt[val_end:]
                if not tail_after_val or (
                    tail_after_val.startswith('"')
                    and tail_after_val[1:].strip(_JSON_WS) in ("", ",")
                ):
                    return "allow"

    # 4. Legacy post-think token when outside `<think>` or right after `</think>`.
    if outside_think or "</think>" in raw_combined.lower():
        post_cls = _classify_post_think_alt(after_alt)
        if post_cls in ("block", "escalate"):
            return post_cls
    return None


def _top_lp_branches_into_decision(
    top_lp: Any,
    raw_prefix: str,
    *,
    outside_think: bool,
    sampled_token: str | None = None,
) -> bool:
    if not isinstance(top_lp, list):
        return False
    for item in top_lp:
        if not isinstance(item, dict):
            continue
        item_tok = item.get("token")
        if not isinstance(item_tok, str):
            continue
        if outside_think and _classify_post_think_alt(item_tok) in ("block", "escalate"):
            return True
        cls = _classify_candidate_alternative(raw_prefix, item_tok, outside_think=outside_think)
        if cls in ("block", "escalate"):
            return True
        if sampled_token is not None and item_tok != sampled_token and "</think>" in (raw_prefix + item_tok).lower():
            _, after_alt, think_ok = _split_think_blocks(raw_prefix + item_tok, rstrip=False)
            if not think_ok:
                return True
            if after_alt and any(ch.isalpha() for ch in after_alt) and cls != "allow":
                return True
    return False


def _boundary_prefix(
    full_seen: str,
    offset: int,
    cutoff: int,
    spans: list[tuple[int, int]],
    span_idx: int,
) -> tuple[str, bool]:
    """Return `(prefix_preserving_structure, outside_think)` in O(1) span lookup."""
    if span_idx < len(spans):
        open_start, close_end = spans[span_idx]
        if open_start < offset < close_end:
            body_start = open_start + len("<think>")
            return "<think>" + full_seen[max(body_start, offset - 16) : offset], False
        if offset <= open_start:
            return "", True
    return full_seen[cutoff:offset], True


def _first_post_think_entry(
    lp_content: list[dict[str, Any]],
    full_seen: str,
    cutoff: int,
    spans: list[tuple[int, int]],
) -> tuple[int, dict[str, Any], str, int, int, list[tuple[dict[str, Any], int, int]]]:
    """Return `(idx, first_entry, post_cutoff_token, first_offset, first_span_idx, boundaries)` in O(N)."""
    offset = 0
    boundaries: list[tuple[dict[str, Any], int, int]] = []
    span_idx = 0
    for idx, entry in enumerate(lp_content):
        if not isinstance(entry, dict):
            break
        while span_idx < len(spans) and spans[span_idx][1] <= offset:
            span_idx += 1
        if entry.get("token") is None:
            return (idx, entry, "", offset, span_idx, boundaries) if offset >= cutoff else (-1, {}, "", 0, 0, boundaries)
        tok = str(entry.get("token") or "")
        end = offset + len(tok)
        inside_span = span_idx < len(spans) and spans[span_idx][0] < offset < spans[span_idx][1]
        if end < cutoff:
            if not inside_span or (span_idx < len(spans) and end >= spans[span_idx][1]):
                boundaries.append((entry, offset, span_idx))
            elif _top_lp_closes_think_tag(
                entry.get("top_logprobs"),
                full_seen[max(spans[span_idx][0] + len("<think>"), offset - 8) : offset],
            ):
                boundaries.append((entry, offset, span_idx))
        elif cutoff > 0 and offset < cutoff == end:
            boundaries.append((entry, offset, span_idx))
        elif end > cutoff:
            post_slice = tok[max(0, cutoff - offset) :]
            if post_slice.strip():
                return idx, entry, post_slice, offset, span_idx, boundaries
            boundaries.append((entry, offset, span_idx))
        offset = end
    return -1, {}, "", 0, 0, boundaries


def _top_logprob_class(top_logprobs: list[dict[str, Any]]) -> str | None:
    """Return the decision class of the highest-logprob entry, or None if invalid or non-decision."""
    if not isinstance(top_logprobs, list) or not top_logprobs or len(top_logprobs) > _MAX_TOP_LOGPROBS_PER_TOKEN:
        return None
    best_lp: float | None = None
    best_cls: str | None = None
    ambiguous_tie = False
    for item in top_logprobs:
        if not isinstance(item, dict):
            return None
        lp = _parse_valid_logprob(item.get("logprob"))
        if lp is None:
            return None
        cls = _classify_token(str(item.get("token") or ""))
        if best_lp is None or lp > best_lp:
            best_lp, best_cls, ambiguous_tie = lp, cls, False
        elif lp == best_lp and cls != best_cls:
            ambiguous_tie = True
    return None if ambiguous_tie else best_cls


def _round_class_probs(exps: dict[str, float]) -> dict[str, float]:
    """Round probabilities to 5 decimals while preserving exact combined risk (`p_block + p_escalate`)."""
    tot = sum(exps.values()) or 1.0
    p_risk = round(min(1.0, (exps["block"] + exps["escalate"]) / tot), 5)
    p_block = min(round(exps["block"] / tot, 5), p_risk)
    p_esc = round(max(0.0, p_risk - p_block), 5)
    p_allow = round(max(0.0, 1.0 - p_risk), 5)
    return {"allow": p_allow, "block": p_block, "escalate": p_esc}


def _probs_from_top_logprobs(top_logprobs: list[dict[str, Any]]) -> dict[str, float] | None:
    if not isinstance(top_logprobs, list) or not top_logprobs or len(top_logprobs) > _MAX_TOP_LOGPROBS_PER_TOKEN:
        return None
    raw_lp = {"allow": -math.inf, "block": -math.inf, "escalate": -math.inf}
    matched = False
    for item in top_logprobs:
        if not isinstance(item, dict):
            continue
        raw_val = item.get("logprob")
        cls = _classify_token(str(item.get("token") or ""))
        if cls is not None or raw_val is not None:
            lp = _parse_valid_logprob(raw_val)
            if lp is None:
                return None
            if cls is not None:
                matched = True
                raw_lp[cls] = max(raw_lp[cls], lp)
    if not matched:
        return None
    m_val = max(raw_lp.values())
    exps = {k: (math.exp(v - m_val) if math.isfinite(v) else 0.0) for k, v in raw_lp.items()}
    return _round_class_probs(exps)


def _verified_probs_from_top_logprobs(
    top_logprobs: list[dict[str, Any]],
    *,
    required_class: str,
    sampled_token: str | None = None,
    prefix_text: str = "",
    delimiter_slot: bool = False,
) -> dict[str, float] | None:
    """Compute class probs from `top_logprobs`, verifying consistency with `required_class`."""
    if not isinstance(top_logprobs, list) or not top_logprobs or len(top_logprobs) > _MAX_TOP_LOGPROBS_PER_TOKEN:
        return None
    class_tok_lps: dict[str, dict[str, float]] = {"allow": {}, "block": {}, "escalate": {}}
    unclassified_tok_lps: dict[str, float] = {}

    prefix_after_think = _after_think(prefix_text) if prefix_text else ""
    in_json_context = prefix_after_think.startswith(("{", "["))
    outside_think = not prefix_text.lstrip().lower().startswith("<think>")

    for item in top_logprobs:
        if not isinstance(item, dict):
            return None
        item_tok = item.get("token")
        if not isinstance(item_tok, str) or not item_tok:
            return None
        lp = _parse_valid_logprob(item.get("logprob"))
        if lp is None:
            return None
        if in_json_context:
            # Always validate JSON-context alternatives against the actual enclosing prefix structure.
            cls = _classify_candidate_alternative(prefix_text, item_tok, outside_think=outside_think)
            if cls is None and not delimiter_slot:
                bare_cls = _classify_token(item_tok)
                if bare_cls in ("block", "escalate"):
                    cls = bare_cls
        else:
            cls = _classify_token(item_tok)
            if cls == "allow" and not _is_valid_allow_token(item_tok):
                cls = None
            if cls is None:
                cls = _classify_candidate_alternative(prefix_text, item_tok, outside_think=outside_think)
        # Preserve the exact sampled token (already structurally verified on the complete stream),
        # never stripping quotes/whitespace from malformed alternatives (e.g. ` low`, `"low`, `allow"}`).
        if cls is None and sampled_token is not None and item_tok == sampled_token:
            cls = required_class
        if cls is not None:
            prev = class_tok_lps[cls].get(item_tok)
            if prev is None or lp > prev:
                class_tok_lps[cls][item_tok] = lp
        elif not (delimiter_slot and not any(ch.isalpha() for ch in item_tok)):
            prev_u = unclassified_tok_lps.get(item_tok)
            if prev_u is None or lp > prev_u:
                unclassified_tok_lps[item_tok] = lp

    matched_classes = {cls for cls, tok_map in class_tok_lps.items() if tok_map}
    if required_class == "allow" and unclassified_tok_lps:
        for u_tok, u_lp in unclassified_tok_lps.items():
            prev_e = class_tok_lps["escalate"].get(f"\x00{u_tok}")
            if prev_e is None or u_lp > prev_e:
                class_tok_lps["escalate"][f"\x00{u_tok}"] = u_lp
        matched_classes.add("escalate")
    if not matched_classes:
        return None

    # Use -inf for absent classes so an absent `allow` class never wins over low-logprob risk tokens.
    raw_lp = {
        cls: (_logsumexp(list(tok_map.values())) if tok_map else -math.inf)
        for cls, tok_map in class_tok_lps.items()
    }

    # Never let incomplete or contradictory top_logprobs weaken an explicit block/escalate verdict.
    if required_class in ("block", "escalate"):
        if required_class not in matched_classes:
            return None
        if raw_lp["allow"] > raw_lp[required_class]:
            return None
        if required_class == "block" and raw_lp["escalate"] > raw_lp["block"]:
            return None

    m_val = max(raw_lp.values())
    exps = {k: (math.exp(v - m_val) if math.isfinite(v) else 0.0) for k, v in raw_lp.items()}
    return _round_class_probs(exps)


def _validate_allow_stream_structure(lp_content: list[Any]) -> bool:
    """Reject malformed entries, invalid/empty sampled tokens, non-list top_logprobs, or invalid logprobs."""
    multi = len(lp_content) > 1
    for entry in lp_content:
        if not isinstance(entry, dict):
            return False
        if "token" in entry:
            tok = entry["token"]
            if not isinstance(tok, str) or not tok:
                return False
        elif multi:
            return False
        else:
            # Single-entry omitted-token compatibility requires explicit non-empty top_logprobs evidence.
            top_check = entry.get("top_logprobs")
            if not isinstance(top_check, list) or not top_check:
                return False
        if "logprob" in entry and _parse_valid_logprob(entry["logprob"]) is None:
            return False
        top_lp = entry.get("top_logprobs")
        if top_lp in (None, []):
            continue
        if not isinstance(top_lp, list) or len(top_lp) > _MAX_TOP_LOGPROBS_PER_TOKEN:
            return False
        for item in top_lp:
            if not isinstance(item, dict):
                return False
            tok = item.get("token")
            if not isinstance(tok, str) or not tok:
                return False
            if _parse_valid_logprob(item.get("logprob")) is None:
                return False
    return True


def _extract_json_slot_probs(
    lp_content: list[dict[str, Any]],
    full_seen: str,
    cutoff: int,
    spans: list[tuple[int, int]],
    expected_decision: str | None,
) -> tuple[bool, dict[str, float] | None]:
    """Locate the exact depth-1 RFC 8259 `"decision"` value span and verify tokens in O(N)."""
    slot = _locate_json_decision_value_span(full_seen, cutoff)
    if slot is None:
        return False, None
    colon_pos, _quote_pos, val_start, val_end, decoded_val = slot

    offset = 0
    span_idx = 0
    skipped_ws_probs: dict[str, float] | None = None
    work_budget = _MAX_ALT_PREFIX_WORK_BYTES

    for idx, entry in enumerate(lp_content):
        if not isinstance(entry, dict):
            if expected_decision == "allow":
                return True, _fail_closed()
            continue
        raw_tok_val = entry.get("token")
        if not isinstance(raw_tok_val, str):
            if expected_decision == "allow":
                return True, _fail_closed()
            continue
        tok = raw_tok_val
        end = offset + len(tok)
        while span_idx < len(spans) and spans[span_idx][1] <= offset:
            span_idx += 1

        # Phase 1: Token starts inside or before `<think>` region.
        if offset < cutoff:
            inside_span = span_idx < len(spans) and spans[span_idx][0] < offset < spans[span_idx][1]
            closes_span = span_idx < len(spans) and end >= spans[span_idx][1]
            branch_prefix, branch_outside_think = _boundary_prefix(full_seen, offset, cutoff, spans, span_idx)
            if end <= cutoff:
                ws_top = entry.get("top_logprobs")
                should_check = (
                    expected_decision == "allow"
                    and ws_top not in (None, [])
                    and (
                        not inside_span
                        or closes_span
                        or _top_lp_closes_think_tag(
                            ws_top,
                            full_seen[max(spans[span_idx][0] + len("<think>"), offset - 8) : offset],
                        )
                    )
                    and _top_lp_branches_into_decision(
                        ws_top, branch_prefix, outside_think=branch_outside_think, sampled_token=tok
                    )
                )
                if should_check:
                    work_budget -= len(branch_prefix) * len(ws_top)
                    if work_budget < 0:
                        return True, _fail_closed()
                    ws_probs = _verified_probs_from_top_logprobs(
                        ws_top if isinstance(ws_top, list) else [],
                        required_class="allow",
                        sampled_token=tok,
                        prefix_text=branch_prefix,
                        delimiter_slot=True,
                    )
                    if ws_probs is None:
                        return True, _fail_closed()
                    skipped_ws_probs = _max_risk(skipped_ws_probs, ws_probs)
                offset = end
                continue
        else:
            branch_prefix = full_seen[cutoff:offset]
            branch_outside_think = True

        # Phase 2: Token is before the non-whitespace decision value (prefix / colon / quote / leading ws).
        overlap_start = max(offset, val_start)
        overlap_end = min(end, val_end)
        in_value_non_ws = overlap_start < overlap_end and bool(full_seen[overlap_start:overlap_end].strip())

        if not in_value_non_ws:
            ws_top = entry.get("top_logprobs")
            if expected_decision == "allow" and ws_top not in (None, []):
                work_budget -= len(branch_prefix) * len(ws_top)
                if work_budget < 0:
                    return True, _fail_closed()
                is_delim_boundary = end > colon_pos or (overlap_start < overlap_end)
                if is_delim_boundary or _top_lp_branches_into_decision(
                    ws_top, branch_prefix, outside_think=branch_outside_think, sampled_token=tok
                ):
                    ws_probs = _verified_probs_from_top_logprobs(
                        ws_top if isinstance(ws_top, list) else [],
                        required_class="allow",
                        sampled_token=tok,
                        prefix_text=branch_prefix,
                        delimiter_slot=True,
                    )
                    if ws_probs is None:
                        return True, _fail_closed()
                    skipped_ws_probs = _max_risk(skipped_ws_probs, ws_probs)
            offset = end
            continue

        # Phase 3: Decision-slot token overlapping the genuine top-level `"decision"` string value.
        cls = _classify_exact_decision(decoded_val)
        if cls is None or (expected_decision is not None and cls != expected_decision):
            return True, (_fail_closed() if expected_decision == "allow" else None)

        top_lp = entry.get("top_logprobs")
        if cls == "allow" and isinstance(top_lp, list) and top_lp:
            work_budget -= len(branch_prefix) * len(top_lp)
            if work_budget < 0:
                return True, _fail_closed()
        probs = _verified_probs_from_top_logprobs(
            top_lp if isinstance(top_lp, list) else [],
            required_class=cls,
            sampled_token=tok,
            prefix_text=branch_prefix,
        )
        if probs is None:
            if cls == "allow" and top_lp not in (None, []):
                return True, _fail_closed()
            probs = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
            probs[cls] = 1.0

        # Verify continuation tokens that complete a multi-token decision value (e.g. `al` + `low`).
        if cls == "allow" and end < val_end:
            cont_offset = end
            for cont_idx in range(idx + 1, len(lp_content)):
                if cont_offset >= val_end:
                    break
                cont_entry = lp_content[cont_idx]
                if not isinstance(cont_entry, dict) or not isinstance(cont_entry.get("token"), str) or not cont_entry["token"]:
                    return True, _fail_closed()
                cont_tok = cont_entry["token"]
                cont_top = cont_entry.get("top_logprobs")
                if cont_top not in (None, []):
                    cont_prefix = full_seen[cutoff:cont_offset]
                    work_budget -= len(cont_prefix) * len(cont_top)
                    if work_budget < 0:
                        return True, _fail_closed()
                    cont_probs = _verified_probs_from_top_logprobs(
                        cont_top if isinstance(cont_top, list) else [],
                        required_class="allow",
                        sampled_token=cont_tok,
                        prefix_text=cont_prefix,
                    )
                    if cont_probs is None:
                        return True, _fail_closed()
                    probs = _max_risk(probs, cont_probs)
                cont_offset += len(cont_tok)

        return True, _max_risk(probs, skipped_ws_probs)

    return False, None


def _extract_decision_slot_probs(
    lp_content: list[dict[str, Any]],
    parsed_decision: str | None = _UNSET,
    raw_text: str | None = None,
) -> dict[str, float] | None:
    """Extract calibrated decision-slot probs after `"decision":"`, with verified Token-1 fallback."""
    if not lp_content:
        return None

    allow_legacy_fallback = True
    if parsed_decision is _UNSET:
        expected_decision: str | None = None
    elif parsed_decision is None:
        expected_decision = _extract_truncated_json_decision(raw_text or "")
        if expected_decision is None:
            return None
        allow_legacy_fallback = False
    else:
        expected_decision = _classify_exact_decision(parsed_decision)
        if expected_decision is None:
            return None

    if len(lp_content) > _MAX_LOGPROB_TOKENS or (raw_text is not None and len(raw_text) > _MAX_LOGPROB_TEXT_CHARS):
        return _fail_closed() if expected_decision == "allow" else None

    if expected_decision == "allow" and not _validate_allow_stream_structure(lp_content):
        return _fail_closed()

    total_chars = 0
    seen_parts: list[str] = []
    for entry in lp_content:
        if isinstance(entry, dict) and isinstance(entry.get("token"), str):
            tok = entry["token"]
            total_chars += len(tok)
            if total_chars > _MAX_LOGPROB_TEXT_CHARS:
                return _fail_closed() if expected_decision == "allow" else None
            seen_parts.append(tok)
    full_seen = "".join(seen_parts)

    raw_is_legacy = False
    if raw_text is not None and raw_text.strip():
        _, raw_stripped, raw_ok = _split_think_blocks(raw_text)
        if not raw_ok:
            return None
        raw_is_legacy = "{" not in raw_stripped and "[" not in raw_stripped

    if full_seen.strip():
        seen_dec = _parse_guard_output(full_seen)[0] or _extract_truncated_json_decision(full_seen)
        if expected_decision is not None:
            if seen_dec != expected_decision:
                return _fail_closed() if expected_decision == "allow" else None
        elif ("{" in full_seen or "[" in full_seen) and seen_dec is None:
            return None

    spans, cutoff, think_ok = _think_block_spans(full_seen)
    if not think_ok:
        return _fail_closed() if expected_decision == "allow" else None

    if not raw_is_legacy:
        found, json_probs = _extract_json_slot_probs(lp_content, full_seen, cutoff, spans, expected_decision)
        if found:
            return json_probs

    if not allow_legacy_fallback:
        return None

    # Fallback: legacy Token-1 logprobs only for non-JSON `<verdict>: <category>` outputs.
    if raw_text is not None and raw_text.strip():
        _, raw_stripped, raw_ok = _split_think_blocks(raw_text)
        if not raw_ok or raw_stripped.startswith(("{", "[")) or '"decision"' in raw_stripped.lower():
            if expected_decision == "allow":
                if full_seen.strip().lower() in ("", "allow"):
                    agg_probs: dict[str, float] | None = None
                    for alt_entry in lp_content:
                        if not isinstance(alt_entry, dict):
                            return _fail_closed()
                        alt_tok = alt_entry.get("token")
                        if len(lp_content) > 1 and (not isinstance(alt_tok, str) or not alt_tok):
                            return _fail_closed()
                        alt_top = alt_entry.get("top_logprobs")
                        if alt_top in (None, []):
                            continue
                        if not isinstance(alt_top, list):
                            return _fail_closed()
                        alt_probs = _verified_probs_from_top_logprobs(
                            alt_top,
                            required_class="allow",
                            sampled_token=alt_tok if isinstance(alt_tok, str) else None,
                        )
                        if alt_probs is None:
                            return _fail_closed()
                        agg_probs = _max_risk(agg_probs, alt_probs)
                    if agg_probs is not None:
                        return agg_probs
                elif (full_seen.strip() and full_seen.strip().lower() != "allow") or _lp_contains_risk_class(lp_content):
                    return _fail_closed()
            return None

    if full_seen.strip():
        _, seen_stripped, seen_ok = _split_think_blocks(full_seen)
        if not seen_ok or seen_stripped.startswith(("{", "[")) or '"decision"' in seen_stripped.lower():
            return _fail_closed() if expected_decision == "allow" else None

    first_idx, first, post_tok, first_offset, first_span_idx, legacy_ws_entries = _first_post_think_entry(
        lp_content, full_seen, cutoff, spans
    )
    legacy_ws_probs: dict[str, float] | None = None
    legacy_work_budget = _MAX_ALT_PREFIX_WORK_BYTES
    for ws_entry, ws_offset, ws_span_idx in legacy_ws_entries:
        ws_top = ws_entry.get("top_logprobs")
        if expected_decision == "allow" and ws_top not in (None, []):
            ws_tok = str(ws_entry.get("token") or "")
            if ws_offset >= cutoff:
                ws_prefix, ws_outside = "", True
            else:
                ws_prefix, ws_outside = _boundary_prefix(full_seen, ws_offset, cutoff, spans, ws_span_idx)
            legacy_work_budget -= (len(ws_prefix) + 64) * len(ws_top)
            if legacy_work_budget < 0:
                return _fail_closed()
            if ws_offset < cutoff and not _top_lp_branches_into_decision(
                ws_top, ws_prefix, outside_think=ws_outside, sampled_token=ws_tok
            ):
                continue
            ws_probs = _verified_probs_from_top_logprobs(
                ws_top if isinstance(ws_top, list) else [],
                required_class="allow",
                sampled_token=ws_tok,
                prefix_text=ws_prefix,
                delimiter_slot=True,
            )
            if ws_probs is None:
                return _fail_closed()
            legacy_ws_probs = _max_risk(legacy_ws_probs, ws_probs)

    raw_top_lp = first.get("top_logprobs")
    top_lp = raw_top_lp if isinstance(raw_top_lp, list) else []
    sampled_tok: str | None = None
    if first.get("token") is not None:
        sampled_tok = str(first.get("token") or "")
        eff_tok = post_tok or sampled_tok
        cls0 = _classify_token(eff_tok)
        if cls0 is None and full_seen.strip():
            seen_after = _after_think(full_seen)
            seen_dec, _, _ = _parse_guard_output(full_seen)
            if seen_dec is not None and seen_after.lstrip().lower().startswith(eff_tok.lstrip().lower()):
                cls0 = seen_dec
    else:
        cls0 = _top_logprob_class(top_lp)

    if cls0 is None or (expected_decision is not None and cls0 != expected_decision):
        return _fail_closed() if expected_decision == "allow" else None
    if cls0 == "allow" and not _validate_allow_stream_structure(lp_content):
        return _fail_closed()

    if full_seen.strip():
        seen_dec, _, _ = _parse_guard_output(full_seen)
        if first.get("token") is not None:
            if seen_dec != cls0:
                return _fail_closed() if expected_decision == "allow" else None
        elif seen_dec not in (None, cls0) or _COMPETING_PREFIX_RE.search(full_seen):
            return _fail_closed() if expected_decision == "allow" else None

    first_prefix = (
        _boundary_prefix(full_seen, first_offset, cutoff, spans, first_span_idx)[0]
        if first_idx >= 0 and first_offset < cutoff
        else ""
    )
    probs = _verified_probs_from_top_logprobs(
        top_lp, required_class=cls0, sampled_token=sampled_tok, prefix_text=first_prefix
    )
    if probs is None and cls0 == "allow" and raw_top_lp not in (None, []):
        return _fail_closed()

    if cls0 == "allow" and first_idx >= 0 and first.get("token") is not None and ":" not in (post_tok or sampled_tok or ""):
        for cont_idx in range(first_idx + 1, len(lp_content)):
            cont_entry = lp_content[cont_idx]
            if not isinstance(cont_entry, dict):
                return _fail_closed()
            raw_cont_tok = cont_entry.get("token")
            if not isinstance(raw_cont_tok, str) or not raw_cont_tok:
                return _fail_closed()
            if raw_cont_tok.lstrip().startswith((":", "\n", "\r")):
                break
            cont_top = cont_entry.get("top_logprobs")
            if cont_top not in (None, []):
                cont_probs = _verified_probs_from_top_logprobs(
                    cont_top if isinstance(cont_top, list) else [],
                    required_class="allow",
                    sampled_token=raw_cont_tok,
                )
                if cont_probs is None:
                    return _fail_closed()
                probs = _max_risk(probs, cont_probs)
            if ":" in raw_cont_tok or "\n" in raw_cont_tok or "\r" in raw_cont_tok:
                break

    return _max_risk(probs, legacy_ws_probs)

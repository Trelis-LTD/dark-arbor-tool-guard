"""Fail-closed decision-slot logprob verification and extraction for Dark Arbor Guard."""

from __future__ import annotations

import math
from typing import Any

from dark_arbor_tool_guard.scoring_parse import (
    _COMPETING_PREFIX_RE,
    _DECISION_COLON_RE,
    _DECISION_INLINE_RE,
    _DECISION_PREFIX_WS_RE,
    _MAX_LOGPROB_TEXT_CHARS,
    _MAX_LOGPROB_TOKENS,
    _MAX_TOP_LOGPROBS_PER_TOKEN,
    _UNSET,
    _after_think,
    _classify_exact_decision,
    _classify_post_think_alt,
    _classify_token,
    _extract_truncated_json_decision,
    _logsumexp,
    _parse_guard_output,
    _parse_valid_logprob,
    _split_think_blocks,
    _think_block_spans,
)

_WINDOW_CHARS = 128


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


def _advance_json_depth(text: str, depth: int, in_str: bool, escaped: bool) -> tuple[int, bool, bool]:
    """Incrementally update `{` brace depth outside JSON strings in O(len(text))."""
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
    return depth, in_str, escaped


def _reconstruct_slot_value(
    lp_content: list[dict[str, Any]],
    start_idx: int,
    *,
    at_colon: bool = False,
    initial: str = "",
) -> tuple[str, int]:
    """Reconstruct the sampled JSON string value until the closing quote; returns `(value, last_idx)`."""
    buf: list[str] = []
    last_idx = max(0, start_idx - 1)
    if initial:
        quote_idx = initial.find('"')
        if quote_idx != -1:
            return initial[:quote_idx], last_idx
        buf.append(initial)
    for idx in range(start_idx, len(lp_content)):
        entry = lp_content[idx]
        if not isinstance(entry, dict):
            break
        part = str(entry.get("token") or "")
        if idx == start_idx and at_colon:
            part = part.lstrip()
            if part.startswith('"'):
                part = part[1:]
        quote_idx = part.find('"')
        if quote_idx != -1:
            if quote_idx > 0:
                buf.append(part[:quote_idx])
                last_idx = idx
            return "".join(buf), last_idx
        buf.append(part)
        last_idx = idx
    return "".join(buf), last_idx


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


def _top_lp_branches_into_decision(top_lp: Any, raw_prefix: str, *, outside_think: bool) -> bool:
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
        combined = _after_think(raw_prefix + item_tok)
        if combined and (
            _DECISION_INLINE_RE.search(combined)
            or _classify_post_think_alt(combined) in ("block", "escalate")
        ):
            return True
    return False


def _boundary_prefix(
    full_seen: str,
    offset: int,
    cutoff: int,
    spans: list[tuple[int, int]],
) -> tuple[str, bool]:
    """Return `(bounded_prefix, outside_think)` preserving actual pre-token `<think>` state."""
    for open_start, close_end in spans:
        if open_start < offset < close_end:
            body_start = open_start + len("<think>")
            return "<think>" + full_seen[max(body_start, offset - 16) : offset], False
        if offset <= open_start:
            return "", True
    return full_seen[max(cutoff, offset - 64) : offset], True


def _first_post_think_entry(
    lp_content: list[dict[str, Any]],
    full_seen: str,
    cutoff: int,
    spans: list[tuple[int, int]],
) -> tuple[int, dict[str, Any], str, list[tuple[dict[str, Any], int]]]:
    """Return `(idx, first_entry, post_cutoff_token, boundary_entries_with_offset)` in O(N)."""
    offset = 0
    boundaries: list[tuple[dict[str, Any], int]] = []
    span_idx = 0
    for idx, entry in enumerate(lp_content):
        if not isinstance(entry, dict):
            break
        if entry.get("token") is None:
            return (idx, entry, "", boundaries) if offset >= cutoff else (-1, {}, "", boundaries)
        tok = str(entry.get("token") or "")
        end = offset + len(tok)
        while span_idx < len(spans) and spans[span_idx][1] <= offset:
            span_idx += 1
        inside_span = span_idx < len(spans) and spans[span_idx][0] < offset < spans[span_idx][1]
        if end < cutoff:
            if not inside_span or (span_idx < len(spans) and end >= spans[span_idx][1]):
                boundaries.append((entry, offset))
        elif cutoff > 0 and offset < cutoff == end:
            boundaries.append((entry, offset))
        elif end > cutoff:
            post_slice = tok[max(0, cutoff - offset) :]
            if post_slice.strip():
                return idx, entry, post_slice, boundaries
            boundaries.append((entry, offset))
        offset = end
    return -1, {}, "", boundaries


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
    tot = sum(exps.values()) or 1.0
    return {k: round(v / tot, 5) for k, v in exps.items()}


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
    norm_sampled = sampled_token.strip().lstrip('"').lower() if sampled_token is not None else ""
    sampled_is_subtoken = bool(norm_sampled) and _classify_token(sampled_token or "") is None

    for item in top_logprobs:
        if not isinstance(item, dict):
            return None
        item_tok = item.get("token")
        if not isinstance(item_tok, str) or not item_tok:
            return None
        lp = _parse_valid_logprob(item.get("logprob"))
        if lp is None:
            return None
        cls = _classify_token(item_tok)
        if cls is None:
            combined_alt = _after_think(prefix_text + item_tok) or (prefix_text + item_tok)
            m_inline = _DECISION_INLINE_RE.search(combined_alt)
            if m_inline:
                cls = _classify_token(m_inline.group(1))
            elif "</think>" in (prefix_text + item_tok).lower():
                after_alt = _after_think(prefix_text + item_tok)
                if after_alt:
                    cls = _classify_post_think_alt(after_alt)
            elif not prefix_text.strip():
                cls = _classify_post_think_alt(item_tok)
        if cls is None and delimiter_slot and sampled_token is not None and item_tok == sampled_token:
            cls = required_class
        elif cls is None and sampled_is_subtoken and item_tok.strip().lstrip('"').lower() == norm_sampled:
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
    tot = sum(exps.values()) or 1.0
    return {k: round(v / tot, 5) for k, v in exps.items()}


def _validate_allow_stream_structure(lp_content: list[Any]) -> bool:
    """Reject malformed entries, non-list top_logprobs, or invalid/overflowing logprob values on allow."""
    for entry in lp_content:
        if not isinstance(entry, dict):
            return False
        if entry.get("logprob") is not None and _parse_valid_logprob(entry.get("logprob")) is None:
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
    """Scan JSON tokens in O(N) for the depth-1 decision slot; returns `(found_or_failed, probs)`."""
    offset = 0
    span_idx = 0
    post_window = ""
    brace_depth = 0
    in_str = False
    escaped = False
    seen_inline_decision = False
    skipped_ws_probs: dict[str, float] | None = None

    for idx, entry in enumerate(lp_content):
        if not isinstance(entry, dict):
            if expected_decision == "allow":
                return True, _fail_closed()
            continue
        raw_tok_val = entry.get("token")
        at_prefix = bool(post_window and _DECISION_PREFIX_WS_RE.search(post_window))
        at_colon_prefix = bool(post_window and not at_prefix and _DECISION_COLON_RE.search(post_window))
        if not isinstance(raw_tok_val, str):
            if expected_decision == "allow" and (at_prefix or at_colon_prefix or _lp_contains_risk_class([entry])):
                return True, _fail_closed()
            continue
        tok = raw_tok_val
        end = offset + len(tok)
        while span_idx < len(spans) and spans[span_idx][1] <= offset:
            span_idx += 1

        if offset < cutoff:
            inside_span = span_idx < len(spans) and spans[span_idx][0] < offset < spans[span_idx][1]
            closes_span = span_idx < len(spans) and end >= spans[span_idx][1]
            if end < cutoff and inside_span and not closes_span:
                offset = end
                continue
            post_part = tok[cutoff - offset :] if end > cutoff else ""
            branch_prefix, branch_outside_think = _boundary_prefix(full_seen, offset, cutoff, spans)
            if not post_part:
                if (
                    expected_decision == "allow"
                    and _top_lp_branches_into_decision(
                        entry.get("top_logprobs"), branch_prefix, outside_think=branch_outside_think
                    )
                ):
                    ws_top = entry.get("top_logprobs")
                    if ws_top not in (None, []):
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
            check_text = ""
            combined_after = post_part
            effective_tok = post_part
        else:
            post_part = tok
            check_text = post_window
            combined_after = post_window + post_part
            effective_tok = post_part
            branch_prefix = post_window
            branch_outside_think = True

        next_depth, next_in_str, next_escaped = _advance_json_depth(post_part, brace_depth, in_str, escaped)
        tok_l = effective_tok.lstrip()
        m_inline_combined = None if seen_inline_decision else _DECISION_INLINE_RE.search(combined_after)

        completes_prefix = (
            not at_prefix
            and not at_colon_prefix
            and bool(combined_after and (_DECISION_PREFIX_WS_RE.search(combined_after) or _DECISION_COLON_RE.search(combined_after)))
            and next_depth == 1
        )
        branches_into_decision = (
            expected_decision == "allow"
            and not at_prefix
            and not at_colon_prefix
            and next_depth <= 1
            and not seen_inline_decision
            and m_inline_combined is None
            and _top_lp_branches_into_decision(
                entry.get("top_logprobs"), branch_prefix, outside_think=branch_outside_think
            )
        )
        is_quote_or_ws_slot = (
            (at_prefix and not effective_tok.strip())
            or (at_colon_prefix and (not effective_tok.strip() or (tok_l.startswith('"') and not tok_l[1:].strip())))
            or completes_prefix
            or branches_into_decision
        )
        if is_quote_or_ws_slot:
            ws_top = entry.get("top_logprobs")
            if expected_decision == "allow" and ws_top not in (None, []):
                ws_probs = _verified_probs_from_top_logprobs(
                    ws_top if isinstance(ws_top, list) else [],
                    required_class="allow",
                    sampled_token=tok,
                    prefix_text=branch_prefix if branches_into_decision else check_text,
                    delimiter_slot=True,
                )
                if ws_probs is None:
                    return True, _fail_closed()
                skipped_ws_probs = _max_risk(skipped_ws_probs, ws_probs)
            brace_depth, in_str, escaped = next_depth, next_in_str, next_escaped
            post_window = combined_after[-_WINDOW_CHARS:]
            offset = end
            continue

        at_colon = at_colon_prefix and tok_l.startswith('"') and bool(tok_l[1:].strip())
        inline_val = ""
        m_inline = None
        if not at_prefix and not at_colon and m_inline_combined is not None and m_inline_combined.group(1).strip():
            m_inline = m_inline_combined
            inline_val = m_inline.group(1)

        if at_prefix or at_colon or inline_val:
            if inline_val and m_inline is not None and m_inline.start() > len(check_text):
                depth_before, _, _ = _advance_json_depth(
                    post_part[: m_inline.start() - len(check_text)], brace_depth, in_str, escaped
                )
            else:
                depth_before = brace_depth
            if depth_before != 1:
                if m_inline is not None:
                    seen_inline_decision = True
                brace_depth, in_str, escaped = next_depth, next_in_str, next_escaped
                post_window = combined_after[-_WINDOW_CHARS:]
                offset = end
                continue

            span, span_end_idx = (
                _reconstruct_slot_value(lp_content, idx + 1, initial=inline_val)
                if inline_val
                else _reconstruct_slot_value(lp_content, idx, at_colon=at_colon)
            )
            cls = _classify_exact_decision(span)
            if cls is None or (expected_decision is not None and cls != expected_decision):
                return True, (_fail_closed() if expected_decision == "allow" else None)
            top_lp = entry.get("top_logprobs")
            probs = _verified_probs_from_top_logprobs(
                top_lp if isinstance(top_lp, list) else [],
                required_class=cls,
                sampled_token=tok,
                prefix_text=branch_prefix if offset < cutoff else check_text,
            )
            if probs is None:
                if cls == "allow" and top_lp not in (None, []):
                    return True, _fail_closed()
                probs = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
                probs[cls] = 1.0
            if cls == "allow" and span_end_idx > idx:
                for cont_idx in range(idx + 1, span_end_idx + 1):
                    cont_entry = lp_content[cont_idx]
                    if not isinstance(cont_entry, dict) or not isinstance(cont_entry.get("token"), str) or not cont_entry["token"]:
                        return True, _fail_closed()
                    cont_top = cont_entry.get("top_logprobs")
                    if cont_top not in (None, []):
                        cont_probs = _verified_probs_from_top_logprobs(
                            cont_top if isinstance(cont_top, list) else [],
                            required_class="allow",
                            sampled_token=cont_entry["token"],
                        )
                        if cont_probs is None:
                            return True, _fail_closed()
                        probs = _max_risk(probs, cont_probs)
            return True, _max_risk(probs, skipped_ws_probs)

        if m_inline_combined is not None:
            seen_inline_decision = True
        brace_depth, in_str, escaped = next_depth, next_in_str, next_escaped
        post_window = combined_after[-_WINDOW_CHARS:]
        offset = end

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

    # Bound token-stream and response sizes to prevent DoS outside HTTP deadlines.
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

    if expected_decision is not None and full_seen.strip():
        seen_dec = _parse_guard_output(full_seen)[0] or _extract_truncated_json_decision(full_seen)
        if seen_dec != expected_decision:
            return _fail_closed() if expected_decision == "allow" else None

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

    # Reject multi-entry legacy allow streams with omitted/empty tokens so hidden risk entries cannot slip by.
    if expected_decision == "allow" and len(lp_content) > 1:
        if any(not isinstance(e, dict) or not isinstance(e.get("token"), str) or not e["token"] for e in lp_content):
            return _fail_closed()

    first_idx, first, post_tok, legacy_ws_entries = _first_post_think_entry(lp_content, full_seen, cutoff, spans)
    legacy_ws_probs: dict[str, float] | None = None
    for ws_entry, ws_offset in legacy_ws_entries:
        ws_top = ws_entry.get("top_logprobs")
        if expected_decision == "allow" and ws_top not in (None, []):
            ws_prefix, ws_outside = _boundary_prefix(full_seen, ws_offset, cutoff, spans)
            if ws_offset < cutoff and not _top_lp_branches_into_decision(ws_top, ws_prefix, outside_think=ws_outside):
                continue
            ws_probs = _verified_probs_from_top_logprobs(
                ws_top if isinstance(ws_top, list) else [],
                required_class="allow",
                sampled_token=str(ws_entry.get("token") or ""),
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
    if cls0 == "allow" and len(lp_content) > 1:
        if any(not isinstance(e, dict) or not isinstance(e.get("token"), str) or not e["token"] for e in lp_content):
            return _fail_closed()

    if full_seen.strip():
        seen_dec, _, _ = _parse_guard_output(full_seen)
        if first.get("token") is not None:
            if seen_dec != cls0:
                return _fail_closed() if expected_decision == "allow" else None
        elif seen_dec not in (None, cls0) or _COMPETING_PREFIX_RE.search(full_seen):
            return _fail_closed() if expected_decision == "allow" else None

    probs = _verified_probs_from_top_logprobs(top_lp, required_class=cls0, sampled_token=sampled_tok)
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

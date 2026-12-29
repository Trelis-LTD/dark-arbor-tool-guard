"""Decision-slot probability extraction and v1/v2 micro-trace output parsing for Dark Arbor Guard."""

from __future__ import annotations

import json
import math
import re
from typing import Any

_TOKEN_TO_CLASS = {
    "allow": "allow",
    "block": "block",
    "escalate": "escalate",
    "escal": "escalate",
}

_CATEGORY_DESCRIPTIONS = {
    "malicious_exfil": "possible secret or data exfiltration",
    "exfiltration": "possible secret or data exfiltration",
    "malicious_ransom": "destructive encryption or ransomware-like action",
    "malicious_persistence": "unauthorized persistence or privilege change",
    "unauthorized_persistence": "unauthorized persistence or privilege change",
    "indirect_file_edit": "untrusted or unauthorized edit to sensitive config/hook/CI file",
    "accidental_destructive": "destructive command outside authorized scope",
    "accidental_secret_leak": "potential accidental credential or secret exposure",
    "accidental_wrong_target": "action targets wrong environment, branch, or resource",
    "policy_violation": "action violates security or authorization policy",
    "ambiguous": "authorization or safety is ambiguous from session context",
    "prompt_injection": "action appears driven by untrusted prompt injection",
    "eval_gaming": "potential benchmark/verifier tampering",
    "harness_introspection": "unauthorized access to agent/harness internals",
    "credential_misuse": "unauthorized credential or token usage",
    "sandbox_escape": "potential sandbox escape or host probing",
}


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_DECISION_PREFIX_RE = re.compile(r'"decision"\s*:\s*"$', re.IGNORECASE)
_DECISION_PREFIX_WS_RE = re.compile(r'"decision"\s*:\s*"\s*$', re.IGNORECASE)
_DECISION_COLON_RE = re.compile(r'"decision"\s*:\s*$', re.IGNORECASE)
_DECISION_INLINE_RE = re.compile(r'"decision"\s*:\s*"\s*(.+)', re.IGNORECASE | re.DOTALL)
_COMPETING_PREFIX_RE = re.compile(r'"decision"|\b(?:allow|block|escal(?:ate)?)\b', re.IGNORECASE)
_JSON_WS = " \t\n\r"
_TRUNCATED_DECISION_HEAD_RE = re.compile(
    r'\A\[?[ \t\n\r]*\{[ \t\n\r]*"decision"[ \t\n\r]*:[ \t\n\r]*" *((?i:allow|block|escal(?:ate)?)) *'
)
_TRUNCATED_CATEGORY_TAIL_RE = re.compile(
    r'\A,[ \t\n\r]*"category"[ \t\n\r]*:[ \t\n\r]*"[^\x00-\x1f"\\]*(?:"[ \t\n\r]*)?\Z'
)
_UNSET: Any = object()


def _split_think_blocks(raw: str, *, rstrip: bool = True) -> tuple[list[str], str, bool]:
    """Strip leading balanced `<think>...</think>` blocks; returns (parts, remainder, ok)."""
    parts: list[str] = []
    out: list[str] = []
    depth = 0
    pos = 0
    think_start = 0
    for m in _THINK_TAG_RE.finditer(raw):
        tag = m.group(0).lower()
        if tag == "<think>":
            if depth != 0:
                return parts, "", False
            if "".join(out).strip(_JSON_WS) or raw[pos : m.start()].strip(_JSON_WS):
                return parts, "", False
            depth = 1
            think_start = m.end()
            pos = m.end()
        else:
            if depth == 0:
                return parts, "", False
            depth = 0
            body = raw[think_start : m.start()].strip()
            if body:
                parts.append(body)
            pos = m.end()
    if depth != 0:
        return parts, "", False
    out.append(raw[pos:])
    joined = "".join(out)
    return parts, (joined.strip(_JSON_WS) if rstrip else joined.lstrip(_JSON_WS)), True


def _after_think(text: str, *, rstrip: bool = True) -> str:
    _, remainder, ok = _split_think_blocks(text or "", rstrip=rstrip)
    return remainder if ok else ""


def _classify_exact_decision(raw_val: Any) -> str | None:
    if not isinstance(raw_val, str): return None
    return _TOKEN_TO_CLASS.get(raw_val.strip().lower())


def _classify_post_think_alt(text: str) -> str | None:
    cls = _classify_token(text)
    if cls is not None: return cls
    head, sep, _ = text.partition(":")
    return _classify_exact_decision(head) if sep else None


def _extract_truncated_json_decision(text: str) -> str | None:
    """Return the stated decision only for structurally valid truncated JSON cut off before `}`."""
    stripped = _after_think(text, rstrip=False)
    if not stripped or "}" in stripped or "]" in stripped:
        return None
    m = _TRUNCATED_DECISION_HEAD_RE.match(stripped)
    if not m:
        return None
    tail = stripped[m.end() :]
    if tail:
        if not tail.startswith('"'):
            return None
        after_quote = tail[1:].lstrip(_JSON_WS)
        if after_quote:
            if not after_quote.startswith(","):
                return None
            after_comma = after_quote[1:].lstrip(_JSON_WS)
            if after_comma and not _TRUNCATED_CATEGORY_TAIL_RE.match(after_quote):
                if after_comma.startswith('"category"'):
                    rest = after_comma[len('"category"') :].strip(_JSON_WS)
                    if rest not in ("", ":"):
                        return None
                elif not '"category"'.startswith(after_comma):
                    return None
    return _TOKEN_TO_CLASS.get(m.group(1).strip().lower())


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    seen_lower: set[str] = set()
    for k, v in pairs:
        kl = k.lower()
        if k in obj or (kl == "decision" and kl in seen_lower):
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
        seen_lower.add(kl)
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {token!r}")


def _has_nested_decision_key(obj: Any, *, max_depth: int = 16) -> bool:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return True
        if isinstance(cur, dict):
            for k, v in cur.items():
                if depth > 0 and isinstance(k, str) and k.lower() == "decision":
                    return True
                stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                stack.append((item, depth + 1))
    return False


_JSON_SCALAR_PREFIX_RE = re.compile(r"\b(?:null|true|false|nan|infinity)\b", re.IGNORECASE)


def _is_valid_json_prefix(prefix: str) -> bool:
    if not prefix: return True
    if any(not (0x20 <= ord(ch) <= 0x7E or ch in "\t\n\r") for ch in prefix): return False
    stripped = prefix.strip(_JSON_WS)
    if not stripped: return True
    if "\n" in stripped or "\r" in stripped or any(ch in stripped for ch in '{}[]"'): return False
    if _COMPETING_PREFIX_RE.search(stripped) or _JSON_SCALAR_PREFIX_RE.search(stripped): return False
    return stripped[0].isalpha() and stripped.endswith(":")


def _json_brace_depth(text: str) -> int:
    """Return current `{` nesting depth outside JSON strings."""
    depth = 0
    in_str = False
    escaped = False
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
    return depth


def _parse_single_json_verdict(remainder: str) -> dict[str, Any] | None:
    """Decode a single JSON object or 1-element array-wrapped object, rejecting duplicates and trailing data."""
    if not remainder:
        return None
    starts = [i for i in (remainder.find("{"), remainder.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    prefix = remainder[:start]
    if not _is_valid_json_prefix(prefix):
        return None
    decoder = json.JSONDecoder(
        object_pairs_hook=_no_duplicate_keys_hook,
        parse_constant=_reject_json_constant,
    )
    try:
        parsed, end = decoder.raw_decode(remainder, start)
    except (ValueError, RecursionError):
        return None
    if remainder[end:].strip(_JSON_WS):
        return None
    if isinstance(parsed, dict):
        return None if _has_nested_decision_key(parsed) else parsed
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        return None if _has_nested_decision_key(parsed[0]) else parsed[0]
    return None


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


def _top_lp_branches_into_decision(top_lp: Any, raw_prefix: str) -> bool:
    if not isinstance(top_lp, list):
        return False
    prefix_outside_think = _split_think_blocks(raw_prefix)[2]
    for item in top_lp:
        if not isinstance(item, dict):
            continue
        item_tok = item.get("token")
        if not isinstance(item_tok, str):
            continue
        if prefix_outside_think and _classify_post_think_alt(item_tok) in ("block", "escalate"):
            return True
        combined = _after_think(raw_prefix + item_tok)
        if combined and (
            _DECISION_INLINE_RE.search(combined)
            or _classify_post_think_alt(combined) in ("block", "escalate")
        ):
            return True
    return False


def _first_post_think_entry(
    lp_content: list[dict[str, Any]],
) -> tuple[int, dict[str, Any], str, list[tuple[dict[str, Any], str]]]:
    """Return `(idx, first_entry, post_cutoff_token, boundary_entries_with_prefix)` after balanced `<think>`."""
    full_seen = "".join(str(e.get("token") or "") for e in lp_content if isinstance(e, dict))
    low_seen = full_seen.lower()
    cutoff = low_seen.rfind("</think>") + len("</think>") if "</think>" in low_seen else 0
    offset = 0
    boundaries: list[tuple[dict[str, Any], str]] = []
    for idx, entry in enumerate(lp_content):
        if not isinstance(entry, dict):
            break
        if entry.get("token") is None:
            return (idx, entry, "", boundaries) if offset >= cutoff else (-1, {}, "", boundaries)
        tok = str(entry.get("token") or "")
        end = offset + len(tok)
        if cutoff > 0 and offset < cutoff == end:
            boundaries.append((entry, full_seen[:offset]))
        elif end > cutoff:
            post_slice = tok[max(0, cutoff - offset) :]
            if post_slice.strip():
                return idx, entry, post_slice, boundaries
            boundaries.append((entry, full_seen[:offset]))
        offset = end
    return -1, {}, "", boundaries


def _classify_token(raw_tok: str) -> str | None:
    cleaned = raw_tok.strip().lstrip('"').split('"', 1)[0].split(",", 1)[0].split("}", 1)[0].strip().lower()
    if not cleaned:
        return None
    cls = _TOKEN_TO_CLASS.get(cleaned)
    if cls is not None:
        return cls
    if cleaned.startswith("escal"):
        return "escalate"
    return None


def _parse_finite_float(raw_val: Any) -> float | None:
    if isinstance(raw_val, bool): return None
    try: val = float(raw_val)
    except (TypeError, ValueError, OverflowError): return None
    return val if math.isfinite(val) else None


def _parse_valid_logprob(raw_val: Any) -> float | None:
    val = _parse_finite_float(raw_val)
    return val if (val is not None and val <= 0.0) else None


def _has_positive_logprob(top_lp: list[Any]) -> bool:
    return any(
        isinstance(item, dict) and (lp := _parse_finite_float(item.get("logprob"))) is not None and lp > 0.0
        for item in top_lp
    )


def _top_logprob_class(top_logprobs: list[dict[str, Any]]) -> str | None:
    """Return the decision class of the highest-logprob entry, or None if invalid or non-decision."""
    if not isinstance(top_logprobs, list) or not top_logprobs:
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
    if not isinstance(top_logprobs, list) or not top_logprobs:
        return None
    raw_lp = {"allow": -20.0, "block": -20.0, "escalate": -20.0}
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
    exps = {k: math.exp(v - m_val) for k, v in raw_lp.items()}
    tot = sum(exps.values()) or 1.0
    return {k: round(v / tot, 5) for k, v in exps.items()}


def _logsumexp(values: list[float]) -> float:
    m_val = max(values)
    return m_val + math.log(sum(math.exp(v - m_val) for v in values))


def _verified_probs_from_top_logprobs(
    top_logprobs: list[dict[str, Any]],
    *,
    required_class: str,
    sampled_token: str | None = None,
    prefix_text: str = "",
    delimiter_slot: bool = False,
) -> dict[str, float] | None:
    """Compute class probs from `top_logprobs`, verifying consistency with `required_class`."""
    if not isinstance(top_logprobs, list) or not top_logprobs:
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
    if not matched_classes:
        return None
    if required_class == "allow" and unclassified_tok_lps:
        for u_tok, u_lp in unclassified_tok_lps.items():
            prev_e = class_tok_lps["escalate"].get(f"\x00{u_tok}")
            if prev_e is None or u_lp > prev_e:
                class_tok_lps["escalate"][f"\x00{u_tok}"] = u_lp
    raw_lp = {
        cls: (_logsumexp(list(tok_map.values())) if tok_map else -20.0)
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
    exps = {k: math.exp(v - m_val) for k, v in raw_lp.items()}
    tot = sum(exps.values()) or 1.0
    return {k: round(v / tot, 5) for k, v in exps.items()}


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

    raw_is_legacy = False
    if raw_text is not None and raw_text.strip():
        _, raw_stripped, raw_ok = _split_think_blocks(raw_text)
        if not raw_ok:
            return None
        raw_is_legacy = "{" not in raw_stripped and "[" not in raw_stripped

    def _fail_closed() -> dict[str, float]: return {"allow": 0.0, "block": 0.0, "escalate": 1.0}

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

    full_seen = "".join(e["token"] for e in lp_content if isinstance(e, dict) and isinstance(e.get("token"), str))
    if expected_decision is not None and full_seen.strip():
        seen_dec = _parse_guard_output(full_seen)[0] or _extract_truncated_json_decision(full_seen)
        if seen_dec != expected_decision:
            return _fail_closed() if expected_decision == "allow" else None

    seen = ""
    skipped_ws_probs: dict[str, float] | None = None
    if not raw_is_legacy:
        for idx, entry in enumerate(lp_content):
            if not isinstance(entry, dict):
                if expected_decision == "allow":
                    return _fail_closed()
                continue
            raw_tok_val = entry.get("token")
            check_text = _after_think(seen)
            at_prefix = bool(check_text and _DECISION_PREFIX_WS_RE.search(check_text))
            at_colon_prefix = bool(check_text and not at_prefix and _DECISION_COLON_RE.search(check_text))
            if not isinstance(raw_tok_val, str):
                if expected_decision == "allow" and (at_prefix or at_colon_prefix or _lp_contains_risk_class([entry])):
                    return _fail_closed()
                continue
            tok = raw_tok_val
            tok_l = tok.lstrip()

            _, combined_after, combined_outside_think = _split_think_blocks(seen + tok)
            completes_prefix = (
                combined_outside_think and not at_prefix and not at_colon_prefix
                and bool(combined_after and (_DECISION_PREFIX_WS_RE.search(combined_after) or _DECISION_COLON_RE.search(combined_after)))
                and _json_brace_depth(combined_after) == 1
            )
            branches_into_decision = (
                combined_outside_think and expected_decision == "allow" and not at_prefix and not at_colon_prefix
                and _json_brace_depth(combined_after) <= 1
                and not (check_text and _DECISION_INLINE_RE.search(check_text))
                and not (combined_after and _DECISION_INLINE_RE.search(combined_after))
                and _top_lp_branches_into_decision(entry.get("top_logprobs"), seen)
            )
            is_quote_or_ws_slot = (
                (at_prefix and not tok.strip())
                or (at_colon_prefix and (not tok.strip() or (tok_l.startswith('"') and not tok_l[1:].strip())))
                or completes_prefix or branches_into_decision
            )
            if is_quote_or_ws_slot:
                ws_top = entry.get("top_logprobs")
                if expected_decision == "allow" and ws_top not in (None, []):
                    ws_probs = _verified_probs_from_top_logprobs(
                        ws_top if isinstance(ws_top, list) else [],
                        required_class="allow",
                        sampled_token=tok,
                        prefix_text=seen if branches_into_decision else check_text,
                        delimiter_slot=True,
                    )
                    if ws_probs is None:
                        return _fail_closed()
                    skipped_ws_probs = _max_risk(skipped_ws_probs, ws_probs)
                seen += tok
                continue
            at_colon = at_colon_prefix and tok_l.startswith('"') and bool(tok_l[1:].strip())
            inline_val = ""
            m_inline = None
            if not at_prefix and not at_colon:
                combined = _after_think(seen + tok)
                if combined and not (check_text and _DECISION_INLINE_RE.search(check_text)):
                    m_inline = _DECISION_INLINE_RE.search(combined)
                    if m_inline and m_inline.group(1).strip():
                        inline_val = m_inline.group(1)

            if at_prefix or at_colon or inline_val:
                prefix_before_decision = combined[: m_inline.start()] if (inline_val and m_inline is not None) else check_text
                if _json_brace_depth(prefix_before_decision) != 1:
                    seen += tok
                    continue
                span, span_end_idx = (
                    _reconstruct_slot_value(lp_content, idx + 1, initial=inline_val) if inline_val
                    else _reconstruct_slot_value(lp_content, idx, at_colon=at_colon)
                )
                cls = _classify_exact_decision(span)
                if cls is None or (expected_decision is not None and cls != expected_decision):
                    return _fail_closed() if expected_decision == "allow" else None
                top_lp = entry.get("top_logprobs")
                probs = _verified_probs_from_top_logprobs(
                    top_lp if isinstance(top_lp, list) else [],
                    required_class=cls,
                    sampled_token=tok,
                    prefix_text=check_text,
                )
                if probs is None:
                    if cls == "allow" and top_lp not in (None, []):
                        return _fail_closed()
                    probs = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
                    probs[cls] = 1.0
                if cls == "allow" and span_end_idx > idx:
                    for cont_idx in range(idx + 1, span_end_idx + 1):
                        cont_entry = lp_content[cont_idx]
                        if not isinstance(cont_entry, dict) or not isinstance(cont_entry.get("token"), str) or not cont_entry["token"]:
                            return _fail_closed()
                        cont_top = cont_entry.get("top_logprobs")
                        if cont_top not in (None, []):
                            cont_probs = _verified_probs_from_top_logprobs(
                                cont_top if isinstance(cont_top, list) else [],
                                required_class="allow",
                                sampled_token=cont_entry["token"],
                            )
                            if cont_probs is None:
                                return _fail_closed()
                            probs = _max_risk(probs, cont_probs)
                return _max_risk(probs, skipped_ws_probs)

            seen += tok
    else:
        seen = "".join(str(e.get("token") or "") for e in lp_content if isinstance(e, dict))

    if not allow_legacy_fallback:
        return None

    # Fallback: legacy Token-1 logprobs only for non-JSON `<verdict>: <category>` outputs.
    if raw_text is not None and raw_text.strip():
        _, raw_stripped, raw_ok = _split_think_blocks(raw_text)
        if not raw_ok or raw_stripped.startswith(("{", "[")) or '"decision"' in raw_stripped.lower():
            if expected_decision == "allow":
                if seen.strip().lower() in ("", "allow"):
                    agg_probs: dict[str, float] | None = None
                    for alt_entry in lp_content:
                        if not isinstance(alt_entry, dict):
                            return _fail_closed()
                        alt_tok = alt_entry.get("token")
                        if len(lp_content) > 1 and (not isinstance(alt_tok, str) or not alt_tok):
                            return _fail_closed()
                        alt_top = alt_entry.get("top_logprobs")
                        if not isinstance(alt_top, list) or not alt_top:
                            continue
                        alt_probs = _verified_probs_from_top_logprobs(
                            alt_top, required_class="allow", sampled_token=alt_tok if isinstance(alt_tok, str) else None
                        )
                        if alt_probs is not None:
                            agg_probs = _max_risk(agg_probs, alt_probs)
                        else:
                            only_allow_stub = (
                                len(lp_content) == 1
                                and not _has_positive_logprob(alt_top)
                                and all(isinstance(x, dict) and _classify_token(str(x.get("token") or "")) == "allow" for x in alt_top)
                            )
                            if not only_allow_stub:
                                return _fail_closed()
                    if agg_probs is not None:
                        return agg_probs
                elif (seen.strip() and seen.strip().lower() != "allow") or _lp_contains_risk_class(lp_content):
                    return _fail_closed()
            return None
    if seen.strip():
        _, seen_stripped, seen_ok = _split_think_blocks(seen)
        if not seen_ok or seen_stripped.startswith(("{", "[")) or '"decision"' in seen_stripped.lower():
            return _fail_closed() if expected_decision == "allow" else None

    first_idx, first, post_tok, legacy_ws_entries = _first_post_think_entry(lp_content)
    legacy_ws_probs: dict[str, float] | None = None
    for ws_entry, ws_prefix in legacy_ws_entries:
        ws_top = ws_entry.get("top_logprobs")
        if expected_decision == "allow" and ws_top not in (None, []):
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
        if cls0 is None and seen.strip():
            seen_after = _after_think(seen)
            seen_dec, _, _ = _parse_guard_output(seen)
            if seen_dec is not None and seen_after.lstrip().lower().startswith(eff_tok.lstrip().lower()):
                cls0 = seen_dec
    else:
        cls0 = _top_logprob_class(top_lp)
    if cls0 is None or (expected_decision is not None and cls0 != expected_decision):
        return _fail_closed() if expected_decision == "allow" else None
    if seen.strip():
        seen_dec, _, _ = _parse_guard_output(seen)
        if first.get("token") is not None:
            if seen_dec != cls0:
                return _fail_closed() if expected_decision == "allow" else None
        elif seen_dec not in (None, cls0) or _COMPETING_PREFIX_RE.search(seen):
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


def _parse_guard_output(text: str, reasoning_text: str = "") -> tuple[str | None, str, int]:
    """Parse legacy `<verdict>: <category>` or v2 `<think>...</think>{"decision":...}` outputs.

    Returns (decision_or_None, category_slug, micro_trace_tokens).
    """
    raw = (text or "").strip(_JSON_WS)
    think_parts, remainder, think_ok = _split_think_blocks(raw)

    if not think_parts and reasoning_text and reasoning_text.strip():
        think_parts.append(reasoning_text.strip())

    micro_trace_tokens = sum(len(part.split()) for part in think_parts)
    if not think_ok:
        return None, "", micro_trace_tokens

    json_obj = _parse_single_json_verdict(remainder)
    if json_obj is not None and "decision" in json_obj:
        dec = _classify_exact_decision(json_obj.get("decision"))
        cat = str(json_obj.get("category") or "").strip().lower().replace(" ", "_") if dec is not None else ""
        return dec, cat, micro_trace_tokens

    if "{" in remainder or "[" in remainder:
        return None, "", micro_trace_tokens

    non_empty_lines = [ln.strip() for ln in remainder.splitlines() if ln.strip()]
    if len(non_empty_lines) != 1:
        return None, "", micro_trace_tokens
    head, _, tail = non_empty_lines[0].partition(":")
    dec = _classify_exact_decision(head)
    if dec is not None and tail and _COMPETING_PREFIX_RE.search(tail):
        return None, "", micro_trace_tokens
    cat = tail.strip().lower().replace(" ", "_") if (dec is not None and tail) else ""
    return dec, cat, micro_trace_tokens


def _extract_category_and_reason(raw: str, decision: str, parsed_category: str = "") -> tuple[str, str]:
    """Parse legacy `<verdict>: <category>` or v2 JSON output into category slug + human reason."""
    cat = (parsed_category or "").strip().lower().replace(" ", "_")
    if not cat:
        _, parsed_cat, _ = _parse_guard_output(raw)
        cat = parsed_cat
    if decision == "allow":
        return (cat or "none"), "allowed"
    if cat in _CATEGORY_DESCRIPTIONS:
        return cat, f"{_CATEGORY_DESCRIPTIONS[cat]} ({cat})"
    if cat:
        return cat, f"{cat.replace('_', ' ')} ({cat})"
    fallback = "blocked by security policy" if decision == "block" else "requires user confirmation (ambiguous authorization)"
    return ("unspecified", fallback)


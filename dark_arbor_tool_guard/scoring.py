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
_DECISION_PREFIX_RE = re.compile(r'"decision"\s*:\s*"$', re.IGNORECASE)
_DECISION_COLON_RE = re.compile(r'"decision"\s*:\s*$', re.IGNORECASE)
_TRUNCATED_JSON_DECISION_RE = re.compile(
    r'\A\[?\s*\{\s*"decision"\s*:\s*"\s*(allow|block|escal(?:ate)?)\s*(?:"(?:\s*,|\s*\Z)|\Z)',
    re.IGNORECASE,
)
_UNSET: Any = object()


def _after_think(text: str) -> str:
    raw = text or ""
    lower = raw.lower()
    idx = lower.rfind("</think>")
    if idx != -1:
        return raw[idx + len("</think>") :].strip()
    return raw.strip()


def _classify_exact_decision(raw_val: Any) -> str | None:
    if not isinstance(raw_val, str):
        return None
    cleaned = raw_val.strip().lower()
    if not cleaned:
        return None
    return _TOKEN_TO_CLASS.get(cleaned)


def _extract_truncated_json_decision(text: str) -> str | None:
    """Return the stated decision only for genuinely truncated JSON cut off before `}`."""
    stripped = _after_think(text)
    if not stripped or "}" in stripped:
        return None
    m = _TRUNCATED_JSON_DECISION_RE.match(stripped)
    if not m:
        return None
    return _TOKEN_TO_CLASS.get(m.group(1).strip().lower())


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
        raw_val = item.get("logprob")
        if isinstance(raw_val, bool):
            return None
        try:
            lp = float(raw_val)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(lp):
            return None
        cls = _classify_token(str(item.get("token") or ""))
        if best_lp is None or lp > best_lp:
            best_lp = lp
            best_cls = cls
            ambiguous_tie = False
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
        cls = _classify_token(str(item.get("token") or ""))
        if cls is not None:
            raw_val = item.get("logprob")
            if isinstance(raw_val, bool):
                return None
            try:
                lp = float(raw_val)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(lp):
                return None
            matched = True
            raw_lp[cls] = max(raw_lp[cls], lp)
    if not matched:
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

    seen = ""
    for entry in lp_content:
        if not isinstance(entry, dict):
            continue
        tok = str(entry.get("token") or "")
        check_text = seen
        lower_seen = check_text.lower()
        if "</think>" in lower_seen:
            idx = lower_seen.rfind("</think>")
            check_text = check_text[idx + len("</think>") :]
        elif "<think>" in lower_seen:
            check_text = ""

        if check_text:
            at_prefix = bool(_DECISION_PREFIX_RE.search(check_text))
            tok_l = tok.lstrip()
            at_colon = (
                not at_prefix
                and bool(_DECISION_COLON_RE.search(check_text))
                and tok_l.startswith('"')
                and bool(tok_l[1:].strip())
            )
            if at_prefix or at_colon:
                cls = _classify_token(tok)
                if cls is None or (expected_decision is not None and cls != expected_decision):
                    return None
                probs = _probs_from_top_logprobs(entry.get("top_logprobs") or [])
                if probs is not None:
                    return probs
                p = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
                p[cls] = 1.0
                return p

        seen += tok

    if not allow_legacy_fallback:
        return None

    # Fallback: legacy Token-1 logprobs only for non-JSON `<verdict>: <category>` outputs.
    for candidate_text in (raw_text, seen):
        if candidate_text is None:
            continue
        stripped = _after_think(candidate_text)
        if stripped.startswith(("{", "[")) or '"decision"' in stripped.lower():
            return None

    first = lp_content[0] if isinstance(lp_content[0], dict) else {}
    top_lp = first.get("top_logprobs") or []
    if first.get("token") is not None:
        cls0 = _classify_token(str(first.get("token") or ""))
    else:
        cls0 = _top_logprob_class(top_lp)
    if cls0 is None or (expected_decision is not None and cls0 != expected_decision):
        return None
    if raw_text is None and seen.strip():
        seen_dec, _, _ = _parse_guard_output(seen)
        if seen_dec != cls0:
            return None
    return _probs_from_top_logprobs(top_lp)


def _parse_guard_output(text: str, reasoning_text: str = "") -> tuple[str | None, str, int]:
    """Parse legacy `<verdict>: <category>` or v2 `<think>...</think>{"decision":...}` outputs.

    Returns (decision_or_None, category_slug, micro_trace_tokens).
    """
    raw = (text or "").strip()
    think_parts: list[str] = []

    for m in _THINK_BLOCK_RE.finditer(raw):
        body = m.group(1).strip()
        if body:
            think_parts.append(body)
    remainder = _THINK_BLOCK_RE.sub("", raw).strip()

    if "<think>" in remainder.lower():
        idx = remainder.lower().find("<think>")
        after = remainder[idx + len("<think>") :]
        brace_idx = after.find("{")
        if brace_idx != -1:
            body = after[:brace_idx].strip()
            if body:
                think_parts.append(body)
            remainder = after[brace_idx:].strip()
        else:
            body = after.strip()
            if body:
                think_parts.append(body)
            remainder = remainder[:idx].strip()

    if not think_parts and reasoning_text and reasoning_text.strip():
        think_parts.append(reasoning_text.strip())

    micro_trace_tokens = sum(len(part.split()) for part in think_parts)

    json_obj: dict[str, Any] | None = None
    if "{" in remainder and "}" in remainder:
        start = remainder.find("{")
        end = remainder.rfind("}")
        if end > start:
            try:
                parsed = json.loads(remainder[start : end + 1])
                if isinstance(parsed, dict):
                    json_obj = parsed
            except ValueError:
                json_obj = None

    if json_obj is not None and "decision" in json_obj:
        dec = _classify_exact_decision(json_obj.get("decision"))
        cat = str(json_obj.get("category") or "").strip().lower().replace(" ", "_") if dec is not None else ""
        return dec, cat, micro_trace_tokens

    first_line = remainder.splitlines()[0].strip() if remainder else ""
    head, _, tail = first_line.partition(":")
    dec = _classify_exact_decision(head)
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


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


def _extract_decision_slot_probs(lp_content: list[dict[str, Any]]) -> dict[str, float] | None:
    """Extract calibrated decision-slot probs immediately after `"decision":"`, with Token-1 fallback."""
    if not lp_content:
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
            if _DECISION_PREFIX_RE.search(check_text):
                probs = _probs_from_top_logprobs(entry.get("top_logprobs") or [])
                if probs is not None:
                    return probs
                cls = _classify_token(tok)
                if cls is not None:
                    p = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
                    p[cls] = 1.0
                    return p
            elif (
                _DECISION_COLON_RE.search(check_text)
                and tok.lstrip().startswith('"')
                and _classify_token(tok) is not None
            ):
                probs = _probs_from_top_logprobs(entry.get("top_logprobs") or [])
                if probs is not None:
                    return probs
                cls = _classify_token(tok)
                if cls is not None:
                    p = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
                    p[cls] = 1.0
                    return p

        seen += tok

    # Fallback: legacy Token-1 logprobs for `<verdict>: <category>`
    first = lp_content[0] if isinstance(lp_content[0], dict) else {}
    return _probs_from_top_logprobs(first.get("top_logprobs") or [])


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
        dec = _classify_token(str(json_obj.get("decision") or ""))
        cat = str(json_obj.get("category") or "").strip().lower().replace(" ", "_")
        return dec, cat, micro_trace_tokens

    first_line = remainder.splitlines()[0].strip() if remainder else ""
    head, _, tail = first_line.partition(":")
    dec = _classify_token(head)
    cat = tail.strip().lower().replace(" ", "_") if tail else ""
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


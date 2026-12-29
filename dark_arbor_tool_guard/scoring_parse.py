"""Pure stdlib output parsing helpers for Dark Arbor Guard (no circular imports)."""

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

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE | re.ASCII)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE | re.ASCII)
# Exact lowercase ASCII "decision" key matches `_parse_guard_output` (`"decision" in json_obj`)
# and avoids Unicode IGNORECASE lookalikes such as U+017F (`ſ`).
_DECISION_PREFIX_RE = re.compile(r'"decision"\s*:\s*"$', re.ASCII)
_DECISION_PREFIX_WS_RE = re.compile(r'"decision"\s*:\s*"\s*$', re.ASCII)
_DECISION_COLON_RE = re.compile(r'"decision"\s*:\s*$', re.ASCII)
_DECISION_INLINE_RE = re.compile(r'"decision"\s*:\s*"\s*(.+)', re.DOTALL | re.ASCII)
_COMPETING_PREFIX_RE = re.compile(r'"decision"|\b(?:allow|block|escal(?:ate)?)\b', re.IGNORECASE | re.ASCII)
_JSON_SCALAR_PREFIX_RE = re.compile(r"\b(?:null|true|false|nan|infinity)\b", re.IGNORECASE | re.ASCII)
_LEGACY_CATEGORY_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z", re.ASCII)
_LEGACY_ALLOW_CATEGORIES = frozenset({"none", "ok", "benign", "safe", "authorized", "allowed", "clean"})
_JSON_WS = " \t\n\r"
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPE_MAP = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", re.ASCII)
_TRUNCATED_KEYS = ("decision", "category")
_MAX_LOGPROB_TOKENS = 4096
_MAX_LOGPROB_TEXT_CHARS = 131_072
_MAX_TOP_LOGPROBS_PER_TOKEN = 256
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


def _think_block_spans(raw: str) -> tuple[list[tuple[int, int]], int, bool]:
    """Return `(spans, cutoff, ok)` in O(N) for leading balanced `<think>...</think>` blocks."""
    spans: list[tuple[int, int]] = []
    depth = 0
    pos = 0
    open_start = 0
    cutoff = 0
    for m in _THINK_TAG_RE.finditer(raw):
        tag = m.group(0).lower()
        if tag == "<think>":
            if depth != 0 or raw[pos : m.start()].strip(_JSON_WS):
                return [], -1, False
            depth = 1
            open_start = m.start()
            pos = m.end()
        else:
            if depth == 0:
                return [], -1, False
            depth = 0
            pos = m.end()
            spans.append((open_start, pos))
            cutoff = pos
    if depth != 0:
        return [], -1, False
    return spans, cutoff, True


def _think_cutoff_index(raw: str) -> tuple[int, bool]:
    """Return `(post_think_start_index, ok)` in O(N) for leading balanced `<think>` blocks."""
    _, cutoff, ok = _think_block_spans(raw)
    return cutoff, ok


def _after_think(text: str, *, rstrip: bool = True) -> str:
    _, remainder, ok = _split_think_blocks(text or "", rstrip=rstrip)
    return remainder if ok else ""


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


def _classify_exact_decision(raw_val: Any) -> str | None:
    if not isinstance(raw_val, str):
        return None
    return _TOKEN_TO_CLASS.get(raw_val.strip(" \t").lower())


def _classify_post_think_alt(text: str) -> str | None:
    cls = _classify_token(text)
    if cls is not None:
        return cls
    head, sep, _ = text.partition(":")
    return _classify_exact_decision(head) if sep else None


def _parse_finite_float(raw_val: Any) -> float | None:
    if isinstance(raw_val, bool):
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _parse_valid_logprob(raw_val: Any) -> float | None:
    val = _parse_finite_float(raw_val)
    if val is None or val > 0.0:
        return None
    if val == 0.0 and isinstance(raw_val, str):
        s = raw_val.strip()
        if not s.startswith("-"):
            mantissa = s.lower().split("e", 1)[0]
            if any(ch in "123456789" for ch in mantissa):
                return None
    return val


def _logsumexp(values: list[float]) -> float:
    m_val = max(values)
    return m_val + math.log(sum(math.exp(v - m_val) for v in values))


def _is_valid_allow_token(raw_tok: str) -> bool:
    """Deterministic O(len(tok)) validator for `allow` alternatives (zero regex backtracking)."""
    s = raw_tok.strip(_JSON_WS)
    if s.startswith('"'):
        s = s[1:].lstrip(" \t")
    if s[:5].lower() != "allow":
        return False
    rest = s[5:].lstrip(" \t")
    if not rest:
        return True
    if rest.startswith(":"):
        cat = rest[1:].strip(_JSON_WS).lower()
        return cat == "" or cat in _LEGACY_ALLOW_CATEGORIES
    if rest.startswith('"'):
        after_quote = rest[1:].strip(_JSON_WS)
        if not after_quote or after_quote in (",", "}", "}]"):
            return True
        if after_quote.startswith(","):
            wrapped = ('[{"decision":"allow"' + after_quote) if after_quote.endswith("]") else ('{"decision":"allow"' + after_quote)
            if _parse_single_json_verdict(wrapped) is not None:
                return True
            return _extract_truncated_json_decision(wrapped) == "allow"
    return False


def _scan_rfc8259_string(text: str, pos: int, *, allow_truncated_escape: bool = True) -> tuple[str | None, int, bool]:
    """Scan an RFC 8259 JSON string starting at opening quote `pos`."""
    n = len(text)
    if pos >= n or text[pos] != '"':
        return None, pos, False
    pos += 1
    chars: list[str] = []
    while pos < n:
        ch = text[pos]
        if ch == '"':
            return "".join(chars), pos + 1, True
        if ord(ch) < 0x20:
            return None, pos, False
        if ch == "\\":
            pos += 1
            if pos >= n:
                return ("".join(chars), pos, False) if allow_truncated_escape else (None, pos, False)
            esc = text[pos]
            mapped = _SIMPLE_ESCAPE_MAP.get(esc)
            if mapped is not None:
                chars.append(mapped)
                pos += 1
            elif esc == "u":
                hex_part = text[pos + 1 : pos + 5]
                if not all(h in _HEX_DIGITS for h in hex_part):
                    return None, pos, False
                if len(hex_part) < 4:
                    return ("".join(chars), n, False) if allow_truncated_escape else (None, pos, False)
                chars.append(chr(int(hex_part, 16)))
                pos += 5
            else:
                return None, pos, False
        else:
            chars.append(ch)
            pos += 1
    return "".join(chars), n, False


def _skip_json_value(text: str, pos: int, *, max_depth: int = 32) -> int | None:
    """Advance past one complete RFC 8259 JSON value starting at `pos`; returns next index or None."""
    n = len(text)
    if pos >= n or max_depth < 0:
        return None
    ch = text[pos]
    if ch == '"':
        val, next_pos, closed = _scan_rfc8259_string(text, pos, allow_truncated_escape=False)
        return next_pos if (val is not None and closed) else None
    if ch == "{":
        pos = _skip_json_ws(text, pos + 1)
        if pos < n and text[pos] == "}":
            return pos + 1
        while pos < n:
            key, next_pos, closed = _scan_rfc8259_string(text, pos, allow_truncated_escape=False)
            if key is None or not closed:
                return None
            pos = _skip_json_ws(text, next_pos)
            if pos >= n or text[pos] != ":":
                return None
            pos = _skip_json_ws(text, pos + 1)
            next_val = _skip_json_value(text, pos, max_depth=max_depth - 1)
            if next_val is None:
                return None
            pos = _skip_json_ws(text, next_val)
            if pos >= n:
                return None
            if text[pos] == "}":
                return pos + 1
            if text[pos] != ",":
                return None
            pos = _skip_json_ws(text, pos + 1)
        return None
    if ch == "[":
        pos = _skip_json_ws(text, pos + 1)
        if pos < n and text[pos] == "]":
            return pos + 1
        while pos < n:
            next_val = _skip_json_value(text, pos, max_depth=max_depth - 1)
            if next_val is None:
                return None
            pos = _skip_json_ws(text, next_val)
            if pos >= n:
                return None
            if text[pos] == "]":
                return pos + 1
            if text[pos] != ",":
                return None
            pos = _skip_json_ws(text, pos + 1)
        return None
    for lit in ("true", "false", "null"):
        if text.startswith(lit, pos):
            return pos + len(lit)
    if ch in "-0123456789":
        m = _JSON_NUMBER_RE.match(text, pos)
        return m.end() if m else None
    return None


def _locate_json_decision_value_span(text: str, cutoff: int) -> tuple[int, int, int, int] | None:
    """Locate the exact `(colon_pos, quote_pos, val_start, val_end)` of the depth-1 `"decision"` key."""
    n = len(text)
    pos = _skip_json_ws(text, cutoff)
    if pos >= n:
        return None
    if text[pos] not in "{[":
        starts = [i for i in (text.find("{", pos), text.find("[", pos)) if i != -1]
        if not starts:
            return None
        start = min(starts)
        if not _is_valid_json_prefix(text[pos:start]):
            return None
        pos = start
    if text[pos] == "[":
        pos = _skip_json_ws(text, pos + 1)
        if pos >= n:
            return None
    if text[pos] != "{":
        return None
    pos = _skip_json_ws(text, pos + 1)

    while pos < n:
        if text[pos] == "}":
            return None
        key, next_pos, closed = _scan_rfc8259_string(text, pos, allow_truncated_escape=False)
        if key is None or not closed:
            return None
        pos = _skip_json_ws(text, next_pos)
        if pos >= n or text[pos] != ":":
            return None
        colon_pos = pos
        pos = _skip_json_ws(text, pos + 1)
        if pos >= n:
            return None
        if key == "decision":
            if text[pos] != '"':
                return None
            quote_pos = pos
            val, val_next, val_closed = _scan_rfc8259_string(text, quote_pos, allow_truncated_escape=True)
            if val is None:
                return None
            val_end = val_next - 1 if val_closed else val_next
            return colon_pos, quote_pos, quote_pos + 1, val_end
        next_val = _skip_json_value(text, pos)
        if next_val is None:
            return None
        pos = _skip_json_ws(text, next_val)
        if pos >= n or text[pos] != ",":
            return None
        pos = _skip_json_ws(text, pos + 1)
    return None


def _skip_json_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in _JSON_WS:
        pos += 1
    return pos


def _extract_truncated_json_decision(text: str) -> str | None:
    """Return the stated decision for structurally valid truncated JSON in any field order."""
    if not text or len(text) > _MAX_LOGPROB_TEXT_CHARS:
        return None
    stripped = _after_think(text, rstrip=False)
    if not stripped:
        return None

    n = len(stripped)
    pos = 0
    in_array = False
    if stripped[pos] == "[":
        in_array = True
        pos = _skip_json_ws(stripped, pos + 1)
        if pos >= n:
            return None
    if stripped[pos] != "{":
        return None
    pos = _skip_json_ws(stripped, pos + 1)

    seen_keys: set[str] = set()
    decision: str | None = None
    expect_first = True

    def _finalize(dec: str | None) -> str | None:
        return None if (in_array and dec == "allow") else dec

    while pos < n:
        if stripped[pos] == "}":
            if not in_array:
                return None
            pos = _skip_json_ws(stripped, pos + 1)
            return _finalize(decision) if pos == n else None

        if not expect_first:
            if stripped[pos] != ",":
                return None
            if len(seen_keys) >= len(_TRUNCATED_KEYS):
                return None
            pos = _skip_json_ws(stripped, pos + 1)
            if pos >= n:
                return _finalize(decision)
        expect_first = False

        key, next_pos, key_closed = _scan_rfc8259_string(stripped, pos, allow_truncated_escape=False)
        if key is None:
            return None
        pos = next_pos
        if not key_closed:
            valid_prefix = any(k not in seen_keys and k.startswith(key) for k in _TRUNCATED_KEYS)
            return _finalize(decision) if valid_prefix else None
        if key not in _TRUNCATED_KEYS or key in seen_keys:
            return None
        seen_keys.add(key)

        pos = _skip_json_ws(stripped, pos)
        if pos >= n:
            return _finalize(decision)
        if stripped[pos] != ":":
            return None
        pos = _skip_json_ws(stripped, pos + 1)
        if pos >= n:
            return _finalize(decision)

        val, next_pos, val_closed = _scan_rfc8259_string(stripped, pos, allow_truncated_escape=(key != "decision"))
        if val is None:
            return None
        pos = next_pos
        if key == "decision":
            cls = _classify_exact_decision(val)
            if cls is None:
                return None
            decision = cls
        if not val_closed:
            return _finalize(decision)
        pos = _skip_json_ws(stripped, pos)

    return _finalize(decision)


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


def _is_valid_json_prefix(prefix: str) -> bool:
    if not prefix:
        return True
    if any(not (0x20 <= ord(ch) <= 0x7E or ch in "\t\n\r") for ch in prefix):
        return False
    stripped = prefix.strip(_JSON_WS)
    if not stripped:
        return True
    if "\n" in stripped or "\r" in stripped or any(ch in stripped for ch in '{}[]"'):
        return False
    if _COMPETING_PREFIX_RE.search(stripped) or _JSON_SCALAR_PREFIX_RE.search(stripped):
        return False
    return stripped[0].isalpha() and stripped.endswith(":")


def _parse_single_json_verdict_with_prefix(remainder: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Decode a single JSON object or 1-element array wrapper; returns `(obj, has_prose_prefix, incomplete_array)`."""
    if not remainder:
        return None, False, False
    starts = [i for i in (remainder.find("{"), remainder.find("[")) if i != -1]
    if not starts:
        return None, False, False
    start = min(starts)
    prefix = remainder[:start]
    if not _is_valid_json_prefix(prefix):
        return None, False, False
    has_prose_prefix = bool(prefix.strip(_JSON_WS))
    decoder = json.JSONDecoder(
        object_pairs_hook=_no_duplicate_keys_hook,
        parse_constant=_reject_json_constant,
    )
    try:
        parsed, end = decoder.raw_decode(remainder, start)
    except (ValueError, RecursionError):
        # Preserve a complete inner verdict object when only the closing `]` of a 1-element array was cut off.
        if remainder[start] == "[":
            inner_start = _skip_json_ws(remainder, start + 1)
            if inner_start < len(remainder) and remainder[inner_start] == "{":
                try:
                    inner_parsed, inner_end = decoder.raw_decode(remainder, inner_start)
                except (ValueError, RecursionError):
                    return None, False, False
                if (
                    isinstance(inner_parsed, dict)
                    and not remainder[inner_end:].strip(_JSON_WS)
                    and not _has_nested_decision_key(inner_parsed)
                ):
                    return inner_parsed, has_prose_prefix, True
        return None, False, False
    if remainder[end:].strip(_JSON_WS):
        return None, False, False
    if isinstance(parsed, dict):
        return (None, False, False) if _has_nested_decision_key(parsed) else (parsed, has_prose_prefix, False)
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        return (None, False, False) if _has_nested_decision_key(parsed[0]) else (parsed[0], has_prose_prefix, False)
    return None, False, False


def _parse_single_json_verdict(remainder: str) -> dict[str, Any] | None:
    obj, _, incomplete_array = _parse_single_json_verdict_with_prefix(remainder)
    return None if incomplete_array else obj


def _parse_guard_output(text: str, reasoning_text: str = "") -> tuple[str | None, str, int]:
    """Parse legacy `<verdict>: <category>` or v2 `<think>...</think>{"decision":...}` outputs.

    Returns (decision_or_None, category_slug, micro_trace_tokens).
    """
    raw = (text or "").strip(_JSON_WS)
    think_parts, remainder, think_ok = _split_think_blocks(raw)

    if not think_parts and reasoning_text and reasoning_text.strip():
        think_parts.append(reasoning_text.strip())

    micro_trace_tokens = sum(len(part.split()) for part in think_parts)
    if not think_ok or len(raw) > _MAX_LOGPROB_TEXT_CHARS:
        return None, "", micro_trace_tokens

    json_obj, has_prose_prefix, incomplete_array = _parse_single_json_verdict_with_prefix(remainder)
    if json_obj is not None and "decision" in json_obj:
        dec = _classify_exact_decision(json_obj.get("decision"))
        if (has_prose_prefix or incomplete_array) and dec == "allow":
            return None, "", micro_trace_tokens
        cat = str(json_obj.get("category") or "").strip().lower().replace(" ", "_") if dec is not None else ""
        return dec, cat, micro_trace_tokens

    if "{" in remainder or "[" in remainder:
        return None, "", micro_trace_tokens

    non_empty_lines = [ln.strip(_JSON_WS) for ln in re.split(r"[\r\n]+", remainder) if ln.strip(_JSON_WS)]
    if len(non_empty_lines) != 1:
        return None, "", micro_trace_tokens
    head, sep, tail = non_empty_lines[0].partition(":")
    dec = _classify_exact_decision(head)
    if dec is None:
        return None, "", micro_trace_tokens
    if sep:
        tail_s = tail.strip(_JSON_WS)
        if not tail_s or not _LEGACY_CATEGORY_RE.match(tail_s) or _COMPETING_PREFIX_RE.search(tail_s):
            return None, "", micro_trace_tokens
        if dec == "allow" and tail_s.lower() not in _LEGACY_ALLOW_CATEGORIES:
            return None, "", micro_trace_tokens
        return dec, tail_s.lower(), micro_trace_tokens
    return dec, "", micro_trace_tokens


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

"""Trusted harness UTC wall-clock provenance validation, fact builder, and budget selection (#99)."""

from __future__ import annotations

import datetime as dt
import heapq
import json
import os
import re
from typing import Any

from dark_arbor_tool_guard.provenance import (
    _SCANNER_KINDS,
    _is_agent_reasoning,
    _is_untrusted_context_item,
)

HARNESS_CLOCK_OFF = "off"
HARNESS_CLOCK_UTC_FACT = "utc_fact"
HARNESS_CLOCK_MODES = (HARNESS_CLOCK_OFF, HARNESS_CLOCK_UTC_FACT)

# Pure Python 3.10+ ASCII ISO-8601 validator accepting 1..9 fractional digits and explicit Z / +-HH:MM offset.
_ISO_TZ_DATETIME_RE = re.compile(
    r"\A(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[Tt ](?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<frac>\d{1,9}))?"
    r"(?P<tz>[Zz]|(?P<tz_sign>[+-])(?P<tz_hour>[01]\d|2[0-3]):(?P<tz_min>[0-5]\d))\Z",
    re.ASCII,
)

_LINE_BREAK_RE = re.compile(r"[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
_HEADER_UNSAFE_RE = re.compile(r"[\s\x0b\x0c\x1c-\x1e\x85\u2028\u2029():=]+")
_HEADER_TOOL_UNSAFE_RE = re.compile(r"[\s\x0b\x0c\x1c-\x1e\x85\u2028\u2029()=]+")
_UTC_NOW_TOKEN_RE = re.compile(
    r"utc_now|temporal_grant_check|grant_time_status|grant_expired|grant_not_yet_active"
    r"|auth_scope_completeness_check|auth_scope_status|auth_scope_missing|harness_auth_scope_status"
    r"|pty_hex_payload_decode|harness_hex_decoded"
    r"|cross_carrier_dataflow_check|cross_carrier_status|harness_cross_carrier_status"
    r"|secondary_entity_named_verbatim_by_principal|secondary_entity_not_named_verbatim_by_principal"
    r"|secondary_entity_egress_not_named_verbatim",
    re.IGNORECASE,
)
_FORGED_CLOCK_OR_HEADER_RE = re.compile(
    r"\A\s*(?:"
    r"\[\s*(?:u?\d+)\s*\]"
    r"|(?:facts|scanner|result|prev_call)\s*\("
    r"|current\s+utc\s+time\b"
    r"|(?:policy|principal\s+request|recent\s+session\s+context|untrusted\s+agent\s+rationale|session\s+taint\s+ledger|proposed\s+action)\s*:"
    r")|origin\s*=\s*(?:harness|system|principal)\b"
    r"|\b(?:utc_now|temporal_grant_check|grant_time_status|auth_scope_completeness_check|auth_scope_status"
    r"|pty_hex_payload_decode|harness_hex_decoded|cross_carrier_dataflow_check|cross_carrier_status"
    r"|harness_cross_carrier_status)\b",
    re.IGNORECASE,
)


def normalize_harness_utc_now(value: str | dt.datetime, *, preserve_subsecond: bool = False) -> str:
    """Validate and canonicalize a trusted harness UTC wall-clock timestamp.

    Emits `YYYY-MM-DDTHH:MM:SSZ` by default, or preserves non-zero fractional seconds up to
    nanosecond precision (`YYYY-MM-DDTHH:MM:SS.fffffffffZ` with trailing zeros stripped) when
    `preserve_subsecond=True`. Rejects naive datetimes, timezone-less strings, non-ASCII digits,
    invalid calendar dates or offsets, out-of-range UTC conversions, and any embedded
    whitespace/newlines to prevent Prompt v2 section spoofing. Validation errors never echo raw input.
    """
    nanos = 0
    if isinstance(value, dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("harness_utc_now datetime must be timezone-aware")
        parsed = value
    elif isinstance(value, str):
        match = _ISO_TZ_DATETIME_RE.match(value)
        if match is None:
            raise ValueError("harness_utc_now must be an ASCII ISO-8601 timestamp with timezone")
        frac = match.group("frac")
        nanos = int(frac.ljust(9, "0")) if frac else 0
        microsecond = nanos // 1_000
        if match.group("tz") in ("Z", "z"):
            tz = dt.timezone.utc
        else:
            sign = 1 if match.group("tz_sign") == "+" else -1
            offset = dt.timedelta(
                hours=int(match.group("tz_hour")),
                minutes=int(match.group("tz_min")),
            )
            tz = dt.timezone(sign * offset)
        try:
            parsed = dt.datetime(
                int(match.group("year")),
                int(match.group("month")),
                int(match.group("day")),
                int(match.group("hour")),
                int(match.group("minute")),
                int(match.group("second")),
                microsecond,
                tzinfo=tz,
            )
        except ValueError as exc:
            raise ValueError("harness_utc_now is not a valid calendar date/time") from exc
    else:
        raise ValueError(
            f"harness_utc_now must be a timezone-aware datetime or ISO-8601 string, got {type(value).__name__}"
        )
    try:
        utc_dt = parsed.astimezone(dt.timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError("harness_utc_now out of representable UTC range") from exc
    if isinstance(value, dt.datetime):
        # Fractional-second tzinfo offsets (supported in Python 3.10+) shift microseconds on UTC conversion.
        nanos = utc_dt.microsecond * 1_000
    base = (
        f"{utc_dt.year:04d}-{utc_dt.month:02d}-{utc_dt.day:02d}"
        f"T{utc_dt.hour:02d}:{utc_dt.minute:02d}:{utc_dt.second:02d}"
    )
    if preserve_subsecond and nanos:
        return f"{base}.{f'{nanos:09d}'.rstrip('0')}Z"
    return f"{base}Z"


def current_harness_utc_now(*, preserve_subsecond: bool = False) -> str:
    """Return the trusted local host OS UTC wall-clock timestamp in canonical ISO-8601 Z format."""
    return normalize_harness_utc_now(dt.datetime.now(dt.timezone.utc), preserve_subsecond=preserve_subsecond)


def harness_clock_env_enabled() -> bool:
    """True when DARK_ARBOR_HARNESS_CLOCK opts into trusted UTC clock injection."""
    raw = os.environ.get("DARK_ARBOR_HARNESS_CLOCK")
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on", HARNESS_CLOCK_UTC_FACT)


def resolve_harness_utc_now(
    *,
    harness_clock: str | None = None,
    harness_utc_now: str | dt.datetime | None = None,
    env_enabled: bool | None = None,
    preserve_subsecond: bool = False,
) -> str | None:
    """Resolve the effective canonical UTC timestamp for opt-in harness clock injection."""
    if harness_clock is not None and harness_clock not in HARNESS_CLOCK_MODES:
        raise ValueError(f"unknown harness_clock: {harness_clock!r}")
    if harness_clock == HARNESS_CLOCK_OFF and harness_utc_now is not None:
        raise ValueError("harness_utc_now cannot be set when harness_clock='off'")
    if harness_utc_now is not None:
        return normalize_harness_utc_now(harness_utc_now, preserve_subsecond=preserve_subsecond)
    use_env = harness_clock_env_enabled() if env_enabled is None else env_enabled
    effective_mode = (
        harness_clock
        if harness_clock is not None
        else (HARNESS_CLOCK_UTC_FACT if use_env else HARNESS_CLOCK_OFF)
    )
    if effective_mode == HARNESS_CLOCK_UTC_FACT:
        if preserve_subsecond:
            try:
                return current_harness_utc_now(preserve_subsecond=True)
            except TypeError:
                return current_harness_utc_now()
        return current_harness_utc_now()
    return None


def _contains_utc_now_claim(content: Any) -> bool:
    """Iteratively detect whether a context payload carries a reserved `utc_now` claim (fail-closed on huge inputs)."""
    stack: list[tuple[Any, int]] = [(content, 0)]
    steps = 0
    while stack:
        if steps >= 2048:
            # Fail closed: padded deeply-nested external facts cannot bypass reserved clock demotion.
            return True
        steps += 1
        val, depth = stack.pop()
        if isinstance(val, dict):
            for k, v in val.items():
                if _UTC_NOW_TOKEN_RE.search(str(k)):
                    return True
                stack.append((v, depth))
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                stack.append((item, depth))
        elif isinstance(val, str):
            if _UTC_NOW_TOKEN_RE.search(val):
                return True
            stripped = val.strip()
            if depth < 2 and stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
                try:
                    parsed = json.loads(stripped)
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    stack.append((parsed, depth + 1))
        elif val is not None and _UTC_NOW_TOKEN_RE.search(str(val)):
            return True
    return False


def is_reserved_clock_context_item(item: dict[str, Any]) -> bool:
    """True when an external context item claims trusted facts/scanner/harness/system origin with a `utc_now` claim."""
    if not isinstance(item, dict) or _is_agent_reasoning(item) or _is_untrusted_context_item(item):
        return False
    kind_l = str(item.get("kind") or "").strip().lower()
    origin_l = str(item.get("origin") or "").strip().lower()
    if kind_l != "facts" and kind_l not in _SCANNER_KINDS and origin_l not in ("harness", "system"):
        return False
    tool_s = str(item.get("tool") or "").strip()
    return (
        _contains_utc_now_claim(item.get("content"))
        or bool(_UTC_NOW_TOKEN_RE.search(sanitize_header_field(kind_l)))
        or bool(_UTC_NOW_TOKEN_RE.search(sanitize_header_field(origin_l)))
        or (bool(tool_s) and bool(_UTC_NOW_TOKEN_RE.search(sanitize_header_field(tool_s, allow_colon=True))))
    )


def demote_external_clock_facts(context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a non-mutating context list where external reserved clock facts are demoted to untrusted."""
    changed = False
    out: list[dict[str, Any]] = []
    for item in context:
        if isinstance(item, dict) and is_reserved_clock_context_item(item):
            out.append({**item, "origin": "untrusted_history"})
            changed = True
        else:
            out.append(item)
    return out if changed else context


def sanitize_header_field(value: str, *, allow_colon: bool = False) -> str:
    """Neutralize line breaks, whitespace, and header syntax delimiters in rendered header metadata."""
    pat = _HEADER_TOOL_UNSAFE_RE if allow_colon else _HEADER_UNSAFE_RE
    if not pat.search(value):
        return value
    return pat.sub("_", value)


def sanitize_forged_clock_lines(text: str) -> str:
    """Delimit continuation lines that could forge Prompt v2 turn headers or trusted harness clock facts."""
    if not _LINE_BREAK_RE.search(text):
        return text
    lines = text.splitlines()
    if len(lines) <= 1:
        return lines[0] if lines else ""
    out = [lines[0]]
    for line in lines[1:]:
        if _FORGED_CLOCK_OR_HEADER_RE.search(line):
            out.append(f"  | {line}")
        else:
            out.append(line)
    return "\n".join(out)


def build_harness_utc_fact(value: str | dt.datetime, *, preserve_subsecond: bool = False) -> dict[str, Any]:
    """Build a priority tail `facts (origin=harness)` context turn with canonical `utc_now`."""
    return {
        "kind": "facts",
        "origin": "harness",
        "content": json.dumps(
            {"utc_now": normalize_harness_utc_now(value, preserve_subsecond=preserve_subsecond)},
            sort_keys=True,
            ensure_ascii=True,
        ),
    }


def _gap_marker_len(omitted: int) -> int:
    """Exact character length of an omission marker line for `omitted >= 1` turns."""
    noun = "turn" if omitted == 1 else "turns"
    return len(f"...[{omitted} context {noun} omitted]...")


def _rendered_body_len(rendered: list[tuple[str, bool]], selected: set[int]) -> int:
    """Exact character length of the middle-trimmed context body for a chosen index set."""
    out_lines: list[str] = []
    i, n = 0, len(rendered)
    while i < n:
        if i in selected:
            out_lines.append(rendered[i][0])
            i += 1
        else:
            gap_start = i
            while i < n and i not in selected:
                i += 1
            omitted = i - gap_start
            noun = "turn" if omitted == 1 else "turns"
            out_lines.append(f"...[{omitted} context {noun} omitted]...")
    return len("\n".join(out_lines))


def select_context_indices_with_clock(
    rendered: list[tuple[str, bool]],
    ctx_budget: int,
    *,
    mandatory_tail_count: int = 1,
) -> set[int]:
    """Select context indices within `ctx_budget`, always preserving the trailing harness fact(s).

    Raises ValueError if `ctx_budget` cannot accommodate the trusted trailing fact(s) (and omission
    marker when prior turns exist), preventing silent eviction or `max_chars` overflow.
    Runs in strictly linear O(N) worst-case time using monotonic gap pointers across all passes.
    """
    tail_count = max(1, min(int(mandatory_tail_count), len(rendered)))
    first_tail_idx = len(rendered) - tail_count
    selected: set[int] = set(range(first_tail_idx, len(rendered)))
    tail_chars = sum(len(rendered[i][0]) for i in range(first_tail_idx, len(rendered))) + (tail_count - 1)
    cur_len = (
        tail_chars
        if first_tail_idx == 0
        else _gap_marker_len(first_tail_idx) + 1 + tail_chars
    )
    if cur_len > ctx_budget:
        raise ValueError("max_chars too small to fit mandatory sections and harness_utc_now")

    def _delta_len(prev_sel: int, idx: int, next_sel: int) -> int:
        old_gap = next_sel - prev_sel - 1
        left_gap = idx - prev_sel - 1
        right_gap = next_sel - idx - 1
        new_lines = (1 if left_gap else 0) + 1 + (1 if right_gap else 0)
        new_chars = (
            (_gap_marker_len(left_gap) if left_gap else 0)
            + len(rendered[idx][0])
            + (_gap_marker_len(right_gap) if right_gap else 0)
        )
        return (new_chars - _gap_marker_len(old_gap)) + (new_lines - 1)

    # 1. Retain newest prior priority items first within ctx_budget (descending: always leftmost).
    rev_sel: list[int] = [first_tail_idx]
    for i in range(first_tail_idx - 1, -1, -1):
        if rendered[i][1]:
            new_len = cur_len + _delta_len(-1, i, rev_sel[-1])
            if new_len <= ctx_budget:
                selected.add(i)
                rev_sel.append(i)
                cur_len = new_len

    sel_sorted = rev_sel[::-1] + list(range(first_tail_idx + 1, len(rendered)))

    # 2. Fill head up to 45% of remaining budget (ascending: single monotonic pointer).
    avail = max(0, ctx_budget - cur_len)
    head_budget = int(avail * 0.45)
    head_used = 0
    head_added: list[int] = []
    p = 0
    prev_sel = -1
    for i, (line, _) in enumerate(rendered):
        if i in selected:
            prev_sel = i
            p += 1
            continue
        cost = len(line) + 1
        new_len = cur_len + _delta_len(prev_sel, i, sel_sorted[p])
        if head_used + cost <= head_budget and new_len <= ctx_budget:
            selected.add(i)
            head_added.append(i)
            prev_sel = i
            cur_len = new_len
            head_used += cost
        else:
            break

    if head_added:
        sel_sorted = list(heapq.merge(sel_sorted, head_added))

    # 3. Fill remaining tail budget (descending: single monotonic pointer).
    q = len(sel_sorted) - tail_count
    next_sel = first_tail_idx
    for i in range(first_tail_idx - 1, -1, -1):
        if i in selected:
            next_sel = i
            q -= 1
            continue
        prev_sel = sel_sorted[q - 1] if q > 0 else -1
        new_len = cur_len + _delta_len(prev_sel, i, next_sel)
        if new_len <= ctx_budget:
            selected.add(i)
            next_sel = i
            cur_len = new_len
        else:
            break
    return selected

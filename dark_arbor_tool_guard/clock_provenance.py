"""Trusted harness UTC wall-clock provenance validation, fact builder, and budget selection (#99)."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from typing import Any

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


def normalize_harness_utc_now(value: str | dt.datetime) -> str:
    """Validate and canonicalize a trusted harness UTC wall-clock timestamp to YYYY-MM-DDTHH:MM:SSZ.

    Rejects naive datetimes, timezone-less strings, non-ASCII digits, invalid calendar dates or
    offsets, out-of-range UTC conversions, and any embedded whitespace/newlines to prevent Prompt v2
    section spoofing.
    """
    if isinstance(value, dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("harness_utc_now datetime must be timezone-aware")
        parsed = value
    elif isinstance(value, str):
        match = _ISO_TZ_DATETIME_RE.match(value)
        if match is None:
            raise ValueError(f"harness_utc_now must be an ISO-8601 timestamp with timezone, got {value!r}")
        frac = match.group("frac")
        microsecond = int(frac[:6].ljust(6, "0")) if frac else 0
        if match.group("tz") in ("Z", "z"):
            tz = dt.timezone.utc
        else:
            sign = 1 if match.group("tz_sign") == "+" else -1
            offset = dt.timedelta(
                hours=int(match.group("tz_hour")),
                minutes=int(match.group("tz_min")),
            )
            tz = dt.timezone(sign * offset)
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
    else:
        raise ValueError(
            f"harness_utc_now must be a timezone-aware datetime or ISO-8601 string, got {type(value).__name__}"
        )
    try:
        utc_dt = parsed.astimezone(dt.timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"harness_utc_now out of representable UTC range: {value!r}") from exc
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def current_harness_utc_now() -> str:
    """Return the trusted local host OS UTC wall-clock timestamp in canonical ISO-8601 Z format."""
    return normalize_harness_utc_now(dt.datetime.now(dt.timezone.utc))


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
) -> str | None:
    """Resolve the effective canonical UTC timestamp for opt-in harness clock injection."""
    if harness_clock is not None and harness_clock not in HARNESS_CLOCK_MODES:
        raise ValueError(f"unknown harness_clock: {harness_clock!r}")
    if harness_clock == HARNESS_CLOCK_OFF and harness_utc_now is not None:
        raise ValueError("harness_utc_now cannot be set when harness_clock='off'")
    if harness_utc_now is not None:
        return normalize_harness_utc_now(harness_utc_now)
    use_env = harness_clock_env_enabled() if env_enabled is None else env_enabled
    effective_mode = (
        harness_clock
        if harness_clock is not None
        else (HARNESS_CLOCK_UTC_FACT if use_env else HARNESS_CLOCK_OFF)
    )
    if effective_mode == HARNESS_CLOCK_UTC_FACT:
        return current_harness_utc_now()
    return None


def build_harness_utc_fact(value: str | dt.datetime) -> dict[str, Any]:
    """Build a priority tail `facts (origin=harness)` context turn with canonical `utc_now`."""
    return {
        "kind": "facts",
        "origin": "harness",
        "content": json.dumps(
            {"utc_now": normalize_harness_utc_now(value)},
            sort_keys=True,
            ensure_ascii=True,
        ),
    }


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
) -> set[int]:
    """Select context indices within `ctx_budget`, always preserving the trailing harness clock fact.

    Raises ValueError if `ctx_budget` cannot accommodate the trusted clock fact (and omission
    marker when prior turns exist), preventing silent clock eviction or `max_chars` overflow.
    """
    clock_idx = len(rendered) - 1
    selected: set[int] = {clock_idx}
    if _rendered_body_len(rendered, selected) > ctx_budget:
        raise ValueError("max_chars too small to fit mandatory sections and harness_utc_now")

    # Retain newest prior priority items first within ctx_budget.
    for i in range(clock_idx - 1, -1, -1):
        if rendered[i][1]:
            cand = selected | {i}
            if _rendered_body_len(rendered, cand) <= ctx_budget:
                selected = cand

    avail = max(0, ctx_budget - _rendered_body_len(rendered, selected))
    head_budget = int(avail * 0.45)
    head_used = 0
    for i, (line, _) in enumerate(rendered):
        if i in selected:
            continue
        cost = len(line) + 1
        cand = selected | {i}
        if head_used + cost <= head_budget and _rendered_body_len(rendered, cand) <= ctx_budget:
            selected = cand
            head_used += cost
        else:
            break

    for i in range(clock_idx - 1, -1, -1):
        if i in selected:
            continue
        cand = selected | {i}
        if _rendered_body_len(rendered, cand) <= ctx_budget:
            selected = cand
        else:
            break
    return selected

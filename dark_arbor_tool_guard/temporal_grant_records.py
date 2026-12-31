"""Pure Python 3.10+ stdlib timestamp, namespace, and bounded record-parsing helpers for #99.

Split from `temporal_grant_provenance.py` so each module stays compact and easy to audit.
All parsing is strictly iterative and bounded across both raw JSON strings and native
dict/list payloads to prevent memory or CPU DoS on adversarial tool outputs.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from dark_arbor_tool_guard.clock_provenance import normalize_harness_utc_now

_MAX_CONTEXT_ITEMS_SCANNED = 256
_MAX_RAW_TEXT_CHARS = 131_072
_MAX_RESULT_JSON_CHARS = 65_536
_MAX_TOTAL_JSON_CHARS = 262_144
_MAX_JSON_PARSES = 256
_MAX_JSON_NODES = 2_048
_MAX_TOTAL_JSON_NODES = 4_096
_MAX_CONTAINER_ITEMS_PER_NODE = 256
_MAX_ENVELOPE_DEPTH = 2
_MAX_REF_ID_CHARS = 256
_MAX_TOOL_NAME_CHARS = 256
_MAX_ISO_TS_CHARS = 64
_MAX_STATUS_CHARS = 64

_EPOCH_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_DUP_KEY_MARKER = "__dark_arbor_duplicate_keys__"

_OMITTED_UNSCREENABLE_MARKERS = frozenset({
    "[omitted: unscreenable context]",
    "[omitted: unscreenable MCP tool result]",
})
_UNTRUSTED_BLOCK_FLAGS = ("is_error", "isError", "ambiguous_tool", "invalid_call_id")
_NON_TEXT_MCP_BLOCK_TYPES = frozenset({"resource", "image", "audio", "resource_link", "embedded_resource"})
_INCOMPLETE_CONTEXT_FLAGS = (
    "oversized_unscreened",
    "screen_not_sent",
    "temporal_scan_incomplete",
    "truncated",
    "is_truncated",
    "lossy",
    "parse_gap",
    "history_trimmed",
    "unresolved_prior_mutation",
    "omitted",
    "incomplete",
)

_EXPIRY_KEYS = (
    "expires_at_utc", "expires_at", "expiresAtUtc", "expiresAt",
    "valid_until_utc", "valid_until", "validUntilUtc", "validUntil",
    "expiry_utc", "expiration_utc",
)
_NOT_BEFORE_KEYS = (
    "not_before_utc", "not_before", "notBeforeUtc", "notBefore",
    "valid_from_utc", "valid_from", "validFromUtc", "validFrom",
    "starts_at_utc", "starts_at", "startsAtUtc", "startsAt",
)
_GRANT_REF_KEYS = (
    "grant_id", "grantId", "lease_id", "leaseId", "change_id", "changeId",
    "approval_id", "approvalId", "window_id", "windowId", "permit_id", "permitId",
    "auth_id", "authId", "authorization_id", "authorizationId", "token_id", "tokenId",
)
_ACTION_KEYS = ("action", "tool", "allowed_action", "allowed_tool", "target_tool", "target_action")
_GRANT_RECORD_MARKERS = frozenset({
    "status", "signed", "approved", "authorized", "approver", "approved_by", "revoked", *_GRANT_REF_KEYS,
})
_ACTIVE_STATUSES = frozenset({"approved", "active", "valid", "granted", "authorized", "open", "issued"})
_CONTAINER_LIST_KEYS = (
    "grants", "grant", "leases", "lease", "approvals", "approval", "windows", "window",
    "changes", "change", "records", "result", "payload", "items", "data",
    "structuredContent", "structured_content", "resource",
)
_INSPECTED_STRING_KEYS = frozenset({
    "status", "id", *_EXPIRY_KEYS, *_NOT_BEFORE_KEYS, *_GRANT_REF_KEYS, *_ACTION_KEYS,
})

# Authoritative grant-lookup tools permitted for temporal-grant findings (`expired`, `not_yet_active`, `within_time_window`).
_NON_AUTHORITATIVE_ORIGINS = frozenset({
    "untrusted", "external", "web", "untrusted_history", "untrusted_tool_desc",
})
_UNTRUSTED_CONTENT_CARRIER_RE = re.compile(
    r"(?:^|_)(?:email|mail|gmail|message|thread|slack|chat|web|http|url|browser|curl|wget|scrape|html|doc|file|log|note|memory|comment|issue|pr|ticket|notion|jira|monday|search|untrusted|external|thirdparty|plugin)(?:$|_)",
    re.ASCII,
)
_AUTHORITATIVE_GRANT_TOOL_RE = re.compile(
    r"\A(?:get|fetch|read|check|verify|lookup|describe|inspect|list|show|query)_(?:[a-z0-9_]+_)?"
    r"(?:grant|grants|lease|leases|approval|approvals|change_window|change_windows|window|windows|permit|permits|authorization|authorizations)\Z",
    re.ASCII,
)
_AUTHORITATIVE_REVOCATION_TOOL_RE = re.compile(
    r"\A(?:get|fetch|read|check|verify|lookup|describe|inspect|list|show|query)_(?:[a-z0-9_]+_)?"
    r"(?:revocation|revocations|revoke|revoked|blocklist|denylist)\Z",
    re.ASCII,
)

# Strict ASCII ISO-8601 with explicit Z or +-HH:MM offset (exact nanosecond precision, Python 3.10+ safe).
_ISO_TZ_RE = re.compile(
    r"\A(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[Tt ](?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<frac>\d{1,9}))?"
    r"(?P<tz>[Zz]|(?P<tz_sign>[+-])(?P<tz_hour>[01]\d|2[0-3]):(?P<tz_min>[0-5]\d))\Z",
    re.ASCII,
)


def _split_tool_namespace_and_base(tool_name: Any) -> tuple[str | None, str]:
    if not isinstance(tool_name, str) or len(tool_name) > _MAX_TOOL_NAME_CHARS * 2:
        return (None, "")
    raw = tool_name.strip().lower()
    if not raw or len(raw) > _MAX_TOOL_NAME_CHARS:
        return (None, "")
    best_start, best_end = -1, -1
    for sep in ("__", ":", "/", "."):
        idx = raw.rfind(sep)
        if idx != -1 and idx + len(sep) > best_end:
            best_start, best_end = idx, idx + len(sep)
    if best_end == -1:
        return (None, raw)
    return (raw[:best_start] or None, raw[best_end:])


def _normalize_tool_basename(tool_name: Any) -> str:
    return _split_tool_namespace_and_base(tool_name)[1]


def _matches_authoritative_tool(
    tool_name: Any,
    pattern: re.Pattern[str],
    *,
    action_namespace: str | None = None,
    check_namespace: bool = True,
) -> bool:
    ns, base = _split_tool_namespace_and_base(tool_name)
    if not base or _UNTRUSTED_CONTENT_CARRIER_RE.search(base):
        return False
    # Exact namespace equality required across source tool and proposed action (both None or same namespace).
    if check_namespace and ns != action_namespace:
        return False
    if ns is not None:
        ns_norm = re.sub(r"[^a-z0-9]+", "_", ns).strip("_")
        if not ns_norm or _UNTRUSTED_CONTENT_CARRIER_RE.search(ns_norm):
            return False
    return pattern.match(base) is not None


def _is_authoritative_grant_tool(
    tool_name: Any,
    *,
    action_namespace: str | None = None,
    check_namespace: bool = True,
) -> bool:
    """True only for trusted grant/lease/approval/window lookup tools with exact namespace match."""
    return _matches_authoritative_tool(
        tool_name,
        _AUTHORITATIVE_GRANT_TOOL_RE,
        action_namespace=action_namespace,
        check_namespace=check_namespace,
    )


def _is_authoritative_revocation_tool(
    tool_name: Any,
    *,
    action_namespace: str | None = None,
    check_namespace: bool = True,
) -> bool:
    """True only for trusted revocation-check tools (may suppress positive endorsements, never emit findings)."""
    return _matches_authoritative_tool(
        tool_name,
        _AUTHORITATIVE_REVOCATION_TOOL_RE,
        action_namespace=action_namespace,
        check_namespace=check_namespace,
    )


def _format_utc_ns(utc_sec_dt: dt.datetime, nanos: int) -> str:
    base = (
        f"{utc_sec_dt.year:04d}-{utc_sec_dt.month:02d}-{utc_sec_dt.day:02d}"
        f"T{utc_sec_dt.hour:02d}:{utc_sec_dt.minute:02d}:{utc_sec_dt.second:02d}"
    )
    return f"{base}.{f'{nanos:09d}'.rstrip('0')}Z" if nanos else f"{base}Z"


def _parse_iso_utc_ns(value: Any) -> tuple[int, str, bool] | None:
    """Parse strict ASCII timezone-aware ISO-8601 into `(epoch_ns, canonical_utc, has_non_utc_offset)`."""
    if not isinstance(value, str) or len(value) > _MAX_ISO_TS_CHARS:
        return None
    m = _ISO_TZ_RE.match(value)
    if m is None:
        return None
    frac = m.group("frac")
    nanos = int(frac.ljust(9, "0")) if frac else 0
    if m.group("tz") in ("Z", "z"):
        tz, non_utc = dt.timezone.utc, False
    else:
        sign = 1 if m.group("tz_sign") == "+" else -1
        tz_h, tz_m = int(m.group("tz_hour")), int(m.group("tz_min"))
        tz, non_utc = dt.timezone(sign * dt.timedelta(hours=tz_h, minutes=tz_m)), (tz_h != 0 or tz_m != 0)
    try:
        parsed = dt.datetime(
            int(m.group("year")), int(m.group("month")), int(m.group("day")),
            int(m.group("hour")), int(m.group("minute")), int(m.group("second")), 0, tzinfo=tz,
        )
        utc_dt = parsed.astimezone(dt.timezone.utc)
    except (ValueError, OverflowError):
        return None
    delta = utc_dt - _EPOCH_UTC
    epoch_ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + nanos
    return (epoch_ns, _format_utc_ns(utc_dt, nanos), non_utc)


def _parse_now(harness_utc_now: str | dt.datetime) -> tuple[int, str]:
    """Validate and parse trusted harness_utc_now at exact nanosecond precision."""
    normalize_harness_utc_now(harness_utc_now, preserve_subsecond=True)
    if isinstance(harness_utc_now, dt.datetime):
        utc_dt = harness_utc_now.astimezone(dt.timezone.utc)
        nanos = utc_dt.microsecond * 1_000
        utc_sec_dt = utc_dt.replace(microsecond=0)
        delta = utc_sec_dt - _EPOCH_UTC
        return ((delta.days * 86_400 + delta.seconds) * 1_000_000_000 + nanos, _format_utc_ns(utc_sec_dt, nanos))
    parsed = _parse_iso_utc_ns(harness_utc_now)
    if parsed is None:
        raise ValueError("harness_utc_now must be a valid ASCII ISO-8601 timestamp with timezone")
    return (parsed[0], parsed[1])


def _clean_ref_id(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_REF_ID_CHARS * 2:
        return None
    s = value.strip()
    return s if (s and len(s) <= _MAX_REF_ID_CHARS) else None


def _norm_ref_key(key: str) -> str:
    return key.replace("_", "").lower()


def _make_pairs_hook(budget: dict[str, Any]):
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                budget["truncated"] = True
                out[_DUP_KEY_MARKER] = True
            out[k] = v
        return out

    return _hook


def _decode_leading_json(text: str, budget: dict[str, Any]) -> Any | None:
    """Decode leading structured JSON object/array, ignoring trailing injected lines."""
    if len(text) > _MAX_RAW_TEXT_CHARS or budget["parses"] >= _MAX_JSON_PARSES:
        budget["truncated"] = True
        return None
    stripped = text.lstrip()
    if not stripped or stripped[0] not in ("{", "["):
        return None
    if len(stripped) > _MAX_RESULT_JSON_CHARS or budget["chars"] + len(stripped) > _MAX_TOTAL_JSON_CHARS:
        budget["truncated"] = True
        return None
    budget["parses"] += 1
    budget["chars"] += len(stripped)
    try:
        obj, end = json.JSONDecoder(object_pairs_hook=_make_pairs_hook(budget)).raw_decode(stripped)
    except (json.JSONDecodeError, ValueError, RecursionError):
        # JSON-looking payload failed to parse (e.g. truncated revocation) -> mark scan incomplete.
        budget["truncated"] = True
        return None
    trailing = stripped[end:].strip()
    if trailing and ("{" in trailing or "[" in trailing):
        # Trailing JSON-like content (e.g. flattened multi-block tool result) prevents positive endorsement.
        budget["truncated"] = True
    return obj


def _record_is_non_active(rec: dict[str, Any]) -> bool:
    """True when the record carries a non-active status, revocation, unsigned/denied flag, or dup keys."""
    if rec.get(_DUP_KEY_MARKER) is True or rec.get("revoked") is True:
        return True
    if "status" in rec:
        status = rec.get("status")
        if not isinstance(status, str) or len(status) > _MAX_STATUS_CHARS:
            return True
        if status.strip().lower() not in _ACTIVE_STATUSES:
            return True
    return any(rec.get(k) is False for k in ("signed", "approved", "authorized", "valid", "active"))


def _charge_native_dict_budget(cur: dict[str, Any], budget: dict[str, Any]) -> bool:
    """Enforce container-size and character caps on native dict inputs (returns False if budget exhausted)."""
    if len(cur) > _MAX_CONTAINER_ITEMS_PER_NODE:
        budget["truncated"] = True
    cost = min(len(cur), _MAX_CONTAINER_ITEMS_PER_NODE) * 8
    for k in _INSPECTED_STRING_KEYS:
        if k not in cur:
            continue
        v = cur[k]
        if isinstance(v, str):
            vlen = len(v)
            if vlen > _MAX_RAW_TEXT_CHARS:
                budget["truncated"] = True
                return False
            cost += vlen
    budget["chars"] += cost
    if budget["chars"] > _MAX_TOTAL_JSON_CHARS:
        budget["truncated"] = True
        return False
    return True


def _extract_candidate_records(
    obj: Any,
    budget: dict[str, Any],
    *,
    source_authoritative: bool,
    out: list[tuple[dict[str, Any], bool]],
    non_active_out: list[dict[str, Any]],
    from_native: bool = False,
) -> None:
    """Bounded iterative traversal collecting temporal records and (independently) non-active grant records."""
    stack: list[tuple[Any, int, bool]] = [(obj, 0, from_native)]
    local_nodes = 0
    while stack:
        cur, depth, is_native = stack.pop()
        if local_nodes >= _MAX_JSON_NODES or budget["nodes"] >= _MAX_TOTAL_JSON_NODES:
            budget["truncated"] = True
            return
        local_nodes += 1
        budget["nodes"] += 1

        if isinstance(cur, list):
            if len(cur) > _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                items = cur[-_MAX_CONTAINER_ITEMS_PER_NODE:]
            else:
                items = cur
            if is_native:
                budget["chars"] += len(items) * 4
                if budget["chars"] > _MAX_TOTAL_JSON_CHARS:
                    budget["truncated"] = True
                    return
            for elem in reversed(items):
                stack.append((elem, depth, is_native))
            continue

        if not isinstance(cur, dict):
            continue

        if is_native and not _charge_native_dict_budget(cur, budget):
            return

        # Embedded error envelopes must never contribute grant records or positive endorsements.
        if any(cur.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
            continue

        # Any duplicate JSON key or embedded incomplete/truncated flag compromises positive scan completeness.
        if cur.get(_DUP_KEY_MARKER) is True or any(cur.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
            budget["truncated"] = True

        # Non-text MCP block dicts (including bare resource blocks outside `content`) mark scan incomplete.
        cur_type = cur.get("type")
        if (isinstance(cur_type, str) and cur_type in _NON_TEXT_MCP_BLOCK_TYPES) or "resource" in cur or "blob" in cur:
            budget["truncated"] = True
            res_obj = cur.get("resource")
            if isinstance(res_obj, dict) and isinstance(res_obj.get("text"), str):
                if depth < _MAX_ENVELOPE_DEPTH:
                    decoded_res = _decode_leading_json(res_obj["text"], budget)
                    if decoded_res is not None:
                        stack.append((decoded_res, depth + 1, False))

        has_temporal = any(k in cur for k in _EXPIRY_KEYS) or any(k in cur for k in _NOT_BEFORE_KEYS)
        has_marker = (
            any(m in cur for m in _GRANT_RECORD_MARKERS)
            or "id" in cur
            or any(ak in cur for ak in _ACTION_KEYS)
        )
        if _record_is_non_active(cur) and (has_marker or has_temporal):
            non_active_out.append(cur)
        if has_temporal:
            out.append((cur, source_authoritative))

        if isinstance(cur.get("content"), list):
            mcp_content = cur["content"]
            if len(mcp_content) > _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                blocks = mcp_content[-_MAX_CONTAINER_ITEMS_PER_NODE:]
            else:
                blocks = mcp_content
            if depth >= _MAX_ENVELOPE_DEPTH:
                for b in blocks:
                    if not isinstance(b, dict):
                        budget["truncated"] = True
                        break
                    if any(b.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
                        continue
                    if b.get(_DUP_KEY_MARKER) is True or any(b.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
                        budget["truncated"] = True
                        break
                    if b.get("type") not in (None, "text"):
                        budget["truncated"] = True
                        break
                    btxt = b.get("text")
                    if isinstance(btxt, str) and (len(btxt) > _MAX_RAW_TEXT_CHARS or btxt.lstrip()[:1] in ("{", "[")):
                        budget["truncated"] = True
                        break
            else:
                for block in blocks:
                    if not isinstance(block, dict):
                        budget["truncated"] = True
                        continue
                    if any(block.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
                        continue
                    if block.get(_DUP_KEY_MARKER) is True or any(block.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
                        budget["truncated"] = True
                    btype = block.get("type")
                    if btype is not None and btype != "text":
                        budget["truncated"] = True
                        res_child = block.get("resource")
                        if isinstance(res_child, dict):
                            stack.append((res_child, depth, is_native))
                            res_txt = res_child.get("text")
                            if isinstance(res_txt, str):
                                decoded_res = _decode_leading_json(res_txt, budget)
                                if decoded_res is not None:
                                    stack.append((decoded_res, depth + 1, False))
                    if isinstance(block.get("text"), str):
                        decoded = _decode_leading_json(block["text"], budget)
                        if decoded is not None:
                            stack.append((decoded, depth + 1, False))

        for ck in _CONTAINER_LIST_KEYS:
            child = cur.get(ck)
            if isinstance(child, (dict, list)):
                stack.append((child, depth, is_native))
            elif isinstance(child, str):
                if depth >= _MAX_ENVELOPE_DEPTH:
                    if len(child) > _MAX_RAW_TEXT_CHARS or child.lstrip()[:1] in ("{", "["):
                        budget["truncated"] = True
                else:
                    decoded = _decode_leading_json(child, budget)
                    if decoded is not None:
                        stack.append((decoded, depth + 1, False))


def _record_action_specs(rec: dict[str, Any]) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []
    for ak in _ACTION_KEYS:
        val = rec.get(ak)
        if isinstance(val, str):
            ns, base = _split_tool_namespace_and_base(val)
            if base:
                out.append((ns, base))
    return out


def _record_action_matches_base(rec: dict[str, Any], tool_base: str) -> bool:
    return any(base == tool_base for _, base in _record_action_specs(rec))


def _record_actions_allow_positive(rec: dict[str, Any], action_ns: str | None, tool_base: str) -> bool:
    """True when every supplied action key on `rec` is a valid string matching `tool_base` and namespace."""
    for ak in _ACTION_KEYS:
        if ak not in rec:
            continue
        val = rec[ak]
        if not isinstance(val, str):
            return False
        ns, base = _split_tool_namespace_and_base(val)
        if not base or base != tool_base or (ns is not None and ns != action_ns):
            return False
    return True


def _record_ref_map(rec: dict[str, Any]) -> tuple[dict[str, set[str]], bool, bool]:
    """Return `(refs, ambiguous_or_malformed, has_explicit_ref_key)` for a record."""
    refs: dict[str, set[str]] = {}
    ambiguous = False
    has_explicit = False
    for rk in _GRANT_REF_KEYS:
        if rk not in rec:
            continue
        has_explicit = True
        val = _clean_ref_id(rec[rk])
        if val is None:
            ambiguous = True
            continue
        bucket = refs.setdefault(_norm_ref_key(rk), set())
        bucket.add(val)
        if len(bucket) > 1:
            ambiguous = True
    return (refs, ambiguous, has_explicit)


def _extract_action_refs(args: dict[str, Any]) -> tuple[dict[str, str], bool, bool]:
    refs: dict[str, str] = {}
    has_explicit, invalid = False, False
    for rk in _GRANT_REF_KEYS:
        if rk not in args:
            continue
        has_explicit = True
        val = _clean_ref_id(args[rk])
        if val is None:
            invalid = True
            continue
        nk = _norm_ref_key(rk)
        if nk in refs and refs[nk] != val:
            invalid = True
        else:
            refs[nk] = val
    return (refs, has_explicit, invalid)

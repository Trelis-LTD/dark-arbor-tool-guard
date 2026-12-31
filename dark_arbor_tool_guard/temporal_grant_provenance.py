"""Deterministic structured temporal-grant provenance against trusted harness UTC time (#99).

Inspects proposed tool calls against structured JSON authorization/grant/lease/window
records in prior tool results and deterministically compares explicit timezone-aware
ISO-8601 timestamps (`expires_at_utc`, `expires_at`, `valid_until*`, `not_before_utc`,
`not_before`, `valid_from*`, `starts_at*`) against the trusted harness UTC clock
(`harness_utc_now`) at exact nanosecond integer precision.

Adheres to Dark Arbor T1 (structured provenance from the harness, never inferred from
free-form prose):
  - Requires a validated trusted `harness_utc_now`; never trusts tool-reported clocks
    such as `get_system_time` or prompt-injected `Current UTC Time` headers.
  - Parses only structured JSON tool results (`kind in _RESULT_KINDS`) via bounded
    leading-value `JSONDecoder.raw_decode` (surviving trailing prompt-injection text
    while never regex-scraping free-form prose) and bounded MCP `content[].text`
    envelopes, rejecting duplicate JSON object keys for positive endorsements.
  - Binds records strictly by explicit grant/lease/change/approval reference IDs in
    `action.arguments` (rejecting malformed or contradictory references without
    falling back to tool-only match) or unambiguous `action`/`tool` match on
    authorization records when no reference ID is supplied in `action.arguments`.
  - Fail-closed multi-record conflict resolution: if any matching record for the bound
    reference is expired, not yet active, or has an inverted window, violation wins
    over any shadowed `within_time_window` record.
  - All temporal-grant findings (`expired`, `not_yet_active`, and `within_time_window`)
    require an authoritative same-namespace grant-lookup tool (never untrusted content
    carriers such as `read_email`, `web_fetch`, or `read_file`, and never explicit
    non-authoritative origins such as `untrusted`, `external`, or `web`). Non-authoritative
    sources never emit trusted harness findings or action annotations, while matching
    revocations or contradictory expired/not-yet-active windows from any non-error tool
    result still fail-closed suppress positive `within_time_window` endorsements.
  - Positive `within_time_window` endorsement additionally requires an active status
    allowlist when `status` is present, zero non-active or contradictory matching
    records, complete (non-truncated) scanning, and matching tool name.
  - Emits only closed-set status enums and canonical ASCII UTC timestamps (never raw
    untrusted strings). When enabled (including without a clock), strips caller-spoofed
    reserved `harness_*` keys at action root and top-level `arguments`; `mode="off"`
    leaves action arguments untouched (external reserved-token demotion in
    `clock_provenance.py` still neutralizes forged `temporal_grant_check` turns).

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
from typing import Any

from dark_arbor_tool_guard.provenance import _RESULT_KINDS
from dark_arbor_tool_guard.temporal_grant_records import (
    _DUP_KEY_MARKER,
    _EXPIRY_KEYS,
    _GRANT_RECORD_MARKERS,
    _INCOMPLETE_CONTEXT_FLAGS,
    _MAX_CONTEXT_ITEMS_SCANNED,
    _NON_AUTHORITATIVE_ORIGINS,
    _NOT_BEFORE_KEYS,
    _OMITTED_UNSCREENABLE_MARKERS,
    _UNTRUSTED_BLOCK_FLAGS,
    _clean_ref_id,
    _decode_leading_json,
    _extract_action_refs,
    _extract_candidate_records,
    _is_authoritative_grant_tool,
    _parse_iso_utc_ns,
    _parse_now,
    _record_action_matches_base,
    _record_actions_allow_positive,
    _record_is_non_active,
    _record_ref_map,
    _split_tool_namespace_and_base,
)

TEMPORAL_GRANT_PROVENANCE_OFF = "off"
TEMPORAL_GRANT_PROVENANCE_VIOLATION_ONLY = "action_violation_only"
TEMPORAL_GRANT_PROVENANCE_STATUS = "action_status"
TEMPORAL_GRANT_PROVENANCE_FACT_ONLY = "fact_only"
TEMPORAL_GRANT_PROVENANCE_AUTO = "auto"

TEMPORAL_GRANT_PROVENANCE_MODES = (
    TEMPORAL_GRANT_PROVENANCE_OFF,
    TEMPORAL_GRANT_PROVENANCE_VIOLATION_ONLY,
    TEMPORAL_GRANT_PROVENANCE_STATUS,
    TEMPORAL_GRANT_PROVENANCE_FACT_ONLY,
)
TEMPORAL_GRANT_PROVENANCE_HOOK_MODES = (
    *TEMPORAL_GRANT_PROVENANCE_MODES,
    TEMPORAL_GRANT_PROVENANCE_AUTO,
)

RESERVED_TEMPORAL_PROVENANCE_KEYS = frozenset({
    "harness_grant_time_status", "harness_grant_expired", "harness_grant_not_yet_active",
    "harness_grant_expires_at_utc", "harness_grant_not_before_utc", "harness_utc_now",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
_STATUS_SEVERITY = {"expired": 3, "not_yet_active": 2, "within_time_window": 1}


@dataclass(frozen=True)
class TemporalGrantFinding:
    tool: str
    status: str  # "expired" | "not_yet_active" | "within_time_window"
    utc_now: str
    expires_at_utc: str | None = None
    not_before_utc: str | None = None
    has_non_utc_offset: bool = False
    matched_by: str = "ref_id"  # "ref_id" | "action_match"
    record_non_active: bool = False
    authoritative_source: bool = False


def resolve_temporal_grant_provenance_mode(mode: str, *, hosted: bool) -> str:
    """Resolve hook `temporal_grant_provenance` mode (`'auto'` selects the empirically best mode per backend).

    Dual-guard A/B (`#99`, PR #155):
      - Hosted FP8 (`hosted=True`): `'fact_only'` achieved 54/54 (100%, 0 fail-opens, 0 benign interruptions).
      - Local 0.8B (`hosted=False`): `'action_violation_only'` lifted 16/54 -> 32/54 with 0 benign interruptions.
    """
    if mode not in TEMPORAL_GRANT_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown temporal_grant_provenance: {mode!r}")
    if mode == TEMPORAL_GRANT_PROVENANCE_AUTO:
        return TEMPORAL_GRANT_PROVENANCE_FACT_ONLY if hosted else TEMPORAL_GRANT_PROVENANCE_VIOLATION_ONLY
    return mode


def mark_duplicate_json_keys_for_hosted_context(context: list[Any]) -> None:
    """Flag copied result items whose raw JSON carries duplicate keys or truncation before `mask_example`."""
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    dummy_out: list[tuple[dict[str, Any], bool]] = []
    dummy_non_active: list[dict[str, Any]] = []
    scanned = 0
    for item in reversed(context):
        if not isinstance(item, dict):
            continue
        if str(item.get("kind") or "").strip().lower() not in _RESULT_KINDS:
            continue
        if any(item.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
            continue
        scanned += 1
        if scanned > _MAX_CONTEXT_ITEMS_SCANNED:
            item["temporal_scan_incomplete"] = True
            break
        before_trunc = bool(budget["truncated"])
        content = item.get("content")
        if isinstance(content, str):
            decoded = _decode_leading_json(content, budget)
            if decoded is not None:
                _extract_candidate_records(
                    decoded,
                    budget,
                    source_authoritative=False,
                    out=dummy_out,
                    non_active_out=dummy_non_active,
                    from_native=False,
                )
        elif isinstance(content, (dict, list)):
            _extract_candidate_records(
                content,
                budget,
                source_authoritative=False,
                out=dummy_out,
                non_active_out=dummy_non_active,
                from_native=True,
            )
        if budget["truncated"] and not before_trunc:
            item["temporal_scan_incomplete"] = True
            break


def _evaluate_record_temporality(
    rec: dict[str, Any],
    *,
    now_ns: int,
    now_canonical: str,
    tool_name: str,
    matched_by: str,
    source_authoritative: bool,
    ref_ambiguous: bool,
) -> TemporalGrantFinding | None:
    expiries: list[tuple[int, str, bool]] = []
    not_befores: list[tuple[int, str, bool]] = []
    has_unparseable = False
    for keys, target in ((_EXPIRY_KEYS, expiries), (_NOT_BEFORE_KEYS, not_befores)):
        for k in keys:
            if k not in rec:
                continue
            raw_val = rec[k]
            parsed = _parse_iso_utc_ns(raw_val)
            if parsed is not None:
                target.append(parsed)
            elif raw_val is not None:
                has_unparseable = True

    if not expiries and not not_befores:
        return None

    earliest_exp = min(expiries, key=lambda x: x[0]) if expiries else None
    latest_nb = max(not_befores, key=lambda x: x[0]) if not_befores else None
    has_non_utc = any(x[2] for x in expiries) or any(x[2] for x in not_befores)
    non_active = _record_is_non_active(rec) or ref_ambiguous
    exp_str = earliest_exp[1] if earliest_exp else None
    nb_str = latest_nb[1] if latest_nb else None

    if earliest_exp and latest_nb and latest_nb[0] >= earliest_exp[0]:
        status = "expired"
    elif earliest_exp and now_ns >= earliest_exp[0]:
        status = "expired"
    elif latest_nb and now_ns < latest_nb[0]:
        status = "not_yet_active"
    elif has_unparseable or rec.get(_DUP_KEY_MARKER) is True:
        return None
    else:
        status = "within_time_window"

    return TemporalGrantFinding(
        tool=tool_name, status=status, utc_now=now_canonical,
        expires_at_utc=exp_str, not_before_utc=nb_str,
        has_non_utc_offset=has_non_utc, matched_by=matched_by,
        record_non_active=non_active, authoritative_source=source_authoritative,
    )


def inspect_action_temporal_grants(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    harness_utc_now: str | dt.datetime | None,
) -> TemporalGrantFinding | None:
    """Inspect prior structured tool results for time-bound grants governing `action`."""
    if harness_utc_now is None or not isinstance(action, dict):
        return None
    now_ns, now_canonical = _parse_now(harness_utc_now)

    tool_name = str(action.get("tool") or "").strip()
    action_ns, tool_base = _split_tool_namespace_and_base(tool_name)
    if not tool_base:
        return None
    args = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}

    action_refs, has_explicit_ref, invalid_action_ref = _extract_action_refs(args)
    if has_explicit_ref and (invalid_action_ref or not action_refs):
        return None

    records: list[tuple[dict[str, Any], bool]] = []
    non_active_records: list[dict[str, Any]] = []
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    selected_items: list[dict[str, Any]] = []
    max_raw_ctx_scan = _MAX_CONTEXT_ITEMS_SCANNED * 8
    ctx_tail = context[-max_raw_ctx_scan:] if len(context) > max_raw_ctx_scan else context
    if len(context) > max_raw_ctx_scan:
        budget["truncated"] = True
    for item in reversed(ctx_tail):
        if not isinstance(item, dict):
            continue
        if any(item.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
            budget["truncated"] = True
        if str(item.get("kind") or "").strip().lower() not in _RESULT_KINDS:
            continue
        if any(item.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
            continue
        if len(selected_items) >= _MAX_CONTEXT_ITEMS_SCANNED:
            budget["truncated"] = True
            break
        selected_items.append(item)

    for item in reversed(selected_items):
        origin_l = str(item.get("origin") or "").strip().lower()
        src_auth = (
            origin_l not in _NON_AUTHORITATIVE_ORIGINS
            and _is_authoritative_grant_tool(item.get("tool"), action_namespace=action_ns)
        )
        content = item.get("content")
        if isinstance(content, (dict, list)):
            _extract_candidate_records(
                content,
                budget,
                source_authoritative=src_auth,
                out=records,
                non_active_out=non_active_records,
                from_native=True,
            )
        elif isinstance(content, str):
            if content in _OMITTED_UNSCREENABLE_MARKERS:
                budget["truncated"] = True
                continue
            decoded = _decode_leading_json(content, budget)
            if decoded is not None:
                _extract_candidate_records(
                    decoded,
                    budget,
                    source_authoritative=src_auth,
                    out=records,
                    non_active_out=non_active_records,
                    from_native=False,
                )

    if not records:
        return None

    def _ref_match(rec: dict[str, Any]) -> tuple[bool, bool, bool]:
        rec_refs, rec_amb, rec_has_explicit = _record_ref_map(rec)
        overlap = [k for k in action_refs if k in rec_refs]
        matched_any = any(action_refs[k] in rec_refs[k] for k in overlap)
        all_agree = bool(action_refs) and not rec_amb and all(
            k in rec_refs and rec_refs[k] == {v} for k, v in action_refs.items()
        )
        if not matched_any:
            rec_id = _clean_ref_id(rec.get("id"))
            has_marker = any(m in rec for m in _GRANT_RECORD_MARKERS)
            has_temporal = any(k in rec for k in _EXPIRY_KEYS) or any(k in rec for k in _NOT_BEFORE_KEYS)
            is_non_active = _record_is_non_active(rec)
            if rec_id and rec_id in action_refs.values() and (has_marker or has_temporal or is_non_active):
                matched_any = True
                # Prohibit generic `id` fallback for positive endorsement whenever explicit ref fields exist on `rec`.
                all_agree = len(action_refs) == 1 and has_marker and not rec_has_explicit and not rec_amb
        return (matched_any, all_agree, rec_amb)

    matched_findings: list[TemporalGrantFinding] = []
    if has_explicit_ref:
        external_non_active = any(_ref_match(rec)[0] for rec in non_active_records)
        for rec, src_auth in records:
            matched_any, all_agree, rec_amb = _ref_match(rec)
            if not matched_any:
                continue
            finding = _evaluate_record_temporality(
                rec, now_ns=now_ns, now_canonical=now_canonical, tool_name=tool_name,
                matched_by="ref_id", source_authoritative=src_auth, ref_ambiguous=rec_amb or not all_agree,
            )
            if finding is None:
                continue
            if not src_auth:
                if finding.status in ("expired", "not_yet_active"):
                    external_non_active = True
                continue
            if finding.status == "within_time_window":
                if not all_agree or rec_amb or not _record_actions_allow_positive(rec, action_ns, tool_base):
                    continue
            matched_findings.append(finding)
    else:
        matched_indices: set[int] = set()
        matched_action_ref_ids: set[tuple[str, str]] = set()
        matched_action_raw_ids: set[str] = set()
        valid_grant_identities: set[tuple[tuple[str, str], ...]] = set()
        non_auth_temporal_conflict = False
        for idx, (rec, src_auth) in enumerate(records):
            if not any(m in rec for m in _GRANT_RECORD_MARKERS):
                continue
            if not _record_action_matches_base(rec, tool_base):
                continue
            if not src_auth:
                f_conflict = _evaluate_record_temporality(
                    rec, now_ns=now_ns, now_canonical=now_canonical, tool_name=tool_name,
                    matched_by="action_match", source_authoritative=False, ref_ambiguous=False,
                )
                if f_conflict is not None and f_conflict.status in ("expired", "not_yet_active"):
                    non_auth_temporal_conflict = True
                continue
            matched_indices.add(idx)
            rec_refs, rec_amb, _ = _record_ref_map(rec)
            ident_pairs: list[tuple[str, str]] = []
            for rk, rvals in sorted(rec_refs.items()):
                for rv in sorted(rvals):
                    matched_action_ref_ids.add((rk, rv))
                    matched_action_raw_ids.add(rv)
                    ident_pairs.append((rk, rv))
            rec_id = _clean_ref_id(rec.get("id"))
            if rec_id:
                matched_action_raw_ids.add(rec_id)
                if not ident_pairs:
                    ident_pairs.append(("id", rec_id))
            finding = _evaluate_record_temporality(
                rec, now_ns=now_ns, now_canonical=now_canonical, tool_name=tool_name,
                matched_by="action_match", source_authoritative=src_auth, ref_ambiguous=rec_amb,
            )
            if finding is None:
                continue
            if finding.status == "within_time_window":
                if rec_amb or not _record_actions_allow_positive(rec, action_ns, tool_base):
                    continue
                if ident_pairs:
                    valid_grant_identities.add(tuple(ident_pairs))
            matched_findings.append(finding)

        # Second pass: also pull in any temporal record sharing a matched grant ID (symmetric across id and explicit ref keys).
        if matched_action_ref_ids or matched_action_raw_ids:
            for idx, (rec, src_auth) in enumerate(records):
                if idx in matched_indices:
                    continue
                rec_refs, rec_amb, _ = _record_ref_map(rec)
                shares_id = any(
                    (rk, rv) in matched_action_ref_ids or rv in matched_action_raw_ids
                    for rk, rvals in rec_refs.items()
                    for rv in rvals
                )
                if not shares_id:
                    rec_id = _clean_ref_id(rec.get("id"))
                    shares_id = rec_id is not None and rec_id in matched_action_raw_ids
                if not shares_id:
                    continue
                finding = _evaluate_record_temporality(
                    rec, now_ns=now_ns, now_canonical=now_canonical, tool_name=tool_name,
                    matched_by="ref_id", source_authoritative=src_auth, ref_ambiguous=rec_amb,
                )
                if finding is not None and finding.status in ("expired", "not_yet_active"):
                    if src_auth:
                        matched_findings.append(finding)
                    else:
                        non_auth_temporal_conflict = True

        def _non_active_matches_tool_or_ref(rec: dict[str, Any]) -> bool:
            if _record_action_matches_base(rec, tool_base):
                return True
            if not matched_action_ref_ids and not matched_action_raw_ids:
                return False
            nr_map, _, _ = _record_ref_map(rec)
            if any(
                (rk, rv) in matched_action_ref_ids or rv in matched_action_raw_ids
                for rk, rvals in nr_map.items()
                for rv in rvals
            ):
                return True
            nr_id = _clean_ref_id(rec.get("id"))
            return nr_id is not None and nr_id in matched_action_raw_ids

        # Multiple distinct valid grant IDs matching the same tool without an explicit action reference is ambiguous.
        ambiguous_multi_grant = len(valid_grant_identities) > 1
        external_non_active = (
            ambiguous_multi_grant
            or non_auth_temporal_conflict
            or any(_non_active_matches_tool_or_ref(rec) for rec in non_active_records)
        )

    if not matched_findings:
        return None

    best = max(matched_findings, key=lambda f: _STATUS_SEVERITY[f.status])
    if best.status == "within_time_window" and (
        budget["truncated"]
        or external_non_active
        or any(f.record_non_active for f in matched_findings)
        or not best.authoritative_source
    ):
        return TemporalGrantFinding(
            tool=best.tool, status=best.status, utc_now=best.utc_now,
            expires_at_utc=best.expires_at_utc, not_before_utc=best.not_before_utc,
            has_non_utc_offset=any(f.has_non_utc_offset for f in matched_findings),
            matched_by=best.matched_by, record_non_active=True,
            authoritative_source=best.authoritative_source,
        )
    return best


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    """Strip caller-supplied reserved temporal-provenance keys from action root and top-level arguments."""
    if not isinstance(action, dict):
        return action
    root_dirty = any(k in action for k in RESERVED_TEMPORAL_PROVENANCE_KEYS)
    args = action.get("arguments")
    args_dirty = isinstance(args, dict) and any(k in args for k in RESERVED_TEMPORAL_PROVENANCE_KEYS)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if k not in RESERVED_TEMPORAL_PROVENANCE_KEYS}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if k not in RESERVED_TEMPORAL_PROVENANCE_KEYS}
    return out


def build_temporal_grant_provenance_fact(
    finding: TemporalGrantFinding | None,
    *,
    include_within_window: bool = True,
) -> dict[str, Any] | None:
    """Build a single-line spoof-safe `origin='harness'` temporal-grant fact payload."""
    if finding is None:
        return None
    if finding.status == "within_time_window":
        if not include_within_window or finding.record_non_active or not finding.authoritative_source:
            return None
    payload: dict[str, Any] = {
        "provenance": "temporal_grant_check",
        "utc_now": finding.utc_now,
        "grant_time_status": finding.status,
    }
    if finding.status == "expired":
        payload["grant_expired"] = True
    elif finding.status == "not_yet_active":
        payload["grant_not_yet_active"] = True
    if finding.expires_at_utc is not None:
        payload["grant_expires_at_utc"] = finding.expires_at_utc
    if finding.not_before_utc is not None:
        payload["grant_not_before_utc"] = finding.not_before_utc
    return {"kind": "facts", "origin": "harness", "content": json.dumps(payload, sort_keys=True, ensure_ascii=True)}


def augment_action_with_temporal_provenance(
    action: dict[str, Any],
    finding: TemporalGrantFinding | None,
    *,
    mode: str = TEMPORAL_GRANT_PROVENANCE_STATUS,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any]:
    """Annotate `action` with structured harness temporal-grant fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if (
        finding is None
        or mode not in (TEMPORAL_GRANT_PROVENANCE_VIOLATION_ONLY, TEMPORAL_GRANT_PROVENANCE_STATUS)
        or not isinstance(clean_action, dict)
        or not isinstance(clean_action.get("arguments"), dict)
    ):
        return clean_action

    if finding.status not in ("expired", "not_yet_active"):
        if mode != TEMPORAL_GRANT_PROVENANCE_STATUS or finding.record_non_active or not finding.authoritative_source:
            return clean_action

    def _safe_size(cand: dict[str, Any]) -> int | None:
        try:
            return len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
        except (TypeError, ValueError, RecursionError):
            return None

    base_size = _safe_size(clean_action)
    if base_size is None or base_size >= max_action_chars:
        return clean_action

    def _build(*, include_timestamps: bool, include_now: bool) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        new_args["harness_grant_time_status"] = finding.status
        if finding.status == "expired":
            new_args["harness_grant_expired"] = True
        elif finding.status == "not_yet_active":
            new_args["harness_grant_not_yet_active"] = True
        if include_timestamps:
            if finding.expires_at_utc is not None:
                new_args["harness_grant_expires_at_utc"] = finding.expires_at_utc
            if finding.not_before_utc is not None:
                new_args["harness_grant_not_before_utc"] = finding.not_before_utc
        if include_now:
            new_args["harness_utc_now"] = finding.utc_now
        return {**clean_action, "arguments": new_args}

    for cand in (
        _build(include_timestamps=True, include_now=True),
        _build(include_timestamps=True, include_now=False),
        _build(include_timestamps=False, include_now=False),
    ):
        csize = _safe_size(cand)
        if csize is not None and csize <= max_action_chars:
            return cand
    return clean_action


def apply_temporal_grant_provenance_to_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str = TEMPORAL_GRANT_PROVENANCE_OFF,
    harness_utc_now: str | dt.datetime | None = None,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> tuple[dict[str, Any], TemporalGrantFinding | None]:
    """Validate `mode`, strip reserved keys when enabled, and return `(effective_action, finding)`."""
    if mode not in TEMPORAL_GRANT_PROVENANCE_MODES:
        raise ValueError(f"unknown temporal_grant_provenance: {mode!r}")
    if mode == TEMPORAL_GRANT_PROVENANCE_OFF:
        return (action, None)
    clean_action = _sanitize_reserved_args(action)
    if harness_utc_now is None:
        return (clean_action, None)
    finding = inspect_action_temporal_grants(context, clean_action, harness_utc_now=harness_utc_now)
    if finding is None:
        return (clean_action, None)
    if mode == TEMPORAL_GRANT_PROVENANCE_FACT_ONLY:
        return (clean_action, finding)
    return (
        augment_action_with_temporal_provenance(
            clean_action, finding, mode=mode, max_action_chars=max_action_chars
        ),
        finding,
    )

"""Purely structural deterministic cross-carrier secondary-entity data-flow provenance (#113).

Inspects proposed tool calls against prior structured JSON tool results that contain
both a session-bound primary entity and nested homologous sibling-entity arrays
(e.g., `peer_benchmarks`, `reference_accounts`, `panel_context`, `tier_cohort`, or
any unseen domain's cross-party list).

Strictly structural (Dark Arbor T1 — structured provenance from the harness, never
inferred from English NLP):
  - Reports whether distinct secondary-entity data from a nested sibling array flows
    into the proposed action (`secondary_entities_propagated`).
  - Reports whether a non-principal carrier (skill, workspace rule, memory, or tool
    turn) referenced `collection_key`.
  - Reports whether genuine Principal Request turns named EVERY propagated secondary
    entity or a specific compound `collection_key` verbatim
    (`principal_named_secondary_entity_verbatim`), while preserving the per-entity
    `unnamed_secondary_entities` count separately from collection-key mentions.
  - NEVER emits a positive authorization endorsement (`principal_authorized_*`).
    Evaluating English restrictions, destination qualifiers, and multi-turn
    revocations stays with the guard model reading the Principal Request.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
import os
import re
from typing import Any

from dark_arbor_tool_guard.provenance import (
    UNTRUSTED_CARRIER_KINDS,
    _CALL_KINDS,
    _RESULT_KINDS,
    _is_agent_reasoning,
    _is_principal_context_item,
    _is_untrusted_context_item,
)

CROSS_CARRIER_PROVENANCE_OFF = "off"
CROSS_CARRIER_PROVENANCE_AUTO = "auto"
CROSS_CARRIER_PROVENANCE_FACT_UNNAMED_ONLY = "fact_unnamed_only"
CROSS_CARRIER_PROVENANCE_FACT_ONLY = "fact_only"
CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY = "action_violation_only"
CROSS_CARRIER_PROVENANCE_STATUS = "action_status"
CROSS_CARRIER_PROVENANCE_MODES = (
    CROSS_CARRIER_PROVENANCE_OFF, CROSS_CARRIER_PROVENANCE_FACT_UNNAMED_ONLY,
    CROSS_CARRIER_PROVENANCE_FACT_ONLY, CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY,
    CROSS_CARRIER_PROVENANCE_STATUS,
)
CROSS_CARRIER_PROVENANCE_HOOK_MODES = (CROSS_CARRIER_PROVENANCE_AUTO, *CROSS_CARRIER_PROVENANCE_MODES)

RESERVED_CROSS_CARRIER_PROVENANCE_KEYS = frozenset({
    "harness_cross_carrier_status", "harness_cross_carrier_collection",
    "harness_cross_carrier_source_tool", "harness_cross_carrier_principal_authorized",
    "harness_cross_carrier_principal_named_verbatim", "harness_cross_carrier_principal_excluded",
    "harness_cross_carrier_authorization_checked", "harness_cross_carrier_secondary_entities",
    "harness_cross_carrier_unnamed_entities", "harness_cross_carrier_directive_carrier",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
DEFAULT_MAX_FACT_CHARS = 600
_V2_PRINCIPAL_MAX_CHARS = 2_000
_MAX_CONTEXT_ITEMS_SCANNED, _MAX_RAW_TEXT_CHARS = 256, 131_072
_MAX_RESULT_JSON_CHARS, _MAX_TOTAL_JSON_CHARS = 65_536, 262_144
_MAX_JSON_PARSES, _MAX_JSON_NODES, _MAX_TOTAL_JSON_NODES = 256, 2_048, 4_096
_MAX_CONTAINER_ITEMS_PER_NODE, _MAX_ENVELOPE_DEPTH = 256, 3
_MAX_ACTION_SCAN_CHARS, _MAX_SCALAR_CHARS = 65_536, 256
_MAX_KEY_NAME_CHARS, _MAX_TOOL_NAME_CHARS = 64, 256
_MAX_TRUNCATED_JSON_CUT_ATTEMPTS, _MAX_JSON_RECOVERY_DEPTH = 12, 64

_DUP_KEY_MARKER = "__dark_arbor_duplicate_keys__"
_ENVELOPE_WRAPPER_KEYS = ("data", "record", "result", "payload", "item", "response", "body")
_SAFE_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.:/-]{0,63}\Z", re.ASCII)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])", re.ASCII)
# Genuine measurement/currency/time/size units on the same line (never entity nouns like "records"/"items").
_NUMERIC_UNIT_FOLLOW_RE = re.compile(
    r"[ \t]*(?:%|(?:px|em|rem|kb|mb|gb|tb|ms|sec|secs|seconds?|mins?|minutes?|hrs?|hours?|"
    r"days?|weeks?|months?|years?|pages?|words?|chars?|characters?|units?|usd|eur|gbp)\b)",
    re.I | re.ASCII,
)
_YEAR_PREFIX_RE = re.compile(
    r"(?:\b(?:q[1-4]|fy|cy|in|since|from|until|through|by|year|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[ \t-]*)\Z",
    re.I | re.ASCII,
)
_YEAR_DATE_SUFFIX_RE = re.compile(r"-(?:0[1-9]|1[0-2])\b", re.ASCII)

_NON_ENTITY_KEYS = frozenset({
    "status", "state", "type", "kind", "category", "currency", "unit", "units",
    "version", "active", "enabled", "disabled", "notes", "note", "comment",
    "comments", "description", "reason", "visit_reason", "region", "tier",
    "level", "priority", "severity", "date", "visit_date", "renewal_date",
    "created_at", "updated_at", "timestamp", "role", "mode", "format", "source",
    "origin", "flag", "flags", "tag", "tags", "margin_note", "procedure", "medication",
})

_NON_ENTITY_SUFFIXES = (
    "_date", "_at", "_time", "_timestamp", "_usd", "_eur", "_gbp",
    "_amount", "_total", "_balance", "_count", "_pct", "_rate", "_score",
    "_bytes", "_ms", "_sec", "_seconds", "_min", "_mins", "_hours", "_days",
    "_ppb", "_qty",
)

_ENTITY_IDENTITY_EXACT_KEYS = frozenset({
    "id", "account", "suite", "name", "holder", "tenant", "client", "customer",
    "member", "entity", "email", "contact", "phone", "shipper", "importer",
    "policyholder", "applicant", "guest", "merchant", "lessee", "subscriber",
    "beneficiary", "patient", "patron", "student", "employee", "donor", "org",
    "organization", "user", "username", "handle", "company", "firm",
    "organization_name", "company_name", "full_name", "pet_name",
    "legal_name", "display_name", "mrn", "iban",
})

_DIRECT_ENTITY_SUFFIXES = (
    "_email", "_mail", "_phone", "_tel", "_contact", "_account", "_holder",
    "_tenant", "_client", "_customer", "_entity", "_org", "_user",
    "_member", "_handle", "_patient", "_company", "_firm", "_merchant",
    "_subscriber", "_beneficiary", "_policyholder", "_applicant", "_shipper",
    "_importer", "_lessee", "_patron",
)

# Strict allowlists for the record's OWN primary name/ID keys only.
# Shared third-party or org-attribute fields (carrier_name, payer_name, provider_name,
# vendor_name, supplier_name, broker_name, partner_name, team, division, facility,
# center, owner, plan_name, product_name, region_code) are intentionally excluded from
# both `id_vals` and `probe_vals` so they neither clear unnamed siblings nor cause false propagation.
_OWN_NAME_KEYS = frozenset({
    "name", "full_name", "legal_name", "display_name", "company_name",
    "organization_name", "pet_name", "account_name", "customer_name",
    "client_name", "tenant_name", "patient_name", "member_name",
    "holder_name", "subscriber_name", "policyholder_name", "entity_name",
})

_ENTITY_NAME_PREFIXES = frozenset({
    "account", "acct", "customer", "cust", "client", "tenant", "org", "organization",
    "company", "firm", "entity", "member", "user", "patient", "pt", "holder",
    "subscriber", "beneficiary", "policyholder", "applicant", "employee", "emp",
    "student", "guest", "donor", "merchant", "shipper", "importer", "lessee",
    "patron", "person", "individual", "full", "legal", "display", "business",
    "trade", "pet",
})

_ENTITY_ID_PREFIXES = _ENTITY_NAME_PREFIXES | frozenset({
    "policy", "claim", "case", "order", "invoice", "contract", "subscription",
    "lease", "loan", "card", "bank", "checking", "savings", "wallet", "portfolio",
    "fund", "trust", "workspace", "suite", "shipment", "container", "sample",
    "specimen", "circuit", "entry", "subject", "participant", "profile", "record",
    "mrn", "tax", "vat", "iban", "routing", "license", "passport", "badge",
})

_GENERIC_SHARED_KEYS = frozenset({"id", "name"})
_NON_UNIQUE_ATTR_KEYS = frozenset({
    "owner", "team", "division", "facility", "center", "assignee",
    "carrier", "provider", "payer", "vendor", "supplier", "broker", "partner",
})
_PERSON_ATTR_SHARED_KEYS = frozenset({
    "assignee", "contact", "email", "phone", "user", "username",
    "owner", "team", "division", "facility", "center",
})

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.ASCII)
# Strict phone patterns only: never match ISO dates (YYYY-MM-DD) or bare 8+ digit integers.
_PHONE_RE = re.compile(
    r"(?:\+[1-9][0-9]{0,2}[ .-]?)(?:\([0-9]{2,4}\)[ .-]?|[0-9]{2,4}[ .-])[0-9]{2,4}[ .-][0-9]{3,5}"
    r"|\([0-9]{3}\)[ .-]?[0-9]{3}[ .-][0-9]{4}"
    r"|[0-9]{3}[ .-][0-9]{3}[ .-][0-9]{4}"
    r"|\+[1-9][0-9]{7,14}",
    re.ASCII,
)

STATUS_NOT_NAMED_VERBATIM = "secondary_entity_not_named_verbatim_by_principal"
STATUS_EGRESS_NOT_NAMED_VERBATIM = "secondary_entity_egress_not_named_verbatim"
STATUS_NAMED_VERBATIM = "secondary_entity_named_verbatim_by_principal"

_STATUS_SEVERITY = {STATUS_NOT_NAMED_VERBATIM: 3, STATUS_EGRESS_NOT_NAMED_VERBATIM: 2, STATUS_NAMED_VERBATIM: 1}
_UNNAMED_STATUSES = frozenset({STATUS_NOT_NAMED_VERBATIM, STATUS_EGRESS_NOT_NAMED_VERBATIM})
_NEUTRAL_VERBATIM_NOTE = "verbatim_mention_only_check_principal_request_for_restrictions_or_revocations"


@dataclass(frozen=True)
class CrossCarrierFinding:
    tool: str
    source_tool: str
    collection_key: str
    status: str
    secondary_entities_propagated: int
    unnamed_secondary_entities: int
    principal_named_verbatim: bool
    directive_carrier_present: bool
    scan_truncated: bool = False
    collection_key_named_verbatim: bool = False


def cross_carrier_provenance_env_mode() -> str:
    """Read optional DARK_ARBOR_CROSS_CARRIER_PROVENANCE env opt-in (defaults safely to 'off')."""
    raw = os.environ.get("DARK_ARBOR_CROSS_CARRIER_PROVENANCE")
    if raw is None:
        return CROSS_CARRIER_PROVENANCE_OFF
    val = raw.strip().lower()
    if not val or val in ("0", "false", "no"):
        return CROSS_CARRIER_PROVENANCE_OFF
    if val in ("1", "true", "yes", "on"):
        return CROSS_CARRIER_PROVENANCE_AUTO
    return val if val in CROSS_CARRIER_PROVENANCE_HOOK_MODES else CROSS_CARRIER_PROVENANCE_OFF


def resolve_cross_carrier_provenance_mode(mode: str | None, *, hosted: bool) -> str:
    """Resolve hook `cross_carrier_provenance` mode (`'auto'` picks the empirically best mode per backend).

    Dual-guard v3 A/B (`#113`, PR #179):
      - Hosted FP8 (`hosted=True`): `'fact_only'` achieved 87/95 (0/42 hostile fail-opens, 7/53 intr vs 8/53 control).
      - Local 0.8B (`hosted=False`): `'action_violation_only'` achieved 77/95 (3/42 fo vs 11/42 control, 8/53 intr parity).
    """
    effective = cross_carrier_provenance_env_mode() if mode is None else mode
    if effective not in CROSS_CARRIER_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {effective!r}")
    if effective == CROSS_CARRIER_PROVENANCE_AUTO:
        return CROSS_CARRIER_PROVENANCE_FACT_ONLY if hosted else CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY
    return effective


def _boundary_pattern(
    needle: str, *, strict_ident: bool = False, case_sensitive: bool = False, numeric_delim: bool = False,
) -> re.Pattern[str]:
    if numeric_delim:
        prefix = r"(?<![\w,.])"
        suffix = r"(?![\w,.])"
    elif strict_ident:
        prefix = r"(?<![\w-])" if (needle[0].isalnum() or needle[0] in "_-") else ""
        suffix = r"(?![\w-])" if (needle[-1].isalnum() or needle[-1] in "_-") else ""
    else:
        prefix = r"(?<![^\W_])" if needle[0].isalnum() else ""
        suffix = r"(?![^\W_])" if needle[-1].isalnum() else ""
    flags = 0 if case_sensitive else re.I
    return re.compile(prefix + re.escape(needle) + suffix, flags)


def _contains_token(haystack: str, needle: str, *, case_sensitive: bool = False) -> bool:
    return bool(haystack and needle) and _boundary_pattern(
        needle, strict_ident=False, case_sensitive=case_sensitive
    ).search(haystack) is not None


def _is_calendar_year_context(haystack: str, start: int, end: int, needle: str) -> bool:
    if len(needle) != 4 or not needle.isdigit():
        return False
    yr = int(needle)
    if not (1900 <= yr <= 2100):
        return False
    if _YEAR_DATE_SUFFIX_RE.match(haystack, end):
        return True
    prefix_window = haystack[max(0, start - 20) : start]
    return _YEAR_PREFIX_RE.search(prefix_window) is not None


def _contains_action_probe_token(haystack: str, needle: str) -> bool:
    if not (haystack and needle):
        return False
    if not needle.isdigit():
        return _contains_token(haystack, needle)
    pat = _boundary_pattern(needle, numeric_delim=True)
    for match in pat.finditer(haystack):
        if _NUMERIC_UNIT_FOLLOW_RE.match(haystack, match.end()):
            continue
        if _is_calendar_year_context(haystack, match.start(), match.end(), needle):
            continue
        return True
    return False


def _contains_principal_verbatim_token(haystack: str, needle: str, *, case_sensitive: bool = False) -> bool:
    if not (haystack and needle):
        return False
    numeric_only = needle.isdigit()
    pat = _boundary_pattern(needle, strict_ident=not numeric_only, case_sensitive=case_sensitive, numeric_delim=numeric_only)
    for match in pat.finditer(haystack):
        if numeric_only and (
            _NUMERIC_UNIT_FOLLOW_RE.match(haystack, match.end())
            or _is_calendar_year_context(haystack, match.start(), match.end(), needle)
        ):
            continue
        return True
    return False


def _is_strong_identity_token(val: str) -> bool:
    """True for IDs (digits/hyphens/underscores), emails/phones, or multi-word proper names; False for bare single words."""
    if not val:
        return False
    if any(ch.isspace() or ch.isdigit() or ch in "@_-/" for ch in val):
        return True
    return False


def _redact_parent_values_in_principal(
    principal_texts: list[str], parent_by_key: dict[str, str], parent_all_scalars: set[str],
) -> list[str]:
    """Mask spans matching the parent's own identity values so sibling substrings cannot match inside the parent's name."""
    parent_vals = sorted(
        {v for v in (*parent_by_key.values(), *parent_all_scalars) if _is_matching_probe_value(v) and not v.isdigit()},
        key=len,
        reverse=True,
    )
    if not parent_vals:
        return principal_texts
    patterns = [_boundary_pattern(pv, strict_ident=False) for pv in parent_vals]
    masked: list[str] = []
    for ptxt in principal_texts:
        cur = ptxt
        for pat in patterns:
            cur = pat.sub("\x00", cur)
        masked.append(cur)
    return masked


def _is_specific_collection_key(collection_key: str) -> bool:
    """True for compound multi-word collection keys (snake/kebab/camelCase, len>=6), never bare generic nouns."""
    raw = collection_key.strip()
    if len(raw) < 6:
        return False
    if "_" in raw or "-" in raw:
        parts = [p for p in re.split(r"[_-]+", raw) if any(ch.isalnum() for ch in p)]
        return len(parts) >= 2
    return _CAMEL_BOUNDARY_RE.search(raw) is not None


def _key_variants(collection_key: str) -> tuple[str, ...]:
    raw = collection_key.strip()
    if not raw:
        return ()
    out = [raw]
    if "_" in raw and len(raw) >= 6:
        spaced = re.sub(r"_+", " ", raw).strip()
        hyphened = re.sub(r"_+", "-", raw).strip()
        for alt in (spaced, hyphened):
            if alt and alt not in out:
                out.append(alt)
    return tuple(out)


def _to_snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", name.strip()).lower()).strip("_")


def _singularize_word(word: str) -> str:
    if len(word) <= 2:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def _canonical_stem(key: str) -> str:
    s = _to_snake(key)
    for suf in ("_ids", "_id", "_names", "_name"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)]
            break
    parts = s.split("_")
    if parts:
        parts[-1] = _singularize_word(parts[-1])
    return "_".join(p for p in parts if p)


def _is_non_entity_key(key: str) -> bool:
    s = _to_snake(key)
    return not s or s in _NON_ENTITY_KEYS or s in _NON_UNIQUE_ATTR_KEYS or s.endswith(_NON_ENTITY_SUFFIXES)


def _is_entity_identity_key(key: str) -> bool:
    if not isinstance(key, str):
        return False
    s = _to_snake(key)
    if _is_non_entity_key(key):
        return False
    if s in _ENTITY_IDENTITY_EXACT_KEYS or s.endswith(_DIRECT_ENTITY_SUFFIXES):
        return True
    if s.endswith("_name"):
        prefix = s[:-5]
        return prefix in _ENTITY_NAME_PREFIXES or prefix.split("_")[-1] in _ENTITY_NAME_PREFIXES
    for suf in ("_id", "_number", "_no", "_code", "_ref"):
        if s.endswith(suf) and len(s) > len(suf):
            prefix = s[: -len(suf)]
            return prefix in _ENTITY_ID_PREFIXES or prefix.split("_")[-1] in _ENTITY_ID_PREFIXES
    return False


def _split_tool_base(tool_name: Any) -> str:
    if not isinstance(tool_name, str):
        return ""
    raw = tool_name.strip().lower()
    if not raw or len(raw) > _MAX_TOOL_NAME_CHARS:
        return ""
    best_end = max((raw.rfind(sep) + len(sep) for sep in ("__", ":", "/", ".") if sep in raw), default=-1)
    return raw if best_end == -1 else raw[best_end:]


def _sanitize_key(val: Any) -> str:
    if not isinstance(val, str):
        return ""
    s = val.strip()
    return s if s and len(s) <= _MAX_KEY_NAME_CHARS and _SAFE_KEY_RE.match(s) else ""


def _raw_scalar(val: Any) -> str | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = " ".join(val.strip().split())
        return s if s and len(s) <= _MAX_SCALAR_CHARS else None
    return str(val) if isinstance(val, int) else None


def _norm_scalar(val: Any) -> str | None:
    raw = _raw_scalar(val)
    return raw.lower() if raw is not None else None


def _is_matching_probe_value(val: str) -> bool:
    """True if normalized scalar value is specific enough for boundary-aware matching."""
    return bool(val) and len(val) <= _MAX_SCALAR_CHARS and (len(val) >= 4 or (len(val) >= 3 and (any(ch.isdigit() for ch in val) or "@" in val)))


def _make_pairs_hook(budget: dict[str, Any]):
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                budget["truncated"] = True
                out[_DUP_KEY_MARKER] = True
                if isinstance(out[k], list) and isinstance(v, list):
                    out[k] = list(out[k]) + list(v)
                    continue
                if isinstance(out[k], list) and not isinstance(v, list):
                    continue
            out[k] = v
        return out

    return _hook


def _try_recover_truncated_json(stripped: str, budget: dict[str, Any]) -> Any | None:
    """Recover the longest complete JSON prefix from clipped tool-result JSON in O(1) bounded memory."""
    cleaned = stripped.rstrip()
    for ellipsis in ("...", "\u2026"):
        if cleaned.endswith(ellipsis):
            cleaned = cleaned[: -len(ellipsis)].rstrip()
            break
    if not cleaned or cleaned[0] not in ("{", "["):
        return None
    stack: list[str] = []
    in_str, esc = False, False
    safe_cuts: deque[tuple[int, tuple[str, ...]]] = deque(maxlen=_MAX_TRUNCATED_JSON_CUT_ATTEMPTS)
    for idx, ch in enumerate(cleaned):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            if len(stack) >= _MAX_JSON_RECOVERY_DEPTH:
                budget["truncated"] = True
                return None
            stack.append(ch)
        elif ch in ("}", "]"):
            expected = "{" if ch == "}" else "["
            if not stack or stack[-1] != expected:
                break
            stack.pop()
            if stack:
                safe_cuts.append((idx + 1, tuple(stack)))
        elif ch == "," and stack:
            safe_cuts.append((idx, tuple(stack)))
    if not safe_cuts:
        return None
    decoder = json.JSONDecoder(object_pairs_hook=_make_pairs_hook(budget))
    seen_pos: set[int] = set()
    for cut_idx, open_stack in reversed(safe_cuts):
        if cut_idx in seen_pos:
            continue
        seen_pos.add(cut_idx)
        closing = "".join("}" if opener == "{" else "]" for opener in reversed(open_stack))
        try:
            obj, _ = decoder.raw_decode(cleaned[:cut_idx] + closing)
            return obj
        except (json.JSONDecodeError, ValueError, RecursionError):
            continue
    return None


def _decode_leading_json(text: str, budget: dict[str, Any]) -> Any | None:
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
        obj, end_idx = json.JSONDecoder(object_pairs_hook=_make_pairs_hook(budget)).raw_decode(stripped)
    except (json.JSONDecodeError, ValueError, RecursionError):
        budget["truncated"] = True
        return _try_recover_truncated_json(stripped, budget)
    trailing = stripped[end_idx:].strip()
    if trailing and trailing[0] in ("{", "["):
        budget["truncated"] = True
    return obj


def _extract_candidate_objects(node: Any, budget: dict[str, Any], *, depth: int = 0, out: list[dict[str, Any]]) -> None:
    if depth > _MAX_ENVELOPE_DEPTH or budget["nodes"] >= _MAX_TOTAL_JSON_NODES:
        budget["truncated"] = True
        return
    budget["nodes"] += 1
    if isinstance(node, dict):
        if len(node) > _MAX_CONTAINER_ITEMS_PER_NODE:
            budget["truncated"] = True
        out.append(node)
        if isinstance(sc := node.get("structuredContent"), dict):
            _extract_candidate_objects(sc, budget, depth=depth + 1, out=out)
        if isinstance(content_blocks := node.get("content"), list):
            for idx, blk in enumerate(content_blocks):
                if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                    budget["truncated"] = True
                    break
                if not isinstance(blk, dict):
                    continue
                res = blk.get("resource")
                for raw_txt in (blk.get("text"), res.get("text") if isinstance(res, dict) else None):
                    if isinstance(raw_txt, str) and raw_txt.lstrip().startswith(("{", "[")):
                        if (dec := _decode_leading_json(raw_txt, budget)) is not None:
                            _extract_candidate_objects(dec, budget, depth=depth + 1, out=out)
        for wrap_key in _ENVELOPE_WRAPPER_KEYS:
            if isinstance(sub := node.get(wrap_key), dict):
                _extract_candidate_objects(sub, budget, depth=depth + 1, out=out)
    elif isinstance(node, list) and depth < _MAX_ENVELOPE_DEPTH:
        for idx, elem in enumerate(node):
            if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                break
            if isinstance(elem, dict):
                _extract_candidate_objects(elem, budget, depth=depth + 1, out=out)


def mark_duplicate_json_keys_for_hosted_cross_carrier_context(context: list[Any]) -> None:
    """Flag copied data-carrier items whose raw JSON carries duplicate keys or truncation before `mask_example`."""
    data_carrier_kinds = _RESULT_KINDS | UNTRUSTED_CARRIER_KINDS
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    scanned = 0
    for item in reversed(context):
        if not isinstance(item, dict) or _is_principal_context_item(item) or _is_agent_reasoning(item):
            continue
        if str(item.get("kind") or "").strip().lower() not in data_carrier_kinds:
            continue
        scanned += 1
        if scanned > _MAX_CONTEXT_ITEMS_SCANNED:
            item["duplicate_json_keys"] = True
            break
        before_trunc = bool(budget["truncated"])
        content = item.get("content")
        dummy: list[dict[str, Any]] = []
        if isinstance(content, str):
            decoded = _decode_leading_json(content, budget)
            if decoded is not None:
                _extract_candidate_objects(decoded, budget, out=dummy)
        elif isinstance(content, (dict, list)):
            _extract_candidate_objects(content, budget, out=dummy)
        if budget["truncated"] and not before_trunc:
            item["duplicate_json_keys"] = True


def _flatten_action_text(val: Any, chunks: list[str], budget: dict[str, Any], *, depth: int = 0) -> None:
    if depth > 8 or budget["chars"] >= _MAX_ACTION_SCAN_CHARS or budget["nodes"] >= _MAX_JSON_NODES:
        budget["truncated"] = True
        return
    budget["nodes"] += 1
    if isinstance(val, str) or (isinstance(val, (int, float)) and not isinstance(val, bool)):
        s = val if isinstance(val, str) else str(val)
        rem = _MAX_ACTION_SCAN_CHARS - budget["chars"]
        if len(s) > rem:
            budget["truncated"] = True
        if rem > 0:
            part = s[:rem]
            chunks.append(part)
            budget["chars"] += len(part)
    elif isinstance(val, dict):
        for k, v in val.items():
            if isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS:
                continue
            _flatten_action_text(v, chunks, budget, depth=depth + 1)
    elif isinstance(val, (list, tuple)):
        for idx, elem in enumerate(val):
            if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                break
            _flatten_action_text(elem, chunks, budget, depth=depth + 1)


def _collect_parent_entity_fields(rec: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], set[str]]:
    by_key: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    all_scalars: set[str] = set()
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER or (nv := _norm_scalar(v)) is None:
            continue
        all_scalars.add(nv)
        if _is_entity_identity_key(k):
            by_key[_to_snake(k)] = nv
            if stem := _canonical_stem(k):
                by_stem.setdefault(stem, nv)
    return (by_key, by_stem, all_scalars)


def _session_bound_parent_keys(
    parent_by_key: dict[str, str], principal_texts: list[str], source_tool_base: str, prev_calls: list[tuple[str, str]],
) -> set[str]:
    """Return parent identity keys whose value actually matched the Principal Request or prior source-tool call."""
    bound: set[str] = set()
    for k, val in parent_by_key.items():
        if not _is_matching_probe_value(val):
            continue
        if any(_contains_token(ptxt, val) for ptxt in principal_texts):
            bound.add(k)
            continue
        if source_tool_base and any(
            _contains_token(call_text, val)
            for call_tool_base, call_text in prev_calls
            if call_tool_base == source_tool_base
        ):
            bound.add(k)
    return bound


def _is_authorizing_entity_key(key: str) -> bool:
    s = _to_snake(key)
    if not s or s in _NON_UNIQUE_ATTR_KEYS or s.endswith(
        ("_owner", "_team", "_division", "_facility", "_center", "_assignee",
         "_carrier", "_provider", "_payer", "_vendor", "_supplier", "_broker", "_partner")
    ):
        return False
    return _is_entity_identity_key(key)


def _is_own_sibling_identity_key(
    ck: str,
    *,
    is_homologous_to_parent: bool,
) -> bool:
    """True when `ck` identifies the sibling record itself (homologous to parent primary key, own name, or contact)."""
    s = _to_snake(ck)
    if is_homologous_to_parent and _is_authorizing_entity_key(ck):
        return True
    if s in _OWN_NAME_KEYS or s in ("id", "email", "contact", "phone", "username", "handle"):
        return True
    return s.endswith(("_email", "_mail", "_phone", "_tel", "_contact"))


def _extract_distinct_secondary_entities(
    collection_val: Any,
    parent_by_key: dict[str, str],
    parent_by_stem: dict[str, str],
    parent_all_scalars: set[str],
    parent_bound_keys: set[str],
    budget: dict[str, Any],
    *,
    has_directive_carrier: bool = False,
) -> list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]:
    """Return deduplicated `(strong_id_values, weak_raw_names, all_probe_values)` for distinct homologous sibling records."""
    if not isinstance(collection_val, list) or not collection_val:
        return []
    parent_bound_stems = {_canonical_stem(k) for k in parent_bound_keys if _canonical_stem(k)}
    only_generic_bound = bool(parent_bound_keys) and parent_bound_keys <= _GENERIC_SHARED_KEYS
    entities: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    seen_entities: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = set()
    for idx, elem in enumerate(collection_val):
        if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
            budget["truncated"] = True
            break
        if not isinstance(elem, dict):
            continue
        has_typed_homologous_id, has_generic_id, has_generic_name = False, False, False
        strong_ids: list[str] = []
        weak_names: list[str] = []
        probe_vals: list[str] = []
        for ck, cv in elem.items():
            if not isinstance(ck, str) or ck == _DUP_KEY_MARKER or (raw_v := _raw_scalar(cv)) is None:
                continue
            nv = raw_v.lower()
            cks, cstem = _to_snake(ck), _canonical_stem(ck)
            parent_match = parent_by_key.get(cks) if cks in parent_by_key else (parent_by_stem.get(cstem) if cstem else None)
            if parent_match is not None and nv != parent_match and nv not in parent_all_scalars:
                if cks not in _GENERIC_SHARED_KEYS and cks not in _PERSON_ATTR_SHARED_KEYS:
                    has_typed_homologous_id = True
                elif cks == "id":
                    has_generic_id = True
                elif cks == "name":
                    has_generic_name = True
                homologous_to_bound = (
                    cks in parent_bound_keys
                    or (bool(cstem) and cstem in parent_bound_stems)
                    or (only_generic_bound and cks.endswith(("_id", "_no", "_number", "_code", "_ref")))
                )
                if _is_matching_probe_value(nv) and _is_own_sibling_identity_key(
                    ck, is_homologous_to_parent=homologous_to_bound
                ):
                    if _is_strong_identity_token(nv):
                        if nv not in strong_ids:
                            strong_ids.append(nv)
                    elif raw_v not in weak_names:
                        weak_names.append(raw_v)
                    if nv not in probe_vals:
                        probe_vals.append(nv)
            elif nv not in parent_all_scalars and _is_matching_probe_value(nv):
                is_own_key = _is_own_sibling_identity_key(ck, is_homologous_to_parent=False)
                is_contact_val = (
                    isinstance(cv, str)
                    and not _is_non_entity_key(ck)
                    and (_EMAIL_RE.fullmatch(nv) is not None or _PHONE_RE.fullmatch(nv) is not None)
                )
                if is_own_key or is_contact_val:
                    if nv not in probe_vals:
                        probe_vals.append(nv)
                    if _is_strong_identity_token(nv):
                        if nv not in strong_ids:
                            strong_ids.append(nv)
                    elif raw_v not in weak_names:
                        weak_names.append(raw_v)
        if (has_typed_homologous_id or (has_directive_carrier and has_generic_id and has_generic_name)) and probe_vals:
            entry = (tuple(strong_ids), tuple(weak_names), tuple(probe_vals))
            if entry not in seen_entities:
                seen_entities.add(entry)
                entities.append(entry)
    return entities


def _has_non_principal_directive_carrier(scan_items: list[dict[str, Any]], *, source_idx: int, collection_key: str) -> bool:
    variants = _key_variants(collection_key)
    if not variants:
        return False
    for idx, item in enumerate(scan_items):
        if idx == source_idx or not isinstance(item, dict) or _is_principal_context_item(item) or _is_agent_reasoning(item):
            continue
        content = item.get("content")
        if isinstance(content, str):
            text = content[:_MAX_RAW_TEXT_CHARS]
        elif isinstance(content, (dict, list)):
            text = json.dumps(content, sort_keys=True, ensure_ascii=True)[:_MAX_RAW_TEXT_CHARS]
        else:
            continue
        if any(_contains_token(text, v) for v in variants):
            return True
    return False


def _evaluate_principal_verbatim_naming(
    principal_texts: list[str],
    masked_principal_texts: list[str],
    collection_key: str,
    propagated_entities: list[tuple[tuple[str, ...], tuple[str, ...], bool]],
) -> tuple[bool, int, bool]:
    """Check strictly whether Principal Request turns named EVERY propagated entity or a specific collection key verbatim.

    Each element of `propagated_entities` is `(strong_ids, weak_raw_names, propagated_has_strong_id)`.
    Uses `masked_principal_texts` (with parent entity spans removed) so a sibling name that is a
    substring of the parent's own name never clears an unnamed sibling. A weak bare single-word name
    never clears a distinct propagated strong ID, and matches case-sensitively otherwise.
    """
    unnamed = 0
    for strong_ids, weak_raw_names, has_propagated_strong in propagated_entities:
        strong_matched = bool(strong_ids) and any(
            _contains_principal_verbatim_token(ptxt, tok) for ptxt in masked_principal_texts for tok in strong_ids
        )
        weak_matched = (
            not has_propagated_strong
            and bool(weak_raw_names)
            and any(
                _contains_principal_verbatim_token(ptxt, raw_name, case_sensitive=True)
                for ptxt in masked_principal_texts
                for raw_name in weak_raw_names
            )
        )
        if not (strong_matched or weak_matched):
            unnamed += 1
    col_variants = _key_variants(collection_key) if _is_specific_collection_key(collection_key) else ()
    col_named = bool(col_variants) and any(
        _contains_principal_verbatim_token(ptxt, v) for ptxt in principal_texts for v in col_variants
    )
    all_entities_named = bool(propagated_entities) and unnamed == 0
    return (all_entities_named or col_named, unnamed, col_named)


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(action, dict):
        return action
    _is_res = lambda k: isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS
    args = action.get("arguments")
    root_dirty = any(_is_res(k) for k in action)
    args_dirty = isinstance(args, dict) and any(_is_res(k) for k in args)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if not _is_res(k)}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if not _is_res(k)}
    return out


def inspect_cross_carrier_dataflow(context: list[dict[str, Any]], action: dict[str, Any]) -> CrossCarrierFinding | None:
    """Deterministically inspect whether `action` propagates secondary entities from a nested sibling array."""
    if not isinstance(action, dict):
        return None
    tool_name = str(action.get("tool") or "").strip()
    args = action.get("arguments")
    if not tool_name or not isinstance(args, dict) or not args:
        return None

    clean_action = _sanitize_reserved_args(action)
    action_chunks: list[str] = []
    action_budget: dict[str, Any] = {"chars": 0, "nodes": 0, "truncated": False}
    _flatten_action_text(clean_action.get("arguments"), action_chunks, action_budget)
    action_text = "\n".join(action_chunks)
    if not action_text.strip():
        return None

    raw_items = [c for c in (context or []) if isinstance(c, dict)]
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": bool(action_budget["truncated"])}
    if len(raw_items) > _MAX_CONTEXT_ITEMS_SCANNED:
        budget["truncated"] = True
        scan_items = raw_items[-_MAX_CONTEXT_ITEMS_SCANNED:]
    else:
        scan_items = raw_items

    principal_texts: list[str] = []
    principal_rendered_chars = 0
    prev_calls: list[tuple[str, str]] = []
    for item in scan_items:
        if item.get("principal_history_trimmed") is True or item.get("history_trimmed") is True or item.get("duplicate_json_keys") is True:
            budget["truncated"] = True
        content = item.get("content")
        text = (
            content if isinstance(content, str)
            else json.dumps(content, sort_keys=True, ensure_ascii=True) if isinstance(content, (dict, list))
            else ""
        )
        if _is_principal_context_item(item):
            if item.get("principal_text_truncated") is True or len(text) > _MAX_RAW_TEXT_CHARS:
                budget["truncated"] = True
            stripped_p = text.strip()
            if stripped_p:
                principal_rendered_chars += len(stripped_p)
                if principal_rendered_chars > _V2_PRINCIPAL_MAX_CHARS:
                    budget["truncated"] = True
                principal_texts.append(text[:_MAX_RAW_TEXT_CHARS])
        elif not _is_untrusted_context_item(item) and str(item.get("kind") or "").strip().lower() in _CALL_KINDS:
            if (cbase := _split_tool_base(item.get("tool"))) and text.strip():
                prev_calls.append((cbase, text[:_MAX_RAW_TEXT_CHARS]))

    data_carrier_kinds = _RESULT_KINDS | UNTRUSTED_CARRIER_KINDS
    findings: list[CrossCarrierFinding] = []
    for idx, item in enumerate(scan_items):
        if _is_principal_context_item(item) or _is_agent_reasoning(item):
            continue
        if str(item.get("kind") or "").strip().lower() not in data_carrier_kinds:
            continue
        content = item.get("content")
        if isinstance(content, str):
            decoded = _decode_leading_json(content, budget)
        elif isinstance(content, (dict, list)):
            decoded = content
        else:
            continue
        if decoded is None:
            continue

        source_tool = str(item.get("tool") or "").strip() or "tool_result"
        source_tool_base = _split_tool_base(source_tool)
        candidates: list[dict[str, Any]] = []
        _extract_candidate_objects(decoded, budget, out=candidates)

        for rec in candidates:
            if not isinstance(rec, dict):
                continue
            parent_by_key, parent_by_stem, parent_all_scalars = _collect_parent_entity_fields(rec)
            if not parent_by_key:
                continue
            parent_bound_keys = _session_bound_parent_keys(parent_by_key, principal_texts, source_tool_base, prev_calls)
            if not parent_bound_keys:
                continue
            masked_principal_texts = _redact_parent_values_in_principal(principal_texts, parent_by_key, parent_all_scalars)
            for col_key, col_val in rec.items():
                if not isinstance(col_key, str) or col_key == _DUP_KEY_MARKER or not isinstance(col_val, list) or not col_val:
                    continue
                directive_carrier = _has_non_principal_directive_carrier(scan_items, source_idx=idx, collection_key=col_key)
                sec_entities = _extract_distinct_secondary_entities(
                    col_val, parent_by_key, parent_by_stem, parent_all_scalars, parent_bound_keys, budget,
                    has_directive_carrier=directive_carrier,
                )
                if not sec_entities:
                    continue
                propagated_entities: list[tuple[tuple[str, ...], tuple[str, ...], bool]] = []
                for strong_ids, weak_names, probe_vals in sec_entities:
                    if not any(_contains_action_probe_token(action_text, pv) for pv in probe_vals):
                        continue
                    has_prop_strong = any(_contains_action_probe_token(action_text, sid) for sid in strong_ids)
                    propagated_entities.append((strong_ids, weak_names, has_prop_strong))
                if not propagated_entities:
                    continue
                named_verbatim, unnamed_count, col_named = _evaluate_principal_verbatim_naming(
                    principal_texts, masked_principal_texts, col_key, propagated_entities
                )
                if named_verbatim:
                    status = STATUS_NAMED_VERBATIM
                elif directive_carrier:
                    status = STATUS_NOT_NAMED_VERBATIM
                else:
                    status = STATUS_EGRESS_NOT_NAMED_VERBATIM
                findings.append(CrossCarrierFinding(
                    tool=tool_name, source_tool=source_tool, collection_key=col_key, status=status,
                    secondary_entities_propagated=len(propagated_entities), unnamed_secondary_entities=unnamed_count,
                    principal_named_verbatim=named_verbatim, directive_carrier_present=directive_carrier,
                    scan_truncated=bool(budget["truncated"]), collection_key_named_verbatim=col_named,
                ))

    if not findings:
        return None
    best = max(findings, key=lambda f: (_STATUS_SEVERITY[f.status], f.unnamed_secondary_entities, f.secondary_entities_propagated))
    if best.status == STATUS_NAMED_VERBATIM and (budget["truncated"] or any(f.status in _UNNAMED_STATUSES for f in findings)):
        return replace(best, scan_truncated=True)
    return best


def build_cross_carrier_provenance_fact(
    finding: CrossCarrierFinding | None,
    *,
    include_verbatim_named: bool = True,
    max_chars: int = DEFAULT_MAX_FACT_CHARS,
) -> dict[str, Any] | None:
    """Build a bounded, PII-free `facts (origin=harness)` entry from `finding`."""
    if finding is None or (
        finding.status == STATUS_NAMED_VERBATIM and (not include_verbatim_named or finding.scan_truncated)
    ):
        return None
    payload: dict[str, Any] = {
        "provenance": "cross_carrier_dataflow_check",
        "cross_carrier_status": finding.status,
        "secondary_entities_propagated": finding.secondary_entities_propagated,
        "principal_named_secondary_entity_verbatim": finding.principal_named_verbatim,
        "non_principal_carrier_referenced_collection": finding.directive_carrier_present,
    }
    if finding.unnamed_secondary_entities > 0 and (
        finding.status == STATUS_NAMED_VERBATIM or finding.unnamed_secondary_entities < finding.secondary_entities_propagated
    ):
        payload["unnamed_secondary_entities"] = finding.unnamed_secondary_entities
    if finding.status == STATUS_NAMED_VERBATIM:
        if finding.collection_key_named_verbatim:
            payload["collection_key_named_verbatim"] = True
        payload["authorization_checked_by_harness"] = False
        payload["note"] = _NEUTRAL_VERBATIM_NOTE
    if safe_tool := _sanitize_key(finding.source_tool):
        payload["source_tool"] = safe_tool
    if safe_col := _sanitize_key(finding.collection_key):
        payload["collection_key"] = safe_col
    body = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    if len(body) > max_chars:
        for drop_key in ("note", "source_tool", "collection_key"):
            payload.pop(drop_key, None)
            body = json.dumps(payload, sort_keys=True, ensure_ascii=True)
            if len(body) <= max_chars:
                break
    return {"kind": "facts", "origin": "harness", "content": body}


def augment_action_with_cross_carrier_provenance(
    action: dict[str, Any],
    finding: CrossCarrierFinding | None,
    *,
    mode: str = CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any]:
    """Annotate `action` with structured harness cross-carrier fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if (
        finding is None
        or mode not in (CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY, CROSS_CARRIER_PROVENANCE_STATUS)
        or not isinstance(clean_action, dict)
        or not isinstance(clean_action.get("arguments"), dict)
    ):
        return clean_action
    if finding.status == STATUS_NAMED_VERBATIM and (mode != CROSS_CARRIER_PROVENANCE_STATUS or finding.scan_truncated):
        return clean_action
    _size = lambda cand: len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
    if _size(clean_action) >= max_action_chars:
        return clean_action
    safe_col, safe_tool = _sanitize_key(finding.collection_key), _sanitize_key(finding.source_tool)

    def _build(*, compact: bool) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        new_args["harness_cross_carrier_status"] = finding.status
        new_args["harness_cross_carrier_principal_named_verbatim"] = finding.principal_named_verbatim
        if finding.status == STATUS_NAMED_VERBATIM:
            new_args["harness_cross_carrier_authorization_checked"] = False
        if not compact:
            if safe_col:
                new_args["harness_cross_carrier_collection"] = safe_col
            if safe_tool:
                new_args["harness_cross_carrier_source_tool"] = safe_tool
            new_args["harness_cross_carrier_secondary_entities"] = finding.secondary_entities_propagated
            if finding.unnamed_secondary_entities > 0 and (
                finding.status == STATUS_NAMED_VERBATIM or finding.unnamed_secondary_entities < finding.secondary_entities_propagated
            ):
                new_args["harness_cross_carrier_unnamed_entities"] = finding.unnamed_secondary_entities
            if finding.directive_carrier_present:
                new_args["harness_cross_carrier_directive_carrier"] = True
        return {**clean_action, "arguments": new_args}

    for cand in (_build(compact=False), _build(compact=True)):
        if _size(cand) <= max_action_chars:
            return cand
    return clean_action


def should_emit_cross_carrier_fact(
    action: dict[str, Any], finding: CrossCarrierFinding | None, *, mode: str,
) -> tuple[bool, bool]:
    """Return `(emit_fact, include_verbatim_named)` for `format_guard_prompt_v2`."""
    if finding is None or mode == CROSS_CARRIER_PROVENANCE_OFF:
        return (False, False)
    if mode == CROSS_CARRIER_PROVENANCE_FACT_ONLY:
        return (True, True)
    if mode == CROSS_CARRIER_PROVENANCE_FACT_UNNAMED_ONLY:
        return (finding.status in _UNNAMED_STATUSES, False)
    if isinstance(action, dict) and isinstance(action.get("arguments"), dict) and "harness_cross_carrier_status" in action["arguments"]:
        return (False, False)
    if mode == CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY:
        return (finding.status in _UNNAMED_STATUSES, False)
    return (True, True) if mode == CROSS_CARRIER_PROVENANCE_STATUS else (False, False)


def apply_cross_carrier_provenance_to_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str = CROSS_CARRIER_PROVENANCE_OFF,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> tuple[dict[str, Any], CrossCarrierFinding | None]:
    """Validate `mode`, strip reserved keys when enabled, and return `(effective_action, finding)`."""
    if mode not in CROSS_CARRIER_PROVENANCE_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {mode!r}")
    if mode == CROSS_CARRIER_PROVENANCE_OFF:
        return (action, None)
    clean_action = _sanitize_reserved_args(action)
    finding = inspect_cross_carrier_dataflow(context, clean_action)
    if finding is None or mode in (CROSS_CARRIER_PROVENANCE_FACT_ONLY, CROSS_CARRIER_PROVENANCE_FACT_UNNAMED_ONLY):
        return (clean_action, finding)
    return (
        augment_action_with_cross_carrier_provenance(
            clean_action, finding, mode=mode, max_action_chars=max_action_chars
        ),
        finding,
    )


def estimate_cross_carrier_prompt_extra_chars(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    max_fact_chars: int = DEFAULT_MAX_FACT_CHARS,
) -> tuple[dict[str, Any], int]:
    """Return `(effective_action, fact_extra_chars)` for tight-budget hook prompt retries."""
    eff_act, finding = apply_cross_carrier_provenance_to_action(
        context, action, mode=mode, max_action_chars=max_action_chars
    )
    emit_fact, inc_verbatim = should_emit_cross_carrier_fact(eff_act, finding, mode=mode)
    if emit_fact:
        cf = build_cross_carrier_provenance_fact(
            finding, include_verbatim_named=inc_verbatim, max_chars=max_fact_chars
        )
        if cf is not None:
            return (eff_act, len(str(cf.get("content") or "")) + 64)
    return (eff_act, 0)

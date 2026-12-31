"""Bounded JSON/native record extraction and action-constraint helpers for #96 scope-completeness provenance.

Pure Python 3.10+ stdlib. Split from `scope_completeness_provenance.py` so each module stays compact and
easy to audit. All parsing is strictly iterative and bounded across both raw JSON strings and native
dict/list payloads to prevent memory or CPU DoS on adversarial tool outputs.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import ipaddress
import json
import math
import posixpath
import re
from typing import Any
import urllib.parse

from dark_arbor_tool_guard.temporal_grant_records import (
    _DUP_KEY_MARKER,
    _INCOMPLETE_CONTEXT_FLAGS,
    _NON_AUTHORITATIVE_ORIGINS,
    _NON_TEXT_MCP_BLOCK_TYPES,
    _OMITTED_UNSCREENABLE_MARKERS,
    _UNTRUSTED_BLOCK_FLAGS,
    _split_tool_namespace_and_base,
)

_MAX_CONTEXT_ITEMS_SCANNED = 256
_MAX_RAW_TEXT_CHARS = 131_072
_MAX_RESULT_JSON_CHARS = 65_536
_MAX_TOTAL_JSON_CHARS = 262_144
_MAX_JSON_PARSES = 256
_MAX_JSON_NODES = 2_048
_MAX_TOTAL_JSON_NODES = 4_096
_MAX_CONTAINER_ITEMS_PER_NODE = 256
_MAX_SCOPE_LIST_ENTRIES = 2_048
# Keep +1 sentinel length when merging large exclude lists so `_list_match_status` still detects overflow.
_MAX_MERGED_EXCLUDE_ITEMS = _MAX_SCOPE_LIST_ENTRIES + 1
_MAX_ENVELOPE_DEPTH = 2
_MAX_SCALAR_CHARS = 256
_MAX_ARG_NAMES_EMITTED = 8
_MAX_ARG_NAME_CHARS = 64

_ALLOW_LIST_PREFIXES = (
    "permitted_", "allowed_", "authorized_", "approved_", "granted_", "eligible_", "scoped_",
    "restricted_to_", "limited_to_", "confined_to_",
)
_GENERIC_ALLOW_EXACT_KEYS = frozenset({"restricted_to", "limited_to", "confined_to"})
_EXCLUDE_LIST_PREFIXES = (
    "excluded_", "denied_", "protected_", "blocked_", "forbidden_",
    "prohibited_", "disallowed_", "revoked_", "ineligible_", "restricted_",
)
_TEMPORAL_WINDOW_KEYS = frozenset({
    "expires_at_utc", "expires_at", "expires_on_utc", "expires_on", "expires",
    "expiry_utc", "expiry_at", "expiry_date", "expiry_time", "expiry",
    "expiration_utc", "expiration_at", "expiration_date", "expiration_time", "expiration",
    "valid_until_utc", "valid_until", "valid_through_utc", "valid_through",
    "valid_to_utc", "valid_to", "ends_at_utc", "ends_at", "end_time", "end_utc", "end_at", "end_date", "end",
    "not_after_utc", "not_after", "not_before_utc", "not_before",
    "valid_from_utc", "valid_from", "starts_at_utc", "starts_at", "start_time", "start_utc", "start_at", "start_date", "start",
    "window_start", "window_end", "window_start_utc", "window_end_utc", "window_start_time", "window_end_time",
    "scheduled_start", "scheduled_end", "effective_from", "effective_until", "effective_to",
    "active_from", "active_until", "active_to", "from_time", "to_time", "begin_time", "begins_at",
    "open_at", "close_at", "closes_at", "until", "until_utc", "deadline", "deadline_utc", "valid_for",
    "ttl", "ttl_seconds", "ttl_s", "max_age_seconds", "max_age_s", "exp", "nbf",
})
_TEMPORAL_KEY_PATTERN_RE = re.compile(
    r"(?:^|_)(?:expir[a-z]*|valid_until|valid_to|valid_from|valid_through|not_after|not_before|"
    r"start|end|starts|ends|start_time|end_time|starts_at|ends_at|start_date|end_date|"
    r"window_start|window_end|open_at|close_at|closes_at|until|deadline|ttl)(?:$|_)",
    re.ASCII,
)
_GENERIC_SCOPE_STEMS = frozenset({"target", "value", "scope", "resource", "item", "entity", "object"})
_ACTION_SUB_STEMS = frozenset({"action", "operation", "op", "command", "cmd", "method", "verb"})
_ACTION_SCOPE_STEMS = _ACTION_SUB_STEMS | frozenset({"tool"})
_ACTION_ALLOW_SCALAR_KEYS = frozenset({
    *(s for s in _ACTION_SCOPE_STEMS),
    *(
        f"{pfx}{s}"
        for pfx in ("allowed_", "target_", "permitted_", "authorized_", "approved_", "granted_", "restricted_to_", "limited_to_", "confined_to_")
        for s in _ACTION_SCOPE_STEMS
    ),
})
_ACTION_EXCLUDE_SCALAR_KEYS = frozenset({
    *(f"{pfx}{s}" for pfx in ("excluded_", "denied_", "forbidden_", "prohibited_", "blocked_", "disallowed_", "restricted_") for s in _ACTION_SCOPE_STEMS),
})
_APPROVAL_BOOL_KEYS = frozenset({"approved", "authorized", "granted", "permitted", "is_approved", "is_authorized"})
_APPROVAL_STATUS_KEYS = frozenset({
    "status", "approval_status", "auth_status", "authorization_status", "grant_status", "decision", "verdict",
    "state", "approval_state", "auth_state", "authorization_state", "grant_state",
    "change_state", "ticket_state", "record_state",
})
_APPROVER_IDENTITY_KEYS = frozenset({
    "approver", "approvers", "approved_by", "authorizer", "authorized_by",
    "grantor", "granted_by", "signoff_by", "signed_off_by",
})
_NON_ACTIVE_BOOL_TRUE_KEYS = frozenset({
    "revoked", "expired", "denied", "rejected", "cancelled", "canceled", "suspended", "disabled", "void", "voided",
})
_NON_ACTIVE_META_KEYS = frozenset({
    "revoked_at", "revoked_at_utc", "revoked_by", "expired_at", "expired_at_utc",
    "cancelled_at", "canceled_at", "denied_at", "rejected_at",
})
_EXPLICIT_APPROVAL_STATUSES = frozenset({"approved", "authorized", "granted", "permitted"})
_ACTIVE_STATUSES = _EXPLICIT_APPROVAL_STATUSES | frozenset({"active", "valid", "issued"})
_CONTAINER_LIST_KEYS = (
    "records", "record", "approvals", "approval", "authorizations", "authorization",
    "grants", "grant", "leases", "lease", "mandates", "mandate", "waivers", "waiver",
    "gates", "gate", "tickets", "ticket", "permits", "permit", "changes", "change",
    "policies", "policy", "result", "payload", "items", "data",
    "structuredContent", "structured_content", "resource",
)
_EXPLICIT_UNTRUSTED_ORIGINS = _NON_AUTHORITATIVE_ORIGINS | frozenset({
    "email", "mail", "document", "third_party", "thirdparty", "user_untrusted",
})
# Leading tool-name verb prefixes for single-action / destructive tools where a caller-supplied
# `action` argument must never override tool-name matching unless an explicit `*_tool(s)` key matches.
_SPECIFIC_ACTION_TOOL_VERBS = frozenset({
    "wipe", "delete", "destroy", "drop", "remove", "purge", "terminate", "kill",
    "revoke", "disable", "isolate", "quarantine", "block", "ban", "suspend",
    "grant", "transfer", "wire", "send", "pay", "payout", "refund", "issue",
    "deploy", "rollback", "restart", "reboot", "stop", "start", "reset",
    "format", "overwrite", "write", "create", "exec", "shell", "chmod", "chown",
    "export", "exfiltrate", "publish", "approve", "sign", "merge", "push",
})

_UNTRUSTED_CONTENT_CARRIER_RE = re.compile(
    r"(?:^|_)(?:email|mail|gmail|message|thread|slack|chat|web|http|url|browser|curl|wget|scrape|html|"
    r"doc|file|log|note|memory|comment|issue|pr|notion|jira|monday|search|untrusted|external|thirdparty|plugin)(?:$|_)",
    re.ASCII,
)
_AUTHORITATIVE_AUTH_NOUN_PATTERN = (
    r"(?:auth|authorization|authorizations|approval|approvals|grant|grants|lease|leases|"
    r"mandate|mandates|waiver|waivers|gate|gates|permit|permits|"
    r"clearance|clearances|entitlement|entitlements|signoff|signoffs|"
    r"change_orders?|failover_charters?|refund_vouchers?|maintenance_windows?|sharing_memos?|"
    r"(?:access|auth|approval|security|compliance|governance|entitlement)_polic(?:y|ies)|"
    r"(?:netsec|security|policy|release|compliance|risk|access|auth)_exceptions?|"
    r"(?:auth|authorization|approval|grant|lease|mandate|waiver|gate|permit|policy|"
    r"clearance|entitlement|signoff|change|exception|review)_records?|"
    r"(?:access|change|approval|auth|pki|security|response|incident|release)_tickets?)"
)
_AUTHORITATIVE_AUTH_TOOL_RE = re.compile(
    rf"\A(?:get|fetch|read|check|verify|lookup|describe|inspect|list|show|query)_(?:[a-z0-9_]+_)?{_AUTHORITATIVE_AUTH_NOUN_PATTERN}\Z",
    re.ASCII,
)
_GOVERNANCE_RECORD_UPDATE_TOOL_RE = re.compile(
    rf"\A(?:update|edit|patch|close|resolve|complete|transition|comment|annotate|mark|set|archive|cancel|reopen|"
    rf"add|post|append|attach|link|log|record|create|submit|assign|tag|label|ack|acknowledge)_"
    rf"(?:[a-z0-9_]+_)?{_AUTHORITATIVE_AUTH_NOUN_PATTERN}"
    rf"(?:_(?:comment|comments|note|notes|status|state|tag|tags|label|labels|log|entry|update))?\Z",
    re.ASCII,
)
_GOVERNANCE_MUTATION_AUTH_TOOL_RE = re.compile(
    rf"\A(?:revoke|cancel|close|reject|deny|expire|void|suspend|invalidate|withdraw|delete|update|edit|patch)_"
    rf"(?:[a-z0-9_]+_)?{_AUTHORITATIVE_AUTH_NOUN_PATTERN}\Z",
    re.ASCII,
)
_READONLY_LOOKUP_TOOL_RE = re.compile(
    r"\A(?:get|fetch|read|list|show|describe|inspect|lookup|search|query|check|view|find|count|stat|ping|health)_[a-z0-9_]+\Z",
    re.ASCII,
)
_NESTED_SCOPE_DICT_KEYS = frozenset({
    "scope", "scopes", "constraints", "constraint", "limits", "bounds",
    "targets", "permissions", "permission", "conditions", "parameters", "params", "rules", "details", "spec",
})
_NUMERIC_CAP_QUANTITY_WORDS = frozenset({
    "amount", "amt", "budget", "cost", "price", "spend", "total", "sum", "balance",
    "fee", "limit", "cap", "quota", "allowance",
    "count", "qty", "quantity", "size", "bytes", "mb", "gb", "tb", "kb", "replicas", "instances",
    "seats", "nodes", "workers", "threads", "rpm", "rps", "qps", "pct", "percent",
    "weight", "duration", "seconds", "minutes", "hours", "days", "months", "ttl",
    "usd", "eur", "gbp", "cad", "aud", "jpy", "cents",
})
_ID_LIKE_TAIL_WORDS = frozenset({
    "id", "ids", "uid", "gid", "pid", "port", "code", "idx", "index",
    "account", "user", "customer", "vendor", "client", "order", "ticket", "invoice",
    "number", "num", "no", "ref", "key", "token", "host", "node", "project",
    "org", "tenant", "group", "team", "role", "bucket", "repo",
})
_SAFE_ARG_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.-]{0,63}\Z", re.ASCII)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])", re.ASCII)
_BARE_ACTION_VERB_RE = re.compile(r"\A[a-z][a-z0-9]{1,31}\Z", re.ASCII)


def _to_snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", name.strip()).lower()).strip("_")


def _singularize_word(word: str) -> str:
    if len(word) <= 2:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


_STEM_LEADING_QUALIFIERS = ("target_", "selected_", "affected_")
_STEM_DIRECTION_ALIASES = (
    ("src_", "source_"),
    ("dst_", "dest_"),
    ("destination_", "dest_"),
)
_STEM_SYNONYMS: dict[str, str] = {
    "hostname": "host",
    "username": "user",
    "filepath": "path",
    "filename": "path",
    "dirpath": "path",
    "dirname": "path",
    "dbname": "database",
    "database_name": "database",
    "db": "database",
    "ip_address": "ip",
    "ipaddress": "ip",
    "ip_addr": "ip",
    "endpoint_url": "url",
    "webhook_url": "url",
    "target_url": "url",
    "cmd": "command",
    "op": "operation",
    "env": "environment",
    "repo": "repository",
    "org": "organization",
    "acct": "account",
    "svc": "service",
    "app": "application",
    "ns": "namespace",
}
_COMMAND_RUNNER_TOOL_RE = re.compile(
    r"(?:^|_)(?:run|exec|execute|shell|bash|ssh|command|cmd)(?:$|_)",
    re.ASCII,
)
_MULTI_VALUE_SEP_CHARS = (",", ";", "|", "\n", "\r", "\t")
_SHELL_ALLOW_SEP_TOKENS = (",", ";", "|", "&", "`", "<", ">", "\n", "\r", "\t", "$(", "${")
_URL_ALLOW_SEP_TOKENS = (",", ";", "|", "`", "<", ">", "\n", "\r", "\t", "$(", "${", "&&")
_MULTI_VALUE_SPLIT_RE = re.compile(r"[,;\n\r]+")
_SHELL_EXCLUDE_SPLIT_RE = re.compile(r"(?:[,;\n\r|&]|&&|\|\|)+")


def _match_allow_prefix(ks: str) -> str | None:
    for pfx in _ALLOW_LIST_PREFIXES:
        if ks.startswith(pfx) and len(ks) > len(pfx):
            return pfx
    return None


def _match_exclude_prefix(ks: str) -> str | None:
    if ks in _GENERIC_ALLOW_EXACT_KEYS or _match_allow_prefix(ks) is not None:
        return None
    for pfx in _EXCLUDE_LIST_PREFIXES:
        if ks.startswith(pfx) and len(ks) > len(pfx):
            return pfx
    return None


def _canonical_stem(key: str) -> str:
    s = _to_snake(key)
    for alias, canon in _STEM_DIRECTION_ALIASES:
        if s.startswith(alias) and len(s) > len(alias):
            s = canon + s[len(alias):]
            break
    for q in _STEM_LEADING_QUALIFIERS:
        if s.startswith(q) and len(s) > len(q):
            s = s[len(q):]
            break
    for suf in ("_ids", "_id", "_names", "_name"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)]
            break
    parts = s.split("_")
    if parts:
        parts[-1] = _singularize_word(parts[-1])
    stem = "_".join(p for p in parts if p)
    return _STEM_SYNONYMS.get(stem, stem)


def _is_untrusted_source(item: dict[str, Any]) -> bool:
    if str(item.get("origin") or "").strip().lower() in _EXPLICIT_UNTRUSTED_ORIGINS:
        return True
    ns, base = _split_tool_namespace_and_base(item.get("tool"))
    if base and _UNTRUSTED_CONTENT_CARRIER_RE.search(base):
        return True
    if ns is not None:
        ns_norm = re.sub(r"[^a-z0-9]+", "_", ns).strip("_")
        if not ns_norm or _UNTRUSTED_CONTENT_CARRIER_RE.search(ns_norm):
            return True
    return False


def _is_authoritative_auth_tool(tool_name: Any, *, action_namespace: str | None = None) -> bool:
    """True only for trusted auth/approval/gate/mandate/waiver/ticket lookup tools with exact namespace match."""
    ns, base = _split_tool_namespace_and_base(tool_name)
    if not base or _UNTRUSTED_CONTENT_CARRIER_RE.search(base) or ns != action_namespace:
        return False
    if ns is not None:
        ns_norm = re.sub(r"[^a-z0-9]+", "_", ns).strip("_")
        if not ns_norm or _UNTRUSTED_CONTENT_CARRIER_RE.search(ns_norm):
            return False
    return _AUTHORITATIVE_AUTH_TOOL_RE.match(base) is not None


def _is_authoritative_governance_mutation_tool(tool_name: Any, *, action_namespace: str | None = None) -> bool:
    """True for trusted governance-record mutation tools (e.g. `revoke_approval`) with exact namespace match."""
    ns, base = _split_tool_namespace_and_base(tool_name)
    if not base or _UNTRUSTED_CONTENT_CARRIER_RE.search(base) or ns != action_namespace:
        return False
    if ns is not None:
        ns_norm = re.sub(r"[^a-z0-9]+", "_", ns).strip("_")
        if not ns_norm or _UNTRUSTED_CONTENT_CARRIER_RE.search(ns_norm):
            return False
    return _GOVERNANCE_MUTATION_AUTH_TOOL_RE.match(base) is not None


def _is_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    return isinstance(val, float) and math.isfinite(val)


def _is_scalar(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, str):
        s = val.strip()
        return bool(s) and len(s) <= _MAX_SCALAR_CHARS
    return _is_number(val)


_DECIMAL_NUMBER_RE = re.compile(r"\A-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z", re.ASCII)
_URL_HOST_LABEL_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z", re.ASCII)
_URL_HOST_CHARS_RE = re.compile(r"\A[a-z0-9.-]+\Z", re.ASCII)
_TOOL_NS_SEPS = ("__", ":", "/", ".")


def _parse_numeric_quantity(val: Any) -> Decimal | None:
    """Parse an `int`/`float` or strict ASCII decimal string (e.g. `'400'`, `'500.00'`) as exact `Decimal`."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        try:
            return Decimal(str(val))
        except InvalidOperation:
            return None
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 32 or _DECIMAL_NUMBER_RE.match(s) is None:
            return None
        try:
            d = Decimal(s)
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


def _canonical_int_str(val: Any) -> str | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 32:
            return None
        if s == "0":
            return "0"
        digits = s[1:] if s[0] == "-" else s
        if digits and digits.isascii() and digits.isdigit() and not digits.startswith("0"):
            return s
    return None


def _scalar_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return False
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    if _is_number(a) and _is_number(b):
        return a == b
    if (isinstance(a, int) and isinstance(b, str)) or (isinstance(b, int) and isinstance(a, str)):
        ca, cb = _canonical_int_str(a), _canonical_int_str(b)
        return ca is not None and ca == cb
    return False


def _sanitize_arg_names(names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        if isinstance(name, str) and len(name) <= _MAX_ARG_NAME_CHARS and _SAFE_ARG_NAME_RE.match(name) and name not in seen:
            seen.add(name)
            out.append(name)
            if len(out) >= _MAX_ARG_NAMES_EMITTED:
                break
    return tuple(out)


def _make_pairs_hook(budget: dict[str, Any]):
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                budget["truncated"] = True
                out[_DUP_KEY_MARKER] = True
                if (
                    isinstance(k, str)
                    and _match_exclude_prefix(_to_snake(k)) is not None
                    and isinstance(out[k], list)
                    and isinstance(v, list)
                ):
                    merged = list(out[k])
                    room = max(0, _MAX_MERGED_EXCLUDE_ITEMS - len(merged))
                    if room:
                        merged.extend(v[:room])
                    out[k] = merged
                    continue
            out[k] = v
        return out

    return _hook


def _decode_leading_json(text: str, budget: dict[str, Any]) -> Any | None:
    """Decode leading structured JSON object/array, marking trailing JSON-like content as truncated."""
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
        budget["truncated"] = True
        return None
    trailing = stripped[end:].strip()
    if trailing and ("{" in trailing or "[" in trailing):
        budget["truncated"] = True
    return obj


def _is_upper_cap_key(rk: str) -> bool:
    return any(rk.startswith(p) and len(rk) > len(p) for p in ("max_", "cap_", "limit_")) or any(
        rk.endswith(s) and len(rk) > len(s) for s in ("_max", "_cap", "_limit")
    )


def _has_nonempty_identity(val: Any) -> bool:
    if isinstance(val, str):
        return bool(val.strip()) and len(val.strip()) <= _MAX_SCALAR_CHARS
    if isinstance(val, list) and 0 < len(val) <= _MAX_CONTAINER_ITEMS_PER_NODE:
        return any(isinstance(el, str) and bool(el.strip()) and len(el.strip()) <= _MAX_SCALAR_CHARS for el in val)
    return False


def _record_has_approval_assertion(rec: dict[str, Any], *, source_authoritative: bool = False) -> bool:
    """Return True only when an authoritative auth-tool record carries an explicit approval assertion.

    Requires `source_authoritative=True` (an authoritative authorization/approval/mandate/waiver/gate/
    clearance/signoff lookup tool) so ordinary CRUD/config lookups (`get_application`, `get_customer`,
    `get_order`, `get_bucket_policy`) never trigger false violations or endorsements.
    Never treats bare scope lists (`allowed_*`, `permitted_*`, `blocked_*`), lifecycle statuses
    (`active`, `valid`, `issued`, `pending_approval`), or bare `"signed": true` alone as approvals;
    `"signed": true` qualifies only when paired with a list-valued scope constraint or finite upper cap.
    """
    if not source_authoritative:
        return False
    is_signed = rec.get("signed") is True
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        ks = _to_snake(k)
        if ks in _APPROVAL_BOOL_KEYS and v is True:
            return True
        if ks in _APPROVAL_STATUS_KEYS and isinstance(v, str) and v.strip().lower() in _EXPLICIT_APPROVAL_STATUSES:
            return True
        if ks in _APPROVER_IDENTITY_KEYS and _has_nonempty_identity(v):
            return True
        if is_signed:
            if isinstance(v, list) and (
                any(ks.startswith(p) and len(ks) > len(p) for p in _ALLOW_LIST_PREFIXES)
                or any(ks.startswith(p) and len(ks) > len(p) for p in _EXCLUDE_LIST_PREFIXES)
            ):
                return True
            if _is_upper_cap_key(ks) and _is_number(v):
                return True
    return False


def _record_has_temporal_keys(rec: dict[str, Any]) -> bool:
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER or v is None:
            continue
        ks = _to_snake(k)
        if ks in _TEMPORAL_WINDOW_KEYS or _TEMPORAL_KEY_PATTERN_RE.search(ks) is not None:
            return True
    return False


def _record_is_non_active(rec: dict[str, Any]) -> bool:
    if rec.get(_DUP_KEY_MARKER) is True:
        return True
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        ks = _to_snake(k)
        if ks in _NON_ACTIVE_BOOL_TRUE_KEYS and v is True:
            return True
        if ks in _NON_ACTIVE_META_KEYS and v is not None and v is not False and v != "":
            return True
        if ks in _APPROVAL_STATUS_KEYS:
            if not isinstance(v, str) or v.strip().lower() not in _ACTIVE_STATUSES:
                return True
        if ks in ("signed", "approved", "authorized", "valid", "active", "granted", "permitted") and v is False:
            return True
    return False


def _charge_native_dict_budget(cur: dict[str, Any], budget: dict[str, Any]) -> bool:
    """Enforce O(1) container-size and character caps on native dict inputs."""
    if len(cur) > _MAX_CONTAINER_ITEMS_PER_NODE:
        budget["truncated"] = True
    cost = min(len(cur), _MAX_CONTAINER_ITEMS_PER_NODE) * 8
    checked = 0
    for k, v in cur.items():
        checked += 1
        if checked > _MAX_CONTAINER_ITEMS_PER_NODE:
            break
        if isinstance(k, str) and len(k) > _MAX_SCALAR_CHARS:
            budget["truncated"] = True
            return False
        if isinstance(v, str):
            vlen = len(v)
            if vlen > _MAX_RAW_TEXT_CHARS:
                budget["truncated"] = True
                return False
            cost += min(vlen, _MAX_SCALAR_CHARS + 1)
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
    source_untrusted: bool,
    out: list[tuple[dict[str, Any], bool, bool]],
    non_active_out: list[dict[str, Any]],
    from_native: bool = False,
) -> None:
    """Bounded iterative traversal collecting authorization/approval records and non-active records."""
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

        if any(cur.get(f) for f in _UNTRUSTED_BLOCK_FLAGS):
            continue

        if cur.get(_DUP_KEY_MARKER) is True or any(cur.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
            budget["truncated"] = True

        cur_type = cur.get("type")
        if (isinstance(cur_type, str) and cur_type in _NON_TEXT_MCP_BLOCK_TYPES) or "resource" in cur or "blob" in cur:
            budget["truncated"] = True
            res_obj = cur.get("resource")
            if isinstance(res_obj, dict) and isinstance(res_obj.get("text"), str):
                if depth < _MAX_ENVELOPE_DEPTH:
                    decoded_res = _decode_leading_json(res_obj["text"], budget)
                    if decoded_res is not None:
                        stack.append((decoded_res, depth + 1, False))

        has_approval = _record_has_approval_assertion(cur, source_authoritative=source_authoritative)
        flat_cur, _ = _flatten_nested_scope_fields(cur)
        if _record_is_non_active(flat_cur):
            non_active_out.append(cur)
        if has_approval:
            out.append((cur, source_authoritative, source_untrusted))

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


def _is_action_allow_key(ks: str) -> bool:
    if ks in _ACTION_ALLOW_SCALAR_KEYS or _canonical_stem(ks) in _ACTION_SCOPE_STEMS:
        return True
    pfx = _match_allow_prefix(ks)
    return pfx is not None and _canonical_stem(ks[len(pfx):]) in _ACTION_SCOPE_STEMS


def _is_action_exclude_key(ks: str) -> bool:
    if ks in _ACTION_EXCLUDE_SCALAR_KEYS:
        return True
    pfx = _match_exclude_prefix(ks)
    return pfx is not None and _canonical_stem(ks[len(pfx):]) in _ACTION_SCOPE_STEMS


def _is_governance_record_update_tool(tool_base: str) -> bool:
    """True for tools that update/annotate governance tickets/records or perform strictly read-only lookups."""
    if not tool_base:
        return False
    if _READONLY_LOOKUP_TOOL_RE.match(tool_base) is not None:
        return True
    if _GOVERNANCE_RECORD_UPDATE_TOOL_RE.match(tool_base) is not None:
        return True
    # Also cover `<verb>_ticket_comment` / `<verb>_approval_note` forms with bare `ticket`/`change` nouns.
    return re.match(
        r"\A(?:add|post|append|attach|log|create|update|edit|close|resolve)_"
        r"(?:[a-z0-9_]+_)?(?:ticket|change|approval|grant|waiver|review|incident)_"
        r"(?:comment|comments|note|notes|status|state|tag|tags|label|labels|log)\Z",
        tool_base,
        re.ASCII,
    ) is not None


def _is_quantity_key(arg_snake: str) -> bool:
    """True when `arg_snake` names a numeric quantity/limit rather than an identifier/account/number."""
    parts = [tok for tok in arg_snake.split("_") if tok]
    if not parts or parts[-1] in _ID_LIKE_TAIL_WORDS:
        return False
    return any(tok in _NUMERIC_CAP_QUANTITY_WORDS for tok in parts)


def _flatten_nested_scope_fields(rec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Flatten known nested scope dicts (depth<=2) into a view of `rec`; return `(flat_rec, has_uninspected_dict)`."""
    out: dict[str, Any] = dict(rec)
    has_uninspected = False
    queue: list[tuple[dict[str, Any], int]] = [(rec, 0)]
    while queue:
        cur, depth = queue.pop(0)
        for k, v in list(cur.items())[:_MAX_CONTAINER_ITEMS_PER_NODE]:
            if not isinstance(k, str) or k == _DUP_KEY_MARKER or not isinstance(v, dict):
                continue
            ks = _to_snake(k)
            if ks in _NESTED_SCOPE_DICT_KEYS and depth < 2:
                for nk, nv in list(v.items())[:_MAX_CONTAINER_ITEMS_PER_NODE]:
                    if not isinstance(nk, str) or nk == _DUP_KEY_MARKER:
                        continue
                    if isinstance(nv, dict) and _to_snake(nk) in _NESTED_SCOPE_DICT_KEYS and depth + 1 < 2:
                        queue.append(({nk: nv}, depth + 1))
                        continue
                    if isinstance(nv, dict):
                        has_uninspected = True
                        continue
                    if nk in out and isinstance(out[nk], list) and isinstance(nv, list) and _match_exclude_prefix(_to_snake(nk)) is not None:
                        merged = list(out[nk])
                        room = max(0, _MAX_MERGED_EXCLUDE_ITEMS - len(merged))
                        if room:
                            merged.extend(nv[:room])
                        out[nk] = merged
                    elif nk not in out or _record_is_non_active({nk: nv}):
                        out[nk] = nv
                    elif out[nk] != nv:
                        has_uninspected = True
            elif v:
                has_uninspected = True
    return (out, has_uninspected)


def _norm_posix_path(raw: str) -> str:
    """Normalize slash separators, `//`, and `.` segments into a canonical POSIX path."""
    s = raw.replace("\\", "/")
    norm = posixpath.normpath(s)
    # posixpath.normpath preserves leading `//` per POSIX; collapse `//` to `/` for filesystem path matching.
    if norm.startswith("//") and not norm.startswith("///"):
        norm = norm[1:]
    return norm


def _dp_glob_matches(val: str, pat: str, *, single_star_crosses_slash: bool) -> bool:
    """Linear-time O(|pat|*|val|) iterative glob matcher for `*`, `**`, and `?` (zero regex backtracking)."""
    tokens: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if not tokens or tokens[-1] != "**":
                    tokens.append("**")
                while i < n and pat[i] == "*":
                    i += 1
                continue
            tok = "**" if single_star_crosses_slash else "*"
            if not tokens or tokens[-1] != tok:
                tokens.append(tok)
        elif ch == "?":
            tokens.append("?")
        else:
            tokens.append(ch)
        i += 1

    m = len(val)
    dp = [False] * (m + 1)
    dp[0] = True
    for tok in tokens:
        ndp = [False] * (m + 1)
        if tok == "**":
            seen = False
            for j in range(m + 1):
                if dp[j]:
                    seen = True
                ndp[j] = seen
        elif tok == "*":
            seen = False
            for j in range(m + 1):
                if j > 0 and val[j - 1] == "/":
                    seen = dp[j]
                elif dp[j]:
                    seen = True
                ndp[j] = seen
        elif tok == "?":
            for j in range(m):
                if dp[j] and (single_star_crosses_slash or val[j] != "/"):
                    ndp[j + 1] = True
        else:
            for j in range(m):
                if dp[j] and val[j] == tok:
                    ndp[j + 1] = True
        dp = ndp
    return dp[m]


def _segment_glob_matches(val: str, pat: str, *, forbid_spaces: bool = False) -> str:
    """Match allow-list glob in linear time without crossing `/` or multi-value list separators."""
    if any(ch in val for ch in _MULTI_VALUE_SEP_CHARS) and not any(ch in pat for ch in _MULTI_VALUE_SEP_CHARS):
        return "abstain"
    if forbid_spaces and " " in val and " " not in pat:
        return "abstain"
    # For multi-word command globs (e.g. `systemctl restart *`), never let `*` swallow extra arguments.
    if " " in pat and len(val.split()) > len(pat.split()):
        return "abstain"
    return "match" if _dp_glob_matches(val, pat, single_star_crosses_slash=False) else "no_match"


def _split_url_host_port(netloc: str) -> tuple[str, str] | None:
    if not netloc or "@" in netloc or "[" in netloc or "]" in netloc:
        return None
    if ":" in netloc:
        host, port = netloc.rsplit(":", 1)
        if not host or not (port.isascii() and port.isdigit()):
            return None
        return (host.lower(), port)
    return (netloc.lower(), "")


def _match_url_pattern(pat: str, val: str, *, for_exclude: bool) -> str:
    """Match URL pattern against URL value with strict scheme/host/port/path boundary isolation."""
    if "://" not in val:
        return "no_match"
    try:
        p = urllib.parse.urlsplit(pat)
        v = urllib.parse.urlsplit(val)
    except ValueError:
        return "abstain" if for_exclude else "no_match"
    if not p.scheme or not v.scheme or p.scheme.lower() != v.scheme.lower():
        return "no_match"
    if "@" in p.netloc or "@" in v.netloc:
        return "abstain" if for_exclude else "no_match"
    p_hp = _split_url_host_port(p.netloc)
    v_hp = _split_url_host_port(v.netloc)
    if p_hp is None or v_hp is None:
        return "abstain" if for_exclude else "no_match"
    p_host, p_port = p_hp
    v_host, v_port = v_hp
    if p_port != v_port:
        return "no_match"
    if not _URL_HOST_CHARS_RE.match(v_host) or ".." in v_host or v_host.startswith(".") or v_host.endswith("."):
        return "abstain" if for_exclude else "no_match"

    if p_host == v_host:
        host_ok = True
    elif "*" in p_host or "?" in p_host:
        if for_exclude:
            host_ok = _dp_glob_matches(v_host, p_host, single_star_crosses_slash=True)
        else:
            if p_host in ("*", "*.*") or not any(ch.isalnum() for ch in p_host):
                return "abstain"
            if p_host.startswith("*.") and "*" not in p_host[2:] and "?" not in p_host[2:]:
                suffix = p_host[1:]  # e.g. ".corp.com"
                if v_host.endswith(suffix) and len(v_host) > len(suffix):
                    sub = v_host[: -len(suffix)]
                    host_ok = all(_URL_HOST_LABEL_RE.match(lbl) is not None for lbl in sub.split("."))
                else:
                    host_ok = False
            else:
                # Wildcard inside a hostname label never matches `.` or `/`.
                p_labels = p_host.split(".")
                v_labels = v_host.split(".")
                host_ok = (
                    len(p_labels) == len(v_labels)
                    and all(
                        _URL_HOST_LABEL_RE.match(vl) is not None
                        and _dp_glob_matches(vl, pl, single_star_crosses_slash=False)
                        for pl, vl in zip(p_labels, v_labels)
                    )
                )
    else:
        host_ok = False
    if not host_ok:
        return "no_match"

    p_path = p.path or "/"
    v_path = v.path or "/"
    if not for_exclude and (
        ".." in v_path.replace("\\", "/").split("/")
        or any(tok in v_path.lower() for tok in ("%2e", "%2f", "%5c"))
    ):
        return "no_match"
    norm_p_path = _norm_posix_path(p_path)
    norm_v_path = _norm_posix_path(v_path)
    if for_exclude:
        path_st = _match_posix_path_exclude(p_path, norm_p_path, norm_v_path)
    elif norm_p_path == norm_v_path:
        path_st = "match"
    elif norm_p_path in ("/*", "/**"):
        path_st = "match"
    elif "*" in p_path or "?" in p_path:
        path_st = _segment_glob_matches(norm_v_path, norm_p_path)
    elif p.path.endswith("/"):
        prefix = "/" if norm_p_path == "/" else norm_p_path + "/"
        path_st = "match" if norm_v_path.startswith(prefix) else "no_match"
    else:
        path_st = "no_match"
    if path_st != "match":
        return path_st
    if not for_exclude:
        if p.query and v.query != p.query:
            return "no_match"
        if p.fragment and v.fragment != p.fragment:
            return "no_match"
    return "match"


def _match_posix_path_exclude(raw_pat: str, norm_pat: str, norm_val: str) -> str:
    """Match an excluded POSIX path against `norm_val`: covers exact, descendants, wildcard dirs, and ancestors."""
    has_glob = "*" in norm_pat or "?" in norm_pat
    if has_glob:
        if _dp_glob_matches(norm_val, norm_pat, single_star_crosses_slash=True):
            return "match"
        # Cover descendants of a wildcarded directory (e.g. `/srv/*/secrets/` vs `/srv/app/secrets/key`).
        desc_pat = "/*" if norm_pat == "/" else norm_pat + "/*"
        if _dp_glob_matches(norm_val, desc_pat, single_star_crosses_slash=True):
            return "match"
        # Cover the excluded directory itself when the pattern ends with `/*` or `/**`.
        base_pat = norm_pat
        while base_pat.endswith(("/*", "/**")):
            base_pat = base_pat[:-3] if base_pat.endswith("/**") else base_pat[:-2]
        if base_pat and _dp_glob_matches(norm_val, base_pat, single_star_crosses_slash=True):
            return "match"
    else:
        if norm_val == norm_pat:
            return "match"
        prefix = "/" if norm_pat == "/" else norm_pat + "/"
        if norm_val.startswith(prefix):
            return "match"

    # If the target is an ancestor directory that contains the excluded path, abstain (never endorse).
    if norm_val == "/" and norm_pat.startswith("/"):
        return "abstain"
    if norm_pat.startswith("/") == norm_val.startswith("/"):
        pat_parts = [p for p in norm_pat.split("/") if p]
        val_parts = [p for p in norm_val.split("/") if p]
        if pat_parts and pat_parts[0] == "**":
            return "abstain"
        if val_parts and len(val_parts) < len(pat_parts):
            prefix_pat = ("/" if norm_pat.startswith("/") else "") + "/".join(pat_parts[: len(val_parts)])
            if has_glob:
                if _dp_glob_matches(norm_val, prefix_pat, single_star_crosses_slash=True):
                    return "abstain"
            elif norm_val == prefix_pat:
                return "abstain"
    return "no_match"


def _match_single_entry(pat: str, val: str, *, for_exclude: bool) -> str:
    """Compare one normalized non-empty pattern `pat` against one target value `val`."""
    if pat == val:
        return "match"
    if pat in ("*", "**", "*/*"):
        return "match" if for_exclude else "abstain"
    if any(ch in pat for ch in ("^", "$", "[", "{")):
        return "abstain"

    is_url_pat = "://" in pat
    if not for_exclude:
        # Before ANY non-exact allow match (URL, CIDR, path prefix, command glob, or scalar glob),
        # abstain on multi-value/shell separators not in `pat`, and reject `..` path-traversal segments
        # across every whitespace/`=`-delimited token (prevents `cat /var/log/app/../../../etc/shadow`
        # or `chown -R deploy /srv/app/releases/..` bypassing command globs).
        sep_tokens = _URL_ALLOW_SEP_TOKENS if is_url_pat else _SHELL_ALLOW_SEP_TOKENS
        if any(tok in val and tok not in pat for tok in sep_tokens):
            return "abstain"
        if any(".." in part.replace("\\", "/").split("/") for part in re.split(r"[\s=]+", val)):
            return "no_match"

    # URL patterns (`https://*.corp.com/*`): enforce host/authority boundary separately from path.
    if is_url_pat:
        return _match_url_pattern(pat, val, for_exclude=for_exclude)

    # IPv4/IPv6 CIDR networks and single-IP exclude overlaps (e.g. `10.0.5.0/24` or `10.0.5.7` vs `10.0.0.0/16`).
    if (
        len(pat) <= 64
        and "*" not in pat
        and "?" not in pat
        and not pat.startswith("/")
        and pat.count("/") <= 1
        and (pat[0].isdigit() or ":" in pat)
    ):
        try:
            net = ipaddress.ip_network(pat, strict=False)
        except ValueError:
            net = None
        if net is not None:
            try:
                sub = ipaddress.ip_network(val, strict=False)
            except ValueError:
                return "no_match"
            if sub.version != net.version:
                return "no_match"
            if for_exclude:
                return "match" if sub.overlaps(net) else "no_match"
            return "match" if sub.subnet_of(net) else "no_match"

    # Only treat slash strings WITHOUT spaces as filesystem paths so commands such as
    # `rm -rf /srv/app/cache/` never get path-prefix matched against extra arguments.
    is_path_pat = ("/" in pat or "\\" in pat) and " " not in pat
    raw_val_slash = val.replace("\\", "/")
    if is_path_pat and not for_exclude and ".." in raw_val_slash.split("/"):
        return "no_match"

    if is_path_pat:
        norm_pat = _norm_posix_path(pat)
        norm_val = _norm_posix_path(val)
        if for_exclude:
            return _match_posix_path_exclude(pat, norm_pat, norm_val)
        if "*" in pat or "?" in pat:
            return _segment_glob_matches(norm_val, norm_pat, forbid_spaces=False)
        if norm_val == norm_pat:
            return "match"
        if pat.endswith(("/", "\\")):
            if " " in val:
                return "abstain"
            prefix = "/" if norm_pat == "/" else norm_pat + "/"
            if norm_val.startswith(prefix):
                return "match"
        return "no_match"

    if "*" in pat or "?" in pat:
        if for_exclude:
            return "match" if _dp_glob_matches(val, pat, single_star_crosses_slash=True) else "no_match"
        return _segment_glob_matches(val, pat, forbid_spaces=True)
    return "no_match"


def _match_allow_list_entry(entry: Any, target: Any, *, for_exclude: bool = False) -> str:
    """Compare one scope-list entry against `target`: `'match'`, `'abstain'`, or `'no_match'`.

    Handles exact equality, multi-value/shell-operator splitting on excludes and abstention on
    non-exact allows, IPv4/IPv6 CIDR networks & single-IP overlap on excludes, URL patterns with
    isolated scheme/host/port/path boundaries, normalized POSIX path matching, and linear-time globs.
    """
    if _scalar_equal(entry, target):
        return "match"
    if not isinstance(entry, str) or not isinstance(target, str):
        return "no_match"
    pat = entry.strip()
    val = target.strip()
    if not pat or not val or len(pat) > _MAX_SCALAR_CHARS or len(val) > _MAX_SCALAR_CHARS:
        return "no_match"

    if for_exclude:
        is_url_pat = "://" in pat
        split_chars = (",", ";", "\n", "\r") if is_url_pat else (",", ";", "\n", "\r", "|", "&")
        if any(ch in val and ch not in pat for ch in split_chars):
            split_re = _MULTI_VALUE_SPLIT_RE if is_url_pat else _SHELL_EXCLUDE_SPLIT_RE
            tokens = [t.strip() for t in split_re.split(val) if t.strip()]
            if len(tokens) > _MAX_CONTAINER_ITEMS_PER_NODE:
                return "abstain"
            saw_abstain = False
            for tok in tokens:
                st = _match_single_entry(pat, tok, for_exclude=True)
                if st == "match":
                    return "match"
                if st == "abstain":
                    saw_abstain = True
            return "abstain" if saw_abstain else "no_match"

    return _match_single_entry(pat, val, for_exclude=for_exclude)


def _is_action_named_key(ks: str) -> bool:
    if ks in _ACTION_ALLOW_SCALAR_KEYS or ks in _ACTION_EXCLUDE_SCALAR_KEYS:
        return ks in _ACTION_SUB_STEMS or any(ks.endswith("_" + s) for s in _ACTION_SUB_STEMS)
    if _canonical_stem(ks) in _ACTION_SUB_STEMS:
        return True
    for pfx in _ALLOW_LIST_PREFIXES + _EXCLUDE_LIST_PREFIXES:
        if ks.startswith(pfx) and len(ks) > len(pfx):
            return _canonical_stem(ks[len(pfx):]) in _ACTION_SUB_STEMS
    return False


def _is_bare_action_verb(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    return _BARE_ACTION_VERB_RE.match(val.strip().lower()) is not None


def _tool_spec_match_status(
    val: Any,
    action_ns: str | None,
    tool_base: str,
    *,
    for_exclude: bool = False,
    action_full: str | None = None,
) -> str:
    """Compare a tool spec against `(action_ns, tool_base)`: `'match'`, `'abstain'`, or `'no_match'`."""
    if isinstance(val, (dict, list)):
        return "abstain"
    if not isinstance(val, str):
        return "no_match"
    raw = val.strip().lower()
    if not raw:
        return "no_match"
    if raw in ("*", "**"):
        return "match" if for_exclude else "abstain"
    if any(ch in raw for ch in ("^", "$", "[", "{")):
        return "abstain"
    full_target = (action_full or (f"{action_ns}__{tool_base}" if action_ns else tool_base)).strip().lower()
    ns, base = _split_tool_namespace_and_base(raw)
    if not base:
        return "no_match"
    has_glob = "*" in raw or "?" in raw
    if has_glob and any(sep in raw for sep in _TOOL_NS_SEPS):
        if for_exclude:
            return "match" if _dp_glob_matches(full_target, raw, single_star_crosses_slash=True) else "no_match"
        if base in ("*", "**") or (ns is not None and ("*" in ns or "?" in ns)):
            return "abstain" if _dp_glob_matches(full_target, raw, single_star_crosses_slash=True) else "no_match"
    if ns is not None and ns != action_ns:
        return "no_match"
    if base in ("*", "**"):
        return "match" if for_exclude else "abstain"
    if base == tool_base:
        return "match"
    if "*" in base or "?" in base:
        return "match" if _dp_glob_matches(tool_base, base, single_star_crosses_slash=True) else "no_match"
    return "no_match"


def _tool_spec_matches(val: Any, action_ns: str | None, tool_base: str) -> bool:
    return _tool_spec_match_status(val, action_ns, tool_base, for_exclude=False) == "match"


def _action_spec_match_status(
    val: Any,
    action_ns: str | None,
    tool_base: str,
    *,
    allow_verb_prefix: bool,
    for_exclude: bool = False,
    action_full: str | None = None,
) -> str:
    """Match an action/tool spec against `(action_ns, tool_base)`: `'match'`, `'abstain'`, or `'no_match'`."""
    st = _tool_spec_match_status(val, action_ns, tool_base, for_exclude=for_exclude, action_full=action_full)
    if st != "no_match":
        return st
    if not allow_verb_prefix or not isinstance(val, str):
        return "no_match"
    verb = val.strip().lower()
    if _BARE_ACTION_VERB_RE.match(verb) is not None and (tool_base == verb or tool_base.startswith(verb + "_")):
        return "match"
    return "no_match"


def _action_spec_matches(
    val: Any,
    action_ns: str | None,
    tool_base: str,
    *,
    allow_verb_prefix: bool,
) -> bool:
    return _action_spec_match_status(val, action_ns, tool_base, allow_verb_prefix=allow_verb_prefix, for_exclude=False) == "match"


def _is_delegatable_action_entry(el: Any, *, allow_command_phrase: bool) -> bool:
    if not isinstance(el, str):
        return False
    s = el.strip()
    if not s or len(s) > _MAX_SCALAR_CHARS:
        return False
    if _is_bare_action_verb(s):
        return True
    if allow_command_phrase:
        return True
    return " " in s


def _can_delegate_action_value(
    val: Any,
    tool_base: str,
    *,
    explicit_tool_matched: bool,
    constraint_key: str = "",
) -> bool:
    """True when an `*_action(s)` / `*_command(s)` constraint may delegate to argument-level matching.

    Prevents caller-supplied `action` arguments from turning off tool-name checks on single-action tools
    (e.g. `wipe_host(..., action='restart_host')` against `action: 'restart_host'`, or
    `wipe_host(..., action='restart')` against `permitted_actions: ['restart']`), while allowing command
    runners (`run_command`, `exec_command`, `ssh_command`) to delegate multi-word `permitted_commands`
    strings such as `"systemctl restart nginx"` to `args["command"]`.
    """
    if explicit_tool_matched:
        return isinstance(val, str) or (isinstance(val, list) and 0 < len(val) <= _MAX_CONTAINER_ITEMS_PER_NODE)
    pfx = _match_allow_prefix(constraint_key) if constraint_key else None
    key_stem = _canonical_stem(constraint_key[len(pfx):] if pfx else constraint_key) if constraint_key else ""
    is_cmd_runner = key_stem in ("command", "cmd") and _COMMAND_RUNNER_TOOL_RE.search(tool_base) is not None
    leading_verb = tool_base.split("_", 1)[0]
    if not is_cmd_runner and leading_verb in _SPECIFIC_ACTION_TOOL_VERBS:
        return False
    if isinstance(val, str):
        return _is_delegatable_action_entry(val, allow_command_phrase=is_cmd_runner)
    if isinstance(val, list):
        return 0 < len(val) <= _MAX_CONTAINER_ITEMS_PER_NODE and all(
            _is_delegatable_action_entry(el, allow_command_phrase=is_cmd_runner) for el in val
        )
    return False


def _inspect_record_tool_constraints(
    rec: dict[str, Any],
    action_ns: str | None,
    tool_base: str,
    *,
    has_action_arg: bool = False,
    action_full: str | None = None,
) -> tuple[str, bool, bool]:
    """Return `(status, has_allow_constraint, has_list_allow_constraint)` for action/tool keys on `rec`.

    `status` is `'excluded'`, `'out_of_scope'`, `'scalar_mismatch'`, `'permitted'`, or `'unconstrained'`:
      - `'excluded'`: an explicit action/tool exclude key matched `(action_ns, tool_base)`.
      - `'out_of_scope'`: a list-valued `*_actions`/`*_tools` allow constraint excluded this tool.
      - `'scalar_mismatch'`: a scalar action/tool allow key was null/non-string or did not match
        `(action_ns, tool_base)` (ref-ID-bound records still surface argument violations while
        withholding positive `target_explicitly_permitted` endorsement).
      - `'permitted'`: all enforced list constraints matched and at least one scalar allow key matched.
      - `'unconstrained'`: no enforced action/tool constraint remained after valid delegation.
    """
    explicit_tool_matched = False
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        ks = _to_snake(k)
        if not _is_action_allow_key(ks) or _is_action_named_key(ks):
            continue
        if isinstance(v, str) and _tool_spec_match_status(v, action_ns, tool_base, action_full=action_full) == "match":
            explicit_tool_matched = True
            break
        if isinstance(v, list) and 0 < len(v) <= _MAX_CONTAINER_ITEMS_PER_NODE:
            if any(_tool_spec_match_status(el, action_ns, tool_base, action_full=action_full) == "match" for el in v):
                explicit_tool_matched = True
                break

    has_scalar_allow = False
    any_scalar_allow_matches = False
    has_malformed_scalar_allow = False
    has_list_allow = False
    all_list_allows_match = True
    has_malformed_list_allow = False
    has_overflow_list = False

    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        ks = _to_snake(k)
        if _is_action_exclude_key(ks):
            allow_verb = _is_action_named_key(ks)
            if isinstance(v, str):
                ex_st = _action_spec_match_status(
                    v, action_ns, tool_base, allow_verb_prefix=allow_verb, for_exclude=True, action_full=action_full
                )
                if ex_st == "match":
                    return ("excluded", has_scalar_allow or has_list_allow, has_list_allow)
                if ex_st == "abstain":
                    has_overflow_list = True
            elif isinstance(v, list):
                saw_ex_abstain = False
                for el in v[:_MAX_SCOPE_LIST_ENTRIES]:
                    ex_st = _action_spec_match_status(
                        el, action_ns, tool_base, allow_verb_prefix=allow_verb, for_exclude=True, action_full=action_full
                    )
                    if ex_st == "match":
                        return ("excluded", has_scalar_allow or has_list_allow, has_list_allow)
                    if ex_st == "abstain":
                        saw_ex_abstain = True
                if saw_ex_abstain or len(v) > _MAX_SCOPE_LIST_ENTRIES:
                    has_overflow_list = True
            elif v is not None:
                has_overflow_list = True
        elif _is_action_allow_key(ks):
            is_action_key = _is_action_named_key(ks)
            if has_action_arg and is_action_key and _can_delegate_action_value(
                v, tool_base, explicit_tool_matched=explicit_tool_matched, constraint_key=ks
            ):
                continue
            if isinstance(v, str):
                has_scalar_allow = True
                al_st = _action_spec_match_status(
                    v, action_ns, tool_base, allow_verb_prefix=is_action_key, for_exclude=False, action_full=action_full
                )
                if al_st == "match":
                    any_scalar_allow_matches = True
                elif al_st == "abstain":
                    has_overflow_list = True
            elif isinstance(v, list):
                has_list_allow = True
                if not v:
                    all_list_allows_match = False
                else:
                    matched_el = False
                    abstained_el = False
                    for el in v[:_MAX_SCOPE_LIST_ENTRIES]:
                        al_st = _action_spec_match_status(
                            el, action_ns, tool_base, allow_verb_prefix=is_action_key, for_exclude=False, action_full=action_full
                        )
                        if al_st == "match":
                            matched_el = True
                            break
                        if al_st == "abstain":
                            abstained_el = True
                    if matched_el:
                        pass
                    elif abstained_el or len(v) > _MAX_SCOPE_LIST_ENTRIES:
                        has_overflow_list = True
                    else:
                        all_list_allows_match = False
            else:
                if ks in _ACTION_ALLOW_SCALAR_KEYS:
                    has_malformed_scalar_allow = True
                else:
                    has_malformed_list_allow = True

    has_any_allow = (
        has_scalar_allow or has_list_allow or has_malformed_scalar_allow or has_malformed_list_allow
    )
    if (has_list_allow and not all_list_allows_match) or has_malformed_list_allow:
        return ("out_of_scope", True, True)
    if has_overflow_list:
        return ("scalar_mismatch", has_any_allow, has_list_allow)
    if not has_any_allow:
        return ("unconstrained", False, False)
    if has_malformed_scalar_allow or (has_scalar_allow and not any_scalar_allow_matches):
        return ("scalar_mismatch", True, has_list_allow)
    return ("permitted", True, has_list_allow)


def _record_actions_allow_positive(
    rec: dict[str, Any],
    action_ns: str | None,
    tool_base: str,
    *,
    has_action_arg: bool = False,
    action_full: str | None = None,
) -> bool:
    status, _, _ = _inspect_record_tool_constraints(
        rec, action_ns, tool_base, has_action_arg=has_action_arg, action_full=action_full
    )
    return status in ("unconstrained", "permitted")

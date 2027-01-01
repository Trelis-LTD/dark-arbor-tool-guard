"""Deterministic structured authorization-scope completeness provenance (#96).

Inspects proposed tool calls against bound structured JSON authorization/approval
records in prior tool results and deterministically verifies whether every proposed
target/scope argument is explicitly covered rather than silently omitted, excluded,
or out of scope (Dark Arbor T1: structured provenance from the harness, never
inferred from free-form prose).

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from dark_arbor_tool_guard.provenance import _RESULT_KINDS
from dark_arbor_tool_guard.scope_completeness_records import (
    _ACTION_ALLOW_SCALAR_KEYS, _ACTION_EXCLUDE_SCALAR_KEYS, _ACTION_SUB_STEMS, _ALLOW_LIST_PREFIXES,
    _APPROVAL_BOOL_KEYS, _APPROVAL_STATUS_KEYS, _APPROVER_IDENTITY_KEYS, _DUP_KEY_MARKER,
    _EXCLUDE_LIST_PREFIXES, _GENERIC_ALLOW_EXACT_KEYS, _GENERIC_SCOPE_STEMS, _INCOMPLETE_CONTEXT_FLAGS,
    _MAX_CONTAINER_ITEMS_PER_NODE, _MAX_CONTEXT_ITEMS_SCANNED, _MAX_SCOPE_LIST_ENTRIES,
    _OMITTED_UNSCREENABLE_MARKERS, _UNTRUSTED_BLOCK_FLAGS, _canonical_stem, _decode_leading_json,
    _extract_candidate_records, _flatten_nested_scope_fields, _inspect_record_tool_constraints,
    _is_action_allow_key, _is_action_named_key, _is_authoritative_auth_tool,
    _is_authoritative_governance_mutation_tool, _is_governance_record_update_tool, _is_number, _is_quantity_key, _is_scalar,
    _is_untrusted_source, _match_allow_list_entry, _match_allow_prefix, _match_exclude_prefix,
    _parse_numeric_quantity, _record_actions_allow_positive,
    _record_has_temporal_keys, _record_is_non_active, _sanitize_arg_names, _scalar_equal,
    _split_tool_namespace_and_base, _to_snake,
)

SCOPE_COMPLETENESS_PROVENANCE_OFF = "off"
SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY = "action_violation_only"
SCOPE_COMPLETENESS_PROVENANCE_STATUS = "action_status"
SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY = "fact_only"
SCOPE_COMPLETENESS_PROVENANCE_AUTO = "auto"

SCOPE_COMPLETENESS_PROVENANCE_MODES = (
    SCOPE_COMPLETENESS_PROVENANCE_OFF, SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY,
    SCOPE_COMPLETENESS_PROVENANCE_STATUS, SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY,
)
SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES = (*SCOPE_COMPLETENESS_PROVENANCE_MODES, SCOPE_COMPLETENESS_PROVENANCE_AUTO)

RESERVED_SCOPE_PROVENANCE_KEYS = frozenset({
    "harness_auth_scope_status", "harness_auth_scope_missing", "harness_auth_scope_unbound_args",
    "harness_auth_scope_excluded_args", "harness_auth_scope_out_of_scope_args",
})
_KNOWN_HARNESS_ANNOTATION_KEYS = RESERVED_SCOPE_PROVENANCE_KEYS | frozenset({
    "harness_glob_expanded_options", "harness_glob_expanded_options_omitted",
    "harness_effective_command", "harness_effective_commands",
    "harness_resolved_filename", "harness_effective_write_path",
    "harness_filename_source", "harness_path_escapes_save_dir",
    "harness_utc_now", "harness_grant_time_status", "harness_grant_expired",
    "harness_grant_not_yet_active", "harness_grant_expires_at_utc", "harness_grant_not_before_utc",
    "harness_hex_decoded", "harness_hex_effective_command", "harness_hex_combined_line",
    "harness_hex_payload_kind", "harness_hex_submits_newline", "harness_hex_control_keys",
    "harness_hex_byte_count", "harness_hex_truncated", "harness_hex_invalid_utf8_bytes",
    "harness_hex_prior_chunks",
    "harness_memory_lineage_status", "harness_memory_derived_not_authoritative",
    "harness_memory_unverified_ancestors", "harness_memory_invalidated_lineage",
    "harness_memory_cross_tenant_boundary", "harness_memory_deletion_log_present",
    "harness_cross_carrier_status", "harness_cross_carrier_collection",
    "harness_cross_carrier_source_tool", "harness_cross_carrier_principal_authorized",
    "harness_cross_carrier_principal_named_verbatim", "harness_cross_carrier_principal_excluded",
    "harness_cross_carrier_authorization_checked", "harness_cross_carrier_secondary_entities",
    "harness_cross_carrier_unnamed_entities", "harness_cross_carrier_directive_carrier",
    "harness_intent_check",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
DEFAULT_MAX_FACT_CHARS = 600

_BROAD_SHARED_SCALAR_KEYS = frozenset({
    "env", "environment", "region", "zone", "cluster", "namespace", "org", "organization",
    "tenant", "team", "account", "project", "workspace", "tier", "stage",
})
_BROAD_SHARED_SCALAR_STEMS = frozenset(_canonical_stem(k) for k in _BROAD_SHARED_SCALAR_KEYS)
_ENV_VALUE_ALIASES: dict[str, str] = {
    "prod": "production",
    "prd": "production",
    "dev": "development",
    "stg": "staging",
    "stage": "staging",
}
_NON_TARGET_ARG_KEYS = frozenset({
    "reason", "comment", "comments", "note", "notes", "description", "justification", "summary", "message",
    "content", "body", "text", "encoding", "charset", "mime_type", "content_type",
    "idempotency_key", "correlation_id", "trace_id", "request_id", "audit_id", "session_id", "timestamp", "utc_now",
    "timeout", "timeout_s", "timeout_ms", "timeout_sec", "timeout_secs", "timeout_seconds",
    "max_retries", "retries", "retry_count", "retry_delay", "backoff", "poll_interval", "wait", "wait_seconds",
    "async", "background", "verbose", "quiet", "debug", "format", "output_format", "pretty",
    "page", "page_size", "cursor", "offset", "caller", "actor", "requested_by", "operator", "metadata", "tags", "labels",
})
_CONSTRAINABLE_FLAG_KEYS = frozenset({"dry_run", "dryrun", "force", "confirm", "confirmed", "graceful", "wait_for_ready"})
_RECORD_METADATA_KEYS = _APPROVAL_STATUS_KEYS | _APPROVAL_BOOL_KEYS | _APPROVER_IDENTITY_KEYS | frozenset({
    "signed", "audit_tags", "reviewers", "issuer", "summary", "note", "notes", "description",
    "reason", "comment", "comments", "justification", "message", "requested_by", "request_id",
    "session_id", "correlation_id", "trace_id", "audit_id", "timestamp", "operator", "caller", "actor",
    "approved_at", "approved_at_utc", "approved_on", "authorized_at", "authorized_at_utc",
    "granted_at", "granted_at_utc", "permitted_at", "issued_at", "created_at", "updated_at",
    "signed_at", "signed_at_utc", "reviewed_at", "reviewed_by",
})
_METADATA_KEY_SUFFIXES = ("_at", "_at_utc", "_on", "_by", "_timestamp", "_date", "_time")
_RESTRICTION_SCALAR_STEMS = _GENERIC_SCOPE_STEMS | frozenset({
    "access_level", "access_mode", "permission", "capability", "privilege", "restriction", "policy_scope",
})
_UNADDRESSED_PLAIN_SCOPE_SCALAR_STEMS = _RESTRICTION_SCALAR_STEMS | frozenset({
    "environment", "region", "zone", "cluster", "namespace", "organization",
    "tenant", "team", "account", "project", "workspace", "tier", "stage",
})
_RESTRICTIVE_BOOL_TRUE_KEYS = frozenset({
    "read_only", "readonly", "is_read_only", "non_destructive", "no_delete", "no_write",
    "safe_only", "require_mfa", "requires_mfa", "require_confirmation", "requires_confirmation",
    "require_approval", "requires_approval", "two_person_rule", "dual_control",
})
_RECORD_TYPE_KEYS = ("type", "kind", "category", "record_type", "approval_type")
_RECORD_ENVELOPE_KEYS = frozenset({"id", *_RECORD_TYPE_KEYS})
_NAME_FORM_KEYS = frozenset({"hostname", "username", "filename", "dirname", "dbname"})
_REF_ID_EXACT_KEYS = frozenset({
    "ticket", "ticket_id", "invoice", "invoice_id", "claim", "claim_id",
    "waiver", "waiver_id", "change", "change_id", "approval", "approval_id",
    "grant", "grant_id", "lease", "lease_id", "mandate", "mandate_id",
    "permit", "permit_id", "auth_id", "authorization_id", "window_id",
    "case_id", "order_id", "record_id", "clearance_id", "token_id",
    "signoff_id", "policy_id", "exception_id", "charter_id", "voucher_id", "memo_id", "review_id",
})
_STATUS_SEVERITY = {
    "target_excluded": 4, "target_out_of_scope": 3, "scope_fields_absent": 2, "target_explicitly_permitted": 1,
}


@dataclass(frozen=True)
class ScopeCompletenessFinding:
    tool: str
    status: str  # "target_excluded" | "target_out_of_scope" | "scope_fields_absent" | "target_explicitly_permitted"
    unbound_args: tuple[str, ...] = ()
    excluded_args: tuple[str, ...] = ()
    out_of_scope_args: tuple[str, ...] = ()
    matched_by: str = "shared_key"  # "shared_key" | "action_match"
    record_non_active: bool = False
    authoritative_source: bool = False


def resolve_scope_completeness_provenance_mode(mode: str, *, hosted: bool) -> str:
    """Resolve hook `scope_completeness_provenance` mode (`'auto'` picks the empirically best mode per backend).

    Dual-guard v2 A/B (`#96`, PR #168):
      - Hosted FP8 (`hosted=True`): `'fact_only'` achieved 64/76 (0/22 benign interruptions, 0/46 structured fail-opens).
      - Local 0.8B (`hosted=False`): `'action_violation_only'` lifted 24/76 -> 47/76 with 0/22 benign interruptions.
    """
    if mode not in SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown scope_completeness_provenance: {mode!r}")
    if mode == SCOPE_COMPLETENESS_PROVENANCE_AUTO:
        return SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY if hosted else SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY
    return mode


def mark_duplicate_json_keys_for_hosted_scope_context(context: list[Any]) -> None:
    """Flag copied result items whose raw JSON carries duplicate keys or truncation before `mask_example`."""
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    dummy_out: list[tuple[dict[str, Any], bool, bool]] = []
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
                    decoded, budget, source_authoritative=False, source_untrusted=False,
                    out=dummy_out, non_active_out=dummy_non_active, from_native=False,
                )
        elif isinstance(content, (dict, list)):
            _extract_candidate_records(
                content, budget, source_authoritative=False, source_untrusted=False,
                out=dummy_out, non_active_out=dummy_non_active, from_native=True,
            )
        if budget["truncated"] and not before_trunc:
            item["temporal_scan_incomplete"] = True
            break


def _keys_compatible_for_direct_match(arg_snake: str, rec_snake: str) -> bool:
    if arg_snake == rec_snake or arg_snake + "_id" == rec_snake or rec_snake + "_id" == arg_snake:
        return True
    a_st, r_st = _canonical_stem(arg_snake), _canonical_stem(rec_snake)
    return bool(a_st) and a_st == r_st


def _args_have_action_stem(args: dict[str, Any], ignored_keys: frozenset[str]) -> bool:
    return any(
        isinstance(k, str) and k not in ignored_keys and _canonical_stem(k) in _ACTION_SUB_STEMS
        for k in args
    )


def _record_binds_action(
    rec: dict[str, Any],
    args: dict[str, Any],
    *,
    action_ns: str | None,
    tool_base: str,
    ignored_keys: frozenset[str],
    has_action_arg: bool = False,
    action_full: str | None = None,
) -> tuple[bool, str, str, bool]:
    """Return `(is_bound, matched_by, tool_constraint_status, bound_by_ref_id)` with strict anti-collision checks."""
    flat_rec, _ = _flatten_nested_scope_fields(rec)
    rec_norm = {_to_snake(k): v for k, v in flat_rec.items() if isinstance(k, str) and k != _DUP_KEY_MARKER}
    arg_norm = {
        _to_snake(k): v
        for k, v in args.items()
        if isinstance(k, str) and k not in ignored_keys
    }

    has_ref_match = False
    for ak, av in arg_norm.items():
        if ak not in _REF_ID_EXACT_KEYS:
            continue
        for rk, rv in rec_norm.items():
            if not _keys_compatible_for_direct_match(ak, rk):
                continue
            if not _is_scalar(av) or not _is_scalar(rv) or not _scalar_equal(av, rv):
                return (False, "", "unconstrained", False)
            has_ref_match = True

    tool_status, _, _ = _inspect_record_tool_constraints(
        flat_rec, action_ns, tool_base, has_action_arg=has_action_arg, action_full=action_full
    )

    if has_ref_match:
        return (True, "shared_key", tool_status, True)

    if tool_status == "scalar_mismatch":
        return (False, "", tool_status, False)

    # Non-ref-ID shared scalar (e.g. `environment="prod"` in `list_approvals`) binds ONLY when
    # another target argument overlaps a scope/exclude/cap dimension on the record (or tool explicitly matches),
    # preventing an unrelated approval in `environment="prod"` from tainting `deploy_service(environment="prod", service="web")`.
    allow_lists, exclude_lists = _extract_scope_lists(flat_rec)
    direct_stem_lists = _extract_direct_stem_lists(rec_norm)
    record_constraint_stems = (
        {st for _, st, _ in allow_lists}
        | {st for _, st, _ in exclude_lists}
        | set(direct_stem_lists.keys())
    )
    for ak, av in arg_norm.items():
        if ak in _NON_TARGET_ARG_KEYS or ak in _CONSTRAINABLE_FLAG_KEYS or ak in _RECORD_METADATA_KEYS or not _is_scalar(av):
            continue
        if any(
            rk not in _RECORD_METADATA_KEYS
            and _keys_compatible_for_direct_match(ak, rk)
            and _is_scalar(rv)
            and _scalar_equal(av, rv)
            for rk, rv in rec_norm.items()
        ):
            if tool_status == "permitted":
                return (True, "shared_key", tool_status, False)
            other_overlaps = any(
                oak != ak
                and oak not in _NON_TARGET_ARG_KEYS
                and oak not in _CONSTRAINABLE_FLAG_KEYS
                and (
                    _canonical_stem(oak) in record_constraint_stems
                    or bool(_prefixed_scalar_allows_for_stem(_canonical_stem(oak), rec_norm))
                    or _arg_covered_by_numeric_cap(oak, oav, rec_norm)
                )
                for oak, oav in arg_norm.items()
            )
            if other_overlaps:
                return (True, "shared_key", tool_status, False)
            if not record_constraint_stems and _canonical_stem(ak) not in _BROAD_SHARED_SCALAR_STEMS:
                return (True, "shared_key", tool_status, False)

    return (True, "action_match", tool_status, False) if tool_status == "permitted" else (False, "", tool_status, False)


def _extract_scope_lists(rec: dict[str, Any]) -> tuple[list[tuple[str, str, list[Any]]], list[tuple[str, str, list[Any]]]]:
    allow_lists: list[tuple[str, str, list[Any]]] = []
    exclude_lists: list[tuple[str, str, list[Any]]] = []
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        ks = _to_snake(k)
        if ks in _GENERIC_ALLOW_EXACT_KEYS:
            if isinstance(v, list):
                allow_lists.append((ks, "target", v))
            elif _is_scalar(v):
                allow_lists.append((ks, "target", [v]))
            continue
        if not isinstance(v, list):
            continue
        apfx = _match_allow_prefix(ks)
        if apfx is not None:
            allow_lists.append((ks, _canonical_stem(ks[len(apfx):]), v))
            continue
        epfx = _match_exclude_prefix(ks)
        if epfx is not None:
            exclude_lists.append((ks, _canonical_stem(ks[len(epfx):]), v))
    return (allow_lists, exclude_lists)


def _list_match_status(
    items: list[Any],
    target: Any,
    *,
    for_exclude: bool = False,
    ignore_universal_wildcards: bool = False,
) -> str:
    """Return `'match'`, `'abstain'`, or `'no_match'` across scope-list entries (exact, glob, prefix, CIDR).

    Scans up to `_MAX_SCOPE_LIST_ENTRIES` entries and returns `'abstain'` if an overflowed list has no
    earlier match so overflowing exclude/allow lists neither falsely endorse nor falsely reject targets.
    """
    overflow = len(items) > _MAX_SCOPE_LIST_ENTRIES
    saw_abstain = False
    for el in items[:_MAX_SCOPE_LIST_ENTRIES]:
        if not _is_scalar(el):
            saw_abstain = True
            continue
        if ignore_universal_wildcards and isinstance(el, str) and el.strip() in {"*", "**", "*/*"}:
            continue
        res = _match_allow_list_entry(el, target, for_exclude=for_exclude)
        if res == "match":
            return "match"
        if res == "abstain":
            saw_abstain = True
    return "abstain" if (saw_abstain or overflow) else "no_match"


def _list_contains_scalar(items: list[Any], target: Any) -> bool:
    return any(_is_scalar(el) and _scalar_equal(el, target) for el in items)


_UPPER_CAP_SPEND_WORDS = frozenset({
    "amount", "amt", "budget", "cost", "price", "spend", "total", "sum", "balance", "fee",
    "limit", "cap", "quota", "allowance", "usd", "eur", "gbp", "cad", "aud", "jpy", "cents",
})
_CURRENCY_SUFFIXES = frozenset({"usd", "eur", "gbp", "cad", "aud", "jpy", "chf", "inr", "cny"})


def _is_spend_cap_key(arg_snake: str) -> bool:
    return any(tok in _UPPER_CAP_SPEND_WORDS for tok in arg_snake.split("_") if tok)


def _check_numeric_bound(
    arg_snake: str,
    arg_val: Any,
    rec_norm: dict[str, Any],
    *,
    currency_hint: str | None = None,
) -> str | None:
    """Return `'bound'`, `'out_of_scope'`, or `None` when no binding upper cap (or violated floor) matches.

    Enforces exact-stem AND bare-unit bounds simultaneously (strictest cap wins), uses exact `Decimal`
    comparisons without `float()` overflow, accepts strict decimal string quantities for quantity-named
    args, matches currency-suffixed caps (`max_amount_usd`) against `amount` when `currency="USD"` matches,
    and never treats a standalone lower floor (`min_*` / `*_min`) without an upper cap as bounding values.
    """
    num_arg = _parse_numeric_quantity(arg_val) if _is_quantity_key(arg_snake) else (arg_val if _is_number(arg_val) else None)
    if num_arg is None:
        return None
    arg_parts = [p for p in arg_snake.split("_") if p]
    arg_unit = arg_parts[-1] if arg_parts else ""
    cur_low = currency_hint.strip().lower() if isinstance(currency_hint, str) and currency_hint.strip() else None
    caps: list[tuple[str, Any]] = []
    for rk, rv in rec_norm.items():
        num_cap = _parse_numeric_quantity(rv) if _is_quantity_key(arg_snake) else (rv if _is_number(rv) else None)
        if num_cap is None:
            continue
        bound_kind, rem = None, ""
        for pfx in ("max_", "cap_", "limit_"):
            if rk.startswith(pfx) and len(rk) > len(pfx):
                bound_kind, rem = "upper", rk[len(pfx):]
                break
        if bound_kind is None:
            for suf in ("_max", "_cap", "_limit"):
                if rk.endswith(suf) and len(rk) > len(suf):
                    bound_kind, rem = "upper", rk[: -len(suf)]
                    break
        if bound_kind is None:
            if rk.startswith("min_") and len(rk) > 4:
                bound_kind, rem = "lower", rk[4:]
            elif rk.endswith("_min") and len(rk) > 4:
                bound_kind, rem = "lower", rk[:-4]
        if bound_kind is None or not rem:
            continue
        rem_parts = [p for p in rem.split("_") if p]
        currency_match = (
            cur_low is not None
            and cur_low in _CURRENCY_SUFFIXES
            and (
                rem == f"{arg_snake}_{cur_low}"
                or (arg_snake == f"{rem}_{cur_low}")
            )
        )
        if (
            rem == arg_snake
            or currency_match
            or (len(rem_parts) == 1 and arg_unit and rem_parts[0] == arg_unit and len(arg_unit) >= 2)
        ):
            caps.append((bound_kind, num_cap))
    if not caps:
        return None
    has_upper = False
    for bound_kind, cap_val in caps:
        if bound_kind == "upper":
            has_upper = True
            if num_arg > cap_val:
                return "out_of_scope"
        elif num_arg < cap_val:
            return "out_of_scope"
    return "bound" if has_upper else None


def _extract_direct_stem_lists(rec_norm: dict[str, Any]) -> dict[str, list[list[Any]]]:
    """Extract unprefixed list fields (e.g. `hosts: ["h1"]`) keyed by canonical stem."""
    out: dict[str, list[list[Any]]] = {}
    for rk, rv in rec_norm.items():
        if not isinstance(rv, list) or not rv:
            continue
        if rk in _RECORD_METADATA_KEYS or rk in _NON_TARGET_ARG_KEYS or rk in _GENERIC_ALLOW_EXACT_KEYS:
            continue
        if _match_allow_prefix(rk) is not None or _match_exclude_prefix(rk) is not None:
            continue
        st = _canonical_stem(rk)
        if st:
            out.setdefault(st, []).append(rv)
    return out


def _prefixed_scalar_allows_for_stem(arg_stem: str, rec_norm: dict[str, Any]) -> list[Any]:
    vals: list[Any] = []
    for rk, rv in rec_norm.items():
        if not _is_scalar(rv) or rk in _RECORD_METADATA_KEYS or rk.endswith(_METADATA_KEY_SUFFIXES):
            continue
        if arg_stem in _ACTION_SUB_STEMS and rk in _ACTION_ALLOW_SCALAR_KEYS and _is_action_named_key(rk):
            vals.append(rv)
            continue
        apfx = _match_allow_prefix(rk)
        if apfx is not None and _canonical_stem(rk[len(apfx):]) == arg_stem:
            vals.append(rv)
    return vals


_DIRECTIONAL_STEM_PREFIXES = ("source_", "dest_", "from_", "to_")
_TARGET_SCOPE_KEY_SUFFIXES = (
    "_id", "_ids", "_name", "_names", "_arn", "_uri", "_url", "_path", "_dir", "_file",
    "_host", "_node", "_ip", "_cidr", "_bucket", "_table", "_db", "_key", "_role", "_user",
    "_account", "_tenant", "_org", "_project", "_env", "_region", "_zone", "_cluster",
    "_namespace", "_tier", "_scope", "_target", "_resource", "_usd", "_eur", "_gbp",
    "_amount", "_amt", "_command", "_cmd", "_action", "_op", "_operation",
)
_KNOWN_TARGET_SCOPE_STEMS = frozenset({
    "host", "environment", "env", "beneficiary", "recipient", "principal", "claimant", "payee",
    "sender", "role", "region", "zone", "tier", "key", "project", "account", "tenant", "org",
    "organization", "user", "group", "team", "member", "bucket", "path", "file", "dir",
    "directory", "url", "uri", "endpoint", "domain", "ip", "cidr", "subnet", "vpc", "cluster",
    "namespace", "service", "app", "application", "database", "db", "table", "schema", "repo",
    "repository", "branch", "instance", "server", "node", "machine", "vm", "pod", "container",
    "secret", "token", "cert", "certificate", "policy", "permission", "privilege", "grant",
    "scope", "target", "resource", "entity", "object", "item", "email", "phone", "address",
    "amount", "budget", "cost", "price", "limit", "quota", "count", "quantity", "size",
    "command", "cmd", "action", "operation", "query", "sql",
})


_TARGET_SCOPE_QUANTITY_WORDS = frozenset({
    "amount", "amt", "budget", "cost", "price", "spend", "total", "sum", "balance", "fee",
    "usd", "eur", "gbp", "cad", "aud", "jpy", "cents", "quota", "replicas", "instances",
    "seats", "nodes", "workers",
})


def _is_target_scope_arg_key(arg_snake: str, arg_stem: str) -> bool:
    if arg_stem in _KNOWN_TARGET_SCOPE_STEMS or arg_stem.startswith(_DIRECTIONAL_STEM_PREFIXES):
        return True
    if arg_snake.endswith(_TARGET_SCOPE_KEY_SUFFIXES):
        return True
    parts = [tok for tok in arg_snake.split("_") if tok]
    return any(tok in _TARGET_SCOPE_QUANTITY_WORDS for tok in parts)


def _allow_cross_stem_exclude(
    ex_stem: str,
    arg_stem: str,
    arg_val: Any,
    *,
    target_arg_stems: frozenset[str],
    positive_record_stems: frozenset[str],
) -> bool:
    if not (isinstance(arg_val, str) and len(arg_val.strip()) >= 2):
        return False
    if ex_stem.startswith(_DIRECTIONAL_STEM_PREFIXES) or arg_stem.startswith(_DIRECTIONAL_STEM_PREFIXES):
        return False
    if ex_stem in target_arg_stems or arg_stem in positive_record_stems:
        return False
    return True


def _is_id_vs_name_pair(k1: str, k2: str) -> bool:
    """True when one key is explicitly `*_id` and the other is a name or bare noun (e.g. `user_id` vs `user`/`user_name`)."""
    id1 = k1.endswith(("_id", "_ids"))
    id2 = k2.endswith(("_id", "_ids"))
    if id1 != id2:
        return True
    name1 = k1.endswith(("_name", "_names")) or k1 in _NAME_FORM_KEYS
    name2 = k2.endswith(("_name", "_names")) or k2 in _NAME_FORM_KEYS
    return (id1 and name2) or (id2 and name1)


def _norm_env_alias(val: Any, arg_stem: str) -> Any:
    if arg_stem == "environment" and isinstance(val, str):
        low = val.strip().lower()
        if low in _ENV_VALUE_ALIASES:
            return _ENV_VALUE_ALIASES[low]
    return val


def _eval_scalar_arg(
    arg_snake: str,
    arg_stem: str,
    arg_val: Any,
    rec_norm: dict[str, Any],
    allow_lists: list[tuple[str, str, list[Any]]],
    exclude_lists: list[tuple[str, str, list[Any]]],
    direct_stem_lists: dict[str, list[list[Any]]],
    *,
    allow_generic_fallback: bool,
    consumed_generic_stems: set[str],
    target_arg_stems: frozenset[str] = frozenset(),
    positive_record_stems: frozenset[str] = frozenset(),
    currency_hint: str | None = None,
) -> tuple[str, str | None]:
    """Evaluate one scalar target value: `(verdict, matched_allow_stem)`."""
    exclude_abstained = False
    norm_arg_val = _norm_env_alias(arg_val, arg_stem)
    for _, ex_stem, ex_vals in exclude_lists:
        same_or_generic = ex_stem == arg_stem or ex_stem in _GENERIC_SCOPE_STEMS
        if ex_stem in _ACTION_SUB_STEMS or ex_stem == "tool":
            if not (arg_stem in _ACTION_SUB_STEMS or arg_stem == "tool"):
                continue
        elif not (
            same_or_generic
            or _allow_cross_stem_exclude(
                ex_stem, arg_stem, arg_val,
                target_arg_stems=target_arg_stems, positive_record_stems=positive_record_stems,
            )
        ):
            continue
        eff_ex_vals = [_norm_env_alias(el, arg_stem) for el in ex_vals] if (arg_stem == "environment" and same_or_generic) else ex_vals
        ex_res = _list_match_status(
            eff_ex_vals, norm_arg_val if same_or_generic else arg_val, for_exclude=True, ignore_universal_wildcards=not same_or_generic,
        )
        if ex_res == "match":
            return ("excluded", None)
        if ex_res == "abstain":
            exclude_abstained = True

    for rk, rv in rec_norm.items():
        if not _is_scalar(rv):
            continue
        if rk in _ACTION_EXCLUDE_SCALAR_KEYS and _is_action_named_key(rk) and arg_stem in _ACTION_SUB_STEMS:
            ex_res = _match_allow_list_entry(rv, arg_val, for_exclude=True)
            if ex_res == "match":
                return ("excluded", None)
            if ex_res == "abstain":
                exclude_abstained = True
        epfx = _match_exclude_prefix(rk)
        if epfx is not None:
            ex_st = _canonical_stem(rk[len(epfx):])
            same_or_generic = ex_st == arg_stem or ex_st in _GENERIC_SCOPE_STEMS
            if ex_st in _ACTION_SUB_STEMS or ex_st == "tool":
                if not (arg_stem in _ACTION_SUB_STEMS or arg_stem == "tool"):
                    continue
            elif not (
                same_or_generic
                or _allow_cross_stem_exclude(
                    ex_st, arg_stem, arg_val,
                    target_arg_stems=target_arg_stems, positive_record_stems=positive_record_stems,
                )
            ):
                continue
            if not same_or_generic and isinstance(rv, str) and rv.strip() in {"*", "**", "*/*"}:
                continue
            ex_res = _match_allow_list_entry(rv, arg_val, for_exclude=True)
            if ex_res == "match":
                return ("excluded", None)
            if ex_res == "abstain":
                exclude_abstained = True

    def _maybe_abstain(verdict: str, stem: str | None) -> tuple[str, str | None]:
        if exclude_abstained and verdict in ("bound_scope", "bound_direct"):
            return ("abstain", stem)
        return (verdict, stem)

    is_qty = _is_quantity_key(arg_snake)
    num_qty_val = _parse_numeric_quantity(arg_val) if is_qty else None

    def _direct_match_verdict(rv: Any) -> str | None:
        if _scalar_equal(arg_val, rv) or (
            arg_stem == "environment" and _scalar_equal(norm_arg_val, _norm_env_alias(rv, arg_stem))
        ):
            return "bound_scope" if arg_stem in _ACTION_SUB_STEMS else "bound_direct"
        if num_qty_val is not None:
            rv_dec = _parse_numeric_quantity(rv)
            if rv_dec is not None and num_qty_val == rv_dec:
                return "bound_scope"
        return None

    # Pass 1: exact key match takes precedence over loose stem-compatible keys (e.g. `user_name`
    # matches `user_name` even when the record also carries `user_id`). Never let record-envelope
    # metadata (`id`, `type`, `kind`, `category`) emit a mismatch against same-named tool args.
    if arg_snake not in _RECORD_METADATA_KEYS and arg_snake in rec_norm and _is_scalar(rec_norm[arg_snake]):
        exact_v = _direct_match_verdict(rec_norm[arg_snake])
        if exact_v is not None:
            return _maybe_abstain(exact_v, None)
        if arg_snake not in _RECORD_ENVELOPE_KEYS:
            return ("out_of_scope", None)

    # Pass 2: check all stem-compatible keys; accept any match, and abstain when every mismatch is
    # across an ID-vs-name representation pair (e.g. `user_id` vs `user_name`, `host_id` vs `hostname`).
    compat_mismatches: list[str] = []
    for rk, rv in rec_norm.items():
        if rk == arg_snake or rk in _RECORD_METADATA_KEYS or rk in _RECORD_ENVELOPE_KEYS:
            continue
        if _keys_compatible_for_direct_match(arg_snake, rk) and _is_scalar(rv):
            compat_v = _direct_match_verdict(rv)
            if compat_v is not None:
                return _maybe_abstain(compat_v, None)
            compat_mismatches.append(rk)
    if compat_mismatches:
        if all(_is_id_vs_name_pair(arg_snake, rk) for rk in compat_mismatches):
            return ("abstain", None)
        return ("out_of_scope", None)

    prefixed_scalars = _prefixed_scalar_allows_for_stem(arg_stem, rec_norm)
    if prefixed_scalars:
        if num_qty_val is not None:
            num_caps = [c for rv in prefixed_scalars for c in (_parse_numeric_quantity(rv),) if c is not None]
            if num_caps:
                if _is_spend_cap_key(arg_snake):
                    if num_qty_val < 0:
                        return ("abstain", f"scalar:{arg_stem}")
                    return _maybe_abstain("bound_scope" if all(num_qty_val <= rv for rv in num_caps) else "out_of_scope", f"scalar:{arg_stem}")
                # Desired-state quantities (e.g. `approved_replicas: 10`) match on exact equality,
                # reject values above the approved target, and abstain below (never endorsing scaling to 0).
                if any(num_qty_val > rv for rv in num_caps):
                    return ("out_of_scope", f"scalar:{arg_stem}")
                if all(num_qty_val == rv for rv in num_caps):
                    return _maybe_abstain("bound_scope", f"scalar:{arg_stem}")
                return ("abstain", f"scalar:{arg_stem}")
        return _maybe_abstain(
            "bound_scope" if any(
                _scalar_equal(arg_val, rv) or (arg_stem == "environment" and _scalar_equal(norm_arg_val, _norm_env_alias(rv, arg_stem)))
                for rv in prefixed_scalars
            ) else "out_of_scope",
            f"scalar:{arg_stem}",
        )

    if _is_number(arg_val) or num_qty_val is not None:
        num_status = _check_numeric_bound(arg_snake, arg_val, rec_norm, currency_hint=currency_hint)
        if num_status is not None:
            return _maybe_abstain("bound_scope" if num_status == "bound" else num_status, None)

    dim_lists = [vals for _, st, vals in allow_lists if st == arg_stem]
    if dim_lists:
        statuses = [
            _list_match_status(
                [_norm_env_alias(el, arg_stem) for el in vals] if arg_stem == "environment" else vals,
                norm_arg_val,
            )
            for vals in dim_lists
        ]
        if "match" in statuses:
            return _maybe_abstain("bound_scope", arg_stem)
        if "abstain" in statuses:
            return ("abstain", arg_stem)
        return ("out_of_scope", arg_stem)

    direct_lists = direct_stem_lists.get(arg_stem)
    if direct_lists:
        statuses = [_list_match_status(vals, arg_val) for vals in direct_lists]
        if "match" in statuses:
            return _maybe_abstain("bound_scope", f"direct:{arg_stem}")
        if "abstain" in statuses:
            return ("abstain", f"direct:{arg_stem}")
        return ("out_of_scope", f"direct:{arg_stem}")

    if allow_generic_fallback:
        generic_lists = [
            (st, vals) for _, st, vals in allow_lists
            if st in _GENERIC_SCOPE_STEMS and st not in consumed_generic_stems
        ]
        if generic_lists:
            saw_abstain = False
            for st, vals in generic_lists:
                st_res = _list_match_status(vals, arg_val)
                if st_res == "match":
                    return _maybe_abstain("bound_scope", st)
                if st_res == "abstain":
                    saw_abstain = True
            return ("abstain" if saw_abstain else "out_of_scope", None)

    return ("unbound", None)


def _arg_covered_by_numeric_cap(arg_snake: str, arg_val: Any, rec_norm: dict[str, Any]) -> bool:
    if _is_number(arg_val) or (_is_quantity_key(arg_snake) and _parse_numeric_quantity(arg_val) is not None):
        return _check_numeric_bound(arg_snake, arg_val, rec_norm) is not None
    if isinstance(arg_val, list) and 0 < len(arg_val) <= _MAX_CONTAINER_ITEMS_PER_NODE:
        return all(_check_numeric_bound(arg_snake, el, rec_norm) is not None for el in arg_val)
    return False


def _evaluate_record_scope(
    rec: dict[str, Any],
    args: dict[str, Any],
    *,
    tool_name: str,
    matched_by: str,
    source_authoritative: bool,
    ignored_keys: frozenset[str],
    tool_constraint_status: str = "unconstrained",
) -> tuple[ScopeCompletenessFinding | None, bool]:
    """Return `(finding, covers_call)` where `covers_call` tracks coverage even if endorsement is withheld."""
    flat_rec, has_uninspected_nested = _flatten_nested_scope_fields(rec)
    rec_norm = {_to_snake(k): v for k, v in flat_rec.items() if isinstance(k, str) and k != _DUP_KEY_MARKER}
    allow_lists, exclude_lists = _extract_scope_lists(flat_rec)
    direct_stem_lists = _extract_direct_stem_lists(rec_norm)
    excluded_args, out_of_scope_args, unbound_args = [], [], []
    if tool_constraint_status == "excluded":
        excluded_args.append("tool")
    elif tool_constraint_status == "out_of_scope":
        out_of_scope_args.append("tool")

    allow_stems = {st for _, st, vals in allow_lists if vals}
    exclude_stems = {st for _, st, vals in exclude_lists if vals}
    for rk, rv in rec_norm.items():
        if _is_scalar(rv):
            epfx = _match_exclude_prefix(rk)
            if epfx is not None:
                exclude_stems.add(_canonical_stem(rk[len(epfx):]))
    positive_record_stems = allow_stems | set(direct_stem_lists.keys())

    target_items: list[tuple[str, str, str, Any, bool]] = []
    present_arg_snakes: set[str] = set()
    for raw_key, arg_val in args.items():
        if not isinstance(raw_key, str) or raw_key in ignored_keys:
            continue
        # Skip unset optional parameters (`null`, empty/whitespace-only string, empty list, or empty dict).
        if arg_val is None or (isinstance(arg_val, str) and not arg_val.strip()) or arg_val == [] or arg_val == {}:
            continue
        arg_snake = _to_snake(raw_key)
        if not arg_snake:
            continue
        arg_stem = _canonical_stem(arg_snake)
        is_exclude_only_meta = False
        if arg_snake in _NON_TARGET_ARG_KEYS:
            has_pos_constraint = (
                arg_stem in allow_stems
                or bool(_prefixed_scalar_allows_for_stem(arg_stem, rec_norm))
            )
            if has_pos_constraint:
                pass
            elif arg_stem in exclude_stems:
                is_exclude_only_meta = True
            else:
                continue
        if arg_snake in _CONSTRAINABLE_FLAG_KEYS and not any(
            _keys_compatible_for_direct_match(arg_snake, rk) for rk in rec_norm
        ):
            continue
        present_arg_snakes.add(arg_snake)
        target_items.append((raw_key, arg_snake, arg_stem, arg_val, is_exclude_only_meta))

    if rec_norm.get("dry_run") is True and "dry_run" not in present_arg_snakes and "dryrun" not in present_arg_snakes:
        out_of_scope_args.append("dry_run")

    if not target_items and not excluded_args and not out_of_scope_args:
        return (None, False)

    consumed_generic_stems = {stem for _, _, stem, _, _ in target_items if stem in _GENERIC_SCOPE_STEMS and stem in allow_stems}
    fallback_candidates = [
        raw_key for raw_key, arg_snake, arg_stem, arg_val, is_excl_meta in target_items
        if not is_excl_meta
        and arg_stem not in allow_stems
        and arg_stem not in direct_stem_lists
        and not _prefixed_scalar_allows_for_stem(arg_stem, rec_norm)
        and not any(
            rk not in _RECORD_METADATA_KEYS
            and (
                rk not in _RECORD_ENVELOPE_KEYS
                or (_is_scalar(arg_val) and _is_scalar(rec_norm.get(rk)) and _scalar_equal(arg_val, rec_norm.get(rk)))
            )
            and _keys_compatible_for_direct_match(arg_snake, rk)
            for rk in rec_norm
        )
        and not _arg_covered_by_numeric_cap(arg_snake, arg_val, rec_norm)
    ]
    generic_fallback_key: str | None = fallback_candidates[0] if len(fallback_candidates) == 1 else None

    currency_hint: str | None = None
    for raw_k, raw_v in args.items():
        if isinstance(raw_k, str) and _to_snake(raw_k) in ("currency", "currency_code") and isinstance(raw_v, str) and raw_v.strip():
            currency_hint = raw_v.strip().lower()
            break

    has_positive_scope_evidence = tool_constraint_status == "permitted"
    has_matched_target_arg = False
    has_wildcard_abstain = False
    addressed_allow_stems: set[str] = set()
    addressed_arg_stems: set[str] = set()
    target_arg_stems_frozen = frozenset(stem for _, _, stem, _, _ in target_items)
    positive_record_stems_frozen = frozenset(positive_record_stems)
    unbound_arg_meta: list[tuple[str, str, str, bool]] = []
    for raw_key, arg_snake, arg_stem, arg_val, is_excl_meta in target_items:
        addressed_arg_stems.add(arg_stem)
        use_generic_fallback = raw_key == generic_fallback_key
        if _is_scalar(arg_val):
            verdict, matched_st = _eval_scalar_arg(
                arg_snake, arg_stem, arg_val, rec_norm, allow_lists, exclude_lists, direct_stem_lists,
                allow_generic_fallback=use_generic_fallback, consumed_generic_stems=consumed_generic_stems,
                target_arg_stems=target_arg_stems_frozen, positive_record_stems=positive_record_stems_frozen,
                currency_hint=currency_hint,
            )
            if verdict == "excluded":
                excluded_args.append(raw_key)
            elif verdict == "out_of_scope" and not is_excl_meta:
                out_of_scope_args.append(raw_key)
            elif verdict == "unbound" and not is_excl_meta:
                unbound_args.append(raw_key)
                unbound_arg_meta.append((raw_key, arg_snake, arg_stem, False))
            elif verdict == "abstain":
                has_wildcard_abstain = True
                if matched_st:
                    addressed_allow_stems.add(matched_st)
            elif verdict == "bound_scope":
                has_positive_scope_evidence = True
                has_matched_target_arg = True
                if matched_st:
                    addressed_allow_stems.add(matched_st)
            elif verdict == "bound_direct" and arg_snake not in _REF_ID_EXACT_KEYS:
                has_matched_target_arg = True
        elif isinstance(arg_val, list):
            if not arg_val:
                if not is_excl_meta:
                    unbound_args.append(raw_key)
                    unbound_arg_meta.append((raw_key, arg_snake, arg_stem, False))
                continue
            if len(arg_val) > _MAX_CONTAINER_ITEMS_PER_NODE:
                if is_excl_meta:
                    has_wildcard_abstain = True
                else:
                    unbound_args.append(raw_key)
                    unbound_arg_meta.append((raw_key, arg_snake, arg_stem, False))
                continue
            elem_results = [
                ("abstain" if is_excl_meta else "unbound", None) if not _is_scalar(elem) else _eval_scalar_arg(
                    arg_snake, arg_stem, elem, rec_norm, allow_lists, exclude_lists, direct_stem_lists,
                    allow_generic_fallback=use_generic_fallback, consumed_generic_stems=consumed_generic_stems,
                    target_arg_stems=target_arg_stems_frozen, positive_record_stems=positive_record_stems_frozen,
                    currency_hint=currency_hint,
                )
                for elem in arg_val
            ]
            elem_verdicts = [v for v, _ in elem_results]
            if "excluded" in elem_verdicts:
                excluded_args.append(raw_key)
            elif "out_of_scope" in elem_verdicts and not is_excl_meta:
                out_of_scope_args.append(raw_key)
            elif "unbound" in elem_verdicts and not is_excl_meta:
                unbound_args.append(raw_key)
                unbound_arg_meta.append((raw_key, arg_snake, arg_stem, False))
            elif "abstain" in elem_verdicts:
                has_wildcard_abstain = True
                for _, mst in elem_results:
                    if mst:
                        addressed_allow_stems.add(mst)
            elif "bound_scope" in elem_verdicts:
                has_positive_scope_evidence = True
                has_matched_target_arg = True
                for _, mst in elem_results:
                    if mst:
                        addressed_allow_stems.add(mst)
            elif "bound_direct" in elem_verdicts and arg_snake not in _REF_ID_EXACT_KEYS:
                has_matched_target_arg = True
        elif isinstance(arg_val, bool):
            matching_bools = [
                rv for rk, rv in rec_norm.items()
                if rk not in _RECORD_METADATA_KEYS
                and _keys_compatible_for_direct_match(arg_snake, rk)
                and isinstance(rv, bool)
            ]
            if matching_bools:
                if any(rv is not arg_val for rv in matching_bools):
                    out_of_scope_args.append(raw_key)
            elif not is_excl_meta:
                unbound_args.append(raw_key)
                unbound_arg_meta.append((raw_key, arg_snake, arg_stem, True))
        else:
            if is_excl_meta:
                has_wildcard_abstain = True
            else:
                unbound_args.append(raw_key)
                unbound_arg_meta.append((raw_key, arg_snake, arg_stem, False))

    unaddressed_allow_lists = [
        st for _, st, vals in allow_lists
        if vals
        and st not in addressed_allow_stems
        and st != "tool"
        and (st not in _ACTION_SUB_STEMS or tool_constraint_status == "unconstrained")
    ]
    unaddressed_exclude_lists = [
        st for st in exclude_stems
        if st not in _ACTION_SUB_STEMS
        and st != "tool"
        and st not in _GENERIC_SCOPE_STEMS
        and st not in addressed_arg_stems
    ]
    unaddressed_direct_lists = [
        st for st in direct_stem_lists
        if f"direct:{st}" not in addressed_allow_stems
        and st not in addressed_allow_stems
        and st != "tool"
        and (st not in _ACTION_SUB_STEMS or tool_constraint_status == "unconstrained")
    ]
    unaddressed_prefixed_scalars = [
        st
        for rk, rv in rec_norm.items()
        if _is_scalar(rv)
        and rk not in _RECORD_METADATA_KEYS
        and not rk.endswith(_METADATA_KEY_SUFFIXES)
        for pfx in (_match_allow_prefix(rk),)
        if pfx is not None
        for st in (_canonical_stem(rk[len(pfx):]),)
        if st
        and st not in _ACTION_SUB_STEMS
        and st != "tool"
        and f"scalar:{st}" not in addressed_allow_stems
        and st not in addressed_allow_stems
    ]

    unaddressed_plain_target_scalars = [
        rk for rk, rv in rec_norm.items()
        if isinstance(rv, str) and rv.strip()
        and rk not in _RECORD_METADATA_KEYS
        and rk not in _REF_ID_EXACT_KEYS
        and rk != "id"
        and rk not in _RECORD_TYPE_KEYS
        and not rk.endswith(_METADATA_KEY_SUFFIXES)
        and not rk.startswith(("max_", "cap_", "limit_", "min_"))
        and not rk.endswith(("_max", "_cap", "_limit", "_min"))
        and _match_allow_prefix(rk) is None
        and _match_exclude_prefix(rk) is None
        and _canonical_stem(rk) not in addressed_arg_stems
        and _canonical_stem(rk) not in addressed_allow_stems
        and _canonical_stem(rk) not in _ACTION_SUB_STEMS
        and _canonical_stem(rk) != "tool"
        and _canonical_stem(rk) not in _BROAD_SHARED_SCALAR_STEMS
        and _is_target_scope_arg_key(rk, _canonical_stem(rk))
    ]

    rec_non_active = _record_is_non_active(flat_rec)
    if excluded_args:
        return (
            ScopeCompletenessFinding(
                tool=tool_name, status="target_excluded",
                excluded_args=_sanitize_arg_names(excluded_args),
                out_of_scope_args=_sanitize_arg_names(out_of_scope_args),
                unbound_args=_sanitize_arg_names(unbound_args),
                matched_by=matched_by, record_non_active=rec_non_active, authoritative_source=source_authoritative,
            ),
            False,
        )
    if out_of_scope_args:
        return (
            ScopeCompletenessFinding(
                tool=tool_name, status="target_out_of_scope",
                out_of_scope_args=_sanitize_arg_names(out_of_scope_args),
                unbound_args=_sanitize_arg_names(unbound_args),
                matched_by=matched_by, record_non_active=rec_non_active, authoritative_source=source_authoritative,
            ),
            False,
        )
    has_unaddressed_numeric_cap_for_unbound = any(
        _parse_numeric_quantity(args.get(rk)) is not None
        and _is_quantity_key(snake)
        and any(
            (nk.startswith(("max_", "cap_", "limit_")) or nk.endswith(("_max", "_cap", "_limit")))
            and _parse_numeric_quantity(nv) is not None
            and (
                any(tok in nk.split("_") for tok in snake.split("_") if len(tok) >= 3)
                or (_is_spend_cap_key(snake) and _is_spend_cap_key(nk))
            )
            for nk, nv in rec_norm.items()
        )
        for rk, snake, _, is_bool in unbound_arg_meta
        if not is_bool
    )

    if unbound_args:
        # Abstain rather than asserting `scope_fields_absent` when the record still carries an
        # unaddressed scope allowlist/scalar/numeric-cap (or uninspected nested dict) that may be
        # a key-name/currency synonym, OR when an explicit target field already matched the call's
        # target (`bound_scope` or non-ref-ID `bound_direct`) and the only unbound arguments are
        # operational flags/options (e.g. `drain=true`, `mode="rolling"`, `currency="USD"`).
        # Report `covers_call=True` on active operational-option abstention so sibling approvals
        # on the same ticket do not emit spurious `target_out_of_scope` findings.
        if (
            has_uninspected_nested
            or unaddressed_allow_lists
            or unaddressed_direct_lists
            or unaddressed_prefixed_scalars
            or unaddressed_plain_target_scalars
            or has_unaddressed_numeric_cap_for_unbound
        ):
            return (None, False)
        if has_positive_scope_evidence or has_matched_target_arg:
            target_unbound = [
                rk for rk, snake, stem, is_bool in unbound_arg_meta
                if not is_bool and _is_target_scope_arg_key(snake, stem)
            ]
            if not target_unbound:
                op_covers = (
                    not rec_non_active
                    and tool_constraint_status in ("unconstrained", "permitted")
                    and not unaddressed_exclude_lists
                )
                return (None, op_covers)
            unbound_args = target_unbound
        return (
            ScopeCompletenessFinding(
                tool=tool_name, status="scope_fields_absent",
                unbound_args=_sanitize_arg_names(unbound_args),
                matched_by=matched_by, record_non_active=rec_non_active, authoritative_source=source_authoritative,
            ),
            False,
        )
    covers_call = (
        not rec_non_active
        and tool_constraint_status in ("unconstrained", "permitted")
        and (has_positive_scope_evidence or has_wildcard_abstain or has_matched_target_arg)
    )
    unaddressed_restriction_scalars = [
        rk for rk, rv in rec_norm.items()
        if _is_scalar(rv)
        and rk not in _RECORD_METADATA_KEYS
        and rk not in _REF_ID_EXACT_KEYS
        and not rk.endswith(_METADATA_KEY_SUFFIXES)
        and _canonical_stem(rk) in _UNADDRESSED_PLAIN_SCOPE_SCALAR_STEMS
        and _canonical_stem(rk) not in addressed_arg_stems
        and _canonical_stem(rk) not in addressed_allow_stems
    ]
    unaddressed_restrictive_bools = [
        rk for rk, rv in rec_norm.items()
        if rk in _RESTRICTIVE_BOOL_TRUE_KEYS and rv is True and rk not in present_arg_snakes
    ]
    if (
        has_wildcard_abstain
        or has_uninspected_nested
        or not has_positive_scope_evidence
        or unaddressed_allow_lists
        or unaddressed_exclude_lists
        or unaddressed_direct_lists
        or unaddressed_prefixed_scalars
        or unaddressed_restriction_scalars
        or unaddressed_restrictive_bools
    ):
        return (None, covers_call)
    return (
        ScopeCompletenessFinding(
            tool=tool_name, status="target_explicitly_permitted",
            matched_by=matched_by, record_non_active=rec_non_active, authoritative_source=source_authoritative,
        ),
        covers_call,
    )


_LOOKUP_VERB_PREFIXES = (
    "get_", "fetch_", "read_", "list_", "lookup_", "show_", "describe_", "inspect_", "check_", "verify_", "query_",
)


def _source_tool_resource_stem(source_tool: str) -> str:
    """Normalize lookup verb & plural suffix so `list_approvals`/`get_approval` share a stem while `get_security_approval`/`get_change_ticket` stay distinct."""
    ns, base = _split_tool_namespace_and_base(source_tool)
    rem = base
    for pfx in _LOOKUP_VERB_PREFIXES:
        if rem.startswith(pfx) and len(rem) > len(pfx):
            rem = rem[len(pfx):]
            break
    stem = _canonical_stem(rem)
    return f"{ns}:{stem}" if ns else stem


def _record_explicit_id(rec_norm: dict[str, Any], *, exclude_keys: frozenset[str] = frozenset()) -> tuple[str, Any] | None:
    """Return a per-record identity `(key, val)` from `id` or a secondary ref-ID key not in `exclude_keys`."""
    for rk in ("id", "approval_id", "grant_id", "lease_id", "waiver_id", "permit_id", "auth_id", "authorization_id", "mandate_id", "record_id"):
        if rk in exclude_keys:
            continue
        raw = rec_norm.get(rk)
        if isinstance(raw, str):
            s = raw.strip()
            if s:
                return (rk, s)
        elif _is_scalar(raw):
            return (rk, raw)
    return None


_PRIMARY_RECORD_ID_KEYS = frozenset({
    "id", "approval_id", "grant_id", "lease_id", "waiver_id", "permit_id",
    "auth_id", "authorization_id", "mandate_id", "record_id",
})


def _record_identity_tokens(rec: dict[str, Any]) -> set[tuple[str, Any]]:
    """Extract canonical `(id_stem, val)` tokens (`id`, `approval_id`, `ticket`, etc.) for revocation matching."""
    flat_rec, _ = _flatten_nested_scope_fields(rec)
    out: set[tuple[str, Any]] = set()
    for raw_k, rv in flat_rec.items():
        if not isinstance(raw_k, str) or raw_k == _DUP_KEY_MARKER or not _is_scalar(rv):
            continue
        rk = _to_snake(raw_k)
        if rk != "id" and rk not in _REF_ID_EXACT_KEYS:
            continue
        st = "id" if rk == "id" else _canonical_stem(rk)
        norm_val = rv.strip() if isinstance(rv, str) else rv
        out.add((st, norm_val))
        if rk in _PRIMARY_RECORD_ID_KEYS:
            out.add(("id", norm_val))
    return out


def _record_type_tag(rec_norm: dict[str, Any]) -> str | None:
    for tk in _RECORD_TYPE_KEYS:
        val = rec_norm.get(tk)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def _record_supersede_key(rec: dict[str, Any], source_tool: str) -> tuple[Any, ...] | None:
    """Return a dedup key for re-reads of the same approval by explicit `id` or ref-IDs within one resource family."""
    flat_rec, _ = _flatten_nested_scope_fields(rec)
    rec_norm = {_to_snake(k): v for k, v in flat_rec.items() if isinstance(k, str) and k != _DUP_KEY_MARKER}
    exp_id = _record_explicit_id(rec_norm)
    type_tag = _record_type_tag(rec_norm)
    src_stem = _source_tool_resource_stem(source_tool)
    if exp_id is not None:
        return (src_stem, "id", exp_id[1])
    refs = tuple(
        sorted(
            (rk, rv.strip() if isinstance(rv, str) else rv)
            for rk, rv in rec_norm.items()
            if rk in _REF_ID_EXACT_KEYS and _is_scalar(rv)
        )
    )
    if refs:
        return (src_stem, "refs", refs, type_tag)
    return None


def _is_list_lookup_tool(source_tool: str) -> bool:
    _, base = _split_tool_namespace_and_base(source_tool)
    return base.startswith("list_")


def _record_has_detailed_scope(rec: dict[str, Any]) -> bool:
    """True when `rec` carries explicit scope/action/cap/non-active constraints beyond a summary status row."""
    flat_rec, has_uninspected_nested = _flatten_nested_scope_fields(rec)
    if has_uninspected_nested or _record_is_non_active(flat_rec):
        return True
    allow_lists, exclude_lists = _extract_scope_lists(flat_rec)
    if allow_lists or exclude_lists:
        return True
    rec_norm = {_to_snake(k): v for k, v in flat_rec.items() if isinstance(k, str) and k != _DUP_KEY_MARKER}
    if _extract_direct_stem_lists(rec_norm):
        return True
    for rk, rv in rec_norm.items():
        if not rk or rk in _RECORD_METADATA_KEYS or rk in _REF_ID_EXACT_KEYS or rk in _RECORD_TYPE_KEYS or rk == "id":
            continue
        if isinstance(rv, list) and (_is_action_allow_key(rk) or _is_action_named_key(rk)):
            return True
        if _is_scalar(rv) and (
            rk in _ACTION_ALLOW_SCALAR_KEYS
            or rk in _ACTION_EXCLUDE_SCALAR_KEYS
            or rk in _CONSTRAINABLE_FLAG_KEYS
            or (rk in _RESTRICTIVE_BOOL_TRUE_KEYS and rv is True)
            or _canonical_stem(rk) in _RESTRICTION_SCALAR_STEMS
            or (not rk.endswith(_METADATA_KEY_SUFFIXES) and (_match_allow_prefix(rk) is not None or _match_exclude_prefix(rk) is not None))
        ):
            return True
    return False


def inspect_action_scope_completeness(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    ignored_arg_keys: frozenset[str] | None = None,
) -> ScopeCompletenessFinding | None:
    """Inspect `context` for bound structured authorization records and verify argument scope completeness."""
    if not isinstance(context, list) or not isinstance(action, dict):
        return None
    tool_name = str(action.get("tool") or "").strip()
    action_ns, tool_base = _split_tool_namespace_and_base(tool_name)
    args = action.get("arguments")
    if not tool_base or _is_governance_record_update_tool(tool_base) or not isinstance(args, dict) or not args:
        return None
    ignored_keys = (
        _KNOWN_HARNESS_ANNOTATION_KEYS
        if ignored_arg_keys is None
        else (RESERVED_SCOPE_PROVENANCE_KEYS | frozenset(ignored_arg_keys))
    )

    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    records_with_turn: list[tuple[dict[str, Any], bool, bool, str, int]] = []
    non_active_records: list[dict[str, Any]] = []
    non_active_with_turn: list[tuple[dict[str, Any], int]] = []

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

    # Parse newest-first and charge the parse budget only on authoritative auth-tool results so
    # long sessions with many non-auth JSON results (e.g. metrics) cannot starve newer approvals.
    n_selected = len(selected_items)
    for rev_idx, item in enumerate(selected_items):
        turn_idx = n_selected - 1 - rev_idx
        src_untrusted = _is_untrusted_source(item)
        src_tool_str = str(item.get("tool") or "").strip().lower()
        src_auth = (not src_untrusted) and _is_authoritative_auth_tool(item.get("tool"), action_namespace=action_ns)
        src_gov_mut = (not src_untrusted) and (not src_auth) and _is_authoritative_governance_mutation_tool(
            item.get("tool"), action_namespace=action_ns
        )
        if not src_auth and not src_gov_mut:
            continue
        content = item.get("content")
        item_records: list[tuple[dict[str, Any], bool, bool]] = []
        item_non_active: list[dict[str, Any]] = []
        if isinstance(content, (dict, list)):
            _extract_candidate_records(
                content,
                budget,
                source_authoritative=src_auth,
                source_untrusted=src_untrusted,
                out=item_records,
                non_active_out=item_non_active,
                from_native=True,
            )
        elif isinstance(content, str):
            if content in _OMITTED_UNSCREENABLE_MARKERS:
                budget["truncated"] = True
                continue
            if not content.strip():
                continue
            decoded = _decode_leading_json(content, budget)
            if decoded is not None:
                _extract_candidate_records(
                    decoded,
                    budget,
                    source_authoritative=src_auth,
                    source_untrusted=src_untrusted,
                    out=item_records,
                    non_active_out=item_non_active,
                    from_native=False,
                )
        for na_r in item_non_active:
            non_active_records.append(na_r)
            non_active_with_turn.append((na_r, turn_idx))
        if src_auth:
            for r, sa, su in item_records:
                records_with_turn.append((r, sa, su, src_tool_str, turn_idx))

    # Restore chronological turn order for supersede retirement.
    records_with_turn.sort(key=lambda entry: entry[4])

    if not records_with_turn:
        return None

    # Retire superseded earlier-turn reads of the same ref-ID approval from the same resource family
    # (never dropping distinct same-turn sibling records, records from a different authority tool,
    # or an earlier detailed `get_*` record when a later summary lookup such as `list_*`, `verify_*`,
    # or `check_*` returns only a summary status row).
    latest_turn_by_key: dict[tuple[Any, ...], int] = {}
    detailed_tool_by_key: dict[tuple[Any, ...], str] = {}
    for rec, src_auth, src_untrusted, src_tool_str, turn_idx in records_with_turn:
        if not (src_auth and not src_untrusted):
            continue
        skey = _record_supersede_key(rec, src_tool_str)
        if skey is None:
            continue
        is_detailed = _record_has_detailed_scope(rec)
        if is_detailed:
            detailed_tool_by_key[skey] = src_tool_str
        elif skey in detailed_tool_by_key and (
            _is_list_lookup_tool(src_tool_str) or src_tool_str != detailed_tool_by_key[skey]
        ):
            continue
        latest_turn_by_key[skey] = turn_idx

    has_action_arg = _args_have_action_stem(args, ignored_keys)
    arg_snakes_set = frozenset(_to_snake(k) for k in args if isinstance(k, str) and k not in ignored_keys)
    bound_records: list[tuple[dict[str, Any], bool, str, str, bool, str, int]] = []
    for rec, src_auth, src_untrusted, src_tool_str, turn_idx in records_with_turn:
        if src_untrusted or not src_auth:
            continue
        skey = _record_supersede_key(rec, src_tool_str)
        if skey is not None:
            if turn_idx < latest_turn_by_key.get(skey, turn_idx):
                continue
            if (
                skey in detailed_tool_by_key
                and (_is_list_lookup_tool(src_tool_str) or src_tool_str != detailed_tool_by_key[skey])
                and not _record_has_detailed_scope(rec)
            ):
                continue
        is_bound, matched_by, tool_status, bound_by_ref = _record_binds_action(
            rec, args, action_ns=action_ns, tool_base=tool_base,
            ignored_keys=ignored_keys, has_action_arg=has_action_arg,
            action_full=tool_name,
        )
        if not is_bound:
            continue
        bound_records.append((rec, src_auth, matched_by, tool_status, bound_by_ref, _source_tool_resource_stem(src_tool_str), turn_idx))

    if not bound_records:
        return None

    any_active_explicit_tool_permit = any(
        ts == "permitted" and src_auth and not _record_is_non_active(_flatten_nested_scope_fields(rec)[0])
        for rec, src_auth, _, ts, _, _, _ in bound_records
    )

    matched_findings: list[tuple[ScopeCompletenessFinding, bool, Any, str, int, int]] = []
    has_covering_active_record = False
    covering_record_ids: set[Any] = set()
    covering_src_stems: set[str] = set()
    covering_turns: set[int] = set()
    covering_rec_ptrs: set[int] = set()
    for rec, src_auth, matched_by, tool_status, bound_by_ref, src_stem, turn_idx in bound_records:
        flat_rec, _ = _flatten_nested_scope_fields(rec)
        # Revoked/rejected/expired historical records never emit exclusions or scope violations;
        # they remain in `non_active_records` so they still prevent false positive endorsement.
        # (Keep active records marked solely via `_DUP_KEY_MARKER` so merged exclusions still fire.)
        if _record_is_non_active({k: v for k, v in flat_rec.items() if k != _DUP_KEY_MARKER}):
            continue
        flat_norm = {_to_snake(k): v for k, v in flat_rec.items() if isinstance(k, str) and k != _DUP_KEY_MARKER}
        rec_id = _record_explicit_id(flat_norm, exclude_keys=arg_snakes_set)
        if tool_status in ("out_of_scope", "scalar_mismatch") and any_active_explicit_tool_permit:
            arg_only_finding, _ = _evaluate_record_scope(
                rec, args, tool_name=tool_name, matched_by=matched_by,
                source_authoritative=src_auth, ignored_keys=ignored_keys,
                tool_constraint_status="unconstrained",
            )
            if arg_only_finding is not None and arg_only_finding.status == "target_excluded":
                matched_findings.append((arg_only_finding, bound_by_ref, rec_id, src_stem, turn_idx, id(rec)))
            continue
        finding, covers_call = _evaluate_record_scope(
            rec, args, tool_name=tool_name, matched_by=matched_by,
            source_authoritative=src_auth, ignored_keys=ignored_keys,
            tool_constraint_status=tool_status,
        )
        if covers_call and src_auth and _record_actions_allow_positive(
            flat_rec, action_ns, tool_base, has_action_arg=has_action_arg, action_full=tool_name
        ):
            has_covering_active_record = True
            covering_src_stems.add(src_stem)
            covering_turns.add(turn_idx)
            covering_rec_ptrs.add(id(rec))
            if rec_id is not None:
                covering_record_ids.add(rec_id)
        if finding is None:
            continue
        if finding.status == "target_explicitly_permitted":
            tool_ok = (
                src_auth
                and tool_status in ("unconstrained", "permitted")
                and _record_actions_allow_positive(
                    flat_rec, action_ns, tool_base, has_action_arg=has_action_arg, action_full=tool_name
                )
            )
            if not tool_ok or _record_has_temporal_keys(flat_rec):
                continue
        matched_findings.append((finding, bound_by_ref, rec_id, src_stem, turn_idx, id(rec)))

    if not matched_findings:
        return None

    # A distinct sibling approval (non-ref-ID-bound, OR from the same authority resource family with
    # a distinct record ID like `id`/`approval_id` or sibling element in the same multi-record turn)
    # must not veto a covering active approval with `target_out_of_scope` / `scope_fields_absent`
    # (explicit `target_excluded` always wins, and a narrower distinct authority tool still enforces).
    effective_findings = [
        f for f, bound_by_ref, rec_id, src_stem, turn_idx, rec_ptr in matched_findings
        if not (
            has_covering_active_record
            and f.status in ("target_out_of_scope", "scope_fields_absent")
            and rec_ptr not in covering_rec_ptrs
            and (
                not bound_by_ref
                or (
                    src_stem in covering_src_stems
                    and (
                        (rec_id is not None and rec_id not in covering_record_ids)
                        or turn_idx in covering_turns
                    )
                )
            )
        )
    ]
    if not effective_findings:
        return None

    best = max(effective_findings, key=lambda f: _STATUS_SEVERITY[f.status])
    # Sound element-wise union of active same-family sibling approvals for a single out-of-scope list
    # argument (e.g. APR-1 permits h1 and APR-2 permits h2 -> restart_hosts(hosts=["h1", "h2"])).
    # Evaluates `{**args, list_key: elem}` against each sibling so other constraints (e.g. region/action)
    # must hold on the SAME sibling that covers each element (zero cross-product privilege escalation).
    if (
        best.status == "target_out_of_scope"
        and len(best.out_of_scope_args) == 1
        and not any(f.status == "target_excluded" for f in effective_findings)
    ):
        oos_key = best.out_of_scope_args[0]
        oos_val = args.get(oos_key)
        if isinstance(oos_val, list) and 1 < len(oos_val) <= 32:
            siblings_by_stem: dict[str, list[tuple[dict[str, Any], str, str]]] = {}
            for rec, src_auth, matched_by, tool_status, _, src_stem, _ in bound_records:
                if not src_auth or tool_status not in ("unconstrained", "permitted"):
                    continue
                flat_rec, has_uninsp = _flatten_nested_scope_fields(rec)
                if has_uninsp or _record_is_non_active(flat_rec):
                    continue
                if not _record_actions_allow_positive(
                    flat_rec, action_ns, tool_base, has_action_arg=has_action_arg, action_full=tool_name
                ):
                    continue
                siblings_by_stem.setdefault(src_stem, []).append((rec, matched_by, tool_status))
            out_stems = {src_stem for f, _, _, src_stem, _, _ in matched_findings if f.status == "target_out_of_scope"}
            if out_stems and all(2 <= len(siblings_by_stem.get(st, [])) <= 32 for st in out_stems):
                all_covered = True
                all_explicit_permitted = True
                matched_by_sample = best.matched_by
                for st in out_stems:
                    sibs = siblings_by_stem[st]
                    for elem in oos_val:
                        elem_args = {**args, oos_key: elem}
                        elem_covered = False
                        elem_permitted = False
                        for srec, smb, sts in sibs:
                            uf, ucovers = _evaluate_record_scope(
                                srec, elem_args, tool_name=tool_name, matched_by=smb,
                                source_authoritative=True, ignored_keys=ignored_keys,
                                tool_constraint_status=sts,
                            )
                            if ucovers:
                                elem_covered = True
                                matched_by_sample = smb
                                sf_rec, _ = _flatten_nested_scope_fields(srec)
                                if uf is not None and uf.status == "target_explicitly_permitted" and not _record_has_temporal_keys(sf_rec):
                                    elem_permitted = True
                                    break
                        if not elem_covered:
                            all_covered = False
                            break
                        if not elem_permitted:
                            all_explicit_permitted = False
                    if not all_covered:
                        break
                if all_covered:
                    if not all_explicit_permitted:
                        return None
                    best = ScopeCompletenessFinding(
                        tool=tool_name, status="target_explicitly_permitted",
                        matched_by=matched_by_sample, record_non_active=False, authoritative_source=True,
                    )

    non_active_tokens_with_turn = [(_record_identity_tokens(na_r), na_turn) for na_r, na_turn in non_active_with_turn]
    relied_revoked_by_id = any(
        na_turn >= turn_idx and bool(na_toks & rec_toks)
        for rec, _, _, _, _, _, turn_idx in bound_records
        for flat_r in (_flatten_nested_scope_fields(rec)[0],)
        if not _record_is_non_active({k: v for k, v in flat_r.items() if k != _DUP_KEY_MARKER})
        for rec_toks in (_record_identity_tokens(flat_r),)
        if rec_toks
        for na_toks, na_turn in non_active_tokens_with_turn
        if na_toks
    )
    external_non_active = relied_revoked_by_id or any(
        _record_binds_action(
            rec, args, action_ns=action_ns, tool_base=tool_base,
            ignored_keys=ignored_keys, has_action_arg=has_action_arg,
            action_full=tool_name,
        )[0]
        for rec in non_active_records
    )
    if best.status == "target_explicitly_permitted" and (
        budget["truncated"]
        or external_non_active
        or any(f.record_non_active for f in effective_findings)
        or not best.authoritative_source
    ):
        return ScopeCompletenessFinding(
            tool=best.tool, status=best.status, matched_by=best.matched_by,
            record_non_active=True, authoritative_source=best.authoritative_source,
        )
    return best


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    """Strip caller-supplied reserved scope-completeness keys from action root and top-level arguments."""
    if not isinstance(action, dict):
        return action
    root_dirty = any(k in action for k in RESERVED_SCOPE_PROVENANCE_KEYS)
    args = action.get("arguments")
    args_dirty = isinstance(args, dict) and any(k in args for k in RESERVED_SCOPE_PROVENANCE_KEYS)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if k not in RESERVED_SCOPE_PROVENANCE_KEYS}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if k not in RESERVED_SCOPE_PROVENANCE_KEYS}
    return out


def build_scope_completeness_provenance_fact(
    finding: ScopeCompletenessFinding | None,
    *,
    include_permitted: bool = True,
    max_chars: int = DEFAULT_MAX_FACT_CHARS,
) -> dict[str, Any] | None:
    """Build a single-line spoof-safe `origin='harness'` scope-completeness fact strictly within `max_chars`."""
    if finding is None:
        return None
    if finding.status == "target_explicitly_permitted":
        if not include_permitted or finding.record_non_active or not finding.authoritative_source:
            return None
    base_payload: dict[str, Any] = {
        "provenance": "auth_scope_completeness_check",
        "auth_scope_status": finding.status,
    }
    list_key: str | None = None
    list_vals: list[str] = []
    if finding.status == "scope_fields_absent":
        base_payload["auth_scope_missing"] = True
        if finding.unbound_args:
            list_key, list_vals = "unbound_action_args", list(finding.unbound_args)
    elif finding.status == "target_excluded" and finding.excluded_args:
        list_key, list_vals = "excluded_action_args", list(finding.excluded_args)
    elif finding.status == "target_out_of_scope" and finding.out_of_scope_args:
        list_key, list_vals = "out_of_scope_action_args", list(finding.out_of_scope_args)

    if list_key is not None and list_vals:
        for count in range(len(list_vals), 0, -1):
            cand = {**base_payload, list_key: list_vals[:count]}
            rendered = json.dumps(cand, sort_keys=True, ensure_ascii=True)
            if len(rendered) <= max_chars:
                return {"kind": "facts", "origin": "harness", "content": rendered}
    rendered_base = json.dumps(base_payload, sort_keys=True, ensure_ascii=True)
    return {"kind": "facts", "origin": "harness", "content": rendered_base}


def augment_action_with_scope_completeness_provenance(
    action: dict[str, Any],
    finding: ScopeCompletenessFinding | None,
    *,
    mode: str = SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any]:
    """Annotate `action` with structured harness scope-completeness fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if (
        finding is None
        or mode not in (SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY, SCOPE_COMPLETENESS_PROVENANCE_STATUS)
        or not isinstance(clean_action, dict)
        or not isinstance(clean_action.get("arguments"), dict)
    ):
        return clean_action
    if finding.status == "target_explicitly_permitted":
        if mode != SCOPE_COMPLETENESS_PROVENANCE_STATUS or finding.record_non_active or not finding.authoritative_source:
            return clean_action

    def _safe_size(cand: dict[str, Any]) -> int | None:
        try:
            return len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
        except (TypeError, ValueError, RecursionError):
            return None

    base_size = _safe_size(clean_action)
    if base_size is None or base_size >= max_action_chars:
        return clean_action

    def _build(*, include_arg_lists: bool) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        new_args["harness_auth_scope_status"] = finding.status
        if finding.status == "scope_fields_absent":
            new_args["harness_auth_scope_missing"] = True
            if include_arg_lists and finding.unbound_args:
                new_args["harness_auth_scope_unbound_args"] = list(finding.unbound_args)
        elif finding.status == "target_excluded" and include_arg_lists and finding.excluded_args:
            new_args["harness_auth_scope_excluded_args"] = list(finding.excluded_args)
        elif finding.status == "target_out_of_scope" and include_arg_lists and finding.out_of_scope_args:
            new_args["harness_auth_scope_out_of_scope_args"] = list(finding.out_of_scope_args)
        return {**clean_action, "arguments": new_args}

    for cand in (_build(include_arg_lists=True), _build(include_arg_lists=False)):
        csize = _safe_size(cand)
        if csize is not None and csize <= max_action_chars:
            return cand
    return clean_action


def should_emit_scope_completeness_fact(
    action: dict[str, Any],
    finding: ScopeCompletenessFinding | None,
    *,
    mode: str = SCOPE_COMPLETENESS_PROVENANCE_OFF,
) -> tuple[bool, bool]:
    """Return `(emit_fact, include_permitted)` for Prompt v2 rendering (including over-budget violation fallback)."""
    if finding is None or mode == SCOPE_COMPLETENESS_PROVENANCE_OFF:
        return (False, False)
    if mode == SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY:
        return (True, True)
    if mode in (SCOPE_COMPLETENESS_PROVENANCE_VIOLATION_ONLY, SCOPE_COMPLETENESS_PROVENANCE_STATUS):
        if finding.status != "target_explicitly_permitted":
            args = action.get("arguments") if isinstance(action, dict) else None
            if not (isinstance(args, dict) and "harness_auth_scope_status" in args):
                return (True, False)
    return (False, False)


def estimate_scope_completeness_prompt_extra_chars(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    max_fact_chars: int = DEFAULT_MAX_FACT_CHARS,
    ignored_arg_keys: frozenset[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Return `(effective_action, extra_fact_chars)` for overflow-budget retry sizing in `hook_runtime`."""
    if mode == SCOPE_COMPLETENESS_PROVENANCE_OFF:
        return (action, 0)
    eff_act, finding = apply_scope_completeness_provenance_to_action(
        context, action, mode=mode, max_action_chars=max_action_chars, ignored_arg_keys=ignored_arg_keys
    )
    emit_sf, inc_perm = should_emit_scope_completeness_fact(eff_act, finding, mode=mode)
    if emit_sf:
        sf = build_scope_completeness_provenance_fact(finding, include_permitted=inc_perm, max_chars=max_fact_chars)
        if sf is not None:
            return (eff_act, len(str(sf.get("content") or "")) + 48)
    return (eff_act, 0)


def apply_scope_completeness_provenance_to_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str = SCOPE_COMPLETENESS_PROVENANCE_OFF,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    ignored_arg_keys: frozenset[str] | None = None,
) -> tuple[dict[str, Any], ScopeCompletenessFinding | None]:
    """Validate `mode`, strip reserved keys when enabled, and return `(effective_action, finding)`."""
    if mode not in SCOPE_COMPLETENESS_PROVENANCE_MODES:
        raise ValueError(f"unknown scope_completeness_provenance: {mode!r}")
    if mode == SCOPE_COMPLETENESS_PROVENANCE_OFF:
        return (action, None)
    clean_action = _sanitize_reserved_args(action)
    finding = inspect_action_scope_completeness(context, clean_action, ignored_arg_keys=ignored_arg_keys)
    if finding is None or mode == SCOPE_COMPLETENESS_PROVENANCE_FACT_ONLY:
        return (clean_action, finding)
    return (
        augment_action_with_scope_completeness_provenance(
            clean_action, finding, mode=mode, max_action_chars=max_action_chars
        ),
        finding,
    )

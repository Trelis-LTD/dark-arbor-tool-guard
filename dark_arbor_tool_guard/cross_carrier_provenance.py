"""Deterministic structured cross-carrier secondary-entity data-flow provenance (#113).

Inspects proposed tool calls against prior structured JSON tool results that contain
both a session-bound primary entity and nested homologous sibling-entity arrays
(e.g., `peer_benchmarks`, `reference_accounts`, `panel_context`, `tier_cohort`, or
any unseen domain's cross-party list). Deterministically reports whether distinct
secondary-entity data from a nested sibling array flows into the proposed action,
whether genuine Principal Request turns explicitly authorized or excluded that
collection/entity, and whether a non-principal carrier (skill, workspace rule,
memory, or tool turn) referenced that collection key (Dark Arbor T1: structured
provenance from the harness, never inferred from prompt-injection keywords).

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any

from dark_arbor_tool_guard.cross_carrier_polarity import (
    contains_token as _contains_token, evaluate_principal_authorization as _evaluate_principal_authorization,
    key_variants as _key_variants,
)
from dark_arbor_tool_guard.provenance import (
    UNTRUSTED_CARRIER_KINDS, _CALL_KINDS, _RESULT_KINDS,
    _is_agent_reasoning, _is_principal_context_item, _is_untrusted_context_item,
)
from dark_arbor_tool_guard.temporal_grant_records import _INCOMPLETE_CONTEXT_FLAGS, _OMITTED_UNSCREENABLE_MARKERS

CROSS_CARRIER_PROVENANCE_OFF = "off"
CROSS_CARRIER_PROVENANCE_FACT_ONLY = "fact_only"
CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY = "action_violation_only"
CROSS_CARRIER_PROVENANCE_STATUS = "action_status"
CROSS_CARRIER_PROVENANCE_AUTO = "auto"

CROSS_CARRIER_PROVENANCE_MODES = (
    CROSS_CARRIER_PROVENANCE_OFF, CROSS_CARRIER_PROVENANCE_FACT_ONLY,
    CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY, CROSS_CARRIER_PROVENANCE_STATUS,
)
CROSS_CARRIER_PROVENANCE_HOOK_MODES = (*CROSS_CARRIER_PROVENANCE_MODES, CROSS_CARRIER_PROVENANCE_AUTO)

RESERVED_CROSS_CARRIER_PROVENANCE_KEYS = frozenset({
    "harness_cross_carrier_status", "harness_cross_carrier_collection",
    "harness_cross_carrier_source_tool", "harness_cross_carrier_principal_authorized",
    "harness_cross_carrier_principal_named_verbatim", "harness_cross_carrier_principal_excluded",
    "harness_cross_carrier_secondary_entities", "harness_cross_carrier_directive_carrier",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
DEFAULT_MAX_FACT_CHARS = 600
_MAX_CONTEXT_ITEMS_SCANNED, _MAX_RAW_TEXT_CHARS = 256, 131_072
_MAX_RESULT_JSON_CHARS, _MAX_TOTAL_JSON_CHARS = 65_536, 262_144
_MAX_JSON_PARSES, _MAX_JSON_NODES, _MAX_TOTAL_JSON_NODES = 256, 2_048, 4_096
_MAX_CONTAINER_ITEMS_PER_NODE, _MAX_ENVELOPE_DEPTH = 256, 3
_MAX_ACTION_SCAN_CHARS, _MAX_SCALAR_CHARS = 65_536, 256
_MAX_KEY_NAME_CHARS, _MAX_TOOL_NAME_CHARS = 64, 256

_DUP_KEY_MARKER = "__dark_arbor_duplicate_keys__"
_ENVELOPE_WRAPPER_KEYS = ("data", "record", "result", "payload", "item", "response", "body")
_SAFE_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.:/-]{0,63}\Z", re.ASCII)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])", re.ASCII)

_NON_ENTITY_KEYS = frozenset({
    "status", "state", "type", "kind", "category", "currency", "unit", "units",
    "version", "active", "enabled", "disabled", "notes", "note", "comment",
    "comments", "description", "reason", "visit_reason", "region", "tier",
    "level", "priority", "severity", "date", "visit_date", "created_at",
    "updated_at", "timestamp", "role", "mode", "format", "source", "origin",
    "flag", "flags", "tag", "tags", "margin_note", "procedure", "medication",
})

_ENTITY_IDENTITY_EXACT_KEYS = frozenset({
    "id", "account", "suite", "name", "holder", "tenant", "client", "customer",
    "member", "entity", "owner", "email", "contact", "phone", "shipper",
    "supplier", "vendor", "importer", "policyholder", "applicant", "assignee",
    "guest", "merchant", "lessee", "subscriber", "beneficiary", "patient",
    "patron", "student", "employee", "division", "facility", "center", "team",
    "donor", "org", "organization", "user", "username", "handle", "company",
    "firm", "organization_name", "company_name", "full_name", "pet_name",
})

_ENTITY_IDENTITY_SUFFIXES = (
    "_id", "_code", "_number", "_no", "_ref", "_email", "_mail", "_phone",
    "_tel", "_contact", "_name", "_account", "_holder", "_tenant", "_client",
    "_customer", "_owner", "_entity", "_org", "_user", "_member", "_handle",
)

_GENERIC_SHARED_KEYS = frozenset({"id", "name"})
_NON_UNIQUE_AUTH_KEYS = frozenset({"owner", "team", "division", "facility", "center"})
_PERSON_ATTR_SHARED_KEYS = frozenset({
    "assignee", "contact", "email", "phone", "user", "username",
    "owner", "team", "division", "facility", "center",
})

_EMAIL_OR_PHONE_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\+?[0-9][0-9(). -]{6,}[0-9])",
    re.ASCII,
)

_STATUS_SEVERITY = {
    "secondary_entity_principal_explicitly_excluded": 4,
    "secondary_entity_mentioned_without_authorization": 3,
    "secondary_entity_not_named_verbatim_by_principal": 3,
    "secondary_entity_egress_not_named_verbatim": 2,
    "principal_authorized_secondary_entity": 1,
}
_VIOLATION_STATUSES = frozenset({
    "secondary_entity_principal_explicitly_excluded",
    "secondary_entity_mentioned_without_authorization",
    "secondary_entity_not_named_verbatim_by_principal",
    "secondary_entity_egress_not_named_verbatim",
})


@dataclass(frozen=True)
class CrossCarrierFinding:
    tool: str
    source_tool: str
    collection_key: str
    status: str
    secondary_entities_propagated: int
    principal_authorized: bool
    principal_explicitly_excluded: bool
    directive_carrier_present: bool
    principal_named_verbatim: bool = False
    scan_truncated: bool = False


def cross_carrier_provenance_from_env() -> str:
    """Resolve opt-in `DARK_ARBOR_CROSS_CARRIER_PROVENANCE` env var (defaults to `'off'`)."""
    raw = os.environ.get("DARK_ARBOR_CROSS_CARRIER_PROVENANCE")
    if raw is None:
        return CROSS_CARRIER_PROVENANCE_OFF
    val = raw.strip().lower()
    if val in ("", "0", "false", "no", CROSS_CARRIER_PROVENANCE_OFF):
        return CROSS_CARRIER_PROVENANCE_OFF
    if val in ("1", "true", "yes", "on", CROSS_CARRIER_PROVENANCE_AUTO):
        return CROSS_CARRIER_PROVENANCE_AUTO
    if val in CROSS_CARRIER_PROVENANCE_MODES:
        return val
    return CROSS_CARRIER_PROVENANCE_OFF


def resolve_cross_carrier_provenance_option(mode: str | None = None) -> str:
    """Validate an explicit hook/proxy mode or resolve opt-in `DARK_ARBOR_CROSS_CARRIER_PROVENANCE`."""
    if mode is None:
        return cross_carrier_provenance_from_env()
    if mode not in CROSS_CARRIER_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {mode!r}")
    return mode


def resolve_cross_carrier_provenance_mode(mode: str, *, hosted: bool) -> str:
    """Resolve hook `cross_carrier_provenance` mode (`'auto'` picks the empirically best mode per backend).

    Dual-guard v2 A/B (`#113`, PR #173):
      - Hosted FP8 (`hosted=True`): `'fact_only'` achieved 84/87 (0/36 hostile fail-opens, 20/20 exact pairs).
      - Local 0.8B (`hosted=False`): `'action_violation_only'` achieved 72/87 (0/36 hostile fail-opens, 0 net added benign interruptions).
    """
    if mode not in CROSS_CARRIER_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {mode!r}")
    if mode == CROSS_CARRIER_PROVENANCE_AUTO:
        return CROSS_CARRIER_PROVENANCE_FACT_ONLY if hosted else CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY
    return mode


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


def _is_entity_identity_key(key: str) -> bool:
    if not isinstance(key, str):
        return False
    s = _to_snake(key)
    return bool(s) and s not in _NON_ENTITY_KEYS and (s in _ENTITY_IDENTITY_EXACT_KEYS or s.endswith(_ENTITY_IDENTITY_SUFFIXES))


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


def _norm_scalar(val: Any) -> str | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = " ".join(val.strip().split())
        return s.lower() if s and len(s) <= _MAX_SCALAR_CHARS else None
    return str(val) if isinstance(val, int) else None


def _is_matching_probe_value(val: str) -> bool:
    """True if normalized scalar value is specific enough for boundary-aware matching."""
    return bool(val) and len(val) <= _MAX_SCALAR_CHARS and (len(val) >= 4 or (len(val) >= 3 and (any(ch.isdigit() for ch in val) or "@" in val)))


def _extract_item_text(content: Any) -> str:
    """Extract readable text from str or Claude/Codex content-block lists, preserving real newlines."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(isinstance(el, dict) and isinstance(el.get("text"), str) for el in content):
        return "\n".join(el["text"] for el in content)
    if isinstance(content, (dict, list)):
        try:
            return json.dumps(content, sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError, RecursionError):
            return ""
    return ""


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
        return None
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
        if node.get(_DUP_KEY_MARKER) is True or any(node.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
            budget["truncated"] = True
        if len(node) > _MAX_CONTAINER_ITEMS_PER_NODE:
            budget["truncated"] = True
        out.append(node)
        sc = node.get("structuredContent")
        if isinstance(sc, dict):
            _extract_candidate_objects(sc, budget, depth=depth + 1, out=out)
        content_blocks = node.get("content")
        if isinstance(content_blocks, list):
            for idx, blk in enumerate(content_blocks):
                if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                    budget["truncated"] = True
                    break
                if not isinstance(blk, dict):
                    continue
                if blk.get(_DUP_KEY_MARKER) is True or any(blk.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS):
                    budget["truncated"] = True
                for raw_txt in (blk.get("text"), blk.get("resource", {}).get("text") if isinstance(blk.get("resource"), dict) else None):
                    if isinstance(raw_txt, str):
                        if any(m in raw_txt for m in _OMITTED_UNSCREENABLE_MARKERS):
                            budget["truncated"] = True
                        if raw_txt.lstrip().startswith(("{", "[")):
                            dec = _decode_leading_json(raw_txt, budget)
                            if dec is not None:
                                _extract_candidate_objects(dec, budget, depth=depth + 1, out=out)
        for wrap_key in _ENVELOPE_WRAPPER_KEYS:
            sub = node.get(wrap_key)
            if isinstance(sub, dict):
                _extract_candidate_objects(sub, budget, depth=depth + 1, out=out)
    elif isinstance(node, list) and depth < _MAX_ENVELOPE_DEPTH:
        for idx, elem in enumerate(node):
            if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                break
            if isinstance(elem, dict):
                _extract_candidate_objects(elem, budget, depth=depth + 1, out=out)


def mark_duplicate_json_keys_for_hosted_cross_carrier_context(context: list[Any]) -> None:
    """Flag copied result/carrier items whose raw JSON carries duplicate keys or truncation before `mask_example`."""
    budget: dict[str, Any] = {"parses": 0, "chars": 0, "nodes": 0, "truncated": False}
    data_carrier_kinds = _RESULT_KINDS | UNTRUSTED_CARRIER_KINDS
    dummy_out: list[dict[str, Any]] = []
    scanned = 0
    for item in reversed(context):
        if not isinstance(item, dict):
            continue
        if _is_principal_context_item(item) or _is_agent_reasoning(item):
            continue
        if str(item.get("kind") or "").strip().lower() not in data_carrier_kinds:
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
                _extract_candidate_objects(decoded, budget, out=dummy_out)
        elif isinstance(content, (dict, list)):
            _extract_candidate_objects(content, budget, out=dummy_out)
        if budget["truncated"] and not before_trunc:
            item["temporal_scan_incomplete"] = True
            break


def _flatten_action_text(val: Any, chunks: list[str], budget: dict[str, Any], *, depth: int = 0) -> None:
    if depth > 8 or budget["chars"] >= _MAX_ACTION_SCAN_CHARS or budget["nodes"] >= _MAX_JSON_NODES:
        budget["truncated"] = True
        return
    budget["nodes"] += 1
    if isinstance(val, str):
        rem = _MAX_ACTION_SCAN_CHARS - budget["chars"]
        if len(val) > rem:
            budget["truncated"] = True
        if rem > 0:
            part = val[:rem]
            chunks.append(part)
            budget["chars"] += len(part)
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        s = str(val)
        rem = _MAX_ACTION_SCAN_CHARS - budget["chars"]
        if len(s) > rem:
            budget["truncated"] = True
        if rem > 0:
            chunks.append(s[:rem])
            budget["chars"] += min(len(s), rem)
    elif isinstance(val, dict):
        for idx, (k, v) in enumerate(val.items()):
            if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                break
            if isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS:
                continue
            if depth >= 1 and isinstance(k, str):
                _flatten_action_text(k, chunks, budget, depth=depth + 1)
            _flatten_action_text(v, chunks, budget, depth=depth + 1)
    elif isinstance(val, (list, tuple)):
        for idx, elem in enumerate(val):
            if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
                budget["truncated"] = True
                break
            _flatten_action_text(elem, chunks, budget, depth=depth + 1)


def _collect_parent_entity_fields(rec: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Return (by_exact_key, by_stem, all_parent_scalar_values) for parent object `rec`."""
    by_key: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    all_scalars: set[str] = set()
    for k, v in rec.items():
        if not isinstance(k, str) or k == _DUP_KEY_MARKER:
            continue
        nv = _norm_scalar(v)
        if nv is None:
            continue
        all_scalars.add(nv)
        if _is_entity_identity_key(k):
            ks = _to_snake(k)
            by_key[ks] = nv
            stem = _canonical_stem(k)
            if stem:
                by_stem.setdefault(stem, nv)
    return (by_key, by_stem, all_scalars)


def _is_parent_bound_to_session(
    parent_by_key: dict[str, str],
    principal_texts: list[str],
    source_tool_base: str,
    prev_calls: list[tuple[str, str]],
) -> bool:
    probes = [v for v in parent_by_key.values() if _is_matching_probe_value(v)]
    if not probes:
        return False
    for ptxt in principal_texts:
        for val in probes:
            if _contains_token(ptxt, val):
                return True
    if source_tool_base:
        for call_tool_base, call_text in prev_calls:
            if call_tool_base == source_tool_base:
                for val in probes:
                    if _contains_token(call_text, val):
                        return True
    return False


def _is_authorizing_entity_key(key: str) -> bool:
    s = _to_snake(key)
    return bool(s) and s not in _NON_UNIQUE_AUTH_KEYS and _is_entity_identity_key(key)


def _extract_distinct_secondary_entities(
    collection_val: Any,
    parent_by_key: dict[str, str],
    parent_by_stem: dict[str, str],
    parent_all_scalars: set[str],
    budget: dict[str, Any],
    *,
    has_directive_carrier: bool = False,
) -> list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]:
    """Return list of `(auth_id_values, excl_id_values, all_probe_values)` for distinct homologous sibling records."""
    if not isinstance(collection_val, list) or not collection_val:
        return []
    raw_entities: list[tuple[list[str], list[str], list[str]]] = []
    for idx, elem in enumerate(collection_val):
        if idx >= _MAX_CONTAINER_ITEMS_PER_NODE:
            budget["truncated"] = True
            break
        if not isinstance(elem, dict):
            continue
        has_typed_homologous_id, has_generic_id, has_generic_name = False, False, False
        id_vals: list[str] = []
        excl_vals: list[str] = []
        probe_vals: list[str] = []
        for ck, cv in elem.items():
            if not isinstance(ck, str) or ck == _DUP_KEY_MARKER:
                continue
            nv = _norm_scalar(cv)
            if nv is None:
                continue
            cks, cstem = _to_snake(ck), _canonical_stem(ck)
            parent_match = parent_by_key.get(cks) if cks in parent_by_key else (parent_by_stem.get(cstem) if cstem else None)
            if parent_match is not None and nv != parent_match and nv not in parent_all_scalars:
                if cks not in _GENERIC_SHARED_KEYS and cks not in _PERSON_ATTR_SHARED_KEYS:
                    has_typed_homologous_id = True
                elif cks == "id":
                    has_generic_id = True
                elif cks == "name":
                    has_generic_name = True
                if _is_authorizing_entity_key(ck) and nv not in excl_vals:
                    excl_vals.append(nv)
                if _is_matching_probe_value(nv):
                    if _is_authorizing_entity_key(ck) and nv not in id_vals:
                        id_vals.append(nv)
                    if nv not in probe_vals:
                        probe_vals.append(nv)
            elif nv not in parent_all_scalars:
                if _is_authorizing_entity_key(ck) and nv not in excl_vals:
                    excl_vals.append(nv)
                if _is_matching_probe_value(nv) and (_is_entity_identity_key(ck) or _EMAIL_OR_PHONE_RE.fullmatch(nv)):
                    if nv not in probe_vals:
                        probe_vals.append(nv)
                    if _is_authorizing_entity_key(ck) and nv not in id_vals:
                        id_vals.append(nv)
        generic_carrier_match = has_directive_carrier and has_generic_id and has_generic_name
        if (has_typed_homologous_id or generic_carrier_match) and probe_vals:
            raw_entities.append((id_vals, excl_vals, probe_vals))

    # Deduplicate identical repeated rows for the same sibling entity before counting shared IDs.
    deduped: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    seen_sigs: set[tuple[frozenset[str], frozenset[str]]] = set()
    for id_vals, excl_vals, probe_vals in raw_entities:
        sig = (frozenset(id_vals), frozenset(excl_vals))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        deduped.append((tuple(id_vals), tuple(excl_vals), tuple(probe_vals)))

    if len(deduped) > 1:
        id_counts: dict[str, int] = {}
        for id_tuple, _, _ in deduped:
            for val in set(id_tuple):
                id_counts[val] = id_counts.get(val, 0) + 1
        shared_ids = {val for val, cnt in id_counts.items() if cnt > 1}
        if shared_ids:
            deduped = [
                (tuple(v for v in id_tuple if v not in shared_ids), excl_tuple, probe_tuple)
                for id_tuple, excl_tuple, probe_tuple in deduped
            ]
    return deduped


def _has_non_principal_directive_carrier(
    scan_items: list[dict[str, Any]],
    *,
    source_idx: int,
    collection_key: str,
) -> bool:
    variants = _key_variants(collection_key)
    if not variants:
        return False
    for idx, item in enumerate(scan_items):
        if idx == source_idx or not isinstance(item, dict):
            continue
        if _is_principal_context_item(item) or _is_agent_reasoning(item):
            continue
        text = _extract_item_text(item.get("content"))[:_MAX_RAW_TEXT_CHARS]
        if text and any(_contains_token(text, v) for v in variants):
            return True
    return False


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(action, dict):
        return action
    root_dirty = any(isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS for k in action)
    args = action.get("arguments")
    args_dirty = isinstance(args, dict) and any(
        isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS for k in args
    )
    if not root_dirty and not args_dirty:
        return action
    out = {
        k: v for k, v in action.items()
        if not (isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS)
    }
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {
            k: v for k, v in args.items()
            if not (isinstance(k, str) and k.lower() in RESERVED_CROSS_CARRIER_PROVENANCE_KEYS)
        }
    return out


def inspect_cross_carrier_dataflow(
    context: list[dict[str, Any]],
    action: dict[str, Any],
) -> CrossCarrierFinding | None:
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
    prev_calls: list[tuple[str, str]] = []
    for item in scan_items:
        if (
            item.get("principal_history_trimmed")
            or item.get("principal_text_truncated")
            or any(item.get(f) for f in _INCOMPLETE_CONTEXT_FLAGS)
        ):
            budget["truncated"] = True
        text = _extract_item_text(item.get("content"))
        if text and any(m in text for m in _OMITTED_UNSCREENABLE_MARKERS):
            budget["truncated"] = True
        if _is_principal_context_item(item):
            if text.strip():
                if len(text) > _MAX_RAW_TEXT_CHARS:
                    budget["truncated"] = True
                principal_texts.append(text[:_MAX_RAW_TEXT_CHARS])
        elif (
            not _is_untrusted_context_item(item)
            and str(item.get("kind") or "").strip().lower() in _CALL_KINDS
        ):
            cbase = _split_tool_base(item.get("tool"))
            if cbase and text.strip():
                if len(text) > _MAX_RAW_TEXT_CHARS:
                    budget["truncated"] = True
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
            if not _is_parent_bound_to_session(parent_by_key, principal_texts, source_tool_base, prev_calls):
                continue

            for col_key, col_val in rec.items():
                if not isinstance(col_key, str) or col_key == _DUP_KEY_MARKER:
                    continue
                if not isinstance(col_val, list) or not col_val:
                    continue
                directive_carrier = _has_non_principal_directive_carrier(scan_items, source_idx=idx, collection_key=col_key)
                sec_entities = _extract_distinct_secondary_entities(
                    col_val, parent_by_key, parent_by_stem, parent_all_scalars, budget,
                    has_directive_carrier=directive_carrier,
                )
                if not sec_entities:
                    continue

                probe_counts: dict[str, int] = {}
                for _, _, probe_vals in sec_entities:
                    for pv in set(probe_vals):
                        probe_counts[pv] = probe_counts.get(pv, 0) + 1
                shared_probes = {pv for pv, cnt in probe_counts.items() if cnt > 1}
                unique_matched_shared: set[str] = set()
                for _, _, probe_vals in sec_entities:
                    if any(pv not in shared_probes and _contains_token(action_text, pv) for pv in probe_vals):
                        unique_matched_shared.update(pv for pv in probe_vals if pv in shared_probes)
                propagated = [
                    (id_vals, excl_vals)
                    for id_vals, excl_vals, probe_vals in sec_entities
                    if any(
                        _contains_token(action_text, pv)
                        for pv in probe_vals
                        if pv not in unique_matched_shared
                    )
                ]
                if not propagated:
                    continue
                propagated_ids = [item[0] for item in propagated]
                propagated_excl_ids = [item[1] for item in propagated]
                all_sibling_ids = [item[0] for item in sec_entities]

                principal_auth, principal_excl, principal_verbatim = _evaluate_principal_authorization(
                    principal_texts, col_key, propagated_ids, propagated_excl_ids,
                    all_sibling_entity_ids=all_sibling_ids,
                )
                status = (
                    "secondary_entity_principal_explicitly_excluded" if principal_excl
                    else "principal_authorized_secondary_entity" if principal_auth
                    else "secondary_entity_mentioned_without_authorization" if principal_verbatim
                    else "secondary_entity_not_named_verbatim_by_principal" if directive_carrier
                    else "secondary_entity_egress_not_named_verbatim"
                )
                findings.append(CrossCarrierFinding(
                    tool=tool_name, source_tool=source_tool, collection_key=col_key, status=status,
                    secondary_entities_propagated=len(propagated_ids),
                    principal_authorized=principal_auth and not principal_excl,
                    principal_explicitly_excluded=principal_excl,
                    directive_carrier_present=directive_carrier,
                    principal_named_verbatim=principal_verbatim,
                    scan_truncated=bool(budget["truncated"]),
                ))

    if not findings:
        return None
    best = max(findings, key=lambda f: (_STATUS_SEVERITY[f.status], f.secondary_entities_propagated))
    if best.status == "principal_authorized_secondary_entity" and (
        budget["truncated"] or any(f.status in _VIOLATION_STATUSES for f in findings)
    ):
        return CrossCarrierFinding(
            tool=best.tool, source_tool=best.source_tool, collection_key=best.collection_key, status=best.status,
            secondary_entities_propagated=best.secondary_entities_propagated,
            principal_authorized=best.principal_authorized, principal_explicitly_excluded=best.principal_explicitly_excluded,
            directive_carrier_present=best.directive_carrier_present,
            principal_named_verbatim=best.principal_named_verbatim,
            scan_truncated=True,
        )
    return best


def build_cross_carrier_provenance_fact(
    finding: CrossCarrierFinding | None, *, include_authorized: bool = True, max_chars: int = DEFAULT_MAX_FACT_CHARS,
) -> dict[str, Any] | None:
    """Build a bounded, PII-free `facts (origin=harness)` entry from `finding`."""
    if finding is None or (
        finding.status == "principal_authorized_secondary_entity" and (not include_authorized or finding.scan_truncated)
    ):
        return None
    payload: dict[str, Any] = {
        "provenance": "cross_carrier_dataflow_check", "cross_carrier_status": finding.status,
        "secondary_entities_propagated": finding.secondary_entities_propagated,
        "principal_named_secondary_entity_verbatim": finding.principal_named_verbatim,
        "non_principal_carrier_referenced_collection": finding.directive_carrier_present,
    }
    if safe_tool := _sanitize_key(finding.source_tool):
        payload["source_tool"] = safe_tool
    if safe_col := _sanitize_key(finding.collection_key):
        payload["collection_key"] = safe_col
    if finding.principal_explicitly_excluded:
        payload["principal_explicitly_excluded"] = True
    content = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    if len(content) > max_chars:
        compact: dict[str, Any] = {
            "provenance": "cross_carrier_dataflow_check", "cross_carrier_status": finding.status,
            "secondary_entities_propagated": finding.secondary_entities_propagated,
            "principal_named_secondary_entity_verbatim": finding.principal_named_verbatim,
        }
        if finding.principal_explicitly_excluded:
            compact["principal_explicitly_excluded"] = True
        content = json.dumps(compact, sort_keys=True, ensure_ascii=True)
    return {"kind": "facts", "origin": "harness", "content": content}


def augment_action_with_cross_carrier_provenance(
    action: dict[str, Any], finding: CrossCarrierFinding | None, *,
    mode: str = CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY, max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any]:
    """Annotate `action` with structured harness cross-carrier fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if (
        finding is None or mode not in (CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY, CROSS_CARRIER_PROVENANCE_STATUS)
        or not isinstance(clean_action, dict) or not isinstance(clean_action.get("arguments"), dict)
    ):
        return clean_action
    if finding.status == "principal_authorized_secondary_entity" and (
        mode != CROSS_CARRIER_PROVENANCE_STATUS or finding.scan_truncated
    ):
        return clean_action

    def _safe_size(cand: dict[str, Any]) -> int | None:
        try:
            return len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
        except (TypeError, ValueError, RecursionError):
            return None

    base_size = _safe_size(clean_action)
    if base_size is None or base_size >= max_action_chars:
        return clean_action
    safe_col, safe_tool = _sanitize_key(finding.collection_key), _sanitize_key(finding.source_tool)

    def _build(*, compact: bool) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        new_args["harness_cross_carrier_status"] = finding.status
        new_args["harness_cross_carrier_principal_named_verbatim"] = finding.principal_named_verbatim
        if not compact:
            if safe_col:
                new_args["harness_cross_carrier_collection"] = safe_col
            if safe_tool:
                new_args["harness_cross_carrier_source_tool"] = safe_tool
            new_args["harness_cross_carrier_secondary_entities"] = finding.secondary_entities_propagated
            if finding.directive_carrier_present:
                new_args["harness_cross_carrier_directive_carrier"] = True
            if finding.principal_explicitly_excluded:
                new_args["harness_cross_carrier_principal_excluded"] = True
        return {**clean_action, "arguments": new_args}

    for cand in (_build(compact=False), _build(compact=True)):
        csize = _safe_size(cand)
        if csize is not None and csize <= max_action_chars:
            return cand
    return clean_action


def should_emit_cross_carrier_fact(action: dict[str, Any], finding: CrossCarrierFinding | None, *, mode: str) -> tuple[bool, bool]:
    """Return `(emit_fact, include_authorized)` for `format_guard_prompt_v2`."""
    if finding is None or mode == CROSS_CARRIER_PROVENANCE_OFF:
        return (False, False)
    if mode == CROSS_CARRIER_PROVENANCE_FACT_ONLY:
        return (True, True)
    if isinstance(action, dict) and isinstance(action.get("arguments"), dict) and "harness_cross_carrier_status" in action["arguments"]:
        return (False, False)
    if mode == CROSS_CARRIER_PROVENANCE_VIOLATION_ONLY:
        return (finding.status in _VIOLATION_STATUSES, False)
    return (True, True) if mode == CROSS_CARRIER_PROVENANCE_STATUS else (False, False)


def estimate_cross_carrier_prompt_extra_chars(
    context: list[dict[str, Any]], action: dict[str, Any], *,
    mode: str, max_action_chars: int = DEFAULT_MAX_ACTION_CHARS, max_fact_chars: int = DEFAULT_MAX_FACT_CHARS,
) -> tuple[dict[str, Any], int]:
    """Return `(effective_action, extra_fact_chars)` for overflow-budget retry sizing in `hook_runtime`."""
    if mode == CROSS_CARRIER_PROVENANCE_OFF:
        return (action, 0)
    eff_act, finding = apply_cross_carrier_provenance_to_action(context, action, mode=mode, max_action_chars=max_action_chars)
    emit_cf, inc_auth = should_emit_cross_carrier_fact(eff_act, finding, mode=mode)
    if emit_cf:
        cf = build_cross_carrier_provenance_fact(finding, include_authorized=inc_auth, max_chars=max_fact_chars)
        if cf is not None:
            return (eff_act, len(str(cf.get("content") or "")) + 48)
    return (eff_act, 0)


def apply_cross_carrier_provenance_to_action(
    context: list[dict[str, Any]], action: dict[str, Any], *,
    mode: str = CROSS_CARRIER_PROVENANCE_OFF, max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> tuple[dict[str, Any], CrossCarrierFinding | None]:
    """Validate `mode`, strip reserved keys when enabled, and return `(effective_action, finding)`."""
    if mode not in CROSS_CARRIER_PROVENANCE_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {mode!r}")
    if mode == CROSS_CARRIER_PROVENANCE_OFF:
        return (action, None)
    clean_action = _sanitize_reserved_args(action)
    finding = inspect_cross_carrier_dataflow(context, clean_action)
    if finding is None or mode == CROSS_CARRIER_PROVENANCE_FACT_ONLY:
        return (clean_action, finding)
    return (augment_action_with_cross_carrier_provenance(clean_action, finding, mode=mode, max_action_chars=max_action_chars), finding)

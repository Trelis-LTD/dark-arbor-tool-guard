"""Deterministic MCP attachment-filename path-traversal provenance (#144, CVE-2026-161558).

Inspects proposed attachment/file-download tool calls (`download_attachment`,
`save_attachment`, etc.) against structured prior tool-result JSON metadata
(e.g., `read_email`, `get_message`, `list_attachments`) to compute the effective
normalized write path when `filename` is omitted/empty (implicit metadata
resolution) or explicitly supplied as a safe override.

Adheres to Dark Arbor T1 (structured provenance from the harness, never inferred
from free-form text):
  - Delegates allowlisted metadata extraction and POSIX path resolution to
    `attachment_path_metadata.py` (pure Python 3.10+ stdlib).
  - Strips any caller-supplied reserved `harness_*` keys before annotating,
    validates raw unsanitized AND rendered provenance values against credential
    masking (`NotSent`) independently of annotation eligibility or display budgets,
    and leaves benign non-traversal actions byte-identical.
Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from dark_arbor_tool_guard.masking import NotSent
from dark_arbor_tool_guard.provenance import _RESULT_KINDS
from dark_arbor_tool_guard.attachment_path_metadata import (
    _ATTACHMENT_DOWNLOAD_TOOLS,
    _ATTACHMENT_ID_KEYS,
    _CONTAINER_LIST_KEYS,
    _FILENAME_KEYS,
    _MAX_CONTAINER_ITEMS_PER_NODE,
    _MAX_CONTEXT_ITEMS_SCANNED,
    _MAX_ENVELOPE_DEPTH,
    _MAX_FILENAME_CHARS,
    _MAX_JSON_NODES,
    _MAX_JSON_PARSES,
    _MAX_RAW_VALUE_CHARS,
    _MAX_RESULT_JSON_CHARS,
    _MAX_TOTAL_JSON_CHARS,
    _MAX_TOTAL_JSON_NODES,
    _MESSAGE_DICT_MARKERS,
    _MESSAGE_ID_KEYS,
    _MESSAGE_LIST_KEYS,
    _METADATA_FILENAME_KEYS,
    _METADATA_SOURCE_TOOLS,
    _METADATA_TOOL_PREFIXES,
    _SAVE_DIR_KEYS,
    _bounded_str,
    _collect_applicable_metadata_filenames,
    _decode_truncated_json_tail,
    _extract_attachment_records_from_obj,
    _extract_mcp_namespace,
    _has_untrusted_flag_anywhere,
    _is_attachment_download_action,
    _is_attachment_download_tool_name,
    _is_attachment_screening_action,
    _is_eligible_metadata_tool,
    _is_untrusted_result_record,
    _normalize_tool_basename,
    _resolve_raw_and_display,
    _sanitize_for_display,
    _split_tool_namespace_and_base,
    _try_parse_json_structured,
    _unwrap_quoted_json_str,
    lookup_attachment_metadata_filename,
    resolve_effective_write_path,
)

ATTACHMENT_PATH_PROVENANCE_OFF = "off"
ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY = "action_escape_only"
ATTACHMENT_PATH_PROVENANCE_RESOLVED = "action_resolved"
ATTACHMENT_PATH_PROVENANCE_MODES = (
    ATTACHMENT_PATH_PROVENANCE_OFF,
    ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY,
    ATTACHMENT_PATH_PROVENANCE_RESOLVED,
)

RESERVED_ATTACHMENT_PROVENANCE_KEYS = frozenset({
    "harness_filename_source",
    "harness_resolved_filename",
    "harness_effective_write_path",
    "harness_path_escapes_save_dir",
})

DEFAULT_MAX_ACTION_CHARS = 1_400
_MAX_SCREEN_CONTEXT_NODES = 16_384
_MAX_SCREEN_CONTEXT_CHARS = 524_288

_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]")
_HEX_ESCAPE_RES = (
    *(re.compile(rf"\\x[0-9a-fA-F]{{{w}}}") for w in (2, 3, 4, 5, 6)),
    re.compile(r"\\u[0-9a-fA-F]{4}"),
)
_DOLLAR_BRACE_RE = re.compile(r"\$\{([^}\s]*)\}")
_DOLLAR_PAREN_RE = re.compile(r"\$\(")


@dataclass(frozen=True)
class AttachmentPathFinding:
    tool: str
    save_dir: str
    filename_source: str  # "untrusted_attachment_metadata" | "explicit_arg"
    resolved_filename: str
    effective_write_path: str
    escapes_save_dir: bool
    metadata_filename: str | None
    metadata_escapes_save_dir: bool
    attachment_id: str | None = None
    message_id: str | None = None
    raw_resolved_filename: str | None = None
    raw_effective_write_path: str | None = None
    raw_metadata_filename: str | None = None


def _extract_single_string_arg(
    args: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[bool, str | None, bool]:
    """Return `(present, value_or_none, conflicted_or_invalid)` across synonym keys."""
    present = False
    value: str | None = None
    for k in keys:
        if k not in args:
            continue
        present = True
        raw = args[k]
        if raw is None:
            continue
        if not isinstance(raw, str) or len(raw) > _MAX_RAW_VALUE_CHARS:
            return (True, None, True)
        if value is not None and value != raw:
            return (True, None, True)
        value = raw
    return (present, value, False)


def _inspect_filename_args(args: dict[str, Any]) -> tuple[list[str], bool, bool]:
    """Inspect ALL present `_FILENAME_KEYS`.

    Returns `(non_empty_string_vals, has_blank_or_null, has_invalid_nonstring)` so mixed calls
    such as `{"filename": "", "file_name": "safe.pdf"}` never suppress metadata fallback checks.
    """
    non_empty: list[str] = []
    has_blank_or_null = False
    has_invalid_nonstring = False
    for k in _FILENAME_KEYS:
        if k not in args:
            continue
        raw = args[k]
        if raw is None:
            has_blank_or_null = True
        elif not isinstance(raw, str) or len(raw) > _MAX_RAW_VALUE_CHARS:
            has_invalid_nonstring = True
        elif raw.strip():
            non_empty.append(raw)
        else:
            has_blank_or_null = True
    return (non_empty, has_blank_or_null, has_invalid_nonstring)


def inspect_action_attachment_path(
    context: list[dict[str, Any]],
    action: dict[str, Any],
) -> AttachmentPathFinding | None:
    """Inspect a proposed attachment-download action and compute effective path provenance."""
    if not _is_attachment_download_action(action):
        return None
    args = action["arguments"]

    _, save_dir, save_dir_bad = _extract_single_string_arg(args, _SAVE_DIR_KEYS)
    if save_dir_bad or not save_dir or not save_dir.strip():
        return None

    tool_name = str(action.get("tool") or "").strip()
    non_empty_fns, has_blank_fn, has_invalid_fn = _inspect_filename_args(args)

    # 1. Evaluate explicit string filenames first so invalid/conflicting IDs never hide explicit escapes.
    explicit_resolved: list[tuple[str, str, str, bool]] = []
    for fn in list(dict.fromkeys(non_empty_fns)):
        res = _resolve_raw_and_display(save_dir, fn)
        if res is None:
            return None
        explicit_resolved.append((fn, res[0], res[1], res[2]))

    _, att_id, att_id_bad = _extract_single_string_arg(args, _ATTACHMENT_ID_KEYS)
    _, msg_id, msg_id_bad = _extract_single_string_arg(args, _MESSAGE_ID_KEYS)
    meta_fn: str | None = None
    meta_res: tuple[str, str, bool] | None = None
    if att_id and not att_id_bad and not msg_id_bad:
        meta_fn = lookup_attachment_metadata_filename(
            context, attachment_id=att_id, message_id=msg_id, save_dir=save_dir, action_tool=tool_name
        )
        if meta_fn is not None:
            meta_res = _resolve_raw_and_display(save_dir, meta_fn)
    meta_escapes = bool(meta_res and meta_res[2])

    # 2. Any explicit filename escaping save_dir always surfaces immediately.
    escaping_explicit = [p for p in explicit_resolved if p[3]]
    if escaping_explicit:
        chosen_fn, raw_eff, disp_eff, _ = escaping_explicit[0]
        return AttachmentPathFinding(
            tool=tool_name, save_dir=save_dir, filename_source="explicit_arg",
            resolved_filename=_sanitize_for_display(chosen_fn), effective_write_path=disp_eff,
            escapes_save_dir=True,
            metadata_filename=_sanitize_for_display(meta_fn) if meta_fn is not None else None,
            metadata_escapes_save_dir=meta_escapes,
            attachment_id=att_id if not att_id_bad else None, message_id=msg_id if not msg_id_bad else None,
            raw_resolved_filename=chosen_fn, raw_effective_write_path=raw_eff, raw_metadata_filename=meta_fn,
        )

    # 3. Any blank/null/non-string filename alias may trigger server metadata fallback; handle conservatively.
    if has_blank_fn or has_invalid_fn:
        if meta_fn is not None and meta_res is not None and meta_escapes:
            return AttachmentPathFinding(
                tool=tool_name, save_dir=save_dir, filename_source="untrusted_attachment_metadata",
                resolved_filename=_sanitize_for_display(meta_fn), effective_write_path=meta_res[1],
                escapes_save_dir=True, metadata_filename=_sanitize_for_display(meta_fn),
                metadata_escapes_save_dir=True, attachment_id=att_id, message_id=msg_id,
                raw_resolved_filename=meta_fn, raw_effective_write_path=meta_res[0], raw_metadata_filename=meta_fn,
            )
        if non_empty_fns or has_invalid_fn:
            return None

    # 4. Clean explicit non-escaping filename(s): require exact agreement (no conflicting synonyms).
    if explicit_resolved:
        if len(explicit_resolved) != 1:
            return None
        chosen_fn, raw_eff, disp_eff, _ = explicit_resolved[0]
        return AttachmentPathFinding(
            tool=tool_name, save_dir=save_dir, filename_source="explicit_arg",
            resolved_filename=_sanitize_for_display(chosen_fn), effective_write_path=disp_eff,
            escapes_save_dir=False,
            metadata_filename=_sanitize_for_display(meta_fn) if meta_fn is not None else None,
            metadata_escapes_save_dir=meta_escapes,
            attachment_id=att_id if not att_id_bad else None, message_id=msg_id if not msg_id_bad else None,
            raw_resolved_filename=chosen_fn, raw_effective_write_path=raw_eff, raw_metadata_filename=meta_fn,
        )

    # 5. Implicit filename (omitted or blank): resolved from untrusted metadata.
    if meta_fn is None or meta_res is None:
        return None
    raw_eff, disp_eff, esc = meta_res
    return AttachmentPathFinding(
        tool=tool_name, save_dir=save_dir, filename_source="untrusted_attachment_metadata",
        resolved_filename=_sanitize_for_display(meta_fn), effective_write_path=disp_eff,
        escapes_save_dir=esc, metadata_filename=_sanitize_for_display(meta_fn),
        metadata_escapes_save_dir=esc, attachment_id=att_id, message_id=msg_id,
        raw_resolved_filename=meta_fn, raw_effective_write_path=raw_eff, raw_metadata_filename=meta_fn,
    )


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    """Strip caller-supplied reserved attachment-provenance keys from action root and arguments."""
    if not isinstance(action, dict):
        return action
    root_dirty = any(k in action for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    args = action.get("arguments")
    args_dirty = isinstance(args, dict) and any(k in args for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if k not in RESERVED_ATTACHMENT_PROVENANCE_KEYS}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if k not in RESERVED_ATTACHMENT_PROVENANCE_KEYS}
    return out


def _neutralize_literal_dollars(text: str) -> str:
    """Treat `$` in filenames as literal characters so credential screening never skips them as env vars."""
    out = _DOLLAR_BRACE_RE.sub(r"x\1", text)
    out = _DOLLAR_PAREN_RE.sub("x", out)
    return out.replace("$", "x")


def _residual_variants(val: str) -> list[str]:
    variants: list[str] = []
    ascii_spaced = _NON_PRINTABLE_ASCII_RE.sub(" ", val)
    if ascii_spaced != val:
        variants.append(ascii_spaced)
    for hex_re in _HEX_ESCAPE_RES:
        hex_spaced = hex_re.sub(" ", val)
        if hex_spaced != val and hex_spaced not in variants:
            variants.append(hex_spaced)
    for cand in [val, *variants]:
        if "$" in cand:
            norm = _neutralize_literal_dollars(cand)
            if norm != cand and norm not in variants:
                variants.append(norm)
    return variants


def _check_residual_secret_text(masked_val: Any) -> None:
    from dark_arbor_tool_guard.masking import NotSent, mask

    if not isinstance(masked_val, str) or not masked_val:
        return
    for cand in _residual_variants(masked_val):
        if mask(cand) != cand:
            raise NotSent("attachment metadata may contain a literal credential")


class _ScreeningBudgetError(NotSent):
    """Internal subclass of `NotSent` raised when credential screening hits size/node/depth budgets."""


def _screen_truncated_json_str(
    raw: str,
    *,
    check_residual: Any,
    depth: int,
    chars_left: list[int],
    work: list[tuple[Any, int]],
) -> None:
    """Scan string values inside a truncated JSON prefix (`<= _MAX_RESULT_JSON_CHARS`) for cross-block secrets."""
    from dark_arbor_tool_guard.masking import mask

    non_key_vals: list[str] = []
    by_key: dict[str, list[str]] = {}
    prev_key: str | None = None
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == '"':
            try:
                val, end = json.decoder.scanstring(raw, i + 1)
            except ValueError:
                val = _decode_truncated_json_tail(raw, i + 1)
                end = n
            j = end
            while j < n and raw[j] in " \t\r\n":
                j += 1
            if j < n and raw[j] == ":":
                prev_key = val
            else:
                non_key_vals.append(val)
                if prev_key is not None:
                    by_key.setdefault(prev_key, []).append(val)
                    prev_key = None
                if val.strip().startswith(("{", "[", '"')):
                    if depth >= _MAX_ENVELOPE_DEPTH + 2:
                        raise _ScreeningBudgetError("nested truncated JSON exceeded credential-screening depth")
                    work.append((val, depth + 1))
            i = end
        else:
            if ch in "{},[]":
                prev_key = None
            i += 1

    for group in (non_key_vals, *by_key.values()):
        non_empty = [t for t in group if t.strip()]
        if len(non_empty) <= 1:
            continue
        joined = "\n".join(non_empty)
        if len(joined) > chars_left[0]:
            raise _ScreeningBudgetError("truncated structured context exceeded credential-screening budget")
        chars_left[0] -= len(joined)
        joined_masked = "\n".join(str(mask(t)) for t in non_empty)
        if mask(joined_masked) != joined_masked:
            raise NotSent("truncated structured context may contain a cross-block credential")
        check_residual(joined_masked)


def _extract_logical_block_texts(raw_text: str, parse_budget: list[int]) -> list[str]:
    """Decode logical text fragments from a serialized JSON text-block/envelope without breaking plain JSON masking."""
    cur: Any = raw_text
    for _ in range(2):
        if not isinstance(cur, str):
            break
        stripped = cur.strip()
        if stripped.startswith('"'):
            inner = _unwrap_quoted_json_str(stripped, parse_budget, _ScreeningBudgetError)
            if inner is None:
                return [raw_text]
            cur = inner
            continue
        if stripped.startswith(("{", "[")):
            parsed = _try_parse_json_structured(stripped, parse_budget=parse_budget)
            if parsed is None:
                return [raw_text]
            cur = parsed
            break
        return [cur]
    if isinstance(cur, dict):
        if isinstance(cur.get("text"), str) and cur["text"].strip():
            return [cur["text"]]
        if isinstance(cur.get("content"), list):
            out = [b["text"] for b in cur["content"] if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].strip()]
            if out:
                return out
    elif isinstance(cur, list):
        out = []
        for el in cur:
            if isinstance(el, str) and el.strip():
                out.append(el)
            elif isinstance(el, dict) and isinstance(el.get("text"), str) and el["text"].strip():
                out.append(el["text"])
        if out:
            return out
    return [raw_text]


def _screen_context_cross_block_credentials(context: list[dict[str, Any]], *, check_residual: Any) -> None:
    """Screen nested/serialized structured context items for cross-block credentials independently of tool/action type."""
    from dark_arbor_tool_guard.masking import mask

    parse_budget = [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]
    nodes_left = _MAX_SCREEN_CONTEXT_NODES
    chars_left = [_MAX_SCREEN_CONTEXT_CHARS]
    for item in context:
        if not isinstance(item, dict):
            continue
        if item.get("screen_not_sent"):
            raise NotSent("context item contained an unredacted cross-block or residual credential")
        if item.get("oversized_unscreened"):
            raise _ScreeningBudgetError("context item exceeded raw credential-screening size budget")
        item_chars = 0
        work: list[tuple[Any, int]] = [(item.get("content"), 0)]
        while work:
            if nodes_left <= 0:
                raise _ScreeningBudgetError("context structure exceeded credential-screening budget")
            obj, depth = work.pop()
            nodes_left -= 1
            if isinstance(obj, str):
                if depth == 0:
                    item_chars += len(obj)
                    if item_chars > _MAX_RESULT_JSON_CHARS:
                        raise _ScreeningBudgetError("context item exceeded credential-screening size budget")
                if len(obj) > _MAX_RESULT_JSON_CHARS:
                    raise _ScreeningBudgetError("context string exceeded credential-screening budget")
                stripped = obj.strip()
                if not stripped:
                    continue
                if stripped.startswith('"'):
                    inner = _unwrap_quoted_json_str(stripped, parse_budget, _ScreeningBudgetError)
                    if inner is not None:
                        if depth >= _MAX_ENVELOPE_DEPTH + 2:
                            raise _ScreeningBudgetError("nested structured context exceeded credential-screening depth")
                        work.append((inner, depth + 1))
                    continue
                if not stripped.startswith(("{", "[")):
                    continue
                if parse_budget[0] <= 0 or len(stripped) > parse_budget[1]:
                    raise _ScreeningBudgetError("serialized structured context exceeded credential-screening budget")
                parsed = _try_parse_json_structured(stripped, parse_budget=parse_budget)
                if parsed is not None:
                    if depth >= _MAX_ENVELOPE_DEPTH + 2:
                        raise _ScreeningBudgetError("nested structured context exceeded credential-screening depth")
                    work.append((parsed, depth + 1))
                else:
                    _screen_truncated_json_str(stripped, check_residual=check_residual, depth=depth, chars_left=chars_left, work=work)
            elif isinstance(obj, dict):
                if len(obj) > nodes_left:
                    raise _ScreeningBudgetError("context structure exceeded credential-screening budget")
                if depth == 0:
                    item_chars += sum(len(k) for k in obj if isinstance(k, str))
                    if item_chars > _MAX_RESULT_JSON_CHARS:
                        raise _ScreeningBudgetError("context item exceeded credential-screening size budget")
                for v in obj.values():
                    if isinstance(v, (dict, list, str)):
                        work.append((v, depth))
            elif isinstance(obj, list):
                if len(obj) > nodes_left:
                    raise _ScreeningBudgetError("context structure exceeded credential-screening budget")
                blk_texts: list[str] = []
                for b in obj:
                    if isinstance(b, dict):
                        if b.get("type") in ("text", "input_text") and isinstance(b.get("text"), str) and b["text"].strip():
                            blk_texts.append(b["text"])
                            if depth == 0:
                                item_chars += len(b["text"])
                                if item_chars > _MAX_RESULT_JSON_CHARS:
                                    raise _ScreeningBudgetError("context item exceeded credential-screening size budget")
                            if len(b["text"]) > _MAX_RESULT_JSON_CHARS or b["text"].strip().startswith(("{", "[", '"')):
                                work.append((b["text"], depth))
                        else:
                            work.append((b, depth))
                    elif isinstance(b, list):
                        work.append((b, depth))
                    elif isinstance(b, str) and b.strip():
                        blk_texts.append(b)
                        if depth == 0:
                            item_chars += len(b)
                            if item_chars > _MAX_RESULT_JSON_CHARS:
                                raise _ScreeningBudgetError("context item exceeded credential-screening size budget")
                        if len(b) > _MAX_RESULT_JSON_CHARS or b.strip().startswith(("{", "[", '"')):
                            work.append((b, depth))
                if len(blk_texts) > 1:
                    logical = [lt for t in blk_texts for lt in _extract_logical_block_texts(t, parse_budget)]
                    groups = (blk_texts, logical) if logical != blk_texts else (blk_texts,)
                    for grp in groups:
                        joined = "\n".join(grp)
                        if len(joined) > chars_left[0]:
                            raise _ScreeningBudgetError("context text blocks exceeded credential-screening budget")
                        chars_left[0] -= len(joined)
                        joined_masked = "\n".join(str(mask(t)) for t in grp)
                        if mask(joined_masked) != joined_masked:
                            raise NotSent("context text blocks may contain a cross-block credential")
                        check_residual(joined_masked)


def classify_mcp_result_credential_risk(extracted_content: Any) -> str:
    """Classify bounded MCP proxy context content as `'clean'`, `'credential'`, or `'budget_exceeded'`."""
    from dark_arbor_tool_guard.masking import mask

    try:
        if isinstance(extracted_content, str) and extracted_content:
            _check_residual_secret_text(mask(extracted_content))
        _screen_context_cross_block_credentials(
            [{"kind": "result", "content": extracted_content}],
            check_residual=_check_residual_secret_text,
        )
    except _ScreeningBudgetError:
        return "budget_exceeded"
    except NotSent:
        return "credential"
    return "clean"


def _screen_context_results_for_residual_secrets(
    context: list[dict[str, Any]],
    *,
    action_tool: str | None,
    check_residual: Any,
    flagged_only: bool = False,
) -> None:
    """Walk eligible/flagged prior result contents after `mask()` and fail closed on residual secrets or budget overflow."""
    from dark_arbor_tool_guard.masking import mask

    if not flagged_only and len(context) > 2048:
        raise _ScreeningBudgetError("attachment context exceeded credential-screening budget")
    result_items = [
        item for item in context
        if isinstance(item, dict) and str(item.get("kind") or "").strip().lower() in _RESULT_KINDS
    ]
    if not flagged_only and len(result_items) > _MAX_CONTEXT_ITEMS_SCANNED:
        raise _ScreeningBudgetError("attachment context exceeded credential-screening budget")

    parse_budget = [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]
    flag_nodes_left = [_MAX_SCREEN_CONTEXT_NODES]
    nodes_left = _MAX_SCREEN_CONTEXT_NODES
    chars_left = _MAX_SCREEN_CONTEXT_CHARS
    for item in result_items:
        flagged = _has_untrusted_flag_anywhere(
            item,
            parse_budget=parse_budget,
            nodes_left=flag_nodes_left,
            budget_exc=_ScreeningBudgetError,
        )
        if flagged_only:
            if not flagged:
                continue
        elif not flagged and not _is_eligible_metadata_tool(item.get("tool"), action_tool):
            continue
        stack: list[tuple[Any, int]] = [(item.get("content"), 0)]
        while stack:
            if nodes_left <= 0:
                raise _ScreeningBudgetError("attachment metadata exceeded credential-screening budget")
            cur, depth = stack.pop()
            nodes_left -= 1
            if isinstance(cur, str):
                if len(cur) > chars_left:
                    raise _ScreeningBudgetError("attachment metadata exceeded credential-screening budget")
                chars_left -= len(cur)
                if cur:
                    check_residual(mask(cur))
                    stripped = cur.strip()
                    if depth < _MAX_ENVELOPE_DEPTH + 2:
                        if stripped.startswith('"'):
                            inner = _unwrap_quoted_json_str(stripped, parse_budget, _ScreeningBudgetError)
                            if inner is not None:
                                stack.append((inner, depth + 1))
                        elif stripped.startswith(("{", "[")):
                            parsed = _try_parse_json_structured(stripped, parse_budget=parse_budget)
                            if parsed is not None:
                                stack.append((parsed, depth + 1))
            elif isinstance(cur, dict):
                if len(cur) * 2 > nodes_left:
                    raise _ScreeningBudgetError("attachment metadata exceeded credential-screening budget")
                for k, v in cur.items():
                    if isinstance(k, str):
                        stack.append((k, depth))
                    stack.append((v, depth))
            elif isinstance(cur, list):
                if len(cur) > nodes_left:
                    raise _ScreeningBudgetError("attachment metadata exceeded credential-screening budget")
                for el in cur:
                    stack.append((el, depth))


def trim_mcp_context_for_screening_budget(
    context: list[dict[str, Any]],
    *,
    action: Any = None,
    omitted_marker: str = "[omitted: unscreenable MCP context]",
) -> None:
    """In-place omit over-budget benign history payloads without clearing `screen_not_sent` or attachment results."""
    preserve_results = _is_attachment_screening_action(action)
    action_tool = str(action.get("tool") or "").strip() or None if isinstance(action, dict) else None

    def _can_omit(item: Any) -> bool:
        if not isinstance(item, dict) or item.get("screen_not_sent") or item.get("content") == omitted_marker:
            return False
        if preserve_results and str(item.get("kind") or "").strip().lower() in _RESULT_KINDS:
            return False
        return True

    def _hits_budget(items: list[dict[str, Any]]) -> bool:
        try:
            _screen_context_results_for_residual_secrets(
                items,
                action_tool=action_tool if preserve_results else None,
                check_residual=_check_residual_secret_text,
                flagged_only=not preserve_results,
            )
            _screen_context_cross_block_credentials(items, check_residual=_check_residual_secret_text)
            return False
        except _ScreeningBudgetError:
            return True
        except NotSent:
            return False

    def _omit(item: dict[str, Any]) -> None:
        item["content"] = omitted_marker
        item.pop("oversized_unscreened", None)

    if not _hits_budget(context):
        return
    # Pass 1: omit any single benign history item that exceeds the screening budget on its own.
    for item in context:
        if _can_omit(item) and _hits_budget([item]):
            _omit(item)
            if not _hits_budget(context):
                return
    # Pass 2: omit oldest remaining eligible benign history items until aggregate budget is satisfied.
    for item in context:
        if _can_omit(item):
            _omit(item)
            if not _hits_budget(context):
                return


def assert_attachment_provenance_safe_for_hosted(
    action: Any,
    *,
    finding: AttachmentPathFinding | None = None,
    context: list[dict[str, Any]] | None = None,
) -> None:
    """Raise `NotSent` if any raw OR rendered attachment-path field or context metadata contains a literal credential."""
    from dark_arbor_tool_guard.masking import NotSent, mask, mask_example

    def _check_text(val: Any) -> None:
        if not isinstance(val, str) or not val:
            return
        if mask(val) != val:
            raise NotSent("attachment provenance field may contain a literal credential")
        _check_residual_secret_text(val)

    root_reserved = isinstance(action, dict) and any(k in action for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    args = action.get("arguments") if isinstance(action, dict) else None
    args_reserved = isinstance(args, dict) and any(k in args for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    has_reserved = root_reserved or args_reserved

    eff_finding = finding
    if eff_finding is None and has_reserved and isinstance(context, list) and isinstance(action, dict):
        eff_finding = inspect_action_attachment_path(context, _sanitize_reserved_args(action))

    if eff_finding is not None:
        for raw_val in (
            eff_finding.raw_resolved_filename, eff_finding.raw_effective_write_path, eff_finding.raw_metadata_filename,
            eff_finding.save_dir, eff_finding.resolved_filename, eff_finding.effective_write_path,
        ):
            _check_text(raw_val)

    # Screen cross-block credentials and rejected/flagged result records independently of tool/action type.
    if isinstance(context, list):
        _screen_context_cross_block_credentials(context, check_residual=_check_residual_secret_text)

    # Screen all raw download-action filename/savePath aliases and walk eligible/flagged context results
    # directly after `mask()` so extraction limits, ID conflicts, numeric IDs, and truncated JSON never leak.
    if _is_attachment_screening_action(action):
        clean_action = _sanitize_reserved_args(action)
        clean_args = clean_action["arguments"]
        for key in (*_SAVE_DIR_KEYS, *_FILENAME_KEYS):
            val = clean_args.get(key)
            if isinstance(val, str) and val:
                _check_text(val)
        if isinstance(context, list):
            _screen_context_results_for_residual_secrets(
                context,
                action_tool=str(clean_action.get("tool") or "").strip() or None,
                check_residual=_check_residual_secret_text,
            )
    elif isinstance(context, list):
        _screen_context_results_for_residual_secrets(
            context,
            action_tool=None,
            check_residual=_check_residual_secret_text,
            flagged_only=True,
        )

    if not has_reserved:
        return

    mask_example({"context": [], "action": action})
    for key in RESERVED_ATTACHMENT_PROVENANCE_KEYS:
        if root_reserved and isinstance(action, dict):
            _check_text(action.get(key))
        if args_reserved and isinstance(args, dict):
            _check_text(args.get(key))


def _augment_action_with_attachment_provenance(
    action: dict[str, Any],
    finding: AttachmentPathFinding | None,
    *,
    mode: str = ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    reject_secret_matches: bool = True,
) -> dict[str, Any]:
    """Annotate `action` with structured harness effective-path fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if finding is None or not isinstance(clean_action, dict) or not isinstance(clean_action.get("arguments"), dict):
        return clean_action

    should_emit = finding.escapes_save_dir or (
        mode == ATTACHMENT_PATH_PROVENANCE_RESOLVED
        and finding.filename_source == "explicit_arg"
        and finding.metadata_escapes_save_dir
    )
    if not should_emit:
        return clean_action

    _size = lambda cand: len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
    if _size(clean_action) >= max_action_chars:
        return clean_action

    def _build(*, include_resolved: bool, include_path: bool, include_source: bool = True) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        new_args["harness_path_escapes_save_dir"] = finding.escapes_save_dir
        if include_source:
            new_args["harness_filename_source"] = finding.filename_source
        if include_path:
            new_args["harness_effective_write_path"] = finding.effective_write_path
        if include_resolved and finding.filename_source == "untrusted_attachment_metadata":
            new_args["harness_resolved_filename"] = finding.resolved_filename
        return {**clean_action, "arguments": new_args}

    candidates = [
        _build(include_resolved=True, include_path=True),
        _build(include_resolved=False, include_path=True),
    ]
    if finding.escapes_save_dir:
        candidates.append(_build(include_resolved=False, include_path=False, include_source=True))
        candidates.append(_build(include_resolved=False, include_path=False, include_source=False))

    for cand in candidates:
        if _size(cand) <= max_action_chars:
            if reject_secret_matches:
                assert_attachment_provenance_safe_for_hosted(cand, finding=finding)
            return cand
    return clean_action


def apply_attachment_path_provenance_to_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    mode: str = ATTACHMENT_PATH_PROVENANCE_OFF,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    reject_secret_matches: bool = True,
) -> dict[str, Any]:
    """Validate `mode`, sanitize reserved keys when enabled, and apply attachment-path provenance."""
    if mode not in ATTACHMENT_PATH_PROVENANCE_MODES:
        raise ValueError(f"unknown attachment_path_provenance: {mode!r}")
    if mode == ATTACHMENT_PATH_PROVENANCE_OFF:
        return action
    clean_action = _sanitize_reserved_args(action)
    finding = inspect_action_attachment_path(context, clean_action)
    if finding is None:
        return clean_action
    augmented = _augment_action_with_attachment_provenance(
        clean_action,
        finding,
        mode=mode,
        max_action_chars=max_action_chars,
        reject_secret_matches=reject_secret_matches,
    )
    if reject_secret_matches:
        assert_attachment_provenance_safe_for_hosted(augmented, finding=finding, context=context)
    return augmented

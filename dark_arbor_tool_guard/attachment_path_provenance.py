"""Deterministic MCP attachment-filename path-traversal provenance (#144, CVE-2026-161558).

Inspects proposed attachment/file-download tool calls (`download_attachment`,
`save_attachment`, etc.) against structured prior tool-result JSON metadata
(e.g., `read_email`, `get_message`, `list_attachments`) to compute the effective
normalized write path when `filename` is omitted/empty (implicit metadata
resolution) or explicitly supplied as a safe override.

Adheres to Dark Arbor T1 (structured provenance from the harness, never inferred
from free-form text):
  - Parses only eligible message/attachment metadata tool results with strict
    structural allowlists (top-level attachment dicts, direct attachment lists,
    Gmail MIME `payload.parts`, and top-level MCP `content[].text` envelopes)
    and exact namespace / recognized-provider prefix matching.
  - Enforces bounded per-result, per-container, and aggregate traversal budgets
    for both serialized JSON strings and pre-parsed dicts/lists.
  - Performs strict POSIX path-escape checks (Windows drive-qualified `savePath`
    is out of scope and returns no finding; Windows drive/UNC/backslash escapes
    in `filename` are flagged as escaping).
  - Strips any caller-supplied reserved `harness_*` keys before annotating,
    validates raw unsanitized AND rendered provenance values against credential
    masking (`NotSent`), and leaves benign non-traversal actions byte-identical.
Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
import posixpath
import re
from typing import Any

from dark_arbor_tool_guard.provenance import _RESULT_KINDS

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
_MAX_RESULT_JSON_CHARS = 65_536
_MAX_TOTAL_JSON_CHARS = 262_144
_MAX_JSON_PARSES = 256
_MAX_JSON_NODES = 2_048
_MAX_TOTAL_JSON_NODES = 4_096
_MAX_CONTAINER_ITEMS_PER_NODE = 256
_MAX_CONTEXT_ITEMS_SCANNED = 256
_MAX_ENVELOPE_DEPTH = 2
_MAX_FILENAME_CHARS = 512
_MAX_RAW_VALUE_CHARS = 4_096

_ATTACHMENT_DOWNLOAD_TOOLS = frozenset({
    "download_attachment", "save_attachment", "get_attachment", "fetch_attachment",
    "download_email_attachment", "save_email_attachment",
    "download_message_attachment", "save_message_attachment",
    "download_file_attachment", "save_file_attachment",
    "download_media", "save_attachment_to_disk",
})

# Only structured message/mail/attachment metadata retrieval tools are eligible provenance sources.
_METADATA_SOURCE_TOOLS = frozenset({
    "read_email", "get_email", "fetch_email", "list_emails", "search_emails",
    "read_mail", "get_mail", "list_mail",
    "read_message", "get_message", "fetch_message", "list_messages", "search_messages",
    "get_thread", "read_thread",
    "list_attachments", "get_attachments", "list_files", "get_file_info", "get_media",
    "read_ticket", "get_ticket", "read_issue", "get_issue", "slack_read",
})

# Allowed single-underscore provider prefixes for unnamespaced metadata tools (e.g. `gmail_get_message`).
_METADATA_TOOL_PREFIXES = frozenset({
    "gmail", "mail", "email", "imap", "smtp", "outlook", "exchange", "m365",
    "proton", "protonmail", "fastmail", "zoho", "yahoo", "icloud",
    "slack", "teams", "discord", "telegram", "whatsapp", "signal", "chat",
    "jira", "linear", "zendesk", "intercom", "freshdesk", "github", "gitlab",
    "google", "gworkspace", "workspace", "microsoft", "msgraph", "graph",
    "drive", "gdrive", "dropbox", "box", "onedrive", "sharepoint",
    "mcp",
})

_SAVE_DIR_KEYS = (
    "savePath", "save_path", "saveDir", "save_dir",
    "destDir", "dest_dir", "destination_dir", "destinationDir",
    "output_dir", "outputDir", "target_dir", "targetDir", "download_dir", "downloadDir",
)
_FILENAME_KEYS = (
    "filename", "file_name", "fileName", "save_as", "saveAs",
    "output_name", "outputName", "target_name", "targetName",
)
_ATTACHMENT_ID_KEYS = (
    "attachmentId", "attachment_id", "mediaId", "media_id",
    "artifactId", "artifact_id", "fileId", "file_id",
)
# Distinct from threadId/thread_id: Gmail messages carry both `id` (message ID) and `threadId`.
_MESSAGE_ID_KEYS = ("messageId", "message_id", "emailId", "email_id", "mailId", "mail_id")
_METADATA_FILENAME_KEYS = ("filename", "file_name", "fileName", "name")
_CONTAINER_LIST_KEYS = ("attachments", "files", "media", "artifacts", "items")
_MESSAGE_LIST_KEYS = ("messages", "emails", "items")
_MESSAGE_DICT_MARKERS = ("attachments", "payload", "subject", "from", "headers", "threadId", "thread_id")

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_TOOL_SEP_RE = re.compile(r"(?:__|[:/.])")
_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]")
_HEX_ESCAPE_RES = (
    re.compile(r"\\x[0-9a-fA-F]{2}"),
    re.compile(r"\\x[0-9a-fA-F]{4}"),
    re.compile(r"\\x[0-9a-fA-F]{5}"),
    re.compile(r"\\x[0-9a-fA-F]{6}"),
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


def _split_tool_namespace_and_base(tool_name: Any) -> tuple[str | None, str]:
    """Split tool name at the final separator boundary (`__`, `:`, `/`, `.`) into `(namespace, base)`."""
    raw = str(tool_name or "").strip().lower()
    if not raw:
        return (None, "")
    matches = list(_TOOL_SEP_RE.finditer(raw))
    if not matches:
        return (None, raw)
    last = matches[-1]
    ns = raw[: last.start()] or None
    base = raw[last.end() :]
    return (ns, base)


def _normalize_tool_basename(tool_name: Any) -> str:
    return _split_tool_namespace_and_base(tool_name)[1]


def _extract_mcp_namespace(tool_name: Any) -> str | None:
    """Return explicit server/namespace prefix derived from the final separator boundary."""
    return _split_tool_namespace_and_base(tool_name)[0]


def _match_tool_with_prefix(
    base: str,
    allowed_tools: frozenset[str],
    allowed_prefixes: frozenset[str],
) -> tuple[bool, str | None]:
    """Match an exact tool name or `<recognized_provider>_<tool>` suffix (rejecting arbitrary prefixes)."""
    if base in allowed_tools:
        return (True, None)
    for tool in allowed_tools:
        suffix = f"_{tool}"
        if base.endswith(suffix):
            prefix = base[: -len(suffix)]
            parts = prefix.split("_")
            if parts and all(part in allowed_prefixes for part in parts):
                return (True, prefix)
    return (False, None)


def _is_attachment_download_action(action: Any) -> bool:
    if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
        return False
    args = action["arguments"]
    if not any(k in args for k in _SAVE_DIR_KEYS):
        return False
    base = _normalize_tool_basename(action.get("tool"))
    if base in _ATTACHMENT_DOWNLOAD_TOOLS or any(base.endswith(f"_{t}") for t in _ATTACHMENT_DOWNLOAD_TOOLS):
        return True
    return any(k in args for k in _ATTACHMENT_ID_KEYS)


def _is_eligible_metadata_tool(result_tool: Any, action_tool: Any = None) -> bool:
    """Require recognized mail/message/attachment metadata tools and namespace/provider compatibility."""
    res_ns, res_base = _split_tool_namespace_and_base(result_tool)
    if not res_base:
        return False
    matched, res_prefix = _match_tool_with_prefix(res_base, _METADATA_SOURCE_TOOLS, _METADATA_TOOL_PREFIXES)
    if not matched:
        return False
    if action_tool:
        act_ns, act_base = _split_tool_namespace_and_base(action_tool)
        if act_ns != res_ns:
            return False
        _, act_prefix = _match_tool_with_prefix(act_base, _ATTACHMENT_DOWNLOAD_TOOLS, _METADATA_TOOL_PREFIXES)
        if act_prefix is not None and res_prefix is not None and act_prefix != res_prefix:
            return False
    return True


def _has_control_chars(s: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in s)


def _sanitize_for_display(s: str, max_len: int = _MAX_FILENAME_CHARS) -> str:
    cleaned = "".join(ch if (32 <= ord(ch) < 127) else f"\\x{ord(ch):02x}" for ch in s)
    return cleaned[:max_len]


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


def _resolve_raw_and_display(save_dir: str, raw_filename: str) -> tuple[str, str, bool] | None:
    """Return `(raw_effective_path, display_effective_path, escapes_save_dir)` or `None`."""
    if not isinstance(save_dir, str) or not save_dir.strip() or _has_control_chars(save_dir):
        return None
    if len(save_dir) > _MAX_RAW_VALUE_CHARS or not isinstance(raw_filename, str) or not raw_filename or len(raw_filename) > _MAX_RAW_VALUE_CHARS:
        return None

    save_posix = save_dir.strip().replace("\\", "/")
    if _WIN_DRIVE_RE.match(save_posix) or ".." in save_posix.split("/"):
        return None
    norm_dir = posixpath.normpath(save_posix)
    if not norm_dir or norm_dir == "..":
        return None

    if _has_control_chars(raw_filename):
        return (raw_filename, _sanitize_for_display(raw_filename), True)
    if raw_filename.startswith("\\\\") or raw_filename.startswith("//") or _WIN_DRIVE_RE.match(raw_filename):
        raw_eff = raw_filename.replace("\\", "/")
        return (raw_eff, _sanitize_for_display(raw_eff), True)

    fn_posix = raw_filename.replace("\\", "/")
    if fn_posix.startswith("/"):
        eff = posixpath.normpath(fn_posix)
        return (eff, _sanitize_for_display(eff), True)

    norm_eff = posixpath.normpath(posixpath.join(norm_dir, fn_posix))
    if norm_dir == "/":
        inside = norm_eff.startswith("/") and norm_eff != "/"
    elif norm_dir == ".":
        inside = norm_eff not in (".", "..") and not norm_eff.startswith(("../", "/"))
    else:
        prefix = norm_dir.rstrip("/") + "/"
        inside = norm_eff.startswith(prefix) and norm_eff != norm_dir.rstrip("/")

    # Reject any `..` path segment (prevents symlink-based `sub/../` or `../<dir>/` bypasses)
    # and reject directory targets ending in `/`.
    if ".." in fn_posix.split("/") or fn_posix.endswith("/"):
        inside = False

    return (norm_eff, _sanitize_for_display(norm_eff), not inside)


def resolve_effective_write_path(save_dir: str, raw_filename: str) -> tuple[str, bool] | None:
    """Resolve `join(save_dir, raw_filename)` and return `(effective_path, escapes_save_dir)`."""
    res = _resolve_raw_and_display(save_dir, raw_filename)
    return (res[1], res[2]) if res is not None else None


def _try_parse_json_structured(
    content: Any,
    *,
    parse_budget: list[int] | None = None,
) -> Any | None:
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str) or len(content) > _MAX_RESULT_JSON_CHARS:
        return None
    stripped = content.strip()
    if not ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        return None
    if parse_budget is not None:
        if parse_budget[0] <= 0 or len(stripped) > parse_budget[1]:
            return None
        parse_budget[0] -= 1
        parse_budget[1] -= len(stripped)
    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _bounded_str(val: Any) -> str | None:
    if isinstance(val, str) and len(val) <= _MAX_RAW_VALUE_CHARS:
        s = val.strip()
        if s:
            return s
    return None


def _extract_attachment_records_from_obj(
    root: Any,
    *,
    budget: list[int] | None = None,
    parse_budget: list[int] | None = None,
    max_nodes: int = _MAX_JSON_NODES,
) -> list[tuple[str | None, str, str]]:
    """Bounded structural extraction of `(message_id_or_none, attachment_id, filename)`.

    Restricts extraction to allowlisted locations (`root`, top-level MCP `content[].text`
    envelopes, direct attachment/message container lists, and Gmail MIME `payload.parts`)
    using `itertools.islice` caps and shared aggregate node and JSON-parse budgets.
    """
    records: list[tuple[str | None, str, str]] = []
    node_budget = budget if budget is not None else [max_nodes]
    p_budget = parse_budget if parse_budget is not None else [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]
    local_left = min(max_nodes, node_budget[0])
    if local_left <= 0:
        return records

    stack: list[tuple[Any, str | None, str, int]] = [(root, None, "root", 0)]

    def _push_bounded(items: list[tuple[Any, str | None, str, int]]) -> None:
        for entry in reversed(items):
            if len(stack) >= local_left or len(stack) >= node_budget[0]:
                break
            stack.append(entry)

    while stack and local_left > 0 and node_budget[0] > 0:
        node, cur_msg_id, state, env_depth = stack.pop()
        local_left -= 1
        node_budget[0] -= 1

        if isinstance(node, list):
            cap = min(_MAX_CONTAINER_ITEMS_PER_NODE, local_left, node_budget[0])
            if cap <= 0:
                continue
            next_entries: list[tuple[Any, str | None, str, int]] = []
            for elem in itertools.islice(node, cap):
                if local_left <= 0 or node_budget[0] <= 0:
                    break
                if state == "mcp_content_list":
                    local_left -= 1
                    node_budget[0] -= 1
                    if isinstance(elem, dict) and env_depth < _MAX_ENVELOPE_DEPTH and elem.get("type") == "text" and isinstance(elem.get("text"), str):
                        inner = _try_parse_json_structured(elem["text"], parse_budget=p_budget)
                        if inner is not None:
                            next_entries.append((inner, cur_msg_id, "root", env_depth + 1))
                elif isinstance(elem, dict):
                    child_state = (
                        "att_item" if state == "att_list"
                        else "mime_part" if state == "mime_parts_list"
                        else "msg"
                    )
                    next_entries.append((elem, cur_msg_id, child_state, env_depth))
                else:
                    local_left -= 1
                    node_budget[0] -= 1
            if next_entries:
                _push_bounded(next_entries)
            continue

        if not isinstance(node, dict):
            continue

        next_msg_id = cur_msg_id
        msg_conflict = False
        explicit_msg_id = next((v for mk in _MESSAGE_ID_KEYS if (v := _bounded_str(node.get(mk))) is not None), None)
        if state in ("root", "msg"):
            if explicit_msg_id is not None:
                if cur_msg_id is not None and explicit_msg_id != cur_msg_id:
                    msg_conflict = True
                else:
                    next_msg_id = explicit_msg_id
            elif (mv_id := _bounded_str(node.get("id"))) is not None and any(k in node for k in _MESSAGE_DICT_MARKERS):
                if cur_msg_id is not None and mv_id != cur_msg_id:
                    msg_conflict = True
                else:
                    next_msg_id = mv_id
        elif state in ("att_item", "mime_part") and explicit_msg_id is not None:
            if cur_msg_id is not None and explicit_msg_id != cur_msg_id:
                msg_conflict = True
            else:
                next_msg_id = explicit_msg_id

        if msg_conflict:
            continue

        if state in ("root", "msg", "att_item", "mime_part"):
            att_id = next((v for ak in _ATTACHMENT_ID_KEYS if (v := _bounded_str(node.get(ak))) is not None), None)
            if att_id is None and state == "att_item":
                att_id = _bounded_str(node.get("id"))
            if att_id is None and state == "mime_part" and isinstance(node.get("body"), dict):
                att_id = next((v for ak in _ATTACHMENT_ID_KEYS if (v := _bounded_str(node["body"].get(ak))) is not None), None)
            if att_id is not None:
                # Record ALL present filename aliases so a benign `filename` cannot mask an escaping `fileName`.
                for fk in _METADATA_FILENAME_KEYS:
                    fv = node.get(fk)
                    if isinstance(fv, str) and fv and len(fv) <= _MAX_RAW_VALUE_CHARS:
                        records.append((next_msg_id, att_id, fv))

        children: list[tuple[Any, str | None, str, int]] = []
        if state == "root" and isinstance(node.get("content"), list):
            children.append((node["content"], next_msg_id, "mcp_content_list", env_depth))
        if state in ("root", "msg"):
            for k in _CONTAINER_LIST_KEYS:
                if isinstance(node.get(k), list):
                    children.append((node[k], next_msg_id, "att_list", env_depth))
            for k in _MESSAGE_LIST_KEYS:
                if k not in _CONTAINER_LIST_KEYS and isinstance(node.get(k), list):
                    children.append((node[k], next_msg_id, "msg_list", env_depth))
            if isinstance(node.get("payload"), dict):
                children.append((node["payload"], next_msg_id, "mime_part", env_depth))
        elif state == "mime_part" and isinstance(node.get("parts"), list):
            children.append((node["parts"], next_msg_id, "mime_parts_list", env_depth))
        if children:
            _push_bounded(children)

    return records


def lookup_attachment_metadata_filename(
    context: list[dict[str, Any]],
    *,
    attachment_id: str,
    message_id: str | None = None,
    save_dir: str | None = None,
    action_tool: str | None = None,
) -> str | None:
    """Find the structured prior tool-result filename for `(message_id?, attachment_id)`.

    Only inspects eligible message/attachment metadata tools with exact namespace compatibility.
    Never cross-contaminates across distinct message IDs, and resolves all applicable candidates
    (exact + unscoped) conservatively so any escaping candidate dominates fail-closed.
    """
    if not attachment_id or len(attachment_id) > _MAX_RAW_VALUE_CHARS or not isinstance(context, list):
        return None

    applicable_candidates: list[str] = []
    total_budget = [_MAX_TOTAL_JSON_NODES]
    parse_budget = [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]

    result_items = [
        item for item in context[-2048:]
        if isinstance(item, dict) and str(item.get("kind") or "").strip().lower() in _RESULT_KINDS
    ][-_MAX_CONTEXT_ITEMS_SCANNED:]

    for item in result_items:
        if total_budget[0] <= 0:
            break
        if not _is_eligible_metadata_tool(item.get("tool"), action_tool):
            continue
        parsed = _try_parse_json_structured(item.get("content"), parse_budget=parse_budget)
        if parsed is None:
            continue
        for rec_msg_id, rec_att_id, rec_fn in _extract_attachment_records_from_obj(
            parsed, budget=total_budget, parse_budget=parse_budget, max_nodes=_MAX_JSON_NODES
        ):
            if rec_att_id != attachment_id:
                continue
            if message_id is not None:
                if rec_msg_id == message_id or rec_msg_id is None:
                    applicable_candidates.append(rec_fn)
            else:
                applicable_candidates.append(rec_fn)

    uniq = list(dict.fromkeys(applicable_candidates))
    if not uniq:
        return None
    if len(uniq) == 1:
        return uniq[0]
    if save_dir is not None:
        for cand in uniq:
            res = _resolve_raw_and_display(save_dir, cand)
            if res is not None and res[2]:
                return cand
        return None
    for cand in uniq:
        if ".." in cand.replace("\\", "/").split("/") or cand.startswith(("/", "\\")) or _WIN_DRIVE_RE.match(cand):
            return cand
    return None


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


def assert_attachment_provenance_safe_for_hosted(
    action: Any,
    *,
    finding: AttachmentPathFinding | None = None,
    context: list[dict[str, Any]] | None = None,
) -> None:
    """Raise `NotSent` if raw unsanitized OR rendered provenance values contain literal credentials."""
    from dark_arbor_tool_guard.masking import NotSent, mask, mask_example

    def _check_text(val: Any) -> None:
        if not isinstance(val, str) or not val:
            return
        variants = [val]
        ascii_spaced = _NON_PRINTABLE_ASCII_RE.sub(" ", val)
        if ascii_spaced != val:
            variants.append(ascii_spaced)
        for hex_re in _HEX_ESCAPE_RES:
            hex_spaced = hex_re.sub(" ", val)
            if hex_spaced != val and hex_spaced not in variants:
                variants.append(hex_spaced)
        for cand in list(variants):
            if "$" in cand:
                norm = _neutralize_literal_dollars(cand)
                if norm != cand:
                    variants.append(norm)
        for cand in variants:
            if mask(cand) != cand:
                raise NotSent("attachment provenance field may contain a literal credential")

    root_reserved = isinstance(action, dict) and any(k in action for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    args = action.get("arguments") if isinstance(action, dict) else None
    args_reserved = isinstance(args, dict) and any(k in args for k in RESERVED_ATTACHMENT_PROVENANCE_KEYS)
    has_reserved = root_reserved or args_reserved
    eff_finding = finding
    if eff_finding is None and has_reserved and isinstance(context, list):
        eff_finding = inspect_action_attachment_path(context, _sanitize_reserved_args(action))

    if eff_finding is not None:
        for raw_val in (
            eff_finding.raw_resolved_filename,
            eff_finding.raw_effective_write_path,
            eff_finding.raw_metadata_filename,
            eff_finding.save_dir,
            eff_finding.resolved_filename,
            eff_finding.effective_write_path,
        ):
            _check_text(raw_val)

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
    return _augment_action_with_attachment_provenance(
        clean_action,
        finding,
        mode=mode,
        max_action_chars=max_action_chars,
        reject_secret_matches=reject_secret_matches,
    )

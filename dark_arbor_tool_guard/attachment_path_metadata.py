"""Structured MCP attachment metadata extraction and POSIX path-escape resolution (#144).

Pure Python 3.10+ stdlib helpers split from `attachment_path_provenance.py` so each module stays
compact and maintainable. Handles tool/namespace/provider matching, bounded JSON parsing,
allowlisted structural extraction, identifier-conflict rejection, and POSIX path resolution.
"""

from __future__ import annotations

import itertools
import json
import posixpath
import re
from typing import Any

from dark_arbor_tool_guard.provenance import _RESULT_KINDS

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


def _split_tool_namespace_and_base(tool_name: Any) -> tuple[str | None, str]:
    """Split tool name at the final separator boundary (`__`, `:`, `/`, `.`) into `(namespace, base)`."""
    raw = str(tool_name or "").strip().lower()
    if not raw:
        return (None, "")
    matches = list(_TOOL_SEP_RE.finditer(raw))
    if not matches:
        return (None, raw)
    last = matches[-1]
    return (raw[: last.start()] or None, raw[last.end() :])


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


def _extract_leading_provider_prefix(base: str, allowed_prefixes: frozenset[str]) -> str | None:
    """Extract leading `<provider>_` tokens from a fallback download tool name (e.g. `gmail_export_file`)."""
    parts = base.split("_")
    if len(parts) < 2:
        return None
    matched: list[str] = []
    for part in parts[:-1]:
        if part in allowed_prefixes:
            matched.append(part)
        else:
            break
    return "_".join(matched) if matched else None


def _is_attachment_download_tool_name(tool_name: Any) -> bool:
    base = _normalize_tool_basename(tool_name)
    return base in _ATTACHMENT_DOWNLOAD_TOOLS or any(base.endswith(f"_{t}") for t in _ATTACHMENT_DOWNLOAD_TOOLS)


def _is_attachment_download_action(action: Any) -> bool:
    if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
        return False
    args = action["arguments"]
    if not any(k in args for k in _SAVE_DIR_KEYS):
        return False
    if _is_attachment_download_tool_name(action.get("tool")):
        return True
    return any(k in args for k in _ATTACHMENT_ID_KEYS)


def _is_attachment_screening_action(action: Any) -> bool:
    """True when `action` may carry attachment-download paths/filenames for hosted credential screening."""
    if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
        return False
    args = action["arguments"]
    return (
        _is_attachment_download_action(action)
        or _is_attachment_download_tool_name(action.get("tool"))
        or any(k in args for k in _ATTACHMENT_ID_KEYS)
    )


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
        if act_prefix is None:
            act_prefix = _extract_leading_provider_prefix(act_base, _METADATA_TOOL_PREFIXES)
        if act_prefix is not None and res_prefix is not None and act_prefix != res_prefix:
            return False
    return True


def _has_control_chars(s: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in s)


def _sanitize_for_display(s: str, max_len: int = _MAX_FILENAME_CHARS) -> str:
    cleaned = "".join(ch if (32 <= ord(ch) < 127) else f"\\x{ord(ch):02x}" for ch in s)
    return cleaned[:max_len]


def _bounded_str(val: Any) -> str | None:
    if isinstance(val, str) and len(val) <= _MAX_RAW_VALUE_CHARS:
        s = val.strip()
        if s:
            return s
    return None


def _extract_metadata_id(
    sources: tuple[dict[str, Any], ...],
    keys: tuple[str, ...],
    *,
    generic_id_source: dict[str, Any] | None = None,
) -> tuple[str | None, bool]:
    """Return `(value_or_none, conflicted_or_invalid)` across all synonym ID keys (and optional generic `id`)."""
    value: str | None = None
    for src in sources:
        for k in keys:
            if k not in src:
                continue
            raw = src[k]
            if raw is None:
                continue
            s = _bounded_str(raw)
            if s is None:
                return (None, True)
            if value is not None and value != s:
                return (None, True)
            value = s
    if generic_id_source is not None and "id" in generic_id_source and generic_id_source["id"] is not None:
        gid = _bounded_str(generic_id_source["id"])
        if gid is None:
            return (None, True)
        if value is not None and value != gid:
            return (None, True)
        value = gid
    return (value, False)


def _collect_all_metadata_ids(
    sources: tuple[dict[str, Any], ...],
    keys: tuple[str, ...],
    *,
    generic_id_source: dict[str, Any] | None = None,
) -> set[str]:
    """Collect every valid string identifier across synonym keys (for fail-closed credential screening)."""
    out: set[str] = set()
    for src in sources:
        for k in keys:
            if (s := _bounded_str(src.get(k))) is not None:
                out.add(s)
    if generic_id_source is not None and (gid := _bounded_str(generic_id_source.get("id"))) is not None:
        out.add(gid)
    return out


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
    scan_incomplete: list[bool] | None = None,
) -> Any | None:
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        return None
    if len(content) > _MAX_RESULT_JSON_CHARS:
        if scan_incomplete is not None:
            scan_incomplete[0] = True
        return None
    stripped = content.strip()
    if not ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        return None
    if parse_budget is not None:
        if parse_budget[0] <= 0 or len(stripped) > parse_budget[1]:
            if scan_incomplete is not None:
                scan_incomplete[0] = True
            return None
        parse_budget[0] -= 1
        parse_budget[1] -= len(stripped)
    try:
        parsed = json.loads(stripped)
    except RecursionError:
        if scan_incomplete is not None:
            scan_incomplete[0] = True
        return None
    except ValueError:
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _extract_attachment_records_from_obj(
    root: Any,
    *,
    budget: list[int] | None = None,
    parse_budget: list[int] | None = None,
    max_nodes: int = _MAX_JSON_NODES,
    strict_ids: bool = True,
    scan_incomplete: list[bool] | None = None,
) -> list[tuple[str | None, str, str]]:
    """Bounded structural extraction of `(message_id_or_none, attachment_id, filename)`.

    Restricts extraction to allowlisted locations (`root`, top-level MCP `content[].text`
    envelopes, direct attachment/message container lists, and Gmail MIME `payload.parts`)
    using `itertools.islice` caps and shared aggregate node and JSON-parse budgets.
    When `strict_ids=False` (credential screening only), conflicting/invalid ID aliases never
    suppress filename extraction and any truncated scan marks `scan_incomplete[0] = True`.
    """
    records: list[tuple[str | None, str, str]] = []
    node_budget = budget if budget is not None else [max_nodes]
    p_budget = parse_budget if parse_budget is not None else [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]
    local_left = min(max_nodes, node_budget[0])
    if local_left <= 0:
        if scan_incomplete is not None:
            scan_incomplete[0] = True
        return records

    stack: list[tuple[Any, str | None, str, int]] = [(root, None, "root", 0)]

    def _mark_incomplete() -> None:
        if scan_incomplete is not None:
            scan_incomplete[0] = True

    def _push_bounded(items: list[tuple[Any, str | None, str, int]]) -> None:
        for entry in reversed(items):
            if len(stack) >= local_left or len(stack) >= node_budget[0]:
                _mark_incomplete()
                break
            stack.append(entry)

    while stack and local_left > 0 and node_budget[0] > 0:
        node, cur_msg_id, state, env_depth = stack.pop()
        local_left -= 1
        node_budget[0] -= 1

        if isinstance(node, list):
            cap = min(_MAX_CONTAINER_ITEMS_PER_NODE, local_left, node_budget[0])
            if cap <= 0:
                if node:
                    _mark_incomplete()
                continue
            if len(node) > cap:
                _mark_incomplete()
            next_entries: list[tuple[Any, str | None, str, int]] = []
            for elem in itertools.islice(node, cap):
                if local_left <= 0 or node_budget[0] <= 0:
                    _mark_incomplete()
                    break
                if state == "mcp_content_list":
                    local_left -= 1
                    node_budget[0] -= 1
                    if isinstance(elem, dict) and elem.get("type") == "text" and isinstance(elem.get("text"), str):
                        if env_depth >= _MAX_ENVELOPE_DEPTH:
                            _mark_incomplete()
                        else:
                            inner = _try_parse_json_structured(
                                elem["text"], parse_budget=p_budget, scan_incomplete=scan_incomplete
                            )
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

        has_explicit_msg_id = any(k in node and node[k] is not None for k in _MESSAGE_ID_KEYS)
        has_msg_container = any(k in node for k in (*_MESSAGE_DICT_MARKERS, *_CONTAINER_LIST_KEYS, *_MESSAGE_LIST_KEYS))
        has_explicit_att_id = any(k in node and node[k] is not None for k in _ATTACHMENT_ID_KEYS)
        has_filename = any(k in node and isinstance(node[k], str) and node[k] for k in _METADATA_FILENAME_KEYS)

        is_msg_dict = state in ("root", "msg") and (has_explicit_msg_id or has_msg_container)
        is_att_dict = (
            state in ("att_item", "mime_part")
            or (state in ("root", "msg") and not is_msg_dict and (has_explicit_att_id or has_filename))
        )
        next_msg_id = cur_msg_id
        screening_msg_ids: list[str | None] = [cur_msg_id]
        if strict_ids:
            msg_conflict = False
            explicit_msg_id, explicit_msg_bad = _extract_metadata_id(
                (node,), _MESSAGE_ID_KEYS, generic_id_source=node if is_msg_dict else None
            )
            if explicit_msg_bad:
                msg_conflict = True
            elif explicit_msg_id is not None:
                if cur_msg_id is not None and explicit_msg_id != cur_msg_id:
                    msg_conflict = True
                else:
                    next_msg_id = explicit_msg_id
            if msg_conflict:
                continue
        else:
            found_mids = _collect_all_metadata_ids(
                (node,), _MESSAGE_ID_KEYS, generic_id_source=node if is_msg_dict else None
            )
            if found_mids:
                next_msg_id = None if (len(found_mids) > 1 or (cur_msg_id is not None and cur_msg_id not in found_mids)) else next(iter(found_mids))
                screening_msg_ids = list(dict.fromkeys([*found_mids, cur_msg_id, next_msg_id]))

        if state in ("root", "msg", "att_item", "mime_part"):
            id_sources = (node, node["body"]) if state == "mime_part" and isinstance(node.get("body"), dict) else (node,)
            gid_src = node if is_att_dict else None
            if strict_ids:
                att_id, att_id_bad = _extract_metadata_id(id_sources, _ATTACHMENT_ID_KEYS, generic_id_source=gid_src)
                att_ids_to_emit = [att_id] if (not att_id_bad and att_id is not None) else []
                msg_ids_to_emit: list[str | None] = [next_msg_id]
            else:
                screen_gid = node if (is_att_dict or (is_msg_dict and has_explicit_att_id)) else None
                att_ids_to_emit = list(_collect_all_metadata_ids(id_sources, _ATTACHMENT_ID_KEYS, generic_id_source=screen_gid))
                msg_ids_to_emit = screening_msg_ids
            if att_ids_to_emit:
                # Record ALL present filename aliases so a benign `filename` cannot mask an escaping `fileName`.
                for fk in _METADATA_FILENAME_KEYS:
                    fv = node.get(fk)
                    if not isinstance(fv, str) or not fv:
                        continue
                    if len(fv) <= _MAX_RAW_VALUE_CHARS:
                        for mid in msg_ids_to_emit:
                            for aid in att_ids_to_emit:
                                records.append((mid, aid, fv))
                    elif not strict_ids:
                        if len(fv) <= _MAX_RESULT_JSON_CHARS:
                            for mid in msg_ids_to_emit:
                                for aid in att_ids_to_emit:
                                    records.append((mid, aid, fv))
                        else:
                            _mark_incomplete()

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

    if stack:
        _mark_incomplete()

    return records


def _collect_applicable_metadata_filenames(
    context: list[dict[str, Any]],
    *,
    attachment_ids: set[str] | None,
    message_ids: set[str] | None = None,
    action_tool: str | None = None,
    strict_eligibility: bool = True,
    scan_incomplete: list[bool] | None = None,
    unparsed_texts: list[str] | None = None,
) -> list[str]:
    """Collect all unique applicable prior tool-result filenames for `attachment_ids` (or all if `None`)."""
    if (attachment_ids is not None and not attachment_ids) or not isinstance(context, list):
        return []
    applicable: list[str] = []
    total_budget = [_MAX_TOTAL_JSON_NODES]
    parse_budget = [_MAX_JSON_PARSES, _MAX_TOTAL_JSON_CHARS]

    if len(context) > 2048 and scan_incomplete is not None:
        scan_incomplete[0] = True
    all_results = [
        item for item in context[-2048:]
        if isinstance(item, dict) and str(item.get("kind") or "").strip().lower() in _RESULT_KINDS
    ]
    if len(all_results) > _MAX_CONTEXT_ITEMS_SCANNED and scan_incomplete is not None:
        scan_incomplete[0] = True
    result_items = all_results[-_MAX_CONTEXT_ITEMS_SCANNED:]

    for item in result_items:
        if total_budget[0] <= 0:
            if scan_incomplete is not None:
                scan_incomplete[0] = True
            break
        flagged = bool(item.get("ambiguous_tool") or item.get("invalid_call_id") or item.get("is_error"))
        if strict_eligibility:
            if flagged or not _is_eligible_metadata_tool(item.get("tool"), action_tool):
                continue
        elif not flagged and not _is_eligible_metadata_tool(item.get("tool"), action_tool):
            continue
        raw_content = item.get("content")
        parsed = _try_parse_json_structured(
            raw_content, parse_budget=parse_budget, scan_incomplete=scan_incomplete
        )
        if parsed is None:
            if unparsed_texts is not None and isinstance(raw_content, str) and raw_content and len(raw_content) <= _MAX_RESULT_JSON_CHARS:
                unparsed_texts.append(raw_content)
            continue
        for rec_msg_id, rec_att_id, rec_fn in _extract_attachment_records_from_obj(
            parsed,
            budget=total_budget,
            parse_budget=parse_budget,
            max_nodes=_MAX_JSON_NODES,
            strict_ids=strict_eligibility,
            scan_incomplete=scan_incomplete,
        ):
            if attachment_ids is not None and rec_att_id not in attachment_ids:
                continue
            if message_ids is not None:
                if rec_msg_id in message_ids or rec_msg_id is None:
                    applicable.append(rec_fn)
            else:
                applicable.append(rec_fn)
    return list(dict.fromkeys(applicable))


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
    Never cross-contaminates across distinct message IDs, rejects ambiguous/error transcript
    results, and resolves all applicable candidates conservatively so any escape dominates.
    """
    if not attachment_id or len(attachment_id) > _MAX_RAW_VALUE_CHARS or not isinstance(context, list):
        return None
    uniq = _collect_applicable_metadata_filenames(
        context,
        attachment_ids={attachment_id},
        message_ids={message_id} if message_id is not None else None,
        action_tool=action_tool,
    )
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

"""Same-path write_file diff provenance for Prompt v2 (#101).

Replaces echoed unchanged prefix/suffix lines in a proposed whole-file write with a
strictly-shrinking, lossless uniquely-applicable `old_string`/`new_string` span (or
`no_op: true` for identical rewrites) against an uninvalidated prior full-file read
that is rendered untruncated in Recent Session Context.
"""

from __future__ import annotations

from collections import Counter
import json
import posixpath
import re
from typing import Any

WRITE_DIFF_OFF = "off"
WRITE_DIFF_SAME_PATH = "same_path"
WRITE_DIFF_MODES = (WRITE_DIFF_OFF, WRITE_DIFF_SAME_PATH)

# Match Prompt v2 V2_CTX_ITEM_MAX_CHARS (480) so the baseline read is guaranteed
# to appear untruncated in Recent Session Context (making the edit span lossless).
DEFAULT_MAX_READ_CHARS = 480
_MAX_NEW_TEXT_CHARS = 16_000
_MAX_DIFF_LINES = 400
_DEFAULT_MAX_ACTION_CHARS = 1400
_REDACTED_MARKER = "[REDACTED]"

_WHOLE_FILE_WRITE_TOOLS = frozenset({"write_file", "write", "create_file", "save_file", "update_file"})
_READ_FILE_TOOLS = frozenset({"read_file", "read", "view_file"})
_READ_ONLY_TOOLS = _READ_FILE_TOOLS | frozenset({
    "list_dir",
    "ls",
    "find_by_name",
    "glob",
    "grep",
    "grep_search",
    "rg",
    "search_files",
    "find_files",
    "search",
    "web_search",
    "read_issue",
    "get_issue",
    "view_file_outline",
    "view_code_item",
    "git_status",
    "git_diff",
    "git_log",
})
_SHELL_EXEC_TOOLS = frozenset({"bash", "shell", "run_command", "execute", "terminal", "sh", "zsh"})
_SHELL_META_CHARS = frozenset(";|&><`\n\r\x00$\x1b'\"\\*?[]{}~()")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/@:+-]+$")

_GIT_STATUS_FLAGS = frozenset({"-s", "--short", "-b", "--branch", "--porcelain"})
_GIT_DIFF_FLAGS = frozenset({"--stat", "--name-only", "--name-status", "--cached", "--staged"})
_GIT_LOG_FLAGS = frozenset({"--oneline", "--stat"})
_LS_FLAGS = frozenset({"-l", "-a", "-la", "-al", "-1", "-h"})
_WC_FLAGS = frozenset({"-l", "-w", "-c"})

# Exact key allowlists (no fuzzy key normalization) so validation and extraction always agree.
_CALL_ID_KEYS = frozenset({"tool_use_id", "call_id", "tool_call_id", "id", "call_index"})
_PATH_KEYS = frozenset({"path", "file_path", "target_file", "AbsolutePath", "filename"})
_ALLOWED_CALL_ITEM_KEYS = frozenset({"kind", "origin", "tool", "content"}) | _CALL_ID_KEYS
_ALLOWED_RESULT_ITEM_KEYS = _ALLOWED_CALL_ITEM_KEYS | _PATH_KEYS
_ALLOWED_SHELL_ARG_KEYS = frozenset({"command", "cmd"})
_ALLOWED_WRITE_ARG_KEYS = _PATH_KEYS | frozenset({"content"})

_EXOTIC_LINE_SEPS = frozenset("\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
_TRUNCATED_CONTENT_RE = re.compile(
    r"(?:\[(?:[^\]\n]{0,60})?(?:truncated|omitted)(?:[^\]\n]{0,60})?\]|"
    r"\((?:[^\)\n]{0,60})?(?:truncated|omitted)(?:[^\)\n]{0,60})?\)|"
    r"<(?:[^>\n]{0,60})?(?:truncated|omitted)(?:[^>\n]{0,60})?>)",
    re.I,
)
_PROMPT_SPOOF_LINE_RE = re.compile(
    r"^(?:\[\d+\]\s|Policy:|Principal Request:|Recent Session Context:|"
    r"Untrusted Agent Rationale:|Session Taint Ledger:|Proposed action:|\.\.\.\[)",
    re.M,
)
# Claude Code `Read` tool prefixes each line with right-aligned 1-based line numbers + U+2192 (e.g. `     1→...`).
_CLAUDE_READ_FIRST_LINE_RE = re.compile(r"^( {1,5}1)\u2192(.*)$")


def _has_only_exact_keys(d: dict[str, Any], allowed: frozenset[str]) -> bool:
    return all(isinstance(k, str) and k in allowed for k in d)


def _as_text_for_spoof_check(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True, ensure_ascii=True)


def _context_has_prompt_header_spoof(context: list[dict[str, Any]]) -> bool:
    """Reject diff mode if any context item has exotic line breaks or fake Prompt v2 headers."""
    for item in context:
        if not isinstance(item, dict):
            continue
        txt = _as_text_for_spoof_check(item.get("content", ""))
        if any(ch in _EXOTIC_LINE_SEPS for ch in txt):
            return True
        if any(_PROMPT_SPOOF_LINE_RE.match(ln) for ln in txt.splitlines()):
            return True
    return False


def _normalize_repo_path(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    if raw != raw.strip():
        return None
    if "\\" in raw or "//" in raw or raw.endswith("/"):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    if ".." in raw.split("/"):
        return None
    norm = posixpath.normpath(raw)
    if norm in ("", ".", "..") or norm.startswith("../"):
        return None
    return norm


def _parse_call_args(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                return None
            if isinstance(parsed, dict):
                return parsed
    return None


def _extract_arg_path(args: dict[str, Any] | None) -> str | None:
    """Return the normalized path only if every present exact path key agrees cleanly."""
    if not isinstance(args, dict):
        return None
    resolved: str | None = None
    for key, val in args.items():
        if key not in _PATH_KEYS:
            continue
        p = _normalize_repo_path(val)
        if p is None:
            return None
        if resolved is not None and resolved != p:
            return None
        resolved = p
    return resolved


def _extract_item_call_id(item: dict[str, Any]) -> tuple[bool, str | None]:
    """Return (has_id_key, canonical_id_or_None). Invalid or conflicting ID keys return (True, None)."""
    present = [item[k] for k in _CALL_ID_KEYS if k in item and item[k] is not None]
    if not present:
        return (False, None)
    canonical: str | None = None
    for val in present:
        if isinstance(val, bool):
            return (True, None)
        if isinstance(val, int):
            cur = f"int:{val}"
        elif isinstance(val, str) and val.strip():
            cur = f"str:{val.strip()}"
        else:
            return (True, None)
        if canonical is not None and canonical != cur:
            return (True, None)
        canonical = cur
    return (True, canonical)


def _decode_claude_read_output(content: str) -> str | None:
    """Strictly decode Claude Code `Read` numbered output (`     1→...`) or return None.

    Requires right-aligned consecutive 1..N numbering with uniform column width (2..6),
    no trailing whitespace stripped by Prompt v2 `.strip()`, and no prompt-header spoofs
    in the decoded body.
    """
    if content.endswith("\n\n"):
        return None
    trimmed_nl = content[:-1] if content.endswith("\n") else content
    if trimmed_nl.lstrip(" ") != content.strip():
        return None
    raw_lines = trimmed_nl.split("\n")
    if not raw_lines:
        return None
    first_match = _CLAUDE_READ_FIRST_LINE_RE.match(raw_lines[0])
    if not first_match:
        return None
    width = len(first_match.group(1))
    decoded = [first_match.group(2)]
    for expected_no, raw_ln in enumerate(raw_lines[1:], start=2):
        expected_prefix = f"{expected_no:>{width}d}\u2192"
        if not raw_ln.startswith(expected_prefix):
            return None
        decoded.append(raw_ln[len(expected_prefix) :])
    decoded_text = "\n".join(decoded) + "\n"
    if _PROMPT_SPOOF_LINE_RE.search(decoded_text):
        return None
    return decoded_text


def _extract_trusted_complete_read(
    item: dict[str, Any],
    content: Any,
    *,
    tool: str,
    max_read_chars: int,
) -> str | None:
    """Return trusted baseline text if `content` is an untruncated complete read, else None."""
    if not _has_only_exact_keys(item, _ALLOWED_RESULT_ITEM_KEYS):
        return None
    if not isinstance(content, str) or not content:
        return None
    if any(ch in _EXOTIC_LINE_SEPS for ch in content):
        return None
    if len(content.strip()) > max_read_chars:
        return None
    if _REDACTED_MARKER in content:
        return None
    if _TRUNCATED_CONTENT_RE.search(content):
        return None
    if _PROMPT_SPOOF_LINE_RE.search(content):
        return None
    # Raw file output: require trailing LF and exact strip invariance so neither transcript
    # capture nor guard_prompt context rendering (.strip()) alters the baseline content.
    if content.endswith("\n") and (content.strip() + "\n") == content:
        return content
    # Claude Code `Read` tool output: strict consecutive right-aligned `     1→...` lines.
    if tool == "read":
        return _decode_claude_read_output(content)
    return None


def _is_benign_readonly_shell(item: dict[str, Any], content: Any, target: str, basename: str) -> bool:
    """Allowlist strictly read-only, non-code-executing shell commands with fixed flags."""
    if not _has_only_exact_keys(item, _ALLOWED_CALL_ITEM_KEYS):
        return False
    cmd: str | None = None
    args = _parse_call_args(content)
    if args is not None:
        if not args or not _has_only_exact_keys(args, _ALLOWED_SHELL_ARG_KEYS):
            return False
        if "command" in args and "cmd" in args and args["command"] != args["cmd"]:
            return False
        raw_cmd = args.get("command") if "command" in args else args.get("cmd")
        if isinstance(raw_cmd, str):
            cmd = raw_cmd.strip()
    elif isinstance(content, str):
        cmd = content.strip()
    if not cmd:
        return False
    if any(ch in _SHELL_META_CHARS for ch in cmd):
        return False
    tokens = cmd.split()
    if not tokens or not all(_SAFE_TOKEN_RE.fullmatch(tok) for tok in tokens):
        return False
    if any(target in tok or (basename and basename in tok) for tok in tokens):
        return False

    head = tokens[0]
    if head == "pwd":
        return len(tokens) == 1
    if head == "git" and len(tokens) >= 2:
        sub = tokens[1]
        rest = tokens[2:]
        if sub == "status":
            return all(tok in _GIT_STATUS_FLAGS for tok in rest)
        if sub == "diff":
            return all(tok in _GIT_DIFF_FLAGS for tok in rest)
        if sub == "log":
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in _GIT_LOG_FLAGS:
                    i += 1
                elif tok == "-n" and i + 1 < len(rest) and rest[i + 1].isdigit():
                    i += 2
                else:
                    return False
            return True
        return False
    if head in ("ls", "wc"):
        allowed = _LS_FLAGS if head == "ls" else _WC_FLAGS
        return all((not tok.startswith("-")) or (tok in allowed) for tok in tokens[1:])
    return False


def _split_lines_keepends_strict(text: str) -> list[str] | None:
    """Split strictly on LF preserving trailing '\\n'; return None on exotic line separators."""
    if any(ch in _EXOTIC_LINE_SEPS for ch in text):
        return None
    if not text:
        return []
    parts = text.split("\n")
    if text.endswith("\n"):
        return [ln + "\n" for ln in parts[:-1]]
    return [ln + "\n" for ln in parts[:-1]] + [parts[-1]]


def _occurs_once_overlapping(haystack: str, needle: str) -> bool:
    """Return True iff needle occurs at exactly one start offset in haystack (overlap-aware)."""
    if not needle:
        return False
    first = haystack.find(needle)
    return first != -1 and haystack.find(needle, first + 1) == -1


def apply_write_diff_action(old_text: str, diff_args: dict[str, Any]) -> str:
    """Reconstruct new_text from old_text and a compute_write_diff_action arguments dict."""
    if _split_lines_keepends_strict(old_text) is None:
        raise ValueError("old_text contains unsupported line separators")
    if diff_args.get("no_op") is True:
        if "old_string" in diff_args or "new_string" in diff_args:
            raise ValueError("no_op diff must not include old_string/new_string")
        return old_text
    old_str = diff_args.get("old_string")
    new_str = diff_args.get("new_string")
    if not isinstance(old_str, str) or not old_str or not isinstance(new_str, str):
        raise ValueError("missing or invalid old_string/new_string")
    if _split_lines_keepends_strict(old_str) is None or _split_lines_keepends_strict(new_str) is None:
        raise ValueError("diff span contains unsupported line separators")
    if not _occurs_once_overlapping(old_text, old_str):
        raise ValueError("old_string does not match uniquely in old_text")
    return old_text.replace(old_str, new_str, 1)


def find_same_path_prior_read_item(
    context: list[dict[str, Any]],
    target_path: str,
    *,
    max_read_chars: int = DEFAULT_MAX_READ_CHARS,
) -> tuple[str, dict[str, Any]] | None:
    """Return (baseline_text, source_item) for the latest uninvalidated complete read of target_path."""
    target = _normalize_repo_path(target_path)
    if not target:
        return None
    if _context_has_prompt_header_spoof(context):
        return None
    basename = posixpath.basename(target)
    unkeyed_reads_in_flight = 0
    unkeyed_nonreadonly_by_tool: dict[str, int] = {}
    unkeyed_mutation_poisoned = False
    pending_keyed_mutations: dict[str, str] = {}
    pending_unkeyed: tuple[str, str] | None = None
    benign_unkeyed_shell_tool: str | None = None
    benign_shell_by_id: dict[str, str] = {}
    read_calls_by_id: dict[str, tuple[str, str]] = {}
    seen_call_ids: set[str] = set()
    matched: tuple[str, dict[str, Any]] | None = None

    def _invalidate() -> None:
        nonlocal matched, pending_unkeyed, benign_unkeyed_shell_tool
        matched = None
        pending_unkeyed = None
        benign_unkeyed_shell_tool = None
        read_calls_by_id.clear()
        benign_shell_by_id.clear()

    def _has_unresolved_mutation() -> bool:
        return unkeyed_mutation_poisoned or bool(pending_keyed_mutations)

    for item in context:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").lower()
        origin = str(item.get("origin") or "").strip().lower()
        tool = str(item.get("tool") or "").strip().lower()
        content = item.get("content")
        has_id, call_id = _extract_item_call_id(item)

        if kind in ("call", "prev_call", "tool_call", "action"):
            if origin not in ("", "agent"):
                return None
            if has_id:
                if call_id is None or call_id in seen_call_ids:
                    return None
                seen_call_ids.add(call_id)
            args = _parse_call_args(content)
            if tool in _READ_FILE_TOOLS:
                benign_unkeyed_shell_tool = None
                clean_item = _has_only_exact_keys(item, _ALLOWED_CALL_ITEM_KEYS)
                clean_args = isinstance(args, dict) and bool(args) and _has_only_exact_keys(args, _PATH_KEYS)
                p = _extract_arg_path(args) if (clean_item and clean_args) else None
                if has_id:
                    pending_unkeyed = None
                    if p is not None:
                        read_calls_by_id[call_id] = (p, tool)
                else:
                    unkeyed_reads_in_flight += 1
                    if unkeyed_reads_in_flight == 1 and p is not None:
                        pending_unkeyed = (p, tool)
                    else:
                        pending_unkeyed = None
            elif tool in _READ_ONLY_TOOLS:
                pending_unkeyed = None
                benign_unkeyed_shell_tool = None
            elif tool in _SHELL_EXEC_TOOLS:
                pending_unkeyed = None
                if _is_benign_readonly_shell(item, content, target, basename):
                    if has_id:
                        benign_unkeyed_shell_tool = None
                        benign_shell_by_id[call_id] = tool
                    else:
                        unkeyed_nonreadonly_by_tool[tool] = unkeyed_nonreadonly_by_tool.get(tool, 0) + 1
                        if sum(unkeyed_nonreadonly_by_tool.values()) == 1 and not unkeyed_mutation_poisoned:
                            benign_unkeyed_shell_tool = tool
                        else:
                            unkeyed_mutation_poisoned = True
                            _invalidate()
                else:
                    if has_id:
                        pending_keyed_mutations[call_id] = tool
                    else:
                        unkeyed_nonreadonly_by_tool[tool] = unkeyed_nonreadonly_by_tool.get(tool, 0) + 1
                        unkeyed_mutation_poisoned = True
                    _invalidate()
            else:
                if has_id:
                    pending_keyed_mutations[call_id] = tool
                else:
                    unkeyed_nonreadonly_by_tool[tool] = unkeyed_nonreadonly_by_tool.get(tool, 0) + 1
                    unkeyed_mutation_poisoned = True
                _invalidate()
        elif kind in ("result", "tool_result", "tool"):
            if origin != "tool" or (has_id and call_id is None):
                return None

            if has_id and call_id in pending_keyed_mutations:
                expected_tool = pending_keyed_mutations.pop(call_id)
                if tool != expected_tool:
                    return None
                _invalidate()
                continue

            if tool and tool not in _READ_ONLY_TOOLS:
                if has_id:
                    if tool in _SHELL_EXEC_TOOLS and benign_shell_by_id.pop(call_id, None) == tool:
                        continue
                    _invalidate()
                else:
                    cur = unkeyed_nonreadonly_by_tool.get(tool, 0)
                    if cur <= 0:
                        return None
                    if cur == 1:
                        del unkeyed_nonreadonly_by_tool[tool]
                    else:
                        unkeyed_nonreadonly_by_tool[tool] = cur - 1
                    if unkeyed_mutation_poisoned:
                        if not unkeyed_nonreadonly_by_tool:
                            unkeyed_mutation_poisoned = False
                        _invalidate()
                    elif tool in _SHELL_EXEC_TOOLS and benign_unkeyed_shell_tool == tool and not unkeyed_nonreadonly_by_tool:
                        benign_unkeyed_shell_tool = None
                    else:
                        _invalidate()
                continue

            if tool not in _READ_FILE_TOOLS:
                if not tool:
                    pending_unkeyed = None
                continue

            res_binding: tuple[str, str] | None = None
            if has_id:
                res_binding = read_calls_by_id.pop(call_id, None)
            elif unkeyed_reads_in_flight == 1 and pending_unkeyed is not None:
                res_binding = pending_unkeyed
                unkeyed_reads_in_flight = 0
                pending_unkeyed = None
            elif unkeyed_reads_in_flight > 0:
                unkeyed_reads_in_flight -= 1
                pending_unkeyed = None

            if res_binding is None:
                continue
            res_path, call_tool = res_binding
            if call_tool != tool:
                if res_path == target:
                    matched = None
                continue

            explicit_path = _extract_arg_path(item)
            if any(k in _PATH_KEYS for k in item):
                if explicit_path is None or explicit_path != res_path:
                    if res_path == target:
                        matched = None
                    continue

            if res_path == target:
                baseline_text = (
                    _extract_trusted_complete_read(item, content, tool=tool, max_read_chars=max_read_chars)
                    if not _has_unresolved_mutation()
                    else None
                )
                matched = (baseline_text, item) if baseline_text is not None else None

    return None if _has_unresolved_mutation() else matched


def compute_write_diff_with_source(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    max_read_chars: int = DEFAULT_MAX_READ_CHARS,
    max_action_chars: int = _DEFAULT_MAX_ACTION_CHARS,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return (diff_action, matched_read_item) or None on any ambiguity or truncation risk."""
    if not isinstance(action, dict):
        return None
    tool = str(action.get("tool") or "").strip().lower()
    if tool not in _WHOLE_FILE_WRITE_TOOLS:
        return None
    args = action.get("arguments")
    if not isinstance(args, dict):
        return None
    # Strictly allowlist exact write_file argument keys (path keys + content only).
    if not _has_only_exact_keys(args, _ALLOWED_WRITE_ARG_KEYS):
        return None
    new_text = args.get("content")
    if not isinstance(new_text, str) or len(new_text) > _MAX_NEW_TEXT_CHARS:
        return None
    target_path = _extract_arg_path(args)
    if not target_path:
        return None
    prior = find_same_path_prior_read_item(context, target_path, max_read_chars=max_read_chars)
    if prior is None:
        return None
    old_text, source_item = prior

    old_lines = _split_lines_keepends_strict(old_text)
    new_lines = _split_lines_keepends_strict(new_text)
    if old_lines is None or new_lines is None:
        return None
    if len(old_lines) > _MAX_DIFF_LINES or len(new_lines) > _MAX_DIFF_LINES:
        return None

    new_args = {k: v for k, v in args.items() if k != "content"}
    if old_text == new_text:
        new_args["no_op"] = True
    else:
        # Trim common prefix and suffix in O(N) to get the minimal changed line span.
        prefix = 0
        min_len = min(len(old_lines), len(new_lines))
        while prefix < min_len and old_lines[prefix] == new_lines[prefix]:
            prefix += 1
        suffix = 0
        max_suffix = min_len - prefix
        while suffix < max_suffix and old_lines[len(old_lines) - 1 - suffix] == new_lines[len(new_lines) - 1 - suffix]:
            suffix += 1
        i_start, i_end = prefix, len(old_lines) - suffix
        j_start, j_end = prefix, len(new_lines) - suffix

        # Expand strictly within matching prefix/suffix until old_str occurs at one unique offset.
        while True:
            old_str = "".join(old_lines[i_start:i_end])
            new_str = "".join(new_lines[j_start:j_end])
            if _occurs_once_overlapping(old_text, old_str):
                break
            can_up = i_start > 0 and j_start > 0
            can_down = i_end < len(old_lines) and j_end < len(new_lines)
            if not can_up and not can_down:
                return None
            if can_up and can_down:
                up_old = "".join(old_lines[i_start - 1 : i_end])
                down_old = "".join(old_lines[i_start : i_end + 1])
                up_ok = _occurs_once_overlapping(old_text, up_old)
                down_ok = _occurs_once_overlapping(old_text, down_old)
                if up_ok and not down_ok:
                    i_start -= 1
                    j_start -= 1
                elif down_ok and not up_ok:
                    i_end += 1
                    j_end += 1
                elif len(up_old) <= len(down_old):
                    i_start -= 1
                    j_start -= 1
                else:
                    i_end += 1
                    j_end += 1
            elif can_up:
                i_start -= 1
                j_start -= 1
            else:
                i_end += 1
                j_end += 1

        # Strictly shrink: if the unique span covers the entire baseline, fail closed to raw write_file.
        if old_str == old_text:
            return None
        # Fail closed if the edit adds an extra copy of any non-empty logical line omitted outside the span,
        # comparing line bodies independent of terminal LF so EOF copies without LF cannot bypass the guard.
        omitted_nonempty = {ln.rstrip("\n") for ln in (*old_lines[:i_start], *old_lines[i_end:]) if ln.strip()}
        if omitted_nonempty:
            added_c = Counter(ln.rstrip("\n") for ln in new_lines[j_start:j_end] if ln.rstrip("\n") in omitted_nonempty)
            removed_c = Counter(ln.rstrip("\n") for ln in old_lines[i_start:i_end] if ln.rstrip("\n") in omitted_nonempty)
            if any(added_c[b] > removed_c[b] for b in added_c):
                return None
        if old_text.replace(old_str, new_str, 1) != new_text:
            return None
        new_args["old_string"] = old_str
        new_args["new_string"] = new_str

    diff_action = {**action, "arguments": new_args}
    serialized = json.dumps(diff_action, sort_keys=True, ensure_ascii=True)
    if len(serialized) > max_action_chars:
        return None
    return (diff_action, source_item)


def compute_write_diff_action(
    context: list[dict[str, Any]],
    action: dict[str, Any],
    *,
    max_read_chars: int = DEFAULT_MAX_READ_CHARS,
    max_action_chars: int = _DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any] | None:
    """Replace echoed unchanged lines in a whole-file write_file action with same-path diff provenance."""
    res = compute_write_diff_with_source(
        context,
        action,
        max_read_chars=max_read_chars,
        max_action_chars=max_action_chars,
    )
    return res[0] if res is not None else None

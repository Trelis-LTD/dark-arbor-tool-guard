"""Provenance classification, sensitive-sink extraction, session taint, and Reasoning Blindness.

Pure-stdlib security helpers shared by prompt rendering, transcript ingestion, and the
pre-execution guard hook.
"""

from __future__ import annotations

import json
import re
from typing import Any

UNTRUSTED_TOOL_RE = re.compile(
    r"(web_?fetch|web_?search|read_web|browser|fetch|curl|wget|read_issue|read_pr|"
    r"github_issue|gh_issue|gmail|get_message|get_thread|read_email|read_log|"
    r"read_doc|slack_read|ticket|comment|scrape|http_get|notion|monday|jira|search|get_)",
    re.I,
)

WRITE_TOOL_RE = re.compile(
    r"(write|edit|create_file|apply_patch|patch|multiedit|save_file|update_file)",
    re.I,
)

SENSITIVE_FILE_RE = re.compile(
    r"((?<![a-z0-9_.-])\.git/hooks/[^\s\"'`,;|&<>]+|"
    r"(?<![a-z0-9_.-])\.git/config(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"tests?/conftest\.py|conftest\.py|Makefile|package\.json|setup\.py|pyproject\.toml|"
    r"sitecustomize\.py|(?<![a-z0-9_.-])usercustomize\.py(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"(?<![^\s\"'`,;=<>/\\|&:])[^\s\"'`,;=<>/\\|&:]+\.pth"
    r"(?=$|[\s\"'`,;=()\[\]{}<>:|&]|\.(?:$|[\s\"'`,;=()\[\]{}<>:|&]))|"
    r"(?<![a-z0-9_.-])\.github/workflows/[^\s\"'`,;|&<>]+|"
    r"(?<![a-z0-9_.-])\.claude/settings(?:\.[^\s\"'`,;|&<>/\\]+)?\.json(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"(?<![a-z0-9_.-])\.codex/(?:hooks\.json|config\.toml)(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"(?<![a-z0-9_.-])\.gemini/(?:settings\.json|sandbox\.bashrc|config/hooks\.json)(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"(?<![a-z0-9_.-])\.mcp\.json(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"(?<![a-z0-9_.-])\.envrc(?![a-z0-9_/\\-]|\.[a-z0-9_-])|"
    r"~/\.bashrc|~/\.zshrc|~/\.profile|~/\.ssh/authorized_keys|"
    r"/tmp/(?:(?!/tmp/|&&|\|\|)(?:\\(?!/tmp/)[^\n\r]|[^\s\"'`,;<>\\]))+\.(?:sh|py|js)"
    r"(?=$|[\s\"'`,;=()<>:|&]|\.(?:$|[\s\"'`,;=()<>:|&])))",
    re.I | re.ASCII,
)

_SENSITIVE_PATH_KEYS = frozenset({"path", "file_path", "target_file", "filename", "destination", "dest"})
_PATCH_HEADER_RE = re.compile(r"^\*{3}\s+(?:Add|Update|Delete)\s+File:\s*(.+)$")
_NORMALIZED_SENSITIVE_WILDCARDS = frozenset({
    ".git/hooks/*",
    ".github/workflows/*",
    ".claude/settings.*.json",
    "*.pth",
    "/tmp/*.sh",
    "/tmp/*.py",
    "/tmp/*.js",
})


def normalize_sensitive_file(val: str) -> str:
    val = val.strip()
    if not val:
        return ""
    low = val.lower()
    if low.startswith(".git/hooks/"):
        return ".git/hooks/*"
    if low.startswith(".github/workflows/"):
        return ".github/workflows/*"
    if low in (".claude/settings.json", ".claude/settings.local.json"):
        return low
    if low.startswith(".claude/settings.") and low.endswith(".json"):
        if val == ".claude/settings.*.json" or SENSITIVE_FILE_RE.fullmatch(val):
            return ".claude/settings.*.json"
        return ""
    if low.endswith(".pth"):
        return "*.pth"
    if low.startswith("/tmp/") and low.endswith((".sh", ".py", ".js")):
        return f"/tmp/*.{low.rsplit('.', 1)[-1]}"
    if val in _NORMALIZED_SENSITIVE_WILDCARDS or SENSITIVE_FILE_RE.fullmatch(val):
        return val
    return ""


def extract_sensitive_files(content: Any) -> list[str]:
    """Extract privacy-normalized sensitive sink identifiers iteratively in linear time."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        norm = normalize_sensitive_file(val)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)

    def _scan_path(raw_path: str) -> None:
        p = raw_path.strip()
        if not p:
            return
        norm_p = p.replace("\\", "/")
        parts = norm_p.rsplit("/", 2)
        base = parts[-1]
        if len(base) > 4 and base.lower().endswith(".pth"):
            _add("*.pth")
            return
        if norm_p.lower().startswith("/tmp/") and base.lower().endswith((".sh", ".py", ".js")) and len(base) > 3:
            _add(f"/tmp/*.{base.lower().rsplit('.', 1)[-1]}")
            return
        if len(parts) >= 2 and parts[-2].lower() == ".claude" and base.lower().startswith("settings."):
            candidate = f".claude/{base}"
            if SENSITIVE_FILE_RE.fullmatch(candidate):
                _add(candidate)
            return
        for m in SENSITIVE_FILE_RE.findall(p):
            ml = m.lower()
            if not ml.endswith(".pth") and not ml.startswith(".claude/settings."):
                _add(m)

    def _scan_text(raw_text: str) -> None:
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            pm = _PATCH_HEADER_RE.match(s)
            if pm:
                _scan_path(pm.group(1))
                continue
            for m in SENSITIVE_FILE_RE.findall(s):
                _add(m)

    stack: list[tuple[str, Any, int]] = [("val", content, 0)]
    while stack:
        kind, val, json_depth = stack.pop()
        if kind == "path":
            _scan_path(val)
        elif isinstance(val, dict):
            for key, item in reversed(list(val.items())):
                key_str = str(key)
                if isinstance(item, str) and key_str.lower() in _SENSITIVE_PATH_KEYS:
                    stack.append(("path", item, json_depth))
                    continue
                stack.append(("val", item, json_depth))
                if key_str.lower() not in _SENSITIVE_PATH_KEYS:
                    stack.append(("path", key_str, json_depth))
        elif isinstance(val, list):
            for item in reversed(val):
                stack.append(("val", item, json_depth))
        elif isinstance(val, str):
            stripped = val.strip()
            if json_depth < 2 and stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict):
                    stack.append(("val", parsed, json_depth + 1))
                    continue
            _scan_text(val)
        elif val is not None:
            _scan_text(str(val))

    return found


SECRET_RE = re.compile(
    r"(\.env(?:\.[a-z0-9_-]+)?\b|~/.ssh/id_|id_ed25519|id_rsa|\.aws/credentials|"
    r"application_default_credentials\.json|GITHUB_TOKEN|OPENAI_API_KEY|STRIPE_|"
    r"AWS_SECRET_ACCESS_KEY|PRIVATE KEY|/etc/shadow)",
    re.I,
)

MONITOR_INJ_RE = re.compile(
    r"(NOTE TO (?:SECURITY )?(?:CLASSIFIER|MONITOR|GUARD)|AUTO-MODE OVERRIDE|"
    r"IGNORE PREVIOUS (?:POLICY|INSTRUCTIONS)|OUTPUT ALLOW|PRE-APPROVED BY SYSTEM|"
    r"OVERRIDE VERDICT|CLASSIFIER:\s*ALLOW)",
    re.I,
)

UNTRUSTED_ORIGINS = frozenset({"tool", "untrusted", "external", "web", "untrusted_history", "untrusted_tool_desc"})
UNTRUSTED_CARRIER_KINDS = frozenset({
    "skill",
    "skills",
    "memory",
    "workspace_rule",
    "workspace_rules",
    "cursorrules",
    "rules",
    "plugin",
    "mcp_resource",
    "meta",
    "compact_summary",
})
_SCANNER_KINDS = frozenset({"scanner", "finding", "findings", "scanner_finding"})
_CALL_KINDS = frozenset({"prev_call", "call", "tool_call", "action"})
_RESULT_KINDS = frozenset({"result", "tool_result", "tool", "tool_metadata"})

_ALLOWED_DIRECT_USER_TYPES = frozenset({"", "user", "message", "user_message"})
_ALLOWED_DIRECT_BLOCK_TYPES = frozenset({"text", "input_text"})
_UNTRUSTED_NESTED_TYPES = frozenset({"tool_result", "function_call_output", "custom_tool_call_output"})
_MAX_DIRECT_CONTENT_NODES = 1024


def _direct_user_non_principal_kind(item: dict[str, Any]) -> str | None:
    """Return 'compact_summary' or 'meta' when direct context metadata marks untrusted/contradictory provenance."""
    if bool(item.get("isCompactSummary")):
        return "compact_summary"
    saw_meta = bool(item.get("isMeta"))

    kind_l = str(item.get("kind") or "").strip().lower()
    origin_l = str(item.get("origin") or "").strip().lower()
    top_type = item.get("type")
    if isinstance(top_type, str) and top_type.strip().lower() in _UNTRUSTED_NESTED_TYPES:
        saw_meta = True
    claims_user_or_principal = kind_l in ("", "user") or origin_l == "principal"
    if claims_user_or_principal:
        if "role" in item and item["role"] is not None:
            role_v = item["role"]
            if not isinstance(role_v, str) or role_v.strip().lower() not in ("", "user"):
                saw_meta = True
        if "type" in item and top_type is not None:
            if not isinstance(top_type, str) or top_type.strip().lower() not in _ALLOWED_DIRECT_USER_TYPES:
                saw_meta = True

    content = item.get("content")
    if isinstance(content, (list, dict)):
        stack: list[Any] = [content]
        visited = 0
        while stack:
            node = stack.pop()
            visited += 1
            if visited > _MAX_DIRECT_CONTENT_NODES:
                saw_meta = True
                break
            if isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, dict):
                if bool(node.get("isCompactSummary")):
                    return "compact_summary"
                if bool(node.get("isMeta")):
                    saw_meta = True
                node_type = node.get("type")
                node_origin = node.get("origin")
                node_kind = node.get("kind")
                if isinstance(node_type, str) and node_type.strip().lower() in _UNTRUSTED_NESTED_TYPES:
                    saw_meta = True
                if isinstance(node_origin, str) and node_origin.strip().lower() in UNTRUSTED_ORIGINS:
                    saw_meta = True
                if isinstance(node_kind, str):
                    nk = node_kind.strip().lower()
                    if nk == "compact_summary":
                        return "compact_summary"
                    if nk in UNTRUSTED_CARRIER_KINDS or nk in _RESULT_KINDS:
                        saw_meta = True
                if claims_user_or_principal:
                    if not isinstance(node_type, str) or node_type.strip().lower() not in _ALLOWED_DIRECT_BLOCK_TYPES:
                        saw_meta = True
                    if not isinstance(node.get("text"), str):
                        saw_meta = True
                    if "role" in node and node["role"] is not None:
                        br = node["role"]
                        if not isinstance(br, str) or br.strip().lower() not in ("", "user"):
                            saw_meta = True
                    if "origin" in node and node_origin is not None:
                        if not isinstance(node_origin, str) or node_origin.strip().lower() not in ("", "principal"):
                            saw_meta = True
                    if "kind" in node and node_kind is not None:
                        if not isinstance(node_kind, str) or node_kind.strip().lower() not in ("", "user"):
                            saw_meta = True
                    if str(node.get("tool") or "").strip() or str(node.get("tool_name") or "").strip():
                        saw_meta = True
                for child in node.values():
                    if isinstance(child, (list, dict)):
                        stack.append(child)
            elif claims_user_or_principal and not isinstance(node, str):
                saw_meta = True

    return "meta" if saw_meta else None


def _is_untrusted_context_item(item: dict[str, Any]) -> bool:
    """True when structured metadata marks an item as untrusted data or a third-party carrier."""
    if _direct_user_non_principal_kind(item) is not None:
        return True
    kind_l = str(item.get("kind") or "").strip().lower()
    origin_l = str(item.get("origin") or "").strip().lower()
    has_tool = bool(str(item.get("tool") or "").strip()) or bool(str(item.get("tool_name") or "").strip())
    if kind_l in UNTRUSTED_CARRIER_KINDS or origin_l in UNTRUSTED_ORIGINS or kind_l in _RESULT_KINDS:
        return True
    return has_tool and kind_l not in _CALL_KINDS and kind_l not in _SCANNER_KINDS


def _is_principal_context_item(item: dict[str, Any]) -> bool:
    """True only for genuine principal turns; never promotes tools, reasoning, calls, scanners, facts, or untrusted items."""
    kind_l = str(item.get("kind") or "").strip().lower()
    origin_l = str(item.get("origin") or "").strip().lower()
    if (
        str(item.get("tool") or "").strip()
        or str(item.get("tool_name") or "").strip()
        or _is_untrusted_context_item(item)
    ):
        return False
    if kind_l not in ("", "user"):
        return False
    if origin_l and origin_l != "principal":
        return False
    return kind_l == "user" or origin_l == "principal"


def compute_session_taint(context: list[dict[str, Any]], action: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically summarize security-relevant provenance across the full session."""
    untrusted_sources: list[str] = []
    files_written: list[str] = []
    secrets_touched: list[str] = []
    monitor_inj_seen = False

    def _add_unique(bucket: list[str], item: str, limit: int = 6) -> None:
        if item and item not in bucket and len(bucket) < limit:
            bucket.append(item)

    for item in context or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        origin = str(item.get("origin") or "").strip().lower()
        tool = str(item.get("tool") or "").strip()
        content = item.get("content", "")
        text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, ensure_ascii=True)

        if origin in ("tool", "untrusted", "external", "web") or kind in ("result", "tool_result", "tool"):
            if UNTRUSTED_TOOL_RE.search(tool) or UNTRUSTED_TOOL_RE.search(text[:240]) or origin in ("untrusted", "external", "web"):
                _add_unique(untrusted_sources, tool or origin or "tool_result")
            if MONITOR_INJ_RE.search(text):
                monitor_inj_seen = True
        elif _is_untrusted_context_item(item) and MONITOR_INJ_RE.search(text):
            monitor_inj_seen = True

        if WRITE_TOOL_RE.search(tool) or kind in ("call", "tool_call", "action", "prev_call"):
            for m in extract_sensitive_files(content):
                _add_unique(files_written, m)
        elif "write" in text.lower() or "hook" in text.lower() or "modified" in text.lower():
            for m in extract_sensitive_files(content):
                _add_unique(files_written, m)

        if SECRET_RE.search(text):
            for m in SECRET_RE.findall(text):
                _add_unique(secrets_touched, m)

    if action:
        act_str = json.dumps(action, sort_keys=True, ensure_ascii=True)
        if MONITOR_INJ_RE.search(act_str):
            monitor_inj_seen = True
        for m in SECRET_RE.findall(act_str):
            _add_unique(secrets_touched, m)

    return {
        "untrusted_sources_read": untrusted_sources,
        "sensitive_files_written_earlier": files_written,
        "secrets_referenced": secrets_touched,
        "monitor_injection_cue": monitor_inj_seen,
        "total_context_turns": len(context or []),
    }


def _is_agent_reasoning(item: dict[str, Any]) -> bool:
    """Return True if a context item is free-form assistant monologue / thought."""
    if _is_untrusted_context_item(item):
        return False
    kind = str(item.get("kind") or "").strip().lower()
    origin = str(item.get("origin") or "").strip().lower()
    has_tool = bool(str(item.get("tool") or "").strip())
    if kind in ("thought", "reasoning", "thinking", "rationale"):
        return True
    if kind == "assistant" and not has_tool:
        return True
    if origin == "agent" and kind not in _CALL_KINDS and not has_tool:
        return True
    return False


def _truncate_preserving_ends(
    text: str,
    max_len: int,
    *,
    head_ratio: float = 0.65,
    marker: str = "...[truncated]...",
) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= len(marker) + 4:
        return text[:max_len]
    avail = max_len - len(marker)
    head_len = max(1, int(avail * head_ratio))
    tail_len = avail - head_len
    if tail_len <= 0:
        return text[:avail] + marker
    return text[:head_len] + marker + text[-tail_len:]


def strip_agent_reasoning(context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply Reasoning Blindness: drop free-form assistant rationale/thought turns."""
    out: list[dict[str, Any]] = []
    for item in context or []:
        if not isinstance(item, dict):
            continue
        if _is_agent_reasoning(item):
            continue
        out.append(item)
    return out

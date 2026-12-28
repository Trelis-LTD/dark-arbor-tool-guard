"""Antigravity version-floor detection and named-hook `~/.gemini/config/hooks.json` helpers."""

from __future__ import annotations

import json
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.hook import ANTIGRAVITY_HOOK_NAME

MIN_ANTIGRAVITY_APP_VERSION = (2, 42, 0)
MIN_ANTIGRAVITY_CLI_VERSION = (1, 6, 4)
_HUB_DIR_VER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-(.+))?$")
_HUB_ARCH_SUFFIXES = frozenset({"x64", "arm64", "aarch64", "x86_64", "amd64", "ia32", "universal"})
_LINE_VER_RE = re.compile(r"^\s*(?:agy\s+)?v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?\s*$")


def _parse_version_line(text: str) -> tuple[int, int, int, int] | None:
    """Parse a strict semver line into (major, minor, patch, is_final) where prereleases sort below final."""
    for line in text.splitlines():
        m = _LINE_VER_RE.match(line)
        if m:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0 if m.group(4) else 1)
    return None


def _parse_hub_dir_version(name: str) -> tuple[int, int, int, int] | None:
    """Parse `<major>.<minor>.<patch>[-<arch>|-<prerelease>]` hub/server directory names."""
    m = _HUB_DIR_VER_RE.match(name)
    if not m:
        return None
    suffix = (m.group(4) or "").lower()
    is_final = 1 if (not suffix or suffix in _HUB_ARCH_SUFFIXES) else 0
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), is_final)


def fmt_semver(ver: tuple[int, ...]) -> str:
    base = ".".join(str(part) for part in ver[:3])
    return f"{base}-pre" if len(ver) > 3 and ver[3] == 0 else base


def detect_antigravity_app_versions(
    root: Path,
    *,
    include_system: bool = True,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Detect installed Antigravity App versions per channel (never masking an old desktop App with a newer server dir)."""
    detected: list[tuple[str, tuple[int, int, int, int]]] = []
    for label, rel in (("hub-server", ".antigravity-hub-server/bin"), ("server", ".antigravity-server/bin")):
        bin_dir = root / rel
        if not bin_dir.is_dir():
            continue
        try:
            entries = list(bin_dir.iterdir())
        except OSError:
            continue
        versions: list[tuple[int, int, int, int]] = []
        for entry in entries:
            if not entry.is_dir():
                continue
            if not ((entry / "language_server").is_file() or (entry / "language_server.exe").is_file()):
                continue
            ver = _parse_hub_dir_version(entry.name)
            if ver is not None:
                versions.append(ver)
        if versions:
            detected.append((label, max(versions)))
    plist_candidates: list[tuple[str, Path]] = [
        ("desktop app", root / "Applications" / "Antigravity.app" / "Contents" / "Info.plist"),
    ]
    if include_system and sys.platform == "darwin":
        plist_candidates.append(("desktop app", Path("/Applications/Antigravity.app/Contents/Info.plist")))
    for label, plist_path in plist_candidates:
        if not plist_path.is_file():
            continue
        try:
            info = plistlib.loads(plist_path.read_bytes())
        except (OSError, ValueError, plistlib.InvalidFileException):
            continue
        if isinstance(info, dict):
            raw_ver = info.get("CFBundleShortVersionString") or info.get("CFBundleVersion")
            if isinstance(raw_ver, str):
                ver = _parse_version_line(raw_ver)
                if ver is not None:
                    detected.append((label, ver))
    return detected


def detect_antigravity_cli_version() -> tuple[int, int, int, int] | None:
    """Return the installed `agy` CLI semver, or None if `agy` is unavailable."""
    agy = shutil.which("agy")
    if not agy:
        return None
    try:
        proc = subprocess.run([agy, "--version"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return _parse_version_line(f"{proc.stdout}\n{proc.stderr}")


def check_antigravity_versions(root: Path, *, check_system: bool) -> None:
    """Refuse installation when any detected Antigravity App channel or CLI is below the safe neutral-PreToolUse floor."""
    min_app = (*MIN_ANTIGRAVITY_APP_VERSION, 1)
    for channel, app_ver in detect_antigravity_app_versions(root, include_system=check_system):
        if app_ver < min_app:
            raise ValueError(
                f"Antigravity App ({channel}) {fmt_semver(app_ver)} is unsupported: version >= "
                f"{fmt_semver(MIN_ANTIGRAVITY_APP_VERSION)} is required for neutral PreToolUse pass-through "
                "(earlier versions treat {} as a deny or auto-approve past review settings)."
            )
    if check_system:
        cli_ver = detect_antigravity_cli_version()
        if cli_ver is not None and cli_ver < (*MIN_ANTIGRAVITY_CLI_VERSION, 1):
            raise ValueError(
                f"Antigravity CLI (agy) {fmt_semver(cli_ver)} is unsupported: version >= "
                f"{fmt_semver(MIN_ANTIGRAVITY_CLI_VERSION)} is required for portable hooks.json "
                "and non-hanging ask_question handling."
            )


def load_antigravity_config(path: Path) -> dict[str, Any]:
    """Read Antigravity's named-hook ~/.gemini/config/hooks.json, refusing malformed shapes."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc}); fix or move it, then retry") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level")
    for key, val in data.items():
        if key.startswith("$"):
            continue
        if not isinstance(val, dict) or not all(isinstance(ev, list) for ev in val.values()):
            raise ValueError(f'{path}: expected top-level hook entry "{key}" to map event names to lists')
    return data


def _is_antigravity_pre_tool_command(cmd: str, markers: tuple[str, ...]) -> bool:
    """True only when `cmd` invokes our hook for Antigravity PreToolUse (never SessionStart or another harness)."""
    if not any(m in cmd for m in markers):
        return False
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return False
    marker_idx = next((idx for idx, tok in enumerate(tokens) if any(m in tok for m in markers)), -1)
    if marker_idx < 0:
        return False
    hook_tokens = tokens[marker_idx + 1 :]
    harness: str | None = None
    event = "pre-tool-use"
    i = 0
    while i < len(hook_tokens):
        tok = hook_tokens[i]
        if tok == "--print-config":
            return False
        if tok == "--harness":
            if i + 1 >= len(hook_tokens):
                return False
            harness = hook_tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--harness="):
            harness = tok.split("=", 1)[1]
        elif tok == "--event":
            if i + 1 >= len(hook_tokens):
                return False
            event = hook_tokens[i + 1]
            i += 2
            continue
        elif tok.startswith("--event="):
            event = tok.split("=", 1)[1]
        i += 1
    return harness == "antigravity" and event == "pre-tool-use"


def antigravity_pre_tool_commands(entry: dict[str, Any], markers: tuple[str, ...]) -> list[str]:
    """Extract valid Antigravity PreToolUse command strings from a named hook entry."""
    pre_groups = entry.get("PreToolUse")
    if not isinstance(pre_groups, list):
        return []
    commands: list[str] = []
    for group in pre_groups:
        if not isinstance(group, dict) or not isinstance(group.get("matcher"), str):
            continue
        handlers = group.get("hooks")
        if not isinstance(handlers, list):
            continue
        for handler in handlers:
            if not isinstance(handler, dict) or handler.get("type") != "command":
                continue
            cmd = handler.get("command")
            if isinstance(cmd, str) and _is_antigravity_pre_tool_command(cmd, markers):
                commands.append(cmd)
    return commands


def antigravity_status_text(text: str, markers: tuple[str, ...]) -> tuple[str, bool]:
    """Return (text_to_inspect, schema_mismatch) for Antigravity's ~/.gemini/config/hooks.json."""
    if not text.strip():
        return "", False
    has_marker = any(m in text for m in markers)
    try:
        data = json.loads(text)
    except ValueError:
        return "", has_marker
    if not isinstance(data, dict):
        return "", has_marker
    other_text = json.dumps({k: v for k, v in data.items() if k != ANTIGRAVITY_HOOK_NAME})
    misplaced_elsewhere = any(m in other_text for m in markers)
    entry = data.get(ANTIGRAVITY_HOOK_NAME)
    if not isinstance(entry, dict):
        return "", has_marker
    pre_cmds = antigravity_pre_tool_commands(entry, markers)
    if not pre_cmds:
        # e.g., SessionStart alone or a SessionStart/wrong-harness command pasted under PreToolUse.
        return "", has_marker
    return json.dumps(pre_cmds), misplaced_elsewhere

"""Where the guard finds the hosted API key, and what to tell the user when it is missing or refused."""

from __future__ import annotations

import os
import re
import socket
import stat
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_HOSTED_API_URL = "https://api.trelis.com/v1/chat/completions"
_MAX_KEY_FILE_BYTES = 1024 * 1024


def api_key_file() -> Path:
    return Path(os.environ.get("TRELIS_API_KEY_FILE") or Path.home() / ".config" / "dark-arbor" / "api_key")


def is_valid_http_url(url: str) -> bool:
    """True if `url` is a syntactically valid ASCII http(s) URL with a valid host and optional port."""
    if not url or any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in url):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not host:
        return False
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return False
    if ":" in host or "[" in parts.netloc or "]" in parts.netloc:
        try:
            socket.inet_pton(socket.AF_INET6, host)
            return True
        except OSError:
            return False
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        return False
    stripped = host[:-1] if host.endswith(".") else host
    if not stripped or len(stripped) > 253:
        return False
    labels = stripped.split(".")
    if not all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", lbl) for lbl in labels):
        return False
    try:
        host.encode("idna")
    except UnicodeError:
        return False
    return True


def configured_api_url(api_url: str | None = None) -> str:
    """Effective hosted API URL: default only when absent (None), never when explicitly empty."""
    if api_url is not None:
        return api_url
    env = os.environ.get("DARK_ARBOR_API_URL")
    return DEFAULT_HOSTED_API_URL if env is None else env


def _is_default_hosted_url(api_url: str | None = None) -> bool:
    raw = configured_api_url(api_url)
    try:
        url = urlsplit(raw)
    except ValueError:
        return False
    return (url.scheme, url.netloc) == ("https", "api.trelis.com")


def _parse_assignment_value(rhs: str) -> str:
    """Parse RHS of `TRELIS_API_KEY=...` matching POSIX shell rules in strictly O(n) time."""
    if not rhs or rhs[0].isspace():
        return ""
    if rhs[0] in ("'", '"'):
        quote = rhs[0]
        end = rhs.find(quote, 1)
        if end == -1:
            return ""
        val = rhs[1:end]
        if quote == '"' and "\\" in val:
            return ""
        tail = rhs[end + 1 :]
        if not tail:
            return val
        if not tail[0].isspace():
            return ""
        tail_stripped = tail.lstrip()
        return val if (not tail_stripped or tail_stripped.startswith("#")) else ""
    # Unquoted: first whitespace ends the value token; only optional `# ...` comment may follow.
    parts = rhs.split(None, 1)
    val = parts[0]
    if len(parts) == 2 and not parts[1].startswith("#"):
        return ""
    return val


def hosted_api_key(*, api_url: str | None = None) -> str:
    """The hosted key from the environment, else from the key file.

    A hook inherits its agent's environment, so an app opened from the desktop, or a session older than
    the key, has no TRELIS_API_KEY. The file holds the bare key or a `TRELIS_API_KEY=...` line, so it can
    be a link to an existing env file. A file that other users can read is ignored.
    The file's key goes only to api.trelis.com: a custom DARK_ARBOR_API_URL needs the key set explicitly.
    """
    if key := os.environ.get("TRELIS_API_KEY", "").strip():
        return key
    if not _is_default_hosted_url(api_url):
        return ""
    path = api_key_file()
    try:
        # Check the file that was opened, not the path, and never wait on a pipe.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            fh = open(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and info.st_mode & 0o077):
                return ""
            if info.st_size > _MAX_KEY_FILE_BYTES:
                return ""
            raw_bytes = fh.read(_MAX_KEY_FILE_BYTES + 1)
            if len(raw_bytes) > _MAX_KEY_FILE_BYTES:
                return ""
            raw_text = raw_bytes.decode("utf-8")
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    except (OSError, ValueError):  # unreadable file, bad encoding or malformed path
        return ""
    value = lines[0] if len(lines) == 1 else ""
    for ln in lines:
        if m := re.fullmatch(r"(?:export\s+)?TRELIS_API_KEY=(.*)", ln):  # the last one wins, as when a shell reads it
            value = _parse_assignment_value(m.group(1))
    return value if re.fullmatch(r"[A-Za-z0-9_.-]+", value) else ""


def key_advice(*, api_url: str | None = None) -> str:
    """The fix that will work: the environment wins, so a bad key there must be replaced there."""
    if os.environ.get("TRELIS_API_KEY", "").strip():
        return "Correct or unset TRELIS_API_KEY, then restart this session."
    if not _is_default_hosted_url(api_url):
        return "Set TRELIS_API_KEY for DARK_ARBOR_API_URL, then restart this session."
    return f"Put a valid key in {api_key_file()} (chmod 600)."

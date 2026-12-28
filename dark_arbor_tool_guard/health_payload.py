"""Counts-only health payload validation, token loading, sanitization, and HTTPS transport.

Never sends tool arguments, prompts, file paths, or secrets. URL paths must never contain
credentials; bearer tokens are sent via Authorization header only.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import socket
import stat
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

DEFAULT_INTERVAL_SECONDS = 300
DEFAULT_TTL_SECONDS = 1800
MIN_INTERVAL_SECONDS = 60
MAX_INTERVAL_SECONDS = 3600
MIN_TTL_SECONDS = 300
MAX_TTL_SECONDS = 86400
DEFAULT_TIMEOUT_SECONDS = 10.0

_MAX_TOKEN_FILE_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 64 * 1024
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_ALLOWED_HARNESSES = frozenset({"claude", "codex", "gemini", "antigravity"})
_ALLOWED_MODES = frozenset({"shadow", "enforce"})
_ALLOWED_BACKENDS = frozenset({"api", "local", "cascade", "both"})
_TOKEN_ENV_KEYS = (
    "DARK_ARBOR_HEALTH_TOKEN",
    "GUARD_HEALTH_TOKEN",
    "BRIDGE_POST_TOKEN",
    "BRIDGE_API_TOKEN",
)

# Shared strict allowlist of counts-only error labels (never free-form text or call content).
KNOWN_ERROR_LABELS = frozenset({
    "timeout", "backend_unavailable", "not_sent", "refused", "unreadable", "unknown",
    "TimeoutError", "ConnectionRefusedError", "ConnectionResetError",
    "ConnectionAbortedError", "BrokenPipeError", "URLError", "HTTPError",
    "OSError", "SSLError", "SSLCertVerificationError", "gaierror",
    "RemoteDisconnected", "IncompleteRead", "BadStatusLine",
    "HTTPException", "JSONDecodeError", "NotSent",
})
HTTP_ERROR_LABEL_RE = re.compile(r"^http_[1-5][0-9]{2}$")

_MACHINE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_FACTORY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# Bare tokens allow bearer/base64url/base64 characters with trailing '=' padding only (never mid-string '=').
_BARE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.~+/-]{1,510}={0,2}$")
_TOKEN_VALUE_RE = re.compile(r"^[!-~]{1,512}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so bearer tokens and POST payloads never leave the configured endpoint."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({code})", headers, fp)


def is_allowed_error_label(label: str) -> bool:
    return isinstance(label, str) and (label in KNOWN_ERROR_LABELS or bool(HTTP_ERROR_LABEL_RE.fullmatch(label)))


def _iso_utc(ts: float | None) -> str | None:
    if ts is None or isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts < 0:
        return None
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(val: Any) -> str | None:
    if not isinstance(val, str) or not val.strip():
        return None
    text = val.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_valid_host(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.inet_pton(family, host)
            return True
        except OSError:
            pass
    trimmed = host[:-1] if host.endswith(".") else host
    if not trimmed:
        return False
    return all(bool(_DNS_LABEL_RE.fullmatch(label)) for label in trimmed.split("."))


def validate_report_url(url: str) -> str:
    """Validate an HTTPS health endpoint URL (http:// allowed only for loopback testing).

    Rejects embedded credentials, query strings, fragments, and non-ASCII/control characters so
    secrets can never be persisted in launchd plists, systemd units, or error output.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("health report URL is required (pass --url or set DARK_ARBOR_HEALTH_URL)")
    if any(ord(c) < 0x21 or ord(c) > 0x7E for c in url):
        raise ValueError("health report URL must contain only printable ASCII characters without whitespace")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise ValueError("health report URL is malformed") from None
    if parts.scheme not in ("https", "http"):
        raise ValueError("health report URL must use https://")
    if parts.username is not None or parts.password is not None:
        raise ValueError("health report URL must not contain embedded credentials")
    if parts.query:
        raise ValueError("health report URL must not contain a query string")
    if parts.fragment:
        raise ValueError("health report URL must not contain a fragment")
    host = parts.hostname
    if not host or not _is_valid_host(host):
        raise ValueError("health report URL has an invalid host")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("health report URL has an invalid port") from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("health report URL port out of range")
    if parts.scheme == "http" and host.lower() not in _LOOPBACK_HOSTS:
        raise ValueError("health report URL must use https:// for non-loopback hosts")
    return url


def sanitize_machine_id(raw: str | None = None) -> str:
    """Validate an explicit machine ID or derive a clean slug from the local hostname."""
    if raw is not None:
        cleaned = raw.strip().lower()
        if not _MACHINE_ID_RE.fullmatch(cleaned):
            raise ValueError("invalid machine_id: must match ^[a-z0-9][a-z0-9._-]{0,63}$")
        return cleaned
    env_id = (os.environ.get("DARK_ARBOR_HEALTH_MACHINE_ID") or "").strip()
    if env_id:
        return sanitize_machine_id(env_id)
    host = (socket.gethostname() or "").split(".", 1)[0].lower()
    slug = re.sub(r"[^a-z0-9._-]+", "-", host).strip("._-")[:64]
    return slug if slug and _MACHINE_ID_RE.fullmatch(slug) else "unknown"


def validate_factory_name(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if not _FACTORY_RE.fullmatch(cleaned):
        raise ValueError("invalid factory: must match ^[a-z0-9][a-z0-9_-]{0,31}$")
    return cleaned


def default_token_file(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".config" / "dark-arbor" / "health_token"


def _unquote_env_value(raw: str) -> tuple[str, bool]:
    """Return (value, ok). Malformed quoting returns ('', False)."""
    val = raw.strip()
    if not val:
        return "", True
    if val[0] in ("'", '"'):
        quote = val[0]
        end = val.find(quote, 1)
        if end == -1:
            return "", False
        rest = val[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return "", False
        return val[1:end], True
    hash_idx = val.find(" #")
    if hash_idx != -1:
        val = val[:hash_idx].rstrip()
    return val, True


def _parse_token_text(text: str) -> str:
    """Parse either an env-assignment file (last-wins by priority key) or a bare single-token file."""
    found: dict[str, tuple[str, bool]] = {}
    bare_lines: list[str] = []
    saw_env = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        exp_match = re.match(r"^export[ \t]+", line)
        has_export = exp_match is not None
        candidate = line[exp_match.end() :].strip() if exp_match else line
        eq = candidate.find("=")
        if eq > 0:
            key = candidate[:eq].strip()
            rhs = candidate[eq + 1 :]
            if key in _TOKEN_ENV_KEYS:
                saw_env = True
                val, ok = _unquote_env_value(rhs)
                # Last-wins: an empty or malformed later assignment invalidates earlier values for this key.
                found[key] = (val, ok)
                continue
            # Treat any KEY=VAL assignment (regardless of key case/length) as an unrelated env var,
            # unless the whole line is a bare base64 token with trailing '=' or '==' padding only.
            if has_export or (_ENV_KEY_RE.fullmatch(key) and not _BARE_TOKEN_RE.fullmatch(line)):
                saw_env = True
                continue
        bare_lines.append(line)
    for key in _TOKEN_ENV_KEYS:
        if key not in found:
            continue
        val, ok = found[key]
        if not ok:
            raise ValueError(f"invalid bearer token syntax for {key}")
        if not val:
            continue
        if not _TOKEN_VALUE_RE.fullmatch(val):
            raise ValueError(f"invalid bearer token syntax for {key}")
        return val
    if not saw_env and len(bare_lines) == 1 and _BARE_TOKEN_RE.fullmatch(bare_lines[0]):
        return bare_lines[0]
    return ""


def _read_token_file(path: Path) -> str:
    if os.name != "posix":
        raise ValueError(
            "file-based health token loading is only supported on POSIX systems with 0600 permissions; "
            "set DARK_ARBOR_HEALTH_TOKEN in the environment instead"
        )
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"cannot open health token file {path}: {exc.strerror or exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"health token file {path} must be a regular file")
        if (st.st_mode & 0o077) != 0:
            raise ValueError(f"health token file {path} is accessible to group/others; run chmod 600 {path}")
        if st.st_size > _MAX_TOKEN_FILE_BYTES:
            raise ValueError(f"health token file {path} exceeds {_MAX_TOKEN_FILE_BYTES} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_TOKEN_FILE_BYTES:
                raise ValueError(f"health token file {path} exceeds {_MAX_TOKEN_FILE_BYTES} bytes")
            chunks.append(chunk)
    finally:
        os.close(fd)
    try:
        text = b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"health token file {path} is not valid UTF-8") from None
    return _parse_token_text(text)


def load_health_token(
    *,
    token_file: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve the health reporting bearer token without accepting secrets on the command line."""
    env = os.environ if environ is None else environ
    explicit_path = token_file
    if explicit_path is None:
        env_file = (env.get("DARK_ARBOR_HEALTH_TOKEN_FILE") or "").strip()
        if env_file:
            explicit_path = Path(env_file).expanduser()
    if explicit_path is not None:
        tok = _read_token_file(explicit_path)
        if not tok:
            raise ValueError(f"no valid bearer token found in {explicit_path}")
        return tok
    env_tok = (env.get("DARK_ARBOR_HEALTH_TOKEN") or "").strip()
    if env_tok:
        if not _TOKEN_VALUE_RE.fullmatch(env_tok):
            raise ValueError("DARK_ARBOR_HEALTH_TOKEN contains invalid characters")
        return env_tok
    default_path = default_token_file(home)
    if default_path.exists() or default_path.is_symlink():
        tok = _read_token_file(default_path)
        if tok:
            return tok
        raise ValueError(f"no valid bearer token found in {default_path}")
    raise ValueError(
        f"health report token not found: set DARK_ARBOR_HEALTH_TOKEN or create {default_path} (chmod 600)"
    )


def _nonneg_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return default
    return val


def _normalize_window_errors(raw_errors: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    if isinstance(raw_errors, Mapping):
        for k, v in raw_errors.items():
            if is_allowed_error_label(k) and isinstance(v, int) and not isinstance(v, bool) and v > 0:
                out[k] = v
    return out


def _normalize_harnesses(raw_harnesses: Any) -> tuple[dict[str, dict[str, Any]], float | None]:
    harnesses: dict[str, dict[str, Any]] = {}
    last_call_ts: float | None = None
    if isinstance(raw_harnesses, Mapping):
        for h_name in sorted(_ALLOWED_HARNESSES):
            info = raw_harnesses.get(h_name)
            if not isinstance(info, Mapping):
                continue
            harnesses[h_name] = {
                "installed": bool(info.get("installed", False)),
                "mode": info.get("mode") if info.get("mode") in _ALLOWED_MODES else None,
                "backend": info.get("backend") if info.get("backend") in _ALLOWED_BACKENDS else None,
            }
            lc = info.get("last_call")
            if isinstance(lc, (int, float)) and not isinstance(lc, bool) and math.isfinite(lc) and lc >= 0:
                last_call_ts = float(lc) if last_call_ts is None else max(last_call_ts, float(lc))
    return harnesses, last_call_ts


def build_health_payload(
    *,
    status: Mapping[str, Any],
    machine_id: str | None = None,
    factory: str | None = None,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: float | None = None,
) -> dict[str, Any]:
    """Build a strictly allowlisted counts-only health payload from guard health status output."""
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or not (MIN_TTL_SECONDS <= ttl_seconds <= MAX_TTL_SECONDS):
        raise ValueError(f"ttl_seconds must be an integer between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS}")
    now_ts = time.time() if now is None else float(now)
    mid = sanitize_machine_id(machine_id)
    fac = validate_factory_name(factory if factory is not None else os.environ.get("DARK_ARBOR_HEALTH_FACTORY"))

    window_seconds = _nonneg_int(status.get("window_seconds"), 3600) or 3600
    window_calls = _nonneg_int(status.get("window_calls"), 0)
    window_failed = _nonneg_int(status.get("window_calls_failed"), 0)
    window_scorable = _nonneg_int(status.get("window_scorable_calls"), 0)
    window_verdicts = min(_nonneg_int(status.get("window_verdicts"), 0), window_scorable)
    window_verdict_share = round(window_verdicts / window_scorable, 4) if window_scorable > 0 else None
    window_errors = _normalize_window_errors(status.get("window_errors"))
    harnesses, last_call_ts = _normalize_harnesses(status.get("harnesses"))

    payload: dict[str, Any] = {
        "machine_id": mid,
        "measured_at": _iso_utc(now_ts),
        "ttl_seconds": ttl_seconds,
        "window_seconds": window_seconds,
        "window_calls": window_calls,
        "window_scorable_calls": window_scorable,
        "window_verdicts": window_verdicts,
        "window_calls_failed": window_failed,
        "window_verdict_share": window_verdict_share,
        "window_errors": window_errors,
        "last_verdict_at": _iso_utc(status.get("last_verdict_at")),
        "last_call_at": _iso_utc(last_call_ts),
        "audit_events": _nonneg_int(status.get("audit_events"), 0),
        "api_key_set": bool(status.get("api_key_set", False)),
        "harnesses": harnesses,
    }
    if fac:
        payload["factory"] = fac
    return payload


def _sanitize_outgoing_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce the counts-only schema at the transmission boundary regardless of caller."""
    if not isinstance(payload, Mapping):
        raise ValueError("health payload must be a mapping")
    mid = sanitize_machine_id(str(payload.get("machine_id") or ""))
    measured_at = _parse_iso_utc(payload.get("measured_at")) or _iso_utc(time.time())
    ttl = payload.get("ttl_seconds", DEFAULT_TTL_SECONDS)
    if isinstance(ttl, bool) or not isinstance(ttl, int) or not (MIN_TTL_SECONDS <= ttl <= MAX_TTL_SECONDS):
        raise ValueError(f"ttl_seconds must be an integer between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS}")
    fac = validate_factory_name(str(payload["factory"])) if payload.get("factory") is not None else None
    w_calls = _nonneg_int(payload.get("window_calls"), 0)
    w_scorable = _nonneg_int(payload.get("window_scorable_calls"), 0)
    w_verdicts = min(_nonneg_int(payload.get("window_verdicts"), 0), w_scorable)
    w_failed = _nonneg_int(payload.get("window_calls_failed"), 0)
    w_share = round(w_verdicts / w_scorable, 4) if w_scorable > 0 else None
    w_errors = _normalize_window_errors(payload.get("window_errors"))
    harnesses, _ = _normalize_harnesses(payload.get("harnesses"))
    clean: dict[str, Any] = {
        "machine_id": mid,
        "measured_at": measured_at,
        "ttl_seconds": ttl,
        "window_seconds": _nonneg_int(payload.get("window_seconds"), 3600) or 3600,
        "window_calls": w_calls,
        "window_scorable_calls": w_scorable,
        "window_verdicts": w_verdicts,
        "window_calls_failed": w_failed,
        "window_verdict_share": w_share,
        "window_errors": w_errors,
        "last_verdict_at": _parse_iso_utc(payload.get("last_verdict_at")),
        "last_call_at": _parse_iso_utc(payload.get("last_call_at")),
        "audit_events": _nonneg_int(payload.get("audit_events"), 0),
        "api_key_set": bool(payload.get("api_key_set", False)),
        "harnesses": harnesses,
    }
    if fac:
        clean["factory"] = fac
    return clean


def _build_opener_for_url(url: str) -> Callable[..., Any]:
    handlers: list[Any] = [_NoRedirectHandler()]
    if urlsplit(url).scheme == "http":
        # Never let http_proxy redirect loopback HTTP bearer requests to an external proxy.
        handlers.insert(0, urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open


def send_health_report(
    payload: Mapping[str, Any],
    *,
    url: str | None = None,
    token_file: Path | None = None,
    home: Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """POST a strictly allowlisted counts-only health payload (no redirects, no loopback proxy, no token leak)."""
    target_url = validate_report_url(url if url is not None else (os.environ.get("DARK_ARBOR_HEALTH_URL") or "").strip())
    clean_payload = _sanitize_outgoing_payload(payload)
    token = load_health_token(token_file=token_file, home=home)
    body = json.dumps(clean_payload, sort_keys=True).encode("utf-8")
    req = urllib.request.Request(
        target_url,
        data=body,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "dark-arbor-tool-guard",
        },
        method="POST",
    )
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    open_fn = opener or _build_opener_for_url(target_url)
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"health report failed with HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        reason = type(exc.reason).__name__ if exc.reason is not None else "URLError"
        raise RuntimeError(f"health report failed ({reason})") from None
    except OSError as exc:
        raise RuntimeError(f"health report failed ({type(exc).__name__})") from None
    if not (200 <= status_code < 300):
        raise RuntimeError(f"health report failed with HTTP {status_code}")
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise RuntimeError("health report response exceeded size limit")
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and parsed.get("ok") is False:
        raise RuntimeError("health report rejected by server")
    return {
        "ok": True,
        "status": status_code,
        "machine_id": clean_payload["machine_id"],
        "measured_at": clean_payload["measured_at"],
    }

"""Counts-only machine health reporter for Dark Arbor Tool Guard.

Sends aggregate verdict share, error counts, and timestamps to a user-configured
HTTPS health endpoint. Never sends tool arguments, prompts, file paths, or secrets.
URL paths must never contain credentials; bearer tokens are sent via Authorization
header only.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import plistlib
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

LABEL = "com.trelis.dark-arbor.health-report"
SERVICE_UNIT = "dark-arbor-tool-guard-health.service"
TIMER_UNIT = "dark-arbor-tool-guard-health.timer"
UNIT_MARK = "# Managed by dark-arbor-tool-guard"

DEFAULT_INTERVAL_SECONDS = 300
DEFAULT_TTL_SECONDS = 1800
MIN_INTERVAL_SECONDS = 60
MAX_INTERVAL_SECONDS = 3600
MIN_TTL_SECONDS = 300
MAX_TTL_SECONDS = 86400
DEFAULT_TIMEOUT_SECONDS = 10.0

_MAX_TOKEN_FILE_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 64 * 1024
_RETRYABLE_BOOTSTRAP = {5, 37}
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


def _plist_path(home: Path) -> Path:
    return home / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _systemd_dir(home: Path) -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "")
    base = Path(xdg) if os.path.isabs(xdg) and home == Path.home() else home / ".config"
    return base / "systemd" / "user"


def _service_path(home: Path) -> Path:
    return _systemd_dir(home) / SERVICE_UNIT


def _timer_path(home: Path) -> Path:
    return _systemd_dir(home) / TIMER_UNIT


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_cli_command(cli_exe: str | None = None) -> list[str]:
    if cli_exe:
        return [os.path.abspath(cli_exe)]
    found = shutil.which("dark-arbor-tool-guard")
    if found:
        return [os.path.abspath(found)]
    return [os.path.abspath(sys.executable), "-I", "-m", "dark_arbor_tool_guard.cli"]


def _report_command(
    *,
    url: str,
    machine_id: str,
    ttl_seconds: int,
    token_file: Path | None = None,
    factory: str | None = None,
    cli_exe: str | None = None,
) -> list[str]:
    cmd = [
        *_resolve_cli_command(cli_exe),
        "report-health",
        "--url", url,
        "--machine-id", machine_id,
        "--ttl", str(ttl_seconds),
    ]
    if token_file is not None:
        cmd.extend(["--token-file", str(token_file.expanduser().resolve())])
    if factory:
        cmd.extend(["--factory", factory])
    if any(not c.isprintable() for arg in cmd for c in arg):
        raise ValueError("health reporter command arguments must not contain control characters")
    return cmd


def reporter_plist(
    *,
    cmd: list[str],
    interval_seconds: int,
    log_path: Path,
) -> dict[str, Any]:
    return {
        "Label": LABEL,
        "ProgramArguments": cmd,
        "RunAtLoad": True,
        "StartInterval": interval_seconds,
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
    }


def _is_our_plist(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = plistlib.loads(path.read_bytes())
    except Exception:
        return False
    return (
        isinstance(data, dict)
        and data.get("Label") == LABEL
        and isinstance(data.get("ProgramArguments"), list)
        and "report-health" in data["ProgramArguments"]
    )


def _systemd_escape(arg: str) -> str:
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'


def reporter_systemd_units(*, cmd: list[str], interval_seconds: int) -> tuple[str, str]:
    exec_start = " ".join(_systemd_escape(a) for a in cmd)
    service = (
        f"{UNIT_MARK}\n[Unit]\nDescription=Dark Arbor Tool Guard health reporter\n\n"
        f"[Service]\nType=oneshot\nExecStart={exec_start}\n"
    )
    timer = (
        f"{UNIT_MARK}\n[Unit]\nDescription=Periodic Dark Arbor Tool Guard health report\n\n"
        f"[Timer]\nOnBootSec=60s\nOnUnitActiveSec={interval_seconds}s\n\n"
        "[Install]\nWantedBy=timers.target\n"
    )
    return service, timer


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(runner: Callable[..., Any], *args: str) -> Any:
    return runner(["launchctl", *args], capture_output=True, text=True)


_LAUNCHCTL_ABSENT_CODES = frozenset({3, 113})  # ESRCH / launchctl "Could not find service"


def _launchctl_state(runner: Callable[..., Any]) -> str:
    """Return 'loaded', 'absent', or 'error' so scheduler errors never look like confirmed absence."""
    r = _launchctl(runner, "print", f"{_domain()}/{LABEL}")
    if r.returncode == 0:
        return "loaded"
    stderr = (r.stderr or "").lower()
    if r.returncode in _LAUNCHCTL_ABSENT_CODES or "could not find service" in stderr:
        return "absent"
    return "error"


def _bootout(runner: Callable[..., Any], sleep: Callable[[float], None]) -> bool:
    r = _launchctl(runner, "bootout", f"{_domain()}/{LABEL}")
    stderr = (r.stderr or "").lower()
    if r.returncode not in (0, *_LAUNCHCTL_ABSENT_CODES) and "could not find service" not in stderr:
        return False
    for _ in range(20):
        state = _launchctl_state(runner)
        if state == "absent":
            return True
        if state == "error":
            return False
        sleep(0.25)
    return _launchctl_state(runner) == "absent"


def _systemctl(runner: Callable[..., Any], *args: str) -> Any:
    return runner(["systemctl", "--user", *args], capture_output=True, text=True)


def _has_user_systemd(runner: Callable[..., Any]) -> bool:
    return bool(shutil.which("systemctl")) and _systemctl(runner, "show-environment").returncode == 0


def _is_our_unit(path: Path) -> bool:
    return path.is_file() and path.read_text(encoding="utf-8", errors="ignore").startswith(UNIT_MARK)


def install_health_reporter(
    *,
    url: str,
    machine_id: str | None = None,
    factory: str | None = None,
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    token_file: Path | None = None,
    cli_exe: str | None = None,
    home: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Install a per-user periodic counts-only health reporter (macOS launchd or Linux systemd timer)."""
    env = os.environ if environ is None else environ
    valid_url = validate_report_url(url)
    mid = sanitize_machine_id(machine_id)
    fac = validate_factory_name(factory if factory is not None else env.get("DARK_ARBOR_HEALTH_FACTORY"))
    resolved_token_file = token_file
    if resolved_token_file is None:
        env_tf = (env.get("DARK_ARBOR_HEALTH_TOKEN_FILE") or "").strip()
        if env_tf:
            resolved_token_file = Path(env_tf).expanduser()
    if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, int) or not (MIN_INTERVAL_SECONDS <= interval_seconds <= MAX_INTERVAL_SECONDS):
        raise ValueError(f"interval must be between {MIN_INTERVAL_SECONDS} and {MAX_INTERVAL_SECONDS} seconds")
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or not (MIN_TTL_SECONDS <= ttl_seconds <= MAX_TTL_SECONDS):
        raise ValueError(f"ttl must be between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS} seconds")
    if ttl_seconds < interval_seconds * 2:
        raise ValueError("ttl_seconds must be at least 2x interval_seconds to avoid false silence alerts")

    root = home or Path.home()
    token_warning = ""
    effective_token_path = resolved_token_file or default_token_file(root)
    if not (effective_token_path.exists() or effective_token_path.is_symlink()):
        if (env.get("DARK_ARBOR_HEALTH_TOKEN") or "").strip():
            token_warning = (
                f"DARK_ARBOR_HEALTH_TOKEN is only set in your shell environment and will not be available to the "
                f"scheduled agent; write it to {effective_token_path} (chmod 600)."
            )
        else:
            token_warning = f"health token file {effective_token_path} does not exist yet (chmod 600)."

    cmd = _report_command(
        url=valid_url,
        machine_id=mid,
        ttl_seconds=ttl_seconds,
        token_file=resolved_token_file,
        factory=fac,
        cli_exe=cli_exe,
    )

    if platform == "darwin":
        plist_path = _plist_path(root)
        prev_bytes = plist_path.read_bytes() if plist_path.is_file() else None
        if prev_bytes is not None and not _is_our_plist(plist_path):
            raise RuntimeError(f"{plist_path} was not created by dark-arbor-tool-guard; move it, then retry")
        log_path = root / ".cache" / "dark-arbor" / "health-report.log"
        plist = reporter_plist(cmd=cmd, interval_seconds=interval_seconds, log_path=log_path)
        res: dict[str, Any] = {
            "installed": True,
            "platform": "darwin",
            "machine_id": mid,
            "url": valid_url,
            "interval_seconds": interval_seconds,
            "ttl_seconds": ttl_seconds,
            "plist": str(plist_path),
            "log": str(log_path),
            "dry_run": dry_run,
        }
        if token_warning:
            res["warning"] = token_warning
        if dry_run:
            return res
        log_path.parent.mkdir(parents=True, exist_ok=True)
        prior_state = _launchctl_state(runner)
        if prior_state == "error":
            raise RuntimeError(f"could not determine launchd state for {LABEL}; nothing was changed")
        was_loaded = prior_state == "loaded"
        try:
            _atomic_write_bytes(plist_path, plistlib.dumps(plist))
            if not _bootout(runner, sleep):
                raise RuntimeError(f"could not unload existing {LABEL} before updating")
            last_rc = 1
            last_err = ""
            for attempt in range(5):
                r = _launchctl(runner, "bootstrap", _domain(), str(plist_path))
                last_rc = r.returncode
                last_err = (r.stderr or "").strip()
                if last_rc == 0:
                    return res
                if last_rc not in _RETRYABLE_BOOTSTRAP:
                    break
                sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"launchctl bootstrap failed ({last_rc}): {last_err}")
        except Exception as exc:
            rb_errs: list[str] = []
            try:
                if prev_bytes is None:
                    plist_path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(plist_path, prev_bytes)
                    if was_loaded:
                        rb = _launchctl(runner, "bootstrap", _domain(), str(plist_path))
                        if rb.returncode != 0:
                            rb_errs.append(f"re-bootstrap failed ({rb.returncode}): {(rb.stderr or '').strip()}")
            except Exception as rb_exc:
                rb_errs.append(str(rb_exc))
            if rb_errs:
                raise RuntimeError(f"{exc}; rollback incomplete: {'; '.join(rb_errs)}") from None
            raise

    if platform == "linux" and _has_user_systemd(runner):
        srv_path = _service_path(root)
        tmr_path = _timer_path(root)
        prev_srv = srv_path.read_bytes() if srv_path.is_file() else None
        prev_tmr = tmr_path.read_bytes() if tmr_path.is_file() else None
        if prev_srv is not None and not _is_our_unit(srv_path):
            raise RuntimeError(f"{srv_path} was not created by dark-arbor-tool-guard; move it, then retry")
        if prev_tmr is not None and not _is_our_unit(tmr_path):
            raise RuntimeError(f"{tmr_path} was not created by dark-arbor-tool-guard; move it, then retry")
        service_txt, timer_txt = reporter_systemd_units(cmd=cmd, interval_seconds=interval_seconds)
        res = {
            "installed": True,
            "platform": "linux",
            "machine_id": mid,
            "url": valid_url,
            "interval_seconds": interval_seconds,
            "ttl_seconds": ttl_seconds,
            "service": str(srv_path),
            "timer": str(tmr_path),
            "dry_run": dry_run,
        }
        if token_warning:
            res["warning"] = token_warning
        if dry_run:
            return res
        en_res = _systemctl(runner, "is-enabled", TIMER_UNIT)
        en_out = (en_res.stdout or "").strip().lower()
        en_err = (en_res.stderr or "").strip().lower()
        if en_res.returncode == 0 and en_out in ("enabled", "enabled-runtime", "static", "indirect", "generated"):
            was_enabled = True
        elif en_out in ("disabled", "masked", "not-found") or (
            "unit file" in en_err and ("does not exist" in en_err or "not found" in en_err)
        ):
            was_enabled = False
        else:
            raise RuntimeError(f"could not determine systemd enablement for {TIMER_UNIT}; nothing was changed")

        ac_res = _systemctl(runner, "is-active", TIMER_UNIT)
        ac_out = (ac_res.stdout or "").strip().lower()
        if ac_res.returncode == 0 and ac_out in ("active", "activating", "reloading"):
            was_active = True
        elif ac_out in ("inactive", "deactivating", "failed"):
            was_active = False
        else:
            raise RuntimeError(f"could not determine systemd active state for {TIMER_UNIT}; nothing was changed")

        try:
            _atomic_write_bytes(srv_path, service_txt.encode("utf-8"))
            _atomic_write_bytes(tmr_path, timer_txt.encode("utf-8"))
            for args in (("daemon-reload",), ("enable", "--now", TIMER_UNIT)):
                r = _systemctl(runner, *args)
                if r.returncode != 0:
                    raise RuntimeError(f"systemctl --user {' '.join(args)} failed: {(r.stderr or '').strip()}")
            return res
        except Exception as exc:
            rb_errs = []
            try:
                if not was_enabled:
                    r_dis = _systemctl(runner, "disable", TIMER_UNIT)
                    if r_dis.returncode != 0:
                        rb_errs.append(f"disable failed: {(r_dis.stderr or '').strip()}")
                if not was_active:
                    r_stp = _systemctl(runner, "stop", TIMER_UNIT)
                    if r_stp.returncode != 0:
                        rb_errs.append(f"stop failed: {(r_stp.stderr or '').strip()}")
                if prev_srv is None:
                    srv_path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(srv_path, prev_srv)
                if prev_tmr is None:
                    tmr_path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(tmr_path, prev_tmr)
                r_rel = _systemctl(runner, "daemon-reload")
                if r_rel.returncode != 0:
                    rb_errs.append(f"daemon-reload failed: {(r_rel.stderr or '').strip()}")
                if was_enabled:
                    r_en = _systemctl(runner, "enable", TIMER_UNIT)
                    if r_en.returncode != 0:
                        rb_errs.append(f"re-enable failed: {(r_en.stderr or '').strip()}")
                if was_active:
                    r_st = _systemctl(runner, "start", TIMER_UNIT)
                    if r_st.returncode != 0:
                        rb_errs.append(f"restart failed: {(r_st.stderr or '').strip()}")
            except Exception as rb_exc:
                rb_errs.append(str(rb_exc))
            if rb_errs:
                raise RuntimeError(f"{exc}; rollback incomplete: {'; '.join(rb_errs)}") from None
            raise

    out: dict[str, Any] = {
        "installed": False,
        "platform": platform,
        "machine_id": mid,
        "url": valid_url,
        "reason": "periodic agent install needs macOS (launchd) or Linux with user systemd",
        "hint": " ".join(shlex.quote(a) for a in cmd),
        "dry_run": dry_run,
    }
    if token_warning:
        out["warning"] = token_warning
    return out


def uninstall_health_reporter(
    *,
    home: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    root = home or Path.home()
    if platform == "darwin":
        plist_path = _plist_path(root)
        if plist_path.is_file() and not _is_our_plist(plist_path):
            raise RuntimeError(f"{plist_path} was not created by dark-arbor-tool-guard; nothing was removed")
        existed = plist_path.is_file()
        if not dry_run:
            if not _bootout(runner, sleep):
                raise RuntimeError(f"could not unload {LABEL} from launchd; nothing was removed")
            plist_path.unlink(missing_ok=True)
        return {"removed": existed, "plist": str(plist_path), "dry_run": dry_run}
    if platform == "linux":
        srv_path = _service_path(root)
        tmr_path = _timer_path(root)
        if (srv_path.is_file() and not _is_our_unit(srv_path)) or (tmr_path.is_file() and not _is_our_unit(tmr_path)):
            raise RuntimeError("systemd unit was not created by dark-arbor-tool-guard; nothing was removed")
        existed = _is_our_unit(srv_path) or _is_our_unit(tmr_path)
        if existed and not dry_run:
            if not _has_user_systemd(runner):
                raise RuntimeError(f"user systemd is unavailable; could not verify {TIMER_UNIT} is stopped (units kept)")
            r = _systemctl(runner, "disable", "--now", TIMER_UNIT)
            if r.returncode != 0:
                raise RuntimeError(f"could not stop {TIMER_UNIT}: {(r.stderr or '').strip()}")
            tmr_path.unlink(missing_ok=True)
            srv_path.unlink(missing_ok=True)
            r = _systemctl(runner, "daemon-reload")
            if r.returncode != 0:
                raise RuntimeError(f"removed units, but systemd did not reload: {(r.stderr or '').strip()}")
        return {"removed": existed, "timer": str(tmr_path), "service": str(srv_path), "dry_run": dry_run}
    return {"removed": False, "platform": platform, "dry_run": dry_run}


def health_reporter_installed(home: Path | None = None) -> bool:
    root = home or Path.home()
    return _is_our_plist(_plist_path(root)) or _is_our_unit(_timer_path(root))

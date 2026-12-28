"""Counts-only machine health reporter and periodic scheduler for Dark Arbor Tool Guard.

Payload validation, token loading, and HTTPS POST transport live in `health_payload.py`
(re-exported here for callers). This module owns the per-user periodic reporter
installation and rollback for macOS launchd and Linux systemd user timers.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from dark_arbor_tool_guard.health_payload import (
    _ALLOWED_BACKENDS,
    _ALLOWED_HARNESSES,
    _ALLOWED_MODES,
    _BARE_TOKEN_RE,
    _DNS_LABEL_RE,
    _ENV_KEY_RE,
    _FACTORY_RE,
    _LOOPBACK_HOSTS,
    _MACHINE_ID_RE,
    _MAX_RESPONSE_BYTES,
    _MAX_TOKEN_FILE_BYTES,
    _TOKEN_ENV_KEYS,
    _TOKEN_VALUE_RE,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TTL_SECONDS,
    HTTP_ERROR_LABEL_RE,
    KNOWN_ERROR_LABELS,
    MAX_INTERVAL_SECONDS,
    MAX_TTL_SECONDS,
    MIN_INTERVAL_SECONDS,
    MIN_TTL_SECONDS,
    _NoRedirectHandler,
    _build_opener_for_url,
    _is_valid_host,
    _iso_utc,
    _nonneg_int,
    _normalize_harnesses,
    _normalize_window_errors,
    _parse_iso_utc,
    _parse_token_text,
    _read_token_file,
    _sanitize_outgoing_payload,
    _unquote_env_value,
    build_health_payload,
    default_token_file,
    is_allowed_error_label,
    load_health_token,
    sanitize_machine_id,
    send_health_report,
    validate_factory_name,
    validate_report_url,
)

LABEL = "com.trelis.dark-arbor.health-report"
SERVICE_UNIT = "dark-arbor-tool-guard-health.service"
TIMER_UNIT = "dark-arbor-tool-guard-health.timer"
UNIT_MARK = "# Managed by dark-arbor-tool-guard"

_RETRYABLE_BOOTSTRAP = {5, 37}
_LAUNCHCTL_ABSENT_CODES = frozenset({3, 113})  # ESRCH / launchctl "Could not find service"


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

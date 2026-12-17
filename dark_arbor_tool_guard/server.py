"""Keep the local guard model server alive (macOS launchd) and check whether it is live.

The local/cascade backends need `llama-server` on 127.0.0.1:18421. Run by hand, it dies with
its terminal or on reboot and the guard silently stops checking. `install_server` registers it
as a per-user LaunchAgent with RunAtLoad + KeepAlive, so it starts at login and restarts on crash.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

LABEL = "com.trelis.dark-arbor.guard-server"
DEFAULT_PORT = 18421
DEFAULT_CTX_SIZE = 8192
DEFAULT_LOCAL_URL = f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions"
_RETRYABLE_BOOTSTRAP = {5, 37}  # I/O error / operation in progress: launchd still tearing down the old copy


def local_url() -> str:
    return os.environ.get("DARK_ARBOR_LOCAL_URL", DEFAULT_LOCAL_URL)


def server_address(url: str) -> str:
    return urlsplit(url).netloc or url


def server_state(url: str, *, timeout_s: float = 1.0) -> str:
    """'live', 'starting' (llama-server answers /health with 503 while loading) or 'down'. Never raises."""
    parts = urlsplit(url)
    try:
        with urllib.request.urlopen(f"{parts.scheme}://{parts.netloc}/health", timeout=timeout_s) as resp:
            return "live" if resp.status == 200 else "down"
    except urllib.error.HTTPError as exc:
        return "starting" if exc.code == 503 else "down"
    except Exception:  # best-effort probe: refused, timeout, non-HTTP listener, malformed URL
        return "down"


def server_is_live(url: str, *, timeout_s: float = 1.0) -> bool:
    return server_state(url, timeout_s=timeout_s) == "live"


def _plist_path(home: Path) -> Path:
    return home / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def server_plist(
    model: Path,
    *,
    llama_server: str,
    port: int,
    log_path: Path,
    ctx_size: int = DEFAULT_CTX_SIZE,
) -> dict[str, Any]:
    if ctx_size <= 0:
        raise ValueError(f"ctx_size must be positive, got {ctx_size}")
    return {
        "Label": LABEL,
        # launchd has a minimal PATH, so every path must be absolute.
        "ProgramArguments": [
            llama_server, "-m", str(model.resolve()),
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx_size), "--cache-reuse", "256", "--jinja",
        ],
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,  # back off between crash restarts
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(runner: Callable[..., Any], *args: str) -> Any:
    return runner(["launchctl", *args], capture_output=True, text=True)


def _loaded(runner: Callable[..., Any]) -> bool:
    return _launchctl(runner, "print", f"{_domain()}/{LABEL}").returncode == 0


def _bootout(runner: Callable[..., Any], sleep: Callable[[float], None]) -> None:
    """Unload the agent and wait (up to ~5s) until launchd has really let go of it."""
    _launchctl(runner, "bootout", f"{_domain()}/{LABEL}")
    for _ in range(20):
        if not _loaded(runner):
            return
        sleep(0.25)


def preflight(model: Path, llama_server: str | None = None) -> str:
    """Check the model and llama-server exist before changing anything; return llama-server's path."""
    if not Path(model).is_file():
        raise FileNotFoundError(f"guard model not found: {model}")
    exe = llama_server or shutil.which("llama-server")
    if not exe:
        raise FileNotFoundError("llama-server not on PATH (install with: brew install llama.cpp)")
    return exe


def install_server(
    model: Path,
    *,
    home: Path | None = None,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    llama_server: str | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if not Path(model).is_file():  # a bad path is an error on every platform
        raise FileNotFoundError(f"guard model not found: {model}")
    if ctx_size <= 0:
        raise ValueError(f"ctx_size must be positive, got {ctx_size}")
    if platform != "darwin":
        return {"installed": False, "reason": "launchd supervision is macOS-only; run llama-server under your own supervisor"}
    exe = preflight(model, llama_server)
    root = home or Path.home()
    plist_path = _plist_path(root)
    log_path = root / ".cache" / "dark-arbor" / "llama-server.log"
    plist = server_plist(Path(model), llama_server=exe, port=port, log_path=log_path, ctx_size=ctx_size)
    res: dict[str, Any] = {
        "installed": True,
        "plist": str(plist_path),
        "log": str(log_path),
        "port": port,
        "ctx_size": ctx_size,
        "dry_run": dry_run,
    }
    if not _loaded(runner) and server_state(f"http://127.0.0.1:{port}/") != "down":
        res["warning"] = (f"something is already serving 127.0.0.1:{port} (a hand-started llama-server?). "
                          "Stop it, or the launchd copy cannot bind and will keep restarting.")
    if dry_run:
        return res
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_bytes(plistlib.dumps(plist))
    _bootout(runner, sleep)
    for attempt in range(5):
        r = _launchctl(runner, "bootstrap", _domain(), str(plist_path))
        if r.returncode == 0:
            return res
        if r.returncode not in _RETRYABLE_BOOTSTRAP:
            break
        sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"launchctl bootstrap failed ({r.returncode}): {(r.stderr or '').strip()}. "
                       f"Plist written to {plist_path}; it will load at next login, or retry `guard.cli server install`.")


def uninstall_server(
    *,
    home: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    plist_path = _plist_path(home or Path.home())
    if platform != "darwin":
        return {"removed": False, "plist": str(plist_path)}
    existed = plist_path.is_file()
    if not dry_run:
        _bootout(runner, sleep)  # also unloads an agent whose plist was deleted by hand
        plist_path.unlink(missing_ok=True)
    return {"removed": existed, "plist": str(plist_path), "dry_run": dry_run}


def server_agent_installed(home: Path | None = None) -> bool:
    return _plist_path(home or Path.home()).is_file()

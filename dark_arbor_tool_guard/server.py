"""Keep the local guard model server alive (macOS launchd, Linux systemd) and check whether it is live.

The local/cascade backends need `llama-server` on 127.0.0.1:18421. Run by hand, it dies with
its terminal or on reboot and the guard silently stops checking. `install_server` registers it
as a per-user service that starts at login and restarts on crash.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from dark_arbor_tool_guard import __version__
from dark_arbor_tool_guard.hosted_key import is_valid_http_url

LABEL = "com.trelis.dark-arbor.guard-server"
UNIT = "dark-arbor-tool-guard.service"
UNIT_MARK = "# Managed by dark-arbor-tool-guard"
MEMORY_MAX = "1800M"
CACHE_RAM_MIB = 64
CTX_CHECKPOINTS = 4
DEFAULT_PORT = 18421
DEFAULT_CTX_SIZE = 8192
DEFAULT_LOCAL_URL = f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions"
DEFAULT_HF_REPO = "Trelis/dark-arbor-tool-guard-0.8b"
DEFAULT_GGUF_FILENAME = "dark-arbor-tool-guard-0.8b.Q4_K_M.gguf"
DEFAULT_GGUF_URL = f"https://huggingface.co/{DEFAULT_HF_REPO}/resolve/main/{DEFAULT_GGUF_FILENAME}"
_RETRYABLE_BOOTSTRAP = {5, 37}  # I/O error / operation in progress: launchd still tearing down the old copy


def default_model_path(home: Path | None = None) -> Path:
    """Default local cache path for the auto-downloaded 0.8B Q4_K_M GGUF."""
    env_state = os.environ.get("DARK_ARBOR_STATE_DIR")
    base = Path(env_state) if env_state else (home or Path.home()) / ".cache" / "dark-arbor"
    return base / "models" / DEFAULT_GGUF_FILENAME


def ensure_local_model(
    model: Path | None = None,
    *,
    home: Path | None = None,
    dry_run: bool = False,
    url: str = DEFAULT_GGUF_URL,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[Path, bool]:
    """Return (model_path, downloaded_or_would_download).

    When ``model`` is explicitly provided, returns it untouched. When omitted, reuses
    ``~/.cache/dark-arbor/models/dark-arbor-tool-guard-0.8b.Q4_K_M.gguf`` or streams it
    from Hugging Face using pure Python stdlib.
    """
    if model is not None:
        return Path(model), False
    dest = default_model_path(home)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest, False
    if dry_run:
        return dest, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    headers = {"User-Agent": f"dark-arbor-tool-guard/{__version__}"}
    req = urllib.request.Request(url, headers=headers)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        # Never forward HF_TOKEN across cross-origin CDN/LFS redirects.
        req.add_unredirected_header("Authorization", f"Bearer {hf_token}")
    print(f"Downloading {DEFAULT_GGUF_FILENAME} from {DEFAULT_HF_REPO} -> {dest} ...", file=sys.stderr, flush=True)
    try:
        with opener(req, timeout=120) as resp, tmp.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0) if getattr(resp, "headers", None) else 0
            written = 0
            last_mb = -1
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                mb = written // (1024 * 1024)
                if mb >= last_mb + 25:
                    last_mb = mb
                    if total:
                        print(f"  {mb} / {total // (1024 * 1024)} MiB", file=sys.stderr, flush=True)
                    else:
                        print(f"  {mb} MiB", file=sys.stderr, flush=True)
        if written == 0:
            raise RuntimeError(f"downloaded empty file from {url}")
        os.replace(tmp, dest)
        print(f"Saved {dest} ({written / (1024 * 1024):.1f} MiB).", file=sys.stderr, flush=True)
        return dest, True
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"failed to download {DEFAULT_GGUF_FILENAME} from {url}: {exc}") from exc


def local_url() -> str:
    return os.environ.get("DARK_ARBOR_LOCAL_URL", DEFAULT_LOCAL_URL)


def server_address(url: str) -> str:
    """Host (and port, if any) without userinfo credentials. Never raises on malformed URLs."""
    if not is_valid_http_url(url):
        return "<invalid-url>"
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port
    if ":" in host:
        host = f"[{host}]"
    return f"{host}:{port}" if port is not None else host


def server_state(url: str, *, timeout_s: float = 1.0) -> str:
    """'live', 'starting' (llama-server answers /health with 503 while loading) or 'down'. Never raises."""
    if not is_valid_http_url(url):
        return "down"
    try:
        parts = urlsplit(url)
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


def server_args(model: Path, *, llama_server: str, port: int, ctx_size: int = DEFAULT_CTX_SIZE) -> list[str]:
    return [
        llama_server, "-m", str(model.resolve()),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(ctx_size), "-np", "1", "--jinja",
        # Cap llama-server's prompt cache (default is 8192 MiB, which hit 4.4 GB and OOM'd an 8 GB
        # box on 2026-12-19) while keeping enough budget + checkpoints to reuse the shared system
        # prompt across bursts (~30% faster burst prefill at ~55 MiB extra RSS).
        "--cache-ram", str(CACHE_RAM_MIB), "--ctx-checkpoints", str(CTX_CHECKPOINTS),
    ]


def _unit_path(home: Path) -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "")
    base = Path(xdg) if os.path.isabs(xdg) and home == Path.home() else home / ".config"
    return base / "systemd" / "user" / UNIT


def server_unit(model: Path, *, llama_server: str, port: int, ctx_size: int = DEFAULT_CTX_SIZE) -> str:
    if any(not c.isprintable() for a in (str(model.resolve()), llama_server) for c in a):
        raise RuntimeError("the model and llama-server paths must not contain control characters")
    quoted = ['"' + a.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'
              for a in server_args(model, llama_server=llama_server, port=port, ctx_size=ctx_size)]
    return (
        f"{UNIT_MARK}\n[Unit]\nDescription=Dark Arbor Tool Guard model server\n\n"
        f"[Service]\nExecStart={' '.join(quoted)}\nRestart=always\nRestartSec=10\n"
        f"MemoryMax={MEMORY_MAX}\nMemorySwapMax=0\nCPUWeight=50\nNice=5\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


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
        "ProgramArguments": server_args(model, llama_server=llama_server, port=port, ctx_size=ctx_size),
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


def preflight(model: Path, llama_server: str | None = None, *, require_model_file: bool = True) -> str:
    """Check the model and llama-server exist before changing anything; return llama-server's path."""
    if require_model_file and not Path(model).is_file():
        raise FileNotFoundError(f"guard model not found: {model}")
    exe = llama_server or shutil.which("llama-server")
    if not exe:
        raise FileNotFoundError("llama-server not on PATH (install with: brew install llama.cpp)")
    return os.path.abspath(exe)  # launchd and systemd need an absolute path


def install_server(
    model: Path | None = None,
    *,
    home: Path | None = None,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    llama_server: str | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    if ctx_size <= 0:
        raise ValueError(f"ctx_size must be positive, got {ctx_size}")
    resolved_model, dl_flag = ensure_local_model(model, home=home, dry_run=dry_run, opener=opener)
    would_download = dry_run and dl_flag
    if not would_download and not resolved_model.is_file():  # a bad explicit path is an error on every platform
        raise FileNotFoundError(f"guard model not found: {resolved_model}")
    exe_linux = llama_server or shutil.which("llama-server")
    if platform == "linux" and exe_linux and _has_user_systemd(runner):
        unit = _install_unit(resolved_model, exe=os.path.abspath(exe_linux), port=port, ctx_size=ctx_size, home=home or Path.home(),
                             runner=runner, dry_run=dry_run)
        extra = {"would_download": True, "download_url": DEFAULT_GGUF_URL} if would_download else {"downloaded": True} if dl_flag else {}
        return {**unit, "model": str(resolved_model), "ctx_size": ctx_size, **extra}
    if platform != "darwin":
        manual = server_args(resolved_model, llama_server="llama-server", port=port, ctx_size=ctx_size)
        out: dict[str, Any] = {
            "installed": False,
            "model": str(resolved_model),
            "reason": "the server was not started: that needs macOS, or Linux with systemd and llama-server on PATH",
            "hint": " ".join(shlex.quote(a) for a in manual),
        }
        if would_download:
            out["would_download"] = True
            out["download_url"] = DEFAULT_GGUF_URL
        elif dl_flag:
            out["downloaded"] = True
        return out
    exe = preflight(resolved_model, llama_server, require_model_file=not would_download)
    root = home or Path.home()
    plist_path = _plist_path(root)
    log_path = root / ".cache" / "dark-arbor" / "llama-server.log"
    plist = server_plist(resolved_model, llama_server=exe, port=port, log_path=log_path, ctx_size=ctx_size)
    res: dict[str, Any] = {
        "installed": True,
        "model": str(resolved_model),
        "plist": str(plist_path),
        "log": str(log_path),
        "port": port,
        "ctx_size": ctx_size,
        "dry_run": dry_run,
    }
    if would_download:
        res["would_download"] = True
        res["download_url"] = DEFAULT_GGUF_URL
    elif dl_flag:
        res["downloaded"] = True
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
                       f"Plist written to {plist_path}; it will load at next login, or retry `dark-arbor-tool-guard server install`.")


def _systemctl(runner: Callable[..., Any], *args: str) -> Any:
    return runner(["systemctl", "--user", *args], capture_output=True, text=True)


def _has_user_systemd(runner: Callable[..., Any]) -> bool:
    """False in containers and WSL set-ups that ship systemctl without a running user manager."""
    return bool(shutil.which("systemctl")) and _systemctl(runner, "show-environment").returncode == 0


def _foreign_unit(runner: Callable[..., Any], path: Path) -> str:
    """Where systemd loaded our unit name from, if that is not our own file."""
    loaded_from = (_systemctl(runner, "show", UNIT, "-p", "FragmentPath", "--value").stdout or "").strip()
    return loaded_from if loaded_from and Path(loaded_from) != path else ""


def _is_our_unit(path: Path) -> bool:
    return path.is_file() and path.read_text(encoding="utf-8").startswith(UNIT_MARK)


def _port_taken(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _install_unit(model: Path, *, exe: str, port: int, ctx_size: int, home: Path, runner: Callable[..., Any], dry_run: bool) -> dict[str, Any]:
    path = _unit_path(home)
    previous = path.read_text(encoding="utf-8") if path.is_file() else None
    if previous is not None and not previous.startswith(UNIT_MARK):
        raise RuntimeError(f"{path} was not created by this installer; move it, then retry")
    text = server_unit(model, llama_server=exe, port=port, ctx_size=ctx_size)
    res: dict[str, Any] = {"installed": True, "unit": str(path), "port": port, "dry_run": dry_run}
    if foreign := _foreign_unit(runner, path):
        raise RuntimeError(f"{UNIT} already exists at {foreign}; remove it, then retry")
    was_active = _systemctl(runner, "is-active", "--quiet", UNIT).returncode == 0
    was_enabled = _systemctl(runner, "is-enabled", "--quiet", UNIT).returncode == 0
    ours_on_port = was_active and f'"--port" "{port}"' in (previous or "")
    if not ours_on_port and server_is_live(f"http://127.0.0.1:{port}/"):
        return {"installed": False, "reason": f"another model server already answers on 127.0.0.1:{port}, so the guard will use it. "
                "To run the supervised one instead, stop it and install again."}
    if not ours_on_port and _port_taken(port):
        raise RuntimeError(f"something else is already serving 127.0.0.1:{port}; stop it first, then retry")
    if dry_run:
        return res
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    for args in (("daemon-reload",), ("enable", UNIT), ("restart", UNIT)):
        r = _systemctl(runner, *args)
        if r.returncode != 0:
            if not was_enabled:
                _systemctl(runner, "disable", UNIT)
            if not was_active:
                _systemctl(runner, "stop", UNIT)
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(previous, encoding="utf-8")
            _systemctl(runner, "daemon-reload")
            if was_active:
                _systemctl(runner, "restart", UNIT)
            raise RuntimeError(f"systemctl --user {' '.join(args)} failed: {(r.stderr or '').strip()}")
    return res


def uninstall_server(
    *,
    home: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    platform: str = sys.platform,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    plist_path = _plist_path(home or Path.home())
    if platform == "linux":
        unit = _unit_path(home or Path.home())
        existed = _is_our_unit(unit)
        if existed and not dry_run:
            if foreign := _foreign_unit(runner, unit):
                raise RuntimeError(f"systemd uses {foreign} for {UNIT}, not {unit}; nothing was stopped")
            r = _systemctl(runner, "disable", "--now", UNIT)
            if r.returncode != 0:
                raise RuntimeError(f"could not stop {UNIT}: {(r.stderr or '').strip()}")
            unit.unlink()
            r = _systemctl(runner, "daemon-reload")
            if r.returncode != 0:
                raise RuntimeError(f"stopped and removed {UNIT}, but systemd did not reload: {(r.stderr or '').strip()}")
        return {"removed": existed, "unit": str(unit), "dry_run": dry_run}
    if platform != "darwin":
        return {"removed": False, "plist": str(plist_path)}
    existed = plist_path.is_file()
    if not dry_run:
        _bootout(runner, sleep)  # also unloads an agent whose plist was deleted by hand
        plist_path.unlink(missing_ok=True)
    return {"removed": existed, "plist": str(plist_path), "dry_run": dry_run}


def server_agent_installed(home: Path | None = None) -> bool:
    root = home or Path.home()
    return _plist_path(root).is_file() or _is_our_unit(_unit_path(root))

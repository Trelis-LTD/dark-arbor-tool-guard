"""Harness-specific hook responses, session banners, offline notices, and config snippets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from dark_arbor_tool_guard.clock_provenance import current_harness_utc_now, harness_clock_env_enabled
from dark_arbor_tool_guard.hook_runtime import (
    BACKGROUND_HOOK_TIMEOUT_S,
    BACKGROUND_HOSTED_RETRY_S,
    BACKGROUND_LOCAL_TIMEOUT_S,
    HOOK_TIMEOUT_S,
    READONLY_TOOLS,
    _extract_tool_call,
    _live_glob_action,
    _session_id,
    _session_inputs,
    _state_path,
    _write_json_atomic,
)
from dark_arbor_tool_guard.hosted_key import configured_api_url, is_valid_http_url, key_advice
from dark_arbor_tool_guard.server import server_address, server_state

# Harnesses run hooks in the agent's project folder. Start without that folder on the import path (`-m` puts
# it first) and with Python's environment variables and all site packages ignored (-I -S), so a project that holds
# its own `dark_arbor_tool_guard` or `json` cannot run in place of the guard. The first argument is the folder
# this copy is installed in; it needs nothing else outside the standard library.
_START = ("import sys; sys.path[:] = [*filter(None, sys.path), sys.argv.pop(1)]; "
          "from dark_arbor_tool_guard.hook import main; sys.exit(main())")

ANTIGRAVITY_HOOK_NAME = "dark-arbor-tool-guard"
FAIL_CLOSED_HARNESSES = frozenset({"claude"})


def _cannot_ask(harness: str) -> bool:
    """Codex PreToolUse and legacy Gemini BeforeTool have no "ask": an escalation can only be a block."""
    return harness in ("codex", "gemini")


def _seconds(text: str) -> float:
    value = float(text)
    if not 0 < value <= 600:  # also refuses nan and inf
        raise argparse.ArgumentTypeError("must be more than 0 and at most 600 seconds")
    return value


def _retry_seconds(text: str) -> float:
    value = float(text)
    if not 0 <= value <= BACKGROUND_HOSTED_RETRY_S:  # also refuses nan and inf
        raise argparse.ArgumentTypeError(f"must be between 0 and {BACKGROUND_HOSTED_RETRY_S:g} seconds")
    return value


def _slow_message(where: str, mode: str, *, checked_by: str, can_ask: bool) -> str:
    if mode == "enforce":
        effect = "this call will ask for confirmation" if can_ask else "this call will be BLOCKED"
    else:
        effect = f"only the {checked_by} checked this call" if checked_by else "this call was NOT checked"
    return (f"⚠ Dark Arbor guard: no answer in time from {where}, so {effect}. It may be busy; later calls "
            "are still tried.")


def _local_down_message(where: str) -> str:
    return (f"⚠ Dark Arbor guard: local model not responding at {where}. "
            "The hosted model is still checking. Run `dark-arbor-tool-guard status`.")


def _offline_message(where: str, mode: str, *, escalation_only: bool = False, harness: str = "claude") -> str:
    on_escalate = "will be BLOCKED" if _cannot_ask(harness) else "will ask for confirmation"
    if escalation_only:
        fallback = "are logged as escalate" if mode == "shadow" else on_escalate
        return (f"⚠ Dark Arbor guard: escalation API not responding at {where}. "
                f"The local 0.8B is still checking; uncertain calls {fallback}.")
    if mode == "shadow":
        effect = "tool calls are NOT being checked"
    elif _cannot_ask(harness):
        effect = "every tool call will be BLOCKED (switch the guard to logging-only mode, `--mode shadow`, to keep working)"
    else:
        effect = "every tool call will ask for confirmation"
    return (f"⚠ Dark Arbor guard OFFLINE: guard server not responding at {where}, so {effect}. "
            "Run `dark-arbor-tool-guard status`.")


def _endpoint_key(url: str) -> str:
    """Opaque digest of an endpoint URL so distinct paths never collide and credentials are never stored."""
    return hashlib.sha256(url.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


def _offline_notice(session_id: str, *, mode: str, failed: str | None, reached: list[str], escalation_only: bool,
                    harness: str = "claude", slow: bool = False) -> str | None:
    """Warn once per outage per session and endpoint; a success from that same endpoint re-arms it.

    Slow answers come and go on a busy machine, so they warn once per session and are not re-armed.
    """
    changed = False
    try:
        sf: Path | None = _state_path() / "offline_warned.json"
        if sf.is_file():
            raw_warned = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(raw_warned, dict) and raw_warned.get("v") == 2 and isinstance(raw_warned.get("entries"), dict):
                warned: dict[str, Any] = dict(raw_warned["entries"])
            else:
                # Discard unversioned legacy state (which stored raw URLs that could hold credentials).
                warned, changed = {}, True
        else:
            warned = {}
    except (OSError, ValueError):
        sf, warned = None, {}  # unusable state: warn on every failure rather than crash the hook
    for url in reached:
        changed |= warned.pop(f"{session_id}|{_endpoint_key(url)}", None) is not None
    msg = None
    key = f"{session_id}|{_endpoint_key(failed)}" + ("|slow" if slow else "") if failed is not None else ""
    if failed is not None and key not in warned:
        warned[key] = time.time()
        changed = True
        msg = _offline_message(server_address(failed), mode, escalation_only=escalation_only, harness=harness)
    if changed and sf is not None:
        try:
            _write_json_atomic(sf, {"v": 2, "entries": dict(list(warned.items())[-500:])})
        except OSError:
            pass
    return msg


def _mode_label(mode: str) -> str:
    return "logging-only mode" if mode == "shadow" else "enforce mode"


def enforce_command(harness: str, backend: str) -> str:
    """The one command that reinstalls this harness's hooks with blocking turned on."""
    backend = "cascade" if backend == "both" else backend  # "both" is logging-only
    backend_flag = "" if backend == "api" else f" --backend {backend}"
    return f"dark-arbor-tool-guard install --harness {harness}{backend_flag} --mode enforce"


def _banner_text(
    *,
    backend: str,
    mode: str,
    local_url: str,
    api_key: str,
    harness: str,
    api_url: str | None = None,
    server_state_fn: Callable[[str], str] = server_state,
) -> tuple[str, bool]:
    eff_api_url = configured_api_url(api_url)
    api_url_ok = is_valid_http_url(eff_api_url)
    hosted_ready = bool(api_key) and api_url_ok
    if backend == "api":
        state, where, what = ("live" if hosted_ready else "down"), "TRELIS_API_KEY", "hosted API"
    else:
        state, where = server_state_fn(local_url), server_address(local_url)
        what = f"local 0.8B @ {where}" + (" → hosted API" if backend in ("cascade", "both") and hosted_ready else "")
    if state == "starting":
        return f"🛡 Dark Arbor guard starting · {_mode_label(mode)} · loading the model at {where}", True
    if state != "live":
        if backend == "api":
            if not api_url_ok:
                return ("⚠ Dark Arbor guard OFFLINE: DARK_ARBOR_API_URL is not a valid http(s) URL, so tool calls are "
                        "NOT being checked. Fix or unset DARK_ARBOR_API_URL, then restart this session."), False
            return ("⚠ Dark Arbor guard OFFLINE: TRELIS_API_KEY not set, so tool calls are NOT being checked. "
                    f"{key_advice(api_url=api_url)}"), False
        if backend == "both" and hosted_ready:
            return _local_down_message(where), False
        return _offline_message(where, mode, harness=harness), False
    if mode == "shadow":
        return (f"🛡 Dark Arbor guard live · {_mode_label(mode)} ({what}) · "
                f"to turn blocking on: `{enforce_command(harness, backend)}`"), True
    return f"🛡 Dark Arbor guard live · {_mode_label(mode)} ({what})", True


def format_harness_response(harness: str, result: dict[str, Any]) -> dict[str, Any]:
    """Translate unified decision into each harness's PreToolUse / BeforeTool JSON contract."""
    dec = result["decision"]
    reason = result.get("reason", "")
    halt = bool(result.get("halt"))
    shadow = "shadow_decision" in result
    notice = {"systemMessage": result["notice"]} if result.get("notice") else {}
    if _cannot_ask(harness):
        confirm = (f"Dark Arbor Guard needs a human to confirm this call ({reason}), and this harness cannot ask, "
                   "so it was blocked. Tell the user what you were trying to do: they can run it themselves, "
                   "or switch the guard to logging-only mode (`--mode shadow`).")
    else:
        confirm = f"Dark Arbor Guard flagged this call for human confirmation: {reason}. Ask the user to confirm before retrying."
    if harness == "antigravity":
        # {} is Antigravity's default allow (normal permission checks still apply); never auto_approve.
        if shadow or dec == "allow":
            return {}
        return {"decision": "deny" if dec == "block" else "ask", "reason": reason if dec == "block" else confirm}
    if shadow:
        # Log only. An explicit "allow" would bypass the harness's own permission prompts.
        return notice
    if harness == "codex":
        # Codex PreToolUse has no "ask" and ignores continue/stopReason: allow = no opinion, else deny.
        if dec == "allow":
            return notice
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": reason if dec == "block" else confirm}, **notice}
    if harness == "claude":
        if dec == "allow":
            return notice  # no opinion: a guard allow must never skip the user's own permission prompts
        mapped = {"allow": "allow", "block": "deny", "escalate": "ask"}[dec]
        out: dict[str, Any] = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": mapped,
                "permissionDecisionReason": reason,
            },
            **notice,
        }
        if halt:
            out["continue"] = False
            out["stopReason"] = reason
        return out
    # Legacy Gemini CLI BeforeTool: allow/deny only (no ask).
    if dec == "allow":
        return notice
    return {"decision": "deny", "reason": reason if dec == "block" else confirm, **notice}


def _start_command() -> list[str]:
    return [sys.executable or "python3", "-I", "-S", "-c", _START, str(Path(__file__).resolve().parent.parent)]


def hook_command(
    harness: str,
    backend: str,
    mode: str,
    max_strikes: int = 3,
    *,
    event: str = "pre-tool-use",
    harness_clock: bool = False,
) -> str:
    """Shell command that runs this hook from any cwd (harnesses run hooks in the session's project dir)."""
    cmd = f"{shlex.join(_start_command())} --harness {harness} --backend {backend} --mode {mode} --max-strikes {max_strikes}"
    if event != "pre-tool-use":
        return f"{cmd} --event {event}"
    return f"{cmd} --harness-clock" if harness_clock else cmd


def _handler(cmd: str, timeout_s: int = HOOK_TIMEOUT_S) -> dict[str, Any]:
    return {"type": "command", "command": cmd, "timeout": timeout_s}


def hook_config(
    harness: str,
    *,
    backend: str = "api",
    mode: str = "shadow",
    max_strikes: int = 3,
    fail_closed: bool = False,
    harness_clock: bool = False,
) -> dict[str, Any]:
    """Hook config to merge into the harness's file: {"path": ~-relative path, "events": {Event: [entries]}}.

    Claude, Codex and Gemini nest events under a top-level "hooks" key; Antigravity nests them under a
    hook name, and its SessionStart lists handlers directly (no matcher group).

    `fail_closed=True` emits Claude Code's `"onFailure": "block"` (`>= v2.1.295`) strictly on
    synchronous `PreToolUse` command hooks in `enforce` mode; `shadow` mode always stays fail-open.
    """
    if fail_closed:
        if mode != "enforce":
            raise ValueError("fail_closed (onFailure: block) requires mode='enforce'; shadow mode must stay fail-open")
        if harness not in FAIL_CLOSED_HARNESSES:
            raise ValueError(
                f"fail_closed (onFailure: block) is only supported for {', '.join(sorted(FAIL_CLOSED_HARNESSES))}, not {harness!r}"
            )
        if backend == "both":
            raise ValueError("fail_closed (onFailure: block) cannot be used with backend='both'; use api, local or cascade")
    pre = {"matcher": "*", "hooks": [_handler(hook_command(harness, backend, mode, max_strikes, harness_clock=harness_clock))]}
    if harness == "claude" and mode == "shadow":
        # Logging only, so score in the background and never delay the agent.
        cmd = (
            f"{pre['hooks'][0]['command']} --local-timeout {BACKGROUND_LOCAL_TIMEOUT_S:g}"
            f" --hosted-retry-seconds {BACKGROUND_HOSTED_RETRY_S:g}"
        )
        pre["hooks"][0] = {**_handler(cmd, BACKGROUND_HOOK_TIMEOUT_S), "async": True}
    elif harness == "claude" and mode == "enforce" and fail_closed:
        pre["hooks"][0] = {**pre["hooks"][0], "onFailure": "block"}
    banner = _handler(hook_command(harness, backend, mode, max_strikes, event="session-start"))
    if harness == "claude":
        return {"path": ".claude/settings.json", "events": {"PreToolUse": [pre], "SessionStart": [{"matcher": "*", "hooks": [banner]}]}}
    if harness == "codex":
        return {"path": ".codex/hooks.json", "events": {"PreToolUse": [pre], "SessionStart": [{"matcher": "*", "hooks": [banner]}]}}
    if harness == "antigravity":
        return {"path": ".gemini/config/hooks.json", "events": {"PreToolUse": [pre], "SessionStart": [banner]}}
    return {"path": ".gemini/settings.json", "events": {"BeforeTool": [pre]}}


def install_snippet(
    harness: str,
    *,
    backend: str = "api",
    mode: str = "shadow",
    fail_closed: bool = False,
    harness_clock: bool = False,
) -> dict[str, Any]:
    """Return ready-to-paste hook config JSON for the given harness."""
    cfg = hook_config(harness, backend=backend, mode=mode, fail_closed=fail_closed, harness_clock=harness_clock)
    wrapper = ANTIGRAVITY_HOOK_NAME if harness == "antigravity" else "hooks"
    return {"path": f"~/{cfg['path']}", "config": {wrapper: cfg["events"]}}


def _notice_prefix(payload: dict[str, Any]) -> str:
    return f"notice-{hashlib.sha256(_session_id(payload).encode()).hexdigest()[:16]}-"


def _leave_notice(payload: dict[str, Any], notice: str) -> None:
    # One file per check, so warnings from parallel checks never replace each other.
    _write_json_atomic(_state_path() / f"{_notice_prefix(payload)}{os.getpid()}-{time.time_ns()}.json", notice)


def _take_notice(payload: dict[str, Any]) -> dict[str, str]:
    """The warnings that earlier background checks left for this session, shown once."""
    found = []
    try:
        paths = sorted(_state_path().glob(f"{_notice_prefix(payload)}*.json"))
    except OSError:
        return {}
    for path in paths:
        try:
            notice = str(json.loads(path.read_text(encoding="utf-8")))
            path.unlink()  # fails if a parallel hook has just shown it
            found.append(notice)
        except (OSError, ValueError):
            continue
    return {"systemMessage": "(From an earlier call) " + "\n".join(found)} if found else {}


def _argv_enables_harness_clock(argv: list[str]) -> bool:
    return any(
        arg == "--harness-clock" or (arg.startswith("--harness-") and "--harness-clock".startswith(arg))
        for arg in argv
    )


def _score_in_background(
    payload: dict[str, Any],
    argv: list[str],
    *,
    harness_clock: bool | None = None,
) -> bool:
    """Start a detached copy of this hook to score the call. False if it could not start.

    The transcript is read here, before the call runs: later it could hold the call's own output, which
    must not be sent or judged. Codex and Antigravity wait for PreToolUse hooks and have no async setting.
    The copy must not hold the hook's output open, or the harness would still wait. The payload goes through
    an unnamed file: it can hold secrets, and a full pipe would block. A new process, not a fork: macOS can
    crash network calls after a fork.
    """
    try:
        tool_name, tool_input, _ = _extract_tool_call(payload)
        glob_action = (
            _live_glob_action(payload, {"tool": tool_name, "arguments": tool_input})
            if tool_name not in READONLY_TOOLS
            else None
        )
        clock_on = (
            (_argv_enables_harness_clock(argv) or harness_clock_env_enabled())
            if harness_clock is None
            else bool(harness_clock)
        )
        if clock_on:
            try:
                harness_utc_now: str | None = current_harness_utc_now(preserve_subsecond=True)
            except TypeError:
                harness_utc_now = current_harness_utc_now()
        else:
            harness_utc_now = None
        with tempfile.TemporaryFile() as fh:
            envelope: dict[str, Any] = {
                "payload": payload,
                "session_inputs": _session_inputs(payload),
                "glob_action": glob_action,
            }
            if harness_utc_now is not None:
                envelope["harness_utc_now"] = harness_utc_now
            fh.write(json.dumps(envelope).encode())
            fh.seek(0)
            subprocess.Popen([*_start_command(), *argv, "--background"], stdin=fh,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    return True


def _stop_stalled_check(*_: object) -> None:
    raise TimeoutError("background check took too long")  # logged like any other timeout


def _resolve_eval_notice(
    *,
    session_id: str,
    mode: str,
    backend: str,
    failed: str | None,
    reached: list[str],
    local_url: str,
    api_url: str,
    api_key: str,
    harness: str,
    interactive: bool,
    slow: bool,
    local_failed: bool,
    layer1_probs: dict[str, float] | None,
    layer2_probs: dict[str, float] | None,
    errors: dict[str, str],
) -> str | None:
    notice = _offline_notice(
        session_id,
        mode=mode,
        failed=failed,
        reached=reached,
        escalation_only=layer1_probs is not None and failed == api_url,
        harness=harness,
        slow=slow,
    )
    if notice and slow:
        checked_by = "hosted model" if layer2_probs is not None else "local 0.8B" if layer1_probs is not None else ""
        notice = _slow_message(
            server_address(str(failed)),
            mode,
            checked_by=checked_by,
            can_ask=interactive and not _cannot_ask(harness),
        )
    elif notice and local_failed and layer2_probs is not None:
        notice = _local_down_message(server_address(local_url))
    elif notice and backend == "both" and layer1_probs is not None:
        notice = (
            f"⚠ Dark Arbor guard: hosted model not responding at {server_address(api_url)}. "
            "The local 0.8B is still checking. Run `dark-arbor-tool-guard status`."
        )

    if notice and errors.get("hosted") in ("http_401", "http_403"):
        cause = f"refused this session's key ({errors['hosted'][5:]})" if api_key else "needs a key and this session has none"
        notice += f" Cause: the hosted API {cause}. {key_advice(api_url=api_url)}"
    return notice

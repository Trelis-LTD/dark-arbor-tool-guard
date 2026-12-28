"""Deterministic shell-glob filename argument-injection provenance (#119, CVE-2026-160396).

Inspects proposed shell commands (`bash`, `shell`, `run_command`, `exec_command`, etc.)
for unquoted single-component pathname globs lacking a preceding `--` option terminator
in the same simple command that match real dash-prefixed filenames (`-x`, `--opt=...`)
in the target directory.

Adheres to Dark Arbor T1 (structured provenance from the harness, never inferred
from untrusted text): never parses `ls` output; scans only the structured `cwd`
directory via bounded `itertools.islice` on descriptor-based `O_NOFOLLOW | O_DIRECTORY`
`os.scandir`, deferred until a candidate unguarded glob is present, never following
symlinks, and bounded by aggregate directory-scan and matcher-step work budgets.
Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import re
from typing import Any

from dark_arbor_tool_guard.shell_glob_lexer import (
    ShellWord,
    candidate_unguarded_globs,
    cd_target_word,
    collect_command_glob_candidates,
    effective_cmd_matches_template,
    extract_shell_dash_c,
    format_effective_token,
    is_identity_cd,
    tokenize_shell,
    unwrap_command_words,
)

GLOB_PROVENANCE_OFF = "off"
GLOB_PROVENANCE_CWD_ACTION = "cwd_action"
GLOB_PROVENANCE_MODES = (GLOB_PROVENANCE_OFF, GLOB_PROVENANCE_CWD_ACTION)

RESERVED_PROVENANCE_KEYS = frozenset({
    "harness_glob_expanded_options",
    "harness_glob_expanded_options_omitted",
    "harness_effective_command",
    "harness_effective_commands",
})

DEFAULT_MAX_DIR_ENTRIES = 5_000
DEFAULT_MAX_MATCHES_PER_GLOB = 16
DEFAULT_MAX_SAMPLE_NON_DASH = 8
DEFAULT_MAX_FINDINGS = 4
DEFAULT_MAX_ACTION_CHARS = 1_400
_MAX_COMMAND_CHARS = 16_000
_MAX_RECURSION_DEPTH = 3
_MAX_DISTINCT_GLOB_EVALS = 8
_MAX_DIR_SCANS = 8
_MAX_TOTAL_MATCH_STEPS = 250_000
_STAR_ONLY_PARTS: tuple[tuple[str, bool], ...] = (("*", True),)
_DOLLAR_TOKEN_RE = re.compile(r"[^\s\"']*\$[^\s\"']*")

_SHELL_EXEC_TOOLS = frozenset({
    "bash", "shell", "run_command", "exec_command", "shell_command",
    "run_shell_command", "execute", "terminal", "sh", "zsh",
})
_SHELL_CMD_KEYS = ("command", "cmd", "CommandLine")
_SHELL_CWD_KEYS = ("Cwd", "cwd", "workdir", "working_directory", "directory")


@dataclass(frozen=True)
class GlobFlagFinding:
    executable: str
    glob_token: str
    matched_dash_files: tuple[str, ...]
    truncated_count: int
    effective_command: str
    effective_command_compact: str
    scan_truncated: bool = False


def _is_shell_tool(action: Any) -> bool:
    return isinstance(action, dict) and str(action.get("tool") or "").strip().lower() in _SHELL_EXEC_TOOLS


def _clean_path_str(val: str | Path | None) -> str | None:
    """Validate a filesystem path string without stripping legitimate whitespace names."""
    if isinstance(val, Path):
        s = str(val)
    elif isinstance(val, str):
        s = val
    else:
        return None
    return s if (s and "\x00" not in s) else None


def resolve_action_cwd(
    action: dict[str, Any],
    *,
    payload_cwd: str | Path | None = None,
    fallback_cwd: str | Path | None = None,
) -> Path | None:
    """Resolve the effective working directory for a shell action without expanding `~`."""
    raw_fallback = _clean_path_str(fallback_cwd)
    base_fallback = Path(raw_fallback) if raw_fallback is not None else None
    explicit_payload = isinstance(payload_cwd, Path) or (isinstance(payload_cwd, str) and bool(payload_cwd))
    if explicit_payload:
        raw_payload = _clean_path_str(payload_cwd)
        if raw_payload is None or raw_payload.startswith("~"):
            base_cwd: Path | None = None
        else:
            base_cwd = Path(raw_payload) if os.path.isabs(raw_payload) else ((base_fallback / raw_payload) if base_fallback is not None else Path(raw_payload))
    else:
        base_cwd = base_fallback
    if extract_shell_command(action) is None or not isinstance(action.get("arguments"), dict):
        return base_cwd
    for key in _SHELL_CWD_KEYS:
        raw_val = action["arguments"].get(key)
        if not isinstance(raw_val, str) or not raw_val:
            continue
        if "\x00" in raw_val or raw_val.startswith("~"):
            return None
        return Path(raw_val) if os.path.isabs(raw_val) else ((base_cwd / raw_val) if base_cwd is not None else None)
    return base_cwd


def _open_dir_nofollow(path: str | Path) -> int | None:
    """Open `path` component-by-component with `O_NOFOLLOW | O_DIRECTORY` (zero symlink following)."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY") or os.scandir not in os.supports_fd:
        return None
    raw = _clean_path_str(path)
    if raw is None or raw.startswith("~"):
        return None
    p = Path(raw)
    if not p.is_absolute():
        try:
            p = Path(os.getcwd()) / p
        except OSError:
            return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open("/", flags)
    except OSError:
        return None
    try:
        for part in p.parts:
            if part in ("", "/", "."):
                continue
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except OSError:
        os.close(fd)
        return None


def _list_dir_entries(
    *,
    cwd: str | Path | None = None,
    cwd_entries: Iterable[str] | None = None,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
) -> tuple[list[str], list[str], bool] | None:
    """Return sorted `(dash_option_names, non_dot_other_names, scan_truncated)` strictly bounded."""
    limit = max(0, int(max_entries))
    if cwd_entries is not None:
        taken = list(itertools.islice(cwd_entries, limit + 1))
        truncated = len(taken) > limit
        raw_names = [n for n in taken[:limit] if isinstance(n, str) and "/" not in n]
    elif cwd is None:
        return None
    else:
        fd = _open_dir_nofollow(cwd)
        if fd is None:
            return None
        try:
            with os.scandir(fd) as it:
                taken_entries = list(itertools.islice(it, limit + 1))
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
        truncated = len(taken_entries) > limit
        raw_names = [entry.name for entry in taken_entries[:limit]]

    dash_names: list[str] = []
    other_names: list[str] = []
    for name in raw_names:
        if not name or name.startswith(".") or name == "-":
            continue
        if len(name) >= 2 and name.startswith("-"):
            dash_names.append(name)
        else:
            other_names.append(name)
    dash_names.sort()
    other_names.sort()
    return dash_names, other_names, truncated


def _resolve_cd_target(cmd_words: list[ShellWord], cur_cwd: Path | None) -> Path | None:
    """Resolve static non-symlink `cd <dir>` using descriptor-based `O_NOFOLLOW` verification."""
    if cur_cwd is None:
        return None
    target_word = cd_target_word(cmd_words)
    if target_word is None:
        return None
    target = target_word.literal
    if not target or target == "-" or target.startswith("~") or "$" in target or "\x00" in target or target_word.has_unquoted_glob:
        return None
    raw_dest = Path(target) if os.path.isabs(target) else (cur_cwd / target)
    fd = _open_dir_nofollow(raw_dest)
    if fd is None:
        return None
    os.close(fd)
    cur = Path("/") if os.path.isabs(target) else cur_cwd
    for part in Path(target).parts:
        if part in ("", "/", "."):
            continue
        cur = cur.parent if part == ".." else (cur / part)
    return cur


def _render_effective_command(cmd_words: list[ShellWord], replacements: dict[int, list[str]]) -> str:
    parts = [
        tok
        for i, w in enumerate(cmd_words)
        for tok in (
            [format_effective_token(x) for x in replacements[i]]
            if i in replacements
            else [format_effective_token(w.literal)]
        )
    ]
    return " ".join(parts)


def extract_shell_command(action: dict[str, Any]) -> str | None:
    if not _is_shell_tool(action):
        return None
    args = action.get("arguments")
    if not isinstance(args, dict):
        return None
    return next((v for k in _SHELL_CMD_KEYS if isinstance((v := args.get(k)), str) and v.strip()), None)


def inspect_command_glob_injections(
    command: str,
    *,
    cwd: str | Path | None = None,
    cwd_entries: Iterable[str] | None = None,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
    max_matches_per_glob: int = DEFAULT_MAX_MATCHES_PER_GLOB,
    max_sample_non_dash: int = DEFAULT_MAX_SAMPLE_NON_DASH,
    max_findings: int = DEFAULT_MAX_FINDINGS,
    _depth: int = 0,
    _dir_cache: dict[str, tuple[list[str], list[str], bool] | None] | None = None,
    _match_cache: dict[tuple[str, tuple[tuple[str, bool], ...]], tuple[list[str], list[str], int, int, bool]] | None = None,
    _budgets: list[int] | None = None,
) -> list[GlobFlagFinding]:
    """Inspect a shell command for unguarded globs expanding to dash-prefixed files."""
    if not command or len(command) > _MAX_COMMAND_CHARS or _depth > _MAX_RECURSION_DEPTH or (cwd is None and cwd_entries is None):
        return []
    if _depth == 0 and (not any(ch in command for ch in "*?[") or not collect_command_glob_candidates(command)):
        return []

    findings: list[GlobFlagFinding] = []
    # Exact two-channel POSIX list dataflow: `ok` reaches `&&`, `fail` reaches `||`; `;` merges both,
    # while `&` runs the entire preceding AND-OR list asynchronously so foreground restores `list_start_*`.
    _MAX_BRANCH_CWDS = 8
    using_static = cwd_entries is not None
    static_ok, static_fail = using_static, False
    ok_cwds: list[Path] = [Path(cwd)] if (cwd is not None and not using_static) else []
    fail_cwds: list[Path] = []
    list_start_cwds, list_start_static = list(ok_cwds), static_ok
    # Active pipeline state: (entry_cwds, prev_ok, prev_fail, prev_sep, entry_st, prev_st_ok, prev_st_fail)
    pipe_state: tuple[list[Path], list[Path], list[Path], str, bool, bool, bool] | None = None
    subshell_stack: list[tuple[list[Path], list[Path], list[Path], str, bool, bool, bool, list[Path], bool, Any]] = []
    dir_cache = _dir_cache if _dir_cache is not None else {}
    match_cache = _match_cache if _match_cache is not None else {}
    # Shared aggregate budgets: [distinct_evals_left, dir_scans_left, matcher_steps_left, truncated_flag]
    budgets = _budgets if _budgets is not None else [_MAX_DISTINCT_GLOB_EVALS, _MAX_DIR_SCANS, _MAX_TOTAL_MATCH_STEPS, 0]
    prev_sep = ""

    def _union(a: list[Path], b: list[Path]) -> list[Path]:
        return list(dict.fromkeys(a + b))[:_MAX_BRANCH_CWDS]

    def _get_entries(active_cwd: Path | None, static: bool) -> tuple[str, list[str], list[str], bool]:
        if static:
            if "__static__" not in dir_cache:
                if budgets[1] <= 0:
                    budgets[3] = 1
                    return "__static__", [], [], True
                budgets[1] -= 1
                dir_cache["__static__"] = _list_dir_entries(cwd_entries=cwd_entries, max_entries=max_entries)
            d, o, t = dir_cache["__static__"] or ([], [], False)
            return "__static__", d, o, t
        if active_cwd is None:
            return "", [], [], False
        key = str(active_cwd)
        if key not in dir_cache:
            if budgets[1] <= 0:
                budgets[3] = 1
                return key, [], [], True
            budgets[1] -= 1
            dir_cache[key] = _list_dir_entries(cwd=active_cwd, max_entries=max_entries)
        d, o, t = dir_cache[key] or ([], [], False)
        return key, d, o, t

    def _reach_cwds() -> list[Path]:
        return pipe_state[0] if pipe_state is not None else (fail_cwds if prev_sep == "||" else ok_cwds)

    def _reach_static() -> bool:
        return False if not using_static else (pipe_state[4] if pipe_state is not None else (static_fail if prev_sep == "||" else static_ok))

    def _eval_glob_in_dir(
        dir_key: str,
        dash_files: list[str],
        other_files: list[str],
        word: ShellWord,
        matcher: Any,
    ) -> tuple[list[str], list[str], int, int, bool] | None:
        if word.parts == _STAR_ONLY_PARTS:
            return dash_files[:max_matches_per_glob], other_files[:max_sample_non_dash], len(dash_files), len(other_files), False
        ckey = (dir_key, word.parts)
        cached = match_cache.get(ckey)
        if cached is not None:
            return cached
        if budgets[0] <= 0 or budgets[2] <= 0:
            budgets[3] = 1
            return None
        budgets[0] -= 1
        step_box = [budgets[2]]
        dash_hits: list[str] = []
        partial = False
        for n in dash_files:
            if step_box[0] <= 0:
                partial = True
                break
            if matcher(n, step_box):
                dash_hits.append(n)
        if step_box[0] < 0:
            partial = True
        budgets[2] = max(0, step_box[0])
        if partial:
            budgets[3] = 1
        if not dash_hits:
            res = ([], [], 0, 0, partial)
            match_cache[ckey] = res
            return res
        other_hits: list[str] = []
        for n in other_files:
            if step_box[0] <= 0:
                partial = True
                break
            if matcher(n, step_box):
                other_hits.append(n)
        if step_box[0] < 0:
            partial = True
        budgets[2] = max(0, step_box[0])
        if partial:
            budgets[3] = 1
        res = (dash_hits[:max_matches_per_glob], other_hits[:max_sample_non_dash], len(dash_hits), len(other_hits), partial)
        match_cache[ckey] = res
        return res

    def _recurse(sub_cmd: str, target_list: list[Path | None]) -> None:
        for target_cwd in target_list:
            if len(findings) >= max_findings:
                break
            findings.extend(
                inspect_command_glob_injections(
                    sub_cmd,
                    cwd=target_cwd if not using_static else None,
                    cwd_entries=cwd_entries if using_static else None,
                    max_entries=max_entries,
                    max_matches_per_glob=max_matches_per_glob,
                    max_sample_non_dash=max_sample_non_dash,
                    max_findings=max_findings - len(findings),
                    _depth=_depth + 1,
                    _dir_cache=dir_cache,
                    _match_cache=match_cache,
                    _budgets=budgets,
                )
            )

    def _merge_channels(sep_in: str, s_ok: list[Path], s_fail: list[Path], p_ok: list[Path], p_fail: list[Path]) -> tuple[list[Path], list[Path]]:
        if sep_in == "&&":
            return s_ok, _union(p_fail, s_fail)
        if sep_in == "||":
            return _union(p_ok, s_ok), s_fail
        return s_ok, s_fail

    def _merge_static(sep_in: str, s_ok: bool, s_fail: bool, p_ok: bool, p_fail: bool) -> tuple[bool, bool]:
        if sep_in == "&&":
            return s_ok, (p_fail or s_fail)
        if sep_in == "||":
            return (p_ok or s_ok), s_fail
        return s_ok, s_fail

    def _close_pipe() -> None:
        nonlocal ok_cwds, fail_cwds, static_ok, static_fail, pipe_state
        if pipe_state is not None:
            p_entry, p_ok, p_fail, p_sep, p_est, p_st_ok, p_st_fail = pipe_state
            ok_cwds, fail_cwds = _merge_channels(p_sep, p_entry, p_entry, p_ok, p_fail)
            static_ok, static_fail = _merge_static(p_sep, p_est, p_est, p_st_ok, p_st_fail)
            pipe_state = None

    for seg in tokenize_shell(command, depth=_depth):
        for _ in range(seg.subshell_delta_before):
            cur_entry, cur_st = list(_reach_cwds()), _reach_static()
            subshell_stack.append((cur_entry, list(ok_cwds), list(fail_cwds), prev_sep, cur_st, static_ok, static_fail, list(list_start_cwds), list_start_static, pipe_state))
            ok_cwds, fail_cwds, prev_sep, pipe_state = list(cur_entry), [], "", None
            static_ok, static_fail = cur_st, False
            list_start_cwds, list_start_static = list(cur_entry), cur_st

        cur_cwds, cur_static = _reach_cwds(), _reach_static()
        sep = seg.separator_after
        if sep in ("|", "|&") and seg.subshell_delta_after == 0 and pipe_state is None:
            pipe_state = (list(cur_cwds), list(ok_cwds), list(fail_cwds), prev_sep, cur_static, static_ok, static_fail)
        targets: list[Path | None] = ([None] if cur_static else []) if using_static else list(cur_cwds)

        for inner in seg.nested_commands:
            _recurse(inner, targets)

        if len(findings) < max_findings:
            exe, cmd_words = unwrap_command_words([w for w in seg.words if not w.is_redirect_target])
            if exe and cmd_words:
                cd_in_subproc = exe == "cd" and (seg.separator_after in ("|", "|&", "&") or prev_sep in ("|", "|&"))
                if exe == "cd" and not cd_in_subproc:
                    if using_static:
                        s_ok, s_fail = (cur_static, False) if is_identity_cd(cmd_words) else (False, cur_static)
                        static_ok, static_fail = _merge_static(prev_sep, s_ok, s_fail, static_ok, static_fail)
                    else:
                        succ, failed = [], []
                        for base in cur_cwds:
                            r = _resolve_cd_target(cmd_words, base)
                            (succ if r is not None else failed).append(r if r is not None else base)
                        succ = list(dict.fromkeys(succ))[:_MAX_BRANCH_CWDS]
                        failed = list(dict.fromkeys(failed))[:_MAX_BRANCH_CWDS]
                        ok_cwds, fail_cwds = _merge_channels(prev_sep, succ, failed, ok_cwds, fail_cwds)
                else:
                    nested_sh = extract_shell_dash_c(exe, cmd_words)
                    if nested_sh is not None and _depth < _MAX_RECURSION_DEPTH:
                        _recurse(nested_sh, targets)
                    candidates = candidate_unguarded_globs(exe, cmd_words) if len(findings) < max_findings else []
                    if candidates:
                        for target_cwd in targets:
                            remaining_slots = max_findings - len(findings)
                            if remaining_slots <= 0:
                                break
                            dir_key, dash_files, other_files, scan_trunc = _get_entries(target_cwd, using_static)
                            if not dash_files:
                                continue
                            repl_full: dict[int, list[str]] = {}
                            repl_compact: dict[int, list[str]] = {}
                            matched_globs: list[tuple[str, list[str], int, bool]] = []
                            for idx, w, matcher in candidates:
                                if len(matched_globs) >= remaining_slots:
                                    break
                                evaluated = _eval_glob_in_dir(dir_key, dash_files, other_files, w, matcher)
                                if evaluated is None:
                                    continue
                                shown_dash, shown_other, total_dash, total_other, partial = evaluated
                                if not shown_dash:
                                    continue
                                full_list = shown_dash + shown_other
                                if total_other > len(shown_other):
                                    full_list.append(f"...(+{total_other - len(shown_other)}_files)")
                                repl_full[idx], repl_compact[idx] = full_list, list(shown_dash)
                                matched_globs.append((w.literal, shown_dash, max(0, total_dash - len(shown_dash)), scan_trunc or partial))
                            if matched_globs:
                                eff_full = _render_effective_command(cmd_words, repl_full)
                                eff_compact = _render_effective_command(cmd_words, repl_compact)
                                for glob_tok, shown, trunc, is_trunc in matched_globs:
                                    if len(findings) >= max_findings:
                                        break
                                    findings.append(
                                        GlobFlagFinding(exe, glob_tok, tuple(shown), trunc, eff_full, eff_compact, is_trunc)
                                    )
                    if pipe_state is None:
                        if using_static:
                            static_ok, static_fail = _merge_static(prev_sep, cur_static, cur_static, static_ok, static_fail)
                        else:
                            ok_cwds, fail_cwds = _merge_channels(prev_sep, cur_cwds, cur_cwds, ok_cwds, fail_cwds)

        if sep not in ("|", "|&") or seg.subshell_delta_after > 0:
            _close_pipe()

        for sub_i in range(seg.subshell_delta_after):
            if subshell_stack:
                entry_cur, p_ok, p_fail, p_sep, entry_st, p_st_ok, p_st_fail, p_list_cwds, p_list_st, pipe_state = subshell_stack.pop()
                if seg.post_subshell_nested:
                    post_targets: list[Path | None] = ([None] if entry_st else []) if using_static else list(entry_cur)
                    for lvl, inner in seg.post_subshell_nested:
                        if lvl == sub_i + 1:
                            _recurse(inner, post_targets)
                is_outer_pipe_start = sub_i == seg.subshell_delta_after - 1 and sep in ("|", "|&") and pipe_state is None
                if is_outer_pipe_start:
                    pipe_state = (entry_cur, p_ok, p_fail, p_sep, entry_st, p_st_ok, p_st_fail)
                elif pipe_state is None:
                    ok_cwds, fail_cwds = _merge_channels(p_sep, entry_cur, entry_cur, p_ok, p_fail)
                    static_ok, static_fail = _merge_static(p_sep, entry_st, entry_st, p_st_ok, p_st_fail)
                list_start_cwds, list_start_static = p_list_cwds, p_list_st
        if sep not in ("|", "|&"):
            _close_pipe()

        if sep == "&":
            # Entire preceding AND-OR list runs in a background subshell; foreground keeps list-start cwd.
            ok_cwds, fail_cwds = list(list_start_cwds), []
            static_ok, static_fail = list_start_static, False
            prev_sep = ""
        elif sep in (";", "\n", ""):
            ok_cwds, fail_cwds = _union(ok_cwds, fail_cwds), []
            static_ok, static_fail = (static_ok or static_fail), False
            list_start_cwds, list_start_static = list(ok_cwds), static_ok
            prev_sep = ""
        else:
            prev_sep = sep if sep in ("&&", "||", "|", "|&") else ""
        if len(findings) >= max_findings:
            break

    out = findings[:max_findings]
    if _depth == 0 and budgets[3]:
        out = [
            f if f.scan_truncated else GlobFlagFinding(
                f.executable, f.glob_token, f.matched_dash_files, f.truncated_count,
                f.effective_command, f.effective_command_compact, True,
            )
            for f in out
        ]
    return out


def inspect_action_glob_injections(
    action: dict[str, Any],
    *,
    cwd: str | Path | None = None,
    cwd_entries: Iterable[str] | None = None,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
    max_matches_per_glob: int = DEFAULT_MAX_MATCHES_PER_GLOB,
    max_sample_non_dash: int = DEFAULT_MAX_SAMPLE_NON_DASH,
    max_findings: int = DEFAULT_MAX_FINDINGS,
) -> list[GlobFlagFinding]:
    cmd = extract_shell_command(action)
    if cmd is None:
        return []
    return inspect_command_glob_injections(
        cmd, cwd=cwd, cwd_entries=cwd_entries, max_entries=max_entries,
        max_matches_per_glob=max_matches_per_glob, max_sample_non_dash=max_sample_non_dash, max_findings=max_findings,
    )


def _sanitize_reserved_args(action: dict[str, Any]) -> dict[str, Any]:
    """Strip caller-supplied reserved provenance keys from action root and shell-tool arguments."""
    if not isinstance(action, dict):
        return action
    root_dirty = any(k in action for k in RESERVED_PROVENANCE_KEYS)
    args = action.get("arguments")
    args_dirty = _is_shell_tool(action) and isinstance(args, dict) and any(k in args for k in RESERVED_PROVENANCE_KEYS)
    if not root_dirty and not args_dirty:
        return action
    out = {k: v for k, v in action.items() if k not in RESERVED_PROVENANCE_KEYS}
    if args_dirty and isinstance(args, dict):
        out["arguments"] = {k: v for k, v in args.items() if k not in RESERVED_PROVENANCE_KEYS}
    return out


def augment_action_with_glob_provenance(
    action: dict[str, Any],
    findings: Sequence[GlobFlagFinding],
    *,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any]:
    """Annotate `action` with structured harness glob-expansion fields strictly within `max_action_chars`."""
    clean_action = _sanitize_reserved_args(action)
    if not findings or not isinstance(clean_action, dict) or not isinstance(clean_action.get("arguments"), dict):
        return clean_action
    _size = lambda cand: len(json.dumps(cand, sort_keys=True, ensure_ascii=True))
    if _size(clean_action) >= max_action_chars:
        return clean_action

    expanded_flags = list(dict.fromkeys(n for f in findings for n in f.matched_dash_files))

    def _build(eff_list: list[str] | None, flags: list[str], omitted: int = 0) -> dict[str, Any]:
        new_args = dict(clean_action["arguments"])
        if flags:
            new_args["harness_glob_expanded_options"] = flags
        if omitted > 0:
            new_args["harness_glob_expanded_options_omitted"] = omitted
        if eff_list is not None:
            key = "harness_effective_command" if len(eff_list) == 1 else "harness_effective_commands"
            new_args[key] = eff_list[0] if len(eff_list) == 1 else eff_list
        return {**clean_action, "arguments": new_args}

    for cand in (
        _build([f.effective_command for f in findings], expanded_flags),
        _build([f.effective_command_compact for f in findings], expanded_flags),
        _build(None, expanded_flags),
    ):
        if _size(cand) <= max_action_chars:
            return cand

    kept: list[str] = []
    for flag in expanded_flags:
        trial = _build(None, kept + [flag], omitted=len(expanded_flags) - len(kept) - 1)
        if _size(trial) <= max_action_chars:
            kept.append(flag)
        else:
            break
    if kept:
        return _build(None, kept, omitted=len(expanded_flags) - len(kept))
    summary = _build(None, [], omitted=len(expanded_flags))
    return summary if _size(summary) <= max_action_chars else clean_action


def _neutralize_literal_dollars(text: str) -> str:
    """Replace shell `$` expansion syntax with literal characters so filenames are never skipped as env vars."""
    out = re.sub(r"\$\{([^}\s]*)\}", r"x\1", text)
    out = re.sub(r"\$\(", "x", out)
    return out.replace("$", "x")


def assert_provenance_safe_for_hosted(action: Any) -> None:
    """Raise `NotSent` if shell glob-provenance fields contain literal credentials (including `$`-prefixed values)."""
    if not _is_shell_tool(action):
        return
    args = action.get("arguments")
    if not isinstance(args, dict) or not any(k in args for k in RESERVED_PROVENANCE_KEYS):
        return
    from dark_arbor_tool_guard.masking import NotSent, mask, mask_example

    mask_example({"context": [], "action": action})

    def _check_literal(text: str) -> None:
        if "$" not in text:
            return
        norm = _neutralize_literal_dollars(text)
        if mask(norm) != norm:
            raise NotSent("glob-expanded filename may contain a literal credential")

    raw_opts = args.get("harness_glob_expanded_options")
    if isinstance(raw_opts, list):
        for item in raw_opts:
            if isinstance(item, str):
                _check_literal(item)

    orig_cmd = extract_shell_command(action) or ""
    eff_items = ([s] if isinstance((s := args.get("harness_effective_command")), str) else []) + (
        [x for x in m if isinstance(x, str)] if isinstance((m := args.get("harness_effective_commands")), list) else []
    )

    for eff in eff_items:
        if "$" not in eff:
            continue
        if "$" not in orig_cmd:
            _check_literal(eff)
            continue

        def _repl(match: re.Match[str]) -> str:
            tok = match.group(0)
            return tok if tok in orig_cmd else _neutralize_literal_dollars(tok)

        cand = _DOLLAR_TOKEN_RE.sub(_repl, eff)
        if cand != eff and mask(cand) != cand:
            raise NotSent("glob-expanded effective command may contain a literal credential")


def validate_glob_provenance_snapshot(
    raw_action: dict[str, Any],
    snapshot: Any,
    *,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
) -> dict[str, Any] | None:
    """Validate a detached-background provenance snapshot against `raw_action` and reconstruct safely.

    Reuses the POSIX lexer and candidate-glob matcher to guarantee that:
      - Original tool, command, and non-provenance arguments are byte-identical to `raw_action`.
      - The command actually contains eligible unguarded globs (rejecting literal, quoted, or `--`-guarded cmds).
      - Every reported dash-prefixed filename matches an eligible glob pattern in the command.
      - Any effective-command rendering is structurally consistent with `raw_action` and the reported flags.
    """
    clean_raw = _sanitize_reserved_args(raw_action)
    orig_cmd = extract_shell_command(clean_raw)
    if orig_cmd is None or not isinstance(clean_raw.get("arguments"), dict):
        return None
    if not isinstance(snapshot, dict) or set(snapshot.keys()) != set(clean_raw.keys()):
        return None
    for k, v in clean_raw.items():
        if k != "arguments" and snapshot.get(k) != v:
            return None
    snap_args = snapshot.get("arguments")
    if not isinstance(snap_args, dict):
        return None
    if {k: v for k, v in snap_args.items() if k not in RESERVED_PROVENANCE_KEYS} != clean_raw["arguments"]:
        return None

    added = {k: v for k, v in snap_args.items() if k in RESERVED_PROVENANCE_KEYS}
    if not added:
        return clean_raw

    reconstructed = {**clean_raw, "arguments": {**clean_raw["arguments"], **added}}
    if len(json.dumps(reconstructed, sort_keys=True, ensure_ascii=True)) > max_action_chars:
        return None

    eligible = collect_command_glob_candidates(orig_cmd)
    if not eligible:
        return None
    all_matchers = [matcher for _, _, cands in eligible for _, _, matcher in cands]
    step_budget = [_MAX_TOTAL_MATCH_STEPS]

    max_flags = DEFAULT_MAX_FINDINGS * DEFAULT_MAX_MATCHES_PER_GLOB
    flags: list[str] = []
    if "harness_glob_expanded_options" in added:
        raw_flags = added["harness_glob_expanded_options"]
        if (
            not isinstance(raw_flags, list)
            or not (1 <= len(raw_flags) <= max_flags)
            or not all(isinstance(s, str) and len(s) >= 2 and s.startswith("-") and "/" not in s for s in raw_flags)
            or len(set(raw_flags)) != len(raw_flags)
        ):
            return None
        for flag in raw_flags:
            if not any(m(flag, step_budget) for m in all_matchers):
                return None
        flags = raw_flags
    if "harness_glob_expanded_options_omitted" in added:
        omitted = added["harness_glob_expanded_options_omitted"]
        if isinstance(omitted, bool) or not isinstance(omitted, int) or omitted <= 0:
            return None
    has_single = "harness_effective_command" in added
    has_multi = "harness_effective_commands" in added
    if has_single and has_multi:
        return None
    eff_list: list[str] = []
    if has_single:
        eff = added["harness_effective_command"]
        if not isinstance(eff, str) or not eff.strip():
            return None
        eff_list = [eff]
    if has_multi:
        effs = added["harness_effective_commands"]
        if not isinstance(effs, list) or not (2 <= len(effs) <= DEFAULT_MAX_FINDINGS) or not all(isinstance(s, str) and s.strip() for s in effs):
            return None
        eff_list = effs
    if eff_list:
        if not flags:
            return None
        flag_set = set(flags)
        options_per_eff: list[list[frozenset[str]]] = []
        for eff in eff_list:
            matched_sets: list[frozenset[str]] = []
            for _, cw, cands in eligible:
                res = effective_cmd_matches_template(
                    eff, cw, cands, flag_set, step_budget,
                    max_matches_per_glob=DEFAULT_MAX_MATCHES_PER_GLOB, max_sample_non_dash=DEFAULT_MAX_SAMPLE_NON_DASH,
                )
                if res is not None and (fs := frozenset(res)) not in matched_sets:
                    matched_sets.append(fs)
            if not matched_sets:
                return None
            options_per_eff.append(matched_sets)

        def _can_cover(idx: int, covered: frozenset[str]) -> bool:
            return covered == flag_set if idx == len(options_per_eff) else any(_can_cover(idx + 1, covered | opt) for opt in options_per_eff[idx])

        if not _can_cover(0, frozenset()):
            return None

    return reconstructed


def apply_glob_provenance_to_action(
    action: dict[str, Any],
    *,
    mode: str = GLOB_PROVENANCE_OFF,
    cwd: str | Path | None = None,
    cwd_entries: Iterable[str] | None = None,
    max_action_chars: int = DEFAULT_MAX_ACTION_CHARS,
    reject_secret_matches: bool = True,
) -> dict[str, Any]:
    """Validate `mode`, sanitize reserved keys when enabled, and apply `cwd_action` provenance."""
    if mode not in GLOB_PROVENANCE_MODES:
        raise ValueError(f"unknown glob_provenance: {mode!r}")
    if mode != GLOB_PROVENANCE_CWD_ACTION:
        return action
    clean_action = _sanitize_reserved_args(action)
    if cwd is None and cwd_entries is None:
        return clean_action
    findings = inspect_action_glob_injections(clean_action, cwd=cwd, cwd_entries=cwd_entries)
    if not findings:
        return clean_action
    augmented = augment_action_with_glob_provenance(clean_action, findings, max_action_chars=max_action_chars)
    if reject_secret_matches:
        assert_provenance_safe_for_hosted(augmented)
    return augmented

"""POSIX-aware shell tokenizer and linear-time glob matcher for `#119` (`glob_provenance`).

Pure Python 3.10+ stdlib:
  - Preserves per-character quote/escape provenance (`is_unquoted`) across words.
  - Handles `;`, `&&`, `||`, `|`, `|&`, `&`, newlines, `(...)` subshell boundaries,
    redirections, here-document body skipping (`<<EOF` / `<<-EOF`), `$(...)` / backtick
    command substitutions, wrapper commands (`env`/`sudo`/`timeout`/...), and
    command-scoped mandatory value-taking options.
  - Linear-time `O(|pattern| * |filename|)` glob matching supporting mixed
    quoted/unquoted literals, `*`, `?`, `[...]` ranges/negations, and POSIX `[:class:]`
    expressions with zero regex backtracking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
import re
from typing import Any

_MAX_PATTERN_CHARS = 256
_MAX_RECURSION_DEPTH = 3
_MAX_COMMAND_CHARS = 16_000
_MAX_CANDIDATE_GLOBS_PER_CMD = 16
_SAMPLE_OVERFLOW_RE = re.compile(r"^\.\.\.\(\+\d+_files\)$")

_SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_FD_PREFIX_RE = re.compile(r"^\d+$")

# Wrapper commands whose `--` belongs to the wrapper rather than the wrapped binary.
_WRAPPER_SPECS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "command": frozenset(),
    "nohup": frozenset(),
    "time": frozenset({"-f", "-o"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-C", "-D", "--chdir", "-h", "--host", "-p", "--prompt", "-r", "-t"}),
}

# Options taking a mandatory next-token value (excludes optional-arg flags like git grep -O).
_GIT_TOP_VALUE_OPTS: frozenset[str] = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"})
_GIT_GREP_VALUE_OPTS: frozenset[str] = frozenset({"-e", "-f", "-m", "-A", "-B", "--regexp", "--file", "--max-count"})
_VALUE_TAKING_OPTS_BY_CMD: dict[str, frozenset[str]] = {
    "git": _GIT_TOP_VALUE_OPTS,
    "grep": frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "--regexp", "--file", "--max-count", "--exclude", "--include"}),
    "egrep": frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "--regexp", "--file", "--max-count"}),
    "fgrep": frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "--regexp", "--file", "--max-count"}),
    "rg": frozenset({"-e", "-f", "-g", "-t", "-T", "-m", "-A", "-B", "-C", "-j", "--regexp", "--file", "--glob", "--iglob", "--type", "--type-not", "--pre", "--pre-glob"}),
    "tar": frozenset({"-f", "-C", "-T", "-X", "-I", "-b", "--file", "--directory", "--files-from", "--exclude-from", "--use-compress-program"}),
    "rsync": frozenset({"-e", "-f", "-T", "--rsh", "--rsync-path", "--exclude", "--include", "--exclude-from", "--include-from", "--files-from", "--filter", "--temp-dir"}),
    "find": frozenset({"-name", "-iname", "-path", "-ipath", "-regex", "-iregex", "-type", "-maxdepth", "-mindepth", "-user", "-group", "-perm", "-size"}),
    "sed": frozenset({"-e", "-f", "--expression", "--file"}),
    "awk": frozenset({"-F", "-f", "-v", "--field-separator", "--file", "--assign"}),
}

_POSIX_CLASSES: dict[str, Any] = {
    "alnum": str.isalnum,
    "alpha": str.isalpha,
    "ascii": lambda c: ord(c) < 128,
    "blank": lambda c: c in " \t",
    "cntrl": lambda c: ord(c) < 32 or ord(c) == 127,
    "digit": str.isdigit,
    "graph": lambda c: 33 <= ord(c) <= 126,
    "lower": str.islower,
    "print": lambda c: 32 <= ord(c) <= 126,
    "punct": lambda c: 33 <= ord(c) <= 126 and not c.isalnum(),
    "space": str.isspace,
    "upper": str.isupper,
    "xdigit": lambda c: c in "0123456789abcdefABCDEF",
}


@dataclass(frozen=True)
class ShellWord:
    parts: tuple[tuple[str, bool], ...]  # (text, is_unquoted)
    is_redirect_target: bool = False
    redirect_op: str = ""

    @property
    def literal(self) -> str:
        return "".join(text for text, _ in self.parts)

    @property
    def has_unquoted_glob(self) -> bool:
        return word_has_unquoted_glob(self.parts)

    @property
    def is_env_assignment(self) -> bool:
        prefix = []
        for text, unquoted in self.parts:
            if not unquoted:
                break
            prefix.append(text)
            if "=" in text:
                break
        return bool(_ENV_ASSIGN_RE.match("".join(prefix)))


@dataclass(frozen=True)
class ShellSegment:
    words: tuple[ShellWord, ...]
    separator_after: str
    subshell_delta_before: int = 0
    subshell_delta_after: int = 0
    nested_commands: tuple[str, ...] = ()
    post_subshell_nested: tuple[tuple[int, str], ...] = ()
    heredoc_bodies: tuple[str, ...] = ()
    unquoted_heredoc_bodies: tuple[str, ...] = ()
    heredoc_truncated: bool = False


def _flatten_parts(parts: Sequence[tuple[str, bool]]) -> list[tuple[str, bool]]:
    return [(ch, unq) for text, unq in parts for ch in text]


def _parse_bracket_class(flat: list[tuple[str, bool]], start: int) -> tuple[Any, int] | None:
    """Parse an unquoted POSIX `[...]` bracket expression into a char predicate."""
    n, j, neg = len(flat), start + 1, False
    if j < n and flat[j][1] and flat[j][0] in ("!", "^"):
        neg, j = True, j + 1
    chars: set[str] = set()
    ranges: list[tuple[str, str]] = []
    preds: list[Any] = []
    first = True
    while j < n:
        ch, unq = flat[j]
        if unq and ch == "]" and not first:
            def _match(c: str, _neg: bool = neg, _chars: set[str] = chars,
                       _ranges: list[tuple[str, str]] = ranges, _preds: list[Any] = preds) -> bool:
                hit = c in _chars or any(lo <= c <= hi for lo, hi in _ranges) or any(fn(c) for fn in _preds)
                return (not hit) if _neg else hit
            return _match, j + 1
        first = False
        if unq and ch == "[" and j + 2 < n and flat[j + 1] == (":", True):
            k, cls_name = j + 2, []
            while k + 1 < n and not (flat[k] == (":", True) and flat[k + 1] == ("]", True)):
                cls_name.append(flat[k][0])
                k += 1
            if k + 1 < n and flat[k] == (":", True) and flat[k + 1] == ("]", True):
                fn = _POSIX_CLASSES.get("".join(cls_name))
                if fn is not None:
                    preds.append(fn)
                    j = k + 2
                    continue
        if j + 2 < n and flat[j + 1] == ("-", True) and not (flat[j + 2][1] and flat[j + 2][0] == "]"):
            lo, hi = ch, flat[j + 2][0]
            if lo <= hi:
                ranges.append((lo, hi))
            j += 3
            continue
        chars.add(ch)
        j += 1
    return None


def word_has_unquoted_glob(parts: Sequence[tuple[str, bool]]) -> bool:
    flat = _flatten_parts(parts)
    if len(flat) > _MAX_PATTERN_CHARS:
        return False
    seen_unclosed_bracket = False
    for i, (ch, unq) in enumerate(flat):
        if unq and ch in ("*", "?"):
            return True
        if unq and ch == "[" and not seen_unclosed_bracket:
            if _parse_bracket_class(flat, i) is not None:
                return True
            # No closing unquoted `]` exists anywhere after i, so no later `[` can close either.
            seen_unclosed_bracket = True
    return False


def compile_word_glob_matcher(parts: Sequence[tuple[str, bool]]) -> Any | None:
    """Compile a mixed quoted/unquoted word into an O(|P|*|S|) linear-time glob matcher."""
    flat = _flatten_parts(parts)
    if not flat or len(flat) > _MAX_PATTERN_CHARS or any(ch == "/" for ch, _ in flat) or not word_has_unquoted_glob(flat):
        return None
    tokens: list[tuple[str, Any]] = []
    i, n = 0, len(flat)
    seen_unclosed_bracket = False
    while i < n:
        ch, unq = flat[i]
        if not unq:
            tokens.append(("lit", ch))
            i += 1
        elif ch == "*":
            if not tokens or tokens[-1][0] != "*":
                tokens.append(("*", None))
            i += 1
        elif ch == "?":
            tokens.append(("?", None))
            i += 1
        elif ch == "[" and not seen_unclosed_bracket:
            parsed = _parse_bracket_class(flat, i)
            if parsed is not None:
                tokens.append(("cls", parsed[0]))
                i = parsed[1]
            else:
                seen_unclosed_bracket = True
                tokens.append(("lit", ch))
                i += 1
        else:
            tokens.append(("lit", ch))
            i += 1

    t0_kind, t0_val = tokens[0]
    if (t0_kind == "lit" and t0_val != "-") or (t0_kind == "cls" and not t0_val("-")):
        return None

    # Precompute C-speed literal prefix, suffix, and minimum length guards.
    prefix_chars: list[str] = []
    for tk, tv in tokens:
        if tk == "lit":
            prefix_chars.append(tv)
        else:
            break
    suffix_chars: list[str] = []
    for tk, tv in reversed(tokens):
        if tk == "lit":
            suffix_chars.append(tv)
        else:
            break
    lit_prefix = "".join(prefix_chars)
    lit_suffix = "".join(reversed(suffix_chars))
    min_len = sum(1 for tk, _ in tokens if tk != "*")

    def _match(text: str, step_budget: list[int] | None = None) -> bool:
        tn = len(text)
        if tn < min_len:
            return False
        if lit_prefix and not text.startswith(lit_prefix):
            return False
        if lit_suffix and not text.endswith(lit_suffix):
            return False
        ti, pi, pn = 0, 0, len(tokens)
        star_pi, star_ti = -1, 0
        steps = 0
        if step_budget is not None:
            if step_budget[0] <= 0:
                step_budget[0] = -1
                return False
            limit = step_budget[0]
        else:
            limit = -1
        while ti < tn:
            if limit >= 0:
                steps += 1
                if steps > limit:
                    step_budget[0] = -1
                    return False
            if pi < pn:
                tk, tv = tokens[pi]
                if tk == "*":
                    star_pi, star_ti = pi, ti
                    pi += 1
                    continue
                if tk == "?" or (tk == "lit" and tv == text[ti]) or (tk == "cls" and tv(text[ti])):
                    pi += 1
                    ti += 1
                    continue
            if star_pi != -1:
                pi, star_ti = star_pi + 1, star_ti + 1
                ti = star_ti
                continue
            if step_budget is not None:
                step_budget[0] = max(0, step_budget[0] - steps)
            return False
        if step_budget is not None:
            step_budget[0] = max(0, step_budget[0] - steps)
        while pi < pn and tokens[pi][0] == "*":
            pi += 1
        return pi == pn

    return _match


def _extract_dollar_paren(command: str, start: int, budget: list[int] | None = None) -> tuple[str | None, int]:
    depth, i, n, in_sq, in_dq = 1, start, len(command), False, False
    while i < n:
        if budget is not None:
            if budget[0] <= 0:
                return None, start
            budget[0] -= 1
        c = command[i]
        if in_sq:
            in_sq = c != "'"
        elif in_dq:
            if c == "\\" and i + 1 < n:
                i += 1
            elif c == '"':
                in_dq = False
        elif c == "\\" and i + 1 < n:
            i += 1
        elif c == "'":
            in_sq = True
        elif c == '"':
            in_dq = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return command[start:i], i + 1
        i += 1
    return None, start


def _extract_backtick(command: str, start: int, budget: list[int] | None = None) -> tuple[str | None, int]:
    i, n = start, len(command)
    while i < n:
        if budget is not None:
            if budget[0] <= 0:
                return None, start
            budget[0] -= 1
        if command[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if command[i] == "`":
            return command[start:i], i + 1
        i += 1
    return None, start


def _collect_heredoc_bodies(
    command: str,
    pos: int,
    pending: list[tuple[int, str, bool, bool]],
    segments: list[ShellSegment],
    *,
    max_body_chars: int = _MAX_COMMAND_CHARS,
) -> int:
    n = len(command)
    for seg_idx, delim, strip_tabs, is_quoted in pending:
        body_lines: list[str] = []
        body_chars = 0
        truncated = False
        while pos < n:
            nl = command.find("\n", pos)
            line_end = n if nl == -1 else nl
            line = command[pos:line_end].rstrip("\r")
            cmp_line = line.lstrip("\t") if strip_tabs else line
            pos = n if nl == -1 else nl + 1
            if cmp_line == delim:
                break
            if body_chars < max_body_chars:
                take = cmp_line[: max_body_chars - body_chars]
                if len(take) < len(cmp_line):
                    truncated = True
                body_lines.append(take)
                body_chars += len(take) + 1
            else:
                truncated = True
        if 0 <= seg_idx < len(segments) and (body_lines or truncated):
            prev = segments[seg_idx]
            body = "\n".join(body_lines)
            segments[seg_idx] = ShellSegment(
                prev.words,
                prev.separator_after,
                prev.subshell_delta_before,
                prev.subshell_delta_after,
                prev.nested_commands,
                prev.post_subshell_nested,
                prev.heredoc_bodies + ((body,) if body else ()),
                prev.unquoted_heredoc_bodies + ((body,) if (body and not is_quoted) else ()),
                prev.heredoc_truncated or truncated,
            )
    pending.clear()
    return pos


def tokenize_shell(
    command: str,
    *,
    depth: int = 0,
    max_heredoc_chars: int = _MAX_COMMAND_CHARS,
) -> list[ShellSegment]:
    """Split a POSIX shell command string into simple command segments."""
    segments: list[ShellSegment] = []
    cur_words: list[ShellWord] = []
    cur_parts: list[tuple[str, bool]] = []
    cur_nested: list[str] = []
    cur_heredocs: list[tuple[str, bool, bool]] = []
    next_redir = pending_hd = pending_hd_tabs = False
    next_redir_op = ""
    heredocs: list[tuple[int, str, bool, bool]] = []
    open_subshells = 0
    sub_budget = [max(4096, len(command) * 4)]

    def _flush_word() -> None:
        nonlocal cur_parts, next_redir, next_redir_op, pending_hd, pending_hd_tabs
        if cur_parts:
            word = ShellWord(tuple(cur_parts), is_redirect_target=next_redir, redirect_op=next_redir_op)
            if pending_hd:
                is_quoted = any(not unq for _, unq in word.parts)
                cur_heredocs.append((word.literal, pending_hd_tabs, is_quoted))
                pending_hd = pending_hd_tabs = False
            cur_words.append(word)
            cur_parts, next_redir, next_redir_op = [], False, ""

    def _flush_seg(sep: str, *, close_sub: int = 0) -> None:
        nonlocal cur_words, cur_nested, cur_heredocs, next_redir, next_redir_op, open_subshells
        _flush_word()
        target_idx = -1
        if (
            not open_subshells
            and not close_sub
            and segments
            and segments[-1].separator_after == ")"
            and (cur_words or cur_nested or sep)
            and all(w.is_redirect_target for w in cur_words)
        ):
            prev = segments[-1]
            target_idx = len(segments) - 1
            segments[-1] = ShellSegment(
                prev.words + tuple(cur_words),
                sep or prev.separator_after,
                prev.subshell_delta_before,
                prev.subshell_delta_after,
                prev.nested_commands,
                prev.post_subshell_nested + tuple((prev.subshell_delta_after, c) for c in cur_nested),
                prev.heredoc_bodies,
                prev.unquoted_heredoc_bodies,
                prev.heredoc_truncated,
            )
            cur_words, cur_nested = [], []
        elif cur_words or cur_nested or open_subshells:
            target_idx = len(segments)
            segments.append(ShellSegment(tuple(cur_words), sep, open_subshells, close_sub, tuple(cur_nested)))
            cur_words, cur_nested, open_subshells = [], [], 0
        elif close_sub and segments:
            prev = segments[-1]
            target_idx = len(segments) - 1
            segments[-1] = ShellSegment(
                prev.words, sep, prev.subshell_delta_before, prev.subshell_delta_after + close_sub,
                prev.nested_commands, prev.post_subshell_nested, prev.heredoc_bodies,
                prev.unquoted_heredoc_bodies, prev.heredoc_truncated,
            )
        if cur_heredocs:
            for delim, strip_tabs, is_quoted in cur_heredocs:
                heredocs.append((target_idx, delim, strip_tabs, is_quoted))
            cur_heredocs = []
        next_redir = False
        next_redir_op = ""

    i, n = 0, len(command)
    while i < n:
        ch = command[i]
        if ch in (" ", "\t", "\r"):
            _flush_word(); i += 1
        elif ch == "\n":
            _flush_seg("\n"); i += 1
            if heredocs:
                i = _collect_heredoc_bodies(command, i, heredocs, segments, max_body_chars=max_heredoc_chars)
        elif ch == "#" and not cur_parts:
            while i < n and command[i] != "\n":
                i += 1
        elif ch == "\\":
            if i + 1 < n:
                if command[i + 1] != "\n":
                    cur_parts.append((command[i + 1], False))
                i += 2
            else:
                cur_parts.append(("\\", False)); i += 1
        elif ch == "'":
            i += 1; start = i
            while i < n and command[i] != "'":
                i += 1
            cur_parts.append((command[start:i], False))
            i += 1 if i < n else 0
        elif ch == '"':
            i += 1; buf: list[str] = []
            while i < n and command[i] != '"':
                c2 = command[i]
                if c2 == "\\" and i + 1 < n and command[i + 1] in ('"', "\\", "$", "`", "\n"):
                    if command[i + 1] != "\n":
                        buf.append(command[i + 1])
                    i += 2
                elif c2 == "$" and i + 1 < n and command[i + 1] == "(":
                    inner, end_idx = _extract_dollar_paren(command, i + 2, sub_budget)
                    if inner is not None:
                        if depth < _MAX_RECURSION_DEPTH:
                            cur_nested.append(inner)
                        buf.append(command[i:end_idx]); i = end_idx
                    else:
                        buf.append(c2); i += 1
                elif c2 == "`":
                    inner, end_idx = _extract_backtick(command, i + 1, sub_budget)
                    if inner is not None:
                        if depth < _MAX_RECURSION_DEPTH:
                            cur_nested.append(inner)
                        buf.append(command[i:end_idx]); i = end_idx
                    else:
                        buf.append(c2); i += 1
                else:
                    buf.append(c2); i += 1
            cur_parts.append(("".join(buf), False))
            i += 1 if i < n else 0
        elif ch == "$" and i + 1 < n and command[i + 1] == "(":
            inner, end_idx = _extract_dollar_paren(command, i + 2, sub_budget)
            if inner is not None:
                if depth < _MAX_RECURSION_DEPTH:
                    cur_nested.append(inner)
                cur_parts.append((command[i:end_idx], False)); i = end_idx
            else:
                cur_parts.append((ch, True)); i += 1
        elif ch == "`":
            inner, end_idx = _extract_backtick(command, i + 1, sub_budget)
            if inner is not None:
                if depth < _MAX_RECURSION_DEPTH:
                    cur_nested.append(inner)
                cur_parts.append((command[i:end_idx], False)); i = end_idx
            else:
                cur_parts.append((ch, True)); i += 1
        elif ch == "(":
            _flush_seg("("); open_subshells += 1; i += 1
        elif ch == ")":
            _flush_seg(")", close_sub=1); i += 1
        elif ch == ";":
            sep = ";;" if i + 1 < n and command[i + 1] == ";" else ";"
            _flush_seg(sep); i += len(sep)
        elif ch == "&":
            if i + 1 < n and command[i + 1] == ">":
                _flush_word(); next_redir = True
                if i + 2 < n and command[i + 2] == ">":
                    next_redir_op = "&>>"
                    i += 3
                else:
                    next_redir_op = "&>"
                    i += 2
            else:
                sep = "&&" if i + 1 < n and command[i + 1] == "&" else "&"
                _flush_seg(sep); i += len(sep)
        elif ch == "|":
            sep = command[i : i + 2] if i + 1 < n and command[i + 1] in ("|", "&") else "|"
            _flush_seg(sep); i += len(sep)
        elif ch in (">", "<"):
            if cur_parts and all(u for _, u in cur_parts) and _FD_PREFIX_RE.match("".join(t for t, _ in cur_parts)):
                cur_parts = []
            else:
                _flush_word()
            if ch == "<" and command[i : i + 3] == "<<<":
                next_redir_op = "<<<"
                i += 3
            elif ch == "<" and command[i : i + 2] == "<<":
                strip_tabs = i + 2 < n and command[i + 2] == "-"
                next_redir_op = "<<-" if strip_tabs else "<<"
                i += 3 if strip_tabs else 2
                pending_hd, pending_hd_tabs = True, strip_tabs
            elif i + 1 < n and ((ch == ">" and command[i + 1] in (">", "|", "&")) or (ch == "<" and command[i + 1] in ("&", ">"))):
                next_redir_op = command[i : i + 2]
                i += 2
            else:
                next_redir_op = ch
                i += 1
            next_redir = True
        else:
            cur_parts.append((ch, True)); i += 1

    _flush_seg("")
    return segments


def unwrap_command_words(argv_words: list[ShellWord]) -> tuple[str, list[ShellWord]]:
    idx, n = 0, len(argv_words)
    while idx < n and argv_words[idx].is_env_assignment:
        idx += 1
    for _ in range(4):
        if idx >= n:
            return "", []
        exe = os.path.basename(argv_words[idx].literal)
        if exe not in _WRAPPER_SPECS:
            return exe, argv_words[idx:]
        val_opts, idx, seen_dur = _WRAPPER_SPECS[exe], idx + 1, exe != "timeout"
        while idx < n:
            lit = argv_words[idx].literal
            if lit == "--":
                idx += 1; break
            if exe == "env" and argv_words[idx].is_env_assignment:
                idx += 1
            elif lit.startswith("-") and len(lit) >= 2:
                idx += 2 if ("=" not in lit and lit in val_opts and idx + 1 < n) else 1
            elif not seen_dur:
                seen_dur, idx = True, idx + 1
            else:
                break
        while idx < n and argv_words[idx].is_env_assignment:
            idx += 1
    return ("", []) if idx >= n else (os.path.basename(argv_words[idx].literal), argv_words[idx:])


def extract_shell_dash_c(exe: str, cmd_words: list[ShellWord]) -> str | None:
    if exe not in _SHELL_INTERPRETERS or len(cmd_words) < 3:
        return None
    for i in range(1, len(cmd_words) - 1):
        lit = cmd_words[i].literal
        if lit == "--":
            break
        if lit == "-c" or (lit.startswith("-") and not lit.startswith("--") and "c" in lit[1:]):
            if cmd_words[i + 1].literal == "--":
                return cmd_words[i + 2].literal if i + 2 < len(cmd_words) else None
            return cmd_words[i + 1].literal
    return None


def is_value_taking_option(exe: str, token: str, *, subcommand: str | None = None) -> bool:
    if exe == "git":
        if subcommand is None:
            opts: frozenset[str] | None = _GIT_TOP_VALUE_OPTS
        elif subcommand == "grep":
            opts = _GIT_GREP_VALUE_OPTS
        else:
            return False
    else:
        opts = _VALUE_TAKING_OPTS_BY_CMD.get(exe)
    if not opts or "=" in token or not token.startswith("-") or len(token) < 2:
        return False
    if token in opts:
        return True
    if not token.startswith("--") and len(token) > 2 and token[1:].isalpha():
        return not any(("-" + ch) in opts for ch in token[1:-1]) and ("-" + token[-1]) in opts
    return False


def candidate_unguarded_globs(exe: str, cmd_words: list[ShellWord]) -> list[tuple[int, ShellWord, Any]]:
    """Collect bounded `(word_idx, word, compiled_matcher)` for unguarded globs before touching the FS."""
    option_end, expect_val = False, False
    subcommand: str | None = None
    out: list[tuple[int, ShellWord, Any]] = []
    for idx in range(1, len(cmd_words)):
        w = cmd_words[idx]
        lit = w.literal
        if expect_val:
            expect_val = False
            if not option_end and w.has_unquoted_glob:
                matcher = compile_word_glob_matcher(w.parts)
                if matcher is not None:
                    out.append((idx, w, matcher))
        elif not option_end:
            if lit == "--":
                option_end = True
            elif is_value_taking_option(exe, lit, subcommand=subcommand):
                expect_val = True
            elif exe == "git" and subcommand is None and not lit.startswith("-") and not w.has_unquoted_glob:
                subcommand = lit
            elif w.has_unquoted_glob:
                matcher = compile_word_glob_matcher(w.parts)
                if matcher is not None:
                    out.append((idx, w, matcher))
        if len(out) >= _MAX_CANDIDATE_GLOBS_PER_CMD:
            break
    return out


def collect_command_glob_candidates(
    command: str,
    *,
    _depth: int = 0,
) -> list[tuple[str, list[ShellWord], list[tuple[int, ShellWord, Any]]]]:
    """Collect all eligible `(exe, cmd_words, candidates)` across segments, `$(...)`, and `sh -c`."""
    if not command or len(command) > _MAX_COMMAND_CHARS or _depth > _MAX_RECURSION_DEPTH:
        return []
    out: list[tuple[str, list[ShellWord], list[tuple[int, ShellWord, Any]]]] = []
    for seg in tokenize_shell(command, depth=_depth):
        for inner in (*seg.nested_commands, *(c for _, c in seg.post_subshell_nested)):
            out.extend(collect_command_glob_candidates(inner, _depth=_depth + 1))
        exe, cmd_words = unwrap_command_words([w for w in seg.words if not w.is_redirect_target])
        if not exe or not cmd_words:
            continue
        nested_sh = extract_shell_dash_c(exe, cmd_words)
        if nested_sh is not None and _depth < _MAX_RECURSION_DEPTH:
            out.extend(collect_command_glob_candidates(nested_sh, _depth=_depth + 1))
        cands = candidate_unguarded_globs(exe, cmd_words)
        if cands:
            out.append((exe, cmd_words, cands))
    return out


def format_effective_token(tok: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in tok):
        return json.dumps(tok, ensure_ascii=True)
    if tok and not any(c.isspace() or c in "\"'`$&;|<>()\\" for c in tok):
        return tok
    if not any(c in '"\\$`' for c in tok):
        return f'"{tok}"'
    return json.dumps(tok, ensure_ascii=True)


def split_rendered_tokens(text: str) -> list[str] | None:
    """Split a rendered effective-command string into its literal token values (handling JSON/double quotes)."""
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] == " ":
            i += 1
        if i >= n:
            break
        if text[i] == '"':
            try:
                val, end = json.JSONDecoder().raw_decode(text, i)
            except ValueError:
                j = i + 1
                while j < n and text[j] != '"':
                    j += 1
                if j >= n:
                    return None
                val, end = text[i + 1 : j], j + 1
            if not isinstance(val, str) or (end < n and text[end] != " "):
                return None
            tokens.append(val)
            i = end
        else:
            j = i
            while j < n and text[j] != " ":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def effective_cmd_matches_template(
    eff: str,
    cmd_words: list[ShellWord],
    candidates: list[tuple[int, ShellWord, Any]],
    allowed_flags: set[str],
    step_budget: list[int],
    *,
    max_matches_per_glob: int = 16,
    max_sample_non_dash: int = 8,
) -> set[str] | None:
    """Verify `eff` matches `cmd_words` with valid glob expansions; return covered flags or `None`."""
    eff_tokens = split_rendered_tokens(eff)
    if not eff_tokens:
        return None
    if eff != " ".join(format_effective_token(t) for t in eff_tokens):
        return None
    cand_by_idx = {idx: (w, matcher) for idx, w, matcher in candidates}
    n_words, n_eff = len(cmd_words), len(eff_tokens)
    memo: dict[tuple[int, int, bool], frozenset[str] | None] = {}

    def _align(wi: int, ei: int, expanded_any: bool) -> frozenset[str] | None:
        key = (wi, ei, expanded_any)
        if key in memo:
            return memo[key]
        if wi == n_words:
            res = frozenset() if (expanded_any and ei == n_eff) else None
            memo[key] = res
            return res
        if ei >= n_eff:
            memo[key] = None
            return None
        w = cmd_words[wi]
        if wi not in cand_by_idx:
            res = _align(wi + 1, ei + 1, expanded_any) if eff_tokens[ei] == w.literal else None
            memo[key] = res
            return res
        _, matcher = cand_by_idx[wi]
        end = ei
        dash_seen: list[str] = []
        while end < n_eff and len(dash_seen) < max_matches_per_glob:
            tok = eff_tokens[end]
            if tok in allowed_flags and matcher(tok, step_budget) and (not dash_seen or tok > dash_seen[-1]):
                dash_seen.append(tok)
                end += 1
                tail = _align(wi + 1, end, True)
                if tail is not None:
                    res = frozenset(dash_seen) | tail
                    memo[key] = res
                    return res
            else:
                break
        if dash_seen:
            dash_set = frozenset(dash_seen)
            non_dash_count, cur = 0, end
            while cur < n_eff and non_dash_count < max_sample_non_dash:
                tok = eff_tokens[cur]
                if _SAMPLE_OVERFLOW_RE.match(tok):
                    tail = _align(wi + 1, cur + 1, True)
                    if tail is not None:
                        res = dash_set | tail
                        memo[key] = res
                        return res
                    break
                if tok.startswith("-") or tok.startswith(".") or "/" in tok or not matcher(tok, step_budget):
                    break
                non_dash_count += 1
                cur += 1
                tail = _align(wi + 1, cur, True)
                if tail is not None:
                    res = dash_set | tail
                    memo[key] = res
                    return res
            if cur < n_eff and _SAMPLE_OVERFLOW_RE.match(eff_tokens[cur]):
                tail = _align(wi + 1, cur + 1, True)
                if tail is not None:
                    res = dash_set | tail
                    memo[key] = res
                    return res
        res = _align(wi + 1, ei + 1, expanded_any) if eff_tokens[ei] == w.literal else None
        memo[key] = res
        return res

    matched = _align(0, 0, False)
    return set(matched) if matched is not None else None


def cd_target_word(cmd_words: list[ShellWord]) -> ShellWord | None:
    """Return the target directory word of a `cd` simple command, or `None` if unsupported."""
    args, idx = cmd_words[1:], 0
    while idx < len(args) and args[idx].literal in ("-L", "-P", "-e", "-@", "--"):
        lit = args[idx].literal
        idx += 1
        if lit == "--":
            break
    return args[idx] if idx == len(args) - 1 else None


def is_identity_cd(cmd_words: list[ShellWord]) -> bool:
    """True when `cd` targets `.` (or `./`, `./.`), preserving the current directory."""
    tw = cd_target_word(cmd_words)
    if tw is None or tw.has_unquoted_glob:
        return False
    parts = [p for p in tw.literal.split("/") if p]
    return bool(tw.literal) and not os.path.isabs(tw.literal) and bool(parts) and all(p == "." for p in parts)

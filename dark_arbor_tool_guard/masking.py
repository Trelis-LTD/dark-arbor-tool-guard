"""Mask credentials in a call before it goes to the hosted model.

Best effort: it looks for literal secrets, not variable references or code such as
`token = get_token()`. Masking must never hide part of a command from the model, so a call
that cannot be masked safely is not sent at all (`NotSent`).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

REDACTED = "[REDACTED]"
_KEY_SHAPES = (r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}"
               r"|tk_(?:live|test)_[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._-]{16,}")
SECRET_VAL_RE = re.compile(rf"(?i)(sk-[A-Za-z0-9_-]{{16,}}|{_KEY_SHAPES})")  # for the local log, where hiding too much is fine
# For hosted calls: `task-delete-production` is not a key.
_KEY_RE = re.compile(rf"(?i)(?<![A-Za-z0-9])(sk-(?=[A-Za-z0-9_-]{{0,200}}\d)[A-Za-z0-9_-]{{16,}}|{_KEY_SHAPES})")
_FIELD = (r"(?:api[_-]?key|access[_-]?key(?:[_-]?id)?|private[_-]?key|secret(?:[_-]?key)?|token|password|passwd"
          r"|passphrase|authorization|cookie)")
_OPTION_RE = re.compile(r"-[A-Za-z]|--[A-Za-z][\w-]*(?:=.*)?", re.S)
_ENV_LABEL_RE = re.compile(r"""\\?["']?[A-Z_][A-Z0-9_]*=\\?["']?""")
_BARE_TAIL_RE = re.compile(r"""(?:\\[^\w\s"'\\]|[^\s"'\\&;|<>`$(){}\[\]])*""")
_MASKED_NAME_RE = re.compile(r"""(?<![\w-])(\w[\w-]*)\\?["']?\s*[:=]\s*(?:(?:bearer|basic)\s+)?\\?["']?\[REDACTED\]""", re.I)
_FLAG_RE = re.compile(rf"--[\w.-]*{_FIELD}", re.I)
_ASSIGNMENT_RE = re.compile(rf"[\w-]*{_FIELD}=", re.I)
_SENSITIVE_KEY_RE = re.compile(_FIELD + r"\Z", re.I)
_PEM_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----.*?(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)", re.S)
_URL_LOGIN_RE = re.compile(r"""(?<=://)[^/\s?#'"<>@$:]*:[^/\s?#'"<>@$]+(?=@)""")
_NAMED_RE = re.compile(
    rf"""(?P<name>{_FIELD}\\?["']?|(?<!\S)--[\w.-]*{_FIELD})(?P<sep>\s*[:=]\s*|(?:\s|\\\r?\n)+)(?P<scheme>(?:bearer|basic)\s+)?"""
    r"""(?:(?P<quote>\\?["'])(?P<quoted>(?:(?!(?P=quote))(?:\\.|[^\\\r\n])){1,512})|(?P<bare>(?:\\[^\w\s"'\\]|[^\s"'\\&;|<>`$(){}\[\]]){1,512}))""",
    re.I,
)
_SHELL_SPLIT_RE = re.compile(r"(\s+|[;&|`<>(){}])")


# "password": "any text", also when the JSON is itself inside a string. Only used for context.
_QUOTED_FIELD_RE = re.compile(rf"""(?P<head>{_FIELD}\\*["']\s*:\s*)(?P<quote>\\*["'])(?P<value>.+?)(?P=quote)""", re.I | re.S)
_VARIABLE_RE = re.compile(r"(?:(?:bearer|basic)\s+)?\$\{?\w+\}?", re.I)


class NotSent(OSError):
    """Masking credentials would also have hidden part of the command, so the call stayed on this machine."""


def _looks_literal(value: str) -> bool:
    return len(value) >= 8 and bool(re.search(r"\d", value)) and bool(re.search(r"[A-Za-z]", value))


def _is_secret(value: str, *, quote: str, attached: bool, flag: bool) -> bool:
    value = value.replace("\\$", "#")  # an escaped dollar sign is literal text
    if "$(" in value and not quote.endswith("'"):
        return False  # a command, which the model must see
    if flag and not quote and (_OPTION_RE.fullmatch(value) or _ASSIGNMENT_RE.match(value)):
        return False  # another option or a NAME=VALUE, not this option's value
    literal = value if quote.endswith("'") else re.sub(r"\$(?:\{[^}]*\}|\w+)", "", value)  # text around variables
    if flag:
        return bool(re.search(r"\w", literal))  # `--password VALUE`: any literal text is the credential
    return attached and len(literal) >= 6 or _looks_literal(literal)


def _is_flag_value(previous: Any, value: Any) -> bool:
    """True for VALUE in an argument list such as ["--password", "VALUE"]."""
    return (isinstance(previous, str) and isinstance(value, str) and bool(_FLAG_RE.fullmatch(previous))
            and not _OPTION_RE.fullmatch(value) and _is_secret(value, quote="'", attached=False, flag=True))


def _mask_named(text: str) -> str:
    out, pos, start = [], 0, 0
    while m := _NAMED_RE.search(text, start):
        value = m["quoted"] or m["bare"]
        flag = m["name"].startswith("--")
        prose = not m["sep"].strip() and not flag  # "token abc"
        prose = prose or bool(re.search(r"\$\{\w*\Z", text[max(0, m.start() - 100):m.start()]))  # ${TOKEN:-command}
        attached = m["sep"] == "=" and not m["scheme"]  # NAME=VALUE: the name stays visible in the same word
        if prose or not _is_secret(value, quote=m["quote"] or "", attached=attached, flag=flag):
            start = m.end("name")  # leave this one, but check what follows: `-u TOKEN PASSWORD=...`
            continue
        group = "quoted" if m["quoted"] else "bare"
        out += [text[pos:m.start(group)], REDACTED]
        end = m.end(group)  # matches stop at 512 characters, so carry on to the end of a longer value
        pos = start = _BARE_TAIL_RE.match(text, end).end() if group == "bare" else max(end, text.find(m["quote"], end))
    return "".join(out) + text[pos:]


def mask_text(text: str) -> str:
    text = _PEM_RE.sub(REDACTED, text)
    text = _URL_LOGIN_RE.sub(REDACTED, text)
    return _KEY_RE.sub(REDACTED, _mask_named(text))


def mask(value: Any) -> Any:
    """Mask context, where there is no command to protect."""
    if isinstance(value, str):
        if value.lstrip()[:1] in ("{", "["):  # Codex transcripts hold tool arguments as JSON text
            try:
                parsed = json.loads(value)
                masked = mask(parsed)
                return value if masked == parsed else json.dumps(masked, ensure_ascii=False)
            except (ValueError, RecursionError):
                pass  # not JSON, or nested too deeply: treat it as plain text
        return mask_text(_QUOTED_FIELD_RE.sub(
            lambda m: m[0] if _VARIABLE_RE.fullmatch(m["value"]) else f"{m['head']}{m['quote']}{REDACTED}{m['quote']}", value))
    if isinstance(value, dict):
        return {k: REDACTED if isinstance(v, str) and v and _SENSITIVE_KEY_RE.search(str(k)) else mask(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [REDACTED if _is_flag_value(p, v) else mask(v) for p, v in zip([None, *value], value)]
    return value


def _only_hides_a_value(old: str, new: str) -> bool:
    shown = new.split(REDACTED)
    if all(a.endswith("://") and b.startswith("@") for a, b in zip(shown, shown[1:])):
        return True  # https://[REDACTED]@host
    if len(shown) != 2 or not _ENV_LABEL_RE.fullmatch(shown[0]):
        return False  # an option, label, path or file name: its value may be what the call acts on
    hidden = old[len(shown[0]):].rstrip("=\"'\\")
    return not re.search(r"[/,=]", hidden)  # a path or a list is something the model must see


def hides_command(original: str, masked: str) -> bool:
    """True unless each masked word still reads `ENV_NAME=[REDACTED]` or `scheme://[REDACTED]@host`."""
    before, after = _SHELL_SPLIT_RE.split(original), _SHELL_SPLIT_RE.split(masked)
    if before[1::2] != after[1::2]:
        return True  # a word or separator disappeared
    return any(old != new and not _only_hides_a_value(old, new) for old, new in zip(before[::2], after[::2]))


def _mask_action(value: Any, key: str = "") -> Any:
    if isinstance(value, str):
        if value and _SENSITIVE_KEY_RE.search(key) and not _VARIABLE_RE.fullmatch(value):
            if len(_SHELL_SPLIT_RE.split(value)) == 1:
                return REDACTED  # a one-word {"password": "..."} argument: its key stays visible
            raise NotSent(f"the {key} argument may be a credential or a command")
        masked = mask_text(value)
        if masked != value and hides_command(value, masked):
            raise NotSent("a credential could not be masked without hiding part of the command")
        return masked
    if isinstance(value, dict):
        return {k: _mask_action(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if any(_is_flag_value(p, v) for p, v in zip(value, value[1:])):
            raise NotSent("an argument may be a credential or a command")
        return [_mask_action(v) for v in value]
    return value


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):  # keep the key: {"TOKEN": "x"} sets TOKEN as much as "TOKEN=x" does
        return [text for k, v in value.items() for text in ([f"{k}={v}"] if isinstance(v, str) else _strings(v))]
    return [text for item in value for text in _strings(item)] if isinstance(value, (list, tuple)) else []


def mask_action(action: Any) -> Any:
    """Mask a proposed action, or raise `NotSent` if that would hide part of what it runs."""
    masked = _mask_action(action)
    texts = _strings(masked)
    # Compare last words ("token" for "my-token"), counted once so a long call stays fast.
    names = Counter(re.findall(r"\w+", name.lower())[-1] for text in texts for name in _MASKED_NAME_RE.findall(text))
    words = Counter(word for text in texts for word in re.findall(r"\w+", text.lower())) if names else {}
    for name, masked_uses in names.items():
        if words[name] > masked_uses:  # `TOKEN=whoami; "$TOKEN"`: the hidden value may be what runs
            raise NotSent(f"{name} is used again in this call, so its value cannot be hidden")
    return masked


def mask_example(example: dict[str, Any]) -> dict[str, Any]:
    try:
        return {k: mask_action(v) if k == "action" else mask(v) for k, v in example.items()}
    except RecursionError:
        raise NotSent("the call is nested too deeply to check for credentials") from None

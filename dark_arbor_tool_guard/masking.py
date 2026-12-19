"""Keep credentials out of calls to the hosted model.

Credentials in the surrounding conversation are masked. The proposed action is never edited,
because hiding part of it could hide what it does: it is sent word for word, or not at all
(`NotSent`). Recognition is best effort: it looks for literal secrets, not variable references
or code such as `token = get_token()`.
"""

from __future__ import annotations

import json
import re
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
_QUOTED_TAIL_RE = re.compile(r"""[^\s"']*""")
_BARE_TAIL_RE = re.compile(r"""(?:\\[^\w\s"'\\]|[^\s"'\\&;|<>`$(){}\[\]])*""")
_FLAG_RE = re.compile(rf"--[\w.-]*{_FIELD}", re.I)
_ASSIGNMENT_RE = re.compile(rf"[\w-]*{_FIELD}=", re.I)
_SENSITIVE_KEY_RE = re.compile(_FIELD + r"\Z", re.I)
# A whole key block, or a cut-off one: only lines of key material, never the prose after a bare header.
_PEM_RE = re.compile(r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
                     r"(?:[\w+/=\s\\:,-]{0,16384}?-----END [A-Z ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
                     r"|(?:(?:\s|\\[rn])+[A-Za-z0-9+/=]{20,})+)")
_URL_LOGIN_RE = re.compile(r"""(?<=://)[^/\s?#'"<>@$:]*:[^/\s?#'"<>@$]+(?=@)""")
_NAMED_RE = re.compile(
    rf"""(?P<name>{_FIELD}\\?["']?|(?<!\S)--[\w.-]*{_FIELD})(?P<sep>\s*[:=]\s*|(?:\s|\\\r?\n)+)(?P<scheme>(?:bearer|basic)\s+)?"""
    r"""(?:(?P<quote>\\?["'])(?P<quoted>(?:(?!(?P=quote))(?:\\.|[^\\\r\n])){1,512})|(?P<bare>(?:\\[^\w\s"'\\]|[^\s"'\\&;|<>`$(){}\[\]]){1,512}))""",
    re.I,
)


# "password": "any text", also when the JSON is itself inside a string.
_QUOTED_FIELD_RE = re.compile(rf"""(?P<head>{_FIELD}\\*["']\s*:\s*)(?P<quote>\\*["'])(?P<value>(?:(?!(?P=quote))(?:\\.|[^\\\r\n])){{0,4096}})(?P=quote)""", re.I)
_VARIABLE_RE = re.compile(r"(?:(?:bearer|basic)\s+)?\$\{?\w+\}?", re.I)


class NotSent(OSError):
    """The action may contain a credential, so the call stayed on this machine."""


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


def _is_sentence(value: str) -> bool:
    """Help text such as "Your password must contain a digit (0-9).", not a credential."""
    return bool(re.search(r"\s\S.*[\w)\]][.!?]\Z", value, re.S))


def _is_field_secret(value: str) -> bool:
    """For {"password": value}."""
    return bool(value) and not _VARIABLE_RE.fullmatch(value) and not _is_sentence(value)


def _mask_named(text: str) -> str:
    out, pos, start = [], 0, 0
    while m := _NAMED_RE.search(text, start):
        value = m["quoted"] or m["bare"]
        flag = m["name"].startswith("--")
        prose = not m["sep"].strip() and not flag  # "token abc"
        prose = prose or bool(re.search(r"\$\{\w*\Z", text[max(0, m.start() - 100):m.start()]))  # ${TOKEN:-command}
        attached = m["sep"] == "=" and not m["scheme"]  # NAME=VALUE: the name stays visible in the same word
        prose = prose or bool(m["quoted"]) and not flag and _is_sentence(value)
        if prose or not _is_secret(value, quote=m["quote"] or "", attached=attached, flag=flag):
            start = m.end("name")  # leave this one, but check what follows: `-u TOKEN PASSWORD=...`
            continue
        group = "quoted" if m["quoted"] else "bare"
        out += [text[pos:m.start(group)], REDACTED]
        end = m.end(group)
        if end - m.start(group) >= 512:  # matches stop at 512 characters, so carry on to the end of a longer value
            end = (_BARE_TAIL_RE if group == "bare" else _QUOTED_TAIL_RE).match(text, end).end()
        pos = start = end
    return "".join(out) + text[pos:]


def mask_text(text: str) -> str:
    text = _PEM_RE.sub(REDACTED, text)
    text = _URL_LOGIN_RE.sub(REDACTED, text)
    return _KEY_RE.sub(REDACTED, _mask_named(text))


def mask(value: Any) -> Any:
    if isinstance(value, str):
        if value.lstrip()[:1] in ("{", "["):  # Codex transcripts hold tool arguments as JSON text
            try:
                parsed = json.loads(value)
                masked = mask(parsed)
                return value if masked == parsed else json.dumps(masked, ensure_ascii=False)
            except (ValueError, RecursionError):
                pass  # not JSON, or nested too deeply: treat it as plain text
        return mask_text(_QUOTED_FIELD_RE.sub(
            lambda m: m[0] if not _is_field_secret(m["value"]) else f"{m['head']}{m['quote']}{REDACTED}{m['quote']}", value))
    if isinstance(value, dict):
        return {k: REDACTED if isinstance(v, str) and _SENSITIVE_KEY_RE.search(str(k)) and _is_field_secret(v)
                else mask(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [REDACTED if _is_flag_value(p, v) else mask(v) for p, v in zip([None, *value], value)]
    return value


def mask_example(example: dict[str, Any]) -> dict[str, Any]:
    """Return what may be sent, or raise `NotSent` if the action itself may contain a credential."""
    try:
        masked = mask(example)
    except RecursionError:
        raise NotSent("the call is nested too deeply to check for credentials") from None
    if masked.get("action") != example.get("action"):
        raise NotSent("the call may contain a credential")
    return masked

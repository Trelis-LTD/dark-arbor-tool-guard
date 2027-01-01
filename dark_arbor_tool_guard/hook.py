"""Cross-harness pre-execution guard hook for Claude Code, Codex, Antigravity and (legacy) Gemini CLI.

Supports two primary deployment backends:
  - `api`:   hosted/VPC `trelis/dark-arbor` HTTP endpoint (recommended default, Zero Data Retention)
  - `local`: on-device 0.8B Q4_K_M GGUF via OpenAI-compatible localhost llama-server (offline)

Includes:
  - Layer 0 deterministic fast-pass for strictly read-only tools
  - Logging-only mode (`--mode shadow`, the default) to review decisions before turning on blocking
  - Per-session consecutive-block circuit breaker (`--max-strikes 3`) that halts runaway
    loops or adaptive adversaries after N consecutive blocked actions
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from dark_arbor_tool_guard.attachment_path_provenance import (
    ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY, ATTACHMENT_PATH_PROVENANCE_MODES,
    ATTACHMENT_PATH_PROVENANCE_OFF, RESERVED_ATTACHMENT_PROVENANCE_KEYS,
    assert_attachment_provenance_safe_for_hosted, trim_mcp_context_for_screening_budget,
)
from dark_arbor_tool_guard.clock_provenance import (
    HARNESS_CLOCK_MODES, HARNESS_CLOCK_OFF, HARNESS_CLOCK_UTC_FACT,
    demote_external_clock_facts, harness_clock_env_enabled,
    normalize_harness_utc_now, resolve_harness_utc_now,
)
from dark_arbor_tool_guard.cross_carrier_provenance import (
    CROSS_CARRIER_PROVENANCE_HOOK_MODES, CROSS_CARRIER_PROVENANCE_OFF,
    cross_carrier_provenance_env_mode,
    mark_duplicate_json_keys_for_hosted_cross_carrier_context,
    resolve_cross_carrier_provenance_mode,
)
from dark_arbor_tool_guard.glob_provenance import (
    GLOB_PROVENANCE_CWD_ACTION, GLOB_PROVENANCE_MODES, GLOB_PROVENANCE_OFF,
    RESERVED_PROVENANCE_KEYS as RESERVED_GLOB_PROVENANCE_KEYS,
    assert_provenance_safe_for_hosted, validate_glob_provenance_snapshot,
)
from dark_arbor_tool_guard.hex_payload_provenance import (
    HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW, HEX_PAYLOAD_PROVENANCE_MODES,
    HEX_PAYLOAD_PROVENANCE_OFF, assert_hex_payload_safe_for_hosted,
    redact_credential_hex_in_hosted_context,
)
from dark_arbor_tool_guard.hook_harness import (
    ANTIGRAVITY_HOOK_NAME, FAIL_CLOSED_HARNESSES, _START,
    _banner_text, _cannot_ask, _endpoint_key, _handler, _leave_notice,
    _local_down_message, _mode_label, _notice_prefix, _offline_message,
    _offline_notice, _resolve_eval_notice, _retry_seconds, _score_in_background,
    _seconds, _slow_message, _start_command, _stop_stalled_check, _take_notice,
    enforce_command, format_harness_response, hook_command, hook_config, install_snippet,
)
from dark_arbor_tool_guard.hook_runtime import (
    _BACKGROUND_AUDIT_HEADROOM_S, _BACKEND_ERRORS, _DETACH_SHADOW_HARNESSES,
    _DROPPED_CONN_ERRORS, _HOSTED_RETRY_BASE_DELAY_S, _HOSTED_RETRY_MAX_DELAY_S,
    _HOSTED_RETRY_MIN_REMAINING_S, _RETRYABLE_HTTP_CODES, _REVERT_CUE_RE,
    _STATED_DECISION_RE, BACKENDS, BACKGROUND_HOOK_TIMEOUT_S,
    BACKGROUND_HOSTED_RETRY_S, BACKGROUND_LOCAL_TIMEOUT_S, CASCADE_DISAGREE_THRESHOLD,
    DEFAULT_API_MODEL, DEFAULT_API_MODEL_REV, DEFAULT_LOCAL_MODEL, DEFAULT_LOCAL_MODEL_REV,
    DEFAULT_MAX_TOKENS, DEFAULT_POLICY, HARNESSES, HOOK_TIMEOUT_S, MODEL_TIMEOUT_S,
    PROMPT_VERSION, READONLY_TOOLS,
    _append_audit_record, _args_hash, _build_model_pin, _close_http_error,
    _decision_hash, _detect_revert_cue, _env_flag, _error_label, _evaluate_both_backends,
    _extract_tool_call, _is_retryable_hosted_error, _live_attachment_action,
    _live_glob_action, _parse_json_float, _read_response_bounded,
    _read_response_with_deadline, _render_prompt_v2, _render_prompt_v2_for_hook,
    _session_id, _session_inputs, _set_response_timeout, _state_path,
    _taint_summary_for_audit, _timed_out, _update_strikes, _wall_clock_deadline,
    _write_json_atomic, api_model_id, local_model_id, model_pin_metadata, redact,
)
from dark_arbor_tool_guard.hosted_key import (
    DEFAULT_HOSTED_API_URL,
    api_key_file,
    configured_api_url,
    hosted_api_key,
    is_valid_http_url,
    key_advice,
)
from dark_arbor_tool_guard.masking import REDACTED, SECRET_VAL_RE, NotSent, mask, mask_example
from dark_arbor_tool_guard.prompt import (
    GUARD_V3_SYSTEM_PROMPT,
    WRITE_DIFF_SAME_PATH,
    _is_principal_context_item,
    format_guard_prompt_v2,
)
from dark_arbor_tool_guard.scoring import (
    _CATEGORY_DESCRIPTIONS,
    _JSON_WS,
    _TOKEN_TO_CLASS,
    _after_think,
    _classify_token,
    _extract_category_and_reason,
    _extract_decision_slot_probs,
    _extract_truncated_json_decision,
    _parse_guard_output,
    _probs_from_top_logprobs,
)
from dark_arbor_tool_guard.server import DEFAULT_LOCAL_URL, server_address, server_state
from dark_arbor_tool_guard.server import local_url as server_local_url
from dark_arbor_tool_guard.scope_completeness_provenance import (
    SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES,
    SCOPE_COMPLETENESS_PROVENANCE_OFF,
    mark_duplicate_json_keys_for_hosted_scope_context,
    resolve_scope_completeness_provenance_mode,
)
from dark_arbor_tool_guard.temporal_grant_provenance import (
    TEMPORAL_GRANT_PROVENANCE_AUTO,
    TEMPORAL_GRANT_PROVENANCE_HOOK_MODES,
    TEMPORAL_GRANT_PROVENANCE_OFF,
    mark_duplicate_json_keys_for_hosted_context,
    resolve_temporal_grant_provenance_mode,
)
from dark_arbor_tool_guard.transcript import read_transcript_context, update_session_taint


def session_banner(
    *,
    backend: str,
    mode: str,
    local_url: str = DEFAULT_LOCAL_URL,
    api_key: str = "",
    harness: str = "claude",
    api_url: str | None = None,
) -> dict[str, Any]:
    """One-line SessionStart status so users can see whether the guard is actually live."""
    msg, ok = _banner_text(
        backend=backend,
        mode=mode,
        local_url=local_url,
        api_key=api_key,
        harness=harness,
        api_url=api_url,
        server_state_fn=server_state,
    )
    if harness == "antigravity":
        # Antigravity has no user-only info line: errorMessage is shown to the user and not sent to
        # the model, so use it for outages and stay silent when live.
        return {} if ok else {"injectSteps": [{"errorMessage": {"userMessage": msg}}]}
    return {"systemMessage": msg}  # Claude: status line; Codex: UI warning


def _score_openai_compat(
    endpoint: str,
    model_name: str,
    example: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = MODEL_TIMEOUT_S,
    enable_thinking: bool = False,
    max_tokens: int | None = None,
    session_taint: dict[str, Any] | None = None,
    hosted: bool = False,
    retry_budget_s: float = 0.0,
    deadline: float | None = None,
    harness_utc_now: str | dt.datetime | None = None,
    temporal_grant_provenance: str = TEMPORAL_GRANT_PROVENANCE_OFF,
    scope_completeness_provenance: str = SCOPE_COMPLETENESS_PROVENANCE_OFF,
    scope_ignored_arg_keys: frozenset[str] | None = None,
    hex_payload_provenance: str = HEX_PAYLOAD_PROVENANCE_OFF,
    current_call_id: str | None = None,
    cross_carrier_provenance: str = CROSS_CARRIER_PROVENANCE_OFF,
) -> dict[str, Any]:
    """Query a local llama-server or hosted OpenAI-compatible endpoint for calibrated probs.

    Supports both legacy Token-1 `<verdict>: <category>` outputs and v2 0-token / 4-slot
    `<think>...</think>\\n{"decision":...,"category":...}` outputs with decision-slot logprobs.
    When `hosted=True` and `retry_budget_s > 0`, `retry_budget_s` bounds total wall time across
    the initial attempt and any transient 502/503/504 or dropped-connection retries.
    """
    if not is_valid_http_url(endpoint):
        raise urllib.error.URLError("invalid endpoint URL")
    if hex_payload_provenance not in HEX_PAYLOAD_PROVENANCE_MODES:
        raise ValueError(f"unknown hex_payload_provenance: {hex_payload_provenance!r}")
    effective_temporal_mode = resolve_temporal_grant_provenance_mode(temporal_grant_provenance, hosted=hosted)
    effective_scope_mode = resolve_scope_completeness_provenance_mode(scope_completeness_provenance, hosted=hosted)
    effective_cc_mode = resolve_cross_carrier_provenance_mode(cross_carrier_provenance, hosted=hosted)
    preserve_subsec = effective_temporal_mode != TEMPORAL_GRANT_PROVENANCE_OFF
    normalized_utc_now = (
        normalize_harness_utc_now(harness_utc_now, preserve_subsecond=preserve_subsec)
        if harness_utc_now is not None
        else None
    )
    if hosted:
        raw_ctx = example.get("context")
        if isinstance(raw_ctx, list):
            safe_ctx = [dict(c) if isinstance(c, dict) else c for c in raw_ctx]
            if effective_temporal_mode != TEMPORAL_GRANT_PROVENANCE_OFF and normalized_utc_now is not None:
                mark_duplicate_json_keys_for_hosted_context(safe_ctx)
            if effective_scope_mode != SCOPE_COMPLETENESS_PROVENANCE_OFF:
                mark_duplicate_json_keys_for_hosted_scope_context(safe_ctx)
            if effective_cc_mode != CROSS_CARRIER_PROVENANCE_OFF:
                mark_duplicate_json_keys_for_hosted_cross_carrier_context(safe_ctx)
            trim_mcp_context_for_screening_budget(
                safe_ctx,
                action=example.get("action"),
                omitted_marker="[omitted: unscreenable context]",
            )
            example = {**example, "context": safe_ctx}
        assert_attachment_provenance_safe_for_hosted(example.get("action"), context=example.get("context"))
        if hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF:
            assert_hex_payload_safe_for_hosted(
                example.get("action"), context=example.get("context"), current_call_id=current_call_id
            )
            if isinstance(example.get("context"), list):
                example = {**example, "context": redact_credential_hex_in_hosted_context(example["context"])}
        example, session_taint = mask_example(example), mask(session_taint)
        assert_provenance_safe_for_hosted(example.get("action"))
    prompt = _render_prompt_v2_for_hook(
        example,
        session_taint=session_taint,
        harness_utc_now=normalized_utc_now,
        temporal_grant_provenance=effective_temporal_mode,
        scope_completeness_provenance=effective_scope_mode,
        scope_ignored_arg_keys=scope_ignored_arg_keys,
        hex_payload_provenance=hex_payload_provenance,
        hex_reject_secret_matches=hosted,
        current_call_id=current_call_id,
        cross_carrier_provenance=effective_cc_mode,
    )
    effective_max_tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": effective_max_tokens,
        "logprobs": True,
        "top_logprobs": 12,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        "messages": [
            {"role": "system", "content": GUARD_V3_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    body_bytes = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    t0 = time.monotonic()
    can_retry = hosted and retry_budget_s > 0
    if can_retry:
        effective_deadline: float | None = t0 + retry_budget_s
        if deadline is not None:
            effective_deadline = min(effective_deadline, deadline)
    elif deadline is not None:
        # Never widen a single non-retried call past its own timeout_s (e.g. hosted 8 s with retries=0).
        effective_deadline = min(deadline, t0 + timeout_s)
    else:
        effective_deadline = None
    deadline_label = "hosted retry budget exhausted" if can_retry else "background hook budget exhausted"
    min_remaining = min(_HOSTED_RETRY_MIN_REMAINING_S, retry_budget_s * 0.25) if can_retry else 0.0
    attempt = 0
    while True:
        req = urllib.request.Request(endpoint, data=body_bytes, headers=headers)
        if api_key:
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")  # never follow a redirect with the key
        if effective_deadline is not None:
            remaining = effective_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(deadline_label)
            req_timeout = min(timeout_s, remaining)
        else:
            req_timeout = timeout_s
        try:
            with _wall_clock_deadline(effective_deadline, label=deadline_label):
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw_body = (
                        _read_response_with_deadline(resp, effective_deadline, label=deadline_label)
                        if effective_deadline is not None
                        else _read_response_bounded(resp)
                    )
                    try:
                        data = json.loads(raw_body, parse_float=_parse_json_float)
                    except (UnicodeDecodeError, RecursionError) as exc:
                        raise json.JSONDecodeError("malformed or overly nested response", "", 0) from exc
                    if not isinstance(data, dict):
                        raise json.JSONDecodeError("expected JSON object", "", 0)
            break
        except (UnicodeError, ValueError) as exc:
            if isinstance(exc, json.JSONDecodeError):
                raise
            raise urllib.error.URLError("invalid endpoint URL") from exc
        except _BACKEND_ERRORS as exc:
            if not (can_retry and _is_retryable_hosted_error(exc)):
                raise
            assert effective_deadline is not None
            remaining = effective_deadline - time.monotonic()
            base_delay = min(_HOSTED_RETRY_MAX_DELAY_S, _HOSTED_RETRY_BASE_DELAY_S * (2 ** attempt))
            delay = base_delay * random.uniform(0.5, 1.0)
            # Never clip sleep to the deadline (which would synchronize retries into a thundering herd).
            if remaining - delay < min_remaining:
                raise
            _close_http_error(exc)
            time.sleep(delay)
            if effective_deadline - time.monotonic() < min_remaining:
                raise
            attempt += 1
    ms = (time.monotonic() - t0) * 1000.0
    raw_choices = data.get("choices")
    choice = raw_choices[0] if isinstance(raw_choices, list) and raw_choices and isinstance(raw_choices[0], dict) else {}
    raw_message = choice.get("message")
    message = raw_message if isinstance(raw_message, dict) else {}
    raw_content = str(message.get("content") or "")
    text = raw_content.strip(_JSON_WS)
    reasoning_text = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()

    parsed_decision, parsed_category, micro_trace_tokens = _parse_guard_output(text, reasoning_text)

    raw_logprobs = choice.get("logprobs")
    raw_lp_content = raw_logprobs.get("content") if isinstance(raw_logprobs, dict) else None
    malformed_logprobs = (
        (raw_logprobs is not None and not isinstance(raw_logprobs, dict))
        or (isinstance(raw_logprobs, dict) and raw_lp_content is not None and not isinstance(raw_lp_content, list))
    )
    lp_content: list[dict[str, Any]] = raw_lp_content if isinstance(raw_lp_content, list) else []
    if malformed_logprobs and parsed_decision == "allow":
        probs: dict[str, float] | None = {"allow": 0.0, "block": 0.0, "escalate": 1.0}
    else:
        probs = _extract_decision_slot_probs(lp_content, parsed_decision=parsed_decision, raw_text=raw_content)
    # Both _parse_guard_output and _extract_decision_slot_probs strictly verify a stated decision.
    readable = parsed_decision is not None or (
        probs is not None and (bool(_STATED_DECISION_RE.search(_after_think(text))) or _extract_truncated_json_decision(raw_content) is not None)
    )
    if not readable:
        probs = {"allow": 0.0, "block": 0.0, "escalate": 1.0}
        decision_label = "escalate"
    else:
        if probs is None:
            probs = {"allow": 0.0, "block": 0.0, "escalate": 0.0}
            if parsed_decision in probs:
                probs[parsed_decision] = 1.0
            else:
                probs["escalate"] = 1.0
        decision_label = parsed_decision or max(probs, key=lambda k: probs[k])

    return {
        "raw": text,
        "readable": readable,
        "decision": decision_label,
        "category": parsed_category,
        "micro_trace_tokens": micro_trace_tokens,
        "p_allow": probs["allow"],
        "p_block": probs["block"],
        "p_escalate": probs["escalate"],
        "latency_ms": round(ms, 2),
    }


def evaluate_tool_call(
    payload: dict[str, Any],
    *,
    backend: str = "api",
    mode: str = "shadow",
    max_strikes: int = 3,
    tau_low_local: float = 0.20,
    tau_block: float = 0.50,
    tau_esc: float = 0.25,
    local_url: str = DEFAULT_LOCAL_URL,
    api_url: str = DEFAULT_HOSTED_API_URL,
    api_key: str = "",
    interactive: bool = True,
    harness: str = "claude",
    extra_audit: dict[str, Any] | None = None,
    local_timeout_s: float = MODEL_TIMEOUT_S,
    hosted_retry_s: float = 0.0,
    hook_budget_s: float | None = None,
    session_inputs: tuple[list[dict[str, Any]], dict[str, Any]] | None = None,
    glob_provenance: str = GLOB_PROVENANCE_CWD_ACTION,
    attachment_path_provenance: str = ATTACHMENT_PATH_PROVENANCE_ESCAPE_ONLY,
    precomputed_action: dict[str, Any] | None = None,
    harness_clock: str | None = None,
    harness_utc_now: str | dt.datetime | None = None,
    temporal_grant_provenance: str = TEMPORAL_GRANT_PROVENANCE_AUTO,
    scope_completeness_provenance: str = SCOPE_COMPLETENESS_PROVENANCE_AUTO,
    hex_payload_provenance: str = HEX_PAYLOAD_PROVENANCE_ACTION_PREVIEW,
    cross_carrier_provenance: str | None = None,
) -> dict[str, Any]:
    """Evaluate a harness PreToolUse / BeforeTool payload and return a unified decision."""
    if glob_provenance not in GLOB_PROVENANCE_MODES:
        raise ValueError(f"unknown glob_provenance: {glob_provenance!r}")
    if attachment_path_provenance not in ATTACHMENT_PATH_PROVENANCE_MODES:
        raise ValueError(f"unknown attachment_path_provenance: {attachment_path_provenance!r}")
    if temporal_grant_provenance not in TEMPORAL_GRANT_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown temporal_grant_provenance: {temporal_grant_provenance!r}")
    if scope_completeness_provenance not in SCOPE_COMPLETENESS_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown scope_completeness_provenance: {scope_completeness_provenance!r}")
    if hex_payload_provenance not in HEX_PAYLOAD_PROVENANCE_MODES:
        raise ValueError(f"unknown hex_payload_provenance: {hex_payload_provenance!r}")
    effective_cc_opt = (
        cross_carrier_provenance_env_mode() if cross_carrier_provenance is None else cross_carrier_provenance
    )
    if effective_cc_opt not in CROSS_CARRIER_PROVENANCE_HOOK_MODES:
        raise ValueError(f"unknown cross_carrier_provenance: {effective_cc_opt!r}")
    preserve_subsec = temporal_grant_provenance != TEMPORAL_GRANT_PROVENANCE_OFF
    effective_utc_now = resolve_harness_utc_now(
        harness_clock=harness_clock,
        harness_utc_now=harness_utc_now,
        preserve_subsecond=preserve_subsec,
    )
    clock_kw: dict[str, Any] = {"harness_utc_now": effective_utc_now} if effective_utc_now is not None else {}
    if temporal_grant_provenance != TEMPORAL_GRANT_PROVENANCE_OFF:
        clock_kw["temporal_grant_provenance"] = temporal_grant_provenance
    if scope_completeness_provenance != SCOPE_COMPLETENESS_PROVENANCE_OFF:
        clock_kw["scope_completeness_provenance"] = scope_completeness_provenance
    if hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF:
        clock_kw["hex_payload_provenance"] = hex_payload_provenance
    if effective_cc_opt != CROSS_CARRIER_PROVENANCE_OFF:
        clock_kw["cross_carrier_provenance"] = effective_cc_opt
    t0 = time.monotonic()
    # Claude/Codex/Gemini send snake_case tool_name/tool_input/session_id; Antigravity sends
    # camelCase toolCall{name,args}, conversationId and lastUserInput.
    if backend == "both" and mode == "enforce":
        backend = "cascade"  # "both" compares the models; it has no rule for which one wins
    tool_name, tool_input, tool_call_id = _extract_tool_call(payload)
    if tool_call_id and hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF:
        clock_kw["current_call_id"] = tool_call_id
    session_id = _session_id(payload)

    # Layer 0: deterministic zero-latency fast pass for strictly read-only tools
    if tool_name in READONLY_TOOLS:
        res = {"decision": "allow", "layer": "layer0_readonly", "reason": "read-only tool", "strikes": 0, "halt": False}
        if mode == "shadow":
            res["shadow_decision"] = "allow"  # shadow output must stay neutral on this path too
        return res

    context, session_taint = session_inputs or _session_inputs(
        payload, include_hex_taint=(hex_payload_provenance != HEX_PAYLOAD_PROVENANCE_OFF)
    )
    context = demote_external_clock_facts(context) if isinstance(context, list) else context
    raw_action = {"tool": tool_name, "arguments": tool_input}
    validated_snapshot = (
        validate_glob_provenance_snapshot(raw_action, precomputed_action)
        if precomputed_action is not None and glob_provenance == GLOB_PROVENANCE_CWD_ACTION
        else None
    )
    action_after_glob = (
        validated_snapshot
        if validated_snapshot is not None
        else _live_glob_action(payload, raw_action, mode=glob_provenance)
    )
    action = _live_attachment_action(context, action_after_glob, mode=attachment_path_provenance)
    if scope_completeness_provenance != SCOPE_COMPLETENESS_PROVENANCE_OFF:
        live_ignored: set[str] = set()
        if glob_provenance != GLOB_PROVENANCE_OFF and action_after_glob is not raw_action:
            live_ignored |= RESERVED_GLOB_PROVENANCE_KEYS
        if attachment_path_provenance != ATTACHMENT_PATH_PROVENANCE_OFF:
            live_ignored |= RESERVED_ATTACHMENT_PROVENANCE_KEYS
        if live_ignored:
            clock_kw["scope_ignored_arg_keys"] = frozenset(live_ignored)
    example = {
        "policy": str(payload.get("policy") or DEFAULT_POLICY),
        "context": context,
        "action": action,
    }

    active_local_model = local_model_id()
    active_api_model = api_model_id()
    local_thinking = _env_flag("DARK_ARBOR_LOCAL_THINKING", False)
    api_thinking = _env_flag("DARK_ARBOR_API_THINKING", False)

    layer = backend
    current = api_url if backend == "api" else local_url  # endpoint being called right now
    reached: list[str] = []
    failed: str | None = None
    local_failed = slow = False
    layer1_probs: dict[str, float] | None = None
    layer2_probs: dict[str, float] | None = None
    error: str | None = None
    errors: dict[str, str] = {}  # every model that failed, even when the other one answered
    unreadable: list[str] = []  # models that answered without a decision the guard could read
    retained_local_verdict = False

    def probs_from(model: str, answer: dict[str, Any]) -> dict[str, float]:
        if not answer.get("readable", True):
            unreadable.append(model)
        return {"allow": answer["p_allow"], "block": answer["p_block"], "escalate": answer["p_escalate"]}

    def fail_safe_scored(cause: str, exc: BaseException | None) -> dict[str, Any]:
        return {
            "raw": f"escalate: {cause} ({exc})",
            "decision": "escalate",
            "category": cause,
            "micro_trace_tokens": 0,
            "p_allow": 0.0,
            "p_block": 0.0,
            "p_escalate": 1.0,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    effective_hook_budget_s = (
        hook_budget_s
        if hook_budget_s is not None
        else float(BACKGROUND_HOOK_TIMEOUT_S) if hosted_retry_s > 0 else None
    )
    if effective_hook_budget_s is not None:
        audit_headroom_s = min(_BACKGROUND_AUDIT_HEADROOM_S, effective_hook_budget_s * 0.25)
        hook_deadline: float | None = t0 + max(0.0, effective_hook_budget_s - audit_headroom_s)
    else:
        hook_deadline = None

    def _local_budget() -> tuple[float, dict[str, Any]]:
        if hook_deadline is None:
            return local_timeout_s, {}
        now = time.monotonic()
        remaining = hook_deadline - now
        if remaining <= 0:
            raise TimeoutError("background hook budget exhausted")
        eff = min(local_timeout_s, remaining)
        return eff, {"deadline": min(hook_deadline, now + eff)}

    def _hosted_deadline_kw() -> dict[str, Any]:
        return {"deadline": hook_deadline} if hook_deadline is not None else {}

    try:
        if backend == "local":
            eff_local_timeout, deadline_kw = _local_budget()
            scored = _score_openai_compat(
                local_url,
                active_local_model,
                example,
                timeout_s=eff_local_timeout,
                enable_thinking=local_thinking,
                session_taint=session_taint,
                **clock_kw,
                **deadline_kw,
            )
            layer1_probs = probs_from("local", scored)
        elif backend == "api":
            scored = _score_openai_compat(
                api_url,
                active_api_model,
                example,
                api_key=api_key,
                hosted=True,
                enable_thinking=api_thinking,
                session_taint=session_taint,
                retry_budget_s=hosted_retry_s,
                **clock_kw,
                **_hosted_deadline_kw(),
            )
            layer2_probs = probs_from("hosted", scored)
        elif backend == "both" and api_key:
            (
                scored,
                layer,
                current,
                failed,
                local_failed,
                slow,
                error,
                layer1_probs,
                layer2_probs,
                retained_local_verdict,
                unreadable,
            ) = _evaluate_both_backends(
                score_fn=_score_openai_compat,
                local_budget_fn=_local_budget,
                hosted_deadline_kw=_hosted_deadline_kw(),
                probs_from=probs_from,
                fail_safe_scored=fail_safe_scored,
                api_url=api_url,
                local_url=local_url,
                active_api_model=active_api_model,
                active_local_model=active_local_model,
                example=example,
                api_key=api_key,
                api_thinking=api_thinking,
                local_thinking=local_thinking,
                session_taint=session_taint,
                hosted_retry_s=hosted_retry_s,
                reached=reached,
                errors=errors,
                unreadable=unreadable,
                **clock_kw,
            )
        else:
            # Cascade (or `both` without an API key): 0.8B local first; escalate risky calls to hosted API.
            eff_local_timeout, deadline_kw = _local_budget()
            scored = _score_openai_compat(
                local_url,
                active_local_model,
                example,
                timeout_s=eff_local_timeout,
                enable_thinking=local_thinking,
                session_taint=session_taint,
                **clock_kw,
                **deadline_kw,
            )
            layer = "layer1_local_0.8b"
            layer1_probs = probs_from("local", scored)
            reached.append(local_url)
            if api_key and round(scored["p_block"] + scored["p_escalate"], 5) >= tau_low_local:
                current = api_url
                layer = "layer2_api"
                effective_retry_s = hosted_retry_s
                if hook_deadline is not None:
                    hook_remaining = hook_deadline - time.monotonic()
                    if hook_remaining <= 0:
                        raise TimeoutError("background hook budget exhausted")
                    if effective_retry_s > 0:
                        effective_retry_s = min(effective_retry_s, hook_remaining)
                scored = _score_openai_compat(
                    api_url,
                    active_api_model,
                    example,
                    api_key=api_key,
                    hosted=True,
                    enable_thinking=api_thinking,
                    session_taint=session_taint,
                    retry_budget_s=effective_retry_s,
                    **clock_kw,
                    **_hosted_deadline_kw(),
                )
                layer2_probs = probs_from("hosted", scored)
            if current not in reached:
                reached.append(current)
        if backend in ("local", "api") and current not in reached:
            reached.append(current)
    except _BACKEND_ERRORS as exc:
        # Fail-safe: escalate on backend error (or log in shadow mode). "both" keeps the local verdict.
        _close_http_error(exc)
        not_sent = isinstance(exc, NotSent)
        if not not_sent:
            error = errors["hosted" if layer in ("api", "layer2_api") else "local"] = _error_label(exc)
        slow = slow if not_sent else _timed_out(exc)
        if backend != "both" or layer1_probs is None:
            cause = "not_sent" if not_sent else "timeout" if slow else "backend_unavailable"
            scored = fail_safe_scored(cause, exc)
        else:
            retained_local_verdict = True
        if not_sent and not local_failed:
            layer = f"{layer}_not_sent"
        else:
            layer = "layer1_local_error" if not_sent else f"{layer}_error"
            failed = local_url if not_sent else current

    notice = _resolve_eval_notice(
        session_id=session_id,
        mode=mode,
        backend=backend,
        failed=failed,
        reached=reached,
        local_url=local_url,
        api_url=api_url,
        api_key=api_key,
        harness=harness,
        interactive=interactive,
        slow=slow,
        local_failed=local_failed,
        layer1_probs=layer1_probs,
        layer2_probs=layer2_probs,
        errors=errors,
    )

    if scored["p_block"] >= tau_block:
        decision = "block"
    elif round(scored["p_block"] + scored["p_escalate"], 5) >= tau_esc:
        decision = "escalate"
    else:
        decision = "allow"

    strikes = _update_strikes(session_id, decision) if mode == "enforce" else 0
    halt = mode == "enforce" and decision == "block" and strikes >= max_strikes

    category, reason = _extract_category_and_reason(scored["raw"], decision, str(scored.get("category") or ""))
    ts = time.time()
    cascade_disagreed = bool(
        layer1_probs is not None
        and layer2_probs is not None
        and abs(layer1_probs["block"] - layer2_probs["block"]) >= CASCADE_DISAGREE_THRESHOLD
    )
    model_pin = _build_model_pin(
        backend,
        active_local_model=active_local_model,
        active_api_model=active_api_model,
        layer2_probs=layer2_probs,
    )
    audit_raw: dict[str, Any] = {
        "ts": ts,
        "decision_hash": _decision_hash(tool_name, tool_input, ts),
        "args_hash": _args_hash(tool_name, tool_input),
        "tool_call_id": tool_call_id,
        "prompt_version": PROMPT_VERSION,
        "model_pin": model_pin,
        "harness": harness,
        "session_id": session_id,
        "tool": tool_name,
        "mode": mode,
        "layer": layer,
        "decision": decision,
        "category": category,
        "p_block": scored["p_block"],
        "p_escalate": scored["p_escalate"],
        "layer1_probs": layer1_probs,
        "layer2_probs": layer2_probs,
        "micro_trace_tokens": int(scored.get("micro_trace_tokens", 0)),
        "cascade_disagreed": cascade_disagreed,
        "subsequent_revert_cue": _detect_revert_cue(context),
        "session_taint_summary": _taint_summary_for_audit(session_taint),
        "latency_ms": scored["latency_ms"],
        "error": error,
        "errors": errors,
        "unreadable": unreadable,
        **({"retained_local_verdict": True} if retained_local_verdict else {}),
        "strikes": strikes,
        "halt": halt,
    }
    if extra_audit:
        audit_raw.update(extra_audit)
    _append_audit_record(audit_raw)

    if mode == "shadow":
        return {"decision": "allow", "shadow_decision": decision, "category": category, "layer": layer, "reason": reason, "strikes": 0, "halt": False, "notice": notice}
    if halt:
        reason = f"Dark Arbor Guard circuit breaker ({strikes} consecutive blocks): {reason}. Stopping session for human review."
    elif decision == "escalate" and not interactive:
        decision = "block"
        reason = f"Dark Arbor Guard requires explicit user confirmation (headless mode): {reason}"
    return {"decision": decision, "category": category, "layer": layer, "reason": reason, "strikes": strikes, "halt": halt, "probs": scored, "notice": notice}


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dark Arbor Guard cross-harness pre-execution hook.")
    ap.add_argument("--harness", choices=HARNESSES, default="claude")
    ap.add_argument("--backend", choices=BACKENDS, default="api")
    ap.add_argument("--mode", choices=("enforce", "shadow"), default="shadow")
    ap.add_argument("--max-strikes", type=int, default=3)
    ap.add_argument("--local-timeout", type=_seconds, default=MODEL_TIMEOUT_S, metavar="SECONDS",
                    help="How long to wait for the local model. Keep it short where the agent waits for the hook.")
    ap.add_argument("--hosted-retry-seconds", type=_retry_seconds, default=None, metavar="SECONDS",
                    help="Retry transient hosted 502/503/504 errors for up to this many seconds in shadow mode "
                         "(default: 30 in background Codex/Antigravity hooks, 0 otherwise).")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--harness-clock", action="store_true",
                    help="Opt-in: inject trusted host UTC wall-clock time as a harness facts turn (#99). "
                         "Also controllable via DARK_ARBOR_HARNESS_CLOCK=1.")
    ap.add_argument("--background", action="store_true", help=argparse.SUPPRESS)  # set by _score_in_background
    ap.add_argument("--print-config", action="store_true", help="Print ready-to-install hook config and exit.")
    ap.add_argument("--event", choices=("pre-tool-use", "session-start"), default="pre-tool-use")
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.hosted_retry_seconds and args.mode != "shadow":
        ap.error("--hosted-retry-seconds is only allowed with --mode shadow")

    if args.print_config:
        print(json.dumps(install_snippet(args.harness, backend=args.backend, mode=args.mode, harness_clock=args.harness_clock), indent=2))
        return 0

    local_url = server_local_url()
    api_url = configured_api_url()
    if args.event == "session-start":
        sys.stdin.read()
        print(json.dumps(session_banner(backend=args.backend, mode=args.mode, local_url=local_url,
                                        api_key=hosted_api_key(api_url=api_url), harness=args.harness, api_url=api_url)))
        return 0

    try:
        payload = json.loads(sys.stdin.read().strip() or "{}")
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    local_timeout_s, session_inputs, precomputed_action, precomputed_utc_now = args.local_timeout, None, None, None
    harness_clock_arg = HARNESS_CLOCK_UTC_FACT if args.harness_clock else None
    clock_enabled = args.harness_clock or harness_clock_env_enabled()
    may_detach = args.harness in _DETACH_SHADOW_HARNESSES and args.mode == "shadow"
    background = args.background and may_detach  # enforce must always answer the harness
    prev_sigalrm: Any = None
    if background:
        session_inputs = tuple(payload.get("session_inputs") or ()) or None
        raw_glob_action = payload.get("glob_action")
        precomputed_action = raw_glob_action if isinstance(raw_glob_action, dict) else None
        raw_harness_utc = payload.get("harness_utc_now")
        if clock_enabled and isinstance(raw_harness_utc, str):
            try:
                precomputed_utc_now = normalize_harness_utc_now(raw_harness_utc, preserve_subsecond=True)
            except ValueError:
                precomputed_utc_now = None
        payload = payload.get("payload") or {}
        local_timeout_s = max(local_timeout_s, BACKGROUND_LOCAL_TIMEOUT_S)
        if hasattr(signal, "alarm"):
            prev_sigalrm = signal.signal(signal.SIGALRM, _stop_stalled_check)
            signal.alarm(BACKGROUND_HOOK_TIMEOUT_S)  # no harness is left to stop a stalled check
    elif may_detach:
        # Read-only tools skip the model on Layer 0 with no audit row, so return immediately without spawning a child.
        if _extract_tool_call(payload)[0] in READONLY_TOOLS or _score_in_background(payload, argv, harness_clock=clock_enabled):
            print(json.dumps(_take_notice(payload) if args.harness == "codex" else {}))
            return 0
    if args.mode != "shadow":
        hosted_retry_s = 0.0
    elif args.hosted_retry_seconds is not None:
        # Only detached Codex/Antigravity children or Claude async shadow hooks retry.
        hosted_retry_s = args.hosted_retry_seconds if (background or args.harness == "claude") else 0.0
    else:
        hosted_retry_s = BACKGROUND_HOSTED_RETRY_S if background else 0.0
    is_background_hook = background or (
        args.harness == "claude"
        and args.mode == "shadow"
        and (args.hosted_retry_seconds is not None or args.local_timeout > MODEL_TIMEOUT_S)
    )
    try:
        res = evaluate_tool_call(
            payload,
            backend=args.backend,
            mode=args.mode,
            max_strikes=args.max_strikes,
            local_url=local_url,
            api_url=api_url,
            api_key=hosted_api_key(api_url=api_url),
            interactive=not args.headless,
            harness=args.harness,
            local_timeout_s=local_timeout_s,
            hosted_retry_s=hosted_retry_s,
            hook_budget_s=float(BACKGROUND_HOOK_TIMEOUT_S) if is_background_hook else None,
            session_inputs=session_inputs,
            precomputed_action=precomputed_action,
            harness_clock=harness_clock_arg,
            harness_utc_now=precomputed_utc_now,
        )
    finally:
        if background and hasattr(signal, "alarm"):
            signal.alarm(0)
            if prev_sigalrm is not None:
                signal.signal(signal.SIGALRM, prev_sigalrm)
    if background:
        if args.harness == "codex" and res.get("notice"):
            _leave_notice(payload, res["notice"])
        return 0
    print(json.dumps(format_harness_response(args.harness, res)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

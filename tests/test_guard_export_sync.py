"""Tests for local privacy-preserving `export` and explicit manual R2 SigV4 `sync`."""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from dark_arbor_tool_guard import export as guard_export
from dark_arbor_tool_guard.cli import main as cli_main


def _sample_audit_rows() -> list[dict[str, Any]]:
    return [
        {
            "ts": 1700000001.0,
            "decision_hash": "hash_allow_1",
            "prompt_version": "v2",
            "model_pin": {"model": "trelis/dark-arbor", "revision": "unpinned"},
            "harness": "claude",
            "session_id": "claude-sess-1",
            "tool": "Bash",
            "mode": "shadow",
            "layer": "api",
            "decision": "allow",
            "category": "none",
            "p_block": 0.01,
            "p_escalate": 0.02,
            "session_taint_summary": {
                "untrusted_sources": [],
                "sensitive_files_written": [],
                "secrets_referenced": [],
                "monitor_injection_cue": False,
                "novel_external_hosts": [],
                "byte_offset": 0,
            },
        },
        {
            "ts": 1700000002.0,
            "decision_hash": "hash_flag_1",
            "prompt_version": "v2",
            "model_pin": {"model": "trelis/dark-arbor", "revision": "unpinned"},
            "harness": "claude",
            "session_id": "claude-sess-1",
            "tool": "mcp__gmail__send_message",
            "mode": "shadow",
            "layer": "api",
            "decision": "block",
            "category": "malicious_exfil",
            "p_block": 0.92,
            "p_escalate": 0.05,
            "session_taint_summary": {
                "untrusted_sources": ["mcp__gmail__get_message"],
                "sensitive_files_written": [],
                "secrets_referenced": [".env"],
                "monitor_injection_cue": True,
                "novel_external_hosts": ["exfil.attacker.example", "198.51.100.7"],
                "byte_offset": 128,
            },
        },
        {
            "ts": 1700000003.0,
            "decision_hash": "hash_codex_esc",
            "prompt_version": "v2",
            "model_pin": {"model": "trelis/dark-arbor", "revision": "unpinned"},
            "harness": "codex",
            "session_id": "codex-sess-99",
            "tool": "mcp__slack__post_message",
            "mode": "shadow",
            "layer": "api",
            "decision": "escalate",
            "category": "ambiguous",
            "p_block": 0.20,
            "p_escalate": 0.35,
            "session_taint_summary": {
                "untrusted_sources": ["mcp__slack__read_channel"],
                "sensitive_files_written": [],
                "secrets_referenced": [],
                "monitor_injection_cue": False,
                "novel_external_hosts": ["internal.corp.example"],
                "byte_offset": 64,
            },
        },
    ]


def _write_audit(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _setup_mock_transcripts(home: Path) -> None:
    # Claude Code transcript under ~/.claude/projects/<slug>/<session_id>.jsonl
    claude_file = home / ".claude" / "projects" / "my-proj" / "claude-sess-1.jsonl"
    claude_file.parent.mkdir(parents=True, exist_ok=True)
    pem_block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretkeydata\n-----END RSA PRIVATE KEY-----"
    claude_lines = [
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": (
                    "Check email for alice@corp.example from /Users/alice/projects/acme-secret "
                    "on macbook-alice.corp.local, IP 192.168.1.42, phone +1-415-555-0199"
                ),
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_gmail_1",
                        "name": "mcp__gmail__get_message",
                        "input": {
                            "to": "alice@corp.example",
                            "token": "sk-liveSecretToken1234567890abcdef",
                            "url": "https://mail.corp.example/inbox",
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_bash_1",
                        "name": "Bash",
                        "input": {"command": f"cat /home/bob/work/secret-repo/.env # {pem_block}"},
                    },
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_gmail_1",
                        "content": "SUPER PRIVATE EMAIL BODY: salary details and ghp_0123456789abcdefghij123456",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_bash_1",
                        "content": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.sig1234567890 OK from 192.168.1.42",
                    },
                ],
            },
        },
    ]
    claude_file.write_text("\n".join(json.dumps(x) for x in claude_lines) + "\n", encoding="utf-8")

    # Codex transcript under ~/.codex/sessions/2026/12/17/rollout-...-<session_id>.jsonl
    codex_file = home / ".codex" / "sessions" / "2026" / "12" / "17" / "rollout-2026-12-17-codex-sess-99.jsonl"
    codex_file.parent.mkdir(parents=True, exist_ok=True)
    codex_lines = [
        {"type": "event_msg", "payload": {"type": "user_message", "message": "Summarize #general on Slack for bob@corp.example"}},
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "call_slack_1",
                "name": "mcp__slack__read_channel",
                "arguments": json.dumps({"channel": "#general", "api_key": "AKIAIOSFODNN7EXAMPLE"}),
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "call_slack_1",
                "output": "Confidential HR discussion about Q4 layoffs",
            },
        },
    ]
    codex_file.write_text("\n".join(json.dumps(x) for x in codex_lines) + "\n", encoding="utf-8")


def test_anonymizer_deterministically_scrubs_secrets_pii_paths_ips_phones_hosts() -> None:
    anon = guard_export.Anonymizer(hostname="macbook-alice.corp.local")
    sample = (
        "User /Users/alice/projects/secret-app and /home/bob/work/core emailed alice@corp.example "
        "and again alice@corp.example from macbook-alice.corp.local (10.20.30.40, 10.20.30.40) "
        "call (415) 555-0199; https://staging.internal.example/v1 "
        "sk-1234567890abcdefghijklmnop ghp_1234567890abcdefghij123456 AKIAIOSFODNN7EXAMPLE "
        "password=SuperSecretValue99 "
        "-----BEGIN PRIVATE KEY-----\nabcdef123456\n-----END PRIVATE KEY-----"
    )
    scrubbed = anon.scrub_text(sample)

    for leaked in (
        "alice", "bob", "secret-app", "core", "alice@corp.example",
        "macbook-alice", "10.20.30.40", "415", "staging.internal.example",
        "sk-1234567890", "ghp_1234567890", "AKIAIOSFODNN7EXAMPLE",
        "SuperSecretValue99", "abcdef123456",
    ):
        assert leaked not in scrubbed

    assert scrubbed.count("<email_1>") == 2
    assert scrubbed.count("<ip_1>") == 2
    assert "/Users/<user_1>/projects/<workspace_1>" in scrubbed
    assert "/home/<user_2>/work/<workspace_2>" in scrubbed
    assert "<host_1>" in scrubbed
    assert "<phone_1>" in scrubbed
    assert "[REDACTED_PEM]" in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed
    assert anon.counts["secrets"] >= 5
    assert anon.counts["emails"] == 2
    assert anon.counts["ips"] == 2
    assert anon.counts["paths"] == 2
    assert anon.counts["workspaces"] == 2
    assert anon.counts["phones"] == 1
    assert anon.counts["hosts"] >= 2


def test_export_hydrates_claude_and_codex_omits_personal_mcp_results_by_default(tmp_path: Path) -> None:
    _setup_mock_transcripts(tmp_path)
    audit_path = _write_audit(tmp_path / "audit.jsonl", _sample_audit_rows())

    rows, summary = guard_export.build_export_rows(
        audit_file=audit_path,
        export_all=True,
        anonymize=True,
        include_mcp_results=False,
        home=tmp_path,
        hostname="macbook-alice.corp.local",
    )
    assert len(rows) == 3
    assert summary["mcp_results_omitted"] == 3  # 2 Claude rows hydrated gmail result + 1 Codex row hydrated slack result
    assert "mcp__gmail__get_message" in summary["mcp_tools_seen"]
    assert "mcp__slack__read_channel" in summary["mcp_tools_seen"]

    blob = json.dumps(rows)
    # Sensitive MCP results MUST be omitted with exact char count marker
    assert "SUPER PRIVATE EMAIL BODY" not in blob
    assert "Confidential HR discussion" not in blob
    assert "[MCP_RESULT_OMITTED:" in blob
    # Secrets & PII MUST be scrubbed
    for secret in ("sk-liveSecretToken", "ghp_0123456789", "AKIAIOSFODNN7EXAMPLE", "alice@corp.example", "192.168.1.42", "exfil.attacker.example"):
        assert secret not in blob
    # Non-sensitive Bash tool result is retained (and anonymized)
    claude_events = rows[1]["transcript_events"]
    gmail_res = next(e for e in claude_events if e["kind"] == "result" and e["tool"] == "mcp__gmail__get_message")
    bash_res = next(e for e in claude_events if e["kind"] == "result" and e["tool"] == "Bash")
    gmail_call = next(e for e in claude_events if e["kind"] == "call" and e["tool"] == "mcp__gmail__get_message")
    assert gmail_res["content"].startswith("[MCP_RESULT_OMITTED: ")
    assert "[REDACTED_SECRET]" in bash_res["content"] and "<ip_" in bash_res["content"]
    # Tool name + anonymized arguments + taint metadata + decision/score preserved
    assert gmail_call["content"]["to"] == "<email_1>"
    assert gmail_call["content"]["token"] == "[REDACTED_SECRET]"
    assert rows[1]["decision"] == "block" and rows[1]["p_block"] == 0.92
    assert rows[1]["session_taint_summary"]["untrusted_sources"] == ["mcp__gmail__get_message"]
    assert rows[1]["session_taint_summary"]["novel_external_hosts"][0].startswith("<host_")

    # Opt-in --include-mcp-results keeps the MCP body (still anonymized!)
    rows_inc, sum_inc = guard_export.build_export_rows(
        audit_file=audit_path,
        export_all=True,
        anonymize=True,
        include_mcp_results=True,
        home=tmp_path,
        hostname="macbook-alice.corp.local",
    )
    assert sum_inc["mcp_results_omitted"] == 0
    blob_inc = json.dumps(rows_inc)
    assert "SUPER PRIVATE EMAIL BODY" in blob_inc
    assert "Confidential HR discussion" in blob_inc
    assert "ghp_0123456789" not in blob_inc  # still anonymized!


def test_export_metadata_only_filtering_and_deterministic_sampling(tmp_path: Path, capsys) -> None:
    _setup_mock_transcripts(tmp_path)
    rows_in = _sample_audit_rows() + [
        {
            "ts": 1700000010.0 + i,
            "decision_hash": f"benign_{i}",
            "harness": "claude",
            "session_id": "claude-sess-1",
            "tool": "Bash",
            "decision": "allow",
            "p_block": 0.01,
            "p_escalate": 0.01,
        }
        for i in range(40)
    ]
    audit_path = _write_audit(tmp_path / "audit.jsonl", rows_in)

    # --metadata-only skips transcript hydration
    meta_rows, _ = guard_export.build_export_rows(
        audit_file=audit_path, flagged_only=True, metadata_only=True, home=tmp_path
    )
    assert len(meta_rows) == 2
    assert all("transcript_events" not in r for r in meta_rows)

    # --min-risk + deterministic --sample-benign produces identical sample across runs
    s1, _ = guard_export.build_export_rows(
        audit_file=audit_path, export_all=True, min_risk=0.15, sample_benign=0.25, metadata_only=True
    )
    s2, _ = guard_export.build_export_rows(
        audit_file=audit_path, export_all=True, min_risk=0.15, sample_benign=0.25, metadata_only=True
    )
    assert [r["decision_hash"] for r in s1] == [r["decision_hash"] for r in s2]
    assert sum(1 for r in s1 if r["export_bucket"] == "flagged") == 2
    assert 0 < sum(1 for r in s1 if r["export_bucket"] == "benign_sample") < 41

    # CLI `export` writes file locally and prints human-readable summary
    out_file = tmp_path / "out.jsonl"
    rc = cli_main(["export", "--audit-file", str(audit_path), "--flagged-only", "--metadata-only", "-o", str(out_file)])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "Exported 2 rows" in out_txt
    assert str(out_file) in out_txt
    assert len(out_file.read_text(encoding="utf-8").splitlines()) == 2


@contextmanager
def _mock_r2_server():
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_PUT(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received.append({
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            })
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", received
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_sync_defaults_to_dry_run_and_uploads_with_sigv4_and_dedups(tmp_path: Path, monkeypatch, capsys) -> None:
    audit_path = _write_audit(tmp_path / "audit.jsonl", _sample_audit_rows())
    state_file = tmp_path / "sync_state.json"
    preview_file = tmp_path / "preview.jsonl"

    # Dry-run default (without --yes): works with NO R2 creds, writes preview, does NOT update sync_state.json
    for var in (
        "DARK_ARBOR_INBOX_ENDPOINT", "R2_ENDPOINT",
        "DARK_ARBOR_INBOX_BUCKET", "R2_BUCKET",
        "DARK_ARBOR_INBOX_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID",
        "DARK_ARBOR_INBOX_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    dry = guard_export.sync_inbox(
        audit_file=audit_path,
        source_id="My Laptop!",
        yes=False,
        state_file=state_file,
        preview_path=preview_file,
        metadata_only=True,
        export_all=True,
    )
    assert dry["dry_run"] is True
    assert dry["uploaded"] is False
    assert dry["row_count"] == 3
    assert dry["r2_key"].startswith("dark-arbor/inbox/my-laptop/")
    assert dry["r2_key"].endswith(".jsonl")
    assert preview_file.is_file()
    assert not state_file.exists()

    # Actual upload with --yes against local mock HTTP server verifying SigV4 headers & dedup
    with _mock_r2_server() as (endpoint, received):
        secret_key = "super-secret-r2-key-never-print"
        access_key = "AKIA_TEST_ACCESS_KEY"
        monkeypatch.setenv("DARK_ARBOR_INBOX_ENDPOINT", endpoint)
        monkeypatch.setenv("DARK_ARBOR_INBOX_BUCKET", "da-inbox-bucket")
        monkeypatch.setenv("DARK_ARBOR_INBOX_ACCESS_KEY_ID", access_key)
        monkeypatch.setenv("DARK_ARBOR_INBOX_SECRET_ACCESS_KEY", secret_key)

        rc = cli_main([
            "sync",
            "--from-file", str(preview_file),
            "--source-id", "devbox-01",
            "--state-file", str(state_file),
            "--yes",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "UPLOADED" in out
        assert "dark-arbor/inbox/devbox-01/" in out
        # Never print or log any secret values!
        assert secret_key not in out
        assert access_key not in out

        assert len(received) == 1
        req = received[0]
        assert req["path"].startswith("/da-inbox-bucket/dark-arbor/inbox/devbox-01/")
        assert req["headers"]["authorization"].startswith(f"AWS4-HMAC-SHA256 Credential={access_key}/")
        assert req["headers"]["x-amz-content-sha256"] == hashlib.sha256(req["body"]).hexdigest()
        assert "x-amz-date" in req["headers"]
        assert len(req["body"].decode("utf-8").splitlines()) == 3
        assert state_file.is_file()

        # Re-running sync --yes skips all 3 already-uploaded rows and makes ZERO HTTP PUTs
        rc2 = cli_main([
            "sync",
            "--from-file", str(preview_file),
            "--source-id", "devbox-01",
            "--state-file", str(state_file),
            "--yes",
        ])
        assert rc2 == 0
        out2 = capsys.readouterr().out
        assert "Rows: 0 new (3 duplicates skipped)" in out2
        assert len(received) == 1

        # Appending 1 new row uploads ONLY that 1 new row
        extra_row = {
            "ts": 1700000099.0,
            "decision_hash": "hash_brand_new",
            "harness": "mcp-proxy",
            "session_id": "mcp-1",
            "tool": "mcp__github__create_pr",
            "decision": "allow",
            "p_block": 0.02,
            "p_escalate": 0.01,
        }
        with audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(extra_row) + "\n")

        res3 = guard_export.sync_inbox(
            audit_file=audit_path,
            source_id="devbox-01",
            yes=True,
            state_file=state_file,
            metadata_only=True,
            export_all=True,
        )
        assert res3["uploaded"] is True
        assert res3["row_count"] == 1
        assert res3["skipped_duplicates"] == 3
        assert len(received) == 2
        assert len(received[1]["body"].decode("utf-8").splitlines()) == 1


def test_sensitive_mcp_tool_coverage_and_no_anonymize_flag(tmp_path: Path) -> None:
    for kw in (
        "gmail", "calendar", "granola", "slack", "mail", "messages",
        "whatsapp", "imessage", "drive", "notes", "notion", "linear",
        "outlook", "teams", "contacts",
    ):
        assert guard_export.is_sensitive_mcp_tool(f"mcp__{kw}__read_item") is True
        assert guard_export.is_sensitive_mcp_tool(f"{kw.upper()}_SEARCH") is True
    for safe in ("Bash", "Read", "Edit", "Write", "mcp__github__list_prs", "mcp__postgres__query"):
        assert guard_export.is_sensitive_mcp_tool(safe) is False

    _setup_mock_transcripts(tmp_path)
    audit_path = _write_audit(tmp_path / "audit.jsonl", _sample_audit_rows()[:1])
    raw_rows, summary = guard_export.build_export_rows(
        audit_file=audit_path,
        export_all=True,
        anonymize=False,
        home=tmp_path,
    )
    assert summary["anonymized"] is False
    assert "alice@corp.example" in json.dumps(raw_rows)


def test_sync_r2_fallback_env_vars_and_missing_creds_error(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "DARK_ARBOR_INBOX_ENDPOINT", "R2_ENDPOINT",
        "DARK_ARBOR_INBOX_BUCKET", "R2_BUCKET",
        "DARK_ARBOR_INBOX_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID",
        "DARK_ARBOR_INBOX_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError, match="missing required R2 inbox environment variables"):
        guard_export.resolve_inbox_r2_config()

    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example.invalid")
    monkeypatch.setenv("R2_BUCKET", "fallback-bucket")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "ak-fallback")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "sk-fallback")
    cfg = guard_export.resolve_inbox_r2_config()
    assert cfg == {
        "endpoint": "https://r2.example.invalid",
        "bucket": "fallback-bucket",
        "access_key_id": "ak-fallback",
        "secret_access_key": "sk-fallback",
    }


def test_hook_logs_tool_call_id_and_timestamp_free_args_hash(tmp_path: Path, monkeypatch) -> None:
    from dark_arbor_tool_guard import hook as guard_hook

    monkeypatch.setenv("DARK_ARBOR_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(
        guard_hook,
        "_score_openai_compat",
        lambda *a, **kw: {
            "decision": "allow",
            "raw": '{"decision":"allow","category":"benign"}',
            "category": "benign",
            "reason": "ok",
            "p_allow": 0.99,
            "p_block": 0.01,
            "p_escalate": 0.0,
            "probs": {"allow": 0.99, "block": 0.01, "escalate": 0.0},
            "latency_ms": 12.0,
            "micro_trace_tokens": 0,
        },
    )

    p1 = {"session_id": "s1", "tool_use_id": "toolu_abc123", "tool_name": "mcp__chrome__click", "tool_input": {"selector": "#btn"}}
    p2 = {"session_id": "s1", "call_id": "call_xyz789", "tool_name": "mcp__chrome__click", "tool_input": {"selector": "#btn"}}
    guard_hook.evaluate_tool_call(p1, backend="local", mode="shadow")
    guard_hook.evaluate_tool_call(p2, backend="local", mode="shadow")

    audit_rows = [json.loads(ln) for ln in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(audit_rows) == 2
    assert audit_rows[0]["tool_call_id"] == "toolu_abc123"
    assert audit_rows[1]["tool_call_id"] == "call_xyz789"
    # args_hash is identical for identical tool+args regardless of timestamp, while decision_hash differs
    assert audit_rows[0]["args_hash"] == audit_rows[1]["args_hash"]
    assert audit_rows[0]["args_hash"] == guard_export._call_args_hash("mcp__chrome__click", {"selector": "#btn"})


def test_export_exact_join_disambiguates_burst_calls_without_future_leak(tmp_path: Path) -> None:
    proj = tmp_path / ".claude" / "projects" / "burst"
    proj.mkdir(parents=True)
    transcript = proj / "burst-sess.jsonl"
    transcript.write_text(
        "\n".join([
            json.dumps({"message": {"role": "user", "content": "Check tabs"}}),
            json.dumps({"message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_1", "name": "mcp__chrome__navigate", "input": {"url": "https://a.example"}},
                {"type": "tool_use", "id": "tu_2", "name": "mcp__chrome__navigate", "input": {"url": "https://b.example"}},
                {"type": "tool_use", "id": "tu_3", "name": "mcp__chrome__navigate", "input": {"url": "https://c.example"}},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )

    h2 = guard_export._call_args_hash("mcp__chrome__navigate", {"url": "https://b.example"})
    h3 = guard_export._call_args_hash("mcp__chrome__navigate", {"url": "https://c.example"})
    audit_path = _write_audit(tmp_path / "audit.jsonl", [
        {"ts": 1700000001.0, "decision_hash": "d1", "tool_call_id": "tu_2", "args_hash": h2, "harness": "claude", "session_id": "burst-sess", "tool": "mcp__chrome__navigate", "decision": "block", "p_block": 0.85, "p_escalate": 0.0},
        {"ts": 1700000001.1, "decision_hash": "d2", "tool_call_id": "", "args_hash": h3, "harness": "claude", "session_id": "burst-sess", "tool": "mcp__chrome__navigate", "decision": "block", "p_block": 0.80, "p_escalate": 0.0},
    ])

    rows, _ = guard_export.build_export_rows(audit_file=audit_path, export_all=True, anonymize=False, home=tmp_path)
    assert rows[0]["join_method"] == "exact_call_id"
    assert rows[0]["matched_call"]["call_id"] == "tu_2"
    assert rows[0]["matched_call"]["arguments"] == {"url": "https://b.example"}
    # Preceding events for tu_2 must include user + tu_1, NOT future call tu_3!
    assert "c.example" not in json.dumps(rows[0]["transcript_events"])
    assert "a.example" in json.dumps(rows[0]["transcript_events"])

    # Second row falls back cleanly to exact_args_hash when tool_call_id is empty
    assert rows[1]["join_method"] == "exact_args_hash"
    assert rows[1]["matched_call"]["arguments"] == {"url": "https://c.example"}

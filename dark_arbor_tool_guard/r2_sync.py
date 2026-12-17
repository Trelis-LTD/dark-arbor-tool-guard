"""Explicit manual Cloudflare R2 inbox sync (pure-stdlib AWS SigV4, never auto-scheduled).

Defaults to `--dry-run` unless `--yes` is passed. Uploads sanitized JSONL exports to
`dark-arbor/inbox/<source_id>/<YYYY-MM-DD>/<run_id>.jsonl` and tracks uploaded row hashes
in `~/.cache/dark-arbor/sync_state.json` (updated only on actual `--yes` uploads).
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import re
import socket
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dark_arbor_tool_guard.hook import _state_path, _write_json_atomic


def _row_sync_hash(row: dict[str, Any]) -> str:
    dh = row.get("decision_hash")
    if isinstance(dh, str) and dh.strip():
        return f"dh:{dh.strip()}"
    canon = json.dumps(row, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _sanitize_source_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (raw or "").strip()).strip("-.").lower()
    return cleaned[:64] or "unknown"


def resolve_source_id(source_id: str | None = None) -> str:
    raw = source_id or os.environ.get("DARK_ARBOR_SOURCE_ID") or socket.gethostname()
    return _sanitize_source_id(raw)


def resolve_inbox_r2_config() -> dict[str, str]:
    pairs = (
        ("endpoint", "DARK_ARBOR_INBOX_ENDPOINT", "R2_ENDPOINT"),
        ("bucket", "DARK_ARBOR_INBOX_BUCKET", "R2_BUCKET"),
        ("access_key_id", "DARK_ARBOR_INBOX_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID"),
        ("secret_access_key", "DARK_ARBOR_INBOX_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY"),
    )
    cfg: dict[str, str] = {}
    missing: list[str] = []
    for name, primary, fallback in pairs:
        val = (os.environ.get(primary) or os.environ.get(fallback) or "").strip()
        if not val:
            missing.append(f"{primary}/{fallback}")
        else:
            cfg[name] = val
    if missing:
        raise RuntimeError(f"missing required R2 inbox environment variables: {', '.join(missing)}")
    return cfg


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_signing_key(secret_key: str, date_stamp: str, region: str = "auto", service: str = "s3") -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def r2_put_bytes(
    *,
    endpoint: str,
    bucket: str,
    access_key_id: str,
    secret_access_key: str,
    key: str,
    data: bytes,
    content_type: str = "application/x-ndjson",
    region: str = "auto",
    timeout: int = 60,
) -> None:
    """Pure-stdlib AWS SigV4 PUT to Cloudflare R2 (never logs or prints credentials)."""
    parsed = urllib.parse.urlparse(endpoint.rstrip("/"))
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("R2 endpoint must be a valid http(s) URL")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    uri = f"/{urllib.parse.quote(bucket.strip('/'), safe='-_.~')}/{urllib.parse.quote(key.lstrip('/'), safe='/-_.~')}"
    payload_hash = hashlib.sha256(data).hexdigest()

    for attempt in range(3):
        now = datetime.now(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        hdrs = {"host": parsed.netloc, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
        canonical_hdrs = "".join(f"{k}:{hdrs[k]}\n" for k in sorted(hdrs))
        signed_hdrs = ";".join(sorted(hdrs))
        canonical_req = "\n".join(["PUT", uri, "", canonical_hdrs, signed_hdrs, payload_hash])
        scope = f"{date_stamp}/{region}/s3/aws4_request"
        string_to_sign = "\n".join([
            "AWS4-HMAC-SHA256", amz_date, scope,
            hashlib.sha256(canonical_req.encode("utf-8")).hexdigest(),
        ])
        sig = hmac.new(
            _sigv4_signing_key(secret_access_key, date_stamp, region, "s3"),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        req_headers = {
            "Host": parsed.netloc,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
            "Authorization": f"AWS4-HMAC-SHA256 Credential={access_key_id}/{scope}, SignedHeaders={signed_hdrs}, Signature={sig}",
            "Content-Length": str(len(data)),
            "Content-Type": content_type,
        }
        conn: http.client.HTTPConnection = (
            http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout)
            if parsed.scheme == "https"
            else http.client.HTTPConnection(parsed.hostname, port, timeout=timeout)
        )
        try:
            conn.request("PUT", uri, body=data, headers=req_headers)
            resp = conn.getresponse()
            resp.read()
            if 200 <= resp.status < 300:
                return
            if resp.status >= 500 and attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise RuntimeError(f"R2 PUT failed for key={key!r}: HTTP {resp.status}")
        except OSError:
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        finally:
            conn.close()


def _load_sync_state(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        vals = data.get("uploaded_hashes", []) if isinstance(data, dict) else []
        return {str(v) for v in vals if isinstance(v, str)}
    except (OSError, ValueError):
        return set()


def _save_sync_state(path: Path, hashes: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, {"uploaded_hashes": sorted(hashes), "updated_at": datetime.now(timezone.utc).isoformat()})


def sync_inbox(
    *,
    from_file: Path | None = None,
    source_id: str | None = None,
    yes: bool = False,
    state_file: Path | None = None,
    preview_path: Path | None = None,
    uploader: Any = r2_put_bytes,
    **export_kwargs: Any,
) -> dict[str, Any]:
    """Preview (default dry-run) or upload (`--yes`) sanitized export JSONL to R2 inbox."""
    from dark_arbor_tool_guard.export import build_export_rows, default_export_path

    if from_file is not None:
        if not from_file.is_file():
            raise FileNotFoundError(f"export file not found: {from_file}")
        rows = [json.loads(ln) for ln in from_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary: dict[str, Any] = {"rows_exported": len(rows), "from_file": str(from_file)}
    else:
        rows, summary = build_export_rows(**export_kwargs)

    sf = state_file or (_state_path() / "sync_state.json")
    seen_hashes = _load_sync_state(sf)
    batch_seen: set[str] = set()
    new_rows: list[dict[str, Any]] = []
    new_hashes: list[str] = []
    skipped = 0
    for r in rows:
        h = _row_sync_hash(r)
        if h in seen_hashes or h in batch_seen:
            skipped += 1
            continue
        batch_seen.add(h)
        new_rows.append(r)
        new_hashes.append(h)

    now = datetime.now(timezone.utc)
    src_id = resolve_source_id(source_id)
    payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in new_rows).encode("utf-8")
    run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{hashlib.sha256(payload).hexdigest()[:8]}"
    r2_key = f"dark-arbor/inbox/{src_id}/{now.strftime('%Y-%m-%d')}/{run_id}.jsonl"

    result: dict[str, Any] = {
        "dry_run": not yes,
        "uploaded": False,
        "source_id": src_id,
        "r2_key": r2_key,
        "row_count": len(new_rows),
        "skipped_duplicates": skipped,
        "bytes": len(payload),
        "summary": summary,
    }

    if not yes:
        p_path = preview_path or default_export_path("dark-arbor-sync-preview")
        p_path.parent.mkdir(parents=True, exist_ok=True)
        p_path.write_bytes(payload)
        result["preview_path"] = str(p_path)
        return result

    if not new_rows:
        return result

    cfg = resolve_inbox_r2_config()
    uploader(
        endpoint=cfg["endpoint"],
        bucket=cfg["bucket"],
        access_key_id=cfg["access_key_id"],
        secret_access_key=cfg["secret_access_key"],
        key=r2_key,
        data=payload,
    )
    _save_sync_state(sf, seen_hashes | set(new_hashes))
    result["uploaded"] = True
    result["bucket"] = cfg["bucket"]
    return result


def format_sync_summary(result: dict[str, Any]) -> str:
    mode = "DRY-RUN (no upload; pass --yes to upload)" if result["dry_run"] else "UPLOADED"
    lines = [
        f"Sync status: {mode}",
        f"Target R2 key: {result['r2_key']}",
        f"Rows: {result['row_count']} new ({result['skipped_duplicates']} duplicates skipped)",
        f"Size: {result['bytes']} bytes",
    ]
    if result.get("preview_path"):
        lines.append(f"Preview file: {result['preview_path']}")
    elif result.get("uploaded"):
        lines.append(f"Bucket: {result.get('bucket', '')}")
    return "\n".join(lines)

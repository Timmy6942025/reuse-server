"""Local console server: serves web/index.html and runs the job API.

    python web/dev_server.py                 # real GPU jobs via your Modal account
    python web/dev_server.py --stub          # fake backend for UI work (free)
    python web/dev_server.py --passthrough enhanced.flac

By default POST /enhance shells out to the reuse CLI on this repo: real
enhancement through your own Modal account, no public web endpoint involved.
The page can link an account (GET /modal/status, POST /modal/login/start,
POST /modal/token); ffmpeg is used through the CLI.

Two job shapes:

* single file - POST /enhance (raw body) -> {job}, GET /jobs/{id},
  GET /jobs/{id}/result. One container, one startup.
* batch - POST /batch (the filenames), POST /batch/{id}/upload?index=N per
  file, POST /batch/{id}/start, then GET /batch/{id} for per-file progress
  and GET /batch/{id}/file/{i}/result for each result. One CLI batch
  invocation for the whole queue: one container, one startup, warmed across
  files - the same economics as `reuse enhance a b c --out-dir DIR`.

YouTube links come in through web/youtube.py (yt-dlp, with blood-yt as the
automatic fallback when YouTube asks for a bot check or yt-dlp is missing):
POST /youtube/resolve turns one link into a video or a playlist listing,
POST /youtube/download fetches it server-side into a staging folder
(GET/DELETE /youtube/download/{id} poll and cancel), POST /youtube/setup builds
the native downloader, and POST /batch/{id}/ingest hands that file to a batch
slot, so a YouTube queue runs through the same one-container batch as uploads.

With --stub both shapes work against a fake walker that echoes the input, so
the console can be exercised end to end without spending GPU credits. --stub
also fakes YouTube resolve/download (no network, no yt-dlp) and makes any
filename containing "fail" fail its first attempt, so the queue's retry and
failure-breaker paths can be exercised too. --stub-tick scales the fake
progress timing (default 0.06 s per tick).

This is a single-user local tool: it binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import mimetypes
import re
import os
import queue
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import youtube as yt  # the YouTube adapter: links in, media files out (yt-dlp)

ROOT = Path(__file__).resolve().parent
JOBS: dict[str, dict] = {}
FILES: dict[str, bytes] = {}  # small single-job results (kept in memory)
JOB_FILES: dict[str, Path] = {}  # large single-job results (streamed from disk)
BATCHES: dict[str, dict] = {}
INGESTS: dict[str, dict] = {}   # YouTube downloads waiting for a batch slot
PASSTHROUGH: Path | None = None
PROCS: dict[str, subprocess.Popen] = {}   # live `modal run` processes, for cancel
INGEST_PROCS: dict[str, subprocess.Popen] = {}  # live yt-dlp processes, for cancel
CANCELED: set[str] = set()
DELETED: set[str] = set()  # jobs deleted while live: the runner must not re-add them
DELETED_BATCH_DIRS: dict[str, str] = {}  # live batches deleted: their runner removes the dir
LOCK = threading.Lock()
MODAL_MODE = False  # --modal: run real GPU jobs through the linked account
STUB_YOUTUBE = False  # --stub also fakes YouTube resolve/download (no network)
STUB_TICK = 0.06  # seconds per fake progress tick in --stub mode
STUB_FAIL_ONCE: set[str] = set()  # stub filenames containing "fail" that already failed once
STUB_YT_FAIL_ONCE: set[str] = set()  # stub YouTube URLs containing "flaky" that failed once
LINK = {"proc": None, "url": "", "state": "idle", "error": ""}  # browser sign-in flow
MAX_BODY = 8 * 1024 * 1048576  # per-upload cap, streamed to disk (REUSE_MAX_FILE_MB)
DISK_THRESHOLD = 256 * 1048576  # results above this stay on disk, never in RAM
MAX_JOBS = 50
MAX_STORE = 256 * 1024 * 1048576  # live batch/playlist staging + stored results budget
MAX_MEMORY = 256 * 1048576  # small single-job payloads kept in memory
MAX_BATCH_FILES = 500
MAX_BATCHES = 20  # batch results live in temp dirs, not only in memory
MAX_INGEST = 256 * 1024 * 1048576  # disk budget for playlist downloads waiting on a batch
MAX_INGEST_ITEMS = 500  # matches MAX_BATCH_FILES: a full playlist can wait for its batch
MAX_TOTAL_MB = 262144.0  # 256 GB per batch / playlist (REUSE_MAX_TOTAL_MB)
def _yt_concurrency() -> int:
    try:
        n = int(os.environ.get("REUSE_YT_DOWNLOAD_CONCURRENCY") or 3)
    except ValueError:
        n = 3
    return max(1, min(8, n))


YT_DOWNLOAD_CONCURRENCY = _yt_concurrency()  # 3 by default; override with REUSE_YT_DOWNLOAD_CONCURRENCY
YT_DL_SEM = threading.BoundedSemaphore(YT_DOWNLOAD_CONCURRENCY)
INGEST_TTL_S = 6 * 3600  # an unclaimed download is scratch, not a library
EVICT_GRACE_S = 60  # a result the page has not fetched yet must not vanish under us
TERMINAL = ("done", "error", "unknown", "cancelled")

DEFAULT_RESULT_TTL_HOURS = 24.0
DEFAULT_CALLBACK_TIMEOUT_S = 5.0
DEFAULT_CALLBACK_RETRY_S = 0.5
DEFAULT_UPLOAD_TIMEOUT_S = 300.0
DEFAULT_REQUEST_TIMEOUT_S = 300.0
CALLBACK_CLAIM_TTL_S = 60.0
CALLBACK_MAX_TRIES = 5  # stop retrying a dead callback URL after this


def _env_number(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if minimum is not None and value < minimum:
        return default
    return value


def _result_ttl_hours() -> float:
    return _env_number("REUSE_RESULT_TTL_HOURS", DEFAULT_RESULT_TTL_HOURS, minimum=0.0)


def _max_file_bytes() -> int:
    mb = _env_number("REUSE_MAX_FILE_MB", MAX_BODY / 1048576, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_total_bytes() -> int:
    mb = _env_number("REUSE_MAX_TOTAL_MB", MAX_TOTAL_MB, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_ingest_items() -> int:
    return max(1, int(_env_number("REUSE_MAX_INGEST_ITEMS", MAX_INGEST_ITEMS, minimum=1.0)))


def _max_ingest_bytes() -> int:
    mb = _env_number("REUSE_MAX_INGEST_MB", MAX_INGEST / 1048576, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_store_bytes() -> int:
    mb = _env_number("REUSE_MAX_STORE_MB", MAX_STORE / 1048576, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_batch_files() -> int:
    return max(1, int(_env_number("REUSE_MAX_BATCH_FILES", MAX_BATCH_FILES, minimum=1.0)))


def _mb_label(limit: int) -> str:
    mb = limit / 1048576
    if mb >= 1:
        if abs(mb - round(mb)) < 1e-6:
            return f"{int(round(mb))}"
        return f"{mb:.2f}".rstrip("0").rstrip(".")
    if mb >= 0.01:
        return f"{mb:.2f}".rstrip("0").rstrip(".")
    if mb >= 0.0005:
        return f"{mb:.3f}".rstrip("0").rstrip(".")
    return f"{mb:.6f}".rstrip("0").rstrip(".") or "0"


def _upload_timeout_s() -> float:
    return _env_number("REUSE_UPLOAD_TIMEOUT_S", DEFAULT_UPLOAD_TIMEOUT_S, minimum=0.001)


def _request_timeout_s() -> float:
    return _env_number("REUSE_REQUEST_TIMEOUT_S", DEFAULT_REQUEST_TIMEOUT_S, minimum=0.0)


def _callback_allow_loopback() -> bool:
    return (os.environ.get("REUSE_ALLOW_LOOPBACK_CALLBACKS") or "").strip().lower() in (
        "1", "true", "yes", "on")


def _callback_ip_allowed(ip_text: str) -> bool:
    """Whether a resolved callback IP is a public unicast address."""
    import ipaddress

    try:
        addr = ipaddress.ip_address(str(ip_text).split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        return _callback_allow_loopback()
    if (addr.is_private or addr.is_link_local or addr.is_multicast
            or addr.is_reserved or addr.is_unspecified or not addr.is_global):
        return False
    return True


def _resolve_callback_host(host: str, port: int) -> list[str]:
    import socket

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise ValueError(f"callback_url host could not be resolved: {host}") from None
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and sockaddr[0] not in ips:
            ips.append(sockaddr[0])
    if not ips:
        raise ValueError(f"callback_url host could not be resolved: {host}")
    return ips


def _callback_target(url: str | None):
    """Validate a callback URL and return (raw, parts, host, port, ips) or None.

    Resolves the host once and rejects non-public targets (loopback, private,
    link-local, multicast, reserved, unspecified and IPv4-mapped IPv6) so a
    callback cannot be pointed at internal services. Local tests can opt in
    to loopback with REUSE_ALLOW_LOOPBACK_CALLBACKS=1.
    """
    from urllib.parse import urlsplit

    if url is None:
        return None
    raw = str(url).strip()
    if not raw:
        return None
    if len(raw) > 2048:
        raise ValueError("callback_url is too long")
    if any(c.isspace() for c in raw):
        raise ValueError("callback_url must not contain whitespace")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("callback_url must be an http or https URL")
    if parts.username or parts.password:
        raise ValueError("callback_url must not include credentials")
    host = parts.hostname
    if "%" in host:
        raise ValueError("callback_url host is not allowed")
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    except ValueError:
        raise ValueError("callback_url has an invalid port") from None
    ips = _resolve_callback_host(host, port)
    for ip in ips:
        if not _callback_ip_allowed(ip):
            raise ValueError("callback_url must target a public address")
    return raw, parts, host, port, ips


def _validate_callback_url(url: str | None) -> str:
    """Return a validated http/https callback URL, or '' when unset.

    Resolves the host and rejects non-public targets (loopback, private,
    link-local, multicast, reserved, unspecified and IPv4-mapped IPv6) so a
    callback cannot be pointed at internal services. Local tests can opt in
    to loopback with REUSE_ALLOW_LOOPBACK_CALLBACKS=1.
    """
    target = _callback_target(url)
    return target[0] if target is not None else ""


def _same_ip(a: str, b: str) -> bool:
    import ipaddress

    try:
        return (ipaddress.ip_address(str(a).split("%", 1)[0])
                == ipaddress.ip_address(str(b).split("%", 1)[0]))
    except ValueError:
        return False


def _post_pinned(scheme: str, host: str, port: int, ips: list[str], path: str,
                 body: bytes, timeout: float) -> int:
    """POST to one of the validated IPs, keeping the original Host/SNI.

    Connecting to the already-validated address (instead of letting the HTTP
    client resolve the hostname again) closes the DNS-rebinding window between
    validation and connection.
    """
    import http.client
    import socket
    import ssl

    last_exc: Exception | None = None
    for ip in ips:
        sock = None
        try:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect((ip, port))
            peer = sock.getpeername()[0]
            if not _same_ip(peer, ip):
                raise OSError("callback connection peer does not match the validated address")
            if scheme == "https":
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=host)
            conn_cls = (http.client.HTTPSConnection if scheme == "https"
                        else http.client.HTTPConnection)
            conn = conn_cls(host, port, timeout=timeout)
            conn.sock = sock
            try:
                conn.request("POST", path, body=body, headers={
                    "Content-Type": "application/json",
                    "User-Agent": "reuse-server-callback/1",
                })
                resp = conn.getresponse()
                try:
                    resp.read(1024)
                except Exception:
                    pass
                return int(resp.status)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception as e:
            last_exc = e
            try:
                if sock is not None:
                    sock.close()
            except Exception:
                pass
    if last_exc is not None:
        raise last_exc
    raise OSError("no validated callback address")


def _deliver_callback(url: str, payload: dict, *, timeout: float | None = None,
                      retries: int = 1, retry_delay: float | None = None) -> dict:
    """POST a JSON callback with a bounded timeout and at most one retry.

    Redirects are refused (no following to a different target). Before every
    attempt the host is re-resolved and validated, and the connection is
    pinned to the validated IP with the original Host header and TLS SNI, so
    DNS rebinding cannot redirect the POST to an internal address.
    """
    timeout = _env_number("REUSE_CALLBACK_TIMEOUT_S", DEFAULT_CALLBACK_TIMEOUT_S,
                          minimum=0.001) if timeout is None else float(timeout)
    retry_delay = _env_number("REUSE_CALLBACK_RETRY_S", DEFAULT_CALLBACK_RETRY_S,
                              minimum=0.0) if retry_delay is None else float(retry_delay)
    body = json.dumps(payload).encode("utf-8")
    attempts = max(1, min(2, int(retries) + 1))
    last_error = ""
    status = 0
    for attempt in range(attempts):
        try:
            target = _callback_target(url)
        except ValueError as e:
            return {"ok": False, "status": 0, "attempts": attempt,
                    "error": str(e)[:300]}
        if target is None:
            return {"ok": False, "status": 0, "attempts": attempt,
                    "error": "callback_url is empty"}
        _raw, parts, host, port, ips = target
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        status = 0
        try:
            status = _post_pinned(parts.scheme.lower(), host, port, ips, path, body, timeout)
            if 200 <= status < 300:
                return {"ok": True, "status": status, "attempts": attempt + 1, "error": ""}
            last_error = f"HTTP {status}"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"[:300]
        if attempt + 1 < attempts and retry_delay > 0:
            time.sleep(retry_delay)
    return {"ok": False, "status": status, "attempts": attempts, "error": last_error[:300]}


def _callback_job_payload(job_id: str, rec: dict) -> dict:
    stage = rec.get("stage", "unknown")
    ext = rec.get("fmt", "flac")
    size = int(rec.get("size") or len(FILES.get(job_id, b"")) or _job_file_bytes(job_id))
    base = (rec.get("base_url") or "").rstrip("/")
    path = f"/jobs/{job_id}/result"
    url = f"{base}{path}" if base else path
    error = rec.get("message", "") if stage in ("error", "cancelled") else ""
    if stage == "cancelled" and not error:
        error = "cancelled"
    name = rec.get("filename") or f"{job_id}.{ext}"
    return {
        "kind": "job", "id": job_id, "status": stage,
        "result_url": url if stage == "done" else "",
        "download_url": url if stage == "done" else "",
        "size": size, "error": error[:500], "fmt": ext,
        "created": rec.get("created") or 0,
        "finished": rec.get("finished") or 0,
        "files": [{"name": name, "size": size, "status": stage, "fmt": ext,
                   "url": url if stage == "done" else ""}],
    }


def _callback_batch_payload(batch_id: str, rec: dict) -> dict:
    stage = rec.get("stage", "unknown")
    fmt = rec.get("fmt", "flac")
    base = (rec.get("base_url") or "").rstrip("/")
    files = []
    total = 0
    for i, f in enumerate(rec.get("files") or []):
        status = f.get("status", "pending")
        size = int(f.get("out_size") or 0)
        total += size
        path = f"/batch/{batch_id}/file/{i}/result"
        url = f"{base}{path}" if base else path
        files.append({"index": i, "name": f.get("name", ""), "status": status,
                      "size": size, "fmt": f.get("fmt") or fmt,
                      "url": url if status == "done" else "",
                      "error": f.get("error", "")})
    first = next((f["url"] for f in files if f["url"]), "")
    error = rec.get("message", "") if stage in ("error", "cancelled") else ""
    if stage == "cancelled" and not error:
        error = "cancelled"
    if stage == "error" and not error:
        error = next((f["error"] for f in files if f.get("error")), "") or "batch failed"
    status_path = f"/batch/{batch_id}"
    return {
        "kind": "batch", "id": batch_id, "status": stage,
        "result_url": first, "download_url": first,
        "status_url": f"{base}{status_path}" if base else status_path,
        "size": total, "error": error[:500], "fmt": fmt,
        "created": rec.get("created") or 0,
        "finished": rec.get("finished") or 0,
        "total": len(files),
        "done": sum(1 for f in files if f["status"] == "done"),
        "failed": sum(1 for f in files if f["status"] == "error"),
        "files": files,
    }


def _callback_retry_s() -> float:
    return _env_number("REUSE_CALLBACK_RETRY_S", DEFAULT_CALLBACK_RETRY_S, minimum=0.0)


def _claim_callback(store: dict, key: str, rec: dict, now: float) -> dict | None:
    claim = rec.get("callback_claim")
    try:
        if claim and now - float(claim) < CALLBACK_CLAIM_TTL_S:
            return None
        if now < float(rec.get("callback_next_try") or 0):
            return None
        if int(rec.get("callback_tries") or 0) >= CALLBACK_MAX_TRIES:
            return None
    except (TypeError, ValueError):
        pass
    claimed = {**rec, "callback_claim": now, "callback_at": round(now)}
    store[key] = claimed
    return claimed


def _finish_callback(store: dict, key: str, result: dict, now: float) -> None:
    cur = store.get(key)
    if not isinstance(cur, dict):
        return
    ok = bool(result.get("ok"))
    try:
        prev_tries = int(cur.get("callback_tries") or 0)
    except (TypeError, ValueError):
        prev_tries = 0
    upd = {**cur, "callback_ok": ok,
           "callback_sent": ok,
           "callback_status": result.get("status", 0),
           "callback_error": result.get("error", ""),
           "callback_attempts": result.get("attempts", 0)}
    upd.pop("callback_claim", None)
    if ok:
        upd["callback_at"] = round(now)
        upd["callback_tries"] = 0
        upd.pop("callback_next_try", None)
    else:
        tries = prev_tries + 1
        upd["callback_tries"] = tries
        base = _callback_retry_s()
        upd["callback_next_try"] = (0 if base <= 0
                                    else round(now + min(300.0, base * (2 ** (tries - 1)))))
    store[key] = upd


def _maybe_callback_job(job_id: str) -> dict | None:
    now = time.time()
    with LOCK:
        rec = JOBS.get(job_id)
        if not isinstance(rec, dict):
            return None
        url = rec.get("callback_url") or ""
        if not url or rec.get("callback_sent") or rec.get("stage") not in ("done", "error", "cancelled"):
            return None
        claimed = _claim_callback(JOBS, job_id, rec, now)
        if claimed is None:
            return None
    result = _deliver_callback(url, _callback_job_payload(job_id, claimed))
    with LOCK:
        _finish_callback(JOBS, job_id, result, time.time())
    return result


def _maybe_callback_batch(batch_id: str) -> dict | None:
    now = time.time()
    with LOCK:
        rec = BATCHES.get(batch_id)
        if not isinstance(rec, dict):
            return None
        url = rec.get("callback_url") or ""
        if not url or rec.get("callback_sent") or rec.get("stage") not in ("done", "error", "cancelled"):
            return None
        claimed = _claim_callback(BATCHES, batch_id, rec, now)
        if claimed is None:
            return None
    result = _deliver_callback(url, _callback_batch_payload(batch_id, claimed))
    with LOCK:
        _finish_callback(BATCHES, batch_id, result, time.time())
    return result


def _result_job_view(job_id: str, st: dict) -> dict:
    stage = st.get("stage", "unknown")
    fmt = st.get("fmt", "flac")
    size = int(st.get("size") or len(FILES.get(job_id, b"")) or _job_file_bytes(job_id))
    created = st.get("created") or st.get("updated_at") or 0
    finished = st.get("finished") or st.get("updated_at") or 0
    name = st.get("filename") or f"{job_id}.{fmt}"
    url = f"/jobs/{job_id}/result" if stage == "done" else ""
    return {
        "id": job_id, "kind": "job", "status": stage,
        "source": st.get("source", ""),
        "created": created, "finished": finished,
        "filename": name, "fmt": fmt, "size": size,
        "elapsed": float(st.get("elapsed") or 0),
        "gpu": st.get("gpu", ""),
        "duration": float(st.get("duration") or 0),
        "audio": float(st.get("duration") or 0),
        "channels": int(st.get("channels") or 0),
        "sample_rate": int(st.get("sample_rate") or 0),
        "files": [{"name": name, "size": size, "status": stage, "fmt": fmt, "url": url}],
        "download_url": url,
        "error": st.get("message", "") if stage in ("error", "cancelled") else "",
        "callback_sent": bool(st.get("callback_sent")),
    }


def _result_batch_view(batch_id: str, b: dict) -> dict:
    stage = b.get("stage", "unknown")
    fmt = b.get("fmt", "flac")
    files = []
    total = 0
    for i, f in enumerate(b.get("files") or []):
        status = f.get("status", "pending")
        size = int(f.get("out_size") or 0)
        total += size
        url = f"/batch/{batch_id}/file/{i}/result" if status == "done" else ""
        files.append({"index": i, "name": f.get("name", ""), "size": size,
                      "status": status, "fmt": f.get("fmt") or fmt,
                      "duration": float(f.get("duration") or 0),
                      "channels": int(f.get("channels") or 0),
                      "url": url, "error": f.get("error", "")})
    first = next((f["url"] for f in files if f["url"]), "")
    error = b.get("message", "") if stage in ("error", "cancelled") else ""
    if stage == "error" and not error:
        error = next((f["error"] for f in files if f.get("error")), "") or "batch failed"
    audio = round(sum(float(f.get("duration") or 0) for f in (b.get("files") or [])), 2)
    return {
        "id": batch_id, "kind": "batch", "status": stage,
        "source": b.get("source", ""),
        "created": b.get("created") or 0,
        "finished": b.get("finished") or b.get("updated_at") or 0,
        "filename": (files[0]["name"] if len(files) == 1 and files and files[0].get("name")
                     else (f"{len(files)} files · {files[0]['name']}"
                           if files and files[0].get("name") else f"batch {batch_id}")),
        "fmt": fmt, "size": total, "files": files,
        "elapsed": float(b.get("elapsed") or 0),
        "gpu": b.get("gpu", ""),
        "duration": audio, "audio": audio,
        "download_url": first, "error": error,
        "done": sum(1 for f in files if f["status"] == "done"),
        "failed": sum(1 for f in files if f["status"] == "error"),
        "total": len(files),
        "callback_sent": bool(b.get("callback_sent")),
    }


def _cleanup_expired(now: float | None = None) -> dict:
    ttl = _result_ttl_hours()
    if ttl <= 0:
        return {"jobs": 0, "batches": 0, "ingests": 0, "disabled": True}
    now = time.time() if now is None else float(now)
    cutoff = now - ttl * 3600
    removed = {"jobs": 0, "batches": 0, "ingests": 0}
    with LOCK:
        for k, st in list(JOBS.items()):
            if not isinstance(st, dict) or st.get("stage") not in TERMINAL:
                continue
            ts = st.get("finished") or st.get("updated_at") or st.get("created") or 0
            if ts and ts < cutoff:
                JOBS.pop(k, None)
                FILES.pop(k, None)
                _drop_job_file(k)
                removed["jobs"] += 1
        for k, b in list(BATCHES.items()):
            if not isinstance(b, dict) or b.get("stage") not in TERMINAL:
                continue
            ts = b.get("finished") or b.get("updated_at") or b.get("created") or 0
            if ts and ts < cutoff:
                _drop_batch(k)
                removed["batches"] += 1
        for k, r in list(INGESTS.items()):
            if not isinstance(r, dict) or r.get("stage") not in TERMINAL:
                continue
            ts = r.get("finished") or r.get("created") or 0
            if ts and now - ts > INGEST_TTL_S:
                _drop_ingest(k)
                removed["ingests"] += 1
    return removed


_RATE_BUCKETS: dict[str, tuple[float, float]] = {}
_RATE_LOCK = threading.Lock()


def _rate_limit_settings() -> tuple[float, float]:
    """Local rate limiting is opt-in (REUSE_RATE_LIMIT_RPM, default 0 = off)."""
    rpm = _env_number("REUSE_RATE_LIMIT_RPM", 0.0, minimum=0.0)
    burst = _env_number("REUSE_RATE_LIMIT_BURST", 40.0, minimum=0.0)
    if rpm <= 0:
        return 0.0, 0.0
    if burst <= 0:
        burst = max(1.0, min(rpm, 40.0))
    return rpm, burst


def _rate_take(key: str) -> tuple[bool, float]:
    rpm, burst = _rate_limit_settings()
    if rpm <= 0:
        return True, 0.0
    now = time.monotonic()
    rate = rpm / 60.0
    with _RATE_LOCK:
        tokens, last = _RATE_BUCKETS.get(key, (burst, now))
        tokens = min(burst, tokens + max(0.0, now - last) * rate)
        if tokens >= 1.0:
            _RATE_BUCKETS[key] = (tokens - 1.0, now)
            return True, 0.0
        _RATE_BUCKETS[key] = (tokens, now)
        return False, (1.0 - tokens) / rate if rate > 0 else 0.0


def _cors_origins() -> list[str]:
    raw = os.environ.get("REUSE_CORS_ORIGINS") or ""
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def _drop_job_file(k: str) -> None:
    """Remove a disk-backed single-job result (call under LOCK).

    Never delete an arbitrary parent directory: a CLI-synced result may live in
    the user's own folder, and rmtree-ing it would wipe their files.
    """
    p = JOB_FILES.pop(k, None)
    if p is not None:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        parent = p.parent
        if (parent.name.startswith(("reuse_cli_", "reuse_web_"))
                and parent.parent == Path(tempfile.gettempdir())):
            shutil.rmtree(parent, ignore_errors=True)


def _job_file_bytes(k: str) -> int:
    p = JOB_FILES.get(k)
    if p is None:
        return 0
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _batch_result_bytes(b: dict) -> int:
    """Bytes of finished batch inputs + outputs still sitting in its temp dir."""
    total = 0
    for f in b.get("files") or []:
        for key in ("out_path", "src", "staged"):
            p = f.get(key)
            if p:
                try:
                    total += Path(p).stat().st_size
                except OSError:
                    pass
    return total


def _store_bytes() -> int:
    """Bytes parked in memory, on disk for single jobs, or reserved by batches."""
    total = sum(len(v) for v in FILES.values())
    total += sum(_job_file_bytes(k) for k in JOB_FILES)
    for b in BATCHES.values():
        if b.get("stage") in TERMINAL:
            total += _batch_result_bytes(b)
            continue
        for f in b["files"]:
            data = f.get("data")
            total += len(data) if data is not None else int(f.get("size") or 0)
    return total


def _memory_bytes() -> int:
    """Single-job payloads held in memory (FILES)."""
    return sum(len(v) for v in FILES.values())


def _recently_finished(rec: dict) -> bool:
    """A result finished moments ago may still be on its way to the page."""
    fin = rec.get("finished")
    return bool(fin) and time.time() - fin < EVICT_GRACE_S


def _drop_batch(batch_id: str) -> None:
    """Forget a batch and its staged files/outputs on disk (call under LOCK)."""
    b = BATCHES.pop(batch_id, None)
    if b and b.get("dir"):
        shutil.rmtree(b["dir"], ignore_errors=True)


def _batch_cleanup_deleted(batch_id: str) -> None:
    """Remove the temp dir of a batch deleted while its runner was live."""
    with LOCK:
        d = DELETED_BATCH_DIRS.pop(batch_id, None)
        CANCELED.discard(batch_id)
    if d:
        shutil.rmtree(d, ignore_errors=True)


def _evictable_job_bytes_locked() -> int:
    """Bytes held by finished jobs/batches that eviction may drop."""
    total = sum(len(FILES.get(k, b"")) + _job_file_bytes(k) for k, st in JOBS.items()
               if isinstance(st, dict) and st.get("stage") in TERMINAL
               and not _recently_finished(st))
    total += sum(_batch_result_bytes(b) for b in BATCHES.values()
                 if isinstance(b, dict) and b.get("stage") in TERMINAL
                 and not _recently_finished(b))
    return total


def _evict_locked(need: int = 0) -> None:
    """Drop finished jobs and batches (oldest first) until count and bytes are in budget."""
    total = _store_bytes()
    budget = _max_store_bytes()
    for k in list(JOBS):
        if len(JOBS) <= MAX_JOBS and total + need <= budget:
            break
        st = JOBS.get(k) or {}
        if st.get("stage") not in TERMINAL or _recently_finished(st):
            continue  # never evict a live job
        total -= len(FILES.pop(k, b"")) + _job_file_bytes(k)
        _drop_job_file(k)
        JOBS.pop(k, None)
    for k in sorted(BATCHES,
                    key=lambda x: BATCHES[x].get("finished") or BATCHES[x].get("updated_at") or 0):
        if len(BATCHES) <= MAX_BATCHES and (need <= 0 or total + need <= budget):
            break
        b = BATCHES.get(k)
        if not isinstance(b, dict) or b.get("stage") not in TERMINAL or _recently_finished(b):
            continue  # its results live on disk; only finished batches go
        total -= _batch_result_bytes(b) + sum(len(f["data"]) for f in b["files"] if f.get("data"))
        _drop_batch(k)


def _evict_memory_locked(need: int) -> None:
    """Make room for a single-job payload without touching live jobs or batches."""
    cap = min(_max_store_bytes(), MAX_MEMORY)
    for k in list(JOBS):
        if _memory_bytes() + need <= cap:
            break
        st = JOBS.get(k) or {}
        if st.get("stage") not in TERMINAL or _recently_finished(st):
            continue
        FILES.pop(k, None)
        _drop_job_file(k)
        JOBS.pop(k, None)


def _batch_group_bytes() -> int:
    """Input bytes per container call (REUSE_BATCH_MB), mirroring cli._max_group_bytes."""
    raw = os.environ.get("REUSE_BATCH_MB")
    if raw is None or not str(raw).strip():
        return 256 * 1048576
    try:
        mb = float(raw)
    except ValueError:
        return 256 * 1048576
    if not math.isfinite(mb) or mb < 0:
        return 256 * 1048576
    return int(mb * 1048576)


def _store_view() -> dict:
    return {"bytes": _store_bytes(), "max": _max_store_bytes(), "max_file": _max_file_bytes(),
            "jobs": len(JOBS), "batches": len(BATCHES), "batch_bytes": _batch_group_bytes()}


def _probe_duration(payload: bytes) -> float:
    """Real duration of the uploaded file (ffprobe needs a seekable file), size fallback."""
    import tempfile

    try:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "probe.bin"
            path.write_bytes(payload)  # closed before ffprobe opens it (Windows)
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(path)],
                               capture_output=True, check=True, timeout=30)
        return max(float(r.stdout.strip()), 0.1)
    except Exception:
        return max(len(payload) / 12000.0, 2.0)


def _interrupt_proc(proc) -> None:
    """Ask a CLI process to stop cleanly; Windows Popen has no SIGINT, so terminate."""
    try:
        proc.send_signal(signal.SIGINT)
    except (ValueError, OSError):
        try:
            proc.terminate()
        except Exception:
            pass


def _stop_proc(proc, grace_s: float = 10.0) -> None:
    """Interrupt a live CLI process and kill it if it ignores the interrupt."""
    if proc is None or proc.poll() is not None:
        return
    _interrupt_proc(proc)
    timer = threading.Timer(grace_s, lambda: proc.poll() is None and proc.kill())
    timer.daemon = True
    timer.start()


def _enhance_params(q: dict) -> tuple[dict, str]:
    """Parse and validate the shared enhance query params; returns (params, error)."""
    params = {k: (q.get(k) or [None])[0] for k in
              ("sr", "window", "hop", "amp", "mono", "start", "end", "gpu", "fmt")}
    sr = params.get("sr")
    if sr is not None and sr != "":
        try:
            value = int(sr)
        except (TypeError, ValueError):
            return params, "sr must be a non-negative integer"
        if value < 0:
            return params, "sr must be a non-negative integer"
    for key in ("window", "hop", "start", "end"):
        raw = params.get(key)
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return params, f"{key} must be a finite number >= 0"
        if not math.isfinite(value) or value < 0:
            return params, f"{key} must be a finite number >= 0"
    amp = params.get("amp")
    if amp is not None and amp != "" and amp not in ("bf16", "none"):
        return params, "amp must be bf16 or none"
    return params, ""


def _walk_job(job_id: str, duration: float, fmt: str = "flac") -> None:
    """Fake but realistic stage progression.

    Timings mimic the real backend's shape (RTF ~0.5 for the current
    stereo/bf16 defaults at 48 kHz + ~2 s of overhead), so the receipt shows
    plausible numbers instead of invented ones. The audio itself is still the
    stub's passthrough - the receipt says so.
    """
    RTF, OVERHEAD = 0.5, 2.0
    with LOCK:
        prev = dict(JOBS.get(job_id) or {})
    created = prev.get("created") or time.time()
    filename = prev.get("filename") or ""
    callback_url = prev.get("callback_url") or ""
    base_url = prev.get("base_url") or ""
    base = {"created": created, "filename": filename,
            "callback_url": callback_url, "base_url": base_url}

    def cancelled() -> bool:
        with LOCK:
            if job_id not in CANCELED:
                return False
            CANCELED.discard(job_id)
            if job_id not in DELETED:
                JOBS[job_id] = {**base, "stage": "cancelled", "message": "cancelled",
                                "elapsed": round(OVERHEAD + RTF * duration, 1),
                                "finished": time.time()}
        _maybe_callback_job(job_id)
        return True

    def gone() -> bool:
        with LOCK:
            return job_id in DELETED

    try:
        time.sleep(STUB_TICK * 8)
        if gone():
            return
        with LOCK:
            if job_id in DELETED:
                return
            JOBS[job_id] = {**base, "stage": "decoding", "elapsed": 0.4}
        time.sleep(STUB_TICK * 8)
        total = 24
        for i in range(total + 1):
            time.sleep(STUB_TICK)
            if cancelled() or gone():
                return
            proc = duration * i / total
            with LOCK:
                if job_id in DELETED:
                    return
                JOBS[job_id] = {**base, "stage": "enhancing", "windows_total": total,
                                "windows_done": i,
                                "window": 30.0, "hop": 15.0, "duration": round(duration, 1),
                                "progress": round(i / total, 4),
                                "processed": round(proc, 1), "elapsed": round(OVERHEAD + RTF * proc, 1),
                                "gpu": "stub"}
        with LOCK:
            if job_id in DELETED:
                return
            JOBS[job_id] = {**base, "stage": "encoding",
                            "elapsed": round(OVERHEAD + RTF * duration, 1), "gpu": "stub"}
        time.sleep(STUB_TICK * 4)
        if cancelled() or gone():
            return
        with LOCK:
            if job_id in DELETED:
                return
            st = dict(JOBS[job_id])
            st.update({"stage": "done", "elapsed": round(OVERHEAD + RTF * duration, 1),
                       "duration": round(duration, 1), "window": 30.0, "hop": 15.0,
                       "fmt": fmt, "gpu": "stub", "size": len(FILES.get(job_id, b"")),
                       "finished": time.time(), **base})
            JOBS[job_id] = st
        _maybe_callback_job(job_id)
    finally:
        with LOCK:
            DELETED.discard(job_id)
            CANCELED.discard(job_id)


PROGRESS_RE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\].*?(\d+(?:\.\d+)?)\s*%")
FAILED_RE = re.compile(r"^\s*(\S+)\s*:\s+(.+?)\s*$")
STAGED_RE = re.compile(r"^\d{4}\.")
DONE_RE = re.compile(r"(\d{4})\.enhanced\.[A-Za-z0-9]+$")
WARN_RE = re.compile(r"^(?:.*?:\d+:\s*)?(?:UserWarning|DeprecationWarning|FutureWarning|"
                     r"RuntimeWarning|ResourceWarning|ServerWarning):|^warnings\.warn\(")


def _is_warning_line(line: str) -> bool:
    """Python/Modal warning noise (e.g. ~/.modal.toml permissions) is not CLI output."""
    return bool(WARN_RE.match((line or "").strip()))


def _failure_tail(log: list[str], n: int = 3) -> str:
    """Last meaningful lines of an enhance log for an error message.

    Warnings and progress-bar redraws must never crowd out the actual failure:
    Modal >=1.5 emits startup warnings that otherwise become the whole message.
    """
    clean = [ln for ln in log if not _is_warning_line(ln)
             and "█" not in ln and "░" not in ln]
    if not clean:
        # A silent kill still has progress state; warnings alone are not a cause.
        clean = [ln for ln in log if not _is_warning_line(ln)]
    return " | ".join(clean[-n:])


def _parse_done(line: str) -> tuple[int, str] | None:
    """`(index, out_path)` from the CLI's `name -> /out/0001.enhanced.flac (… s audio · …)`."""
    if " -> " not in line:
        return None
    _src, _, rhs = line.partition(" -> ")
    dst = rhs.strip()
    if dst.endswith(")") and "  (" in dst:
        dst = dst.rsplit("  (", 1)[0].strip()
    m = DONE_RE.search(dst)
    if not m:
        return None
    return int(m.group(1)) - 1, dst


def _parse_progress(line: str) -> tuple[int, float] | None:
    """`(1-based file index, fraction)` from the CLI's `[i/N] … 45.0%` batch bar."""
    m = PROGRESS_RE.search(line)
    if not m:
        return None
    return max(1, int(m.group(1))), min(1.0, max(0.0, float(m.group(3)) / 100.0))


def _batch_deadline(durations: list[float]) -> float:
    """Kill deadline for one batch: scaled to its audio, never a flat 30 min.

    ~0.6 GPU-seconds per audio-second (stereo bf16 at 48 kHz) plus startup,
    tripled for slow files, floored at 30 min and capped at the CLI's 4 h.
    """
    est = sum(max(0.0, d) for d in durations) * 0.6 + 60.0
    return min(4 * 3600, max(1800, 3 * est + 900))


def _batch_touch(batch_id: str, **fields) -> None:
    """Update a batch record under the lock (progress writes never race a reader)."""
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is not None:
            b.update(fields)


def _batch_view(b: dict) -> dict:
    """JSON-safe snapshot: results stay on disk, only their metadata crosses."""
    files = [{"name": f["name"], "size": f["size"], "status": f["status"],
              "progress": round(f.get("progress", 0.0), 4), "error": f.get("error", ""),
              "duration": f.get("duration", 0.0), "channels": int(f.get("channels") or 0),
              "out_size": f.get("out_size", 0), "fmt": f.get("fmt", "")} for f in b["files"]]
    return {
        "stage": b["stage"], "index": b.get("index", 0), "total": len(files), "files": files,
        "done": sum(1 for f in files if f["status"] == "done"),
        "failed": sum(1 for f in files if f["status"] == "error"),
        "audio": round(sum(f["duration"] for f in files), 2),
        "elapsed": b.get("elapsed", 0.0), "gpu": b.get("gpu", "L40S"), "fmt": b.get("fmt", "flac"),
        "message": b.get("message", ""), "log": b.get("log", [])[-12:],
    }


def _media_type(path: Path) -> str:
    """Content-Type for a staged media file (mimetypes alone says audio/x-wav on macOS)."""
    return {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4", "mp4": "video/mp4",
            "flac": "audio/flac"}.get(path.suffix.lower().lstrip(".")) \
        or mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _batch_stage_for(files: list[dict]) -> str:
    """done when anything succeeded (partial failure is normal); error otherwise."""
    return "done" if any(f["status"] == "done" for f in files) else "error"


# ---------------------------------------------------------------- youtube
OUT_EXTS: tuple[str, ...] | None = None  # what this repo's CLI will write


def _cli_out_exts() -> tuple[str, ...]:
    """`--out-ext` choices of the CLI next door, cached: mp4 arrived in a later one."""
    global OUT_EXTS
    if OUT_EXTS is not None:
        return OUT_EXTS
    exts: tuple[str, ...] = ("flac", "wav", "mp3", "m4a")
    try:
        r = subprocess.run(_reuse_cmd("enhance", "--help"), cwd=str(ROOT.parent),
                           capture_output=True, text=True, timeout=60)
        m = re.search(r"--out-ext\s+\{([a-z0-9,]+)\}", r.stdout)
        found = tuple(x for x in (m.group(1).split(",") if m else ()) if x)
        if "flac" in found:
            exts = found
        elif re.search(r"--out-ext[^\n]{0,120}\bmp4\b", r.stdout):
            exts = (*exts, "mp4")  # wrapped help text still names the choice
    except Exception:
        pass  # a CLI that cannot be asked keeps the safe set
    OUT_EXTS = exts
    return exts


def _mp4_batch() -> bool:
    """Whether a batch can keep the picture: `--out-ext mp4` in this CLI."""
    return "mp4" in _cli_out_exts()


YT_SETUP = {"stage": "idle", "error": "", "log": "", "path": "",
            "started": 0.0, "finished": 0.0}


def _youtube_setup_state() -> dict:
    with LOCK:
        return dict(YT_SETUP)


def youtube_setup_start() -> dict:
    """Build blood-yt into ~/.cache/reuse/blood-yt in the background (no sudo, no prompts)."""
    with LOCK:
        if YT_SETUP["stage"] == "running":
            return dict(YT_SETUP)
        cmd = yt.blood_command()
        if cmd is not None:
            YT_SETUP.update(stage="done", error="", path=cmd[0], finished=time.time())
            return dict(YT_SETUP)
        if not yt.setup_available():
            YT_SETUP.update(stage="error", error="blood/yt is not in this checkout - "
                                                  "run from a repo checkout")
            return dict(YT_SETUP)
        YT_SETUP.update(stage="running", error="", log="", path="",
                        started=time.time(), finished=0.0)

    def run() -> None:
        def log(msg: str) -> None:
            with LOCK:
                YT_SETUP["log"] = (str(YT_SETUP.get("log") or "") + "\n" + msg).strip()[-4000:]

        try:
            res = yt.setup_blood(log=log)
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}", "path": "", "log": ""}
        with LOCK:
            if res.get("ok"):
                YT_SETUP.update(stage="done", error="", path=str(res.get("path") or ""),
                                log=(str(res.get("log") or YT_SETUP.get("log") or ""))[-4000:],
                                finished=time.time())
            else:
                YT_SETUP.update(stage="error",
                                error=str(res.get("error") or "setup failed")[:300],
                                log=(str(res.get("log") or YT_SETUP.get("log") or ""))[-4000:],
                                finished=time.time())

    threading.Thread(target=run, daemon=True).start()
    return _youtube_setup_state()


def youtube_status() -> dict:
    """What the console can offer: yt-dlp, the native fallback, MP4 batches, setup state."""
    if STUB_YOUTUBE:
        return {"available": True, "backend": "stub", "version": "stub", "hint": "",
                "mp4": _mp4_batch(), "download_available": True, "ready": True,
                "blood_available": False, "blood_path": "", "setup_available": False,
                "setup_stage": "idle", "setup_error": "", "setup_command": "reuse youtube-setup"}
    ok = yt.available()
    backend = yt.effective_backend()
    blood_cmd = yt.blood_command()
    blood_ok = blood_cmd is not None
    setup = _youtube_setup_state()
    return {
        "available": ok,
        "backend": backend,
        "version": yt.version() if ok else "",
        "hint": "" if ok else yt.INSTALL_HINT,
        "mp4": _mp4_batch(),
        "download_available": ok or backend == "blood" or blood_ok,
        "ready": ok or blood_ok,
        "blood_available": blood_ok,
        "blood_path": blood_cmd[0] if blood_cmd else "",
        "setup_available": yt.setup_available(),
        "setup_stage": "done" if blood_ok else setup["stage"],
        "setup_error": setup["error"],
        "setup_command": "reuse youtube-setup",
        "cookies": yt.COOKIES_CACHE.is_file(),
    }


def _youtube_error_payload(e: yt.YouTubeError) -> dict:
    """A resolve/download error, flagging the native-downloader setup on a bot check."""
    payload = {"detail": str(e), "kind": e.kind}
    low = str(e).lower()
    if e.reason == "bot_check" or any(k in low for k in (
            "age-restricted", "private video", "sign in to confirm", "cookies")):
        payload["needs_login"] = True
    if e.reason == "bot_check" and yt.blood_command() is None:
        payload["needs_setup"] = True
        payload["setup_available"] = yt.setup_available()
        payload["setup_command"] = "reuse youtube-setup"
    return payload


_BROWSERS = {"chrome", "chromium", "firefox", "safari", "edge", "brave", "opera",
             "vivaldi", "whale"}


def _clean_browser(value) -> str | None:
    """Allowlisted browser name (or browser:profile) for --cookies-from-browser."""
    if not isinstance(value, str):
        return None
    val = value.strip().lower()
    if not val or len(val) > 80:
        return None
    base = val.split(":", 1)[0]
    return val if base in _BROWSERS else None


def _stub_resolve(link: str) -> dict:
    """Deterministic YouTube listing for --stub: playlists get 3 entries, videos 1."""
    from urllib.parse import parse_qs, urlsplit

    parts = urlsplit(link)
    q = parse_qs(parts.query)
    is_list = bool(q.get("list")) or "/playlist" in parts.path or "/channel/" in parts.path \
        or "/@" in parts.path
    if is_list:
        try:
            n = int((q.get("count") or ["3"])[0])
        except (TypeError, ValueError):
            n = 3
        n = max(1, min(n, 200))
        stereo = "stereo" in link.lower()
        entries = [{"id": f"stub{i}",
                    "url": f"https://www.youtube.com/watch?v=stub{i}"
                           + (f"&stereo=1&dur={60 * i}" if stereo else ""),
                    "title": f"Stub track {i}", "duration": float(60 * i),
                    "channel": "Stub Channel", "thumbnail": ""} for i in range(1, n + 1)]
        return {"kind": "playlist", "id": "stubPL", "url": link, "title": "Stub playlist",
                "duration": 0.0, "channel": "Stub Channel", "entries": entries,
                "count": len(entries), "truncated": False}
    vid = (q.get("v") or [""])[0] or (parts.path.rsplit("/", 1)[-1] if parts.path else "") or "stubvid"
    title = f"Stub video {vid}"
    return {"kind": "video", "id": vid, "url": link, "title": title, "duration": 42.0,
            "channel": "Stub Channel", "count": 1, "truncated": False,
            "entries": [{"id": vid, "url": link, "title": title, "duration": 42.0,
                         "channel": "Stub Channel", "thumbnail": ""}]}


def _stub_wav(seconds: float = 0.5, sr: int = 8000, channels: int = 1) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds) * channels)
    return buf.getvalue()


def _stub_youtube_download(ingest_id: str) -> None:
    """Fake YouTube download for --stub: a tiny WAV or MP4, no network.

    A URL containing "fail" fails; one containing "flaky" fails its first
    attempt and succeeds on retry, so the console's retry paths are testable.
    """
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None or rec["stage"] == "cancelled":
            return
        quality, d, url = rec["quality"], Path(rec["dir"]), str(rec.get("url") or "")
        rec["stage"] = "resolving"
    try:
        time.sleep(STUB_TICK * 4)
        _ingest_touch(ingest_id, stage="downloading", progress=0.5)
        time.sleep(STUB_TICK * 4)
        with LOCK:
            rec = INGESTS.get(ingest_id)
            if rec is None or rec["stage"] == "cancelled":
                shutil.rmtree(d, ignore_errors=True)
                return
        low = url.lower()
        if "fail" in low:
            _ingest_fail(ingest_id, "stub: simulated download failure")
            return
        if "flaky" in low:
            with LOCK:
                first = url not in STUB_YT_FAIL_ONCE
                if first:
                    STUB_YT_FAIL_ONCE.add(url)
            if first:
                _ingest_fail(ingest_id, "stub: simulated transient download failure")
                return
        d.mkdir(parents=True, exist_ok=True)
        if quality == "video":
            path = d / "stub.mp4"
            path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
            duration = 0.0
            channels = 2
        else:
            path = d / "stub.wav"
            stereo = "stereo" in low
            path.write_bytes(_stub_wav(sr=48000, channels=2) if stereo else _stub_wav())
            m = re.search(r"[?&]dur=([0-9.]+)", url)
            duration = float(m.group(1)) if m else 0.5
            channels = 2 if stereo else 1
        size = path.stat().st_size
        with LOCK:
            rec = INGESTS.get(ingest_id)
            if rec is None or rec["stage"] == "cancelled":
                shutil.rmtree(d, ignore_errors=True)
                return
            rec.update(stage="done", progress=1.0, path=str(path), size=size,
                       duration=duration, channels=channels, finished=time.time(),
                       backend="stub")
    except Exception as e:
        _ingest_fail(ingest_id, f"{type(e).__name__}: {e}")


def _ingest_view(rec: dict) -> dict:
    return {"stage": rec["stage"], "progress": round(rec.get("progress", 0.0), 4),
            "title": rec.get("title", ""), "duration": round(rec.get("duration", 0.0), 2),
            "size": rec.get("size", 0), "channels": int(rec.get("channels") or 0),
            "error": rec.get("error", ""),
            "quality": rec.get("quality", "audio"), "backend": rec.get("backend", ""),
            "needs_setup": bool(rec.get("needs_setup")),
            "ext": Path(rec["path"]).suffix.lower().lstrip(".") if rec.get("path") else ""}


def _ingest_bytes() -> int:
    return sum(int(r.get("size") or 0) for r in INGESTS.values())


def _drop_ingest(ingest_id: str) -> None:
    """Forget a download and delete its scratch folder (call under LOCK)."""
    rec = INGESTS.pop(ingest_id, None)
    if rec and rec.get("dir"):
        shutil.rmtree(rec["dir"], ignore_errors=True)


def _ingest_evict_locked() -> None:
    """Claimed too late is gone: expire old downloads, then oldest over budget."""
    now = time.time()
    for k in list(INGESTS):
        r = INGESTS[k]
        if r["stage"] in TERMINAL and now - (r.get("finished") or r["created"]) > INGEST_TTL_S:
            _drop_ingest(k)
    for k in list(INGESTS):  # failed/cancelled downloads first: nothing to claim
        if _ingest_bytes() <= _max_ingest_bytes() and len(INGESTS) < _max_ingest_items():
            break
        r = INGESTS[k]
        if r["stage"] in TERMINAL and not r.get("path"):
            _drop_ingest(k)
    for k in list(INGESTS):
        if _ingest_bytes() <= _max_ingest_bytes() and len(INGESTS) < _max_ingest_items():
            break
        r = INGESTS[k]
        if r["stage"] in TERMINAL:  # never yank one mid-download
            _drop_ingest(k)


def _ingest_touch(ingest_id: str, **fields) -> None:
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is not None and rec["stage"] != "cancelled":
            rec.update(fields)


def _ingest_fail(ingest_id: str, message: str, needs_setup: bool = False) -> None:
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None or rec["stage"] == "cancelled":
            return
        rec.update(stage="error", error=(message or "the download failed")[:300],
                   needs_setup=bool(needs_setup), finished=time.time())


def _cancel_ingest(ingest_id: str) -> bool:
    """Stop a download: mark it, kill yt-dlp, report whether anything was live."""
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None:
            return False
        live = rec["stage"] not in TERMINAL
        if live:
            rec.update(stage="cancelled", finished=time.time())
        proc = INGEST_PROCS.get(ingest_id)
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    return live


def _youtube_download(ingest_id: str) -> None:
    """Fetch one YouTube item into its own staging folder, reporting progress."""
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None or rec["stage"] == "cancelled":
            return
        url, quality, d = rec["url"], rec["quality"], Path(rec["dir"])
        rec["stage"] = "resolving"
    try:
        def register(proc) -> None:
            with LOCK:
                INGEST_PROCS[ingest_id] = proc
                rec = INGESTS.get(ingest_id)
                gone = rec is None or rec.get("stage") == "cancelled"
            if gone:
                proc.kill()

        def progress(frac: float) -> None:
            _ingest_touch(ingest_id, stage="downloading", progress=round(frac, 4))

        info: dict = {}
        def cancelled() -> bool:
            with LOCK:
                r = INGESTS.get(ingest_id)
                return r is None or r.get("stage") == "cancelled"

        path = yt.download(url, d, quality, on_progress=progress, register=register, info=info,
                           cookies_from_browser=rec.get("cookies_from_browser"),
                           cancelled=cancelled)
        size = path.stat().st_size
        if size <= 0:
            raise yt.YouTubeError("the download produced no media file", "error")
        try:
            duration, _rate, channels = _probe(path)
        except Exception:
            duration, channels = 0.0, 0  # metadata is best effort; the file is what matters
        cap_error = ""
        with LOCK:
            rec = INGESTS.get(ingest_id)
            if rec is None or rec["stage"] == "cancelled":
                shutil.rmtree(d, ignore_errors=True)
                return
            if size > _max_total_bytes():
                cap_error = f"download too large ({_mb_label(_max_total_bytes())} MB max)"
            elif _ingest_bytes() + size > _max_ingest_bytes():
                cap_error = "download storage is full - clear downloads and retry"
            elif _store_bytes() - _evictable_job_bytes_locked() + size > _max_store_bytes():
                cap_error = "server storage is full - clear results and retry"
            else:
                rec.update(stage="done", progress=1.0, path=str(path), size=size,
                           duration=duration, channels=channels, finished=time.time(),
                           backend=info.get("backend", ""))
        if cap_error:
            shutil.rmtree(d, ignore_errors=True)
            raise yt.YouTubeError(cap_error, "error")
    except yt.YouTubeError as e:
        _ingest_fail(ingest_id, str(e),
                     needs_setup=(e.reason == "bot_check" and yt.blood_command() is None))
    except Exception as e:
        _ingest_fail(ingest_id, f"{type(e).__name__}: {e}")
    finally:
        with LOCK:
            INGEST_PROCS.pop(ingest_id, None)


def _start_youtube_download(ingest_id: str) -> None:
    """Run one queued download, bounded by YT_DL_SEM so a burst cannot spawn 120 yt-dlp."""
    def run() -> None:
        with YT_DL_SEM:
            with LOCK:
                rec = INGESTS.get(ingest_id)
                if rec is None or rec["stage"] == "cancelled":
                    return
            # A stuck yt-dlp must not hold a semaphore slot forever.
            try:
                limit = max(60.0, float(os.environ.get("REUSE_YT_DOWNLOAD_TIMEOUT_S") or 7200))
            except ValueError:
                limit = 7200.0
            watchdog = threading.Timer(limit, lambda: _cancel_ingest(ingest_id))
            watchdog.daemon = True
            watchdog.start()
            try:
                if STUB_YOUTUBE:
                    _stub_youtube_download(ingest_id)
                else:
                    _youtube_download(ingest_id)
            finally:
                watchdog.cancel()

    threading.Thread(target=run, daemon=True).start()


def _cleanup_orphan_batch_dir(batch_id: str, batch_dir: Path) -> None:
    """Remove a batch dir recreated after the batch was deleted mid-ingest."""
    with LOCK:
        gone = batch_id not in BATCHES
    if gone:
        shutil.rmtree(batch_dir, ignore_errors=True)


def _batch_ingest(batch_id: str, index: int, ingest_id: str) -> tuple[dict, int]:
    """Move a finished download into a batch slot; returns (payload, http code)."""
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is None:
            return {"detail": "no such batch"}, 404
        if b["stage"] != "collecting":
            return {"detail": "batch already started"}, 409
        if not 0 <= index < len(b["files"]):
            return {"detail": "index out of range"}, 400
        entry = b["files"][index]
        rec = INGESTS.get(ingest_id)
        if rec is None:
            return {"detail": "that download is gone - fetch it again"}, 404
        if entry["data"] is not None or entry.get("staged") or entry.get("staging"):
            return {"detail": "file already uploaded"}, 409
        if rec["stage"] != "done" or not rec.get("path"):
            return {"detail": "that download is not finished yet"}, 409
        src = Path(rec["path"])
        try:
            size = src.stat().st_size
        except OSError:
            return {"detail": "that download is gone - fetch it again"}, 404
        if size <= 0:
            return {"detail": "that download is empty"}, 409
        total_cap = _max_total_bytes()
        batch_bytes = sum(int(f.get("size") or 0) for f in b["files"])
        if batch_bytes + size > total_cap:
            return {"detail": f"batch upload too large ({_mb_label(total_cap)} MB max)"}, 413
        if _store_bytes() - _evictable_job_bytes_locked() + size > _max_store_bytes():
            return {"detail": "server storage is full - clear results and retry"}, 507
        _evict_locked(need=size)
        suffix = src.suffix.lower() or ".wav"
        batch_dir = Path(b["dir"])
        dest = batch_dir / "src" / f"{index + 1:04d}{suffix}"
        # reserve the slot and its bytes before the move leaves LOCK
        entry["staging"] = True
        entry["size"] = size
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))  # the batch owns it now: one copy, cleaned with the batch
        moved_size = dest.stat().st_size
    except OSError as e:
        with LOCK:
            cur = BATCHES.get(batch_id)
            if cur is not None and 0 <= index < len(cur["files"]):
                cur_entry = cur["files"][index]
                cur_entry.pop("staging", None)
                cur_entry["size"] = 0
        _cleanup_orphan_batch_dir(batch_id, batch_dir)
        return {"detail": f"could not stage that download: {e}"[:300]}, 409
    if moved_size <= 0:
        try:
            dest.unlink()
        except OSError:
            pass
        with LOCK:
            cur = BATCHES.get(batch_id)
            if cur is not None and 0 <= index < len(cur["files"]):
                cur_entry = cur["files"][index]
                cur_entry.pop("staging", None)
                cur_entry["size"] = 0
            _drop_ingest(ingest_id)
        _cleanup_orphan_batch_dir(batch_id, batch_dir)
        return {"detail": "that download is empty"}, 409
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is None or not 0 <= index < len(b["files"]):
            gone = b is None
            payload, code = {"detail": "no such batch"}, 404
        else:
            gone = False
            entry = b["files"][index]
            entry.pop("staging", None)
            entry.update(staged=str(dest), suffix=suffix, size=moved_size,
                         duration=round(rec.get("duration") or 0.0, 2),
                         channels=int(rec.get("channels") or 0))
            payload, code = {"ok": True, "index": index, "size": moved_size,
                             "duration": entry["duration"],
                             "channels": entry["channels"]}, 200
    if gone:
        if dest.exists() and not src.exists():
            try:
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(src))
            except OSError:
                pass
        shutil.rmtree(batch_dir, ignore_errors=True)
    else:
        with LOCK:
            _drop_ingest(ingest_id)  # only after the batch owns the moved file
    return payload, code


def _batch_finish(batch_id: str, cancelled: bool, message: str = "") -> None:
    """Settle stage, file statuses and the wall clock for a finished batch."""
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is None:
            return
        started = b.get("started") or time.time()
        was_collecting = b.get("stage") == "collecting"
        b["elapsed"] = round(time.time() - started, 1)
        b["finished"] = time.time()
        for f in b["files"]:
            f["data"] = None  # a terminal batch never needs the uploaded bytes again
            if cancelled and was_collecting:
                sp = f.pop("staged", None)  # never leave staged uploads on disk
                if sp:
                    try:
                        Path(sp).unlink(missing_ok=True)
                    except OSError:
                        pass
        if cancelled:
            b["stage"] = "cancelled"
            if not b.get("message"):
                b["message"] = "cancelled"
            for f in b["files"]:
                if f["status"] in ("pending", "running"):
                    f["status"] = "cancelled"
        else:
            CANCELED.discard(batch_id)  # a cancel that lost the race to the finish
            for f in b["files"]:
                if f["status"] in ("pending", "running"):
                    f["status"] = "error"
                    f["error"] = f.get("error") or message or "not enhanced"
            b["stage"] = _batch_stage_for(b["files"])
            if b["stage"] == "error" and message:
                b["message"] = message
        b["index"] = max(0, len(b["files"]) - 1)
    _maybe_callback_batch(batch_id)


def _settle_outputs(batch_id: str, out_dir: Path, cancelled: bool, message: str = "") -> None:
    """A file is done only when its output exists: never trust the exit code alone."""
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is None:
            return
        for i, f in enumerate(b["files"]):
            if f["status"] == "done":
                continue
            found = next(iter(sorted(out_dir.glob(f"{i + 1:04d}.enhanced.*"))), None)
            if found and found.is_file() and found.stat().st_size > 0:
                f.update(status="done", progress=1.0, out_path=str(found),
                         out_size=found.stat().st_size, error="")
            elif cancelled and not f.get("error"):  # stopped on purpose, not a failure
                f["status"] = "cancelled"
            else:
                f["status"] = "error"
                f["error"] = f.get("error") or message or "no output produced"
    _batch_finish(batch_id, cancelled, message)


def _batch_note(batch_id: str, line: str) -> None:
    """One CLI log line: progress, a finished file, or a per-file failure."""
    line = line.strip()
    m = _parse_progress(line)
    if m:
        idx, frac = m
        with LOCK:
            b = BATCHES.get(batch_id)
            if b is None or not 1 <= idx <= len(b["files"]):
                return
            f = b["files"][idx - 1]
            if f["status"] != "done":
                f["status"] = "running"
                f["progress"] = frac
            b["index"] = idx - 1
            b["elapsed"] = round(time.time() - (b.get("started") or time.time()), 1)
        return
    m = FAILED_RE.match(line)
    if m and STAGED_RE.match(m.group(1)):
        name, msg = m.group(1), m.group(2)
        idx = int(name[:4]) - 1
        with LOCK:
            b = BATCHES.get(batch_id)
            if b is None or not 0 <= idx < len(b["files"]):
                return
            f = b["files"][idx]
            if f["status"] != "done":
                f["error"] = msg[:300]
        return
    done = _parse_done(line)
    if done:
        idx, dst = done
        with LOCK:
            b = BATCHES.get(batch_id)
            if b is None or not 0 <= idx < len(b["files"]):
                return
            f = b["files"][idx]
            if f["status"] == "done":
                return
        try:
            out = Path(dst)
            if not out.is_file():
                return  # a folder squatting on the name is not a finished output
            size = out.stat().st_size
        except OSError:
            return  # not on disk yet: _settle_outputs will catch it at the end
        if size <= 0:
            return
        with LOCK:
            b = BATCHES.get(batch_id)
            if b is None or not 0 <= idx < len(b["files"]):
                return
            f = b["files"][idx]
            if f["status"] != "done":
                f.update(status="done", progress=1.0, out_path=dst, out_size=size, error="")
                b["index"] = idx
                b["elapsed"] = round(time.time() - (b.get("started") or time.time()), 1)


def _run_modal_batch(batch_id: str) -> None:
    """The queue as ONE CLI batch run: one container, one startup, warm chunks."""
    with LOCK:
        b = BATCHES.get(batch_id)
        early_cancel = b is not None and batch_id in CANCELED
        if early_cancel:
            CANCELED.discard(batch_id)
        elif b is not None:
            d, params, fmt, gpu = b["dir"], dict(b["params"]), b["fmt"], b["gpu"]
            files = b["files"]
    if early_cancel:
        _batch_finish(batch_id, True)
        return
    if b is None:
        _batch_cleanup_deleted(batch_id)
        return
    t0 = time.time()
    killer = None
    try:
        in_dir, out_dir = Path(d) / "in", Path(d) / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        srcs = []
        for i, f in enumerate(files):
            p = in_dir / f"{i + 1:04d}{f['suffix']}"
            staged = f.get("staged")
            if staged:
                if not Path(staged).is_file():
                    raise RuntimeError(f"downloaded source for file {i + 1} is missing")
                shutil.move(staged, p)  # a YouTube download: already a file on disk
            else:
                p.write_bytes(f.get("data") or b"")
            with LOCK:
                f["data"] = None  # the runner's copy is on disk: never hold it twice
                f["src"] = str(p)
            srcs.append(str(p))
        cmd = _reuse_cmd("enhance", *srcs, "--out-dir", str(out_dir), "--out-ext", fmt,
                         "--sr", _sr_arg(params),
                         "--window", str(float(params.get("window") or 0)),
                         "--hop", str(float(params.get("hop") or 0)),
                         "--amp", str(params.get("amp") or "bf16"),
                         "--start", str(float(params.get("start") or 0)),
                         "--end", str(float(params.get("end") or 0)),
                         "--gpu", gpu, "--progress")  # the console parses the bar
        if str(params.get("mono")).lower() == "true":
            cmd.append("--mono")
        _batch_touch(batch_id, stage="running", started=t0, elapsed=0.0,
                     log=["$ " + " ".join(cmd[1:])])
        proc = subprocess.Popen(cmd, cwd=str(ROOT.parent), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1",
                                     "REUSE_CONSOLE_SYNC": "0"})

        with LOCK:
            PROCS[batch_id] = proc
            cancelled_early = batch_id in CANCELED
            deadline = BATCHES.get(batch_id, {}).get("deadline") or _batch_deadline(
                [f.get("duration", 0.0) for f in files])
        if cancelled_early:  # asked to stop before the process was even registered
            _stop_proc(proc)
        timed_out = {"hit": False}

        def kill_on_deadline() -> None:
            timed_out["hit"] = True
            _stop_proc(proc, grace_s=10.0)  # SIGINT so Modal/CLI can clean up

        killer = threading.Timer(max(60.0, deadline - (time.time() - t0)), kill_on_deadline)
        killer.start()
        log: list[str] = []
        last = ""
        lines: queue.Queue = queue.Queue()

        def reader():
            buf = ""
            try:
                while True:
                    ch = proc.stdout.read(1)
                    if not ch:
                        break
                    buf += ch
                    parts = re.split(r"[\r\n]", buf)
                    buf = parts.pop()
                    for ln in parts:
                        lines.put(ln)
                if buf:
                    lines.put(buf)
            finally:
                lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        while True:
            try:
                line = lines.get(timeout=2)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            text = line.strip()
            if not text or text == last:
                continue
            last = text
            if _is_warning_line(text):
                continue  # Python warning noise is not batch output
            log = (log + [text])[-300:]
            _batch_touch(batch_id, log=log, elapsed=round(time.time() - t0, 1))
            _batch_note(batch_id, text)
        rc = proc.wait()
        with LOCK:
            cancelled = batch_id in CANCELED
            if cancelled:
                CANCELED.discard(batch_id)
            gone = batch_id not in BATCHES
        if gone:  # deleted while running: the runner owns the dir cleanup
            return
        tail = _failure_tail(log)
        message = "" if rc == 0 else (tail or f"exit {rc}")
        if timed_out["hit"]:
            message = f"timed out after {int(deadline)} s" + (f" · {tail}" if tail else "")
        _settle_outputs(batch_id, out_dir, cancelled, message)
        if rc != 0 and not cancelled:
            _batch_touch(batch_id, message=message[:300])
    except Exception as e:
        with LOCK:
            cancelled = batch_id in CANCELED
            CANCELED.discard(batch_id)
            gone = batch_id not in BATCHES
        if not gone:
            _batch_finish(batch_id, cancelled, f"{type(e).__name__}: {e}"[:300])
    finally:
        if killer is not None:
            killer.cancel()
        with LOCK:
            PROCS.pop(batch_id, None)
        _batch_cleanup_deleted(batch_id)


def _walk_batch(batch_id: str) -> None:
    """Stub batch: per-file stage shape like _walk_job, no GPU, results echoed.

    Keeps the console's batch path exercisable (progress, per-file results,
    summary) without spending credits.
    """
    TICKS = 24
    t0 = time.time()
    with LOCK:
        b = BATCHES.get(batch_id)
        early_cancel = b is not None and batch_id in CANCELED
        if early_cancel:
            CANCELED.discard(batch_id)
        elif b is not None:
            b["stage"] = "running"
            b["started"] = t0
            out_dir = Path(b["dir"]) / "out"
            in_dir = Path(b["dir"]) / "in"
            fmt = b["fmt"]
            files = b["files"]
    if early_cancel:
        _batch_finish(batch_id, True)
        return
    if b is None:
        _batch_cleanup_deleted(batch_id)
        return

    def cancelled() -> bool:
        with LOCK:
            if batch_id not in CANCELED:
                return False
            CANCELED.discard(batch_id)
            return True

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        in_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files):
            if cancelled():
                _batch_finish(batch_id, True)
                return
            suffix = (f.get("suffix") or ".wav").lstrip(".")
            echo_fmt = suffix if suffix in ("wav", "flac", "mp3", "m4a", "mp4") else fmt
            name = f.get("name") or ""
            fail_first = False
            if "fail" in name.lower():
                with LOCK:
                    fail_first = name not in STUB_FAIL_ONCE
                    if fail_first:
                        STUB_FAIL_ONCE.add(name)
            with LOCK:
                f["status"] = "running"
                b["index"] = i
            ticks = 6 if fail_first else TICKS
            for k in range(ticks + 1):
                time.sleep(STUB_TICK)
                if cancelled():
                    _batch_finish(batch_id, True)
                    return
                with LOCK:
                    f["progress"] = round(k / ticks, 4)
                    b["elapsed"] = round(time.time() - t0, 1)
            if fail_first:
                with LOCK:
                    f.update(status="error", error="stub: simulated failure", progress=1.0, data=None)
                    b["elapsed"] = round(time.time() - t0, 1)
                continue
            dst = out_dir / f"{i + 1:04d}.enhanced.{echo_fmt}"
            staged = f.get("staged")
            try:
                payload = Path(staged).read_bytes() if staged else (f.get("data") or b"")
            except OSError as e:  # a staged download vanished: one bad row, not a wedged batch
                with LOCK:
                    f.update(status="error", error=f"staged source missing: {e}"[:300], data=None)
                continue
            src_path = Path(staged) if staged else in_dir / f"{i + 1:04d}{f.get('suffix') or '.wav'}"
            if not staged:
                try:
                    src_path.write_bytes(payload)
                except OSError as e:  # keep the input for /source; one bad row, not a wedged batch
                    with LOCK:
                        f.update(status="error", error=f"could not stage source: {e}"[:300], data=None)
                    continue
            try:
                dst.write_bytes(payload)
                size = dst.stat().st_size
            except OSError as e:  # disk full/read-only: one bad row, never a wedged batch
                with LOCK:
                    f.update(status="error", error=f"could not write output: {e}"[:300], data=None)
                continue
            with LOCK:
                f.update(status="done", progress=1.0, out_path=str(dst), out_size=size,
                         fmt=echo_fmt, data=None, src=str(src_path))
                b["elapsed"] = round(time.time() - t0, 1)
        if cancelled():  # a cancel arriving after the last tick must not become "done"
            _batch_finish(batch_id, True)
        else:
            _batch_finish(batch_id, False)
    except Exception as e:
        _batch_finish(batch_id, False, f"{type(e).__name__}: {e}"[:300])
    finally:
        with LOCK:
            b = BATCHES.get(batch_id)
            if b is not None:
                for f in b["files"]:
                    f["data"] = None
        _batch_cleanup_deleted(batch_id)


def _modal_cmd(*args: str) -> list[str]:
    """The Modal CLI: the `modal` binary if installed, else this interpreter."""
    exe = shutil.which("modal")
    return [exe, *args] if exe else [sys.executable, "-m", "modal", *args]


def _reuse_cmd(*args: str) -> list[str]:
    """The reuse CLI: the `reuse` binary if installed, else this interpreter.

    Same rule as _modal_cmd: a console installed elsewhere on PATH still works
    when this server runs under a bare python.
    """
    exe = shutil.which("reuse")
    return [exe, *args] if exe else [sys.executable, "-m", "cli", *args]


def _sr_arg(params: dict) -> str:
    """The --sr value: 0 means auto (content rate), unset means 48 kHz."""
    sr = params.get("sr")
    return "0" if sr is None or sr == "" else str(int(sr))  # auto (content rate) by default


def _modal_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(_modal_cmd(*args),
                          capture_output=True, text=True, timeout=timeout)


def modal_status() -> dict:
    st = {"mode": "modal" if MODAL_MODE else "stub", "connected": False, "workspace": ""}
    if not MODAL_MODE:
        return st
    try:
        r = _modal_cli("token", "info", timeout=30)
        if r.returncode == 0:
            st["connected"] = True
            for line in r.stdout.splitlines():
                if line.startswith("Workspace:"):
                    st["workspace"] = line.split(":", 1)[1].strip().split(" ")[0]
    except Exception:
        pass
    with LOCK:
        st["link"] = {"state": LINK["state"], "url": LINK["url"], "error": LINK["error"]}
    return st


def modal_login_start() -> dict:
    """Start `modal token new` (browser authorization) and return its URL.

    The user only has to open the link and approve - no dashboard token
    juggling. The CLI writes the token to the shared Modal config, so the
    backend and the terminal are signed in together.
    """
    if not MODAL_MODE:
        raise RuntimeError("server is not in --modal mode")
    with LOCK:
        proc = LINK["proc"]
        if proc is not None and proc.poll() is None:
            return {"url": LINK["url"], "state": LINK["state"]}
        if LINK["state"] == "starting":
            return {"url": "", "state": "starting"}
        LINK.update(url="", state="starting", error="")
    try:
        proc = subprocess.Popen(_modal_cmd("token", "new"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as e:
        with LOCK:
            LINK.update(state="failed", error=str(e)[:300])
        raise
    with LOCK:
        LINK["proc"] = proc

    def watch() -> None:
        tail: list[str] = []
        rc = 1
        try:
            for line in proc.stdout:
                tail.append(line.rstrip())
                m = re.search(r"https://modal\.com/\S+", line)
                if m:
                    with LOCK:
                        if LINK["proc"] is not proc:  # a newer flow replaced us
                            return
                        LINK["url"] = m.group(0).rstrip(".,)")
                        LINK["state"] = "waiting"
            rc = proc.wait()
        finally:  # never leave the UI waiting on a state nobody will update
            with LOCK:
                if LINK["proc"] is not proc:
                    return
                LINK["state"] = "connected" if rc == 0 else "failed"
                if rc != 0 and not LINK["url"]:
                    # the real reason, not a guess (e.g. "No module named modal")
                    msg = " ".join(t for t in tail[-3:] if t.strip())
                    LINK["error"] = msg[:300] or "sign-in was cancelled or timed out"

    threading.Thread(target=watch, daemon=True).start()

    def give_up() -> None:
        with LOCK:
            if LINK["proc"] is not proc or LINK["url"]:
                return
        try:
            proc.terminate()  # no URL after 20 s: the flow is stuck, not slow
        except Exception:
            pass

    threading.Timer(20, give_up).start()
    for _ in range(50):  # wait briefly for the URL to be printed
        time.sleep(0.1)
        with LOCK:
            if LINK["url"]:
                return {"url": LINK["url"], "state": LINK["state"]}
    return {"url": "", "state": LINK["state"]}


def modal_login(token_id: str, token_secret: str) -> dict:
    if not MODAL_MODE:
        raise RuntimeError("server is not in --modal mode")
    if not token_id or not token_secret:
        raise RuntimeError("token id and secret are required")
    try:
        r = _modal_cli("token", "set", "--token-id", token_id, "--token-secret", token_secret)
    except subprocess.TimeoutExpired:
        raise RuntimeError("modal token set timed out") from None
    if r.returncode != 0:
        # never echo the secret: only the CLI's own error text
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1][:300] if (r.stderr or r.stdout).strip() else "modal token set failed")
    return modal_status()


def _probe(path: Path) -> tuple[float, int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=sample_rate,channels:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True,
                       timeout=30)
    d = json.loads(r.stdout)
    st = d["streams"][0]
    return float(d["format"]["duration"]), int(st["sample_rate"]), int(st["channels"])


def _run_modal_job(job_id: str, payload: bytes | Path, suffix: str, params: dict) -> None:
    """Enhance through `modal run` on this repo: real GPU, no public endpoint."""
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix="reuse_web_")
    t0 = time.time()
    gpu = params.get("gpu") if str(params.get("gpu")) in ("L40S", "H100") else "L40S"
    with LOCK:
        prev = dict(JOBS.get(job_id) or {})
    created = prev.get("created") or t0
    filename = prev.get("filename") or ""
    callback_url = prev.get("callback_url") or ""
    base_url = prev.get("base_url") or ""
    log: list[str] = []
    try:
        with LOCK:
            if job_id in DELETED:
                return
        src = Path(d) / ("input" + (suffix or ".wav"))
        if isinstance(payload, (bytes, bytearray)):
            src.write_bytes(payload)
        else:
            shutil.copyfile(payload, src)  # streamed upload: never buffered in RAM
            shutil.rmtree(Path(payload).parent, ignore_errors=True)
        with LOCK:
            FILES.pop(job_id, None)  # the runner's copy is on disk: never hold it twice
        fmt = params.get("fmt")
        fmt = fmt if fmt in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"
        dst = Path(d) / f"out.{fmt}"
        # the streaming CLI (not `modal run`): its progress bar carries the real
        # percentage and per-window state into the activity log
        cmd = _reuse_cmd("enhance", str(src), str(dst),
                         "--sr", _sr_arg(params),
                         "--window", str(float(params.get("window") or 0)),
                         "--hop", str(float(params.get("hop") or 0)),
                         "--amp", str(params.get("amp") or "bf16"),
                         "--start", str(float(params.get("start") or 0)),
                         "--end", str(float(params.get("end") or 0)),
                         "--gpu", gpu, "--progress")  # the console parses the bar
        if str(params.get("mono")).lower() == "true":
            cmd.append("--mono")
        with LOCK:
            if job_id in DELETED or job_id not in JOBS:
                return
            JOBS[job_id] = {**JOBS[job_id], "stage": "running", "elapsed": 0.0, "gpu": gpu,
                            "log": ["$ " + " ".join(cmd[1:])]}
        proc = subprocess.Popen(cmd, cwd=str(ROOT.parent), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1",
                                     "REUSE_CONSOLE_SYNC": "0"})

        with LOCK:
            PROCS[job_id] = proc
            cancelled = job_id in CANCELED
        if cancelled:  # asked to stop before the process was even registered
            _stop_proc(proc)
        # Scale the kill deadline to the audio like batches do: a flat 30 min
        # kills a slow/queued long file silently, with no diagnostic on stdout.
        # Use the same size-based duration estimate as the probe fallback so no
        # extra ffprobe subprocess runs on every job.
        deadline = _batch_deadline([max(2.0, src.stat().st_size / 12000.0)])
        timed_out = {"hit": False}

        def kill_on_deadline() -> None:
            timed_out["hit"] = True
            _stop_proc(proc, grace_s=10.0)  # SIGINT so Modal/CLI can clean up

        killer = threading.Timer(max(60.0, deadline - (time.time() - t0)), kill_on_deadline)
        killer.start()
        try:
            last = ""
            lines: queue.Queue = queue.Queue()

            def reader():
                # read(1) returns as soon as a character arrives: real-time even
                # when the only output is a progress-bar redraw
                buf = ""
                try:
                    while True:
                        ch = proc.stdout.read(1)
                        if not ch:
                            break
                        buf += ch
                        parts = re.split(r"[\r\n]", buf)
                        buf = parts.pop()  # keep the unfinished line
                        for ln in parts:
                            lines.put(ln)
                    if buf:
                        lines.put(buf)
                finally:  # a read error must never leave the consumer waiting
                    lines.put(None)

            threading.Thread(target=reader, daemon=True).start()
            while True:
                try:
                    line = lines.get(timeout=2)
                except queue.Empty:
                    if proc.poll() is not None:
                        break  # the CLI is gone; a stray child holding the pipe must not wedge us
                    continue
                if line is None:
                    break
                line = line.strip()
                if not line or line == last:
                    continue
                last = line
                if _is_warning_line(line):
                    continue  # Modal's startup warnings are not job output
                log = (log + [line])[-300:]
                m = re.search(r"(\d{1,3}(?:\.\d)?)%", line) if ("█" in line or "░" in line) else None
                upd = {"log": log, "elapsed": round(time.time() - t0, 1)}
                if m:
                    upd["progress"] = min(100.0, float(m.group(1))) / 100
                with LOCK:
                    if job_id not in DELETED and job_id in JOBS:
                        JOBS[job_id] = {**JOBS[job_id], "stage": "running", **upd}
            proc.wait()
        finally:
            killer.cancel()
        with LOCK:
            if job_id in DELETED:
                return
            cancelled = job_id in CANCELED
        if cancelled:
            raise RuntimeError("cancelled")
        tail = _failure_tail(log)
        if timed_out["hit"]:
            raise RuntimeError(f"timed out after {int(deadline)} s" + (f" · {tail}" if tail else ""))
        if proc.returncode != 0:
            rc = proc.returncode
            why = f"signal {-rc}" if rc < 0 else f"exit {rc}"
            raise RuntimeError(f"modal run failed ({why})" + (f": {tail}" if tail else ""))
        size = dst.stat().st_size
        with LOCK:
            if job_id in DELETED:
                return
            if size <= DISK_THRESHOLD:
                FILES[job_id] = dst.read_bytes()
            else:
                JOB_FILES[job_id] = dst  # multi-hundred-MB results stay off the heap
        try:
            dur, out_sr, ch = _probe(dst)
        except Exception:
            dur, out_sr, ch = 0.0, 0, 0  # the result is good; the metadata is best effort
        window = float(params.get("window") or 0) or min(max(6.0, dur), 30.0)
        hop = float(params.get("hop") or 0) or window / 2
        with LOCK:
            if job_id not in DELETED:
                JOBS[job_id] = {"stage": "done", "elapsed": round(time.time() - t0, 1), "gpu": gpu,
                                "finished": time.time(), "created": created,
                                "filename": filename, "callback_url": callback_url,
                                "base_url": base_url, "log": log,
                                "duration": round(dur, 1), "window": round(window, 1), "hop": round(hop, 1),
                                "sample_rate": out_sr, "channels": ch,
                                "size": size, "fmt": fmt}
        _maybe_callback_job(job_id)
    except Exception as e:
        with LOCK:
            cancelled = job_id in CANCELED
            if job_id not in DELETED:
                JOBS[job_id] = {"stage": "cancelled" if cancelled else "error",
                                "elapsed": round(time.time() - t0, 1),
                                "finished": time.time(), "created": created,
                                "filename": filename, "callback_url": callback_url,
                                "base_url": base_url, "log": log,
                                "message": "cancelled" if cancelled else f"{type(e).__name__}: {e}"[:300]}
        _maybe_callback_job(job_id)
    finally:
        with LOCK:
            PROCS.pop(job_id, None)
            CANCELED.discard(job_id)
            DELETED.discard(job_id)
            keep_dir = job_id in JOB_FILES and job_id in JOBS and JOBS[job_id].get("stage") == "done"
        if not keep_dir:  # a disk-backed result owns its temp dir until fetched/evicted
            shutil.rmtree(d, ignore_errors=True)
        if isinstance(payload, (str, Path)):
            shutil.rmtree(Path(payload).parent, ignore_errors=True)


class _Server(ThreadingHTTPServer):
    """ThreadingHTTPServer without the reverse-DNS lookup in server_bind.

    http.server.HTTPServer.server_bind calls socket.getfqdn(host), which can
    stall for many seconds on macOS (and on CI runners) before the first
    request is served. Binding to 127.0.0.1 needs no FQDN.

    The default listen backlog is 5 (socketserver.TCPServer), which drops
    connections when a playlist queues many downloads at once; 128 leaves
    room for a burst of status polls and uploads.
    """

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


class Handler(BaseHTTPRequestHandler):
    timeout = 600  # fallback; setup() applies REUSE_REQUEST_TIMEOUT_S

    def setup(self):
        self.timeout = _request_timeout_s() or None
        super().setup()

    def log_message(self, *a):
        pass

    def _allowed_origin(self) -> bool:
        """Only this console's own pages may drive it (CSRF / DNS rebinding).

        Browsers send Host always and Origin on cross-origin requests (and
        POSTs), so an attacker page or a rebound domain is refused even though
        the server listens on 127.0.0.1. REUSE_CORS_ORIGINS can allowlist
        additional origins (comma-separated, or *).
        """
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.split("]")[0] + "]" if host.startswith("[") else host.split(":")[0]
        if name not in ("127.0.0.1", "localhost", "[::1]"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            allowed = _cors_origins()
            if "*" in allowed or origin.rstrip("/") in allowed:
                return True
            from urllib.parse import urlsplit
            u = urlsplit(origin)
            if u.scheme not in ("http", "https") or u.hostname not in ("127.0.0.1", "localhost", "::1"):
                return False
            # Same host is not enough: another localhost port could POST here
            # (CSRF). Require the exact host:port of this console.
            if u.netloc.lower() != host.lower():
                return False
        return True

    def _cors_headers(self) -> dict:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return {}
        allowed = _cors_origins()
        if "*" in allowed or origin.rstrip("/") in allowed:
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                    "Access-Control-Allow-Credentials": "true"}
        return {}

    def _rate_limited(self) -> bool:
        key = self.client_address[0] if self.client_address else "unknown"
        try:
            hops = int(float(os.environ.get("REUSE_TRUSTED_PROXY_HOPS") or 0))
        except (TypeError, ValueError):
            hops = 0
        if hops > 0:
            xff = (self.headers.get("X-Forwarded-For") or "").strip()
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if len(parts) >= hops:
                key = parts[-hops]
        ok, wait = _rate_take(key)
        if ok:
            return False
        self._json({"detail": "rate limit exceeded"}, 429,
                   headers={"Retry-After": str(max(1, int(wait + 0.999)))})
        return True

    def _json(self, obj, code=200, headers=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in {**self._cors_headers(), **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_range(self, n: int, ctype: str, read, head: bool = False,
                    headers: dict | None = None) -> None:
        """Send the requested window of an n-byte payload; `read(a, b)` returns it.

        Single-range support (the page's <audio> wants 206), 416 when unsatisfiable.
        """
        rng = self.headers.get("Range") or ""
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        start, end, status = 0, n - 1, 200
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), n - 1) if m.group(2) else n - 1
            else:  # suffix range
                start, end = max(0, n - int(m.group(2))), n - 1
            if start > end or start >= n:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{n}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{n}")
        for k, v in {**self._cors_headers(), **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if not head:
            # Stream in 1 MB pieces: a 100-500 MB result must not be copied into
            # a second full-size bytes object or written in one giant call.
            try:
                conn = getattr(self, "connection", None)
                if conn is not None:
                    conn.settimeout(max(getattr(self, "timeout", 0) or 0, 1800.0))
                pos = start
                while pos <= end:
                    nxt = min(end + 1, pos + 1048576)
                    self.wfile.write(read(pos, nxt))
                    pos = nxt
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

    def _send_media(self, payload: bytes, ctype: str, head: bool = False,
                    headers: dict | None = None) -> None:
        self._send_range(len(payload), ctype, lambda a, b: payload[a:b], head, headers)

    def _send_file(self, path: Path, ctype: str, head: bool = False) -> None:
        """A result served from disk: a 512 MB batch output never sits in memory twice."""
        try:
            fh = open(path, "rb")
        except OSError:
            return self.send_error(404)
        with fh:
            size = os.fstat(fh.fileno()).st_size

            def read(a: int, b: int) -> bytes:
                fh.seek(a)
                return fh.read(b - a)

            try:
                self._send_range(size, ctype, read, head)
            except OSError:
                self.close_connection = True

    def _body(self) -> bytes | None:
        """Validated request body; sends the error response itself and returns None."""
        if self.headers.get("Transfer-Encoding"):
            self.send_error(411, "Content-Length required")
            return None
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.send_error(400, "bad Content-Length")
            return None
        limit = min(_max_file_bytes(), 4 * 1048576)  # JSON/control bodies stay small
        if n < 0:
            self.send_error(400, "bad Content-Length")
            return None
        if n > limit:
            self._json({"detail": f"request body too large ({_mb_label(limit)} MB max)"}, 413)
            # drain a bounded amount so the client can read the 413 instead of
            # seeing a broken pipe; anything bigger just gets the connection cut
            left = min(n, 64 * 1048576)
            try:
                while left > 0:
                    got = self.rfile.read(min(left, 1048576))
                    if not got:
                        break
                    left -= len(got)
            except OSError:
                pass
            self.close_connection = True
            return None
        chunks, left = [], n
        try:
            self.connection.settimeout(_upload_timeout_s())
        except OSError:
            pass
        try:
            while left:
                chunk = self.rfile.read(min(left, 1048576))
                if not chunk:
                    break
                chunks.append(chunk)
                left -= len(chunk)
        except TimeoutError:
            self._json({"detail": "upload timed out"}, 408)
            return None
        if left:  # the client half-closed: never hand a truncated job to the backend
            self.send_error(400, "short body")
            return None
        return b"".join(chunks)

    def _body_file(self, dest: Path) -> Path | None:
        """Stream a validated request body straight to `dest` (multi-GB, no RAM spike)."""
        if self.headers.get("Transfer-Encoding"):
            self.send_error(411, "Content-Length required")
            return None
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.send_error(400, "bad Content-Length")
            return None
        limit = min(_max_file_bytes(), _max_total_bytes())
        if n < 0:
            self.send_error(400, "bad Content-Length")
            return None
        if n > limit:
            self._json({"detail": f"audio too large ({_mb_label(limit)} MB max)"}, 413)
            return None
        # Check the store budget before writing GBs to disk; a full disk must
        # reject early instead of filling up while streaming.
        with LOCK:
            if _store_bytes() - _evictable_job_bytes_locked() + n > _max_store_bytes():
                self._json({"detail": "server storage is full - clear results and retry"}, 507)
                return None
            _evict_locked(need=n)
        left = n
        try:
            self.connection.settimeout(_upload_timeout_s())
        except OSError:
            pass
        try:
            with dest.open("wb") as fh:
                while left:
                    chunk = self.rfile.read(min(left, 1048576))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
        except TimeoutError:
            self._json({"detail": "upload timed out"}, 408)
            return None
        if left:
            self.send_error(400, "short body")
            return None
        return dest

    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        headers = self._cors_headers()
        if not headers:
            return self.send_error(405, "method not allowed")
        self.send_response(204)
        headers.update({"Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Reuse-Token",
                        "Access-Control-Max-Age": "600"})
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        if self._rate_limited():
            return
        path = self.path.split("?")[0]
        if path in ("/history", "/runs"):
            self.send_response(302)
            self.send_header("Location", "/?runs=1")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
            return
        if path.startswith("/media/"):
            # containment: no .. escapes, no absolute-path override, no symlink tricks
            f = (ROOT / path.split("/media/", 1)[1]).resolve()
            if not f.is_relative_to(ROOT.resolve()) or not f.is_file():
                return self.send_error(404)
            try:
                data = f.read_bytes()
            except OSError:
                return self.send_error(404)
            return self._send_media(data, mimetypes.guess_type(f.name)[0] or "application/octet-stream",
                                    head=self.command == "HEAD",
                                    headers={"Cache-Control": "no-store"})
        if path == "/modal/status":
            return self._json(modal_status())
        if path == "/store":
            with LOCK:
                view = _store_view()
            return self._json(view)
        if path == "/results":
            _cleanup_expired()
            with LOCK:
                jobs_out = [_result_job_view(k, v) for k, v in JOBS.items()
                            if isinstance(v, dict)]
                batches_out = [_result_batch_view(k, v) for k, v in BATCHES.items()
                               if isinstance(v, dict)]
            jobs_out.sort(key=lambda x: x.get("created") or 0, reverse=True)
            batches_out.sort(key=lambda x: x.get("created") or 0, reverse=True)
            return self._json({"jobs": jobs_out, "batches": batches_out,
                               "ttl_hours": _result_ttl_hours(), "now": round(time.time())})
        if path == "/youtube/status":
            return self._json(youtube_status())
        if path.startswith("/youtube/download/"):
            parts = path.strip("/").split("/")
            if len(parts) not in (3, 4) or (len(parts) == 4 and parts[3] != "source"):
                return self.send_error(404)
            ingest_id = parts[2]
            with LOCK:
                rec = INGESTS.get(ingest_id)
                view = _ingest_view(rec) if rec else None
                src = Path(rec.get("path") or "") if rec and len(parts) == 4 else None
            if view is None:
                return self._json({"stage": "unknown", "detail": "no such download"}, 404)
            if src is None:
                return self._json(view)
            if view["stage"] != "done" or not src.is_file():
                return self._json({"detail": "download not finished"}, 409)
            return self._send_file(src, _media_type(src), head=self.command == "HEAD")
        if path.startswith("/batch/"):
            parts = path.strip("/").split("/")
            if (not parts[1] or len(parts) not in (2, 5)
                    or (len(parts) == 5 and
                        (parts[2] != "file" or parts[4] not in ("result", "source")))):
                return self.send_error(404)
            batch_id = parts[1]
            with LOCK:
                b = BATCHES.get(batch_id)
                view = _batch_view(b) if b else None
                entry = None
                if view is not None and len(parts) == 5:
                    try:
                        i = int(parts[3])
                    except ValueError:
                        return self.send_error(404)
                    if not 0 <= i < len(b["files"]):
                        return self.send_error(404)
                    entry = dict(b["files"][i])
            if view is None:
                return self._json({"stage": "unknown", "detail": "no such batch"}, 404)
            if len(parts) == 2:
                if view["stage"] in TERMINAL:
                    _maybe_callback_batch(batch_id)
                    with LOCK:
                        b = BATCHES.get(batch_id)
                        if b:
                            view = _batch_view(b)
                return self._json(view)
            if parts[4] == "source":
                # the input this slot was made from: a download keeps the run recoverable
                src = Path(entry.get("src") or entry.get("staged") or "")
                if not src.is_file():
                    return self._json({"detail": "source is gone"}, 404)
                return self._send_file(src, _media_type(src), head=self.command == "HEAD")
            if entry["status"] != "done" or not entry.get("out_path"):
                return self._json({"detail": "file not finished"}, 409)
            out = Path(entry["out_path"])
            if PASSTHROUGH and PASSTHROUGH.is_file():
                out = PASSTHROUGH
            ctype = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
                     "mp4": "video/mp4"}.get(entry.get("fmt") or "", "audio/flac")
            if out is PASSTHROUGH:
                ctype = mimetypes.guess_type(out.name)[0] or ctype
                try:
                    return self._send_media(out.read_bytes(), ctype, head=self.command == "HEAD")
                except OSError:
                    return self.send_error(404)
            return self._send_file(out, ctype, head=self.command == "HEAD")
        if path.startswith("/jobs/"):
            parts = path.strip("/").split("/")
            if (len(parts) not in (2, 3) or not parts[1]
                    or (len(parts) == 3 and parts[2] != "result")):
                return self.send_error(404)
            job_id = parts[1]
            with LOCK:
                st = JOBS.get(job_id)
                payload = FILES.get(job_id, b"")
                disk_result = JOB_FILES.get(job_id)
            if len(parts) == 2 and st and st.get("stage") in TERMINAL:
                _maybe_callback_job(job_id)
                with LOCK:
                    st = JOBS.get(job_id) or st
            if len(parts) == 3 and parts[2] == "result":
                if not st or st.get("stage") != "done":
                    return self._json({"detail": "job not finished"}, 409)
                ctype = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
                         "mp4": "video/mp4"}.get(st.get("fmt"), "audio/flac")
                if PASSTHROUGH and PASSTHROUGH.is_file():
                    try:
                        payload = PASSTHROUGH.read_bytes()
                        ctype = mimetypes.guess_type(PASSTHROUGH.name)[0] or ctype
                        disk_result = None
                    except OSError:
                        pass
                if disk_result is not None:
                    if not disk_result.is_file():
                        return self.send_error(404)
                    return self._send_file(disk_result, ctype, head=self.command == "HEAD")
                return self._send_media(payload, ctype, head=self.command == "HEAD")
            return self._json(st or {"stage": "unknown"})
        self.send_error(404)

    def do_POST(self):
        from urllib.parse import parse_qs, urlparse
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        if self._rate_limited():
            return
        path = self.path.split("?")[0]
        if path == "/modal/login/start":
            try:
                st = modal_login_start()
            except Exception as e:
                return self._json({"state": "failed", "error": str(e)[:300]}, 400)
            return self._json(st)
        if path == "/modal/token":
            raw = self._body()
            if raw is None:
                return
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._json({"connected": False, "detail": "invalid JSON"}, 400)
            if not isinstance(body, dict):
                return self._json({"connected": False, "detail": "invalid JSON"}, 400)
            try:
                tid, tsecret = body.get("token_id"), body.get("token_secret")
                if not (isinstance(tid, str) and isinstance(tsecret, str)):
                    raise RuntimeError("token id and secret must be strings")
                st = modal_login(tid, tsecret)
            except Exception as e:
                return self._json({"connected": False, "detail": str(e)[:300]}, 400)
            return self._json(st)
        if path == "/youtube/cookies":
            raw = self._body()
            if raw is None:
                return
            if not raw or len(raw) > 2 * 1048576:
                return self._json({"detail": "cookies file must be under 2 MB"}, 400)
            text = raw.decode("utf-8", errors="replace")
            body_lines = [ln for ln in text.splitlines() if ln.strip()
                          and not ln.lstrip().startswith("#")]
            valid = 0
            for ln in body_lines:
                cols = ln.split("\t")
                if len(cols) >= 7 and ("youtube" in cols[0].lower()
                                       or "google" in cols[0].lower()):
                    valid += 1
            if not valid:
                return self._json({"detail": "that file does not look like a Netscape "
                                             "cookies.txt with YouTube cookies"}, 400)
            cache = yt.COOKIES_CACHE
            cache.parent.mkdir(parents=True, exist_ok=True)
            import tempfile as _tf
            fd, tmp_name = _tf.mkstemp(prefix="cookies-", dir=str(cache.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.chmod(tmp_name, 0o600)  # private before the atomic replace
                os.replace(tmp_name, cache)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return self._json({"ok": True})
        if path == "/youtube/setup":
            raw = self._body()
            if raw is None:
                return
            if STUB_YOUTUBE:
                return self._json({"stage": "done", "error": "", "path": "", "log": "",
                                   "setup_command": "reuse youtube-setup"})
            return self._json(youtube_setup_start())
        if path in ("/youtube/resolve", "/youtube/download"):
            raw = self._body()
            if raw is None:
                return
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._json({"detail": "invalid JSON"}, 400)
            url = body.get("url") if isinstance(body, dict) else None
            if not isinstance(url, str) or not url.strip():
                return self._json({"detail": "a YouTube url is required"}, 400)
            if not STUB_YOUTUBE and not yt.ready():
                return self._json({"detail": "YouTube input needs yt-dlp or the native downloader",
                                   "hint": yt.INSTALL_HINT, "setup": "reuse youtube-setup",
                                   "setup_available": yt.setup_available()}, 503)
            try:
                link = yt.normalize(url)
            except yt.YouTubeError as e:
                return self._json({"detail": str(e), "kind": e.kind}, 400)
            if path == "/youtube/resolve":
                if STUB_YOUTUBE:
                    if "botcheck" in link.lower():
                        return self._json({
                            "detail": "YouTube asked this machine to prove it is human - the "
                                      "native downloader handles this without cookies: run "
                                      "`reuse youtube-setup` (or click Set up native YouTube "
                                      "downloader in the console).",
                            "kind": "error", "needs_setup": True, "setup_available": True,
                            "setup_command": "reuse youtube-setup"}, 400)
                    return self._json(_stub_resolve(link))
                try:
                    chosen = (_clean_browser(body.get("cookies_from_browser"))
                              if isinstance(body, dict) else None)
                    return self._json(yt.resolve(link, cookies_from_browser=chosen))
                except yt.YouTubeError as e:
                    return self._json(_youtube_error_payload(e), 400)
                except Exception as e:
                    return self._json({"detail": f"{type(e).__name__}: {e}"[:300]}, 500)
            quality = body.get("quality") if body.get("quality") in ("audio", "video") else "audio"
            ingest_id = uuid.uuid4().hex[:12]
            with LOCK:
                _ingest_evict_locked()
                if len(INGESTS) >= _max_ingest_items():
                    return self._json({"detail": "too many downloads waiting - add them to the "
                                                 "queue first"}, 429)
                INGESTS[ingest_id] = {
                    "stage": "queued", "progress": 0.0, "url": link, "quality": quality,
                    "title": str(body.get("title") or "")[:200], "duration": 0.0, "size": 0,
                    "path": "", "error": "", "created": time.time(), "finished": None,
                    "dir": tempfile.mkdtemp(prefix="reuse_yt_"),
                    "cookies_from_browser": _clean_browser(body.get("cookies_from_browser")),
                }
            _start_youtube_download(ingest_id)
            return self._json({"ingest": ingest_id, "quality": quality})
        if path.startswith("/jobs/") and path.endswith("/cancel"):
            job_id = path.strip("/").split("/")[1]
            with LOCK:
                proc = PROCS.get(job_id)
                st = JOBS.get(job_id) or {}
                live_job = bool(st) and st.get("stage") not in TERMINAL
                if live_job:
                    CANCELED.add(job_id)  # remembered: the job may not have spawned yet
                cancelled = live_job
            if proc is not None and proc.poll() is None:
                # SIGINT lets the CLI stop its Modal app cleanly; SIGKILL is the backstop
                _stop_proc(proc)
            return self._json({"cancelled": cancelled})
        if path == "/cli/sync":
            raw = self._body()
            if raw is None:
                return
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._json({"detail": "invalid JSON"}, 400)
            if not isinstance(body, dict) or not str(body.get("job") or ""):
                return self._json({"detail": "a job id is required"}, 400)
            job_id = str(body["job"])[:32]
            stage = str(body.get("stage") or "running")[:32]
            # Copy the CLI's result into a server-owned temp dir BEFORE taking
            # LOCK (a multi-GB copy must never block status polls), and never
            # delete the user's own file on eviction.
            copy_dir = copied = None
            copied_size = 0
            rp = body.get("result_path")
            if rp and stage == "done":
                try:
                    src = Path(str(rp)).expanduser()
                    if src.is_file() and src.stat().st_size <= _max_file_bytes():
                        copy_dir = Path(tempfile.mkdtemp(prefix="reuse_cli_"))
                        copied = copy_dir / src.name
                        shutil.copyfile(src, copied)
                        copied_size = copied.stat().st_size
                except (OSError, ValueError):
                    copied = None
            allowed_fields = {"stage", "progress", "elapsed", "log", "filename", "gpu",
                              "fmt", "size", "duration", "sample_rate", "channels",
                              "message", "created", "finished", "error", "batch_size"}
            clean: dict = {}
            for k in allowed_fields & set(body):
                v = body[k]
                if k in ("progress", "elapsed", "duration", "created", "finished"):
                    try:
                        v = float(v)
                    except (TypeError, ValueError):
                        continue
                elif k in ("size", "sample_rate", "channels", "batch_size"):
                    try:
                        v = int(v)
                    except (TypeError, ValueError):
                        continue
                elif k == "log":
                    v = [str(x)[:500] for x in v[:300]] if isinstance(v, list) else []
                else:
                    v = str(v)[:500]
                clean[k] = v
            with LOCK:
                st = dict(JOBS.get(job_id) or {})
                st.update(clean)
                st["source"] = "cli"
                st["created"] = st.get("created") or time.time()
                st["updated"] = time.time()
                if stage in TERMINAL:
                    st["finished"] = st.get("finished") or st["updated"]
                if rp:
                    st["output_path"] = rp  # metadata only, never deleted
                JOBS[job_id] = st
                if copied is not None:
                    if (_store_bytes() - _evictable_job_bytes_locked() + copied_size
                            > _max_store_bytes()):
                        shutil.rmtree(copy_dir, ignore_errors=True)
                    else:
                        _evict_locked(need=copied_size)
                        _drop_job_file(job_id)
                        JOB_FILES[job_id] = copied
                        st["size"] = st.get("size") or copied_size
                        JOBS[job_id] = st
                if stage in ("error", "cancelled"):
                    _drop_job_file(job_id)
                _evict_locked()
            return self._json({"ok": True, "job": job_id})
        if path == "/store/clear":
            freed = 0
            _cleanup_expired()
            with LOCK:
                for k in [k for k, v in JOBS.items() if (v or {}).get("stage") in TERMINAL]:
                    freed += len(FILES.pop(k, b"")) + _job_file_bytes(k)
                    _drop_job_file(k)
                    JOBS.pop(k, None)
                for k in [k for k, b in BATCHES.items() if b.get("stage") in TERMINAL]:
                    freed += sum(len(f["data"]) for f in BATCHES[k]["files"] if f.get("data"))
                    freed += _batch_result_bytes(BATCHES[k])
                    _drop_batch(k)
                view = _store_view()
            return self._json({"freed": freed, **view})
        if path == "/batch":
            _cleanup_expired()
            q = parse_qs(urlparse(self.path).query)
            names = [n for n in (q.get("filename") or []) if n.strip()]
            if not names:
                return self._json({"detail": "a batch needs at least one filename"}, 400)
            max_files = _max_batch_files()
            if len(names) > max_files:
                return self._json({"detail": f"at most {max_files} files per batch"}, 400)
            params, param_error = _enhance_params(q)
            if param_error:
                return self._json({"detail": param_error}, 400)
            try:
                callback_url = _validate_callback_url(
                    (q.get("callback_url") or q.get("callback") or [""])[0])
            except ValueError as e:
                return self._json({"detail": str(e)}, 400)
            host = (self.headers.get("Host") or "").strip()
            base_url = f"http://{host}" if host else ""
            fmt = params.get("fmt") if params.get("fmt") in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"
            if fmt == "mp4" and not _mp4_batch():  # the CLI next door has no --out-ext mp4
                return self._json({"detail": "MP4 batches need a CLI with --out-ext mp4 - update "
                                             "reuse-server, or choose FLAC, WAV, MP3 or M4A"}, 400)
            gpu = params.get("gpu") if str(params.get("gpu")) in ("L40S", "H100") else "L40S"
            batch_id = uuid.uuid4().hex[:12]
            with LOCK:
                BATCHES[batch_id] = {
                    "stage": "collecting", "dir": tempfile.mkdtemp(prefix="reuse_batch_"),
                    "params": params, "fmt": fmt, "gpu": gpu if MODAL_MODE else "stub",
                    "created": time.time(),
                    "started": None, "elapsed": 0.0, "index": 0, "message": "", "log": [],
                    "callback_url": callback_url, "base_url": base_url,
                    "files": [{"name": (Path(n).name or f"file{i + 1}"),
                               "suffix": (Path(n).suffix.lower() or ".wav"),
                               "size": 0, "status": "pending", "progress": 0.0, "error": "",
                               "duration": 0.0, "data": None, "out_path": "", "out_size": 0,
                               "fmt": fmt} for i, n in enumerate(names)],
                }
                _evict_locked()  # the new batch is collecting, so only finished ones go
                if len(BATCHES) > MAX_BATCHES:
                    b = BATCHES.pop(batch_id)
                    if b and b.get("dir"):
                        shutil.rmtree(b["dir"], ignore_errors=True)
                    self._json({"detail": "too many live batches - clear old results and retry"}, 429)
                    return
            return self._json({"batch": batch_id, "total": len(names),
                               "gpu": gpu if MODAL_MODE else "stub"})
        if path.startswith("/batch/"):
            parts = path.strip("/").split("/")
            if not parts[1] or len(parts) != 3 or parts[2] not in ("upload", "ingest", "start", "cancel"):
                return self.send_error(404)
            batch_id, action = parts[1], parts[2]
            with LOCK:
                b = BATCHES.get(batch_id)
            if b is None:
                return self._json({"detail": "no such batch"}, 404)
            if action == "ingest":
                raw = self._body()
                if raw is None:
                    return
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    return self._json({"detail": "invalid JSON"}, 400)
                if not isinstance(body, dict):
                    return self._json({"detail": "invalid JSON"}, 400)
                q = parse_qs(urlparse(self.path).query)
                try:
                    index = int((q.get("index") or [""])[0])
                except ValueError:
                    return self._json({"detail": "index must be an integer"}, 400)
                payload, code = _batch_ingest(batch_id, index, str(body.get("ingest") or ""))
                return self._json(payload, code)
            if action == "upload":
                q = parse_qs(urlparse(self.path).query)
                try:
                    index = int((q.get("index") or [""])[0])
                except ValueError:
                    self._body()  # drain before answering
                    return self._json({"detail": "index must be an integer"}, 400)
                # Stream into a temp dir first, so a batch deleted mid-upload never
                # leaves a half-written staged file under the batch's own dir.
                updir = Path(tempfile.mkdtemp(prefix="reuse_up_"))
                try:
                    with LOCK:
                        b = BATCHES.get(batch_id)
                        suffix = (b["files"][index]["suffix"] if b and 0 <= index < len(b["files"])
                                  else ".wav")
                    staged = updir / f"input{suffix}"
                    got = self._body_file(staged)
                    if got is None:
                        return
                    size = staged.stat().st_size
                    with LOCK:
                        b = BATCHES.get(batch_id)
                        if b is None:
                            return self._json({"detail": "no such batch"}, 404)
                        if b["stage"] != "collecting":
                            return self._json({"detail": "batch already started"}, 409)
                        if not 0 <= index < len(b["files"]):
                            return self._json({"detail": "index out of range"}, 400)
                        entry = b["files"][index]
                        if entry["data"] is not None or entry.get("staged") or entry.get("staging"):
                            return self._json({"detail": "file already uploaded"}, 409)
                        if not size:
                            return self._json({"detail": "empty upload"}, 400)
                        total_cap = _max_total_bytes()
                        batch_bytes = sum(int(f.get("size") or 0) for f in b["files"])
                        if batch_bytes + size > total_cap:
                            return self._json({"detail": f"batch upload too large ({_mb_label(total_cap)} MB max)"}, 413)
                        if _store_bytes() - _evictable_job_bytes_locked() + size > _max_store_bytes():
                            return self._json({"detail": "server storage is full - clear results and retry"}, 507)
                        _evict_locked(need=size)
                        batch_dir = Path(b.get("dir", ""))
                        final = batch_dir / "src" / f"{index + 1:04d}{suffix}"
                        final.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(staged), str(final))
                        entry["staged"] = str(final)
                        entry["size"] = size
                    try:
                        duration, _sr, _ch = _probe(final)
                    except Exception:
                        duration = max(size / 12000.0, 0.1)
                    with LOCK:
                        entry["duration"] = round(duration, 2)
                    return self._json({"ok": True, "index": index, "received": size,
                                       "duration": round(duration, 2)})
                finally:
                    shutil.rmtree(updir, ignore_errors=True)
            if action == "start":
                raw = self._body()
                if raw is None:
                    return
                with LOCK:
                    b = BATCHES.get(batch_id)
                    if b is None:
                        return self._json({"detail": "no such batch"}, 404)
                    if b["stage"] != "collecting":
                        return self._json({"detail": "batch already started"}, 409)
                    missing = [i for i, f in enumerate(b["files"])
                               if f["data"] is None and not f.get("staged")]
                    if missing:
                        return self._json({"detail": f"{len(missing)} file(s) still uploading"}, 409)
                    b.update(stage="queued", started=time.time(), elapsed=0.0,
                             deadline=_batch_deadline([f["duration"] for f in b["files"]]))
                    gpu = b["gpu"]
                threading.Thread(target=_run_modal_batch if MODAL_MODE else _walk_batch,
                                 args=(batch_id,), daemon=True).start()
                return self._json({"batch": batch_id, "stage": "queued",
                                   "gpu": gpu if MODAL_MODE else "stub"})
            with LOCK:  # cancel
                b = BATCHES.get(batch_id)
                if b is None:
                    return self._json({"detail": "no such batch"}, 404)
                live = b["stage"] not in TERMINAL
                if live and b["stage"] != "collecting":
                    CANCELED.add(batch_id)  # remembered: the runner may not have spawned yet
                proc = PROCS.get(batch_id)
            _stop_proc(proc)
            if live and proc is None:  # nothing running yet: settle it here
                _batch_finish(batch_id, True)
            return self._json({"cancelled": live})
        if path != "/enhance":
            return self.send_error(404)
        q = parse_qs(urlparse(self.path).query)
        params, param_error = _enhance_params(q)
        if param_error:
            return self._json({"detail": param_error}, 400)
        try:
            callback_url = _validate_callback_url(
                (q.get("callback_url") or q.get("callback") or [""])[0])
        except ValueError as e:
            return self._json({"detail": str(e)}, 400)
        name = Path((q.get("filename") or ["input.wav"])[0]).name or "input.wav"
        updir = Path(tempfile.mkdtemp(prefix="reuse_up_"))
        up = updir / ("input" + (Path(name).suffix or ".wav"))
        got = self._body_file(up)
        if got is None:
            shutil.rmtree(updir, ignore_errors=True)
            return
        size = up.stat().st_size
        if not size:
            shutil.rmtree(updir, ignore_errors=True)
            return self._json({"detail": "empty upload"}, 400)
        _cleanup_expired()
        stub_payload = None
        stub_duration = 0.0
        if not MODAL_MODE:
            stub_payload = up.read_bytes()  # outside LOCK: never block polls on a big read
            stub_duration = _probe_duration(stub_payload)
            shutil.rmtree(updir, ignore_errors=True)
        job_id = uuid.uuid4().hex[:12]
        host = (self.headers.get("Host") or "").strip()
        base_url = f"http://{host}" if host else ""
        with LOCK:
            if size > _max_total_bytes():
                shutil.rmtree(updir, ignore_errors=True)
                return self._json({"detail": f"audio too large ({_mb_label(_max_total_bytes())} MB max)"}, 413)
            if _store_bytes() - _evictable_job_bytes_locked() + size > _max_store_bytes():
                shutil.rmtree(updir, ignore_errors=True)
                return self._json({"detail": "server storage is full - clear finished results and retry"}, 507)
            _evict_locked(need=size)
            if MODAL_MODE:
                live_n = sum(1 for v in JOBS.values()
                             if isinstance(v, dict) and v.get("stage") not in TERMINAL)
                try:
                    cap = max(1, int(os.environ.get("REUSE_MAX_LIVE_JOBS") or 10))
                except ValueError:
                    cap = 10
                if live_n >= cap:
                    shutil.rmtree(updir, ignore_errors=True)
                    return self._json({"detail": f"{cap} jobs already running - wait for one "
                                                 "to finish before starting another"}, 429)
                payload = up  # streamed straight to disk: never buffered in RAM
            else:
                payload = stub_payload
                FILES[job_id] = payload
            JOBS[job_id] = {"stage": "submitted", "elapsed": 0.0,
                            "created": time.time(), "filename": name,
                            "callback_url": callback_url, "base_url": base_url}
            _evict_locked()  # finished jobs first, and keep the job count bounded
        if MODAL_MODE:
            gpu = params.get("gpu") if str(params.get("gpu")) in ("L40S", "H100") else "L40S"
            suffix = Path(name).suffix or ".wav"
            threading.Thread(target=_run_modal_job,
                             args=(job_id, payload, suffix, params), daemon=True).start()
            return self._json({"job": job_id, "gpu": gpu})
        duration = stub_duration
        # the stub returns the input unchanged, so label it with the input's own type
        suffix = Path(name).suffix.lower().lstrip(".")
        fmt = suffix if suffix in ("wav", "flac", "mp3", "m4a", "mp4") else "wav"
        threading.Thread(target=_walk_job, args=(job_id, duration, fmt), daemon=True).start()
        self._json({"job": job_id, "gpu": "stub"})

    def _delete_job(self, job_id: str) -> dict:
        with LOCK:
            st = JOBS.get(job_id) or {}
            live = bool(st) and st.get("stage") not in TERMINAL
            had = job_id in JOBS or job_id in FILES or job_id in JOB_FILES
            if live:
                CANCELED.add(job_id)  # stop the runner and keep it from re-adding the job
                DELETED.add(job_id)
            FILES.pop(job_id, None)
            _drop_job_file(job_id)
            JOBS.pop(job_id, None)
            proc = PROCS.get(job_id)
        if live:
            _stop_proc(proc)
        return {"deleted": had}

    def _delete_batch(self, batch_id: str) -> dict:
        with LOCK:
            b = BATCHES.get(batch_id)
            had = b is not None
            proc = None
            if b is not None and b["stage"] not in TERMINAL:
                if b["stage"] == "collecting":
                    _drop_batch(batch_id)  # no runner owns this dir yet
                else:
                    CANCELED.add(batch_id)  # deleting a live batch stops its run too
                    proc = PROCS.get(batch_id)
                    DELETED_BATCH_DIRS[batch_id] = b.get("dir", "")
                    BATCHES.pop(batch_id, None)  # the runner removes its dir on exit
            elif had:
                _drop_batch(batch_id)
        _stop_proc(proc)
        return {"deleted": had}

    def do_DELETE(self):
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        if self._rate_limited():
            return
        path = self.path.split("?")[0]
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "jobs" and parts[1]:
            return self._json(self._delete_job(parts[1]))
        if len(parts) == 2 and parts[0] == "batch" and parts[1]:
            return self._json(self._delete_batch(parts[1]))
        if len(parts) == 2 and parts[0] == "results" and parts[1]:
            rid = parts[1]
            with LOCK:
                kind = "job" if (rid in JOBS or rid in FILES) else ("batch" if rid in BATCHES else "")
            if kind == "job":
                out = self._delete_job(rid)
                return self._json({"deleted": out["deleted"], "kind": "job"})
            if kind == "batch":
                out = self._delete_batch(rid)
                return self._json({"deleted": out["deleted"], "kind": "batch"})
            return self._json({"deleted": False})
        if len(parts) == 3 and parts[0] == "youtube" and parts[1] == "download" and parts[2]:
            live = _cancel_ingest(parts[2])
            with LOCK:
                _drop_ingest(parts[2])
            return self._json({"cancelled": live})
        if len(parts) == 3 and parts[0] == "youtube" and parts[1] == "cookies":
            return self.send_error(404)
        if len(parts) == 2 and parts[0] == "youtube" and parts[1] == "cookies":
            try:
                yt.COOKIES_CACHE.unlink(missing_ok=True)
            except OSError:
                pass
            return self._json({"ok": True})
        return self.send_error(404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stub", action="store_true",
                    help="fake backend for UI work: no GPU, echoes the input, fakes YouTube")
    ap.add_argument("--stub-tick", type=float, default=0.06,
                    help="seconds per fake progress tick in --stub mode (default 0.06)")
    ap.add_argument("--modal", action="store_true",
                    help="(default) run real GPU jobs through the linked Modal account")
    ap.add_argument("--passthrough", type=str, default=None,
                    help="file returned by /jobs/{id}/result instead of echoing the input")
    args = ap.parse_args()
    MODAL_MODE = not args.stub  # the real backend is the default
    STUB_YOUTUBE = args.stub
    STUB_TICK = max(0.001, args.stub_tick)
    if args.passthrough:
        PASSTHROUGH = Path(args.passthrough)
    def _sigterm(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _sigterm)
    except (ValueError, OSError):
        pass
    srv = _Server(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    if sys.stdout.isatty():
        # OSC 8 hyperlink + underline: Cmd/ctrl-click opens the console directly
        # in terminals that support it (iTerm2, Terminal.app, VS Code, ...).
        shown = f"\x1b]8;;{url}\x1b\\\x1b[4m{url}\x1b[0m\x1b]8;;\x1b\\"
    else:
        shown = url
    print(f"serving {shown}  ({'modal' if MODAL_MODE else 'stub'} job API)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping console…", flush=True)
        with LOCK:
            CANCELED.update(k for k, st in JOBS.items()
                            if isinstance(st, dict) and st.get("stage") not in TERMINAL)
            CANCELED.update(k for k, b in BATCHES.items()
                            if isinstance(b, dict) and b.get("stage") not in TERMINAL)
            procs = [p for p in list(PROCS.values()) if p.poll() is None]
            ingests = [p for p in list(INGEST_PROCS.values()) if p.poll() is None]
        for p in procs + ingests:
            try:
                _stop_proc(p)
            except Exception:
                pass
        # _stop_proc's SIGKILL backstop is a daemon timer: wait here so a slow
        # CLI cannot become an orphan that keeps billing GPU time.
        deadline = time.monotonic() + 10.0
        for p in procs + ingests:
            while p.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if p.poll() is None:
                try:
                    p.kill()
                    p.wait(timeout=2)
                except Exception:
                    pass
        srv.server_close()
        print("stopped", flush=True)

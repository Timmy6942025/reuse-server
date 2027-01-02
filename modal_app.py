"""Modal GPU app for RE-USE.

Runs the RE-USE pipeline on server GPUs with NVIDIA's fused mamba_ssm kernel.

    modal run modal_app.py --input in.wav --output out.wav
    modal run modal_app.py --input in.wav --output out.wav --gpu L40S --window 24 --hop 12
    modal run modal_app.py --input in.wav --output out.wav --amp bf16 --sr 0

reuse-server is local-only and never meant to be deployed: ephemeral
`modal run` is the only GPU path, `reuse web` is the local console, and
`modal deploy` is blocked unless REUSE_ALLOW_DEPLOY=1 is set explicitly.

Defaults: per-channel (stereo stays stereo), bf16 compute (--amp none for
exact fp32, ~10 % slower), context-padded chunks (30 s window, 4 s context
each side, 8 s crossfade, full-length edge windows; an explicit --hop selects
50 %-overlapping Hann windows instead), and the output keeps the source rate.

Transport: the *compressed* source audio is shipped to the container (ffmpeg
decodes it there), and the result comes back as FLAC (transcoded locally to the
requested output format). This keeps payloads far below Modal's ~100 MB
function-argument limit for raw float32 audio. The enhancer is loaded once per
container via @modal.enter (scale-to-zero friendly: scaledown_window=10).

The first run builds the image (~10 min, cached afterwards).
"""

import json
import math
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent

from pipeline import OUTPUT_FORMATS, process_audio, process_audio_stream


def _deploy_opt_in() -> bool:
    return os.environ.get("REUSE_ALLOW_DEPLOY", "").strip().lower() in ("1", "true", "yes", "on")


def _refuse_direct_deploy() -> None:
    """reuse-server is local-only: block `modal deploy` unless explicitly opted in."""
    argv = [str(a) for a in sys.argv]
    if len(argv) >= 2 and argv[1] == "deploy" and "modal" in argv[0].lower():
        if not _deploy_opt_in():
            raise SystemExit(
                "error: reuse-server is local-only and never meant to be deployed; "
                "`modal deploy` is disabled. Use `reuse web` for the local console and "
                "ephemeral `modal run` for GPU jobs. To stop an existing deployment: "
                "`reuse deploy --stop`. Explicit opt-in: REUSE_ALLOW_DEPLOY=1."
            )


_refuse_direct_deploy()

app = modal.App("reuse-server")

AMP_CHOICES = ("none", "bf16", "fp16")

# live job telemetry (Dict) + result audio (Volume), shared by web and GPU functions
jobs = modal.Dict.from_name("reuse-jobs", create_if_missing=True)
batches = modal.Dict.from_name("reuse-batches", create_if_missing=True)
ingests = modal.Dict.from_name("reuse-ingests", create_if_missing=True)
results = modal.Volume.from_name("reuse-results", create_if_missing=True)
# patched mamba_ssm scan extension built by experiments/kernel_speedup
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)

WEB_TOKEN_ENV = "REUSE_WEB_TOKEN"  # required by the deployed console
RESULTS_ROOT = "/results"  # the mounted reuse-results volume
MAX_BODY = 512 * 1048576  # one upload (raw audio bytes) cap
MAX_STORE = 1024 * 1048576  # advertised result-volume budget used by /store preflight
MAX_BATCH_FILES = 500
TERMINAL = ("done", "error", "cancelled", "unknown")
BATCH_ID_RE = re.compile(r"^[0-9a-f]{12}$")
JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")

DEFAULT_RESULT_TTL_HOURS = 24.0
DEFAULT_RATE_LIMIT_RPM = 120.0
DEFAULT_RATE_LIMIT_BURST = 40.0
DEFAULT_CALLBACK_TIMEOUT_S = 5.0
DEFAULT_CALLBACK_RETRY_S = 0.5
DEFAULT_UPLOAD_TIMEOUT_S = 300.0
DEFAULT_REQUEST_TIMEOUT_S = 300.0
CALLBACK_CLAIM_TTL_S = 60.0
CALLBACK_MAX_TRIES = 5  # stop retrying a dead callback URL after this

_STORE_LOCK = threading.RLock()


class _JobCancelled(RuntimeError):
    """Raised inside a GPU job when the console cancelled or deleted it."""


def _is_meta_key(key) -> bool:
    return str(key).startswith(("cancel:", "deleted:"))


def _tombstone_key(key: str) -> str:
    return "deleted:" + str(key)


def _is_deleted(store, key: str) -> bool:
    """Whether a record has a deletion tombstone (call under _STORE_LOCK)."""
    try:
        return store.get(_tombstone_key(key)) is not None
    except Exception:
        return False


def _tombstone(store, key: str, now: float | None = None) -> None:
    """Leave a deletion marker so late writers cannot resurrect the record."""
    import time

    try:
        store[_tombstone_key(key)] = {
            "updated_at": round(time.time() if now is None else now)}
    except Exception:
        pass


def _write_record(store, key: str, rec: dict) -> bool:
    """Write a record under _STORE_LOCK unless it was deleted (tombstoned)."""
    with _STORE_LOCK:
        if _is_deleted(store, key):
            return False
        try:
            store[key] = rec
            return True
        except Exception:
            return False


def _store_bytes() -> int:
    """Bytes currently accounted against the result-volume budget."""
    with _STORE_LOCK:
        total = 0
        try:
            for k, v in jobs.items():
                if isinstance(v, dict) and not _is_meta_key(k):
                    total += int(v.get("size") or 0)
        except Exception:
            pass
        try:
            for k, v in batches.items():
                if isinstance(v, dict) and not _is_meta_key(k):
                    total += sum(int(f.get("size") or 0) + int(f.get("out_size") or 0)
                                 for f in (v.get("files") or []))
        except Exception:
            pass
        try:
            for k, v in ingests.items():
                if isinstance(v, dict) and not _is_meta_key(k):
                    total += int(v.get("size") or 0)
        except Exception:
            pass
        return total


def _env_number(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    if minimum is not None and value < minimum:
        return default
    return value


def _result_ttl_hours() -> float:
    """How long finished results stay on /results (0 disables expiry)."""
    return _env_number("REUSE_RESULT_TTL_HOURS", DEFAULT_RESULT_TTL_HOURS, minimum=0.0)


def _max_file_bytes() -> int:
    """Per-file upload cap (REUSE_MAX_FILE_MB, default 512 MB)."""
    mb = _env_number("REUSE_MAX_FILE_MB", MAX_BODY / 1048576, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_total_bytes() -> int:
    """Total upload cap per batch (REUSE_MAX_TOTAL_MB, default 1024 MB)."""
    mb = _env_number("REUSE_MAX_TOTAL_MB", 1024.0, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_store_bytes() -> int:
    """Result-volume budget (REUSE_MAX_STORE_MB, default 1024 MB)."""
    mb = _env_number("REUSE_MAX_STORE_MB", MAX_STORE / 1048576, minimum=0.001)
    return max(1, int(mb * 1048576))


def _max_batch_files() -> int:
    return max(1, int(_env_number("REUSE_MAX_BATCH_FILES", MAX_BATCH_FILES, minimum=1.0)))


def _rate_limit_settings() -> tuple[float, float]:
    """(requests per minute, burst capacity); rpm <= 0 disables rate limiting."""
    rpm = _env_number("REUSE_RATE_LIMIT_RPM", DEFAULT_RATE_LIMIT_RPM, minimum=0.0)
    burst = _env_number("REUSE_RATE_LIMIT_BURST", DEFAULT_RATE_LIMIT_BURST, minimum=0.0)
    if rpm <= 0:
        return 0.0, 0.0
    if burst <= 0:
        burst = max(1.0, min(rpm, DEFAULT_RATE_LIMIT_BURST))
    return rpm, burst


def _cors_origins() -> list[str]:
    """Configured cross-origin allowlist (REUSE_CORS_ORIGINS, comma-separated)."""
    raw = os.environ.get("REUSE_CORS_ORIGINS") or ""
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def _upload_timeout_s() -> float:
    return _env_number("REUSE_UPLOAD_TIMEOUT_S", DEFAULT_UPLOAD_TIMEOUT_S, minimum=0.001)


def _request_timeout_s() -> float:
    return _env_number("REUSE_REQUEST_TIMEOUT_S", DEFAULT_REQUEST_TIMEOUT_S, minimum=0.0)


def _callback_timeout_s() -> float:
    return _env_number("REUSE_CALLBACK_TIMEOUT_S", DEFAULT_CALLBACK_TIMEOUT_S, minimum=0.001)


def _callback_retry_s() -> float:
    return _env_number("REUSE_CALLBACK_RETRY_S", DEFAULT_CALLBACK_RETRY_S, minimum=0.0)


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


class _TokenBucket:
    """Thread-safe token bucket keyed by client identity (token or IP)."""

    def __init__(self, rpm: float, burst: float):
        self.rpm = float(rpm)
        self.burst = float(burst)
        self.rate = self.rpm / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: str, now: float | None = None) -> tuple[bool, float, float]:
        """Consume one token: (allowed, remaining, retry_after_seconds)."""
        import time

        if self.rpm <= 0:
            return True, self.burst, 0.0
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + max(0.0, now - last) * self.rate)
            if tokens >= 1.0:
                tokens -= 1.0
                self._buckets[key] = (tokens, now)
                return True, tokens, 0.0
            self._buckets[key] = (tokens, now)
            wait = (1.0 - tokens) / self.rate if self.rate > 0 else 0.0
            return False, tokens, wait


def _client_ip(request) -> str:
    """The caller's IP for rate limiting.

    X-Forwarded-For is client-controlled unless a trusted proxy appends to it,
    so it is ignored by default. Set REUSE_TRUSTED_PROXY_HOPS=N when running
    behind N trusted proxies that append the peer address: the Nth entry from
    the right is then used.
    """
    client = getattr(request, "client", None)
    peer = getattr(client, "host", "") or "unknown"
    try:
        hops = int(float(os.environ.get("REUSE_TRUSTED_PROXY_HOPS") or 0))
    except (TypeError, ValueError):
        hops = 0
    if hops > 0:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if len(parts) >= hops:
            return parts[-hops]
    return peer


def _request_base_url(request) -> str:
    """Public base URL for callback links, honoring a TLS-terminating proxy."""
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    host = (request.headers.get("host") or "").strip()
    if proto in ("http", "https") and host:
        return f"{proto}://{host}"
    return str(request.base_url).rstrip("/")


def _origin_allowed(origin: str, request) -> tuple[bool, bool]:
    """Whether a request Origin is allowed; returns (allowed, is_cross_origin)."""
    from urllib.parse import urlsplit

    origin = (origin or "").strip()
    if not origin:
        return True, False
    allowed = _cors_origins()
    if "*" in allowed:
        return True, True
    if origin.rstrip("/") in allowed:
        return True, True
    try:
        u = urlsplit(origin)
    except Exception:
        return False, True
    if u.scheme not in ("http", "https") or not u.netloc:
        return False, True
    host = (request.headers.get("host") or "").strip().lower()
    if not host or u.netloc.lower() != host:
        return False, True
    return True, False


async def _read_stream_limited(stream, limit: int, timeout: float = 0.0) -> bytes:
    """Read an async body stream up to `limit` bytes with an optional overall timeout."""
    import asyncio

    chunks: list[bytes] = []
    total = 0
    it = stream.__aiter__()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout if timeout and timeout > 0 else None
    while True:
        try:
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError("upload timed out")
                chunk = await asyncio.wait_for(it.__anext__(), remaining)
            else:
                chunk = await it.__anext__()
        except StopAsyncIteration:
            break
        total += len(chunk)
        if total > limit:
            raise OverflowError(total)
        chunks.append(chunk)
    return b"".join(chunks)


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
    import time

    timeout = _callback_timeout_s() if timeout is None else float(timeout)
    retry_delay = _callback_retry_s() if retry_delay is None else float(retry_delay)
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


def _callback_job_payload(job_id: str, rec: dict, base_url: str = "") -> dict:
    stage = rec.get("stage", "unknown")
    ext = rec.get("fmt", "flac")
    size = int(rec.get("size") or 0)
    base = (base_url or rec.get("base_url") or "").rstrip("/")
    path = f"/jobs/{job_id}/result"
    url = f"{base}{path}" if base else path
    error = rec.get("message", "") if stage in ("error", "cancelled") else ""
    if stage == "cancelled" and not error:
        error = "cancelled"
    name = rec.get("filename") or f"{job_id}.{ext}"
    return {
        "kind": "job",
        "id": job_id,
        "status": stage,
        "result_url": url if stage == "done" else "",
        "download_url": url if stage == "done" else "",
        "size": size,
        "error": error[:500],
        "fmt": ext,
        "created": rec.get("created") or rec.get("updated_at") or 0,
        "finished": rec.get("finished") or rec.get("updated_at") or 0,
        "files": [{"name": name, "size": size, "status": stage, "fmt": ext,
                   "url": url if stage == "done" else ""}],
    }


def _callback_batch_payload(batch_id: str, rec: dict, base_url: str = "") -> dict:
    stage = rec.get("stage", "unknown")
    fmt = rec.get("fmt", "flac")
    base = (base_url or rec.get("base_url") or "").rstrip("/")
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
        "kind": "batch",
        "id": batch_id,
        "status": stage,
        "result_url": first,
        "download_url": first,
        "status_url": f"{base}{status_path}" if base else status_path,
        "size": total,
        "error": error[:500],
        "fmt": fmt,
        "created": rec.get("created") or 0,
        "finished": rec.get("finished") or rec.get("updated_at") or 0,
        "total": len(files),
        "done": sum(1 for f in files if f["status"] == "done"),
        "failed": sum(1 for f in files if f["status"] == "error"),
        "files": files,
    }


def _claim_callback(store, key: str, rec: dict, now: float) -> dict | None:
    """Atomically claim a terminal record for callback delivery.

    Returns the claimed record, or None when another attempt is in flight or
    the record vanished. A claim older than CALLBACK_CLAIM_TTL_S is treated as
    abandoned so a crashed container cannot block retries forever.
    """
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
    if not _write_record(store, key, claimed):
        return None
    return claimed


def _finish_callback(store, key: str, result: dict, now: float) -> None:
    """Record delivery outcome; never resurrect a deleted record."""
    try:
        with _STORE_LOCK:
            if _is_deleted(store, key):
                return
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
            _write_record(store, key, upd)
    except Exception:
        pass


def _maybe_callback_job(job_id: str) -> dict | None:
    """Deliver a single job's callback once it reaches a terminal stage."""
    import time

    now = time.time()
    with _STORE_LOCK:
        if _is_deleted(jobs, job_id):
            return None
        try:
            rec = jobs.get(job_id)
        except Exception:
            return None
        if not isinstance(rec, dict):
            return None
        url = rec.get("callback_url") or ""
        if not url or rec.get("callback_sent") or rec.get("stage") not in ("done", "error", "cancelled"):
            return None
        claimed = _claim_callback(jobs, job_id, rec, now)
        if claimed is None:
            return None
    result = _deliver_callback(url, _callback_job_payload(job_id, claimed))
    with _STORE_LOCK:
        _finish_callback(jobs, job_id, result, time.time())
    return result


def _maybe_callback_batch(batch_id: str) -> dict | None:
    """Deliver a batch's callback once it reaches a terminal stage."""
    import time

    now = time.time()
    with _STORE_LOCK:
        if _is_deleted(batches, batch_id):
            return None
        try:
            rec = batches.get(batch_id)
        except Exception:
            return None
        if not isinstance(rec, dict):
            return None
        url = rec.get("callback_url") or ""
        if not url or rec.get("callback_sent") or rec.get("stage") not in ("done", "error", "cancelled"):
            return None
        claimed = _claim_callback(batches, batch_id, rec, now)
        if claimed is None:
            return None
    result = _deliver_callback(url, _callback_batch_payload(batch_id, claimed))
    with _STORE_LOCK:
        _finish_callback(batches, batch_id, result, time.time())
    return result


def _result_job_view(job_id: str, rec: dict) -> dict:
    stage = rec.get("stage", "unknown")
    ext = rec.get("fmt", "flac")
    size = int(rec.get("size") or 0)
    created = rec.get("created") or rec.get("updated_at") or 0
    finished = rec.get("finished") or rec.get("updated_at") or 0
    name = rec.get("filename") or f"{job_id}.{ext}"
    url = f"/jobs/{job_id}/result" if stage == "done" else ""
    return {
        "id": job_id, "kind": "job", "status": stage,
        "source": rec.get("source", ""),
        "created": created, "finished": finished,
        "filename": name, "fmt": ext, "size": size,
        "elapsed": float(rec.get("elapsed") or 0),
        "gpu": rec.get("gpu", ""),
        "duration": float(rec.get("duration") or 0),
        "audio": float(rec.get("duration") or 0),
        "channels": int(rec.get("channels") or 0),
        "sample_rate": int(rec.get("sample_rate") or 0),
        "files": [{"name": name, "size": size, "status": stage, "fmt": ext, "url": url}],
        "download_url": url,
        "error": rec.get("message", "") if stage in ("error", "cancelled") else "",
        "callback_sent": bool(rec.get("callback_sent")),
    }


def _result_batch_view(batch_id: str, rec: dict) -> dict:
    stage = rec.get("stage", "unknown")
    fmt = rec.get("fmt", "flac")
    files = []
    total = 0
    for i, f in enumerate(rec.get("files") or []):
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
    error = rec.get("message", "") if stage in ("error", "cancelled") else ""
    if stage == "error" and not error:
        error = next((f["error"] for f in files if f.get("error")), "") or "batch failed"
    audio = round(sum(float(f.get("duration") or 0) for f in (rec.get("files") or [])), 2)
    return {
        "id": batch_id, "kind": "batch", "status": stage,
        "source": rec.get("source", ""),
        "created": rec.get("created") or 0,
        "finished": rec.get("finished") or rec.get("updated_at") or 0,
        "filename": (files[0]["name"] if len(files) == 1 and files and files[0].get("name")
                     else (f"{len(files)} files · {files[0]['name']}"
                           if files and files[0].get("name") else f"batch {batch_id}")),
        "fmt": fmt, "size": total, "files": files,
        "elapsed": float(rec.get("elapsed") or 0),
        "gpu": rec.get("gpu", ""),
        "duration": audio, "audio": audio,
        "download_url": first, "error": error,
        "done": sum(1 for f in files if f["status"] == "done"),
        "failed": sum(1 for f in files if f["status"] == "error"),
        "total": len(files),
        "callback_sent": bool(rec.get("callback_sent")),
    }


def _cleanup_expired(ttl_hours: float | None = None, now: float | None = None,
                     root: str | None = None) -> dict:
    """Remove finished jobs/batches/downloads (and their files) older than the TTL."""
    import time

    ttl = _result_ttl_hours() if ttl_hours is None else float(ttl_hours)
    if ttl <= 0:
        return {"jobs": 0, "batches": 0, "ingests": 0, "files": 0, "disabled": True}
    now = time.time() if now is None else float(now)
    cutoff = now - ttl * 3600
    base = Path(root or RESULTS_ROOT)
    removed = {"jobs": 0, "batches": 0, "ingests": 0, "files": 0}
    with _STORE_LOCK:
        try:
            for k, v in list(jobs.items()):
                if not isinstance(v, dict):
                    continue
                if _is_meta_key(k):
                    ts = v.get("updated_at") or 0
                    if ts and ts < cutoff:
                        jobs.pop(k, None)
                    continue
                if v.get("stage") not in ("done", "error", "cancelled"):
                    continue
                ts = v.get("finished") or v.get("updated_at") or v.get("created") or 0
                if not ts or ts >= cutoff:
                    continue
                _tombstone(jobs, str(k), now=now)
                jobs.pop(k, None)
                removed["jobs"] += 1
                if JOB_ID_RE.fullmatch(str(k)):
                    ext = v.get("fmt", "flac")
                    try:
                        p = base / f"{k}.{ext}"
                        if p.is_file():
                            p.unlink()
                            removed["files"] += 1
                    except OSError:
                        pass
        except Exception:
            pass
        try:
            for k, v in list(batches.items()):
                if not isinstance(v, dict):
                    continue
                if _is_meta_key(k):
                    ts = v.get("updated_at") or 0
                    if ts and ts < cutoff:
                        batches.pop(k, None)
                    continue
                if v.get("stage") not in ("done", "error", "cancelled"):
                    continue
                ts = v.get("finished") or v.get("updated_at") or v.get("created") or 0
                if not ts or ts >= cutoff:
                    continue
                _tombstone(batches, str(k), now=now)
                batches.pop(k, None)
                removed["batches"] += 1
                target = _batch_dir(str(k), str(base))
                if target is not None and target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    removed["files"] += 1
        except Exception:
            pass
        try:
            for k, v in list(ingests.items()):
                if not isinstance(v, dict):
                    continue
                if _is_meta_key(k):
                    ts = v.get("updated_at") or 0
                    if ts and ts < cutoff:
                        ingests.pop(k, None)
                    continue
                if v.get("stage") not in ("done", "error", "cancelled"):
                    continue
                ts = v.get("finished") or v.get("updated_at") or v.get("created") or 0
                if not ts or ts >= cutoff:
                    continue
                _tombstone(ingests, str(k), now=now)
                ingests.pop(k, None)
                removed["ingests"] += 1
                target = _yt_dir(str(k), str(base))
                if target is not None and target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    removed["files"] += 1
        except Exception:
            pass
    try:
        results.reload()
    except Exception:
        pass
    try:
        for f in base.iterdir():
            if f.is_file():
                stem = f.stem
                with _STORE_LOCK:
                    live = stem in jobs
                if live:
                    continue  # a live job's result file is not an orphan
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                        removed["files"] += 1
                except OSError:
                    pass
            elif f.is_dir():
                if f.name in ("batches", "yt"):
                    continue  # their entries are swept individually below
                try:
                    if f.stat().st_mtime < cutoff:
                        shutil.rmtree(f, ignore_errors=True)
                        removed["files"] += 1
                except OSError:
                    pass
        bdir = base / "batches"
        if bdir.is_dir():
            for d in bdir.iterdir():
                with _STORE_LOCK:
                    live = str(d.name) in batches
                if not d.is_dir() or live:
                    continue
                try:
                    if d.stat().st_mtime < cutoff:
                        shutil.rmtree(d, ignore_errors=True)
                        removed["files"] += 1
                except OSError:
                    pass
        ydir = base / "yt"
        if ydir.is_dir():
            for d in ydir.iterdir():
                with _STORE_LOCK:
                    live = str(d.name) in ingests
                if live:
                    continue  # a live download's staging dir is not an orphan
                try:
                    if d.stat().st_mtime < cutoff:
                        if d.is_dir():
                            shutil.rmtree(d, ignore_errors=True)
                        else:
                            d.unlink()
                        removed["files"] += 1
                except OSError:
                    pass
    except Exception:
        pass
    if removed["jobs"] or removed["batches"] or removed["ingests"] or removed["files"]:
        try:
            results.commit()
        except Exception:
            pass
    return removed


def _batch_dir(batch_id: str, root: str | None = None) -> Path | None:
    """The batch's directory under /results/batches, or None for an unsafe id."""
    if not isinstance(batch_id, str) or not BATCH_ID_RE.fullmatch(batch_id):
        return None
    base = (Path(root or RESULTS_ROOT) / "batches").resolve()
    target = (base / batch_id).resolve()
    return target if target.parent == base else None


def _yt_dir(ingest_id: str, root: str | None = None) -> Path | None:
    """The download's staging directory under /results/yt, or None for an unsafe id."""
    if (not isinstance(ingest_id, str) or not ingest_id
            or Path(ingest_id).name != ingest_id or ingest_id in (".", "..")):
        return None
    base = (Path(root or RESULTS_ROOT) / "yt").resolve()
    target = (base / ingest_id).resolve()
    return target if target.parent == base else None


def _sr_param(params: dict) -> int:
    """The requested processing rate: 0 means auto (content rate), unset means 48 kHz."""
    sr = params.get("sr")
    return 48000 if sr is None or sr == "" else int(sr)


def _web_token() -> str:
    """The console token from the environment; empty means the console is disabled."""
    return (os.environ.get(WEB_TOKEN_ENV) or "").strip()


def _web_secrets() -> list:
    """Attach the deploy-time token as an inline Modal secret (no-op when unset)."""
    token = _web_token()
    return [modal.Secret.from_dict({WEB_TOKEN_ENV: token})] if token else []


def _local_weights() -> Path:
    """Weights to ship in the image: the repo's weights/ if present, else a
    user cache - an installed wheel cannot write into site-packages.
    No-op inside the container (the image already ships them)."""
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    from huggingface_hub import hf_hub_download
    cache.mkdir(parents=True, exist_ok=True)
    for f in ("model.safetensors", "config.json"):
        shutil.copy(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", f), cache / f)
    return cache


_WEIGHTS = _local_weights()

CUDA_VERSION = "12.4.1"
TORCH_VERSION = "2.5.1"

_base_image = (
    # slim base: prebuilt wheels need no nvcc; torch bundles the CUDA runtime
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools")
    # Prebuilt wheels (pip-installed torch -> cxx11abiFALSE). Compiling from
    # source in the image failed repeatedly; these match cu124/torch2.5/cp311.
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .pip_install("yt-dlp")  # server-side YouTube downloads in the deployed console
)

# local files go last (Modal's build-cache rule); optional ones only if present,
# so an installed wheel (which ships only the Python modules) still works
image = (
    _base_image
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
)
if (ROOT / "experiments/triton_scan/triton_scan.py").is_file():
    image = image.add_local_file(ROOT / "experiments/triton_scan/triton_scan.py", remote_path="/root/triton_scan.py")
if (ROOT / "youtube.py").is_file():
    image = image.add_local_file(ROOT / "youtube.py", remote_path="/root/youtube.py")
if (ROOT / "web/youtube.py").is_file():
    image = image.add_local_file(ROOT / "web/youtube.py", remote_path="/root/web/youtube.py")
# The UI bundle is only needed by the deployed web endpoint: keeping it out of
# the GPU image means editing the console does not invalidate/rebuild the GPU
# image on the next enhancement run. Include it after the optional youtube
# sources so the web endpoint gets the full set.
if (ROOT / "web/index.html").is_file():
    web_image = image.add_local_file(ROOT / "web/index.html", remote_path="/root/web/index.html")
else:
    web_image = image



CHUNK = 8 * 1048576  # result chunk: bounded client memory, no single huge return value
STALL_S = 15.0  # heartbeat when a container has produced no event for this long


def _chunks(data: bytes):
    """Split a result into (index, total, chunk) so the client can write as it goes."""
    total = max(1, -(-len(data) // CHUNK))
    for i in range(total):
        yield i, total, data[i * CHUNK:(i + 1) * CHUNK]


def _file_chunks(path: str):
    """(index, total, chunk) tuples read back from an encoded file, same tuple shape.

    Streaming from disk instead of from a bytes object keeps container RAM
    bounded by the read buffer, not by the size of the result.
    """
    total = max(1, -(-os.path.getsize(path) // CHUNK))
    with open(path, "rb") as fh:
        for i in range(total):
            yield i, total, fh.read(CHUNK)


def _error_event(name, index, total, box, t0):
    """The JSON error event for a file whose worker raised (or encoded nothing)."""
    import time
    return json.dumps({"stage": "error", "file": name, "index": index, "files": total,
                       "type": box.get("type", "Error"),
                       "elapsed": round(time.time() - t0, 1),
                       "message": str(box.get("error") or "encode failed")[:500]})


def _drain(q, th, cancel, heartbeat=None, stall_s: float = STALL_S):
    """Yield a worker's queued items until it signals done, then join it.

    A quiet worker yields `heartbeat(quiet_s)` events instead of letting the
    batch look hung until the container's own timeout, and a client disconnect
    (GeneratorExit) sets `cancel` so the worker stops at its next window.
    """
    import queue
    import time

    last = time.time()
    try:
        while True:
            try:
                item = q.get(timeout=stall_s)
            except queue.Empty:
                if heartbeat is not None:
                    yield heartbeat(round(time.time() - last, 1))
                continue
            last = time.time()
            if item is None:
                return
            yield item
    finally:
        # disconnect or normal end: the worker must never outlive this request
        # on the shared enhancer
        if th.is_alive():
            cancel.set()
        th.join()


def _batch_events(enh_factory, items: list, sr: int, window: float, hop: float,
                  silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                  start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                  index_offset: int = 0, files_total: int = 0, process=None,
                  workdir: str | None = None, stall_s: float = STALL_S,
                  stream: bool = False, process_stream=None):
    """One batch's event stream: JSON progress events, then chunk tuples.

    `items` is a list of (name, suffix, audio bytes); it is emptied as it is
    consumed so a group's input payload does not stay resident for the whole
    call. Each file is enhanced on the shared enhancer and its result streamed
    back from disk as ("chunk", name, index, total, data). Errors are per file:
    one bad file never ends the batch, and a non-`Exception` failure in the
    worker still arrives as an error event rather than a broken stream.
    """
    import queue
    import shutil
    import tempfile
    import threading
    import time

    import base64

    process = process or process_audio
    process_stream = process_stream or process_audio_stream
    total = files_total or len(items)
    t0 = time.time()
    own_dir = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="reuse_batch_")
    try:
        for i in range(len(items)):
            if items[i] is None:
                continue
            name, suffix, audio = items[i]
            index = i + index_offset
            file_t0 = time.time()
            ext = out_fmt if out_fmt in OUTPUT_FORMATS else "bin"
            out_path = os.path.join(workdir, f"file_{i}.{ext}")
            q: queue.Queue = queue.Queue()
            box: dict = {}
            cancel = threading.Event()

            def report(stage: str, _q=q, _name=name, _index=index, **info):
                if cancel.is_set():
                    raise RuntimeError("cancelled")  # client is gone: stop burning GPU
                _q.put(json.dumps({"stage": stage, "file": _name, "index": _index,
                                   "files": total, "elapsed": round(time.time() - t0, 1),
                                   **info}))

            def work(_audio=audio, _q=q, _box=box, _report=report, _name=name):
                try:
                    if stream:
                        _box["res"] = process_stream(
                            enh_factory(amp), _audio, suffix, sr, window, hop,
                            silence_skip, _report, out_fmt, mono=mono,
                            start=start, end=end, out_path=out_path, cancel=cancel,
                            chunk_sink=lambda item, _q=_q, _name=_name: _q.put(
                                ("chunk", _name, item[1], item[2], item[3])))
                    else:
                        _box["path"] = process(enh_factory(amp), _audio, suffix, sr, window, hop,
                                               silence_skip, _report, out_fmt, mono=mono,
                                               start=start, end=end, out_path=out_path,
                                               cancel=cancel)
                except BaseException as e:  # noqa: BLE001 - must become an event, not a crash
                    _box["error"] = f"{type(e).__name__}: {e}"
                    _box["type"] = type(e).__name__
                finally:
                    _q.put(None)

            th = threading.Thread(target=work)
            th.start()
            yield from _drain(q, th, cancel, heartbeat=lambda quiet, _n=name, _i=index,
                              _files=total: json.dumps({"stage": "waiting", "file": _n,
                                                        "index": _i, "files": _files,
                                                        "quiet_s": quiet}), stall_s=stall_s)
            items[i] = None  # this file's bytes are not needed again
            if stream:
                res = box.get("res")
                size = int(res.get("size") or 0) if res else 0
                if "error" in box or not res or not size:
                    if "error" not in box:
                        box = {"error": "encoder returned no output", "type": "EncodeError"}
                    yield _error_event(name, index, total, box, t0)
                    continue
                done_ev = {
                    "stage": "done", "file": name, "index": index, "files": total,
                    "size": size, "format": out_fmt,
                    "chunks": int(res["chunks"]),
                    "restarted": bool(res.get("restarted")),
                    "header": base64.b64encode(res["header"]).decode(),
                    "elapsed": round(time.time() - t0, 1),
                    "gpu_s": round(time.time() - file_t0, 1)}
                if res.get("gpu_pass_s") is not None:
                    done_ev["gpu_pass_s"] = round(float(res["gpu_pass_s"]), 1)
                yield json.dumps(done_ev)
                try:
                    os.unlink(res["path"])
                except OSError:
                    pass
                continue
            path = box.get("path")
            size = os.path.getsize(path) if path and os.path.exists(path) else 0
            if "error" in box or not size:
                if "error" not in box:
                    box = {"error": "encoder returned no output", "type": "EncodeError"}
                yield _error_event(name, index, total, box, t0)
                continue
            yield json.dumps({"stage": "done", "file": name, "index": index, "files": total,
                              "size": size, "format": out_fmt,
                              "elapsed": round(time.time() - t0, 1),
                              "gpu_s": round(time.time() - file_t0, 1)})
            yield from (("chunk", name, ci, ctotal, chunk)
                        for ci, ctotal, chunk in _file_chunks(path))
            try:
                os.unlink(path)  # one file's result on disk at a time
            except OSError:
                pass
    finally:
        if own_dir:
            shutil.rmtree(workdir, ignore_errors=True)


def _gc(max_age_h: float = 24 * 7) -> None:
    """Best-effort expiry: finished jobs and result files older than max_age_h."""
    import time

    cutoff = time.time() - max_age_h * 3600
    n_jobs = n_files = 0
    with _STORE_LOCK:
        try:
            for k, v in list(jobs.items()):
                if (v or {}).get("updated_at", 0) < cutoff:
                    jobs.pop(k, None)
                    n_jobs += 1
        except Exception:
            pass
    try:
        results.reload()
        for f in Path(RESULTS_ROOT).iterdir():
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
                    n_files += 1
            except OSError:
                pass
        if n_files:
            results.commit()
    except Exception:
        pass
    if n_jobs or n_files:
        print(f"[gc] removed {n_jobs} jobs, {n_files} result files", flush=True)


def _volume_commit(attempts: int = 3) -> None:
    """Commit the results volume, retrying after a reload on a concurrent commit."""
    import time

    vol = results
    for attempt in range(attempts):
        try:
            vol.commit()
            return
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(1)
            try:
                vol.reload()  # another container committed first
            except Exception:
                pass


def _volume_reload() -> None:
    try:
        results.reload()
    except Exception:
        pass


def _batch_cancelled(batch_id: str) -> bool:
    with _STORE_LOCK:
        try:
            return bool(batches.get("cancel:" + batch_id))
        except Exception:
            return False


def _probe_duration_file(path) -> float:
    """Real duration in seconds from ffprobe, or 0.0 when it cannot be read."""
    import subprocess

    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return max(float((r.stdout or "").strip()), 0.1)
    except Exception:
        pass
    return 0.0


def _media_type(ext: str) -> str:
    return {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
            "mp4": "video/mp4", "flac": "audio/flac"}.get(
                (ext or "").lower().lstrip("."), "application/octet-stream")


def _youtube_adapter():
    """Import the shared YouTube adapter (top-level youtube.py, else web/ shim)."""
    import sys

    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import youtube  # noqa: PLC0415 - optional in an installed wheel

        return youtube
    except ImportError:
        web_dir = str(ROOT / "web")
        if web_dir not in sys.path:
            sys.path.insert(0, web_dir)
        import youtube  # noqa: PLC0415

        return youtube


def _settle_web_batch(batch_id: str, cancelled: bool) -> dict | None:
    """Settle stage and unfinished files for a deployed-console batch."""
    import time

    with _STORE_LOCK:
        if _is_deleted(batches, batch_id):
            return None
        try:
            rec = batches.get(batch_id)
        except Exception:
            return None
        if not isinstance(rec, dict) or not rec:
            return None
        started = rec.get("started") or rec.get("created") or time.time()
        rec["elapsed"] = round(time.time() - started, 1)
        rec["finished"] = time.time()
        files = rec.get("files") or []
        for f in files:
            if f.get("status") in ("pending", "running"):
                if cancelled:
                    f["status"] = "cancelled"
                    f["error"] = ""
                else:
                    f["status"] = "error"
                    f["error"] = f.get("error") or "not enhanced"
        if cancelled:
            rec["stage"] = "cancelled"
        else:
            rec["stage"] = "done" if any(f.get("status") == "done" for f in files) else "error"
        if files:
            rec["index"] = max(0, len(files) - 1)
        if not _write_record(batches, batch_id, rec):
            return None
        return rec


def _run_web_batch(enh_factory, batch_id: str, process=None, root: str | None = None) -> None:
    """Execute a deployed-console batch in the GPU container.

    Inputs live at /results/batches/{id}/in/, outputs are written to
    /results/batches/{id}/out/ and committed to the volume after every file,
    and the shared `batches` Dict carries live progress back to the web
    container, so results survive either container restarting.
    """
    import threading
    import time

    process = process or process_audio
    root = Path(root or RESULTS_ROOT)
    with _STORE_LOCK:
        if _is_deleted(batches, batch_id):
            return
        try:
            rec = batches.get(batch_id)
        except Exception:
            return
        if not isinstance(rec, dict) or not rec:
            return
        early_cancel = rec.get("stage") == "cancelled" or _batch_cancelled(batch_id)
    if early_cancel:
        if _settle_web_batch(batch_id, cancelled=True) is not None:
            try:
                _volume_commit()
            except Exception:
                pass
            _maybe_callback_batch(batch_id)
        return
    _volume_reload()
    params = rec.get("params") or {}
    fmt = rec.get("fmt") or "flac"
    ext = fmt if fmt in OUTPUT_FORMATS else "flac"
    files = rec.get("files") or []
    t0 = time.time()
    with _STORE_LOCK:
        if _is_deleted(batches, batch_id):
            return
        try:
            cur = batches.get(batch_id)
        except Exception:
            return
        if not isinstance(cur, dict) or not cur:
            return
        cur.update(stage="running", started=t0, elapsed=0.0, index=0)
        if not _write_record(batches, batch_id, cur):
            return

    in_dir = root / "batches" / batch_id / "in"
    out_dir = root / "batches" / batch_id / "out"

    cancel_event = threading.Event()
    stop_watch = threading.Event()

    def watch() -> None:
        while not stop_watch.is_set():
            if _batch_cancelled(batch_id):
                cancel_event.set()
                return
            stop_watch.wait(0.5)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    cancelled = False
    try:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"[:300]
            with _STORE_LOCK:
                if not _is_deleted(batches, batch_id):
                    try:
                        rec = batches.get(batch_id)
                    except Exception:
                        rec = None
                    if isinstance(rec, dict) and rec:
                        for f in rec.get("files") or []:
                            if f.get("status") in ("pending", "running"):
                                f["status"] = "error"
                                f["error"] = msg
                        rec["message"] = msg
                        rec["log"] = (list(rec.get("log") or []) + [f"error: {msg}"])[-300:]
                        _write_record(batches, batch_id, rec)
            files = []
        for i, f in enumerate(files):
            if cancel_event.is_set() or _batch_cancelled(batch_id):
                cancelled = True
                break
            with _STORE_LOCK:
                if _is_deleted(batches, batch_id):
                    return
                try:
                    rec = batches.get(batch_id)
                except Exception:
                    rec = None
                if not isinstance(rec, dict) or not rec:
                    return  # the batch was deleted while running
                if i >= len(rec.get("files") or []):
                    break
                f = rec["files"][i]
                if f.get("status") == "done":
                    continue
                suffix = f.get("suffix") or ".wav"
                src = in_dir / f"{i + 1:04d}{suffix}"
                dst = out_dir / f"{i + 1:04d}.{ext}"
                try:
                    dst.unlink()
                except OSError:
                    pass
                f.update(status="running", progress=0.0, error="")
                rec["index"] = i
                rec["elapsed"] = round(time.time() - t0, 1)
                if not _write_record(batches, batch_id, rec):
                    return

            def report(stage: str, _i: int = i, **info) -> None:
                if cancel_event.is_set() or _batch_cancelled(batch_id):
                    cancel_event.set()
                    raise RuntimeError("cancelled")
                with _STORE_LOCK:
                    if _is_deleted(batches, batch_id):
                        cancel_event.set()
                        raise RuntimeError("cancelled")
                    try:
                        cur = batches.get(batch_id)
                    except Exception:
                        cur = None
                    if not isinstance(cur, dict) or not cur:
                        cancel_event.set()
                        raise RuntimeError("cancelled")
                    cfiles = cur.get("files") or []
                    if _i < len(cfiles):
                        cf = cfiles[_i]
                        if isinstance(info.get("progress"), (int, float)):
                            cf["progress"] = round(float(info["progress"]), 4)
                        if isinstance(info.get("duration"), (int, float)):
                            cf["duration"] = round(float(info["duration"]), 2)
                        if cf.get("status") != "done":
                            cf["status"] = "running"
                    cur["index"] = _i
                    cur["elapsed"] = round(time.time() - t0, 1)
                    if not _write_record(batches, batch_id, cur) and \
                            _is_deleted(batches, batch_id):
                        cancel_event.set()
                        raise RuntimeError("cancelled")

            try:
                if not src.is_file():
                    raise FileNotFoundError(f"input missing: {src.name}")
                if process is process_audio:
                    # decode straight from the staged file: no whole-file copy in RAM
                    process(enh_factory(params.get("amp") or "bf16"), None, suffix,
                            _sr_param(params),
                            float(params.get("window") or 0.0), float(params.get("hop") or 0.0),
                            str(params.get("silence_skip", "true")).lower() != "false",
                            report, ext,
                            mono=str(params.get("mono")).lower() == "true",
                            start=float(params.get("start") or 0.0),
                            end=float(params.get("end") or 0.0),
                            out_path=str(dst), cancel=cancel_event, audio_path=str(src))
                else:
                    audio = src.read_bytes()
                    process(enh_factory(params.get("amp") or "bf16"), audio, suffix,
                            _sr_param(params),
                            float(params.get("window") or 0.0), float(params.get("hop") or 0.0),
                            str(params.get("silence_skip", "true")).lower() != "false",
                            report, ext,
                            mono=str(params.get("mono")).lower() == "true",
                            start=float(params.get("start") or 0.0),
                            end=float(params.get("end") or 0.0),
                            out_path=str(dst), cancel=cancel_event)
                size = dst.stat().st_size if dst.is_file() else 0
                if not size:
                    raise RuntimeError("encoder returned no output")
                with _STORE_LOCK:
                    if _is_deleted(batches, batch_id):
                        return
                    try:
                        rec = batches.get(batch_id)
                    except Exception:
                        rec = None
                    if not isinstance(rec, dict) or not rec:
                        return
                    if i >= len(rec.get("files") or []):
                        return
                    f = rec["files"][i]
                    f.update(status="done", progress=1.0, out_size=size, error="")
                    rec["index"] = i
                    rec["elapsed"] = round(time.time() - t0, 1)
                    rec["log"] = (list(rec.get("log") or [])
                                  + [f"done: {f.get('name') or i + 1}"])[-300:]
                    if not _write_record(batches, batch_id, rec):
                        return
                try:
                    _volume_commit()
                except Exception:
                    pass  # the final commit retries; the file itself is on disk
            except Exception as e:
                cancelled = cancel_event.is_set() or _batch_cancelled(batch_id)
                with _STORE_LOCK:
                    if _is_deleted(batches, batch_id):
                        break
                    try:
                        rec = batches.get(batch_id)
                    except Exception:
                        rec = None
                    if not isinstance(rec, dict) or not rec:
                        break
                    if i >= len(rec.get("files") or []):
                        break
                    f = rec["files"][i]
                    if cancelled:
                        f.update(status="cancelled", error="")
                    else:
                        f.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
                        rec["log"] = (list(rec.get("log") or [])
                                      + [f"error: {f.get('name') or i + 1}: {f['error']}"])[-300:]
                    rec["elapsed"] = round(time.time() - t0, 1)
                    if not _write_record(batches, batch_id, rec):
                        break
                if cancelled:
                    break
    finally:
        stop_watch.set()
        watcher.join(timeout=1)
    cancelled = cancelled or cancel_event.is_set() or _batch_cancelled(batch_id)
    if _settle_web_batch(batch_id, cancelled) is not None:
        try:
            _volume_commit()
        except Exception:
            pass
        _maybe_callback_batch(batch_id)


def _run_yt_fetch(ingest_id: str, url: str, quality: str = "audio",
                  title: str = "", root: str | None = None) -> None:
    """Download one YouTube item into /results/yt/{ingest_id} in a CPU container."""
    import threading
    import time

    root = Path(root or RESULTS_ROOT)
    with _STORE_LOCK:
        if _is_deleted(ingests, ingest_id):
            return
        try:
            rec = ingests.get(ingest_id)
        except Exception:
            rec = None
        if not isinstance(rec, dict) or not rec:
            return
        if _store_bytes() >= _max_store_bytes():
            rec.update(stage="error", error="server storage is full - clear results and retry",
                       finished=time.time(), size=0)
            _write_record(ingests, ingest_id, rec)
            return
        rec.update(stage="resolving", progress=0.0)
        if not _write_record(ingests, ingest_id, rec):
            return
    dest = root / "yt" / ingest_id
    stop_watch = threading.Event()
    limit = {"error": ""}

    def _dir_bytes(path: Path) -> int:
        total = 0
        try:
            for p in path.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    def _reserve(size: int) -> str:
        """Reserve `size` bytes for this download; return an error when over cap."""
        with _STORE_LOCK:
            if _is_deleted(ingests, ingest_id):
                return ""
            try:
                cur = ingests.get(ingest_id)
            except Exception:
                cur = None
            if not isinstance(cur, dict) or cur.get("stage") == "cancelled":
                return ""
            other = _store_bytes() - int(cur.get("size") or 0)
            if size > _max_total_bytes():
                return f"download too large ({_mb_label(_max_total_bytes())} MB max)"
            if other + size > _max_store_bytes():
                return "server storage is full - clear results and retry"
            if size != int(cur.get("size") or 0):
                cur["size"] = size
                if not _write_record(ingests, ingest_id, cur):
                    return ""
            return ""

    def watch(proc) -> None:
        while proc.poll() is None and not stop_watch.is_set():
            with _STORE_LOCK:
                if _is_deleted(ingests, ingest_id):
                    cur = None
                else:
                    try:
                        cur = ingests.get(ingest_id)
                    except Exception:
                        cur = None
            if not isinstance(cur, dict) or cur.get("stage") == "cancelled":
                try:
                    proc.kill()
                except Exception:
                    pass
                return
            err = _reserve(_dir_bytes(dest))
            if err:
                limit["error"] = err
                try:
                    proc.kill()
                except Exception:
                    pass
                return
            stop_watch.wait(0.5)

    def register(proc) -> None:
        threading.Thread(target=watch, args=(proc,), daemon=True).start()

    def progress(frac: float) -> None:
        with _STORE_LOCK:
            if _is_deleted(ingests, ingest_id):
                return
            try:
                cur = ingests.get(ingest_id)
            except Exception:
                cur = None
            if isinstance(cur, dict) and cur.get("stage") != "cancelled":
                cur.update(stage="downloading", progress=round(float(frac), 4))
                _write_record(ingests, ingest_id, cur)

    info: dict = {}
    try:
        dest.mkdir(parents=True, exist_ok=True)
        yt = _youtube_adapter()
        path = yt.download(url, dest, quality, on_progress=progress,
                           register=register, info=info)
        size = path.stat().st_size
        err = _reserve(size)
        if err:
            raise RuntimeError(err)
        duration = _probe_duration_file(path)
        with _STORE_LOCK:
            if _is_deleted(ingests, ingest_id):
                shutil.rmtree(dest, ignore_errors=True)
                return
            try:
                cur = ingests.get(ingest_id)
            except Exception:
                cur = None
            if not isinstance(cur, dict) or cur.get("stage") == "cancelled":
                if isinstance(cur, dict):
                    cur["size"] = 0
                    _write_record(ingests, ingest_id, cur)
                shutil.rmtree(dest, ignore_errors=True)
                return
            cur.update(stage="done", progress=1.0, path=str(path), size=size,
                       duration=round(duration, 2), finished=time.time(),
                       backend=info.get("backend", ""))
            if not _write_record(ingests, ingest_id, cur):
                shutil.rmtree(dest, ignore_errors=True)
                return
        try:
            _volume_commit()
        except Exception:
            pass
    except Exception as e:
        with _STORE_LOCK:
            if not _is_deleted(ingests, ingest_id):
                try:
                    cur = ingests.get(ingest_id)
                except Exception:
                    cur = None
                if isinstance(cur, dict) and cur.get("stage") != "cancelled":
                    msg = limit["error"] or f"{type(e).__name__}: {e}"
                    cur.update(stage="error", error=msg[:300], finished=time.time(), size=0)
                    _write_record(ingests, ingest_id, cur)
                elif isinstance(cur, dict):
                    cur["size"] = 0
                    _write_record(ingests, ingest_id, cur)
        shutil.rmtree(dest, ignore_errors=True)
        try:
            _volume_commit()
        except Exception:
            pass
    finally:
        stop_watch.set()


def _run_job(enh, job_id: str, audio: bytes, suffix: str, sr: int, window: float, hop: float,
             silence_skip: bool = True, out_fmt: str = "flac", mono: bool = False,
             amp: str = "bf16", start: float = 0.0, end: float = 0.0,
             callback_url: str = "", gpu_name: str = "L40S") -> None:
    """Run one single-file job, writing its result and terminal state."""
    import time

    t0 = time.time()
    try:
        prev = jobs.get(job_id) or {}
    except Exception:
        prev = {}
    base = {"gpu": gpu_name, "deadline": round(time.time() + 4 * 3600),
            "created": prev.get("created") or round(t0),
            "filename": prev.get("filename") or "",
            "fmt": out_fmt if out_fmt in OUTPUT_FORMATS else "flac",
            "callback_url": prev.get("callback_url") or callback_url or "",
            "base_url": prev.get("base_url") or "",
            "size": int(prev.get("size") or 0)}

    def report(stage: str, **info):
        for k in ("window", "hop", "duration", "sample_rate", "channels"):
            if k in info:
                meta[k] = info[k]
        with _STORE_LOCK:
            try:
                deleted = bool(jobs.get("deleted:" + job_id))
                cancel = jobs.get("cancel:" + job_id)
            except Exception:
                deleted, cancel = False, None
            if deleted:
                raise _JobCancelled("job was deleted")
            if cancel:  # the console asked to stop this job (POST /jobs/{id}/cancel)
                try:
                    jobs.pop("cancel:" + job_id, None)
                except Exception:
                    pass
                raise _JobCancelled("cancelled by the client")
            try:
                if _is_deleted(jobs, job_id):
                    raise _JobCancelled("job was deleted")
                rec = {"stage": stage, "elapsed": round(time.time() - t0, 1),
                       **base, **meta, **info, "updated_at": round(time.time())}
                if not _write_record(jobs, job_id, rec) and _is_deleted(jobs, job_id):
                    raise _JobCancelled("job was deleted")
            except _JobCancelled:
                raise
            except Exception:
                pass  # telemetry is best effort; never abort the enhancement

    meta: dict = {}
    ext = out_fmt if out_fmt in OUTPUT_FORMATS else "flac"
    target = f"/results/{job_id}.{ext}"
    _cleanup_expired()
    _gc()
    try:
        report("queued")
        # encode straight into the results volume: a long file never has to
        # exist as one bytes object in container RAM
        process_audio(enh, audio, suffix, sr, window, hop,
                      silence_skip, report, ext, mono=mono, start=start, end=end,
                      out_path=target)
        _volume_commit()
        report("done", size=os.path.getsize(target), fmt=ext)
        _maybe_callback_job(job_id)
    except Exception as e:  # surface real errors to the UI
        try:
            os.unlink(target)  # never leave a half-written result behind
        except OSError:
            pass
        with _STORE_LOCK:
            try:
                deleted = bool(jobs.get("deleted:" + job_id))
            except Exception:
                deleted = False
            if deleted:
                try:
                    jobs.pop("cancel:" + job_id, None)
                except Exception:
                    pass
                return  # the console deleted this job: never resurrect it
            cancelled = isinstance(e, _JobCancelled)
            try:
                _write_record(jobs, job_id, {
                    "stage": "cancelled" if cancelled else "error",
                    "elapsed": round(time.time() - t0, 1),
                    "message": "cancelled" if cancelled else f"{type(e).__name__}: {e}"[:500],
                    **base, "size": 0, "updated_at": round(time.time())})
            except Exception:
                pass
        _maybe_callback_job(job_id)
        raise


@app.cls(image=image, gpu="L40S", timeout=4 * 3600, startup_timeout=900,
         volumes={"/results": results, "/kernel": kernels},
         cpu=2.0, scaledown_window=10, enable_memory_snapshot=True,
         experimental_options={"enable_gpu_snapshot": "true"},  # alpha: captures CUDA state (modal stringifies values)
         max_containers=1)  # caps each GPU config; the web endpoint is the only door
class Enhance:
    """One enhancer per warm container; weights load once in @modal.enter.

    The model is built on the GPU inside snap=True, so the snapshot captures
    imports, weight loading and the CUDA context. One enhancer serves all
    precisions: `amp` only changes __call__.
    """

    @modal.enter(snap=True)
    def load(self):
        from server_cuda import CudaEnhancer
        self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        # pad_mode 3: exact padding of both scans to the patched warp kernel's
        # 512-slot chunks (freq 481->512, time 1501->1536). Measured on L40S:
        # 2.00 s vs 2.31 s per 30 s window with the stock wheel kernel (1.73 vs
        # 2.03 s in an earlier run), SI-SDR 44.4 dB vs the fp32 reference
        # (stock bf16: 44.2-44.3 dB). The patched extension is mounted at
        # /kernel/ship; if it is missing or the GPU is not sm_89, CudaEnhancer
        # falls back to the stock kernel and pad_mode 1.
        # The fused LayerNorm+residual extension (also /kernel/ship) keeps the
        # fp32 residual stream and fuses the fp32 elementwise passes: 1.54 s
        # per 30 s window on top of the patched kernel (1.31x), SI-SDR 44.3 dB
        # vs fp32; it also carries the mega-fused mamba_pre kernel (in_proj +
        # causal_conv1d + silu + x_proj) and falls back to the stock torch path
        # when missing. The patched scan extension carries fwd_dt (fused
        # dt_proj + B/C into the scan kernel).
        # The fused conv-stack extension (also /kernel/ship) fuses the encoder/
        # decoder InstanceNorm2d + PReLU + DenseBlock concat passes and the
        # decoder final 1x1 convs: 1.100 -> 0.915 s per 30 s window (1.20x),
        # SI-SDR 44.72 dB vs fp32; it also falls back to the stock torch path.
        # The padding is exact in the math: each scan branch is padded on its
        # causal-neutral side (trailing zeros for the forward scan; trailing
        # zeros after the flip for the backward scan, so conv1d's bias cannot
        # leak state into the real positions); the fp reassociation is
        # inaudible (PESQ 4.64 vs unpadded).
        # warm up so the snapshot captures the CUDA context and compiled kernels
        import numpy as np
        self.enh(np.zeros(48000, np.float32), 48000)

    def _enh(self, amp: str):
        # one input per container by default (no @modal.concurrent), so setting
        # the precision on the shared enhancer is safe
        self.enh.amp = amp if amp in AMP_CHOICES else "none"
        return self.enh

    @modal.method()
    def run_sync(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                 silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                 start: float = 0.0, end: float = 0.0, out_fmt: str = "flac") -> bytes:
        """Blocking variant for the CLI entrypoint."""
        return process_audio(self._enh(amp), audio, suffix, sr, window, hop,
                             silence_skip, mono=mono, start=start, end=end, out_fmt=out_fmt)

    @modal.method()
    def run_batch(self, items: list, sr: int, window: float, hop: float,
                  silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                  start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                  index_offset: int = 0, files_total: int = 0,
                  stream: bool = False):
        """Process many files in one container, streaming results back.

        `items` is a list of (name, suffix, audio bytes). Yields JSON progress
        events tagged with the file name and index, an additive
        {"stage": "done", ...} event per finished file, then that file's
        ("chunk", name, index, total, data) tuples. `index_offset` and
        `files_total` let a shard report its place in a larger batch; the
        defaults reproduce the unsharded behaviour. Model load, CUDA init and
        kernel JIT are paid once for the whole batch instead of once per file.
        """
        yield from _batch_events(self._enh, items, sr, window, hop,
                                 silence_skip=silence_skip, mono=mono, amp=amp,
                                 start=start, end=end, out_fmt=out_fmt,
                                 index_offset=index_offset, files_total=files_total,
                                 stream=stream)

    @modal.method()
    def run_stream(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                   silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                   start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                   stream: bool = False):
        """Yield JSON progress events, then the encoded file chunk by chunk as
        ("chunk", index, total, bytes) - bounded memory on both ends, since the
        result is written to disk in the container and streamed back from it.

        With `stream=True` the encoder runs while the GPU pass is still going
        and chunks are yielded as the output file grows (total=0 until the
        final done event carries the chunk count and the final header bytes).
        """
        import base64
        import queue
        import shutil
        import tempfile
        import threading
        import time

        workdir = tempfile.mkdtemp(prefix="reuse_stream_")
        ext = out_fmt if out_fmt in OUTPUT_FORMATS else "bin"
        out_path = os.path.join(workdir, f"out.{ext}")
        q: queue.Queue = queue.Queue()
        box: dict = {}
        cancel = threading.Event()
        t0 = time.time()

        def report(stage: str, **info):
            if cancel.is_set():
                raise RuntimeError("cancelled")  # client is gone: stop burning GPU
            q.put(json.dumps({"stage": stage, "elapsed": round(time.time() - t0, 1), **info}))

        def work():
            try:
                if stream:
                    box["res"] = process_audio_stream(
                        self._enh(amp), audio, suffix, sr, window, hop,
                        silence_skip, report, out_fmt, mono=mono,
                        start=start, end=end, out_path=out_path, cancel=cancel,
                        chunk_sink=lambda item: q.put(item))
                else:
                    process_audio(self._enh(amp), audio, suffix, sr, window, hop,
                                  silence_skip, report, out_fmt, mono=mono,
                                  start=start, end=end, out_path=out_path, cancel=cancel)
                    box["path"] = out_path
            except BaseException as e:  # noqa: BLE001 - must become an event, not a crash
                box["error"] = f"{type(e).__name__}: {e}"
                box["type"] = type(e).__name__
            finally:
                q.put(None)

        th = threading.Thread(target=work)
        th.start()
        try:
            yield from _drain(q, th, cancel, heartbeat=lambda quiet: json.dumps(
                {"stage": "waiting", "quiet_s": quiet, "elapsed": round(time.time() - t0, 1)}))
            if stream:
                res = box.get("res")
                size = int(res.get("size") or 0) if res else 0
                if "error" in box or not res or not size:
                    if "error" not in box:
                        box = {"error": "encoder returned no output", "type": "EncodeError"}
                    yield _error_event("", 0, 1, box, t0)
                    return
                done_ev = {
                    "stage": "done", "chunks": int(res["chunks"]), "size": size,
                    "restarted": bool(res.get("restarted")),
                    "header": base64.b64encode(res["header"]).decode(),
                    "elapsed": round(time.time() - t0, 1)}
                if res.get("gpu_pass_s") is not None:
                    done_ev["gpu_pass_s"] = round(float(res["gpu_pass_s"]), 1)
                yield json.dumps(done_ev)
                return
            path = box.get("path")
            size = os.path.getsize(path) if path and os.path.exists(path) else 0
            if "error" in box or not size:
                if "error" not in box:
                    box = {"error": "encoder returned no output", "type": "EncodeError"}
                yield _error_event("", 0, 1, box, t0)
                return
            for i, total, chunk in _file_chunks(path):
                yield ("chunk", i, total, chunk)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @modal.method()
    def run(self, job_id: str, audio: bytes, suffix: str, sr: int, window: float, hop: float,
            silence_skip: bool = True, out_fmt: str = "flac", mono: bool = False,
            amp: str = "bf16", start: float = 0.0, end: float = 0.0,
            callback_url: str = "") -> None:
        import torch

        dev_name = torch.cuda.get_device_name(0)
        gpu_name = "H100" if "H100" in dev_name else "L40S" if "L40S" in dev_name else dev_name
        _run_job(self._enh(amp), job_id, audio, suffix, sr, window, hop,
                 silence_skip=silence_skip, out_fmt=out_fmt, mono=mono, amp=amp,
                 start=start, end=end, callback_url=callback_url, gpu_name=gpu_name)

    @modal.method()
    def run_web_batch(self, batch_id: str) -> None:
        """Run a deployed-console batch from the /results volume (one container)."""
        _run_web_batch(self._enh, batch_id)


def _web_api(token: str | None = None, index_path: str | None = None):
    """The deployed console's HTTP API, kept separate so it can be tested without Modal.

    Every route except /health requires the console token (REUSE_WEB_TOKEN at
    deploy time, or the `token` argument in tests). The token may arrive as
    `Authorization: Bearer`, `X-Reuse-Token`, `?token=` or the `reuse_token`
    cookie; a valid `?token=` on the page sets the cookie and redirects to `/`
    so the browser UI works without putting the token in every request.
    """
    import asyncio
    import hashlib
    import hmac
    import shutil
    import time
    import uuid

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

    expected = (token if token is not None else _web_token()).strip()
    index_file = Path(index_path) if index_path else Path("/root/web/index.html")
    api = FastAPI(title="RE-USE")
    rpm, burst = _rate_limit_settings()
    limiter = _TokenBucket(rpm, burst) if rpm > 0 else None
    request_timeout = _request_timeout_s()

    def _root() -> Path:
        return Path(RESULTS_ROOT)

    def _token_ok(provided: str) -> bool:
        if not expected or not provided:
            return False
        # hash both sides so compare_digest runs in constant time regardless of length
        return hmac.compare_digest(hashlib.sha256(provided.encode()).digest(),
                                   hashlib.sha256(expected.encode()).digest())

    def _provided(request: Request) -> tuple[str, str]:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip(), "header"
        header = request.headers.get("x-reuse-token")
        if header:
            return header.strip(), "header"
        query = request.query_params.get("token")
        if query:
            return query.strip(), "query"
        cookie = request.cookies.get("reuse_token")
        if cookie:
            return cookie.strip(), "cookie"
        return "", ""

    @api.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if not expected:
            return JSONResponse({"detail": "web console disabled: REUSE_WEB_TOKEN is not set"},
                                status_code=503)
        origin = (request.headers.get("origin") or "").strip()
        cors_headers: dict[str, str] = {}
        if origin:
            allowed, cross_origin = _origin_allowed(origin, request)
            if not allowed:
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
            if cross_origin:
                cors_headers = {
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Credentials": "true",
                    "Vary": "Origin",
                    "Access-Control-Expose-Headers":
                        "Content-Disposition, Retry-After, X-RateLimit-Limit, X-RateLimit-Remaining",
                }
                if request.method == "OPTIONS":
                    return Response(status_code=204, headers={
                        **cors_headers,
                        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Reuse-Token",
                        "Access-Control-Max-Age": "600",
                    })
        if request.url.path == "/health":
            response = await call_next(request)
            for k, v in cors_headers.items():
                response.headers[k] = v
            return response
        provided, source = _provided(request)
        remaining = None
        if limiter is not None:
            if _token_ok(provided):
                key = "tok:" + hashlib.sha256(provided.encode()).hexdigest()[:16]
            else:
                key = "ip:" + _client_ip(request)
            allowed, remaining, retry_after = limiter.take(key)
            if not allowed:
                headers = {**cors_headers,
                           "Retry-After": str(max(1, int(retry_after + 0.999))),
                           "X-RateLimit-Limit": str(int(limiter.rpm)),
                           "X-RateLimit-Remaining": "0"}
                return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                    headers=headers)
        if not _token_ok(provided):
            return JSONResponse({"detail": "unauthorized"}, status_code=401,
                                headers={**cors_headers, "WWW-Authenticate": "Bearer"})
        if request.method == "GET" and request.url.path in ("/", "/index.html") and source == "query":
            response = RedirectResponse("/", status_code=303)
        else:
            try:
                if request_timeout > 0:
                    response = await asyncio.wait_for(call_next(request), timeout=request_timeout)
                else:
                    response = await call_next(request)
            except TimeoutError:
                return JSONResponse({"detail": "request timed out"}, status_code=504,
                                    headers=cors_headers)
        if source in ("query", "header"):
            secure = (request.url.scheme == "https"
                      or (request.headers.get("x-forwarded-proto") or "").lower() == "https")
            response.set_cookie("reuse_token", expected, max_age=30 * 24 * 3600, path="/",
                                httponly=True, samesite="lax", secure=secure)
        for k, v in cors_headers.items():
            response.headers[k] = v
        if limiter is not None and remaining is not None:
            response.headers["X-RateLimit-Limit"] = str(int(limiter.rpm))
            response.headers["X-RateLimit-Remaining"] = str(int(remaining))
        return response

    async def _read_body(request: Request, limit: int | None = None) -> bytes:
        limit = _max_file_bytes() if limit is None else limit
        cl = request.headers.get("content-length")
        try:
            declared = int(cl) if cl else None
        except ValueError:
            raise HTTPException(400, "bad Content-Length") from None
        if declared is not None and declared > limit:
            raise HTTPException(413, f"audio too large ({_mb_label(limit)} MB max)")
        try:
            return await _read_stream_limited(request.stream(), limit, _upload_timeout_s())
        except OverflowError:
            raise HTTPException(413, f"audio too large ({_mb_label(limit)} MB max)") from None
        except TimeoutError:
            raise HTTPException(408, "upload timed out") from None

    def _store_view() -> dict:
        with _STORE_LOCK:
            try:
                n_jobs = sum(1 for k, v in jobs.items()
                             if isinstance(v, dict) and not _is_meta_key(k))
            except Exception:
                n_jobs = 0
            try:
                n_batches = sum(1 for k, v in batches.items()
                                if isinstance(v, dict) and not _is_meta_key(k))
            except Exception:
                n_batches = 0
            return {"bytes": _store_bytes(), "max": _max_store_bytes(), "jobs": n_jobs,
                    "batches": n_batches}

    def _batch_view(rec: dict) -> dict:
        files = [{"name": f.get("name", ""), "size": f.get("size", 0),
                  "status": f.get("status", "pending"),
                  "progress": round(float(f.get("progress", 0.0)), 4),
                  "error": f.get("error", ""), "duration": f.get("duration", 0.0),
                  "out_size": f.get("out_size", 0), "fmt": f.get("fmt", "")}
                 for f in (rec.get("files") or [])]
        return {
            "stage": rec.get("stage", "unknown"), "index": rec.get("index", 0),
            "total": len(files), "files": files,
            "done": sum(1 for f in files if f["status"] == "done"),
            "failed": sum(1 for f in files if f["status"] == "error"),
            "audio": round(sum(float(f.get("duration") or 0.0) for f in files), 2),
            "elapsed": rec.get("elapsed", 0.0), "gpu": rec.get("gpu", "L40S"),
            "fmt": rec.get("fmt", "flac"), "message": rec.get("message", ""),
            "log": (rec.get("log") or [])[-12:],
        }

    def _ingest_view(rec: dict) -> dict:
        path = rec.get("path") or ""
        return {"stage": rec.get("stage", "unknown"),
                "progress": round(float(rec.get("progress", 0.0)), 4),
                "title": rec.get("title", ""),
                "duration": round(float(rec.get("duration", 0.0)), 2),
                "size": rec.get("size", 0), "error": rec.get("error", ""),
                "quality": rec.get("quality", "audio"),
                "backend": rec.get("backend", ""),
                "ext": Path(path).suffix.lower().lstrip(".") if path else ""}

    def _youtube_or_none():
        try:
            return _youtube_adapter()
        except Exception:
            return None

    @api.get("/health")
    def health():
        return {"ok": True, "service": "reuse-web", "auth_required": True}

    @api.get("/")
    def index():
        if not index_file.is_file():
            raise HTTPException(404, "web console not shipped in this install - use the CLI")
        return FileResponse(str(index_file))

    @api.get("/modal/status")
    def modal_status():
        return {"mode": "deployed", "connected": True, "state": "connected",
                "workspace": "deployed", "link": {"state": "idle", "url": "", "error": ""}}

    def _queue_job(data: bytes, suffix: str, sr: int, window: float, hop: float,
                   fmt: str, gpu: str, mono: bool, amp: str, start: float, end: float,
                   filename: str = "input.wav", callback_url: str = "", base_url: str = ""):
        _cleanup_expired()
        with _STORE_LOCK:
            if len(data) > _max_total_bytes():
                raise HTTPException(413, f"audio too large ({_mb_label(_max_total_bytes())} MB max)")
            if _store_bytes() + len(data) > _max_store_bytes():
                raise HTTPException(507, "server storage is full - clear results and retry")
            job_id = uuid.uuid4().hex[:16]
            now = time.time()
            # the deadline lets /jobs/{id} mark a job dead if its container vanishes
            jobs[job_id] = {"stage": "submitted", "elapsed": 0.0, "gpu": gpu,
                            "deadline": round(now + 4 * 3600 + 900),
                            "created": round(now), "updated_at": round(now),
                            "filename": filename, "fmt": fmt, "size": len(data),
                            "callback_url": callback_url, "base_url": base_url}
        try:
            Enhance.with_options(gpu=gpu)().run.spawn(
                job_id=job_id, audio=data, suffix=suffix, sr=sr, window=window, hop=hop,
                silence_skip=True, out_fmt=fmt, mono=mono, amp=amp, start=start, end=end,
                callback_url=callback_url)
        except Exception as e:
            with _STORE_LOCK:
                if not _is_deleted(jobs, job_id):
                    try:
                        cur = jobs.get(job_id)
                    except Exception:
                        cur = None
                    if cur is not None:
                        _write_record(jobs, job_id, {
                            "stage": "error", "message": f"{type(e).__name__}: {e}"[:300],
                            "gpu": gpu, "updated_at": round(time.time()),
                            "created": round(now), "filename": filename, "fmt": fmt,
                            "size": 0, "callback_url": callback_url,
                            "base_url": base_url})
            _maybe_callback_job(job_id)
            raise
        return {"job": job_id, "gpu": gpu}

    @api.post("/enhance")
    async def enhance(request: Request, sr: int = 48000, window: float = 0.0,
                      hop: float = 0.0, filename: str = "input.wav", fmt: str = "flac",
                      gpu: str = "L40S", mono: bool = False, amp: str = "bf16",
                      start: float = 0.0, end: float = 0.0):
        """Queue a job (raw audio bytes as the body); progress via /jobs/{id}."""
        try:
            callback_url = _validate_callback_url(
                request.query_params.get("callback_url") or request.query_params.get("callback"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        data = await _read_body(request)
        suffix = Path(filename).suffix.lower() or ".wav"
        gpu = gpu if gpu in ("L40S", "H100") else "L40S"
        amp = amp if amp in AMP_CHOICES else "none"
        base_url = _request_base_url(request)
        return await run_in_threadpool(_queue_job, data, suffix, sr, window, hop,
                                       fmt if fmt in OUTPUT_FORMATS else "flac",
                                       gpu, mono, amp, start, end,
                                       Path(filename).name or "input.wav",
                                       callback_url, base_url)

    @api.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        """Ask a running job to stop: run() checks this flag between stages."""
        with _STORE_LOCK:
            st = jobs.get(job_id)
            if not st or st.get("stage") in ("done", "error", "cancelled"):
                return {"cancelled": False}
            jobs["cancel:" + job_id] = {"updated_at": round(time.time())}
            if st.get("stage") == "submitted":
                # the container may never start: settle the record now instead
                # of leaving it "submitted" until the 4 h deadline
                upd = {**st, "stage": "cancelled", "finished": round(time.time()),
                       "message": "cancelled", "updated_at": round(time.time())}
                if not _is_deleted(jobs, job_id):
                    _write_record(jobs, job_id, upd)
        return {"cancelled": True}

    @api.get("/jobs/{job_id}")
    def job(job_id: str):
        with _STORE_LOCK:
            st = jobs.get(job_id)
        if not st:
            return {"stage": "unknown"}
        if st.get("stage") not in ("done", "error", "cancelled") and \
                time.time() > float(st.get("deadline") or "inf"):
            # the container died without reporting: say so instead of "running" forever
            st = {**st, "stage": "error", "finished": round(time.time()),
                  "message": "job expired - its container stopped without reporting (see the Modal app logs)"}
            with _STORE_LOCK:
                if not _is_deleted(jobs, job_id):
                    try:
                        cur = jobs.get(job_id)
                    except Exception:
                        cur = None
                    if (cur is not None and cur.get("stage") not in ("done", "error", "cancelled")
                            and time.time() > float(cur.get("deadline") or "inf")):
                        _write_record(jobs, job_id, {**st, "updated_at": round(time.time())})
                    elif cur is not None:
                        st = cur
        if st.get("stage") in ("done", "error", "cancelled"):
            _maybe_callback_job(job_id)
            with _STORE_LOCK:
                st = jobs.get(job_id) or st
        return st

    @api.get("/jobs/{job_id}/result")
    def result(job_id: str):
        st = jobs.get(job_id)
        if not st:
            raise HTTPException(404, "unknown job")
        if st.get("stage") != "done":
            raise HTTPException(409, "job not finished")
        _volume_reload()
        ext = st.get("fmt", "flac")
        path = _root() / f"{job_id}.{ext}"
        if not path.exists():
            raise HTTPException(404, "result missing")
        return FileResponse(str(path), media_type=_media_type(ext),
                            filename=f"enhanced-{job_id}.{ext}")

    def _delete_job(job_id: str) -> dict:
        with _STORE_LOCK:
            st = jobs.get(job_id)
            if not st:
                return {"deleted": False}
            live = st.get("stage") not in TERMINAL
            now = round(time.time())
            if live:
                jobs["cancel:" + job_id] = {"updated_at": now}
            jobs["deleted:" + job_id] = {"updated_at": now}
            jobs.pop(job_id, None)
        ext = st.get("fmt", "flac")
        try:
            _volume_reload()
            if JOB_ID_RE.fullmatch(job_id):
                p = _root() / f"{job_id}.{ext}"
                if p.is_file():
                    p.unlink()
                    _volume_commit()
        except Exception:
            pass
        return {"deleted": True}

    @api.delete("/jobs/{job_id}")
    def delete_job(job_id: str):
        return _delete_job(job_id)

    # ------------------------------------------------------------ batch API
    @api.post("/batch")
    def create_batch(request: Request):
        _cleanup_expired()
        names = [n for n in request.query_params.getlist("filename") if n.strip()]
        if not names:
            raise HTTPException(400, "a batch needs at least one filename")
        max_files = _max_batch_files()
        if len(names) > max_files:
            raise HTTPException(400, f"at most {max_files} files per batch")
        q = request.query_params
        try:
            callback_url = _validate_callback_url(
                q.get("callback_url") or q.get("callback"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

        def _num(key, default, cast):
            try:
                return cast(q.get(key)) if q.get(key) not in (None, "") else default
            except (TypeError, ValueError):
                return default

        fmt = q.get("fmt") if q.get("fmt") in OUTPUT_FORMATS else "flac"
        gpu = q.get("gpu") if q.get("gpu") in ("L40S", "H100") else "L40S"
        amp = q.get("amp") if q.get("amp") in AMP_CHOICES else "bf16"
        params = {
            "sr": _num("sr", 48000, int),
            "window": _num("window", 0.0, float),
            "hop": _num("hop", 0.0, float),
            "amp": amp,
            "mono": str(q.get("mono") or "").lower() in ("1", "true", "yes", "on"),
            "start": _num("start", 0.0, float),
            "end": _num("end", 0.0, float),
            "gpu": gpu,
            "fmt": fmt,
        }
        batch_id = uuid.uuid4().hex[:12]
        rec = {
            "stage": "collecting", "params": params, "fmt": fmt, "gpu": gpu,
            "created": time.time(), "started": None, "elapsed": 0.0, "index": 0,
            "message": "", "log": [], "deadline": None,
            "callback_url": callback_url, "base_url": _request_base_url(request),
            "files": [{"name": Path(n).name or f"file{i + 1}",
                       "suffix": Path(n).suffix.lower() or ".wav",
                       "size": 0, "status": "pending", "progress": 0.0, "error": "",
                       "duration": 0.0, "out_size": 0, "fmt": fmt, "uploaded": False}
                      for i, n in enumerate(names)],
        }
        with _STORE_LOCK:
            _write_record(batches, batch_id, rec)
        return {"batch": batch_id, "total": len(names), "gpu": gpu}

    def _finish_upload(batch_id: str, index: int, data: bytes):
        with _STORE_LOCK:
            if _is_deleted(batches, batch_id):
                raise HTTPException(404, "no such batch")
            try:
                rec = batches.get(batch_id)
            except Exception:
                rec = None
            if not isinstance(rec, dict) or not rec:
                raise HTTPException(404, "no such batch")
            if rec.get("stage") != "collecting":
                raise HTTPException(409, "batch already started")
            files = rec.get("files") or []
            if not 0 <= index < len(files):
                raise HTTPException(400, "index out of range")
            entry = files[index]
            if entry.get("uploaded") or entry.get("uploading"):
                raise HTTPException(409, "file already uploaded")
            if not data:
                raise HTTPException(400, "empty upload")
            total_cap = _max_total_bytes()
            batch_bytes = sum(int(f.get("size") or 0) for f in files)
            if batch_bytes + len(data) > total_cap:
                raise HTTPException(413, f"batch upload too large ({_mb_label(total_cap)} MB max)")
            if _store_bytes() + len(data) > _max_store_bytes():
                raise HTTPException(507, "server storage is full - clear results and retry")
            # Reserve the slot and its bytes before writing outside the lock.
            entry.update(uploading=True, size=len(data))
            rec["files"] = files
            if not _write_record(batches, batch_id, rec):
                raise HTTPException(404, "no such batch")
        suffix = entry.get("suffix") or ".wav"
        dest = _root() / "batches" / batch_id / "in" / f"{index + 1:04d}{suffix}"
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            duration = _probe_duration_file(dest)
            if duration <= 0:
                duration = max(len(data) / 12000.0, 2.0)
        except Exception:
            with _STORE_LOCK:
                if not _is_deleted(batches, batch_id):
                    try:
                        cur = batches.get(batch_id)
                    except Exception:
                        cur = None
                    if isinstance(cur, dict) and 0 <= index < len(cur.get("files") or []):
                        f = cur["files"][index]
                        if f.get("uploading"):
                            f.pop("uploading", None)
                            f["size"] = 0
                            _write_record(batches, batch_id, cur)
            try:
                dest.unlink()
            except OSError:
                pass
            raise
        with _STORE_LOCK:
            if _is_deleted(batches, batch_id):
                shutil.rmtree(_root() / "batches" / batch_id, ignore_errors=True)
                raise HTTPException(404, "no such batch")
            try:
                cur = batches.get(batch_id)
            except Exception:
                cur = None
            if not isinstance(cur, dict) or not 0 <= index < len(cur.get("files") or []):
                # the batch was deleted mid-upload: clean up, never resurrect it
                shutil.rmtree(_root() / "batches" / batch_id, ignore_errors=True)
                raise HTTPException(404, "no such batch")
            entry = cur["files"][index]
            entry.pop("uploading", None)
            entry.update(size=len(data), uploaded=True, duration=round(duration, 2))
            if not _write_record(batches, batch_id, cur):
                shutil.rmtree(_root() / "batches" / batch_id, ignore_errors=True)
                raise HTTPException(404, "no such batch")
        try:
            _volume_commit()
        except Exception:
            pass
        return {"ok": True, "index": index, "received": len(data),
                "duration": round(duration, 2)}

    @api.post("/batch/{batch_id}/upload")
    async def upload_batch_file(batch_id: str, request: Request, index: int):
        data = await _read_body(request)
        return await run_in_threadpool(_finish_upload, batch_id, index, data)

    def _finish_ingest(batch_id: str, index: int, ingest_id: str):
        with _STORE_LOCK:
            if _is_deleted(batches, batch_id):
                raise HTTPException(404, "no such batch")
            try:
                rec = batches.get(batch_id)
            except Exception:
                rec = None
            if not isinstance(rec, dict) or not rec:
                raise HTTPException(404, "no such batch")
            if rec.get("stage") != "collecting":
                raise HTTPException(409, "batch already started")
            files = rec.get("files") or []
            if not 0 <= index < len(files):
                raise HTTPException(400, "index out of range")
            if files[index].get("uploaded") or files[index].get("uploading"):
                raise HTTPException(409, "file already uploaded")
            if _is_deleted(ingests, ingest_id):
                raise HTTPException(404, "that download is gone - fetch it again")
            try:
                ing = ingests.get(ingest_id)
            except Exception:
                ing = None
            if not isinstance(ing, dict) or not ing:
                raise HTTPException(404, "that download is gone - fetch it again")
            if ing.get("stage") != "done" or not ing.get("path"):
                raise HTTPException(409, "that download is not finished yet")
            src = Path(ing["path"])
            _volume_reload()
            if not src.is_file():
                raise HTTPException(404, "that download is gone - fetch it again")
            try:
                size = src.stat().st_size
            except OSError:
                raise HTTPException(404, "that download is gone - fetch it again") from None
            if size <= 0:
                raise HTTPException(409, "that download is empty")
            total_cap = _max_total_bytes()
            batch_bytes = sum(int(f.get("size") or 0) for f in files)
            if batch_bytes + size > total_cap:
                raise HTTPException(413, f"batch upload too large ({_mb_label(total_cap)} MB max)")
            # the ingest's bytes are already counted in _store_bytes; moving them
            # into the batch keeps the total the same
            store_after = _store_bytes() - int(ing.get("size") or 0) + size
            if store_after > _max_store_bytes():
                raise HTTPException(507, "server storage is full - clear results and retry")
            suffix = src.suffix.lower() or ".wav"
            dest = _root() / "batches" / batch_id / "in" / f"{index + 1:04d}{suffix}"
            files[index].update(uploading=True, size=size, suffix=suffix)
            rec["files"] = files
            if not _write_record(batches, batch_id, rec):
                raise HTTPException(404, "no such batch")
            ing["stage"] = "claiming"
            if not _write_record(ingests, ingest_id, ing):
                files[index].pop("uploading", None)
                files[index]["size"] = 0
                _write_record(batches, batch_id, rec)
                raise HTTPException(404, "that download is gone - fetch it again")
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            moved_size = dest.stat().st_size
        except Exception as e:
            with _STORE_LOCK:
                if not _is_deleted(batches, batch_id):
                    try:
                        cur = batches.get(batch_id)
                    except Exception:
                        cur = None
                    if isinstance(cur, dict) and 0 <= index < len(cur.get("files") or []):
                        f = cur["files"][index]
                        if f.get("uploading"):
                            f.pop("uploading", None)
                            f["size"] = 0
                            _write_record(batches, batch_id, cur)
                if not _is_deleted(ingests, ingest_id):
                    try:
                        cur_ing = ingests.get(ingest_id)
                    except Exception:
                        cur_ing = None
                    if isinstance(cur_ing, dict) and cur_ing.get("stage") == "claiming":
                        cur_ing["stage"] = "done"
                        _write_record(ingests, ingest_id, cur_ing)
            if dest.exists() and not src.exists():
                try:
                    shutil.move(str(dest), str(src))
                except OSError:
                    pass
            raise HTTPException(409, f"could not stage that download: {e}"[:300]) from None
        duration = float(ing.get("duration") or 0.0)
        with _STORE_LOCK:
            batch_gone = _is_deleted(batches, batch_id)
            cur = None
            if not batch_gone:
                try:
                    cur = batches.get(batch_id)
                except Exception:
                    cur = None
                batch_gone = (not isinstance(cur, dict)
                              or not 0 <= index < len(cur.get("files") or []))
            if batch_gone:
                # the batch was deleted mid-move: restore the download, never resurrect it
                if dest.exists() and not src.exists():
                    try:
                        shutil.move(str(dest), str(src))
                    except OSError:
                        pass
                shutil.rmtree(_root() / "batches" / batch_id, ignore_errors=True)
                if not _is_deleted(ingests, ingest_id):
                    try:
                        cur_ing = ingests.get(ingest_id)
                    except Exception:
                        cur_ing = None
                    if isinstance(cur_ing, dict) and cur_ing.get("stage") == "claiming":
                        cur_ing["stage"] = "done"
                        _write_record(ingests, ingest_id, cur_ing)
                raise HTTPException(404, "no such batch")
            entry = cur["files"][index]
            entry.pop("uploading", None)
            entry.update(size=moved_size, suffix=suffix, uploaded=True,
                         duration=round(duration, 2))
            if not _write_record(batches, batch_id, cur):
                if dest.exists() and not src.exists():
                    try:
                        shutil.move(str(dest), str(src))
                    except OSError:
                        pass
                shutil.rmtree(_root() / "batches" / batch_id, ignore_errors=True)
                if not _is_deleted(ingests, ingest_id):
                    try:
                        cur_ing = ingests.get(ingest_id)
                    except Exception:
                        cur_ing = None
                    if isinstance(cur_ing, dict) and cur_ing.get("stage") == "claiming":
                        cur_ing["stage"] = "done"
                        _write_record(ingests, ingest_id, cur_ing)
                raise HTTPException(404, "no such batch")
            _tombstone(ingests, ingest_id)
            ingests.pop(ingest_id, None)
        shutil.rmtree(_root() / "yt" / ingest_id, ignore_errors=True)
        try:
            _volume_commit()
        except Exception:
            pass
        return {"ok": True, "index": index, "size": moved_size,
                "duration": round(duration, 2)}

    @api.post("/batch/{batch_id}/ingest")
    async def ingest_batch_file(batch_id: str, request: Request, index: int):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "invalid JSON") from None
        ingest_id = str((body or {}).get("ingest") or "") if isinstance(body, dict) else ""
        return await run_in_threadpool(_finish_ingest, batch_id, index, ingest_id)

    @api.post("/batch/{batch_id}/start")
    def start_batch(batch_id: str):
        with _STORE_LOCK:
            if _is_deleted(batches, batch_id):
                raise HTTPException(404, "no such batch")
            try:
                rec = batches.get(batch_id)
            except Exception:
                rec = None
            if not isinstance(rec, dict) or not rec:
                raise HTTPException(404, "no such batch")
            if rec.get("stage") != "collecting":
                raise HTTPException(409, "batch already started")
            files = rec.get("files") or []
            missing = [i for i, f in enumerate(files) if not f.get("uploaded")]
            if missing:
                raise HTTPException(409, f"{len(missing)} file(s) still uploading")
            gpu = rec.get("gpu") if rec.get("gpu") in ("L40S", "H100") else "L40S"
            durations = [float(f.get("duration") or 0.0) for f in files]
            est = sum(max(0.0, d) for d in durations) * 0.6 + 60.0
            deadline = time.time() + min(4 * 3600, max(1800, 3 * est + 900))
            rec.update(stage="queued", started=time.time(), elapsed=0.0, deadline=deadline)
            if not _write_record(batches, batch_id, rec):
                raise HTTPException(404, "no such batch")
        try:
            Enhance.with_options(gpu=gpu)().run_web_batch.spawn(batch_id=batch_id)
        except Exception as e:
            with _STORE_LOCK:
                if not _is_deleted(batches, batch_id):
                    try:
                        cur = batches.get(batch_id)
                    except Exception:
                        cur = None
                    if isinstance(cur, dict):
                        cur.update(stage="error", message=f"{type(e).__name__}: {e}"[:300],
                                   finished=time.time())
                        _write_record(batches, batch_id, cur)
            _maybe_callback_batch(batch_id)
            raise HTTPException(500, f"could not start the batch: {e}"[:300]) from None
        return {"batch": batch_id, "stage": "queued", "gpu": gpu}

    @api.get("/batch/{batch_id}")
    def get_batch(batch_id: str):
        with _STORE_LOCK:
            try:
                rec = batches.get(batch_id)
            except Exception:
                rec = None
        if not rec:
            return JSONResponse({"stage": "unknown", "detail": "no such batch"}, status_code=404)
        if rec.get("stage") not in TERMINAL and rec.get("deadline") and \
                time.time() > float(rec["deadline"]):
            msg = "batch expired - its container stopped without reporting"
            rec = {**rec, "stage": "error", "message": msg, "finished": time.time()}
            for f in rec.get("files") or []:
                if f.get("status") in ("pending", "running"):
                    f["status"] = "error"
                    f["error"] = f.get("error") or msg
            with _STORE_LOCK:
                if not _is_deleted(batches, batch_id):
                    try:
                        cur = batches.get(batch_id)
                    except Exception:
                        cur = None
                    if (cur is not None and cur.get("stage") not in TERMINAL
                            and cur.get("deadline")
                            and time.time() > float(cur["deadline"])):
                        _write_record(batches, batch_id, rec)
                    elif cur is not None:
                        rec = cur
        if rec.get("stage") in ("done", "error", "cancelled"):
            _maybe_callback_batch(batch_id)
            with _STORE_LOCK:
                rec = batches.get(batch_id) or rec
        return _batch_view(rec)

    @api.get("/batch/{batch_id}/file/{index}/result")
    def batch_result(batch_id: str, index: int):
        rec = batches.get(batch_id)
        if not rec:
            raise HTTPException(404, "no such batch")
        files = rec.get("files") or []
        if not 0 <= index < len(files):
            raise HTTPException(404, "no such file")
        entry = files[index]
        if entry.get("status") != "done":
            raise HTTPException(409, "file not finished")
        fmt = entry.get("fmt") or rec.get("fmt") or "flac"
        _volume_reload()
        path = _root() / "batches" / batch_id / "out" / f"{index + 1:04d}.{fmt}"
        if not path.is_file():
            raise HTTPException(404, "result missing")
        return FileResponse(str(path), media_type=_media_type(fmt),
                            filename=f"enhanced-{index + 1:04d}.{fmt}")

    @api.get("/batch/{batch_id}/file/{index}/source")
    def batch_source(batch_id: str, index: int):
        rec = batches.get(batch_id)
        if not rec:
            raise HTTPException(404, "no such batch")
        files = rec.get("files") or []
        if not 0 <= index < len(files):
            raise HTTPException(404, "no such file")
        suffix = files[index].get("suffix") or ".wav"
        _volume_reload()
        path = _root() / "batches" / batch_id / "in" / f"{index + 1:04d}{suffix}"
        if not path.is_file():
            raise HTTPException(404, "source is gone")
        return FileResponse(str(path), media_type=_media_type(suffix))

    @api.post("/batch/{batch_id}/cancel")
    def cancel_batch(batch_id: str):
        with _STORE_LOCK:
            if _is_deleted(batches, batch_id):
                raise HTTPException(404, "no such batch")
            try:
                rec = batches.get(batch_id)
            except Exception:
                rec = None
            if not isinstance(rec, dict) or not rec:
                raise HTTPException(404, "no such batch")
            if rec.get("stage") in TERMINAL:
                return {"cancelled": False}
            if rec.get("stage") in ("collecting", "queued"):
                rec = {**rec, "stage": "cancelled", "finished": time.time()}
                for f in rec.get("files") or []:
                    if f.get("status") in ("pending", "running"):
                        f["status"] = "cancelled"
                        f["error"] = ""
                if not _write_record(batches, batch_id, rec):
                    raise HTTPException(404, "no such batch")
                batches["cancel:" + batch_id] = {"updated_at": round(time.time())}
                settled = True
            else:
                batches["cancel:" + batch_id] = {"updated_at": round(time.time())}
                settled = False
        if settled:
            _maybe_callback_batch(batch_id)
        return {"cancelled": True}

    def _delete_batch(batch_id: str) -> dict:
        with _STORE_LOCK:
            rec = batches.get(batch_id)
            if rec is None:
                return {"deleted": False}
            now = round(time.time())
            if rec.get("stage") not in TERMINAL:
                batches["cancel:" + batch_id] = {"updated_at": now}
            batches["deleted:" + batch_id] = {"updated_at": now}
            batches.pop(batch_id, None)
        try:
            _volume_reload()
            target = _batch_dir(batch_id)
            if target is not None:
                shutil.rmtree(target, ignore_errors=True)
                _volume_commit()
        except Exception:
            pass
        return {"deleted": True}

    @api.delete("/batch/{batch_id}")
    def delete_batch(batch_id: str):
        return _delete_batch(batch_id)

    @api.get("/store")
    def store():
        return _store_view()

    @api.post("/store/clear")
    def store_clear():
        freed = 0
        _cleanup_expired()
        try:
            _volume_reload()
        except Exception:
            pass
        now = round(time.time())
        with _STORE_LOCK:
            for k, v in list(jobs.items()):
                if not isinstance(v, dict) or _is_meta_key(k):
                    continue
                if v.get("stage") in TERMINAL:
                    freed += int(v.get("size") or 0)
                    jobs["deleted:" + str(k)] = {"updated_at": now}
                    jobs.pop(k, None)
                    ext = v.get("fmt", "flac")
                    try:
                        p = _root() / f"{k}.{ext}"
                        if p.is_file():
                            p.unlink()
                    except OSError:
                        pass
            for k, v in list(batches.items()):
                if not isinstance(v, dict) or _is_meta_key(k):
                    continue
                if v.get("stage") in TERMINAL:
                    freed += sum(int(f.get("size") or 0) + int(f.get("out_size") or 0)
                                 for f in (v.get("files") or []))
                    batches["deleted:" + str(k)] = {"updated_at": now}
                    batches.pop(k, None)
                    try:
                        target = _batch_dir(k)
                        if target is not None:
                            shutil.rmtree(target, ignore_errors=True)
                    except OSError:
                        pass
            for k, v in list(ingests.items()):
                if not isinstance(v, dict) or _is_meta_key(k):
                    continue
                if v.get("stage") in TERMINAL:
                    freed += int(v.get("size") or 0)
                    ingests["deleted:" + str(k)] = {"updated_at": now}
                    ingests.pop(k, None)
                    try:
                        target = _yt_dir(str(k))
                        if target is not None:
                            shutil.rmtree(target, ignore_errors=True)
                    except OSError:
                        pass
        try:
            _volume_commit()
        except Exception:
            pass
        return {"freed": freed, **_store_view()}

    # ------------------------------------------------------ results library
    @api.get("/results")
    def results_library():
        """List past jobs and batches with sizes, status and download links."""
        _cleanup_expired()
        jobs_out = []
        with _STORE_LOCK:
            for k, v in jobs.items():
                if isinstance(v, dict) and not _is_meta_key(k):
                    jobs_out.append(_result_job_view(str(k), v))
            batches_out = []
            for k, v in batches.items():
                if isinstance(v, dict) and not _is_meta_key(k):
                    batches_out.append(_result_batch_view(str(k), v))
        jobs_out.sort(key=lambda x: x.get("created") or 0, reverse=True)
        batches_out.sort(key=lambda x: x.get("created") or 0, reverse=True)
        return {"jobs": jobs_out, "batches": batches_out,
                "ttl_hours": _result_ttl_hours(), "now": round(time.time())}

    @api.delete("/results/{result_id}")
    def delete_result(result_id: str):
        with _STORE_LOCK:
            is_job = result_id in jobs
            is_batch = result_id in batches
        if is_job:
            out = _delete_job(result_id)
            return {"deleted": bool(out.get("deleted")), "kind": "job"}
        if is_batch:
            out = _delete_batch(result_id)
            return {"deleted": bool(out.get("deleted")), "kind": "batch"}
        return {"deleted": False}

    # ---------------------------------------------------------- YouTube API
    @api.get("/youtube/status")
    def youtube_status():
        yt = _youtube_or_none()
        if yt is None:
            return {"available": False, "backend": "yt-dlp", "version": "",
                    "hint": "yt-dlp is not installed on the server", "mp4": True,
                    "download_available": False}
        ok = yt.available()
        backend = yt.effective_backend()
        return {"available": ok, "backend": backend,
                "version": yt.version() if ok else "",
                "hint": "" if ok else yt.INSTALL_HINT, "mp4": True,
                "download_available": ok or backend == "blood"}

    @api.post("/youtube/resolve")
    async def youtube_resolve(request: Request):
        yt = _youtube_or_none()
        if yt is None:
            raise HTTPException(503, "yt-dlp is not installed on the server")
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "invalid JSON") from None
        url = body.get("url") if isinstance(body, dict) else None
        if not isinstance(url, str) or not url.strip():
            raise HTTPException(400, "a YouTube url is required")
        if not yt.available():
            raise HTTPException(503, "yt-dlp is needed to list playlists and channels")
        try:
            link = yt.normalize(url)
            return await run_in_threadpool(yt.resolve, link)
        except yt.YouTubeError as e:
            return JSONResponse({"detail": str(e), "kind": e.kind}, status_code=400)
        except Exception as e:
            return JSONResponse({"detail": f"{type(e).__name__}: {e}"[:300]}, status_code=500)

    def _start_yt_download(link: str, quality: str, title: str):
        with _STORE_LOCK:
            if _store_bytes() >= _max_store_bytes():
                raise HTTPException(507, "server storage is full - clear results and retry")
            ingest_id = uuid.uuid4().hex[:12]
            _write_record(ingests, ingest_id, {
                "stage": "queued", "progress": 0.0, "url": link, "quality": quality,
                "title": title, "duration": 0.0, "size": 0, "path": "", "error": "",
                "created": time.time(), "finished": None,
            })
        try:
            yt_fetch.spawn(ingest_id=ingest_id, url=link, quality=quality, title=title)
        except Exception as e:
            with _STORE_LOCK:
                if not _is_deleted(ingests, ingest_id):
                    try:
                        cur = ingests.get(ingest_id)
                    except Exception:
                        cur = None
                    if isinstance(cur, dict):
                        cur.update(stage="error", error=f"{type(e).__name__}: {e}"[:300],
                                   finished=time.time())
                        _write_record(ingests, ingest_id, cur)
            raise HTTPException(500, f"could not start the download: {e}"[:300]) from None
        return {"ingest": ingest_id, "quality": quality}

    @api.post("/youtube/download")
    async def youtube_download(request: Request):
        yt = _youtube_or_none()
        if yt is None:
            raise HTTPException(503, "yt-dlp is not installed on the server")
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "invalid JSON") from None
        url = body.get("url") if isinstance(body, dict) else None
        if not isinstance(url, str) or not url.strip():
            raise HTTPException(400, "a YouTube url is required")
        if not yt.available() and yt.effective_backend() == "yt-dlp":
            raise HTTPException(503, "yt-dlp is not installed on the server")
        try:
            link = yt.normalize(url)
        except yt.YouTubeError as e:
            return JSONResponse({"detail": str(e), "kind": e.kind}, status_code=400)
        quality = body.get("quality") if body.get("quality") in ("audio", "video") else "audio"
        title = str(body.get("title") or "")[:200]
        return await run_in_threadpool(_start_yt_download, link, quality, title)

    @api.get("/youtube/download/{ingest_id}")
    def youtube_download_status(ingest_id: str):
        with _STORE_LOCK:
            try:
                rec = ingests.get(ingest_id)
            except Exception:
                rec = None
        if not rec:
            return JSONResponse({"stage": "unknown", "detail": "no such download"},
                                status_code=404)
        return _ingest_view(rec)

    @api.get("/youtube/download/{ingest_id}/source")
    def youtube_download_source(ingest_id: str):
        with _STORE_LOCK:
            try:
                rec = ingests.get(ingest_id)
            except Exception:
                rec = None
        if not rec:
            raise HTTPException(404, "no such download")
        if rec.get("stage") != "done" or not rec.get("path"):
            raise HTTPException(409, "download not finished")
        _volume_reload()
        path = Path(rec["path"])
        if not path.is_file():
            raise HTTPException(404, "download file missing")
        return FileResponse(str(path), media_type=_media_type(path.suffix))

    @api.delete("/youtube/download/{ingest_id}")
    def youtube_download_cancel(ingest_id: str):
        with _STORE_LOCK:
            try:
                rec = ingests.get(ingest_id)
            except Exception:
                rec = None
            if not rec:
                return {"cancelled": False}
            live = rec.get("stage") not in TERMINAL
            _tombstone(ingests, ingest_id)
            ingests.pop(ingest_id, None)
        try:
            _volume_reload()
            shutil.rmtree(_root() / "yt" / ingest_id, ignore_errors=True)
            _volume_commit()
        except Exception:
            pass
        return {"cancelled": live}

    return api


@app.function(image=web_image, timeout=600, volumes={"/results": results}, secrets=_web_secrets())
@modal.asgi_app()
def web():
    return _web_api()


@app.function(image=image, timeout=3600, volumes={"/results": results})
def yt_fetch(ingest_id: str, url: str, quality: str = "audio", title: str = "") -> None:
    """Server-side YouTube download for the deployed console (CPU only)."""
    _run_yt_fetch(ingest_id, url, quality, title)


@app.function(image=image, gpu="L40S", timeout=900)
def probe_triton() -> None:
    """Triton channel-blocked scan vs reference loop at the real shapes."""
    import sys
    import time

    import torch

    sys.path.insert(0, "/root")
    import triton_scan as ts

    torch.manual_seed(0)
    for (B, L, D, N) in [(2, 100, 256, 16), (481, 1500, 256, 16), (1500, 481, 256, 16)]:
        a = torch.rand(B, L, D, N, device="cuda", dtype=torch.float16) * 0.9 + 0.05
        b = torch.randn(B, L, D, N, device="cuda", dtype=torch.float16)
        C = torch.randn(B, L, N, device="cuda")
        err = float("nan")
        if B * L <= 100_000:
            ref = ts.loop_scan(a, b, C)
            out = ts.triton_scan(a, b, C)
            err = (out - ref).abs().max().item()
            del ref, out
        for _ in range(3):
            ts.triton_scan(a, b, C)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            ts.triton_scan(a, b, C)
        torch.cuda.synchronize()
        tt = (time.time() - t0) / 10 * 1000
        print(f"B={B} L={L} D={D}: triton {tt:.2f} ms  err vs loop {err:.2e}", flush=True)
        del a, b, C
        torch.cuda.empty_cache()


@app.function(image=image, gpu="L40S", timeout=900)
def probe_pad(repeats: int = 3) -> None:
    """Does exact padding to the kernel's chunk buckets help? 30 s window.

    Modes are interleaved and repeated: one run per mode is not evidence,
    since clocks and thermals drift by tens of percent between runs.
    """
    import statistics
    import time

    import numpy as np
    import torch

    from server_cuda import CudaEnhancer

    wav = (np.random.randn(48000 * 30) * 0.1).astype(np.float32)
    enhs = {m: CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=m) for m in (0, 1, 2)}
    for e in enhs.values():
        e(wav[:48000], 48000)
    torch.cuda.synchronize()
    times: dict[int, list[float]] = {m: [] for m in enhs}
    for _ in range(repeats):
        for m, e in enhs.items():
            torch.cuda.synchronize()
            t0 = time.time()
            e(wav, 48000)
            torch.cuda.synchronize()
            times[m].append(time.time() - t0)
    for m, ts in times.items():
        print(f"pad_mode={m}: median {statistics.median(ts):.2f}s  runs {[round(t, 2) for t in ts]}",
              flush=True)


@app.local_entrypoint()
def parity(input: str = ""):
    """Feed verify_parity: a 5 s 16 kHz chunk (from `input`, or synthetic)."""
    import numpy as np
    if input:
        import subprocess
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", input, "-t", "5",
                              "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype=np.float32)[:80000]
    else:
        x = (np.random.randn(80000) * 0.05).astype(np.float32)
    verify_parity.remote(x.tobytes(), 16000)


@app.local_entrypoint()
def main(
    input: str,
    output: str,
    sr: int = 48000,
    window: float = 0.0,
    hop: float = 0.0,
    gpu: str = "L40S",
    silence_skip: bool = True,
    mono: bool = False,
    amp: str = "bf16",
    start: float = 0.0,
    end: float = 0.0,
    quiet: bool = False,
):
    import subprocess
    import tempfile
    import time

    t0 = time.time()
    src, dst = Path(input), Path(output)
    if not src.is_file():
        raise SystemExit(f"error: {src} not found")
    if not dst.parent.is_dir():
        raise SystemExit(f"error: output directory {dst.parent} does not exist")
    if gpu not in ("L40S", "H100"):
        raise SystemExit(f"error: unknown GPU {gpu!r} (L40S or H100)")
    if amp not in AMP_CHOICES:
        raise SystemExit(f"error: unknown amp {amp!r} ({', '.join(AMP_CHOICES)})")
    data = src.read_bytes()
    fn = Enhance.with_options(gpu=gpu)() if gpu != "L40S" else Enhance()
    flac = fn.run_sync.remote(audio=data, suffix=src.suffix.lower() or ".wav",
                             sr=sr, window=window, hop=hop,
                             silence_skip=silence_skip, mono=mono, amp=amp,
                             start=start, end=end)
    with tempfile.TemporaryDirectory(prefix="reuse_local_") as d:
        tmp = Path(d) / "enhanced.flac"
        tmp.write_bytes(flac)
        try:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), str(dst)], check=True)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"error: ffmpeg could not write {dst}: {e}") from None
    dt = time.time() - t0
    if not quiet:
        print(f"done in {dt:.1f}s on {gpu} -> {output}")


@app.function(image=image, gpu="L40S", timeout=900)
def verify_parity(raw: bytes, sr: int = 16000) -> None:
    """Fast fused mamba_ssm kernel vs its official reference scan.

    Same weights, same GPU, same input: the module's fast path (what we ship)
    against `use_fast_path=False` (selective_scan_ref, the ground-truth math).
    Prints SI-SDR for the magnitude output and the waveform.
    """
    import numpy as np
    import torch

    from reuse_core.stft import mag_phase_istft_np, mag_phase_stft, mag_phase_stft_np
    from server_cuda import CudaEnhancer

    x = np.frombuffer(raw, dtype=np.float32)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="none")

    def run(fast: bool):
        for blk in enh.model.TSMamba:
            for mb in (blk.time_mamba, blk.freq_mamba):
                mb.forward_blocks.use_fast_path = fast
                mb.backward_blocks.use_fast_path = fast
        with torch.no_grad():
            t = torch.tensor(x[None, :], device="cuda")
            mag, pha = mag_phase_stft(t, sr)
            amp, ph, _ = enh.model(mag, pha)
        return amp[0].float().cpu().numpy(), ph[0].float().cpu().numpy()

    amp_r, ph_r = run(False)   # reference scan
    amp_f, ph_f = run(True)    # fused kernel (shipped path)

    def si_sdr(a, r):
        a, r = np.asarray(a, np.float64).ravel(), np.asarray(r, np.float64).ravel()
        al = np.dot(a, r) / max(np.dot(r, r), 1e-12)
        e = a - al * r
        return 10 * np.log10(max(np.sum((al * r) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12))

    print(f"magnitude SI-SDR (fast vs reference): {si_sdr(amp_f, amp_r):.2f} dB", flush=True)
    w_f = mag_phase_istft_np(amp_f, ph_f, sr, length=len(x))
    w_r = mag_phase_istft_np(amp_r, ph_r, sr, length=len(x))
    print(f"waveform SI-SDR (fast vs reference): {si_sdr(w_f, w_r):.2f} dB", flush=True)


@app.function(image=image, gpu="L40S", timeout=900)
def probe_stages() -> None:
    """Where does one 30 s @ 48 kHz window spend its time?"""
    import time

    import numpy as np
    import torch

    from server_cuda import CudaEnhancer
    from reuse_core.stft import mag_phase_istft, mag_phase_stft

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16")
    m = enh.model
    t = torch.randn(1, 48000 * 30, device="cuda") * 0.1

    def sync():
        torch.cuda.synchronize()

    def tm(fn, n=3):
        r = fn()
        sync()
        t0 = time.time()
        for _ in range(n):
            r = fn()
        sync()
        return (time.time() - t0) / n

    from contextlib import nullcontext
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.no_grad(), ac():
        t_stft = tm(lambda: mag_phase_stft(t, 48000))
        mag, pha = mag_phase_stft(t, 48000)
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda")], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device="cuda")], dim=-2)
        t_enc = tm(lambda: m.dense_encoder(x))
        xe = m.dense_encoder(x)
        t_blk1 = tm(lambda: m.TSMamba[0](xe))
        t_blocks = tm(lambda: [blk(xe) for blk in m.TSMamba], n=1)
        def dec():
            mo = m.mask_decoder(xe).squeeze(1)[:, :F, :T]
            po = m.phase_decoder(xe).squeeze(1)[:, :F, :T]
            return mo, po

        t_dec = tm(dec)
        amp, ph = dec()
    with torch.no_grad():
        t_istft = tm(lambda: mag_phase_istft(amp.float(), ph.float(), 48000, length=t.shape[1]))
    with torch.no_grad():
        t_e2e = tm(lambda: enh((np.random.randn(48000 * 30) * 0.1).astype(np.float32), 48000), n=2)
    with torch.no_grad(), ac():
        blk = m.TSMamba[0]
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        t_time = tm(lambda: blk.time_mamba(xt))
        xf = xe.permute(0, 2, 1, 3).reshape(b * tt, ff, c)
        t_freq = tm(lambda: blk.freq_mamba(xf))
    print(f"end-to-end 30 s window: {t_e2e:.2f} s", flush=True)
    total = t_stft + t_enc + t_blocks + t_dec + t_istft
    print(f"stft(cpu->gpu) {t_stft*1000:7.0f} ms", flush=True)
    print(f"encoder       {t_enc*1000:7.0f} ms", flush=True)
    print(f"30 blocks     {t_blocks*1000:7.0f} ms  (one block {t_blk1*1000:.0f} ms; "
          f"time_mamba {t_time*1000:.0f} ms, freq_mamba {t_freq*1000:.0f} ms)", flush=True)
    print(f"decoders      {t_dec*1000:7.0f} ms", flush=True)
    print(f"istft(gpu->cpu){t_istft*1000:7.0f} ms", flush=True)
    print(f"total         {total*1000:7.0f} ms", flush=True)

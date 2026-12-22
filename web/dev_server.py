"""Local console server: serves web/index.html and runs the job API.

    python web/dev_server.py                 # real GPU jobs via your Modal account
    python web/dev_server.py --stub          # fake backend for UI work (free)
    python web/dev_server.py --passthrough enhanced.flac

By default POST /enhance shells out to `modal run` on this repo: real
enhancement through your own Modal account, no public web endpoint involved.
The page can link an account (GET /modal/status, POST /modal/login/start,
POST /modal/token); ffmpeg is used through the CLI.

With --stub the server implements the same contract
(POST /enhance -> {job}, GET /jobs/{id}, GET /jobs/{id}/result) with a fake
walker that echoes the input, so the telemetry log can be exercised without
spending GPU credits.

This is a single-user local tool: it binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import mimetypes
import re
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS: dict[str, dict] = {}
FILES: dict[str, bytes] = {}
PASSTHROUGH: Path | None = None
PROCS: dict[str, subprocess.Popen] = {}   # live `modal run` processes, for cancel
CANCELED: set[str] = set()
LOCK = threading.Lock()
MODAL_MODE = False  # --modal: run real GPU jobs through the linked account
LINK = {"proc": None, "url": "", "state": "idle", "error": ""}  # browser sign-in flow
MAX_BODY = 512 * 1048576
MAX_JOBS = 50
MAX_STORE = 1024 * 1048576  # keep at most 1 GiB of audio in memory


def _evict_locked() -> None:
    """Drop finished jobs (oldest first) until count and bytes are in budget."""
    total = sum(len(v) for v in FILES.values())
    for k in list(JOBS):
        if len(JOBS) <= MAX_JOBS and total <= MAX_STORE:
            break
        if (JOBS.get(k) or {}).get("stage") not in ("done", "error", "unknown"):
            continue  # never evict a live job
        total -= len(FILES.pop(k, b""))
        JOBS.pop(k, None)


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


def _walk_job(job_id: str, duration: float, fmt: str = "flac") -> None:
    """Fake but realistic stage progression.

    Timings mimic the real backend's shape (RTF ~0.5 for the current
    stereo/bf16 defaults at 48 kHz + ~2 s of overhead), so the receipt shows
    plausible numbers instead of invented ones. The audio itself is still the
    stub's passthrough - the receipt says so.
    """
    RTF, OVERHEAD = 0.5, 2.0

    def cancelled() -> bool:
        with LOCK:
            if job_id not in CANCELED:
                return False
            CANCELED.discard(job_id)
            JOBS[job_id] = {"stage": "error", "message": "cancelled",
                            "elapsed": round(OVERHEAD + RTF * duration, 1)}
        return True

    time.sleep(1)
    with LOCK:
        JOBS[job_id] = {"stage": "decoding", "elapsed": 0.4}
    time.sleep(1)
    total = 24
    for i in range(total + 1):
        time.sleep(0.06)
        if cancelled():
            return
        proc = duration * i / total
        with LOCK:
            JOBS[job_id] = {"stage": "enhancing", "windows_total": total, "windows_done": i,
                            "window": 30.0, "hop": 15.0, "duration": round(duration, 1),
                            "progress": round(i / total, 4),
                            "processed": round(proc, 1), "elapsed": round(OVERHEAD + RTF * proc, 1),
                            "gpu": "stub"}
    with LOCK:
        JOBS[job_id] = {"stage": "encoding", "elapsed": round(OVERHEAD + RTF * duration, 1), "gpu": "stub"}
    time.sleep(0.5)
    if cancelled():
        return
    with LOCK:
        st = dict(JOBS[job_id])
        st.update({"stage": "done", "elapsed": round(OVERHEAD + RTF * duration, 1),
                   "duration": round(duration, 1), "window": 30.0, "hop": 15.0,
                   "fmt": fmt, "gpu": "stub", "size": len(FILES.get(job_id, b""))})
        JOBS[job_id] = st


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


def _run_modal_job(job_id: str, payload: bytes, suffix: str, params: dict) -> None:
    """Enhance through `modal run` on this repo: real GPU, no public endpoint."""
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix="reuse_web_")
    t0 = time.time()
    gpu = params.get("gpu") if str(params.get("gpu")) in ("L40S", "H100") else "L40S"
    try:
        src = Path(d) / ("input" + (suffix or ".wav"))
        src.write_bytes(payload)
        fmt = params.get("fmt")
        fmt = fmt if fmt in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"
        dst = Path(d) / f"out.{fmt}"
        # the streaming CLI (not `modal run`): its progress bar carries the real
        # percentage and per-window state into the activity log
        cmd = _reuse_cmd("enhance", str(src), str(dst),
                         "--sr", str(int(params.get("sr") or 48000)),
                         "--window", str(float(params.get("window") or 0)),
                         "--hop", str(float(params.get("hop") or 0)),
                         "--amp", str(params.get("amp") or "bf16"),
                         "--start", str(float(params.get("start") or 0)),
                         "--end", str(float(params.get("end") or 0)),
                         "--gpu", gpu, "--progress")  # the console parses the bar
        if str(params.get("mono")).lower() == "true":
            cmd.append("--mono")
        with LOCK:
            JOBS[job_id] = {**JOBS[job_id], "stage": "running", "elapsed": 0.0, "gpu": gpu,
                            "log": ["$ " + " ".join(cmd[1:])]}
        proc = subprocess.Popen(cmd, cwd=str(ROOT.parent), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        with LOCK:
            PROCS[job_id] = proc
            cancelled = job_id in CANCELED
        if cancelled:  # asked to stop before the process was even registered
            proc.send_signal(signal.SIGINT)
        killer = threading.Timer(1800, proc.kill)  # never wedge a thread forever
        killer.start()
        try:
            log: list[str] = []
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
                log = (log + [line])[-300:]
                m = re.search(r"(\d{1,3}(?:\.\d)?)%", line) if ("█" in line or "░" in line) else None
                upd = {"log": log, "elapsed": round(time.time() - t0, 1)}
                if m:
                    upd["progress"] = min(100.0, float(m.group(1))) / 100
                with LOCK:
                    JOBS[job_id] = {**JOBS[job_id], "stage": "running", **upd}
            proc.wait()
        finally:
            killer.cancel()
        if proc.returncode != 0:
            raise RuntimeError("modal run failed: " + (" | ".join(log[-3:]) or f"exit {proc.returncode}"))
        data = dst.read_bytes()
        with LOCK:
            FILES[job_id] = data
        try:
            dur, out_sr, ch = _probe(dst)
        except Exception:
            dur, out_sr, ch = 0.0, 0, 0  # the result is good; the metadata is best effort
        window = float(params.get("window") or 0) or min(max(6.0, dur), 30.0)
        hop = float(params.get("hop") or 0) or window / 2
        with LOCK:
            JOBS[job_id] = {"stage": "done", "elapsed": round(time.time() - t0, 1), "gpu": gpu,
                            "duration": round(dur, 1), "window": round(window, 1), "hop": round(hop, 1),
                            "sample_rate": out_sr, "channels": ch,
                            "size": len(data), "fmt": fmt}
    except Exception as e:
        with LOCK:
            cancelled = job_id in CANCELED
            JOBS[job_id] = {"stage": "error", "elapsed": round(time.time() - t0, 1),
                            "message": "cancelled" if cancelled else f"{type(e).__name__}: {e}"[:300]}
    finally:
        with LOCK:
            PROCS.pop(job_id, None)
            CANCELED.discard(job_id)
        shutil.rmtree(d, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 600  # a stalled connection must not pin a handler thread forever

    def log_message(self, *a):
        pass

    def _allowed_origin(self) -> bool:
        """Only this console's own pages may drive it (CSRF / DNS rebinding).

        Browsers send Host always and Origin on cross-origin requests (and
        POSTs), so an attacker page or a rebound domain is refused even though
        the server listens on 127.0.0.1.
        """
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.split("]")[0] + "]" if host.startswith("[") else host.split(":")[0]
        if name not in ("127.0.0.1", "localhost", "[::1]"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            from urllib.parse import urlsplit
            u = urlsplit(origin)
            if u.scheme not in ("http", "https") or u.hostname not in ("127.0.0.1", "localhost", "::1"):
                return False
        return True

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_media(self, payload: bytes, ctype: str, head: bool = False) -> None:
        """Payload with single-range support (browsers' <audio> wants 206)."""
        n = len(payload)
        rng = self.headers.get("Range") or ""
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        start, end = 0, n - 1
        status = 200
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
        self.end_headers()
        if not head:
            self.wfile.write(payload[start:end + 1])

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
        if n < 0 or n > MAX_BODY:
            self.send_error(413 if n > MAX_BODY else 400, "bad Content-Length")
            return None
        chunks, left = [], n
        while left:
            chunk = self.rfile.read(left)
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        if left:  # the client half-closed: never hand a truncated job to the backend
            self.send_error(400, "short body")
            return None
        return b"".join(chunks)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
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
                                    head=self.command == "HEAD")
        if path == "/modal/status":
            return self._json(modal_status())
        if path.startswith("/jobs/"):
            parts = path.strip("/").split("/")
            if (len(parts) not in (2, 3) or not parts[1]
                    or (len(parts) == 3 and parts[2] != "result")):
                return self.send_error(404)
            job_id = parts[1]
            with LOCK:
                st = JOBS.get(job_id)
                payload = FILES.get(job_id, b"")
            if len(parts) == 3 and parts[2] == "result":
                if not st or st.get("stage") != "done":
                    return self._json({"detail": "job not finished"}, 409)
                ctype = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
                         "mp4": "video/mp4"}.get(st.get("fmt"), "audio/flac")
                if PASSTHROUGH and PASSTHROUGH.is_file():
                    try:
                        payload = PASSTHROUGH.read_bytes()
                        ctype = mimetypes.guess_type(PASSTHROUGH.name)[0] or ctype
                    except OSError:
                        pass
                return self._send_media(payload, ctype, head=self.command == "HEAD")
            return self._json(st or {"stage": "unknown"})
        self.send_error(404)

    def do_POST(self):
        from urllib.parse import parse_qs, urlparse
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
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
            try:
                tid, tsecret = body.get("token_id"), body.get("token_secret")
                if not (isinstance(tid, str) and isinstance(tsecret, str)):
                    raise RuntimeError("token id and secret must be strings")
                st = modal_login(tid, tsecret)
            except Exception as e:
                return self._json({"connected": False, "detail": str(e)[:300]}, 400)
            return self._json(st)
        if path.startswith("/jobs/") and path.endswith("/cancel"):
            job_id = path.strip("/").split("/")[1]
            with LOCK:
                proc = PROCS.get(job_id)
                st = JOBS.get(job_id) or {}
                live_job = bool(st) and st.get("stage") not in ("done", "error", "unknown")
                if live_job:
                    CANCELED.add(job_id)  # remembered: the job may not have spawned yet
                cancelled = live_job
            if proc is not None and proc.poll() is None:
                # SIGINT lets the CLI stop its Modal app cleanly; SIGKILL is the backstop
                proc.send_signal(signal.SIGINT)
                threading.Timer(10, lambda: proc.poll() is None and proc.kill()).start()
            return self._json({"cancelled": cancelled})
        if path != "/enhance":
            return self.send_error(404)
        q = parse_qs(urlparse(self.path).query)
        payload = self._body()
        if payload is None:
            return
        job_id = uuid.uuid4().hex[:12]
        with LOCK:
            _evict_locked()  # finished jobs first
            if sum(len(v) for v in FILES.values()) + len(payload) > MAX_STORE:
                return self._json({"detail": "server storage is full - finish or clear jobs"}, 507)
            FILES[job_id] = payload
            JOBS[job_id] = {"stage": "submitted", "elapsed": 0.0}
        if MODAL_MODE:
            params = {k: (q.get(k) or [None])[0] for k in
                      ("sr", "window", "hop", "amp", "mono", "start", "end", "gpu", "fmt")}
            suffix = Path((q.get("filename") or ["input.wav"])[0]).suffix or ".wav"
            threading.Thread(target=_run_modal_job,
                             args=(job_id, payload, suffix, params), daemon=True).start()
            return self._json({"job": job_id, "gpu": params.get("gpu") or "L40S"})
        duration = _probe_duration(payload)
        # the stub returns the input unchanged, so label it with the input's own type
        suffix = Path((q.get("filename") or ["input.wav"])[0]).suffix.lower().lstrip(".")
        fmt = suffix if suffix in ("wav", "flac", "mp3", "m4a", "mp4") else "wav"
        threading.Thread(target=_walk_job, args=(job_id, duration, fmt), daemon=True).start()
        self._json({"job": job_id, "gpu": "stub"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stub", action="store_true",
                    help="fake backend for UI work: no GPU, echoes the input")
    ap.add_argument("--modal", action="store_true",
                    help="(default) run real GPU jobs through the linked Modal account")
    ap.add_argument("--passthrough", type=str, default=None,
                    help="file returned by /jobs/{id}/result instead of echoing the input")
    args = ap.parse_args()
    MODAL_MODE = not args.stub  # the real backend is the default
    if args.passthrough:
        PASSTHROUGH = Path(args.passthrough)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port}  ({'modal' if MODAL_MODE else 'stub'} job API)")
    srv.serve_forever()

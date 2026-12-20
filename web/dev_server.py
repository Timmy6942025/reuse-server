"""Local UI preview: serves web/index.html and fakes or runs the job API.

    python web/dev_server.py                 # stub, no GPU, no account needed
    python web/dev_server.py --passthrough enhanced.flac
    python web/dev_server.py --modal         # real GPU jobs via your Modal account

The stub implements the same contract as modal_app.py's web endpoint
(POST /enhance -> {job}, GET /jobs/{id}, GET /jobs/{id}/result) and walks a
job through the real stage names so the telemetry log can be exercised
without spending GPU credits.

With --modal the page can link a Modal account (GET /modal/status,
POST /modal/token) and POST /enhance shells out to `modal run` on this repo:
real enhancement through your own account, no public web endpoint involved.
"""
from __future__ import annotations

import argparse
import json
import re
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
LOCK = threading.Lock()
MODAL_MODE = False  # --modal: run real GPU jobs through the linked account
LINK = {"proc": None, "url": "", "state": "idle", "error": ""}  # browser sign-in flow


def _probe_duration(payload: bytes) -> float:
    """Real duration of the uploaded file (ffprobe needs a seekable file), size fallback."""
    import tempfile

    try:
        with tempfile.NamedTemporaryFile(suffix=".bin") as f:
            f.write(payload)
            f.flush()
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", f.name],
                               capture_output=True, check=True)
        return max(float(r.stdout.strip()), 0.1)
    except Exception:
        return max(len(payload) / 12000.0, 2.0)


def _walk_job(job_id: str, duration: float) -> None:
    """Fake but realistic stage progression.

    Timings mimic the real backend's shape (RTF ~0.5 for the current
    stereo/fp32 defaults at 48 kHz + ~2 s of overhead), so the receipt shows
    plausible numbers instead of invented ones. The audio itself is still the
    stub's passthrough - the receipt says so.
    """
    RTF, OVERHEAD = 0.5, 2.0
    time.sleep(1)
    with LOCK:
        JOBS[job_id] = {"stage": "decoding", "elapsed": 0.4}
    time.sleep(1)
    total = 24
    for i in range(total + 1):
        time.sleep(0.06)
        proc = duration * i / total
        with LOCK:
            JOBS[job_id] = {"stage": "enhancing", "windows_total": total, "windows_done": i,
                            "window": 30.0, "hop": 15.0, "duration": round(duration, 1),
                            "processed": round(proc, 1), "elapsed": round(OVERHEAD + RTF * proc, 1),
                            "gpu": "stub"}
    with LOCK:
        JOBS[job_id] = {"stage": "encoding", "elapsed": round(OVERHEAD + RTF * duration, 1), "gpu": "stub"}
    time.sleep(0.5)
    with LOCK:
        st = dict(JOBS[job_id])
        st.update({"stage": "done", "elapsed": round(OVERHEAD + RTF * duration, 1),
                   "duration": round(duration, 1), "window": 30.0, "hop": 15.0,
                   "gpu": "stub", "size": len(FILES.get(job_id, b""))})
        JOBS[job_id] = st


def _modal_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run the Modal CLI from this interpreter (no PATH assumptions)."""
    return subprocess.run([sys.executable, "-m", "modal", *args],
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
        if LINK["proc"] is not None and LINK["proc"].poll() is None:
            return {"url": LINK["url"], "state": LINK["state"]}
        LINK.update(url="", state="starting", error="")
    proc = subprocess.Popen([sys.executable, "-m", "modal", "token", "new"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with LOCK:
        LINK["proc"] = proc

    def watch() -> None:
        for line in proc.stdout:
            m = re.search(r"https://modal\.com/\S+", line)
            if m:
                with LOCK:
                    LINK["url"] = m.group(0).rstrip(".,)")
                    LINK["state"] = "waiting"
        rc = proc.wait()
        with LOCK:
            LINK["state"] = "connected" if rc == 0 else "failed"
            if rc != 0:
                LINK["error"] = "sign-in was cancelled or timed out"

    threading.Thread(target=watch, daemon=True).start()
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
    r = _modal_cli("token", "set", "--token-id", token_id, "--token-secret", token_secret)
    if r.returncode != 0:
        # never echo the secret: only the CLI's own error text
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1][:300] if (r.stderr or r.stdout).strip() else "modal token set failed")
    return modal_status()


def _probe(path: Path) -> tuple[float, int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=sample_rate,channels:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    st = d["streams"][0]
    return float(d["format"]["duration"]), int(st["sample_rate"]), int(st["channels"])


def _run_modal_job(job_id: str, payload: bytes, suffix: str, params: dict) -> None:
    """Enhance through `modal run` on this repo: real GPU, no public endpoint."""
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix="reuse_web_")
    t0 = time.time()
    try:
        src = Path(d) / ("input" + (suffix or ".wav"))
        src.write_bytes(payload)
        fmt = "wav" if params.get("fmt") == "wav" else "flac"
        dst = Path(d) / f"out.{fmt}"
        cmd = [sys.executable, "-m", "modal", "run", str(ROOT.parent / "modal_app.py"),
               "--input", str(src), "--output", str(dst),
               "--sr", str(int(params.get("sr") or 48000)),
               "--window", str(float(params.get("window") or 0)),
               "--hop", str(float(params.get("hop") or 0)),
               "--amp", str(params.get("amp") or "bf16"),
               "--start", str(float(params.get("start") or 0)),
               "--end", str(float(params.get("end") or 0))]
        if str(params.get("gpu")) in ("L40S", "H100"):
            cmd += ["--gpu", str(params["gpu"])]
        if str(params.get("mono")).lower() == "true":
            cmd.append("--mono")
        with LOCK:
            JOBS[job_id] = {**JOBS[job_id], "stage": "running", "elapsed": 0.0, "gpu": "L40S"}
        proc = subprocess.Popen(cmd, cwd=str(ROOT.parent), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        tail: list[str] = []
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                tail = (tail + [line])[-4:]
            with LOCK:
                JOBS[job_id] = {**JOBS[job_id], "stage": "running",
                                "elapsed": round(time.time() - t0, 1), "tail": tail}
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("modal run failed: " + (" | ".join(tail[-3:]) or f"exit {proc.returncode}"))
        data = dst.read_bytes()
        FILES[job_id] = data
        dur, out_sr, ch = _probe(dst)
        window = float(params.get("window") or 0) or min(max(6.0, dur), 30.0)
        hop = float(params.get("hop") or 0) or window / 2
        with LOCK:
            JOBS[job_id] = {"stage": "done", "elapsed": round(time.time() - t0, 1), "gpu": "L40S",
                            "duration": round(dur, 1), "window": round(window, 1), "hop": round(hop, 1),
                            "sample_rate": out_sr, "channels": ch,
                            "size": len(data), "fmt": fmt}
    except Exception as e:
        with LOCK:
            JOBS[job_id] = {"stage": "error", "elapsed": round(time.time() - t0, 1),
                            "message": f"{type(e).__name__}: {e}"[:300]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path.startswith("/media/"):
            f = ROOT / path.split("/media/", 1)[1]
            if f.is_file():
                data = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav" if f.suffix == ".wav" else "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            return self.send_error(404)
        if path == "/modal/status":
            return self._json(modal_status())
        if path.startswith("/jobs/"):
            parts = path.strip("/").split("/")
            job_id = parts[1]
            with LOCK:
                st = JOBS.get(job_id)
            if len(parts) == 3 and parts[2] == "result":
                if not st or st.get("stage") != "done":
                    return self._json({"detail": "job not finished"}, 409)
                payload = FILES.get(job_id, b"")
                ctype = "audio/wav" if st.get("fmt") == "wav" else "audio/flac"
                if PASSTHROUGH and PASSTHROUGH.exists():
                    payload = PASSTHROUGH.read_bytes()
                    ctype = "audio/wav" if PASSTHROUGH.suffix == ".wav" else "audio/flac"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            return self._json(st or {"stage": "unknown"})
        self.send_error(404)

    def do_POST(self):
        from urllib.parse import parse_qs, urlparse
        if self.path.split("?")[0] == "/modal/login/start":
            try:
                st = modal_login_start()
            except Exception as e:
                return self._json({"state": "failed", "error": str(e)[:300]}, 400)
            return self._json(st)
        if self.path.split("?")[0] == "/modal/token":
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                st = modal_login(str(body.get("token_id", "")), str(body.get("token_secret", "")))
            except Exception as e:
                return self._json({"connected": False, "detail": str(e)[:300]}, 400)
            return self._json(st)
        if self.path.split("?")[0] != "/enhance":
            return self.send_error(404)
        q = parse_qs(urlparse(self.path).query)
        payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        job_id = uuid.uuid4().hex[:12]
        FILES[job_id] = payload
        with LOCK:
            JOBS[job_id] = {"stage": "submitted", "elapsed": 0.0}
        if MODAL_MODE:
            params = {k: (q.get(k) or [None])[0] for k in
                      ("sr", "window", "hop", "amp", "mono", "start", "end", "gpu", "fmt")}
            suffix = Path((q.get("filename") or ["input.wav"])[0]).suffix or ".wav"
            threading.Thread(target=_run_modal_job,
                             args=(job_id, payload, suffix, params), daemon=True).start()
            return self._json({"job": job_id, "gpu": params.get("gpu") or "L40S"})
        duration = _probe_duration(payload)
        threading.Thread(target=_walk_job, args=(job_id, duration), daemon=True).start()
        self._json({"job": job_id, "gpu": "stub"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--modal", action="store_true",
                    help="run real GPU jobs through the linked Modal account instead of the stub")
    ap.add_argument("--passthrough", type=str, default=None,
                    help="file returned by /jobs/{id}/result instead of echoing the input")
    args = ap.parse_args()
    MODAL_MODE = args.modal
    if args.passthrough:
        PASSTHROUGH = Path(args.passthrough)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port}  (stub job API)")
    srv.serve_forever()

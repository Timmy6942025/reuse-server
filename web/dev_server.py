"""Local UI preview: serves web/index.html and fakes the job API.

    python web/dev_server.py                 # then open http://127.0.0.1:8765
    python web/dev_server.py --passthrough enhanced.flac

The stub implements the same contract as modal_app.py's web endpoint
(POST /enhance -> {job}, GET /jobs/{id}, GET /jobs/{id}/result) and walks a
job through the real stage names so the telemetry log can be exercised
without spending GPU credits.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
        if path.startswith("/jobs/"):
            parts = path.strip("/").split("/")
            job_id = parts[1]
            with LOCK:
                st = JOBS.get(job_id)
            if len(parts) == 3 and parts[2] == "result":
                if not st or st.get("stage") != "done":
                    return self._json({"detail": "job not finished"}, 409)
                payload = FILES.get(job_id, b"")
                ctype = "audio/flac"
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
        if self.path.split("?")[0] != "/enhance":
            return self.send_error(404)
        q = parse_qs(urlparse(self.path).query)
        payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        job_id = uuid.uuid4().hex[:12]
        FILES[job_id] = payload
        duration = _probe_duration(payload)
        with LOCK:
            JOBS[job_id] = {"stage": "submitted", "elapsed": 0.0}
        threading.Thread(target=_walk_job, args=(job_id, duration), daemon=True).start()
        self._json({"job": job_id, "gpu": "stub"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--passthrough", type=str, default=None,
                    help="file returned by /jobs/{id}/result instead of echoing the input")
    args = ap.parse_args()
    if args.passthrough:
        PASSTHROUGH = Path(args.passthrough)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port}  (stub job API)")
    srv.serve_forever()

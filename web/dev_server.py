"""Local UI preview: serves web/index.html with a stub /enhance endpoint.

    python web/dev_server.py            # then open http://127.0.0.1:8765
    python web/dev_server.py --port 9000 --passthrough input.wav

The stub echoes the uploaded file back (so the A/B players and waveforms work)
unless --passthrough points at a pre-enhanced file. The real endpoint lives in
modal_app.py (fastapi app on Modal).
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASSTHROUGH: Path | None = None


def _parse_multipart(body: bytes, boundary: bytes) -> dict[str, bytes]:
    parts: dict[str, bytes] = {}
    for chunk in body.split(b"--" + boundary):
        if b'name="' not in chunk:
            continue
        head, _, data = chunk.partition(b"\r\n\r\n")
        name = head.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        parts[name] = data.rstrip(b"\r\n")
    return parts


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/enhance":
            return self.send_error(404)
        import time
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        boundary = self.headers.get("Content-Type", "").split("boundary=")[-1].encode()
        parts = _parse_multipart(body, boundary)
        t0 = time.time()
        time.sleep(1.2)  # pretend to run on a GPU
        if PASSTHROUGH and PASSTHROUGH.exists():
            payload = PASSTHROUGH.read_bytes()
            ctype = "audio/wav" if PASSTHROUGH.suffix == ".wav" else "audio/flac"
        else:
            payload = parts.get("file", b"")
            ctype = "audio/flac"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("X-Elapsed", f"{time.time()-t0:.1f}")
        self.send_header("X-Gpu", "stub")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--passthrough", type=str, default=None,
                    help="enhanced file to return instead of echoing the input")
    args = ap.parse_args()
    if args.passthrough:
        PASSTHROUGH = Path(args.passthrough)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port}  (stub /enhance)")
    srv.serve_forever()

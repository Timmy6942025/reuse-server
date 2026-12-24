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

YouTube links come in through web/youtube.py (yt-dlp): POST /youtube/resolve
turns one link into a video or a playlist listing, POST /youtube/download
fetches it server-side into a staging folder (GET/DELETE /youtube/download/{id}
poll and cancel), and POST /batch/{id}/ingest hands that file to a batch slot,
so a YouTube queue runs through the same one-container batch as uploads.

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
FILES: dict[str, bytes] = {}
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
LINK = {"proc": None, "url": "", "state": "idle", "error": ""}  # browser sign-in flow
MAX_BODY = 512 * 1048576
MAX_JOBS = 50
MAX_STORE = 1024 * 1048576  # keep at most 1 GiB of audio in memory
MAX_BATCH_FILES = 500
MAX_BATCHES = 20  # batch results live in temp dirs, not only in memory
MAX_INGEST = 4 * 1024 * 1048576  # disk budget for downloads waiting on a batch
MAX_INGEST_ITEMS = 50
INGEST_TTL_S = 6 * 3600  # an unclaimed download is scratch, not a library
EVICT_GRACE_S = 60  # a result the page has not fetched yet must not vanish under us
TERMINAL = ("done", "error", "unknown", "cancelled")


def _store_bytes() -> int:
    """Bytes currently parked in memory: single jobs plus inputs still uploading."""
    return sum(len(v) for v in FILES.values()) + sum(
        len(f["data"]) for b in BATCHES.values() for f in b["files"] if f.get("data"))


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


def _evict_locked() -> None:
    """Drop finished jobs and batches (oldest first) until count and bytes are in budget."""
    total = _store_bytes()
    for k in list(JOBS):
        if len(JOBS) <= MAX_JOBS and total <= MAX_STORE:
            break
        st = JOBS.get(k) or {}
        if st.get("stage") not in TERMINAL or _recently_finished(st):
            continue  # never evict a live job
        total -= len(FILES.pop(k, b""))
        JOBS.pop(k, None)
    # finished batches keep their results in temp dirs: cap the count, not just memory
    for k in list(BATCHES):
        if len(BATCHES) <= MAX_BATCHES and total <= MAX_STORE:
            break
        b = BATCHES[k]
        if b.get("stage") not in TERMINAL or _recently_finished(b):
            continue  # its results live on disk; only finished batches go
        total -= sum(len(f["data"]) for f in b["files"] if f.get("data"))
        _drop_batch(k)


def _store_view() -> dict:
    return {"bytes": _store_bytes(), "max": MAX_STORE, "jobs": len(JOBS), "batches": len(BATCHES)}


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
            if job_id not in DELETED:
                JOBS[job_id] = {"stage": "error", "message": "cancelled",
                                "elapsed": round(OVERHEAD + RTF * duration, 1)}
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
            JOBS[job_id] = {"stage": "decoding", "elapsed": 0.4}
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
                JOBS[job_id] = {"stage": "enhancing", "windows_total": total, "windows_done": i,
                                "window": 30.0, "hop": 15.0, "duration": round(duration, 1),
                                "progress": round(i / total, 4),
                                "processed": round(proc, 1), "elapsed": round(OVERHEAD + RTF * proc, 1),
                                "gpu": "stub"}
        with LOCK:
            if job_id in DELETED:
                return
            JOBS[job_id] = {"stage": "encoding", "elapsed": round(OVERHEAD + RTF * duration, 1), "gpu": "stub"}
        time.sleep(STUB_TICK * 4)
        if cancelled() or gone():
            return
        with LOCK:
            if job_id in DELETED:
                return
            st = dict(JOBS[job_id])
            st.update({"stage": "done", "elapsed": round(OVERHEAD + RTF * duration, 1),
                       "duration": round(duration, 1), "window": 30.0, "hop": 15.0,
                       "fmt": fmt, "gpu": "stub", "size": len(FILES.get(job_id, b""))})
            JOBS[job_id] = st
    finally:
        with LOCK:
            DELETED.discard(job_id)
            CANCELED.discard(job_id)


PROGRESS_RE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\].*?(\d+(?:\.\d+)?)\s*%")
FAILED_RE = re.compile(r"^\s*(\S+)\s*:\s+(.+?)\s*$")
STAGED_RE = re.compile(r"^\d{4}\.")
DONE_RE = re.compile(r"(\d{4})\.enhanced\.[A-Za-z0-9]+$")
WARN_RE = re.compile(r"^(?:.*?:\d+:\s*)?(?:UserWarning|DeprecationWarning|FutureWarning|"
                     r"RuntimeWarning|ResourceWarning):|^warnings\.warn\(")


def _is_warning_line(line: str) -> bool:
    """Python warning noise (e.g. Modal's ~/.modal.toml permissions) is not batch log."""
    return bool(WARN_RE.match((line or "").strip()))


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
              "duration": f.get("duration", 0.0), "out_size": f.get("out_size", 0),
              "fmt": f.get("fmt", "")} for f in b["files"]]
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


def youtube_status() -> dict:
    """What the console can offer: is yt-dlp here, which downloader, can a batch write MP4."""
    if STUB_YOUTUBE:
        return {"available": True, "backend": "stub", "version": "stub", "hint": "",
                "mp4": _mp4_batch(), "download_available": True}
    ok = yt.available()
    backend = yt.effective_backend()
    return {"available": ok, "backend": backend, "version": yt.version() if ok else "",
            "hint": "" if ok else yt.INSTALL_HINT, "mp4": _mp4_batch(),
            "download_available": ok or backend == "blood"}


def _stub_resolve(link: str) -> dict:
    """Deterministic YouTube listing for --stub: playlists get 3 entries, videos 1."""
    from urllib.parse import parse_qs, urlsplit

    parts = urlsplit(link)
    q = parse_qs(parts.query)
    is_list = bool(q.get("list")) or "/playlist" in parts.path or "/channel/" in parts.path \
        or "/@" in parts.path
    if is_list:
        entries = [{"id": f"stub{i}", "url": f"https://www.youtube.com/watch?v=stub{i}",
                    "title": f"Stub track {i}", "duration": float(60 * i),
                    "channel": "Stub Channel", "thumbnail": ""} for i in (1, 2, 3)]
        return {"kind": "playlist", "id": "stubPL", "url": link, "title": "Stub playlist",
                "duration": 0.0, "channel": "Stub Channel", "entries": entries,
                "count": len(entries), "truncated": False}
    vid = (q.get("v") or [""])[0] or (parts.path.rsplit("/", 1)[-1] if parts.path else "") or "stubvid"
    title = f"Stub video {vid}"
    return {"kind": "video", "id": vid, "url": link, "title": title, "duration": 42.0,
            "channel": "Stub Channel", "count": 1, "truncated": False,
            "entries": [{"id": vid, "url": link, "title": title, "duration": 42.0,
                         "channel": "Stub Channel", "thumbnail": ""}]}


def _stub_wav(seconds: float = 0.5, sr: int = 8000) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def _stub_youtube_download(ingest_id: str) -> None:
    """Fake YouTube download for --stub: a tiny WAV or MP4, no network."""
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None:
            return
        quality, d = rec["quality"], Path(rec["dir"])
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
        d.mkdir(parents=True, exist_ok=True)
        if quality == "video":
            path = d / "stub.mp4"
            path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
            duration = 0.0
        else:
            path = d / "stub.wav"
            path.write_bytes(_stub_wav())
            duration = 0.5
        size = path.stat().st_size
        with LOCK:
            rec = INGESTS.get(ingest_id)
            if rec is None or rec["stage"] == "cancelled":
                shutil.rmtree(d, ignore_errors=True)
                return
            rec.update(stage="done", progress=1.0, path=str(path), size=size,
                       duration=duration, finished=time.time(), backend="stub")
    except Exception as e:
        _ingest_fail(ingest_id, f"{type(e).__name__}: {e}")


def _ingest_view(rec: dict) -> dict:
    return {"stage": rec["stage"], "progress": round(rec.get("progress", 0.0), 4),
            "title": rec.get("title", ""), "duration": round(rec.get("duration", 0.0), 2),
            "size": rec.get("size", 0), "error": rec.get("error", ""),
            "quality": rec.get("quality", "audio"), "backend": rec.get("backend", ""),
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
    for k in list(INGESTS):
        if _ingest_bytes() <= MAX_INGEST and len(INGESTS) <= MAX_INGEST_ITEMS:
            break
        r = INGESTS[k]
        if r["stage"] in TERMINAL and r.get("path"):  # never yank one mid-download
            _drop_ingest(k)


def _ingest_touch(ingest_id: str, **fields) -> None:
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is not None and rec["stage"] != "cancelled":
            rec.update(fields)


def _ingest_fail(ingest_id: str, message: str) -> None:
    with LOCK:
        rec = INGESTS.get(ingest_id)
        if rec is None or rec["stage"] == "cancelled":
            return
        rec.update(stage="error", error=(message or "the download failed")[:300],
                   finished=time.time())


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
        if rec is None:
            return
        url, quality, d = rec["url"], rec["quality"], Path(rec["dir"])
        rec["stage"] = "resolving"
    try:
        def register(proc) -> None:
            with LOCK:
                INGEST_PROCS[ingest_id] = proc
                gone = INGESTS.get(ingest_id, {}).get("stage") == "cancelled"
            if gone:
                proc.kill()

        def progress(frac: float) -> None:
            _ingest_touch(ingest_id, stage="downloading", progress=round(frac, 4))

        info: dict = {}
        path = yt.download(url, d, quality, on_progress=progress, register=register, info=info)
        size = path.stat().st_size
        if size <= 0:
            raise yt.YouTubeError("the download produced no media file", "error")
        try:
            duration = _probe(path)[0]
        except Exception:
            duration = 0.0  # metadata is best effort; the file is what matters
        with LOCK:
            rec = INGESTS.get(ingest_id)
            if rec is None or rec["stage"] == "cancelled":
                shutil.rmtree(d, ignore_errors=True)
                return
            rec.update(stage="done", progress=1.0, path=str(path), size=size,
                       duration=duration, finished=time.time(),
                       backend=info.get("backend", ""))
    except yt.YouTubeError as e:
        _ingest_fail(ingest_id, str(e))
    except Exception as e:
        _ingest_fail(ingest_id, f"{type(e).__name__}: {e}")
    finally:
        with LOCK:
            INGEST_PROCS.pop(ingest_id, None)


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
            if src.stat().st_size <= 0:
                return {"detail": "that download is empty"}, 409
        except OSError:
            return {"detail": "that download is gone - fetch it again"}, 404
        suffix = src.suffix.lower() or ".wav"
        dest = Path(b["dir"]) / "src" / f"{index + 1:04d}{suffix}"
        entry["staging"] = True  # reserve the slot before the move leaves LOCK
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))  # the batch owns it now: one copy, cleaned with the batch
        size = dest.stat().st_size
    except OSError as e:
        with LOCK:
            entry.pop("staging", None)
        return {"detail": f"could not stage that download: {e}"[:300]}, 409
    if size <= 0:
        try:
            dest.unlink()
        except OSError:
            pass
        with LOCK:
            entry.pop("staging", None)
            _drop_ingest(ingest_id)
        return {"detail": "that download is empty"}, 409
    with LOCK:
        entry.pop("staging", None)
        entry.update(staged=str(dest), suffix=suffix, size=size,
                     duration=round(rec.get("duration") or 0.0, 2))
        _drop_ingest(ingest_id)
    return {"ok": True, "index": index, "size": size,
            "duration": entry["duration"]}, 200


def _batch_finish(batch_id: str, cancelled: bool, message: str = "") -> None:
    """Settle stage, file statuses and the wall clock for a finished batch."""
    with LOCK:
        b = BATCHES.get(batch_id)
        if b is None:
            return
        started = b.get("started") or time.time()
        b["elapsed"] = round(time.time() - started, 1)
        b["finished"] = time.time()
        for f in b["files"]:
            f["data"] = None  # a terminal batch never needs the uploaded bytes again
        if cancelled:
            b["stage"] = "cancelled"
            for f in b["files"]:
                if f["status"] in ("pending", "running"):
                    f["status"] = "cancelled"
        else:
            for f in b["files"]:
                if f["status"] in ("pending", "running"):
                    f["status"] = "error"
                    f["error"] = f.get("error") or message or "not enhanced"
            b["stage"] = _batch_stage_for(b["files"])
            if b["stage"] == "error" and message:
                b["message"] = message
        b["index"] = max(0, len(b["files"]) - 1)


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
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        with LOCK:
            PROCS[batch_id] = proc
            cancelled_early = batch_id in CANCELED
            deadline = BATCHES.get(batch_id, {}).get("deadline") or _batch_deadline(
                [f.get("duration", 0.0) for f in files])
        if cancelled_early:  # asked to stop before the process was even registered
            proc.send_signal(signal.SIGINT)
        timed_out = {"hit": False}

        def kill_on_deadline() -> None:
            timed_out["hit"] = True
            proc.kill()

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
        tail = " | ".join(log[-3:])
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
    return "48000" if sr is None or sr == "" else str(int(sr))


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
        with LOCK:
            if job_id in DELETED:
                return
        src = Path(d) / ("input" + (suffix or ".wav"))
        src.write_bytes(payload)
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
                    if job_id not in DELETED and job_id in JOBS:
                        JOBS[job_id] = {**JOBS[job_id], "stage": "running", **upd}
            proc.wait()
        finally:
            killer.cancel()
        with LOCK:
            if job_id in DELETED:
                return
        if proc.returncode != 0:
            raise RuntimeError("modal run failed: " + (" | ".join(log[-3:]) or f"exit {proc.returncode}"))
        data = dst.read_bytes()
        with LOCK:
            if job_id in DELETED:
                return
            FILES[job_id] = data
        try:
            dur, out_sr, ch = _probe(dst)
        except Exception:
            dur, out_sr, ch = 0.0, 0, 0  # the result is good; the metadata is best effort
        window = float(params.get("window") or 0) or min(max(6.0, dur), 30.0)
        hop = float(params.get("hop") or 0) or window / 2
        with LOCK:
            if job_id not in DELETED:
                JOBS[job_id] = {"stage": "done", "elapsed": round(time.time() - t0, 1), "gpu": gpu,
                                "finished": time.time(),
                                "duration": round(dur, 1), "window": round(window, 1), "hop": round(hop, 1),
                                "sample_rate": out_sr, "channels": ch,
                                "size": len(data), "fmt": fmt}
    except Exception as e:
        with LOCK:
            cancelled = job_id in CANCELED
            if job_id not in DELETED:
                JOBS[job_id] = {"stage": "error", "elapsed": round(time.time() - t0, 1),
                                "finished": time.time(),
                                "message": "cancelled" if cancelled else f"{type(e).__name__}: {e}"[:300]}
    finally:
        with LOCK:
            PROCS.pop(job_id, None)
            CANCELED.discard(job_id)
            DELETED.discard(job_id)
        shutil.rmtree(d, ignore_errors=True)


class _Server(ThreadingHTTPServer):
    """ThreadingHTTPServer without the reverse-DNS lookup in server_bind.

    http.server.HTTPServer.server_bind calls socket.getfqdn(host), which can
    stall for many seconds on macOS (and on CI runners) before the first
    request is served. Binding to 127.0.0.1 needs no FQDN.
    """

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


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

    def _send_range(self, n: int, ctype: str, read, head: bool = False) -> None:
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
        self.end_headers()
        if not head:
            try:
                self.wfile.write(read(start, end + 1))
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _send_media(self, payload: bytes, ctype: str, head: bool = False) -> None:
        self._send_range(len(payload), ctype, lambda a, b: payload[a:b], head)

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
        if path == "/store":
            with LOCK:
                return self._json(_store_view())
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
            if path == "/youtube/resolve":
                # blood-yt has no listing mode: links always resolve through yt-dlp
                if not STUB_YOUTUBE and not yt.available():
                    return self._json({"detail": "yt-dlp is needed to list playlists and channels",
                                       "hint": yt.INSTALL_HINT}, 503)
            elif not STUB_YOUTUBE and yt.effective_backend() == "yt-dlp" and not yt.available():
                return self._json({"detail": "yt-dlp is not installed", "hint": yt.INSTALL_HINT}, 503)
            try:
                link = yt.normalize(url)
            except yt.YouTubeError as e:
                return self._json({"detail": str(e), "kind": e.kind}, 400)
            if path == "/youtube/resolve":
                if STUB_YOUTUBE:
                    return self._json(_stub_resolve(link))
                try:
                    return self._json(yt.resolve(link))
                except yt.YouTubeError as e:
                    return self._json({"detail": str(e), "kind": e.kind}, 400)
                except Exception as e:
                    return self._json({"detail": f"{type(e).__name__}: {e}"[:300]}, 500)
            quality = body.get("quality") if body.get("quality") in ("audio", "video") else "audio"
            ingest_id = uuid.uuid4().hex[:12]
            with LOCK:
                _ingest_evict_locked()
                if len(INGESTS) >= MAX_INGEST_ITEMS:
                    return self._json({"detail": "too many downloads waiting - add them to the "
                                                 "queue first"}, 429)
                INGESTS[ingest_id] = {
                    "stage": "queued", "progress": 0.0, "url": link, "quality": quality,
                    "title": str(body.get("title") or "")[:200], "duration": 0.0, "size": 0,
                    "path": "", "error": "", "created": time.time(), "finished": None,
                    "dir": tempfile.mkdtemp(prefix="reuse_yt_"),
                }
            threading.Thread(target=_stub_youtube_download if STUB_YOUTUBE else _youtube_download,
                             args=(ingest_id,), daemon=True).start()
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
                proc.send_signal(signal.SIGINT)
                threading.Timer(10, lambda: proc.poll() is None and proc.kill()).start()
            return self._json({"cancelled": cancelled})
        if path == "/store/clear":
            freed = 0
            with LOCK:
                for k in [k for k, v in JOBS.items() if (v or {}).get("stage") in TERMINAL]:
                    freed += len(FILES.pop(k, b""))
                    JOBS.pop(k, None)
                for k in [k for k, b in BATCHES.items() if b.get("stage") in TERMINAL]:
                    freed += sum(len(f["data"]) for f in BATCHES[k]["files"] if f.get("data"))
                    _drop_batch(k)
                view = _store_view()
            return self._json({"freed": freed, **view})
        if path == "/batch":
            q = parse_qs(urlparse(self.path).query)
            names = [n for n in (q.get("filename") or []) if n.strip()]
            if not names:
                return self._json({"detail": "a batch needs at least one filename"}, 400)
            if len(names) > MAX_BATCH_FILES:
                return self._json({"detail": f"at most {MAX_BATCH_FILES} files per batch"}, 400)
            params = {k: (q.get(k) or [None])[0] for k in
                      ("sr", "window", "hop", "amp", "mono", "start", "end", "gpu", "fmt")}
            fmt = params.get("fmt") if params.get("fmt") in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"
            if fmt == "mp4" and not _mp4_batch():  # the CLI next door has no --out-ext mp4
                return self._json({"detail": "MP4 batches need a CLI with --out-ext mp4 - update "
                                             "reuse-server, or choose FLAC, WAV, MP3 or M4A"}, 400)
            gpu = params.get("gpu") if str(params.get("gpu")) in ("L40S", "H100") else "L40S"
            batch_id = uuid.uuid4().hex[:12]
            with LOCK:
                BATCHES[batch_id] = {
                    "stage": "collecting", "dir": tempfile.mkdtemp(prefix="reuse_batch_"),
                    "params": params, "fmt": fmt, "gpu": gpu, "created": time.time(),
                    "started": None, "elapsed": 0.0, "index": 0, "message": "", "log": [],
                    "files": [{"name": (Path(n).name or f"file{i + 1}"),
                               "suffix": (Path(n).suffix.lower() or ".wav"),
                               "size": 0, "status": "pending", "progress": 0.0, "error": "",
                               "duration": 0.0, "data": None, "out_path": "", "out_size": 0,
                               "fmt": fmt} for i, n in enumerate(names)],
                }
                _evict_locked()  # the new batch is collecting, so only finished ones go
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
                payload = self._body()  # always drained, even when the write is refused
                if payload is None:
                    return
                try:
                    index = int((q.get("index") or [""])[0])
                except ValueError:
                    return self._json({"detail": "index must be an integer"}, 400)
                with LOCK:
                    if b["stage"] != "collecting":
                        return self._json({"detail": "batch already started"}, 409)
                    if not 0 <= index < len(b["files"]):
                        return self._json({"detail": "index out of range"}, 400)
                    entry = b["files"][index]
                    if entry["data"] is not None or entry.get("staged") or entry.get("staging"):
                        return self._json({"detail": "file already uploaded"}, 409)
                    if not payload:
                        return self._json({"detail": "empty upload"}, 400)
                    _evict_locked()
                    if _store_bytes() + len(payload) > MAX_STORE:
                        return self._json({"detail": "server storage is full - clear results and retry"}, 507)
                    entry["data"] = payload
                    entry["size"] = len(payload)
                duration = _probe_duration(payload)  # ffprobe is slow: never under the lock
                with LOCK:
                    entry["duration"] = round(duration, 2)
                return self._json({"ok": True, "index": index, "received": len(payload),
                                   "duration": round(duration, 2)})
            if action == "start":
                raw = self._body()
                if raw is None:
                    return
                with LOCK:
                    if b["stage"] != "collecting":
                        return self._json({"detail": "batch already started"}, 409)
                    missing = [i for i, f in enumerate(b["files"])
                               if f["data"] is None and not f.get("staged")]
                    if missing:
                        return self._json({"detail": f"{len(missing)} file(s) still uploading"}, 409)
                    b.update(stage="queued", started=time.time(), elapsed=0.0,
                             deadline=_batch_deadline([f["duration"] for f in b["files"]]))
                threading.Thread(target=_run_modal_batch if MODAL_MODE else _walk_batch,
                                 args=(batch_id,), daemon=True).start()
                return self._json({"batch": batch_id, "stage": "queued",
                                   "gpu": b["gpu"] if MODAL_MODE else "stub"})
            with LOCK:  # cancel
                live = b["stage"] not in TERMINAL
                if live:
                    CANCELED.add(batch_id)  # remembered: the runner may not have spawned yet
                proc = PROCS.get(batch_id)
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                threading.Timer(10, lambda: proc.poll() is None and proc.kill()).start()
            if live and proc is None:  # nothing running yet: settle it here
                _batch_finish(batch_id, True)
            return self._json({"cancelled": live})
        if path != "/enhance":
            return self.send_error(404)
        q = parse_qs(urlparse(self.path).query)
        payload = self._body()
        if payload is None:
            return
        if not payload:
            return self._json({"detail": "empty upload"}, 400)
        job_id = uuid.uuid4().hex[:12]
        with LOCK:
            _evict_locked()  # finished jobs first
            if _store_bytes() + len(payload) > MAX_STORE:
                return self._json({"detail": "server storage is full - clear finished results and retry"}, 507)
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

    def do_DELETE(self):
        if not self._allowed_origin():
            self.close_connection = True
            return self.send_error(403, "cross-origin request refused")
        path = self.path.split("?")[0]
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "jobs" and parts[1]:
            job_id = parts[1]
            with LOCK:
                st = JOBS.get(job_id) or {}
                live = bool(st) and st.get("stage") not in TERMINAL
                had = job_id in JOBS or job_id in FILES
                if live:
                    CANCELED.add(job_id)  # stop the runner and keep it from re-adding the job
                    DELETED.add(job_id)
                FILES.pop(job_id, None)
                JOBS.pop(job_id, None)
                proc = PROCS.get(job_id)
            if live and proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                threading.Timer(10, lambda: proc.poll() is None and proc.kill()).start()
            return self._json({"deleted": had})
        if len(parts) == 2 and parts[0] == "batch" and parts[1]:
            batch_id = parts[1]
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
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                threading.Timer(10, lambda: proc.poll() is None and proc.kill()).start()
            return self._json({"deleted": had})
        if len(parts) == 3 and parts[0] == "youtube" and parts[1] == "download" and parts[2]:
            live = _cancel_ingest(parts[2])
            with LOCK:
                _drop_ingest(parts[2])
            return self._json({"cancelled": live})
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
    srv = _Server(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port}  ({'modal' if MODAL_MODE else 'stub'} job API)")
    srv.serve_forever()

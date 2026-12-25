"""Candidate: overlap FLAC/WAV encoding and result transfer with the GPU pass.

Prototype for REUS-69. Mirrors pipeline.process_audio's mono path, but
finalizes OLA regions as soon as no future window can touch them, feeds them
to a streaming ffmpeg encoder, and tails the growing output file so chunks
reach the client while the GPU is still working on later windows.

The final FLAC/WAV header (total samples / MD5 / RIFF sizes) is written by
ffmpeg when it closes the file; the initial header streamed to the client has
zeros there, so the done event carries the final first 4096 bytes and the
client patches them. The audio frames are byte-identical to the non-streaming
encode.
"""
from __future__ import annotations

import base64
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from pipeline import (_StartPadEnhancer, _copy_tags, _dual_mono_raw, _limit_peak,
                      _out_rate, _source_tags, _start_pad, auto_window)
from reuse_core.audio import decode_to_raw, encode_from_raw, probe
from reuse_core.chunking import plan_windows

STREAM_CHUNK = 2 * 1048576
HEADER_PATCH = 4096
_BLK = 1 << 20


class _StreamEncoder:
    """ffmpeg reading float32 from stdin, writing the encoded file; a reader
    thread tails the file and emits chunks as they appear."""

    def __init__(self, out_path: str, sr: int, channels: int, out_fmt: str,
                 chunk_sink, chunk_size: int = STREAM_CHUNK):
        self.out_path = out_path
        self.chunk_sink = chunk_sink
        self.chunk_size = chunk_size
        self.chunks = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._aborted = False
        codec = {"flac": "flac", "wav": "pcm_f32le"}[out_fmt]
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", str(channels),
               "-ar", str(sr), "-i", "pipe:0", "-c:a", codec, out_path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE)
        self._reader = threading.Thread(target=self._tail, daemon=True)
        self._reader.start()

    def _tail(self):
        path = self.out_path
        while not os.path.exists(path) and not self._stop.is_set():
            time.sleep(0.005)
        if not os.path.exists(path):
            return
        buf = bytearray()
        idx = 0
        with open(path, "rb") as fh:
            while True:
                data = fh.read(self.chunk_size - len(buf))
                if data:
                    buf.extend(data)
                    while len(buf) >= self.chunk_size:
                        self.chunk_sink(("chunk", idx, 0, bytes(buf[:self.chunk_size])))
                        del buf[:self.chunk_size]
                        idx += 1
                    continue
                if self._stop.is_set():
                    data = fh.read()
                    if data:
                        buf.extend(data)
                    break
                time.sleep(0.01)
        if buf:
            self.chunk_sink(("chunk", idx, 0, bytes(buf)))
            idx += 1
        self.chunks = idx

    def write(self, arr: np.ndarray):
        with self._lock:
            if self._aborted:
                return
            try:
                self.proc.stdin.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            except (BrokenPipeError, ValueError):
                self._aborted = True

    def abort(self):
        with self._lock:
            if self._aborted:
                return
            self._aborted = True
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.terminate()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self._stop.set()
        self._reader.join(timeout=5)

    def finish(self) -> bytes:
        with self._lock:
            if not self._aborted:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
        rc = self.proc.wait()
        err = b""
        try:
            err = self.proc.stderr.read() if self.proc.stderr else b""
        except Exception:
            pass
        self._stop.set()
        self._reader.join()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err[-500:].decode(errors='replace')}")
        with open(self.out_path, "rb") as fh:
            return fh.read(HEADER_PATCH)


def process_audio_stream(enh, audio: bytes, suffix: str, sr: int, window: float,
                         hop: float, silence_skip: bool, report=None,
                         out_fmt: str = "flac", mono: bool = False,
                         start: float = 0.0, end: float = 0.0,
                         out_path: str | None = None, cancel=None,
                         chunk_sink=None):
    """Streaming variant of pipeline.process_audio (mono / single-signal path).

    Returns the output path (or bytes when out_path is None). Chunks are
    emitted through `chunk_sink` as ("chunk", index, 0, data); the final
    {"stage": "done", "chunks": N, "header": ...} event is emitted through
    `report`? No: the caller (run_stream) owns the queue; this function calls
    `chunk_sink` for chunks and returns (path, header, chunks) via `result`.
    """
    if out_fmt not in ("flac", "wav"):
        raise ValueError("streaming supports flac/wav only")
    if chunk_sink is None:
        raise ValueError("chunk_sink required")

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")

    d = tempfile.mkdtemp(prefix="reuse_stream_")
    try:
        src = os.path.join(d, "input" + suffix)
        Path(src).write_bytes(audio)
        info = probe(src)
        nch_in = 1 if mono else info.channels
        if sr <= 0:
            from reuse_core.audio import analyze, recommend_sr
            sr, why = recommend_sr(analyze(src))
            if report:
                report("analyzing", sample_rate=sr, reason=why)
        if not 8000 <= sr <= 48000:
            raise ValueError(f"sample rate must be between 8000 and 48000 Hz, got {sr}")
        if window > 30:
            raise ValueError(f"window must be 0 (auto) or 0-30 s, got {window:g}")
        if hop > 0 and window > 0 and hop > window:
            raise ValueError(f"hop ({hop:g}) must not exceed window ({window:g})")
        if report:
            report("decoding", sample_rate=sr, channels=nch_in)
        raw = os.path.join(d, "in.raw")
        _, env, n = decode_to_raw(src, raw, sr, channels=nch_in)
        if n == 0:
            raise ValueError("empty audio input")
        nch = 1 if (nch_in > 1 and not mono and _dual_mono_raw(raw, n, nch_in)) else nch_in
        if nch != nch_in:
            raise ValueError("dual mono streaming not supported in prototype")
        n0, n1 = 0, n
        if start > 0 or end > 0:
            n0 = max(0, min(n, int(round(start * sr))))
            n1 = n if end <= 0 else max(n0, min(n, int(round(end * sr))))
            if n1 - n0 < 1:
                raise ValueError("empty crop")
        n_region = n1 - n0
        if window <= 0:
            window, auto_hop = auto_window(n_region / sr)
            if hop <= 0:
                hop = auto_hop
        if hop <= 0:
            hop = window / 2
        if not 0 < window <= 30:
            raise ValueError(f"window must be 0 (auto) or 0-30 s, got {window:g}")
        if hop > window:
            raise ValueError(f"hop ({hop:g} s) must not exceed window ({window:g} s)")
        f = max(1, int(round(0.1 * sr)))
        if len(env):
            env = env[n0 // f: max(n0 // f + 1, -(-n1 // f))]
        windows = plan_windows(env, sr, n_region, window_s=window, hop_s=hop,
                               silence_dbfs=-55.0 if silence_skip else -float("inf"))
        if silence_skip and windows and windows[0].skip and any(not w.skip for w in windows):
            windows = windows[1:]
        start_pad = _start_pad(env, sr, windows, n_region)
        total_work = max(len(windows) * nch, 1)
        if report:
            report("enhancing", windows_total=total_work, windows_done=0,
                   window=window, hop=hop, duration=round(n_region / sr, 1),
                   channels=nch, sample_rate=sr, progress=0.0)
        step = max(1, total_work // 50)
        raw_out = os.path.join(d, "out.raw")
        raw_in = np.memmap(raw, dtype=np.float32, mode="r")
        inp = raw_in[n0:n1] if nch_in == 1 else raw_in.reshape(n, nch_in)[n0:n1, 0]
        out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=n_region)

        def progress(frac):
            check_cancel()
            done = int(round(frac * len(windows)))
            if report and (done % step == 0 or done == len(windows)):
                report("enhancing", windows_total=len(windows), windows_done=done,
                       window=window, hop=hop, duration=round(n_region / sr, 1),
                       channels=1, sample_rate=sr, progress=round(frac, 4),
                       processed=round(frac * n_region / sr, 1))

        out_rate = _out_rate(out_fmt, info.sample_rate)
        if out_rate != sr:
            raise ValueError("streaming prototype needs out_rate == sr")
        dst = out_path or os.path.join(d, f"out.{out_fmt}")
        encoder = _StreamEncoder(dst, sr, nch_in, out_fmt, chunk_sink)
        overshoot = [False]

        def finalize(s0, s1):
            for b0 in range(s0, s1, _BLK):
                b1 = min(s1, b0 + _BLK)
                ws = np.asarray(wsum[b0:b1])
                seg = np.asarray(out[b0:b1])
                zero = ws < 1e-8
                if zero.any():
                    seg = seg.copy()
                    ws = ws.copy()
                    seg[zero] = np.asarray(inp[b0:b1])[zero]
                    ws[zero] = 1.0
                seg = (seg / ws).astype(np.float32)
                out[b0:b1] = seg
                if not overshoot[0]:
                    if float(np.abs(seg).max()) > 1.0:
                        overshoot[0] = True
                        encoder.abort()
                    else:
                        encoder.write(seg)

        # wsum is created below; finalize() resolves it from the closure.
        wsum = None
        W = windows[0].end - windows[0].start if windows else 0
        if len(windows) == 1 and windows[0].start <= 0 and windows[0].end >= n_region:
            hann_full = np.ones(W, dtype=np.float32)
        else:
            hann_full = np.hanning(W).astype(np.float32) if W > 1 else np.ones(1, dtype=np.float32)
        fd, wsum_path = tempfile.mkstemp(prefix="reuse_wsum_", suffix=".raw")
        os.close(fd)
        wsum = np.memmap(wsum_path, dtype=np.float32, mode="w+", shape=n_region)
        try:
            out[:] = 0
            covered = 0
            finalized = 0
            enh_fn = _StartPadEnhancer(enh, start_pad) if start_pad else enh
            for idx, win in enumerate(windows):
                check_cancel()
                a, b = max(win.start, 0), min(win.end, n_region)
                if b <= a:
                    continue
                chunk = np.asarray(inp[a:b], dtype=np.float32)
                if win.skip:
                    enhanced = chunk
                else:
                    enhanced = np.asarray(enh_fn(chunk, sr), dtype=np.float32)
                    if len(enhanced) < len(chunk):
                        enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
                    elif len(enhanced) > len(chunk):
                        enhanced = enhanced[:len(chunk)]
                off = a - win.start
                w = hann_full[off:off + (b - a)]
                out[a:b] += enhanced * w
                wsum[a:b] += w
                covered = max(covered, b)
                progress(min(covered / max(n_region, 1), 1.0))
                nxt = windows[idx + 1].start if idx + 1 < len(windows) else n_region
                end_f = min(n_region, max(0, nxt))
                if end_f > finalized:
                    finalize(finalized, end_f)
                    finalized = end_f
            if finalized < n_region:
                finalize(finalized, n_region)
            out.flush()
        finally:
            del wsum
            try:
                os.unlink(wsum_path)
            except OSError:
                pass
        del inp
        if report:
            report("encoding", channels=nch_in, sample_rate=out_rate)
        if overshoot[0]:
            # rare: output overshot full scale; re-encode the whole file with gain
            _limit_peak(raw_out, n_region, nch_in)
            encode_from_raw(raw_out, dst, sample_rate=sr, channels=nch_in,
                            n_frames=n_region, out_sample_rate=out_rate)
            with open(dst, "rb") as fh:
                data = fh.read()
            total = max(1, -(-len(data) // STREAM_CHUNK))
            for i in range(total):
                chunk_sink(("chunk", i, total, data[i * STREAM_CHUNK:(i + 1) * STREAM_CHUNK]))
            header = data[:HEADER_PATCH]
            chunks = total
            restarted = True
        else:
            header = encoder.finish()
            chunks = encoder.chunks
            restarted = False
        tags = _source_tags(src)
        if tags:
            _copy_tags(src, dst)
            with open(dst, "rb") as fh:
                header = fh.read(HEADER_PATCH)
        return {"path": dst, "header": header, "chunks": chunks,
                "restarted": restarted, "size": os.path.getsize(dst)}
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)

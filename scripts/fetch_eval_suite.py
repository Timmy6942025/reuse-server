#!/usr/bin/env python3
"""Fetch and build the real-recording quality suite from scripts/eval_suite.json.

Downloads the fixed, license-clean public sources (LibriSpeech, DNS-Challenge,
LibriVox, Wikimedia Commons, OpenSLR 28 RIR/noise database), verifies every
source SHA-256, applies the deterministic transforms recorded in the manifest
(trim, noise mix at a fixed SNR, real-RIR convolution, hard clipping) and writes
16-bit WAV clips to eval_clips/ (gitignored). Sources are cached by SHA-256
under eval_clips/.cache/, so re-running is cheap and works offline once fetched.

    python scripts/fetch_eval_suite.py            # fetch + build (cached)
    python scripts/fetch_eval_suite.py --list     # manifest, sources, licenses (free)
    python scripts/fetch_eval_suite.py --check    # verify the built clips (free)
    python scripts/fetch_eval_suite.py --force    # rebuild every clip

Needs ffmpeg/ffprobe on PATH and numpy. No GPU and no Modal calls.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import urllib.parse
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "reuse-eval-suite/1.0"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SUITE = _load("reuse_eval_suite", Path(__file__).resolve().parent / "eval_suite.py")

_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, timeout: float = 180.0) -> bytes:
    last: Exception | None = None
    for _ in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as e:  # noqa: BLE001 - retry once, then report
            last = e
    raise RuntimeError(f"download failed: {url}: {last}")


class _HttpRangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file using HTTP Range requests."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(self.url, headers={
            "User-Agent": USER_AGENT, "Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        self.pos += len(data)
        return data


def _zip_member(url: str, member: str) -> bytes:
    zf = _ZIP_CACHE.get(url)
    if zf is None:
        zf = zipfile.ZipFile(_HttpRangeFile(url))
        _ZIP_CACHE[url] = zf
    return zf.read(member)


def _hf_row_audio_url(spec: dict) -> str:
    query = urllib.parse.urlencode({
        "dataset": spec["dataset"], "config": spec["config"],
        "split": spec["split"], "offset": spec["row"], "length": 1,
    })
    data = json.loads(_http_get(f"{HF_ROWS_API}?{query}", timeout=60).decode("utf-8"))
    rows = data.get("rows") or []
    if not rows:
        raise ValueError(f"no row {spec['row']} in {spec['dataset']} ({spec['config']}/{spec['split']})")
    audio = rows[0]["row"].get("audio")
    if isinstance(audio, list):
        audio = audio[0] if audio else None
    if not isinstance(audio, dict) or not audio.get("src"):
        raise ValueError(f"row {spec['row']} of {spec['dataset']} has no audio url")
    return audio["src"]


def _source_label(spec: dict) -> str:
    if spec["kind"] == "url":
        return spec["url"]
    if spec["kind"] == "hf_rows":
        return f"{spec['dataset']}[{spec['config']}/{spec['split']}/{spec['row']}]"
    return f"{spec['url']}::{spec['member']}"


def _source_ext(spec: dict) -> str:
    if spec["kind"] == "hf_rows":
        return ".flac"
    if spec["kind"] == "openslr_zip_member":
        return Path(spec["member"]).suffix or ".bin"
    return Path(urllib.parse.urlparse(spec["url"]).path).suffix or ".bin"


def _fetch_source(spec: dict, cache_dir: Path) -> Path:
    sha = spec["sha256"]
    cache = Path(cache_dir) / f"{sha}{_source_ext(spec)}"
    if cache.is_file() and _sha256_file(cache) == sha:
        return cache
    kind = spec["kind"]
    if kind == "url":
        data = _http_get(spec["url"])
    elif kind == "hf_rows":
        data = _http_get(_hf_row_audio_url(spec))
    elif kind == "openslr_zip_member":
        data = _zip_member(spec["url"], spec["member"])
    else:
        raise ValueError(f"unknown source kind {kind!r}")
    got = _sha256_bytes(data)
    if got != sha:
        raise ValueError(f"checksum mismatch for {_source_label(spec)}: "
                         f"expected {sha}, got {got}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(cache)
    return cache


def _decode(path: Path) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg-readable file to float64 [n, channels] at native rate."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=60)
    stream = json.loads(r.stdout)["streams"][0]
    sr, ch = int(stream["sample_rate"]), int(stream["channels"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=600).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, ch).astype(np.float64)
    return x, sr


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    t_in = np.arange(len(x), dtype=np.float64) / sr_in
    t_out = np.arange(n_out, dtype=np.float64) / sr_out
    out = np.empty((n_out, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(t_out, t_in, x[:, c])
    return out


def _trim(x: np.ndarray, sr: int, start_s: float, duration_s: float) -> np.ndarray:
    start = int(round(start_s * sr))
    n = int(round(duration_s * sr))
    if start >= len(x):
        raise ValueError(f"start_s {start_s} is past the end of the source ({len(x) / sr:.2f} s)")
    seg = x[start:start + n]
    if len(seg) < max(1, int(0.5 * sr)):
        raise ValueError(f"source too short for {duration_s} s from {start_s} s")
    return seg


def _normalize_peak(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x)))
    if m <= 0:
        raise ValueError("clip is silent")
    return x * (peak / m)


def _mix_noise(speech: np.ndarray, sr: int, noise_spec: dict, noise_offset_s: float,
               snr_db: float, cache_dir: Path) -> np.ndarray:
    noise, nsr = _decode(_fetch_source(noise_spec, cache_dir))
    noise = noise.mean(axis=1, keepdims=True)
    noise = _resample(noise, nsr, sr)
    offset = int(round(noise_offset_s * sr))
    if offset >= len(noise):
        offset = 0
    take = noise[offset:]
    need = len(speech)
    if len(take) < need:
        reps = need // max(len(take), 1) + 1
        take = np.concatenate([take] * reps, axis=0)
    take = take[:need]
    speech_rms = float(np.sqrt(np.mean(speech ** 2)))
    noise_rms = float(np.sqrt(np.mean(take ** 2)))
    if speech_rms <= 0 or noise_rms <= 0:
        raise ValueError("cannot mix silent speech or noise")
    scale = speech_rms / (10.0 ** (snr_db / 20.0)) / noise_rms
    return speech + take * scale


def _convolve_rir(speech: np.ndarray, sr: int, rir_spec: dict, rir_channel: int,
                  cache_dir: Path) -> np.ndarray:
    rir, rsr = _decode(_fetch_source(rir_spec, cache_dir))
    ch = min(max(int(rir_channel), 0), rir.shape[1] - 1)
    rir = _resample(rir[:, ch:ch + 1], rsr, sr)[:, 0]
    if float(np.max(np.abs(rir))) <= 0:
        raise ValueError("RIR is silent")
    n = len(speech) + len(rir) - 1
    nfft = 1 << (n - 1).bit_length()
    rir_f = np.fft.rfft(rir, nfft)
    out = np.empty_like(speech)
    for c in range(speech.shape[1]):
        out[:, c] = np.fft.irfft(np.fft.rfft(speech[:, c], nfft) * rir_f, nfft)[:len(speech)]
    return out


def _clip_signal(speech: np.ndarray, threshold: float) -> np.ndarray:
    peak = float(np.max(np.abs(speech)))
    if peak <= 0:
        raise ValueError("cannot clip silent speech")
    return np.clip(speech / peak, -threshold, threshold)


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def build_clip(clip: dict, cache_dir: Path, normalize_peak: float = 0.9) -> tuple[np.ndarray, int]:
    tr = clip["transform"]
    x, sr = _decode(_fetch_source(clip["source"], cache_dir))
    x = _trim(x, sr, float(tr.get("start_s", 0.0)), float(tr.get("duration_s", clip["duration_s"])))
    kind = tr["type"]
    if kind == "mix_noise":
        x = _mix_noise(x, sr, tr["noise"], float(tr.get("noise_offset_s", 0.0)),
                       float(tr["snr_db"]), cache_dir)
    elif kind == "convolve_rir":
        x = _convolve_rir(x, sr, tr["rir"], int(tr.get("rir_channel", 0)), cache_dir)
    elif kind == "clip":
        x = _clip_signal(x, float(tr["threshold"]))
    return _normalize_peak(x, normalize_peak), sr


def _clip_matches(path: Path, clip: dict) -> bool:
    try:
        with wave.open(str(path), "rb") as w:
            ch, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
    except (OSError, wave.Error, EOFError):
        return False
    return (ch == int(clip.get("channels", 1)) and sr == int(clip["sample_rate"])
            and abs(n / sr - float(clip["duration_s"])) <= 0.05)


def fetch_suite(manifest_path=None, out_dir=None, force: bool = False,
                quiet: bool = False) -> list[Path]:
    manifest = SUITE.load_manifest(manifest_path)
    out = Path(out_dir) if out_dir else SUITE.clips_dir_for(manifest)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / ".cache"
    peak = float(manifest.get("normalize_peak", 0.9))
    total = len(manifest["clips"])
    paths: list[Path] = []
    for i, clip in enumerate(manifest["clips"], 1):
        p = out / f"{clip['name']}.wav"
        if not force and p.is_file() and _clip_matches(p, clip):
            if not quiet:
                print(f"[{i}/{total}] {clip['name']}: cached", flush=True)
            paths.append(p)
            continue
        x, sr = build_clip(clip, cache, peak)
        _write_wav(p, x, sr)
        if not quiet:
            src = clip["source"]
            print(f"[{i}/{total}] {clip['name']}: {clip['category']}, "
                  f"{len(x) / sr:.2f} s, {sr} Hz <- {src['dataset_name']} ({src['license']})",
                  flush=True)
        paths.append(p)
    return paths


def check_suite(manifest_path=None, out_dir=None) -> list[str]:
    manifest = SUITE.load_manifest(manifest_path)
    out = Path(out_dir) if out_dir else SUITE.clips_dir_for(manifest)
    problems: list[str] = []
    for clip in manifest["clips"]:
        p = out / f"{clip['name']}.wav"
        if not p.is_file():
            problems.append(f"missing {p}")
        elif not _clip_matches(p, clip):
            problems.append(f"mismatch {p} (expected {clip['duration_s']} s, "
                            f"{clip['sample_rate']} Hz, {clip.get('channels', 1)} ch)")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="suite manifest (default: scripts/eval_suite.json)")
    ap.add_argument("--out-dir", help="where to build the clips (default: eval_clips/)")
    ap.add_argument("--force", action="store_true", help="rebuild every clip")
    ap.add_argument("--check", action="store_true", help="verify the built clips (free)")
    ap.add_argument("--list", action="store_true", help="show clips, sources and licenses (free)")
    ap.add_argument("--json", action="store_true", help="print one JSON summary on the last line")
    a = ap.parse_args(argv)
    try:
        if a.list:
            manifest = SUITE.load_manifest(a.manifest)
            out = Path(a.out_dir) if a.out_dir else SUITE.clips_dir_for(manifest)
            print(SUITE.manifest_summary(manifest, out))
            print()
            print(SUITE.manifest_table(manifest))
            return 0
        if a.check:
            problems = check_suite(a.manifest, a.out_dir)
            if problems:
                for p in problems:
                    print(f"FAIL {p}")
                return 1
            manifest = SUITE.load_manifest(a.manifest)
            out = Path(a.out_dir) if a.out_dir else SUITE.clips_dir_for(manifest)
            print(f"suite ok: {len(manifest['clips'])} clips in {out}")
            return 0
        paths = fetch_suite(a.manifest, a.out_dir, force=a.force)
        manifest = SUITE.load_manifest(a.manifest)
        out = Path(a.out_dir) if a.out_dir else SUITE.clips_dir_for(manifest)
        total_s = sum(c["duration_s"] for c in manifest["clips"])
        print(f"built {len(paths)} clips ({total_s:.1f} s) in {out}")
        if a.json:
            print(json.dumps({
                "out_dir": str(out), "clips": len(paths), "total_s": round(total_s, 2),
                "items": [{"name": c["name"], "category": c["category"],
                           "path": str(out / f"{c['name']}.wav"),
                           "duration_s": c["duration_s"], "sample_rate": c["sample_rate"],
                           "license": c["source"]["license"],
                           "sha256": c["source"]["sha256"]} for c in manifest["clips"]],
            }))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""reuse - the command line client for RE-USE on Modal.

    reuse enhance in.wav out.wav
    reuse enhance in.wav out.wav --preset fast
    reuse enhance in.wav out.wav --start 12 --end 42 --eq voice
    reuse enhance "https://youtube.com/watch?v=..." --out-dir ~/Desktop
    reuse analyze in.wav
    reuse wait <job-id>       # wait for a console job and print its result
    reuse init                # one-command setup (yt-dlp, skills, Modal check)
    reuse doctor
    reuse web

Needs a Modal account signed in on this machine (`modal setup`, or the web
console's "Sign in with Modal" when running `web/dev_server.py --modal`).
Jobs run on the GPU through your account and stop when the command exits.

reuse-server is local-only and never meant to be deployed: `reuse web` is the
local console (127.0.0.1 only), ephemeral `modal run` (`reuse enhance`) is the
only GPU path, and `reuse deploy` / `modal deploy` are disabled unless
REUSE_ALLOW_DEPLOY=1 is set explicitly. `reuse deploy --stop` still stops an
existing deployment.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import functools
import hashlib
import inspect
import json
import math
import os
import plistlib
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import unicodedata
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# the batch cost model lives in one module so the dry-run estimate, the batch
# summary and the audit script cannot drift apart
from batch_cost import (AMP_FACTOR_NONE, DEPLOYED_STARTUP_S, MONO_FACTOR,  # noqa: E402
                        OUTPUT_WARN_GB, RTF_48K, SCALEDOWN_S, STARTUP_S, GPU_PRICE,
                        cpu_seconds, file_gpu_seconds, model_rtf, output_gb,
                        overlap_factor, price_seconds, rtf_at, window_hop)
import youtube as yt  # noqa: E402  (shared YouTube adapter: links in, media files out)


def _version_string() -> str:
    """Package version, plus the commit when running from a checkout.

    This project ships continuously from main, so a bare "0.1.0" cannot
    answer "am I up to date?" - the commit can (git pull when it is not).
    """
    try:
        v = version("reuse-server")
    except PackageNotFoundError:  # running from a checkout without an install
        v = "0.1.0"
    root = Path(__file__).resolve().parent
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if rev.returncode == 0 and rev.stdout.strip():
            v += "+" + rev.stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=5)
            if dirty.stdout.strip():
                v += ".dirty"
    except (OSError, subprocess.SubprocessError):
        pass
    return v


class _VersionAction(argparse.Action):
    """--version stays lazy: the git lookup only runs when asked for."""

    def __init__(self, option_strings, dest=argparse.SUPPRESS,
                 default=argparse.SUPPRESS, help="show the version and exit"):
        super().__init__(option_strings, dest, nargs=0, default=default, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"reuse {_version_string()}")
        parser.exit()

PRESETS = {
    # quality: best-fidelity shape - adaptive rate, 24 s context-padded windows
    "quality": dict(sr=0, window=24.0),
    # fast: the cheap rate for band-limited speech. Windows stay auto (up to
    # 30 s): pinning 12/6 s costs ~6 dB SI-SDR and more passes (context
    # windowing: 12 s window = 2.0 passes vs 1.36 at 30 s).
    "fast": dict(sr=32000),
}


def _secs(s: str) -> float:
    v = float(s)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return v


def _throughput(audio_s: float, wall: float) -> str:
    """' · 4.2 audio-min in 40 s (6.3x realtime)', only from real numbers."""
    if not audio_s or wall <= 0:
        return ""
    span = f"{audio_s / 60:.1f} audio-min" if audio_s >= 120 else f"{audio_s:.0f} s audio"
    return f" · {span} in {_fmt_s(wall)} ({audio_s / wall:.1f}x realtime)"


def _retry_policy() -> dict:
    """Idempotent one-file calls may retry a transient container failure."""
    try:
        from modal import Retries
    except ImportError:  # tests / tooling without the SDK: nothing to configure
        return {}
    return dict(retries=Retries(max_retries=2, initial_delay=2.0, backoff_coefficient=2.0))


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _deployed_mode(args) -> bool:
    """Run against the deployed app (GPU memory snapshot): --deployed or REUSE_DEPLOYED=1."""
    return bool(getattr(args, "deployed", False)) or _env_flag("REUSE_DEPLOYED")


ALLOW_DEPLOY_ENV = "REUSE_ALLOW_DEPLOY"


def _deploy_allowed() -> bool:
    """reuse-server is local-only: deploying requires an explicit opt-in."""
    return _env_flag(ALLOW_DEPLOY_ENV)


CONFIG_ENV = "REUSE_CONFIG"
DEFAULT_CONFIG = Path("~/.config/reuse/config.toml")
_CONFIG_KEYS = (
    "preset", "sr", "window", "hop", "amp", "gpu", "mono", "no_silence_skip",
    "out_ext", "out_dir", "preserve_tree", "skip_existing", "trust_existing",
    "parallel", "deployed", "loudness", "true_peak", "eq", "progress",
)
_CONFIG_BOOLS = ("mono", "no_silence_skip", "preserve_tree", "skip_existing",
                 "trust_existing", "deployed", "progress")


def _config_path() -> Path:
    raw = os.environ.get(CONFIG_ENV)
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config" / "reuse" / "config.toml"


def _load_config() -> dict:
    """Read defaults from ~/.config/reuse/config.toml (or REUSE_CONFIG).

    Missing default file is silent; a missing explicit REUSE_CONFIG warns. An
    unreadable/invalid file raises ValueError so the CLI can exit 2 with a
    clear message; unknown keys warn and are ignored (forward compatibility).
    """
    path = _config_path()
    explicit = bool(os.environ.get(CONFIG_ENV))
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if explicit:
            print(f"warning: {CONFIG_ENV}={path} does not exist - using defaults",
                  file=sys.stderr)
        return {}
    except OSError as e:
        print(f"warning: cannot read config {path}: {e}", file=sys.stderr)
        return {}
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        print("warning: reading config.toml needs Python 3.11+ - ignoring config",
              file=sys.stderr)
        return {}
    try:
        data = tomllib.loads(text)
    except Exception as e:
        raise ValueError(f"invalid config {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"invalid config {path}: expected a TOML table")
    cfg: dict = {}
    for key, value in data.items():
        if key not in _CONFIG_KEYS:
            print(f"warning: unknown config key '{key}' in {path} - ignored", file=sys.stderr)
            continue
        if key in _CONFIG_BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"config {path}: '{key}' must be true or false")
            cfg[key] = value
        elif key == "preset":
            if value not in PRESETS:
                raise ValueError(f"config {path}: 'preset' must be one of {', '.join(PRESETS)}")
            cfg[key] = value
        elif key == "amp":
            if value not in ("bf16", "none"):
                raise ValueError(f"config {path}: 'amp' must be 'bf16' or 'none'")
            cfg[key] = value
        elif key == "gpu":
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"config {path}: 'gpu' must be a non-empty string")
            cfg[key] = value.strip()
        elif key == "out_ext":
            if value not in ("flac", "wav", "mp3", "m4a", "mp4"):
                raise ValueError(f"config {path}: 'out_ext' must be one of flac, wav, mp3, m4a, mp4")
            cfg[key] = value
        elif key == "out_dir":
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"config {path}: 'out_dir' must be a non-empty string")
            cfg[key] = value
        elif key in ("sr", "parallel"):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"config {path}: '{key}' must be an integer")
            if key == "sr" and value != 0 and not 8000 <= value <= 48000:
                raise ValueError(f"config {path}: 'sr' must be 0 or between 8000 and 48000")
            if key == "parallel" and value < 1:
                raise ValueError(f"config {path}: 'parallel' must be >= 1")
            cfg[key] = value
        elif key in ("window", "hop"):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"config {path}: '{key}' must be a finite number")
            if value < 0 or value > 30:
                raise ValueError(f"config {path}: '{key}' must be between 0 and 30 seconds")
            cfg[key] = float(value)
        elif key == "loudness":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"config {path}: 'loudness' must be a finite number")
            if not LOUDNESS_RANGE[0] <= value <= LOUDNESS_RANGE[1]:
                raise ValueError(f"config {path}: 'loudness' must be between "
                                 f"{LOUDNESS_RANGE[0]:g} and {LOUDNESS_RANGE[1]:g} LUFS")
            cfg[key] = float(value)
        elif key == "true_peak":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"config {path}: 'true_peak' must be a finite number")
            if not TRUE_PEAK_RANGE[0] <= value <= TRUE_PEAK_RANGE[1]:
                raise ValueError(f"config {path}: 'true_peak' must be between "
                                 f"{TRUE_PEAK_RANGE[0]:g} and {TRUE_PEAK_RANGE[1]:g} dBTP")
            cfg[key] = float(value)
        elif key == "eq":
            if not isinstance(value, str) or value not in EQ_PRESETS:
                raise ValueError(f"config {path}: 'eq' must be one of {', '.join(EQ_PRESETS)}")
            cfg[key] = value
    return cfg


def _apply_config(args, cfg: dict, *, watch: bool = False) -> None:
    """Fill unset CLI options from config defaults; explicit CLI flags win."""
    preset_cli = getattr(args, "preset", None) is not None
    if not preset_cli and "preset" in cfg:
        args.preset = cfg["preset"]
    if getattr(args, "sr", None) is None and "sr" in cfg and not preset_cli:
        args.sr = cfg["sr"]
    if getattr(args, "window", None) is None and "window" in cfg and not preset_cli:
        args.window = cfg["window"]
    if getattr(args, "hop", None) is None and "hop" in cfg and not preset_cli:
        args.hop = cfg["hop"]
    if getattr(args, "amp", None) is None:
        args.amp = cfg.get("amp", "bf16")
    if getattr(args, "gpu", None) is None:
        args.gpu = cfg.get("gpu", "L40S")
    if cfg.get("mono"):
        args.mono = True
    if cfg.get("no_silence_skip"):
        args.no_silence_skip = True
    if getattr(args, "out_ext", None) is None and "out_ext" in cfg:
        args.out_ext = cfg["out_ext"]
    if not watch:
        if getattr(args, "preserve_tree", None) is None and "preserve_tree" in cfg:
            args.preserve_tree = cfg["preserve_tree"]
        if getattr(args, "skip_existing", None) is None and "skip_existing" in cfg:
            args.skip_existing = cfg["skip_existing"]
        if cfg.get("trust_existing"):
            args.trust_existing = True
    if getattr(args, "parallel", None) is None and "parallel" in cfg:
        args.parallel = cfg["parallel"]
    if cfg.get("deployed"):
        args.deployed = True
    if getattr(args, "loudness", None) is None and "loudness" in cfg:
        args.loudness = cfg["loudness"]
    if getattr(args, "true_peak", None) is None and "true_peak" in cfg:
        args.true_peak = cfg["true_peak"]
    if getattr(args, "eq", None) is None and "eq" in cfg:
        args.eq = cfg["eq"]
    if getattr(args, "out_dir", None) is None and "out_dir" in cfg:
        args.out_dir = str(Path(cfg["out_dir"]).expanduser())
    if cfg.get("progress"):
        args.progress = True


def _short_err(e: Exception) -> str:
    stderr = getattr(e, "stderr", None)
    if stderr:
        text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else str(stderr)
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if lines:
            return lines[-1]
    return type(e).__name__


def _bar(frac: float, width: int = 24) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(frac * width)
    return "\u2588" * n + "\u2591" * (width - n)


def _fmt_s(x: float) -> str:
    return f"{x:.0f} s" if x < 120 else f"{x / 60:.1f} min"


_GPU_PRICE = GPU_PRICE  # legacy name: the single-file path prices with it
APP_NAME = "reuse-server"  # modal_app.py's App name: `reuse deploy` (disabled by default) and the snapshot path

_ANALYZE_LIMIT = 50       # content checks per file: sample bigger batches instead
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".3gp",
               ".flv", ".wmv", ".mpg", ".mpeg"}
_VIDEO_CONTAINERS = _VIDEO_EXTS
_FOLDER_VIDEO_EXTS = _VIDEO_EXTS - {".ts"}  # .ts is also a TypeScript source file
_MAX_CHANNELS = {"mp3": 2, "m4a": 8, "mp4": 8}


def _channel_error(ext: str, channels: int, mono: bool) -> str | None:
    """An encoder ceiling that is a local fact: fail before paying for a container."""
    if mono:
        return None
    max_ch = _MAX_CHANNELS.get(ext)
    if max_ch and channels > max_ch:
        alt = "flac or m4a" if ext == "mp3" else "flac"
        return f"{ext} supports at most {max_ch} channels - use --mono, {alt}"
    return None


def _dual_mono(path: Path, threshold_db: float = -50.0, seconds: float | None = None,
               channels: int = 2) -> bool | None:
    """True when every channel carries channel 0's signal (dual/multi mono).

    `seconds` bounds the check to the first N seconds of a long file; the
    margin matches the server's own test (`pipeline._dual_mono_raw`), so the
    estimate and the run agree on which files get processed once.
    """
    if channels < 2:
        return None
    expr = "abs(val(0)-val(1))"
    for c in range(2, channels):  # max() takes two arguments: fold them
        expr = f"max({expr},abs(val(0)-val({c})))"
    cmd = ["ffmpeg", "-nostats", "-v", "info"]
    if seconds:
        cmd += ["-t", f"{seconds:g}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-af",
            f"aeval=exprs='{expr}':c=mono,volumedetect", "-f", "null", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None  # missing/hung ffmpeg must not take the whole analyze down
    for line in r.stderr.splitlines():
        if "max_volume" not in line:
            continue
        value = line.split("max_volume:")[-1].strip().split(" ")[0]
        try:
            db = float(value)
        except ValueError:  # "-inf": channels cancel exactly
            return True
        return db <= threshold_db
    return None


def _audio_duration(path: Path) -> float | None:
    """Audio-stream length of a video container (the picture is often longer)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=duration:format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    streams = d.get("streams") or []
    for raw in (streams[0].get("duration") if streams else None,
                (d.get("format") or {}).get("duration")):
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def _has_video(path: Path) -> bool:
    """A real video stream (not cover art): what --out-ext mp4 needs."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
             "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return True  # cannot tell: let the server decide rather than refuse a video
    return bool(r.stdout.strip())


@functools.lru_cache(maxsize=32)
def _ffmpeg_can_write(ext: str) -> bool:
    """Can ffmpeg's CLI write this output extension? A local fact, checked before launch."""
    try:
        with tempfile.TemporaryDirectory(prefix="reuse-fmt-") as d:
            probe_path = Path(d) / f"probe.{ext}"
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                 "-t", "0.01", "-y", str(probe_path)],
                capture_output=True, text=True, timeout=30)
            return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return True  # cannot tell: let the real encode decide


@functools.lru_cache(maxsize=1)
def _ffmpeg_encoders() -> frozenset[str] | None:
    """Encoder names this ffmpeg build has, or None when it cannot be read."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    names = set()
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*[VAS][.A-Z]{5}\s+(\S+)", line)
        if m and m.group(1) != "=":
            names.add(m.group(1))
    return frozenset(names)


def _estimate_plan(files: list[Path], cfg: dict, args, durations: dict | None = None,
                   single: bool | None = None, probed: dict[Path, dict] | None = None,
                   content: bool = False) -> dict:
    """Price a batch with the shared model: probe, pick buckets, sum GPU/CPU/output.

    Shared by `_estimate` (the dry run) and `_run_batch` (the summary's
    `estimated_gpu_seconds`), so the quote and the recorded actuals use the
    same arithmetic. Raises ValueError when REUSE_BATCH_MB is invalid.
    `probed` supplies metadata for files that are not on disk yet (a YouTube
    dry run): duration_s, channels, rate, has_video and identical.
    `content` keeps the full content analysis (speech metrics) for the dry
    run's warnings; the batch summary only needs the rate.
    """
    from reuse_core.audio import analyze, probe, recommend_sr

    known = probed or {}
    if single is None:
        single = durations is not None  # the single-file path always passes them
    ext = (getattr(args, "out_ext", None) or "flac").lower()
    amp = getattr(args, "amp", "bf16")
    if single:
        max_bytes = 256 * 1048576  # one file is one group whatever the budget
    else:
        max_bytes = _max_group_bytes()

    bad: list[Path] = []
    secs: dict[Path, float] = {}
    chans: dict[Path, int] = {}
    for f in files:
        if f in known:
            dur = max(0.0, float(known[f].get("duration_s") or 0.0))
            chans[f] = max(1, int(known[f].get("channels") or 2))
        else:
            try:
                info = probe(f)
            except Exception:
                bad.append(f)
                continue
            dur = max(0.0, float(info.duration_s))
            if f.suffix.lower() in _VIDEO_CONTAINERS:
                dur = _audio_duration(f) or dur  # keep the audio track, not the picture
            chans[f] = max(1, int(info.channels))
        expect = durations.get(f) if durations is not None else None
        secs[f] = max(0.0, float(expect)) if expect is not None else \
            max(0.0, min(args.end or dur, dur) - args.start)

    # predicted processing rate: explicit --sr, else the recommend_sr rule
    rates: dict[Path, int] = {}
    sampled = False
    n_analyzed = 0
    analysis: dict[Path, dict] = {}
    if cfg["sr"]:
        rates = {f: int(cfg["sr"]) for f in secs}
    else:
        picks = list(secs)
        sample = picks
        if len(picks) > _ANALYZE_LIMIT:  # one decode per file is not free on a big folder
            step = len(picks) / _ANALYZE_LIMIT
            sample = [picks[int(i * step)] for i in range(_ANALYZE_LIMIT)]
            sampled = True
        decided: dict[Path, int] = {}
        for f in sample:
            if f in known and known[f].get("rate"):
                decided[f] = int(known[f]["rate"])
                continue
            try:
                if content and f not in known:
                    span = min(30.0, secs[f]) if secs[f] > 0 else 30.0
                    a = analyze(f, max_seconds=span, start=args.start)
                    analysis[f] = a
                else:
                    a = analyze(f, max_seconds=30.0, speech=False)
                decided[f] = int(recommend_sr(a)[0])
            except Exception:
                decided[f] = 48000  # unanalyzable content: price the safe rate
        n_analyzed = len(sample)
        if sampled:
            common = max(set(decided.values()), key=list(decided.values()).count)
            rates = {f: decided.get(f, common) for f in secs}
        else:
            rates = decided

    # one pass: mono output, a mono file, or identical channels anywhere
    identical: dict[Path, bool | None] = {}
    for f, c in chans.items():
        if c < 2 or args.mono:
            continue
        if f in known:
            identical[f] = bool(known[f].get("identical", False))
            continue
        identical[f] = _dual_mono(f, seconds=30.0, channels=c)
    one_pass = {f: bool(args.mono) or chans[f] == 1 or bool(identical.get(f)) for f in secs}

    gpu_s = cpu_s = out_gb = 0.0
    work: dict[Path, float] = {}  # GPU + CPU seconds this file takes
    buckets: dict[tuple[bool, int], dict] = {}
    per_file: dict[Path, dict] = {}
    for f, s in secs.items():
        rate = rates[f]
        out_ch = 1 if args.mono else chans[f]
        eff_ch = 1 if one_pass[f] else out_ch
        f_gpu = file_gpu_seconds(s, rate, eff_ch, amp, cfg["window"], cfg["hop"])
        f_cpu = cpu_seconds(s, 1, ext)
        gpu_s += f_gpu
        cpu_s += f_cpu
        work[f] = f_gpu + f_cpu
        out_gb += output_gb(s, out_ch, rate, ext)
        per_file[f] = {"audio_s": s, "rate": rate, "channels": eff_ch,
                       "overlap": overlap_factor(cfg["window"], cfg["hop"], s),
                       "gpu_s": f_gpu, "cpu_s": f_cpu}
        b = buckets.setdefault((one_pass[f], rate),
                               {"files": 0, "audio_s": 0.0, "gpu_s": 0.0, "channels": 0})
        b["files"] += 1
        b["audio_s"] += s
        b["gpu_s"] += f_gpu
        b["channels"] = max(b["channels"], 1 if args.mono else chans[f])
    audio_s = sum(secs.values())
    return {
        "bad": bad, "secs": secs, "chans": chans, "rates": rates,
        "identical": identical, "one_pass": one_pass, "work": work,
        "buckets": buckets, "per_file": per_file, "gpu_s": gpu_s,
        "cpu_s": cpu_s, "out_gb": out_gb, "audio_s": audio_s,
        "sampled": sampled, "n_analyzed": n_analyzed, "ext": ext,
        "amp": amp, "max_bytes": max_bytes, "single": single,
        "analysis": analysis,
    }


def _estimate(files: list[Path], cfg: dict, args, durations: dict | None = None,
              single: bool | None = None, probed: dict[Path, dict] | None = None,
              skipped: int = 0) -> int:
    """Dry run: what a batch would cost, without launching anything.

    Prices each file in its own bucket - `(one pass?, predicted rate)` - using
    what the run will actually do: mono files and identical-channel files cost
    one pass, `--sr 0` picks 32 kHz for band-limited content, an automatic
    window follows the file's length. Wall and cost include a container
    startup per group/file, the per-file CPU work and the group cap on
    `--parallel`, so the dry run and the summary price the same work. Above
    `_ANALYZE_LIMIT` files the content checks run on an evenly spaced sample
    and the unsampled files are priced at the sample's most common rate.
    With `--deployed` / `REUSE_DEPLOYED=1` the startup is the deployed
    snapshot constant instead of the ephemeral `modal run` one. `probed`
    prices files that are not on disk yet (a YouTube dry run).
    """
    as_json = getattr(args, "json", False)
    try:
        plan = _estimate_plan(files, cfg, args, durations=durations, single=single,
                              probed=probed, content=True)
    except ValueError as e:
        msg = str(e)
        print(f"error: {msg}", file=sys.stderr)
        if as_json:
            print(json.dumps({"dry_run": True, "files": len(files), "error": msg}))
        return 2
    bad = plan["bad"]
    secs = plan["secs"]
    chans = plan["chans"]
    identical = plan["identical"]
    work = plan["work"]
    buckets = plan["buckets"]
    gpu_s = plan["gpu_s"]
    cpu_s = plan["cpu_s"]
    out_gb = plan["out_gb"]
    audio_s = plan["audio_s"]
    sampled = plan["sampled"]
    n_analyzed = plan["n_analyzed"]
    ext = plan["ext"]
    max_bytes = plan["max_bytes"]
    single = plan["single"]

    if not args.mono:
        for f in secs:
            msg = _channel_error(ext, chans[f], False)
            if msg:
                print(f"error: {msg} ({f.name})", file=sys.stderr)
                if as_json:
                    print(json.dumps({"dry_run": True, "files": len(files),
                                      "audio_seconds": round(audio_s, 1),
                                      "unreadable": [str(f) for f in bad], "error": msg}))
                return 2

    if files and audio_s <= 0:
        msg = (f"0 s of estimated audio from {len(files)} file(s) - check --start/--end "
               f"and that the files are readable")
        print(f"error: {msg}", file=sys.stderr)
        if as_json:
            print(json.dumps({"dry_run": True, "files": len(files), "audio_seconds": 0.0,
                              "unreadable": [str(f) for f in bad], "error": msg}))
        return 2

    if cfg["window"] <= 0 and cfg["hop"] > 0:
        for f in secs:
            w, _ = window_hop(0, cfg["hop"], secs[f])
            if cfg["hop"] > w:
                msg = (f"hop ({cfg['hop']:g} s) must not exceed the automatic window "
                       f"({w:g} s) for {f.name}")
                print(f"error: {msg}", file=sys.stderr)
                if as_json:
                    print(json.dumps({"dry_run": True, "files": len(files),
                                      "audio_seconds": round(audio_s, 1),
                                      "unreadable": [str(f) for f in bad], "error": msg}))
                return 2

    if ext == "mp4":
        audio_only = []
        for f in secs:
            if probed and f in probed:
                has_video = bool(probed[f].get("has_video"))
            else:
                has_video = _has_video(f)
            if not has_video:
                audio_only.append(f)
        if audio_only:
            names = ", ".join(f.name for f in audio_only[:3])
            if len(audio_only) > 3:
                names += ", ..."
            msg = f"--out-ext mp4 needs a video stream; audio-only input(s): {names}"
            print(f"error: {msg}", file=sys.stderr)
            if as_json:
                print(json.dumps({"dry_run": True, "files": len(files),
                                  "audio_seconds": round(audio_s, 1),
                                  "unreadable": [str(f) for f in bad],
                                  "audio_only": [str(f) for f in audio_only], "error": msg}))
            return 2

    # the runner caps fan-out at 10 containers and at a group's file count
    parallel = max(1, min(getattr(args, "parallel", 1) or 1, 10))
    if single:
        parallel = 1
    readable = [f for f in files if f in work]
    groups = list(_groups(readable, max_bytes))
    n_groups = len(groups)
    biggest_group = max((len(g) for g in groups), default=1)
    parallel_eff = min(parallel, biggest_group)
    # a group runs in one container, or in min(parallel, group size) of them, and
    # each container is reused for the files it holds: startup is paid per group
    # per container, and the wall time of a group is its startup plus its
    # longest file or its even share of the work
    containers = sum(min(parallel, len(g)) for g in groups)
    deployed = _deployed_mode(args)
    startup_unit = DEPLOYED_STARTUP_S if deployed else STARTUP_S
    startup_s = startup_unit * containers
    wall = 0.0
    for g in groups:
        w = [work[f] for f in g]
        wall += startup_unit + max(max(w, default=0.0), sum(w) / min(parallel, len(g)))
    cost = price_seconds(gpu_s + cpu_s + startup_s, getattr(args, "gpu", "L40S"))
    dual_n = sum(1 for v in identical.values() if v)

    # content-aware warnings: speech vs non-speech estimate on a bounded sample
    analysis = plan.get("analysis") or {}
    readable = [f for f in files if f in work]
    content_sample = readable
    content_sampled = False
    if len(readable) > _ANALYZE_LIMIT:
        step = len(readable) / _ANALYZE_LIMIT
        content_sample = [readable[int(i * step)] for i in range(_ANALYZE_LIMIT)]
        content_sampled = True
    content_checked = 0
    content_warnings: list[dict] = []
    if readable:
        from reuse_core.audio import analyze
        for f in content_sample:
            if probed and f in probed:
                continue
            a = analysis.get(f)
            if a is None:
                try:
                    span = min(30.0, secs[f]) if secs[f] > 0 else 30.0
                    a = analyze(f, max_seconds=span, start=getattr(args, "start", 0.0))
                except Exception:
                    continue
            content_checked += 1
            rep = _content_report(a, secs[f], offset=getattr(args, "start", 0.0))
            if rep["content_warning"]:
                content_warnings.append({
                    "file": str(f),
                    **{k: rep[k] for k in ("speech_ratio", "speech_seconds",
                                           "non_speech_seconds", "speech_start_s",
                                           "speech_end_s", "speech_segments",
                                           "analyzed_seconds", "suggested_crop")},
                    "message": rep["content_warning"],
                })

    ordered = sorted(buckets.items(), key=lambda kv: -kv[1]["audio_s"])
    if as_json:
        print(json.dumps({
            "dry_run": True, "files": len(files), "skipped": skipped,
            "unreadable": [str(f) for f in bad],
            "audio_seconds": round(audio_s, 1),
            "settings": {"sr": cfg["sr"] or 48000, "sr_requested": cfg["sr"],
                         "mono": bool(args.mono), "amp": args.amp,
                         "window": cfg["window"], "hop": cfg["hop"], "gpu": args.gpu,
                         "out_ext": ext,
                         "loudness": getattr(args, "loudness", None),
                         "true_peak": getattr(args, "true_peak", None)},
            "gpu_seconds": round(gpu_s, 1), "cpu_seconds": round(cpu_s, 1),
            "startup_seconds": round(startup_s, 1), "cost_usd": round(cost, 3),
            "wall_seconds": round(wall, 1), "parallel": parallel,
            "parallel_effective": parallel_eff, "containers": containers,
            "groups": n_groups, "output_gb": round(out_gb, 3),
            "dual_mono_files": dual_n, "deployed": deployed,
            "content_checked": content_checked, "content_sampled": content_sampled,
            "content_warnings": content_warnings,
            "buckets": [{"rate": rate, "one_pass": one, "files": b["files"],
                         "audio_seconds": round(b["audio_s"], 1),
                         "gpu_seconds": round(b["gpu_s"], 1)}
                        for (one, rate), b in ordered],
        }))
        return 0

    h, rem = divmod(int(audio_s), 3600)
    print(f"dry run: {len(files)} file(s) · {h} h {rem // 60:02d} min audio"
          + (f" · {skipped} skipped" if skipped else "")
          + (f" · {dual_n} dual-mono" if dual_n else "")
          + (f" · {len(bad)} unreadable" if bad else ""))
    loud_txt = ""
    if getattr(args, "loudness", None) is not None:
        tp = getattr(args, "true_peak", None)
        tp = DEFAULT_TRUE_PEAK if tp is None else tp
        loud_txt = f" · loudness {args.loudness:g} LUFS / {tp:g} dBTP"
    print(f"settings: {cfg['sr'] or 'auto'} Hz · {'mono' if args.mono else 'per channel'}"
          f" · amp {args.amp} · window/hop "
          f"{cfg['window'] or 'auto'}/{cfg['hop'] or 'auto'} s · {args.gpu}{loud_txt}")
    if sampled:
        print(f"note: sampled {n_analyzed} of {len(files)} files for the content rate")
    print("buckets:")
    for (one, rate), b in ordered:
        kind = "1 pass" if one else f"{b['channels']} ch"
        share = b["gpu_s"] / max(gpu_s, 1e-9) * 100
        print(f"  {rate / 1000:5g} kHz · {kind:6s} · {b['audio_s'] / 60:6.1f} min · "
              f"{b['files']:3d} file(s) · {share:3.0f}% of GPU")
    print(f"estimate: ~{gpu_s / 60:.1f} GPU-min ≈ ${cost:.2f} · wall ~{wall / 60:.1f} min"
          f" (parallel {parallel})")
    if parallel > 1 and parallel_eff < parallel:
        print(f"note: REUSE_BATCH_MB={max_bytes // 1048576} MB limits a group to "
              f"{biggest_group} file(s), so only {parallel_eff} of {parallel} "
              f"containers can run at once")
    if startup_s:
        print(f"startup: {startup_unit:.0f} s × {containers} container(s) = "
              f"{_fmt_s(startup_s)} ({startup_s / max(gpu_s + cpu_s + startup_s, 1e-9) * 100:.0f}% "
              f"of the bill)")
    if deployed:
        print(f"note: deployed snapshot app - startup {DEPLOYED_STARTUP_S:.0f} s per container; "
              f"Modal also bills up to {SCALEDOWN_S:.0f} s scaledown idle after the last call")
    print(f"output: ~{out_gb:.2f} GB as {ext}"
          + (f" · {out_gb / max(audio_s / 3600, 1e-9):.2f} GB per audio-hour" if audio_s else ""))
    if out_gb > OUTPUT_WARN_GB:
        print(f"warning: ~{out_gb:.0f} GB of output - check the free space in the output folder",
              file=sys.stderr)
    if single and getattr(args, "parallel", 1) > 1:
        print("note: --parallel is batch-only; this run uses one container")
    if not cfg["sr"]:
        print("note: --sr 0 picks the rate from content (the buckets above show what each costs)")
    if getattr(args, "loudness", None) is not None:
        print("note: --loudness runs locally after the GPU pass (not in this estimate)")
    if content_sampled:
        print(f"note: content checks sampled {content_checked} of {len(readable)} files")
    for item in content_warnings:
        print(f"warning: {Path(item['file']).name}: {item['message']}", file=sys.stderr)
    if content_checked:
        print(f"content: {content_checked} file(s) checked, {len(content_warnings)} flagged")
    print("nothing was launched (remove --dry-run to run)")
    return 0


def _require_engine() -> bool:
    """A missing bundled engine should read as a fix, not a traceback."""
    try:
        import reuse_core  # noqa: F401
        return True
    except Exception:
        print("error: the bundled audio engine (reuse_core) could not be imported.\n"
              "  From a reuse-server checkout:  pip install -e .\n"
              "  Or reinstall from git:         pip install --force-reinstall "
              "git+https://github.com/Timmy6942025/reuse-server",
              file=sys.stderr)
        return False


MOSTLY_NON_SPEECH_RATIO = 0.25   # below this, warn: RE-USE may silence most of the file
CONTENT_EDGE_MIN_S = 1.0         # non-speech intro/outro shorter than this is not worth a warning
CONTENT_EDGE_NOISY_DBFS = -55.0  # silent edges are croppable but not "noisy"; above this is audible
CONTENT_MIN_ANALYZE_S = 1.0      # shorter clips are too short to call "no speech"
CONTENT_EDGE_SPEECH_MAX = 0.25   # an edge with this much speech-like audio is not a noisy intro/outro


def _floor_tenth(value: float) -> float:
    """Round a crop start down to 0.1 s so it never cuts detected speech."""
    return math.floor(float(value) * 10.0 + 1e-9) / 10.0


def _ceil_tenth(value: float) -> float:
    """Round a crop end up to 0.1 s so it never cuts detected speech."""
    return math.ceil(float(value) * 10.0 - 1e-9) / 10.0


def _content_report(a: dict, duration_s: float, offset: float = 0.0) -> dict:
    """Turn `analyze()` speech metrics into JSON fields, a warning and a crop hint.

    `duration_s` is the length of the analyzed range (the crop when --start/--end
    is used) and `offset` is where that range starts in the file, so speech
    times and suggested --start/--end crops are reported in file time. A warning
    fires when the file is mostly non-speech, when no speech is detected (clips
    of at least CONTENT_MIN_ANALYZE_S; shorter clips are not flagged), or when
    an audible non-speech intro/outro is at least CONTENT_EDGE_MIN_S long and
    not speech-like. Silent edges are not flagged as noisy, and a suggested crop
    always covers every detected speech segment (bounds are rounded outward to
    0.1 s) so it never cuts detected speech.
    """
    offset = float(offset or 0.0)
    analyzed = float(a.get("analyzed_seconds") or 0.0)
    ratio = float(a.get("speech_ratio") or 0.0)
    speech_s = float(a.get("speech_seconds") or 0.0)
    non_speech_s = float(a.get("non_speech_seconds") or 0.0)
    start = a.get("speech_start_s")
    end = a.get("speech_end_s")
    intro_db = a.get("intro_dbfs")
    outro_db = a.get("outro_dbfs")
    intro_speech = a.get("intro_speech_ratio")
    outro_speech = a.get("outro_speech_ratio")
    segments = a.get("speech_segments") or []
    whole = duration_s <= analyzed + 0.5
    span_txt = f"{analyzed:.1f} s" if analyzed < 10 else f"{analyzed:.0f} s"
    window = f"the analyzed {span_txt}" if analyzed else "the analyzed window"
    crop = None
    warning = None
    if speech_s < 0.1 or ratio <= 0.0:
        if analyzed >= CONTENT_MIN_ANALYZE_S:
            warning = (f"no speech detected in {window} - RE-USE is a speech enhancer and may "
                       "silence this file; check it before spending GPU time")
    elif ratio < MOSTLY_NON_SPEECH_RATIO:
        # crop to the full detected speech span, never to a subset that would
        # cut other detected speech; skip the crop when speech is spread out
        if segments:
            first_start = float(segments[0][0])
            last_end = float(segments[-1][1])
            span = last_end - first_start
            if span >= 0.5 and span <= max(2.0 * speech_s, speech_s + 2.0):
                crop = {"start": _floor_tenth(first_start + offset),
                        "end": min(_ceil_tenth(last_end + offset), duration_s + offset)}
        if crop:
            warning = (f"mostly non-speech ({ratio * 100:.0f}% speech-like in {window}): "
                       "RE-USE is a speech enhancer and may silence music, rain or noise; "
                       f"crop to speech: --start {crop['start']:g} --end {crop['end']:g}")
        else:
            warning = (f"mostly non-speech ({ratio * 100:.0f}% speech-like in {window}): "
                       "RE-USE is a speech enhancer and may silence music, rain or noise; "
                       "check the file before spending GPU time")
    else:
        intro = float(start) if start is not None else 0.0
        outro = (duration_s - float(end)) if (whole and end is not None) else 0.0
        speech_span = (float(end) - float(start)) if (start is not None and end is not None) else 0.0
        noisy_intro = (intro >= CONTENT_EDGE_MIN_S and intro_db is not None
                       and float(intro_db) > CONTENT_EDGE_NOISY_DBFS
                       and (intro_speech is None or float(intro_speech) < CONTENT_EDGE_SPEECH_MAX))
        noisy_outro = (whole and outro >= CONTENT_EDGE_MIN_S and outro_db is not None
                       and float(outro_db) > CONTENT_EDGE_NOISY_DBFS
                       and (outro_speech is None or float(outro_speech) < CONTENT_EDGE_SPEECH_MAX))
        if noisy_intro or noisy_outro:
            crop_start = _floor_tenth(start + offset) if start is not None else None
            crop_end = _ceil_tenth(end + offset) if (whole and end is not None) else None
            if crop_end is not None:
                crop_end = min(crop_end, duration_s + offset)
            if (speech_span >= CONTENT_EDGE_MIN_S and crop_start is not None
                    and (crop_end is None or crop_end > crop_start + 0.5)):
                crop = {"start": crop_start, "end": crop_end}
            parts = []
            if noisy_intro:
                parts.append(f"{intro:.1f} s before")
            if noisy_outro:
                parts.append(f"{outro:.1f} s after")
            hint = f"--start {crop['start']:g}" if crop else ""
            if crop and crop.get("end") is not None:
                hint += f" --end {crop['end']:g}"
            warning = (f"non-speech intro/outro ({', '.join(parts)}): RE-USE may suppress it; "
                       + (f"crop to speech: {hint}" if hint else "check the file before spending GPU time"))
    return {
        "speech_ratio": round(ratio, 3),
        "speech_seconds": round(speech_s, 2),
        "non_speech_seconds": round(non_speech_s, 2),
        "speech_start_s": round(float(start) + offset, 2) if start is not None else None,
        "speech_end_s": round(float(end) + offset, 2) if end is not None else None,
        "speech_segments": ([[round(float(s) + offset, 2), round(float(e) + offset, 2)]
                             for s, e in segments] if offset else segments),
        "analyzed_seconds": round(analyzed, 2),
        "content_warning": warning,
        "suggested_crop": crop,
    }


LOUDNESS_RANGE = (-70.0, -5.0)   # ffmpeg loudnorm/ebur128 usable integrated range
TRUE_PEAK_RANGE = (-9.0, 0.0)    # dBTP; alimiter supports down to -24 dB
DEFAULT_TRUE_PEAK = -1.0
LOUDNESS_SILENT_LUFS = -69.0     # ebur128 reports -70 for silence / clips under 400 ms
LOUDNESS_MAX_ATTEMPTS = 8        # gain/limit iterations before reporting non-convergence
LOUDNESS_TOLERANCE_LU = 0.3      # target tolerance; ebur128 reports 0.1 LU resolution
LOUDNESS_LIMIT_HEADROOM_DB = 0.3  # limiter headroom so measured true peak lands under the ceiling
LOUDNESS_MIN_SLOPE = 0.04        # LU per dB of gain; below this the target is unreachable
LOUDNESS_MAX_GAIN_STEP_DB = 12.0  # cap one gain correction when the limiter compresses
_LOUDNESS_CODECS = {
    "wav": ["-c:a", "pcm_f32le"],
    "flac": ["-c:a", "flac"],
    "mp3": ["-c:a", "libmp3lame"],
    "m4a": ["-c:a", "aac"],
    "aac": ["-c:a", "aac"],
    "ogg": ["-c:a", "libvorbis"],
    "opus": ["-c:a", "libopus"],
}
_LOUDNESS_ENTRY_KEYS = ("input_lufs", "input_tp_dbtp", "output_lufs", "output_tp_dbtp",
                        "loudness_target", "true_peak_target", "loudness_gain_db",
                        "loudness_limited", "loudness_attempts", "loudness_skipped",
                        "loudness_ok", "loudness_warning")


def _parse_ebur128(text: str) -> tuple[float | None, float | None]:
    """Last integrated loudness (LUFS) and true peak (dBTP) in ebur128 output."""
    lufs = tp = None
    for m in re.finditer(r"^\s*I:\s+(-?[0-9.]+|-inf)\s+LUFS", text, re.M | re.I):
        lufs = None if m.group(1).lower() == "-inf" else float(m.group(1))
    for m in re.finditer(r"^\s*Peak:\s+(-?[0-9.]+|-inf)\s+dBFS", text, re.M | re.I):
        tp = None if m.group(1).lower() == "-inf" else float(m.group(1))
    return lufs, tp


def _measure_loudness(path: Path, *, start: float = 0.0,
                      duration: float | None = None) -> dict:
    """Measure integrated loudness and true peak with ffmpeg's ebur128 filter."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info"]
    if start > 0:
        cmd += ["-ss", f"{start:g}"]
    if duration is not None and duration > 0:
        cmd += ["-t", f"{duration:g}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"ffmpeg ebur128 failed: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg ebur128 failed: {r.stderr.strip()[-300:]}")
    lufs, tp = _parse_ebur128(r.stderr)
    return {"lufs": lufs, "true_peak": tp}


def _audio_bitrate(path: Path) -> int | None:
    """Encoded audio-stream bitrate of `path` in bits/s, or None when ffprobe cannot tell.

    Reads the first audio stream's `bit_rate` (for mp4 this excludes the video
    stream, unlike the container's `format=bit_rate`). Falls back to the
    container bitrate only when the file has no video stream.
    """
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,bit_rate:format=bit_rate",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60)
        data = json.loads(r.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    streams = data.get("streams") or []
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio:
        try:
            value = int(audio.get("bit_rate") or 0)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    if any(s.get("codec_type") == "video" for s in streams):
        return None
    try:
        value = int((data.get("format") or {}).get("bit_rate") or 0)
        return value if value > 0 else None
    except (TypeError, ValueError):
        return None


def _loudness_filter(gain_db: float, true_peak: float, sample_rate: int, *,
                     limit: bool) -> str:
    """Gain to the target, then a 4x-oversampled true-peak limiter when needed."""
    gain = f"volume={gain_db:.3f}dB"
    if not limit:
        return gain
    lim = 10.0 ** (true_peak / 20.0)
    os_rate = max(8000, int(sample_rate) * 4)
    return (f"{gain},aresample={os_rate},"
            f"alimiter=limit={lim:.6f}:level=false:latency=true,"
            f"aresample={int(sample_rate)}")


def _encode_loudness(src: Path, dst: Path, ext: str, filter_str: str, *,
                     bitrate: int | None = None) -> None:
    """Re-encode `src` to `dst` in the same format `ext` with `filter_str`."""
    ext = ext.lower().lstrip(".")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if ext == "mp4":
        cmd += ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy"]
        cmd += ["-af", filter_str, "-c:a", "aac", "-b:a", str(bitrate or 192000)]
    else:
        codec = _LOUDNESS_CODECS.get(ext)
        if codec is None:
            raise RuntimeError(f"unsupported loudness output format: {ext}")
        cmd += ["-map", "0:a:0", "-af", filter_str, *codec]
        if ext in ("mp3", "m4a", "aac", "ogg", "opus") and bitrate:
            cmd += ["-b:a", str(bitrate)]
    cmd += ["-map_metadata", "0", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg loudness encode failed: {r.stderr.strip()[-300:]}")
    try:
        if dst.stat().st_size <= 0:
            raise RuntimeError("ffmpeg loudness encode wrote an empty file")
    except OSError as e:
        raise RuntimeError(f"ffmpeg loudness encode wrote no output: {e}") from e


def _loudness_report(inp: dict, out: dict, target: float, true_peak: float, *,
                     gain: float, limited: bool, attempts: int,
                     skipped: str | None = None, ok: bool | None = None,
                     warning: str | None = None) -> dict:
    def r2(v):
        return round(float(v), 2) if v is not None else None
    return {
        "input_lufs": r2(inp.get("lufs")),
        "input_tp_dbtp": r2(inp.get("true_peak")),
        "output_lufs": r2(out.get("lufs")),
        "output_tp_dbtp": r2(out.get("true_peak")),
        "loudness_target": round(float(target), 2),
        "true_peak_target": round(float(true_peak), 2),
        "loudness_gain_db": round(float(gain), 2),
        "loudness_limited": bool(limited),
        "loudness_attempts": int(attempts),
        "loudness_skipped": skipped,
        "loudness_ok": ok,
        "loudness_warning": warning,
    }


def _normalize_loudness(path: Path, ext: str, target: float, true_peak: float, *,
                        input_path: Path, start: float = 0.0,
                        duration: float | None = None) -> dict:
    """Normalize `path` (the enhanced output) in place to `target` LUFS / `true_peak` dBTP.

    Measures the original input (crop-aware) and the enhanced output, applies
    gain to hit the target, and engages a 4x-oversampled true-peak limiter when
    the gain would push peaks over `true_peak`. Lossless formats stay lossless
    (flac/wav re-encode with the lossless codec); lossy formats are re-encoded
    at the enhanced file's own audio-stream bitrate. Silent or sub-400 ms
    outputs are left unchanged (`loudness_skipped: "silent"`, `loudness_ok: null`).

    Contract: the written output's measured true peak is at or under `true_peak`
    (the limiter gets headroom and is lowered until the measurement complies; if
    it still cannot comply, RuntimeError is raised and the file is left
    untouched). Loudness converges to within 0.3 LU of `target` when the target
    is reachable under the ceiling. When the limiter is active and extra gain no
    longer raises loudness, the target is not achievable for this content: the
    best ceiling-compliant attempt is kept and the report carries
    `loudness_ok: False`, `loudness_warning` and the achieved values. Returns
    the additive loudness fields for --json and the manifest.
    """
    from reuse_core.audio import probe

    inp = _measure_loudness(input_path, start=start, duration=duration)
    pre = _measure_loudness(path)
    pre_lufs = pre.get("lufs")
    if pre_lufs is None or pre_lufs <= LOUDNESS_SILENT_LUFS:
        return _loudness_report(inp, pre, target, true_peak, gain=0.0,
                                limited=False, attempts=0, skipped="silent", ok=None)
    info = probe(path)
    sample_rate = int(info.sample_rate)
    bitrate = _audio_bitrate(path) if ext.lower().lstrip(".") in (
        "mp3", "m4a", "aac", "ogg", "opus", "mp4") else None
    gain = float(target) - float(pre_lufs)
    pre_tp = pre.get("true_peak")
    need_limit = pre_tp is not None and (float(pre_tp) + gain) > float(true_peak) + 1e-6
    limit_db = float(true_peak) - LOUDNESS_LIMIT_HEADROOM_DB
    tag = f"{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    tmp = path.with_name(f".reuse-loud-{tag}.{ext}")
    best_tmp = path.with_name(f".reuse-loud-best-{tag}.{ext}")
    best: tuple[float, float, bool, dict] | None = None
    best_dist = float("inf")
    history: list[tuple[float, float | None]] = []
    attempts = 0
    last_tp = pre_tp
    try:
        while attempts < LOUDNESS_MAX_ATTEMPTS:
            attempts += 1
            filter_str = _loudness_filter(gain, limit_db, sample_rate, limit=need_limit)
            _encode_loudness(path, tmp, ext, filter_str, bitrate=bitrate)
            out = _measure_loudness(tmp)
            out_lufs = out.get("lufs")
            out_tp = out.get("true_peak")
            last_tp = out_tp
            tp_over = out_tp is not None and float(out_tp) > float(true_peak) + 1e-9
            loud_off = (out_lufs is not None
                        and abs(float(out_lufs) - float(target)) > LOUDNESS_TOLERANCE_LU + 1e-6)
            if not tp_over:
                dist = abs(float(out_lufs) - float(target)) if out_lufs is not None else float("inf")
                prev_best = best
                prev_best_lufs = (float(prev_best[3]["lufs"])
                                  if prev_best and prev_best[3].get("lufs") is not None else None)
                prev_best_gain = prev_best[0] if prev_best else None
                if best is None or dist < best_dist - 1e-9:
                    os.replace(tmp, best_tmp)
                    best = (gain, limit_db, need_limit, out)
                    best_dist = dist
                history.append((gain, out_lufs))
                if not loud_off:
                    break
                if (prev_best is not None and out_lufs is not None
                        and prev_best_lufs is not None and prev_best_gain is not None
                        and gain > prev_best_gain + 1.0
                        and float(out_lufs) <= prev_best_lufs + 0.05
                        and float(out_lufs) < float(target) - LOUDNESS_TOLERANCE_LU):
                    break  # more gain than the best attempt yet no louder: ceiling-limited
            if tp_over:
                limit_db = max(-24.0, limit_db - max(
                    0.1, (float(out_tp) - float(true_peak)) + 0.05))
                need_limit = True
                history = []
                continue
            if out_lufs is None:
                break
            if float(out_lufs) > float(target) + LOUDNESS_TOLERANCE_LU:
                gain -= float(out_lufs) - float(target)
                continue
            slope = None
            if len(history) >= 2:
                g0, l0 = history[-2]
                g1, l1 = history[-1]
                if abs(g1 - g0) > 0.5 and l0 is not None and l1 is not None:
                    slope = (float(l1) - float(l0)) / (g1 - g0)
            if slope is not None and slope < LOUDNESS_MIN_SLOPE:
                break
            step = (float(target) - float(out_lufs)) / (slope if slope and slope > 0 else 1.0)
            step = min(step, LOUDNESS_MAX_GAIN_STEP_DB)
            gain += max(step, 0.1)
        if best is None:
            raise RuntimeError(
                f"could not bring true peak under {float(true_peak):g} dBTP "
                f"(last measured {last_tp if last_tp is not None else 'n/a'} dBTP "
                f"after {attempts} attempt(s))")
        os.replace(best_tmp, path)
        best_gain, _best_limit, best_limited, out = best
    finally:
        _unlink(tmp)
        _unlink(best_tmp)
    out_lufs = out.get("lufs")
    out_tp = out.get("true_peak")
    ok = (out_lufs is not None and out_tp is not None
          and abs(float(out_lufs) - float(target)) <= LOUDNESS_TOLERANCE_LU + 1e-6
          and float(out_tp) <= float(true_peak) + 1e-9)
    warning = None
    if not ok:
        if out_lufs is not None and out_tp is not None:
            if float(out_lufs) < float(target) - LOUDNESS_TOLERANCE_LU:
                warning = (f"could not reach {float(target):g} LUFS under the "
                           f"{float(true_peak):g} dBTP ceiling: achieved "
                           f"{float(out_lufs):.1f} LUFS at {float(out_tp):.1f} dBTP "
                           "(the target is not achievable for this content without "
                           "exceeding the ceiling)")
            else:
                warning = (f"loudness ended at {float(out_lufs):.1f} LUFS "
                           f"(target {float(target):g} LUFS) at {float(out_tp):.1f} dBTP")
        else:
            warning = (f"could not measure loudness after {attempts} attempt(s) "
                       f"(target {float(target):g} LUFS / {float(true_peak):g} dBTP)")
    return _loudness_report(inp, out, target, true_peak, gain=best_gain,
                            limited=best_limited, attempts=attempts, ok=ok,
                            warning=warning)


def _resolve_loudness(args) -> tuple[float | None, float | None]:
    """Validate --loudness/--true-peak; default true peak to -1.0 when loudness is on."""
    loudness = getattr(args, "loudness", None)
    true_peak = getattr(args, "true_peak", None)
    if loudness is not None:
        loudness = float(loudness)
        if not math.isfinite(loudness) or not (LOUDNESS_RANGE[0] <= loudness <= LOUDNESS_RANGE[1]):
            raise ValueError(f"--loudness must be between {LOUDNESS_RANGE[0]:g} and "
                             f"{LOUDNESS_RANGE[1]:g} LUFS")
        if true_peak is None:
            true_peak = DEFAULT_TRUE_PEAK
        true_peak = float(true_peak)
        if not math.isfinite(true_peak) or not (TRUE_PEAK_RANGE[0] <= true_peak <= TRUE_PEAK_RANGE[1]):
            raise ValueError(f"--true-peak must be between {TRUE_PEAK_RANGE[0]:g} and "
                             f"{TRUE_PEAK_RANGE[1]:g} dBTP")
    elif true_peak is not None:
        raise ValueError("--true-peak requires --loudness TARGET")
    return loudness, true_peak


# 5-band post-process EQ (same frequencies and presets as the web console)
EQ_FREQS = [80, 320, 1280, 5120, 12800]
EQ_PRESETS = {
    "flat": [0, 0, 0, 0, 0],
    "voice": [-1, 2, 4, 2, -1],
    "music": [2, 1, 0, 1, 2],
    "bass": [6, 4, 0, 0, 0],
    "treble": [0, 0, 0, 3, 5],
    "deess": [0, 0, -1, -3, -2],
}


def _resolve_eq(args) -> list[float] | None:
    """Parse --eq PRESET and/or --eq-bands 80:2,320:1,... (dB, ±12)."""
    preset = getattr(args, "eq", None)
    raw = getattr(args, "eq_bands", None)
    if preset is None and raw is None:
        return None
    if preset == "flat" and raw is None:
        return None
    gains = list(EQ_PRESETS.get(preset or "flat", EQ_PRESETS["flat"]))
    if raw:
        for part in str(raw).split(","):
            f, _, g = part.partition(":")
            try:
                freq, db = float(f), float(g)
            except ValueError:
                raise ValueError(f"--eq-bands expects FREQ:DB pairs, got {part!r}") from None
            if not math.isfinite(freq) or not 20 <= freq <= 20000:
                raise ValueError("--eq-bands frequency must be 20-20000 Hz")
            if not math.isfinite(db) or not -12 <= db <= 12:
                raise ValueError("--eq-bands gain must be -12 to +12 dB")
            idx = min(range(len(EQ_FREQS)), key=lambda i: abs(math.log(EQ_FREQS[i] / freq)))
            gains[idx] = db
    return gains


def _apply_eq(path: Path, gains: list[float]) -> None:
    """Apply the 5-band local post-process EQ in place (picture copied for MP4)."""
    filters = [f"lowshelf=f={EQ_FREQS[0]}:g={gains[0]:g}"]
    for i in range(1, len(EQ_FREQS) - 1):
        filters.append(f"equalizer=f={EQ_FREQS[i]}:t=q:w=1:g={gains[i]:g}")
    filters.append(f"highshelf=f={EQ_FREQS[-1]}:g={gains[-1]:g}")
    tmp = path.with_name(f".reuse-eq-{os.getpid()}{path.suffix}")
    try:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-af", ",".join(filters),
               "-c:v", "copy", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg EQ failed: {r.stderr.strip()[-300:]}")
        os.replace(tmp, path)
    finally:
        _unlink(tmp)


def _loudness_summary(reports: list[dict], target: float | None,
                      true_peak: float | None) -> dict:
    """Aggregate per-file loudness reports for the batch --json summary."""
    def energy_mean(key: str) -> float | None:
        vals = [float(r[key]) for r in reports if r.get(key) is not None]
        if not vals:
            return None
        return round(10.0 * math.log10(sum(10.0 ** (v / 10.0) for v in vals) / len(vals)), 2)

    def max_val(key: str) -> float | None:
        vals = [float(r[key]) for r in reports if r.get(key) is not None]
        return round(max(vals), 2) if vals else None

    non_skipped = [r for r in reports if not r.get("loudness_skipped")]
    loudness_ok = (all(r.get("loudness_ok") is not False for r in non_skipped)
                   if non_skipped else None)
    return {
        "loudness_target": round(float(target), 2) if target is not None else None,
        "true_peak_target": round(float(true_peak), 2) if true_peak is not None else None,
        "input_lufs": energy_mean("input_lufs"),
        "output_lufs": energy_mean("output_lufs"),
        "input_tp_dbtp": max_val("input_tp_dbtp"),
        "output_tp_dbtp": max_val("output_tp_dbtp"),
        "loudness_files": len(reports),
        "loudness_ok": loudness_ok,
        "loudness_warnings": sum(1 for r in reports if r.get("loudness_ok") is False),
    }


def cmd_analyze(args) -> int:
    if not _require_engine():
        return 2
    from reuse_core.audio import analyze, probe, recommend_sr

    files = _collect(args.input)
    if not files:
        print("error: no audio files found", file=sys.stderr)
        return 2
    rc = 0
    rows = []
    for i, f in enumerate(files):
        try:
            info = probe(f)
            a = analyze(f)
        except Exception as e:
            print(f"error: cannot read {f}: {_short_err(e)}", file=sys.stderr)
            rc = 2
            continue
        sr, why = recommend_sr(a)
        dm = _dual_mono(f, channels=info.channels) if info.channels >= 2 else None
        content = _content_report(a, info.duration_s)
        rows.append(dict(file=str(f), duration_s=round(info.duration_s, 2),
                         sample_rate=info.sample_rate, channels=info.channels,
                         dual_mono=dm, bandwidth_hz=round(a["bandwidth_hz"]),
                         noise_floor_dbfs=round(a["noise_floor_dbfs"], 1),
                         suggested_sr=sr, why=why, **content))
        if args.json:
            continue
        if i:
            print()
        print(f"file:        {f}")
        print(f"duration:    {info.duration_s:.1f} s")
        print(f"sample rate: {info.sample_rate} Hz \u00b7 {info.channels} ch"
              + (" \u00b7 dual mono (processed once; --mono for mono output)" if dm else ""))
        print(f"bandwidth:   {a['bandwidth_hz']:.0f} Hz (content edge)")
        print(f"noise floor: {a['noise_floor_dbfs']:.1f} dBFS")
        print(f"suggested:   {sr} Hz ({why})")
        print(f"content:     {content['speech_ratio'] * 100:.0f}% speech "
              f"({content['speech_seconds']:.1f} s speech, "
              f"{content['non_speech_seconds']:.1f} s non-speech in "
              f"{content['analyzed_seconds']:.1f} s analyzed)")
        if content["content_warning"]:
            print(f"warning:     {content['content_warning']}")

    if rows and len(rows) > 1 and not args.json:
        buckets: dict[tuple, dict] = {}
        for r in rows:
            k = (r["sample_rate"], r["channels"], bool(r["dual_mono"]), r["suggested_sr"])
            bkt = buckets.setdefault(k, {"n": 0, "s": 0.0})
            bkt["n"] += 1
            bkt["s"] += r["duration_s"]
        total = sum(r["duration_s"] for r in rows)
        print(f"\nsummary: {len(rows)} file(s) \u00b7 {int(total // 3600)} h {int(total % 3600 // 60):02d} min")
        for (rate, ch, dm, sr), v in sorted(buckets.items(), key=lambda kv: -kv[1]["s"]):
            flags = [f"--sr {sr}" if sr != rate else "", "--mono" if dm else ""]
            flags = " ".join(f for f in flags if f)
            kind = "dual mono" if dm else f"{ch} ch"
            print(f"  {rate / 1000:g} kHz \u00b7 {kind:9s} {v['n']:3d} file(s) \u00b7 "
                  f"{v['s'] / 60:5.1f} min" + (f" \u00b7 {flags}" if flags else ""))
        flagged = sum(1 for r in rows if r.get("content_warning"))
        if flagged:
            print(f"content: {flagged} of {len(rows)} file(s) flagged - see the warnings above")
    if args.json:
        print(json.dumps(rows, indent=2))
    return rc


MANIFEST = ".reuse-batch.json"


def _calibrate(root: Path) -> dict:
    """Aggregate recorded gpu_s/audio_s from every manifest under `root`.

    Reads only `.reuse-batch.json` files (recursively, including `root`), so it
    works offline on existing output folders. Entries without recorded actuals
    (old manifests) or without bucket metadata are counted and skipped. When an
    entry records `cpu_s` (the model's decode/encode seconds), it is subtracted
    from the server's per-file `gpu_s` so actual RTF is GPU-only; `overlap`
    (default 1.0 for old entries) normalizes the one-pass short-file factor.
    """
    manifests: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        if MANIFEST in filenames:
            manifests.append(Path(dirpath) / MANIFEST)
    manifests.sort()
    manifests_bad = 0
    entries = used = no_actuals = no_bucket = 0
    buckets: dict[tuple[int, int, str], dict] = {}
    for path in manifests:
        try:
            man = json.loads(path.read_text())
            files = man.get("files") if isinstance(man, dict) else None
            if not isinstance(files, dict):
                raise ValueError("not a batch manifest")
        except Exception as e:
            manifests_bad += 1
            print(f"warning: skipping {path}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        for ent in files.values():
            if not isinstance(ent, dict):
                continue
            entries += 1
            try:
                gpu = float(ent.get("gpu_s") or 0.0)
                audio = float(ent.get("audio_s") or 0.0)
            except (TypeError, ValueError):
                gpu = audio = 0.0
            if not (math.isfinite(gpu) and math.isfinite(audio) and gpu > 0 and audio > 0):
                no_actuals += 1
                continue
            try:
                rate = int(ent.get("rate") or 0)
                channels = int(ent.get("channels") or 0)
            except (TypeError, ValueError):
                rate = channels = 0
            if rate <= 0 or channels <= 0:
                no_bucket += 1
                continue
            amp = str(ent.get("amp") or "bf16")
            try:
                overlap = float(ent.get("overlap") or 1.0)
                cpu_s = float(ent.get("cpu_s") or 0.0)
                gpu_only_rec = float(ent.get("gpu_only_s") or 0.0)
            except (TypeError, ValueError):
                overlap, cpu_s, gpu_only_rec = 1.0, 0.0, 0.0
            if not (math.isfinite(overlap) and overlap > 0):
                overlap = 1.0
            if not (math.isfinite(cpu_s) and cpu_s >= 0):
                cpu_s = 0.0
            if math.isfinite(gpu_only_rec) and gpu_only_rec > 0:
                gpu_only = gpu_only_rec  # recorded directly (streaming GPU pass)
            else:
                gpu_only = gpu - cpu_s if cpu_s and gpu > cpu_s else gpu
            passes = MONO_FACTOR if channels <= 1 else channels / 2.0
            amp_factor = AMP_FACTOR_NONE if amp == "none" else 1.0
            b = buckets.setdefault((rate, channels, amp),
                                   {"files": 0, "audio_s": 0.0, "gpu_s": 0.0,
                                    "model_gpu_s": 0.0, "norm_audio_s": 0.0})
            b["files"] += 1
            b["audio_s"] += audio
            b["gpu_s"] += gpu_only
            b["model_gpu_s"] += audio * model_rtf(rate, channels, amp) * overlap
            b["norm_audio_s"] += audio * passes * amp_factor * overlap
            used += 1
    rows = []
    by_key: dict[int, dict] = {}
    for (rate, channels, amp), b in buckets.items():
        actual = b["gpu_s"] / b["audio_s"]
        model = b["model_gpu_s"] / b["audio_s"]
        suggested = b["gpu_s"] / b["norm_audio_s"] if b["norm_audio_s"] > 0 else 0.0
        key = min(RTF_48K, key=lambda r: abs(r - rate))
        rows.append({
            "rate": rate, "channels": channels, "amp": amp,
            "files": b["files"],
            "audio_seconds": round(b["audio_s"], 1),
            "audio_hours": round(b["audio_s"] / 3600.0, 3),
            "gpu_seconds": round(b["gpu_s"], 1),
            "actual_rtf": round(actual, 4),
            "model_rtf": round(model, 4),
            "ratio": round(actual / model, 3) if model > 0 else 0.0,
            "suggested_rtf": round(suggested, 4),
            "rtf_key": key,
        })
        agg = by_key.setdefault(key, {"gpu_s": 0.0, "norm_audio_s": 0.0})
        agg["gpu_s"] += b["gpu_s"]
        agg["norm_audio_s"] += b["norm_audio_s"]
    rows.sort(key=lambda r: (-r["audio_seconds"], r["rate"], r["channels"], r["amp"]))
    suggested_48k = {}
    for key in sorted(by_key, reverse=True):
        agg = by_key[key]
        if agg["norm_audio_s"] > 0:
            suggested_48k[key] = round(agg["gpu_s"] / agg["norm_audio_s"], 3)
    return {
        "dir": str(root),
        "manifests": len(manifests),
        "manifests_skipped": manifests_bad,
        "entries": entries,
        "entries_used": used,
        "entries_skipped": no_actuals + no_bucket,
        "skipped_no_actuals": no_actuals,
        "skipped_no_bucket": no_bucket,
        "buckets": rows,
        "suggested_rtf_48k": suggested_48k,
        "current_rtf_48k": {key: RTF_48K[key] for key in suggested_48k},
        "no_data": used == 0,
    }


def cmd_calibrate(args) -> int:
    as_json = bool(getattr(args, "json", False))
    raw = getattr(args, "dir", None)
    if raw:
        root = Path(raw)
        if not root.is_dir():
            msg = f"{root} is not a folder"
            print(f"error: {msg}", file=sys.stderr)
            if as_json:
                print(json.dumps({"dir": str(root), "error": msg}))
            return 2
    else:
        default = Path("enhanced")
        root = default if default.is_dir() else Path(".")
    data = _calibrate(root)
    if as_json:
        print(json.dumps(data))
        return 0
    if data["no_data"]:
        if data["manifests"] == 0:
            print(f"no data: no {MANIFEST} manifests under {root}")
        elif data["skipped_no_actuals"]:
            print(f"no data: {data['manifests']} manifest(s) under {root} have no recorded "
                  "gpu_s/audio_s (old manifests); run a batch with this version to collect actuals")
        else:
            print(f"no data: {data['manifests']} manifest(s) under {root}, {data['entries']} "
                  "file(s), none with usable gpu_s/audio_s/rate/channels")
        return 0
    print(f"calibrate: {data['manifests']} manifest(s), {data['entries_used']} file(s) with actuals"
          + (f" ({data['entries_skipped']} skipped)" if data["entries_skipped"] else ""))
    print(f"{'bucket':<26} {'files':>5} {'audio h':>8} {'actual RTF':>10} "
          f"{'model RTF':>9} {'ratio':>6} {'suggested RTF':>13}")
    for r in data["buckets"]:
        label = f"{r['rate']} Hz · {r['channels']} ch · {r['amp']}"
        print(f"{label:<26} {r['files']:>5} {r['audio_hours']:>8.2f} {r['actual_rtf']:>10.4f} "
              f"{r['model_rtf']:>9.4f} {r['ratio']:>6.2f} {r['suggested_rtf']:>13.4f}")
    print(f"suggested RTF_48K: {data['suggested_rtf_48k']}")
    print(f"current RTF_48K:   {data['current_rtf_48k']}")
    print("suggestions only: calibrate never edits batch_cost.py - update RTF_48K by hand after review")
    return 0


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args],
                          capture_output=True, text=True, timeout=60)


def _update_checkout(root: Path, check: bool = False, as_json: bool = False) -> int:
    """Bring a checkout to its upstream (fast-forward only).

    --check changes nothing: exit 0 when current, 1 when behind, so an
    agent can decide whether to update. Local changes are never touched.
    --json prints one machine-readable object on stdout instead of prose.
    """
    result: dict = {"status": "error", "upstream": None, "current": None,
                    "behind": 0, "updated": False, "error": None}

    def done(rc: int, human: str = "", err: str = "") -> int:
        if as_json:
            print(json.dumps(result, sort_keys=True))
        elif human:
            print(human)
        if err:
            print(err, file=sys.stderr)
        return rc

    upstream = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if upstream.returncode:
        result["error"] = "no upstream branch"
        return done(2 if check else 1,
                    err="no upstream branch: git branch --set-upstream-to=origin/main")
    up = upstream.stdout.strip()
    result["upstream"] = up
    r = _git(root, "fetch", "--quiet")
    if r.returncode:
        result["error"] = "git fetch failed"
        return done(2 if check else 1, err=f"error: git fetch failed: {r.stderr.strip()}")
    old = _git(root, "rev-parse", "HEAD").stdout.strip()
    rv = _git(root, "rev-list", "--count", "HEAD..@{u}")
    if rv.returncode:
        result["error"] = "git rev-list failed"
        return done(2 if check else 1, err=f"error: git rev-list failed: {rv.stderr.strip()}")
    behind = int(rv.stdout.strip() or 0)
    result.update(current=old[:7], behind=behind)
    if check:
        if behind:
            result["status"] = "behind"
            return done(1, human=f"{behind} commit(s) behind {up} ({old[:7]})")
        result["status"] = "current"
        return done(0, human=f"up to date ({old[:7]})")
    if behind == 0:
        result["status"] = "current"
        return done(0, human=f"already up to date ({old[:7]})")
    dirty = _git(root, "status", "--porcelain").stdout.strip()
    if dirty:
        result.update(status="dirty", error="local changes")
        lines = "\n".join("  " + line for line in dirty.splitlines()[:5])
        return done(1, err="local changes - commit or stash them first:\n" + lines)
    r = _git(root, "pull", "--ff-only", "--quiet")
    if r.returncode:
        result["error"] = "git pull failed"
        return done(1, err=f"error: git pull failed: {r.stderr.strip()}")
    new = _git(root, "rev-parse", "HEAD").stdout.strip()
    result.update(status="updated", current=new[:7], updated=True)
    human = f"updated {old[:7]} -> {new[:7]} ({behind} commit(s) from {up})"
    if _git(root, "diff", "--name-only", old, new, "--", "pyproject.toml").stdout.strip():
        human += "\npyproject.toml changed - run: pip install -e ."
    rc = done(0, human=human)
    _refresh_skills(root, old, new)
    return rc


def cmd_update(args) -> int:
    root = Path(__file__).resolve().parent
    if not (root / ".git").exists():
        if args.json:
            print(json.dumps({"status": "no-checkout", "updated": False,
                              "error": "not a git checkout"}, sort_keys=True))
        else:
            print("not a git checkout - nothing to pull here.")
            print("uvx installs resolve main on each run; for anything else:")
            print("  pip install --upgrade git+https://github.com/Timmy6942025/reuse-server")
        return 2 if args.check else 0
    try:
        return _update_checkout(root, check=args.check, as_json=args.json)
    except (OSError, subprocess.SubprocessError) as e:
        if args.json:
            print(json.dumps({"status": "error", "updated": False, "error": str(e)[:300]},
                             sort_keys=True))
        print(f"error: git failed: {e}", file=sys.stderr)
        return 2 if args.check else 1


def _refresh_skills(root: Path, old: str, new: str) -> None:
    """Reinstall the agent skills when an update changed them.

    The checkout's skills/ is current after the pull; installed copies (made by
    `npx skills add`) are not, so refresh them through the same CLI the README's
    setup prompt uses. Best effort: never fail the update, messages go to
    stderr so --json stdout stays clean.
    """
    changed = _git(root, "diff", "--name-only", old, new, "--", "skills").stdout.strip()
    if not changed:
        return
    npx = shutil.which("npx")
    if npx:
        try:
            r = subprocess.run([npx, "--yes", "skills", "update", "reuse", "reuse-batch", "-y"],
                               capture_output=True, text=True, timeout=180)
            if r.returncode == 0:
                print("installed skills refreshed: reuse, reuse-batch", file=sys.stderr)
                return
        except (OSError, subprocess.SubprocessError):
            pass
    print("skills/ changed - refresh installed copies with: npx skills update",
          file=sys.stderr)


def _modal_cli() -> list[str]:
    """The Modal CLI: the `modal` binary if on PATH, else this interpreter."""
    exe = shutil.which("modal")
    return [exe] if exe else [sys.executable, "-m", "modal"]


def _run_modal_cli(*args: str, timeout: int = 1800,
                   env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([*_modal_cli(), *args], capture_output=True, text=True,
                          timeout=timeout, env=env)


def _deployed_app_id() -> str:
    """The running deployment's app id (`modal deploy` prints only the URL)."""
    try:
        r = _run_modal_cli("app", "list", "--json", timeout=30)
        if r.returncode != 0:
            return ""
        apps = json.loads(r.stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    live = [a for a in apps if isinstance(a, dict)
            and a.get("description") == APP_NAME and a.get("state") == "deployed"]
    live.sort(key=lambda a: str(a.get("created_at") or ""), reverse=True)
    return str(live[0].get("app_id") or "") if live else ""


def cmd_deploy(args) -> int:
    """Deploy modal_app.py (disabled by default: reuse-server is local-only), or stop it."""
    if args.stop:
        try:
            r = _run_modal_cli("app", "stop", APP_NAME, "-y", timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"error: cannot run the Modal CLI: {e}", file=sys.stderr)
            return 2
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if r.returncode == 0:
            print(out or f"stopped {APP_NAME}")
            return 0
        print(err or out or f"error: modal app stop failed (exit {r.returncode})", file=sys.stderr)
        return r.returncode or 1
    if not _deploy_allowed():
        print(
            "error: reuse-server is local-only and never meant to be deployed; "
            "`reuse deploy` is disabled.\n"
            "  The local console is `reuse web` (127.0.0.1 only); GPU jobs run "
            "ephemerally via `modal run` (`reuse enhance`).\n"
            "  `reuse deploy --web` (public console) is disabled too; use `reuse web` locally.\n"
            "  To stop an existing deployment: reuse deploy --stop\n"
            f"  To deploy anyway, opt in explicitly: {ALLOW_DEPLOY_ENV}=1 reuse deploy",
            file=sys.stderr,
        )
        return 2
    root = Path(__file__).resolve().parent
    app_file = root / "modal_app.py"
    if not app_file.is_file():
        print("error: modal_app.py ships with the repo, not the installed package - "
              "run this from a checkout", file=sys.stderr)
        return 2
    token = (getattr(args, "token", None) or os.environ.get("REUSE_WEB_TOKEN") or "").strip()
    web = bool(getattr(args, "web", False)) or bool(getattr(args, "token", None))
    if web and not token:
        print("error: --web needs a console token: pass --token TOKEN or set REUSE_WEB_TOKEN",
              file=sys.stderr)
        return 2
    env = {**os.environ, "REUSE_WEB_TOKEN": token} if token else None
    try:
        r = _run_modal_cli("deploy", str(app_file), env=env)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"error: cannot run the Modal CLI: {e}", file=sys.stderr)
        return 2
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    if r.returncode != 0:
        print(err or out or f"error: modal deploy failed (exit {r.returncode})", file=sys.stderr)
        return r.returncode or 1
    text = out + "\n" + err
    urls = re.findall(r"https?://\S+", text)
    dashboard_url = next((u for u in urls if "modal.com/apps" in u), "")
    web_url = next((u for u in urls if "modal.run" in u), "")
    url = web_url or dashboard_url or (urls[0] if urls else "")
    app_id = next((m.group(0) for m in re.finditer(r"\bap-[A-Za-z0-9]+", text)), "")
    if not app_id:
        app_id = _deployed_app_id()
    print(f"deployed {APP_NAME}" + (f" ({app_id})" if app_id else ""))
    if dashboard_url:
        print(f"  {dashboard_url}")
    if web:
        if web_url:
            print(f"  console: {web_url}")
        print(f"web console token: {token}")
        print("open the console once with ?token=TOKEN (or send X-Reuse-Token / "
              "Authorization: Bearer) - it sets a cookie for the browser UI")
        print("the console is public: keep the token secret, and stop it when done: "
              "reuse deploy --stop")
    elif token:
        if url and url != dashboard_url:
            print(f"  {url}")
        print("web console enabled (REUSE_WEB_TOKEN is set); open the web endpoint with ?token=TOKEN")
    else:
        if url and url != dashboard_url:
            print(f"  {url}")
        print("web console disabled: redeploy with reuse deploy --web --token TOKEN "
              "(or REUSE_WEB_TOKEN) to enable it")
    if not app_id and not url and out:
        print(out)
    print("jobs now use the GPU memory snapshot: add --deployed (or REUSE_DEPLOYED=1) to reuse enhance")
    print("stop it when done: reuse deploy --stop")
    return 0


def cmd_doctor(args) -> int:
    """Check the local setup (ffmpeg, Modal sign-in, bundled engine) and how to fix it."""
    checks: list[tuple[str, bool, str]] = []  # (name, ok, detail or the exact fix)

    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        checks.append((tool, bool(path), path or "not on PATH -> install ffmpeg"))

    cmd = _modal_cli()
    try:
        r = subprocess.run([*cmd, "token", "info"], capture_output=True,
                           text=True, timeout=30)
        err = (r.stderr or r.stdout or "").strip()
    except (OSError, subprocess.SubprocessError) as e:
        r, err = None, str(e)
    if r is not None and r.returncode == 0:
        ws = next((ln.split(":", 1)[1].strip().split(" ")[0] for ln in r.stdout.splitlines()
                   if ln.startswith("Workspace:")), "")
        checks.append(("modal", True, f"signed in ({ws})" if ws else "signed in"))
    elif "No module named" in err:
        checks.append(("modal", False,
                       "not installed for this python -> pip install modal (or run in the env that has it)"))
    elif Path.home().joinpath(".modal.toml").exists():
        checks.append(("modal", False, "credentials on disk but the CLI fails -> check `modal token info`"))
    else:
        checks.append(("modal", False, "not signed in -> modal setup (or modal token new)"))

    try:
        import reuse_core
        ver = getattr(reuse_core, "__version__", "")
        checks.append(("engine", True, f"reuse_core {ver}".strip()))
    except Exception:
        checks.append(("engine", False, "reuse_core not importable -> pip install -e ."))

    width = max(len(name) for name, _, _ in checks)
    for name, ok, detail in checks:
        print(f"  {name:<{width}}  {'ok  ' if ok else 'FAIL'}  {detail}")
    bad = sum(not ok for _, ok, _ in checks)
    if bad:
        print(f"\n{bad} check(s) need attention")
        return 1
    print("\nall checks passed")
    return 0


def cmd_web(args) -> int:
    """Serve the local web console (web/dev_server.py) with this interpreter."""
    dev = Path(__file__).resolve().parent / "web" / "dev_server.py"
    if not dev.is_file():
        print("error: the web console ships with the repo, not the installed package - "
              "run this from a checkout (or use the CLI)", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(dev), "--port", str(args.port)]
    if args.stub:
        cmd.append("--stub")
    if args.passthrough:
        cmd += ["--passthrough", args.passthrough]
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        return 130


@functools.lru_cache(maxsize=1)
def _pipeline_version() -> str:
    """The build that produced a result: an upgrade must re-run, not trust.

    `--skip-existing` exists so a resumed batch does not pay twice; it must not
    keep outputs the current code would not produce any more.
    """
    return _version_string()


def _settings_hash(cfg: dict, args, ext: str) -> str:
    """What a result depends on: same hash means the stored file is current."""
    payload = json.dumps({"sr": cfg["sr"], "window": cfg["window"], "hop": cfg["hop"],
                          "amp": args.amp, "mono": bool(args.mono), "start": args.start,
                          "end": args.end, "ext": ext, "pipeline": _pipeline_version(),
                          "silence": not args.no_silence_skip,
                           "eq": getattr(args, "eq_gains", None),
                          "loudness": getattr(args, "loudness", None),
                          "true_peak": getattr(args, "true_peak", None)}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def _load_manifest(out_dir: Path, *, keep_bad: bool = True) -> dict:
    """The batch manifest; {} when missing, and a copy kept when unreadable."""
    path = out_dir / MANIFEST
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return {"version": 1, "files": {}}
    except OSError as e:
        print(f"warning: cannot read {path}: {e}", file=sys.stderr)
        return {"version": 1, "files": {}}
    try:
        man = json.loads(raw)
        if not (isinstance(man, dict) and isinstance(man.get("files"), dict)):
            raise ValueError("not a batch manifest")
    except Exception as e:
        bad = out_dir / (MANIFEST + ".bad")
        if keep_bad:
            try:
                bad.write_text(raw)  # never silently overwrite the only record of what was done
            except OSError:
                pass
        kept = f"kept {bad.name}\n  " if keep_bad else ""
        print(f"warning: {path} is unreadable ({type(e).__name__}: {e}); {kept}"
              "every output in this folder is treated as unverified", file=sys.stderr)
        return {"version": 1, "files": {}}
    return man


def _save_manifest(out_dir: Path, man: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{MANIFEST}.{os.getpid()}.tmp"  # one temp per process, never shared
    try:
        tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
        tmp.replace(out_dir / MANIFEST)
    except BaseException:
        _unlink(tmp)
        raise


def _manifest_entry(man: dict, f: Path) -> dict | None:
    """Canonical absolute key first, then the cwd-relative key older runs wrote."""
    files = man.get("files") or {}
    ent = files.get(str(f.resolve()))
    if not isinstance(ent, dict):
        ent = files.get(str(f))
    return ent if isinstance(ent, dict) else None


def _input_gone(key: str, entry: dict) -> bool:
    """Prune only what can be proved gone: a relative legacy key cannot be judged."""
    for raw in (key, str(entry.get("input") or "")):
        if raw and Path(raw).is_absolute():
            return not Path(raw).exists()
    return False


class _ManifestWriter:
    """The out_dir's record of finished work, written at boundaries, not per file.

    Each flush re-reads the file so entries another run wrote are merged instead
    of dropped; every key is the input's resolved path, so resume works from any
    working directory. `sources` maps a downloaded temp file to its stable
    manifest key and extra fields (a YouTube video's canonical URL, title).
    """

    FLUSH_EVERY = 25

    def __init__(self, out_dir: Path, names: dict[Path, str], settings: str,
                 sources: dict[Path, dict] | None = None):
        self.out_dir = out_dir
        self.names = names
        self.settings = settings
        self.sources = sources or {}
        self.man = _load_manifest(out_dir)
        self._dirty = 0
        self.pending = False  # records not on disk yet

    def entry(self, f: Path) -> dict | None:
        return _manifest_entry(self.man, f)

    def done(self, f: Path, out_size: int = 0, *, gpu_s: float | None = None,
             audio_s: float | None = None, rate: int | None = None,
             channels: int | None = None, amp: str | None = None,
             overlap: float | None = None, cpu_s: float | None = None,
             gpu_only_s: float | None = None, gpu_pass_s: float | None = None,
             loudness: dict | None = None) -> None:
        self._write(f, "done", "", out_size, gpu_s=gpu_s, audio_s=audio_s,
                    rate=rate, channels=channels, amp=amp,
                    overlap=overlap, cpu_s=cpu_s, gpu_only_s=gpu_only_s,
                    gpu_pass_s=gpu_pass_s, loudness=loudness)

    def failed(self, f: Path, error: str) -> None:
        self._write(f, "failed", error, 0)

    def _write(self, f: Path, status: str, error: str, out_size: int, *,
               gpu_s: float | None = None, audio_s: float | None = None,
               rate: int | None = None, channels: int | None = None,
               amp: str | None = None, overlap: float | None = None,
               cpu_s: float | None = None, gpu_only_s: float | None = None,
               gpu_pass_s: float | None = None,
               loudness: dict | None = None) -> None:
        try:
            st = f.stat()
        except OSError:
            st = None
        src = self.sources.get(f) or {}
        key = str(src.get("key") or f.resolve())
        legacy = str(f)
        if legacy != key:
            self.man["files"].pop(legacy, None)  # the same file, recorded twice by an old run
        entry = {
            "input": str(src.get("key") or f), "output": self.names.get(f, ""),
            "settings": self.settings,
            "status": status, "size": st.st_size if st else 0,
            "mtime": int(st.st_mtime) if st else 0, "out_size": int(out_size),
            "error": error, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        for extra_key, extra_val in src.items():
            if extra_key != "key":
                entry[extra_key] = extra_val
        if gpu_s is not None:
            entry["gpu_s"] = round(float(gpu_s), 3)
        if audio_s is not None:
            entry["audio_s"] = round(float(audio_s), 3)
        if rate is not None:
            entry["rate"] = int(rate)
        if channels is not None:
            entry["channels"] = int(channels)
        if amp is not None:
            entry["amp"] = str(amp)
        if overlap is not None:
            entry["overlap"] = round(float(overlap), 4)
        if cpu_s is not None:
            entry["cpu_s"] = round(float(cpu_s), 3)
        if gpu_only_s is not None:
            entry["gpu_only_s"] = round(float(gpu_only_s), 3)
        if gpu_pass_s is not None:
            entry["gpu_pass_s"] = round(float(gpu_pass_s), 3)
        if loudness:
            for lk in _LOUDNESS_ENTRY_KEYS:
                if lk in loudness:
                    entry[lk] = loudness[lk]
        self.man["files"][key] = entry
        self._dirty += 1
        self.pending = True
        if self._dirty >= self.FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        self._dirty = 0
        self.pending = False
        files = dict(_load_manifest(self.out_dir).get("files") or {})
        files.update(self.man["files"])
        files = {k: v for k, v in files.items()
                 if isinstance(v, dict) and not _input_gone(k, v)}
        for f, name in self.names.items():  # a renamed output makes its entry stale
            keys = {str(f.resolve()), str(f)}
            src = self.sources.get(f) or {}
            if src.get("key"):
                keys.add(str(src["key"]))
            for key in keys:
                ent = files.get(key)
                if isinstance(ent, dict) and ent.get("output") and ent.get("output") != name:
                    files.pop(key, None)
        claimed: dict[str, set[str]] = {}
        for f, name in self.names.items():
            keys = {str(f.resolve()), str(f)}
            src = self.sources.get(f) or {}
            if src.get("key"):
                keys.add(str(src["key"]))
            claimed[_name_key(name)] = keys
        for key, ent in list(files.items()):  # another input's claim on the same output
            out = ent.get("output") if isinstance(ent, dict) else None
            if (isinstance(out, str) and out and _name_key(out) in claimed
                    and key not in claimed[_name_key(out)]):
                files.pop(key, None)
        self.man["files"] = files
        _save_manifest(self.out_dir, {"version": 1, "files": files})


AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
             ".aiff", ".aif"} | _FOLDER_VIDEO_EXTS
VIDEO_EXT = _VIDEO_EXTS
_OUTPUT_NAME = re.compile(r"\.enhanced(-\d+)?\.[A-Za-z0-9]+$", re.IGNORECASE)


def _collect(inputs: list[str]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted audio-file list."""
    out: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            found: list[Path] = []
            for root, dirs, names in os.walk(p, followlinks=False):
                for name in sorted(dirs):
                    if Path(root, name).is_symlink():
                        print(f"warning: not following the symlinked folder {Path(root, name)} "
                              "(pass it directly to include it)", file=sys.stderr)
                dirs.sort()
                found += [Path(root, name) for name in names
                          if Path(name).suffix.lower() in AUDIO_EXT
                          and Path(root, name).is_file()]
            out += sorted(found)
        elif p.is_file():
            out.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    seen, uniq = set(), []
    for f in out:
        r = f.resolve()  # the same file via another path is still the same file
        if r not in seen:
            seen.add(r)
            uniq.append(f)
    return uniq


_HTTP_URL = re.compile(r"^https?://", re.I)
_YT_HOST_RE = re.compile(r"(?:^|\.)youtu(?:be\.com|\.be)/", re.I)


def _is_http_url(value: str) -> bool:
    return bool(_HTTP_URL.match(value or ""))


def _youtube_input(value: str) -> bool:
    """A YouTube link (or bare video id) among the enhance inputs."""
    if _is_http_url(value):
        return True
    if Path(value).exists():
        return False
    if _YT_HOST_RE.search(value or ""):
        return True
    return bool(yt.VIDEO_ID_RE.fullmatch(value or ""))


def _name_key(name: str) -> str:
    """Collision key for an output name: macOS/Windows also fold case and Unicode."""
    return unicodedata.normalize("NFC", name).casefold().rstrip(". ")


_YT_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_YT_RESERVED = {"CON", "PRN", "AUX", "NUL",
                *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _youtube_name(title: str, video_id: str = "") -> str:
    """A safe output stem from a video title, falling back to the video id."""
    text = unicodedata.normalize("NFC", str(title or ""))
    text = _YT_BAD_CHARS.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    while len(text.encode("utf-8")) > 180:  # leave room for .enhanced.<ext>
        text = text[:-1]
    text = text.rstrip(" .")
    if not text or text in (".", ".."):
        text = str(video_id or "video")
    if text.upper() in _YT_RESERVED:
        text += "_"
    return text


def _youtube_outputs(stems: list[str], used: set[str] | None = None,
                     ext: str = "flac", own: list[str | None] | None = None) -> list[str]:
    """Dedupe YouTube output names the way _batch_names does.

    `own` gives each video's existing manifest output, so a resumed run keeps
    its name while a new video avoids overwriting another video's output.
    """
    reserved = set(used or ())
    own_keys = {_name_key(o) for o in (own or []) if o}
    taken: set[str] = set()
    out: list[str] = []
    for i, stem in enumerate(stems):
        base = f"{stem}.enhanced"
        mine = own[i] if own and i < len(own) else None
        if mine and _name_key(mine) not in taken and _name_key(mine) not in reserved:
            name = mine
        else:
            name, j = f"{base}.{ext}", 1
            while (_name_key(name) in reserved or _name_key(name) in own_keys
                   or _name_key(name) in taken):
                name, j = f"{base}-{j}.{ext}", j + 1
        taken.add(_name_key(name))
        out.append(name)
    return out


def _youtube_finished(man: dict, out_dir: Path, item: dict, settings: str) -> bool:
    """Whether the manifest says this video's output is already current."""
    key = item.get("stable") or item.get("url") or ""
    ent = (man.get("files") or {}).get(key)
    if not isinstance(ent, dict):
        return False
    if (ent.get("status") != "done" or ent.get("settings") != settings
            or ent.get("source") != "youtube" or ent.get("source_url") != key
            or ent.get("output") != item.get("output")):
        return False
    dst = out_dir / item["output"]
    try:
        if not dst.is_file():
            return False
        size = dst.stat().st_size
    except OSError:
        return False
    if size <= 0:
        return False
    out_size = ent.get("out_size")
    if out_size not in (None, size):
        return False
    for other_key, other in (man.get("files") or {}).items():
        if other_key == key or not isinstance(other, dict):
            continue
        other_out = other.get("output")
        if (isinstance(other_out, str) and other_out
                and _name_key(other_out) == _name_key(item["output"])):
            return False  # another input claims this output: not provably ours
    return True


def _batch_names(files: list[Path], ext: str, rel: dict[Path, Path] | None = None) -> dict[Path, str]:
    """<stem>.enhanced.<ext> (optionally under the input's relative folder),
    de-duplicated within the batch - on the name the filesystem will see."""
    used: set[str] = set()
    names = {}
    for f in files:
        folder = (rel or {}).get(f, Path()).parent
        prefix = "" if str(folder) in ("", ".") else f"{folder}/"
        base = prefix + f.stem + ".enhanced"
        name, i = f"{base}.{ext}", 1
        while _name_key(name) in used:
            name, i = f"{base}-{i}.{ext}", i + 1
        used.add(_name_key(name))
        names[f] = name
    return names


def _rel_paths(inputs: list[str], files: list[Path]) -> dict[Path, Path]:
    """Each file's path relative to the input root it came from."""
    roots = [Path(r) for r in inputs if Path(r).exists()]
    out: dict[Path, Path] = {}
    for f in files:
        best: Path | None = None
        for r in roots:
            if r.is_file() and r.resolve() == f.resolve():
                best = Path(f.name)
                break
            if r.is_dir() and f.is_relative_to(r):
                cand = f.relative_to(r)
                if best is None or len(cand.parts) < len(best.parts):
                    best = cand
        out[f] = best or Path(f.name)
    return out


def _groups(files: list[Path], max_bytes: int):
    """Yield file groups whose total size stays bounded (one file minimum),
    so a multi-GB folder never has to fit in memory at once."""
    cur: list[Path] = []
    size = 0
    for f in files:
        try:
            n = f.stat().st_size
        except OSError:
            n = 0  # gone or unreadable: the read in the batch loop records the failure
        if cur and size + n > max_bytes:
            yield cur
            cur, size = [], 0
        cur.append(f)
        size += n
    if cur:
        yield cur


def _previous_outputs(files: list[Path], inputs: list[str]) -> tuple[list[Path], list[Path]]:
    """Split out a previous run's outputs: re-enhancing them compounds forever."""
    roots = {Path(r).resolve() for r in inputs if Path(r).exists()}

    def from_an_output_folder(f: Path) -> bool:
        parent = f.resolve().parent
        while parent not in roots:  # the input root itself is never "an output folder"
            mp = parent / MANIFEST
            if mp.exists():
                # a failed run's manifest must not hide inputs from a retry
                try:
                    man = json.loads(mp.read_text())
                    if not (isinstance(man, dict) and isinstance(man.get("files"), dict)):
                        return True
                    entries = [e for e in man["files"].values() if isinstance(e, dict)]
                    if not entries or any(e.get("status") != "failed" for e in entries):
                        return True
                except (OSError, ValueError):
                    return True
            if parent == parent.parent:
                break
            parent = parent.parent
        return False

    keep, dropped = [], []
    for f in files:
        if _OUTPUT_NAME.search(f.name) or from_an_output_folder(f):
            dropped.append(f)
        else:
            keep.append(f)
    return keep, dropped


def _max_group_bytes() -> int:
    """Input bytes shipped per container call (REUSE_BATCH_MB); 0 = one file per call."""
    raw = os.environ.get("REUSE_BATCH_MB")
    if raw is None or not str(raw).strip():
        return 256 * 1048576
    try:
        mb = float(raw)
    except ValueError:
        raise ValueError(f"REUSE_BATCH_MB must be a number of megabytes (got {raw!r})") from None
    if not math.isfinite(mb) or mb < 0:
        raise ValueError(f"REUSE_BATCH_MB must be 0 or more megabytes (got {raw!r})") from None
    return int(mb * 1048576)


_NAME_MAX = 255
_PATH_MAX = 1024 if sys.platform == "darwin" else 4096


def _too_long(dst: Path, reserve: int = 0) -> bool:
    """An unwritable path is a local fact: learn it before paying for a container."""
    slack = max(reserve, len(f".part.{os.getpid()}"))  # the per-process part file adds this
    if len(os.fsencode(dst)) + slack > _PATH_MAX:
        return True
    parts = dst.parts[1:] if dst.is_absolute() else dst.parts
    last = len(parts) - 1
    return any(len(os.fsencode(part)) + (slack if i == last else 0) > _NAME_MAX
               for i, part in enumerate(parts))


def _output_parent_blocked(dst: Path) -> str | None:
    parent = dst.parent
    while parent != parent.parent:
        if parent.exists():
            if not parent.is_dir():
                return f"output folder {parent} is not a folder"
            if not os.access(parent, os.W_OK):
                return f"output folder {parent} is not writable"
            return None
        if parent.is_symlink():
            return f"output folder {parent} is not a folder"
        parent = parent.parent
    return None


def _output_blocked(dst: Path) -> str | None:
    """A local reason the output path can never be written (checked before launch)."""
    if dst.is_dir():
        return "output path is a folder"
    return _output_parent_blocked(dst)


def _part_path(dst: Path) -> Path:
    """Per-process .part: two runs can never interleave writes to one file."""
    return dst.with_name(f"{dst.name}.part.{os.getpid()}")


def _unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _clean_stale_parts(out_dir: Path) -> None:
    """Drop .part files and manifest temps a killed run left (we hold the lock)."""
    try:
        paths = list(out_dir.rglob("*.part*"))
    except OSError:
        paths = []
    for p in paths:
        name = p.name
        if name.endswith(".part"):
            if not _OUTPUT_NAME.search(name[:-5]):
                continue
        elif ".part." in name:
            stem, _, pid_s = name.rpartition(".part.")
            if not pid_s.isdigit() or not _OUTPUT_NAME.search(stem):
                continue
            try:
                pid = int(pid_s)
            except ValueError:
                continue
            if pid == os.getpid() or _pid_alive(pid):
                continue
        else:
            continue
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
        except OSError:
            pass
    try:
        tmps = list(out_dir.glob(f"{MANIFEST}.*.tmp"))
    except OSError:
        tmps = []
    for p in tmps:
        pid_s = p.name[len(MANIFEST) + 1:-4]
        if not pid_s.isdigit():
            continue
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid == os.getpid() or not _pid_alive(pid):
            _unlink(p)


def _save_result(f: Path, data: bytes | Path, out_dir: Path, names: dict, suffix: str = "",
                 lock=None) -> bool:
    """Atomic write: a short or failed transfer never leaves a file resume trusts.

    `data` is the result bytes, or the .part file a streamed result was written
    to. Returns False when there is nothing to save; a local write error
    propagates as OSError so the caller records it without paying for a retry.
    """
    dst = out_dir / names[f]
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = Path(data) if isinstance(data, Path) else _part_path(dst)
    if not isinstance(data, Path):
        part.write_bytes(data)
    try:
        size = part.stat().st_size
    except FileNotFoundError:
        return False
    if size == 0:
        _unlink(part)
        return False
    part.replace(dst)
    if lock is not None:
        with lock:
            print(f"\n  {f.name} -> {dst}{suffix}", file=sys.stderr)
    else:
        print(f"\n  {f.name} -> {dst}{suffix}", file=sys.stderr)
    return True


class _StreamError(RuntimeError):
    """The server reported a per-file error event on a stream."""


class _StreamCancelled(Exception):
    """The client cancelled a stream between chunks."""


class _CancelFlag(threading.Event):
    """A threading.Event that is also callable, for either server convention."""

    def __call__(self) -> bool:
        return self.is_set()


def _patch_header(part: Path | None, hdr: str | None) -> None:
    """Overwrite the part file's first bytes with the final header (base64).

    Streaming FLAC/WAV output is written with placeholder header fields
    (total samples, MD5, RIFF sizes) and patched by ffmpeg when it closes the
    file; the server sends those final bytes in the `done` event so the client
    can patch the already-written part file.
    """
    if not hdr or part is None:
        return
    try:
        data = base64.b64decode(hdr)
    except Exception:
        return
    if not data:
        return
    try:
        if not part.exists():
            return
        with open(part, "r+b") as fh:
            fh.write(data)
    except OSError:
        pass


def _consume_stream(stream, part: Path, *, cancel: threading.Event | None = None,
                    on_event=None) -> dict:
    """Write one `run_stream` result to `part` chunk by chunk and account for it.

    Chunk tuples are ("chunk", index, total, data) (a 5-tuple with a name is
    accepted too, so the helper stays compatible with `run_batch`). JSON events
    are parsed for duration/elapsed/gpu_s/gpu_pass_s; `stage: "error"` raises
    `_StreamError`. `on_event(ev)` sees each parsed event (used for live
    progress) and `cancel` stops the loop between items. Memory stays bounded
    by one chunk.
    """
    expected = 0
    indices: set[int] = set()
    audio = gpu = gpu_pass = elapsed = 0.0
    rate = channels = 0
    for item in stream:
        if cancel is not None and cancel.is_set():
            raise _StreamCancelled()
        if isinstance(item, tuple) and item and item[0] == "chunk":
            if len(item) == 5:
                _, _name, ci, ctotal, chunk = item
            else:
                _, ci, ctotal, chunk = item
            if int(ctotal) > 0:
                expected = max(expected, int(ctotal))
            with open(part, "wb" if int(ci) == 0 else "ab") as fh:
                fh.write(chunk)
            indices.add(int(ci))
            continue
        ev = json.loads(item)
        stage = ev.get("stage")
        if stage == "error":
            raise _StreamError(str(ev.get("message") or "unknown error"))
        if stage == "restart":
            indices.clear()
            expected = 0
        if stage == "done":
            if ev.get("chunks"):
                expected = max(expected, int(ev["chunks"]))
            _patch_header(part, ev.get("header"))
        if stage in ("enhancing", "done"):
            if ev.get("duration"):
                audio = max(audio, float(ev["duration"]))
            if ev.get("gpu_s"):
                gpu = float(ev["gpu_s"])
            if ev.get("gpu_pass_s"):
                gpu_pass = float(ev["gpu_pass_s"])
            if ev.get("elapsed"):
                elapsed = max(elapsed, float(ev["elapsed"]))
            if ev.get("sample_rate"):
                rate = int(ev["sample_rate"])
            if ev.get("channels"):
                channels = int(ev["channels"])
        if on_event is not None:
            on_event(ev)
    complete = (expected > 0 and len(indices) == expected
                and all(0 <= i < expected for i in indices))
    return {"seen": len(indices), "expected": expected, "complete": complete,
            "audio": audio, "gpu": gpu, "gpu_pass": gpu_pass, "elapsed": elapsed,
            "rate": rate, "channels": channels}


def _accepts_kwarg(fn, name: str) -> bool:
    """Does the server's method accept keyword `name` (a future server may)?"""
    checked: list = []

    def has(obj) -> bool:
        if obj is None or any(obj is x for x in checked):
            return False
        checked.append(obj)
        try:
            return name in inspect.signature(obj).parameters
        except (TypeError, ValueError):
            return False

    if has(fn) or has(getattr(fn, "remote_gen", None)):
        return True
    get_info = getattr(fn, "_get_source_info", None)
    if callable(get_info):
        try:
            raw = getattr(get_info(), "raw_f", None)
        except Exception:
            raw = None
        if has(raw):
            return True
    return False


def _accepts_cancel(fn) -> bool:
    """Does the server's run_stream accept a `cancel` Event (a future server may)?"""
    return _accepts_kwarg(fn, "cancel")


def _accepts_stream(fn) -> bool:
    return _accepts_kwarg(fn, "stream")


_PCM_CODECS = {"pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be", "pcm_u8", "pcm_s8"}
_COMPRESSED_EXTS = {".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma",
                    ".wv", ".ape", ".alac", ".webm"}
_UPLOAD_MIN_BYTES = 1024 * 1024


def _has_video_stream(path: Path) -> bool:
    """Whether `path` carries a picture (a .webm audio-only download does not)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30)
        return bool(r.stdout.strip())
    except Exception:
        return True


def _upload_payload(path: Path, out_ext: str = "flac") -> tuple[bytes, str]:
    """Bytes + suffix to send to the GPU: lossless FLAC for PCM/video inputs.

    WAV/AIFF/... PCM and video containers are transcoded locally to FLAC
    (lossless for 16/24-bit PCM and for the decoded audio track) so the upload
    is ~2-3x smaller; already-compressed audio and MP4 muxing inputs (which
    need the picture) are sent as-is. Small files skip the transcode.
    """
    suffix = path.suffix.lower() or ".wav"
    try:
        size = path.stat().st_size
    except OSError:
        return path.read_bytes(), suffix
    if size < _UPLOAD_MIN_BYTES:
        return path.read_bytes(), suffix
    is_video = suffix in _VIDEO_EXTS
    if is_video and suffix == ".webm" and not _has_video_stream(path):
        is_video = False  # YouTube audio-only webm: already compressed, send as-is
    if is_video and out_ext == "mp4":
        return path.read_bytes(), suffix
    if not is_video and suffix in _COMPRESSED_EXTS:
        return path.read_bytes(), suffix
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name,sample_fmt,channels,bits_per_sample", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30)
        st = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
    except Exception:
        return path.read_bytes(), suffix
    codec = str(st.get("codec_name") or "")
    fmt = str(st.get("sample_fmt") or "")
    try:
        channels = int(st.get("channels") or 0)
        bits = int(st.get("bits_per_sample") or 0)
    except (TypeError, ValueError):
        return path.read_bytes(), suffix
    if channels > 8:
        return path.read_bytes(), suffix
    if not is_video:
        if codec not in _PCM_CODECS or fmt not in ("s16", "s32", "u8", "s8"):
            return path.read_bytes(), suffix
        if bits > 24:
            return path.read_bytes(), suffix
    fd, tmp = tempfile.mkstemp(prefix="reuse_up_", suffix=".flac")
    os.close(fd)
    try:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0",
               "-map_metadata", "0", "-c:a", "flac", "-compression_level", "5", tmp]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except Exception:  # ffmpeg missing, timed out, ...: send the original bytes
            return path.read_bytes(), suffix
        if r.returncode != 0:
            return path.read_bytes(), suffix
        try:
            data = Path(tmp).read_bytes()
        except OSError:
            return path.read_bytes(), suffix
        if len(data) >= size:
            return path.read_bytes(), suffix
        return data, ".flac"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class _OutDirBusy(RuntimeError):
    """Another run holds the output folder's lock."""


class _Abort(Exception):
    """A local condition that stops the run: nothing else can succeed."""

    def __init__(self, message: str, rc: int = 1):
        super().__init__(message)
        self.rc = rc


class _DeployedMissing(RuntimeError):
    """The deployed app is not reachable: fall back to the ephemeral path."""


LOCK = ".reuse-batch.lock"
_LOCK_STALE_S = 12 * 3600
_LOCK_CORRUPT_GRACE_S = 60


def _pid_alive(pid: int) -> bool:
    """Is the lock holder still running, without ever signalling it?

    Windows has no signal 0 (`os.kill` there terminates the target), so it is
    asked through OpenProcess instead.
    """
    if pid <= 0:
        return True
    if pid > 0xFFFFFFFF:
        return False  # larger than any OS pid (DWORD on Windows, pid_t on POSIX)
    if os.name == "nt":
        try:
            return _pid_alive_windows(pid)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OverflowError, ValueError):
        return False  # not a pid any OS could hand out
    except OSError:  # EPERM: the process exists but belongs to someone else
        return True
    return True


def _pid_alive_windows(pid: int) -> bool:
    """OpenProcess + GetExitCodeProcess: STILL_ACTIVE (259) means it is running."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: alive, not ours to query
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def _break_stale_lock(path: Path) -> bool:
    """A crashed run must not wedge the folder: break its lock when it is gone.

    A live same-host holder is never broken on age. A lock from another host
    (or with no usable host) is broken after 12 h; an empty or corrupt lock is
    broken after a short grace, so a lock caught mid-write is not stolen.
    """
    try:
        info = json.loads(path.read_text() or "{}")
        if not isinstance(info, dict):
            info = {}
    except (OSError, ValueError):
        info = {}
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    raw_pid = info.get("pid")
    if isinstance(raw_pid, bool):
        pid = 0
    elif isinstance(raw_pid, int):
        pid = raw_pid
    elif isinstance(raw_pid, str) and raw_pid.strip().isdigit():
        try:
            pid = int(raw_pid.strip())
        except ValueError:
            pid = 0
    else:  # a handwritten or truncated lock file
        pid = 0
    if pid <= 0:  # empty, truncated or corrupt: only stale after a short grace
        if age < _LOCK_CORRUPT_GRACE_S:
            return False
    else:
        same_host = str(info.get("host") or "") in ("", socket.gethostname())
        if same_host:
            if _pid_alive(pid):
                return False  # the holder is alive: never break a live lock on age
        elif age < _LOCK_STALE_S:
            return False  # another host: only age can prove it gone
    _unlink(path)
    return not path.exists()


@contextlib.contextmanager
def _out_dir_lock(out_dir: Path):
    """One writer per output folder: a second run would mix .part files and manifests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / LOCK
    payload = json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                          "started": int(time.time())})
    fd = None
    for attempt in (0, 1):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            if attempt == 0 and _break_stale_lock(path):
                continue
            raise _OutDirBusy(f"another batch is already writing to {out_dir} "
                              f"(lock: {path})") from None
    try:
        if fd is not None:
            os.write(fd, payload.encode())
            os.close(fd)
        yield
    finally:
        try:
            if path.read_text() == payload:
                path.unlink()
        except OSError:
            pass


_NOT_SIGNED_IN = ("not signed in to Modal - run `modal setup` "
                  "(or use the web console's Sign in with Modal)")
_AUTH_HINTS = ("token", "auth", "workspace", "credential", "not signed in", "no modal")


def _is_auth_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(h in msg for h in _AUTH_HINTS)


def _is_deployed_missing(e: Exception) -> bool:
    """NotFound or a connection failure: the deployed app cannot be reached."""
    name = type(e).__name__.lower()
    if "notfound" in name:
        return True
    if "auth" in name or "permission" in name:
        return False
    if "connection" in name or "timeout" in name:
        return True
    if _is_auth_error(e):
        return False
    if isinstance(e, (ConnectionError, TimeoutError)):
        return True
    msg = str(e).lower()
    return any(h in msg for h in (
        "not found", "no such app", "does not exist", "lookup failed for cls",
        "connection refused", "connection reset", "connection aborted",
        "timed out", "timeout", "unavailable", "unreachable",
    ))


def _deployed_cls():
    """The deployed Enhance class: GPU memory snapshots apply only to deployed apps."""
    import modal
    return modal.Cls.from_name(APP_NAME, "Enhance")


def _deployed_handle(gpu: str = "L40S"):
    """The deployed Enhance handle: the base class when options match its defaults.

    `with_options` creates a function variant with its own snapshot; the base
    class (gpu L40S, max_containers=1) is the variant REUS-29 measured restored
    hits on, so the common path uses it directly.
    """
    cls = _deployed_cls()
    if gpu == "L40S":
        return cls()
    return cls.with_options(gpu=gpu)()


_TRANSIENT = ("connection reset", "connection aborted", "connection refused", "timed out",
              "timeout", "temporarily unavailable", "service unavailable", "broken pipe",
              "container died", "preempted", "lost connection", "stream terminated",
              "internal failure", "remote error", "deadline exceeded", " 502", " 503", " 504")


def _is_retryable(e: Exception) -> bool:
    """Only transport/container failures: retrying a local write error burns GPU time."""
    if _is_auth_error(e):
        return False  # setup problem: a second attempt fails the same way
    if isinstance(e, (ConnectionError, TimeoutError)):
        return True
    if isinstance(e, OSError):
        return False  # ENOSPC/ENAMETOOLONG/EACCES: the file was never going to land
    name = type(e).__name__.lower()
    if "timeout" in name or "connection" in name or "disconnect" in name:
        return True
    msg = str(e).lower()
    return any(h in msg for h in _TRANSIENT)


def _explain(e: Exception) -> str:
    """The user-facing line for a failed run: a fix when the cause is recognised."""
    if isinstance(e, _OutDirBusy):
        return f"error: {e}"
    if _is_auth_error(e):
        return f"error: {_NOT_SIGNED_IN}"
    return f"error: {type(e).__name__}: {str(e)[:300]}"


class _ConsoleSync:
    """Best-effort publish of CLI job progress to the local `reuse web` console.

    The CLI owns the GPU run; the console is only a live mirror. If no console
    is running (or it is busy), every call is a silent no-op - never blocks or
    fails the enhance. Jobs appear in the console's live activity log and
    Results library, and their result is downloadable there too.
    """
    @property
    def URL(self) -> str:
        return os.environ.get("REUSE_CONSOLE_URL", "http://127.0.0.1:8765")

    @staticmethod
    def _enabled() -> bool:
        """Do not mirror test/automation jobs into a developer's live console.

        A normal CLI run in a terminal still syncs to `reuse web` on 8765.
        Pytest runs (and any tool that opts out with REUSE_CONSOLE_SYNC=0) must
        not pollute the user's Runs list with synthetic test filenames; an
        explicit REUSE_CONSOLE_URL always opts back in for sync tests.
        """
        if os.environ.get("REUSE_CONSOLE_SYNC", "").strip().lower() in ("0", "false", "no", "off"):
            return False
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("REUSE_CONSOLE_URL"):
            return False
        return True

    def __init__(self, filename: str, gpu: str = "L40S", out_fmt: str = "flac"):
        self.id = uuid.uuid4().hex[:12]
        self.filename = filename
        self.gpu = gpu
        self.fmt = out_fmt
        self.t0 = time.time()
        self.log: list[str] = []
        self._last = ""
        self._last_post = 0.0
        self._enabled_flag = self._enabled()
        self.online = bool(self.send("submitted", progress=0.0))

    def announce(self) -> None:
        if self.online:
            print(f"console: {self.URL.rstrip('/')}/?job={self.id}  "
                  f"(reuse status {self.id} · reuse wait {self.id})", file=sys.stderr)

    def send(self, stage: str, **fields) -> bool:
        if not getattr(self, "_enabled_flag", True):
            return False
        now = time.time()
        if stage == "running" and now - self._last_post < 0.8:
            return False
        self._last_post = now
        payload = {"job": self.id, "stage": stage, "filename": self.filename,
                   "gpu": self.gpu, "fmt": self.fmt,
                   "elapsed": round(now - self.t0, 1),
                   "log": self.log[-100:], **fields}
        try:
            import urllib.request
            req = urllib.request.Request(
                self.URL.rstrip("/") + "/cli/sync",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=2):
                return True
        except Exception:
            return False

    def line(self, text: str, *, stage: str = "running", **fields) -> None:
        text = text.strip()
        if not text or text == self._last:
            return
        self._last = text
        self.log = (self.log + [text])[-300:]
        if "█" in text or "░" in text:
            m = re.search(r"(\d{1,3}(?:\.\d)?)%", text)
            if m:
                fields["progress"] = min(1.0, float(m.group(1)) / 100)
        self.send(stage, **fields)


def _open_in_default_app(path: Path) -> None:
    """Open a file or folder in the user's default app (best-effort, never fatal)."""
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        elif sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


def _quiet_deprecated_generator_warning() -> None:
    """Quiet Modal >=1.5's generational deprecation notice on every enhance run.

    It is emitted server-side through `modal._traceback.print_server_warning`,
    which uses its own warning registry and therefore ignores `filterwarnings`.
    Filtering just this one known-harmless notice keeps CLI and console logs
    readable (and keeps it from crowding out real errors in the job log tail).
    """
    try:
        from importlib import import_module
        mt = import_module("modal._traceback")
        gu = import_module("modal._utils.grpc_utils")
    except Exception:
        return
    # Both the protobuf warnings path and the gRPC metadata path import this
    # helper by value, so patch the bound reference in each module.
    for mod in (mt, gu):
        orig = getattr(mod, "print_server_warning", None)
        if orig is None or getattr(orig, "_reuse_quiet", False):
            continue

        def _quiet(message, _orig=orig):
            if "Generator Functions are deprecated" not in str(message):
                _orig(message)

        _quiet._reuse_quiet = True
        mod.print_server_warning = _quiet


def _require_modal() -> bool:
    """A missing dependency or a broken app import should read as a fix, not a traceback."""
    try:
        import modal_app  # noqa: F401
        _quiet_deprecated_generator_warning()
        return True
    except Exception as e:
        missing = getattr(e, "name", "") or ""
        if missing.split(".")[0] == "modal":
            print("error: the 'modal' package is not installed for this python.\n"
                  "  pip install modal\n"
                  "  then: modal setup", file=sys.stderr)
        elif isinstance(e, ModuleNotFoundError):
            print(f"error: cannot import {missing or 'modal_app'} - install the client:\n"
                  "  From a reuse-server checkout:  pip install -e .\n"
                  "  Or anywhere: pip install \"reuse-server @ git+https://github.com/Timmy6942025/reuse-server\"",
                  file=sys.stderr)
        else:
            print(f"error: modal_app failed to load: {type(e).__name__}: {str(e)[:200]}",
                  file=sys.stderr)
        return False


def _summary_json(out_dir: Path, args, **fields) -> dict:
    """One shape for every batch --json object, so drivers need no special cases."""
    payload = {"out_dir": str(out_dir), "done": 0, "failed": 0, "seconds": 0.0,
               "gpu": getattr(args, "gpu", None) or "L40S", "cost_usd": 0.0,
               "audio_seconds": 0.0, "gpu_seconds": 0.0, "container_seconds": 0.0,
               "throughput": 0.0, "rtf": 0.0,
               "gpu_only_seconds": 0.0, "cpu_seconds": 0.0, "rtf_gpu": 0.0,
               "estimated_gpu_seconds": 0.0, "estimate_ratio": 0.0,
               "estimated_model_gpu_seconds": 0.0, "estimated_cpu_seconds": 0.0,
               "loudness_target": None, "true_peak_target": None,
               "input_lufs": None, "output_lufs": None,
               "input_tp_dbtp": None, "output_tp_dbtp": None, "loudness_files": 0,
               "loudness_ok": None, "loudness_warnings": 0,
               "failed_files": {}, "skipped": 0, "retried": 0, "containers": 0,
               "distinct_containers": 0, "deployed": False,
               "cancelled": False, "cancelled_files": 0, "youtube": []}
    payload.update(fields)
    return payload


def _failure_label(path: str) -> str:
    """A failed file's name, or the URL itself for a failed YouTube download."""
    return path if "://" in path else Path(path).name


def _run_batch(files: list[Path], out_dir: Path, cfg: dict, args, names: dict | None = None,
               *, skipped: int = 0, sources: dict[Path, dict] | None = None,
               pre_failed: dict[str, str] | None = None,
               positions: dict[Path, int] | None = None,
               total_files: int | None = None, youtube: list[dict] | None = None) -> int:
    """Enhance a whole list on Modal, streaming results back from the GPU.

    Serial mode streams a group through one warm container; `--parallel` runs
    each file as its own `run_stream` call on a bounded thread pool, so a slow
    file never blocks the others and memory stays bounded by `parallel` files.
    A group that dies costs only its own files, and the summary always prints.
    The out_dir lock makes this run the folder's only writer.
    `sources` gives downloaded YouTube files a stable manifest key; `pre_failed`
    records downloads that failed before the batch (counted in `failed`), and
    `positions`/`total_files` keep `[i/N]` numbering over the original videos.
    """
    from modal_app import Enhance, app

    deployed = _deployed_mode(args)
    startup_s = DEPLOYED_STARTUP_S if deployed else STARTUP_S
    if deployed:
        print(f"note: deployed app '{APP_NAME}' - GPU memory snapshot, startup "
              f"~{DEPLOYED_STARTUP_S:.0f} s (bills up to {SCALEDOWN_S:.0f} s scaledown idle "
              "after the last call)", file=sys.stderr)

    ext = getattr(args, "out_ext", None) or "flac"
    names = names or _batch_names(files, ext)
    man = _ManifestWriter(out_dir, names, _settings_hash(cfg, args, ext), sources=sources)
    as_json = bool(getattr(args, "json", False))
    gpu = getattr(args, "gpu", "L40S")
    loudness = getattr(args, "loudness", None)
    true_peak = getattr(args, "true_peak", None)
    silence = not args.no_silence_skip
    requested_parallel = getattr(args, "parallel", 1) or 1
    parallel = max(1, min(requested_parallel, 10))
    live = sys.stderr.isatty() or bool(getattr(args, "progress", False))
    state_lock = threading.RLock()  # serializes stderr and shared counters across workers

    failed_paths: dict[str, str] = dict(pre_failed or {})  # path/url -> message
    modal_failed: set[str] = set()     # failures that came from a Modal call (blocks fallback)
    retryable: list[Path] = []         # transport/container failures only: worth one more try
    parts: set[Path] = set()           # .part files this run must not leave behind
    completed: set[Path] = set()       # saved by this run (a stale manifest entry is not enough)
    durations: dict[Path, float] = {}  # probed locally, used for progress and throughput
    in_flight: dict[Path, float] = {}  # processed audio seconds of files still streaming
    pos = dict(positions) if positions else {f: i + 1 for i, f in enumerate(files)}
    total = total_files if total_files is not None else max(
        len(files) + len(failed_paths), max(pos.values(), default=0))
    done = retried = containers = distinct_containers = 0
    audio_s = gpu_s = container_s = 0.0
    gpu_only_s = cpu_s_total = 0.0
    estimated_gpu_s = estimated_model_gpu_s = estimated_cpu_s = 0.0
    loudness_done: list[dict] = []
    plan_files: dict[Path, dict] = {}
    cancelled = False
    held: list[bool] = []  # only flush the manifest while (or after) holding the lock
    t0 = time.time()
    if len(files) == 1:
        sync_name = files[0].name
    elif files:
        sync_name = f"{files[0].name} +{len(files) - 1} more"
    else:
        sync_name = "batch"
    sync = _ConsoleSync(sync_name, getattr(args, "gpu", "L40S"), ext)
    sync.announce()

    def make_pool(**opts):
        if deployed:
            try:
                cls = _deployed_cls()
                if (not opts or opts == {"gpu": "L40S"}
                        or (set(opts) == {"gpu"}
                            and str(opts["gpu"]).strip().upper() == "L40S")):
                    return cls()
                return cls.with_options(**opts)()
            except Exception as e:
                if _is_deployed_missing(e) and not completed and not modal_failed:
                    raise _DeployedMissing(str(e)) from e
                raise
        return Enhance.with_options(**opts)()

    def out_of(f: Path) -> Path:
        return out_dir / names[f]

    def fail_key(f: Path) -> str:
        src = (sources or {}).get(f) or {}
        return str(src.get("key") or f)

    def record_done(f: Path, audio: float, gpu_file: float,
                    rate: int | None = None, channels: int | None = None,
                    loudness_report: dict | None = None, gpu_pass: float = 0.0) -> None:
        nonlocal gpu_only_s, cpu_s_total
        meta = plan_files.get(f) or {}
        cpu_file = meta.get("cpu_s")
        if gpu_pass and gpu_pass > 0:
            # streaming reports the GPU-pass time directly: its encode runs
            # overlapped with the pass, so gpu_file no longer includes it
            gpu_only_file = float(gpu_pass)
        else:
            gpu_only_file = (max(0.0, gpu_file - float(cpu_file))
                             if cpu_file is not None else gpu_file)
        extra = dict(gpu_s=gpu_file, audio_s=audio,
                     rate=rate or meta.get("rate"),
                     channels=channels or meta.get("channels"),
                     amp=getattr(args, "amp", "bf16"),
                     overlap=meta.get("overlap"), cpu_s=cpu_file,
                     gpu_only_s=gpu_only_file,
                     gpu_pass_s=float(gpu_pass) if gpu_pass and gpu_pass > 0 else None,
                     loudness=loudness_report)
        with state_lock:
            gpu_only_s += gpu_only_file
            if cpu_file is not None:
                cpu_s_total += float(cpu_file)
            if loudness_report:
                loudness_done.append(loudness_report)
                if loudness_report.get("loudness_ok") is False:
                    print(f"\n  warning: {f.name}: {loudness_report.get('loudness_warning')}",
                          file=sys.stderr)
        try:
            eq_g = getattr(args, "eq_gains", None)
            if eq_g:
                _apply_eq(out_of(f), eq_g)
            man.done(f, out_size=out_of(f).stat().st_size, **extra)
        except OSError:
            man.done(f, **extra)

    def fail(f: Path, msg: str, retry: bool = False, local: bool = False) -> None:
        key = fail_key(f)
        with state_lock:
            failed_paths[key] = msg
            if not local:
                modal_failed.add(key)
            in_flight.pop(f, None)
            if retry and f not in retryable:
                retryable.append(f)
        man.failed(f, msg)
        _unlink(_part_path(out_of(f)))
        _unlink(out_of(f).with_suffix(out_of(f).suffix + ".part"))  # an older run's leftover
        with state_lock:
            print(f"\n  {f.name}: {msg[:160]}", file=sys.stderr)

    def overall() -> tuple[float, str]:
        with state_lock:
            if durations:
                failed = {f for f in durations if fail_key(f) in failed_paths}
                denom = sum(v for f, v in durations.items() if f not in failed)
                live_audio = sum(v for f, v in in_flight.items()
                                 if f not in failed and f not in completed)
                frac = (audio_s + live_audio) / denom if denom > 0 else 1.0
            else:
                remaining = total - len(failed_paths)
                frac = len(completed) / remaining if remaining > 0 else (1.0 if total else 0.0)
            frac = max(0.0, min(1.0, frac))
            el = time.time() - t0
            eta = f"eta {_fmt_s(el / frac - el)}" if 0.03 < frac < 1 else ""
            return frac, eta

    def track_progress(f: Path | None, ev: dict) -> None:
        """Record the in-flight file's processed audio so overall %/ETA stay honest."""
        if f is None:
            return
        stage = ev.get("stage")
        if stage == "enhancing":
            processed = ev.get("processed")
            if processed is None and ev.get("progress") is not None:
                dur = ev.get("duration") or durations.get(f, 0.0)
                processed = float(ev.get("progress") or 0.0) * float(dur or 0.0)
            processed = float(processed or 0.0)
        elif stage == "done":
            processed = float(ev.get("duration") or durations.get(f, 0.0) or 0.0)
        else:
            return
        cap = durations.get(f)
        if cap is not None and cap > 0:
            processed = min(processed, cap)
        with state_lock:
            in_flight[f] = max(in_flight.get(f, 0.0), max(0.0, processed))

    def apply_loudness(f: Path, part: Path) -> dict | None:
        if loudness is None:
            return None
        return _normalize_loudness(part, ext, loudness, true_peak, input_path=f,
                                   start=args.start, duration=durations.get(f))

    def progress(tag: str, frac: float, extra: str) -> None:
        with state_lock:
            sys.stderr.write(f"\r  {tag} {_bar(frac, 16)} {frac * 100:5.1f}%  {extra}   ")
            sys.stderr.flush()
            sync.send("running", progress=frac, extra=extra.strip())

    def preflight() -> list[Path]:
        """Probe once, locally: a bad crop or an impossible path never costs a container."""
        from reuse_core.audio import probe

        runnable = []
        for f in files:
            dst = out_of(f)
            if _too_long(dst, reserve=16):
                fail(f, f"output path is too long ({len(os.fsencode(dst))} bytes)", local=True)
                continue
            blocked = _output_parent_blocked(dst)
            if blocked:
                fail(f, blocked, local=True)
                continue
            try:
                info = probe(f)
                dur = info.duration_s
            except Exception as e:
                fail(f, f"unreadable: {_short_err(e)}", local=True)
                continue
            ch_err = _channel_error(ext, info.channels, args.mono)
            if ch_err:
                fail(f, ch_err, local=True)
                continue
            if f.suffix.lower() in _VIDEO_CONTAINERS:
                dur = _audio_duration(f) or dur  # crop the audio track, not the picture
            if dur <= 0:
                fail(f, "no audio in file", local=True)
                continue
            if args.start >= dur or (args.end > 0 and args.end <= args.start):
                fail(f, f"empty crop: {args.start:g}-{args.end or dur:g} s of {dur:g} s",
                     local=True)
                continue
            eff = max(0.0, min(args.end or dur, dur) - args.start)
            if cfg["window"] <= 0 and cfg["hop"] > 0:
                w, _ = window_hop(0, cfg["hop"], eff)
                if cfg["hop"] > w:
                    fail(f, f"hop ({cfg['hop']:g} s) must not exceed the automatic window "
                            f"({w:g} s)", local=True)
                    continue
            if ext == "mp4" and not _has_video(f):
                fail(f, "MP4 output needs a video input - this file has no video stream",
                     local=True)
                continue
            durations[f] = eff
            runnable.append(f)
        return runnable

    def stream_group(group: list[Path], items: list) -> None:
        nonlocal done, audio_s, gpu_s, container_s, containers, distinct_containers
        by_name = {str(f): f for f in group}
        ev_audio: dict[Path, float] = {}
        ev_gpu: dict[Path, float] = {}
        ev_gpu_pass: dict[Path, float] = {}
        ev_rate: dict[Path, int] = {}
        ev_channels: dict[Path, int] = {}
        cur_elapsed: dict[Path, float] = {}
        exact: set[Path] = set()  # files whose GPU seconds the server reported
        st: dict[Path, dict] = {f: {"seen": 0, "expected": 0, "part": None} for f in group}
        saw_elapsed = 0.0
        prior_elapsed = 0.0  # cumulative `elapsed` when the previous file finished
        t_call = time.monotonic()
        containers += 1
        distinct_containers += 1  # serial groups are sequential calls, each a new container

        def drop(f: Path) -> None:
            _unlink(st[f]["part"])

        def finish(f: Path) -> None:
            nonlocal done, audio_s, gpu_s, prior_elapsed
            s = st[f]
            with state_lock:
                in_flight.pop(f, None)
            if s["seen"] < s["expected"]:
                fail(f, f"incomplete stream: {s['seen']}/{s['expected']} chunks", retry=True)
                drop(f)
                return
            if s["part"] is None:
                fail(f, "incomplete stream: no data arrived", retry=True)
                return
            audio = ev_audio.get(f) or durations.get(f, 0.0)
            gpu_file = ev_gpu.get(f, 0.0)
            loud = None
            if loudness is not None:
                try:
                    loud = apply_loudness(f, s["part"])
                except Exception as e:
                    fail(f, f"loudness processing failed: {e}", local=True)
                    drop(f)
                    return
            suffix = f"  ({audio:.1f} s audio · {gpu_file:.1f} s gpu)" if gpu_file else ""
            try:
                ok = _save_result(f, s["part"], out_dir, names, suffix=suffix)
            except OSError as e:  # ENOSPC, EACCES, IsADirectory: never worth a retry
                fail(f, f"cannot write output: {e}", local=True)
                drop(f)
                return
            if not ok:
                fail(f, "the job returned no audio", retry=True)
                drop(f)
                return
            done += 1
            completed.add(f)
            audio_s += audio
            gpu_s += gpu_file
            prior_elapsed = max(prior_elapsed, cur_elapsed.get(f, 0.0))
            record_done(f, audio, gpu_file, ev_rate.get(f), ev_channels.get(f),
                        loudness_report=loud, gpu_pass=ev_gpu_pass.get(f, 0.0))

        try:
            pool_b = make_pool(gpu=gpu)
            batch_kw = {"stream": True} if _accepts_stream(pool_b.run_batch) else {}
            stream = pool_b.run_batch.remote_gen(
                items=items, sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                silence_skip=silence, mono=args.mono, amp=args.amp, start=args.start,
                end=args.end, out_fmt=ext, **batch_kw)
            for item in stream:
                if isinstance(item, tuple) and item and item[0] == "chunk":
                    _, name, ci, ctotal, data = item
                    f = by_name.get(str(name))
                    if f is None:
                        continue  # not a file we sent: ignore it, never crash the group
                    if f in completed or fail_key(f) in failed_paths:
                        continue  # already settled: ignore a late or repeated chunk
                    s = st[f]
                    if int(ctotal) > 0:
                        s["expected"] = max(s["expected"], int(ctotal))
                    if ci == 0 or s["part"] is None:
                        part = _part_path(out_of(f))
                        try:
                            part.parent.mkdir(parents=True, exist_ok=True)
                        except OSError as e:
                            fail(f, f"cannot write output: {e}", local=True)
                            continue
                        parts.add(part)
                        s["part"] = part
                        mode = "wb"
                    else:
                        mode = "ab"
                    try:
                        with open(s["part"], mode) as fh:  # bounded memory: one chunk at a time
                            fh.write(data)
                    except OSError as e:
                        fail(f, f"cannot write output: {e}", local=True)
                        drop(f)
                        continue
                    s["seen"] = max(s["seen"], int(ci) + 1)
                    if s["expected"] > 0 and s["seen"] >= s["expected"]:
                        finish(f)  # done means complete
                    continue
                ev = json.loads(item)
                stage = ev.get("stage")
                f = by_name.get(str(ev.get("file"))) if ev.get("file") else None
                if stage == "error":
                    msg = str(ev.get("message") or "unknown error")
                    if f is not None:
                        fail(f, msg)  # a server-side error is a real failure, not a retry
                        drop(f)
                    else:
                        print(f"\n  error: {msg[:160]}", file=sys.stderr)
                    continue
                if stage == "restart" and f is not None:
                    s = st[f]
                    s["seen"] = 0
                    s["expected"] = 0
                    continue
                if f is not None and stage in ("enhancing", "done"):
                    if ev.get("duration"):
                        ev_audio[f] = max(ev_audio.get(f, 0.0), float(ev["duration"]))
                    if ev.get("sample_rate"):
                        ev_rate[f] = int(ev["sample_rate"])
                    if ev.get("channels"):
                        ev_channels[f] = int(ev["channels"])
                    if ev.get("gpu_s"):
                        ev_gpu[f] = float(ev["gpu_s"])  # the server measured this file
                        exact.add(f)
                    elif ev.get("elapsed") and f not in exact:
                        # `elapsed` is cumulative for the call, so a file owns the
                        # part after the previous file finished
                        cur_elapsed[f] = max(cur_elapsed.get(f, 0.0), float(ev["elapsed"]))
                        ev_gpu[f] = max(0.0, cur_elapsed[f] - prior_elapsed)
                        saw_elapsed = max(saw_elapsed, cur_elapsed[f])
                    if stage == "done":
                        s = st[f]
                        if ev.get("chunks"):
                            s["expected"] = max(s["expected"], int(ev["chunks"]))
                        if ev.get("gpu_pass_s"):
                            ev_gpu_pass[f] = float(ev["gpu_pass_s"])
                        _patch_header(s["part"], ev.get("header"))
                        if (s["expected"] > 0 and s["seen"] >= s["expected"]
                                and f not in completed and fail_key(f) not in failed_paths):
                            finish(f)
                    track_progress(f, ev)
                if stage != "enhancing" or not live:
                    continue
                ofrac, eta = overall()
                progress(f"[{pos.get(f, 1)}/{total}]", float(ev.get("progress") or 0.0),
                         f"{float(ev.get('processed') or 0):6.1f}/{float(ev.get('duration') or 0):.1f} s"
                         f" · {len(completed)}/{total} files · audio {ofrac * 100:.0f}%"
                         + (f" · {eta}" if eta else "")
                         + (f" · {f.name}" if f is not None else ""))
        except Exception as e:
            if deployed and _is_deployed_missing(e) and not completed and not modal_failed:
                raise _DeployedMissing(str(e)) from e
            container_s += max(time.monotonic() - t_call, startup_s)
            msg = f"{type(e).__name__}: {str(e)[:160]}"
            print(f"\n  group failed: {msg}", file=sys.stderr)
            if _is_auth_error(e):
                raise _Abort(f"error: {_NOT_SIGNED_IN}", rc=1) from e
            transient = _is_retryable(e)
            for f in group:
                if f in completed or fail_key(f) in failed_paths:
                    continue
                fail(f, msg, retry=transient)
                drop(f)
            return
        container_s += max(time.monotonic() - t_call, saw_elapsed + startup_s)
        for f in group:  # the stream ended early: whatever is not finished is incomplete
            if f in completed or fail_key(f) in failed_paths:
                continue
            fail(f, "incomplete stream: the container stopped early", retry=True)
            drop(f)

    def parallel_group(group: list[Path]) -> None:
        """Run each file as its own streamed call on a bounded thread pool.

        A slow file never holds a lane: as soon as any file finishes, the next
        queued file starts. Each task reads its own bytes, so peak memory is
        `parallel` files rather than the whole group, and each result streams
        to its own .part file chunk by chunk.
        """
        nonlocal done, audio_s, gpu_s, container_s, containers, distinct_containers
        try:
            pool = make_pool(gpu=gpu, max_containers=parallel)
        except _DeployedMissing:
            raise
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:160]}"
            print(f"\n  group failed: {msg}", file=sys.stderr)
            if _is_auth_error(e):
                raise _Abort(f"error: {_NOT_SIGNED_IN}", rc=1) from e
            transient = _is_retryable(e)
            for f in group:
                if f in completed or fail_key(f) in failed_paths:
                    continue
                fail(f, msg, retry=transient)
            return
        cancel_event = _CancelFlag()
        accepts_cancel = _accepts_cancel(pool.run_stream)
        accepts_stream = _accepts_stream(pool.run_stream)
        slots: list[dict] = []  # one per container started in this group

        def acquire_slot() -> tuple[int, bool]:
            """Pick a container slot: (index, cold start?). Reuse an idle warm slot."""
            now = time.monotonic()
            with state_lock:
                idle = [i for i, s in enumerate(slots) if not s["busy"]]
                if idle:
                    i = max(idle, key=lambda j: slots[j]["last_done"])
                    warm = (now - slots[i]["last_done"]) <= SCALEDOWN_S
                    slots[i]["busy"] = True
                    return i, not warm
                if len(slots) < parallel:
                    slots.append({"busy": True, "last_done": 0.0})
                    return len(slots) - 1, True
                return -1, True  # defensive: all lanes busy, bill a cold call

        def release_slot(i: int) -> None:
            if i < 0:
                return
            with state_lock:
                slots[i]["busy"] = False
                slots[i]["last_done"] = time.monotonic()

        def stream_one(f: Path) -> dict:
            nonlocal containers, container_s, distinct_containers
            res = {"file": f, "status": "error", "error": "", "retry": False,
                   "auth": False, "interrupt": False, "container": False,
                   "deployed_missing": False, "local": False,
                   "audio": 0.0, "gpu": 0.0, "elapsed": 0.0, "wall": 0.0,
                   "part": None, "loudness": None}
            try:
                payload, up_suffix = _upload_payload(f, ext)  # inside the task: memory is parallel files
            except OSError as e:
                res["error"] = f"unreadable: {e}"
                res["local"] = True
                return res
            part = _part_path(out_of(f))
            try:
                part.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                res["error"] = f"cannot write output: {e}"
                res["local"] = True
                return res
            with state_lock:
                parts.add(part)
            res["part"] = part
            t_call = time.monotonic()
            res["container"] = True
            slot, cold = acquire_slot()
            with state_lock:
                containers += 1  # counted when the call starts, even if it is cancelled
                if cold:
                    distinct_containers += 1
            stream = None

            def on_event(ev: dict) -> None:
                track_progress(f, ev)
                if not live or ev.get("stage") != "enhancing":
                    return
                frac = ev.get("progress")
                if frac is None:
                    dur = float(ev.get("duration") or 0.0)
                    frac = float(ev.get("processed") or 0.0) / dur if dur else 0.0
                frac = max(0.0, min(1.0, float(frac)))
                with state_lock:
                    ofrac, eta = overall()
                    progress(f"[{pos.get(f, 1)}/{total}]", frac,
                             f"{float(ev.get('processed') or 0):6.1f}/"
                             f"{float(ev.get('duration') or 0):.1f} s"
                             f" · {len(completed)}/{total} files · audio {ofrac * 100:.0f}%"
                             + (f" · {eta}" if eta else "")
                             + f" · {f.name}")

            try:
                kwargs = dict(sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                              silence_skip=silence, mono=args.mono, amp=args.amp,
                              start=args.start, end=args.end, out_fmt=ext)
                if accepts_cancel:
                    kwargs["cancel"] = cancel_event
                if accepts_stream:
                    kwargs["stream"] = True
                stream = pool.run_stream.remote_gen(payload, up_suffix, **kwargs)
                info = _consume_stream(stream, part, cancel=cancel_event, on_event=on_event)
                res.update(info)
                res["wall"] = max(0.0, time.monotonic() - t_call)
                if cancel_event.is_set():
                    res["status"] = "cancelled"
                    return res
                if info["expected"] == 0:
                    res["error"] = "incomplete stream: no data arrived"
                    res["retry"] = True
                    return res
                if not info["complete"]:
                    res["error"] = f"incomplete stream: {info['seen']}/{info['expected']} chunks"
                    res["retry"] = True
                    return res
                if loudness is not None:
                    try:
                        res["loudness"] = apply_loudness(f, part)
                    except Exception as e:
                        res["error"] = f"loudness processing failed: {e}"
                        res["retry"] = False
                        res["local"] = True
                        res["wall"] = max(0.0, time.monotonic() - t_call)
                        return res
                res["status"] = "ok"
                return res
            except _StreamCancelled:
                res["status"] = "cancelled"
                res["wall"] = max(0.0, time.monotonic() - t_call)
                return res
            except _StreamError as e:
                res["error"] = str(e)
                res["wall"] = max(0.0, time.monotonic() - t_call)
                return res
            except KeyboardInterrupt:
                cancel_event.set()
                res["interrupt"] = True
                res["wall"] = max(0.0, time.monotonic() - t_call)
                return res
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                res["retry"] = _is_retryable(e)
                res["auth"] = _is_auth_error(e)
                res["deployed_missing"] = deployed and _is_deployed_missing(e)
                res["local"] = (isinstance(e, OSError) and not res["retry"]
                                and not res["deployed_missing"])
                res["wall"] = max(0.0, time.monotonic() - t_call)
                return res
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()  # a closed stream cancels the server at its next window
                    except Exception:
                        pass
                wall = res.get("wall") or max(0.0, time.monotonic() - t_call)
                res["wall"] = wall
                server_s = max(res.get("elapsed", 0.0), res.get("gpu", 0.0))
                release_slot(slot)
                with state_lock:
                    if cold:
                        container_s += (max(wall, server_s + startup_s) if server_s > 0
                                        else max(wall, startup_s))
                    else:
                        container_s += max(wall, server_s)

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=parallel,
                                                   thread_name_prefix="reuse-batch")
        futures = {ex.submit(stream_one, f): f for f in group}
        deployed_missing: list[tuple[Path, dict]] = []
        try:
            for fut in concurrent.futures.as_completed(futures):
                f = futures[fut]
                try:
                    res = fut.result()
                except KeyboardInterrupt:
                    cancel_event.set()
                    raise
                except Exception as e:  # stream_one catches, but never lose a file
                    res = {"file": f, "status": "error",
                           "error": f"{type(e).__name__}: {str(e)[:160]}",
                           "retry": _is_retryable(e), "auth": _is_auth_error(e),
                           "deployed_missing": deployed and _is_deployed_missing(e),
                           "interrupt": False, "container": False, "audio": 0.0,
                           "gpu": 0.0, "elapsed": 0.0, "wall": 0.0, "part": None}
                wall = res.get("wall", 0.0)
                server_s = max(res.get("elapsed", 0.0), res.get("gpu", 0.0))
                with state_lock:
                    in_flight.pop(f, None)
                if res.get("deployed_missing"):
                    deployed_missing.append((f, res))
                    continue
                if res.get("interrupt"):
                    cancel_event.set()
                    raise KeyboardInterrupt
                if res.get("auth"):
                    cancel_event.set()
                    for other in futures:
                        other.cancel()
                    raise _Abort(f"error: {_NOT_SIGNED_IN}", rc=1)
                if res.get("status") == "cancelled":
                    _unlink(res.get("part"))
                    continue
                if res.get("status") != "ok":
                    fail(f, res.get("error") or "unknown error", retry=bool(res.get("retry")),
                         local=bool(res.get("local")))
                    _unlink(res.get("part"))
                    continue
                gpu_file = ((res.get("gpu") or res.get("elapsed") or 0.0) if server_s > 0
                            else max(0.0, wall - startup_s))
                audio = res.get("audio") or durations.get(f, 0.0)
                suffix = f"  ({audio:.1f} s audio · {gpu_file:.1f} s gpu)" if gpu_file else ""
                try:
                    ok = _save_result(f, res.get("part"), out_dir, names, suffix=suffix,
                                      lock=state_lock)
                except OSError as e:
                    fail(f, f"cannot write output: {e}", local=True)
                    _unlink(res.get("part"))
                    continue
                if not ok:
                    fail(f, "the job returned no audio", retry=True)
                    _unlink(res.get("part"))
                    continue
                with state_lock:
                    done += 1
                    completed.add(f)
                    audio_s += audio
                    gpu_s += gpu_file
                record_done(f, audio, gpu_file, res.get("rate"), res.get("channels"),
                            loudness_report=res.get("loudness"),
                            gpu_pass=res.get("gpu_pass", 0.0))
            if deployed_missing:
                with state_lock:
                    can_fallback = not completed and not modal_failed
                if can_fallback:
                    raise _DeployedMissing(
                        deployed_missing[0][1].get("error") or "deployed app not found")
                for f, res in deployed_missing:
                    fail(f, res.get("error") or "unknown error", retry=bool(res.get("retry")))
                    _unlink(res.get("part"))
        except KeyboardInterrupt:
            cancel_event.set()
            for fut in futures:
                fut.cancel()
            raise
        finally:
            ex.shutdown(wait=True, cancel_futures=True)

    def retry_pass() -> None:
        """One more try for transport/container failures, one file at a time."""
        nonlocal done, retried, audio_s, gpu_s, container_s, containers, distinct_containers
        if not retryable:
            return
        print(f"\nretrying {len(retryable)} failed file(s)…", file=sys.stderr)
        try:
            pool1 = make_pool(gpu=gpu) if deployed else make_pool(gpu=gpu, **_retry_policy())
        except _DeployedMissing:
            raise
        except Exception as e:
            print(f"  {_explain(e)}", file=sys.stderr)
            return
        accepts_stream1 = _accepts_stream(pool1.run_stream)
        for i, f in enumerate(list(retryable), 1):
            if f in completed:
                continue
            print(f"  retrying {i}/{len(retryable)}: {f.name}", file=sys.stderr)
            try:
                payload, up_suffix = _upload_payload(f, ext)
            except OSError as e:
                fail(f, f"unreadable: {e}", local=True)
                continue
            part = _part_path(out_of(f))
            try:
                part.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                fail(f, f"cannot write output: {e}", local=True)
                continue
            parts.add(part)
            t_call = time.monotonic()
            containers += 1
            distinct_containers += 1  # the retry pool is a separate call: bill a cold start
            stream = None
            try:
                retry_kw = {"stream": True} if accepts_stream1 else {}
                stream = pool1.run_stream.remote_gen(
                    payload, up_suffix, sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                    silence_skip=silence, mono=args.mono, amp=args.amp, start=args.start,
                    end=args.end, out_fmt=ext, **retry_kw)
                info = _consume_stream(stream, part)
            except Exception as e:  # one failure must never abandon the rest of the queue
                if deployed and _is_deployed_missing(e) and not completed and not modal_failed:
                    raise _DeployedMissing(str(e)) from e
                container_s += max(time.monotonic() - t_call, startup_s)
                _unlink(part)
                print(f"  {f.name}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
                continue  # stays failed, already recorded
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            wall = max(0.0, time.monotonic() - t_call)
            server_s = max(info["elapsed"], info["gpu"])
            container_s += (max(wall, server_s + startup_s) if server_s > 0
                            else max(wall, startup_s))
            if info["expected"] == 0:
                _unlink(part)
                fail(f, "the job returned no audio")
                continue
            if not info["complete"]:
                _unlink(part)
                fail(f, f"incomplete stream: {info['seen']}/{info['expected']} chunks")
                continue
            loud = None
            if loudness is not None:
                try:
                    loud = apply_loudness(f, part)
                except Exception as e:
                    _unlink(part)
                    fail(f, f"loudness processing failed: {e}", local=True)
                    continue
            try:
                ok = _save_result(f, part, out_dir, names)
            except OSError as e:
                fail(f, f"cannot write output: {e}", local=True)
                continue
            if not ok:
                fail(f, "the job returned no audio")
                continue
            gpu_file = ((info["gpu"] or info["elapsed"] or 0.0) if server_s > 0
                        else max(0.0, wall - startup_s))
            retried += 1
            done += 1
            completed.add(f)
            failed_paths.pop(fail_key(f), None)
            with state_lock:
                in_flight.pop(f, None)
            audio = info["audio"] or durations.get(f, 0.0)
            audio_s += audio
            gpu_s += gpu_file
            record_done(f, audio, gpu_file, info.get("rate"), info.get("channels"),
                        loudness_report=loud, gpu_pass=info.get("gpu_pass", 0.0))

    def summary(rc: int, error: str = "") -> int:
        """The human summary and the --json object: always printed, whatever happened."""
        nonlocal container_s
        if held and man.pending:  # the normal path already flushed inside the lock
            try:
                with _out_dir_lock(out_dir):
                    man.flush()
            except _OutDirBusy:
                pass  # a newer run owns the folder; its merge keeps what it could read
            except OSError as e:
                flush_err = f"cannot write the manifest: {e}"
                print(f"\nwarning: {flush_err}", file=sys.stderr)
                error = f"{error}; {flush_err}" if error else flush_err
        for part in list(parts):
            _unlink(part)
        for part in out_dir.rglob(f"*.part.{os.getpid()}"):
            _unlink(part)
        wall = time.time() - t0
        cancelled_files = sum(1 for msg in failed_paths.values() if msg == "cancelled")
        failed = len(failed_paths) - cancelled_files
        if container_s <= 0.0 and containers:
            container_s = startup_s * containers  # died before a call returned
        cost = price_seconds(container_s, gpu)
        if cancelled:
            print(f"\ncancelled after {_fmt_s(wall)}: {done} enhanced, "
                  f"{cancelled_files} cancelled, {failed} failed -> {out_dir}", file=sys.stderr)
        else:
            print(f"\nbatch done in {_fmt_s(wall)}: {done} enhanced, {failed} failed -> {out_dir}"
                  f"{_throughput(audio_s, wall)} · {gpu} ~${cost:.2f}", file=sys.stderr)
        loud_fields = _loudness_summary(loudness_done, loudness, true_peak)
        if loudness is not None and loudness_done:
            def _fmt_l(v, unit=""):
                return f"{v:.1f}{unit}" if v is not None else "n/a"
            print(f"loudness: {loud_fields['loudness_files']} file(s) · input "
                  f"{_fmt_l(loud_fields['input_lufs'])} -> output "
                  f"{_fmt_l(loud_fields['output_lufs'])} LUFS (target {loudness:g}) · "
                  f"max true peak {_fmt_l(loud_fields['output_tp_dbtp'])} dBTP "
                  f"(target {true_peak:g})", file=sys.stderr)
            if loud_fields["loudness_warnings"]:
                print(f"warning: {loud_fields['loudness_warnings']} file(s) did not reach "
                      f"the loudness target under the true-peak ceiling", file=sys.stderr)
        if as_json:
            print(json.dumps(_summary_json(
                out_dir, args, done=done, failed=failed, seconds=round(wall, 1),
                cost_usd=round(cost, 4), audio_seconds=round(audio_s, 1),
                gpu_seconds=round(gpu_s, 1), container_seconds=round(container_s, 1),
                throughput=round(audio_s / wall, 2) if wall > 0 else 0.0,
                rtf=round(gpu_s / audio_s, 3) if audio_s > 0 else 0.0,
                gpu_only_seconds=round(gpu_only_s, 1),
                cpu_seconds=round(cpu_s_total, 1),
                rtf_gpu=round(gpu_only_s / audio_s, 3) if audio_s > 0 else 0.0,
                estimated_gpu_seconds=round(estimated_gpu_s, 1),
                estimate_ratio=(round(gpu_s / estimated_gpu_s, 3)
                                if estimated_gpu_s > 0 else 0.0),
                estimated_model_gpu_seconds=round(estimated_model_gpu_s, 1),
                estimated_cpu_seconds=round(estimated_cpu_s, 1),
                failed_files=dict(failed_paths), skipped=skipped, retried=retried,
                containers=containers, distinct_containers=distinct_containers,
                deployed=deployed,
                cancelled=cancelled,
                cancelled_files=cancelled_files,
                youtube=list(youtube or []),
                **loud_fields,
                **({"error": error} if error else {}))))
        if failed_paths:
            print("failed files:", file=sys.stderr)
            for path, err in failed_paths.items():
                print(f"  {_failure_label(path)}: {err[:160]}", file=sys.stderr)
        if cancelled:
            sync.send("cancelled", progress=1.0)
        elif rc == 0:
            first_out = ""
            for ent in man.man.get("files", {}).values():
                if isinstance(ent, dict) and ent.get("status") == "done" and ent.get("output"):
                    cand = out_dir / ent["output"]
                    if cand.is_file():
                        first_out = str(cand)
                        break
            total_size = sum(int(f.get("out_size") or 0) for f in man.man.get("files", {}).values())
            sync.send("done", progress=1.0, result_path=first_out or None,
                      size=Path(first_out).stat().st_size if first_out else total_size,
                      batch_size=total_size)
        else:
            sync.send("error", message=error or "batch failed", progress=1.0)
        return rc

    try:
        with _out_dir_lock(out_dir):
            held.append(True)
            _clean_stale_parts(out_dir)
            if requested_parallel > 10:
                print("note: capping --parallel at 10 (Modal's Starter plan allows 10 "
                      "concurrent GPUs)", file=sys.stderr)
            try:
                max_bytes = _max_group_bytes()
            except ValueError as e:
                raise _Abort(f"error: {e}", rc=2) from None
            runnable = preflight()
            if not runnable:
                raise _Abort(f"error: every one of the {total} input file(s) cannot be enhanced "
                             "(see the errors above) - nothing was launched", rc=2)
            try:
                plan = _estimate_plan(runnable, cfg, args, durations=durations, single=False)
                plan_files.update(plan["per_file"])
                estimated_model_gpu_s = plan["gpu_s"]
                estimated_cpu_s = plan["cpu_s"]
                estimated_gpu_s = estimated_model_gpu_s + estimated_cpu_s
            except Exception:
                pass  # the run still proceeds; the summary reports 0 (unknown)
            groups = list(_groups(runnable, max_bytes))
            # Serial batches: transcode the first group's upload payloads while
            # Modal sets up the app (app.run() is ~3 s of network setup; the
            # local WAV -> FLAC pass is ~0.5-0.8 s per 10-minute file).
            first_group = [f for f in (groups[0] if groups else []) if f not in completed]
            prefetched: dict[Path, tuple[bytes, str]] = {}
            prefetch_errors: dict[Path, Exception] = {}
            prefetch_thread = None
            if parallel == 1 and first_group:
                def prefetch_first_group() -> None:
                    for f in first_group:
                        try:
                            prefetched[f] = _upload_payload(f, ext)
                        except Exception as e:  # noqa: BLE001 - reported per file below
                            prefetch_errors[f] = e

                prefetch_thread = threading.Thread(target=prefetch_first_group, daemon=True)
                prefetch_thread.start()
            budget_mb = f"{max_bytes / 1048576:.3g}"
            if parallel == 1 and len(runnable) > 1 and all(len(g) == 1 for g in groups):
                print(f"note: REUSE_BATCH_MB={budget_mb} starts one container per file - "
                      "raise it to share one warm container", file=sys.stderr)
            for f in runnable:
                try:
                    size = f.stat().st_size
                except OSError:
                    continue
                if max_bytes and size > max_bytes:
                    print(f"note: {f.name} is {size / 1048576:.1f} MB - larger than the {budget_mb} MB "
                          "group budget, so it is sent whole and memory will spike", file=sys.stderr)
            def run_all() -> None:
                for group in groups:
                    pending = [f for f in group
                               if f not in completed and fail_key(f) not in failed_paths]
                    if not pending:
                        continue
                    if parallel > 1:
                        parallel_group(pending)  # each task reads its own file
                    else:
                        items = []
                        for f in pending:
                            if prefetch_thread is not None and f in first_group:
                                prefetch_thread.join()
                                if f in prefetch_errors:
                                    fail(f, f"unreadable: {prefetch_errors[f]}", local=True)
                                    continue
                                payload, up_suffix = prefetched[f]
                            else:
                                try:
                                    payload, up_suffix = _upload_payload(f, ext)
                                except OSError as e:  # one unreadable file must not stop the batch
                                    fail(f, f"unreadable: {e}", local=True)
                                    continue
                            items.append((str(f), up_suffix, payload))
                        if not items:
                            continue
                        stream_group(pending, items)
                        if prefetch_thread is not None:
                            prefetched.clear()  # first group done: release the payloads
                            prefetch_errors.clear()
                            first_group.clear()
                    man.flush()  # a group boundary is a checkpoint
                retry_pass()  # still inside app.run(): the retry pool is called from here

            if deployed:
                try:
                    run_all()
                except _DeployedMissing:
                    print(f"note: deployed app '{APP_NAME}' not found or unreachable - "
                          "falling back to ephemeral modal run "
                          "(reuse-server is local-only; no deployment expected)",
                          file=sys.stderr)
                    deployed = False
                    startup_s = STARTUP_S
                    containers = distinct_containers = 0
                    container_s = 0.0
                    retryable.clear()
                    for part in list(parts):
                        _unlink(part)
                    parts.clear()
                    with app.run():
                        run_all()
            else:
                with app.run():
                    run_all()
            man.flush()
    except _Abort as a:
        if a.rc == 1:  # auth/config: nothing else can work, so do not spend more
            for f in files:
                if f not in completed and fail_key(f) not in failed_paths:
                    fail(f, str(a))
        print(f"\n{a}", file=sys.stderr)
        return summary(a.rc, str(a))
    except _OutDirBusy as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return summary(2, str(e))
    except KeyboardInterrupt:
        cancelled = True
        for f in files:
            if f not in completed and fail_key(f) not in failed_paths:
                failed_paths[fail_key(f)] = "cancelled"
        return summary(130, "cancelled")
    except Exception as e:
        msg = _explain(e)
        print(f"\n{msg}", file=sys.stderr)
        return summary(1, msg)
    if getattr(args, "open", False) and not failed_paths:
        try:
            if batch:
                _open_in_default_app(out_dir)
            elif len(paths) == 2:
                _open_in_default_app(Path(paths[1]).expanduser())
        except Exception:
            pass
    return summary(0 if not failed_paths else 1)


def cmd_enhance(args) -> int:
    parser = getattr(args, "_parser", None)
    paths = list(args.input)
    url_inputs = list(dict.fromkeys(p for p in paths if _youtube_input(p)))
    # CLI-only values decide the grammar and the batch-only flag checks; config
    # defaults must not turn a single-file IN OUT run into a batch.
    out_ext_cli = getattr(args, "out_ext", None)
    parallel_cli = getattr(args, "parallel", None)
    skip_existing_cli = bool(getattr(args, "skip_existing", False))
    preserve_tree_cli = bool(getattr(args, "preserve_tree", False))
    trust_existing_cli = bool(getattr(args, "trust_existing", False))
    # Grammar: two paths = IN OUT (the classic single-file form); a folder,
    # more than two paths, --out-dir or any YouTube link = batch (two files
    # need --out-dir; YouTube links download into one batch). Config defaults
    # must not turn a single-file IN OUT run into a batch.
    batch = (bool(args.out_dir) or len(paths) > 2 or bool(url_inputs)
             or any(Path(i).is_dir() for i in paths))
    try:
        cfg_file = _load_config()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        if getattr(args, "json", False) and batch:
            print(json.dumps(_summary_json(
                Path(getattr(args, "out_dir", None) or "enhanced").expanduser(),
                args, error=str(e))))
        return 2
    _apply_config(args, cfg_file)
    out_ext = getattr(args, "out_ext", None)
    parallel_given = getattr(args, "parallel", None)
    trust_existing = bool(getattr(args, "trust_existing", False))
    force = bool(getattr(args, "force", False))

    if not batch:
        for flag, given in (("--out-ext", out_ext_cli is not None),
                            ("--skip-existing", skip_existing_cli),
                            ("--preserve-tree", preserve_tree_cli),
                            ("--trust-existing", trust_existing_cli)):
            if given:
                msg = f"{flag} only applies to a batch: pass a folder or --out-dir"
                if parser is not None:
                    parser.error(msg)  # usage + exit 2, like any other invalid argument
                print(f"error: {msg}", file=sys.stderr)
                return 2
        if parallel_cli is not None:
            print("note: --parallel only applies to a batch - running one file", file=sys.stderr)
        # batch-only config defaults do not apply to a single-file run
        args.out_ext = "flac"
        args.parallel = parallel_cli or 1
        args.skip_existing = False
        args.preserve_tree = False
        args.trust_existing = False
    else:
        args.out_ext = out_ext or "flac"
        args.parallel = parallel_given or 1
        args.skip_existing = bool(args.skip_existing)
        args.preserve_tree = bool(args.preserve_tree)
        args.trust_existing = bool(args.trust_existing)
    args.deployed = _deployed_mode(args)
    ext = args.out_ext
    yt_sources: list[dict] = []  # YouTube source summaries for --json

    if not _require_engine():
        if getattr(args, "json", False) and batch:
            print(json.dumps(_summary_json(Path(args.out_dir or "enhanced"), args,
                                           error="the bundled audio engine (reuse_core) is not importable")))
        return 2
    cfg = {"sr": 0, "window": 0.0, "hop": 0.0}
    if args.preset:
        cfg.update(PRESETS[args.preset])
    if args.sr is not None:
        cfg["sr"] = args.sr
    if args.window is not None:
        cfg["window"] = args.window
    if args.hop is not None:
        cfg["hop"] = args.hop

    def bad(msg: str) -> int:
        """A local refusal: exit 2, and never a prose-only answer to --json."""
        print(f"error: {msg}", file=sys.stderr)
        if getattr(args, "json", False) and batch:
            extra = {"youtube": yt_sources} if yt_sources else {}
            print(json.dumps(_summary_json(Path(args.out_dir or "enhanced"), args,
                                           error=msg, **extra)))
        return 2

    # validate locally: a bad config must not cost a GPU startup first
    try:
        args.loudness, args.true_peak = _resolve_loudness(args)
        eq_gains = _resolve_eq(args)
        args.eq_gains = eq_gains
    except ValueError as e:
        return bad(str(e))
    if args.sr is not None and args.sr != 0 and not 8000 <= args.sr <= 48000:
        return bad("--sr must be 0 (auto) or between 8000 and 48000")
    if cfg["window"] > 30:
        return bad("--window max is 30 s (GPU memory)")
    if cfg["window"] > 0 and cfg["hop"] > cfg["window"]:
        # a preset hop must not outlive an explicit --window override
        cfg["hop"] = cfg["window"] / 2
    if cfg["window"] == 0 and cfg["hop"] > 30:
        return bad("--hop max is 30 s with an automatic window")

    if batch:
        if args.out_dir:
            args.out_dir = str(Path(args.out_dir).expanduser())
        elif cfg_file.get("out_dir"):
            args.out_dir = str(Path(cfg_file["out_dir"]).expanduser())
        out_dir = Path(args.out_dir or "enhanced")
        if out_dir.exists() and not out_dir.is_dir():
            return bad(f"{out_dir} is not a folder")
        local_inputs = [p for p in paths if not _youtube_input(p)]
        youtube_mode = bool(url_inputs)
        yt_plan: list[dict] = []
        if youtube_mode:
            if (len(paths) == 2 and len(url_inputs) == 1
                    and not _is_http_url(local_inputs[0])
                    and not Path(local_inputs[0]).exists()):
                return bad("two paths mean INPUT OUTPUT for local files; YouTube links run as a "
                           "batch - pass --out-dir DIR (outputs are named by the video title)")
            if not yt.ready():
                try:
                    yt.command()
                except yt.YouTubeError as e:
                    return bad(str(e))
            try:
                for raw in url_inputs:
                    view = yt.resolve(raw)
                    entries = view.get("entries") or []
                    if view.get("truncated"):
                        print(f"note: {view.get('title') or raw} lists {view.get('count')} "
                              f"videos; processing the first {len(entries)}", file=sys.stderr)
                    source = {"url": raw, "title": view.get("title") or "",
                              "kind": view.get("kind") or "video", "id": view.get("id") or "",
                              "videos": 0, "downloaded": 0, "skipped": 0, "failed": [],
                              "truncated": bool(view.get("truncated"))}
                    for e in entries:
                        vid = str(e.get("id") or "")
                        if vid and any(item["id"] == vid for item in yt_plan):
                            continue  # the same video twice in one run is one output
                        url = str(e.get("url") or (f"https://www.youtube.com/watch?v={vid}"
                                                   if vid else ""))
                        yt_plan.append({
                            "id": vid, "url": url,
                            "title": str(e.get("title") or vid or "video"),
                            "duration": float(e.get("duration") or 0.0),
                            "channel": str(e.get("channel") or ""),
                            "source_index": len(yt_sources),
                            "stable": (f"https://www.youtube.com/watch?v={vid}"
                                       if vid else url),
                        })
                        source["videos"] += 1
                    yt_sources.append(source)
            except yt.YouTubeError as e:
                return bad(str(e))
        collected = _collect(local_inputs) if local_inputs else []
        root = out_dir.resolve()
        local_files = [f for f in collected if not f.resolve().is_relative_to(root)]
        if collected and not local_files and not yt_plan and not getattr(args, "force", False):
            return bad(f"all {len(collected)} input file(s) are inside the output folder {out_dir} "
                       "- pick an --out-dir outside it, or pass --force to enhance in place "
                       "(outputs are <stem>.enhanced.<ext>, so the source is not overwritten)")
        local_files, previous = _previous_outputs(local_files, local_inputs)
        min_dur = getattr(args, "min_duration", None)
        limit = getattr(args, "limit", None)
        if min_dur is not None and min_dur > 0:
            local_files = [f for f in local_files if (_audio_duration(f) or 0) >= min_dur]
            yt_plan = [it for it in yt_plan if (it.get("duration") or 0) >= min_dur]
        if limit is not None and limit >= 0:
            local_files = local_files[:limit]
            yt_plan = yt_plan[:max(0, limit - len(local_files))]
        if previous:
            print(f"skipping {len(previous)} previous output(s) (*.enhanced.* or in an output folder)",
                  file=sys.stderr)
        if not local_files and not yt_plan:
            return bad("no audio files found"
                       + (f" ({len(previous)} previous output(s) were skipped)" if previous else ""))
        video = [f for f in local_files if f.suffix.lower() in VIDEO_EXT]
        if video and f".{ext}" not in VIDEO_EXT:
            print(f"note: {len(video)} input(s) are video - --out-ext {ext} keeps the enhanced "
                  "audio only (use --out-ext mp4 to keep the picture)", file=sys.stderr)
        rel = _rel_paths(local_inputs, local_files) if args.preserve_tree else None
        local_names = _batch_names(local_files, ext, rel) if local_files else {}
        man = None
        if yt_plan or args.skip_existing:
            man = _load_manifest(out_dir, keep_bad=not args.dry_run)
        if yt_plan:
            files_man = (man or {}).get("files") or {}
            current = {item.get("stable") or item.get("url") or "" for item in yt_plan}
            own = []
            for item in yt_plan:
                ent = files_man.get(item.get("stable") or item.get("url") or "")
                out = ent.get("output") if isinstance(ent, dict) else None
                own.append(out if isinstance(out, str) and out else None)
            used = {_name_key(n) for n in local_names.values()}
            used |= {_name_key(ent["output"]) for key, ent in files_man.items()
                     if key not in current and isinstance(ent, dict)
                     and isinstance(ent.get("output"), str) and ent["output"]}
            stems = [_youtube_name(item["title"], item["id"]) for item in yt_plan]
            outputs = _youtube_outputs(stems, used=used, ext=ext, own=own)
            for item, stem, output in zip(yt_plan, stems, outputs):
                item["stem"] = stem
                item["output"] = output
        if not args.dry_run:  # a dry run creates nothing
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                return bad(f"cannot use {out_dir} as the output folder: {e}")
        skipped_local = skipped_yt = 0
        if args.skip_existing:
            sh = _settings_hash(cfg, args, ext)
            have_manifest = (out_dir / MANIFEST).exists()

            def finished(f: Path) -> bool:
                dst = out_dir / local_names[f]
                try:
                    if not dst.is_file():
                        return False
                    size = dst.stat().st_size
                except OSError:
                    return False
                if size <= 0:
                    return False
                ent = _manifest_entry(man, f)
                if ent is None:
                    # nothing recorded this file: only an explicit --trust-existing may vouch
                    return trust_existing and not have_manifest
                try:
                    st = f.stat()
                except OSError:
                    return False
                if not (ent.get("status") == "done" and ent.get("settings") == sh
                        and ent.get("size") == st.st_size
                        and ent.get("mtime") == int(st.st_mtime)
                        and ent.get("output") == local_names[f]):
                    return False
                mine = {str(f.resolve()), str(f)}
                for key, other in (man.get("files") or {}).items():
                    if key in mine or not isinstance(other, dict):
                        continue
                    other_out = other.get("output")
                    if (isinstance(other_out, str) and other_out
                            and _name_key(other_out) == _name_key(local_names[f])):
                        return False  # another input claims this output: not provably ours
                out_size = ent.get("out_size")
                return out_size in (None, size)  # a short result is never "finished"

            keep = [f for f in local_files if not finished(f)]
            skipped_local = len(local_files) - len(keep)
            if skipped_local:
                print(f"skipping {skipped_local} finished files in {out_dir}", file=sys.stderr)
            if skipped_local and not have_manifest:  # now a manifest-backed batch output folder
                if not args.dry_run:
                    for f in local_files if trust_existing else []:
                        dst = out_dir / local_names[f]
                        try:
                            st, size = f.stat(), dst.stat().st_size
                        except OSError:
                            continue
                        man["files"][str(f.resolve())] = {
                            "input": str(f), "output": local_names[f], "settings": sh,
                            "status": "done", "size": st.st_size, "mtime": int(st.st_mtime),
                            "out_size": size}
                    try:
                        _save_manifest(out_dir, man)
                    except OSError as e:
                        print(f"warning: cannot write the manifest: {e}", file=sys.stderr)
            local_files = keep
            if yt_plan:
                keep_yt = []
                for item in yt_plan:
                    if _youtube_finished(man, out_dir, item, sh):
                        skipped_yt += 1
                        yt_sources[item["source_index"]]["skipped"] += 1
                    else:
                        keep_yt.append(item)
                if skipped_yt:
                    print(f"skipping {skipped_yt} finished YouTube video(s) in {out_dir}",
                          file=sys.stderr)
                yt_plan = keep_yt
        skipped = skipped_local + skipped_yt
        yt_json = {"youtube": yt_sources} if yt_sources else {}
        if not local_files and not yt_plan:
            if skipped:
                if getattr(args, "dry_run", False):
                    return _estimate([], cfg, args, skipped=skipped)
                if args.json:
                    print(json.dumps(_summary_json(out_dir, args, skipped=skipped, **yt_json)))
                return 0
            return bad("no audio files found"
                       + (f" ({len(previous)} previous output(s) were skipped)" if previous else ""))
        if getattr(args, "dry_run", False):
            placeholders: dict[Path, dict] = {}
            files = list(local_files)
            for i, item in enumerate(yt_plan):
                ph = Path(f"_youtube_{item['id'] or i}.m4a")
                while ph in placeholders or ph in files:
                    ph = Path(f"_youtube_{item['id'] or i}_{len(placeholders)}.m4a")
                placeholders[ph] = {"duration_s": item["duration"],
                                    "channels": int(item.get("channels") or 2),
                                    "rate": 48000, "has_video": ext == "mp4",
                                    "identical": False}
                files.append(ph)
            if placeholders:
                print(f"note: YouTube dry run resolves metadata only ({len(placeholders)} video(s), "
                      "nothing downloaded); channels and content rate are estimated",
                      file=sys.stderr)
                missing_dur = sum(1 for item in yt_plan if item["duration"] <= 0)
                if missing_dur:
                    print(f"note: {missing_dur} YouTube video(s) reported no duration - "
                          "priced at 0 s", file=sys.stderr)
            return _estimate(files, cfg, args, probed=placeholders or None, skipped=skipped)
        if not _require_modal():
            if args.json:
                print(json.dumps(_summary_json(out_dir, args,
                                               error="the Modal client is not available",
                                               **yt_json)))
            return 2
        if not yt_plan:
            return _run_batch(local_files, out_dir, cfg, args, local_names, skipped=skipped,
                              **({"youtube": yt_sources} if yt_sources else {}))
        quality = "video" if ext == "mp4" else "audio"
        pre_failed: dict[str, str] = {}
        downloaded: dict[int, Path] = {}
        try:
            with tempfile.TemporaryDirectory(prefix="reuse_yt_") as tmp_name:
                tmp_root = Path(tmp_name)
                live = sys.stderr.isatty() or bool(getattr(args, "progress", False))
                total_yt = len(yt_plan)
                for idx, item in enumerate(yt_plan):
                    i = idx + 1
                    dest = tmp_root / f"{i:04d}"
                    dest.mkdir(parents=True, exist_ok=True)
                    label = item["stem"]
                    if live:
                        sys.stderr.write(f"\r  [{i}/{total_yt}] downloading {label[:60]}   ")
                        sys.stderr.flush()
                    else:
                        print(f"  [{i}/{total_yt}] downloading {label}", file=sys.stderr)

                    def on_progress(frac, i=i, label=label):
                        if live:
                            sys.stderr.write(f"\r  [{i}/{total_yt}] {_bar(frac, 16)} "
                                             f"{frac * 100:5.1f}%  {label[:60]}   ")
                            sys.stderr.flush()

                    try:
                        path = yt.download(item["url"], dest, quality,
                                           on_progress=on_progress)
                    except (yt.YouTubeError, OSError) as e:
                        if live:
                            sys.stderr.write("\n")
                        msg = str(e) or type(e).__name__
                        print(f"  [{i}/{total_yt}] failed: {label}: {msg}", file=sys.stderr)
                        pre_failed[item["url"]] = msg
                        yt_sources[item["source_index"]]["failed"].append(
                            {"url": item["url"], "title": label, "error": msg})
                        continue
                    suffix = path.suffix.lower() or (".mp4" if quality == "video" else ".m4a")
                    target = dest / f"{item['stem']}{suffix}"
                    try:
                        path.replace(target)
                    except OSError as e:
                        if live:
                            sys.stderr.write("\n")
                        msg = f"cannot stage the download: {e}"
                        print(f"  [{i}/{total_yt}] failed: {label}: {msg}", file=sys.stderr)
                        pre_failed[item["url"]] = msg
                        yt_sources[item["source_index"]]["failed"].append(
                            {"url": item["url"], "title": label, "error": msg})
                        continue
                    downloaded[idx] = target
                    yt_sources[item["source_index"]]["downloaded"] += 1
                    size_mb = target.stat().st_size / 1e6
                    if live:
                        sys.stderr.write(f"\r  [{i}/{total_yt}] downloaded {label[:60]} "
                                         f"({size_mb:.1f} MB)   \n")
                        sys.stderr.flush()
                    else:
                        print(f"  [{i}/{total_yt}] downloaded {label} ({size_mb:.1f} MB)",
                              file=sys.stderr)
                files = list(local_files) + [downloaded[i] for i in sorted(downloaded)]
                names = dict(local_names)
                sources: dict[Path, dict] = {}
                positions: dict[Path, int] = {}
                p = 0
                for f in local_files:
                    p += 1
                    positions[f] = p
                for i, item in enumerate(yt_plan):
                    p += 1
                    if i in downloaded:
                        path = downloaded[i]
                        names[path] = item["output"]
                        positions[path] = p
                        sources[path] = {"key": item["stable"], "source": "youtube",
                                         "source_url": item["stable"], "title": item["title"]}
                total_files = p
                if not downloaded and not local_files:
                    msg = "every YouTube download failed"
                    print(f"\nerror: {msg}", file=sys.stderr)
                    if args.json:
                        print(json.dumps(_summary_json(
                            out_dir, args, failed=len(pre_failed),
                            failed_files=dict(pre_failed), youtube=yt_sources, error=msg)))
                    return 2
                return _run_batch(files, out_dir, cfg, args, names, skipped=skipped,
                                  sources=sources or None, pre_failed=pre_failed or None,
                                  positions=positions or None, total_files=total_files,
                                  youtube=yt_sources)
        except KeyboardInterrupt:
            print("\ncancelled", file=sys.stderr)
            if args.json:
                print(json.dumps(_summary_json(out_dir, args, cancelled=True,
                                               error="cancelled", youtube=yt_sources)))
            return 130

    def single_fail(msg: str, code: int = 2) -> int:
        print(msg, file=sys.stderr)
        if getattr(args, "json", False):
            clean = msg[len("error: "):] if msg.startswith("error: ") else msg
            print(json.dumps({"error": clean}))
        return code

    if len(paths) != 2:
        return single_fail("error: reuse enhance INPUT OUTPUT  - or a folder/several files (--out-dir DIR)", 2)
    src, dst_arg = Path(paths[0]), paths[1]
    if not src.is_file():
        return single_fail(f"error: {src} not found", 2)
    dst = Path(dst_arg)
    if getattr(args, "name", None):
        stem = str(args.name).strip()
        if not stem or "/" in stem or "\\" in stem or stem in (".", ".."):
            return single_fail("error: --name must be a plain filename stem", 2)
        dst = dst.with_name(stem + dst.suffix)
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)  # never spend a GPU run on a bad path
        except OSError as e:
            return single_fail(f"error: cannot write to {dst.parent}: {e}", 2)
    if _too_long(dst):
        return single_fail(f"error: output path is too long ({len(os.fsencode(dst))} bytes)", 2)
    blocked = _output_blocked(dst)
    if blocked:
        return single_fail(f"error: {blocked}", 2)
    if not dry_run:
        try:
            with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".reuse-write-", delete=True):
                pass
        except OSError as e:
            return single_fail(f"error: cannot write to {dst.parent}: {e}", 2)
    from reuse_core.audio import probe
    try:
        info = probe(src)
        dur = info.duration_s
    except Exception as e:
        return single_fail(f"error: cannot read {src}: {_short_err(e)}", 2)
    ext = Path(dst_arg).suffix.lower().lstrip(".") or "flac"
    want = ext if ext in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"
    if not _ffmpeg_can_write(ext):
        return single_fail(f"error: unsupported output format .{ext} - ffmpeg cannot write it "
              "(use .flac, .wav, .mp3, .m4a or .mp4)", 2)
    if args.loudness is not None:
        loud_ext = "aac" if ext == "mp4" else ext
        codec = _LOUDNESS_CODECS.get(loud_ext)
        if codec is None:
            return single_fail(f"error: --loudness does not support .{ext} output - use .flac, .wav, "
                  ".mp3, .m4a, .mp4, .ogg or .opus", 2)
        encoders = _ffmpeg_encoders()
        if encoders is not None and codec[-1] not in encoders:
            return single_fail(f"error: --loudness needs the {codec[-1]} encoder for .{ext} output, "
                  "which this ffmpeg does not have", 2)
    ch_err = _channel_error(want, info.channels, args.mono)
    if ch_err:
        return single_fail(f"error: {ch_err}", 2)
    if src.suffix.lower() in _VIDEO_CONTAINERS:
        dur = _audio_duration(src) or dur  # crop the audio track, not the picture
    if args.start >= dur or (args.end > 0 and args.end <= args.start):
        return single_fail(f"error: invalid crop {args.start:g}-{args.end or dur:g} s of {dur:g} s", 2)
    eff = max(0.0, min(args.end or dur, dur) - args.start)
    if cfg["window"] <= 0 and cfg["hop"] > 0:
        w, _ = window_hop(0, cfg["hop"], eff)
        if cfg["hop"] > w:
            return single_fail(f"error: hop ({cfg['hop']:g} s) must not exceed the automatic window "
                  f"({w:g} s)", 2)
    if want == "mp4" and not _has_video(src):
        return single_fail("error: MP4 output needs a video input - this file has no video stream", 2)
    if dst.exists():
        if dst.resolve() == src.resolve():
            return single_fail(f"error: refusing to overwrite the input file {src} - pass a different output", 2)
        if dst.is_dir():
            return single_fail(f"error: {dst} is a folder - pass a file name, or --out-dir for a batch", 2)
        if not force:
            hint = ("  (two paths mean INPUT OUTPUT; use --out-dir for a batch)"
                    if dst.suffix.lower() in AUDIO_EXT else "")
            return single_fail(f"error: {dst} already exists - pass --force to overwrite it.{hint}", 2)
    if dry_run:
        args.out_ext = ext
        return _estimate([src], cfg, args, durations={src: eff})
    if not _require_modal():
        return 2

    from modal_app import Enhance, app

    # one file is idempotent: a crashed container may be retried (never batches)
    retry = _retry_policy()
    t0 = time.time()
    sync = _ConsoleSync(src.name, args.gpu, want)
    sync.announce()
    live = sys.stderr.isatty() or args.progress
    deployed = _deployed_mode(args)
    if deployed:
        print(f"note: deployed app '{APP_NAME}' - GPU memory snapshot "
              f"(bills up to {SCALEDOWN_S:.0f} s scaledown idle after the last call)",
              file=sys.stderr)

    def status(msg: str) -> None:
        """Stage line: redrawn in place on a terminal, plain lines otherwise."""
        if live:
            sys.stderr.write(f"\r  {msg}\u2026" + " " * 30)
        else:
            sys.stderr.write(f"  {msg}\u2026\n")
        sys.stderr.flush()
        sync.line(msg)

    tmp_dir = tempfile.TemporaryDirectory(prefix="reuse_")  # cleaned when this returns
    tmp = Path(tmp_dir.name) / f"enhanced.{want}"
    part = tmp.with_suffix(tmp.suffix + ".part")
    err, dur, gpu_pass = None, 0.0, 0.0

    def consume(stream) -> None:
        nonlocal err, dur, gpu_pass
        for item in stream:
            if isinstance(item, tuple) and item and item[0] == "chunk":
                _, ci, _ct, data = item
                with open(part, "wb" if ci == 0 else "ab") as fh:  # bounded memory
                    fh.write(data)
                continue
            ev = json.loads(item)
            stage = ev.get("stage")
            if stage == "enhancing":
                done, dur = ev.get("processed") or 0.0, ev.get("duration") or 0.0
                frac = ev.get("progress")
                if frac is None:
                    frac = done / dur if dur else 0.0
                frac = max(0.0, min(1.0, frac))
                sync.send("running", progress=frac,
                          elapsed=round(time.time() - t0, 1),
                          sample_rate=ev.get("sample_rate", 0))
                if not live:
                    continue  # the stream stays machine-readable without a bar
                el = time.time() - t0
                eta = f"eta {_fmt_s(el / frac - el)}" if frac > 0.03 else ""
                rate = f"{ev.get('sample_rate', 0) / 1000:g} kHz"
                sys.stderr.write(
                    f"\r  {_bar(frac)} {frac * 100:5.1f}%  {done:6.1f}/{dur:.1f} s  "
                    f"{rate}  {_fmt_s(el)} {eta}   ")
                sys.stderr.flush()
            elif stage == "error":
                err = ev.get("message")
            elif stage == "analyzing":
                # make the automatic choice visible instead of a black box
                if ev.get("sample_rate"):
                    status(f"auto rate {ev['sample_rate']} Hz - {ev.get('reason') or 'from content'}")
                elif ev.get("dual_mono"):
                    status("dual mono - one pass, layout kept")
            elif stage == "decoding":
                ch = ev.get("channels")
                status(f"decoding {ch or ''} channel{'s' if (ch or 1) > 1 else ''}")
            elif stage == "encoding":
                status("encoding")
            elif stage == "done":
                if ev.get("gpu_pass_s"):
                    gpu_pass = float(ev["gpu_pass_s"])
                _patch_header(part, ev.get("header"))

    try:
        with open(src, "rb"):
            pass
    except OSError as e:
        return single_fail(f"error: cannot read {src}: {e}", 1)

    # Transcode the upload payload (WAV -> FLAC) while Modal sets up the app:
    # the local ffmpeg pass is ~0.5-0.8 s and `app.run()` is ~3 s of network
    # setup, so overlapping them hides the transcode completely.
    upload: dict = {}

    def prepare_upload() -> None:
        try:
            upload["payload"], upload["suffix"] = _upload_payload(src, want)
        except OSError as e:
            upload["error"] = e

    upload_thread = threading.Thread(target=prepare_upload, daemon=True)
    upload_thread.start()

    def upload_ready() -> tuple[bytes, str] | None:
        upload_thread.join()
        if "error" in upload:
            return None
        return upload["payload"], upload["suffix"]

    def call_ephemeral() -> None:
        with app.run():
            ready = upload_ready()
            if ready is None:
                return
            payload, up_suffix = ready
            fn = Enhance.with_options(gpu=args.gpu, **retry)()
            stream_kw = {"stream": True} if _accepts_stream(fn.run_stream) else {}
            stream = fn.run_stream.remote_gen(
                audio=payload, suffix=up_suffix,
                sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                silence_skip=not args.no_silence_skip, mono=args.mono,
                amp=args.amp, start=args.start, end=args.end, out_fmt=want, **stream_kw)
            consume(stream)

    def call_deployed() -> None:
        ready = upload_ready()
        if ready is None:
            return
        payload, up_suffix = ready
        handle = _deployed_handle(args.gpu)
        stream_kw = {"stream": True} if _accepts_stream(handle.run_stream) else {}
        attempts = 3  # the ephemeral path gets Retries(max_retries=2); match it here
        for attempt in range(attempts):
            try:
                stream = handle.run_stream.remote_gen(
                    audio=payload, suffix=up_suffix,
                    sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                    silence_skip=not args.no_silence_skip, mono=args.mono,
                    amp=args.amp, start=args.start, end=args.end, out_fmt=want, **stream_kw)
                consume(stream)
                return
            except Exception as e:
                if (_is_deployed_missing(e) or not _is_retryable(e)
                        or attempt + 1 >= attempts):
                    raise
                time.sleep(2.0 * (2 ** attempt))

    try:
        if deployed:
            try:
                call_deployed()
            except Exception as e:
                if not _is_deployed_missing(e):
                    raise
                print(f"note: deployed app '{APP_NAME}' not found or unreachable - "
                      "falling back to ephemeral modal run "
                      "(reuse-server is local-only; no deployment expected)",
                      file=sys.stderr)
                deployed = False
                call_ephemeral()
        else:
            call_ephemeral()
    except KeyboardInterrupt:
        sync.send("cancelled")
        print("\ncancelled", file=sys.stderr)
        return 130
    except Exception as e:
        sync.send("error", message=_explain(e))
        print(file=sys.stderr)
        print(_explain(e), file=sys.stderr)
        return 1

    if "error" in upload:
        sync.send("error", message=str(upload["error"]))
        return single_fail(f"error: cannot read {src}: {upload['error']}", 1)
    print(file=sys.stderr)
    if err:
        sync.send("error", message=err)
        return single_fail(f"error: {err}", 1)
    if not part.exists() or part.stat().st_size == 0:
        sync.send("error", message="the job returned no audio")
        return single_fail("error: the job returned no audio", 1)
    local = None
    loud_report = None
    try:
        part.replace(tmp)
        local = dst.parent / f".reuse-{os.getpid()}-{time.time_ns()}.{ext}"
        if want == ext:  # the server already produced the final format
            shutil.copyfile(tmp, local)
        else:
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), str(local)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                return single_fail(f"error: ffmpeg could not write {dst}: {r.stderr[-300:]}", 1)
        if args.loudness is not None:
            try:
                loud_report = _normalize_loudness(local, ext, args.loudness, args.true_peak,
                                                  input_path=src, start=args.start,
                                                  duration=eff)
            except Exception as e:
                return single_fail(f"error: loudness processing failed: {e}", 1)
        os.replace(local, dst)
        local = None
        if eq_gains:
            _apply_eq(dst, eq_gains)
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    except OSError as e:
        return single_fail(f"error: cannot write {dst}: {e}", 1)
    finally:
        _unlink(local)
    wall = time.time() - t0
    if args.json:
        payload = {"output": str(dst), "seconds": round(wall, 1),
                   "audio_seconds": round(dur, 1), "gpu": args.gpu,
                   "deployed": deployed,
                   "cost_usd": round(price_seconds(wall, args.gpu), 4)}
        if gpu_pass:
            payload["gpu_pass_s"] = round(gpu_pass, 1)
        if loud_report:
            payload.update(loud_report)
        print(json.dumps(payload))
    else:
        print(f"done in {_fmt_s(wall)} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        if loud_report:
            if loud_report.get("loudness_skipped"):
                print(f"loudness: skipped ({loud_report['loudness_skipped']})")
            else:
                def _lv(key):
                    v = loud_report.get(key)
                    return f"{v:.1f}" if v is not None else "n/a"
                print(f"loudness: {_lv('input_lufs')} -> {_lv('output_lufs')} LUFS "
                      f"· true peak {_lv('output_tp_dbtp')} dBTP "
                      f"(target {loud_report['loudness_target']:g} LUFS / "
                      f"{loud_report['true_peak_target']:g} dBTP)")
    if loud_report and loud_report.get("loudness_ok") is False:
        print(f"warning: loudness: {loud_report.get('loudness_warning')}", file=sys.stderr)
    sync.send("done", progress=1.0, result_path=str(dst),
              size=dst.stat().st_size, duration=round(dur, 1),
              sample_rate=info.sample_rate, channels=info.channels)
    return 0


WATCH_PARTIAL_SUFFIXES = {".part", ".tmp", ".download", ".crdownload", ".partial"}


def cmd_transcript(args) -> int:
    """Search a YouTube video's auto-subtitles for a phrase and print timestamps."""
    url_raw = str(args.url)
    try:
        url = yt.normalize(url_raw)
    except yt.YouTubeError:
        url = url_raw  # non-YouTube URL: still pass it safely after --
    if not yt.ready():
        print(f"error: {yt.INSTALL_HINT}", file=sys.stderr)
        return 2
    try:
        cookie_args = yt.cookies_args()
    except yt.YouTubeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="reuse_subs_") as d:
        cmd = [*yt.command(), "--no-playlist", "--skip-download", "--write-auto-subs",
               "--sub-langs", "en.*", "--sub-format", "vtt", *cookie_args,
               "-o", str(Path(d) / "%(id)s"), "--", url]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"error: could not fetch subtitles: {e}", file=sys.stderr)
            return 1
        subs = list(Path(d).glob("*.vtt"))
        if r.returncode != 0 or not subs:
            hint = (" (YouTube may require a signed-in session or the native downloader: "
                    f"{yt.SETUP_HINT})" if yt._is_bot_check(r.stderr) or "sign in" in r.stderr.lower() else "")
            print(f"error: no subtitles available for that video: {r.stderr[-300:]}{hint}",
                  file=sys.stderr)
            return 1
        text = subs[0].read_text(errors="replace")
        query = " ".join(str(args.query or "").strip().lower().split())
        hits = []
        for block in re.split(r"\n\s*\n", text):
            lines = [ln for ln in block.strip().splitlines() if ln.strip()]
            if not lines:
                continue
            m = re.search(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})", lines[0])
            if not m:
                continue
            ts = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000
            body = " ".join(ln for ln in lines[1:] if "-->" not in ln).lower()
            body = re.sub(r"<[^>]+>", "", body)
            if not query or query in body:
                hits.append((ts, body[:160]))
        hits.sort()
        if getattr(args, "json", False):
            print(json.dumps([{"start_s": round(t, 2), "text": s} for t, s in hits[:30]]))
        else:
            for t, s in hits[:30]:
                print(f"{t:7.2f} s  {s}")
            if not hits:
                print("no matching timestamps")
        return 0 if hits else 1


def cmd_init(args) -> int:
    """One-command setup for agents and new machines (non-destructive)."""
    import importlib.util

    print("RE-USE setup")
    if importlib.util.find_spec("yt_dlp") is None and not shutil.which("yt-dlp"):
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "yt-dlp"], check=False)
            ok = r.returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        print("yt-dlp: " + ("installed" if ok else "could not install - run `pip install yt-dlp`"))
    else:
        print("yt-dlp: ok")
    npx = shutil.which("npx")
    if npx:
        try:
            r = subprocess.run([npx, "--yes", "skills", "add", "Timmy6942025/reuse-server", "-g", "-y"],
                               check=False, capture_output=True, text=True, timeout=180)
            ok = r.returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        print("skills: " + ("installed globally in ~/.agents/skills" if ok
                            else "install failed - run `npx skills add Timmy6942025/reuse-server -g`"))
    else:
        print("skills: npx not found - read skills/reuse/SKILL.md from the repo")
    try:
        signed_in = _run_modal_cli("token", "info", timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        signed_in = False
    print("Modal: signed in" if signed_in
          else "Modal: not signed in - run `modal setup` (needed once for GPU jobs)")
    return cmd_doctor(args)


def _console_job(base: str, job: str) -> tuple[dict | None, int]:
    """Fetch one job from the local console; (state, error_code)."""
    import urllib.error
    import urllib.parse
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base}/jobs/{urllib.parse.quote(job)}", timeout=5) as r:
            st = json.loads(r.read().decode())
            if not isinstance(st, dict):
                return None, 3
            if st.get("stage") == "unknown":
                return None, 1
            return st, 0
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None, 1
        return None, 3
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None, 3


def _job_eta(st: dict) -> str:
    """Human remaining-time estimate from elapsed and progress (0-1)."""
    prog = float(st.get("progress") or 0.0)
    el = float(st.get("elapsed") or 0.0)
    if 0.03 < prog < 0.99 and el > 0:
        rem = max(0.0, el / prog - el)
        return _fmt_s(rem)
    return "?"


def cmd_status(args) -> int:
    """One-shot status/ETA for a console or CLI job (does not wait)."""
    import urllib.parse

    base = os.environ.get("REUSE_CONSOLE_URL", "http://127.0.0.1:8765").rstrip("/")
    job = str(args.job)
    st, code = _console_job(base, job)
    if st is None:
        msg = (f"job {job} not found" if code == 1
               else f"cannot reach the console at {base} - start it with `reuse web`")
        print(f"error: {msg}", file=sys.stderr)
        return code
    stage = st.get("stage") or "unknown"
    prog = float(st.get("progress") or 0.0)
    out = {"job": job, "stage": stage, "progress": prog,
           "elapsed": st.get("elapsed") or 0, "eta": _job_eta(st),
           "filename": st.get("filename") or "", "gpu": st.get("gpu") or "",
           "message": st.get("message") or "",
           "result_url": (f"{base}/jobs/{urllib.parse.quote(job)}/result"
                          if stage == "done" else "")}
    if getattr(args, "json", False):
        print(json.dumps(out))
    else:
        tail = (st.get("log") or [])[-1:]
        desc = f"{round(prog * 100)}%" if stage == "running" else stage
        eta = f" · about {out['eta']} left" if stage == "running" else ""
        print(f"{job}: {desc}{eta} · {_fmt_s(float(out['elapsed']))} elapsed"
              + (f" · {tail[0].strip()[:100]}" if tail else ""))
        if out["result_url"]:
            print(f"result: {out['result_url']}")
        if out["message"]:
            print(out["message"], file=sys.stderr)
    return 1 if stage in ("error", "cancelled", "unknown") else 0


def cmd_wait(args) -> int:
    """Wait for a job in the local web console and print its final result."""
    import urllib.error
    import urllib.parse
    import urllib.request

    base = os.environ.get("REUSE_CONSOLE_URL", "http://127.0.0.1:8765").rstrip("/")
    job = str(args.job)
    t_raw = getattr(args, "timeout", 14400)
    t_val = 14400.0 if t_raw is None else float(t_raw)
    if not math.isfinite(t_val) or t_val < 0:
        print("error: --timeout must be a finite number of seconds >= 0", file=sys.stderr)
        return 2
    deadline = time.time() + t_val
    last = ""
    try:
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{base}/jobs/{urllib.parse.quote(job)}", timeout=5) as r:
                    st = json.loads(r.read().decode())
                if not isinstance(st, dict):
                    print("error: console returned an unexpected job response", file=sys.stderr)
                    return 3
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    print(f"error: job {job} not found in the console at {base}", file=sys.stderr)
                    return 1
                print(f"error: console returned HTTP {e.code}", file=sys.stderr)
                return 3
            except (urllib.error.URLError, TimeoutError, ValueError):
                print(f"error: cannot reach the local console at {base} - start it with `reuse web`",
                      file=sys.stderr)
                return 3
            stage = st.get("stage") or "unknown"
            line = f"{stage} · {round(100 * float(st.get('progress') or 0))}%" if stage == "running" else stage
            if line != last:
                print(line, file=sys.stderr)
                last = line
            if stage in ("done", "error", "cancelled", "unknown"):
                gpu = st.get("gpu") or "L40S"
                elapsed = float(st.get("elapsed") or 0.0)
                out = {"job": job,
                       "result_url": (f"{base}/jobs/{urllib.parse.quote(job)}/result"
                                      if stage == "done" else ""),
                       "result_path": st.get("output_path") or "",
                       "wall_s": elapsed, "cost_usd": round(price_seconds(elapsed, gpu), 4),
                       **st}
                if getattr(args, "json", False):
                    print(json.dumps(out))
                else:
                    if stage == "done":
                        path = out["result_path"]
                        print(f"result: {path or out['result_url']} "
                              f"({st.get('duration') or '?'} s audio, "
                              f"{st.get('size') or '?'} bytes, {elapsed:.1f} s, "
                              f"~${out['cost_usd']:.3f})")
                    else:
                        print(st.get("message") or stage, file=sys.stderr)
                return 0 if stage == "done" else 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 130
    print("error: timed out waiting for the job", file=sys.stderr)
    return 1


WATCH_MEDIA_EXT = AUDIO_EXT


def _pos_secs(s: str) -> float:
    v = float(s)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return v


def _watch_readable(folder: Path) -> bool:
    """Whether the folder can be listed right now."""
    try:
        next(folder.iterdir(), None)
    except OSError:
        return False
    return True


def _watch_scan(folder: Path, out_dir: Path, ext: str) -> dict[Path, tuple[int, int]]:
    """Top-level media files in folder -> (size, mtime_ns), skipping partials and existing outputs."""
    found: dict[Path, tuple[int, int]] = {}
    try:
        entries = sorted(folder.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return found
    for p in entries:
        name = p.name
        if name.startswith(".") or _OUTPUT_NAME.search(name):
            continue
        suffix = p.suffix.lower()
        if suffix in WATCH_PARTIAL_SUFFIXES or suffix not in WATCH_MEDIA_EXT:
            continue
        try:
            if not p.is_file():
                continue
            st = p.stat()
        except OSError:
            continue
        if st.st_size <= 0:
            continue
        if (out_dir / f"{p.stem}.enhanced.{ext}").exists():
            continue
        found[p] = (st.st_size, st.st_mtime_ns)
    return found


def _watch_stable(candidates: dict[Path, tuple[int, int]],
                  pending: dict[Path, tuple[tuple[int, int], float]],
                  now: float, settle: float) -> list[Path]:
    """Files whose (size, mtime) has not changed for at least settle seconds."""
    ready: list[Path] = []
    for path, sig in candidates.items():
        prev = pending.get(path)
        if prev is None or prev[0] != sig:
            pending[path] = (sig, now)
            continue
        if now - prev[1] >= settle:
            ready.append(path)
    for path in list(pending):
        if path not in candidates:
            del pending[path]
    ready.sort(key=lambda p: p.name.casefold())
    for path in ready:
        pending.pop(path, None)
    return ready


def _watch_enhance_args(args, wave: list[Path], out_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        input=[str(f) for f in wave],
        preset=getattr(args, "preset", None),
        sr=getattr(args, "sr", None),
        window=getattr(args, "window", None),
        hop=getattr(args, "hop", None),
        amp=getattr(args, "amp", "bf16"),
        gpu=getattr(args, "gpu", "L40S"),
        mono=bool(getattr(args, "mono", False)),
        no_silence_skip=bool(getattr(args, "no_silence_skip", False)),
        force=False,
        out_dir=str(out_dir),
        out_ext=getattr(args, "out_ext", None),
        preserve_tree=False,
        skip_existing=True,
        trust_existing=False,
        parallel=getattr(args, "parallel", None),
        dry_run=False,
        start=0.0,
        end=0.0,
        json=False,
        progress=bool(getattr(args, "progress", False)),
        deployed=bool(getattr(args, "deployed", False)),
        loudness=getattr(args, "loudness", None),
        true_peak=getattr(args, "true_peak", None),
        eq=getattr(args, "eq", None),
        eq_bands=getattr(args, "eq_bands", None),
        _parser=None,
    )


def _watch_log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _watch_duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def _watch_run_wave(args, wave: list[Path], out_dir: Path) -> int:
    shown = ", ".join(f.name for f in wave[:4])
    if len(wave) > 4:
        shown += f" (+{len(wave) - 4} more)"
    _watch_log(f"enhancing {len(wave)} file(s) -> {out_dir}: {shown}")
    t0 = time.monotonic()
    rc = cmd_enhance(_watch_enhance_args(args, wave, out_dir))
    elapsed = _watch_duration(time.monotonic() - t0)
    if rc == 0:
        _watch_log(f"wave done in {elapsed}")
    elif rc == 130:
        _watch_log("cancelled")
    else:
        _watch_log(f"wave failed (exit {rc}) after {elapsed}; fix or replace the file to retry")
    return rc


def cmd_watch(args) -> int:
    try:
        cfg_file = _load_config()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _apply_config(args, cfg_file, watch=True)
    try:
        args.loudness, args.true_peak = _resolve_loudness(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.sr is not None and args.sr != 0 and not 8000 <= args.sr <= 48000:
        print("error: --sr must be 0 (auto) or between 8000 and 48000", file=sys.stderr)
        return 2
    if args.window is not None and args.window > 30:
        print("error: --window max is 30 s (GPU memory)", file=sys.stderr)
        return 2
    eff_window = (args.window if args.window is not None
                  else (PRESETS.get(args.preset or "", {}).get("window") or 0))
    if args.hop is not None and args.hop > 30 and not eff_window:
        print("error: --hop max is 30 s with an automatic window", file=sys.stderr)
        return 2
    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"error: {folder} is not a folder", file=sys.stderr)
        return 2
    if not _watch_readable(folder):
        print(f"error: cannot read folder {folder}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir or cfg_file.get("out_dir") or folder / "enhanced").expanduser()
    if out_dir.resolve() == folder.resolve():
        print("error: --out-dir must be a different folder from the watched folder", file=sys.stderr)
        return 2
    if out_dir.exists() and not out_dir.is_dir():
        print(f"error: {out_dir} is not a folder", file=sys.stderr)
        return 2
    ext = args.out_ext or "flac"
    interval, settle = args.interval, args.settle
    if args.once:
        try:
            candidates = _watch_scan(folder, out_dir, ext)
            if settle > 0 and candidates:
                pending = {p: (sig, time.monotonic()) for p, sig in candidates.items()}
                time.sleep(settle)
                candidates = _watch_scan(folder, out_dir, ext)
                ready = _watch_stable(candidates, pending, time.monotonic(), settle)
            else:
                ready = sorted(candidates, key=lambda p: p.name.casefold())
            if not ready:
                print(f"no new audio/video files in {folder}", file=sys.stderr)
                return 0
            return _watch_run_wave(args, ready, out_dir)
        except KeyboardInterrupt:
            print(f"\nstopped watching {folder}", file=sys.stderr)
            return 130

    _watch_log(f"watching {folder} -> {out_dir} "
               f"(poll {interval:g} s, settle {settle:g} s; Ctrl-C to stop)")
    pending: dict[Path, tuple[tuple[int, int], float]] = {}
    attempted: dict[Path, tuple[int, int]] = {}
    folder_gone = False
    try:
        while True:
            if not _watch_readable(folder):
                if not folder_gone:
                    _watch_log(f"watched folder {folder} is missing or unreadable; "
                               f"waiting for it to come back")
                    folder_gone = True
                pending.clear()
                attempted.clear()
                time.sleep(interval)
                continue
            folder_gone = False
            candidates = _watch_scan(folder, out_dir, ext)
            for path in list(attempted):
                if candidates.get(path) != attempted[path]:
                    del attempted[path]
            fresh = {p: sig for p, sig in candidates.items() if attempted.get(p) != sig}
            ready = _watch_stable(fresh, pending, time.monotonic(), settle)
            if ready:
                for path in ready:
                    attempted[path] = candidates[path]
                rc = _watch_run_wave(args, ready, out_dir)
                if rc == 130:
                    return 130
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\nstopped watching {folder}", file=sys.stderr)
        return 130


QUICK_ACTION_NAME = "Enhance Audio with reuse"
QUICK_ACTION_BUNDLE_ID = "com.reuse-server.quick-action.enhance-audio"
_QA_INPUT_UUID = "7C0B6E2A-5B1D-4E3F-9A6C-2D8F1B4E7A10"
_QA_OUTPUT_UUID = "3F5A9C1D-8E2B-4A7C-B6D4-1E9F0A2C5B83"
_QA_ACTION_UUID = "A1D4E7F2-6C3B-4B8E-9F5A-0C2D7E1B4A96"


def _quick_action_home() -> Path:
    return Path.home()


def _quick_action_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "Services" / f"{QUICK_ACTION_NAME}.workflow"


def _quick_action_command() -> str:
    """Shell command prefix for the installed reuse CLI (absolute: Finder's PATH is minimal)."""
    exe = shutil.which("reuse")
    if exe:
        return shlex.quote(exe)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"


def _quick_action_script(command: str | None = None) -> str:
    cmd = command or _quick_action_command()
    return f"""#!/bin/bash
# Enhance the files selected in Finder with reuse.
set -u
# Finder/Automator run with PATH=/usr/bin:/bin:/usr/sbin:/sbin: add brew dirs
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"; export PATH
reuse_enhance() {{
  {cmd} enhance "$@"
}}
status=0
for f in "$@"; do
  [ -f "$f" ] || continue
  dir=${{f%/*}}
  [ "$dir" = "$f" ] && dir=.
  [ -n "$dir" ] || dir=/
  name=${{f##*/}}
  name_lc=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
  case "$name_lc" in
    *.enhanced.*|*.enhanced-*.*)
      echo "reuse: skipping $name (already enhanced)"
      continue ;;
  esac
  stem=${{name%.*}}
  ext=${{name##*.}}
  ext_lc=$(printf '%s' "$ext" | tr '[:upper:]' '[:lower:]')
  case "$ext_lc" in
    mp4|MP4|mov|MOV|mkv|MKV|webm|WEBM|m4v|M4V|avi|AVI|3gp|3GP|flv|FLV|wmv|WMV|mpg|MPG|mpeg|MPEG)
      out_ext=mp4 ;;
    *) out_ext=flac ;;
  esac
  out="$dir/$stem.enhanced.$out_ext"
  if [ -e "$out" ]; then
    echo "reuse: skipping $name ($out already exists)"
    continue
  fi
  if ! reuse_enhance "$f" "$out"; then
    status=1
  fi
done
exit $status
"""


def _quick_action_info_plist() -> dict:
    return {
        "CFBundleDevelopmentRegion": "English",
        "CFBundleExecutable": "",
        "CFBundleIdentifier": QUICK_ACTION_BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": QUICK_ACTION_NAME,
        "CFBundlePackageType": "BNDL",
        "CFBundleShortVersionString": "1.0",
        "CFBundleVersion": "1",
        "NSServices": [
            {
                "NSMenuItem": {"default": QUICK_ACTION_NAME},
                "NSMessage": "runWorkflowAsService",
                "NSRequiredContext": {"NSApplicationIdentifier": "com.apple.finder"},
                "NSSendFileTypes": ["public.audio", "public.movie"],
            }
        ],
    }


def _quick_action_workflow(script: str) -> dict:
    return {
        "actions": [
            {
                "action": {
                    "ActionBundlePath": "/System/Library/Automator/Run Shell Script.action",
                    "ActionName": "Run Shell Script",
                    "ActionParameters": {
                        "CheckedForUserDefaultShell": True,
                        "COMMAND_STRING": script,
                        "inputMethod": 1,
                        "shell": "/bin/bash",
                        "source": "",
                    },
                    "AMAccepts": {"Container": "List", "Optional": True,
                                  "Types": ["com.apple.cocoa.path"]},
                    "AMActionVersion": "2.0.3",
                    "AMApplication": ["Automator"],
                    "AMParameterProperties": {
                        "CheckedForUserDefaultShell": {},
                        "COMMAND_STRING": {},
                        "inputMethod": {},
                        "shell": {},
                        "source": {},
                    },
                    "AMProvides": {"Container": "List",
                                   "Types": ["com.apple.cocoa.string"]},
                    "BundleIdentifier": "com.apple.RunShellScript",
                    "CanShowSelectedItemsWhenRun": False,
                    "CanShowWhenRun": True,
                    "Category": ["AMCategoryUtilities"],
                    "CFBundleVersion": "2.0.3",
                    "Class Name": "RunShellScriptAction",
                    "InputUUID": _QA_INPUT_UUID,
                    "Keywords": ["Shell", "Script"],
                    "OutputUUID": _QA_OUTPUT_UUID,
                    "UnlocalizedApplications": ["Automator"],
                    "UUID": _QA_ACTION_UUID,
                },
                "isViewVisible": True,
            }
        ],
        "AMApplicationBuild": "521",
        "AMApplicationVersion": "2.10",
        "AMDocumentVersion": "2",
        "connectors": {},
        "workflowMetaData": {
            "serviceApplicationBundleID": "com.apple.finder",
            "serviceApplicationPath": "/System/Library/CoreServices/Finder.app",
            "serviceInputTypeIdentifier": "com.apple.Automator.fileSystemObject",
            "serviceOutputTypeIdentifier": "com.apple.Automator.nothing",
            "serviceProcessesInput": False,
            "workflowTypeIdentifier": "com.apple.Automator.servicesMenu",
        },
    }


def _quick_action_install(home: Path | None = None, command: str | None = None) -> Path:
    bundle = _quick_action_dir(home)
    contents = bundle / "Contents"
    contents.mkdir(parents=True, exist_ok=True)
    script = _quick_action_script(command)
    (contents / "Info.plist").write_bytes(
        plistlib.dumps(_quick_action_info_plist(), fmt=plistlib.FMT_XML))
    (contents / "document.wflow").write_bytes(
        plistlib.dumps(_quick_action_workflow(script), fmt=plistlib.FMT_XML))
    return bundle


def _quick_action_uninstall(home: Path | None = None) -> bool:
    bundle = _quick_action_dir(home)
    if bundle.is_symlink() or bundle.is_file():
        bundle.unlink()
        return True
    if not bundle.exists():
        return False
    shutil.rmtree(bundle)
    return True


def cmd_quick_action(args) -> int:
    if sys.platform != "darwin":
        print(f"error: Finder Quick Actions are macOS-only (this is {sys.platform})", file=sys.stderr)
        return 2
    if args.action == "install":
        command = _quick_action_command()
        try:
            bundle = _quick_action_install(_quick_action_home(), command)
        except OSError as e:
            print(f"error: cannot install the Finder Quick Action: {e}", file=sys.stderr)
            return 1
        print(f"installed Finder Quick Action '{QUICK_ACTION_NAME}' -> {bundle}")
        print(f"  runs: {command} enhance <selected files>")
        print(f"  Finder: right-click selected audio/video -> Quick Actions -> '{QUICK_ACTION_NAME}'")
        print("  not listed? enable it in System Settings > Keyboard > Keyboard Shortcuts > "
              "Services (or relaunch Finder)")
        return 0
    try:
        removed = _quick_action_uninstall(_quick_action_home())
    except OSError as e:
        print(f"error: cannot remove the Finder Quick Action: {e}", file=sys.stderr)
        return 1
    if removed:
        print(f"removed Finder Quick Action '{QUICK_ACTION_NAME}'")
    else:
        print(f"Finder Quick Action '{QUICK_ACTION_NAME}' is not installed")
    return 0


def cmd_youtube_setup(args) -> int:
    """Build the native blood-yt downloader into ~/.cache/reuse/blood-yt (no sudo, no prompts)."""
    if args.json:
        def log(msg: str) -> None:
            print(msg, file=sys.stderr)
    else:
        def log(msg: str) -> None:
            print(msg, flush=True)
    res = yt.setup_blood(force=bool(getattr(args, "force", False)), log=log)
    if args.json:
        print(json.dumps(res))
    elif res.get("ok"):
        if res.get("already"):
            print(f"native YouTube downloader already installed: {res['path']}")
        else:
            print(f"native YouTube downloader installed: {res['path']}")
        print("YouTube bot checks now fall back to it automatically; no cookies or passwords needed.")
    else:
        print(f"error: {res.get('error') or 'setup failed'}", file=sys.stderr)
        if res.get("log"):
            print(res["log"], file=sys.stderr)
    return 0 if res.get("ok") else 1


_COMPLETION_BASH = r'''# bash completion for reuse
_reuse_complete() {
    local cur prev cmd
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        if [[ "${cur}" == -* ]]; then
            COMPREPLY=( $(compgen -W "--version -h --help" -- "${cur}") )
        else
            COMPREPLY=( $(compgen -W "enhance analyze calibrate update doctor deploy web watch quick-action youtube-setup wait status init transcript completion" -- "${cur}") )
        fi
        return 0
    fi
    cmd="${COMP_WORDS[1]}"
    case "${cmd}" in
        enhance)
            case "${prev}" in
                --preset) COMPREPLY=( $(compgen -W "quality fast" -- "${cur}") ); return 0 ;;
                --eq) COMPREPLY=( $(compgen -W "flat voice music bass treble deess" -- "${cur}") ); return 0 ;;
                --amp) COMPREPLY=( $(compgen -W "bf16 none" -- "${cur}") ); return 0 ;;
                --out-ext) COMPREPLY=( $(compgen -W "flac wav mp3 m4a mp4" -- "${cur}") ); return 0 ;;
                --gpu) COMPREPLY=( $(compgen -W "L40S H100" -- "${cur}") ); return 0 ;;
                --out-dir) COMPREPLY=( $(compgen -d -- "${cur}") ); return 0 ;;
            esac
            if [[ "${cur}" == -* ]]; then
                COMPREPLY=( $(compgen -W "--preset --sr --window --hop --amp --gpu --mono --no-silence-skip --force --eq --eq-bands --limit --min-duration --name --open --out-dir --out-ext --preserve-tree --skip-existing --trust-existing --parallel --dry-run --start --end --json --progress --deployed --loudness --true-peak -h --help" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -f -- "${cur}") )
            fi
            ;;
        watch)
            case "${prev}" in
                --preset) COMPREPLY=( $(compgen -W "quality fast" -- "${cur}") ); return 0 ;;
                --amp) COMPREPLY=( $(compgen -W "bf16 none" -- "${cur}") ); return 0 ;;
                --out-ext) COMPREPLY=( $(compgen -W "flac wav mp3 m4a mp4" -- "${cur}") ); return 0 ;;
                --gpu) COMPREPLY=( $(compgen -W "L40S H100" -- "${cur}") ); return 0 ;;
                --out-dir) COMPREPLY=( $(compgen -d -- "${cur}") ); return 0 ;;
            esac
            if [[ "${cur}" == -* ]]; then
                COMPREPLY=( $(compgen -W "--out-dir --once --interval --settle --preset --sr --window --hop --amp --gpu --mono --no-silence-skip --out-ext --parallel --progress --deployed --loudness --true-peak -h --help" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -d -- "${cur}") )
            fi
            ;;
        analyze|calibrate)
            if [[ "${cur}" == -* ]]; then
                COMPREPLY=( $(compgen -W "--json -h --help" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -f -- "${cur}") )
            fi
            ;;
        update)
            COMPREPLY=( $(compgen -W "--check --json -h --help" -- "${cur}") )
            ;;
        doctor)
            COMPREPLY=( $(compgen -W "-h --help" -- "${cur}") )
            ;;
        deploy)
            # deploy is disabled by default (local-only); --stop works; REUSE_ALLOW_DEPLOY=1 opts in
            COMPREPLY=( $(compgen -W "--stop --web --token -h --help" -- "${cur}") )
            ;;
        web)
            COMPREPLY=( $(compgen -W "--port --stub --passthrough -h --help" -- "${cur}") )
            ;;
        quick-action)
            COMPREPLY=( $(compgen -W "install uninstall -h --help" -- "${cur}") )
            ;;
        youtube-setup)
            COMPREPLY=( $(compgen -W "--force --json -h --help" -- "${cur}") )
            ;;
        completion)
            COMPREPLY=( $(compgen -W "bash zsh fish" -- "${cur}") )
            ;;
        wait)
            COMPREPLY=( $(compgen -W "--timeout --json -h --help" -- "${cur}") )
            ;;
        status)
            COMPREPLY=( $(compgen -W "--json -h --help" -- "${cur}") )
            ;;
        init)
            COMPREPLY=( $(compgen -W "-h --help" -- "${cur}") )
            ;;
        transcript)
            COMPREPLY=( $(compgen -W "--query --json -h --help" -- "${cur}") )
            ;;
    esac
}
complete -F _reuse_complete reuse
'''

_COMPLETION_ZSH = r'''#compdef reuse
_reuse() {
    local -a commands
    commands=(
        'enhance:enhance audio files on Modal GPUs'
        'analyze:inspect files and suggest settings (local)'
        'calibrate:compare recorded GPU-seconds with the cost model'
        'update:update a git checkout to the latest main'
        'doctor:check the local setup'
        'deploy:deploy or stop the Modal app (disabled by default: local-only)'
        'web:serve the local web console'
        'watch:watch a folder and enhance new files'
        'quick-action:install or remove the macOS Finder Quick Action'
        'youtube-setup:build the native YouTube downloader (blood-yt) for bot-check fallback'
        'wait:wait for a console job and print its result'
        'status:one-shot status and ETA for a job'
        'init:one-command setup'
        'transcript:search YouTube auto-subtitles for a phrase'
        'completion:print a shell completion script'
    )
    if (( CURRENT == 2 )); then
        if [[ "${words[2]}" == -* ]]; then
            _arguments '--version[show the version and exit]' '-h[show help]' '--help[show help]'
            return
        fi
        _describe 'command' commands
        return
    fi
    case "${words[2]}" in
        enhance)
            _arguments \
                '--preset[quality or fast]:preset:(quality fast)' \
                '--sr[processing rate in Hz]:rate:' \
                '--window[window in seconds]:seconds:' \
                '--hop[hop in seconds]:seconds:' \
                '--amp[compute precision]:amp:(bf16 none)' \
                '--gpu[GPU type]:gpu:(L40S H100)' \
                '--mono[mix down to mono]' \
                '--no-silence-skip[disable silence skipping]' \
                '--force[overwrite existing output]' \
                '--eq[post-process EQ preset]:preset:(flat voice music bass treble deess)' \
                '--eq-bands[custom EQ FREQ:DB bands]:bands:' \
                '--limit[enhance at most the first N inputs]:N:' \
                '--min-duration[skip inputs shorter than S seconds]:S:' \
                '--name[single-file output stem]:stem:' \
                '--open[open the finished output in the default app]' \
                '--out-dir[batch output folder]:folder:_files -/' \
                '--out-ext[batch output format]:format:(flac wav mp3 m4a mp4)' \
                '--preserve-tree[mirror input folders]' \
                '--skip-existing[skip finished files]' \
                '--trust-existing[trust outputs without a manifest entry]' \
                '--parallel[run up to N files at once]:n:' \
                '--dry-run[print the plan without launching]' \
                '--start[crop start in seconds]:seconds:' \
                '--end[crop end in seconds]:seconds:' \
                '--json[machine-readable output]' \
                '--progress[keep the live progress bar]' \
                '--deployed[run on a deployed app if one exists (local-only; falls back to ephemeral)]' \
                '--loudness[target integrated loudness in LUFS]:lufs:' \
                '--true-peak[true-peak ceiling in dBTP]:dbtp:' \
                '*:input file:_files'
            ;;
        watch)
            _arguments \
                '--out-dir[output folder]:folder:_files -/' \
                '--once[scan once and exit]' \
                '--interval[poll interval in seconds]:seconds:' \
                '--settle[settle time in seconds]:seconds:' \
                '--preset[quality or fast]:preset:(quality fast)' \
                '--sr[processing rate in Hz]:rate:' \
                '--window[window in seconds]:seconds:' \
                '--hop[hop in seconds]:seconds:' \
                '--amp[compute precision]:amp:(bf16 none)' \
                '--gpu[GPU type]:gpu:(L40S H100)' \
                '--mono[mix down to mono]' \
                '--no-silence-skip[disable silence skipping]' \
                '--out-ext[output format]:format:(flac wav mp3 m4a mp4)' \
                '--parallel[run up to N files at once]:n:' \
                '--progress[keep the live progress bar]' \
                '--deployed[run on a deployed app if one exists (local-only; falls back to ephemeral)]' \
                '--loudness[target integrated loudness in LUFS]:lufs:' \
                '--true-peak[true-peak ceiling in dBTP]:dbtp:' \
                '1:folder:_files -/'
            ;;
        analyze|calibrate)
            _arguments '--json[machine-readable output]' '*:path:_files'
            ;;
        update)
            _arguments '--check[report only]' '--json[machine-readable output]'
            ;;
        deploy)
            _arguments '--stop[stop an existing deployment]' '--web[deploy the public web console (disabled by default)]' '--token[console access token]:token:'
            ;;
        web)
            _arguments '--port[port on 127.0.0.1]:port:' '--stub[fake backend]' '--passthrough[file returned for every job]:file:_files'
            ;;
        quick-action)
            _values 'action' install uninstall
            ;;
        youtube-setup)
            _arguments '--force[rebuild even if installed]' '--json[machine-readable output]'
            ;;
        completion)
            _values 'shell' bash zsh fish
            ;;
        wait)
            _arguments '--timeout[wait limit in seconds]:S:' '--json[machine-readable output]'
            ;;
        status)
            _arguments '--json[machine-readable output]'
            ;;
        init)
            _arguments '-h[show help]' '--help[show help]'
            ;;
        transcript)
            _arguments '--query[phrase to find]:query:' '--json[machine-readable output]'
            ;;
    esac
}
_reuse "$@"
'''

_COMPLETION_FISH = r'''# fish completion for reuse
complete -c reuse -f
complete -c reuse -n "__fish_use_subcommand" -l version -d "show the version and exit"
complete -c reuse -n "__fish_use_subcommand" -a enhance -d "enhance audio files on Modal GPUs"
complete -c reuse -n "__fish_use_subcommand" -a analyze -d "inspect files and suggest settings (local)"
complete -c reuse -n "__fish_use_subcommand" -a calibrate -d "compare recorded GPU-seconds with the cost model"
complete -c reuse -n "__fish_use_subcommand" -a update -d "update a git checkout to the latest main"
complete -c reuse -n "__fish_use_subcommand" -a doctor -d "check the local setup"
complete -c reuse -n "__fish_use_subcommand" -a deploy -d "deploy or stop the Modal app (disabled by default: local-only)"
complete -c reuse -n "__fish_use_subcommand" -a web -d "serve the local web console"
complete -c reuse -n "__fish_use_subcommand" -a watch -d "watch a folder and enhance new files"
complete -c reuse -n "__fish_use_subcommand" -a quick-action -d "install or remove the macOS Finder Quick Action"
complete -c reuse -n "__fish_use_subcommand" -a youtube-setup -d "build the native YouTube downloader (blood-yt) for bot-check fallback"
complete -c reuse -n "__fish_use_subcommand" -a wait -d "wait for a console job and print its result"
complete -c reuse -n "__fish_use_subcommand" -a status -d "one-shot status and ETA for a job"
complete -c reuse -n "__fish_use_subcommand" -a init -d "one-command setup"
complete -c reuse -n "__fish_use_subcommand" -a transcript -d "search YouTube auto-subtitles for a phrase"
complete -c reuse -n "__fish_use_subcommand" -a completion -d "print a shell completion script"

complete -c reuse -n "__fish_seen_subcommand_from enhance" -l preset -xa "quality fast" -d "preset"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l sr -x -d "processing rate in Hz"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l window -x -d "window in seconds"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l hop -x -d "hop in seconds"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l amp -xa "bf16 none" -d "compute precision"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l gpu -xa "L40S H100" -d "GPU type"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l mono -d "mix down to mono"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l no-silence-skip -d "disable silence skipping"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l force -d "overwrite existing output"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l eq -xa "flat voice music bass treble deess" -d "local post-process EQ preset"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l eq-bands -x -d "custom EQ FREQ:DB bands"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l limit -x -d "enhance at most the first N inputs"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l min-duration -x -d "skip inputs shorter than S seconds"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l name -x -d "single-file output stem"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l open -d "open the finished output in the default app"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l out-dir -r -F -d "batch output folder"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l out-ext -xa "flac wav mp3 m4a mp4" -d "batch output format"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l preserve-tree -d "mirror input folders"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l skip-existing -d "skip finished files"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l trust-existing -d "trust outputs without a manifest entry"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l parallel -x -d "run up to N files at once"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l dry-run -d "print the plan without launching"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l start -x -d "crop start in seconds"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l end -x -d "crop end in seconds"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l progress -d "keep the live progress bar"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l deployed -d "run on a deployed app if one exists (local-only; falls back to ephemeral)"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l loudness -x -d "target integrated loudness in LUFS"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -l true-peak -x -d "true-peak ceiling in dBTP"
complete -c reuse -n "__fish_seen_subcommand_from enhance" -F

complete -c reuse -n "__fish_seen_subcommand_from watch" -l out-dir -r -F -d "output folder"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l once -d "scan once and exit"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l interval -x -d "poll interval in seconds"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l settle -x -d "settle time in seconds"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l preset -xa "quality fast" -d "preset"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l sr -x -d "processing rate in Hz"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l window -x -d "window in seconds"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l hop -x -d "hop in seconds"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l amp -xa "bf16 none" -d "compute precision"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l gpu -xa "L40S H100" -d "GPU type"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l mono -d "mix down to mono"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l no-silence-skip -d "disable silence skipping"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l out-ext -xa "flac wav mp3 m4a mp4" -d "output format"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l parallel -x -d "run up to N files at once"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l progress -d "keep the live progress bar"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l deployed -d "run on a deployed app if one exists (local-only; falls back to ephemeral)"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l loudness -x -d "target integrated loudness in LUFS"
complete -c reuse -n "__fish_seen_subcommand_from watch" -l true-peak -x -d "true-peak ceiling in dBTP"
complete -c reuse -n "__fish_seen_subcommand_from watch" -F

complete -c reuse -n "__fish_seen_subcommand_from analyze" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from analyze" -F
complete -c reuse -n "__fish_seen_subcommand_from calibrate" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from calibrate" -F
complete -c reuse -n "__fish_seen_subcommand_from update" -l check -d "report only"
complete -c reuse -n "__fish_seen_subcommand_from update" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from deploy" -l stop -d "stop an existing deployment"
complete -c reuse -n "__fish_seen_subcommand_from deploy" -l web -d "deploy the public web console (disabled by default)"
complete -c reuse -n "__fish_seen_subcommand_from deploy" -l token -x -d "console access token"
complete -c reuse -n "__fish_seen_subcommand_from web" -l port -x -d "port on 127.0.0.1"
complete -c reuse -n "__fish_seen_subcommand_from web" -l stub -d "fake backend"
complete -c reuse -n "__fish_seen_subcommand_from web" -l passthrough -r -F -d "file returned for every job"
complete -c reuse -n "__fish_seen_subcommand_from quick-action" -a "install uninstall" -d "action"
complete -c reuse -n "__fish_seen_subcommand_from youtube-setup" -l force -d "rebuild even if installed"
complete -c reuse -n "__fish_seen_subcommand_from youtube-setup" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from status" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from wait" -l timeout -x -d "wait limit in seconds"
complete -c reuse -n "__fish_seen_subcommand_from wait" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from transcript" -l query -x -d "phrase to find"
complete -c reuse -n "__fish_seen_subcommand_from transcript" -l json -d "machine-readable output"
complete -c reuse -n "__fish_seen_subcommand_from completion" -a "bash zsh fish" -d "shell"
'''

_COMPLETION_SCRIPTS = {"bash": _COMPLETION_BASH, "zsh": _COMPLETION_ZSH,
                       "fish": _COMPLETION_FISH}


def cmd_completion(args) -> int:
    script = _COMPLETION_SCRIPTS.get(args.shell)
    if script is None:
        print(f"error: unsupported shell {args.shell!r} (choose bash, zsh or fish)",
              file=sys.stderr)
        return 2
    print(script, end="" if script.endswith("\n") else "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="reuse", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action=_VersionAction)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enhance", help="enhance an audio file on Modal GPUs")
    e.add_argument("input", nargs="+",
                   help="audio file(s) or folder(s); exactly two paths are IN OUT")
    e.add_argument("--preset", choices=list(PRESETS),
                   help="quality: adaptive rate + 24 s context-padded windows \u00b7 fast: 32 kHz, auto windows")
    e.add_argument("--sr", type=int, help="processing rate in Hz (0 = pick from content: native rate, or 32 kHz for band-limited input; the default)")
    e.add_argument("--window", type=_secs, help="window in seconds (default: auto, max 30)")
    e.add_argument("--hop", type=_secs, help="hop in seconds (default: context-padded chunks, ~1.36 passes; an explicit --hop selects Hann overlap-add, default window / 2 = 50 %% overlap)")
    e.add_argument("--amp", choices=["bf16", "none"], default=None,
                   help="compute precision (default bf16)")
    e.add_argument("--gpu", default=None, help="L40S (default, best value) or H100")
    e.add_argument("--mono", action="store_true", help="mix down to mono instead of per-channel")
    e.add_argument("--no-silence-skip", action="store_true")
    e.add_argument("--force", action="store_true",
                   help="INPUT OUTPUT: overwrite the output if it already exists")
    e.add_argument("--eq", choices=list(EQ_PRESETS), default=None,
                    help="local post-process EQ preset (flat, voice, music, bass, treble, deess)")
    e.add_argument("--eq-bands", default=None, metavar="FREQ:DB,...",
                    help="custom EQ bands in Hz and dB (±12), e.g. 80:4,320:2,5120:-3")
    e.add_argument("--limit", type=int, default=None, metavar="N",
                    help="batch / playlist mode: enhance at most the first N inputs")
    e.add_argument("--min-duration", type=float, default=None, metavar="S",
                    help="batch / playlist mode: skip inputs shorter than S seconds")
    e.add_argument("--name", default=None, metavar="STEM",
                    help="single-file mode: output filename stem (default: input stem)")
    e.add_argument("--open", action="store_true",
                    help="open the finished output (or the output folder for a batch) "
                         "in the default app when done")
    e.add_argument("--out-dir", help="batch mode: enhance every input into this folder")
    e.add_argument("--out-ext", choices=["flac", "wav", "mp3", "m4a", "mp4"], default=None,
                   help="batch output format (default flac, lossless; mp4 keeps a video's picture)")
    e.add_argument("--preserve-tree", action="store_true", default=None,
                   help="batch mode: mirror the input folders in the output folder")
    e.add_argument("--skip-existing", action="store_true", default=None,
                   help="batch mode: skip files the manifest says are already current")
    e.add_argument("--trust-existing", action="store_true",
                   help="batch mode: with --skip-existing, trust outputs that have no manifest "
                        "entry (a folder from an older reuse)")
    e.add_argument("--parallel", type=int, default=None, metavar="N",
                   help="batch mode: run up to N files at once on N containers, max 10 "
                        "(faster, not cheaper - each pays its own startup)")
    e.add_argument("--dry-run", action="store_true",
                   help="print the plan and cost estimate without launching anything")
    e.add_argument("--start", type=_secs, default=0.0, help="crop start in seconds")
    e.add_argument("--end", type=_secs, default=0.0, help="crop end in seconds (0 = to the end)")
    e.add_argument("--json", action="store_true",
                   help="machine-readable result on stdout (progress stays on stderr)")
    e.add_argument("--progress", action="store_true",
                   help="keep the live progress bar even when stderr is not a terminal "
                        "(for UIs that parse it)")
    e.add_argument("--deployed", action="store_true",
                   help="run on a deployed app if one exists (reuse-server is local-only and "
                        "never deployed by default); falls back to ephemeral modal run when "
                        "it is not deployed (also: REUSE_DEPLOYED=1)")
    e.add_argument("--loudness", type=float, default=None, metavar="LUFS",
                   help="normalize the enhanced output to this integrated loudness "
                        "(e.g. -16; off by default)")
    e.add_argument("--true-peak", type=float, default=None, metavar="DBTP",
                   help="true-peak ceiling for --loudness (default -1.0 dBTP)")
    e.set_defaults(func=cmd_enhance, _parser=e)

    a = sub.add_parser("analyze", help="inspect file(s) or a folder and suggest settings (local, no GPU)")
    a.add_argument("input", nargs="+")
    a.add_argument("--json", action="store_true", help="machine-readable output")
    a.set_defaults(func=cmd_analyze)

    c = sub.add_parser("calibrate",
                       help="compare recorded batch GPU-seconds with the cost model (local, no GPU)")
    c.add_argument("dir", nargs="?", default=None,
                   help="folder to scan for .reuse-batch.json manifests "
                        "(default: ./enhanced if it exists, else .)")
    c.add_argument("--json", action="store_true", help="machine-readable output")
    c.set_defaults(func=cmd_calibrate)

    u = sub.add_parser("update", help="update a git checkout to the latest main (fast-forward only)")
    u.add_argument("--check", action="store_true",
                   help="report only: exit 0 when current, 1 when behind, 2 on error")
    u.add_argument("--json", action="store_true", help="machine-readable result on stdout")
    u.set_defaults(func=cmd_update)

    d = sub.add_parser("doctor", help="check the local setup (ffmpeg, Modal sign-in, bundled engine) and how to fix it")
    d.set_defaults(func=cmd_doctor)

    dp = sub.add_parser("deploy",
                        help="disabled by default (reuse-server is local-only); stop an "
                             "existing deployment with --stop; deploying requires "
                             "REUSE_ALLOW_DEPLOY=1",
                        description="reuse-server is local-only and never meant to be "
                                    "deployed; `reuse deploy` is disabled unless "
                                    "REUSE_ALLOW_DEPLOY=1 is set explicitly. Use `reuse web` "
                                    "for the local console and ephemeral `modal run` for GPU "
                                    "jobs. `reuse deploy --stop` stops an existing deployment.")
    dp.add_argument("--stop", action="store_true",
                    help="stop the deployed reuse-server app (if any)")
    dp.add_argument("--web", action="store_true",
                    help="deploy the public web console (disabled by default; requires "
                         "REUSE_ALLOW_DEPLOY=1 and --token or REUSE_WEB_TOKEN)")
    dp.add_argument("--token", default=None,
                    help="console access token for --web (or set REUSE_WEB_TOKEN)")
    dp.set_defaults(func=cmd_deploy)

    w = sub.add_parser("web", help="serve the local web console (needs a checkout)")
    def _port(text: str) -> int:
        try:
            p = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("port must be an integer") from None
        if not 1 <= p <= 65535:
            raise argparse.ArgumentTypeError("port must be between 1 and 65535")
        return p

    w.add_argument("--port", type=_port, default=8765, help="port on 127.0.0.1 (default 8765)")
    w.add_argument("--stub", action="store_true", help="fake backend: no GPU, echoes the input")
    w.add_argument("--passthrough", help="file every finished job returns (handy with --stub)")
    w.set_defaults(func=cmd_web)

    wa = sub.add_parser("watch", help="watch a folder and enhance new audio/video files dropped into it")
    wa.add_argument("folder", help="folder to watch (top level)")
    wa.add_argument("--out-dir", help="output folder (default: <folder>/enhanced)")
    wa.add_argument("--once", action="store_true", help="scan once, enhance what is ready, and exit")
    wa.add_argument("--interval", type=_pos_secs, default=1.0, metavar="S",
                    help="poll interval in seconds (default 1.0)")
    wa.add_argument("--settle", type=_secs, default=1.0, metavar="S",
                    help="seconds a new file's size must stay unchanged before it is picked up "
                         "(default 1.0)")
    wa.add_argument("--preset", choices=list(PRESETS),
                    help="quality: adaptive rate + 24 s context-padded windows \u00b7 fast: 32 kHz, auto windows")
    wa.add_argument("--sr", type=int, help="processing rate in Hz (0 = pick from content)")
    wa.add_argument("--window", type=_secs, help="window in seconds (default: auto, max 30)")
    wa.add_argument("--hop", type=_secs, help="hop in seconds (default: context-padded chunks, ~1.36 passes; an explicit --hop selects Hann overlap-add, default window / 2 = 50 %% overlap)")
    wa.add_argument("--amp", choices=["bf16", "none"], default=None,
                    help="compute precision (default bf16)")
    wa.add_argument("--gpu", default=None, help="L40S (default, best value) or H100")
    wa.add_argument("--mono", action="store_true", help="mix down to mono instead of per-channel")
    wa.add_argument("--no-silence-skip", action="store_true")
    wa.add_argument("--out-ext", choices=["flac", "wav", "mp3", "m4a", "mp4"], default=None,
                    help="output format (default flac, lossless; mp4 keeps a video's picture)")
    wa.add_argument("--parallel", type=int, default=None, metavar="N",
                    help="run up to N files at once on N containers, max 10 "
                         "(default 1: one container per wave)")
    wa.add_argument("--progress", action="store_true",
                    help="keep the live progress bar even when stderr is not a terminal")
    wa.add_argument("--deployed", action="store_true",
                    help="run on a deployed app if one exists (reuse-server is local-only and "
                         "never deployed by default); falls back to ephemeral modal run")
    wa.add_argument("--loudness", type=float, default=None, metavar="LUFS",
                    help="normalize the enhanced output to this integrated loudness (e.g. -16)")
    wa.add_argument("--true-peak", type=float, default=None, metavar="DBTP",
                    help="true-peak ceiling for --loudness (default -1.0 dBTP)")
    wa.set_defaults(func=cmd_watch)

    qa = sub.add_parser("quick-action",
                        help="install or remove the macOS Finder Quick Action (Enhance Audio with reuse)")
    qa.add_argument("action", choices=["install", "uninstall"],
                    help="install or remove the Finder Quick Action")
    qa.set_defaults(func=cmd_quick_action)

    ys = sub.add_parser("youtube-setup",
                        help="build the native YouTube downloader (blood-yt) for bot-check fallback")
    ys.add_argument("--force", action="store_true",
                    help="rebuild even if blood-yt is already installed")
    ys.add_argument("--json", action="store_true", help="machine-readable result on stdout")
    ys.set_defaults(func=cmd_youtube_setup)

    stp = sub.add_parser("status", help="one-shot status and ETA for a console or CLI job (does not wait)")
    stp.add_argument("job", help="job id from the console")
    stp.add_argument("--json", action="store_true")
    stp.set_defaults(func=cmd_status)

    wt = sub.add_parser("wait", help="wait for a job in the local web console and print its result")
    wt.add_argument("job", help="job id from the console")
    wt.add_argument("--timeout", type=float, default=14400, metavar="S")
    wt.add_argument("--json", action="store_true")
    wt.set_defaults(func=cmd_wait)

    ini = sub.add_parser("init", help="one-command setup (yt-dlp, global skills, Modal sign-in check, doctor)")
    ini.set_defaults(func=cmd_init)

    tr = sub.add_parser("transcript", help="search a YouTube video's auto-subtitles for a phrase and its timestamps")
    tr.add_argument("url", help="YouTube link or video id")
    tr.add_argument("--query", default="", help="phrase to find (empty = first timestamps)")
    tr.add_argument("--json", action="store_true")
    tr.set_defaults(func=cmd_transcript)

    comp = sub.add_parser("completion", help="print a shell completion script (bash, zsh or fish)")
    comp.add_argument("shell", choices=["bash", "zsh", "fish"],
                      help="shell to print completions for")
    comp.set_defaults(func=cmd_completion)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

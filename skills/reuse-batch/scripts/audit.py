#!/usr/bin/env python3
"""Pre-flight audit for a reuse batch: what is in this folder, and what will it cost?

Local and free. ffprobe reads the metadata, ffmpeg checks whether a
multi-channel file really carries more than one signal, and the price comes
from the same constants the CLI's `--dry-run` uses (`batch_cost.py` when this
script runs from a checkout, an embedded copy otherwise). No network, no GPU,
no numpy, no reuse install needed.

    python skills/reuse-batch/scripts/audit.py recordings/ more/ [--json]

Durations are the audio stream's own, not the container's, so a video with a
short narration track is priced for the narration. Identical channels - the
usual archive lifted from a mono master - cost one pass at any channel count:
the check is the same -50 dB margin the server uses, bounded to the first 30 s
of each file. A file ffprobe reads with no rate or channels is reported as
unreadable rather than priced as 0 s.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

MEDIA_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".aif",
             ".aiff", ".wma", ".mp4", ".mkv", ".mov", ".webm"}
MANIFEST = ".reuse-batch.json"
CHECK_S = 30.0  # identical-channel check: the first 30 s are representative

try:  # the CLI's cost model, when this script sits in a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import batch_cost as _cost
except ImportError:  # standalone copy; tests/test_audit.py pins it to batch_cost.py
    _cost = None


class _Fallback:
    """batch_cost.py's constants, verbatim, for a script run outside a checkout."""

    GPU_PRICE = {"L40S": 1.99, "H100": 4.29}
    STARTUP_S = 16.0
    CPU_RAM_FACTOR = 1.05
    RTF_48K = {48000: 0.38, 32000: 0.27, 24000: 0.20, 16000: 0.13}
    MONO_FACTOR = 0.59
    PER_FILE_CPU_S = 0.15
    CPU_S_PER_AUDIO_S = {"wav": 0.0015, "flac": 0.0036, "mp3": 0.010,
                         "m4a": 0.013, "mp4": 0.010, "opus": 0.010, "ogg": 0.0036}
    GB_PER_HOUR = {"wav": 1.38, "flac": 0.38, "mp3": 0.06, "m4a": 0.06,
                   "mp4": 0.09, "opus": 0.06, "ogg": 0.06}


C = _cost or _Fallback


def is_previous_output(path: Path) -> bool:
    """`*.enhanced.flac` (or `-1`, `-2`) is something this tool wrote."""
    stem = path.stem
    if ".enhanced" not in stem:
        return False
    tail = stem.rsplit(".enhanced", 1)[1]
    return tail == "" or (tail.startswith("-") and tail[1:].isdigit())


def _in_previous_output_folder(path: Path, cache: dict[Path, bool]) -> bool:
    """Inside a folder a finished batch wrote (it leaves a manifest there)."""
    for parent in path.parents:
        if parent not in cache:
            cache[parent] = (parent / MANIFEST).exists()
        if cache[parent]:
            return True
    return False


def collect(paths: list[str], include_enhanced: bool = False) -> tuple[list[Path], int]:
    """Media files under `paths`, without this tool's own earlier outputs."""
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*"))
                      if f.is_file() and f.suffix.lower() in MEDIA_EXT]
        elif p.is_file():
            files.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    seen: set[Path] = set()
    out: list[Path] = []
    skipped = 0
    cache: dict[Path, bool] = {}
    for f in files:
        if not include_enhanced and (is_previous_output(f)
                                     or _in_previous_output_folder(f, cache)):
            skipped += 1
            continue
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out, skipped


def probe(path: Path) -> dict | None:
    """Metadata for the first audio stream; None when it is unreadable."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,codec_name,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        d = json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = d.get("streams") or []
    if not streams:
        return None
    s = streams[0]
    try:
        rate = int(s.get("sample_rate") or 0)
        channels = int(s.get("channels") or 0)
    except (TypeError, ValueError):
        return None
    if rate <= 0 or channels <= 0:  # ffprobe "read" it, but there is no audio in it
        return None
    seconds = 0.0
    for raw in (s.get("duration"), (d.get("format") or {}).get("duration")):
        try:
            seconds = float(raw)  # audio stream first: video containers run longer
            break
        except (TypeError, ValueError):
            continue
    return {
        "sample_rate": rate,
        "channels": channels,
        "codec": s.get("codec_name") or "?",
        "seconds": seconds,
    }


def identical_channels(path: Path, channels: int, threshold_db: float = -50.0,
                       seconds: float = CHECK_S) -> bool | None:
    """True when every channel carries channel 0's signal (dual/multi mono)."""
    if channels < 2:
        return None
    expr = "abs(val(0)-val(1))"
    for c in range(2, channels):  # max() takes two arguments: fold them
        expr = f"max({expr},abs(val(0)-val({c})))"
    r = subprocess.run(
        ["ffmpeg", "-nostats", "-v", "info", "-t", f"{seconds:g}", "-i", str(path),
         "-map", "0:a:0", "-af", f"aeval=exprs='{expr}':c=mono,volumedetect",
         "-f", "null", "-"],
        capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "max_volume" not in line:
            continue
        value = line.split("max_volume:")[-1].strip().split(" ")[0]
        try:
            db = float(value)
        except ValueError:          # "-inf dB": the channels cancel exactly
            return True
        return db <= threshold_db
    return None


def rtf_at(rate: int) -> float:
    return C.RTF_48K[min(C.RTF_48K, key=lambda r: abs(r - rate))]


def price_seconds(container_s: float, gpu: str) -> float:
    return container_s / 3600.0 * C.GPU_PRICE.get(gpu, 1.99) * C.CPU_RAM_FACTOR


def output_gb(seconds: float, channels: int, rate: int, ext: str) -> float:
    per_hour = C.GB_PER_HOUR.get(ext, C.GB_PER_HOUR["flac"]) * (max(1, channels) / 2)
    if ext in ("wav", "flac", "ogg"):
        per_hour *= rate / 48000
    return per_hour * seconds / 3600.0


def _group_count(sizes: list[int], max_bytes: int) -> int:
    """Container calls a serial run makes: same byte-bounded groups as the CLI."""
    groups, size = 0, 0
    for n in sizes:
        if size and size + n > max_bytes:
            groups, size = groups + 1, 0
        size += n
    return groups + (1 if size else 0)


def hour_span(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders and/or media files")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--gpu", default="L40S", help="price on L40S (default) or H100")
    ap.add_argument("--mono", action="store_true",
                    help="price a --mono batch (one pass, mono output)")
    ap.add_argument("--sr", type=int, default=0,
                    help="price an explicit --sr (default 0 = native rate; band-limited "
                         "speech runs at 32 kHz = 0.71x, so this is an upper bound)")
    ap.add_argument("--out-ext", default="flac", choices=["flac", "wav", "mp3", "m4a", "mp4"],
                    help="output format to price for size (default flac)")
    ap.add_argument("--include-enhanced", action="store_true",
                    help="also audit outputs a previous run wrote")
    args = ap.parse_args(argv)

    t0 = time.time()
    files, skipped = collect(args.paths, args.include_enhanced)
    if skipped:
        print(f"skipped {skipped} previous output(s) - --include-enhanced to keep them",
              file=sys.stderr)
    if not files:
        print("error: no media files found", file=sys.stderr)
        return 2

    buckets: dict[tuple, dict] = defaultdict(
        lambda: {"files": 0, "seconds": 0.0, "gpu_seconds": 0.0})
    failed: list[str] = []
    total = 0.0
    gpu_s = cpu_s = out_gb = 0.0
    ext = args.out_ext
    sizes: list[int] = []
    for f in files:
        info = probe(f)
        if info is None:
            failed.append(str(f))
            continue
        same = identical_channels(f, info["channels"])
        key = (info["sample_rate"], info["channels"], info["codec"], bool(same))
        b = buckets[key]
        b["files"] += 1
        b["seconds"] += info["seconds"]
        total += info["seconds"]
        try:
            sizes.append(f.stat().st_size)
        except OSError:
            sizes.append(0)
        # the price is the server's: one pass for mono output, mono files and
        # identical channels, at the rate --sr pins or the native rate
        one_pass = bool(args.mono) or info["channels"] == 1 or bool(same)
        rate = args.sr or min(info["sample_rate"], 48000)
        out_ch = 1 if args.mono else info["channels"]
        passes = C.MONO_FACTOR if one_pass else out_ch / 2  # the GPU rate is stereo
        g = info["seconds"] * rtf_at(rate) * passes
        c = C.PER_FILE_CPU_S + info["seconds"] * C.CPU_S_PER_AUDIO_S.get(ext, 0.0036)
        b["gpu_seconds"] += g
        b["one_pass"] = one_pass
        b["rate"] = rate
        gpu_s += g
        cpu_s += c
        out_gb += output_gb(info["seconds"], out_ch, rate, ext)

    try:
        max_mb = float(os.environ.get("REUSE_BATCH_MB", "256"))
    except ValueError:
        max_mb = 256.0
    groups = _group_count(sizes, int(max_mb * 1048576)) if sizes else 1
    startup_s = C.STARTUP_S * groups
    cost = price_seconds(gpu_s + cpu_s + startup_s, args.gpu)
    wall = startup_s + max((b["gpu_seconds"] for b in buckets.values()), default=0.0) + cpu_s

    rows = sorted(({"sr": k[0], "ch": k[1], "codec": k[2], "dual_mono": k[3], **v}
                   for k, v in buckets.items()), key=lambda r: -r["seconds"])
    for r in rows:
        r["cost_usd"] = round(price_seconds(r["gpu_seconds"], args.gpu), 4)
        r["gpu_seconds"] = round(r["gpu_seconds"], 1)
        r["output_gb"] = round(output_gb(r["seconds"], 1 if args.mono else r["ch"],
                                        r["rate"], ext), 3)

    if args.json:
        print(json.dumps({
            "files": len(files), "seconds": round(total, 1), "buckets": rows,
            "failed": failed, "skipped_previous_outputs": skipped,
            "gpu": args.gpu, "out_ext": ext,
            "mono": bool(args.mono), "sr": args.sr,
            "estimated_gpu_seconds": round(gpu_s, 1),
            "estimated_cpu_seconds": round(cpu_s, 1),
            "estimated_startup_seconds": round(startup_s, 1),
            "estimated_cost_usd": round(cost, 4),
            "estimated_wall_seconds": round(wall, 1),
            "output_gb": round(out_gb, 3),
        }, indent=2))
        return 0

    print(f"audit: {len(files)} files, {hour_span(total)} of audio"
          f"  ({time.time() - t0:.1f} s)")
    if failed:
        print(f"unreadable ({len(failed)}): " + ", ".join(failed[:5])
              + (" ..." if len(failed) > 5 else ""))
    print()
    print(f"  {'files':>5}  {'hours':>6}  {'rate':>6}  {'ch':>2}  {'codec':<6}  "
          f"{'GPU-min':>7}  {'cost':>6}  flags")
    for r in rows:
        flags = []
        if r["dual_mono"]:
            flags.append("identical channels: one pass (--mono for mono output)")
        if r["ch"] > 1 and not r["dual_mono"]:
            flags.append("1 pass (--mono)" if args.mono
                         else f"{r['ch']} passes: --mono halves the GPU")
        if r["sr"] >= 44100 and not args.sr:
            flags.append("band-limited speech runs at 32 kHz: --sr 32000 to price it")
        print(f"  {r['files']:>5}  {r['seconds'] / 3600:>6.2f}  {r['sr']:>6}  {r['ch']:>2}"
              f"  {r['codec']:<6}  {r['gpu_seconds'] / 60:>7.1f}  ${r['cost_usd']:>5.2f}  "
              f"{'; '.join(flags) or '-'}")
    print()
    print(f"estimate: ~{gpu_s / 60:.1f} GPU-min ≈ ${cost:.2f} on {args.gpu}"
          f" · wall ~{hour_span(wall)} serial ({groups} container(s), "
          f"{C.STARTUP_S:.0f} s startup each)"
          f" · ~{out_gb:.2f} GB out as {ext}")
    print("next: `reuse enhance <folder> --out-dir enhanced --dry-run` for the plan, then")
    print("drop --dry-run. The estimate is an upper bound until --sr is pinned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Pre-flight audit for a reuse batch: what is in this folder, and what will it cost?

Local and free. Reads metadata with ffprobe, checks 2-channel files for dual
mono (identical L/R) with ffmpeg, and groups the files into buckets that want
the same flags. No network, no GPU, no reuse install needed.

    python skills/reuse-batch/scripts/audit.py recordings/ more/ [--json]

Durations for video containers include the video track (audio is usually most
of it); everything else is exact. Dual-mono is a heuristic: channels whose
difference peaks below -50 dB are treated as identical, which is the right call
for speech lifted from a stereo master but worth a spot-check on music.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

MEDIA_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".aif",
             ".aiff", ".wma", ".mp4", ".mkv", ".mov", ".webm"}


def collect(paths: list[str]) -> list[Path]:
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
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def probe(path: Path) -> dict | None:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,codec_name:format=duration",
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
    return {
        "sample_rate": int(s.get("sample_rate") or 0),
        "channels": int(s.get("channels") or 0),
        "codec": s.get("codec_name") or "?",
        "seconds": float((d.get("format") or {}).get("duration") or 0.0),
    }


def dual_mono(path: Path, threshold_db: float = -50.0) -> bool | None:
    """True when L-R is near silence, i.e. the two channels carry one signal."""
    r = subprocess.run(
        ["ffmpeg", "-nostats", "-v", "info", "-i", str(path), "-map", "0:a:0",
         "-af", "pan=mono|c0=c0-c1,volumedetect", "-f", "null", "-"],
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


def hour_span(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders and/or media files")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    files = collect(args.paths)
    if not files:
        print("error: no media files found", file=sys.stderr)
        return 2

    buckets: dict[tuple, dict] = defaultdict(lambda: {"files": 0, "seconds": 0.0})
    failed: list[str] = []
    total = 0.0
    for f in files:
        info = probe(f)
        if info is None:
            failed.append(str(f))
            continue
        dm = dual_mono(f) if info["channels"] == 2 else None
        key = (info["sample_rate"], info["channels"], info["codec"], bool(dm))
        b = buckets[key]
        b["files"] += 1
        b["seconds"] += info["seconds"]
        total += info["seconds"]

    rows = sorted(({"sr": k[0], "ch": k[1], "codec": k[2], "dual_mono": k[3], **v}
                   for k, v in buckets.items()), key=lambda r: -r["seconds"])

    if args.json:
        print(json.dumps({"files": len(files), "seconds": round(total, 1),
                          "buckets": rows, "failed": failed}, indent=2))
        return 0

    print(f"audit: {len(files)} files, {hour_span(total)} of audio")
    if failed:
        print(f"unreadable ({len(failed)}): " + ", ".join(failed[:5])
              + (" ..." if len(failed) > 5 else ""))
    print()
    print(f"  {'files':>5}  {'hours':>6}  {'rate':>6}  {'ch':>2}  {'codec':<6}  flags")
    for r in rows:
        flags = []
        if r["dual_mono"]:
            flags.append("--mono (dual mono: same signal in L and R)")
        if r["ch"] > 2:
            flags.append(f"{r['ch']} channels: --mono or per-channel (costs {r['ch']}x)")
        if r["sr"] >= 44100:
            flags.append("--sr 0 if `reuse analyze` shows band-limited (<7 kHz)")
        print(f"  {r['files']:>5}  {r['seconds'] / 3600:>6.2f}  {r['sr']:>6}  {r['ch']:>2}"
              f"  {r['codec']:<6}  {'; '.join(flags) or '-'}")
    print()
    print("next: `reuse analyze` a sample per bucket for its content edge, then")
    print("estimate GPU hours = audio hours x RTF (see the reuse-batch skill).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

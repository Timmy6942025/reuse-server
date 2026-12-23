"""reuse - the command line client for RE-USE on Modal.

    reuse enhance in.wav out.wav
    reuse enhance in.wav out.wav --preset fast
    reuse enhance in.wav out.wav --start 12 --end 42
    reuse analyze in.wav
    reuse doctor
    reuse web

Needs a Modal account signed in on this machine (`modal setup`, or the web
console's "Sign in with Modal" when running `web/dev_server.py --modal`).
Jobs run on the GPU through your account and stop when the command exits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from importlib.metadata import PackageNotFoundError, version
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# the batch cost model lives in one module so the dry-run estimate, the batch
# summary and the audit script cannot drift apart
from batch_cost import (AMP_FACTOR_NONE, MONO_FACTOR, OUTPUT_WARN_GB, STARTUP_S,  # noqa: E402
                        GPU_PRICE, cpu_seconds, output_gb, overlap_factor,
                        price_seconds, rtf_at)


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
    # quality: best-fidelity shape - adaptive rate, 24 s / 12 s windows
    "quality": dict(sr=0, window=24.0, hop=12.0),
    # fast: the cheap rate for band-limited speech. Windows stay auto (up to
    # 30 s): pinning 12/6 s costs ~6 dB SI-SDR and saves no time, because at
    # 50 % overlap the pass count does not depend on the window size.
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

_ANALYZE_LIMIT = 50       # content checks per file: sample bigger batches instead
_VIDEO_CONTAINERS = {".mp4", ".mov", ".mkv", ".webm"}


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


def _estimate(files: list[Path], cfg: dict, args, durations: dict | None = None,
              single: bool | None = None) -> int:
    """Dry run: what a batch would cost, without launching anything.

    Prices each file in its own bucket - `(one pass?, predicted rate)` - using
    what the run will actually do: mono files and identical-channel files cost
    one pass, `--sr 0` picks 32 kHz for band-limited content, an automatic
    window follows the file's length. Wall and cost include a container
    startup per group/file, the per-file CPU work and the group cap on
    `--parallel`, so the dry run and the summary price the same work. Above
    `_ANALYZE_LIMIT` files the content checks run on an evenly spaced sample
    and the unsampled files are priced at the sample's most common rate.
    """
    from reusemac.audio import analyze, probe, recommend_sr

    as_json = getattr(args, "json", False)
    if single is None:
        single = durations is not None  # the single-file path always passes them
    ext = (getattr(args, "out_ext", None) or "flac").lower()
    amp = AMP_FACTOR_NONE if getattr(args, "amp", "bf16") == "none" else 1.0

    bad: list[Path] = []
    secs: dict[Path, float] = {}
    chans: dict[Path, int] = {}
    for f in files:
        try:
            info = probe(f)
        except Exception:
            bad.append(f)
            continue
        dur = max(0.0, float(info.duration_s))
        if f.suffix.lower() in _VIDEO_CONTAINERS:
            dur = _audio_duration(f) or dur  # keep the audio track, not the picture
        expect = durations.get(f) if durations is not None else None
        secs[f] = max(0.0, float(expect)) if expect is not None else \
            max(0.0, min(args.end or dur, dur) - args.start)
        chans[f] = max(1, int(info.channels))

    # predicted processing rate: explicit --sr, else the recommend_sr rule
    rates: dict[Path, int] = {}
    sampled = False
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
            try:
                decided[f] = int(recommend_sr(analyze(f, max_seconds=30.0))[0])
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
        identical[f] = _dual_mono(f, seconds=30.0, channels=c)
    one_pass = {f: bool(args.mono) or chans[f] == 1 or bool(identical.get(f)) for f in secs}

    gpu_s = cpu_s = out_gb = 0.0
    work: dict[Path, float] = {}  # GPU + CPU seconds this file takes
    buckets: dict[tuple[bool, int], dict] = {}
    for f, s in secs.items():
        rate = rates[f]
        out_ch = 1 if args.mono else chans[f]
        passes = MONO_FACTOR if one_pass[f] else out_ch / 2  # the table is stereo
        f_gpu = (s * rtf_at(rate) * passes * amp
                 * overlap_factor(cfg["window"], cfg["hop"], s))
        f_cpu = cpu_seconds(s, 1, ext)
        gpu_s += f_gpu
        cpu_s += f_cpu
        work[f] = f_gpu + f_cpu
        out_gb += output_gb(s, out_ch, rate, ext)
        b = buckets.setdefault((one_pass[f], rate),
                               {"files": 0, "audio_s": 0.0, "gpu_s": 0.0, "channels": 0})
        b["files"] += 1
        b["audio_s"] += s
        b["gpu_s"] += f_gpu
        b["channels"] = max(b["channels"], 1 if args.mono else chans[f])
    audio_s = sum(secs.values())

    if files and audio_s <= 0:
        msg = (f"0 s of estimated audio from {len(files)} file(s) - check --start/--end "
               f"and that the files are readable")
        print(f"error: {msg}", file=sys.stderr)
        if as_json:
            print(json.dumps({"dry_run": True, "files": len(files), "audio_seconds": 0.0,
                              "unreadable": [str(f) for f in bad], "error": msg}))
        return 2

    # the runner caps fan-out at 10 containers and at a group's file count
    parallel = max(1, min(getattr(args, "parallel", 1) or 1, 10))
    if single:
        parallel = 1
    try:
        max_bytes = int(float(os.environ.get("REUSE_BATCH_MB", "256")) * 1048576)
    except ValueError:
        max_bytes = 256 * 1048576
    groups = list(_groups(files, max_bytes))
    n_groups = len(groups)
    biggest_group = max((len(g) for g in groups), default=1)
    parallel_eff = min(parallel, biggest_group)
    # a group runs in one container, or in min(parallel, group size) of them, and
    # each container is reused for the files it holds: startup is paid per group
    # per container, and the wall time of a group is its startup plus its
    # longest file or its even share of the work
    containers = sum(min(parallel, len(g)) for g in groups)
    startup_s = STARTUP_S * containers
    wall = 0.0
    for g in groups:
        w = [work[f] for f in g if f in work]
        wall += STARTUP_S + max(max(w, default=0.0), sum(w) / min(parallel, len(g)))
    cost = price_seconds(gpu_s + cpu_s + startup_s, getattr(args, "gpu", "L40S"))
    dual_n = sum(1 for v in identical.values() if v)

    ordered = sorted(buckets.items(), key=lambda kv: -kv[1]["audio_s"])
    if as_json:
        print(json.dumps({
            "dry_run": True, "files": len(files), "unreadable": [str(f) for f in bad],
            "audio_seconds": round(audio_s, 1),
            "settings": {"sr": cfg["sr"] or 48000, "sr_requested": cfg["sr"],
                         "mono": bool(args.mono), "amp": args.amp,
                         "window": cfg["window"], "hop": cfg["hop"], "gpu": args.gpu,
                         "out_ext": ext},
            "gpu_seconds": round(gpu_s, 1), "cpu_seconds": round(cpu_s, 1),
            "startup_seconds": round(startup_s, 1), "cost_usd": round(cost, 3),
            "wall_seconds": round(wall, 1), "parallel": parallel,
            "parallel_effective": parallel_eff, "containers": containers,
            "groups": n_groups, "output_gb": round(out_gb, 3),
            "dual_mono_files": dual_n,
            "buckets": [{"rate": rate, "one_pass": one, "files": b["files"],
                         "audio_seconds": round(b["audio_s"], 1),
                         "gpu_seconds": round(b["gpu_s"], 1)}
                        for (one, rate), b in ordered],
        }))
        return 0

    h, rem = divmod(int(audio_s), 3600)
    print(f"dry run: {len(files)} file(s) · {h} h {rem // 60:02d} min audio"
          + (f" · {dual_n} dual-mono" if dual_n else "")
          + (f" · {len(bad)} unreadable" if bad else ""))
    print(f"settings: {cfg['sr'] or 'auto'} Hz · {'mono' if args.mono else 'per channel'}"
          f" · amp {args.amp} · window/hop "
          f"{cfg['window'] or 'auto'}/{cfg['hop'] or 'auto'} s · {args.gpu}")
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
        print(f"startup: {STARTUP_S:.0f} s × {containers} container(s) = "
              f"{_fmt_s(startup_s)} ({startup_s / max(gpu_s + cpu_s + startup_s, 1e-9) * 100:.0f}% "
              f"of the bill)")
    print(f"output: ~{out_gb:.2f} GB as {ext}"
          + (f" · {out_gb / max(audio_s / 3600, 1e-9):.2f} GB per audio-hour" if audio_s else ""))
    if out_gb > OUTPUT_WARN_GB:
        print(f"warning: ~{out_gb:.0f} GB of output - check the free space in the output folder",
              file=sys.stderr)
    if single and getattr(args, "parallel", 1) > 1:
        print("note: --parallel is batch-only; this run uses one container")
    if not cfg["sr"]:
        print("note: --sr 0 picks the rate from content (the buckets above show what each costs)")
    print("nothing was launched (remove --dry-run to run)")
    return 0


def _require_reusemac() -> bool:
    """A missing dependency should read as a fix, not a traceback."""
    try:
        import reusemac  # noqa: F401
        return True
    except ImportError:
        print("error: the 'reusemac' package is not installed.\n"
              "  From a reuse-server checkout:  pip install -e .\n"
              "  Or anywhere:                   pip install \"reusemac @ git+https://github.com/Timmy6942025/reusemac\"",
              file=sys.stderr)
        return False


def cmd_analyze(args) -> int:
    if not _require_reusemac():
        return 2
    from reusemac.audio import analyze, probe, recommend_sr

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
        dm = _dual_mono(f) if info.channels == 2 else None
        rows.append(dict(file=str(f), duration_s=round(info.duration_s, 2),
                         sample_rate=info.sample_rate, channels=info.channels,
                         dual_mono=dm, bandwidth_hz=round(a["bandwidth_hz"]),
                         noise_floor_dbfs=round(a["noise_floor_dbfs"], 1),
                         suggested_sr=sr, why=why))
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
    if args.json:
        print(json.dumps(rows, indent=2))
    return rc


MANIFEST = ".reuse-batch.json"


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
    return _update_checkout(root, check=args.check, as_json=args.json)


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


def cmd_doctor(args) -> int:
    """Check the local setup (ffmpeg, Modal sign-in, reusemac) and how to fix it."""
    import importlib.metadata
    import importlib.util

    checks: list[tuple[str, bool, str]] = []  # (name, ok, detail or the exact fix)

    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        checks.append((tool, bool(path), path or "not on PATH -> install ffmpeg"))

    exe = shutil.which("modal")
    cmd = [exe] if exe else [sys.executable, "-m", "modal"]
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

    spec = importlib.util.find_spec("reusemac")
    try:
        ver = importlib.metadata.version("reusemac")
    except importlib.metadata.PackageNotFoundError:
        ver = ""
    if spec is not None:
        checks.append(("reusemac", True, ver or "importable"))
    else:
        checks.append(("reusemac", False, "not importable -> pip install -e ."))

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


def _settings_hash(cfg: dict, args, ext: str) -> str:
    """What a result depends on: same hash means the stored file is current."""
    payload = json.dumps({"sr": cfg["sr"], "window": cfg["window"], "hop": cfg["hop"],
                          "amp": args.amp, "mono": bool(args.mono), "start": args.start,
                          "end": args.end, "ext": ext,
                          "silence": not args.no_silence_skip}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def _load_manifest(out_dir: Path) -> dict:
    try:
        man = json.loads((out_dir / MANIFEST).read_text())
        if isinstance(man, dict) and isinstance(man.get("files"), dict):
            return man
    except Exception:
        pass
    return {"version": 1, "files": {}}


def _save_manifest(out_dir: Path, man: dict) -> None:
    tmp = out_dir / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    tmp.replace(out_dir / MANIFEST)


AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
             ".aiff", ".aif", ".mp4", ".mov", ".mkv", ".webm"}


def _collect(inputs: list[str]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted audio-file list."""
    out: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXT)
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


def _batch_names(files: list[Path], ext: str, rel: dict[Path, Path] | None = None) -> dict[Path, str]:
    """<stem>.enhanced.<ext> (optionally under the input's relative folder),
    de-duplicated within the batch."""
    used: set[str] = set()
    names = {}
    for f in files:
        folder = (rel or {}).get(f, Path()).parent
        prefix = "" if str(folder) in ("", ".") else f"{folder}/"
        base = prefix + f.stem + ".enhanced"
        name, i = f"{base}.{ext}", 1
        while name in used:
            name, i = f"{base}-{i}.{ext}", i + 1
        used.add(name)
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


def _save_result(f: Path, data: bytes | Path, out_dir: Path, names: dict, encoded: bool = True,
                 suffix: str = "") -> bool:
    """Atomic write: a failed encode never leaves a file that resume trusts.

    `data` is the result bytes, or the .part file a streamed result was written to.
    """
    dst = out_dir / names[f]
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    if isinstance(data, Path):
        part = data
    else:
        part.write_bytes(data)
    if encoded:  # the server already produced the requested format
        ok = part.stat().st_size > 0
        if ok:
            part.replace(dst)
    else:
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(part), str(dst)],
                           capture_output=True, text=True)
        part.unlink(missing_ok=True)
        ok = r.returncode == 0 and dst.exists() and dst.stat().st_size > 0
        if not ok:
            dst.unlink(missing_ok=True)
            print(f"\n  {f.name}: ffmpeg failed: {r.stderr[-160:]}", file=sys.stderr)
    if not ok:
        part.unlink(missing_ok=True)
        return False
    print(f"\n  {f.name} -> {dst}{suffix}", file=sys.stderr)
    return True


def _run_batch(files: list[Path], out_dir: Path, cfg: dict, args, names: dict | None = None) -> int:
    """Enhance a whole list on Modal, in bounded chunks.

    Every chunk reuses the same warm container, so startup is paid once for
    the whole folder regardless of its size.
    """
    from modal_app import Enhance, app

    ext = args.out_ext
    names = names or _batch_names(files, ext)
    sh = _settings_hash(cfg, args, ext)
    man = _load_manifest(out_dir)
    failed_paths: dict[str, str] = {}  # path -> message: counted once, a retry can clear it
    retryable: list[Path] = []  # infrastructure failures only: worth one more try

    def record(f: Path, status: str, error: str = "") -> None:
        try:
            st = f.stat()
        except OSError:
            st = None
        man["files"][str(f)] = {
            "input": str(f), "output": names[f], "settings": sh, "status": status,
            "size": st.st_size if st else 0, "mtime": int(st.st_mtime) if st else 0,
            "error": error, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _save_manifest(out_dir, man)
    try:
        max_bytes = int(os.environ.get("REUSE_BATCH_MB", "256")) * 1048576
    except ValueError:
        print("error: REUSE_BATCH_MB must be a number of megabytes", file=sys.stderr)
        return 2
    # Starter allows 10 concurrent GPUs, Team 50: never promise more than 10.
    parallel = max(1, min(getattr(args, "parallel", 1) or 1, 10))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    live = sys.stderr.isatty() or getattr(args, "progress", False)  # a bar is for terminals and UIs
    done = 0
    failed_paths: dict[str, str] = {}  # path -> message: counted once, a retry can clear it
    audio_s = 0.0      # summed from the server's per-file reports, never guessed
    cur_audio = 0.0
    last_gpu = 0.0     # cumulative GPU seconds at the end of the previous file
    cur_gpu = 0.0
    offset = 0
    cur = ""
    total = len(files)
    try:
        with app.run():
            for group in _groups(files, max_bytes):
                # the path is the item id (names alone can collide)
                items = []
                for f in group:
                    try:
                        items.append((str(f), f.suffix.lower(), f.read_bytes()))
                    except OSError as e:  # one unreadable file must not stop the batch
                        msg = f"unreadable: {e}"
                        failed_paths[str(f)] = msg
                        record(f, "failed", msg)
                        print(f"\n  {f.name}: {msg}", file=sys.stderr)
                if not items:
                    offset += len(group)
                    continue
                if parallel > 1:
                    # fan out across containers (faster wall time, one startup each);
                    # spawn+get avoids the map/async-merge teardown race
                    pool = Enhance.with_options(gpu=args.gpu, max_containers=parallel)()
                    by_name = {str(f): f for f in group}
                    it = iter(items)
                    inflight: list = []  # (file, call): at most `parallel` at a time

                    def spawn_one() -> None:
                        for name, suffix, data in it:
                            f = by_name[name]
                            try:
                                call = pool.run_sync.spawn(
                                    data, suffix, sr=cfg["sr"], window=cfg["window"],
                                    hop=cfg["hop"], silence_skip=not args.no_silence_skip,
                                    mono=args.mono, amp=args.amp, start=args.start,
                                    end=args.end, out_fmt=ext)
                            except Exception as e:  # record it, keep the batch alive
                                msg = f"{type(e).__name__}: {str(e)[:160]}"
                                failed_paths[str(f)] = msg
                                record(f, "failed", msg)
                                print(f"\n  {f.name}: {msg}", file=sys.stderr)
                                continue
                            inflight.append((f, call))
                            return

                    for _ in range(parallel):
                        spawn_one()
                    while inflight:
                        f, call = inflight.pop(0)
                        try:
                            data = call.get()
                        except Exception as e:
                            msg = f"{type(e).__name__}: {str(e)[:160]}"
                            failed_paths[str(f)] = msg
                            retryable.append(f)
                            record(f, "failed", msg)  # resume/retry must know about it
                            print(f"\n  {f.name}: {msg}", file=sys.stderr)
                            spawn_one()
                            continue
                        if _save_result(f, data, out_dir, names):
                            done += 1
                            record(f, "done")
                        else:
                            failed_paths[str(f)] = "encode failed"
                            record(f, "failed", "encode failed")
                        spawn_one()
                    offset += len(group)
                    continue
                last_gpu = cur_gpu = 0.0  # each group is a fresh call: elapsed restarts at 0
                try:
                    stream = Enhance.with_options(gpu=args.gpu)().run_batch.remote_gen(
                        items=items, sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                        silence_skip=not args.no_silence_skip, mono=args.mono,
                        amp=args.amp, start=args.start, end=args.end, out_fmt=ext)
                    for item in stream:
                        if isinstance(item, tuple) and item and item[0] == "chunk":
                            _, name, ci, ctotal, data = item
                            src = next(f for f in group if str(f) == name)
                            out_path = out_dir / names[src]
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            part = out_path.with_suffix(out_path.suffix + ".part")
                            with open(part, "wb" if ci == 0 else "ab") as fh:  # bounded memory
                                fh.write(data)
                            if ci + 1 < ctotal:
                                continue  # more of this file is coming
                            gpu_s = max(0.0, cur_gpu - last_gpu)
                            last_gpu = cur_gpu
                            suffix = f"  ({cur_audio:.1f} s audio · {gpu_s:.1f} s gpu)" if cur_gpu else ""
                            if _save_result(src, part, out_dir, names, suffix=suffix):
                                done += 1
                                audio_s += cur_audio
                                cur_audio = 0.0
                                record(src, "done")
                            else:
                                failed_paths[str(src)] = "encode failed"
                                record(src, "failed", "encode failed")
                            continue
                        ev = json.loads(item)
                        if ev.get("stage") == "error":
                            msg = str(ev.get("message") or "unknown error")
                            failed_path = Path(str(ev.get("file") or "?"))
                            failed_paths[str(failed_path)] = msg
                            cur_audio = 0.0  # the next file's reports must not inherit these
                            record(failed_path, "failed", msg) if failed_path.exists() else None
                            print(f"\n  {failed_path.name}: {msg[:160]}", file=sys.stderr)
                            continue
                        if ev.get("stage") != "enhancing":
                            continue
                        cur_audio = max(cur_audio, float(ev.get("duration") or 0))
                        cur_gpu = max(cur_gpu, float(ev.get("elapsed") or 0))
                        if not live:
                            continue  # the per-file result lines are the progress
                        tag = f"[{offset + ev.get('index', 0) + 1}/{total}]"
                        if tag != cur:
                            cur = tag
                            sys.stderr.write("\n" if tag != f"[1/{total}]" else "")
                        frac = ev.get("progress") or 0.0
                        sys.stderr.write(f"\r  {tag} {_bar(frac, 16)} {frac * 100:5.1f}%  "
                                         f"{ev.get('processed', 0):6.1f}/{ev.get('duration', 0):.1f} s   ")
                        sys.stderr.flush()
                except Exception as e:
                    # a crashed or timed-out group costs only its own files
                    msg = f"{type(e).__name__}: {str(e)[:160]}"
                    print(f"\n  group failed: {msg}", file=sys.stderr)
                    for f in group:
                        if (man["files"].get(str(f)) or {}).get("status") == "done":
                            continue
                        failed_paths.setdefault(str(f), msg)
                        retryable.append(f)
                        record(f, "failed", msg)
                offset += len(group)
            if retryable:
                print(f"\nretrying {len(retryable)} failed file(s)…", file=sys.stderr)
                pool1 = Enhance.with_options(gpu=args.gpu, **_retry_policy())()
                for f in retryable:
                    out_path = out_dir / names[f]
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    part = out_path.with_suffix(out_path.suffix + ".part")
                    try:
                        stream = pool1.run_stream.remote_gen(
                            f.read_bytes(), f.suffix.lower(), sr=cfg["sr"], window=cfg["window"],
                            hop=cfg["hop"], silence_skip=not args.no_silence_skip,
                            mono=args.mono, amp=args.amp, start=args.start, end=args.end,
                            out_fmt=ext)
                        for item in stream:
                            if isinstance(item, tuple) and item and item[0] == "chunk":
                                _, ci, _ct, chunk = item
                                with open(part, "wb" if ci == 0 else "ab") as fh:
                                    fh.write(chunk)
                            elif not isinstance(item, tuple):
                                ev = json.loads(item)
                                if ev.get("stage") == "error":
                                    raise RuntimeError(ev.get("message") or "error")
                    except Exception:
                        continue  # stays failed, already recorded
                    if _save_result(f, part, out_dir, names):
                        done += 1
                        failed_paths.pop(str(f), None)
                        record(f, "done")
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"\nerror: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        if getattr(args, "json", False):
            print(json.dumps({"out_dir": str(out_dir), "done": done,
                              "failed": len(failed_paths),
                              "seconds": round(time.time() - t0, 1),
                              "gpu": getattr(args, "gpu", "L40S"), "cost_usd": 0.0,
                              "error": f"{type(e).__name__}: {str(e)[:300]}"}))
        return 1
    wall = time.time() - t0
    failed = len(failed_paths)
    price = {"L40S": 1.99, "H100": 4.29}.get(getattr(args, "gpu", "L40S"), 1.99)
    # parallel runs bill N containers at once; wall time alone would understate them
    containers = min(parallel, len(files)) if parallel > 1 else 1
    cost = wall / 3600 * price * containers
    print(f"\nbatch done in {_fmt_s(wall)}: {done} enhanced, {failed} failed -> {out_dir}"
          f"{_throughput(audio_s, wall)} · {getattr(args, 'gpu', 'L40S')} ~${cost:.2f}",
          file=sys.stderr)
    if getattr(args, "json", False):
        print(json.dumps({"out_dir": str(out_dir), "done": done, "failed": failed,
                          "seconds": round(wall, 1), "gpu": getattr(args, "gpu", "L40S"),
                          "cost_usd": round(cost, 4)}))
    if failed_paths:
        print("failed files:", file=sys.stderr)
        for path, err in failed_paths.items():
            print(f"  {Path(path).name}: {err[:160]}", file=sys.stderr)
    return 0 if failed == 0 else 1


def cmd_enhance(args) -> int:
    if not _require_reusemac():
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

    # validate locally: a bad config must not cost a GPU startup first
    if args.sr is not None and args.sr != 0 and not 8000 <= args.sr <= 48000:
        print("error: --sr must be 0 (auto) or between 8000 and 48000", file=sys.stderr)
        return 2
    if cfg["window"] > 30:
        print("error: --window max is 30 s (GPU memory)", file=sys.stderr)
        return 2
    if cfg["window"] > 0 and cfg["hop"] > cfg["window"]:
        # a preset hop must not outlive an explicit --window override
        cfg["hop"] = cfg["window"] / 2
    if cfg["window"] == 0 and cfg["hop"] > 30:
        print("error: --hop max is 30 s with an automatic window", file=sys.stderr)
        return 2
    # Grammar: two paths = IN OUT (the classic single-file form); a folder,
    # more than two paths or --out-dir = batch (two files need --out-dir).
    paths = list(args.input)
    batch = bool(args.out_dir) or len(paths) > 2 or any(Path(i).is_dir() for i in paths)
    if batch:
        out_dir = Path(args.out_dir or "enhanced")
        if out_dir.exists() and not out_dir.is_dir():
            print(f"error: {out_dir} is not a folder", file=sys.stderr)
            return 2
        if not args.dry_run:  # a dry run creates nothing
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                print(f"error: cannot use {out_dir} as the output folder: {e}", file=sys.stderr)
                return 2
        files = _collect(paths)
        # a previous run's outputs are never this run's input (out_dir inside input)
        root = out_dir.resolve()
        files = [f for f in files if not f.resolve().is_relative_to(root)]
        if not files:
            print("error: no audio files found", file=sys.stderr)
            return 2
        rel = _rel_paths(paths, files) if args.preserve_tree else None
        names = _batch_names(files, args.out_ext, rel)  # once: a resumed run must not renumber
        if args.skip_existing:
            man = _load_manifest(out_dir)
            sh = _settings_hash(cfg, args, args.out_ext)

            def finished(f: Path) -> bool:
                dst = out_dir / names[f]
                if not (dst.exists() and dst.stat().st_size > 0):
                    return False
                ent = man["files"].get(str(f))
                if ent is None:
                    # a legacy batch (no manifest) may trust the name; a manifest
                    # that lacks this file means no finished run produced it
                    return not (out_dir / MANIFEST).exists()
                st = f.stat()
                return (ent.get("status") == "done" and ent.get("settings") == sh
                        and ent.get("size") == st.st_size
                        and ent.get("mtime") == int(st.st_mtime)
                        and ent.get("output") == names[f])

            keep = [f for f in files if not finished(f)]
            skipped = len(files) - len(keep)
            if skipped:
                print(f"skipping {skipped} finished files in {out_dir}", file=sys.stderr)
            files = keep
            if not files:
                if args.json:
                    print(json.dumps({"out_dir": str(out_dir), "done": 0, "failed": 0,
                                      "seconds": 0.0, "gpu": args.gpu, "cost_usd": 0.0}))
                return 0
        if getattr(args, "dry_run", False):
            return _estimate(files, cfg, args)
        return _run_batch(files, out_dir, cfg, args, names)
    if len(paths) != 2:
        print("error: reuse enhance INPUT OUTPUT  - or a folder/several files (--out-dir DIR)",
              file=sys.stderr)
        return 2
    src, dst_arg = Path(paths[0]), paths[1]
    if not src.is_file():
        print(f"error: {src} not found", file=sys.stderr)
        return 2
    dst = Path(dst_arg)
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)  # never spend a GPU run on a bad path
    except OSError as e:
        print(f"error: cannot write to {dst.parent}: {e}", file=sys.stderr)
        return 2
    from reusemac.audio import probe
    try:
        dur = probe(src).duration_s
    except Exception as e:
        print(f"error: cannot read {src}: {_short_err(e)}", file=sys.stderr)
        return 2
    if args.start >= dur or (args.end > 0 and args.end <= args.start):
        print(f"error: invalid crop {args.start:g}-{args.end or dur:g} s of {dur:g} s", file=sys.stderr)
        return 2
    if getattr(args, "dry_run", False):
        eff = max(0.0, min(args.end or dur, dur) - args.start)
        return _estimate([src], cfg, args, durations={src: eff})

    ext = Path(dst_arg).suffix.lower().lstrip(".") or "flac"
    want = ext if ext in ("wav", "flac", "mp3", "m4a", "mp4") else "flac"

    from modal_app import Enhance, app

    # one file is idempotent: a crashed container may be retried (never batches)
    retry = _retry_policy()
    t0 = time.time()
    live = sys.stderr.isatty() or args.progress

    def status(msg: str) -> None:
        """Stage line: redrawn in place on a terminal, plain lines otherwise."""
        if live:
            sys.stderr.write(f"\r  {msg}\u2026" + " " * 30)
        else:
            sys.stderr.write(f"  {msg}\u2026\n")
        sys.stderr.flush()

    tmp_dir = tempfile.TemporaryDirectory(prefix="reuse_")  # cleaned when this returns
    tmp = Path(tmp_dir.name) / f"enhanced.{want}"
    part = tmp.with_suffix(tmp.suffix + ".part")
    err, dur = None, 0.0
    try:
        with app.run():
            stream = Enhance.with_options(gpu=args.gpu, **retry)().run_stream.remote_gen(
                audio=src.read_bytes(), suffix=src.suffix.lower() or ".wav",
                sr=cfg["sr"], window=cfg["window"], hop=cfg["hop"],
                silence_skip=not args.no_silence_skip, mono=args.mono,
                amp=args.amp, start=args.start, end=args.end, out_fmt=want)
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
                    if not live:
                        continue  # the stream stays machine-readable without a bar
                    frac = ev.get("progress")
                    if frac is None:
                        frac = done / dur if dur else 0.0
                    frac = max(0.0, min(1.0, frac))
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
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    except Exception as e:
        msg = str(e)
        print(file=sys.stderr)
        if "token" in msg.lower() or "auth" in msg.lower() or "workspace" in msg.lower():
            print("error: not signed in to Modal - run `modal setup` "
                  "(or use the web console's Sign in with Modal)", file=sys.stderr)
        else:
            print(f"error: {type(e).__name__}: {msg[:300]}", file=sys.stderr)
        return 1

    print(file=sys.stderr)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if not part.exists() or part.stat().st_size == 0:
        print("error: the job returned no audio", file=sys.stderr)
        return 1
    part.replace(tmp)
    if want == ext:  # the server already produced the final format
        shutil.move(str(tmp), str(dst))
    else:
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), str(dst)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"error: ffmpeg could not write {dst}: {r.stderr[-300:]}", file=sys.stderr)
            return 1
    wall = time.time() - t0
    if args.json:
        price = _GPU_PRICE.get(args.gpu, 1.99)
        print(json.dumps({"output": str(dst), "seconds": round(wall, 1),
                          "audio_seconds": round(dur, 1), "gpu": args.gpu,
                          "cost_usd": round(wall / 3600 * price, 4)}))
    else:
        print(f"done in {_fmt_s(wall)} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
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
                   help="quality: adaptive rate + 24/12 s windows \u00b7 fast: 32 kHz, auto windows")
    e.add_argument("--sr", type=int, help="processing rate in Hz (0 = pick from content: native rate, or 32 kHz for band-limited input; the default)")
    e.add_argument("--window", type=_secs, help="window in seconds (default: auto, max 30)")
    e.add_argument("--hop", type=_secs, help="hop in seconds (default: window / 2 = 50 %% overlap)")
    e.add_argument("--amp", choices=["bf16", "none"], default="bf16", help="compute precision (default bf16)")
    e.add_argument("--gpu", default="L40S", help="L40S (default, best value) or H100")
    e.add_argument("--mono", action="store_true", help="mix down to mono instead of per-channel")
    e.add_argument("--no-silence-skip", action="store_true")
    e.add_argument("--out-dir", help="batch mode: enhance every input into this folder")
    e.add_argument("--out-ext", choices=["flac", "wav", "mp3", "m4a"], default="flac",
                   help="batch output format (default flac, lossless)")
    e.add_argument("--preserve-tree", action="store_true",
                   help="batch mode: mirror the input folders in the output folder")
    e.add_argument("--skip-existing", action="store_true",
                   help="batch mode: skip files whose output already exists")
    e.add_argument("--parallel", type=int, default=1, metavar="N",
                   help="batch mode: run up to N files at once on N containers "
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
    e.set_defaults(func=cmd_enhance)

    a = sub.add_parser("analyze", help="inspect file(s) or a folder and suggest settings (local, no GPU)")
    a.add_argument("input", nargs="+")
    a.add_argument("--json", action="store_true", help="machine-readable output")
    a.set_defaults(func=cmd_analyze)

    u = sub.add_parser("update", help="update a git checkout to the latest main (fast-forward only)")
    u.add_argument("--check", action="store_true",
                   help="report only: exit 0 when current, 1 when behind, 2 on error")
    u.add_argument("--json", action="store_true", help="machine-readable result on stdout")
    u.set_defaults(func=cmd_update)

    d = sub.add_parser("doctor", help="check the local setup (ffmpeg, Modal sign-in, reusemac) and how to fix it")
    d.set_defaults(func=cmd_doctor)

    w = sub.add_parser("web", help="serve the local web console (needs a checkout)")
    w.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765)")
    w.add_argument("--stub", action="store_true", help="fake backend: no GPU, echoes the input")
    w.add_argument("--passthrough", help="file every finished job returns (handy with --stub)")
    w.set_defaults(func=cmd_web)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

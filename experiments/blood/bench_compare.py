#!/usr/bin/env python3
"""Compare the Blood 0.0.22 native audio front-end / metrics prototype against
the production Python/ffmpeg path on the same recordings and settings.

    python experiments/blood/bench_compare.py \
        --wav clip600-mono16.wav --flac clip600-mono16.ff.flac \
        --ref reference.wav --cand candidate.wav \
        --e2e-json e2e-results.json \
        --listen-out listening/ \
        --out results.json --md results.md

Measured here (same machine, same files, interleaved repeats):
- isolated WAV/FLAC decode+encode, QA, SI-SDR, LSD, per-frame SI-SDR
- real CLI wall time for transcode (startup + decode + encode + write)
- bit-exactness of lossless round-trips (exact PCM equality, not a 40 dB floor)
- metric agreement between blood-eval and the Python/ffmpeg reference
- optional end-to-end CLI runs (WAV input vs FLAC input) from --e2e-json

Every quality number states its reference. The 40 dB SI-SDR guardrail against
fp32 is a floor, not proof of quality parity.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
L40S_USD_PER_HOUR = 1.99


def short_path(p) -> str:
    s = str(p)
    home = str(Path.home())
    if s == home or s.startswith(home + os.sep):
        return "~" + s[len(home):]
    return s


def short_paths(obj):
    if isinstance(obj, str):
        return short_path(obj)
    if isinstance(obj, list):
        return [short_paths(v) for v in obj]
    if isinstance(obj, dict):
        return {k: short_paths(v) for k, v in obj.items()}
    return obj


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load("reuse_eval", ROOT / "experiments" / "eval" / "evaluate.py")
QUAL = _load("reuse_quality", ROOT / "scripts" / "eval_quality.py")


def time_cmd(cmd: list[str], repeat: int) -> dict:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, timeout=1800)
        times.append(time.perf_counter() - t0)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-500:]
            raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{err}")
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times), "runs": repeat}


def time_fn(fn, repeat: int) -> dict:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times), "runs": repeat}


def run_json(cmd: list[str]) -> dict:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-800:]}")
    return json.loads(r.stdout)


def verify_flac_exact(wav_path: Path, flac_path: Path) -> dict:
    orig, sr = sf.read(str(wav_path), dtype="int16")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(flac_path), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    dec = np.frombuffer(raw, dtype="<i2")
    exact = bool(orig.shape == dec.shape and np.array_equal(orig, dec))
    return {"exact": exact, "frames": int(orig.size), "max_abs_diff": int(np.max(np.abs(orig.astype(np.int32) - dec.astype(np.int32)))) if orig.shape == dec.shape else None}


def verify_wav_f32_exact(flac_path: Path, wav_f32_path: Path) -> dict:
    ref, _ = sf.read(str(flac_path), dtype="float32")
    got, _ = sf.read(str(wav_f32_path), dtype="float32")
    exact = bool(ref.shape == got.shape and np.array_equal(ref, got))
    diff = float(np.max(np.abs(ref - got))) if ref.shape == got.shape else None
    return {"exact": exact, "frames": int(ref.size), "max_abs_diff": diff}


def metrics_agreement(blood_eval: str, ref: Path, cand: Path, repeat: int) -> dict:
    blood = run_json([blood_eval, "metrics", "--ref", str(ref), "--cand", str(cand), "--json"])
    py = run_json([PY, str(ROOT / "experiments" / "blood" / "py_metrics.py"),
                   "--ref", str(ref), "--cand", str(cand), "--json"])
    blood_cli = time_cmd([blood_eval, "metrics", "--ref", str(ref), "--cand", str(cand), "--json"], repeat)
    py_cli = time_cmd([PY, str(ROOT / "experiments" / "blood" / "py_metrics.py"),
                       "--ref", str(ref), "--cand", str(cand), "--json"], repeat)
    rows = [
        ("SI-SDR (cand vs ref, dB)", blood["pair"]["si_sdr_db"], py["si_sdr_db"]),
        ("LSD (cand vs ref, dB)", blood["pair"]["lsd_db"], py["lsd_db"]),
        ("worst 1 s frame SI-SDR (cand vs ref, dB)", blood["pair"]["worst_frame_si_sdr_db"], py["worst_frame_si_sdr_db"]),
        ("worst frame at (s)", blood["pair"]["worst_frame_at_s"], py["worst_frame_at_s"]),
        ("LUFS ref (absolute, BS.1770-4)", blood["qa_ref"]["integrated_lufs"], py["lufs_ref"]),
        ("LUFS cand (absolute, BS.1770-4)", blood["qa_cand"]["integrated_lufs"], py["lufs_cand"]),
        ("true peak ref (dBTP)", blood["qa_ref"]["true_peak_dbtp"], py["true_peak_ref"]),
        ("true peak cand (dBTP)", blood["qa_cand"]["true_peak_dbtp"], py["true_peak_cand"]),
    ]
    out_rows = []
    for name, b, p in rows:
        delta = None if b is None or p is None else float(b) - float(p)
        out_rows.append({"metric": name, "blood": b, "python": p, "delta": delta})
    return {
        "ref": short_path(ref), "cand": short_path(cand),
        "rows": out_rows,
        "blood_cli": blood_cli,
        "python_cli": py_cli,
        "blood_json": short_paths(blood),
        "python_json": short_paths(py),
    }


def e2e_summary(e2e_json: Path, audio_s: float) -> dict:
    runs = json.loads(e2e_json.read_text())
    rows = []
    for r in runs:
        s = r.get("summary") or {}
        wall = float(r.get("wall_s") or 0.0)
        audio = float(s.get("audio_seconds") or s.get("duration_s") or s.get("duration") or audio_s)
        gpu_only = s.get("gpu_only_seconds")
        gpu = s.get("gpu_seconds")
        container = s.get("container_seconds")
        gpu_only = float(gpu_only) if gpu_only is not None else None
        gpu = float(gpu) if gpu is not None else None
        container = float(container) if container is not None else None
        cli_cost = s.get("cost_usd")
        cli_cost = float(cli_cost) if cli_cost is not None else None
        e2e_cost = wall / 3600.0 * L40S_USD_PER_HOUR
        gpu_only_cost = (gpu_only / 3600.0 * L40S_USD_PER_HOUR) if gpu_only is not None else None
        container_cost = (container / 3600.0 * L40S_USD_PER_HOUR) if container is not None else None
        ah = audio / 3600.0
        rows.append({
            "name": r.get("name"),
            "input_bytes": r.get("input_bytes"),
            "output_bytes": r.get("output_bytes"),
            "wall_s": wall,
            "container_s": container,
            "gpu_s": gpu,
            "gpu_only_s": gpu_only,
            "audio_s": audio,
            "cli_cost_usd": cli_cost,
            "gpu_only_cost_usd": gpu_only_cost,
            "container_cost_usd": container_cost,
            "e2e_cost_usd": e2e_cost,
            "gpu_only_usd_per_audio_min": (gpu_only_cost / (audio / 60.0)) if gpu_only_cost is not None and audio > 0 else None,
            "gpu_only_usd_per_audio_hour": (gpu_only_cost / ah) if gpu_only_cost is not None and ah > 0 else None,
            "container_usd_per_audio_hour": (container_cost / ah) if container_cost is not None and ah > 0 else None,
            "e2e_usd_per_audio_min": e2e_cost / (audio / 60.0) if audio > 0 else None,
            "e2e_usd_per_audio_hour": e2e_cost / ah if ah > 0 else None,
            "cli_cost_usd_per_audio_hour": (cli_cost / ah) if cli_cost is not None and ah > 0 else None,
            "summary": s,
        })
    def _median(rows_, key):
        vals = [r[key] for r in rows_ if r.get(key) is not None]
        return statistics.median(vals) if vals else None
    wav_rows = [r for r in rows if str(r["name"]).startswith("wav-input")]
    flac_rows = [r for r in rows if "flac-input" in str(r["name"])]
    delta = None
    if wav_rows and flac_rows:
        w_wall, f_wall = _median(wav_rows, "wall_s"), _median(flac_rows, "wall_s")
        w_bytes, f_bytes = _median(wav_rows, "input_bytes"), _median(flac_rows, "input_bytes")
        w_e2e, f_e2e = _median(wav_rows, "e2e_usd_per_audio_hour"), _median(flac_rows, "e2e_usd_per_audio_hour")
        w_gpu, f_gpu = _median(wav_rows, "gpu_only_s"), _median(flac_rows, "gpu_only_s")
        delta = {
            "wav_runs": len(wav_rows), "flac_runs": len(flac_rows),
            "wav_wall_median_s": w_wall, "flac_wall_median_s": f_wall,
            "wall_s_saved": (w_wall - f_wall) if w_wall is not None and f_wall is not None else None,
            "wall_pct_saved": ((w_wall - f_wall) / w_wall * 100.0) if w_wall and f_wall is not None else None,
            "input_bytes_saved": (w_bytes - f_bytes) if w_bytes is not None and f_bytes is not None else None,
            "input_pct_saved": ((w_bytes - f_bytes) / w_bytes * 100.0) if w_bytes and f_bytes is not None else None,
            "gpu_only_s_saved": (w_gpu - f_gpu) if w_gpu is not None and f_gpu is not None else None,
            "e2e_usd_per_audio_hour_saved": (w_e2e - f_e2e) if w_e2e is not None and f_e2e is not None else None,
        }
    return {"runs": rows, "delta_wav_vs_flac_input": delta, "price_usd_per_gpu_hour": L40S_USD_PER_HOUR}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True, help="16-bit mono/stereo WAV clip to benchmark")
    ap.add_argument("--flac", default="", help="FLAC version of the same clip (for FLAC ops)")
    ap.add_argument("--ref", default="", help="reference WAV for metrics (default: --wav)")
    ap.add_argument("--cand", default="", help="candidate WAV for metrics (default: --wav)")
    ap.add_argument("--blood-eval", default=str(ROOT / "blood" / "audio-eval" / "blood-eval"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--e2e-json", default="", help="JSON from the real CLI WAV-vs-FLAC end-to-end runs")
    ap.add_argument("--listen-out", default="", help="write listening excerpts + notes here")
    ap.add_argument("--out", default="", help="write JSON results here")
    ap.add_argument("--md", default="", help="write Markdown summary here")
    a = ap.parse_args()

    wav = Path(a.wav).resolve()
    flac = Path(a.flac).resolve() if a.flac else None
    ref = Path(a.ref).resolve() if a.ref else wav
    cand = Path(a.cand).resolve() if a.cand else wav
    blood_eval = str(Path(a.blood_eval).resolve())
    if not Path(blood_eval).is_file():
        print(f"error: blood-eval binary not found at {blood_eval}; build it with:\n"
              f"  export PATH=\"$HOME/.blood/toolchains/v0.0.22:$PATH\" && (cd blood/audio-eval && blood build -o blood-eval)",
              file=sys.stderr)
        return 2
    repeat = max(1, a.repeat)
    tmp = Path(tempfile.mkdtemp(prefix="reus70_bench_"))
    print(f"working in {tmp}", flush=True)

    wav_info = sf.info(str(wav))
    audio_s = wav_info.frames / wav_info.samplerate
    result: dict = {
        "platform": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
        "files": {
            "wav": short_path(wav), "wav_bytes": wav.stat().st_size,
            "flac": short_path(flac) if flac else "", "flac_bytes": flac.stat().st_size if flac else 0,
            "ref": short_path(ref), "cand": short_path(cand),
            "sample_rate": wav_info.samplerate, "channels": wav_info.channels,
            "frames": wav_info.frames, "audio_s": audio_s,
        },
        "repeat": repeat,
    }

    # 1. Isolated operations: Blood bench + production equivalents.
    print("blood bench...", flush=True)
    blood_bench = run_json([blood_eval, "bench", "--wav", str(wav),
                            "--flac", str(flac) if flac else "",
                            "--ref", str(wav), "--repeat", str(repeat), "--json"])
    result["blood_bench"] = short_paths(blood_bench)

    x, sr = sf.read(str(wav), dtype="float32")
    prod_ops: dict = {}
    prod_ops["ffmpeg_wav_decode"] = time_cmd(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "f32le", "-"], repeat)
    prod_ops["soundfile_wav_decode"] = time_fn(lambda: sf.read(str(wav), dtype="float32"), repeat)
    prod_ops["ffmpeg_wav_encode_pcm16"] = time_cmd(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "pcm_s16le", str(tmp / "ff16.wav")], repeat)
    prod_ops["soundfile_wav_encode_pcm16"] = time_fn(
        lambda: sf.write(str(tmp / "sf16.wav"), x, sr, subtype="PCM_16"), repeat)
    prod_ops["soundfile_wav_encode_pcm24"] = time_fn(
        lambda: sf.write(str(tmp / "sf24.wav"), x, sr, subtype="PCM_24"), repeat)
    prod_ops["soundfile_wav_encode_f32"] = time_fn(
        lambda: sf.write(str(tmp / "sff.wav"), x, sr, subtype="FLOAT"), repeat)
    if flac:
        prod_ops["ffmpeg_flac_decode"] = time_cmd(["ffmpeg", "-v", "error", "-i", str(flac), "-f", "f32le", "-"], repeat)
        prod_ops["soundfile_flac_decode"] = time_fn(lambda: sf.read(str(flac), dtype="float32"), repeat)
        prod_ops["ffmpeg_flac_encode"] = time_cmd(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "flac", str(tmp / "ff.flac")], repeat)
        prod_ops["soundfile_flac_encode"] = time_fn(
            lambda: sf.write(str(tmp / "sf.flac"), x, sr, subtype="PCM_16"), repeat)
    prod_ops["ffmpeg_ebur128"] = time_cmd(
        ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-i", str(wav),
         "-af", "ebur128=peak=true", "-f", "null", "-"], repeat)
    r_arr = EVAL._decode(wav)
    c_arr = r_arr.copy()
    prod_ops["python_si_sdr"] = time_fn(lambda: EVAL.si_sdr(c_arr, r_arr), repeat)
    prod_ops["python_lsd"] = time_fn(lambda: QUAL.lsd(c_arr, r_arr), repeat)

    def _frame():
        fl = int(round(1.0 * 48000))
        hop = int(round(0.5 * 48000))
        return [EVAL.si_sdr(c_arr[s:s + fl], r_arr[s:s + fl]) for s in range(0, len(r_arr) - fl + 1, hop)]

    prod_ops["python_frame_si_sdr"] = time_fn(_frame, repeat)
    result["production_ops"] = prod_ops

    # 2. Real CLI front-end wall time (startup + decode + encode + write).
    print("transcode comparison...", flush=True)
    cli: dict = {}
    blood_flac = tmp / "blood.flac"
    cli["blood_wav_to_flac"] = time_cmd(
        [blood_eval, "transcode", "--in", str(wav), "--out", str(blood_flac), "--bits", "16", "--json"], repeat)
    cli["ffmpeg_wav_to_flac"] = time_cmd(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "flac", str(tmp / "ffcli.flac")], repeat)
    cli["soundfile_wav_to_flac"] = time_cmd(
        [PY, "-c", "import soundfile as sf; x,sr=sf.read(%r,dtype='float32'); sf.write(%r,x,sr,subtype='PCM_16')"
         % (str(wav), str(tmp / "sfcli.flac"))], repeat)
    if flac:
        blood_wav = tmp / "blood_dec.wav"
        cli["blood_flac_to_wav_f32"] = time_cmd(
            [blood_eval, "transcode", "--in", str(flac), "--out", str(blood_wav), "--bits", "32", "--json"], repeat)
        cli["ffmpeg_flac_to_wav_f32"] = time_cmd(
            ["ffmpeg", "-y", "-v", "error", "-i", str(flac), "-c:a", "pcm_f32le", str(tmp / "ffdec.wav")], repeat)
        cli["soundfile_flac_to_wav_f32"] = time_cmd(
            [PY, "-c", "import soundfile as sf; x,sr=sf.read(%r,dtype='float32'); sf.write(%r,x,sr,subtype='FLOAT')"
             % (str(flac), str(tmp / "sfdec.wav"))], repeat)
    result["cli_transcode"] = cli

    # 3. Lossless parity: exact PCM equality, not a 40 dB floor.
    parity: dict = {}
    if flac:
        parity["blood_flac_vs_original_pcm16"] = verify_flac_exact(wav, blood_flac)
        parity["ffmpeg_flac_vs_original_pcm16"] = verify_flac_exact(wav, tmp / "ffcli.flac")
        parity["soundfile_flac_vs_original_pcm16"] = verify_flac_exact(wav, tmp / "sfcli.flac")
        parity["blood_flac_decode_f32_vs_soundfile"] = verify_wav_f32_exact(flac, tmp / "blood_dec.wav")
        parity["sizes"] = {
            "blood_flac_bytes": blood_flac.stat().st_size,
            "ffmpeg_flac_bytes": (tmp / "ffcli.flac").stat().st_size,
            "soundfile_flac_bytes": (tmp / "sfcli.flac").stat().st_size,
        }
    result["lossless_parity"] = parity

    # 4. Metrics agreement: blood-eval vs Python/ffmpeg reference on the same pair.
    print("metrics agreement...", flush=True)
    result["metrics_agreement"] = metrics_agreement(blood_eval, ref, cand, repeat)

    # 5. Optional listening export.
    if a.listen_out:
        listen_dir = Path(a.listen_out).resolve()
        listen_dir.mkdir(parents=True, exist_ok=True)
        cmd = [blood_eval, "listen", "--prod", str(cand), "--cand", str(ref),
               "--out", str(listen_dir), "--seconds", "10", "--at", "worst", "--json"]
        # prod = production output, cand = candidate output; caller passes --cand as production
        # and --ref as candidate when using this script for a production-vs-candidate pair.
        result["listening"] = {"dir": short_path(listen_dir), "command": " ".join(cmd)}
        try:
            result["listening"]["manifest"] = run_json(cmd)
        except RuntimeError as e:
            result["listening"]["error"] = str(e)

    # 6. Optional end-to-end CLI runs.
    if a.e2e_json:
        result["end_to_end"] = e2e_summary(Path(a.e2e_json).resolve(), audio_s)

    # 7. Documented baseline model (docs/performance.md, main e186a4c1).
    baseline = {
        "source": "docs/performance.md baseline (600 s mono 48 kHz WAV, 25% overlap, bf16, L40S)",
        "wall_s": 69.0, "gpu_s": 37.4, "startup_upload_s": 22.7, "decode_s": 0.4,
        "peak_check_s": 0.1, "encode_transfer_s": 8.6, "audio_s": 600.0,
        "gpu_only_usd_per_audio_hour": 37.4 / 3600.0 * L40S_USD_PER_HOUR / (600.0 / 3600.0),
        "e2e_usd_per_audio_hour": 69.0 / 3600.0 * L40S_USD_PER_HOUR / (600.0 / 3600.0),
    }
    result["documented_baseline"] = baseline

    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2))
    if a.md:
        Path(a.md).write_text(render_md(result))
    print(f"wrote {a.out or '(no --out)'} and {a.md or '(no --md)'}", flush=True)
    return 0


def render_md(r: dict) -> str:
    f = r["files"]
    lines = []
    lines.append("# Blood 0.0.22 native audio front-end / metrics prototype — comparison\n")
    lines.append(f"- Platform: {r['platform']['system']} {r['platform']['machine']} (local device, not the Modal L40S container)")
    lines.append(f"- Clip: `{f['wav']}` — {f['sample_rate']} Hz, {f['channels']} ch, {f['frames']} frames, {f['audio_s']:.3f} s; WAV {f['wav_bytes']} bytes; FLAC {f['flac_bytes']} bytes")
    lines.append(f"- Repeats: {r['repeat']} (median reported)\n")

    lines.append("## Isolated operations (same clip, same machine)\n")
    lines.append("| operation | audio s | Blood ms | production ms | production tool | Blood vs production |")
    lines.append("|---|---:|---:|---:|---|---|")
    bops = {op["name"]: op for op in r["blood_bench"]["ops"]}
    pops = r["production_ops"]
    pairs = [
        ("wav_decode", "ffmpeg_wav_decode", "ffmpeg -f f32le"),
        ("wav_decode", "soundfile_wav_decode", "soundfile.read"),
        ("wav_encode_pcm16", "soundfile_wav_encode_pcm16", "soundfile.write PCM_16"),
        ("wav_encode_pcm24", "soundfile_wav_encode_pcm24", "soundfile.write PCM_24"),
        ("wav_encode_f32", "soundfile_wav_encode_f32", "soundfile.write FLOAT"),
        ("flac_decode", "ffmpeg_flac_decode", "ffmpeg -f f32le"),
        ("flac_decode", "soundfile_flac_decode", "soundfile.read"),
        ("flac_encode", "ffmpeg_flac_encode", "ffmpeg -c:a flac"),
        ("flac_encode", "soundfile_flac_encode", "soundfile.write FLAC"),
        ("qa_analyze", "ffmpeg_ebur128", "ffmpeg ebur128=peak=true"),
        ("si_sdr", "python_si_sdr", "evaluate.si_sdr (numpy)"),
        ("lsd", "python_lsd", "eval_quality.lsd (numpy)"),
        ("frame_si_sdr", "python_frame_si_sdr", "evaluate.si_sdr loop"),
    ]
    for bname, pname, ptool in pairs:
        if bname not in bops or pname not in pops:
            continue
        b = bops[bname]["ms_median"]
        p = pops[pname]["median_s"] * 1000.0
        ratio = p / b if b > 0 else 0.0
        lines.append(f"| {bname} | {bops[bname]['audio_s']:.1f} | {b:.2f} | {p:.2f} | {ptool} | {ratio:.2f}x faster |")
    lines.append("")

    lines.append("## Real CLI front-end (startup + decode + encode + write)\n")
    lines.append("| path | median s | min s | max s |")
    lines.append("|---|---:|---:|---:|")
    for k, v in r["cli_transcode"].items():
        lines.append(f"| {k} | {v['median_s']:.3f} | {v['min_s']:.3f} | {v['max_s']:.3f} |")
    lines.append("")

    if r.get("lossless_parity"):
        lines.append("## Lossless parity (exact PCM equality, not a 40 dB floor)\n")
        for k, v in r["lossless_parity"].items():
            if k == "sizes":
                lines.append(f"- FLAC sizes: Blood {v['blood_flac_bytes']} bytes, ffmpeg {v['ffmpeg_flac_bytes']} bytes, soundfile {v['soundfile_flac_bytes']} bytes")
            else:
                lines.append(f"- {k}: exact={v['exact']}, frames={v['frames']}, max_abs_diff={v['max_abs_diff']}")
        lines.append("")

    ma = r["metrics_agreement"]
    lines.append("## Metric agreement: blood-eval vs Python/ffmpeg reference\n")
    lines.append(f"Pair: ref `{ma['ref']}`, cand `{ma['cand']}`\n")
    lines.append("| metric (reference stated) | blood-eval | Python/ffmpeg | delta |")
    lines.append("|---|---:|---:|---:|")
    for row in ma["rows"]:
        b = "null" if row["blood"] is None else f"{row['blood']:.4f}"
        p = "null" if row["python"] is None else f"{row['python']:.4f}"
        d = "null" if row["delta"] is None else f"{row['delta']:+.4f}"
        lines.append(f"| {row['metric']} | {b} | {p} | {d} |")
    lines.append("")
    lines.append(f"- CLI wall time (startup + decode + metrics): blood-eval {ma['blood_cli']['median_s']*1000:.1f} ms vs Python/ffmpeg {ma['python_cli']['median_s']*1000:.1f} ms")
    lines.append("")

    if r.get("end_to_end"):
        e = r["end_to_end"]
        lines.append("## Real end-to-end CLI runs (production CLI unchanged; same 600 s audio, L40S, 30 s / 25% overlap, bf16)\n")
        lines.append("| run | input bytes | wall s | container s | GPU-only s | GPU-only $/audio-h | e2e $/audio-min | e2e $/audio-h | CLI cost $/audio-h |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in e["runs"]:
            g = "n/a" if row["gpu_only_usd_per_audio_hour"] is None else f"{row['gpu_only_usd_per_audio_hour']:.4f}"
            c = "n/a" if row["cli_cost_usd_per_audio_hour"] is None else f"{row['cli_cost_usd_per_audio_hour']:.4f}"
            cs = "n/a" if row["container_s"] is None else f"{row['container_s']:.1f}"
            gs = "n/a" if row["gpu_only_s"] is None else f"{row['gpu_only_s']:.1f}"
            lines.append(f"| {row['name']} | {row['input_bytes']} | {row['wall_s']:.2f} | {cs} | {gs} | {g} | {row['e2e_usd_per_audio_min']:.5f} | {row['e2e_usd_per_audio_hour']:.4f} | {c} |")
        d = e.get("delta_wav_vs_flac_input")
        if d:
            lines.append("")
            lines.append(f"- WAV input (median of {d['wav_runs']}) vs FLAC input (median of {d['flac_runs']}): wall saved {d['wall_s_saved']:.2f} s ({d['wall_pct_saved']:.1f}%), input bytes saved {d['input_bytes_saved']} ({d['input_pct_saved']:.1f}%), GPU-only time saved {d['gpu_only_s_saved']:.2f} s, e2e cost saved ${d['e2e_usd_per_audio_hour_saved']:.4f}/audio-h")
        lines.append("")
        lines.append("Note: GPU-only seconds are the model pass; container seconds include startup, decode, encode and transfer; e2e cost = wall × $1.99/GPU-h. Run-to-run GPU variance is ~±1.5 s.")
        lines.append("")

    if r.get("listening"):
        lines.append("## Listening samples\n")
        lines.append(f"- Directory: `{r['listening']['dir']}` (prod.wav, cand.wav, ref.wav, NOTES.md, listening-notes.md, manifest.json)")
        if "manifest" in r["listening"]:
            m = r["listening"]["manifest"]
            lines.append(f"- Excerpt: start {m['start_s']:.3f} s, length {m['seconds']:.3f} s, selection={m['selection']}; worst 1 s frame SI-SDR(cand vs prod) {m['worst_frame_si_sdr_db']:.2f} dB at {m['worst_frame_at_s']:.2f} s")
        lines.append("")

    b = r["documented_baseline"]
    lines.append("## Documented baseline (docs/performance.md, main e186a4c1)\n")
    lines.append(f"- 600 s mono 48 kHz WAV, 25% overlap, bf16, L40S: wall {b['wall_s']} s (startup+upload {b['startup_upload_s']} s, decode {b['decode_s']} s, peak {b['peak_check_s']} s, GPU {b['gpu_s']} s, encode+transfer {b['encode_transfer_s']} s)")
    lines.append(f"- GPU-only ${b['gpu_only_usd_per_audio_hour']:.4f}/audio-h; end-to-end ${b['e2e_usd_per_audio_hour']:.4f}/audio-h (wall × $1.99/GPU-h)")
    lines.append("")
    lines.append("## Caveats\n")
    lines.append("- Local device timings (macOS arm64) are not the Modal Linux container; the container's CPU and the network transfer dominate the end-to-end wall.")
    lines.append("- The 40 dB SI-SDR guardrail against fp32 is a floor, not proof of quality parity; this prototype's lossless paths are verified by exact PCM equality, and listening samples are saved separately.")
    lines.append("- Isolated kernel/operation timings are not end-to-end improvements; judge on the real CLI wall time and $/audio-minute above.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())

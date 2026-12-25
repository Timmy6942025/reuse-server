"""End-to-end pipeline phase probe (REUS-69).

Measures where the 69 s wall for a 600 s mono 48 kHz file goes:
client-side (app.run, call submit, first event, chunks) and container-side
(imports, model load, warmup, decode, GPU pass, encode).

Run with:
  /Users/Timothy/.capy/work/reuse-test-venv/bin/python experiments/pipeline/probe_modal.py
  ... probe_modal.py --phases-only
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_IN_CONTAINER = Path("/root/pipeline.py").exists()
if _IN_CONTAINER:
    ROOT = Path("/root")
else:
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

import modal_app  # noqa: E402
from modal_app import Enhance, app, image, kernels  # noqa: E402

probe_image = image if _IN_CONTAINER else image.add_local_file(
    ROOT / "modal_app.py", remote_path="/root/modal_app.py")


@app.function(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels})
def probe_phases(audio: bytes, suffix: str, sr: int, window: float, hop: float,
                 amp: str = "bf16", out_fmt: str = "flac"):
    """Container-side phase timestamps for one file (same code path as run_stream)."""
    import tempfile

    t_entry = time.time()
    import numpy as np

    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    t_imports = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=3)
    t_load = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    t_warm = time.time()
    events = []

    def report(stage, **info):
        events.append({"t": time.time(), "stage": stage,
                       "info": {k: v for k, v in info.items()
                                if k in ("sample_rate", "channels", "progress",
                                         "windows_total", "duration")}})

    d = tempfile.mkdtemp(prefix="probe_")
    out_path = os.path.join(d, f"out.{out_fmt}")
    process_audio(enh, audio, suffix, sr, window, hop, True, report, out_fmt,
                  out_path=out_path)
    t_end = time.time()
    size = os.path.getsize(out_path)
    return {"t_entry": t_entry, "t_imports": t_imports, "t_load": t_load,
            "t_warm": t_warm, "t_end": t_end, "events": events, "size": size}


def client_stream(label: str, path: Path, suffix: str, sr: int = 48000,
                  window: float = 30.0, hop: float = 15.0, amp: str = "bf16",
                  out_fmt: str = "flac") -> dict:
    data = path.read_bytes()
    t0 = time.time()
    events = []
    chunks = []
    with app.run():
        t_app = time.time()
        fn = Enhance()
        t_handle = time.time()
        stream = fn.run_stream.remote_gen(
            audio=data, suffix=suffix, sr=sr, window=window, hop=hop,
            silence_skip=True, mono=True, amp=amp, start=0.0, end=0.0,
            out_fmt=out_fmt)
        t_submit = time.time()
        for item in stream:
            t = time.time()
            if isinstance(item, tuple) and item and item[0] == "chunk":
                chunks.append({"t": t, "i": item[1], "total": item[2], "n": len(item[3])})
            else:
                ev = json.loads(item)
                events.append({"t": t, "ev": ev})
        t_end = time.time()
    return {"label": label, "input_bytes": len(data), "t0": t0, "t_app": t_app,
            "t_handle": t_handle, "t_submit": t_submit, "t_end": t_end,
            "events": events, "chunks": chunks}


def main():
    work = Path.home() / ".capy/work/reus-69"
    phases_only = "--phases-only" in sys.argv
    results = []
    if not phases_only:
        tiny = work / "tiny.wav"
        if not tiny.exists():
            import subprocess
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=1", "-ar", "48000", "-ac", "1",
                            str(tiny)], check=True)
        variants = [
            ("tiny_wav", tiny, ".wav"),
            ("sermon600_wav", work / "sermon600.wav", ".wav"),
            ("sermon600_flac", work / "in_L5.flac", ".flac"),
        ]
        for label, path, suffix in variants:
            r = client_stream(label, path, suffix)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ("events", "chunks")}),
                  flush=True)
            print("  events:", [(round(e["t"] - r["t0"], 2), e["ev"].get("stage"),
                                 e["ev"].get("elapsed")) for e in r["events"]], flush=True)
            if r["chunks"]:
                print("  chunks:", [(round(c["t"] - r["t0"], 2), c["i"], c["n"])
                                    for c in r["chunks"]], flush=True)
    data = (work / "sermon600.wav").read_bytes()
    t_call = time.time()
    with app.run():
        res = probe_phases.remote(audio=data, suffix=".wav", sr=48000, window=30.0,
                                  hop=15.0, amp="bf16", out_fmt="flac")
    t_done = time.time()
    print("PHASES", json.dumps({
        "client_call_to_entry": round(res["t_entry"] - t_call, 2),
        "imports_s": round(res["t_imports"] - res["t_entry"], 2),
        "load_s": round(res["t_load"] - res["t_imports"], 2),
        "warm_s": round(res["t_warm"] - res["t_load"], 2),
        "events": [(round(e["t"] - res["t_entry"], 2), e["stage"]) for e in res["events"]],
        "end_s": round(res["t_end"] - res["t_entry"], 2),
        "size": res["size"],
        "client_wall": round(t_done - t_call, 2),
    }), flush=True)
    (work / "probe_results.json").write_text(json.dumps(
        {"streams": results, "phases": res}, indent=1))


if __name__ == "__main__":
    main()

"""Same-container A/B: production process_audio vs streaming candidate (REUS-69).

Measures container-side phases for both paths on the same 600 s FLAC input,
and compares the bf16 outputs against each other and against an fp32 reference
run in the same container (SI-SDR, max abs diff).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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
from modal_app import app, image, kernels  # noqa: E402

ab_image = image if _IN_CONTAINER else (
    image.add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
         .add_local_file(ROOT / "experiments/pipeline/streaming.py",
                         remote_path="/root/streaming.py"))


def _si_sdr(a, r):
    import numpy as np
    a = np.asarray(a, np.float64).ravel()
    r = np.asarray(r, np.float64).ravel()
    al = np.dot(a, r) / max(np.dot(r, r), 1e-12)
    e = a - al * r
    return float(10 * np.log10(max(np.sum((al * r) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12)))


def _decode(path):
    import numpy as np
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
                        "-ac", "1", "-ar", "48000", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32)


@app.function(image=ab_image, gpu="L40S", timeout=1200, volumes={"/kernel": kernels})
def ab_compare(audio: bytes, suffix: str, sr: int, window: float, hop: float):
    import numpy as np

    from pipeline import process_audio
    from server_cuda import CudaEnhancer
    from streaming import process_audio_stream

    t_entry = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t_load = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    t_warm = time.time()
    d = tempfile.mkdtemp(prefix="ab_")
    prod_path = os.path.join(d, "prod.flac")
    stream_path = os.path.join(d, "stream.flac")
    fp32_path = os.path.join(d, "fp32.flac")

    def run_prod(path, amp):
        enh.amp = amp
        events = []
        t0 = time.time()

        def report(stage, **info):
            events.append((round(time.time() - t0, 3), stage))

        process_audio(enh, audio, suffix, sr, window, hop, True, report, "flac",
                      mono=True, out_path=path)
        return {"total": round(time.time() - t0, 3), "events": events}

    prod = run_prod(prod_path, "bf16")
    t0 = time.time()
    stream_events = []
    chunk_times = []

    def sreport(stage, **info):
        stream_events.append((round(time.time() - t0, 3), stage))

    def sink(item):
        chunk_times.append((round(time.time() - t0, 3), len(item[3])))

    res = process_audio_stream(enh, audio, suffix, sr, window, hop, True, sreport,
                               "flac", mono=True, out_path=stream_path,
                               chunk_sink=sink)
    stream = {"total": round(time.time() - t0, 3), "events": stream_events,
              "chunks": len(chunk_times), "first_chunk": chunk_times[0][0] if chunk_times else None,
              "last_chunk": chunk_times[-1][0] if chunk_times else None,
              "restarted": res["restarted"], "size": res["size"]}
    fp32 = run_prod(fp32_path, "none")
    a = _decode(prod_path)
    b = _decode(stream_path)
    c = _decode(fp32_path)
    out = {
        "entry": t_entry, "load_s": round(t_load - t_entry, 2),
        "warm_s": round(t_warm - t_load, 2),
        "prod": prod, "stream": stream, "fp32": fp32,
        "sizes": {"prod": os.path.getsize(prod_path), "stream": os.path.getsize(stream_path),
                  "fp32": os.path.getsize(fp32_path)},
        "si_sdr": {
            "prod_bf16_vs_fp32": round(_si_sdr(a, c), 2),
            "stream_bf16_vs_fp32": round(_si_sdr(b, c), 2),
            "stream_vs_prod": round(_si_sdr(b, a), 2),
        },
        "max_abs": {
            "prod_vs_fp32": float(np.abs(a - c).max()),
            "stream_vs_fp32": float(np.abs(b - c).max()),
            "stream_vs_prod": float(np.abs(b - a).max()),
        },
    }
    return out


def main():
    work = Path.home() / ".capy/work/reus-69"
    data = (work / "in_L5.flac").read_bytes()
    t0 = time.time()
    with app.run():
        res = ab_compare.remote(audio=data, suffix=".flac", sr=48000, window=30.0, hop=15.0)
    res["client_wall"] = round(time.time() - t0, 2)
    print(json.dumps(res, indent=1), flush=True)
    (work / "ab_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

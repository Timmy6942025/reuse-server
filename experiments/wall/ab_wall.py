"""Same-container A/B: production (main 60b5384a) vs wall-overhead candidate.

Compares the old and new process_audio_stream + CudaEnhancer on the same GPU
container: cold-start load time, GPU-pass time, encoder write blocking, output
bytes (sha256) and decoded sample difference.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

import modal_app  # noqa: E402
from modal_app import app, image, kernels  # noqa: E402

probe_image = (
    image
    .add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(ROOT / "reuse_core/chunking.py", remote_path="/root/reuse_core/chunking.py")
    .add_local_file(ROOT / "experiments/wall/old/pipeline.py", remote_path="/root/old_pipeline.py")
    .add_local_file(ROOT / "experiments/wall/old/server_cuda.py", remote_path="/root/old_server_cuda.py")
    .add_local_file(Path(__file__).resolve(), remote_path="/root/ab_wall.py")
)


@app.function(image=probe_image, gpu="L40S", timeout=1800, volumes={"/kernel": kernels}, cpu=2.0)
def ab(cases: list) -> str:
    import hashlib
    import subprocess
    import tempfile

    import numpy as np
    import torch

    import old_pipeline
    import old_server_cuda
    import pipeline
    import server_cuda

    def fresh_load(modname):
        code = (
            "import time, json; t=time.time(); "
            f"import {modname} as m; t1=time.time(); "
            "e=m.CudaEnhancer(weights_dir='/root/weights', amp='bf16', pad_mode=3); t2=time.time(); "
            "import numpy as np, torch; e(np.zeros(48000, np.float32), 48000); torch.cuda.synchronize(); t3=time.time(); "
            "import sys; print(json.dumps({'import_s': round(t1-t,3), 'init_s': round(t2-t1,3), 'warm_s': round(t3-t2,3), "
            "'transformers': len([m for m in sys.modules if m.startswith('transformers')]), "
            "'patched': bool(e.patched_scan), 'fused_ln': e.fused_ln is not None, 'fused_conv': e.fused_conv is not None}))"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else "ERR " + r.stderr[-400:]

    cold = {"old": [], "new": []}
    for modname, key in (("old_server_cuda", "old"), ("server_cuda", "new"),
                         ("server_cuda", "new"), ("old_server_cuda", "old")):
        cold[key].append(fresh_load(modname))

    init_ab = []
    for _ in range(2):
        t0 = time.time()
        e_old = old_server_cuda.CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        t_old = time.time() - t0
        t0 = time.time()
        e_new = server_cuda.CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        t_new = time.time() - t0
        init_ab.append({"old": round(t_old, 3), "new": round(t_new, 3)})
    old_enh, new_enh = e_old, e_new
    old_enh(np.zeros(48000, np.float32), 48000)
    new_enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()

    def timed_stream(mod, enh, audio, suffix, sr, window, hop, mono, out_path):
        calls = []
        writes = []

        class Timed:
            def __call__(self, wav, sr_):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = enh(wav, sr_)
                torch.cuda.synchronize()
                calls.append(time.perf_counter() - t0)
                return out

        events = []
        chunks = []
        t0 = time.time()

        def report(stage, **info):
            events.append({"t": round(time.time() - t0, 3), "stage": stage})

        def sink(item):
            chunks.append((round(time.time() - t0, 3), len(item[3])))

        real_write = mod._StreamEncoder.write

        def timed_write(self, arr):
            t1 = time.perf_counter()
            real_write(self, arr)
            writes.append(time.perf_counter() - t1)

        mod._StreamEncoder.write = timed_write
        try:
            res = mod.process_audio_stream(Timed(), audio, suffix, sr, window, hop, True,
                                           report, "flac", mono=mono, out_path=out_path,
                                           chunk_sink=sink)
        finally:
            mod._StreamEncoder.write = real_write
        total = time.time() - t0
        data = Path(out_path).read_bytes()
        return {
            "total_s": round(total, 3), "gpu_pass_s": res.get("gpu_pass_s"),
            "enh_calls": len(calls), "enh_total_s": round(sum(calls), 3),
            "non_enh_s": round(total - sum(calls), 3),
            "write_total_s": round(sum(writes), 3), "write_calls": len(writes),
            "write_max_s": round(max(writes), 4) if writes else None,
            "chunks": len(chunks),
            "first_chunk_t": chunks[0][0] if chunks else None,
            "last_chunk_t": chunks[-1][0] if chunks else None,
            "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "events": events,
        }

    def decode(path):
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-"],
                           capture_output=True, check=True)
        return np.frombuffer(p.stdout, dtype=np.float32)

    d = tempfile.mkdtemp(prefix="ab_wall_")
    out = {"cold_load": cold, "init_ab": init_ab, "cases": []}
    for label, audio, suffix, mono in cases:
        old_path = f"{d}/{label}_old.flac"
        new_path = f"{d}/{label}_new.flac"
        old_res = timed_stream(old_pipeline, old_enh, audio, suffix, 48000, 0.0, 0.0, mono, old_path)
        new_res = timed_stream(pipeline, new_enh, audio, suffix, 48000, 0.0, 0.0, mono, new_path)
        a, b = decode(old_path), decode(new_path)
        max_abs = float(np.abs(a - b).max()) if len(a) == len(b) else None
        si = None
        if len(a) == len(b):
            den = float(np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2))
            si = 10 * np.log10(max(float(np.sum(a.astype(np.float64) ** 2)), 1e-30) / max(den, 1e-30))
        out["cases"].append({
            "label": label, "mono": mono, "old": old_res, "new": new_res,
            "bytes_identical": old_res["sha256"] == new_res["sha256"],
            "max_abs_diff": max_abs, "si_sdr": si,
        })
    return json.dumps(out, indent=1)


def main():
    cases = []
    for arg in sys.argv[1:]:
        parts = arg.split(":")
        path = Path(parts[0])
        mono = "mono" in parts[1:]
        cases.append((path.stem, path.read_bytes(), path.suffix or ".flac", mono))
    with app.run():
        print(ab.remote(cases))


if __name__ == "__main__":
    main()

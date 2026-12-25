"""Profile the ephemeral production path: container startup + in-container phases.

Adds modal_app.py + this file to the production image (one tiny extra layer on
top of the cached base) so the probe can import the production modules inside
the container. Run with:

  /Users/Timothy/.capy/work/reuse-test-venv/bin/python experiments/wall/probe_phases.py startup
  /Users/Timothy/.capy/work/reuse-test-venv/bin/python experiments/wall/probe_phases.py stream INPUT [--mono]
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
    .add_local_file(Path(__file__).resolve(), remote_path="/root/probe_phases.py")
)


@app.cls(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels},
         cpu=2.0, scaledown_window=10, enable_memory_snapshot=True,
         experimental_options={"enable_gpu_snapshot": "true"}, max_containers=1)
class ProbeEnhance:
    @modal.enter(snap=True)
    def load(self):
        self.t_load_entry = time.time()
        from server_cuda import CudaEnhancer
        self.t_import = time.time()
        self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        self.t_build = time.time()
        import numpy as np
        self.enh(np.zeros(48000, np.float32), 48000)
        self.t_warm = time.time()

    @modal.method()
    def info(self) -> str:
        return json.dumps({
            "t_load_entry": self.t_load_entry, "t_import": self.t_import,
            "t_build": self.t_build, "t_warm": self.t_warm,
            "now": time.time(),
            "import_s": round(self.t_import - self.t_load_entry, 3),
            "build_s": round(self.t_build - self.t_import, 3),
            "warm_s": round(self.t_warm - self.t_build, 3),
        })


@app.function(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels}, cpu=2.0)
def probe_stream(audio: bytes, suffix: str, sr: int, window: float, hop: float,
                 mono: bool, amp: str = "bf16") -> str:
    t_entry = time.time()
    import torch
    t_torch = time.time()
    from server_cuda import CudaEnhancer
    from pipeline import process_audio_stream
    t_imports = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=3)
    t_load = time.time()
    import numpy as np
    enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    t_warm = time.time()

    calls = []

    class Timed:
        def __call__(self, wav, sr_):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = enh(wav, sr_)
            torch.cuda.synchronize()
            calls.append((len(wav) / float(sr_), time.perf_counter() - t0))
            return out

    events = []
    chunks = []
    t0 = time.time()

    def report(stage, **info):
        events.append({"t": round(time.time() - t0, 3), "stage": stage,
                       **{k: v for k, v in info.items()
                          if k in ("windows_total", "windows_done", "progress", "duration")}})

    def sink(item):
        chunks.append((round(time.time() - t0, 3), item[1], len(item[3])))

    res = process_audio_stream(Timed(), audio, suffix, sr, window, hop, True, report,
                               "flac", mono=mono, chunk_sink=sink)
    t_end = time.time()
    return json.dumps({
        "entry": t_entry, "torch_s": round(t_torch - t_entry, 3),
        "imports_s": round(t_imports - t_torch, 3),
        "load_s": round(t_load - t_imports, 3),
        "warm_s": round(t_warm - t_load, 3),
        "enh_calls": len(calls),
        "enh_total_s": round(sum(c[1] for c in calls), 3),
        "enh_per_call": [round(c[1], 4) for c in calls],
        "gpu_pass_s": res.get("gpu_pass_s"),
        "restarted": res.get("restarted"),
        "size": res.get("size"),
        "chunks": len(chunks),
        "first_chunk_t": chunks[0][0] if chunks else None,
        "last_chunk_t": chunks[-1][0] if chunks else None,
        "total_s": round(t_end - t0, 3),
        "events": events,
    })


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "startup"
    with app.run():
        if mode == "startup":
            t0 = time.time()
            h = ProbeEnhance()
            t_handle = time.time()
            info = json.loads(h.info.remote())
            t_end = time.time()
            info.update({"client_handle_s": round(t_handle - t0, 3),
                         "client_call_s": round(t_end - t_handle, 3),
                         "client_total_s": round(t_end - t0, 3)})
            print(json.dumps(info, indent=1))
        elif mode == "stream":
            src = Path(sys.argv[2])
            mono = "--mono" in sys.argv
            data = src.read_bytes()
            t0 = time.time()
            res = json.loads(probe_stream.remote(data, src.suffix or ".wav", 48000,
                                                 0.0, 0.0, mono, "bf16"))
            res["client_wall_s"] = round(time.time() - t0, 3)
            print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

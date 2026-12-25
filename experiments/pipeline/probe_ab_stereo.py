"""Same-container A/B on the 600 s stereo FLAC input (no fp32)."""
from __future__ import annotations

import json
import os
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

import os
CAND = Path("/root") if _IN_CONTAINER else Path(os.environ.get(
    "REUS_CAND_REPO", Path.home() / ".capy/work/reus-69/candidate-wt"))
ab_image = image if _IN_CONTAINER else (
    image.add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
         .add_local_file(CAND / "pipeline.py", remote_path="/root/candidate_pipeline.py"))


@app.function(image=ab_image, gpu="L40S", timeout=1200, volumes={"/kernel": kernels})
def ab_stereo(audio: bytes, suffix: str, sr: int, window: float, hop: float):
    import numpy as np

    from candidate_pipeline import process_audio_stream
    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    t_entry = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t_load = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    t_warm = time.time()
    d = tempfile.mkdtemp(prefix="ab_st_")
    prod_path = os.path.join(d, "prod.flac")
    stream_path = os.path.join(d, "stream.flac")

    def run_prod(path):
        enh.amp = "bf16"
        events = []
        t0 = time.time()

        def report(stage, **info):
            events.append((round(time.time() - t0, 3), stage))

        process_audio(enh, audio, suffix, sr, window, hop, True, report, "flac",
                      mono=False, out_path=path)
        return {"total": round(time.time() - t0, 3), "events": events}

    prod = run_prod(prod_path)
    t0 = time.time()
    stream_events = []
    chunk_times = []

    def sreport(stage, **info):
        stream_events.append((round(time.time() - t0, 3), stage))

    def sink(item):
        chunk_times.append((round(time.time() - t0, 3), len(item[3])))

    res = process_audio_stream(enh, audio, suffix, sr, window, hop, True, sreport,
                               "flac", mono=False, out_path=stream_path,
                               chunk_sink=sink)
    stream = {"total": round(time.time() - t0, 3), "events": stream_events,
              "chunks": len(chunk_times),
              "first_chunk": chunk_times[0][0] if chunk_times else None,
              "last_chunk": chunk_times[-1][0] if chunk_times else None,
              "restarted": res["restarted"], "size": res["size"]}
    return {"entry": t_entry, "load_s": round(t_load - t_entry, 2),
            "warm_s": round(t_warm - t_load, 2), "prod": prod, "stream": stream,
            "sizes": {"prod": os.path.getsize(prod_path),
                      "stream": os.path.getsize(stream_path)}}


def main():
    work = Path.home() / ".capy/work/reus-69"
    data = (work / "stereo_in.flac").read_bytes()
    t0 = time.time()
    with app.run():
        res = ab_stereo.remote(audio=data, suffix=".flac", sr=48000, window=30.0, hop=15.0)
    res["client_wall"] = round(time.time() - t0, 2)
    print(json.dumps(res, indent=1), flush=True)
    (work / "ab_stereo_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

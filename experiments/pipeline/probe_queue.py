"""Probe: upload via Modal Queue overlapping container boot/model load (REUS-69)."""
from __future__ import annotations

import json
import sys
import threading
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

probe_image = image if _IN_CONTAINER else image.add_local_file(
    ROOT / "modal_app.py", remote_path="/root/modal_app.py")

CHUNK = 512 * 1024


@app.function(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels})
def queue_load_test(queue_id: str, n_chunks: int, load_model: bool = True):
    import time as _t

    t_entry = _t.time()
    if load_model:
        import numpy as np

        from server_cuda import CudaEnhancer
        enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        t_load = _t.time()
        enh(np.zeros(48000, np.float32), 48000)
        t_warm = _t.time()
    else:
        t_load = t_warm = t_entry
    q = modal.Queue.from_id(queue_id)
    t_before_get = _t.time()
    got = 0
    first = None
    data = bytearray()
    for _ in range(n_chunks):
        item = q.get(timeout=120)
        if first is None:
            first = _t.time()
        data.extend(item)
        got += 1
    t_last = _t.time()
    return {"t_entry": t_entry, "t_load": t_load, "t_warm": t_warm,
            "t_before_get": t_before_get, "t_first_item": first, "t_last_item": t_last,
            "bytes": len(data), "chunks": got}


def run(label: str, path: Path, load_model: bool = True):
    data = path.read_bytes()
    chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
    t0 = time.time()
    with modal.Queue.ephemeral() as q:
        t_q = time.time()
        put_times = {}

        def upload():
            t_start = time.time()
            put_times["start"] = t_start
            try:
                for i, c in enumerate(chunks):
                    q.put(c)
            except BaseException as e:  # noqa: BLE001
                put_times["error"] = f"{type(e).__name__}: {e}"
            put_times["end"] = time.time()

        th = threading.Thread(target=upload)
        th.start()
        t_call = time.time()
        with app.run():
            t_app = time.time()
            res = queue_load_test.remote(queue_id=q.object_id, n_chunks=len(chunks),
                                         load_model=load_model)
            t_done = time.time()
        th.join()
    t_end = time.time()
    print(json.dumps({
        "label": label, "bytes": len(data), "chunks": len(chunks),
        "queue_create_s": round(t_q - t0, 2),
        "upload_s": round(put_times["end"] - put_times["start"], 2),
        "upload_error": put_times.get("error"),
        "upload_start_after_t0": round(put_times["start"] - t0, 2),
        "upload_end_after_t0": round(put_times["end"] - t0, 2),
        "app_run_s": round(t_app - t_call, 2),
        "call_to_entry": round(res["t_entry"] - t_call, 2),
        "entry_to_load": round(res["t_load"] - res["t_entry"], 2),
        "load_to_warm": round(res["t_warm"] - res["t_load"], 2),
        "warm_to_before_get": round(res["t_before_get"] - res["t_warm"], 2),
        "before_get_to_first_item": round((res["t_first_item"] or res["t_before_get"]) - res["t_before_get"], 2),
        "before_get_to_last_item": round(res["t_last_item"] - res["t_before_get"], 2),
        "call_to_last_item": round(res["t_last_item"] - t_call, 2),
        "total_wall": round(t_end - t0, 2),
    }), flush=True)


def main():
    work = Path.home() / ".capy/work/reus-69"
    run("flac20mb", work / "in_L5.flac", load_model=True)
    run("wav57mb", work / "sermon600.wav", load_model=True)


if __name__ == "__main__":
    main()

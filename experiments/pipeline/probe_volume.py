"""Probe: upload via Modal Volume overlapping container boot/model load (REUS-69)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

_IN_CONTAINER = Path("/root/pipeline.py").exists()
if _IN_CONTAINER:
    ROOT = Path("/root")
else:
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

import modal_app  # noqa: E402
from modal_app import app, image, kernels, results  # noqa: E402

probe_image = image if _IN_CONTAINER else image.add_local_file(
    ROOT / "modal_app.py", remote_path="/root/modal_app.py")


@app.function(image=probe_image, gpu="L40S", timeout=900,
              volumes={"/results": results, "/kernel": kernels})
def volume_load_test(remote_path: str, load_model: bool = True):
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
    t_poll0 = _t.time()
    seen = False
    while _t.time() - t_poll0 < 120:
        try:
            results.reload()
        except Exception:
            pass
        if os.path.exists(remote_path):
            seen = True
            break
        _t.sleep(0.05)
    t_visible = _t.time()
    size = os.path.getsize(remote_path) if seen else 0
    t_read = _t.time()
    try:
        os.unlink(remote_path)
        results.commit()
    except Exception:
        pass
    return {"t_entry": t_entry, "t_load": t_load, "t_warm": t_warm,
            "t_poll0": t_poll0, "t_visible": t_visible, "t_read": t_read,
            "seen": seen, "size": size}


def run(label: str, path: Path, load_model: bool = True):
    data = path.read_bytes()
    remote = f"/uploads/probe-{uuid.uuid4().hex}.bin"
    t0 = time.time()
    upload_times = {}

    def upload():
        t_start = time.time()
        upload_times["start"] = t_start
        try:
            with results.batch_upload() as batch:
                batch.put_file(path, remote)
        except BaseException as e:  # noqa: BLE001
            upload_times["error"] = f"{type(e).__name__}: {e}"
        upload_times["end"] = time.time()

    th = threading.Thread(target=upload)
    th.start()
    t_call = time.time()
    with app.run():
        t_app = time.time()
        res = volume_load_test.remote(remote_path=remote, load_model=load_model)
        t_done = time.time()
    th.join()
    t_end = time.time()
    print(json.dumps({
        "label": label, "bytes": len(data),
        "upload_s": round(upload_times["end"] - upload_times["start"], 2),
        "upload_error": upload_times.get("error"),
        "upload_end_after_t0": round(upload_times["end"] - t0, 2),
        "app_run_s": round(t_app - t_call, 2),
        "call_to_entry": round(res["t_entry"] - t_call, 2),
        "entry_to_load": round(res["t_load"] - res["t_entry"], 2),
        "load_to_warm": round(res["t_warm"] - res["t_load"], 2),
        "warm_to_visible": round(res["t_visible"] - res["t_warm"], 2),
        "call_to_visible": round(res["t_visible"] - t_call, 2),
        "seen": res["seen"], "size": res["size"],
        "total_wall": round(t_end - t0, 2),
    }), flush=True)


def main():
    work = Path.home() / ".capy/work/reus-69"
    run("flac20mb", work / "in_L5.flac", load_model=True)
    run("wav57mb", work / "sermon600.wav", load_model=True)


if __name__ == "__main__":
    main()

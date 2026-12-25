"""Modal probe for the streaming candidate (REUS-69).

Runs the 600 s mono 48 kHz file through the streaming process_audio_stream
candidate and records client-side timestamps of events/chunks, then verifies
the patched output is byte-identical to production's FLAC.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import sys
import tempfile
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

stream_image = image if _IN_CONTAINER else (
    image.add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
         .add_local_file(ROOT / "experiments/pipeline/streaming.py",
                         remote_path="/root/streaming.py"))


@app.function(image=stream_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels})
def stream_file(audio: bytes, suffix: str, sr: int, window: float, hop: float,
                amp: str = "bf16", out_fmt: str = "flac"):
    """Generator: JSON events + ("chunk", index, 0, data) tuples, then done."""
    import numpy as np

    from server_cuda import CudaEnhancer
    from streaming import process_audio_stream

    t_entry = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=3)
    t_load = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    t_warm = time.time()
    q: queue.Queue = queue.Queue()
    box: dict = {}
    t0 = time.time()

    def report(stage, **info):
        q.put(json.dumps({"stage": stage, "elapsed": round(time.time() - t0, 2), **info}))

    def sink(item):
        q.put(item)

    out_path = os.path.join(tempfile.gettempdir(), f"stream_{os.getpid()}.{out_fmt}")

    def work():
        try:
            res = process_audio_stream(enh, audio, suffix, sr, window, hop, True,
                                       report, out_fmt, mono=True, out_path=out_path,
                                       chunk_sink=sink)
            box["res"] = res
        except BaseException as e:  # noqa: BLE001
            box["error"] = f"{type(e).__name__}: {e}"
        finally:
            q.put(None)

    th = threading.Thread(target=work)
    th.start()
    yield json.dumps({"stage": "loaded", "entry": t_entry, "load_s": round(t_load - t_entry, 2),
                      "warm_s": round(t_warm - t_load, 2), "start": t0})
    while True:
        item = q.get()
        if item is None:
            break
        yield item
    th.join()
    res = box.get("res")
    if res is None:
        yield json.dumps({"stage": "error", "message": box.get("error", "no result")})
        return
    try:
        os.unlink(out_path)
    except OSError:
        pass
    yield json.dumps({"stage": "done", "chunks": res["chunks"],
                      "restarted": res["restarted"], "size": res["size"],
                      "header": base64.b64encode(res["header"]).decode(),
                      "elapsed": round(time.time() - t0, 2)})


def run(label: str, path: Path, suffix: str, out_path: Path, prod_path: Path | None = None):
    data = path.read_bytes()
    t0 = time.time()
    events = []
    chunks = []
    header = b""
    chunks_n = 0
    with app.run():
        t_app = time.time()
        stream = stream_file.remote_gen(audio=data, suffix=suffix, sr=48000,
                                        window=30.0, hop=15.0, amp="bf16",
                                        out_fmt="flac")
        t_submit = time.time()
        with open(out_path, "wb") as fh:
            for item in stream:
                t = time.time()
                if isinstance(item, tuple) and item and item[0] == "chunk":
                    _, ci, ct, payload = item
                    fh.write(payload)
                    chunks.append({"t": t, "i": ci, "total": ct, "n": len(payload)})
                else:
                    ev = json.loads(item)
                    events.append({"t": t, "ev": ev})
                    if ev.get("stage") == "done":
                        header = base64.b64decode(ev.get("header") or "")
                        chunks_n = int(ev.get("chunks") or 0)
        t_end = time.time()
    if header:
        with open(out_path, "r+b") as fh:
            fh.write(header)
    same = None
    if prod_path is not None and prod_path.exists():
        a = prod_path.read_bytes()
        b = out_path.read_bytes()
        same = (a == b)
        if not same:
            print(f"  DIFF prod={len(a)} stream={len(b)}", flush=True)
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    print("  first diff at", i, a[i:i+16].hex(), b[i:i+16].hex(), flush=True)
                    break
    summary = {
        "label": label, "input_bytes": len(data), "wall": round(t_end - t0, 2),
        "app_run": round(t_app - t0, 2), "submit_to_first_event": None,
        "first_chunk_after_submit": None, "last_chunk_after_submit": None,
        "chunks": len(chunks), "chunks_n": chunks_n, "identical_to_prod": same,
        "out_bytes": out_path.stat().st_size,
    }
    if events:
        summary["submit_to_first_event"] = round(events[0]["t"] - t_submit, 2)
    if chunks:
        summary["first_chunk_after_submit"] = round(chunks[0]["t"] - t_submit, 2)
        summary["last_chunk_after_submit"] = round(chunks[-1]["t"] - t_submit, 2)
    print(json.dumps(summary), flush=True)
    print("  events:", [(round(e["t"] - t0, 2), e["ev"].get("stage"), e["ev"].get("elapsed"))
                        for e in events[:6]], "...",
          [(round(e["t"] - t0, 2), e["ev"].get("stage"), e["ev"].get("elapsed"))
           for e in events[-3:]], flush=True)
    print("  chunks:", [(round(c["t"] - t0, 2), c["i"], c["n"]) for c in chunks[:4]], "...",
          [(round(c["t"] - t0, 2), c["i"], c["n"]) for c in chunks[-3:]], flush=True)
    return summary


def main():
    work = Path.home() / ".capy/work/reus-69"
    prod = Path.home() / ".capy/work/reus-60/out_600_hop15_bcb68882b.flac"
    results = []
    # 1) streaming output, FLAC input (compressed upload)
    results.append(run("stream_flac_in", work / "in_L5.flac", ".flac",
                       work / "stream_out_flac.flac", prod))
    # 2) streaming output, WAV input
    results.append(run("stream_wav_in", work / "sermon600.wav", ".wav",
                       work / "stream_out_wav.flac", prod))
    (work / "stream_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

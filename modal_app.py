"""Modal GPU app for REUSEmac.

Runs the RE-USE pipeline on server GPUs with NVIDIA's fused mamba_ssm kernel.

    modal run modal_app.py --input in.wav --output out.wav
    modal run modal_app.py --input in.wav --output out.wav --gpu L40S --window 24 --hop 12
    modal run modal_app.py --input in.wav --output out.wav --amp bf16 --sr 0

Defaults: per-channel (stereo stays stereo), bf16 compute (--amp none for
exact fp32, ~10 % slower), 50 %-overlapping Hann windows, and the output
keeps the source rate.

Transport: the *compressed* source audio is shipped to the container (ffmpeg
decodes it there), and the result comes back as FLAC (transcoded locally to the
requested output format). This keeps payloads far below Modal's ~100 MB
function-argument limit for raw float32 audio. The enhancer is loaded once per
container via @modal.enter (scale-to-zero friendly: scaledown_window=10).

The first run builds the image (~10 min, cached afterwards).
"""

import json
import os
import shutil
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent

from pipeline import OUTPUT_FORMATS, process_audio

app = modal.App("reuse-server")

AMP_CHOICES = ("none", "bf16", "fp16")

# live job telemetry (Dict) + result audio (Volume), shared by web and GPU functions
jobs = modal.Dict.from_name("reuse-jobs", create_if_missing=True)
results = modal.Volume.from_name("reuse-results", create_if_missing=True)


def _local_weights() -> Path:
    """Weights to ship in the image: the repo's weights/ if present, else a
    user cache - an installed wheel cannot write into site-packages.
    No-op inside the container (the image already ships them)."""
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    from huggingface_hub import hf_hub_download
    cache.mkdir(parents=True, exist_ok=True)
    for f in ("model.safetensors", "config.json"):
        shutil.copy(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", f), cache / f)
    return cache


_WEIGHTS = _local_weights()

CUDA_VERSION = "12.4.1"
TORCH_VERSION = "2.5.1"

_base_image = (
    # slim base: prebuilt wheels need no nvcc; torch bundles the CUDA runtime
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools")
    # Prebuilt wheels (pip-installed torch -> cxx11abiFALSE). Compiling from
    # source in the image failed repeatedly; these match cu124/torch2.5/cp311.
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
)

# local files go last (Modal's build-cache rule); optional ones only if present,
# so an installed wheel (which ships only the Python modules) still works
image = (
    _base_image
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reusemac")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
)
if (ROOT / "experiments/triton_scan/triton_scan.py").is_file():
    image = image.add_local_file(ROOT / "experiments/triton_scan/triton_scan.py", remote_path="/root/triton_scan.py")
if (ROOT / "web/index.html").is_file():
    image = image.add_local_file(ROOT / "web/index.html", remote_path="/root/web/index.html")



CHUNK = 8 * 1048576  # result chunk: bounded client memory, no single huge return value
STALL_S = 15.0  # heartbeat when a container has produced no event for this long


def _chunks(data: bytes):
    """Split a result into (index, total, chunk) so the client can write as it goes."""
    total = max(1, -(-len(data) // CHUNK))
    for i in range(total):
        yield i, total, data[i * CHUNK:(i + 1) * CHUNK]


def _file_chunks(path: str):
    """(index, total, chunk) tuples read back from an encoded file, same tuple shape.

    Streaming from disk instead of from a bytes object keeps container RAM
    bounded by the read buffer, not by the size of the result.
    """
    total = max(1, -(-os.path.getsize(path) // CHUNK))
    with open(path, "rb") as fh:
        for i in range(total):
            yield i, total, fh.read(CHUNK)


def _error_event(name, index, total, box, t0):
    """The JSON error event for a file whose worker raised (or encoded nothing)."""
    import time
    return json.dumps({"stage": "error", "file": name, "index": index, "files": total,
                       "type": box.get("type", "Error"),
                       "elapsed": round(time.time() - t0, 1),
                       "message": str(box.get("error") or "encode failed")[:500]})


def _drain(q, th, cancel, heartbeat=None, stall_s: float = STALL_S):
    """Yield a worker's queued items until it signals done, then join it.

    A quiet worker yields `heartbeat(quiet_s)` events instead of letting the
    batch look hung until the container's own timeout, and a client disconnect
    (GeneratorExit) sets `cancel` so the worker stops at its next window.
    """
    import queue
    import time

    last = time.time()
    try:
        while True:
            try:
                item = q.get(timeout=stall_s)
            except queue.Empty:
                if heartbeat is not None:
                    yield heartbeat(round(time.time() - last, 1))
                continue
            last = time.time()
            if item is None:
                return
            yield item
    finally:
        # disconnect or normal end: the worker must never outlive this request
        # on the shared enhancer
        if th.is_alive():
            cancel.set()
        th.join()


def _batch_events(enh_factory, items: list, sr: int, window: float, hop: float,
                  silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                  start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                  index_offset: int = 0, files_total: int = 0, process=None,
                  workdir: str | None = None, stall_s: float = STALL_S):
    """One batch's event stream: JSON progress events, then chunk tuples.

    `items` is a list of (name, suffix, audio bytes); it is emptied as it is
    consumed so a group's input payload does not stay resident for the whole
    call. Each file is enhanced on the shared enhancer and its result streamed
    back from disk as ("chunk", name, index, total, data). Errors are per file:
    one bad file never ends the batch, and a non-`Exception` failure in the
    worker still arrives as an error event rather than a broken stream.
    """
    import queue
    import shutil
    import tempfile
    import threading
    import time

    process = process or process_audio
    total = files_total or len(items)
    t0 = time.time()
    own_dir = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="reusemac_batch_")
    try:
        for i in range(len(items)):
            if items[i] is None:
                continue
            name, suffix, audio = items[i]
            index = i + index_offset
            file_t0 = time.time()
            ext = out_fmt if out_fmt in OUTPUT_FORMATS else "bin"
            out_path = os.path.join(workdir, f"file_{i}.{ext}")
            q: queue.Queue = queue.Queue()
            box: dict = {}
            cancel = threading.Event()

            def report(stage: str, _q=q, _name=name, _index=index, **info):
                if cancel.is_set():
                    raise RuntimeError("cancelled")  # client is gone: stop burning GPU
                _q.put(json.dumps({"stage": stage, "file": _name, "index": _index,
                                   "files": total, "elapsed": round(time.time() - t0, 1),
                                   **info}))

            def work(_audio=audio, _q=q, _box=box, _report=report):
                try:
                    _box["path"] = process(enh_factory(amp), _audio, suffix, sr, window, hop,
                                           silence_skip, _report, out_fmt, mono=mono,
                                           start=start, end=end, out_path=out_path,
                                           cancel=cancel)
                except BaseException as e:  # noqa: BLE001 - must become an event, not a crash
                    _box["error"] = f"{type(e).__name__}: {e}"
                    _box["type"] = type(e).__name__
                finally:
                    _q.put(None)

            th = threading.Thread(target=work)
            th.start()
            yield from _drain(q, th, cancel, heartbeat=lambda quiet, _n=name, _i=index,
                              _files=total: json.dumps({"stage": "waiting", "file": _n,
                                                        "index": _i, "files": _files,
                                                        "quiet_s": quiet}), stall_s=stall_s)
            items[i] = None  # this file's bytes are not needed again
            path = box.get("path")
            size = os.path.getsize(path) if path and os.path.exists(path) else 0
            if "error" in box or not size:
                if "error" not in box:
                    box = {"error": "encoder returned no output", "type": "EncodeError"}
                yield _error_event(name, index, total, box, t0)
                continue
            yield json.dumps({"stage": "done", "file": name, "index": index, "files": total,
                              "size": size, "format": out_fmt,
                              "elapsed": round(time.time() - t0, 1),
                              "gpu_s": round(time.time() - file_t0, 1)})
            yield from (("chunk", name, ci, ctotal, chunk)
                        for ci, ctotal, chunk in _file_chunks(path))
            try:
                os.unlink(path)  # one file's result on disk at a time
            except OSError:
                pass
    finally:
        if own_dir:
            shutil.rmtree(workdir, ignore_errors=True)


def _gc(max_age_h: float = 24 * 7) -> None:
    """Best-effort expiry: finished jobs and result files older than max_age_h."""
    import time

    cutoff = time.time() - max_age_h * 3600
    n_jobs = n_files = 0
    try:
        for k, v in list(jobs.items()):
            if (v or {}).get("updated_at", 0) < cutoff:
                jobs.pop(k, None)
                n_jobs += 1
    except Exception:
        pass
    try:
        results.reload()
        for f in Path("/results").iterdir():
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
                    n_files += 1
            except OSError:
                pass
        if n_files:
            results.commit()
    except Exception:
        pass
    if n_jobs or n_files:
        print(f"[gc] removed {n_jobs} jobs, {n_files} result files", flush=True)


@app.cls(image=image, gpu="L40S", timeout=4 * 3600, startup_timeout=900, volumes={"/results": results},
         cpu=2.0, scaledown_window=10, enable_memory_snapshot=True,
         experimental_options={"enable_gpu_snapshot": "true"},  # alpha: captures CUDA state (modal stringifies values)
         max_containers=1)  # caps each GPU config; the web endpoint is the only door
class Enhance:
    """One enhancer per warm container; weights load once in @modal.enter.

    The model is built on the GPU inside snap=True, so the snapshot captures
    imports, weight loading and the CUDA context. One enhancer serves all
    precisions: `amp` only changes __call__.
    """

    @modal.enter(snap=True)
    def load(self):
        from server_cuda import CudaEnhancer
        self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=1)
        # pad_mode 1: exact padding of the freq scan to the kernel's chunk bucket.
        # Measured: 2.31 s vs 2.40 s per 30 s window (median of 3 interleaved
        # runs - a first single-run probe said -33 %, which was warmup noise);
        # padding the time scan too added nothing (2.35 s). The padding is exact
        # in the math (a causal scan; the backward direction sees the zeros
        # first); the fp reassociation is inaudible (PESQ 4.64 vs unpadded).
        # warm up so the snapshot captures the CUDA context and compiled kernels
        import numpy as np
        self.enh(np.zeros(48000, np.float32), 48000)

    def _enh(self, amp: str):
        # one input per container by default (no @modal.concurrent), so setting
        # the precision on the shared enhancer is safe
        self.enh.amp = amp if amp in AMP_CHOICES else "none"
        return self.enh

    @modal.method()
    def run_sync(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                 silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                 start: float = 0.0, end: float = 0.0, out_fmt: str = "flac") -> bytes:
        """Blocking variant for the CLI entrypoint."""
        return process_audio(self._enh(amp), audio, suffix, sr, window, hop,
                             silence_skip, mono=mono, start=start, end=end, out_fmt=out_fmt)

    @modal.method()
    def run_batch(self, items: list, sr: int, window: float, hop: float,
                  silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                  start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                  index_offset: int = 0, files_total: int = 0):
        """Process many files in one container, streaming results back.

        `items` is a list of (name, suffix, audio bytes). Yields JSON progress
        events tagged with the file name and index, an additive
        {"stage": "done", ...} event per finished file, then that file's
        ("chunk", name, index, total, data) tuples. `index_offset` and
        `files_total` let a shard report its place in a larger batch; the
        defaults reproduce the unsharded behaviour. Model load, CUDA init and
        kernel JIT are paid once for the whole batch instead of once per file.
        """
        yield from _batch_events(self._enh, items, sr, window, hop,
                                 silence_skip=silence_skip, mono=mono, amp=amp,
                                 start=start, end=end, out_fmt=out_fmt,
                                 index_offset=index_offset, files_total=files_total)

    @modal.method()
    def run_stream(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                   silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                   start: float = 0.0, end: float = 0.0, out_fmt: str = "flac"):
        """Yield JSON progress events, then the encoded file chunk by chunk as
        ("chunk", index, total, bytes) - bounded memory on both ends, since the
        result is written to disk in the container and streamed back from it."""
        import queue
        import shutil
        import tempfile
        import threading
        import time

        workdir = tempfile.mkdtemp(prefix="reusemac_stream_")
        ext = out_fmt if out_fmt in OUTPUT_FORMATS else "bin"
        out_path = os.path.join(workdir, f"out.{ext}")
        q: queue.Queue = queue.Queue()
        box: dict = {}
        cancel = threading.Event()
        t0 = time.time()

        def report(stage: str, **info):
            if cancel.is_set():
                raise RuntimeError("cancelled")  # client is gone: stop burning GPU
            q.put(json.dumps({"stage": stage, "elapsed": round(time.time() - t0, 1), **info}))

        def work():
            try:
                process_audio(self._enh(amp), audio, suffix, sr, window, hop,
                              silence_skip, report, out_fmt, mono=mono,
                              start=start, end=end, out_path=out_path, cancel=cancel)
                box["path"] = out_path
            except BaseException as e:  # noqa: BLE001 - must become an event, not a crash
                box["error"] = f"{type(e).__name__}: {e}"
                box["type"] = type(e).__name__
            finally:
                q.put(None)

        th = threading.Thread(target=work)
        th.start()
        try:
            yield from _drain(q, th, cancel, heartbeat=lambda quiet: json.dumps(
                {"stage": "waiting", "quiet_s": quiet, "elapsed": round(time.time() - t0, 1)}))
            path = box.get("path")
            size = os.path.getsize(path) if path and os.path.exists(path) else 0
            if "error" in box or not size:
                if "error" not in box:
                    box = {"error": "encoder returned no output", "type": "EncodeError"}
                yield _error_event("", 0, 1, box, t0)
                return
            for i, total, chunk in _file_chunks(path):
                yield ("chunk", i, total, chunk)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @modal.method()
    def run(self, job_id: str, audio: bytes, suffix: str, sr: int, window: float, hop: float,
            silence_skip: bool = True, out_fmt: str = "flac", mono: bool = False,
            amp: str = "bf16", start: float = 0.0, end: float = 0.0) -> None:
        import time

        import torch
        t0 = time.time()
        dev_name = torch.cuda.get_device_name(0)
        gpu_name = "H100" if "H100" in dev_name else "L40S" if "L40S" in dev_name else dev_name
        base = {"gpu": gpu_name, "deadline": round(time.time() + 4 * 3600)}

        def report(stage: str, **info):
            for k in ("window", "hop", "duration", "sample_rate", "channels"):
                if k in info:
                    meta[k] = info[k]
            try:
                cancel = jobs.get("cancel:" + job_id)
            except Exception:
                cancel = None
            if cancel:  # the console asked to stop this job (POST /jobs/{id}/cancel)
                try:
                    jobs.pop("cancel:" + job_id, None)
                except Exception:
                    pass
                raise RuntimeError("cancelled by the client")
            try:
                jobs[job_id] = {"stage": stage, "elapsed": round(time.time() - t0, 1),
                                **base, **meta, **info, "updated_at": round(time.time())}
            except Exception:
                pass  # telemetry is best effort; never abort the enhancement

        meta: dict = {}
        ext = out_fmt if out_fmt in OUTPUT_FORMATS else "flac"
        target = f"/results/{job_id}.{ext}"
        _gc()
        report("queued")
        try:
            # encode straight into the results volume: a long file never has to
            # exist as one bytes object in container RAM
            process_audio(self._enh(amp), audio, suffix, sr, window, hop,
                          silence_skip, report, ext, mono=mono, start=start, end=end,
                          out_path=target)
            for attempt in range(3):
                try:
                    results.commit()
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1)
                    results.reload()  # another container committed first
            report("done", size=os.path.getsize(target), fmt=ext)
        except Exception as e:  # surface real errors to the UI
            try:
                os.unlink(target)  # never leave a half-written result behind
            except OSError:
                pass
            jobs[job_id] = {"stage": "error", "elapsed": round(time.time() - t0, 1),
                            "message": f"{type(e).__name__}: {e}"[:500], **base,
                            "updated_at": round(time.time())}
            raise


def _web_api():
    """The console's HTTP API, kept separate so it can be tested without Modal."""
    import time
    import uuid

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse

    api = FastAPI(title="RE-USE")

    @api.get("/")
    def index():
        if not Path("/root/web/index.html").is_file():
            raise HTTPException(404, "web console not shipped in this install - use the CLI")
        return FileResponse("/root/web/index.html")

    @api.post("/enhance")
    async def enhance(request: Request, sr: int = 48000, window: float = 0.0,
                      hop: float = 0.0, filename: str = "input.wav", fmt: str = "flac",
                      gpu: str = "L40S", mono: bool = False, amp: str = "bf16",
                      start: float = 0.0, end: float = 0.0):
        """Queue a job (raw audio bytes as the body); progress via /jobs/{id}."""
        limit = 512 * 1048576
        cl = request.headers.get("content-length")
        try:
            declared = int(cl) if cl else None
        except ValueError:
            raise HTTPException(400, "bad Content-Length") from None
        if declared is not None and declared > limit:
            raise HTTPException(413, "audio too large (512 MB max)")
        chunks, total = [], 0
        async for chunk in request.stream():  # chunked uploads are capped too
            total += len(chunk)
            if total > limit:
                raise HTTPException(413, "audio too large (512 MB max)")
            chunks.append(chunk)
        data = b"".join(chunks)
        suffix = Path(filename).suffix.lower() or ".wav"
        gpu = gpu if gpu in ("L40S", "H100") else "L40S"
        amp = amp if amp in AMP_CHOICES else "none"
        job_id = uuid.uuid4().hex[:16]
        # the deadline lets /jobs/{id} mark a job dead if its container vanishes
        jobs[job_id] = {"stage": "submitted", "elapsed": 0.0, "gpu": gpu,
                        "deadline": round(time.time() + 4 * 3600 + 900),
                        "updated_at": round(time.time())}
        try:
            Enhance.with_options(gpu=gpu)().run.spawn(
                job_id=job_id, audio=data, suffix=suffix, sr=sr, window=window, hop=hop,
                silence_skip=True, out_fmt=fmt if fmt in OUTPUT_FORMATS else "flac",
                mono=mono, amp=amp, start=start, end=end)
        except Exception as e:
            jobs[job_id] = {"stage": "error", "message": f"{type(e).__name__}: {e}"[:300],
                            "gpu": gpu, "updated_at": round(time.time())}
            raise
        return {"job": job_id, "gpu": gpu}

    @api.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        """Ask a running job to stop: run() checks this flag between stages."""
        st = jobs.get(job_id)
        if not st or st.get("stage") in ("done", "error"):
            return {"cancelled": False}
        jobs["cancel:" + job_id] = {"updated_at": round(time.time())}
        return {"cancelled": True}

    @api.get("/jobs/{job_id}")
    def job(job_id: str):
        st = jobs.get(job_id)
        if not st:
            return {"stage": "unknown"}
        if st.get("stage") not in ("done", "error") and \
                time.time() > float(st.get("deadline") or "inf"):
            # the container died without reporting: say so instead of "running" forever
            st = {**st, "stage": "error",
                  "message": "job expired - its container stopped without reporting (see the Modal app logs)"}
            jobs[job_id] = {**st, "updated_at": round(time.time())}
        return st

    @api.get("/jobs/{job_id}/result")
    def result(job_id: str):
        st = jobs.get(job_id)
        if not st:
            raise HTTPException(404, "unknown job")
        if st.get("stage") != "done":
            raise HTTPException(409, "job not finished")
        results.reload()
        ext = st.get("fmt", "flac")
        path = f"/results/{job_id}.{ext}"
        if not Path(path).exists():
            raise HTTPException(404, "result missing")
        media = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
                 "mp4": "video/mp4"}.get(ext, "audio/flac")
        return FileResponse(path, media_type=media, filename=f"enhanced-{job_id}.{ext}")

    return api


@app.function(image=image, timeout=600, volumes={"/results": results})
@modal.asgi_app()
def web():
    return _web_api()


@app.function(image=image, gpu="L40S", timeout=900)
def probe_triton() -> None:
    """Triton channel-blocked scan vs reference loop at the real shapes."""
    import sys
    import time

    import torch

    sys.path.insert(0, "/root")
    import triton_scan as ts

    torch.manual_seed(0)
    for (B, L, D, N) in [(2, 100, 256, 16), (481, 1500, 256, 16), (1500, 481, 256, 16)]:
        a = torch.rand(B, L, D, N, device="cuda", dtype=torch.float16) * 0.9 + 0.05
        b = torch.randn(B, L, D, N, device="cuda", dtype=torch.float16)
        C = torch.randn(B, L, N, device="cuda")
        err = float("nan")
        if B * L <= 100_000:
            ref = ts.loop_scan(a, b, C)
            out = ts.triton_scan(a, b, C)
            err = (out - ref).abs().max().item()
            del ref, out
        for _ in range(3):
            ts.triton_scan(a, b, C)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            ts.triton_scan(a, b, C)
        torch.cuda.synchronize()
        tt = (time.time() - t0) / 10 * 1000
        print(f"B={B} L={L} D={D}: triton {tt:.2f} ms  err vs loop {err:.2e}", flush=True)
        del a, b, C
        torch.cuda.empty_cache()


@app.function(image=image, gpu="L40S", timeout=900)
def probe_pad(repeats: int = 3) -> None:
    """Does exact padding to the kernel's chunk buckets help? 30 s window.

    Modes are interleaved and repeated: one run per mode is not evidence,
    since clocks and thermals drift by tens of percent between runs.
    """
    import statistics
    import time

    import numpy as np
    import torch

    from server_cuda import CudaEnhancer

    wav = (np.random.randn(48000 * 30) * 0.1).astype(np.float32)
    enhs = {m: CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=m) for m in (0, 1, 2)}
    for e in enhs.values():
        e(wav[:48000], 48000)
    torch.cuda.synchronize()
    times: dict[int, list[float]] = {m: [] for m in enhs}
    for _ in range(repeats):
        for m, e in enhs.items():
            torch.cuda.synchronize()
            t0 = time.time()
            e(wav, 48000)
            torch.cuda.synchronize()
            times[m].append(time.time() - t0)
    for m, ts in times.items():
        print(f"pad_mode={m}: median {statistics.median(ts):.2f}s  runs {[round(t, 2) for t in ts]}",
              flush=True)


@app.local_entrypoint()
def parity(input: str = ""):
    """Feed verify_parity: a 5 s 16 kHz chunk (from `input`, or synthetic)."""
    import numpy as np
    if input:
        import subprocess
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", input, "-t", "5",
                              "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype=np.float32)[:80000]
    else:
        x = (np.random.randn(80000) * 0.05).astype(np.float32)
    verify_parity.remote(x.tobytes(), 16000)


@app.local_entrypoint()
def main(
    input: str,
    output: str,
    sr: int = 48000,
    window: float = 0.0,
    hop: float = 0.0,
    gpu: str = "L40S",
    silence_skip: bool = True,
    mono: bool = False,
    amp: str = "bf16",
    start: float = 0.0,
    end: float = 0.0,
    quiet: bool = False,
):
    import subprocess
    import tempfile
    import time

    t0 = time.time()
    src, dst = Path(input), Path(output)
    if not src.is_file():
        raise SystemExit(f"error: {src} not found")
    if not dst.parent.is_dir():
        raise SystemExit(f"error: output directory {dst.parent} does not exist")
    if gpu not in ("L40S", "H100"):
        raise SystemExit(f"error: unknown GPU {gpu!r} (L40S or H100)")
    if amp not in AMP_CHOICES:
        raise SystemExit(f"error: unknown amp {amp!r} ({', '.join(AMP_CHOICES)})")
    data = src.read_bytes()
    fn = Enhance.with_options(gpu=gpu)() if gpu != "L40S" else Enhance()
    flac = fn.run_sync.remote(audio=data, suffix=src.suffix.lower() or ".wav",
                             sr=sr, window=window, hop=hop,
                             silence_skip=silence_skip, mono=mono, amp=amp,
                             start=start, end=end)
    with tempfile.TemporaryDirectory(prefix="reusemac_local_") as d:
        tmp = Path(d) / "enhanced.flac"
        tmp.write_bytes(flac)
        try:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), str(dst)], check=True)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"error: ffmpeg could not write {dst}: {e}") from None
    dt = time.time() - t0
    if not quiet:
        print(f"done in {dt:.1f}s on {gpu} -> {output}")


@app.function(image=image, gpu="L40S", timeout=900)
def verify_parity(raw: bytes, sr: int = 16000) -> None:
    """Fast fused mamba_ssm kernel vs its official reference scan.

    Same weights, same GPU, same input: the module's fast path (what we ship)
    against `use_fast_path=False` (selective_scan_ref, the ground-truth math).
    Prints SI-SDR for the magnitude output and the waveform.
    """
    import numpy as np
    import torch

    from reusemac.stft import mag_phase_istft_np, mag_phase_stft, mag_phase_stft_np
    from server_cuda import CudaEnhancer

    x = np.frombuffer(raw, dtype=np.float32)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="none")

    def run(fast: bool):
        for blk in enh.model.TSMamba:
            for mb in (blk.time_mamba, blk.freq_mamba):
                mb.forward_blocks.use_fast_path = fast
                mb.backward_blocks.use_fast_path = fast
        with torch.no_grad():
            t = torch.tensor(x[None, :], device="cuda")
            mag, pha = mag_phase_stft(t, sr)
            amp, ph, _ = enh.model(mag, pha)
        return amp[0].float().cpu().numpy(), ph[0].float().cpu().numpy()

    amp_r, ph_r = run(False)   # reference scan
    amp_f, ph_f = run(True)    # fused kernel (shipped path)

    def si_sdr(a, r):
        a, r = np.asarray(a, np.float64).ravel(), np.asarray(r, np.float64).ravel()
        al = np.dot(a, r) / max(np.dot(r, r), 1e-12)
        e = a - al * r
        return 10 * np.log10(max(np.sum((al * r) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12))

    print(f"magnitude SI-SDR (fast vs reference): {si_sdr(amp_f, amp_r):.2f} dB", flush=True)
    w_f = mag_phase_istft_np(amp_f, ph_f, sr, length=len(x))
    w_r = mag_phase_istft_np(amp_r, ph_r, sr, length=len(x))
    print(f"waveform SI-SDR (fast vs reference): {si_sdr(w_f, w_r):.2f} dB", flush=True)


@app.function(image=image, gpu="L40S", timeout=900)
def probe_stages() -> None:
    """Where does one 30 s @ 48 kHz window spend its time?"""
    import time

    import numpy as np
    import torch

    from server_cuda import CudaEnhancer
    from reusemac.stft import mag_phase_istft, mag_phase_stft

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16")
    m = enh.model
    t = torch.randn(1, 48000 * 30, device="cuda") * 0.1

    def sync():
        torch.cuda.synchronize()

    def tm(fn, n=3):
        r = fn()
        sync()
        t0 = time.time()
        for _ in range(n):
            r = fn()
        sync()
        return (time.time() - t0) / n

    from contextlib import nullcontext
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.no_grad(), ac():
        t_stft = tm(lambda: mag_phase_stft(t, 48000))
        mag, pha = mag_phase_stft(t, 48000)
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda")], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device="cuda")], dim=-2)
        t_enc = tm(lambda: m.dense_encoder(x))
        xe = m.dense_encoder(x)
        t_blk1 = tm(lambda: m.TSMamba[0](xe))
        t_blocks = tm(lambda: [blk(xe) for blk in m.TSMamba], n=1)
        def dec():
            mo = m.mask_decoder(xe).squeeze(1)[:, :T, :F].permute(0, 2, 1)
            po = m.phase_decoder(xe).squeeze(1)[:, :T, :F].permute(0, 2, 1)
            return mo, po

        t_dec = tm(dec)
        amp, ph = dec()
    with torch.no_grad():
        t_istft = tm(lambda: mag_phase_istft(amp.float(), ph.float(), 48000, length=t.shape[1]))
    with torch.no_grad():
        t_e2e = tm(lambda: enh((np.random.randn(48000 * 30) * 0.1).astype(np.float32), 48000), n=2)
    with torch.no_grad(), ac():
        blk = m.TSMamba[0]
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        t_time = tm(lambda: blk.time_mamba(xt))
        xf = xe.permute(0, 2, 1, 3).reshape(b * tt, ff, c)
        t_freq = tm(lambda: blk.freq_mamba(xf))
    print(f"end-to-end 30 s window: {t_e2e:.2f} s", flush=True)
    total = t_stft + t_enc + t_blocks + t_dec + t_istft
    print(f"stft(cpu->gpu) {t_stft*1000:7.0f} ms", flush=True)
    print(f"encoder       {t_enc*1000:7.0f} ms", flush=True)
    print(f"30 blocks     {t_blocks*1000:7.0f} ms  (one block {t_blk1*1000:.0f} ms; "
          f"time_mamba {t_time*1000:.0f} ms, freq_mamba {t_freq*1000:.0f} ms)", flush=True)
    print(f"decoders      {t_dec*1000:7.0f} ms", flush=True)
    print(f"istft(gpu->cpu){t_istft*1000:7.0f} ms", flush=True)
    print(f"total         {total*1000:7.0f} ms", flush=True)

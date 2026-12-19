"""Modal GPU app for REUSEmac.

Runs the RE-USE pipeline on server GPUs with NVIDIA's fused mamba_ssm kernel.

    modal run modal_app.py --input in.wav --output out.wav
    modal run modal_app.py --input in.wav --output out.wav --gpu L40S --window 30 --hop 22.5

Transport: the *compressed* source audio is shipped to the container (ffmpeg
decodes it there), and the result comes back as FLAC (transcoded locally to the
requested output format). This keeps payloads far below Modal's ~100 MB
function-argument limit for raw float32 audio. The enhancer is loaded once per
container via @modal.enter (scale-to-zero friendly: scaledown_window=10).

The first run builds the image (~10 min, cached afterwards).
"""

import os
import shutil
from pathlib import Path

import modal

app = modal.App("reuse-server")

# live job telemetry (Dict) + result audio (Volume), shared by web and GPU functions
jobs = modal.Dict.from_name("reuse-jobs", create_if_missing=True)
results = modal.Volume.from_name("reuse-results", create_if_missing=True)


def _ensure_weights() -> None:
    """Weights are gitignored; fetch them from HF so a fresh clone works with
    any Modal account. No-op inside the container (the image ships them)."""
    wd = Path("weights")  # container cwd is /root, where the image ships them
    if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
        return
    from huggingface_hub import hf_hub_download
    wd.mkdir(parents=True, exist_ok=True)
    for f in ("model.safetensors", "config.json"):
        shutil.copy(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", f), wd / f)


_ensure_weights()

CUDA_VERSION = "12.4.1"
TORCH_VERSION = "2.5.1"

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "soundfile", "scipy", "einops", "ninja", "packaging", "wheel", "setuptools")
    # Prebuilt wheels (pip-installed torch -> cxx11abiFALSE). Compiling from
    # source in the image failed repeatedly; these match cu124/torch2.5/cp311.
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .add_local_python_source("reusemac")
    .add_local_file("server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file("experiments/triton_scan/triton_scan.py", remote_path="/root/triton_scan.py")
    .add_local_file("web/index.html", remote_path="/root/web/index.html")
    .add_local_file("weights/model.safetensors", remote_path="/root/weights/model.safetensors")
    .add_local_file("weights/config.json", remote_path="/root/weights/config.json")
)


def _auto_window(duration_s: float) -> tuple[float, float]:
    """Best window for a file: the largest the GPU handles safely (30 s at
    48 kHz on L40S), but never more than the file needs - so short clips run as
    one exact pass and long files get maximal context per pass."""
    w = min(max(6.0, float(duration_s)), 30.0)
    return w, w / 2


def _process_audio(enh, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                   silence_skip: bool, report=None, out_fmt: str = "flac") -> bytes:
    """Compressed audio in, enhanced FLAC out (shared by the CLI and web paths).

    window <= 0 selects automatically. `report(stage, **info)` receives real
    progress events (used by the web job telemetry)."""
    import tempfile

    import numpy as np

    from reusemac.audio import decode_to_raw, encode_from_raw
    from reusemac.chunking import plan_windows, run_ola_engine

    d = tempfile.mkdtemp(prefix="reusemac_")
    try:
        src = os.path.join(d, "input" + suffix)
        Path(src).write_bytes(audio)
        if report:
            report("decoding")
        raw = os.path.join(d, "in.raw")
        _, env, n = decode_to_raw(src, raw, sr, channels=1)
        if window <= 0:
            window, hop = _auto_window(n / sr)
        f = int(0.1 * sr)
        m = n // f
        if not len(env) and m:
            x = np.memmap(raw, dtype=np.float32, mode="r")
            env = np.sqrt((np.asarray(x[: m * f]).reshape(m, f) ** 2).mean(axis=1))
        windows = plan_windows(env, sr, n, window_s=window, hop_s=hop,
                               silence_dbfs=-55.0 if silence_skip else -200.0)
        if report:
            report("enhancing", windows_total=len(windows), windows_done=0,
                   window=window, hop=hop, duration=round(n / sr, 1))
        out = np.empty(n, dtype=np.float32)
        total = max(len(windows), 1)
        step = max(1, total // 20)  # ~20 telemetry updates per job

        def progress(frac):
            done = int(round(frac * total))
            if report and (done % step == 0 or done == total):
                report("enhancing", windows_total=total, windows_done=done,
                       window=window, hop=hop, duration=round(n / sr, 1),
                       processed=round(frac * n / sr, 1))

        run_ola_engine(np.memmap(raw, dtype=np.float32, mode="r"), out, sr, windows, enh,
                       progress=progress)
        if report:
            report("encoding")
        raw_out = os.path.join(d, "out.raw")
        out.tofile(raw_out)
        ext = "wav" if out_fmt == "wav" else "flac"
        dst = os.path.join(d, f"out.{ext}")
        encode_from_raw(raw_out, dst, sample_rate=sr, channels=1)
        return Path(dst).read_bytes()
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


@app.cls(image=image, gpu="L40S", timeout=1800, volumes={"/results": results})
class Enhance:
    """One enhancer per warm container; weights load once in @modal.enter."""

    @modal.enter()
    def load(self):
        from server_cuda import CudaEnhancer
        self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16")

    @modal.method()
    def run_sync(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                 silence_skip: bool = True) -> bytes:
        """Blocking variant for the CLI entrypoint."""
        return _process_audio(self.enh, audio, suffix, sr, window, hop, silence_skip)

    @modal.method()
    def run(self, job_id: str, audio: bytes, suffix: str, sr: int, window: float, hop: float,
            silence_skip: bool = True, out_fmt: str = "flac") -> None:
        import time

        import torch
        t0 = time.time()
        dev_name = torch.cuda.get_device_name(0)
        gpu_name = "H100" if "H100" in dev_name else "L40S" if "L40S" in dev_name else dev_name
        base = {"gpu": gpu_name}

        def report(stage: str, **info):
            jobs[job_id] = {"stage": stage, "elapsed": round(time.time() - t0, 1), **base, **info}

        report("queued")
        try:
            data = _process_audio(self.enh, audio, suffix, sr, window, hop, silence_skip, report, out_fmt)
            ext = "wav" if out_fmt == "wav" else "flac"
            Path(f"/results/{job_id}.{ext}").write_bytes(data)
            results.commit()
            report("done", size=len(data), fmt=ext)
        except Exception as e:  # surface real errors to the UI
            jobs[job_id] = {"stage": "error", "elapsed": round(time.time() - t0, 1),
                            "message": f"{type(e).__name__}: {e}"[:300], **base}
            raise


@app.function(image=image, timeout=600, volumes={"/results": results})
@modal.asgi_app()
def web():
    import uuid

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse

    api = FastAPI(title="RE-USE")

    @api.get("/")
    def index():
        return FileResponse("/root/web/index.html")

    @api.post("/enhance")
    async def enhance(request: Request, sr: int = 48000, window: float = 0.0,
                      hop: float = 0.0, filename: str = "input.wav", fmt: str = "flac",
                      gpu: str = "L40S"):
        """Queue a job (raw audio bytes as the body); progress via /jobs/{id}."""
        data = await request.body()
        suffix = Path(filename).suffix.lower() or ".wav"
        gpu = gpu if gpu in ("L40S", "H100") else "L40S"
        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {"stage": "submitted", "elapsed": 0.0, "gpu": gpu}
        Enhance.with_options(gpu=gpu)().run.spawn(
            job_id, data, suffix, sr, window, hop, True, "wav" if fmt == "wav" else "flac")
        return {"job": job_id, "gpu": gpu}

    @api.get("/jobs/{job_id}")
    def job(job_id: str):
        return jobs.get(job_id) or {"stage": "unknown"}

    @api.get("/jobs/{job_id}/result")
    def result(job_id: str):
        st = jobs.get(job_id) or {}
        if st.get("stage") != "done":
            raise HTTPException(409, "job not finished")
        results.reload()
        ext = st.get("fmt", "flac")
        path = f"/results/{job_id}.{ext}"
        if not Path(path).exists():
            raise HTTPException(404, "result missing")
        return FileResponse(path, media_type="audio/wav" if ext == "wav" else "audio/flac",
                            filename=f"enhanced-{job_id}.{ext}")

    return api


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
def probe_pad() -> None:
    """Does exact padding to the kernel's chunk buckets help? 30 s window."""
    import time

    import numpy as np
    import torch

    from server_cuda import CudaEnhancer

    wav = (np.random.randn(48000 * 30) * 0.1).astype(np.float32)
    for mode in (0, 1, 2):
        enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=mode)
        enh(wav[:48000], 48000)
        torch.cuda.synchronize()
        t0 = time.time()
        out = enh(wav, 48000)
        torch.cuda.synchronize()
        print(f"pad_mode={mode}: {time.time()-t0:.2f}s", flush=True)


@app.local_entrypoint()
def main(
    input: str,
    output: str,
    sr: int = 48000,
    window: float = 0.0,
    hop: float = 0.0,
    gpu: str = "L40S",
    silence_skip: bool = True,
    quiet: bool = False,
):
    import subprocess
    import tempfile
    import time

    t0 = time.time()
    src = Path(input)
    data = src.read_bytes()
    fn = Enhance.with_options(gpu=gpu)() if gpu != "L40S" else Enhance()
    flac = fn.run_sync.remote(data, src.suffix.lower() or ".wav", sr, window, hop, silence_skip)
    with tempfile.TemporaryDirectory(prefix="reusemac_local_") as d:
        tmp = Path(d) / "enhanced.flac"
        tmp.write_bytes(flac)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), str(output)], check=True)
    dt = time.time() - t0
    if not quiet:
        print(f"done in {dt:.1f}s on {gpu} -> {output}")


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

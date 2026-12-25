#!/usr/bin/env python3
"""Modal GPU experiments for REUS-66 (overlap/OLA and streaming efficiency).

Runs on L40S with the shipped sm_89 kernels (mounted at /kernel/ship) and the
same model weights / image as production:

    # upload the clip suite once (make_clips.py output)
    python -m modal volume put reuse-overlap-exp clips /clips

    python -m modal run experiments/overlap/modal_overlap.py --mode timing
    python -m modal run experiments/overlap/modal_overlap.py --mode quality \\
        --out quality_timing.json
    python -m modal run experiments/overlap/modal_overlap.py --mode e2e \\
        --audio ~/.capy/work/reus-60/sermon600.wav --out e2e.json

`quality` runs every clip in /exp/clips through production and every candidate
in configs.py, writes FLAC outputs to /exp/quality/<clip>/<config>.flac and
returns per-config timing/boundary stats.  Metrics are computed locally by
score_outputs.py (PESQ/STOI/scipy stay out of the GPU image).
`timing` measures per-window GPU time vs window length (the cost model).
`e2e` runs the full decode -> enhance -> encode pipeline on a long file and
reports in-container wall time and GPU pass time.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE
for _p in (str(ROOT), str(HERE), "/root"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from experiments.overlap.configs import CONFIGS, E2E_CONFIGS  # noqa: E402
except ImportError:
    from configs import CONFIGS, E2E_CONFIGS  # noqa: E402

app = modal.App("reuse-overlap-exp")
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
exp_vol = modal.Volume.from_name("reuse-overlap-exp", create_if_missing=True)

CUDA_VERSION = "12.4.1"
TORCH_VERSION = "2.5.1"


def _weights_dir() -> Path:
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache, Path("/root/weights")):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    raise SystemExit("weights not found: place model.safetensors + config.json in "
                     "weights/ or ~/.cache/reuse/weights")


_WEIGHTS = _weights_dir()

# same build steps as modal_app.py's production image (so the heavy layers hit
# the build cache), plus the experiment files
exp_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools")
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .pip_install("yt-dlp")
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "chunking_exp.py", remote_path="/root/chunking_exp.py")
    .add_local_file(HERE / "configs.py", remote_path="/root/configs.py")
)


def _load_enhancer(amp: str = "bf16"):
    from server_cuda import CudaEnhancer
    enh = CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=3)
    if not (enh.use_fused and enh.patched_scan and enh.fused_ln is not None
            and enh.fused_conv is not None):
        raise RuntimeError(
            "expected the production kernel path (mamba_ssm + patched scan + "
            f"fused LN + fused conv); got use_fused={enh.use_fused} "
            f"patched_scan={enh.patched_scan} fused_ln={enh.fused_ln is not None} "
            f"fused_conv={enh.fused_conv is not None}")
    return enh


def _warmup(enh, torch, amps=("bf16", "none")):
    import numpy as np
    wav = (np.random.default_rng(0).standard_normal(48000 * 30) * 0.1).astype(np.float32)
    for amp in amps:
        enh.amp = amp
        enh(wav, 48000)
    torch.cuda.synchronize()
    enh.amp = "bf16"


@app.function(image=exp_image, gpu="L40S", timeout=3600,
              volumes={"/kernel": kernels, "/exp": exp_vol})
def run_quality(clips: list[str], configs: list[dict], clips_root: str = "/exp/clips",
                out_root: str = "/exp/quality") -> str:
    sys.path.insert(0, "/root")
    import torch

    from chunking_exp import TimedEnhancer, process_audio_exp
    from reuse_core.audio import probe

    enh = _load_enhancer("bf16")
    _warmup(enh, torch)
    results: dict = {"gpu": torch.cuda.get_device_name(0), "clips": {}}
    for name in clips:
        in_path = os.path.join(clips_root, name + ".wav")
        if not os.path.isfile(in_path):
            raise FileNotFoundError(in_path)
        wav_bytes = Path(in_path).read_bytes()
        clip_sr = int(probe(in_path).sample_rate)
        clip_res: dict = {"sr": clip_sr, "configs": {}}
        for cfg in configs:
            cname = cfg["name"]
            enh.amp = cfg.get("amp", "bf16")
            timed = TimedEnhancer(enh, sync=torch.cuda.synchronize)
            stats: dict = {}
            out_path = os.path.join(out_root, name, cname + ".flac")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            process_audio_exp(
                timed, wav_bytes, ".wav", clip_sr, cfg["window"],
                cfg.get("hop", 0.0), cfg.get("silence_skip", True), out_fmt="flac",
                mono=False, out_path=out_path, strategy=cfg["strategy"],
                context_s=cfg.get("context_s", 1.0),
                crossfade_s=cfg.get("crossfade_s"),
                full_edges=cfg.get("full_edges", False), stats=stats)
            stats["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            stats["out_bytes"] = os.path.getsize(out_path) if os.path.exists(out_path) else 0
            clip_res["configs"][cname] = stats
        results["clips"][name] = clip_res
        print(f"[quality] {name} done", flush=True)
    try:
        exp_vol.commit()
    except Exception as e:
        print(f"[quality] volume commit failed: {e}", flush=True)
    return json.dumps(results)


@app.function(image=exp_image, gpu="L40S", timeout=1800,
              volumes={"/kernel": kernels})
def run_window_timing(repeats: int = 3) -> str:
    sys.path.insert(0, "/root")
    import statistics

    import numpy as np
    import torch

    enh = _load_enhancer("bf16")
    _warmup(enh, torch)
    lengths = [30, 28, 26, 24, 22, 20, 18, 15, 12, 10, 8, 6]
    rng = np.random.default_rng(1)
    inputs = {L: (rng.standard_normal(int(L * 48000)) * 0.1).astype(np.float32)
              for L in lengths}
    times: dict[str, list[float]] = {str(L): [] for L in lengths}
    for _ in range(max(1, repeats)):
        for L in lengths:
            enh.amp = "bf16"
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enh(inputs[L], 48000)
            torch.cuda.synchronize()
            times[str(L)].append(time.perf_counter() - t0)
    mem: dict[str, float] = {}
    for L in lengths:
        torch.cuda.reset_peak_memory_stats()
        enh(inputs[L], 48000)
        torch.cuda.synchronize()
        mem[str(L)] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    fp32 = {}
    for L in (30, 20, 10):
        enh.amp = "none"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enh(inputs[L], 48000)
        torch.cuda.synchronize()
        fp32[str(L)] = round(time.perf_counter() - t0, 4)
    enh.amp = "bf16"
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "bf16": {str(L): {"median_s": round(statistics.median(times[str(L)]), 4),
                          "min_s": round(min(times[str(L)]), 4),
                          "max_s": round(max(times[str(L)]), 4),
                          "runs": [round(v, 4) for v in times[str(L)]],
                          "peak_mem_mb": mem[str(L)]}
                 for L in lengths},
        "fp32": fp32,
    }
    return json.dumps(out)


@app.function(image=exp_image, gpu="L40S", timeout=3600,
              volumes={"/kernel": kernels, "/exp": exp_vol})
def run_e2e(audio: bytes, suffix: str, sr: int, config: dict,
            out_root: str = "/exp/e2e") -> tuple[str, bytes]:
    sys.path.insert(0, "/root")
    import torch

    from chunking_exp import TimedEnhancer, process_audio_exp

    enh = _load_enhancer("bf16")
    _warmup(enh, torch, amps=(config.get("amp", "bf16"),))
    os.makedirs(out_root, exist_ok=True)
    cname = config["name"]
    enh.amp = config.get("amp", "bf16")
    timed = TimedEnhancer(enh, sync=torch.cuda.synchronize)
    stats: dict = {}
    out_path = os.path.join(out_root, cname + ".flac")
    torch.cuda.reset_peak_memory_stats()
    process_audio_exp(
        timed, audio, suffix, sr, config["window"], config.get("hop", 0.0),
        config.get("silence_skip", True), out_fmt="flac", mono=False,
        out_path=out_path, strategy=config["strategy"],
        context_s=config.get("context_s", 1.0),
        crossfade_s=config.get("crossfade_s"),
        full_edges=config.get("full_edges", False), stats=stats)
    stats["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    stats["out_bytes"] = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    stats["gpu"] = torch.cuda.get_device_name(0)
    print(f"[e2e] {cname}: wall {stats['wall_s']} s, gpu {stats.get('gpu_s')} s", flush=True)
    try:
        exp_vol.commit()
    except Exception as e:
        print(f"[e2e] volume commit failed: {e}", flush=True)
    return json.dumps(stats), Path(out_path).read_bytes()


@app.local_entrypoint()
def main(mode: str = "quality", audio: str = "", out: str = "", out_audio: str = "",
         clips: str = "", configs: str = "", repeats: int = 3, sr: int = 48000,
         out_root: str = "/exp/quality", clips_root: str = "/exp/clips"):
    if mode == "quality":
        if not clips:
            raise SystemExit("--clips is required for --mode quality (comma-separated names)")
        chosen = [c for c in CONFIGS if not configs or c["name"] in configs.split(",")]
        res = run_quality.remote([c for c in clips.split(",") if c], chosen,
                                 clips_root=clips_root, out_root=out_root)
    elif mode == "timing":
        res = run_window_timing.remote(repeats)
    elif mode == "e2e":
        if not audio:
            raise SystemExit("--audio is required for --mode e2e")
        chosen = [c for c in CONFIGS if not configs or c["name"] in configs.split(",")]
        if len(chosen) != 1:
            raise SystemExit("--mode e2e runs one config per call (--configs name)")
        res, audio_bytes = run_e2e.remote(Path(audio).read_bytes(),
                                          Path(audio).suffix or ".wav", sr, chosen[0])
        if out_audio:
            Path(out_audio).write_bytes(audio_bytes)
            print(f"wrote {out_audio} ({len(audio_bytes)} bytes)")
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    if out:
        Path(out).write_text(res)
        print(f"wrote {out}")
    else:
        print(res)

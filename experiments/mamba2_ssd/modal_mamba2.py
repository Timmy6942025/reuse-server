#!/usr/bin/env python3
"""Modal L40S experiments for the Mamba-1 -> Mamba-2 SSD conversion lane.

    # quality + 30 s window benchmark (saves outputs to the reuse-mamba2-ssd volume)
    python -m modal run experiments/mamba2_ssd/modal_mamba2.py::eval_main \
        --clips-dir /tmp/mamba2-ssd/clips --out-name run1

    # end-to-end 600 s CLI-like timing (prod or cand)
    python -m modal run experiments/mamba2_ssd/modal_mamba2.py::e2e_main \
        --input /tmp/mamba2-ssd/clips/bench600.wav --output /tmp/out.flac \
        --which cand --config '{"headdim":64,"chunk_size":64,"group":"sort_dt"}'

Local metrics JSONs are written under $MAMBA2_WORK_DIR (default /tmp/mamba2-ssd).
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

app = modal.App("reuse-mamba2-ssd")
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
out_vol = modal.Volume.from_name("reuse-mamba2-ssd", create_if_missing=True)
WORK_DIR = Path(os.environ.get("MAMBA2_WORK_DIR", "/tmp/mamba2-ssd"))


def _weights() -> Path:
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    return Path("/root/weights")


_WEIGHTS = _weights()
TORCH_VERSION = "2.5.1"

GPU_IMAGE = (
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
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "mamba2_ssd.py", remote_path="/root/mamba2_ssd.py")
    .add_local_file(HERE / "server_mamba2.py", remote_path="/root/server_mamba2.py")
    .add_local_file(HERE / "eval_utils.py", remote_path="/root/eval_utils.py")
)


def _default_configs() -> list[dict]:
    return [
        {"name": "ssd_h64_c64_sortdt", "headdim": 64, "chunk_size": 64, "agg": "mean", "group": "sort_dt", "pad_mode": 0},
        {"name": "ssd_h64_c128_sortdt", "headdim": 64, "chunk_size": 128, "agg": "mean", "group": "sort_dt", "pad_mode": 0},
        {"name": "ssd_h32_c64_sortdt", "headdim": 32, "chunk_size": 64, "agg": "mean", "group": "sort_dt", "pad_mode": 0},
        {"name": "ssd_h16_c64_sortdt", "headdim": 16, "chunk_size": 64, "agg": "mean", "group": "sort_dt", "pad_mode": 0},
        {"name": "ssd_h64_c64_contig", "headdim": 64, "chunk_size": 64, "agg": "mean", "group": "contiguous", "pad_mode": 0},
    ]


def _encoder_input(mag, pha):
    import torch
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, F = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)], dim=-2)
    if x.is_cuda:
        x = x.to(memory_format=torch.channels_last)
    return x


def _time_window(enh, wav, repeats: int = 5) -> dict:
    import statistics
    import torch
    from reuse_core.stft import mag_phase_stft

    enh.amp = "bf16"
    enh(wav[:48000], 48000)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enh(wav, 48000)
        torch.cuda.synchronize()
        times.append(round(time.perf_counter() - t0, 4))
    # model-only (encoder + blocks + decoders, no STFT/iSTFT)
    t = torch.tensor(wav[None, :], device="cuda", dtype=torch.float32)
    mag, pha = mag_phase_stft(t, 48000)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        enh.model(mag, pha, fused=enh._fused_arg())
        torch.cuda.synchronize()
        mt = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enh.model(mag, pha, fused=enh._fused_arg())
            torch.cuda.synchronize()
            mt.append(round(time.perf_counter() - t0, 4))
        x = _encoder_input(mag, pha)
        xe = enh.model.dense_encoder(x)
        torch.cuda.synchronize()
        bt = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enh.model._forward_fused(xe, enh.fused_ln)
            torch.cuda.synchronize()
            bt.append(round(time.perf_counter() - t0, 4))
    torch.cuda.reset_peak_memory_stats()
    enh(wav, 48000)
    torch.cuda.synchronize()
    peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    return {
        "window_s": round(statistics.median(times), 4),
        "window_runs": times,
        "model_s": round(statistics.median(mt), 4),
        "blocks_s": round(statistics.median(bt), 4),
        "peak_mem_mb": peak_mb,
    }


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels, "/out": out_vol})
def run_eval(clips: dict, clean_refs: dict, configs: list, repeats: int = 3,
             save_dir: str = "run1") -> str:
    sys.path.insert(0, "/root")
    import numpy as np
    import torch

    import eval_utils as eu
    from pipeline import process_audio
    from server_cuda import CudaEnhancer
    from server_mamba2 import CudaEnhancer2, scalar_a_enhancer

    torch.manual_seed(0)
    out_root = Path("/out") / save_dir
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "inputs").mkdir(exist_ok=True)

    print("[eval] building production fp32/bf16, scalar-A diagnostic, candidates", flush=True)
    prod_fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    prod_bf16 = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    scalar_a = scalar_a_enhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    cands = {}
    for cfg in configs:
        name = cfg["name"]
        print(f"[eval] building {name}: {cfg}", flush=True)
        cands[name] = CudaEnhancer2(
            weights_dir="/root/weights", amp="bf16",
            pad_mode=cfg.get("pad_mode", 0), headdim=cfg["headdim"],
            chunk_size=cfg["chunk_size"], agg=cfg.get("agg", "mean"),
            group=cfg.get("group", "sort_dt"))

    def run(enh, amp, raw):
        enh.amp = amp
        out = process_audio(enh, raw, ".wav", 48000, 0.0, 0.0, True, out_fmt="wav")
        return out

    # warm up every enhancer on a short clip so Triton/cuDNN autotune is not in the metrics
    warm_raw = next(iter(clips.values()))
    for enh, amp in [(prod_fp32, "none"), (prod_bf16, "bf16"), (scalar_a, "bf16")] + \
                    [(e, "bf16") for e in cands.values()]:
        run(enh, amp, warm_raw)
    torch.cuda.synchronize()

    results = {"configs": configs, "clips": {}, "clean_refs": clean_refs}
    decoded = {}
    for cname, raw in clips.items():
        (out_root / "inputs" / f"{cname}.wav").write_bytes(raw)
        x = eu.decode_bytes(raw)
        decoded[cname] = x
        y_fp32 = eu.decode_bytes(run(prod_fp32, "none", raw))
        y_prod = eu.decode_bytes(run(prod_bf16, "bf16", raw))
        y_scalar = eu.decode_bytes(run(scalar_a, "bf16", raw))
        (out_root / cname).mkdir(exist_ok=True)
        for tag, y in (("fp32", y_fp32), ("prod_bf16", y_prod), ("scalar_a", y_scalar)):
            (out_root / cname / f"{tag}.wav").write_bytes(
                _wav_bytes(y))
        rec = {
            "seconds": round(len(x) / 48000, 2),
            "prod_vs_fp32": eu.compare(y_prod, y_fp32),
            "scalar_a_vs_fp32": eu.compare(y_scalar, y_fp32),
            "scalar_a_vs_prod": eu.compare(y_scalar, y_prod),
            "candidates": {},
        }
        for name, enh in cands.items():
            y_c = eu.decode_bytes(run(enh, "bf16", raw))
            (out_root / cname / f"{name}.wav").write_bytes(_wav_bytes(y_c))
            rec["candidates"][name] = {
                "vs_fp32": eu.compare(y_c, y_fp32),
                "vs_prod_bf16": eu.compare(y_c, y_prod),
            }
        clean_name = clean_refs.get(cname)
        if clean_name and clean_name in decoded:
            clean = decoded[clean_name]
            rec["vs_clean_ground_truth"] = {
                "noisy_input": eu.compare(x, clean),
                "prod_bf16": eu.compare(y_prod, clean),
                "fp32": eu.compare(y_fp32, clean),
                "scalar_a": eu.compare(y_scalar, clean),
                "candidates": {name: eu.compare(eu.decode_bytes(
                    (out_root / cname / f"{name}.wav").read_bytes()), clean)
                    for name in cands},
            }
        results["clips"][cname] = rec
        print(f"[eval] {cname}: prod_vs_fp32 {rec['prod_vs_fp32']['si_sdr_db']} dB, "
              + ", ".join(f"{n} vs prod {v['vs_prod_bf16']['si_sdr_db']} dB"
                          for n, v in rec["candidates"].items()), flush=True)

    # 30 s window benchmark (interleaved to reduce clock drift)
    bench_raw = clips.get("bench30")
    if bench_raw is not None:
        wav30 = eu.decode_bytes(bench_raw).astype(np.float32)
        enhs = {"prod_bf16": prod_bf16, "scalar_a": scalar_a, **cands}
        for e in enhs.values():
            e.amp = "bf16"
            e(wav30[:48000], 48000)
        torch.cuda.synchronize()
        times = {n: [] for n in enhs}
        for r in range(repeats):
            order = list(enhs.items())
            if r % 2:
                order = order[::-1]
            for name, e in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                e(wav30, 48000)
                torch.cuda.synchronize()
                times[name].append(round(time.perf_counter() - t0, 4))
        import statistics
        results["bench30"] = {
            "runs": times,
            "median_s": {n: round(statistics.median(v), 4) for n, v in times.items()},
            "detail": {n: _time_window(e, wav30, repeats=3) for n, e in enhs.items()},
        }
        print("[bench30] " + json.dumps(results["bench30"]["median_s"]), flush=True)

    (out_root / "metrics.json").write_text(json.dumps(results, indent=1))
    out_vol.commit()
    return json.dumps(results)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels, "/out": out_vol})
def run_calibrate(clips: dict, clean_refs: dict, calib_clips: dict, config: dict,
                  steps: int = 60, lr: float = 1e-2, save_dir: str = "calib1",
                  eval_only: str = "") -> str:
    """Layer-wise calibration of the converted Mamba-2 blocks (teacher forcing).

    Captures each production TFMambaBlock's input/output on a few calibration
    clips, then fits the converted block's per-head A_log and dt_proj (the
    parameters Mamba-2 restricts) to match the production block output.
    """
    sys.path.insert(0, "/root")
    import numpy as np
    import torch

    import eval_utils as eu
    from pipeline import process_audio
    from reuse_core.stft import mag_phase_stft
    from server_cuda import CudaEnhancer
    from server_mamba2 import CudaEnhancer2

    torch.manual_seed(0)
    out_root = Path("/out") / save_dir
    out_root.mkdir(parents=True, exist_ok=True)

    prod_fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    prod_bf16 = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    prod_cap = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=0)
    cand = CudaEnhancer2(
        weights_dir="/root/weights", amp="bf16",
        pad_mode=config.get("pad_mode", 0), headdim=config["headdim"],
        chunk_size=config["chunk_size"], agg=config.get("agg", "mean"),
        group=config.get("group", "sort_dt"))

    # capture production block inputs/outputs (non-fused bf16 path)
    captured = [[] for _ in range(len(prod_cap.model.TSMamba))]
    handles = []
    for i, blk in enumerate(prod_cap.model.TSMamba):
        def hook(mod, inp, out, i=i):
            captured[i].append((inp[0].detach().contiguous(), out.detach().contiguous()))
        handles.append(blk.register_forward_hook(hook))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for raw in calib_clips.values():
            x = eu.decode_bytes(raw).astype(np.float32)
            t = torch.tensor(x[None, :], device="cuda")
            mag, pha = mag_phase_stft(t, 48000)
            prod_cap.model(mag, pha, fused=None)
    for h in handles:
        h.remove()
    torch.cuda.synchronize()
    print(f"[calib] captured {len(captured[0])} clips per block, "
          f"block0 input {tuple(captured[0][0][0].shape)}", flush=True)

    # fit each block's per-head A_log + dt_proj (weight/bias) to the production block output
    losses = []
    for i, blk in enumerate(cand.model.TSMamba):
        params = []
        for name in ("time_mamba", "freq_mamba"):
            mb = getattr(blk, name)
            for attr in ("forward_blocks", "backward_blocks"):
                fw = getattr(mb, attr)
                for p in (fw.A_log, fw.dt_proj.weight, fw.dt_proj.bias):
                    p.requires_grad_(True)
                    params.append(p)
        opt = torch.optim.Adam(params, lr=lr)
        first = last = None
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for x_in, y_tgt in captured[i]:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y_c = blk(x_in)
                yf, tf = y_c.float(), y_tgt.float()
                loss = loss + ((yf - tf) ** 2).mean() / (tf.var() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            val = float(loss.detach())
            if step == 0:
                first = val
            last = val
        losses.append({"block": i, "loss_first": round(first, 5), "loss_last": round(last, 5)})
        for p in params:
            p.requires_grad_(False)
        if i % 5 == 0 or i == len(cand.model.TSMamba) - 1:
            print(f"[calib] block {i}: loss {first:.4f} -> {last:.4f}", flush=True)
    torch.cuda.synchronize()

    # save calibrated state
    torch.save(cand.model.state_dict(), out_root / "calibrated_state.pt")

    # evaluate calibrated candidate on the eval clips
    def run(enh, amp, raw):
        enh.amp = amp
        return process_audio(enh, raw, ".wav", 48000, 0.0, 0.0, True, out_fmt="wav")

    warm_raw = next(iter(clips.values()))
    run(prod_fp32, "none", warm_raw)
    run(prod_bf16, "bf16", warm_raw)
    run(cand, "bf16", warm_raw)
    torch.cuda.synchronize()

    results = {"config": config, "steps": steps, "lr": lr, "losses": losses, "clips": {}}
    decoded = {}
    for cname, raw in clips.items():
        x = eu.decode_bytes(raw)
        decoded[cname] = x
        y_fp32 = eu.decode_bytes(run(prod_fp32, "none", raw))
        y_prod = eu.decode_bytes(run(prod_bf16, "bf16", raw))
        y_cal = eu.decode_bytes(run(cand, "bf16", raw))
        (out_root / cname).mkdir(exist_ok=True)
        (out_root / cname / "calibrated.wav").write_bytes(_wav_bytes(y_cal))
        rec = {
            "seconds": round(len(x) / 48000, 2),
            "prod_vs_fp32": eu.compare(y_prod, y_fp32),
            "calibrated_vs_fp32": eu.compare(y_cal, y_fp32),
            "calibrated_vs_prod_bf16": eu.compare(y_cal, y_prod),
        }
        clean_name = clean_refs.get(cname)
        if clean_name and clean_name in decoded:
            clean = decoded[clean_name]
            rec["vs_clean_ground_truth"] = {
                "noisy_input": eu.compare(x, clean),
                "prod_bf16": eu.compare(y_prod, clean),
                "calibrated": eu.compare(y_cal, clean),
            }
        results["clips"][cname] = rec
        print(f"[calib] {cname}: prod_vs_fp32 {rec['prod_vs_fp32']['si_sdr_db']} dB, "
              f"calibrated vs prod {rec['calibrated_vs_prod_bf16']['si_sdr_db']} dB, "
              f"vs fp32 {rec['calibrated_vs_fp32']['si_sdr_db']} dB", flush=True)

    bench_raw = clips.get("bench30")
    if bench_raw is not None:
        wav30 = eu.decode_bytes(bench_raw).astype(np.float32)
        results["bench30"] = {
            "prod_bf16": _time_window(prod_bf16, wav30, repeats=3),
            "calibrated": _time_window(cand, wav30, repeats=3),
        }
        print("[calib] bench30 " + json.dumps(results["bench30"]), flush=True)

    (out_root / "metrics.json").write_text(json.dumps(results, indent=1))
    out_vol.commit()
    return json.dumps(results)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": kernels})
def debug_grad() -> str:
    sys.path.insert(0, "/root")
    import torch
    import torch.nn.functional as F

    from server_mamba2 import CudaEnhancer2
    enh = CudaEnhancer2(weights_dir="/root/weights", amp="bf16", pad_mode=0,
                        headdim=64, chunk_size=64, group="sort_dt")
    m = enh.model
    m.train()
    print("params req grad", sum(p.requires_grad for p in m.parameters()),
          "grad enabled", torch.is_grad_enabled(), flush=True)
    u = torch.randn(2, 16, 64, device="cuda")
    fw = m.TSMamba[0].time_mamba.forward_blocks
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xz = fw.in_proj(u)
        print("in_proj", xz.requires_grad, flush=True)
        x, z = xz[..., :256], xz[..., 256:]
        x = fw.conv1d(x.transpose(1, 2))[..., :16]
        print("conv", x.requires_grad, flush=True)
        x = F.silu(x).transpose(1, 2)
        proj = fw.x_proj(x)
        print("x_proj", proj.requires_grad, flush=True)
        dt_raw = F.linear(proj[..., :4], fw.dt_proj.weight, None)
        print("dt_raw", dt_raw.requires_grad, flush=True)
        Bm = proj[..., 4:20].unsqueeze(2)
        Cm = proj[..., 20:36].unsqueeze(2)
        H, P = fw.nheads, fw.headdim
        xh = x.reshape(2, 16, H, P)
        zh = z.reshape(2, 16, H, P)
        y = fw._scan(xh, dt_raw, Bm, Cm, zh)
        print("scan", y.requires_grad, flush=True)
        out = fw.out_proj(y.reshape(2, 16, 256))
        print("out_proj", out.requires_grad, flush=True)
    mag = torch.randn(1, 8, 16, device="cuda")
    pha = torch.randn(1, 8, 16, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, p, c = m(mag, pha, fused=None)
    print("model out", a.requires_grad, flush=True)
    return "ok"


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels, "/out": out_vol})
def run_finetune(train_clips: dict, clips: dict, clean_refs: dict, config: dict,
                 steps: int = 300, lr: float = 5e-5, scan_lr: float = 2e-4,
                 batch_size: int = 1, crop_seconds: float = 2.0,
                 save_dir: str = "ft1", eval_every: int = 100,
                 eval_subset: str = "") -> str:
    """Small feasibility fine-tune: distill the production bf16 model into the
    converted Mamba-2 model on synthetic degradations of clean speech clips.

    Loss = MSE(compressed magnitude) + 2 * MSE(complex components), matching the
    SEMamba generator's magnitude + complex terms (no discriminator/phase loss).
    """
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F

    import eval_utils as eu
    from pipeline import process_audio
    from reuse_core.stft import mag_phase_istft, mag_phase_stft
    from server_cuda import CudaEnhancer
    from server_mamba2 import CudaEnhancer2

    torch.manual_seed(0)
    rng = torch.Generator(device="cuda").manual_seed(1234)
    out_root = Path("/out") / save_dir
    out_root.mkdir(parents=True, exist_ok=True)

    teacher = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    student = CudaEnhancer2(
        weights_dir="/root/weights", amp="bf16",
        pad_mode=config.get("pad_mode", 0), headdim=config["headdim"],
        chunk_size=config["chunk_size"], agg=config.get("agg", "mean"),
        group=config.get("group", "sort_dt"))
    teacher.model.eval()
    student.model.train()
    # fused conv-stack kernels are inference-only (no autograd): disable for training
    for mod in (student.model.dense_encoder, student.model.mask_decoder, student.model.phase_decoder):
        mod.set_fused(None)

    train_wavs = [torch.tensor(eu.decode_bytes(raw).astype(np.float32), device="cuda")
                  for raw in train_clips.values()]
    crop_len = int(crop_seconds * 48000)

    def make_batch():
        xs = []
        for _ in range(batch_size):
            w = train_wavs[int(torch.randint(len(train_wavs), (1,), device="cuda", generator=rng).item())]
            if len(w) <= crop_len:
                reps = int(np.ceil(crop_len / len(w)))
                w = w.repeat(reps)
            off = int(torch.randint(len(w) - crop_len + 1, (1,), device="cuda", generator=rng).item())
            xs.append(w[off:off + crop_len])
        clean = torch.stack(xs, dim=0)
        # random degradation: white/pink noise 0-20 dB SNR, reverb, clipping, gain
        snr = torch.rand(batch_size, 1, device="cuda", generator=rng) * 20.0
        noise = torch.randn(batch_size, crop_len, device="cuda", generator=rng)
        pink_mask = torch.rand(batch_size, 1, device="cuda", generator=rng) < 0.5
        if pink_mask.any():
            spec = torch.fft.rfft(noise, dim=-1)
            freqs = torch.fft.rfftfreq(crop_len, 1 / 48000, device="cuda").clamp_min(20.0)
            pink = torch.fft.irfft(spec / torch.sqrt(freqs), n=crop_len, dim=-1)
            noise = torch.where(pink_mask, pink, noise)
        noise = noise / noise.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        speech_rms = clean.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        noisy = clean + noise * speech_rms / (10 ** (snr / 20.0))
        # reverb on ~40% of items
        rev_mask = torch.rand(batch_size, device="cuda", generator=rng) < 0.4
        if rev_mask.any():
            rl = int(0.6 * 48000)
            t = torch.arange(rl, device="cuda", dtype=torch.float32) / 48000
            rt60 = 0.2 + 0.6 * torch.rand(batch_size, 1, device="cuda", generator=rng)
            h = torch.randn(batch_size, rl, device="cuda", generator=rng) * torch.exp(-6.9078 * t[None, :] / rt60)
            h = h / h.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
            wet = F.conv1d(F.pad(noisy, (rl - 1, 0))[:, None, :], h[:, None, :])[:, 0, :crop_len]
            noisy = torch.where(rev_mask[:, None], wet, noisy)
        # hard clipping on ~20%
        clip_mask = torch.rand(batch_size, 1, device="cuda", generator=rng) < 0.2
        thr = 0.08 + 0.12 * torch.rand(batch_size, 1, device="cuda", generator=rng)
        noisy = torch.where(clip_mask, noisy.clamp(-thr, thr), noisy)
        # random gain +-6 dB
        gain = 10 ** ((torch.rand(batch_size, 1, device="cuda", generator=rng) * 12 - 6) / 20.0)
        noisy = noisy * gain
        return noisy, clean

    scan_params, base_params = [], []
    for name, p in student.model.named_parameters():
        if name.endswith("A_log") or ".dt_proj." in name:
            scan_params.append(p)
        else:
            base_params.append(p)
    opt = torch.optim.AdamW([
        {"params": scan_params, "lr": scan_lr},
        {"params": base_params, "lr": lr},
    ], betas=(0.9, 0.999), weight_decay=0.01)

    from torch.utils.checkpoint import checkpoint

    def student_forward(mag, pha):
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        zeros = torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-1)
        zeros = torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-2)
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)
        x = student.model.dense_encoder(x)
        for blk in student.model.TSMamba:
            x = checkpoint(blk, x, use_reentrant=False)
        mag_o = student.model.mask_decoder(x).squeeze(1)[:, :F, :T]
        pha_o = student.model.phase_decoder(x).squeeze(1)[:, :F, :T]
        com_o = torch.stack([mag_o * torch.cos(pha_o), mag_o * torch.sin(pha_o)], dim=-1)
        return mag_o, pha_o, com_o

    def quick_val():
        vals = {}
        for cname in ("clean_jfk", "noisy_white_5db_jfk"):
            if cname not in clips:
                continue
            x = eu.decode_bytes(clips[cname])[: int(3.0 * 48000)].astype(np.float32)
            t = torch.tensor(x[None, :], device="cuda")
            mag, pha = mag_phase_stft(t, 48000)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tm, tp, _ = teacher.model(mag, pha, fused=teacher.fused_ln)
                sm, sp, _ = student.model(mag, pha, fused=None)
            yt = mag_phase_istft(tm.float(), tp.float(), 48000, length=len(x))[0].cpu().numpy()
            ys = mag_phase_istft(sm.float(), sp.float(), 48000, length=len(x))[0].cpu().numpy()
            vals[cname] = round(eu.si_sdr(ys, yt), 2)
        return vals

    history = []
    best_val = -1e9
    best_state = None
    t0 = time.time()
    for step in range(1, steps + 1):
        noisy, clean = make_batch()
        mag, pha = mag_phase_stft(noisy, 48000)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_mag, t_pha, t_com = teacher.model(mag, pha, fused=teacher.fused_ln)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_mag, s_pha, s_com = student.model(mag, pha, fused=None)
        loss_mag = F.mse_loss(s_mag.float(), t_mag.float())
        loss_com = F.mse_loss(s_com.float(), t_com.float())
        loss = loss_mag + 2.0 * loss_com
        if not torch.isfinite(loss):
            print(f"[ft] step {step}: non-finite loss, skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == 1:
            rec = {"step": step, "loss": round(float(loss.detach()), 5),
                   "mag": round(float(loss_mag.detach()), 5),
                   "com": round(float(loss_com.detach()), 5),
                   "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[ft] {json.dumps(rec)}", flush=True)
        if eval_every and step % eval_every == 0:
            student.model.eval()
            v = quick_val()
            student.model.train()
            score = sum(v.values()) / max(len(v), 1)
            if score > best_val:
                best_val = score
                best_state = {k: t.detach().cpu().clone() for k, t in student.model.state_dict().items()}
            history.append({"step": step, "val_si_sdr_vs_teacher": v, "best": round(best_val, 2)})
            print(f"[ft] step {step} val {v} best {best_val:.2f}", flush=True)
    torch.cuda.synchronize()
    train_s = round(time.time() - t0, 1)
    if best_state is not None:
        student.model.load_state_dict(best_state)
    student.model.eval()
    torch.save(student.model.state_dict(), out_root / "finetuned_state.pt")
    student._apply_conv_fused()

    # final eval on the held-out clips
    def run(enh, amp, raw):
        enh.amp = amp
        return process_audio(enh, raw, ".wav", 48000, 0.0, 0.0, True, out_fmt="wav")

    prod_fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    prod_bf16 = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    keep = set(eval_subset.split(",")) if eval_subset else None
    eval_names = [n for n in clips if (keep is None or n in keep)]
    warm_raw = clips[eval_names[0]]
    run(prod_fp32, "none", warm_raw)
    run(prod_bf16, "bf16", warm_raw)
    run(student, "bf16", warm_raw)
    torch.cuda.synchronize()
    results = {"config": config, "steps": steps, "lr": lr, "scan_lr": scan_lr,
               "batch_size": batch_size, "crop_seconds": crop_seconds,
               "train_s": train_s, "history": history, "clips": {}}
    decoded = {}
    for cname in eval_names:
        raw = clips[cname]
        x = eu.decode_bytes(raw)
        decoded[cname] = x
        y_fp32 = eu.decode_bytes(run(prod_fp32, "none", raw))
        y_prod = eu.decode_bytes(run(prod_bf16, "bf16", raw))
        y_ft = eu.decode_bytes(run(student, "bf16", raw))
        (out_root / cname).mkdir(exist_ok=True)
        (out_root / cname / "finetuned.wav").write_bytes(_wav_bytes(y_ft))
        rec = {
            "seconds": round(len(x) / 48000, 2),
            "prod_vs_fp32": eu.compare(y_prod, y_fp32),
            "finetuned_vs_fp32": eu.compare(y_ft, y_fp32),
            "finetuned_vs_prod_bf16": eu.compare(y_ft, y_prod),
        }
        clean_name = clean_refs.get(cname)
        if clean_name and clean_name in decoded:
            clean = decoded[clean_name]
            rec["vs_clean_ground_truth"] = {
                "noisy_input": eu.compare(x, clean),
                "prod_bf16": eu.compare(y_prod, clean),
                "finetuned": eu.compare(y_ft, clean),
            }
        results["clips"][cname] = rec
        print(f"[ft] {cname}: prod_vs_fp32 {rec['prod_vs_fp32']['si_sdr_db']} dB, "
              f"ft vs prod {rec['finetuned_vs_prod_bf16']['si_sdr_db']} dB, "
              f"vs fp32 {rec['finetuned_vs_fp32']['si_sdr_db']} dB", flush=True)

    bench_raw = clips.get("bench30")
    if bench_raw is not None and (keep is None or "bench30" in keep):
        wav30 = eu.decode_bytes(bench_raw).astype(np.float32)
        results["bench30"] = {
            "prod_bf16": _time_window(prod_bf16, wav30, repeats=3),
            "finetuned": _time_window(student, wav30, repeats=3),
        }
        print("[ft] bench30 " + json.dumps(results["bench30"]), flush=True)

    (out_root / "metrics.json").write_text(json.dumps(results, indent=1))
    out_vol.commit()
    return json.dumps(results)


def _wav_bytes(x) -> bytes:
    """Write float32 mono 48 kHz samples as a 16-bit PCM WAV (listening copy)."""
    import io
    import wave

    import numpy as np
    x = np.asarray(x, np.float64).ravel()
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class _TimedEnhancer:
    """Wrap an enhancer and accumulate the time spent inside its window calls."""

    def __init__(self, enh):
        self.enh = enh
        self.gpu_pass_s = 0.0
        self.windows = 0

    def __call__(self, wav, sr):
        import torch
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.enh(wav, sr)
        torch.cuda.synchronize()
        self.gpu_pass_s += time.perf_counter() - t0
        self.windows += 1
        return out

    def __getattr__(self, name):
        return getattr(self.enh, name)


def _stream_process(enh, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                    silence_skip: bool, mono: bool, amp: str, start: float, end: float,
                    out_fmt: str):
    """Mirror modal_app.Enhance.run_stream: progress events then encoded chunks."""
    import queue
    import shutil
    import tempfile
    import threading

    from pipeline import process_audio

    workdir = tempfile.mkdtemp(prefix="reuse_stream_")
    ext = out_fmt if out_fmt in ("wav", "flac", "mp3", "m4a", "mp4") else "bin"
    out_path = os.path.join(workdir, f"out.{ext}")
    q: queue.Queue = queue.Queue()
    box: dict = {}
    cancel = threading.Event()
    t0 = time.time()

    def report(stage: str, **info):
        if cancel.is_set():
            raise RuntimeError("cancelled")
        q.put(json.dumps({"stage": stage, "elapsed": round(time.time() - t0, 1), **info}))

    timed = _TimedEnhancer(enh)

    def work():
        try:
            enh.amp = amp
            process_audio(timed, audio, suffix, sr, window, hop, silence_skip, report,
                          out_fmt, mono=mono, start=start, end=end, out_path=out_path,
                          cancel=cancel)
            box["path"] = out_path
            box["gpu_pass_s"] = round(timed.gpu_pass_s, 2)
            box["windows"] = timed.windows
        except BaseException as e:  # noqa: BLE001
            box["error"] = f"{type(e).__name__}: {e}"
            box["type"] = type(e).__name__
        finally:
            q.put(None)

    th = threading.Thread(target=work)
    th.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            yield item
        path = box.get("path")
        size = os.path.getsize(path) if path and os.path.exists(path) else 0
        if "error" in box or not size:
            yield json.dumps({"stage": "error", "message": box.get("error", "no output")})
            return
        yield json.dumps({"stage": "done", "size": size, "format": out_fmt,
                          "elapsed": round(time.time() - t0, 1),
                          "gpu_pass_s": box.get("gpu_pass_s"),
                          "windows": box.get("windows"),
                          "audio_s": round(enh.seconds_done, 2)})
        total = max(1, -(-size // (8 * 1048576)))
        with open(path, "rb") as fh:
            for i in range(total):
                yield ("chunk", i, total, fh.read(8 * 1048576))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@app.cls(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels, "/out": out_vol},
         cpu=2.0, scaledown_window=10)
class E2E:
    @modal.enter()
    def load(self):
        sys.path.insert(0, "/root")
        self.enh = None
        self.key = None

    def _enh(self, which: str, config: dict | None):
        sys.path.insert(0, "/root")
        from server_cuda import CudaEnhancer
        from server_mamba2 import CudaEnhancer2
        key = (which, json.dumps(config or {}, sort_keys=True))
        if self.enh is None or self.key != key:
            if which == "prod":
                self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
            else:
                cfg = config or {}
                self.enh = CudaEnhancer2(
                    weights_dir="/root/weights", amp="bf16",
                    pad_mode=cfg.get("pad_mode", 0), headdim=cfg.get("headdim", 64),
                    chunk_size=cfg.get("chunk_size", 64), agg=cfg.get("agg", "mean"),
                    group=cfg.get("group", "sort_dt"))
                state_path = cfg.get("state_path")
                if state_path:
                    import torch
                    sd = torch.load(Path("/out") / state_path, map_location="cpu")
                    self.enh.model.load_state_dict(sd, strict=True)
                    self.enh.model.to("cuda")
            self.key = key
            import numpy as np
            self.enh(np.zeros(48000, np.float32), 48000)
        return self.enh

    @modal.method()
    def run_stream(self, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                   silence_skip: bool = True, mono: bool = False, amp: str = "bf16",
                   start: float = 0.0, end: float = 0.0, out_fmt: str = "flac",
                   which: str = "prod", config: dict | None = None):
        enh = self._enh(which, config)
        yield from _stream_process(enh, audio, suffix, sr, window, hop, silence_skip,
                                   mono, amp, start, end, out_fmt)


@app.local_entrypoint()
def eval_main(clips_dir: str, out_name: str = "run1", configs: str = "", repeats: int = 3,
              only: str = ""):
    d = Path(clips_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    keep = set(only.split(",")) if only else None
    clips = {}
    for name, meta in manifest.items():
        p = d / meta["file"]
        if name == "bench600":
            continue
        if p.is_file() and (keep is None or name in keep):
            clips[name] = p.read_bytes()
    clean_refs = {
        "noisy_white_5db_jfk": "clean_jfk",
        "noisy_white_15db_jfk": "clean_jfk",
        "noisy_pink_10db_jfk": "clean_jfk",
        "reverb_rt60_0.6_jfk": "clean_jfk",
        "clipped_jfk": "clean_jfk",
        "codec_mp3_64k_jfk": "clean_jfk",
        "codec_opus_24k_jfk": "clean_jfk",
        "wideband_hiss_jfk": "clean_jfk",
        "noisy_babble_10db_jfk": "clean_jfk",
        "noisy_white_10db_tts_en": "clean_tts_en",
    }
    cfgs = json.loads(configs) if configs else _default_configs()
    t0 = time.time()
    res = run_eval.remote(clips, clean_refs, cfgs, repeats=repeats, save_dir=out_name)
    print(f"[eval_main] wall {time.time() - t0:.1f}s")
    out = WORK_DIR / f"{out_name}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res)
    print(f"[eval_main] wrote {out}")


@app.local_entrypoint()
def calib_main(clips_dir: str, out_name: str = "calib1", config: str = "",
               steps: int = 60, lr: float = 1e-2,
               calib: str = "clean_jfk,noisy_white_5db_jfk", calib_seconds: float = 3.0):
    import eval_utils as eu
    d = Path(clips_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    clips = {}
    for name, meta in manifest.items():
        if name == "bench600":
            continue
        p = d / meta["file"]
        if p.is_file():
            clips[name] = p.read_bytes()
    clean_refs = {
        "noisy_white_5db_jfk": "clean_jfk",
        "noisy_white_15db_jfk": "clean_jfk",
        "noisy_pink_10db_jfk": "clean_jfk",
        "reverb_rt60_0.6_jfk": "clean_jfk",
        "clipped_jfk": "clean_jfk",
        "codec_mp3_64k_jfk": "clean_jfk",
        "codec_opus_24k_jfk": "clean_jfk",
        "wideband_hiss_jfk": "clean_jfk",
        "noisy_babble_10db_jfk": "clean_jfk",
        "noisy_white_10db_tts_en": "clean_tts_en",
    }
    calib_clips = {}
    for name in calib.split(","):
        if name in clips:
            x = eu.decode_bytes(clips[name])[: int(calib_seconds * 48000)]
            calib_clips[name] = _wav_bytes(x)
    cfg = json.loads(config) if config else {
        "name": "ssd_h64_c64_sortdt", "headdim": 64, "chunk_size": 64,
        "agg": "mean", "group": "sort_dt", "pad_mode": 0}
    t0 = time.time()
    res = run_calibrate.remote(clips, clean_refs, calib_clips, cfg, steps=steps,
                               lr=lr, save_dir=out_name)
    print(f"[calib_main] wall {time.time() - t0:.1f}s")
    out = WORK_DIR / f"{out_name}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res)
    print(f"[calib_main] wrote {out}")


@app.local_entrypoint()
def ft_main(clips_dir: str, train_dir: str, out_name: str = "ft1", config: str = "",
            steps: int = 300, lr: float = 5e-5, scan_lr: float = 2e-4,
            batch_size: int = 1, crop_seconds: float = 2.0, eval_every: int = 100,
            eval_subset: str = ""):
    d = Path(clips_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    clips = {}
    for name, meta in manifest.items():
        if name == "bench600":
            continue
        p = d / meta["file"]
        if p.is_file():
            clips[name] = p.read_bytes()
    clean_refs = {
        "noisy_white_5db_jfk": "clean_jfk",
        "noisy_white_15db_jfk": "clean_jfk",
        "noisy_pink_10db_jfk": "clean_jfk",
        "reverb_rt60_0.6_jfk": "clean_jfk",
        "clipped_jfk": "clean_jfk",
        "codec_mp3_64k_jfk": "clean_jfk",
        "codec_opus_24k_jfk": "clean_jfk",
        "wideband_hiss_jfk": "clean_jfk",
        "noisy_babble_10db_jfk": "clean_jfk",
        "noisy_white_10db_tts_en": "clean_tts_en",
    }
    train_clips = {p.name: p.read_bytes() for p in sorted(Path(train_dir).glob("*.wav"))}
    cfg = json.loads(config) if config else {
        "name": "ssd_h64_c64_sortdt", "headdim": 64, "chunk_size": 64,
        "agg": "mean", "group": "sort_dt", "pad_mode": 0}
    t0 = time.time()
    res = run_finetune.remote(train_clips, clips, clean_refs, cfg, steps=steps,
                              lr=lr, scan_lr=scan_lr, batch_size=batch_size,
                              crop_seconds=crop_seconds, save_dir=out_name,
                              eval_every=eval_every, eval_subset=eval_subset)
    print(f"[ft_main] wall {time.time() - t0:.1f}s")
    out = WORK_DIR / f"{out_name}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res)
    print(f"[ft_main] wrote {out}")


@app.local_entrypoint()
def e2e_main(input: str, output: str, which: str = "prod", config: str = "",
             sr: int = 48000, window: float = 0.0, hop: float = 0.0,
             out_fmt: str = "flac"):
    src = Path(input)
    dst = Path(output)
    cfg = json.loads(config) if config else None
    data = src.read_bytes()
    t0 = time.time()
    stream = E2E().run_stream.remote_gen(
        audio=data, suffix=src.suffix.lower() or ".wav", sr=sr, window=window, hop=hop,
        silence_skip=True, mono=False, amp="bf16", out_fmt=out_fmt,
        which=which, config=cfg)
    events = []
    size = 0
    with open(dst, "wb") as fh:
        for item in stream:
            if isinstance(item, str):
                events.append(json.loads(item))
            else:
                _, _, _, chunk = item
                fh.write(chunk)
                size += len(chunk)
    wall = time.time() - t0
    res = {"which": which, "config": cfg, "wall_s": round(wall, 2), "out_bytes": size,
           "events": events}
    print(json.dumps(res, indent=1))
    out = WORK_DIR / f"e2e_{which}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))

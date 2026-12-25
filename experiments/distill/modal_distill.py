#!/usr/bin/env python3
"""Distillation feasibility run for a pruned SEMamba student.

    python -m modal run experiments/distill/modal_distill.py::distill_main \
        --student blocks15 --steps 200 --batch-size 2 --clip-s 3.0 --run d1

Teacher = production checkpoint (bf16 autocast, stock mamba_ssm path).
Student = zero-shot pruned checkpoint (or random init) with mamba_ssm.Mamba
modules so the scan has a backward pass. Training data = the disjoint TTS
voices in /eval/eval_set/train_clean with on-the-fly noise/reverb/clip/
band-limit augmentation. Loss = output distillation against the teacher
(compressed magnitude + complex + waveform L1). Held-out quality is measured
on the same eval set as the zero-shot sweep, against clean ground truth and
against the teacher output.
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

app = modal.App("reuse-distill-train")
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
evals = modal.Volume.from_name("reus72-eval", create_if_missing=True)

TORCH_VERSION = "2.5.1"
_WEIGHTS = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
if not (_WEIGHTS / "model.safetensors").exists():
    _WEIGHTS = ROOT / "weights"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools",
                 "scipy", "soundfile", "pesq", "pystoi")
    .pip_install("transformers==4.44.2")
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .run_commands('python -c "import causal_conv1d, mamba_ssm, pesq, pystoi; print(\'ok\')"')
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "arch.py", remote_path="/root/arch.py")
    .add_local_file(HERE / "metrics.py", remote_path="/root/metrics.py")
    .add_local_file(HERE / "make_eval_set.py", remote_path="/root/make_eval_set.py")
)

EVAL_DIR = "/eval/eval_set"
OUT_DIR = "/eval/distill"


def _build_trainable(cfg: dict, sd: dict | None = None, device: str = "cuda"):
    from reuse_core.pytorch_model import SEMamba
    from mamba_ssm import Mamba
    model = SEMamba(cfg)
    for blk in model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            for attr in ("forward_blocks", "backward_blocks"):
                old = getattr(mb, attr)
                new = Mamba(d_model=old.d_model, d_state=old.d_state,
                            d_conv=old.d_conv, expand=old.d_inner // old.d_model)
                setattr(mb, attr, new)
    if sd is not None:
        model.load_state_dict(sd, strict=True)
    return model.to(device)


def _decode(path: str):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def _augment(x, rng):
    import numpy as np
    from make_eval_set import (_white_noise, _pink_noise, _reverb, _clip,
                               _band_limit, _mic_eq, _add_noise)
    n = len(x)
    if rng.random() < 0.5:
        noise = _white_noise(n, rng) if rng.random() < 0.5 else _pink_noise(n, rng)
        x = _add_noise(x, noise, float(rng.uniform(0.0, 20.0)))
    if rng.random() < 0.3:
        x = _reverb(x, rng, float(rng.uniform(0.2, 0.8)))
    if rng.random() < 0.2:
        x = _clip(x, float(rng.uniform(0.3, 0.8)))
    if rng.random() < 0.2:
        x = _band_limit(x, 8000 if rng.random() < 0.5 else 16000)
    if rng.random() < 0.15:
        x = _mic_eq(x)
    x = x * float(rng.uniform(0.5, 1.5))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _crop(x, n, rng):
    import numpy as np
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    off = int(rng.integers(0, max(1, len(x) - n + 1)))
    return x[off:off + n].copy()


def _waveform(mag, pha, n_fft, hop, win, length):
    import torch
    m = torch.expm1(torch.relu(mag.clamp(-5.0, 5.0)))
    com = torch.complex(m * torch.cos(pha), m * torch.sin(pha))
    window = torch.hann_window(win, device=mag.device, dtype=torch.float32)
    return torch.istft(com, n_fft, hop_length=hop, win_length=win, window=window,
                       center=True, length=length)


@app.function(image=image, gpu="L40S", timeout=3600, volumes={"/kernel": kernels, "/eval": evals})
def distill(student: str = "blocks15", steps: int = 200, batch_size: int = 2,
            clip_s: float = 3.0, lr: float = 5e-4, eval_every: int = 50,
            seed: int = 0, init: str = "pruned", run: str = "d1",
            grad_checkpoint: bool = False, train_sr: int = 48000,
            amp: str = "bf16", loss_mode: str = "full", detach_phase: bool = False,
            skip_nonfinite: bool = True, lr_schedule: str = "cosine", warmup: int = 10) -> dict:
    sys.path.insert(0, "/root")
    import contextlib
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file
    from arch import VARIANTS, prune_state_dict, load_config, param_count, scan_work
    from reuse_core.stft import mag_phase_stft, scaled_stft_cfg
    from metrics import si_sdr, lsd, pesq_wb, stoi_score

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = load_config("/root/weights/config.json")
    sd = load_file("/root/weights/model.safetensors")
    if student == "prod":
        scfg, ssd = cfg, sd
    else:
        scfg, ssd = prune_state_dict(sd, cfg, VARIANTS[student])
    teacher = _build_trainable(cfg, sd).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if init == "pruned":
        model = _build_trainable(scfg, ssd)
    else:
        model = _build_trainable(scfg, None)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[distill] student={student} init={init} params={n_params:,} "
          f"scan_work={scan_work(scfg)}", flush=True)

    train_files = sorted(Path(EVAL_DIR, "train_clean").glob("*.wav"))
    train_clips = [_decode(str(p)) for p in train_files]
    print(f"[distill] train clips {len(train_clips)} total {sum(len(c) for c in train_clips)/48000:.1f}s", flush=True)

    manifest = json.loads(Path(EVAL_DIR, "manifest.json").read_text())
    eval_conds = {"clean", "noisy_white_5db", "reverb_0.5s", "codec_mp3_32k"}
    eval_files = [f for f in manifest["files"]
                  if f["has_clean_gt"] and f["condition"] in eval_conds]
    eval_data = []
    for f in eval_files:
        clean = _decode(str(Path(EVAL_DIR, f["clean"])))
        noisy = _decode(str(Path(EVAL_DIR, f["degraded"])))
        eval_data.append((f["id"], f["condition"], clean, noisy))
    print(f"[distill] eval files {len(eval_data)}", flush=True)

    n_fft, hop, win = scaled_stft_cfg(48000)
    tr_fft, tr_hop, tr_win = scaled_stft_cfg(train_sr)
    n_crop = int(round(clip_s * 48000))
    n_samples = int(round(clip_s * train_sr))

    def teacher_out(noisy):
        t = torch.tensor(noisy[None], device="cuda", dtype=torch.float32)
        mag, pha = mag_phase_stft(t, 48000)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mt, pt, _ = teacher(mag, pha)
        return mt.float(), pt.float()

    # cache teacher outputs for the held-out eval set (production reference)
    eval_teacher = [teacher_out(noisy) for _, _, _, noisy in eval_data]

    def _agg(rows, keys):
        out = {"n": len(rows)}
        for key in keys:
            xs = [r[key] for r in rows if r[key] == r[key]]
            if not xs:
                continue
            worst = max(xs) if key.startswith("lsd") else min(xs)
            out[key] = {"mean": round(float(sum(xs) / len(xs)), 3),
                        "worst": round(float(worst), 3)}
        return out

    base_keys = ("si_sdr_clean", "lsd_clean", "si_sdr_teacher", "lsd_teacher")
    full_keys = base_keys + ("pesq_clean", "stoi_clean", "pesq_teacher", "stoi_teacher")

    def evaluate(full: bool = False):
        model.eval()
        rows = []
        with torch.no_grad():
            for (cid, cond, clean, noisy), (mt, pt) in zip(eval_data, eval_teacher):
                t = torch.tensor(noisy[None], device="cuda", dtype=torch.float32)
                mag, pha = mag_phase_stft(t, 48000)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ms, ps, _ = model(mag, pha)
                ms, ps = ms.float(), ps.float()
                ws = _waveform(ms, ps, n_fft, hop, win, len(noisy)).cpu().numpy()[0]
                wt = _waveform(mt, pt, n_fft, hop, win, len(noisy)).cpu().numpy()[0]
                rec = {"id": cid, "condition": cond,
                       "si_sdr_clean": si_sdr(ws, clean), "lsd_clean": lsd(ws, clean),
                       "si_sdr_teacher": si_sdr(ws, wt), "lsd_teacher": lsd(ws, wt)}
                if full:
                    rec.update({"pesq_clean": pesq_wb(ws, clean), "stoi_clean": stoi_score(ws, clean),
                                "pesq_teacher": pesq_wb(ws, wt), "stoi_teacher": stoi_score(ws, wt)})
                rows.append(rec)
        model.train()
        return _agg(rows, full_keys if full else base_keys), rows

    # production (teacher) baseline on the same eval subset
    t_rows = []
    for (cid, cond, clean, noisy), (mt, pt) in zip(eval_data, eval_teacher):
        wt = _waveform(mt, pt, n_fft, hop, win, len(noisy)).cpu().numpy()[0]
        t_rows.append({"id": cid, "condition": cond,
                       "si_sdr_clean": si_sdr(wt, clean), "lsd_clean": lsd(wt, clean),
                       "pesq_clean": pesq_wb(wt, clean), "stoi_clean": stoi_score(wt, clean)})
    teacher_baseline = _agg(t_rows, ("si_sdr_clean", "lsd_clean", "pesq_clean", "stoi_clean"))
    print(f"[distill] teacher baseline {json.dumps(teacher_baseline)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    out_root = Path(OUT_DIR, run)
    out_root.mkdir(parents=True, exist_ok=True)
    history = []
    step_times = []
    skipped = 0
    t_train0 = time.perf_counter()
    for step in range(1, steps + 1):
        if lr_schedule == "cosine":
            w = min(1.0, step / max(1, warmup))
            c = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
            for g in opt.param_groups:
                g["lr"] = lr * w * c
        xs = []
        for _ in range(batch_size):
            clip = train_clips[int(rng.integers(0, len(train_clips)))]
            crop = _crop(clip, n_crop, rng)
            aug = _augment(crop, rng)
            if train_sr != 48000:
                from scipy import signal as _sig
                g = int(np.gcd(48000, train_sr))
                aug = _sig.resample_poly(aug, train_sr // g, 48000 // g).astype(np.float32)
            xs.append(aug)
        x = torch.tensor(np.stack(xs), device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mag, pha = mag_phase_stft(x, train_sr)
        ac = (torch.autocast("cuda", dtype=torch.bfloat16) if amp == "bf16"
              else contextlib.nullcontext())
        with torch.no_grad(), ac:
            mt, pt, _ = teacher(mag, pha)
        with ac:
            ms, ps, _ = model(mag, pha)
        mt, pt, ms, ps = mt.float(), pt.float(), ms.float(), ps.float()
        ps_l = ps.detach() if detach_phase else ps
        l_mag = F.l1_loss(ms, mt)
        l_c = (F.l1_loss(ms * torch.cos(ps_l), mt * torch.cos(pt))
               + F.l1_loss(ms * torch.sin(ps_l), mt * torch.sin(pt)))
        if loss_mode == "full":
            l_wav = F.l1_loss(_waveform(ms, ps_l, tr_fft, tr_hop, tr_win, n_samples),
                              _waveform(mt, pt, tr_fft, tr_hop, tr_win, n_samples))
            loss = l_mag + l_c + 0.5 * l_wav
        elif loss_mode == "mag":
            l_wav = torch.zeros((), device=ms.device)
            loss = l_mag
        else:
            l_wav = torch.zeros((), device=ms.device)
            loss = l_mag + l_c
        opt.zero_grad(set_to_none=True)
        finite = bool(torch.isfinite(loss))
        if finite:
            loss.backward()
            finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if finite:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        else:
            skipped += 1
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        rec = {"step": step, "loss": round(float(loss), 4) if finite else "nan",
               "l_mag": round(float(l_mag), 4) if finite else "nan",
               "l_c": round(float(l_c), 4) if finite else "nan",
               "l_wav": round(float(l_wav), 4) if finite else "nan",
               "step_s": round(dt, 3), "skipped": not finite,
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        if step % 10 == 0 or step == 1:
            print(f"[distill] {rec}", flush=True)
        if step % eval_every == 0 or step == steps:
            ev, rows = evaluate(full=(step == steps))
            rec["eval"] = ev
            history.append(rec)
            print(f"[distill] step {step} eval {json.dumps(ev)}", flush=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                      str(out_root / f"step_{step}.safetensors"))
            (out_root / "config.json").write_text(json.dumps(scfg, indent=2))
            (out_root / "metrics.json").write_text(json.dumps(
                {"run": run, "student": student, "init": init, "steps": steps,
                 "batch_size": batch_size, "clip_s": clip_s, "lr": lr, "train_sr": train_sr,
                 "amp": amp, "loss_mode": loss_mode, "detach_phase": detach_phase,
                 "skipped": skipped,
                 "params": n_params, "scan_work": scan_work(scfg),
                 "teacher_baseline": teacher_baseline,
                 "history": history, "last_rows": rows}, indent=2))
            evals.commit()
    total_s = time.perf_counter() - t_train0
    audio_s = steps * batch_size * clip_s
    mean_step = float(np.mean(step_times[1:])) if len(step_times) > 1 else step_times[0]
    res = {
        "run": run, "student": student, "init": init, "steps": steps,
        "train_sr": train_sr, "amp": amp, "loss_mode": loss_mode,
        "detach_phase": detach_phase, "skipped": skipped,
        "params": n_params, "scan_work": scan_work(scfg),
        "total_s": round(total_s, 1), "mean_step_s": round(mean_step, 3),
        "audio_s_per_s": round(audio_s / total_s, 3),
        "gpu_hours_per_1000h_audio": round(1000.0 / (audio_s / total_s), 1),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "teacher_baseline": teacher_baseline,
        "history": history,
    }
    (out_root / "summary.json").write_text(json.dumps(res, indent=2))
    evals.commit()
    return res


@app.function(image=image, gpu="L40S", timeout=1200, volumes={"/kernel": kernels, "/eval": evals})
def throughput(student: str = "prod", steps: int = 3, batch_size: int = 1,
               clip_s: float = 2.0, sr: int = 48000) -> dict:
    """Measure forward+backward throughput (and teacher forward) for a model."""
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from arch import VARIANTS, prune_state_dict, load_config
    from reuse_core.stft import mag_phase_stft, scaled_stft_cfg

    cfg = load_config("/root/weights/config.json")
    sd = load_file("/root/weights/model.safetensors")
    scfg, ssd = (cfg, sd) if student == "prod" else prune_state_dict(sd, cfg, VARIANTS[student])
    teacher = _build_trainable(cfg, sd).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = _build_trainable(scfg, ssd)
    model.train()
    n = int(round(clip_s * sr))
    x = torch.randn(batch_size, n, device="cuda") * 0.1
    mag, pha = mag_phase_stft(x, sr)
    # teacher forward timing
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        mt, pt, _ = teacher(mag, pha)
    torch.cuda.synchronize()
    t_teacher = time.perf_counter() - t0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ms, ps, _ = model(mag, pha)
        loss = F.l1_loss(ms.float(), mt.float()) + F.l1_loss(ps.float(), pt.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return {"student": student, "batch_size": batch_size, "clip_s": clip_s, "sr": sr,
            "teacher_fwd_s": round(t_teacher, 3),
            "step_s_median": round(float(np.median(times)), 3),
            "step_s": [round(t, 3) for t in times],
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


@app.local_entrypoint()
def distill_main(student: str = "blocks15", steps: int = 200, batch_size: int = 2,
                 clip_s: float = 3.0, lr: float = 5e-4, eval_every: int = 50,
                 seed: int = 0, init: str = "pruned", run: str = "d1", train_sr: int = 48000,
                 amp: str = "bf16", loss_mode: str = "full", detach_phase: bool = False,
                 skip_nonfinite: bool = True, lr_schedule: str = "cosine", warmup: int = 10):
    res = distill.remote(student, steps, batch_size, clip_s, lr, eval_every, seed, init, run,
                         train_sr=train_sr, amp=amp, loss_mode=loss_mode,
                         detach_phase=detach_phase, skip_nonfinite=skip_nonfinite,
                         lr_schedule=lr_schedule, warmup=warmup)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def throughput_main(student: str = "prod", steps: int = 3, batch_size: int = 1, clip_s: float = 2.0, sr: int = 48000):
    res = throughput.remote(student, steps, batch_size, clip_s, sr)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def throughput_sweep_main():
    configs = [
        ("prod", 1, 2.0, 48000),
        ("prod", 2, 3.0, 16000),
        ("blocks15", 1, 2.0, 48000),
        ("blocks15", 2, 3.0, 48000),
        ("blocks15", 2, 3.0, 16000),
        ("dinner128", 1, 2.0, 48000),
        ("blocks15_dinner128", 1, 2.0, 48000),
        ("blocks15_dinner128", 2, 3.0, 48000),
        ("blocks15_dinner128", 2, 3.0, 16000),
    ]
    out = []
    for student, bs, clip_s, sr in configs:
        try:
            r = throughput.remote(student, 3, bs, clip_s, sr)
        except Exception as e:
            r = {"student": student, "batch_size": bs, "clip_s": clip_s, "sr": sr,
                 "error": f"{type(e).__name__}: {e}"}
        out.append(r)
        print(json.dumps(r), flush=True)
    print("SWEEP_JSON=" + json.dumps(out))

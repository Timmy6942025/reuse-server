#!/usr/bin/env python3
"""Modal harness: evaluate zero-shot architecture variants against production.

    # upload the eval set once (local):
    #   modal volume put reus72-eval ~/.capy/work/reus-72/eval_set /eval_set
    python -m modal run experiments/distill/modal_eval.py::eval_main --candidates prod,blocks15,dinner128 --run r1
    python -m modal run experiments/distill/modal_eval.py::score_main --run r1 --candidates prod,blocks15,dinner128
    python -m modal run experiments/distill/modal_eval.py::listen_main --run r1 --candidates prod,blocks15
    python -m modal run experiments/distill/modal_eval.py::e2e_main --candidate prod --wav ~/.capy/work/reus-72/bench600.wav

Every candidate is scored on the same held-out files with the same settings
(48 kHz, bf16, single model pass per clip; production checkpoint sliced
zero-shot). Metrics are computed against clean ground truth (TTS clips) and
against the production output (all clips), and reported with worst-case values.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-distill-eval")
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
evals = modal.Volume.from_name("reus72-eval", create_if_missing=True)

CUDA_VERSION = "12.4.1"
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
)

EVAL_DIR = "/eval/eval_set"
OUT_DIR = "/eval/out"


def _shapes_match_prod(cfg: dict) -> bool:
    mc = cfg["model_cfg"]
    return (mc["hid_feature"] == 64 and int(mc["expand"] * mc["hid_feature"]) == 256
            and mc["d_state"] == 16)


def _make_enhancer(name: str, cfg: dict, sd: dict, stock: bool = False):
    sys.path.insert(0, "/root")
    from server_cuda import CudaEnhancer
    from arch import VARIANTS, prune_state_dict
    if name == "prod":
        ncfg, nsd = cfg, sd
        d = "/root/weights"
    else:
        ncfg, nsd = prune_state_dict(sd, cfg, VARIANTS[name])
        d = tempfile.mkdtemp(prefix=f"cand_{name}_")
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(ncfg, f)
        from safetensors.torch import save_file
        save_file(nsd, os.path.join(d, "model.safetensors"))
    if stock or not _shapes_match_prod(ncfg):
        # width-pruned shapes need rebuilt kernels; measure them on the stock path
        os.environ["REUSE_SCAN_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_LN_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_CONV_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_SCAN"] = "0"
    else:
        for k in ("REUSE_SCAN_SO", "REUSE_FUSED_LN_SO", "REUSE_FUSED_CONV_SO", "REUSE_FUSED_SCAN"):
            os.environ.pop(k, None)
    return CudaEnhancer(weights_dir=d, amp="bf16", pad_mode=3)


def _decode(path: str):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 48000, (path, sr)
    return x


def _save(path: str, x) -> None:
    import soundfile as sf
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, x.astype("float32"), 48000, subtype="FLOAT")


@app.function(image=image, gpu="L40S", timeout=3600, volumes={"/kernel": kernels, "/eval": evals})
def eval_candidates(candidates: list[str], run: str, stock: bool = False,
                    repeats: int = 5, save_outputs: bool = True) -> dict:
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from arch import load_config, prune_state_dict, VARIANTS, param_count, scan_work
    from reuse_core.stft import mag_phase_stft

    manifest = json.loads(Path(EVAL_DIR, "manifest.json").read_text())
    cfg = load_config("/root/weights/config.json")
    sd = load_file("/root/weights/model.safetensors")
    names = list(dict.fromkeys(["prod"] + candidates))
    out_root = Path(OUT_DIR, run)
    out_root.mkdir(parents=True, exist_ok=True)

    bench = _decode(str(Path(EVAL_DIR, "bench30.wav")))
    bench_t = torch.tensor(bench[None], device="cuda", dtype=torch.float32)
    mag_b, pha_b = mag_phase_stft(bench_t, 48000)

    results = {}
    for name in names:
        t0 = time.time()
        try:
            enh = _make_enhancer(name, cfg, sd, stock=stock)
        except Exception as e:
            results[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        build_s = time.time() - t0
        ncfg = cfg if name == "prod" else prune_state_dict(sd, cfg, VARIANTS[name])[0]
        nsd = sd if name == "prod" else prune_state_dict(sd, cfg, VARIANTS[name])[1]
        info = {"params": param_count(nsd), "scan_work": scan_work(ncfg),
                "build_s": round(build_s, 2), "stock": stock or not _shapes_match_prod(ncfg),
                "fused_ln": enh.fused_ln is not None, "fused_conv": enh.fused_conv is not None,
                "patched_scan": bool(enh.patched_scan)}
        # warmup
        for _ in range(2):
            enh(bench, 48000)
        torch.cuda.synchronize()
        # full-window timing
        times = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            enh(bench, 48000)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        # model-only (blocks) timing (inference_mode: no autograd graph)
        block_times = []
        fused_arg = enh._fused_arg()
        for _ in range(repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode(), enh._autocast():
                enh.model(mag_b, pha_b, fused=fused_arg)
            torch.cuda.synchronize()
            block_times.append(time.perf_counter() - t)
        torch.cuda.reset_peak_memory_stats()
        enh(bench, 48000)
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        info.update({
            "window_s_median": round(float(np.median(times)), 4),
            "window_s_min": round(float(np.min(times)), 4),
            "window_s_max": round(float(np.max(times)), 4),
            "blocks_s_median": round(float(np.median(block_times)), 4),
            "peak_gpu_gb": round(peak_gb, 2),
            "window_repeats": repeats,
        })
        # quality outputs on every held-out file
        file_times = []
        if save_outputs:
            for f in manifest["files"]:
                x = _decode(str(Path(EVAL_DIR, f["degraded"])))
                torch.cuda.synchronize()
                t = time.perf_counter()
                y = enh(x, 48000)
                torch.cuda.synchronize()
                file_times.append(time.perf_counter() - t)
                _save(str(out_root / name / f"{f['id']}.wav"), y)
            info["files_s_median"] = round(float(np.median(file_times)), 4)
            info["files_s_total"] = round(float(np.sum(file_times)), 2)
        results[name] = info
        print(f"[eval] {name}: {info}", flush=True)
        del enh
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    (out_root / "timing.json").write_text(json.dumps(results, indent=2))
    evals.commit()
    return results


def _score_one(args):
    run, cand, f, prod_name = args
    sys.path.insert(0, "/root")
    import numpy as np
    from metrics import all_metrics
    out_root = Path(OUT_DIR, run)
    cand_out = _decode(str(out_root / cand / f"{f['id']}.wav"))
    prod_out = _decode(str(out_root / prod_name / f"{f['id']}.wav"))
    rec = {"id": f["id"], "clip": f["clip"], "condition": f["condition"],
           "has_clean_gt": f["has_clean_gt"],
           "vs_prod": None if cand == prod_name else all_metrics(cand_out, prod_out)}
    if f["has_clean_gt"]:
        clean = _decode(str(Path(EVAL_DIR, f["clean"])))
        noisy = _decode(str(Path(EVAL_DIR, f["degraded"])))
        rec["vs_clean"] = all_metrics(cand_out, clean)
        rec["input_vs_clean"] = all_metrics(noisy, clean)
    return cand, rec


@app.function(image=image, cpu=8, timeout=3600, volumes={"/kernel": kernels, "/eval": evals})
def score_run(run: str, candidates: list[str], prod_name: str = "prod") -> dict:
    import multiprocessing as mp
    manifest = json.loads(Path(EVAL_DIR, "manifest.json").read_text())
    names = list(dict.fromkeys([prod_name] + candidates))
    tasks = [(run, c, f, prod_name) for c in names for f in manifest["files"]]
    with mp.Pool(8) as pool:
        rows = pool.map(_score_one, tasks, chunksize=8)
    per = {c: [] for c in names}
    for c, rec in rows:
        per[c].append(rec)

    def agg(recs, key):
        vals = [(r["id"], r[key]) for r in recs if r.get(key) is not None]
        if not vals:
            return None
        out = {}
        for m in ("si_sdr", "lsd", "pesq", "stoi"):
            pairs = [(rid, v[m]) for rid, v in vals if v.get(m) == v.get(m)]
            if not pairs:
                continue
            xs = [p[1] for p in pairs]
            worst_i = xs.index(min(xs) if m != "lsd" else max(xs))
            out[m] = {"mean": round(float(sum(xs) / len(xs)), 3),
                      "worst": round(float(xs[worst_i]), 3),
                      "worst_id": pairs[worst_i][0]}
        return out

    summary = {}
    for c in names:
        recs = per[c]
        conds = {}
        for cond in manifest["conditions"]:
            cr = [r for r in recs if r["condition"] == cond]
            conds[cond] = {"vs_clean": agg(cr, "vs_clean"), "vs_prod": agg(cr, "vs_prod")}
        summary[c] = {
            "overall": {"vs_clean": agg(recs, "vs_clean"), "vs_prod": agg(recs, "vs_prod")},
            "conditions": conds,
        }
    # production's own vs_clean baseline and input baseline
    summary["_input_baseline"] = {
        "overall": {"vs_clean": agg(per[prod_name], "input_vs_clean")},
        "conditions": {cond: {"vs_clean": agg([r for r in per[prod_name] if r["condition"] == cond],
                                               "input_vs_clean")}
                       for cond in manifest["conditions"]},
    }
    full = {"run": run, "candidates": names, "summary": summary, "per_file": per}
    (Path(OUT_DIR, run) / "metrics.json").write_text(json.dumps(full, indent=2))
    evals.commit()
    return {"run": run, "summary": summary}


@app.function(image=image, cpu=2, timeout=600, volumes={"/eval": evals})
def export_listening(run: str, candidates: list[str], ids: list[str]) -> dict:
    import soundfile as sf
    manifest = json.loads(Path(EVAL_DIR, "manifest.json").read_text())
    by_id = {f["id"]: f for f in manifest["files"]}
    out_root = Path("/eval/listening", run)
    written = []
    for cid in ids:
        f = by_id[cid]
        clean = _decode(str(Path(EVAL_DIR, f["clean"])))
        noisy = _decode(str(Path(EVAL_DIR, f["degraded"])))
        for tag, x in (("clean", clean), ("noisy", noisy)):
            p = out_root / "reference" / f"{cid}__{tag}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p), x, 48000, subtype="PCM_16")
            written.append(str(p))
        for c in candidates:
            p = out_root / c / f"{cid}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            x = _decode(str(Path(OUT_DIR, run, c, f"{cid}.wav")))
            sf.write(str(p), x, 48000, subtype="PCM_16")
            written.append(str(p))
    evals.commit()
    return {"written": len(written), "root": str(out_root)}


@app.function(image=image, gpu="L40S", timeout=1800, volumes={"/kernel": kernels, "/eval": evals})
def eval_checkpoint(ckpt_dir: str, candidate: str, run: str, stock: bool = False,
                    repeats: int = 5) -> dict:
    """Evaluate a saved distilled checkpoint on the full held-out set."""
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from server_cuda import CudaEnhancer

    src = Path(ckpt_dir)
    cfg = json.loads((src / "config.json").read_text())
    d = tempfile.mkdtemp(prefix=f"ckpt_{candidate}_")
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    from safetensors.torch import load_file, save_file
    ckpt = src / "model.safetensors"
    if not ckpt.is_file():
        cands = sorted(src.glob("step_*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
        ckpt = cands[-1]
    sd = load_file(str(ckpt))
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(d, "model.safetensors"))
    if stock or not _shapes_match_prod(cfg):
        os.environ["REUSE_SCAN_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_LN_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_CONV_SO"] = "/nonexistent"
        os.environ["REUSE_FUSED_SCAN"] = "0"
    else:
        for k in ("REUSE_SCAN_SO", "REUSE_FUSED_LN_SO", "REUSE_FUSED_CONV_SO", "REUSE_FUSED_SCAN"):
            os.environ.pop(k, None)
    enh = CudaEnhancer(weights_dir=d, amp="bf16", pad_mode=3)
    manifest = json.loads(Path(EVAL_DIR, "manifest.json").read_text())
    bench = _decode(str(Path(EVAL_DIR, "bench30.wav")))
    for _ in range(2):
        enh(bench, 48000)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        enh(bench, 48000)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    out_root = Path(OUT_DIR, run)
    if not (out_root / "prod").exists() and Path(OUT_DIR, "sweep", "prod").exists():
        import shutil
        shutil.copytree(Path(OUT_DIR, "sweep", "prod"), out_root / "prod")
    file_times = []
    for f in manifest["files"]:
        x = _decode(str(Path(EVAL_DIR, f["degraded"])))
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = enh(x, 48000)
        torch.cuda.synchronize()
        file_times.append(time.perf_counter() - t)
        _save(str(out_root / candidate / f"{f['id']}.wav"), y)
    info = {"params": sum(v.numel() for v in sd.values()),
            "stock": stock or not _shapes_match_prod(cfg),
            "fused_ln": enh.fused_ln is not None, "fused_conv": enh.fused_conv is not None,
            "patched_scan": bool(enh.patched_scan),
            "window_s_median": round(float(np.median(times)), 4),
            "files_s_total": round(float(np.sum(file_times)), 2)}
    (out_root / f"timing_{candidate}.json").write_text(json.dumps({candidate: info}, indent=2))
    evals.commit()
    return info


@app.function(image=image, gpu="L40S", timeout=900, volumes={"/kernel": kernels, "/eval": evals})
def profile_ops() -> dict:
    """Operator-level CUDA time breakdown for one 30 s / 48 kHz bf16 window."""
    sys.path.insert(0, "/root")
    import torch
    from server_cuda import CudaEnhancer

    bench = _decode(str(Path(EVAL_DIR, "bench30.wav")))
    out = {}
    for mode in ("fused", "stock"):
        if mode == "stock":
            for k in ("REUSE_SCAN_SO", "REUSE_FUSED_LN_SO", "REUSE_FUSED_CONV_SO"):
                os.environ[k] = "/nonexistent"
            os.environ["REUSE_FUSED_SCAN"] = "0"
        else:
            for k in ("REUSE_SCAN_SO", "REUSE_FUSED_LN_SO", "REUSE_FUSED_CONV_SO", "REUSE_FUSED_SCAN"):
                os.environ.pop(k, None)
        enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        enh(bench, 48000)
        torch.cuda.synchronize()
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            enh(bench, 48000)
            torch.cuda.synchronize()
        rows = []
        for ev in prof.key_averages():
            cuda_us = getattr(ev, "self_device_time_total", None)
            if cuda_us is None:
                cuda_us = getattr(ev, "self_cuda_time_total", 0)
            if cuda_us and cuda_us > 0:
                rows.append({"op": ev.key[:90], "count": ev.count,
                             "cuda_ms": round(cuda_us / 1000.0, 2),
                             "cpu_ms": round(getattr(ev, "self_cpu_time_total", 0) / 1000.0, 2)})
        rows.sort(key=lambda r: -r["cuda_ms"])
        out[mode] = rows[:35]
    return out


@app.function(image=image, gpu="L40S", timeout=900, volumes={"/kernel": kernels, "/eval": evals})
def block_importance(n_clips: int = 6) -> dict:
    """Per-block relative contribution on calibration clips (train voices)."""
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from server_cuda import CudaEnhancer

    for k in ("REUSE_SCAN_SO", "REUSE_FUSED_LN_SO", "REUSE_FUSED_CONV_SO"):
        os.environ[k] = "/nonexistent"
    os.environ["REUSE_FUSED_SCAN"] = "0"
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=0)
    model = enh.model
    clips = sorted(Path(EVAL_DIR, "train_clean").glob("*.wav"))[:n_clips]
    stats = {i: {"rel": [], "ratio": []} for i in range(len(model.TSMamba))}
    handles = []
    for i, blk in enumerate(model.TSMamba):
        def hook(mod, inp, out, i=i):
            x = inp[0].float()
            y = out.float()
            nx = float(x.norm())
            stats[i]["rel"].append(float((y - x).norm()) / max(nx, 1e-9))
            stats[i]["ratio"].append(float(y.norm()) / max(nx, 1e-9))
        handles.append(blk.register_forward_hook(hook))
    for p in clips:
        x = _decode(str(p))
        enh(x, 48000)
    for h in handles:
        h.remove()
    out = []
    for i in range(len(model.TSMamba)):
        out.append({"block": i,
                    "rel_change": round(float(np.mean(stats[i]["rel"])), 4),
                    "norm_ratio": round(float(np.mean(stats[i]["ratio"])), 4)})
    ranked = sorted(out, key=lambda r: r["rel_change"])
    return {"per_block": out, "ranked_low_to_high": [r["block"] for r in ranked]}


@app.function(image=image, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def e2e_run(candidate: str, wav_bytes: bytes, window: float = 30.0, hop: float = 15.0,
            out_fmt: str = "flac") -> dict:
    sys.path.insert(0, "/root")
    import torch
    from safetensors.torch import load_file
    from arch import load_config
    import pipeline

    cfg = load_config("/root/weights/config.json")
    sd = load_file("/root/weights/model.safetensors")
    t0 = time.perf_counter()
    enh = _make_enhancer(candidate, cfg, sd, stock=False)
    build_s = time.perf_counter() - t0
    # warm up the kernels once (production app does this in @modal.enter)
    import numpy as np
    warm = (0.05 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)).astype(np.float32)
    enh(warm, 48000)
    torch.cuda.synchronize()

    gpu_time = {"s": 0.0, "calls": 0}

    class Timed:
        def __call__(self, wav, sr):
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = enh(wav, sr)
            torch.cuda.synchronize()
            gpu_time["s"] += time.perf_counter() - t
            gpu_time["calls"] += 1
            return y

    events = []
    t_start = time.perf_counter()
    out = pipeline.process_audio(Timed(), wav_bytes, ".wav", 48000, window, hop, True,
                                 report=lambda stage, **kw: events.append((stage, time.perf_counter() - t_start)),
                                 out_fmt=out_fmt)
    total_s = time.perf_counter() - t_start
    return {"candidate": candidate, "build_s": round(build_s, 2),
            "process_s": round(total_s, 2), "gpu_pass_s": round(gpu_time["s"], 2),
            "gpu_calls": gpu_time["calls"], "out_bytes": len(out),
            "events": [(s, round(t, 2)) for s, t in events]}


# ------------------------------------------------------------------ local entrypoints
@app.local_entrypoint()
def eval_main(candidates: str = "prod", run: str = "r1", stock: bool = False, repeats: int = 5,
              save_outputs: bool = True):
    res = eval_candidates.remote(candidates.split(","), run, stock=stock, repeats=repeats,
                                 save_outputs=save_outputs)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def score_main(run: str = "r1", candidates: str = "prod"):
    res = score_run.remote(run, candidates.split(","))
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def listen_main(run: str = "r1", candidates: str = "prod", ids: str = ""):
    res = export_listening.remote(run, candidates.split(","), [i for i in ids.split(",") if i])
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def eval_ckpt_main(ckpt_dir: str = "", candidate: str = "student", run: str = "distill_eval",
                   stock: bool = False):
    res = eval_checkpoint.remote(ckpt_dir, candidate, run, stock=stock)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def profile_main():
    res = profile_ops.remote()
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def importance_main(n_clips: int = 6):
    res = block_importance.remote(n_clips)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def e2e_main(candidate: str = "prod", wav: str = "", window: float = 30.0, hop: float = 15.0):
    data = Path(wav).read_bytes()
    t0 = time.perf_counter()
    res = e2e_run.remote(candidate, data, window=window, hop=hop)
    wall = time.perf_counter() - t0
    res["client_wall_s"] = round(wall, 2)
    res["cost_usd_wall"] = round(wall * 1.99 / 3600.0, 4)
    res["cost_usd_gpu_pass"] = round(res["gpu_pass_s"] * 1.99 / 3600.0, 4)
    print(json.dumps(res, indent=2))

"""Stereo channel-batching A/B on L40S (REUS-79).

Measures whether feeding a stereo file's L/R channels to the model as one
batch=2 forward (instead of production's two sequential batch=1 passes) cuts
the 600 s stereo GPU pass / wall time, and checks output quality.

One ephemeral L40S container (production sm_89 kernel stack, bf16, pad_mode=3):
  1. per-window forward time at batch 1/2/4 on real 30 s stereo chunks
  2. 600 s stereo: production `process_audio` (sequential channels) vs
     `candidate.process_audio_batched` (batch=2 channels), interleaved
  3. 600 s mono control: production `process_audio`
  4. quality: real suite (20 clips, mono) fp32 reference + production +
     candidate, and 10 stereo pairs built from the real clips (L=clip i,
     R=clip i+1 at 48 kHz) fp32 reference + production + candidate

Run:
  /Users/Timothy/.capy/work/reuse-test-venv/bin/python experiments/stereo_batch/modal_bench.py
"""
from __future__ import annotations

import json
import os
import sys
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

bench_image = image if _IN_CONTAINER else (
    image.add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
         .add_local_file(ROOT / "experiments/stereo_batch/candidate.py",
                         remote_path="/root/candidate.py")
         .add_local_file(ROOT / "scripts/eval_quality.py", remote_path="/root/scripts/eval_quality.py")
         .add_local_file(ROOT / "scripts/eval_suite.py", remote_path="/root/scripts/eval_suite.py")
         .add_local_file(ROOT / "scripts/eval_suite.json", remote_path="/root/scripts/eval_suite.json")
         .add_local_file(ROOT / "scripts/fetch_eval_suite.py",
                         remote_path="/root/scripts/fetch_eval_suite.py")
         .add_local_file(ROOT / "experiments/eval/evaluate.py",
                         remote_path="/root/experiments/eval/evaluate.py")
         .add_local_file(ROOT / "experiments/hillclimb/rex.py",
                         remote_path="/root/experiments/hillclimb/rex.py")
)


@app.function(image=bench_image, gpu="L40S", timeout=1500, volumes={"/kernel": kernels})
def bench(stereo_audio: bytes, mono_audio: bytes, clips: dict, reps: int = 2):
    import hashlib
    import subprocess
    import tempfile
    import wave

    sys.path.insert(0, "/root")
    sys.path.insert(0, "/root/scripts")
    import numpy as np
    import torch

    import candidate
    import eval_quality
    from eval_quality import EVALUATE, SUITE
    from pipeline import process_audio
    from reuse_core.audio import decode_to_raw
    from server_cuda import CudaEnhancer

    t_entry = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t_load = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    t_warm = time.time()
    info = {
        "gpu": torch.cuda.get_device_name(0),
        "load_s": round(t_load - t_entry, 2),
        "warm_s": round(t_warm - t_load, 2),
        "patched_scan": bool(enh.patched_scan),
        "fused_ln": enh.fused_ln is not None,
        "has_mamba_pre": bool(getattr(enh.fused_ln, "has_mamba_pre", False)),
        "fused_conv": enh.fused_conv is not None,
        "pad_mode": enh.pad_mode,
    }
    print("KERNELS", json.dumps(info), flush=True)

    class TimedEnh:
        def __init__(self, inner):
            object.__setattr__(self, "_enh", inner)
            object.__setattr__(self, "calls", [])

        def __getattr__(self, name):
            return getattr(self._enh, name)

        def __setattr__(self, name, value):
            if name in ("_enh", "calls"):
                object.__setattr__(self, name, value)
            else:
                setattr(self._enh, name, value)

        def __call__(self, wav, sr):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = self._enh(wav, sr)
            torch.cuda.synchronize()
            self.calls.append(time.perf_counter() - t0)
            return out

    orig_enhance_batch = candidate.enhance_batch
    batch_times = []

    def timed_enhance_batch(e, chunks, sr):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_enhance_batch(e, chunks, sr)
        torch.cuda.synchronize()
        batch_times.append(time.perf_counter() - t0)
        return out

    candidate.enhance_batch = timed_enhance_batch
    timed = TimedEnh(enh)

    def run_one(fn, audio, suffix, sr, window, hop, out_path, mono, label):
        events = []
        timed.calls.clear()
        batch_times.clear()
        t0 = time.perf_counter()

        def report(stage, **kw):
            events.append((time.perf_counter() - t0, stage))

        torch.cuda.reset_peak_memory_stats()
        fn(timed, audio, suffix, sr, window, hop, True, report, "flac",
           mono=mono, out_path=out_path)
        wall = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / 1048576.0
        ev = {}
        for t, stage in events:
            ev.setdefault(stage, t)
        t_enh = ev.get("enhancing", 0.0)
        t_enc = ev.get("encoding", wall)
        t_dec = ev.get("decoding", 0.0)
        calls = list(timed.calls) if timed.calls else list(batch_times)
        rec = {
            "label": label,
            "wall_s": round(wall, 3),
            "decode_plan_s": round(t_enh - t_dec, 3),
            "gpu_pass_s": round(t_enc - t_enh, 3),
            "encode_s": round(wall - t_enc, 3),
            "model_calls": len(calls),
            "model_total_s": round(sum(calls), 3),
            "model_per_call_s": [round(x, 4) for x in calls],
            "peak_mem_mb": round(peak_mb, 1),
            "out_bytes": os.path.getsize(out_path),
        }
        print("RUN", json.dumps({k: v for k, v in rec.items() if k != "model_per_call_s"}),
              flush=True)
        return rec

    def compare_outputs(a_path, b_path, channels, lsd_s=30.0):
        def raw(path):
            r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-"],
                               capture_output=True, check=True)
            return np.frombuffer(r.stdout, dtype=np.float32)

        a32 = raw(a_path)
        b32 = raw(b_path)
        n = min(len(a32), len(b32))
        a = a32[:n].astype(np.float64)
        b = b32[:n].astype(np.float64)
        alpha = float(np.dot(a, b) / max(float(np.dot(b, b)), 1e-12))
        target = alpha * b
        err = a - target
        si = float(10 * np.log10(max(float(np.sum(target ** 2)), 1e-12)
                                 / max(float(np.sum(err ** 2)), 1e-12)))
        max_abs = float(np.abs(a - b).max())
        per_ch = []
        if channels > 1:
            aa = a.reshape(-1, channels)
            bb = b.reshape(-1, channels)
            per_ch = [float(np.abs(aa[:, c] - bb[:, c]).max()) for c in range(channels)]
        m = min(n, int(lsd_s * 48000) * channels)
        lsd_v = float(eval_quality.lsd(a32[:m].reshape(-1, channels),
                                       b32[:m].reshape(-1, channels)))
        return {
            "si_sdr": round(si, 2),
            "lsd": round(lsd_v, 3),
            "max_abs": max_abs,
            "per_channel_max_abs": per_ch,
            "sha256_equal": (hashlib.sha256(Path(a_path).read_bytes()).hexdigest()
                             == hashlib.sha256(Path(b_path).read_bytes()).hexdigest()),
        }

    d = tempfile.mkdtemp(prefix="stereo_batch_")
    stereo_path = os.path.join(d, "stereo600.flac")
    Path(stereo_path).write_bytes(stereo_audio)
    out = {"info": info, "reps": reps}

    # 1. per-window forward microbenchmark (batch 1/2/4)
    try:
        raw = os.path.join(d, "stereo_in.raw")
        _, _, n = decode_to_raw(stereo_path, raw, 48000, channels=2)
        mm = np.memmap(raw, dtype=np.float32, mode="r", shape=(n, 2))
        win = 30 * 48000
        offs = [60 * 48000, 180 * 48000, 300 * 48000]
        chunks = [(np.asarray(mm[o:o + win, 0], dtype=np.float32),
                   np.asarray(mm[o:o + win, 1], dtype=np.float32)) for o in offs]
        del mm
        enh.amp = "bf16"
        micro = {}
        for B in (1, 2, 4):
            if B == 1:
                batches = [[c[0]] for c in chunks]
            elif B == 2:
                batches = [[c[0], c[1]] for c in chunks]
            else:
                batches = [[chunks[0][0], chunks[0][1], chunks[1][0], chunks[1][1]],
                           [chunks[1][0], chunks[1][1], chunks[2][0], chunks[2][1]]]
            orig_enhance_batch(enh, batches[0], 48000)
            torch.cuda.synchronize()
            times = []
            for _ in range(2):
                for batch in batches:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    orig_enhance_batch(enh, batch, 48000)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            per_win = [t / B for t in times]
            micro[str(B)] = {
                "batch_total_s": [round(t, 4) for t in times],
                "per_window_s": [round(t, 4) for t in per_win],
                "median_per_window_s": round(float(np.median(per_win)), 4),
                "min_per_window_s": round(float(np.min(per_win)), 4),
            }
            print("MICRO", B, json.dumps(micro[str(B)]), flush=True)
        b2 = orig_enhance_batch(enh, [chunks[0][0], chunks[0][1]], 48000)
        b1 = [enh(chunks[0][0], 48000), enh(chunks[0][1], 48000)]
        micro["b2_vs_b1"] = {
            "max_abs": [float(np.abs(b2[i] - b1[i]).max()) for i in range(2)],
            "si_sdr": [round(float(EVALUATE.si_sdr(b2[i], b1[i])), 2) for i in range(2)],
            "identical": [bool(np.array_equal(b2[i], b1[i])) for i in range(2)],
        }
        b4 = orig_enhance_batch(
            enh, [chunks[0][0], chunks[0][1], chunks[1][0], chunks[1][1]], 48000)
        b1_4 = [enh(chunks[0][0], 48000), enh(chunks[0][1], 48000),
                enh(chunks[1][0], 48000), enh(chunks[1][1], 48000)]
        micro["b4_vs_b1"] = {
            "max_abs": [float(np.abs(b4[i] - b1_4[i]).max()) for i in range(4)],
            "si_sdr": [round(float(EVALUATE.si_sdr(b4[i], b1_4[i])), 2) for i in range(4)],
            "identical": [bool(np.array_equal(b4[i], b1_4[i])) for i in range(4)],
        }
        out["micro"] = micro
        print("MICRO_NUMERICS", json.dumps({k: micro[k] for k in ("b2_vs_b1", "b4_vs_b1")}),
              flush=True)
    except Exception as e:  # noqa: BLE001
        out["micro_error"] = f"{type(e).__name__}: {e}"
        print("MICRO_ERROR", out["micro_error"], flush=True)

    # 2/3. 600 s stereo A/B and mono control
    try:
        enh.amp = "bf16"
        runs = []
        for rep in range(reps):
            runs.append(run_one(process_audio, stereo_audio, ".flac", 48000, 0.0, 0.0,
                                os.path.join(d, f"stereo_prod_{rep}.flac"), False,
                                f"stereo_prod_{rep}"))
            runs.append(run_one(candidate.process_audio_batched, stereo_audio, ".flac",
                                48000, 0.0, 0.0,
                                os.path.join(d, f"stereo_batched_{rep}.flac"), False,
                                f"stereo_batched_{rep}"))
        for rep in range(reps):
            runs.append(run_one(process_audio, mono_audio, ".flac", 48000, 0.0, 0.0,
                                os.path.join(d, f"mono_prod_{rep}.flac"), False,
                                f"mono_prod_{rep}"))
        out["runs"] = runs
        out["stereo_compare"] = {
            "prod_vs_batched_0": compare_outputs(
                os.path.join(d, "stereo_prod_0.flac"),
                os.path.join(d, "stereo_batched_0.flac"), 2),
            "prod_vs_batched_1": compare_outputs(
                os.path.join(d, "stereo_prod_1.flac"),
                os.path.join(d, "stereo_batched_1.flac"), 2),
            "prod_run0_vs_run1": compare_outputs(
                os.path.join(d, "stereo_prod_0.flac"),
                os.path.join(d, "stereo_prod_1.flac"), 2),
            "batched_run0_vs_run1": compare_outputs(
                os.path.join(d, "stereo_batched_0.flac"),
                os.path.join(d, "stereo_batched_1.flac"), 2),
        }
        out["mono_compare"] = {
            "run0_vs_run1": compare_outputs(
                os.path.join(d, "mono_prod_0.flac"),
                os.path.join(d, "mono_prod_1.flac"), 1),
        }
        print("STEREO_COMPARE", json.dumps(out["stereo_compare"]), flush=True)
    except Exception as e:  # noqa: BLE001
        out["ab_error"] = f"{type(e).__name__}: {e}"
        print("AB_ERROR", out["ab_error"], flush=True)

    # 4a. real suite (20 mono clips): fp32 reference + production + candidate
    try:
        clips_dir = os.path.join(d, "clips")
        os.makedirs(clips_dir, exist_ok=True)
        manifest = SUITE.load_manifest()
        cats = SUITE.clip_categories(manifest)
        names = [c["name"] for c in manifest["clips"]]
        for name in names:
            if name in clips:
                Path(os.path.join(clips_dir, name + ".wav")).write_bytes(clips[name])
        dirs = {}
        for tag in ("ref", "prod", "cand"):
            dirs[tag] = os.path.join(d, f"q_{tag}")
            os.makedirs(dirs[tag], exist_ok=True)
        rows = []
        for name in names:
            if name not in clips:
                continue
            audio = clips[name]
            ref_p = os.path.join(dirs["ref"], name + ".wav")
            prod_p = os.path.join(dirs["prod"], name + ".wav")
            cand_p = os.path.join(dirs["cand"], name + ".wav")
            enh.amp = "none"
            process_audio(enh, audio, ".wav", 48000, 30.0, 15.0, True, None, "wav",
                          mono=False, out_path=ref_p)
            enh.amp = "bf16"
            process_audio(enh, audio, ".wav", 48000, 0.0, 0.0, True, None, "wav",
                          mono=False, out_path=prod_p)
            candidate.process_audio_batched(enh, audio, ".wav", 48000, 0.0, 0.0, True,
                                            None, "wav", mono=False, out_path=cand_p)
            c = EVALUATE._decode(cand_p)
            r = EVALUATE._decode(ref_p)
            p = EVALUATE._decode(prod_p)
            rows.append({
                "name": name,
                "category": cats.get(name, "unknown"),
                "cand_vs_fp32_si_sdr": round(float(EVALUATE.si_sdr(c, r)), 2),
                "cand_vs_fp32_lsd": round(float(eval_quality.lsd(c, r)), 2),
                "prod_vs_fp32_si_sdr": round(float(EVALUATE.si_sdr(p, r)), 2),
                "prod_vs_fp32_lsd": round(float(eval_quality.lsd(p, r)), 2),
                "cand_vs_prod_si_sdr": round(float(EVALUATE.si_sdr(c, p)), 2),
                "cand_vs_prod_max_abs": float(np.abs(c - p).max()),
            })
        out["real_suite"] = {
            "clips": rows,
            "gate_cand": eval_quality.evaluate_gate(
                [{"name": x["name"], "category": x["category"],
                  "si_sdr": x["cand_vs_fp32_si_sdr"], "lsd": x["cand_vs_fp32_lsd"]}
                 for x in rows], 40.0),
            "gate_prod": eval_quality.evaluate_gate(
                [{"name": x["name"], "category": x["category"],
                  "si_sdr": x["prod_vs_fp32_si_sdr"], "lsd": x["prod_vs_fp32_lsd"]}
                 for x in rows], 40.0),
            "worst_cand_vs_prod_si_sdr": min(x["cand_vs_prod_si_sdr"] for x in rows),
            "max_cand_vs_prod_max_abs": max(x["cand_vs_prod_max_abs"] for x in rows),
        }
        print("REAL_SUITE", json.dumps({
            "gate_cand": out["real_suite"]["gate_cand"],
            "gate_prod": out["real_suite"]["gate_prod"],
            "worst_cand_vs_prod_si_sdr": out["real_suite"]["worst_cand_vs_prod_si_sdr"],
            "max_cand_vs_prod_max_abs": out["real_suite"]["max_cand_vs_prod_max_abs"],
        }), flush=True)
    except Exception as e:  # noqa: BLE001
        out["real_suite_error"] = f"{type(e).__name__}: {e}"
        print("REAL_SUITE_ERROR", out["real_suite_error"], flush=True)

    # 4b. stereo pairs built from the real clips (L=clip i, R=clip i+1 at 48 kHz)
    try:
        pairs_dir = os.path.join(d, "pairs")
        os.makedirs(pairs_dir, exist_ok=True)
        names = sorted(clips)
        pairs = []
        for i in range(0, len(names), 2):
            a_name = names[i]
            b_name = names[(i + 1) % len(names)]
            ra = os.path.join(d, f"pa_{i}.raw")
            rb = os.path.join(d, f"pb_{i}.raw")
            _, _, na = decode_to_raw(os.path.join(d, "clips", a_name + ".wav"), ra,
                                     48000, channels=1)
            _, _, nb = decode_to_raw(os.path.join(d, "clips", b_name + ".wav"), rb,
                                     48000, channels=1)
            xa = np.memmap(ra, dtype=np.float32, mode="r", shape=na)
            xb = np.memmap(rb, dtype=np.float32, mode="r", shape=nb)
            n = max(na, nb)
            st = np.zeros((n, 2), dtype=np.float32)
            st[:na, 0] = xa
            st[:nb, 1] = xb
            pcm = np.clip(np.round(st * 32767), -32768, 32767).astype("<i2")
            p = os.path.join(pairs_dir, f"pair_{i // 2:02d}.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(np.ascontiguousarray(pcm).tobytes())
            pairs.append((f"{a_name}+{b_name}", p))
        rows = []
        for label, p in pairs:
            audio = Path(p).read_bytes()
            ref_p = p + ".ref.wav"
            prod_p = p + ".prod.wav"
            cand_p = p + ".cand.wav"
            enh.amp = "none"
            process_audio(enh, audio, ".wav", 48000, 30.0, 15.0, True, None, "wav",
                          mono=False, out_path=ref_p)
            enh.amp = "bf16"
            process_audio(enh, audio, ".wav", 48000, 0.0, 0.0, True, None, "wav",
                          mono=False, out_path=prod_p)
            candidate.process_audio_batched(enh, audio, ".wav", 48000, 0.0, 0.0, True,
                                            None, "wav", mono=False, out_path=cand_p)
            c = EVALUATE._decode(cand_p)
            r = EVALUATE._decode(ref_p)
            pr = EVALUATE._decode(prod_p)
            rows.append({
                "pair": label,
                "cand_vs_fp32_si_sdr": round(float(EVALUATE.si_sdr(c, r)), 2),
                "cand_vs_fp32_lsd": round(float(eval_quality.lsd(c, r)), 2),
                "prod_vs_fp32_si_sdr": round(float(EVALUATE.si_sdr(pr, r)), 2),
                "prod_vs_fp32_lsd": round(float(eval_quality.lsd(pr, r)), 2),
                "cand_vs_prod_si_sdr": round(float(EVALUATE.si_sdr(c, pr)), 2),
                "cand_vs_prod_max_abs": float(np.abs(c - pr).max()),
                "cand_vs_prod_per_channel_max_abs": [
                    float(np.abs(c[:, k] - pr[:, k]).max()) for k in range(c.shape[1])],
            })
        out["stereo_pairs"] = {
            "pairs": rows,
            "gate_cand": eval_quality.evaluate_gate(
                [{"name": x["pair"], "category": "stereo",
                  "si_sdr": x["cand_vs_fp32_si_sdr"], "lsd": x["cand_vs_fp32_lsd"]}
                 for x in rows], 40.0),
            "gate_prod": eval_quality.evaluate_gate(
                [{"name": x["pair"], "category": "stereo",
                  "si_sdr": x["prod_vs_fp32_si_sdr"], "lsd": x["prod_vs_fp32_lsd"]}
                 for x in rows], 40.0),
            "worst_cand_vs_prod_si_sdr": min(x["cand_vs_prod_si_sdr"] for x in rows),
            "max_cand_vs_prod_max_abs": max(x["cand_vs_prod_max_abs"] for x in rows),
        }
        print("STEREO_PAIRS", json.dumps({
            "gate_cand": out["stereo_pairs"]["gate_cand"],
            "gate_prod": out["stereo_pairs"]["gate_prod"],
            "worst_cand_vs_prod_si_sdr": out["stereo_pairs"]["worst_cand_vs_prod_si_sdr"],
            "max_cand_vs_prod_max_abs": out["stereo_pairs"]["max_cand_vs_prod_max_abs"],
        }), flush=True)
    except Exception as e:  # noqa: BLE001
        out["stereo_pairs_error"] = f"{type(e).__name__}: {e}"
        print("STEREO_PAIRS_ERROR", out["stereo_pairs_error"], flush=True)

    out["container_s"] = round(time.time() - t_entry, 1)
    return out


def main():
    work = Path.home() / ".capy/work/reus79"
    stereo = (work / "stereo600.flac").read_bytes()
    mono = (work / "in_L5.flac").read_bytes()
    clips_dir = Path(os.environ.get(
        "REUS_EVAL_CLIPS", Path.home() / ".capy/work/ssm-alt/cli_candidate/eval_clips"))
    clips = {p.stem: p.read_bytes() for p in sorted(clips_dir.glob("*.wav"))}
    print(f"payload: stereo {len(stereo) / 1e6:.1f} MB, mono {len(mono) / 1e6:.1f} MB, "
          f"{len(clips)} clips {sum(len(v) for v in clips.values()) / 1e6:.1f} MB", flush=True)
    t0 = time.time()
    with app.run():
        res = bench.remote(stereo_audio=stereo, mono_audio=mono, clips=clips, reps=2)
    res["client_wall_s"] = round(time.time() - t0, 2)
    out_path = work / "results.json"
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Spectrogram and seam-zoom plots for the REUS-66 listening handoff.

    python experiments/overlap/make_spectrograms.py \\
        --clips-dir ~/.capy/work/reus66/clips \\
        --outputs-dir ~/.capy/work/reus66/quality2_out \\
        --out-dir ~/.capy/artifacts/captain-reusecap/handoffs/overlap/spectrograms \\
        --configs prod_bf16,ctx_c2_full,ctx_c1_full \\
        --clips clean,reverb,clipped,wideband
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _decode(path: str | Path, sr: int = 48000) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
         "-ac", "1", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def _spec(x: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512):
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    db = 20 * np.log10(np.maximum(mag, 1e-9))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    times = np.arange(len(frames)) * hop / sr
    return times, freqs, db


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--configs", default="prod_bf16,ctx_c2_full,ctx_c1_full")
    ap.add_argument("--clips", default="clean,reverb,clipped,wideband")
    ap.add_argument("--seam-s", type=float, default=26.0)
    ap.add_argument("--seam-half", type=float, default=2.0)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = [c for c in a.configs.split(",") if c]
    clips = [c for c in a.clips.split(",") if c]
    sr = 48000
    for clip in clips:
        prod = _decode(Path(a.outputs_dir) / clip / "prod_bf16.flac", sr)
        t, f, sp = _spec(prod, sr)
        for cfg in configs:
            if cfg == "prod_bf16":
                continue
            cand = _decode(Path(a.outputs_dir) / clip / f"{cfg}.flac", sr)
            n = min(len(prod), len(cand))
            p, c = prod[:n], cand[:n]
            tc, fc, sc = _spec(c, sr)
            m = min(len(t), len(tc))
            diff = sc[:m] - sp[:m]
            # overview: production, candidate, difference
            fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
            for ax, data, title, vmin, vmax in [
                (axes[0], sp.T, "production bf16 (50 % Hann overlap)", -80, 0),
                (axes[1], sc.T, f"candidate {cfg}", -80, 0),
                (axes[2], diff.T, "difference (candidate - production), dB", -12, 12),
            ]:
                im = ax.imshow(data, origin="lower", aspect="auto",
                               extent=[t[0], t[-1], f[0] / 1000, f[-1] / 1000],
                               vmin=vmin, vmax=vmax, cmap="magma" if vmax == 0 else "coolwarm")
                ax.set_title(f"{clip}: {title}", fontsize=10)
                ax.set_ylabel("kHz")
                fig.colorbar(im, ax=ax, pad=0.01)
            axes[-1].set_xlabel("time (s)")
            fig.tight_layout()
            fig.savefig(out / f"{clip}__{cfg}__overview.png", dpi=110)
            plt.close(fig)
            # seam zoom: waveform + spectrogram difference around the seam
            b = int(a.seam_s * sr)
            h = int(a.seam_half * sr)
            lo, hi = max(0, b - h), min(n, b + h)
            tt = np.arange(lo, hi) / sr
            fig, axes = plt.subplots(2, 1, figsize=(14, 6))
            axes[0].plot(tt, p[lo:hi], color="0.6", lw=0.8, label="production")
            axes[0].plot(tt, c[lo:hi], color="tab:blue", lw=0.8, alpha=0.7, label=cfg)
            axes[0].axvline(a.seam_s, color="tab:red", ls="--", lw=0.8, label="candidate seam")
            axes[0].set_title(f"{clip}: waveform around {a.seam_s:g} s "
                              f"(max |diff| at seam = {abs(c[b] - c[b - 1]):.5f})")
            axes[0].set_xlabel("time (s)")
            axes[0].legend(loc="upper right", fontsize=8)
            i0 = max(0, int((a.seam_s - a.seam_half) * sr) // 512)
            i1 = min(len(tc), int((a.seam_s + a.seam_half) * sr) // 512)
            im = axes[1].imshow(diff[i0:i1].T, origin="lower", aspect="auto",
                                extent=[tc[i0], tc[max(i1 - 1, i0)], f[0] / 1000, f[-1] / 1000],
                                vmin=-12, vmax=12, cmap="coolwarm")
            axes[1].axvline(a.seam_s, color="tab:red", ls="--", lw=0.8)
            axes[1].set_title("spectrogram difference (candidate - production), dB")
            axes[1].set_xlabel("time (s)")
            axes[1].set_ylabel("kHz")
            fig.colorbar(im, ax=axes[1], pad=0.01)
            fig.tight_layout()
            fig.savefig(out / f"{clip}__{cfg}__seam.png", dpi=110)
            plt.close(fig)
            print(f"{clip} {cfg}: wrote overview + seam plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

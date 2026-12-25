# Alternative SSM formulations and scan algorithms (REUS-68)

Experiments around the Mamba-1 selective scan in the RE-USE speech enhancer
(L40S, sm_89, bf16). Production code is untouched; everything here is a
prototype that swaps `MambaBlock.forward_fused` on a loaded `SEMamba`.

## Verdict

**The channel-last sequential loop scan (`cl`, with `pad_mode=0`) is faster
but does not meet the strict same-or-better quality bar: it is a small quality
regression on some clips (worst -0.58 dB SI-SDR vs the fp32 reference output
on the 20-clip held-out real suite, mean -0.04 dB; 8/20 clips better, 12/20
worse). Do not integrate under the current bar.** The speed is real (~5-8%
per 30 s window, ~4.5-5% GPU-only on a 600 s file, ~0.5-1.8% CLI wall), but
the scan's summation order differs from the shipped warp scan by ~1 bf16 ulp
on sparse elements, and the 30-block residual network amplifies that to
~1e-2 RMS at the output (SI-SDR vs production 44.5-48.4 dB on the real suite,
42.7-48.6 dB on the 7-clip set).

What was fixed along the way: the first build compiled `mamba_pre_cl` with
`--use_fast_math` while the shipped `reuse_fused_ln.so` is built without it,
which added 1-ulp differences in `conv_out`/`x_dbl` that dominated the scan
difference. The extension is now split into `reuse_ssm_alt_pre.so` (no
fast-math, bit-identical to the shipped `mamba_pre`) and
`reuse_ssm_alt_scan.so` (`--use_fast_math`, matching the shipped scan
extension). Padding is numerically exact: production with `pad_mode=0` is
bit-identical to production with `pad_mode=3`, and `cl` with `pad_mode=3` is
bit-identical to `cl` with `pad_mode=0`; keeping padded chunking does not
change the candidate's numerics.

Negative results (kept in `prototype.py` for reference):

- `dual`: run the forward and backward branches on two CUDA streams. Same
  kernels and math as production; **no speedup** (0.891 s vs 0.890 s on the
  30 s window) — both branches already saturate the same resource.
- `fold` / `fold_dual`: fold the per-branch `out_proj`, the block
  `output_proj` and the residual add into composed weights. **Slower**
  (0.928 s / 1.108 s) and a **quality regression** vs fp32 (44.41 vs 44.90 dB
  clean30, 42.87 vs 43.94 dB stereo) — the extra bf16 rounding of the composed
  weights costs more than the saved GEMMs.
- FFT/GLA/RWKV/xLSTM/linear-attention/state pruning are not zero-shot exact:
  the checkpoint's `A_log` spans [-34.8, -0.48] with all 16 states active
  (per-state mean `A_log` 0.07 -> 2.34), so no state is dead and no closed-form
  transform reproduces the selective scan. Any such conversion needs training,
  which is out of scope for this lane.

## Files

| file | what it is |
|---|---|
| `ssm_alt_pre.cu` | `mamba_pre_cl`: in_proj GEMM + causal_conv1d + silu + z + x_proj writing `[B, L, 256]` / `[B, L, 36]`. Built **without** `--use_fast_math` so it is bit-identical to the shipped `mamba_pre` (`reuse_fused_ln.so`). |
| `ssm_alt_scan.cu` | `fwd_dt_cl`: one thread per dim, 16 states in registers, sequential loop over L (`#pragma unroll 2`, 64 regs, 0 spills). Built **with** `--use_fast_math` to match the shipped scan extension. |
| `prototype.py` | `patch_model(model, mode)` / `unpatch_model(model)`; modes `cl`, `dual`, `fold`, `fold_dual`; `fold_weights`, `_folded_gemm`, `_load_alt_ext` (loads `reuse_ssm_alt_pre.so` + `reuse_ssm_alt_scan.so` from `REUSE_SSM_ALT_DIR` or `/kernel/ssmalt`; a legacy single `reuse_ssm_alt.so` is still accepted). |
| `modal_build.py` | Modal app `reuse-ssm-alt-build`: `build_alt_main` compiles both extensions into the `reuse-kernel-builds` volume at `/ssmalt/`; `verify_alt_main` checks conv_out/z/x_dbl/scan against the shipped kernels and times both on L40S. |
| `modal_bench.py` | Modal app `reuse-ssm-alt-bench`: `windows_main` (isolated 30 s window timing + quality + listening WAVs), `e2e_main` (in-container `process_audio` on 30 s and 600 s clips), `diag_main` (numerics diagnostics: repeated runs, variant matrix, per-block growth, per-kernel diffs, cuDNN test), `probe_main` (fresh-container cuDNN benchmark probe), `real_compare_main` (same-container production vs cl vs fp32 through `process_audio` on the real suite). Outputs go to the `reuse-ssm-alt` volume. |
| `bench_ssm_alt.py` | In-container benchmark code used by `modal_bench.py` (production vs modes, SI-SDR/LSD vs fp32 and vs production, WAV saving, `bench_real`). |
| `diag_numerics.py` | Numerics diagnostics used by `diag_main`. |
| `eval_local.py` | CPU metrics on the saved listening WAVs: SI-SDR, LSD, PESQ-WB, STOI (needs `pesq` + `pystoi`). |
| `fold_math_check.py` | CPU check of the folded output-projection algebra on the real checkpoint weights. |

## Reproduce

```bash
# build + verify the kernels (L40S, ~15 s)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_build.py::build_alt_main
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_build.py::verify_alt_main

# isolated 30 s window benchmark + listening WAVs (7 clips, 5 repeats)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_bench.py::windows_main --modes cl --repeats 5 --tag final2

# numerics diagnostics (clipped30, clean30, reverb30)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_bench.py::diag_main --clips clipped30.wav,clean30.wav,reverb30.wav --block-clip clipped30.wav --tag diag2

# in-container 600 s pipeline (41 windows, FLAC)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_bench.py::e2e_main --modes cl --clips clean30.wav,long600.wav --tag e2e_final

# held-out real-recording suite (20 clips): production and candidate via the CLI harness
python scripts/eval_quality.py --suite real --run --config "48 kHz bf16" --save-samples DIR --json
# (candidate: same command from a checkout with prototype.patch_model(model, "cl") + pad_mode=0 wired in)
```

## Kernel verification (L40S, `verify_alt_main`, split build)

Correctness vs the shipped kernels (random inputs, bf16): `mamba_pre_cl`
conv_out / z / x_dbl **max_abs 0.0 (bit-identical)** on all shapes; `fwd_dt_cl`
scan max_abs **0.00098** (1 bf16 ulp), mean_abs **1.3e-10 - 1.5e-10**.

| shape (B x L) | scan ship ms | scan cl ms | speedup | pre ship ms | pre cl ms |
|---|---|---|---|---|---|
| 481 x 1536 (time, padded) | 2.125 | 2.000 | 1.06x | 2.198 | 2.384 |
| 1501 x 512 (freq, padded) | 2.239 | 2.053 | 1.09x | 2.293 | 2.490 |
| 481 x 1501 (time, unpadded) | 6.353 | 1.981 | 3.21x | 2.234 | 2.419 |
| 1501 x 481 (freq, unpadded) | 6.543 | 1.934 | 3.38x | 2.323 | 2.420 |
| 4 x 512 | 0.018 | 0.212 | 0.08x | 0.040 | 0.044 |
| 4 x 1536 | 0.029 | 0.620 | 0.05x | 0.040 | 0.044 |

`mamba_pre_cl` is slightly slower than the shipped `mamba_pre` (2.38/2.49 vs
2.20/2.29 ms). The loop scan is slower for tiny batches (B=4: 0.2-0.6 ms vs
0.02-0.03 ms) because it parallelises only over B x D = 1024 threads;
production shapes are B=481/1501, where it wins.

## Isolated 30 s window (L40S, bf16, 5 repeats, median, split build)

| clip | production s | cl s | speedup |
|---|---|---|---|
| clean30 | 0.8861 | 0.8413 | 1.053x |
| noisy30 | 0.8879 | 0.8401 | 1.057x |
| reverb30 | 0.8874 | 0.8420 | 1.054x |
| clipped30 | 0.8905 | 0.8418 | 1.058x |
| codec30 | 0.8892 | 0.8411 | 1.057x |
| eval-speech-mono (3 s) | 0.1608 | 0.0946 | 1.700x |
| eval-wideband-stereo (2.5 s) | 0.2424 | 0.1448 | 1.674x |

(An earlier run measured production at 0.905 s and cl at 0.842 s, 1.075-1.080x;
production's window time varies by ~2% between runs while cl is stable at
0.841-0.842 s.) Determinism: repeated runs of the same variant are
bit-identical (max_abs 0.0).

## Quality (split build; every number names its reference)

7-clip set, in-container float SI-SDR/LSD vs the fp32 reference output:

| clip | prod vs fp32 | cl vs fp32 | delta | cl vs prod SI-SDR | cl vs prod LSD | cl vs prod max_abs |
|---|---|---|---|---|---|---|
| clean30 | 44.72 | 44.74 | +0.02 | 47.60 | 0.072 | 0.0047 |
| noisy30 | 44.79 | 44.91 | +0.12 | 46.68 | 0.078 | 0.0044 |
| reverb30 | 43.27 | 42.33 | -0.94 | 43.78 | 0.126 | 0.0174 |
| clipped30 | 41.85 | 44.42 | +2.57 | 42.72 | 0.112 | 0.0814 |
| codec30 | 44.17 | 44.18 | +0.01 | 46.66 | 0.107 | 0.0054 |
| eval-speech-mono | 46.91 | 47.33 | +0.42 | 48.22 | 0.043 | 0.0016 |
| eval-wideband-stereo | 43.93 | 43.66 | -0.27 | 48.61 | 0.062 | 0.0008 |

The reverb30 fp32 reference itself varies across containers (run1 vs run2
SI-SDR 50.69 dB, max_abs 0.0155, shifting the vs-fp32 score by 1.27 dB for the
same output); against the other reference the reverb30 delta is -0.46 dB.

Held-out real-recording suite (20 clips, 157.9 s, 48 kHz, 30 s / 15 s; same
container through `process_audio`, and reproduced with the CLI harness in
separate containers):

- Both pass the 40 dB gate: production worst 42.41/42.40 dB, candidate worst
  42.17 dB (reverb-librispeech-large).
- Delta vs fp32 (same container): **-0.58 to +0.71 dB, mean -0.04 dB**; 8/20
  clips better, 12/20 worse. Worst: multilingual-es -0.58, wideband-commons-48k
  -0.54, clean-dns-reader -0.30, noisy-real-car -0.30, reverb-librispeech-large
  -0.29. Best: noisy-librispeech-5db +0.71, clean-librivox-en +0.33.
- Candidate vs production direct: SI-SDR **44.45-48.36 dB**, LSD 0.05-0.18,
  max_abs 0.0013-0.0121.
- Worst by category (delta vs fp32 / cl-vs-prod SI-SDR): clean -0.30 / 46.57,
  noisy -0.30 / 45.74, reverberant -0.29 / 44.45, clipped -0.13 / 45.46,
  multilingual -0.58 / 46.86, wideband -0.54 / 47.30.

## Numerics diagnostics (clipped30 unless noted)

- Within a process both production and cl are deterministic (3 runs each,
  spread 0.00 dB, max_abs 0.0).
- Production 3x via the CLI in separate containers: **41.83, 41.83, 39.97 dB
  vs fp32 (spread 1.86 dB)**; run0 vs run2 max_abs 0.10637, 865 samples > 0.01.
  Cause: `torch.backends.cudnn.benchmark = True` in `CudaEnhancer.__init__`.
  Fresh-container probes: benchmark=True b1 vs b2 differ (45.96 dB, max_abs
  0.0124), benchmark=False n1 vs n2 are bit-identical (max_abs 0.0), and
  benchmark=True vs False differ by 42.08 dB / max_abs 0.1063. CLI prod run0/1
  matches b1 (79.68 dB), CLI prod run2 matches n1/n2 (45.63 dB).
- The fp32 reference also varies across containers on reverb30 (50.69 dB,
  max_abs 0.0155) and is stable on the other 7-clip clips (80-148 dB).
- Per-kernel at block 0 (real activations): conv_out/z/x_dbl 0.0
  (bit-identical); scan_out max_abs 0.0039, mean 1.6e-9, rms 1.0e-6; out_proj
  max_abs 0.0156, rms 8.8e-6.
- Padding: production with `pad_mode=0` is bit-identical to production with
  `pad_mode=3` (max_abs 0.0); `cl` with `pad_mode=3` is bit-identical to `cl`
  with `pad_mode=0` (max_abs 0.0). Padding is not the cause and keeping padded
  chunking does not change the candidate's numerics.
- Amplification: block 0 output differs by rms 1.55e-4 (SI-SDR 74.2 dB) and
  grows to rms 1.03e-2 (SI-SDR 41.6 dB) at block 29 (~66x RMS through 30
  blocks); on clipped30 the difference concentrates at the hard-clipped
  transient (max_abs 0.081 at 26.7 s in the split build; 0.106 at 22.008 s in
  the original build).
- Original build root cause: `mamba_pre_cl` was compiled with
  `--use_fast_math` while the shipped `reuse_fused_ln.so` is not, giving 1-ulp
  differences in conv_out/x_dbl (rms 2e-6/1.5e-5) that dominated the scan
  order difference (rms 1.1e-6). Fixed by the split build.

## End-to-end (600 s mono 48 kHz WAV, 30 s / 15 s, FLAC)

- In-container `process_audio` (41 windows): production 38.56 s wall / 36.58 s
  GPU pass vs cl 35.68 s / 33.71 s (-7.5% wall, -7.8% GPU pass; measured with
  the original build; the split build's window time is the same 0.841 s).
- Real CLI (`python -m cli enhance long600.wav --out-ext flac --sr 48000
  --window 30 --hop 15 --json`, cached image): production 67.96 s wall /
  gpu_only 35.8 s / $0.0372 per 10-min file vs split-build candidate 67.59 s /
  34.2 s / $0.0370 (-0.5% wall, -4.5% GPU-only, -0.5% cost; the original
  build measured 66.72 s / 34.0 s / $0.0366). CLI wall varies by ~1 s run to
  run; GPU-only is the stable ~4.5-5% gain.
- Per audio-minute/hour (end-to-end, container_seconds x $1.99/h x 1.05):
  production $0.00372/audio-min = $0.223/audio-hour; candidate
  $0.00366-0.00370/audio-min = $0.220-0.222/audio-hour. GPU-only:
  production $0.00208/audio-min = $0.125/audio-hour; candidate
  $0.00197-0.00198/audio-min = $0.118-0.119/audio-hour.

## Integration sketch (if the bar is relaxed)

1. Mount `reuse_ssm_alt_pre.so` and `reuse_ssm_alt_scan.so` (already in the
   `reuse-kernel-builds` volume at `/ssmalt/`; production `/ship` untouched)
   and add `prototype.py` to the Modal image.
2. In `CudaEnhancer.__init__`, when `use_fused` and sm_89: call
   `prototype.patch_model(self.model, "cl")` and set `blk.pad_mode = 0` for
   every `TSMamba` block.
3. `prototype._branch_out_z_cl` falls back to the production method when the
   extensions are missing or the shapes/weights do not match, so non-sm_89
   GPUs and CPU keep the current path.

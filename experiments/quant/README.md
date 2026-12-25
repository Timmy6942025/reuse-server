# Quantization / precision experiments (REUS-67)

Feasibility of FP8 (E4M3/E5M2), INT8 and lower-precision scan state for the
RE-USE enhancer on L40S (Ada, SM89). Everything here is an experiment: no
production code is changed.

## Verdict

No quantization scheme meets the quality-parity bar, and the workload is not
tensor-core-bound, so the speed upside is small even before quality:

- **INT8 (`torch._int_mm`)** is slower than bf16 at the real GEMM shapes
  (in_proj 2.28 vs 1.26 ms; out_proj 0.62 vs 0.70 ms) and needs a separate
  dequant pass (1.0-12 ms). Quality also drops (per-row INT8 GEMMs: 43.27 dB
  vs the fp32 reference, production bf16 44.90 dB).
- **FP8 GEMMs (`torch._scaled_mm`, E4M3)** are 1.45-1.60x faster in isolation
  for x_proj/out_proj/output_proj, but only 1.05x for in_proj (the bf16 output
  dominates its traffic) and the bf16->fp8 conversion pass costs as much as
  the saving unless fused into the producer. Quality is 5+ dB worse than
  production (39.1-39.8 dB vs fp32, below the 40 dB floor); even a single FP8
  layer (x_proj only) loses 0.48 dB vs fp32 and 1.35 dB vs production.
- **FP8 scan activations** (conv_out / z / out_z) lose 0.4-2.8 dB vs
  production; the scan is memory-bound (~540 GB/s), so fp8 would help speed
  but not quality.
- **Half2-state scan** (the only quality-preserving precision change): pairs
  two d_state rows per half2, fp16 state, fp32 decay/output accumulation.
  Scan 1.07x faster, 30 s window 1.020x (0.857 -> 0.840 s), in-container
  10-min pipeline 1.032x (39.6 -> 38.4 s). Quality is at parity on
  clean/clipped/codec (+0.0 to +0.2 dB vs fp32) but regresses on noisy
  (-0.31 dB) and reverb (-0.86 dB, worst case), so it is not quality-neutral
  across conditions and is not recommended for integration.
- **h2exp2 variant** (half-precision exp2 in the scan): slower than the
  shipped kernel (2.31 vs 2.22 ms scan), rejected.

## Files

- `quant_probe.py` — FP8/INT8 capability probe, isolated GEMM/scan timings at
  the real shapes (M = 481*1500 = 721,500 rows), production op-level profile.
- `quant_quality.py` — quality simulation of 18 quantization schemes on the
  real model (quantize-dequantize + bf16 matmul, which matches an FP8/INT8
  GEMM with fp32 accumulation up to scale rounding).
- `quant_eval.py` — candidate evaluation harness: numeric check vs the shipped
  scan, isolated scan timing, interleaved full-window A/B, 7-clip evaluation
  with saved WAVs (fp32 / production / candidate), in-container pipeline
  timing.
- `selective_scan_fwd_warp_half.cuh` — half2-state scan kernel (copy of
  `experiments/kernel_speedup/selective_scan_fwd_warp.cuh` plus the half-state
  kernel and launcher dispatch).
- `selective_scan_fwd_warp_halfexp.cuh` — same with `h2exp2`.
- `patch_mamba_half.py`, `build_half.py` — build the `ship_half` /
  `ship_halfexp` variants into the `reuse-kernel-builds` volume at
  `/quant/<variant>/sscan_<variant>.so` (does not touch `/ship`).
- `modal_quant.py` — Modal app with all entrypoints (production GPU image,
  shipped kernels mounted at `/kernel`).

## Commands

```bash
PY=/Users/Timothy/.capy/work/reuse-test-venv/bin/python
# capability probe + isolated GEMM/scan timings + production profile
$PY -m modal run experiments/quant/modal_quant.py::probe_main --wav ~/.capy/work/kernel/speech30.wav
# quality simulation of the quantization schemes
$PY -m modal run experiments/quant/modal_quant.py::quality_main --wav ~/.capy/work/kernel/speech30.wav
# build the half-state scan kernel (CPU container, ~90 s)
$PY -m modal run experiments/quant/modal_quant.py::build_half_main --variant ship_half
# numeric check + scan timing + interleaved window A/B + quality
$PY -m modal run experiments/quant/modal_quant.py::verify_half_main --wav ~/.capy/work/kernel/speech30.wav
# 7-clip evaluation, saves fp32/prod/cand WAVs to the reuse-quant-results volume
$PY -m modal run experiments/quant/modal_quant.py::eval_clips_main --clips-dir ~/.capy/work/quant/clips --save-dir eval-half
# in-container pipeline timing (decode + GPU + encode) on a 10-min file
$PY -m modal run experiments/quant/modal_quant.py::pipeline_eval_main --audio ~/.capy/work/quant/speech600.wav
```

The `ship_half` extension is in the `reuse-kernel-builds` volume at
`/quant/ship_half/sscan_ship_half.so` (15.8 MB, sm_89 only). The production
`/ship` extensions are untouched.

# Alternative SSM formulations and scan algorithms (REUS-68)

Experiments around the Mamba-1 selective scan in the RE-USE speech enhancer
(L40S, sm_89, bf16). Production code is untouched; everything here is a
prototype that swaps `MambaBlock.forward_fused` on a loaded `SEMamba`.

## Verdict

**Recommended candidate: `cl` — channel-last sequential loop scan + unpadded
shapes (`pad_mode=0`).** It is the only mode that is both faster and
quality-neutral:

- Isolated scan kernel: **2.04 ms vs 2.17 ms** (time, 481x1536) and
  **1.98 ms vs 2.27 ms** (freq, 1501x512) at the padded production shapes;
  **1.98 ms vs 6.38 ms** and **1.93 ms vs 6.60 ms** at the unpadded shapes
  (the shipped warp kernel needs 512-multiple padding; the loop scan does not).
- 30 s window (isolated, 5 repeats): **0.905 s -> 0.842 s (-7.0%, 1.075x)**.
- In-container 600 s pipeline (41 windows, FLAC): **38.56 s -> 35.68 s
  (-7.5% wall; GPU pass 36.58 -> 33.71 s, -7.8%)**.
- Real CLI end-to-end on the same 600 s file (cached image, `--json`):
  **67.96 s -> 66.72 s (-1.8% wall)**, GPU-only **35.8 -> 34.0 s (-5.0%)**,
  **$0.0372 -> $0.0366 per 10-min file (-1.6%)**. The gain dilutes because
  ~32 s of the 68 s wall is container startup, upload/download, FLAC
  encode/decode and CPU STFT, which the scan change does not touch.
- Quality vs the fp32 reference output (7 clips, same settings): SI-SDR
  41.29-47.07 dB (production 41.85-46.87), all above the 40 dB floor; worst
  case is **-0.56 dB on clipped30** (41.29 vs 41.85), reverb30 -0.30 dB,
  eval-wideband-stereo -0.27 dB, clean/noisy +0.12/+0.11 dB. LSD vs fp32
  0.085-0.188 (production 0.084-0.190). PESQ-WB/STOI vs fp32 within +-0.003 /
  +-0.0001 of production. Candidate vs production bf16 output: SI-SDR
  40.49-48.82 dB, LSD 0.041-0.128, max_abs 0.0008-0.106 (worst clipped30).
  See the report for the full table and the listening samples.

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
| `ssm_alt_kernels.cu` | CUDA source: `mamba_pre_cl` (in_proj + conv + silu + z + x_proj writing `[B, L, 256]` / `[B, L, 36]`) and `fwd_dt_cl` (one thread per dim, 16 states in registers, sequential loop over L, `#pragma unroll 2`, 64 regs, 0 spills). |
| `prototype.py` | `patch_model(model, mode)` / `unpatch_model(model)`; modes `cl`, `dual`, `fold`, `fold_dual`; `fold_weights`, `_folded_gemm`, `_load_alt_ext` (loads `reuse_ssm_alt.so` from `REUSE_SSM_ALT_SO` or `/kernel/ssmalt/reuse_ssm_alt.so`). |
| `modal_build.py` | Modal app `reuse-ssm-alt-build`: `build_alt_main` compiles `reuse_ssm_alt.so` into the `reuse-kernel-builds` volume at `/ssmalt/`; `verify_alt_main` checks conv_out/z/x_dbl/scan against the shipped kernels and times both on L40S. |
| `modal_bench.py` | Modal app `reuse-ssm-alt-bench`: `windows_main` (isolated 30 s window timing + quality + listening WAVs) and `e2e_main` (in-container `process_audio` on 30 s and 600 s clips). Outputs go to the `reuse-ssm-alt` volume. |
| `bench_ssm_alt.py` | In-container benchmark code used by `modal_bench.py` (production vs modes, SI-SDR/LSD vs fp32 and vs production, WAV saving). |
| `eval_local.py` | CPU metrics on the saved listening WAVs: SI-SDR, LSD, PESQ-WB, STOI (needs `pesq` + `pystoi`). |
| `fold_math_check.py` | CPU check of the folded output-projection algebra on the real checkpoint weights. |

## Reproduce

```bash
# build + verify the kernel (L40S, ~15 s)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_build.py::build_alt_main
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_build.py::verify_alt_main

# isolated 30 s window benchmark + listening WAVs (7 clips, 5 repeats)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_bench.py::windows_main --modes cl --repeats 5 --tag final

# in-container 600 s pipeline (41 windows, FLAC)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal run experiments/ssm_alt/modal_bench.py::e2e_main --modes cl --clips clean30.wav,long600.wav --tag e2e_final

# download outputs and score them locally
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m modal volume get reuse-ssm-alt /final out_final --force
/Users/Timothy/.capy/work/reus71-pesq-venv/bin/python experiments/ssm_alt/eval_local.py out_final/final
```

## Kernel verification (L40S, `verify_alt_main`)

Correctness vs the shipped kernels (random inputs, bf16): conv_out / z / x_dbl
/ scan max_abs **0.00098** (1 bf16 ulp), scan mean_abs **4.1e-10 - 1.1e-9**.

| shape (B x L) | scan ship ms | scan cl ms | speedup | pre ship ms | pre cl ms |
|---|---|---|---|---|---|
| 481 x 1536 (time, padded) | 2.174 | 2.042 | 1.065x | 2.223 | 2.300 |
| 1501 x 512 (freq, padded) | 2.269 | 1.979 | 1.147x | 2.406 | 2.402 |
| 481 x 1501 (time, unpadded) | 6.375 | 1.982 | 3.22x | 2.262 | 2.303 |
| 1501 x 481 (freq, unpadded) | 6.598 | 1.930 | 3.42x | 2.346 | 2.461 |
| 4 x 512 | 0.021 | 0.215 | 0.10x | 0.042 | 0.045 |
| 4 x 1536 | 0.030 | 0.625 | 0.05x | 0.041 | 0.044 |

`mamba_pre_cl` is roughly neutral (2.30/2.40 vs 2.22/2.41 ms). The loop scan is
slower for tiny batches (B=4: 0.2-0.6 ms vs 0.02-0.03 ms) because it
parallelises only over B x D = 1024 threads; production shapes are B=481/1501,
where it wins.

## Integration sketch (for a later integration PR)

1. Mount `reuse_ssm_alt.so` (already in the `reuse-kernel-builds` volume at
   `/ssmalt/`; production `/ship` untouched) and add `prototype.py` to the
   Modal image.
2. In `CudaEnhancer.__init__`, when `use_fused` and sm_89: call
   `prototype.patch_model(self.model, "cl")` and set `blk.pad_mode = 0` for
   every `TSMamba` block.
3. `prototype._branch_out_z_cl` falls back to the production method when the
   extension is missing or the shapes/weights do not match, so non-sm_89 GPUs
   and CPU keep the current path.

The candidate CLI measurement used a temporary copy of the repo with exactly
that wiring (`server_cuda.py` + `modal_app.py` image line) and the existing
`reuse_ssm_alt.so`; the manifest schema is unchanged (the `settings` hash
changes because the pipeline version changes, as designed).

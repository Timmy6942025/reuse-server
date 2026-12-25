# Stereo channel batching (REUS-79)

Quick A/B: does feeding a stereo file's L/R channels to the model as one
batch=2 forward (instead of production's two sequential batch=1 passes) cut
the 600 s stereo GPU pass and wall time? Production code is untouched; the
candidate lives in `candidate.py` and the measurement harness in
`modal_bench.py`.

## Verdict

**Negative: do not integrate.** Batching the channels is **1.50x slower per
30 s window** (batch=2: 1.333 s/window vs 0.888 s/window at batch=1), makes
the 600 s stereo GPU pass **+45.6 %** (65.18 s vs 44.78 s) and wall **+42.7 %**
(68.18 s vs 47.79 s), and **doubles peak GPU memory** (14.36 GB vs 6.50 GB).
It is also not bit-identical at 30 s windows (SI-SDR 64.65 dB vs production,
max abs 4.7e-4), so it would not meet the "quality is identical" bar even if
it were faster.

The earlier window-batching result (693/722/919 ms per window at batch
1/2/4, state-bound, GPU saturated at batch 1) holds for channels too: the
model sees the same `[B, F, T]` tensor either way, and every stage is already
saturated at batch=1 on L40S (the selective-scan grids are ~30k-192k blocks,
the fused `mamba_pre` kernel ~23k blocks, and the fused LayerNorm/conv kernels
are bandwidth-bound over large grids). Doubling the batch doubles the work per
stage instead of filling idle SMs, and the scan grid `(batch, dim/kNRows)`
interleaves the two batch rows so the shared B/C reads lose L2 locality.

## Where the 1.6x stereo/mono wall ratio comes from

Production processes channels **sequentially**: `pipeline.py` loops
`for c in range(nch): run_context_ola(col_in, out[:, c], ...)`, so a stereo
file runs the full 24-window plan twice (48 model calls vs 24 mono).

| | mono 600 s | stereo 600 s | ratio |
|---|---|---|---|
| CLI wall (main `60b5384a`, baseline) | 44.6 s | 71.8 s | 1.61x |
| CLI GPU pass (baseline) | 23.4 s | 45.5 s | **1.94x** |
| in-container GPU pass (this run) | 22.32 s | 44.78 s | **2.01x** |
| in-container wall (decode+pass+encode) | 23.79 s | 47.79 s | 2.01x |
| fixed CLI overhead (wall - GPU pass) | 21.2 s | 26.3 s | 1.24x |

The GPU pass is ~2x mono, as expected for two sequential channel passes. The
wall is only 1.61x because ~21 s of startup/upload/transfer/decode/encode does
not double; stereo adds ~5 s of it (larger upload and result transfer, and
in-container decode 1.25 s vs 0.44 s, encode 1.64 s vs 0.92 s). There is no
stereo GPU inefficiency to recover by batching.

## Measured (L40S, sm_89 production kernel stack, bf16, pad_mode=3)

One ephemeral L40S container (`modal_bench.py`), production kernels confirmed
loaded: patched warp-per-row scan, fused LayerNorm+residual + mega-fused
`mamba_pre`, fused InstanceNorm+PReLU conv stack, `pad_mode=3`. Inputs match
the baseline: 600 s stereo 48 kHz FLAC (lossless transcode of
`clip600-stereo16.wav`, md5 `e662297f…`) and 600 s mono 48 kHz FLAC
(`in_L5.flac`, bit-identical to `sermon600.wav`, md5 `cc7f72c9…`), context
default (30 s window / 26 s hop, 24 windows per channel), FLAC output.

### Per-window forward microbenchmark (real 30 s stereo chunks)

| batch | per-window median | per-window min | batch total | vs batch 1 |
|---|---|---|---|---|
| 1 | 0.8885 s | 0.8854 s | 0.888 s | 1.00x |
| 2 | 1.3334 s | 1.3324 s | 2.667 s | **1.50x slower** |
| 4 | 1.3607 s | 1.3601 s | 5.441 s | **1.53x slower** |

Numerics vs batch=1 (same chunks): batch=2 SI-SDR 65.33 / 67.90 dB, max abs
4.65e-4 / 2.83e-4; batch=4 SI-SDR 48.87 / 48.64 dB, max abs 1.35e-3 / 1.18e-3
(not bit-identical: cuDNN/GEMM pick different batch-2/4 algorithms at 30 s).

### 600 s stereo A/B (2 interleaved runs each, same warm container)

| run | wall | GPU pass | model total | calls | peak mem |
|---|---|---|---|---|---|
| production (sequential channels) | 47.66 / 47.92 s (mean 47.79) | 44.67 / 44.90 s (mean 44.78) | 43.53 / 43.84 s | 48 | 6504 MB |
| batched channels (batch=2) | 68.18 / 68.18 s (mean 68.18) | 65.16 / 65.20 s (mean 65.18) | 64.35 / 64.38 s | 24 | 14360 MB |
| delta | **+42.7 %** | **+45.6 %** | +47.3 % | | **2.21x** |

- Output: production vs batched **SI-SDR 64.65 dB**, LSD 0.004 dB, max abs
  4.71e-4 (L) / 3.41e-4 (R), not byte-identical. Within-container repeats are
  bit-identical for both paths (sha256 equal, max abs 0.0).
- 600 s mono control (production): wall 23.83 / 23.76 s (mean 23.79), GPU pass
  22.34 / 22.30 s (mean 22.32), model total 21.90 / 21.85 s, 24 calls, peak
  6504 MB; repeats bit-identical.

### Cost per audio-hour (L40S $1.99/hr x 1.05 CPU/RAM = $2.0895/hr)

| config | in-container wall | $/10-min | $/audio-hour | GPU-pass-only $/audio-hour |
|---|---|---|---|---|
| mono production | 23.79 s | $0.0138 | $0.083 | $0.078 |
| stereo production | 47.79 s | $0.0277 | $0.166 | $0.156 |
| stereo batched channels | 68.18 s | $0.0396 | $0.237 (+42.7 %) | $0.227 (+45.6 %) |

(The brief's CLI end-to-end baselines are $0.140/audio-hour mono and
$0.233/audio-hour stereo; the in-container numbers are the GPU-pass + decode +
encode part. By the same fixed-overhead decomposition the batched stereo CLI
wall would be ~92 s / ~$0.32 per audio-hour — a projection, not measured,
since the in-container A/B already rules it out.)

### Quality

- **Real suite** (`scripts/eval_suite.json`, 20 clips, all mono, 157.9 s):
  candidate gate **PASS**, worst SI-SDR **42.69 dB** (`reverb-librispeech-large`),
  worst LSD 0.26 (`noisy-real-car`) — identical to production's gate; candidate
  vs production worst SI-SDR 137.96 dB, max abs **0.0** (mono path unchanged,
  bit-identical).
- **Stereo pairs** (10 pairs built from the 20 real clips, L=clip i, R=clip
  i+1 at 48 kHz, 8 s each, single window): candidate gate **PASS**, worst
  SI-SDR **42.63 dB** (`multilingual-hi+multilingual-it`), worst LSD 0.17;
  candidate vs production max abs **0.0** on every pair (bit-identical at 8 s
  single-window).
- **600 s stereo** (30 s windows): candidate vs production SI-SDR 64.65 dB,
  LSD 0.004 dB, max abs 4.7e-4 — small but non-zero numeric difference from
  batch-2 algorithm selection.

## Files

| file | what it is |
|---|---|
| `candidate.py` | `enhance_batch` (batch forward through `CudaEnhancer`'s model), `_StartPadBatch`, `run_context_ola_batch`, `run_ola_engine_batch`, `process_audio_batched` (copy of `pipeline.process_audio` with the channel loop batched). |
| `modal_bench.py` | Ephemeral L40S harness: kernel check, batch 1/2/4 microbenchmark, 600 s stereo A/B + mono control, real-suite and stereo-pair quality gates. |
| `results.json` | Raw output of the run above. |
| `tests/test_stereo_batch.py` | Fake-enhancer tests (no torch/GPU): batched OLA, start pad, dual-mono/mono fallback and crop are bit-identical to production; enhancer called once per window with all channels. |

## Reproduce

```bash
# local logic tests (no GPU)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python -m pytest -q tests/test_stereo_batch.py

# full A/B on L40S (~8 min container, ~$0.28 Modal)
/Users/Timothy/.capy/work/reuse-test-venv/bin/python experiments/stereo_batch/modal_bench.py
```

Inputs expected under `~/.capy/work/reus79/`: `stereo600.flac` (lossless FLAC
of `~/.capy/work/reus70-bench/clip600-stereo16.wav`), `in_L5.flac` (mono
baseline), and the 20 real-suite clips (default
`~/.capy/work/ssm-alt/cli_candidate/eval_clips`, override with
`REUS_EVAL_CLIPS`).

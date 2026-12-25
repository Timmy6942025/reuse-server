# Mamba-2 / SSD conversion feasibility (REUS-65)

**Verdict: not viable for this checkpoint.** Converting the production
Mamba-1 SEMamba model to Mamba-2 SSD is neither quality-preserving nor faster
on L40S:

1. **Zero-shot quality is unusable.** Across a 17-clip held-out set (clean,
   white/pink/babble noise, reverb, clipping, MP3/Opus codec, wideband hiss,
   8 kHz band-limited, English/Spanish/French/German speech), the best
   zero-shot conversion (headdim=16, chunk=64, channels sorted by dt bias)
   scores **-14.52 dB worst / +10.61 dB best SI-SDR vs the current production
   bf16 output** (mean -1.15 dB), PESQ-WB **1.03-2.42** vs production
   (production vs fp32: 4.64), STOI **0.50-0.94** vs production (production
   vs fp32: 1.00). The default headdim=64 config is -16.20 dB worst / +9.09 dB
   best (mean -2.10 dB), PESQ-WB 1.04-2.42, STOI 0.52-0.94.
2. **The blocker is Mamba-2's scalar-A restriction, not head averaging.**
   A diagnostic that keeps the production Mamba-1 kernel, per-channel dt,
   per-channel D, conv and projections, and only averages A over the 16 state
   dims per channel (`scalar_a`) scores **-30.91 dB worst / -10.53 dB best
   SI-SDR vs production** (mean -17.97 dB), PESQ-WB 1.03-1.19, STOI 0.40-0.68.
   Even headdim=1 (only A averaged over states, dt/D exact) is -12.33 dB vs
   production on a 0.25 s CPU check. The trained model relies on the
   multi-timescale diagonal A (per channel, per state); Mamba-2's one scalar A
   per head cannot represent it zero-shot.
3. **Layer-wise calibration does not recover it.** Fitting each converted
   block's per-head `A_log` + `dt_proj` (weight/bias) for 40 steps on 2 x 2 s
   clips to match the production block outputs reduces per-block MSE (e.g.
   block 10: 0.80 -> 0.17, block 20: 1.09 -> 0.38) but end-to-end quality is
   still **-14.71 dB worst / +10.78 dB best SI-SDR vs production** (mean
   -1.3 dB), PESQ-WB 1.16-1.39 on the four listening clips.
4. **Mamba-2 SSD is slower than the production Mamba-1 path on L40S.**
   30 s / 48 kHz bf16 window: production **0.893 s** (blocks 0.809 s) vs
   Mamba-2 SSD headdim=64/chunk=64 **1.482 s** (blocks 1.393 s, **1.66x
   slower**); headdim=64/chunk=128 1.497 s; headdim=32 1.764 s; headdim=16
   2.542 s. The production warp-per-row selective scan + fused `mamba_pre` +
   fused `dt_proj+scan` kernels are already faster for RE-USE's shapes
   (batch 481/1500, seqlen 1501/481, d_inner=256, d_state=16) than the
   Mamba-2 Triton chunked SSD kernel.
5. **A small feasibility fine-tune improves but does not reach parity.**
   150 steps (batch 1 x 2 s crops, AdamW lr 5e-5 base / 2e-4 scan, distillation
   from production bf16 on synthetic degradations of 13 clean clips) improves
   mean SI-SDR vs production from -2.10 dB to **+11.0 dB** (best +22.42 dB on
   in-domain TTS, worst **-8.96 dB** on reverb), PESQ-WB vs production mean
   3.03 / worst 1.34, STOI mean 0.957 / worst 0.741. Still far from the 40 dB
   guardrail and quality parity; a real fine-tune needs a large dataset and
   many epochs (estimate below), and even then the model is 1.68x slower per
   window and 1.91x slower end-to-end than production.

**Recommendation:** do not integrate Mamba-2/SSD for RE-USE. Keep the
production Mamba-1 kernels. If Mamba-2 is ever revisited, it requires
retraining from scratch (or a different chunked formulation that preserves
per-state diagonal A) and a faster kernel than the current Triton SSD path;
the current evidence says it would be a quality and speed regression.

## Prototype

`experiments/mamba2_ssd/`:

- `mamba2_ssd.py` — `Mamba2SSD` branch (Mamba-1-compatible `in_proj`,
  `conv1d`, `x_proj`, `out_proj`; per-head `dt_proj`/`A_log`; per-channel `D`
  passed as `[nheads, headdim]`; chunked scan via
  `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined`), a pure-torch
  chunked SSD reference (`ssd_torch`, verified against a loop recurrence to
  ~1e-7), and `convert_mamba1_to_mamba2` / `convert_semamba` (channel
  permutation + per-head aggregation of A and dt_proj; `agg` = mean / geom /
  median / dt_weighted; `group` = contiguous / sort_A / sort_dt / balanced
  k-means).
- `server_mamba2.py` — `CudaEnhancer2` (same fused LayerNorm/conv-stack
  kernels and bf16 autocast as `server_cuda.CudaEnhancer`, only the scan
  changes) and `scalar_a_enhancer` (scalar-A-only diagnostic).
- `modal_mamba2.py` — Modal L40S harness: `run_eval` (quality + 30 s window
  benchmark + saved outputs), `run_calibrate` (layer-wise A/dt fit),
  `run_finetune` (feasibility fine-tune), `E2E` (600 s CLI-like streaming
  timing with GPU-pass instrumentation).
- `make_clips.py` — builds the 17-clip held-out set + `bench30.wav` /
  `bench600.wav` from real speech (whisper.cpp `jfk.wav`, Open Speech
  Repository `OSR_us_000_0010_8k.wav`, macOS `say` TTS in en/es/fr/de).
- `eval_utils.py` — SI-SDR, LSD (same definition as `scripts/eval_quality.py`),
  high-band energy diff, max-abs, RMS ratio.
- `score_local.py` — PESQ-WB (16 kHz) and STOI on saved outputs.
- `check_cpu.py` — CPU checks (SSD math vs loop recurrence, branch conversion
  error by headdim/agg/group, full-model conversion smoke).

Conversion details: `in_proj`, `conv1d`, `x_proj`, `out_proj` and per-channel
`D` are exact (after an optional channel permutation); `dt_proj` weight/bias
are averaged per head; `A` (negative, `[d_inner, 16]`) is aggregated to one
scalar per head. `headdim=1` is the highest-fidelity conversion (only A is
averaged over the 16 state dims); `headdim=64` is the fast SSD shape.

## Evaluation set and metric references

17 clips, 48 kHz mono 16-bit WAV, ~170 s total (`make_clips.py`):
`clean_jfk`, `clean_osr_8k`, `noisy_white_5db_jfk`, `noisy_white_15db_jfk`,
`noisy_pink_10db_jfk`, `noisy_babble_10db_jfk`, `reverb_rt60_0.6_jfk`,
`clipped_jfk`, `codec_mp3_64k_jfk`, `codec_opus_24k_jfk`, `wideband_hiss_jfk`,
`clean_tts_en`, `noisy_white_10db_tts_en`, `clean_control_tts_en`,
`clean_tts_es`, `clean_tts_fr`, `clean_tts_de`.

All models run through the same `process_audio` pipeline with identical
settings: `sr=48000, window=0 (auto), hop=0 (auto), silence_skip=True,
mono=False, out_fmt="wav"`; production bf16 uses `amp="bf16", pad_mode=3`
(fused kernels), fp32 reference uses `amp="none", pad_mode=3`, candidates use
`amp="bf16", pad_mode=0`.

Every metric is stated against its reference:

- **vs fp32**: candidate output vs production fp32 output (same input/settings).
- **vs prod bf16**: candidate output vs current production bf16 output.
- **vs clean ground truth**: output vs the clean source speech (only for the
  10 degraded clips derived from `clean_jfk` / `clean_tts_en`).
- SI-SDR/LSD at 48 kHz; PESQ-WB/STOI at 16 kHz (resampled from 48 kHz).

The comprehensive suite being built by REUS-64/REUS-71 was not available at
the time of this run; this 17-clip set plus `scripts/eval_quality.py` covers
clean/noise/reverb/clipping/codec/wideband/8 kHz/multilingual conditions.

## Zero-shot quality (17 clips)

SI-SDR vs production bf16 (dB), per condition:

| clip | prod vs fp32 | h64 c64 sort_dt | h64 c128 sort_dt | h32 c64 sort_dt | h16 c64 sort_dt | h64 c64 contig | scalar_a |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean_jfk | 44.01 | -5.46 | -5.48 | -5.28 | -5.01 | -9.20 | -14.00 |
| clean_osr_8k | 44.15 | 2.27 | 2.25 | 3.83 | 3.89 | -5.62 | -10.53 |
| noisy_white_5db_jfk | 44.17 | 0.12 | 0.15 | -0.20 | 1.57 | -7.86 | -19.11 |
| noisy_white_15db_jfk | 44.20 | -3.40 | -3.38 | -2.87 | -2.34 | -8.36 | -20.14 |
| noisy_pink_10db_jfk | 44.68 | -4.03 | -4.02 | -3.26 | -2.64 | -8.67 | -21.86 |
| reverb_rt60_0.6_jfk | 38.60 | -16.20 | -16.11 | -14.88 | -14.52 | -18.45 | -30.94 |
| clipped_jfk | 42.87 | -6.08 | -6.10 | -6.26 | -5.11 | -8.33 | -20.72 |
| codec_mp3_64k_jfk | 44.72 | -5.06 | -5.03 | -4.90 | -4.61 | -8.72 | -13.32 |
| codec_opus_24k_jfk | 44.29 | -4.14 | -4.14 | -3.48 | -3.31 | -7.84 | -13.17 |
| wideband_hiss_jfk | 44.39 | -3.46 | -3.47 | -3.45 | -2.58 | -8.08 | -15.01 |
| clean_tts_en | 45.23 | 4.94 | 4.95 | 5.91 | 6.47 | 1.80 | -19.57 |
| noisy_white_10db_tts_en | 45.73 | 9.09 | 9.11 | 9.56 | 10.61 | 1.83 | -21.72 |
| clean_control_tts_en | 45.23 | 4.94 | 4.95 | 5.91 | 6.47 | 1.80 | -19.57 |
| clean_tts_es | 46.17 | -5.27 | -5.27 | -7.22 | -5.69 | -6.73 | -17.76 |
| clean_tts_fr | 45.79 | -1.37 | -1.37 | -2.06 | -1.00 | -2.70 | -17.63 |
| clean_tts_de | 45.80 | 5.21 | 5.19 | 5.50 | 6.21 | 1.08 | -17.74 |
| noisy_babble_10db_jfk | 44.51 | -7.81 | -7.85 | -8.69 | -8.04 | -11.22 | -12.82 |
| **mean** | **44.38** | **-2.10** | **-2.10** | **-1.87** | **-1.15** | **-6.19** | **-17.97** |
| **worst** | **38.60** | **-16.20** | **-16.11** | **-14.88** | **-14.52** | **-18.45** | **-30.91** |
| **best** | **46.17** | **9.09** | **9.11** | **9.56** | **10.61** | **1.83** | **-10.53** |

LSD vs production bf16 (dB, lower is better): h64 c64 mean 19.54 / worst
26.66; h16 c64 mean 18.63 / worst 26.31; scalar_a mean ~22 / worst ~31.

PESQ-WB / STOI vs production bf16 (16 kHz):

| model | PESQ mean | PESQ worst | STOI mean | STOI worst |
|---|---:|---:|---:|---:|
| prod bf16 vs fp32 | 4.64 | 4.63 | 1.000 | 1.000 |
| h64 c64 sort_dt | 1.38 | 1.04 | 0.756 | 0.520 |
| h16 c64 sort_dt | 1.48 | 1.03 | 0.777 | 0.498 |
| scalar_a | 1.08 | 1.03 | 0.593 | 0.396 |

vs clean ground truth (10 degraded clips): production PESQ-WB 1.59-2.95,
STOI 0.71-0.98; h64 c64 zero-shot PESQ-WB 1.03-1.91, STOI 0.38-0.94;
scalar_a PESQ-WB 1.03-1.15, STOI 0.27-0.67.

## Layer-wise calibration (h64 c64 sort_dt)

40 steps/block, Adam lr 1e-2, 2 x 2 s calibration clips (`clean_jfk`,
`noisy_white_5db_jfk`), teacher-forced to production block outputs. Per-block
MSE dropped substantially (block 0 0.203->0.158, block 10 0.803->0.166, block
20 1.095->0.379, block 28 2.353->1.095), but end-to-end SI-SDR vs production
is still **-14.71 dB worst (reverb) / +10.78 dB best (noisy TTS)**; mean
-1.3 dB. PESQ-WB vs production on the four listening clips: 1.16-1.39;
STOI 0.56-0.74.

## Speed and cost (L40S, $1.99/GPU-hour)

30 s / 48 kHz bf16 window (median of 3 interleaved runs, warmup excluded):

| model | window s | model s | blocks s | peak mem MB | vs prod |
|---|---:|---:|---:|---:|---:|
| production bf16 | 0.8934 | 0.8907 | 0.8094 | 7329.8 | 1.00x |
| scalar_a | 0.8886 | 0.8862 | 0.8053 | 7329.8 | 1.00x |
| h64 c64 sort_dt | 1.4819 | 1.4771 | 1.3932 | 7329.8 | 0.60x |
| h64 c128 sort_dt | 1.4974 | 1.4931 | 1.4081 | 7329.8 | 0.60x |
| h32 c64 sort_dt | 1.7639 | 1.7591 | 1.6719 | 7329.8 | 0.51x |
| h16 c64 sort_dt | 2.5415 | 2.5383 | 2.4483 | 7329.8 | 0.35x |
| h64 c64 contiguous | 1.4813 | 1.4767 | 1.3928 | 7329.8 | 0.60x |

Peak memory is identical because the peak is in the shared encoder/decoder
path (the scan itself is not the peak). The fine-tuned h64 c64 model is
1.4879 s/window (blocks 1.3993 s), same as zero-shot.

End-to-end 600 s mono 48 kHz WAV (25% overlap: 41 windows, FLAC output,
ephemeral `modal run` streaming path; `wall_s` = local call wall from before
the remote call to after writing the output; shell wall includes `modal run`
CLI startup; GPU pass = sum of timed window calls inside the container):

| model | shell wall s | wall_s s | in-container s | GPU pass s | output MB | GPU-only $/audio-hr | end-to-end $/audio-hr | 10-min file end-to-end $ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| production bf16 | 67.29 | 62.4 | 39.0 | 37.04 | 43.2 | 0.123 | 0.207 | 0.0345 |
| Mamba-2 zero-shot | 133.18 | 127.91 | 63.0 | 60.99 | 49.3 | 0.202 | 0.424 | 0.0707 |
| Mamba-2 fine-tuned | 128.35 | 123.21 | 62.3 | 60.73 | 51.0 | 0.202 | 0.409 | 0.0681 |

Per audio-minute: production GPU-only 3.70 s ($0.00205), end-to-end 6.24 s
($0.00345); Mamba-2 zero-shot GPU-only 6.10 s ($0.00337), end-to-end 12.79 s
($0.00707); fine-tuned GPU-only 6.07 s ($0.00336), end-to-end 12.32 s
($0.00681). The Mamba-2 candidate is **1.65x slower GPU pass** and **1.91-1.98x
slower end-to-end wall** than production.

## Feasibility fine-tune (150 steps)

Setup: student = converted h64 c64 sort_dt Mamba-2 model; teacher = production
bf16 model (frozen); data = 13 clean clips (12 multilingual TTS + 8 kHz OSR)
with on-the-fly random white/pink noise 0-20 dB SNR, synthetic reverb (40%),
hard clipping (20%), gain +-6 dB; batch 1 x 2 s crop; loss = MSE(compressed
magnitude) + 2*MSE(complex components) vs teacher; AdamW lr 5e-5 (base) /
2e-4 (A_log + dt_proj), grad clip 1.0; best validation checkpoint at step 100.
Training time 190.4 s after the first step (first step 98.7 s includes Triton
autotune); total Modal run 320.4 s. A first 250-step attempt at lr 2e-4/1e-3
diverged after step 50 (non-finite loss) and was discarded.

Validation SI-SDR vs teacher: step 25 12.91/17.18 dB (clean_jfk /
noisy_white_5db_jfk), step 50 13.04/18.24, step 75 12.95/18.28, step 100
13.77/18.60 (best), step 125 11.64/17.54, step 150 12.46/18.05.

Final eval (17 clips, best checkpoint) SI-SDR vs production bf16 (dB):

| clip | prod vs fp32 | zero-shot h64 | fine-tuned 150 |
|---|---:|---:|---:|
| clean_jfk | 44.01 | -5.46 | 6.34 |
| clean_osr_8k | 44.15 | 2.27 | 17.66 |
| noisy_white_5db_jfk | 44.17 | 0.12 | 14.52 |
| noisy_white_15db_jfk | 44.20 | -3.40 | 8.63 |
| noisy_pink_10db_jfk | 44.68 | -4.03 | 9.20 |
| reverb_rt60_0.6_jfk | 38.60 | -16.20 | -8.96 |
| clipped_jfk | 42.87 | -6.08 | 1.73 |
| codec_mp3_64k_jfk | 44.72 | -5.06 | 6.48 |
| codec_opus_24k_jfk | 44.29 | -4.14 | 8.75 |
| wideband_hiss_jfk | 44.39 | -3.46 | 7.79 |
| clean_tts_en | 45.23 | 4.94 | 20.38 |
| noisy_white_10db_tts_en | 45.73 | 9.09 | 21.98 |
| clean_control_tts_en | 45.23 | 4.94 | 20.38 |
| clean_tts_es | 46.17 | -5.27 | 21.90 |
| clean_tts_fr | 45.79 | -1.37 | 22.11 |
| clean_tts_de | 45.80 | 5.21 | 22.42 |
| noisy_babble_10db_jfk | 44.51 | -7.81 | 8.26 |
| **mean** | **44.38** | **-2.10** | **11.0** |
| **worst** | **38.60** | **-16.20** | **-8.96** |
| **best** | **46.17** | **9.09** | **22.42** |

PESQ-WB / STOI vs production bf16: mean 3.03 / worst 1.343 (babble); STOI
mean 0.957 / worst 0.741 (reverb). vs clean ground truth (10 degraded clips):
PESQ-WB mean 2.02 / worst 1.407 (clipped), STOI mean 0.790 / worst 0.604
(reverb). Still far from parity; in-domain TTS improves most, held-out JFK
conditions (reverb, clipping, babble) remain poor.

## Fine-tuning compute estimate

Measured throughput (student + teacher forward/backward, batch 1 x 2 s crop,
non-fused path, bf16 autocast): ~0.62 s/step after autotune = **3.2 audio-hours
per GPU-hour** (conservative; ground-truth training without the teacher and
with larger batches/optimized kernels could plausibly reach ~4x that, ~12.9
audio-hours per GPU-hour). L40S at $1.99/GPU-hour:

| dataset | epochs | measured GPU-h | measured $ | optimistic 4x GPU-h | optimistic 4x $ |
|---|---:|---:|---:|---:|---:|
| 10 h (e.g. VoiceBank+DEMAND ~9.4 h) | 50 | 155 | $308 | 39 | $77 |
| 100 h | 50 | 1,550 | $3,085 | 388 | $772 |
| 1,000 h | 50 | 15,500 | $30,850 | 3,876 | $7,713 |

The model card says training clips are < 10 s and the model is multilingual /
universal; the original training set is not published in the card and is
likely much larger than 100 h. Even the optimistic 10 h estimate is ~$77 and
would not cover the multilingual/universal conditions; a real fine-tune is a
multi-hundred-to-multi-thousand-dollar training project. Given that the
Mamba-2 model is also 1.66x slower per window and 1.9x slower end-to-end, the
expected return is negative.

## Reproduction

```bash
WORK=/tmp/mamba2-ssd

# clips (real speech + synthetic conditions; needs whisper.cpp jfk.wav,
# OpenSLR OSR_us_000_0010_8k.wav and macOS `say` for the TTS clips)
python experiments/mamba2_ssd/make_clips.py --out $WORK/clips

# zero-shot quality + 30 s window benchmark (L40S, ~2 min without bench600)
python -m modal run experiments/mamba2_ssd/modal_mamba2.py::eval_main \
    --clips-dir $WORK/clips --out-name run1

# layer-wise calibration
python -m modal run experiments/mamba2_ssd/modal_mamba2.py::calib_main \
    --clips-dir $WORK/clips --out-name calib1 --steps 40

# feasibility fine-tune (150 steps, stable lr)
python -m modal run experiments/mamba2_ssd/modal_mamba2.py::ft_main \
    --clips-dir $WORK/clips --train-dir $WORK/clips/train \
    --out-name ft150 --steps 150 --eval-every 25 --batch-size 1 \
    --lr 5e-5 --scan-lr 2e-4

# end-to-end 600 s timing (prod / candidate / fine-tuned)
python -m modal run experiments/mamba2_ssd/modal_mamba2.py::e2e_main \
    --input $WORK/clips/bench600.wav \
    --output $WORK/e2e_prod.flac --which prod

# PESQ/STOI on saved outputs (needs pesq + pystoi + scipy)
python experiments/mamba2_ssd/score_local.py \
    --run-dir $WORK/out/run1 --clips-dir $WORK/clips
```

Listening samples and notes are in the REUS-65 handoff directory (not
committed; audio is gitignored).

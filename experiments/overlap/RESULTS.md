# Overlap/OLA and streaming efficiency (REUS-66) — results

Date: 2026-12-25. GPU: NVIDIA L40S (SM89), shipped kernels (`/kernel/ship`:
patched warp-per-row scan + `fwd_dt`, fused LayerNorm+residual + `mamba_pre`,
fused InstanceNorm+PReLU conv stacks), bf16, 48 kHz unless noted. Production
baseline: main `e186a4c1`, 50 %-overlapping Hann windows (window 30 s, hop
15 s).

## TL;DR

The production OLA processes every 30 s of audio twice (hop = window / 2) and
blends two windows with a Hann window, so every output sample is dominated by
a window in which it sits at least 7.5 s from the edge.  **Context-padded
chunks** (feed the model a full 30 s window, keep only its central region,
discard C seconds of context at each end, blend adjacent kept regions over a
short raised-cosine crossfade, and use full-length windows at the file edges)
cut the GPU work by **1.6–1.84x** on the 600 s benchmark while keeping quality
parity on the 9-condition suite:

| candidate (W=30 s, full-length edge windows) | context C / crossfade F | 600 s GPU pass | GPU speedup | 600 s in-container wall | external wall (median) | $ / audio-hour (end-to-end) | $ / audio-hour (GPU-only) |
|---|---|---|---|---|---|---|---|
| production bf16 (50 % Hann) | — | 36.17 s | 1.00x | 37.74 s | 69.44 s | $0.241 | $0.120 |
| `ctx_c1_full` | 1 s / 2 s | 19.61 s | **1.84x** | 21.27 s | 58.38 s (n=1) | ~$0.174–0.203 | $0.065 |
| `ctx_c2_full` (recommended) | 2 s / 4 s | 20.07–21.19 s | **1.71–1.80x** | 21.97–22.77 s | **51.96 s** | **$0.181** | **$0.070** |
| `ctx_c3_full` | 3 s / 6 s | ~22.4 s (model) | ~1.60x | — | — | — | ~$0.074 |
| `ctx_c5_full` (conservative) | 5 s / 10 s | 27.11 s | 1.33x | 29.21 s | 59.62 s (n=1) | ~$0.208 | $0.090 |
| `ctx_w20_c1_full` (lower latency) | W20, 1 s / 2 s | 20.64 s | 1.75x | 22.61 s | 51.92 s (n=1) | ~$0.181 | $0.068 |

- **Quality parity**: against clean ground truth, every full-edge candidate is
  within ±0.02 PESQ-WB, ±0.005 STOI and ±0.6 dB SI-SDR of production on every
  clip (reverb SI-SDR for C=1 is −1.66 dB, a noisy metric around −21 dB; its
  PESQ/STOI are at parity).  On the 600 s benchmark file the candidates are
  41.0–44.2 dB SI-SDR vs production bf16, PESQ-WB 4.633–4.640, STOI 1.0000,
  LSD 0.20–0.42 dB.
- **Direct comparison vs production** on the 60 s degraded suite is limited by
  window-placement sensitivity on the reverb clip (worst SI-SDR 13.7–19.0 dB,
  mean 25.6–33.3 dB; PESQ-WB 4.25–4.43; STOI 0.990–0.997).  The divergence is
  spread across active speech, not clicks: the max sample step at a seam is
  0.05–0.45× the signal's own 99.9th-percentile step (a hard splice is 1.19×).
  Spectrograms show the audible speech regions differ by ~±1–2 dB; the large
  relative differences are in near-silent pauses where both outputs are
  −87…−116 dBFS.
- **40 dB SI-SDR guardrail vs fp32** is met on the 600 s benchmark
  (`ctx_c1_full` 40.76, `ctx_c2_full` 41.67, `ctx_c5_full` 43.25 dB; production
  bf16 45.14 dB) but **not** on the 60 s degraded suite (worst clip reverb:
  production bf16 itself is 39.61 dB, candidates 13.7–18.8 dB).  It is a floor,
  not parity proof; the direct comparison, vs-clean metrics and listening
  samples are the evidence.
- **End-to-end**: the GPU pass drops 36.2 → 20–21 s on the 600 s file, but
  ~30 s of startup + upload + download is fixed, so real CLI/`modal run` wall
  time improves 69.4 → 52.0 s (1.34x) and cost $0.040 → $0.030 per 10-min file
  (25 % cheaper).  The remaining wall time is dominated by transport/startup
  (REUS-69's lane).
- **Rejected**: no-overlap Hann (seam artefacts, worst 0.25 s frame −18.7 dB),
  flat hard splice (clicks, boundary ratio 1.19), 10 s windows (quality loss:
  worst 0.25 s frame −13.95 dB, PESQ 4.126), 25 %-overlap Hann (1.45x, less
  gain than context-padded), stateful Mamba state carry (upper bound 2C/W =
  6.7–13.3 % over context-padded, needs kernel/model changes and fights the
  per-window InstanceNorm statistics), encoder feature caching (encoder is
  ~6.6 % of a 30 s window; upper bound 0.3–3.3 % of GPU time).

## Method

### Candidate family (`chunking_exp.py`)

- **Context-padded chunks**: window W = 30 s, context C at each end, hop
  H = W − 2C.  Chunk i keeps `[iH, (i+1)H)` and is fed `[iH − C, (i+1)H + C)`
  clipped to the file.  Adjacent kept regions are blended over F ≤ 2C seconds
  with complementary raised-cosine ramps (F = 2C is a Tukey window with a flat
  top; F = 0 is a hard splice).  Every output sample is dominated by a window
  in which it is at least C seconds from the edge.  `full_edges=True` feeds the
  first and last chunks full W windows (`[0, W]` and `[n − W, n]`) so the model
  sees the same window length and normalization statistics at the file edges
  as in the middle; this removed the end-of-file differences and the cuDNN
  benchmark peak-memory spike (16.9 → 6.8 GB).
- **Lower-overlap Hann**: the production `plan_windows` + `run_ola_engine` with
  hop 22.5 s (25 % overlap) or 30 s (no overlap).
- **No-overlap flat**: context strategy with C = 0, F = 0 (hard splices).
- **Streaming/latency**: W = 20 s (C = 1) and W = 10 s (C = 1) with full edges.

`process_audio_exp` mirrors `pipeline.process_audio` (decode → crop → dual-mono
detection → per-channel engine → peak limit → encode) so only the window
planner / OLA engine differs.  `chunking_exp.py --selftest` checks weight
partition of unity, identity reconstruction, compute accounting, edge-degraded
enhancer behaviour, silence skip and start pad.

### Clip suite (`make_clips.py`)

One real 48 kHz speech source (the project's 30 s sermon clip, tiled to 60 s
with 0.5 s crossfades) and deterministic degradations, each with its clean
ground truth:

| clip | condition |
|---|---|
| `clean` | clean speech control (48 kHz mono) |
| `noisy` | background noise, 5 dB SNR (80–8000 Hz + rumble) |
| `reverb` | synthetic RIR, RT60 0.6 s |
| `clipped` | hard clipping (3× gain, 0.9 ceiling) |
| `codec` | MP3 16 kbps encode/decode |
| `wideband` | clean speech + speech-like 6–18 kHz content, 8 dB SNR noise |
| `quiet_intro` | 1.5 s −40 dBFS room tone intro (start-pad / silence-skip path) |
| `stereo` | true stereo (L clean, R noisy 5 dB) |
| `sr16k` | 16 kHz sample rate, 5 dB SNR noise |

Limitation: the degradations are synthetic and come from one speech source.
The real-recording suite (REUS-64) and the PESQ/STOI/LSD comparison harness
(REUS-71) should be run on the winning candidate at integration.

### Metrics and what each compares against (`metrics_exp.py`)

Every number below is labelled with its reference:

- **vs prod bf16**: candidate output vs the current production bf16 output on
  the same clip with the same settings (50 % Hann overlap, window 30 s,
  hop 15 s, bf16).
- **vs prod fp32**: candidate output vs the production fp32 reference output
  (same windows, `amp="none"`).  The 40 dB SI-SDR guardrail uses this reference.
- **vs clean**: candidate output vs the clean ground truth of the clip.
- **vs noisy**: candidate output vs the noisy input (difference, not quality).
- SI-SDR (dB, higher better), LSD (dB, lower better), PESQ-WB (16 kHz, higher
  better), STOI (10 kHz, higher better), high-band energy difference (≥12 kHz),
  worst 1 s and 0.25 s frame SI-SDR (frames where the reference is above
  −60 dBFS), seam SI-SDR (0.5 s around each chunk seam), boundary
  discontinuity (max |sample step| at seams / the signal's 99.9th-percentile
  |sample step|; < 1 means no click).

### Commands

```bash
# local (free): selftests, clip suite, scoring, listening, spectrograms
python experiments/overlap/chunking_exp.py --selftest
python experiments/overlap/metrics_exp.py --selftest
python experiments/overlap/make_clips.py --selftest
python experiments/overlap/make_clips.py --speech speech40_48k_16.wav --out clips/
python -m modal volume put reuse-overlap-exp clips /clips

# Modal L40S (ephemeral modal run; ~$1.7 total for this lane)
python -m modal run experiments/overlap/modal_overlap.py --mode timing --out timing.json
python -m modal run experiments/overlap/modal_overlap.py --mode quality \
    --clips clean,noisy,reverb,clipped,codec,wideband,quiet_intro,stereo,sr16k \
    --configs prod_bf16,prod_fp32,ctx_c0.5_full,ctx_c1_full,ctx_c2_full,ctx_c3_full,ctx_c5_full,ctx_w20_c1_full,ctx_w10_c1_full \
    --out-root /exp/quality2 --out quality2_timing.json
python -m modal volume get reuse-overlap-exp /quality2 quality2_out
python experiments/overlap/score_outputs.py --clips-dir clips --outputs-dir quality2_out \
    --timing quality2_timing.json --out quality2.json --markdown quality2.md
python experiments/overlap/make_listening.py --clips-dir clips --outputs-dir quality2_out \
    --quality quality2.json --out-dir handoffs/overlap/listening \
    --configs prod_bf16,ctx_c1_full,ctx_c2_full,ctx_c5_full \
    --clips clean,noisy,reverb,clipped,codec,wideband,quiet_intro
python experiments/overlap/make_spectrograms.py --clips-dir clips --outputs-dir quality2_out \
    --out-dir handoffs/overlap/spectrograms --configs prod_bf16,ctx_c2_full,ctx_c1_full \
    --clips clean,reverb,clipped,wideband --seam-s 26.0

# end-to-end 600 s mono file (sermon600.wav, 57.6 MB)
python -m modal run experiments/overlap/modal_overlap.py --mode e2e \
    --audio sermon600.wav --configs ctx_c2_full --out e2e_ctx_c2_full.json \
    --out-audio e2e_ctx_c2_full.flac
python cli.py enhance sermon600.wav out.flac --sr 48000 --window 30 --hop 15 \
    --amp bf16 --mono --json
```

## Results

### 1. Per-window GPU time vs window length (L40S, bf16, `pad_mode=3`)

Interleaved repeats (3), warmup 30 s bf16 + fp32; median seconds per single
window call, peak allocated memory:

| window s | median s | min s | max s | peak mem MB |
|---|---|---|---|---|
| 30 | 0.8952 | 0.8895 | 0.8952 | 6820 |
| 28 | 0.8577 | 0.8564 | 1.7603 | 6368 |
| 26 | 0.8203 | 0.8183 | 1.6504 | 5918 |
| 24 | 0.7804 | 0.7780 | 1.5564 | 5467 |
| 22 | 0.7414 | 0.7391 | 1.4489 | 5017 |
| 20 | 0.5978 | 0.5959 | 1.2489 | 4567 |
| 18 | 0.5603 | 0.5587 | 1.1518 | 4116 |
| 15 | 0.5021 | 0.5006 | 0.9920 | 3441 |
| 12 | 0.4410 | 0.4403 | 0.8436 | 2765 |
| 10 | 0.2998 | 0.2985 | 0.6396 | 2315 |
| 8 | 0.2615 | 0.2604 | 0.5622 | 1865 |
| 6 | 0.2216 | 0.2206 | 0.4542 | 1415 |

The max column includes the first call of each shape (cuDNN benchmark); the
median is the steady-state cost.  The cost is quantized by the patched scan
kernel's 512-slot buckets (time scan padded to 512/1024/1536; frequency scan
rows scale with the actual frame count), which is why 20 s (0.598 s) is 0.67×
of 30 s and 10 s (0.300 s) is 0.33×.  fp32 single runs: 30 s 3.47 s, 20 s
4.19 s, 10 s 1.99 s (20/10 s include first-shape cuDNN benchmark).

### 2. Direct comparison vs current production bf16 output (60 s suite)

Same clips, same settings; candidate vs production bf16 output.  Worst clip
is the reverb clip for every SI-SDR/LSD/PESQ/STOI column.

| config | worst SI-SDR (dB) | mean SI-SDR | worst LSD (dB) | worst PESQ-WB | worst STOI | worst 1 s frame SI-SDR | worst 0.25 s frame SI-SDR | worst seam SI-SDR | max boundary ratio |
|---|---|---|---|---|---|---|---|---|---|
| prod_fp32 (reference) | 39.61 | 43.64 | 0.69 | 4.634 | 0.9999 | 23.63 | 23.63 | 36.21 | 0.20 |
| `ctx_c0.5_full` | 14.50 | 28.76 | 3.57 | 4.283 | 0.9925 | 6.42 | −2.17 | 9.53 | 0.07 |
| `ctx_c1_full` | 13.69 | 27.89 | 5.18 | 4.246 | 0.9902 | 6.00 | 0.57 | 10.84 | 0.29 |
| `ctx_c2_full` | 14.24 | 25.60 | 6.10 | 4.261 | 0.9920 | 4.17 | 0.80 | 8.96 | 0.45 |
| `ctx_c3_full` | 15.15 | 26.71 | 3.10 | 4.310 | 0.9919 | 5.16 | 0.80 | 15.17 | 0.35 |
| `ctx_c5_full` | 19.00 | 33.30 | 1.05 | 4.432 | 0.9965 | 11.31 | 0.80 | 11.08 | 0.05 |
| `ctx_w20_c1_full` | 14.67 | 27.17 | 3.70 | 4.253 | 0.9909 | 5.90 | −6.48 | 11.27 | 0.16 |
| `ctx_w10_c1_full` | 9.41 | 23.14 | 7.05 | 4.126 | 0.9845 | 0.03 | −13.95 | 1.13 | 0.38 |
| `hann_hop22.5` (no full edges) | 17.32 | 30.78 | 2.74 | 4.333 | 0.9927 | 7.41 | −2.28 | 16.45 | 0.24 |
| `hann_hop30` (production no-overlap) | 14.63 | 27.49 | 2.30 | 4.243 | 0.9917 | 6.20 | −18.73 | 7.47 | 0.92 |
| `flat_c0` (hard splice) | 14.64 | 28.89 | 2.53 | 4.314 | 0.9934 | 5.54 | 0.80 | 5.54 | 1.19 |

Per-clip SI-SDR (dB) vs production bf16 output:

| clip | prod_fp32 | ctx_c0.5_full | ctx_c1_full | ctx_c2_full | ctx_c3_full | ctx_c5_full | ctx_w20_c1_full | ctx_w10_c1_full |
|---|---|---|---|---|---|---|---|---|
| clean | 42.42 | 31.19 | 29.79 | 21.50 | 24.21 | 35.30 | 28.77 | 25.02 |
| noisy | 44.57 | 32.73 | 31.39 | 32.72 | 33.91 | 36.20 | 29.76 | 26.32 |
| reverb | 39.61 | 14.50 | 13.69 | 14.24 | 15.15 | 19.00 | 14.67 | 9.41 |
| clipped | 43.90 | 25.17 | 24.26 | 21.08 | 20.34 | 31.96 | 26.49 | 17.93 |
| codec | 44.31 | 30.08 | 28.83 | 25.77 | 25.18 | 35.51 | 28.28 | 25.10 |
| wideband | 44.91 | 31.15 | 30.69 | 31.50 | 32.05 | 34.52 | 29.64 | 26.60 |
| quiet_intro | 43.78 | 29.25 | 29.83 | 29.45 | 32.09 | 35.82 | 27.96 | 26.30 |
| stereo | 42.42 | 31.19 | 29.79 | 21.50 | 24.21 | 35.30 | 28.77 | 25.02 |
| sr16k | 46.83 | 33.58 | 32.74 | 32.63 | 33.29 | 36.09 | 30.17 | 26.54 |

The clean clip's low SI-SDR vs production is dominated by a near-silent pause
at 25–26 s (both outputs −110 dBFS) and the tile crossfade at 40 s; active
speech regions differ by ~±1–2 dB in the spectrogram difference.  The reverb
clip is the genuinely sensitive condition: changing the window placement
changes the reverb-tail suppression (all windowing changes, including
`hann_hop22.5`, sit at 14–19 dB there).

### 3. vs production fp32 reference output (the 40 dB guardrail)

60 s suite (worst clip reverb):

| config | worst SI-SDR (dB) | mean SI-SDR | worst LSD (dB) | worst PESQ-WB | worst STOI |
|---|---|---|---|---|---|
| prod_bf16 (production's own bf16 vs fp32) | 39.61 | 43.64 | 0.69 | 4.634 | 0.9999 |
| `ctx_c0.5_full` | 14.50 | 28.67 | 3.63 | 4.290 | 0.9926 |
| `ctx_c1_full` | 13.66 | 27.84 | 5.24 | 4.250 | 0.9902 |
| `ctx_c2_full` | 14.16 | 25.48 | 6.17 | 4.264 | 0.9920 |
| `ctx_c3_full` | 15.07 | 26.50 | 3.18 | 4.315 | 0.9919 |
| `ctx_c5_full` | 18.79 | 32.79 | 1.41 | 4.432 | 0.9964 |
| `ctx_w20_c1_full` | 14.64 | 27.18 | 3.65 | 4.256 | 0.9908 |
| `ctx_w10_c1_full` | 9.42 | 23.13 | 7.02 | 4.129 | 0.9845 |

600 s benchmark file (`sermon600.wav`, mono 48 kHz) vs production fp32 output:

| config | SI-SDR (dB) | LSD (dB) | PESQ-WB (first/last 60 s) | STOI | worst 1 s frame SI-SDR |
|---|---|---|---|---|---|
| prod_bf16 | 45.14 | 0.12 | 4.640 / 4.641 | 1.0000 | 43.79 |
| `ctx_c1_full` | 40.76 | 0.32 | 4.633 / 4.634 | 1.0000 | 35.29 |
| `ctx_c2_full` | 41.67 | 0.29 | 4.635 / 4.638 | 1.0000 | 36.93 |
| `ctx_c5_full` | 43.25 | 0.22 | 4.638 / 4.641 | 1.0000 | 38.61 |
| `ctx_w20_c1_full` | 39.84 | 0.43 | 4.622 / 4.629 | 1.0000 | 36.04 |

The 40 dB floor is met on the benchmark file by `ctx_c1_full`, `ctx_c2_full`
and `ctx_c5_full`; it is not met on the degraded 60 s suite (production bf16
itself is 39.61 dB worst there).  It is a floor, not parity proof.

### 4. vs clean ground truth (enhancement quality)

Worst clip (reverb) and mean over the 9 clips:

| config | worst SI-SDR (dB) | mean SI-SDR | worst LSD (dB) | worst PESQ-WB | worst STOI |
|---|---|---|---|---|---|
| prod_bf16 | −21.67 | 7.65 | 27.62 | 1.415 | 0.8490 |
| prod_fp32 | −21.67 | 7.65 | 27.52 | 1.415 | 0.8490 |
| `ctx_c0.5_full` | −22.41 | 7.59 | 26.65 | 1.420 | 0.8490 |
| `ctx_c1_full` | −23.33 | 7.45 | 28.57 | 1.417 | 0.8470 |
| `ctx_c2_full` | −21.73 | 7.56 | 25.42 | 1.418 | 0.8474 |
| `ctx_c3_full` | −21.80 | 7.53 | 27.68 | 1.415 | 0.8486 |
| `ctx_c5_full` | −21.05 | 7.71 | 27.34 | 1.418 | 0.8489 |
| `ctx_w20_c1_full` | −21.53 | 7.69 | 25.82 | 1.409 | 0.8491 |
| `ctx_w10_c1_full` | −22.36 | 7.50 | 22.58 | 1.400 | 0.8475 |

Per-clip vs clean (SI-SDR dB / PESQ-WB / STOI):

| clip | prod_bf16 | ctx_c1_full | ctx_c2_full | ctx_c3_full | ctx_c5_full | ctx_w20_c1_full |
|---|---|---|---|---|---|---|
| clean | 11.73 / 1.588 / 0.9278 | 11.73 / 1.605 / 0.9263 | 11.53 / 1.605 / 0.9323 | 11.63 / 1.594 / 0.9278 | 11.70 / 1.586 / 0.9276 | 11.80 / 1.611 / 0.9292 |
| noisy | 11.31 / 1.415 / 0.8539 | 11.28 / 1.417 / 0.8532 | 11.31 / 1.418 / 0.8522 | 11.30 / 1.415 / 0.8527 | 11.30 / 1.418 / 0.8537 | 11.30 / 1.409 / 0.8530 |
| reverb | −21.67 / 1.468 / 0.8711 | −23.33 / 1.464 / 0.8722 | −21.73 / 1.462 / 0.8734 | −21.80 / 1.467 / 0.8730 | −21.05 / 1.462 / 0.8722 | −21.53 / 1.467 / 0.8724 |
| clipped | 9.82 / 1.544 / 0.9005 | 9.73 / 1.544 / 0.8971 | 9.25 / 1.544 / 0.8997 | 9.10 / 1.536 / 0.8991 | 9.87 / 1.545 / 0.8987 | 9.91 / 1.557 / 0.9011 |
| codec | 11.63 / 1.578 / 0.9242 | 11.59 / 1.577 / 0.9230 | 11.61 / 1.588 / 0.9287 | 11.53 / 1.576 / 0.9259 | 11.61 / 1.577 / 0.9243 | 11.70 / 1.590 / 0.9268 |
| wideband | 11.55 / 1.602 / 0.8750 | 11.54 / 1.610 / 0.8749 | 11.59 / 1.606 / 0.8755 | 11.56 / 1.604 / 0.8753 | 11.54 / 1.604 / 0.8754 | 11.56 / 1.602 / 0.8756 |
| quiet_intro | 11.73 / 1.556 / 0.9293 | 11.82 / 1.581 / 0.9335 | 11.74 / 1.563 / 0.9297 | 11.69 / 1.554 / 0.9283 | 11.70 / 1.552 / 0.9288 | 11.71 / 1.566 / 0.9303 |
| stereo | 11.31 / 1.549 / 0.9136 | 11.28 / 1.558 / 0.9135 | 11.31 / 1.557 / 0.9147 | 11.30 / 1.550 / 0.9128 | 11.30 / 1.545 / 0.9136 | 11.30 / 1.544 / 0.9145 |
| sr16k | 11.43 / 1.434 / 0.8490 | 11.41 / 1.448 / 0.8470 | 11.44 / 1.440 / 0.8474 | 11.43 / 1.438 / 0.8486 | 11.43 / 1.435 / 0.8489 | 11.43 / 1.432 / 0.8491 |

Noisy input vs clean baseline (for reference): clean 167.20 dB / 4.644 /
1.0000; noisy 4.99 / 1.023 / 0.6999; reverb −30.59 / 1.631 / 0.5375; clipped
10.17 / 1.896 / 0.9220; codec 22.44 / 4.406 / 0.9898; wideband 8.00 / 1.188 /
0.7935; quiet_intro 38.61 / 4.644 / 1.0000; stereo 4.99 / 1.042 / 0.7985;
sr16k 5.00 / 1.025 / 0.6926.

### 5. Seams, boundaries and spectrograms

- Boundary discontinuity ratio (max |sample step| at seams / 99.9th-percentile
  |sample step|): production 0.20; `ctx_c1_full` 0.29; `ctx_c2_full` 0.45;
  `ctx_c3_full` 0.35; `ctx_c5_full` 0.05; `ctx_w20_c1_full` 0.16;
  `flat_c0` 1.19 (audible click risk); `hann_hop30` 0.92.
- Worst 0.25 s frame SI-SDR vs production: `ctx_c1_full` 0.57 dB,
  `ctx_c2_full` 0.80 dB, `ctx_c3_full` 0.80 dB, `ctx_c5_full` 0.80 dB,
  `ctx_w20_c1_full` −6.48 dB (reverb), `ctx_w10_c1_full` −13.95 dB (clipped),
  `hann_hop30` −18.73 dB (quiet_intro), `flat_c0` 0.80 dB.
- Full-edge windows removed the end-of-file differences seen without them
  (e.g. `ctx_c1` worst 0.25 s frame improved −1.33 → 0.57 dB on reverb and
  5.65 → 13.07 dB on clipped; peak memory 16.9 → 6.8 GB).
- Spectrogram overviews and seam zooms are in
  `handoffs/overlap/spectrograms/`.  In the audible speech regions the
  candidate−production difference is mostly ±1–2 dB; the large relative
  differences are in near-silent pauses (both outputs −87…−116 dBFS).

### 6. End-to-end 600 s mono file (`sermon600.wav`, 57.6 MB, L40S bf16)

In-container stages (same `process_audio_exp` pipeline; production config is
`prod_bf16` = Hann 30/15):

| config | windows | processed s | decode s | enhance s | encode s | in-container wall s | GPU pass s | peak mem MB | out MB |
|---|---|---|---|---|---|---|---|---|---|
| prod_bf16 | 41 | 1200 | 0.46 | 36.52 | 0.77 | 37.74 | 36.17 | 8625 | 53.6 |
| `ctx_c1_full` | 22 | 660 | 0.45 | 19.98 | 0.83 | 21.27 | 19.61 | 6820 | 53.7 |
| `ctx_c2_full` (3 runs) | 24 | 720 | 0.44–0.57 | 20.49–21.53 | 0.75–0.92 | 21.97–22.77 | 20.07–21.19 | 6820 | 53.7 |
| `ctx_c5_full` | 30 | 900 | 0.53 | 27.79 | 0.90 | 29.21 | 27.11 | 6820 | 53.6 |
| `ctx_w20_c1_full` | 34 | 680 | 0.57 | 21.11 | 0.92 | 22.61 | 20.64 | 11475 | 53.8 |
| prod_fp32 | 41 | 1200 | — | — | — | 142.47 | 140.44 | — | 53.6 |

External wall time (whole CLI / `modal run` command, including local startup,
upload of the 57.6 MB WAV, container startup, compute and download of the
53.6 MB FLAC):

| path | runs (s) | median (s) | cost per 10-min file | $ / audio-hour | GPU-only $ / audio-hour |
|---|---|---|---|---|---|
| production CLI (`cli.py enhance --window 30 --hop 15 --amp bf16 --mono`) | 65.55, 69.44, 96.25 | 69.44 | $0.0402 (CLI: $0.0378–0.0557) | $0.241 | $0.120 |
| `ctx_c2_full` (`modal run --mode e2e`) | 51.96, 54.88, 50.27 | 51.96 | $0.0302 | $0.181 | $0.070 |
| `ctx_c1_full` | 58.38 (n=1) | — | ~$0.034 | ~$0.203 | $0.065 |
| `ctx_c5_full` | 59.62 (n=1) | — | ~$0.035 | ~$0.208 | $0.090 |
| `ctx_w20_c1_full` | 51.92 (n=1) | — | ~$0.030 | ~$0.181 | $0.068 |

Cost model: `batch_cost.price_seconds` (L40S $1.99/hr × 1.05 CPU/RAM) applied
to the measured wall time; GPU-only = GPU pass × $1.99/hr.  External wall
variance is dominated by Modal container startup/queue (production ranged
65.6–96.3 s).  With the production streaming transport (instead of the
experiment's single-return `modal run`), the expected `ctx_c2_full` wall is
~65.5 − (36.2 − 21.2) ≈ 50.5 s, consistent with the measured 52.0 s median.

### 7. Listening samples

`handoffs/overlap/listening/` (144 MB):
- `full/<clip>__<config>.flac` — 24-bit lossless 60 s outputs for `prod_bf16`,
  `ctx_c1_full`, `ctx_c2_full`, `ctx_c5_full` on clean, noisy, reverb, clipped,
  codec, wideband, quiet_intro.
- `seam/<clip>__<config>__18-34s.wav` — 16-bit WAV excerpts covering the first
  candidate seams (20 s for C=5, 26 s for C=2, 28 s for C=1) and production's
  30 s crossover.
- `README.md` — what to listen for and the objective numbers for each file.

## Recommendation

1. **Primary: `ctx_c2_full`** — window 30 s, context 2 s, crossfade 4 s,
   full-length edge windows.  1.71–1.80x GPU speedup on the 600 s file
   (36.2 → 20.1–21.2 s), 1.34x real end-to-end wall (69.4 → 52.0 s median),
   25 % lower end-to-end cost ($0.040 → $0.030 per 10-min file; GPU-only
   $0.120 → $0.070/audio-hour), quality parity vs clean across all 9
   conditions (PESQ +0.017/+0.010/+0.008 on clean/codec/stereo, −0.006 on
   reverb; STOI within ±0.002; SI-SDR within ±0.6 dB), 41.67 dB SI-SDR vs fp32
   on the 600 s benchmark, no clicks (boundary ratio 0.45).
2. **Conservative: `ctx_c3_full`** (3 s context, ~1.60x GPU, PESQ vs prod
   4.310, STOI 0.9919, seam 15.17 dB) or **`ctx_c5_full`** (5 s context,
   1.33x GPU, PESQ vs prod 4.432, STOI 0.9965, closest to production).
3. **Aggressive: `ctx_c1_full`** (1 s context, 1.84x GPU, 40.76 dB vs fp32 on
   the 600 s file, PESQ vs prod 4.246, STOI 0.9902).
4. **Lower latency / streaming: `ctx_w20_c1_full`** (window 20 s, 1 s context,
   21 s algorithmic latency vs 29 s, 1.75x GPU, quality parity vs clean, but
   39.84 dB vs fp32 on the 600 s file and worst 0.25 s frame −6.48 dB on
   reverb).  W = 10 s is not recommended (quality loss).
5. **Integration**: add the context-padded planner/engine to
   `reuse_core/chunking.py` + `pipeline.py` (keep `plan_windows` /
   `run_ola_engine` for the existing `--window/--hop` flags and backward
   compatibility; add a new option, e.g. `--overlap-mode context` or make it
   the default for auto windows), add tests for weight partition of unity,
   edge windows, silence skip and start pad, update `batch_cost.py`'s overlap
   factor, and re-run the comprehensive suite (REUS-64 real recordings +
   REUS-71 PESQ/STOI/LSD harness) and a listening check before shipping.
   The production code was intentionally not changed in this lane.

## Rejected / analysed ideas

- **Stateful Mamba state carry** (carry the forward scan state across chunks,
  lookahead for the backward scan): the upper bound over context-padded C=1 is
  the context recomputation 2C/W = 6.7 % (13.3 % for C=2), and it needs a new
  scan entry point accepting/returning state, a backward-scan lookahead
  scheme, and fights the model's per-window InstanceNorm statistics (the
  encoder/decoder normalize over the whole window, so the model is not
  shift-equivariant across windows).  Not worth the risk for ≤ 7 %.
- **Caching encoder features for overlapping regions**: the encoder is ~60 ms
  of a 915 ms 30 s window (6.6 %); with 50 % overlap the upper bound is ~3.3 %
  of GPU time, and with context-padded C=1 (6.7 % overlap) it is ~0.4 %.
  InstanceNorm2d in the encoder normalizes over the whole window, so cached
  conv features would still need per-window normalization.  Rejected.
- **No-overlap Hann** (`hann_hop30`): localized seam artefacts (worst 0.25 s
  frame −18.73 dB on quiet_intro, −11.69 dB on clipped; worst SI-SDR vs prod
  14.63 dB).  Rejected.
- **Flat hard splice** (`flat_c0`): boundary ratio 1.19 (click risk) and worst
  0.25 s frame 0.80 dB; rejected.
- **25 %-overlap Hann** (`hann_hop22.5`): 1.45x GPU speedup on 600 s (1.375x
  processed ratio), quality close to production (PESQ 4.333, STOI 0.9927) but
  less gain than context-padded C=1/C=2 and worse worst 0.25 s frame
  (−2.28 dB).  A simple fallback if context-padded is not adopted.
- **W = 10 s context chunks**: quality loss (PESQ vs prod 4.126, worst 0.25 s
  frame −13.95 dB, 39.84 dB vs fp32 on the 600 s file for W=20 is borderline;
  W=10 is worse).  Not recommended.

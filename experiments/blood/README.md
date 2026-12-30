# Blood prototype benchmark driver

Driver, reference metrics CLI and measured results for the Blood 0.0.27 audio
eval/front-end prototype in [`blood/audio-eval/`](../../blood/audio-eval/).
Production code is unchanged; nothing here is imported by the CLI or the
server.

## Files

| file | what it does |
|---|---|
| `bench_compare.py` | runs the prototype and the production Python/ffmpeg path on the same files: isolated ops, real CLI transcode wall time, bit-exactness, metric agreement, optional end-to-end runs, Markdown/JSON report |
| `py_metrics.py` | Python/ffmpeg reference metrics CLI (`experiments/eval/evaluate.py` SI-SDR, `scripts/eval_quality.py` LSD, ffmpeg `ebur128` LUFS/true peak) |
| `run_e2e.py` | real end-to-end production CLI runs (WAV input vs FLAC input, batch mode for the GPU/container/cost breakdown) |
| `results.json` | machine-readable output of the last `bench_compare.py` run |
| `RESULTS.md` | rendered report of the same run |

## Reproduce

Build the prototype (Blood 0.0.27 toolchain; do not change `~/.blood/default`):

```sh
export PATH="$HOME/.blood/toolchains/v0.0.27:$PATH"
cd blood/audio-eval
blood pkg lock && blood pkg fetch && blood check && blood test && blood lint && blood build -o blood-eval
```

Prepare a 600 s mono 16-bit WAV clip and FLAC copies (ffmpeg and Blood):

```sh
ffmpeg -v error -i clip600-mono16.wav -c:a flac clip600-mono16.ff.flac
blood/audio-eval/blood-eval transcode --in clip600-mono16.wav --out clip600-mono16.blood.flac --bits 16
```

Run the comparison (isolated ops, transcode wall time, parity, metric agreement):

```sh
python experiments/blood/bench_compare.py \
  --wav ~/reus70-bench/clip600-mono16.wav \
  --flac ~/reus70-bench/clip600-mono16.ff.flac \
  --ref ~/reus50-eval/reference/eval-speech-mono.enhanced.wav \
  --cand ~/reus50-eval/48-khz-bf16/eval-speech-mono.enhanced.wav \
  --repeat 3 \
  --e2e-json ~/reus70-bench/e2e-batch-results.json \
  --out experiments/blood/results.json --md experiments/blood/RESULTS.md
```

End-to-end runs (spends Modal L40S time; ephemeral `modal run`, nothing deployed):

```sh
python experiments/blood/run_e2e.py \
  --wav ~/reus70-bench/clip600-mono16.wav \
  --flac ~/reus70-bench/clip600-mono16.ff.flac \
  --flac ~/reus70-bench/clip600-mono16.blood.flac \
  --repeat 2 \
  --out-dir ~/reus70-bench/e2e-batch \
  --out ~/reus70-bench/e2e-batch-results.json
```

## Results summary

See `RESULTS.md` for the full tables. Headline numbers (600 s mono 16-bit WAV,
local arm64 for isolated ops, L40S for end-to-end):

- **Metric agreement** (cand = 48 kHz bf16 vs ref = fp32): SI-SDR, LSD and
  worst 1 s frame match the Python/ffmpeg reference to 4 decimals on both
  held-out clips; LUFS/true peak within 0.01-0.04 dB (ffmpeg ebur128 reports
  0.1 LU resolution). CLI wall for startup + decode + metrics on the 3 s clip:
  97.9 ms vs 221.5 ms.
- **Lossless parity**: Blood, ffmpeg and soundfile FLAC all decode back to the
  original PCM16 exactly (max_abs_diff 0 over 28.8 M frames); Blood FLAC decode
  to f32 matches soundfile exactly.
- **Isolated ops**: Blood FLAC encode 2.98x faster than ffmpeg (2.09x faster
  than soundfile) with a smaller file (18,764,801 vs 19,099,662 bytes); WAV
  decode 1.70x faster than ffmpeg; WAV PCM16 encode 3.77x faster than
  soundfile; FLAC decode 0.58x ffmpeg; QA 0.83x ffmpeg ebur128; SI-SDR/LSD
  slower than numpy. The 0.0.23 re-check on a fresh synthetic 600 s clip
  measured FLAC encode 2.34x faster than ffmpeg (1.22x vs soundfile),
  bit-exact, smaller output; the 0.0.27 re-check on a fresh synthetic 600 s
  clip measured 2.95x faster than ffmpeg (1.84x vs soundfile), bit-exact,
  output within 0.03% of ffmpeg's size; see `RESULTS.md`.
- **Real CLI front-end**: WAV -> FLAC 0.287 s vs ffmpeg 0.435 s / soundfile
  0.424 s; FLAC -> WAV f32 0.333 s vs ffmpeg 0.112 s / soundfile 0.303 s.
- **End-to-end CLI** (production CLI unchanged, 30 s / 25% overlap, bf16):
  FLAC input saves 8.10 s wall (11.7%) and 67.1% input bytes vs WAV input;
  GPU-only time is unchanged within noise; e2e cost $0.2333/$0.2269 ->
  $0.2067/$0.1998 per audio-hour.
- **Run-to-run noise**: the production bf16 pipeline differs by ~50 dB SI-SDR
  between two runs on the same WAV input; WAV vs FLAC input differs by the
  same ~50 dB, so FLAC input is equivalent within the pipeline's own noise.
- **Worst-case eval**: eval-wideband-stereo is 40.13 dB SI-SDR overall (cand vs
  fp32) but its worst 1 s frame is 24.68 dB at 1.00 s; eval-speech-mono is
  46.87 dB overall / 46.74 dB worst.

## Listening samples

Exported with `blood-eval listen` (aligned 24-bit WAV excerpts, `NOTES.md`,
`listening-notes.md`, `manifest.json`) and kept out of git because the repo
ignores WAV files. The last run's samples live in the Captain handoff
artifacts under `handoffs/blood-perf/listening/`:

- `eval-speech-mono/` — 0.0 s, worst 1 s frame 46.74 dB SI-SDR (cand vs prod)
- `eval-wideband-stereo/` — 1.0 s, worst 1 s frame 24.68 dB SI-SDR (cand vs prod)
- `frontend-lossless/` — 0.0 s, 10 s excerpt, worst 1 s frame 143.25 dB
  (bit-identical, max_abs_diff 0)

## Caveats

- Isolated timings are local macOS arm64, not the Modal Linux container; the
  container's CPU and network transfer dominate the end-to-end wall.
- The 40 dB SI-SDR guardrail against fp32 is a floor, not proof of quality
  parity; use `compare` on the same held-out recordings and settings, inspect
  the worst frame/clip, and listen.
- Isolated operation timings are not end-to-end improvements; judge on the real
  CLI wall time and $/audio-minute/hour.

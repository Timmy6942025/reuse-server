# Determinism across containers (REUS-75)

Measurements behind the `torch.backends.cudnn.benchmark = False` change in
`server_cuda.py` and the `--control` noise-floor option in
`scripts/eval_compare.py`. Production code is changed only in `server_cuda.py`
(one flag); everything here is the measurement harness.

## Verdict

**`cudnn.benchmark = False` is free and makes production bit-identical across
containers.** On L40S (SM89), main `0c459137` + this branch:

- 30 s / 48 kHz bf16 window, median of 7 interleaved runs after warmup:
  `benchmark=True` 0.8435 / 0.8446 / 0.8459 s vs `benchmark=False`
  0.8432 / 0.8482 / 0.8454 s on clean30 / clipped30 / reverb30
  (-0.04% / +0.43% / -0.06%, within run-to-run noise; ranges overlap).
  PyTorch's cuDNN plan cache is keyed by `ConvolutionParams` without the
  benchmark flag, so the `benchmark=False` runs reused the autotuned plan.
  A clean deterministic-algorithm comparison (`benchmark=False +
  cudnn.deterministic=True`, which bypasses the cache and uses cuDNN's
  default algorithm; same output as the fresh-container heuristic plan on the
  30 s shapes) measured 0.9316 / 0.9340 s vs autotuned 0.9305 / 0.9305 s on
  clipped30 / reverb30 (+0.12% / +0.38%), and 0.1631 / 0.2515 s vs
  0.1621 / 0.2510 s on the 3 s / 2.5 s clips (+0.6% / +0.2%).
- 600 s mono pipeline GPU pass (30 s / 15 s, bf16, FLAC): `benchmark=True`
  36.88 s median (37.32 / 36.44), wall 38.45 s; `benchmark=False` 36.22 s
  median (36.18 / 36.25), wall 37.80 s; FLAC output byte-identical
  (same-container flag toggle, so the `benchmark=False` runs reused the
  autotuned plan; fresh-container pipeline timing was not completed because
  the Modal workspace hit its spend limit).
- 3 fresh containers: `benchmark=False` production bf16 and fp32 reference
  outputs are bit-identical on clipped30 and reverb30 (max_abs 0.0, WAV bytes
  identical; SI-SDR vs fp32 spread 0.00 dB: clipped30 40.00 / 40.00 /
  40.00 dB, reverb30 41.14 / 41.14 / 41.14 dB). `benchmark=True` control:
  bf16 cross-container max_abs 0.10635 (clipped30) / 0.00464 (reverb30),
  fp32 max_abs 0.000191 / 0.01297, SI-SDR vs fp32 spread 0.55 dB (clipped30)
  / 0.83 dB (reverb30) in this sample (REUS-68 measured 1.86 dB on clipped30
  and 1.27 dB fp32 reference shift on reverb30).
- Two full real-suite runs in separate containers with `benchmark=False`:
  all 20 candidate WAVs and all 20 fp32 reference WAVs byte-identical;
  per-clip SI-SDR/LSD identical; PASS, worst 42.69 dB
  (`reverb-librispeech-large`), worst LSD 0.26 dB (`noisy-real-car`).
- `torch.use_deterministic_algorithms(True)` works (no error) but costs
  +24.4% per window (1.0495-1.0518 s vs 0.8435-0.8459 s) and changes the
  output (max_abs 0.106 on clipped30, SI-SDR 42.06 dB vs production), so it
  is not enabled.

## Files

| file | what it is |
|---|---|
| `modal_determinism.py` | Modal app `reuse-determinism`: `window_main` (interleaved 30 s window timing + same-container quality), `pipeline_main` (600 s `process_audio` GPU pass), `modes_main` (benchmark=True / False / cudnn.deterministic / use_deterministic_algorithms timing + bf16-vs-fp32 quality), `window_fresh_main` / `pipeline_fresh_main` (one flag setting per fresh container), `cross_main` (one fresh container per `modal run` invocation; returns bf16/fp32 direct and `process_audio` WAV outputs). |
| `det_bench.py` | In-container measurement code used by the app. |
| `analyze_cross.py` | Local analysis of the fresh-container outputs: cross-container bit-identity, SI-SDR vs fp32 spread, benchmark=False vs True differences. |

## Reproduce

```bash
# use a Python environment that has modal + numpy installed
PY=python3

# 30 s window timing + same-container quality (1 container, ~90 s)
$PY -m modal run experiments/determinism/modal_determinism.py::window_main --repeats 7 --tag window

# 600 s mono pipeline GPU pass (1 container, ~180 s)
$PY -m modal run experiments/determinism/modal_determinism.py::pipeline_main --rounds 2 --tag pipeline

# flag combinations: benchmark=True/False, cudnn.deterministic, use_deterministic_algorithms
$PY -m modal run experiments/determinism/modal_determinism.py::modes_main --repeats 5 --tag modes

# fresh-container timing for one flag setting (run once per setting)
$PY -m modal run experiments/determinism/modal_determinism.py::window_fresh_main --benchmark 0 --tag wf0
$PY -m modal run experiments/determinism/modal_determinism.py::window_fresh_main --benchmark 1 --tag wf1
$PY -m modal run experiments/determinism/modal_determinism.py::pipeline_fresh_main --benchmark 0 --tag pf0
$PY -m modal run experiments/determinism/modal_determinism.py::pipeline_fresh_main --benchmark 1 --tag pf1

# fresh-container repeatability: 3 containers per setting (~40 s each)
for tag in n1 n2 n3; do
  $PY -m modal run experiments/determinism/modal_determinism.py::cross_main --benchmark 0 --tag $tag
done
for tag in b1 b2 b3; do
  $PY -m modal run experiments/determinism/modal_determinism.py::cross_main --benchmark 1 --tag $tag
done
$PY experiments/determinism/analyze_cross.py --json "$REUSE_DET_WORK/cross-analysis.json"
```

Outputs land in `$REUSE_DET_WORK` (default `~/.cache/reuse/determinism/`):
JSON + cross-container WAV/f32 files. The clips are the REUS-68 30 s set
(`clean30.wav`, `clipped30.wav`, `reverb30.wav`, `long600.wav`), read from
`$REUSE_DET_CLIPS` (default `~/.cache/reuse/determinism-clips/`).

## Notes

- `CudaEnhancer.__init__` and `.to()` set `torch.backends.cudnn.benchmark =
  False`; the measurement harness sets the flag after construction to compare
  both settings in one container.
- `torch.use_deterministic_algorithms(True)` was tested with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`; it ran without error but was 24% slower
  and changed the output, so it is not part of the fix. `cudnn.deterministic =
  True` alone gives the same output as `use_deterministic_algorithms` at
  autotuned-plan speed, but is not needed for cross-container determinism and
  changes outputs on some shapes, so it is not enabled either.
- PyTorch's cuDNN plan cache (`BenchmarkCache` keyed by `ConvolutionParams`)
  does not include the benchmark flag, so toggling `benchmark` inside one
  process after a `benchmark=True` warmup reuses the autotuned plan. The clean
  deterministic-algorithm comparison uses `cudnn.deterministic=True` (part of
  the cache key) and matches the fresh-container heuristic output on the 30 s
  shapes.
- The fresh-container `window_fresh_main` / `pipeline_fresh_main` runs were
  added after the workspace hit its Modal spend limit and could not be
  executed; the clean comparison above bounds the cost at <=0.7% per window.
- The eval harness (`scripts/eval_compare.py --control`) runs production twice
  in separate containers, reports the measured per-metric noise floor and
  widens tolerances to `max(tolerance, floor)`. With deterministic production
  the measured floor is 0.00 dB.

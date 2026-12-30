# blood-audio-eval

A native [Blood](https://github.com/anomalyco/blood) 0.0.27 prototype for RE-USE:
audio quality evaluation, listening-sample export, a native WAV/FLAC front-end and
a benchmark harness. It is exploratory and opt-in; production code is unchanged.

## What it does

- **`metrics`** — SI-SDR, LSD, HF band energy difference and BS.1770-4 QA
  (integrated/max-momentary LUFS, true peak, LRA, RMS, crest, spectral bands,
  stereo correlation, DC, clicks, clipped samples) of a candidate against a
  reference, with the reference stated next to every number.
- **`compare`** — direct candidate-vs-production comparison against the same
  reference: prod vs ref, cand vs ref, cand vs prod, deltas and worst 1 s frame.
- **`listen`** — writes aligned production/candidate/reference WAV excerpts
  (24-bit PCM), `NOTES.md` (settings, metrics with references, listening
  protocol, caveats), `listening-notes.md` template and `manifest.json`.
- **`bench`** — times native WAV decode/encode (16/24/32-bit float), FLAC
  decode/encode (`pkg/flac`), QA (`pkg/audio`), SI-SDR, LSD and per-frame SI-SDR
  with warmup, repeats and median/min/max.
- **`transcode`** — native front-end: decode WAV/FLAC and write FLAC (16/24-bit)
  or WAV (16/24-bit PCM or 32-bit float). Lossless round-trips are bit-exact.

## Requirements

- Blood 0.0.27 toolchain:
  `export PATH="$HOME/.blood/toolchains/v0.0.27:$PATH"` (do not change the global
  `~/.blood/default` symlink).
- Dependencies are pinned in `package.lock` to `refs/tags/v0.0.27`
  (`pkg/audio` with `caps: []`, `pkg/flac`).
- After upgrading the toolchain, run `blood pkg update` and `blood pkg fetch` once to
  refresh the locked git dependencies (0.0.27 pins `refs/tags/v0.0.27`; 0.0.26 dropped
  the filesystem WAV writers and moved `pkg/audio` to `caps: []`, so the `audio` `Dep`
  needs no `.Fs`). The workspace cache now lives outside the checkout under
  `<cache>/v1/ws/<key>/f36/` and locked packages under `<cache>/v1/pkgs/`; `.blood/` is
  no longer used.

## Build and test

```sh
blood pkg lock
blood pkg fetch
blood check
blood test
blood lint
blood build -o blood-eval
```

## Usage

```sh
blood-eval metrics --ref REF.wav --cand CAND.wav [--json] [--no-qa]
blood-eval compare --ref REF.wav --prod PROD.wav --cand CAND.wav [--json] [--no-qa]
blood-eval listen --prod PROD.wav --cand CAND.wav --out DIR [--ref REF.wav] [--seconds 10] [--at worst|start|SEC] [--json]
blood-eval bench --wav FILE.wav [--flac FILE.flac] [--ref REF.wav] [--repeat 3] [--json]
blood-eval transcode --in FILE --out FILE [--bits 16|24|32] [--json]
```

`--bits 32` is 32-bit float WAV; FLAC output supports 16 or 24 bits.

## Metric definitions (what each number compares against)

| metric | compares | definition |
|---|---|---|
| SI-SDR | candidate vs reference (interleaved, all channels) | `10 log10(max(||αr||², 1e-12) / max(||c-αr||², 1e-12))`, `α = <c,r>/<r,r>`; matches `experiments/eval/evaluate.py:si_sdr` |
| LSD | candidate vs reference (mono mix) | mean over frames of RMS of `20 log10` magnitude-spectrum difference, Hann 2048 / hop 512, each frame floored 60 dB below its own peak; matches `scripts/eval_quality.py:lsd` |
| HF band diff | candidate minus reference (mono mix) | energy above 12 kHz, first `min(n, 2^20)` samples, symmetric Hann, zero-padded power-of-two FFT |
| worst 1 s frame SI-SDR | candidate vs reference | minimum SI-SDR over 1 s windows every 0.5 s; when every frame is identical (> 100 dB), the loudest frame |
| QA metrics | absolute (no reference) | `pkg/audio` `analyze_qa`: BS.1770-4 LUFS, 4x true peak, LRA, spectral bands, clicks, clipping; mono clips are measured as dual-mono and corrected by -3.0103 LU (and halved clipped counts) |

The 40 dB SI-SDR guardrail against fp32 is a floor, not proof of quality parity.
Use `compare` on the same held-out recordings and settings, inspect the worst
frame/clip, and listen to the exported samples.

## Implementation notes and v0.0.27 API gaps

- `pkg/audio`'s `Buffer`, `WavClip`, `LufsStats` and `QaReport` fields are still
  private in 0.0.27 with no public sample or LUFS accessors (`Buffer` exposes
  only `frames`, `all_finite`, `onset_frame`, `onset_ns` and `silent`; `QaReport`
  exposes `to_json`/`to_table`), so an external package still cannot read decoded
  samples or LUFS fields directly. This prototype parses WAV itself, uses
  `pkg/flac` for FLAC (public `Audio`/`Format` fields), and obtains QA metrics by
  round-tripping through a 32-bit float WAV into `audio.decode_wav` +
  `audio.analyze_qa` + `QaReport.to_json()` (parsed with `std.json.Cursor`).
  0.0.26 dropped the filesystem WAV writers (`audio.write_wav`,
  `audio.write_wav_i16`, `Score.render_wav`, `Score.render_loop_wav`) and moved
  `pkg/audio` to `caps: []`; the in-memory `decode_wav`/`encode_wav_*` functions
  are unchanged and the `audio` `Dep` no longer requests `.Fs`. 0.0.27 added no
  `pkg/audio` API (`crop`/`resample_region` landed in `pkg/image`; bandlimited
  `Track.grains` resampling landed in `pkg/audio/sfx`, which this prototype
  does not depend on).
- `pkg/audio`'s `fft_radix2_inplace` is now a tiled f32 SIMD FFT (64-entry
  twiddle tiles, f32x4/f32x8 butterflies; 0.0.27) rather than the scalar
  per-butterfly version of 0.0.23, but it still rebuilds twiddles on every call
  and computes in f32. The prototype keeps its own f64 radix-2 FFT plan with
  precomputed twiddles, which matches numpy's FFT to ~1e-13 dB on SI-SDR/LSD.
- `pkg/gpu` is still a host-agnostic resource/lease/cache layer with a simulator
  and `pkg/shader` is WGSL fragment shaders with a CPU interpreter; 0.0.27 still
  has no CUDA/PTX compute backend, so it cannot replace the L40S CUDA kernels.
- `pkg/flac`'s locked hash changed since 0.0.23 (`5a656833…` -> `4c9b314e…`,
  0.0.24 ownership/visibility rewrite; the API used here is unchanged). Native
  FLAC encode is still the standout: the 0.0.27 re-check on a fresh synthetic
  600 s mono 16-bit clip measured 2.95x faster than ffmpeg (1.84x faster than
  soundfile), bit-exact round-trip, output within 0.03% of ffmpeg's size; decode
  is on par with soundfile but slower than ffmpeg. The earlier 0.0.23 re-check
  measured ~2.1-3.0x faster than ffmpeg/soundfile with a slightly smaller output
  on a different clip.

## Benchmark driver

`experiments/blood/bench_compare.py` runs this prototype and the production
Python/ffmpeg path on the same files, verifies bit-exactness, compares metric
agreement, and renders a Markdown/JSON report. See `experiments/blood/RESULTS.md`
for the measured numbers; listening samples are written with `listen` and kept out of git.

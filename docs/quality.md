# Real-recording quality suite

`scripts/eval_quality.py --suite real` runs the quality gate on a held-out
suite of 20 real recordings (157.9 s total) covering clean, noisy,
reverberant, clipped, multilingual and wideband speech. The suite is fixed by
[`scripts/eval_suite.json`](../scripts/eval_suite.json): every source is a
license-clean public recording with a SHA-256 checksum, and every degradation
is a deterministic transform (no random seeds). The audio itself is not
committed; [`scripts/fetch_eval_suite.py`](../scripts/fetch_eval_suite.py)
downloads the sources, verifies the checksums, builds the clips into
`eval_clips/` (gitignored) and caches the sources under `eval_clips/.cache/`.

The suite is **held out**: it is not used to tune the model or the gate, and
the gate threshold (40 dB worst-clip SI-SDR) is not adjusted per clip. Any
change to the clips, transforms or checksums is a new suite version and must be
reported with the results.

## What the numbers compare against

- **SI-SDR and LSD compare the candidate output against the fp32 reference
  output** (`--sr 48000 --amp none --window 30 --hop 15`), not against clean
  ground truth. The suite has no clean ground truth for the degraded clips
  (noisy, reverberant, clipped), so these are fidelity numbers: how far the
  candidate output is from the fp32 reference output on the same input.
- **The 40 dB worst-clip SI-SDR gate is a floor, not proof of quality parity.**
  A candidate can pass the gate and still differ audibly; use the listening
  samples and the direct production comparison for that.
- **Production comparison.** The current production implementation is the
  `48 kHz bf16` config (`--sr 48000`, bf16 autocast, auto window/hop). It is
  the default candidate, so a default run measures production against the fp32
  reference. For any other candidate config, pass `--compare-production` (or
  `--save-samples DIR`) to run production on the same clips as well; the JSON
  then adds per-clip `vs_production_si_sdr` / `vs_production_lsd` (candidate
  output against production output) and `production_si_sdr` /
  `production_lsd` (production output against the fp32 reference), plus
  worst-case summaries.
- **Worst-case per condition.** Results are reported per clip and grouped by
  condition (`worst_by_category` in JSON, printed as "worst by category"):
  worst SI-SDR, worst LSD, worst clip and mean per category, not just an
  overall mean.

## Suite composition

| condition | clips | duration | what it covers |
|---|---:|---:|---|
| clean | 3 | 21.9 s | LibriSpeech dev-clean (16 kHz), DNS-Challenge clean speech (16 kHz, LibriVox-derived), LibriVox English (44.1 kHz) |
| noisy | 4 | 32.0 s | real speech + real OpenSLR 28 point-source noise at 5 dB and 10 dB SNR (16 kHz and 44.1 kHz), plus a real noisy recording (speech in a car, DNS-Challenge AudioSet test set) |
| reverberant | 3 | 24.0 s | real speech convolved with real OpenSLR 28 RIRs: RVB2014 large room (far), RVB2014 medium room (far), AIR aula carolina (large hall) |
| clipped | 2 | 16.0 s | real speech hard-clipped at 15 % (heavy) and 35 % (moderate) of peak |
| multilingual | 6 | 48.0 s | LibriVox readings in French, German, Spanish, Italian, Hindi and Japanese (44.1 kHz) |
| wideband | 2 | 16.0 s | Wikimedia Commons spoken Wikipedia at 48 kHz and LibriVox English at 44.1 kHz |

All clips are 5-15 s (one is 5.86 s, the rest 8.0 s), mono, 16-bit PCM WAV at
their native sample rate (16 kHz, 44.1 kHz or 48 kHz), peak-normalized to 0.9.
Total: 20 clips, 157.9 s.

## Provenance and licenses

Full source URLs, member names, attribution strings and SHA-256 checksums are
in [`scripts/eval_suite.json`](../scripts/eval_suite.json). Noise and RIR
sources are members of the OpenSLR 28 archive
(`https://www.openslr.org/resources/28/rirs_noises.zip`, Apache 2.0), fetched
individually with HTTP Range requests rather than downloading the 1.2 GiB
archive.

| clip | category | source | license | source locator |
|---|---|---|---|---|
| `clean-librispeech-1272` | clean | LibriSpeech dev-clean (OpenSLR 12) | CC BY 4.0 | `hf-internal-testing/librispeech_asr_dummy` (clean/validation, row 0; utterance 1272-128104-0000) |
| `clean-dns-reader-06709` | clean | DNS Challenge 2020 clean speech (LibriVox-derived, 16 kHz) | CC BY 4.0 | `0x3/DNS-Challenge` `datasets/clean/book_00000_chp_0009_reader_06709_0.wav` |
| `clean-librivox-en` | clean | LibriVox public-domain audiobook recordings | Public domain (LibriVox; Public Domain Mark 1.0 / CC0) | `wintersdelights_2612.poem_librivox/wintersdelights_campion_na_128kb.mp3` |
| `noisy-librispeech-5db` | noisy | LibriSpeech dev-clean (OpenSLR 12) | CC BY 4.0 | `hf-internal-testing/librispeech_asr_dummy` row 2; noise `RIRS_NOISES/pointsource_noises/noise-free-sound-0001.wav` (Apache 2.0) |
| `noisy-dns-10db` | noisy | DNS Challenge 2020 clean speech (LibriVox-derived, 16 kHz) | CC BY 4.0 | `0x3/DNS-Challenge` `datasets/clean/book_00120_chp_0020_reader_03449_10.wav`; noise `noise-free-sound-0002.wav` (Apache 2.0) |
| `noisy-librivox-en-5db` | noisy | LibriVox public-domain audiobook recordings | Public domain | `wintersdelights_2612.poem_librivox/wintersdelights_campion_na_128kb.mp3`; noise `noise-free-sound-0003.wav` (Apache 2.0) |
| `noisy-real-car` | noisy | DNS Challenge 2020 test set real recordings (AudioSet) | CC BY 4.0 | `0x3/DNS-Challenge` `datasets/test_set/real_recordings/audioset_realrec_car_-1jJc30Ui6E.wav` |
| `reverb-librispeech-large` | reverberant | LibriSpeech dev-clean (OpenSLR 12) | CC BY 4.0 | `hf-internal-testing/librispeech_asr_dummy` row 3; RIR `RVB2014_type1_rir_largeroom1_far_anglb.wav` (Apache 2.0) |
| `reverb-dns-medium` | reverberant | DNS Challenge 2020 clean speech (LibriVox-derived, 16 kHz) | CC BY 4.0 | `0x3/DNS-Challenge` `datasets/clean/book_00326_chp_0021_reader_01025_20.wav`; RIR `RVB2014_type1_rir_mediumroom2_far_anglb.wav` (Apache 2.0) |
| `reverb-librivox-en-aula` | reverberant | LibriVox public-domain audiobook recordings | Public domain | `wintersdelights_2612.poem_librivox/wintersdelights_campion_na_128kb.mp3`; RIR `air_type1_air_binaural_aula_carolina_1_3_90_3.wav` (Apache 2.0) |
| `clipped-librispeech-heavy` | clipped | LibriSpeech dev-clean (OpenSLR 12) | CC BY 4.0 | `hf-internal-testing/librispeech_asr_dummy` row 5; hard clip at 0.15 of peak |
| `clipped-librivox-en-moderate` | clipped | LibriVox public-domain audiobook recordings | Public domain | `wintersdelights_2612.poem_librivox/wintersdelights_campion_na_128kb.mp3`; hard clip at 0.35 of peak |
| `multilingual-fr` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `lecture06_2405_librivox/lecture06_103_various_128kb.mp3` |
| `multilingual-de` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `adventskalender_2017_1711_librivox/adventskalender2017_07_weihnachtsbaum_ksn_128kb.mp3` |
| `multilingual-es` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `cuentosmejicanos_2609_librivox/cuentosmejicanos_05_cornyn_128kb.mp3` |
| `multilingual-it` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `canti_leopardi_1512_librivox/canti_35_leopardi_128kb.mp3` |
| `multilingual-hi` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `panchatantra_2604_librivox/panchatantra_71_sharma_128kb.mp3` |
| `multilingual-ja` | multilingual | LibriVox public-domain audiobook recordings | Public domain | `kokoro_natsume_um_librivox/kokoro_011_natsume_128kb.mp3` |
| `wideband-commons-48k` | wideband | Wikimedia Commons spoken Wikipedia (48 kHz) | CC BY-SA 4.0 | `File:Habib Yunich Spoken Wikipedia (English, 27 December 2023).mp3` (speaker 李月文) |
| `wideband-librivox-44k` | wideband | LibriVox public-domain audiobook recordings | Public domain | `balladeofthewinterfireside_2612.poem_librivox/winterfireside_morris_dc_128kb.mp3` |

Attribution notes: LibriSpeech is CC BY 4.0 (Panayotov et al., OpenSLR 12);
DNS-Challenge data is CC BY 4.0 (Microsoft DNS Challenge 2020, clean speech
derived from LibriVox, real recordings from AudioSet); LibriVox recordings are
released into the public domain; the Wikimedia Commons spoken article is
CC BY-SA 4.0 by its speaker; OpenSLR 28 is Apache 2.0. The clips are fetched at
run time and are not redistributed in the repository.

## How to run

```bash
# 1. Fetch + build the clips (free, no GPU; ~20 MB download, cached afterwards)
python scripts/fetch_eval_suite.py
python scripts/fetch_eval_suite.py --list      # clips, sources, licenses
python scripts/fetch_eval_suite.py --check     # verify built clips

# 2. Inspect the suite and gate (free)
python scripts/eval_quality.py --suite real --list
python scripts/eval_quality.py --selftest

# 3. Run the gate on Modal (spends GPU time; ~$0.05 for the 20-clip suite)
python scripts/eval_quality.py --suite real --run --json
python scripts/eval_quality.py --suite real --fetch --run   # fetch if needed, then run

# 4. Compare a candidate against production and save listening samples
python scripts/eval_quality.py --suite real --run --config "32 kHz bf16" \
    --compare-production --save-samples /tmp/listen --json
```

`--suite real` uses `scripts/eval_suite.json` by default; `--manifest PATH`
and `--clips-dir DIR` override the manifest and clip directory. `--fetch`
builds missing clips before running (or, without `--run`, only fetches).
`--clips FILE...` still overrides the suite with arbitrary files, and the
built-in synthetic set remains the default when `--suite` is omitted. All
existing flags, JSON fields and exit codes are unchanged; the real suite adds
`suite`, `manifest`, `worst_clip`, `worst_lsd_clip`, `worst_by_category`,
`comparison`, `production` and `samples_dir` to the JSON. Each manifest entry
also carries its built clip `path` (`eval_clips/<name>.wav`), so the
comprehensive comparison harness can load the same suite with
`python scripts/eval_compare.py --manifest scripts/eval_suite.json` once the
clips are fetched.

## Measured results

### Current main (`17ad3df5`)

The shipped block kernels changed the bf16-vs-fp32 difference after the
baseline below. Re-measured on Modal L40S (SM89) with the same suite and
flags (`python scripts/eval_quality.py --suite real --run`):

- **#96 (`faa3cd3d`, fused block kernels round 2):** gate **PASS**,
  worst-clip SI-SDR **42.50 dB** (`reverb-librispeech-large`), worst LSD
  **0.24 dB**, mean SI-SDR **44.27 dB**.
- **#100 (`17ad3df5`, block kernels round 3: scan output fused into
  `out_proj`):** gate **PASS**, worst-clip SI-SDR **41.96 dB**
  (`reverb-librispeech-large`), worst LSD **0.26 dB**, mean SI-SDR
  **44.18 dB** — 1.96 dB above the 40 dB floor.

### 2026-12-25 baseline (`0c459137`, historical)

Measured 2026-12-25 on Modal L40S (SM89), main `0c459137` plus this branch
(`cudnn.benchmark=False`, deterministic production), candidate = current
production `48 kHz bf16` (`--sr 48000`) against the fp32 reference output
(`--sr 48000 --amp none --window 30 --hop 15`). One run of the suite: 20
clips, 157.9 s audio, 2 Modal batches. A second run in separate containers
produced byte-identical WAVs for all 20 candidate outputs and all 20 fp32
reference outputs, with identical per-clip SI-SDR/LSD.

- **Gate: PASS** — worst-clip SI-SDR **42.69 dB** (`reverb-librispeech-large`)
  >= 40 dB; worst LSD **0.26 dB** (`noisy-real-car`).
- **REX 4.15** (Q 1.00, L40S, 19.1 s GPU for 157.9 s audio, RTF 0.121; a
  second run measured 19.8 s GPU / REX 4.01 — timing varies, quality does not).
- **Cost: $0.047** total (fp32 reference batch $0.0265 + candidate batch
  $0.0205; candidate wall 36.0 s, reference wall 46.9 s, total 82.9 s).
- All 20 clips passed the gate; no clip needed a metric edge-case exemption.

The previous run on main `6a2bf5e2` with `cudnn.benchmark=True` measured worst
42.46 dB (`reverb-librispeech-large`), worst LSD 0.26 dB, REX 4.34, $0.0538;
per-clip differences are within the old container-level noise floor (up to
1.86 dB SI-SDR on clipped30 across containers). The deterministic run is
within that range and passes the gate with 2.69 dB margin.

Per-clip scores (candidate output vs fp32 reference output):

| clip | category | dur (s) | rate | SI-SDR vs fp32 (dB) | LSD vs fp32 (dB) |
|---|---|---:|---:|---:|---:|
| `clean-librispeech-1272` | clean | 5.86 | 16000 Hz | 44.88 | 0.08 |
| `clean-dns-reader-06709` | clean | 8.00 | 16000 Hz | 44.38 | 0.09 |
| `clean-librivox-en` | clean | 8.00 | 44100 Hz | 43.92 | 0.14 |
| `noisy-librispeech-5db` | noisy | 8.00 | 16000 Hz | 45.36 | 0.12 |
| `noisy-dns-10db` | noisy | 8.00 | 16000 Hz | 44.85 | 0.09 |
| `noisy-librivox-en-5db` | noisy | 8.00 | 44100 Hz | 44.86 | 0.10 |
| `noisy-real-car` | noisy | 8.00 | 16000 Hz | 44.19 | 0.26 |
| `reverb-librispeech-large` | reverberant | 8.00 | 16000 Hz | 42.69 | 0.14 |
| `reverb-dns-medium` | reverberant | 8.00 | 16000 Hz | 43.53 | 0.14 |
| `reverb-librivox-en-aula` | reverberant | 8.00 | 44100 Hz | 43.33 | 0.17 |
| `clipped-librispeech-heavy` | clipped | 8.00 | 16000 Hz | 44.33 | 0.11 |
| `clipped-librivox-en-moderate` | clipped | 8.00 | 44100 Hz | 43.72 | 0.12 |
| `multilingual-fr` | multilingual | 8.00 | 44100 Hz | 43.96 | 0.10 |
| `multilingual-de` | multilingual | 8.00 | 44100 Hz | 44.45 | 0.13 |
| `multilingual-es` | multilingual | 8.00 | 44100 Hz | 45.16 | 0.11 |
| `multilingual-it` | multilingual | 8.00 | 44100 Hz | 44.47 | 0.08 |
| `multilingual-hi` | multilingual | 8.00 | 44100 Hz | 44.25 | 0.10 |
| `multilingual-ja` | multilingual | 8.00 | 44100 Hz | 44.48 | 0.09 |
| `wideband-commons-48k` | wideband | 8.00 | 48000 Hz | 44.68 | 0.10 |
| `wideband-librivox-44k` | wideband | 8.00 | 44100 Hz | 44.63 | 0.15 |

Worst-case results per condition:

| condition | clips | worst SI-SDR (dB) | worst clip | worst LSD (dB) | worst LSD clip | mean SI-SDR (dB) |
|---|---:|---:|---|---:|---|---:|
| clean | 3 | 43.92 | `clean-librivox-en` | 0.14 | `clean-librivox-en` | 44.39 |
| noisy | 4 | 44.19 | `noisy-real-car` | 0.26 | `noisy-real-car` | 44.81 |
| reverberant | 3 | 42.69 | `reverb-librispeech-large` | 0.17 | `reverb-librivox-en-aula` | 43.18 |
| clipped | 2 | 43.72 | `clipped-librivox-en-moderate` | 0.12 | `clipped-librivox-en-moderate` | 44.02 |
| multilingual | 6 | 43.96 | `multilingual-fr` | 0.13 | `multilingual-de` | 44.46 |
| wideband | 2 | 44.63 | `wideband-librivox-44k` | 0.15 | `wideband-librivox-44k` | 44.66 |

The worst condition is reverberant speech (42.69 dB, 2.69 dB above the gate);
the worst LSD is the real noisy car recording (0.26 dB). Noisy and clipped
inputs are not harder for the bf16-vs-fp32 difference than clean speech; the
long far-field RIRs are the closest to the gate.

## Listening comparison

`--save-samples DIR` writes one directory per clip with:

- `input.wav` — the suite clip as fed to the enhancer (native rate, 16-bit);
- `reference_fp32.wav` — the fp32 reference output;
- `candidate_<config>.wav` — the candidate output;
- `production_<config>.wav` — the current production output when the candidate
  config differs from production (production is run automatically);
- `listening.md` — the comparison table and file legend;
- `samples.json` — the same data in machine-readable form.

For the measured run above the candidate is production (`48 kHz bf16`), so the
saved set is `input.wav`, `reference_fp32.wav` and
`candidate_48-khz-bf16.wav` (the production output) per clip, plus
`listening.md`; the samples are in the handoff directory
`handoffs/real-quality-suite/samples/` for this batch. For a future candidate,
run with `--config "<candidate>" --compare-production --save-samples DIR` to
get production and candidate side by side, with per-clip
`vs_production_si_sdr` / `vs_production_lsd` in the table and JSON.

## Reproducibility and determinism

- The manifest fixes every source by URL (or dataset row / zip member) and
  SHA-256; the fetch script refuses a source whose checksum does not match.
- Transforms are deterministic: fixed trim offsets, fixed noise/RIR sources
  and offsets, fixed SNR (5 or 10 dB), fixed RIR channel, fixed clip
  thresholds, fixed peak normalization (0.9). No random seeds are used.
- Sources are cached by SHA-256 under `eval_clips/.cache/`; rebuilding with
  `--force` produces byte-identical WAVs on the same machine. `--check`
  verifies clip count, duration, sample rate and channels.
- `scripts/eval_quality.py --selftest` validates the manifest schema, the
  gate logic and the category summary without a GPU or network; the test
  suite covers manifest validation, transforms, fetch/build with local
  sources, the real-suite gate with a fake enhancer, production comparison
  and listening-sample output.
- **Model output is deterministic across containers.** `CudaEnhancer` sets
  `torch.backends.cudnn.benchmark = False` (REUS-75). cuDNN autotuning
  (`benchmark=True`) picked different conv algorithms per container, so
  production outputs varied across containers (REUS-68: 41.83 / 41.83 /
  39.97 dB SI-SDR vs fp32 on clipped30, 1.86 dB spread; the fp32 reference
  also varied 1.27 dB on reverb30). With `benchmark=False`, 3 fresh L40S
  containers produced bit-identical production bf16 and fp32 reference
  outputs on clipped30 and reverb30 (max_abs 0.0, WAV bytes identical;
  SI-SDR vs fp32 spread 0.00 dB: clipped30 40.00 / 40.00 / 40.00 dB,
  reverb30 41.14 / 41.14 / 41.14 dB). Two full real-suite runs in separate
  containers produced byte-identical WAVs for all 20 candidate and all 20
  fp32 reference outputs. The container-level noise floor is therefore
  **0.00 dB** (previously up to 1.86 dB SI-SDR on clipped30).
- **Cost of determinism** (L40S, same-container): 30 s / 48 kHz bf16 window
  median of 7 interleaved runs after warmup: 0.8432-0.8482 s with
  `benchmark=False` vs 0.8435-0.8459 s with `benchmark=True` across
  clean30 / clipped30 / reverb30 (-0.04% / +0.43% / -0.06%, within
  run-to-run noise; ranges overlap; PyTorch's cuDNN plan cache is keyed
  without the benchmark flag, so those `benchmark=False` runs reused the
  autotuned plan). A clean deterministic-algorithm comparison
  (`benchmark=False + cudnn.deterministic=True`, which bypasses the cache and
  uses cuDNN's default algorithm; same output as the fresh-container
  heuristic plan on the 30 s shapes) measured 0.9316 / 0.9340 s vs autotuned
  0.9305 / 0.9305 s on clipped30 / reverb30 (+0.12% / +0.38%), and
  0.1631 / 0.2515 s vs 0.1621 / 0.2510 s on the 3 s / 2.5 s clips
  (+0.6% / +0.2%). 600 s mono pipeline GPU pass: 36.22 s median (36.18 /
  36.25) vs 36.88 s (37.32 / 36.44), wall 37.80 vs 38.45 s; FLAC output
  byte-identical (same-container flag toggle, so the `benchmark=False` runs
  reused the autotuned plan; fresh-container pipeline timing was not
  completed because the Modal workspace hit its spend limit).
  `torch.use_deterministic_algorithms(True)` works but costs +24.4%
  (1.0495-1.0518 s vs 0.8435-0.8459 s) and changes outputs (max_abs 0.106 on
  clipped30, SI-SDR 42.06 dB vs production), so it is not enabled.
  `cudnn.deterministic=True` alone is cheap but not needed for cross-container
  determinism and changes outputs on some shapes, so it is not enabled either.
  On the REUS-68 30 s clips, deterministic bf16 vs fp32 is 40.00 dB
  (clipped30, 39.9977 exact) and 41.14 dB (reverb30); the old `benchmark=True`
  3-container sample measured 41.85 / 41.85 / 41.30 dB (clipped30) and
  42.24 / 42.62 / 43.07 dB (reverb30), and REUS-68 measured 41.83 / 41.83 /
  39.97 dB on clipped30. The real-suite worst is 42.69 dB (PASS) and the
  built-in gate worst is 44.85 dB (PASS).
- **Eval harness noise floor.** `scripts/eval_compare.py --control` runs
  production twice in separate containers, reports the measured per-metric
  container noise floor (largest absolute score shift between the two
  production runs) and requires candidate-vs-production deltas beyond
  `max(tolerance, floor)`. Without `--control` the report states the
  documented 0.00 dB floor. With deterministic production the measured floor
  is 0.00 dB; pass `--control` when comparing against an older or
  nondeterministic candidate, or on a different GPU.

## Limitations

- 20 clips / 158 s is a broad smoke suite, not a benchmark: each condition has
  2-6 clips, and the multilingual clips are all LibriVox read speech at
  44.1 kHz (no 48 kHz multilingual clip, no conversational or telephone-band
  speech).
- Noise, reverberation and clipping are deterministic degradations applied to
  real speech (plus one real noisy car recording); they are not recordings of
  real noisy/reverberant/clipped scenes, except `noisy-real-car`.
- SI-SDR and LSD are fidelity metrics against the fp32 reference output; they
  do not measure absolute enhancement quality or perceptual quality (PESQ,
  STOI, listening tests). The 40 dB gate is a floor.
- REX on 158 s includes container startup and upload; the candidate batch was
  36.3 s wall for 18.3 s GPU, so REX is lower than on long files. Use it to
  compare configs on the same suite, not as a steady-state throughput number.
- The suite is held out: do not tune the model, kernels or gate on these
  clips; if a clip must change, bump the manifest version and re-measure.
- The 0.00 dB container noise floor assumes `cudnn.benchmark=False` (current
  production). A candidate built on older code with cuDNN autotuning enabled
  can vary by up to ~1.9 dB SI-SDR across containers; use
  `scripts/eval_compare.py --control` to measure the floor and widen
  tolerances for that comparison.

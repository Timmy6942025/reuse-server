# Quality and performance evaluation harness

`scripts/eval_quality.py` is the fast gate (fp32 vs candidate SI-SDR/LSD on a
small fixed set). The comprehensive harness adds what a quality-parity claim
needs beyond that gate:

- `scripts/eval_metrics.py` — objective metrics (SI-SDR, LSD, STOI, PESQ,
  high-band delta, max abs diff, SNR) with the reference named on every number.
- `scripts/eval_compare.py` — candidate-vs-production comparison on the same
  held-out recordings, conditions and settings, with worst-case results,
  per-condition breakdowns, listening samples and a parity verdict, plus
  isolated GPU/window performance separated from real end-to-end CLI time and
  cost per audio-minute/hour.

The 40 dB SI-SDR guardrail against the fp32 output is a **floor, not proof of
quality parity**. A candidate passes only when it does not regress against
production on the objective metrics (clean and fp32 references), clears the
SI-SDR floor, and a human has signed off the listening comparison.

## What every metric compares against

Every metric is a function of a candidate signal and a reference signal. The
harness names the reference kind next to every number, in the console, the
Markdown report and the JSON:

| reference kind | what it is |
|---|---|
| `clean` | clean ground-truth speech (no noise, reverb or clipping) |
| `fp32` | output of the fp32 reference configuration (`--amp none --sr 48000 --window 30 --hop 15`) |
| `production` | output of the current production configuration (`--sr 48000`, i.e. 48 kHz bf16, default window/hop) |

| metric | unit | direction | valid against | what it measures |
|---|---|---|---|---|
| `si_sdr` | dB | higher better | clean, fp32, production | scale-invariant SDR of the candidate against the reference |
| `lsd` | dB | lower better | clean, fp32, production | log-spectral distance (same math as `eval_quality.py`) |
| `stoi` | 0..1 | higher better | clean, fp32, production | short-time objective intelligibility (Taal et al. 2011) |
| `pesq` | MOS-LQO | higher better | clean, fp32, production | ITU-T P.862/P.862.2 PESQ (wideband 16 kHz by default) |
| `hf_db` | dB | higher better | clean, fp32, production | high-band (>= 12 kHz) energy difference vs the reference; negative = lost highs |
| `max_abs` | - | lower better | fp32, production | maximum absolute sample difference vs the reference |
| `snr_db` | dB | higher better | clean | SNR of the candidate relative to the reference |

Reading the references correctly:

- **vs clean** is absolute quality: how close the output is to the clean
  recording, and how much it improved over the noisy input (the `noisy`
  baseline is scored against clean too).
- **vs fp32** is fidelity to the quality ceiling: how much the candidate gives
  up relative to the fp32 reference output.
- **vs production** is similarity to the current production output; it is not
  an absolute quality score. The parity decision uses the clean and fp32
  tables, with the production columns as the direct comparison baseline.

PESQ uses the `pesq` package when it is installed and otherwise the bundled
pure-NumPy implementation in `scripts/pesq_pure.py` (validated against the
reference package to within 0.001 MOS on 72 speech/degradation cases, both
wideband and narrowband). STOI matches `pystoi` 0.4.1 exactly. The engine in
use is printed by `--list` and recorded in the report (`pesq_engine`).

## Metrics CLI

```bash
python scripts/eval_metrics.py --list       # metrics, references, PESQ engine (free)
python scripts/eval_metrics.py --selftest   # metric math on synthetic signals (free)
python scripts/eval_metrics.py --cand out.wav --ref clean.wav --ref-kind clean
python scripts/eval_metrics.py --cand-dir cand/ --ref-dir ref/ --ref-kind fp32 --json
```

`--cand-dir/--ref-dir` matches files by stem (`<stem>.enhanced.wav` or
`<stem>.wav`). `--metrics si_sdr,lsd,stoi,pesq` selects a subset; `--pesq-mode
nb` switches to narrowband PESQ. `--json` prints one machine-readable object.

## Comparison harness

### Run mode (spends Modal GPU time)

One CLI batch per configuration on the suite, then scoring, listening export
and report:

```bash
python scripts/eval_compare.py --run \
  --manifest scripts/eval_suite.json \
  --prod-flags "--sr 48000" \
  --cand-flags "--sr 48000 --window 30 --hop 30" \
  --workdir eval-run \
  --listening-dir eval-run/listening \
  --report report.md --out result.json --json
```

- Production defaults to `--sr 48000` (48 kHz bf16, default window/hop).
- A candidate can be a different configuration (`--cand-flags`) or different
  code in another worktree (`--cand-repo /path/to/worktree`, same flags by
  default). The harness runs `python -m cli enhance` from that repo with
  `PYTHONPATH` pointing at it, so its `cli.py`, `modal_app.py` and
  `reuse_core` are used.
- The fp32 reference run (`--fp32-flags`, default `--sr 48000 --amp none
  --window 30 --hop 15`) runs by default; `--no-fp32` skips it.
- The CLI `--json` summaries are captured for both runs and turned into the
  performance/cost section.

### Offline mode (free)

Score outputs you already produced (e.g. from an experiment script or another
worktree):

```bash
python scripts/eval_compare.py \
  --manifest scripts/eval_suite.json \
  --prod-dir prod_out/ --cand-dir cand_out/ --fp32-dir fp32_out/ \
  --prod-summary prod.json --cand-summary cand.json \
  --listening-dir listening/ --report report.md --out result.json --json
```

Outputs are matched by stem (`<stem>.enhanced.wav`, `<stem>.wav`, ...).
`--prod-summary`/`--cand-summary` accept a CLI `--json` summary file (or a
JSON string) so the performance/cost section works offline too.

### Suite sources

- `--manifest FILE`: JSON list, or an object with a `clips`/`items`/
  `recordings`/`entries` list. Each entry needs a path (`path`, `file`,
  `filename`, `audio`, `input`, `noisy`) and may carry `clean`/`reference`/
  `ground_truth`, `condition`/`category`/`kind`/`tags`, `language`, `device`,
  `notes`, `id`/`name`. Relative paths resolve against the manifest directory,
  then the repo root.
- `--clips-dir DIR [--clean-dir DIR] [--condition NAME]`: every audio file in
  the directory; the condition is the subdirectory name (or `--condition`);
  clean references are matched by stem in `--clean-dir`.
- `--builtin`: the deterministic synthetic set from `scripts/eval_quality.py`
  (no clean ground truth, so only fp32/production references).
- No suite flag: a real-suite manifest is auto-discovered if present
  (`scripts/eval_real_manifest.json`, `scripts/eval_real/manifest.json`,
  `scripts/eval_suite_manifest.json`, `scripts/real_suite_manifest.json`,
  `eval_real/manifest.json`, `eval_real_manifest.json`), else `--builtin`.
  The repo's real-recording suite manifest is `scripts/eval_suite.json`; it is
  not in that auto-discovery list, so pass it explicitly with `--manifest
  scripts/eval_suite.json` (fetch the clips first with `python
  scripts/fetch_eval_suite.py`).

The real-recording suite built by REUS-64 (`scripts/eval_quality.py --suite
real` and `scripts/eval_suite.json`) plugs in through `--manifest`; this
harness does not edit `scripts/eval_quality.py` or that manifest. Clip
filename stems must be unique because the CLI names outputs
`<stem>.enhanced.wav`.

### Parity verdict

`eval_compare.py` reports three separate checks and an overall verdict:

1. **SI-SDR floor vs fp32**: worst candidate SI-SDR against the fp32 reference
   output must be >= 40 dB (`--si-sdr-floor`). This is a floor only.
2. **No regression vs production**: for every metric against clean and fp32,
   the candidate must not be worse than production beyond tolerance on any
   clip or on the mean. Defaults: SI-SDR 0.5 dB, LSD 0.1 dB, STOI 0.005, PESQ
   0.05, high-band delta 0.5 dB, SNR 0.5 dB, max abs diff 0.01
   (`--tolerance metric=value` overrides). `hf_db` only flags a drop in
   high-band energy (lost highs), not extra high-band energy.
3. **Listening sign-off**: every clip in `notes.json` must have a preference
   (`production`, `candidate` or `same`); any clip preferring production fails
   the listening check. Without notes the status is `pending`.

Overall verdict: `pass` only when all three pass; `pending_listening` when
objective parity passes and listening is pending; `fail` on any regression,
floor failure or listening failure; `insufficient` when no clean/fp32
reference exists to judge parity. `--require-pass` makes the CLI exit non-zero
unless the overall verdict is `pass`.

### Report contents

- Verdict, what was compared (suite, clips, conditions, configs, commits, PESQ
  engine).
- Metrics vs clean ground truth (noisy baseline, production, candidate, delta,
  tolerance, verdict), vs fp32 reference output, and vs production output —
  each with mean, worst, worst clip and per-condition breakdowns.
- Worst-case clips per metric and reference.
- Listening comparison status and paths.
- Performance and cost: isolated GPU/window numbers and end-to-end CLI numbers
  side by side, with speedups and cost reductions.
- Caveats.

## Listening comparison

`--listening-dir` (default `<workdir>/listening`) gets:

```
listening/
  index.html                 self-contained A/B player (production vs candidate, notes export)
  notes.md                   protocol + clip table (worst objective delta first)
  notes.json                 fill-in template: preference, artifacts, notes per clip
  manifest.json              clip metadata and file paths
  <condition>/<clip>/noisy.wav
  <condition>/<clip>/clean.wav      (when a clean reference exists)
  <condition>/<clip>/fp32.wav       (when fp32 outputs exist)
  <condition>/<clip>/production.wav
  <condition>/<clip>/candidate.wav
```

Protocol: listen on headphones at the same volume; compare production vs
candidate on the same clip; record `production`, `candidate` or `same` plus
artifacts and notes in `notes.json` (or the text boxes on `index.html`, which
saves to localStorage and exports `notes.json`). Pass the filled file back with
`--listening-notes notes.json` to include the sign-off in the verdict. Worst
objective clips are listed first.

## Performance and cost: isolated GPU vs end-to-end

The report separates two levels and never uses one to claim the other:

| level | fields | meaning |
|---|---|---|
| isolated GPU/window | `gpu_seconds`, GPU-only RTF (`gpu_seconds / audio_seconds`), s per 30 s window, $ per audio-hour (GPU-only) | server-reported GPU pass time (model + OLA), excluding startup, upload, decode, encode and transfer |
| billed container | `container_seconds`, `cpu_seconds` | container time priced by the CLI (startup + work) |
| end-to-end CLI | `wall_seconds` (CLI `seconds`), `measured_wall_seconds` (subprocess), e2e RTF, `cost_usd`, $ per audio-minute, $ per audio-hour, overhead share | real CLI wall time and cost including startup, upload, decode, encode, transfer |

`gpu_only_seconds` is the CLI's model-only estimate (`max(0, gpu_seconds -
estimated_cpu_seconds)`); it clamps to 0 on short clips where estimated CPU
work exceeds GPU time, so the isolated GPU/window numbers use `gpu_seconds`.
For short suites the per-audio-minute cost is startup-dominated; judge
end-to-end improvements on representative file lengths (e.g. 10-minute audio)
as well as on the suite.

## Validation

- **PESQ**: `scripts/pesq_pure.py` matches the reference `pesq` package to
  within 0.0007 MOS across 72 cases (3 languages x 12 degradations x wideband
  and narrowband: clean, noise at 0-30 dB SNR, clipping, gain, delay, lowpass,
  reverb, 8-bit quantisation, 8 kHz band-limiting). `tests/test_pesq_pure.py`
  checks the behaviour and compares against the package when installed.
- **STOI**: matches `pystoi` 0.4.1 to 1e-6 on clean/noisy/lowpass and 48 kHz
  inputs.
- **Harness**: `scripts/eval_compare.py --selftest` runs the full pipeline
  (production, candidate, fp32, scoring, listening export, report, parity,
  listening sign-off) on synthetic clips with a fake enhancer, free of GPU
  cost. `tests/test_eval_metrics.py` and `tests/test_eval_compare.py` cover
  the metrics, suite loading, parity rules, listening sign-off, offline mode
  and performance/cost math.
- **Demonstration runs** (L40S, Dec 25 2026, main `e186a4c1`; ~$0.13 total
  Modal spend): an 8-clip, 32 s suite (en/it x clean/noisy/reverb/clipped,
  48 kHz mono, clean ground truth) comparing production (`--sr 48000`) with a
  `--sr 32000` candidate correctly fails parity (SI-SDR vs fp32 mean -10.98 dB,
  worst -15.71 dB; high-band delta -3.16 dB; PESQ vs fp32 worst -0.103; LSD vs
  fp32 +2.58 dB; worst candidate SI-SDR vs fp32 27.15 dB below the 40 dB
  floor), while the isolated GPU pass is 1.10x faster (6.4 -> 5.8 s) and the
  short-suite end-to-end wall is dominated by cold-start variance (24.2 s vs
  41.8 s; $0.0128 vs $0.0215). A control run on the built-in synthetic set
  (production vs an identical candidate, 5.5 s) passes objective parity (worst
  SI-SDR vs fp32 45.00 dB, no regressions) and stays `pending_listening`. Full
  reports, JSON results and listening samples are kept in the swarm handoff
  (not committed); the headline numbers are also in `docs/performance.md`.

## Caveats

- Objective metrics are proxies; the listening comparison must be signed off
  before the overall verdict can be `pass`.
- A metric against production measures similarity to production, not absolute
  quality; use the clean and fp32 tables for the parity decision.
- PESQ and STOI resample to 16 kHz and 10 kHz respectively; a candidate that
  changes bandwidth (e.g. 32 kHz processing) can score differently against a
  48 kHz reference even when the difference is above 16 kHz. The `hf_db`
  metric and the listening comparison catch that case.
- End-to-end cost depends on file length, overlap, output codec and Modal
  startup; compare candidates on the same suite and settings.

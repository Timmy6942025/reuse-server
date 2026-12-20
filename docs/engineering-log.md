# Engineering log

Everything this project did, in order of area, with the numbers. Companion to
[performance.md](performance.md) (the GPU optimization log) and the README.

## Backend correctness

- **Per-channel processing.** The server used to force everything through a
  mono mean-downmix at both decode and encode. Stereo input is now processed
  one channel at a time and stays stereo; `--mono` keeps the old behaviour.
  Verified on GPU with a symmetric input: both output channels came back
  bit-identical (`max |L-R| = 0.0`).
- **Source rate preserved.** The result is resampled back to the input's
  sample rate and trimmed to the input length, instead of always returning
  48 kHz.
- **Resample-trim bug.** `encode_from_raw` ran `atrim` *before* the resampler
  when the processing rate differed from the source rate, silently cutting
  ~8 % of the tail (48k -> 44.1k). The resampler is now explicit and first in
  the filter chain; regression test added in `reusemac/tests/test_audio_io.py`.
- **hop = 0 bug.** Setting only `--window` left hop at 0, which `plan_windows`
  clamped to one sample - thousands of windows. Hop now defaults to
  window / 2.
- **Unified post-processing.** The graph/compile fast paths skipped the
  upstream sweep-artifact suppression that the eager path applies; all paths
  now share one `_post()`. The suppression mask also stays on the GPU
  (boolean-index assignment forced a host sync every window).
- **Real 0-1 progress.** Stereo progress used to exceed 100 % (processed
  audio counts both channels, duration is per channel), producing a negative
  ETA. Events now carry a monotonic `progress` field; verified 0 -> 1 for
  stereo and mono.

## Cropping

- `--start/--end` on the CLI, `start`/`end` on the API, Crop fields in the
  UI: only the selected range is enhanced and returned, per channel, with
  the source rate preserved. Out-of-range values raise a clear error instead
  of producing garbage.
- The web UI shows the live result (`crop 5.0-20.0 s · 15.0 s enhanced`),
  turns red for an invalid range, caps the inputs at the file duration, and
  refuses to queue an invalid job.

## Startup / cold start

Cold start was ~20 s: container boot, torch + mamba imports, weight load,
CUDA init, kernel JIT, cudnn autotune.

| change | effect |
|---|---|
| one enhancer for all precisions (`amp` is per call, not per model) | the bf16 path no longer loads a second copy |
| CPU memory snapshot: build the model on CPU in `@modal.enter(snap=True)`, move to GPU after restore | startup ~20.5 s -> ~11 s per cold start (measured on the deployed app) |
| weights `copy=True` into the image | no per-boot upload of the checkpoint |
| `cpu=2.0` on the GPU class | the default grant is 0.125 cores; ffmpeg + OLA run on CPU |
| `scaledown_window=10` | no 60 s of idle L40S billing between requests |
| `max_containers=1` | caps worst-case spend at one GPU |

Measured on a 30 s stereo clip: `modal run` 32.2 s -> 29.4 s; deployed web
endpoint 36.1 s on the first hit (creates the snapshot) and 26.9 / 25.7 s on
restored hits, of which ~15 s is the actual audio processing.

## Web console

- Cost estimate rebuilt around measured factors: startup constant (15 s),
  duration, rate, channels, precision and overlap (window/hop), with a
  running total per GPU.
- Layout: the signal-chain readout moved into the run dock (the left panel
  overflowed by ~380 px before), the receipt became a 3-column grid with the
  actions in its header, and the activity console got a fixed height so live
  logs never reflow the page (console position identical before/after a job).
- Idle scope redesigned: instrument grid, sweeping trace animation (respects
  `prefers-reduced-motion`), click-to-browse, LED lights when armed.
- Fine tuning disclosure: rotating caret, and a summary that badges only
  non-default settings (`bf16`, `mono`, `crop 5-20 s`, ...) or `defaults`.
- Spectrogram scope mode (`Wave / Spec`): FFT via fft.js, per-file dB
  normalization, amber colormap, adaptive hop capped at ~1600 columns,
  frequency gridlines and time ticks, cached per source.
- Run-history drawer (see below).
- Bug fixes: stale Enhanced tab / download / receipt after a new file;
  out-of-order pick races; results landing on the wrong file; `dur 0:00.0`
  until a tab switch; Space shortcut hijacking focused buttons; spectrogram
  draws racing A/B switches; theme-blind select chevron; receipt losing
  window/duration/rate; hardcoded channel counts; a dead spectrogram code
  path that threw after every successful job; the dev stub reporting invented
  times (`rtf 0.01`) and an 8-minute duration for a 30 s file.

## Run history and resume

- The last run used to vanish on refresh. Now the input and enhanced audio are
  stored in IndexedDB with the job state in localStorage: a reload restores
  both tabs, the receipt and the download link - fully offline.
- The logo button opens a drawer with the last 8 runs (duration, cost, time
  ago, done/running dot, active highlight, per-run delete, New button).
  Opening a run restores it, or reattaches to a job that is still running.
- Verified with a restarted server: `/jobs/{id}` returned `unknown` while the
  page still restored the result from local storage.

## CLI

- `reuse` console entry point (installed by `pip install -e .`), usable from
  any directory: `enhance` and `analyze` subcommands, presets
  (`quality` / `fast`), every knob overridable, documented `--help`.
- Live progress streamed from the GPU job through a generator method
  (`run_stream`): bar, %, processed/duration, rate, elapsed, ETA.
- Friendly errors for "not signed in" and ffmpeg failures.

## Account linking

- `web/dev_server.py --modal` turns the local UI into a real client.
- **Sign in with Modal** starts `modal token new`, surfaces the single
  authorization link, and polls until linked - one click in the browser, no
  dashboard token hunting. The token lands in the shared Modal config, so the
  terminal CLI is signed in too. Pasting a token id/secret remains as a
  fallback, and the no-account case links to modal.com signup.
- Jobs then run through `modal run` on this repo: the user's account, no
  public endpoint. Verified end to end with a real GPU job from the UI
  (`L40S · 48 kHz · 2 ch · 26.8 s · $0.015`).

## Verification summary

- Local (Linux, no GPU): pipeline round-trips at 44.1 k <-> 48 k, stereo
  preservation, channel identity, crop, mono override, adaptive rate,
  silence skip, progress monotonicity; JS syntax; responsive DOM probes at
  390/768/1280 px; no console errors.
- In-browser (Helium): every UI change above was exercised against the local
  server, including a full stub job, the drawer, reload restore and the
  Modal sign-in flow.
- On Modal (L40S): fp32 at 30 s windows without OOM; stereo bit-identical
  channels; bf16 vs fp32 outputs 44.2 dB SI-SDR apart; the `reuse` CLI and the
  web `--modal` path each completed a real 30 s job.

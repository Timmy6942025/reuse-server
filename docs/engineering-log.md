# Engineering log

Everything this project did, in order of area, with the numbers. Companion to
[performance.md](performance.md) (the GPU optimization log) and the README.

> **Local-only: never deploy.** reuse-server is local-only and
> never meant to be deployed: `reuse web` is the local console (`127.0.0.1`
> only) and ephemeral `modal run` is the only GPU path. `reuse deploy` and
> `modal deploy` are disabled unless `REUSE_ALLOW_DEPLOY=1` is set explicitly.
> Historical deploy entries below describe the optional snapshot/console path;
> do not deploy.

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
- **Deterministic across containers.** `CudaEnhancer` sets
  `torch.backends.cudnn.benchmark = False` (REUS-75): cuDNN autotuning picked
  different conv algorithms per container, giving up to 1.86 dB SI-SDR spread
  on clipped30 across containers; with `benchmark=False` three fresh
  containers are bit-identical (max_abs 0.0, SI-SDR spread 0.00 dB) and the
  cost is within run-to-run noise (30 s window 0.8432-0.8482 s vs
  0.8435-0.8459 s; 600 s GPU pass 36.22 vs 36.88 s).
  `use_deterministic_algorithms` costs +24.4% and changes outputs, so it is
  not enabled. `eval_compare.py --control` measures the container noise floor
  and widens tolerances by it.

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
CUDA init, kernel JIT, cuDNN plan selection (heuristic since REUS-75).

| change | effect |
|---|---|
| one enhancer for all precisions (`amp` is per call, not per model) | the bf16 path no longer loads a second copy |
| memory snapshot: load imports + weights in `@modal.enter(snap=True)` | startup ~20.5 s -> ~11 s per cold start (measured on the deployed app) |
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

## Batch mode overhaul (PRs #3-#9)

A deep audit of batch mode (8 read-only audit threads, ~120 findings) drove a
seven-PR overhaul. The theme: make "done" mean complete, price work from one
measured model, and make the web queue share the CLI's one-container batch.

- **Server execution (PR #3).** Results stream from disk in 8 MB chunks
  (`_file_chunks`) instead of being returned as one bytes object, so container
  and client RAM stay bounded; a worker thread feeds a queue drained with a
  15 s heartbeat (`waiting` events) and a client disconnect (`GeneratorExit`)
  sets a cancel flag checked every window. Format ceilings are checked before
  the GPU pass (`mp3` 2 ch / 48 kHz, `m4a`/`mp4` 8 ch / 96 kHz; `mp4` needs a
  video stream), `run_batch` gained additive `index_offset`/`files_total` and
  a `done` event with `size`/`format`/`gpu_s`, `auto_window` is 6-30 s, and
  dual-mono detection works at any channel count (strided memmap, -50 dB).
- **Pre-flight, cost and audit (PR #4).** New `batch_cost.py` is the single
  cost model for the dry run, the batch summary and `audit.py`. `_estimate`
  prices per bucket `(one pass?, predicted rate)`: mono/identical channels one
  pass, `--sr 0` predicted by `recommend_sr` on a bounded 30 s analysis
  (sampled above 50 files), auto window per file, extra channels at
  `channels / 2` stereo passes, video inputs by their audio stream, wall and
  cost per group with `STARTUP_S` per container, output size with a 20 GB
  warning. `audit.py` now uses audio-stream durations, identical-channel
  detection at any channel count, per-bucket GPU-min/cost plus archive totals,
  skips previous outputs, and imports `batch_cost` with a pinned fallback.
- **Orchestration safety (PR #5).** Done means complete: per-file
  `(chunks_seen, chunks_expected)` and a reconciliation pass per group, so a
  truncated stream or early-ending group fails instead of reporting success.
  Collision-proof names (NFC + casefold), one writer per `out_dir`
  (`.reuse-batch.lock`, stale-lock break, exit 2 when busy), per-pid
  `.part.<pid>` swept on success/failure/interrupt, retry only for
  transport/container failures (local `OSError`, server `error` events and
  auth errors are never retried; auth aborts the batch), manifest keys on
  resolved paths with legacy fallback, throttled merge-writes, pruning, corrupt
  manifests copied to `.bad`, `--trust-existing` for manifest-less folders,
  pipeline version in the settings hash, local pre-flight (crop, path length,
  unreadable), single-file overwrite guard `--force`, batch-only flag
  rejection, `REUSE_BATCH_MB` validation and one-container-per-file warning,
  friendly missing-Modal/auth errors, Ctrl-C exit 130 with `"cancelled": true`,
  progress with files/audio/ETA, additive JSON fields, cost from measured
  container-seconds, and `--out-ext mp4` with a video-input warning.
- **Web console batch (PR #6).** The queue runs >1 file as one real batch job:
  `POST /batch`, per-file uploads, `POST /batch/{id}/start` runs one CLI batch
  invocation (`--out-dir`, `--out-ext`, `--progress`), `GET /batch/{id}` parses
  per-file progress from the CLI bar, results are served from disk with range
  support, `POST /batch/{id}/cancel` sends SIGINT. The console adds per-row
  progress/download links, a "Download all (this batch)" zip with CLI-style
  `-1`/`-2` naming, one cost confirmation per batch, a batch strip/receipt,
  reload reattach, a failure breaker on three consecutive settled errors, and
  a distinct `cancelled` status. Store: 1 GiB budget, `MAX_BATCH_FILES=500`,
  `MAX_BATCHES=20` (oldest finished evicted with temp dirs), 60 s grace,
  deadline scaled from total audio (floor 30 min, cap 4 h). MP4 batches are
  refused unless the CLI has `--out-ext mp4`.
- **Blood YouTube prototype (PR #7).** `blood/yt/` is a ~1,000-line native Blood
  downloader (originally 0.0.20, now pinned to 0.0.23; 1,152 lines including
  tests; 2.0 MB binary): VISIONOS
  InnerTube client + `visitorData` for direct googlevideo URLs, 10 MiB `Range`
  requests, `ffmpeg -c copy` mux, single/playlist/channel inputs, audio/video
  modes. ~2-3x faster than yt-dlp
  on small/playlist inputs, but breaks on kids/live/members-only/age-restricted
  videos and past the first playlist/channel page, has no Windows target, and
  depends on one undocumented client - kept as an opt-in prototype behind
  yt-dlp.
- **Blood 0.0.22 upgrade.** `blood/yt/package.lock` now pins all five deps
  (`http`, `http.tls`, `schedule`, `tls`, `tls.io`) to tag `v0.0.22` (commit
  `0d07ddc`); `blood check`, `blood test` (15/15), `blood lint` (advice only
  from vendored http/tls) and `blood build -o blood-yt` (2.0 MB) pass on the
  0.0.22 toolchain, and a live audio download still works.
- **Blood 0.0.23 upgrade.** Both `blood/yt` and `blood/audio-eval` now pin
  `refs/tags/v0.0.23` (commit `f3fc22c`): `blood/yt` deps `http`, `http.tls`,
  `schedule`, `tls`, `tls.io` plus the new transitive `html` dep (http now
  depends on `pkg/html`); `blood/audio-eval` deps `audio` and `flac` (`flac` is
  byte-identical to 0.0.22). `blood pkg lock`/`blood pkg fetch` refreshed the
  hashes and receipt domains. `blood rewrite --pass explicit-visibility`
  applied one change (`RANGE_CHUNK_BYTES` is now `pub const`); the other four
  passes (`namespace-semicolon`, `bare-match-variant`, `callable-type`,
  `attribute-syntax`) report no changes and all five are idempotent. No
  breaking changes hit our code: every source file already declares its
  namespace, no relative rpaths, no triangular pair loops or SIMD checked-int
  paths, and the workspace cache moved out of the checkout to
  `<cache>/v1/ws/<key>/f36/` (locked packages under `<cache>/v1/pkgs/`).
  `blood check`, `blood test` (15/15 yt, 13/13 audio-eval), `blood lint`
  (0 findings) and `blood build` pass on the 0.0.23 toolchain. Automatic
  `pkg/http` 0.0.23 improvements benefit `blood/yt` without code changes:
  IPv4-first dialer (then IPv6), pooled-connection liveness check, `obs-fold`
  response headers, and HTTP-date `Retry-After`. `pkg/audio` 0.0.23 only made
  `Chord.notes` public and added `Chord.count` (unused here); `pkg/http`
  io_uring `Exchange` servers are Linux-only, and `pkg/ui`/`pkg/html`/`pkg/svg`
  are not used by these packages. Audio-eval bench re-check on a fresh 600 s
  mono 16-bit clip: FLAC encode 474.8 ms vs ffmpeg 1111.0 ms (2.34x) and
  soundfile 579.9 ms (1.22x), output 42,625,350 vs 42,712,644 bytes, bit-exact
  round-trip; `pkg/flac` is unchanged so no regression.
- **YouTube input + queue polish + opt-in Blood backend (PR #8).** The console
  gets "or upload from YouTube" (video/playlist/channel): a single paste box
  expands under the drop zone, Enter splits it into Video · MP4 / Audio only
  buttons, playlist/channel resolve with select-all/per-item, queue rows
  with source/status/progress, cancel/retry/reload restore. `web/youtube.py`
  wraps yt-dlp (`bestaudio` -> native m4a, `bestvideo+bestaudio` -> MP4) with readable
  failure messages; `REUSE_YT_BACKEND=blood` + `REUSE_BLOOD_YT` opts into
  `blood-yt` with automatic fallback. Endpoints: `/youtube/status`,
  `/youtube/resolve`, `/youtube/download` (+ poll, `/source`, DELETE),
  `POST /batch/{id}/ingest`; `pyproject.toml` gains the `youtube` extra
  (`yt-dlp`). MP4 batches are allowed when the CLI offers `--out-ext mp4`.
- **Parallel streaming rebuild (PR #9).** `--parallel` is rebuilt on
  `ThreadPoolExecutor(max_workers=parallel)` + `as_completed`: each file is its
  own `run_stream.remote_gen` call on a bounded pool (no head-of-line
  blocking), each task reads its own bytes (memory bounded by `parallel`
  files), chunks stream to the per-pid `.part` via the shared `_consume_stream`
  helper (also used by the retry pass), Ctrl-C sets a cancel flag (passed when
  the server accepts `cancel`) and closes streams, `--progress` works in
  parallel keeping the `[i/N] ... %` prefix, and accounting is honest: audio
  from the server duration or local probe, cost from measured container-seconds
  via `price_seconds`, throughput and `rtf` in the summary/JSON, additive
  `container_seconds`/`rtf` fields. Wall-time gains are modest and
  workload-dependent: measured ~1.0x-1.5x on skewed durations, better on
  uniform batches - not N-fold.

**Measured constants (REUS-14, one warm L40S (SM89) container, two FLAC items,
pre-kernel stock path).**
Steady-state GPU RTF at 48 kHz stereo bf16 50 % overlap: **0.317** (0.314 from
progress events); **0.327** including per-file decode + FLAC encode. Per 30 s
window pass: 2.24 s mean / 2.30 s median -> k ≈ 0.100 s per mono audio-second
at 25 % overlap (was 0.115). Per-file overhead: 1.5 s for a 30 s file, 2.5 s
for 240 s -> ~1.2 s fixed + ~2.5 ms/audio-s. Startup: **21.3 s** from call to
first container event including the 54.9 MB upload; total wall 108.89 s, cost
$0.0602 at $1.99/h. `STARTUP_S` stays **16 s** as the container constant (the
upload is priced through the container count). The RTF table was then
0.31 / 0.22 / 0.16 / 0.105 (48 / 32 / 24 / 16 kHz), recalibrated after the
Dec 24-25 sm_89 kernels (that table is superseded by the Dec 27 table,
`{48000: 0.096, 32000: 0.070, 24000: 0.051, 16000: 0.033}` on current main
`17ad3df5`); see the cost-estimate recalibration entries below. Mono/identical
channels 0.5x, `--amp none` 1.12x.

**Tests:** the suite grew from 81 passed before the batch work to **278 passed**
on main after PRs #3-#9 (shared test venv; `tests/test_batch.py`,
`test_cli_helpers.py`, `test_audit.py`, `test_modal_app.py`, `test_pipeline.py`
and `test_dev_server.py` carry the new coverage). No Modal GPU spend was used
for the implementation PRs; the one RTF measurement cost $0.0602.

## Batch mode polish (PRs #10-#19)

- **Docs and CLI edge cases (PRs #10, #11, #13).** README, skills and docs
  updated to match shipped batch mode; audit CLI edge cases fixed (hop/crop
  validation, `--out-ext mp4` on audio-only input, manifest duplicate keys,
  stale-lock handling, Ctrl-C accounting, dry-run unreadable files,
  `REUSE_BATCH_MB` validation) and residual skill lines corrected.
- **Web console queue state machine and server races (PR #12).** Single-flight
  queue start, persistent batch-unsupported state, placeholder rows on
  reattach and a distinct `cancelled` status; server fixes for delete/start
  races, malformed requests, write errors, concurrent ingest and JSON
  validation.
- **YouTube input (PRs #14, #15).** Paste box then Video · MP4 / Audio only
  buttons; `REUSE_YT_COOKIES` / `REUSE_YT_COOKIES_FROM_BROWSER` sessions,
  bounded retries for transient failures, clearer errors and playlist
  handling.
- **Cost actuals and calibration (PR #16).** Manifest entries record measured
  `gpu_s`/`audio_s` and bucket metadata; `reuse calibrate [DIR] [--json]`
  compares actual RTF with `batch_cost.rtf_at` offline and suggests `RTF_48K`
  constants; batch `--json` adds `estimated_gpu_seconds`, `estimate_ratio` and
  `distinct_containers`.
- **Deployed snapshot startup (PR #19).** `reuse deploy` / `reuse deploy
  --stop`, `--deployed` / `REUSE_DEPLOYED=1` run on the deployed `Enhance`
  class with a 4 s snapshot startup in the cost model and fall back to
  ephemeral with one note when the app is unreachable; `deployed` added to
  batch and dry-run JSON.
- **Guardrails (PR #17).** CI `guardrails` job runs `scripts/check_docs.py`
  (flags, subcommands, choices, cost constants, JSON fields, endpoints, stale
  claims) and `scripts/check_attribution.py` (commit message attribution
  trailers and agent names); `tests/test_docs_guard.py` and
  `tests/test_attribution_guard.py` cover drift.
- **Web console e2e and queue UX (PR #18).** Browser-level e2e tests drive
  `web/index.html` against `web/dev_server.py --stub` in headless Chrome;
  queue reorder, pause/resume, multi-tab guard and live batch status.

## Batch mode follow-ups (PRs #20-#22)

- **Pause e2e flake (PR #20).** `STUB_TICK` raised to 0.06 s (1.44 s per stub
  file) so the pause click lands mid-file on loaded CI runners; the pause test
  checks the row state and clicks pause in one page evaluation.
- **Deployed parallel fallback race and guardrails (PR #21).** Parallel
  `--deployed` runs only fall back to ephemeral when no task has succeeded and
  none is still in flight, so a transient connection error no longer discards
  a successful deployed task; `scripts/check_docs.py` adds subcommand and
  `--deployed`/JSON-field checks.
- **Web console pause/reload, multi-tab close and single-resume download
  (PR #22).** Paused batches restore their remaining items after a reload
  instead of retiring the queue; closing the running tab keeps the multi-tab
  guard until the server batch finishes; a single job resumed from a paused
  batch joins the batch results and zip.
- **Web console follow-ups (PR #23).** A detached multi-tab record is retired
  once the server run finishes (no notice flicker or repeated status GETs),
  and a single job resumed after a paused reload still joins the batch
  download and zip.
- **Web console UX and accessibility audit (PR #27).** WCAG AA contrast in
  both themes (muted/faint/amber/control-line/amber-border, broken pulse
  keyframe fixed), skip link, screen-reader statuses on queue rows, job
  progressbar, aria-live on copy/zoom/YouTube counts, labelled confirm
  dialog, keyboard-shortcuts dialog (`⌘ ↵` button) with `aria-keyshortcuts`,
  Escape closes the YouTube panel when focus is in the panel, on its toggle,
  or on the page body, focus preserved across queue/history re-renders and
  restored after clear/queue-clear/retry/pause/modal actions, single-file
  queue rows now mark running/done, clearer network-error state, 24 px touch
  targets, long-filename titles and 390 px layout polish.

## Next gains (PRs #23-#31)

- **Watch and Finder Quick Action (PR #24).** `reuse watch <folder>` polls a
  folder with the stdlib (stable-size settle, `--once`, outputs to
  `enhanced/`, forwards enhance flags, Ctrl-C exits 130); `reuse
  quick-action install` / `uninstall` writes macOS Finder Service plists with
  quoted paths.
- **YouTube URLs in the CLI (PR #25).** `reuse enhance <url>` handles videos,
  playlists and channels through the shared `youtube.py` adapter, names
  outputs after the title, supports `--skip-existing` keyed by URL, and adds
  a `youtube` field to `--json`.
- **Deployed web console (PR #26).** `reuse deploy --web --token TOKEN` (or
  `REUSE_WEB_TOKEN`) serves the console on Modal with token auth, server-side
  YouTube downloads, persistent results on the `/results` volume and Modal
  Dicts, and the full batch API.
- **Robustness sweep (PR #28).** Channel-limit preflight, atomic single-file
  output writes, stale part/lock cleanup, hostile-filename handling in the
  Quick Action, and stricter dev-server upload/JSON/disconnect handling.
- **Start-edge, peak guard and start context (PRs #29-#31).** Skipped quiet
  head windows are dropped so quiet intros are enhanced from the start;
  outputs that overshoot full scale are scaled to 0.999 instead of clipped;
  quiet first chunks are padded with 0.5 s of their own start to remove the
  start transient.

## CLI quality and ergonomics

- **Opt-in loudness and true-peak control.** `reuse enhance --loudness LUFS`
  (single file, batch, watch and YouTube batches) normalizes the enhanced
  output locally with ffmpeg `ebur128` + linear gain + a 4x-oversampled
  `alimiter` at `--true-peak` (default -1.0 dBTP, range -9..0; target range
  -70..-5 LUFS). It re-measures and retries up to 8 times, adjusting gain and
  limiter headroom, to land within 0.3 LU and under the ceiling. The ceiling is
  enforced on the written output (a file that cannot be brought under it fails
  with an error); when the target is not reachable under the ceiling for the
  content (e.g. -5 LUFS with -9 dBTP on high-crest audio), the loudest
  ceiling-compliant result is kept and reported with `loudness_ok: false`,
  `loudness_warning` and the achieved values instead of silently missing the
  target. It keeps lossless outputs lossless (flac/wav f32), re-encodes lossy
  outputs in the same format at the probed audio-stream bitrate (for mp4, the
  audio stream's bitrate, not the container's video+audio bitrate; mp4 copies
  the video stream), and skips silent or sub-400 ms outputs
  (`loudness_skipped: "silent"`, `loudness_ok: null`). `--true-peak` without
  `--loudness` exits 2. The settings hash includes both values; the
  single-file `--json`, batch manifest entries and batch summary carry the
  loudness report fields, including `loudness_ok` and `loudness_warning` per
  file and `loudness_ok` / `loudness_warnings` in the batch summary.
- **Content-aware speech/non-speech warnings.** `reuse_core.audio.speech_metrics`
  is a local heuristic (25 ms frames, speech-band ratio, spectral flatness,
  harmonicity, and either 2-8 Hz modulation or speech-like spectral flux, which
  catches short words and continuous speech) that `reuse analyze` and
  `reuse enhance --dry-run` use to warn on no detectable speech (clips of at
  least 1 s; shorter clips are not flagged), mostly non-speech content (under
  25 % speech-like) and audible non-speech intro/outro of 1 s or more (median
  edge above -55 dBFS and the edge is not speech-like; silent edges are not
  flagged), with a suggested `--start`/`--end` crop when available. A suggested
  crop covers every detected speech segment (bounds rounded outward to 0.1 s)
  and never cuts detected speech.
  `analyze` prints `content:`/`warning:` lines and adds the speech fields to
  `--json`; `--dry-run` prints `warning: <name>: <message>` to stderr, a
  `content: N file(s) checked, M flagged` line, and adds `content_checked`,
  `content_sampled` and `content_warnings` to `--json`.
- **Short-clip cost-model accuracy and progress completion.** The batch summary
  separates measured GPU-only time from per-file CPU/encode time
  (`gpu_only_seconds`, `cpu_seconds`, `rtf_gpu`), and `estimated_gpu_seconds`
  now includes the model's CPU/encode seconds so it matches measured
  `gpu_seconds` (with `estimated_model_gpu_seconds` and `estimated_cpu_seconds`
  as its parts; `estimate_ratio` = measured `gpu_seconds` /
  `estimated_gpu_seconds`). Overall progress counts the in-flight file's
  progress and reaches 100% when the last file finishes (no ETA at completion);
  single-file batches track audio % too.
- **Config file and shell completions.** `~/.config/reuse/config.toml` (or
  `REUSE_CONFIG`) supplies defaults for `enhance` and `watch` (snake_case long
  option names; CLI flags win; batch-only keys ignored in single-file mode;
  unknown keys warn; invalid TOML/values exit 2). `reuse completion bash|zsh|fish`
  prints completion scripts for subcommands and flags.

## Self-contained audio core

- **Bundled engine.** The external audio package dependency was removed:
  ffmpeg IO, window planning/overlap-add, STFT and the pure-PyTorch SEMamba
  model are vendored under `reuse_core/` (MIT, same author), the Modal image
  ships `reuse_core` (`.add_local_python_source("reuse_core")`), and the built
  wheel and editable install include the package. `REUSE_WEIGHTS` replaces the
  old weights env var, temp files use `reuse_*` prefixes, and `reuse doctor`
  checks the bundled engine instead of an external package. No separate
  checkout is needed to run the CLI, tests or the Modal app; a guard test keeps
  the old package name out of code, packaging and docs.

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

## Console motion and polish

- **Motion system.** `web/index.html` defines shared motion tokens
  (`--dur-1/2/3`, `--ease-out`, `--ease-in`, `--ease-spring`, `--ease-io`)
  and uses them for hover/press feedback, focus rings, the sliding A/B and
  Wave/Spec segmented indicator, custom YouTube checkboxes, animated link
  underlines, and copy/download feedback.
- **Entrances and exits.** The YouTube panel, shortcuts/confirm dialogs,
  history drawer (staggered runs), fine-tuning details (animated
  `::details-content`), queue rows (keyed reconciliation with enter, collapse
  exit and FLIP reorder), receipt rows, toasts/notices, drop-zone drag state
  and the idle scope all animate with transform/opacity.
- **Progress and loading.** Progress bars transition smoothly with a shimmer
  while running and an indeterminate sweep while waiting; the scope LED pulses
  while busy or playing; A/B source changes crossfade the scope; status text
  ticks on change; resolve, decode, zip and Modal actions show spinners.
- **Theme and reduced motion.** Theme flips crossfade the palette and
  crossfade the sun/moon icon; `prefers-reduced-motion: reduce` disables every
  new animation and transition (including scripted FLIP/exit motion) while
  keeping all static state cues. Covered by static token/reduced-motion checks
  and four browser tests (reduced motion, queue enter/exit/reorder,
  theme/copy/scope swap, busy shimmer/checkbox).

## Quality gate and real-recording suite

- **Broader quality gate.** `scripts/eval_quality.py --suite real` runs the
  fp32-vs-candidate gate on a held-out suite of 20 real recordings (157.9 s):
  clean (3), noisy (4, including a real in-car recording), reverberant (3,
  real OpenSLR 28 RIRs), clipped (2), multilingual (6: French, German,
  Spanish, Italian, Hindi, Japanese) and wideband (2: 48 kHz Commons spoken
  Wikipedia, 44.1 kHz LibriVox). Sources are license-clean public recordings
  (LibriSpeech CC BY 4.0, DNS-Challenge CC BY 4.0, LibriVox public domain,
  Wikimedia Commons CC BY-SA 4.0, OpenSLR 28 RIR/noise Apache 2.0) fixed by
  `scripts/eval_suite.json` with SHA-256 checksums; `scripts/fetch_eval_suite.py`
  downloads, verifies and builds the clips deterministically into the
  gitignored `eval_clips/` (no audio committed). The built-in synthetic set
  stays the default; `--clips`, `--list`, `--selftest` and `--json` stay
  backward compatible.
- **Reporting.** SI-SDR/LSD compare candidate output against the fp32
  reference output (not clean ground truth); the 40 dB gate is a floor. The
  script reports worst-case results per condition (`worst_by_category`),
  `--compare-production` scores a candidate directly against the current
  production config, and `--save-samples DIR` saves input, fp32 reference,
  candidate and production WAVs plus `listening.md` for listening.
- **Measured (2026-12-25, L40S SM89, main `6a2bf5e2` + suite branch,
  production `48 kHz bf16` vs fp32 reference):** PASS, worst-clip SI-SDR
  42.46 dB (`reverb-librispeech-large`), worst LSD 0.26 dB (`noisy-real-car`),
  REX 4.34 (Q 1.00, 18.3 s GPU for 157.9 s audio), $0.0538 total (reference
  $0.0337 + candidate $0.0201). Worst by condition: reverberant 42.46, clean
  43.71, clipped 43.72, multilingual 43.93, wideband 44.45, noisy 44.93 dB.
  Full provenance, licenses and the per-clip table are in
  [quality.md](quality.md).

## Blood 0.0.22 audio eval prototype

- **Prototype (`blood/audio-eval/`).** A native Blood 0.0.22 package
  (`blood_audio_eval`; deps `pkg/audio` + `pkg/flac` pinned to tag `v0.0.22`,
  commit `0d07ddc`, now upgraded to `v0.0.23` / `f3fc22c`): `metrics`
  (SI-SDR, LSD, HF band diff, worst 1 s frame, BS.1770-4 QA), `compare` (prod vs ref, cand vs ref, cand vs prod), `listen`
  (aligned 24-bit WAV excerpts + NOTES.md + manifest), `bench` (isolated
  WAV/FLAC/QA/metric timings), `transcode` (native WAV/FLAC front-end).
  `blood check`, `blood test` (13/13), `blood lint` (advice only from vendored
  audio) and `blood build -o blood-eval` pass on the 0.0.22 toolchain;
  production code is unchanged and the prototype is not wired into the CLI.
- **0.0.23 upgrade.** `blood-eval` reports `blood-eval 0.1.0 (Blood 0.0.23
  prototype)` and `listen` writes `Blood 0.0.23 native prototype` in
  `NOTES.md`. `pkg/audio` still keeps `Buffer`/`WavClip`/`LufsStats`/`QaReport`
  fields private (only `Chord.notes`/`Chord.count` changed), `pkg/flac` is
  unchanged, and the 0.0.23 re-check on a fresh 600 s clip confirmed FLAC
  encode 2.34x faster than ffmpeg (1.22x vs soundfile), bit-exact, smaller
  output. See the 0.0.23 upgrade bullet above for the full verification.
- **No GPU backend in Blood 0.0.22.** `pkg/gpu` is a host-agnostic
  resource/lease/cache layer with a simulator, `pkg/shader` is WGSL fragment
  shaders with a CPU interpreter, and `pkg/blas` is CPU only - there is no
  CUDA/PTX compute path, so Blood cannot replace the L40S kernels. The
  prototype therefore targets the CPU front-end and evaluation path.
- **Metric agreement.** On the held-out eval clips (cand = 48 kHz bf16 vs ref =
  fp32), `blood-eval` matches the Python/ffmpeg reference exactly on SI-SDR,
  LSD and worst 1 s frame (eval-speech-mono 46.8718 dB / 0.0507 dB / 46.7406 dB
  at 0.00 s; eval-wideband-stereo 40.1257 dB / 0.4398 dB / 24.6783 dB at
  1.00 s) and within 0.01-0.04 dB on LUFS/true peak (ffmpeg ebur128 reports
  0.1 LU resolution). CLI wall time for startup + decode + metrics on the 3 s
  clip: 97.9 ms vs 221.5 ms Python/ffmpeg.
- **Isolated operations (600 s mono 16-bit WAV, local arm64, median of 3).**
  Blood WAV decode 57.2 ms vs ffmpeg 96.9 ms (1.70x faster; soundfile 43.5 ms
  is faster still); WAV encode PCM16 30.3 ms vs soundfile 114.0 ms (3.77x),
  PCM24 87.2 vs 141.6 ms (1.62x), f32 54.9 vs 34.0 ms (0.62x); FLAC encode
  142.3 ms vs ffmpeg 423.5 ms (2.98x) and soundfile 297.9 ms (2.09x), output
  18,764,801 bytes vs ffmpeg 19,099,662 and soundfile 19,112,384; FLAC decode
  214.7 ms vs ffmpeg 124.0 ms (0.58x) and soundfile 207.5 ms (0.97x); QA
  analyze 1438 ms vs ffmpeg ebur128 1201 ms (0.83x); SI-SDR 36.9 vs 32.1 ms,
  LSD 1757 vs 996 ms, frame SI-SDR 104.9 vs 68.6 ms (numpy). All lossless
  round-trips are bit-exact (max_abs_diff 0 over 28.8 M frames).
- **Real CLI front-end (startup + decode + encode + write, median of 3).**
  WAV -> FLAC: Blood 0.287 s vs ffmpeg 0.435 s vs soundfile 0.424 s. FLAC -> WAV
  f32: Blood 0.333 s vs ffmpeg 0.112 s vs soundfile 0.303 s.
- **End-to-end CLI with FLAC input (production CLI unchanged, 600 s mono,
  L40S, 30 s / 25% overlap, bf16).** Two WAV-input runs (70.35 s, 68.42 s wall;
  GPU-only 37.3 / 36.4 s) vs two FLAC-input runs (62.31 s ffmpeg FLAC, 60.25 s
  Blood FLAC; GPU-only 36.6 / 35.7 s). Median wall saved 8.10 s (11.7%), input
  bytes 57.6 MB -> 19.1/18.8 MB (67.1% less), e2e cost $0.2333/$0.2269 ->
  $0.2067/$0.1998 per audio-hour (median saved $0.0269/audio-h, ~11.5%);
  GPU-only time is unchanged within run-to-run noise (~±1.5 s). The documented
  baseline is 69.0 s wall / $0.2288 per audio-hour.
- **Run-to-run nondeterminism.** The production bf16 pipeline run twice on the
  same WAV input differs by 50.04 dB SI-SDR (worst 1 s frame 48.19 dB at
  28.5 s, LSD 0.0355 dB); WAV vs FLAC input differs by 50.05 dB SI-SDR (worst
  47.94 dB at 597.5 s, LSD 0.0366 dB) - FLAC input is equivalent to WAV input
  within the pipeline's own noise, and the 40 dB guardrail sits below it.
- **Worst-case eval finding.** eval-wideband-stereo passes the 40 dB gate
  overall (40.13 dB SI-SDR cand vs fp32) but its worst 1 s frame is 24.68 dB at
  1.00 s (LSD 0.44 dB); eval-speech-mono is 46.87 dB overall / 46.74 dB worst.
  Listening excerpts (prod/cand/ref, 24-bit WAV, NOTES.md, manifest) were
  exported for both clips and a bit-identical lossless front-end pair; they
  live in the Captain handoff artifacts, not in git.
- **API gaps (0.0.22, still present in 0.0.23).** `pkg/audio`'s `Buffer`,
  `WavClip`, `LufsStats` and `QaReport` fields are private with no sample
  accessors, so the prototype
  parses WAV itself, uses `pkg/flac` for FLAC, and gets QA by round-tripping a
  float WAV through `audio.decode_wav` + `audio.analyze_qa` + `QaReport.to_json()`.
  `pkg/audio`'s `fft_radix2_inplace` recomputes twiddles per frame; the
  prototype uses its own f64 FFT plan. `pkg/audio/dsp/speech` (VAD, pause,
  declick) was not prototyped.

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

## End-to-end pipeline efficiency (upload compression + streaming results)

- **Lossless local upload compression (`cli.py` `_upload_payload`).** PCM
  WAV/AIFF (16/24-bit, <= 8 channels) and video audio tracks are transcoded
  locally to FLAC before upload; already-compressed audio (flac/mp3/m4a/aac/
  ogg/opus/wma/wv/ape/alac), float/32-bit PCM, MP4-muxing inputs (which need
  the picture) and files under 1 MB are sent raw. Tags are preserved with
  `-map_metadata 0`; any ffprobe/ffmpeg failure falls back to the raw bytes.
  600 s mono 48 kHz WAV 57.6 MB -> 20.45 MB (2.82x, 0.47 s local encode);
  600 s stereo 115.2 MB -> 40.91 MB (2.82x, 0.86 s); decoded PCM md5 identical
  for both (`cc7f72c9...` mono, `ac235b87...` stereo).
- **Streaming the result during the GPU pass (`pipeline.py`
  `process_audio_stream`).** OLA regions are finalized as soon as no future
  window can touch them (`[finalized, next_window.start)`), divided by the
  shared window sum, peak-checked and fed to a streaming ffmpeg encoder
  (`_StreamEncoder`: `-f f32le -i pipe:0 -c:a flac|pcm_f32le`); a reader thread
  tails the growing output file and emits 2 MB chunks while the pass is still
  running. The client patches the final FLAC/WAV header (total samples, MD5,
  RIFF sizes) from the `done` event (`_patch_header`). An overshoot (> 1.0)
  aborts the encoder, finishes the pass, applies `_limit_peak` and re-encodes
  the whole file, emitting a `restart` event and chunks with a known total;
  mp3/m4a/mp4, resampling, dual mono and tagged sources fall back to the
  existing encoder and stream the finished file. `stream=False` defaults and
  the `_accepts_stream` probe keep older deployed apps and clients working;
  the streaming encoder uses a temp file for stderr (no pipe deadlock), aborts
  cleanly on cancel/errors, and cleans up its memmaps on Windows.
- **Batch `gpu_s` accounting.** Streaming's `done` event adds `gpu_pass_s`
  (the GPU-pass time, excluding the overlapped encode) alongside `gpu_s` (file
  wall time); batch summaries/manifests record `gpu_pass_s` and use it for
  `gpu_only_s` / `gpu_only_seconds` / `rtf_gpu`, `_calibrate` prefers the
  recorded `gpu_only_s`, and the single-file `--json` adds `gpu_pass_s`.
  Existing `--json` fields, the `[i/N]` progress format and the chunk/event
  protocol stay backward compatible.
- **Measured on current main `bc0351d1` (L40S SM89, ephemeral `modal run`,
  600 s 48 kHz, 30 s window / hop 15 s, bf16, FLAC).** Mono: production
  77.0 s wall (RTF 0.128), $0.0447 per 10-min file ($0.268/audio-hour);
  integrated 58.1 / 56.7 s (mean 57.4 s, RTF 0.096), $0.0337 / $0.0329 (mean
  $0.0333, $0.200/audio-hour) -> 19.6 s (25.5%) faster and 25.5% cheaper;
  GPU pass 38.5 / 38.7 s (`gpu_pass_s`). Stereo: production 119.6 s
  (RTF 0.199), $0.0694 ($0.416/audio-hour); integrated 99.0 / 99.7 s (mean
  99.3 s, RTF 0.166), $0.0575 / $0.0579 (mean $0.0577, $0.346/audio-hour) ->
  20.2 s (16.9%) faster and 16.9% cheaper; GPU pass 75.3 / 77.2 s.
- **Quality.** Same-container A/B on current main: byte-identical (mono
  53,620,718 bytes, SI-SDR 178.33 dB, max abs 0.0; stereo 107,209,971 bytes,
  SI-SDR 178.32 dB, max abs 0.0); per-window median 0.899 s (production) vs
  0.918 s (streaming) mono and 0.899 vs 0.910 s stereo, so the documented
  0.907 s/window and GPU-only RTF 0.062 are unchanged within noise. Separate
  containers: CLI outputs vs production SI-SDR 48.15-48.58 dB / max abs
  0.0050-0.0056, the same as production run-to-run (48.29-48.38 dB / 0.0050);
  the 8-clip held-out suite (REUS-71) is objective parity `pass` (listening
  sign-off pending).
- **Tests.** New coverage in `tests/test_streaming.py` (byte-identity across
  mono/stereo/overshoot/single-window/WAV/crop/silence/fallbacks, chunks
  arriving during the pass, cancel, encoder errors), `tests/test_upload_payload.py`
  (lossless md5 for 16/24-bit WAV and AIFF, video extraction, MP4 raw,
  float/32-bit raw, >8 channels, compressed raw, tags, threshold, ffprobe/
  ffmpeg fallbacks, `_accepts_stream`, `_patch_header`, `_consume_stream`
  restart/done/header), `tests/test_modal_app.py` (`run_stream(stream=True)`,
  `_batch_events(stream=True)`, `run_batch(stream=True)` protocol and real
  pipeline parity), `tests/test_batch.py` (serial/parallel/retry streaming
  protocol, `gpu_pass_s` accounting, single-file `--json`) and
  `tests/test_cli_helpers.py` (`_calibrate` prefers `gpu_only_s`). Full suite:
  916 passed, 28 skipped.

## Context-padded overlap-save windowing (REUS-74)

- **Default windowing (`reuse_core/chunking.py`, `pipeline.py`).** The default
  (`hop <= 0`) is now context-padded overlap-save (`ctx_c2_full`): a 30 s
  window is fed to the model but only its central 26 s is kept (2 s of context
  each side is discarded), adjacent kept regions are blended over a 4 s
  raised-cosine crossfade, and the first/last chunks are full-length 30 s
  windows (`full_edges`). A file that fits in one window is a single flat pass
  (identical to before). `context_seconds(window) = min(2 s, window / 4)` keeps
  the hop at least half the window for short windows; `plan_context_windows`
  and `run_context_ola` share the RMS-envelope silence skip, start-pad logic
  (`_start_pad_context`) and bounded-memory window sum. An explicit `--hop`
  selects the legacy Hann overlap-add (`plan_windows` / `run_ola_engine`), so
  `--window 30 --hop 15` and `--hop 22.5` keep working; `--preset quality`
  pins 24 s context-padded windows. `process_audio_stream` (REUS-73) uses the
  same planner and per-window weights, so streaming output stays byte-identical
  to `process_audio` in context mode; its non-streaming fallback passes the
  original `window`/`hop` so context mode survives the fallback.
- **Cost model (`batch_cost.py`).** `window_hop` returns `(W, W - 2C)` for the
  context default; `overlap_factor` prices it at 0.577 of the 50 % table
  (30/26/2). `RTF_48K` constants are unchanged (pre-kernel, conservative).
- **Measured on current main `510931a1` (L40S SM89, ephemeral `modal run`,
  600 s 48 kHz WAV, bf16, FLAC).** Mono context default (`--sr 48000`, no
  `--hop`): 48.1 / 41.2 s wall (mean 44.6 s, RTF 0.074), $0.0231 / $0.0234
  (mean $0.0232, $0.140/audio-hour), GPU pass 23.2 / 23.6 s (`gpu_pass_s`;
  GPU-only RTF 0.039); explicit `--hop 15` on the same branch: 57.3 / 55.0 s
  (mean 56.1 s, RTF 0.094), $0.0317 / $0.0308 (mean $0.0312, $0.188/audio-hour),
  GPU pass 37.9 / 36.2 s (GPU-only RTF 0.062) -> context is 11.5 s (20.5%)
  faster and 25.6% cheaper. Stereo context default (`--sr 48000`): 66.8 /
  76.8 s (mean 71.8 s, RTF 0.120), $0.0358 / $0.0419 (mean $0.0388,
  $0.233/audio-hour), GPU pass 44.2 / 46.7 s (GPU-only RTF 0.076) vs REUS-73's
  Hann 30/15 mean 99.3 s / $0.0577 (27.5 s / 27.7% faster, 32.8% cheaper).
  Stereo auto-rate (`--amp bf16`, no `--sr`): the band-limited benchmark picks
  32 kHz; server pass 38.5 / 38.8 s (`gpu_s`), wall 96.8 / 91.4 s (mean
  94.1 s, RTF 0.157), $0.0531 / $0.0501 (mean $0.0516, $0.310/audio-hour) -
  the 32 kHz -> 48 kHz resampled output could not stream during the pass
  (`can_stream` required `out_rate == sr`), so the 83.6 MB FLAC transferred
  after it. Fixed in the follow-up: `_StreamEncoder` now resamples with the
  same `aresample`/`atrim`/`apad` chain as `process_audio` (byte-identical in
  tests for down/up-sampling, context mode and overshoot restart), so
  auto-rate output streams during the pass; end-to-end re-measurement pending
  Modal credits.
- **Integrated GPU pass (`process_audio` with a timed enhancer, L40S SM89).**
  Mono Hann 30/15: 41 windows / 1200 s input, 35.9 / 35.9 s enhancer time,
  wall 37.5 / 37.4 s, peak 8.6 GB. Mono context: 24 windows / 720 s input,
  21.5 / 20.5 s enhancer time, wall 23.4 / 22.5 s, peak 6.8 GB. Stereo context
  (48 kHz): 48 windows / 1440 s input, 43.1 / 43.1 s enhancer time, wall
  47.4 / 47.4 s, peak 6.8 GB.
- **Quality.** Real-recording suite (20 clips, 157.9 s, all <= 8 s so both
  configs take the single-window flat pass; `scripts/eval_quality.py --suite
  real --run --compare-production --production-config "48 kHz bf16 hann"`):
  gate PASS, worst-clip SI-SDR 42.45 dB vs the fp32 reference
  (`reverb-librispeech-large`), worst LSD 0.26 (`noisy-real-car`); candidate
  vs production worst-clip SI-SDR 59.22 dB, worst LSD 0.04 (same output up to
  GPU nondeterminism). 9-condition clean-ground-truth suite (60 s clips,
  REUS-66 clips): SI-SDR vs clean mean delta -0.086 dB, worst delta -0.575 dB
  on `clipped` (9.820 -> 9.245 dB; within the +/-0.6 dB envelope REUS-66
  documented for this candidate, 0.075 dB beyond the harness's 0.5 dB default
  tolerance); PESQ worst delta -0.007 (reverb), STOI worst delta -0.0016
  (noisy), LSD worst delta -0.118 (better), hf_db worst delta -0.268 (noisy),
  SNR worst delta -0.184 (clipped); all other conditions within +/-0.21 dB
  SI-SDR. 162.9 s concatenated real-recording file (20 clips, 48 kHz,
  multi-window blending): candidate vs production SI-SDR 14.13 dB, LSD
  6.30 dB, STOI 0.9947, hf_db -1.23 dB, max abs 0.485; the model is not
  shift-equivariant, so different chunk boundaries give different waveforms
  even when both are close to clean.
- **Follow-up: same-container clipped delta and real_long peak.** Re-ran
  production and candidate in the same container/process (L40S SM89,
  on pre-REUS-75 main `510931a1` with the then-default
  `cudnn.benchmark=True`, two repeats each, all 9 clips +
  real_long): repeats are bit-identical and the clipped SI-SDR delta persists
  at -0.575 dB (PESQ 0.000, STOI -0.0009, LSD -2.443 better, SNR -0.186), so
  it is a deterministic windowing difference (production's 15 s half-windows
  at the edges vs the candidate's full-length 30 s edge windows), not
  cross-container noise; the `cudnn.benchmark=False` variant (now the
  production default since REUS-75) is pending Modal credits (workspace spend
  limit). The context weight sum is exactly 1.0
  (min 0.99999997, max 1.00000003) on every clip, and the candidate's
  pre-limit RMS is +0.03 to +0.13 dB vs production on the 9 clips (+0.54 dB
  on real_long), so blending adds no gain. On real_long both configs peak at
  84.4258 s inside the `clipped-librispeech-heavy` clip (context window 3's
  kept region [78, 104] s, not a crossfade): candidate 1.574 vs production
  1.356, so `_limit_peak` scales the candidate more (gain 0.635 vs 0.737) and
  the final file is ~0.76 dB quieter (RMS 0.0813 vs 0.0886); the higher peak
  is a legitimate signal difference from different window context, not a
  normalization bug.
- **Tests.** New coverage in `tests/test_reuse_core.py` (context planner
  contiguity/full edges/single/short/validation/silence skip, weight sum,
  identity/doubler, progress, strided stereo view, temp prefix),
  `tests/test_pipeline.py` (default hop context chunks, short-file flat pass,
  true stereo, 8 kHz auto window, silence skip, peak guard, progress events,
  start pad, crop + dual mono), `tests/test_streaming.py` (context byte
  identity mono/stereo/overshoot/fallback/single-window/silence, resampled
  streaming down/up-sampling in Hann and context modes, WAV, overshoot
  restart) and `tests/test_estimate.py` (pinned default overlap 30/26/2,
  context pass count, explicit hop pricing). Full suite: 970 passed, 34
  skipped.

## Fused post-scan Mamba kernel (REUS-76)

- **Kernel (`experiments/kernel_speedup/fused_ln.cu`, shipped in
  `reuse_fused_ln.so` as `mamba_post`).** One kernel per Mamba block replaces
  `out_proj` of both branches (WMMA bf16, fp32 accumulate, 64×64 tiles), the
  branch residual adds + flip + concat, `output_proj` (WMMA), LayerNorm +
  residual and the layout transpose/pad/flip. Block tile: one scan batch row
  `j` x a 64-step sequence tile; 256 threads, 128 regs, 0 spills, 44032 B
  smem; handles plain mode (last block) and zero-padding rows `jp` in
  `[J, Lp_next)`. Rounding matches stock autocast `F.linear` per layout:
  `out_proj`'s strided transposed input double-rounds the bias (bf16 GEMM
  result rounded to bf16, then the bf16 bias added in fp32 opmath and rounded
  again), `output_proj`'s contiguous input fuses the bf16 bias into the fp32
  epilogue (single rounding); `out_proj` bias None is supported. The old glue
  was 7.12 ms/block = 213 ms per 30 s window (out_proj 2.62 + branch_add_cat
  1.55 + output_proj 0.87 + norm_residual 2.08); `mamba_post` measures 2.05
  ms/call = 120.7 ms/window (2 calls per block: time + freq).
- **Python path (`reuse_core/fused_ln.py`, `reuse_core/pytorch_model.py`).**
  `TorchFusedLN.mamba_post` is the pure-torch reference (same interface and
  rounding); `CudaFusedLN.mamba_post` caches bf16 weights, passes fp32 norm
  weights and an empty tensor for a None bias, and maps empty outputs to
  None. `MambaBlock._mamba_scan` returns the raw scan output (shared by
  `_mamba_fused` and the new `_mamba_scan_pair`); `TFMambaBlock.forward_fused`
  takes the `mamba_post` path when `has_mamba_post`/`use_mamba_post`, `c ==
  64` and fp32 residual, and falls back to the previous `norm_residual` +
  `forward_fused` path (`_freq_tail`) when the scan pair is unavailable.
  `REUSE_MAMBA_POST=0` disables only `mamba_post`; all existing gates
  (`REUSE_FUSED_SCAN`, `REUSE_MAMBA_PRE`, `REUSE_FUSED_LN_SO`, `REUSE_SCAN_SO`,
  `REUSE_FUSED_CONV_SO`) are preserved.
- **Kernel checks (L40S SM89).** y_bf16 vs stock: 765 / 49M diffs (0.0016%,
  max abs 0.015625 = 1 ulp, mean abs 1.8e-8); y_fp32 max abs 9.5e-7 (fp32
  accumulation order only); small case bit-identical; all shapes (time
  1501×481, freq 481×1501, plain, small) pass. Backward compatibility: the new
  `.so` with `REUSE_MAMBA_POST=0` is bit-identical to the previous `.so`
  (SI-SDR 165.28 dB, max abs 0.0).
- **Performance (L40S SM89, shipped config).** 30 s / 48 kHz probe
  (`speech30.wav`): same-container interleaved A/B 0.8863 -> 0.8284 s
  (1.070x); fresh-process A/B (2 runs each) base mean 0.8891 s (0.8874 /
  0.8909) vs candidate mean 0.8286 s (0.8229 / 0.8344) = 1.073x (-60.5 ms); a
  second fresh-process profile run 0.886 -> 0.8141 s (-72 ms, 1.088x). Part of
  the ~90 ms glue saving is eaten by `mamba_pre` address sensitivity: the
  candidate holds 4 live ~378 MB buffers vs 3, and `mamba_pre` is ~+21 ms
  slower (302 -> 323 ms/window). 600 s e2e (real CLI, default context-padded,
  `--sr 48000 --amp bf16 --out-ext flac`, 2 runs each, main `83ad7e63` vs
  candidate): mono GPU pass 23.4 / 23.4 s -> 22.9 / 21.9 s (mean 23.4 -> 22.4,
  -1.0 s, -4.3%; `gpu_only` 22.65 -> 21.65 s); stereo GPU pass 45.7 / 46.6 s
  -> 43.4 / 43.1 s (mean 46.15 -> 43.25, -2.9 s, -6.3%; `gpu_only` 44.85 ->
  41.95 s), stereo wall 70.3 -> 64.05 s mean and cost $0.0378 -> $0.0344
  (-9.0%); mono wall is startup-dominated (44.5 / 52.2 s base vs 42.4 / 88.2 s
  candidate, one container-startup outlier). 9-condition suite isolated GPU
  31.50 -> 28.90 s (1.09x), GPU-only RTF 0.0583 -> 0.0535, s per 30 s window
  1.750 -> 1.606 s.
- **Quality (bit-identical to production).** Real-recording suite (20 clips,
  `scripts/eval_quality.py --suite real --run`): gate PASS, worst-clip SI-SDR
  42.69 dB vs the fp32 reference (`reverb-librispeech-large`), worst LSD 0.26
  (`noisy-real-car`), mean 44.3 dB; production on main `83ad7e63` gives the
  same 42.69 / 0.26, and candidate vs production max abs diff is 0.0 on all 20
  clips (fp32 reference outputs identical too). 9-condition clean-GT suite
  (`scripts/eval_compare.py --run --control`, 60 s clips): candidate vs
  production max abs 0.000 on all 9 clips, all metric deltas 0.000 (SI-SDR
  ~160 dB), measured container noise floor 0.0000; objective parity vs
  production passes (the harness overall verdict is `fail` only because the
  40 dB SI-SDR floor vs fp32 is not met by production itself on this suite -
  worst 14.21 dB on `reverb` - and listening sign-off is pending). 600 s
  mono/stereo CLI outputs byte-identical (FLAC md5 equal, max abs 0.0).
- **Tests.** New coverage in `tests/test_reuse_core.py`:
  `test_fused_mamba_post_matches_stock_ops` (TorchFusedLN reference vs the
  stock out_proj/branch_add_cat/output_proj/norm_residual composition, bias
  and None-bias, transposed + plain, padding rows zero),
  `test_cuda_fused_ln_mamba_post_wrapper_and_flags` (has/use flags,
  `REUSE_MAMBA_POST=0`, bf16 weight cache, None bias -> empty, fp32 norm
  weights, empty outputs -> None),
  `test_tfmamba_block_forward_fused_mamba_post_path` (time + freq calls,
  shapes, plain last-block call) and
  `test_tfmamba_block_forward_fused_mamba_post_fallback` (scan pair
  unavailable and `use_mamba_post=False` fall back to the previous path).
  Local suite (no torch): 975 passed, 38 skipped; on the GPU image all 48
  torch tests in `tests/test_reuse_core.py` pass (the only failure is the
  repo-file `test_pyproject_ships_reuse_core`, which needs `pyproject.toml`
  not copied into the image). `scripts/check_docs.py`: 17 checks pass.

## Balanced context edges (REUS-78)

- **Problem.** The REUS-74 context-padded default (2 s context, 4 s crossfade,
  26 s hop) had a -0.575 dB SI-SDR delta vs production (`48 kHz bf16 hann`) on
  the `clipped` condition of the 9-condition 60 s suite (9.823 -> 9.247 dB),
  0.075 dB beyond the harness's 0.5 dB tolerance. Same-container A/B on
  `60b5384a` with `cudnn.benchmark=False` (two repeats, bit-identical sha256)
  reproduces it: -0.577 dB (PESQ +0.0005, STOI -0.0010, LSD -2.475, SNR
  -0.174); suite mean delta -0.082 dB, worst -0.577 (clipped); PESQ worst
  -0.0067 (reverb), STOI worst -0.0017 (noisy/sr16k). Not bf16: fp32 shows the
  same delta (`cand_c2_fp32 - prod_fp32` = -0.568 dB on clipped; clean -0.209).
- **Cause.** Window placement, not precision. Per-region SI-SDR on clipped:
  the delta is in the middle [26, 52] (-1.28 dB), edges fine ([0, 26] -0.05,
  [52, 60] +0.11). The individual window [24, 54] is intrinsically bad on
  clipped (kept [26, 52] 8.706 dB vs [15, 45] [26, 45] 9.797 and [30, 60]
  [30, 52] 10.145); production blends [15, 45] / [30, 60], the 2 s-context
  default used a single [24, 54].
- **Fix (`reuse_core/chunking.py`, `batch_cost.py`).** `DEFAULT_CONTEXT_S =
  4.0`, `DEFAULT_CROSSFADE_S = 2 * context` (8 s), hop 22 s (1.364 passes,
  0.682 of the 50 % table). `plan_context_windows` now balances the edge
  keeps: the file is covered by the minimum number of full-length 30 s
  windows and the extra coverage beyond the middle 22 s keeps is split evenly
  between the first and last windows, so the window grid is centered on the
  file (the first and last kept regions are equal) instead of the first window
  keeping a full 26 s and the last only the remainder. `full_edges=
  False` keeps the old uniform grid; an explicit `--hop` still selects Hann
  overlap-add; `--preset quality` pins 24 s context windows (4 s context,
  16 s hop). `batch_cost.context_seconds(window)` returns `min(4.0,
  window / 4.0)`.
- **Variant sweep (9-condition 60 s suite, L40S SM89, same container,
  `cudnn.benchmark=False`, deltas vs production `48 kHz bf16 hann`).**
  - balanced C=2 / F=4 (23 windows / 600 s, -4.2 %): clipped +0.048, reverb
    +1.045, clean -0.043, worst SI-SDR -0.043; LSD reverb +0.641, wideband
    +0.358 (fails the 0.1 tolerance).
  - bal_c2.5 (24 windows, cost-neutral): clipped +0.052, reverb +0.943, worst
    -0.039; LSD wideband +0.253 (fails).
  - bal_c3 (25 windows, +4.2 %): clipped +0.054, reverb +0.858, worst -0.036;
    LSD wideband +0.168 (fails by 0.068).
  - bal_c3.5 (26 windows, +8.3 %): clipped +0.056, reverb +0.785, worst
    -0.035; LSD wideband +0.175 (fails).
  - bal_c4 (27 windows / 600 s, +12.5 % GPU pass vs the 2 s default, -34 % vs
    old Hann 41 windows): all tolerances pass - SI-SDR worst -0.034 (clean),
    clipped +0.056, reverb +0.722; LSD worst +0.068 (codec), reverb -0.062,
    wideband -0.018, sr16k -0.330; PESQ worst -0.0077 (reverb); STOI worst
    -0.0018 (clipped); HF worst -0.385 (clipped); SNR worst +0.022 (better).
    Chosen.
  - c5 (C=5 / F=10, 30 windows, +25 %): passes all (LSD worst +0.091) but
    costlier and worse LSD than c4.
  - k0 shifts (k0=24/27/28) and max_edges: reverb SI-SDR -0.511 / -1.455 /
    -2.146, LSD reverb +1.166, sr16k +1.847 (bad). c1: reverb -1.697.
    Non-balanced c2.5 / c3: worse.
- **Final validation (production code on the branch).** 9-condition 60 s suite
  vs production (`48 kHz bf16 hann`, same container, `cudnn.benchmark=False`):
  SI-SDR mean +0.075 dB, worst -0.034 (`clean`), `clipped` +0.056 (9.823 ->
  9.879), `reverb` +0.722; PESQ worst -0.0077 (`reverb`), STOI worst -0.0018
  (`clipped`), LSD worst +0.068 (`codec`), hf_db worst -0.385 (`clipped`), SNR
  worst +0.022 (`reverb`). All eval_compare metric tolerances pass (SI-SDR
  0.5, LSD 0.1, STOI 0.005, PESQ 0.05, HF 0.5, SNR 0.5). Real-recording suite
  (20 clips, 157.9 s; `scripts/eval_quality.py --suite real --run
  --compare-production --production-config "48 kHz bf16 hann"`): gate PASS,
  worst-clip SI-SDR 42.69 dB vs the fp32 reference (`reverb-librispeech-large`),
  worst LSD 0.26 (`noisy-real-car`); candidate vs production worst-clip SI-SDR
  137.96 dB, worst LSD 0.00 (single-window flat pass, identical up to GPU
  nondeterminism). 162.9 s real_long (multi-window): candidate vs production
  SI-SDR 11.56 dB, LSD 4.67 dB, STOI 0.9884, hf_db -2.72 dB, max abs 0.317;
  final RMS 0.0726 vs 0.0882 (-1.69 dB, both peak-limited to 0.999; the model
  is not shift-equivariant and the clipped segment's peak drives the limiter
  gain). 8 windows vs 12 for Hann 30/15 (7.80 s vs 10.44 s enhancer wall).
- **Cost.** 600 s mono 48 kHz CLI (`--sr 48000 --amp bf16 --mono`, two runs):
  43.7 / 42.8 s wall (mean 43.3 s, RTF 0.072), $0.0243 / $0.0241 (mean
  $0.0242, $0.145/audio-hour), GPU pass 25.2 / 25.0 s (`gpu_only_seconds`,
  GPU-only RTF 0.042), container 41.8 / 41.6 s; vs the REUS-74 2 s-context
  default 44.6 s / $0.0232 / GPU pass 23.4 s (+1.7 s / +7 % GPU pass, +$0.001
  / +4 % end-to-end) and vs Hann 30/15 41 windows (-34 % GPU pass). Auto-rate
  CLI end-to-end (pending check b, measured with the REUS-74 2 s-context
  default on `60b5384a`): 600 s mono 36.82 / 37.09 s (mean 36.96 s; gpu_pass
  17.8 s, container 35.8 s, $0.0208); 600 s stereo 66.06 s (gpu_pass 36.0 s,
  container 61.2 s, $0.0355) vs 94.1 s / $0.0516 before the resampled-streaming
  fix (-29.8 % wall, -31.2 % cost); outputs 600.0 s 48 kHz mono/stereo FLAC,
  manifest has `gpu_pass_s`.
- **Tests.** Updated pinned expectations in `tests/test_reuse_core.py`
  (`context_seconds` 4.0, balanced-edge keeps (0, 17), (17, 43), (43, 60),
  middle chunk [15, 45], silence-skip comment), `tests/test_pipeline.py`
  (3 chunks / 6 calls / 6 windows_total / 2 chunks), `tests/test_streaming.py`
  (windows_total 3), `tests/test_estimate.py` (`context_seconds` 4.0,
  `window_hop` (30, 22) / (24, 16), 30/22/2 factors). Full suite: 975 passed,
  34 skipped.

## Non-GPU wall overhead (REUS-77)

Cut the non-GPU wall time of the production pipeline without changing the
output. Ephemeral `modal run` apps cannot use memory snapshots (Modal logs
"Memory snapshots are disabled for ephemeral apps"), so the cold start is
imports + model init + CUDA warmup, not a snapshot restore.

- **Container load.** `server_cuda._import_mamba()` imports
  `mamba_ssm.modules.mamba_simple.Mamba` through a stub package with the real
  `__path__`, skipping `mamba_ssm/__init__.py` (which pulls in transformers,
  307 modules, ~0.6 s) and falling back to the normal import on any
  unexpected layout. The fused Mamba blocks are built on the meta device and
  `load_state_dict(..., assign=True)` assigns the checkpoint weights directly
  instead of random-initializing them (~1 s). Cold load in the probe:
  4.45/3.48 s → 3.14/3.14 s; patched scan + fused_ln + fused_conv still load.
- **Streaming pass.** `reuse_core.chunking.context_weights_unity()` detects
  context plans whose weights sum to exactly 1.0 in float32 (contiguous kept
  regions covering the file, F <= each non-final hop; adjacent raised-cosine
  ramps r and 1-r sum to 1.0 exactly). `process_audio_stream` then skips the
  wsum temp file, the per-window wsum accumulation, the division and the
  zero-fill, and finalize passes the output memmap straight to the encoder
  (no write-back). `_StreamEncoder` feeds ffmpeg from a writer thread with a
  bounded queue (maxsize 8) so the GPU pass never blocks on the pipe (write
  blocking 0.66 s mono / 1.29 s stereo → 0.001 s); `abort()` terminates
  ffmpeg before closing stdin so a blocked writer cannot deadlock.
  `decode_to_raw` writes the raw PCM file directly from ffmpeg when no
  channel mixdown is needed and computes the envelope from the memmap with
  the same frame-wise accumulation (bit-identical; the pipe path stays for
  mono mixdown of multichannel input). The Hann path is unchanged.
- **Client.** The local WAV→FLAC upload transcode (`_upload_payload`, 0.46 s
  mono / 0.82 s stereo) runs in a daemon thread while `app.run()` sets up the
  app (~3.2 s), for single-file runs and the first group of a serial batch;
  unreadable inputs are still reported before any job is submitted.
- **Same-container A/B (L40S SM89, old vs new in one container):** mono
  22.97 → 22.32 s (non-enhancer 1.73 → 0.90 s; enhancer calls 21.24 → 21.41 s,
  noise), stereo 46.54 → 45.44 s (non-enhancer 3.18 → 1.62 s; enhancer
  43.36 → 43.82 s, noise); outputs byte-identical (mono sha256 `c7f0627f…`,
  stereo `28b08e43…`, max abs diff 0.0).
- **End-to-end (real CLI, batch mode, 4 interleaved runs each on main
  `60b5384a` vs the REUS-77 commit `526d8356`, measured before REUS-78 changed
the default context to 4 s):** mono 44.63 → 44.31 s mean (median 45.72 →
  44.35 s; $0.0239 → $0.0242), stereo 70.13 → 66.19 s mean (median 69.81 →
  66.00 s; $0.0380 → $0.0364); combined mean 57.38 → 55.25 s (-2.1 s,
  -3.7%). Modal's upload + scheduling + boot varies by ±5-8 s per run (mono
  pre-server 16.5-27.7 s), which swamps the ~1-3 s saving in a single run;
  the server-side elapsed time is consistently lower: mono 23.25 → 22.23 s
  (-1.0 s), stereo 46.52 → 44.08 s (-2.4 s), with non-overlapping ranges. The
  candidate's CLI outputs are byte-identical to the old pipeline's (sha256
  above).
- **Not changed:** `app.run()` (~3.2 s; a minimal app is ~2.5 s, splitting the
  app judged too risky), FLAC compression level, CUDA-init overlap,
  decode/GPU overlap.
- **Tests.** New coverage in `tests/test_reuse_core.py`
  (`context_weights_unity` accepts plans and rejects gaps),
  `tests/test_pipeline.py` (`decode_to_raw` matches the pipe reference for
  1/1, 2/2, 2/1), `tests/test_streaming.py` (context streaming skips the
  wsum temp file), `tests/test_kernel_patch.py` (`_import_mamba` stub +
  fallback, meta/assign, pure-torch assign False) and
  `tests/test_deployed.py` (single-file upload error reported without a
  job). Full suite: 983 passed, 34 skipped.

## Cost estimate recalibration, no-store console HTML and large-file preview

- **Problem.** The console quoted "2.2 min · $0.07" for a 600 s mono 48 kHz WAV
  while production measured 43.3 s / $0.0242, and the CLI dry run used
  pre-kernel stereo 50 %-overlap rates (`RTF_48K` 0.31 / 0.22 / 0.16 / 0.105).
  A 14-minute compressed file also showed "preview skipped (large file)" and
  an estimate from the compressed-size guess (2586 s instead of 847.5 s).
- **Console estimate (`web/index.html`).** `GPU_RTF` L40S 0.115 -> 0.0375
  (H100 0.036), `AUTO_COVERAGE` 2.0 -> 30/22 and `BASE_COVERAGE` 30/22.5 ->
  30/22, so the default context-padded windowing is the baseline. The formula
  now reproduces the measured production numbers: 600 s mono 43.25 s / $0.0239
  (measured 43.3 s / $0.0242), 600 s stereo 63.5 s / $0.0351 (measured
  64.05 s / $0.0344), 20 s mono 19.3 s / $0.0107, explicit `--hop 15` mono
  54.8 s / $0.0303 (measured 56.1 s / $0.0312). `sr=0` still prices at 48 kHz
  (never understate).
- **CLI cost model (`batch_cost.py`, `skills/reuse-batch/scripts/audit.py`).**
  The `RTF_48K` table (L40S SM89, bf16, 50 % overlap, stereo) was calibrated
  from the measured production runs: 600 s stereo GPU pass 45.5 s at the
  default 30/22 windowing = 0.076 GPU-only RTF (0.682 of the 50 % table ->
  0.11); 600 s mono GPU pass 25.1 s = 0.042 GPU-only, matching
  `MONO_FACTOR = 0.5`. (Recalibrated on Dec 27 to
  `RTF_48K = {48000: 0.096, 32000: 0.070, 24000: 0.051, 16000: 0.033}` after
  the #96/#100 kernels; see the pre-demo refresh entry below.) Dry-run estimates: 600 s mono
  41.2 s / $0.0239 (measured 43.3 s / $0.0242), 600 s stereo 63.7 s / $0.0370
  (measured 64.05 s / $0.0344), explicit `--hop 15` mono 51.7 s / $0.0300
  (measured 56.1 s / $0.0312) - all within 10 %.
- **Stale HTML (`web/dev_server.py`).** `/` and `/index.html` (and `/media/`
  static files) now send `Cache-Control: no-store`, so a reload always gets
  the latest console after a restart.
- **Large compressed preview (`web/index.html`).** `decodeAudio` probes the
  duration via the audio element's metadata and decodes compressed files in an
  `AudioContext` created at the highest standard rate <= 48 kHz that keeps
  `duration * channels * 4 * rate <= DECODE_CAP` (min 8 kHz; retries lower if
  the actual channel count needs it). A 14-minute stereo file decodes at
  12 kHz (81 MB) instead of failing the 96 MB cap, so the waveform and
  spectrogram render; `specImage` returns the decoded rate and the spectrogram
  frequency axis uses that Nyquist. The estimate also recomputes when metadata
  loads (`probeDuration` in `pick`, `loadedmetadata` in `renderMonitor`), so
  `jobSecs()` uses the real duration instead of `file.size / BYTES_PER_SEC`.
- **Tests.** Updated pinned constants in `tests/test_estimate.py`,
  `tests/test_cli_helpers.py` (calibrate) and `tests/test_docs_guard.py`;
  added measured 600 s mono/stereo/hop-15 dry-run checks, a node test that
  evaluates the console's real `estimateFor` constants, a `Cache-Control:
  no-store` test in `tests/test_dev_server.py`, and an e2e large-compressed-
  file preview/estimate test in `tests/test_console_e2e.py`. Docs updated
  (README, both skills, `docs/performance.md`, this log); `check_docs.py` 17
  checks pass. No Modal GPU spend.

## Full-range spectrogram for long files and stereo lane labels

- **Spectrogram full-rate pass (`web/index.html`).** The reduced-rate waveform
  preview from PR #72 also shrank the spectrogram axis (12 kHz decode -> 6 kHz
  Nyquist; 16 kHz -> 8 kHz). `decodeSamples` now calls `decodeAudio` in a
  separate pass with `SPEC_DECODE_CAP = 384 MB`: a 14-min stereo 48 kHz input
  (325 MB PCM) and a 10-min stereo enhanced output (236 MB) both decode at
  48 kHz for the spectrogram, so both axes span 0-24 kHz with the 4k/8k/12k/
  16k/20k labels; the PCM is dropped once the image is built. The waveform
  still decodes at the 96 MB cap (12 kHz for the 14-min input, 16 kHz for the
  10-min output) and the axis still uses the spectrogram's actual decoded
  rate; files above 384 MB fall back to the reduced rate.
- **Stereo lanes.** Two waveform lanes are the left and right channels; the
  scope now draws small `L` / `R` badges on each lane, sets
  `data-lanes="L,R"`, and says `stereo (left / right channels)` in the canvas
  aria-label. The INPUT / ENHANCED A/B toggle is unchanged.
- **Tests.** New e2e test generates an 847.5 s stereo MP3 and a 616 s stereo
  MP3, checks the waveform lanes/labels, the full 4k-20k spectrogram labels
  for both, and the unchanged estimate (83 s / $0.05); it fails on the pre-fix
  console. No Modal GPU spend.

## Native m4a YouTube downloads

- **Problem.** yt-dlp audio downloads ran `-x --audio-format wav`, decoding every
  video to 48 kHz 16-bit WAV: a 10-minute video is ~115 MB instead of ~10 MB
  m4a, so a 100+ video playlist meant 11+ GB in ingest (eviction dropped
  finished downloads) and 10x larger browser uploads.
- **Fix.** Audio downloads keep YouTube's native stream:
  `-f bestaudio[ext=m4a]/bestaudio/best` with no `-x`/`--audio-format`, so
  yt-dlp writes the m4a (or webm) it downloaded byte-for-byte; the Blood
  backend already returned m4a. The CLI's extension fallback and dry-run
  placeholders use `.m4a` too. Ingest, ffprobe and the enhancer accept the m4a
  as-is (ffmpeg decodes it for the GPU pass).
- **Tests.** Updated the yt-dlp argv/extension assertions in
  `tests/test_youtube.py`, `tests/test_dev_server.py` and
  `tests/test_cli_helpers.py`; the lifecycle test checks the ingest reports
  `ext: "m4a"` and serves `audio/mp4`. No Modal GPU spend.

## Eval harness and metrics bug sweep

- **PESQ DC removal (`scripts/pesq_pure.py`).** `_dc_block` subtracted the
  5-sample mean over the active interior divided by the whole padded length
  (`Nsamples` = signal + 2 x SEARCHBUFFER x downsample) instead of the
  interior length (`Nsamples - 2 * ofs`), leaving ~37 % of a DC offset in the
  signal before filtering and alignment. It now divides by the interior
  length, matching the ITU P.862 reference.
- **STOI on short signals (`scripts/eval_metrics.py`).** Signals shorter than
  one 256-sample frame (e.g. < 26 ms at 16 kHz, < 410 samples at 16 kHz after
  resampling to 10 kHz) raised `numpy.exceptions.AxisError` inside
  `_remove_silent_frames`, so `stoi` and `score_pair` reported a spurious
  error for the same inputs that already use the `1e-5` short-signal sentinel.
  Empty frame sets now return that sentinel consistently.
- **Metrics CLI directory mode (`scripts/eval_metrics.py`).** `--cand-dir` /
  `--ref-dir` matched every regular file by stem (so a shared `manifest.json`
  or `.DS_Store` was fed to ffprobe) and let scoring errors (e.g. sample-rate
  mismatch) escape as tracebacks. Matching is now limited to audio
  extensions, and per-pair failures print `error: ...` and exit 2 like the
  single-file mode.
- **Listening notes parsing (`scripts/eval_compare.py`).** A valid JSON notes
  file that was not an object (`[]`, `"x"`, `42`) crashed
  `read_listening_notes` with `AttributeError`; it now returns `pending` with
  a reason instead of raising during the comparison pipeline.
- **Fetch failures in `eval_quality.py`.** `--run --suite real --fetch` let
  `RuntimeError` from `fetch_eval_suite` (e.g. a failed download) escape as a
  traceback; `main` now catches it and exits 2.
- **Real-suite manifest validation (`scripts/eval_suite.py`).** Non-finite
  `snr_db` / `start_s` / `duration_s` values and negative or non-finite
  `noise_offset_s` passed validation (NaN comparisons are false) and failed
  later in fetching. `validate_transform` now rejects non-finite numbers and
  validates `noise_offset_s`.
- **Tests.** Added regression tests (all fail on the pre-fix scripts) in
  `tests/test_pesq_pure.py`, `tests/test_eval_metrics.py`,
  `tests/test_eval_compare.py`, `tests/test_eval_quality.py` and
  `tests/test_eval_suite.py`. `python scripts/check_docs.py` (17 checks) and
  `python scripts/check_attribution.py` pass; no Modal spend.

## Console e2e flake hardening

- **Problem.** The Windows CI runner failed intermittently on console e2e tests
  under CPU load. The failures were test-side races, not console bugs:
  - `test_youtube_paste_box_enter_quality_buttons_and_single_video_queues`
    clicked `#ytToggle` blindly after a download. Loading the downloaded file
    calls `ytOpen(false)` to tuck the panel away asynchronously, so the click
    could close an already open panel and the wait for `open === 'true'` timed
    out.
  - `test_scope_empty_state_waveform_lanes_and_spectrogram_are_not_clipped`
    sampled layout rects on a single frame and read canvas pixels right after
    `#scope.has` (which is set before the preview decode draws the waveform),
    and allowed only 10 s for the reloaded queue/blob to restore.
  - `test_failed_youtube_download_retries_from_queue`,
    `test_batch_history_runs_reopen_results_and_zip_all` and
    `test_batch_finish_drops_evicted_run_blobs` used 10-15 s waits, read
    IndexedDB while the batch's final blob writes/deletes were still queued in
    transactions, and clicked `#downloadAll` without waiting for its
    `aria-disabled` flag.
  - `test_pause_resume_batch_path` polled from Python for the single 1-done
    window; under load the poll could skip from 0 to 2 done. It now clicks
    pause from an in-page `MutationObserver` when the first row finishes.
- **Fix (tests only; `web/index.html` unchanged).** `wait_for` and the page
  load/ready waits default to 30 s; the flaky tests use explicit 30 s waits.
  Added `Console.yt_open()` (clicks the toggle only when the panel is closed),
  in-page scope probes that wait for stable geometry (three identical layout
  frames) and poll canvas pixels until the waveform/spectrogram is actually
  drawn, a bounded IndexedDB settle poll for the eviction test, and longer
  reload timeouts. The zip assertion compares sorted names. Every assertion is
  unchanged.
- **Verification.** Local macOS CPU-burn loop (6 busy processes, targeted e2e
  tests repeated 3x): 21/21 passed after the change (before the change the
  five named tests passed 20/20 locally, i.e. the flakes did not reproduce on
  this machine; they did on Windows CI). Full suite and docs/attribution
  checks below in the PR. No Modal GPU spend.
- **Container estimate.** `test_batch_estimate_counts_one_container_per_reuse_batch_mb`
  now waits for `/store`'s `batch_bytes` budget to reach the estimate
  (`3 containers`) instead of asserting right after the files render with the
  default one-container estimate.

## Audio I/O and STFT edge-case fixes

- **`encode_from_raw` silently ignored `n_frames`.** The trim used
  `-frames:a`, which counts encoded packets rather than samples: for raw
  float32 PCM a single packet holds 1024 samples, so requesting 1234 frames
  wrote the whole input (verified: 100000 input frames with `-frames:a 1`
  produced a 1024-sample file). Non-resampled encodes now trim with
  `atrim=end_sample=N,asetpts=N/SR/TB` whenever the raw file is longer than
  `n_frames` (exact-length input keeps the unfiltered command so AAC bytes
  stay identical to the streaming encoder), and resampled encodes without an
  explicit `expected_out_frames` derive it from `n_frames` and the rate ratio.
  Sample-exact for mono/stereo WAV and every resample path.
- **`analyze` crashed on very low sample rates.** The bandwidth edge grid was
  `geomspace(50, sr/2, 60)`: at `sr=100` that is constant (60 copies of 50)
  and `np.digitize` raised `ValueError: bins must be monotonically increasing
  or decreasing`; below 100 Hz the grid was descending and reported the wrong
  bandwidth. It now uses `geomspace(min(50, nyq/2), nyq, 60)` (identical for
  every realistic rate) and clamps the 100 ms noise-floor block size to at
  least one sample.
- **`speech_metrics` warned and produced NaN flatness at low rates.** When
  the 100-8000 Hz flatness band has no FFT bins, `np.mean` over an empty slice
  emitted RuntimeWarnings and NaN; such inputs now get flatness 1.0 (not
  speech) without warnings.
- **`decode_to_raw` let non-finite samples poison the RMS envelope.** NaN/inf
  in a float WAV or FLAC turned the envelope into NaN in both the direct-file
  and pipe paths. Non-finite samples are now treated as zero for envelope
  accumulation (the raw PCM still carries them through so the pipeline's
  peak limiter zeroes them and the streaming restart path keeps working).
- **Tests.** New `tests/test_audio_io.py` (18 tests) covers PCM 16/24-bit and
  float WAV decoding, odd channel counts, dual-mono / antiphase stereo,
  finite envelopes on non-finite input, empty and 1-sample inputs, resampling
  level and alias suppression, envelope frame counts, low-rate `analyze` and
  `speech_metrics`, silent/empty analysis, encode formats/lengths, and the
  numpy STFT/ISTFT roundtrip, short-input padding and edge cases. No Modal GPU
  spend.
## CI wall time: split console e2e, shard both suites, cached setup

- **Problem.** One `pytest tests/ -q` job per OS serialized the headless-Chrome
  console e2e tests (58 tests, ~5 min) behind the other ~1190 tests, so the
  Ubuntu leg took 8m36s and the Windows leg 13m45s; every job also re-ran
  `pip install --upgrade pip`, uncached pip downloads and `choco install
  ffmpeg` (Windows 24s).
- **Change.** `test` is now a matrix of `suite` (`unit`: `tests/ --ignore=tests/test_console_e2e.py`,
  `console-e2e`: `tests/test_console_e2e.py`) x `shard` (`1/2`, `2/2`) x OS
  (8 jobs) plus `guardrails`. `tests/conftest.py` reads
  `REUSE_TEST_SHARD=INDEX/TOTAL` and keeps every `TOTAL`-th collected item
  (interleaved, so slow and fast files split across shards); unset runs the
  whole suite. `actions/setup-python` caches pip via `pyproject.toml`, the pip
  upgrade and full `apt-get update` are gone (Linux ffmpeg with
  `--no-install-recommends`), and Windows downloads the static ffmpeg
  essentials build once into a cached `C:\tools\ffmpeg\bin`. Superseded runs
  on a PR are cancelled.
- **Numbers** (PR #89, run 51887222180, all 9 checks green). Slowest job per OS:
  Ubuntu 8m36s -> 3m33s (unit 1/2 3m33s, unit 2/2 3m14s, e2e 1/2 2m46s, e2e 2/2
  2m57s), Windows 13m45s -> 3m55s (unit 1/2 3m47s, unit 2/2 3m42s, e2e 1/2
  3m40s, e2e 2/2 3m55s); the whole run is 3m57s. Setup inside a job: Ubuntu
  deps 17s (was 12s cold + upgrade), ffmpeg 18s; Windows deps 33s (was 49s),
  ffmpeg 4s on a cache hit (was 24s). Every test still runs: the unit and
  console-e2e jobs partition the suite, and the two shards of each job
  partition that suite in turn (`REUSE_TEST_SHARD` unset runs everything).

## Scan kernel profile and tuning sweep (REUS-101)

- **Profile of the shipped 30 s / 48 kHz bf16 window (L40S SM89,
  `speech30.wav`, patched scan + fused LN/conv/pre/post).** Window 0.8055 s
  (2 runs: 0.8034 / 0.8076 s). The fused `fwd_dt` scan kernel runs 120 times
  per window (30 TFMamba blocks x 2 branches x time/freq): 60 calls of the
  time shape (B=481, dim=256, L=1536) at 2.211 ms median = 132.5 ms, and 60
  calls of the freq shape (B=1501, dim=256, L=512) at 2.310 ms median =
  138.7 ms. **Scan total 271.2 ms = 33.7 % of the window**, the largest single
  kernel group. Measured with the per-call CUDA-event wrapper +
  `torch.cuda.Event` timing in `experiments/kernel_speedup/bench_scan.py`
  (`window_profile`), run through the new `modal_scan.py` harness.
- **Where the scan time goes.** A diagnostic build with the 16-state loop
  skipped (`mem0` variant: only the chunk prologue, dt projection/softplus,
  z/silu and out store remain) takes 1.66 ms (time shape) / 1.76 ms (freq
  shape), i.e. **74 % of the scan time is streaming u, z and out** (3 x 378 MB
  bf16 per call at ~680 GB/s of the L40S' ~860 GB/s). The state loop adds
  ~0.58 ms/call (dynamic issue count ~0.74 ms at 100 % issue), so the kernel
  is jointly memory- and issue-bound with good overlap. Padded (even-length
  vectorized) shapes beat the unpadded masked path by >2x (2.7 vs 6.3 ms), so
  `pad_mode=3` stays essential.
- **Tuning sweep (all negative or neutral; no kernel change shipped; the
  `/kernel/ship` `.so` was left untouched).** Built with `patch_mamba.py`
  tuning variants and timed interleaved (ABBA, 8 repeats, `fwd_dt` at both
  production shapes; `bench_scan.scan_bench`):
  - Rewritten two-component scan (float h + per-lane (a, y) totals, bf16 B/C
    loads without the fp32 weight arrays, warp-scan-only y combine; `s16`):
    bit-identical output (0 diffs of 190M), ptxas emits the same 792-instruction
    kernel as the shipped build -> same speed (0.98-1.01x).
  - items=8 (`s8`, 64-80 regs, up to 8 blocks/SM): 0.84x; split the per-thread
    chain in two (`s8x2`, `s16x2`): 0.81x / 0.95x; forced 5 or 6 blocks/SM
    (`s16m5`/`s16m6`, 96 regs with spills): 0.81x / 0.73x.
  - kNRows=8 / 16 (`s16r8`/`s16r16`, more B/C reuse per block): 0.79x / 0.64x.
  - Remove the per-state `__syncwarp` (`s16ns`): 1.00x; streaming cache hints
    `__ldcs`/`__stcs` for u/z/out (`s16cs`), early z prefetch (`s16z`),
    combined (`s16csz`): 0.96-0.98x; batch-major grid (`s16g`): 0.84x.
  - Quality of every candidate matched the shipped kernel (bf16 vs fp32
    `fwd_dt` reference: 55.61 / 55.60 dB SI-SDR for all builds; stock-wheel
    `fwd` from the same inputs differs by up to 4.0).
  - The tuning knobs stay in `selective_scan_fwd_warp.cuh` as compile-time
    macros (defaults compile to the shipped code) so the sweep is reproducible
    with `patch_mamba.py` variants (`s16`, `s8`, `s8x2`, `s8m8`, `s16x2`,
    `s16r8`, `s16r16`, `s16ns`, `s16r8ns`, `mem0`, `s16cs`, `s16csz`, `s16z`,
    `s16m5`, `s16m6`, `s16g`, `s16gcs`). `fwd_dt` now dispatches per bucket
    (`rows_freq/items_freq` for seqlen <= 512, `rows_time/items_time` above)
    with a matching `n_chunks` formula.
- **Harness.** New `experiments/kernel_speedup/bench_scan.py` (fwd_dt
  check/timing, fp32 parity, window profile via per-call CUDA events) and
  `experiments/kernel_speedup/modal_scan.py` (parallel variant builds,
  profile/bench/fresh-process window runs, volume list/copy, SASS counts);
  ephemeral `modal run` only. New tests cover the per-bucket `fwd_dt`
  dispatch, variant defines and the default `ship` header.
- **Next lever for window time (outside this kernel).** The scan's floor is
  the 3-tensor stream (u, z, out = 1.13 GB per call, 136 GB per window), so
  removing the scan output round-trip by fusing the scan epilogue into
  `mamba_post` (or folding the scan into `mamba_pre`) is where the remaining
  ~70 ms+ of the scan's share can go; no micro-tiling of this kernel moves
  the 0.805 s window by more than noise.


## Watch and Finder Quick Action reliability fixes

- **`reuse watch --once` Ctrl-C.** An interrupt during the `--settle` wait or
  the enhancement wave escaped as a raw `KeyboardInterrupt` traceback instead
  of stopping cleanly; `--once` now prints `stopped watching <folder>` and
  exits 130 like the watch loop.
- **Watch startup validation.** `reuse watch` refuses an `--out-dir` that is an
  existing file (exit 2, `is not a folder`) before polling instead of failing
  every wave, refuses an unreadable watched folder (`cannot read folder`,
  exit 2), and skips the `--settle` wait in `--once` when no candidate files
  exist. `--preset quality --hop 35` is accepted like in `reuse enhance` (the
  preset pins a 24 s window, so `--hop` is not capped by the automatic-window
  limit).
- **Watched folder vanishing.** A folder renamed or unmounted while watching
  logs one `missing or unreadable; waiting for it to come back` line instead
  of polling silently forever, and resumes when it returns.
- **Quick Action script.** Already-enhanced names are skipped case-insensitively
  (`DONE.ENHANCED.FLAC` was previously re-encoded), and the other video
  containers Finder sends (`m4v`, `avi`, `3gp`, `flv`, `wmv`, `mpg`, `mpeg`,
  alongside `mp4`/`mov`/`mkv`/`webm`) keep the picture as `.enhanced.mp4`
  instead of falling back to audio-only FLAC.
- **Quick Action error paths.** `reuse quick-action install` / `uninstall`
  report filesystem errors (`error: ...`, exit 1) instead of a traceback, and
  uninstall removes a stray file or symlink at the bundle path.
- **Tests.** Regression tests in `tests/test_watch.py` cover each case (37 pass
  in that module); full suite green, `check_docs.py` 17 checks pass. No Modal
  GPU spend.

## Stereo batch estimate for lazy YouTube playlists

- **The console's batch estimate quoted mono prices for a stereo playlist.**
  `estimateFor(gpu, secs)` read `inInfo.ch` from the picked file, but a lazy
  YouTube playlist never picks a file, so `inInfo.ch` stayed undefined and the
  estimate applied the console's mono channel factor (1.1) rather than its
  stereo factor (2). On a real 13-video 48 kHz
  stereo playlist (45.8 audio-min) the console showed `2.7 min total · $0.09`
  while the run took 304.3 s wall / 226.4 s GPU at $0.169 - about 1.9x low.
- **Server ingest views now carry channels.** `_youtube_download` already
  probed the file for duration; it now keeps the channel count from the same
  ffprobe call and exposes it as additive `channels` in `_ingest_view`. Batch
  ingest stores it on the item and `_batch_view` reports it per file. The stub
  YouTube playlist supports 48 kHz stereo downloads and duration-carrying entries
  for the estimate test.
- **Console pricing uses per-item channels.** `estimateFor(gpu, secs, channels)`
  accepts an explicit channel count (falling back to `inInfo.ch` for the
  unchanged single-file path). `batchEstimatePlan` passes each item's count via
  `batchChannels`: `q.yt.ch` when known, defaulting to 2 for YouTube audio so
  the quote never understates, and uploaded files keep `inInfo.ch`. The ingest
  channel count is stored on `q.yt.ch` and persisted in the saved queue.
- **CLI check.** `_estimate_plan` already defaults YouTube dry-run placeholders
  to 2 channels at 48 kHz (`batch_cost.model_rtf` prices that as one full
  stereo pass), so it did not understate; the placeholder now also honours an
  explicit `channels` field when present. Added a test pinning the stereo
  2-pass quote.
- **Tests.** New console e2e test drives a 13-item stub stereo playlist and
  asserts the estimate matches the stereo formula (~1.8x the mono formula), a
  node test covers `batchEstimatePlan` channel handling for stereo, mono and
  uploaded items, and dev-server tests cover channels in the ingest view,
  stub download and batch view. No Modal GPU spend.

## Pipeline startup and non-GPU profile (REUS-102)

- **Profile (ephemeral `modal run`, L40S SM89, 600 s mono 48 kHz FLAC,
  `--sr 48000`, 30 s window / 22 s hop / 4 s context = 27 windows).** A
  trivial `ping` function returns 3.04 s after the call (container boot +
  dispatch). In the job container the enhancer init takes 2.15 s and the
  1 s warmup call 1.09 s; the pipeline job itself is 23.73 s: 0.61 s
  before the first window (input write, ffprobe, decode + envelope),
  `gpu_pass_s` 23.06 s with the 27 enhancer calls summing to 22.68 s (first
  window 0.822 s, rest mean 0.841 s; 0.38 s of Python/OLA/finalize
  overhead), and a 0.06 s encode tail. Output is fully streamed during the
  pass (first chunk at 2.3 s, last at 23.73 s, 49.9 MB); there is no
  post-pass encode or transfer step left to trim.
- **The default auto-rate path paid for unused speech metrics.** With
  `--sr 0` (the CLI default) `process_audio` / `process_audio_stream` call
  `analyze(src)` only to hand `sample_rate` and `bandwidth_hz` to
  `recommend_sr`; `analyze()`'s default `speech=True` also computes the
  speech/non-speech estimate, which dominates it on a long file. Local CPU
  timing on the 600 s FLAC: `analyze(speech=True)` 6.55-7.75 s vs
  `analyze(speech=False)` 2.75-3.10 s (the remaining time is the windowed
  FFT of the 120 s excerpt). Both pipeline call sites now pass
  `speech=False`, which returns the same `sample_rate` / `bandwidth_hz` and
  so chooses the same processing rate: output bytes are unchanged.
- **Pass count was not reduced.** At 30 s window / 4 s context / 22 s hop a
  600 s file needs `2 + ceil((600 - 2*26)/22) = 27` windows and the first /
  last keeps are already at the `W - C` ceiling, so fewer passes require
  hop > 22 s, i.e. less than 4 s context on at least one side. REUS-78's
  sweep already measured C = 2 / 2.5 / 3 / 3.5 (hop 26 / 25 / 24 / 23 s,
  23-25 windows) failing the LSD tolerance on wideband/reverb (+0.358 /
  +0.253 / +0.168 / +0.175 vs the Hann production reference; tolerance
  0.1), and that sweep is the evidence C = 4 is the smallest passing
  context. C = 3 at hop 24 would save only 2 windows (~1.7 s mono, ~3.3 s
  stereo, 4-5 %) and could not be re-validated against the current
  production config inside the Modal budget after a profiling mishap (see
  the report), so the default stays at 30 / 22 / 4.
- **Incident while profiling.** Constructing `CudaEnhancer` a second time
  in the same process makes `server_cuda._import_mamba()` hit the stub
  package left in `sys.modules` by the first init and fall back to the
  pure-torch loop: the second 600 s stereo call ran ~100x slower until the
  client timed out. Ephemeral `reuse enhance` runs one init per container
  so it is not hit there, but any code path that builds two enhancers in
  one process would silently lose the fused kernels. Follow-up for
  `server_cuda.py` (not owned by this change).
## Console e2e flake hardening round 2

- **Problem.** After the CI split (#89) and the first Windows hardening pass
  (#90), the console e2e shards still flaked under load on the hosted Ubuntu
  and Windows runners. The failures were test-side timing races (the tests
  passed locally on macOS and on the other OS), not console bugs:
  - `test_youtube_bot_check_offers_native_setup_and_builds_it` asserted the
    `#ytStatus` text right after `#ytSetup` hid, but `ytStartSetup` hides the
    row before `await checkYouTube()` and only then writes "native YouTube
    downloader ready"; the assertion read the previous "prove it is human"
    text.
  - `test_reload_mid_single_job_reattaches` used a 20 s wait for the reloaded
    result and a 1.44 s single-job window to catch the running state.
  - `test_pause_resume_batch_path` depended on the 1.44 s window between the
    first and second file finishing to click pause in-page.
  - `test_failed_youtube_download_retries_from_queue` reused the stub's
    fail-once URL across the module server and asserted the error row before
    first waiting for the queue row to render.
  - `test_batch_finish_drops_evicted_run_blobs` polled IndexedDB for 15 s and
    used the helper's 10 s `#run` enabled wait.
  - `test_reload_mid_batch_with_pending_download_resumes_it` waited 60 s for
    the restored batch and pending YouTube row to finish without first waiting
    for the restored queue to render.
  - `test_batch_history_runs_reopen_results_and_zip_all` already compares
    sorted zip entry names (also kept).
- **Fix (tests only; `web/index.html` unchanged).** `Console.wait` defaults to
  30 s and `Console.start` waits 30 s for `#run` to be enabled. Added a
  module-scoped slow stub server (`SLOW_STUB_TICK = 0.2`, 4.8 s per file) and
  `slow_console` for the pause and mid-single-job reload tests so the mid-file
  window is wide even on a loaded runner. The bot-check test waits for the
  ready status text; the pending-download reload test waits for the restored
  rows before waiting up to 90 s for the batch and download to finish; the
  failed-download test uses a unique flaky URL per run. Every assertion is
  unchanged.
- **Verification.** Targeted runs before the change: 6 tests passed 3/3 under
  6 CPU-burn processes (the flakes did not reproduce on this macOS machine).
  After the change: the seven tests passed 7/7 three times under 12 CPU-burn
  processes, and `test_reload_mid_batch_with_pending_download_resumes_it`
  passed 10/10 repeats under load. Full suite: `1295 passed, 38 skipped`
  (8m45s); `scripts/check_docs.py` 17 checks and
  `scripts/check_attribution.py --range origin/main..HEAD` clean. No Modal GPU
  spend.



## Block kernels round 2: WMMA x_proj and no y_flip materialization (REUS-100)

- **Profile (30 s / 48 kHz probe `speech30.wav`, shipped bf16 path, L40S).**
  encoder 58.3 ms, 30 Mamba blocks 755.7 ms, decoders 25.7 ms, e2e 0.840 s.
  Blocks by kernel: `mamba_pre` 334.6 ms (120 calls, 2.79 ms/call), patched
  scan `selective_scan_fwd_warp` 282.4 ms (120 calls, 2.35 ms/call),
  `mamba_post` 121.6 ms (60 calls), `prep_input` 0.7 ms, remaining glue
  ~16 ms.
- **`mamba_pre` x_proj on WMMA (`fused_ln.cu`).** The scalar x_proj row
  helper (per-thread fp32 dot products over 256 d for 36 outputs) is replaced
  by bf16 WMMA tiles: A = the conv+silu staging `cs` viewed as [64 l × 64 d]
  col-major (ld 64), B = the x_proj weight zero-padded to 64 rows viewed as
  [64 d × 64 o] col-major (ld 256); the 8 warps cover the 4×4 16×16 tiles.
  The x_proj accumulators stay in registers across the four x chunks, are
  parked in `cbuf` after the eight-chunk loop, and export to the `x_dbl`
  layout. `mamba_pre_kernel` uses 68 registers, 0 spills; isolated 2.135 ms
  (time 481×1536) / 2.215 ms (freq 1501×512). A 36-row `xp_w` passed to the
  extension is zero-padded on the host; `CudaFusedLN` caches the padded bf16
  weight.
- **No y_flip materialization.** `mamba_pre_ex(..., flip_x, src_len)` (the
  `mamba_pre` entry point is unchanged) reads the first `src_len` input rows
  in reverse and zero-fills the padded tail inside the pre kernel, so the
  backward branch consumes the unflipped `y_bf16` directly (verified
  bit-identical to the explicit flipped-and-padded input). `TFMambaBlock.forward_fused`
  now passes `write_flip=False` to `mamba_post`, dropping the y_flip buffer
  and its duplicate transpose/pad writes; `_flip_pad` reconstructs y_flip only
  if the second scan pair fails mid-block. `REUSE_MAMBA_PRE`,
  `REUSE_MAMBA_POST`, `REUSE_FUSED_LN_SO` gates and the pure-torch/stock
  fallbacks are unchanged; an older `.so` without `mamba_pre_ex`
  (`has_mamba_pre_flip` false) keeps the write_flip path.
- **Numerics.** The WMMA x_proj fp32 accumulation order differs from the
  previous scalar sum: x_dbl matches the reference within 1-2 bf16 ulp
  (1-24 diffs per 4.6k-36.9k elements; 5/5040 vs stock on real checkpoint
  weights), conv_out/z unchanged (0-1 ulp). The flipped read is bit-identical.
  30 s probe fresh-process A/B candidate vs base: SI-SDR 47.68 dB, max abs
  0.0052. 600 s CLI output candidate vs base: SI-SDR 47.7 dB, max abs 0.0065
  (mono) / 0.0081 (stereo) — the same bf16 accumulation-order jitter class as
  the original fused `mamba_pre` (47.79 dB / 0.0067).
- **Performance (L40S, shipped config).** 30 s probe fresh-process A/B
  (2 runs each): 0.8414 s base (0.8276/0.8551) → 0.8024 s candidate
  (0.8009/0.8040) = **1.049x, −39 ms**; profile: `mamba_pre` 329.9 → 311.2
  ms/window, `mamba_post` 121.3 → 114.6 ms/window, scan unchanged. 600 s real
  CLI (`--sr 48000 --amp bf16 --out-ext flac`): mono GPU pass 23.0 → 22.7 s
  (gpu_only 22.4 → 22.1), stereo GPU pass 48.4 → 44.4 s (gpu_only 47.4 →
  43.5, −8.2%; rtf_gpu 0.079 → 0.072).
- **Quality.** Real 20-clip suite (`scripts/eval_quality.py --suite real
  --run`) gate **PASS**: worst SI-SDR 42.50 dB (reverb-librispeech-large;
  42.69 before), worst LSD 0.24 (0.26 before), mean 44.27 vs 44.31, 9 clips
  better / 10 worse / 1 equal (worst −0.57 dB, best +0.65 dB) — symmetric
  bf16-order jitter. 9-condition clean-GT suite with `--control`: container
  noise floor 0.0000; candidate versus production max abs 0.000 on all 9
  clips when run on the same shipped build.
- **Tests.** `tests/test_reuse_core.py`: flip_x reference check (flipped read
  equals explicit flipped padded input), `CudaFusedLN` padding/pass-through
  of `xp_w` and the `flip_x/src_len` args, and the `forward_fused` flip path
  (backward scans get `flip_x` with real lengths t/f, `s_flip` unread,
  `write_flip` false, y_flip rebuilt on a failed scan pair). `bench_block.py`
  gains `kernel_checks` and `ab_fresh`; `modal_kernel.py` gains
  `block_profile`, `block_checks`, `block_ab_fresh`, `ship_ln`. The new
  `reuse_fused_ln.so` replaced `/kernel/ship/reuse_fused_ln.so` (previous
  backed up at `/kernel/test/reuse_fused_ln_prev.so`). No deploys.

## Block kernels round 3: fused scan + out_proj, no out_z round trip

- **What was cut.** Each Mamba branch wrote a `[B, 256, L]` scan output
  (`out_z`) with the z gate applied, then `mamba_post` read it back for the
  256 -> 64 `out_proj` GEMM. `scan_proj_kernel` (`fused_ln.cu`) runs the
  patched scan's `fwd_dt` epilogue and then the out_proj WMMA in the same
  kernel: 256 threads per batch row, one thread per d with its 16 states in
  registers (`template<kPosMajor>`), 64-step chunks, staged `sX[64][40]` x
  tile (dt 0-3, B 8-23, C 24-39) and a 64x64 bf16 WMMA with 8 warps x 2
  n-tiles over k = 0,16,...,240, bf16 bias added with the same double
  rounding `mamba_post` uses. Output is the compact `y_out[64][B][L]` (4x
  smaller), so `out_z` is never materialized. 128 registers, 0 spills,
  41,984 B smem, 2 blocks/SM.
- **Companion kernels.** `mamba_post_proj_kernel` is `mamba_post` minus the
  out_proj GEMM, reading the compact `[B*J, 64, Lp]` tensors through a staged
  `sQ` tile (124 registers). `mamba_pre_pm` is the existing `mamba_pre`
  (WMMA x_proj) with a pos-major `[B, L, 256]` u/z export built from
  `cs`/`cbuf` with packed 2 x uint4 stores (76 registers) so the scan's
  per-position loads are coalesced across the 32 d of a warp; u/z are
  bit-identical to the dim-major export (verified). Python: `CudaFusedLN`
  gains `scan_proj`, `mamba_post_proj`, `mamba_pre(pos_major=...)`,
  `has_scan_proj`, `has_mamba_pre_pm`, gate `REUSE_SCAN_PROJ` (default on),
  with `TorchFusedLN` references; `MambaBlock._mamba_scan_proj` /
  `_mamba_scan_pair_proj` and `TFMambaBlock.forward_fused` take the compact
  path and fall back to `_mamba_scan_pair` + `mamba_post` (also on an older
  `.so`, which lacks `mamba_pre_pm`).
- **Negative results (same L40S).** Warp-cooperative scan (items=2): 7.7 ms;
  scalar (uncoalesced) loads: 12.3 ms; bulk-load variant: 4.17 ms; pos-major
  u/z with the unvectorized dim-major pre export: 1024 ms/window in the
  30 s A/B; `yv[16]`-unrolled pre (174 registers): only 1.011x; an
  smem-transpose `mamba_pre` and T=32 / T=64 staged scans were all slower
  than the shipped choice.
- **Kernel-only (L40S).** `scan_proj` 2.135 ms (time 481x1536) / 2.054 ms
  (freq 1501x512) vs `fwd_dt` 2.206 / 2.332 ms; `mamba_post_proj` 1.088 ms
  vs `mamba_post` 1.907 ms; `mamba_pre_pm` 2.819 / 3.173 ms (costs ~0.7-0.9
  ms per call against the dim-major pre, paid back by the scan and post
  savings).
- **Numerics.** Scan vs `fwd_dt` + the double-rounded out_proj: 0.1-0.4 % of
  elements differ, max abs 0.03125 / 0.015625; vs an fp32 torch reference
  SI-SDR 83.49 / 82.42 dB. `mamba_post_proj` vs `mamba_post` 1 ulp.
- **Performance (shipped config, fresh processes).** 30 s probe A/B (2 runs):
  0.7932 -> 0.7104 s = **1.117x**; profile per 30 s window: `mamba_pre` 302.9
  -> 303.6 ms, scan 283.3 -> 256.9 ms (`scan_proj`), `mamba_post` 114.0 ->
  59.0 ms (`mamba_post_proj`). 600 s gate (mono / stereo): mono 20.739 ->
  18.816 s (1.102x), stereo 43.081 -> 38.295 s (1.125x).
- **Quality.** 30 s probe candidate vs base: SI-SDR 47.2 dB, max abs 0.0038;
  600 s output: SI-SDR 46.54 dB (mono) / 46.70 dB (stereo), max abs 0.0067 —
  the same bf16 accumulation-order jitter class as earlier rounds. Real
  20-clip suite (`scripts/eval_quality.py --suite real --run`) gate **PASS**:
  worst SI-SDR 41.96 dB (reverb-librispeech-large), worst LSD 0.26 dB, mean
  44.18 dB.
- **Tests.** `tests/test_reuse_core.py`: `scan_proj` vs an independent fp32
  recurrence + the strided double-rounded out_proj (also with D/bias absent),
  `mamba_post_proj` vs `mamba_post` (one ulp, bit-identical plain output),
  the `CudaFusedLN` wrapper flags and pos-major args, and the
  `TFMambaBlock.forward_fused` compact path (fallback included). GPU torch
  run: 27 passed (`--expr "fused or mamba"`). `bench_block.py` gains
  `scan_proj_checks` and `long_ab`; `modal_kernel.py` gains
  `scan_proj_checks`, `block_long_ab`, `torch_tests`, `ship_ln` with a
  `--bak` path. The new `reuse_fused_ln.so` replaced
  `/kernel/ship/reuse_fused_ln.so`; REUS-100's build is backed up at
  `/kernel/test/reuse_fused_ln_r100.so`. No deploys.
## Auto-rate band density without mask passes (REUS-114)

- **Where the `analyze(speech=False)` time went** (600 s 48 kHz mono FLAC,
  `~/.capy/work/reus102/mono600.flac`, idle M-series, median of 7): ffprobe
  26 ms, ffmpeg decode of the 120 s window 48 ms, Hanning window 30 ms,
  `rfft` + `|X|^2` 32 ms, `rfftfreq` + `digitize` 12 ms, 60-band boolean-mask
  density loop 55 ms, 100 ms RMS 1 ms. The earlier 2.75-3.10 s figure for
  the same call was measured under the swarm's heavy CPU load; idle baseline
  is 207 ms wall / 156 ms CPU.
- **Slice per band.** `rfftfreq` is monotone, so each of the 59 geomspace
  bands is a contiguous run of rfft bins. `analyze()` now computes the first
  bin of each band with `_first_bins_at()` (same `ceil(edge / val)` boundaries
  as the digitized grid, checked against `searchsorted(rfftfreq, edge)` in a
  test, including sr where Nyquist < 50 Hz) and takes `X[a:b].mean()` per band
  instead of `X[band == i].mean()` 59 times. `X[a:b].mean()` is the same
  contiguous reduction as the masked copy, so every density and the chosen
  edge are bit-identical; `full` (speech=True) results also match on all 30
  clip/spans.
- **Result.** Median 206.7 -> 143.0 ms wall, 156.0 -> 91.7 ms CPU (-31 % /
  -41 %) on the 600 s file; bandwidth 4498.8 Hz unchanged. All 30 captures
  (9 condition clips, 20 real suite clips, 600 s file) keep identical
  `bandwidth_hz`, `noise_floor_dbfs`, `clipped_frac` and recommended rate;
  condition table: clean 32000, clipped 48000, codec 32000, noisy 48000,
  quiet_intro 32000, reverb 32000, sr16k 32000 (edge 6.18 kHz, native 16k),
  stereo 48000, wideband 48000. `recommend_sr` and `analyze` signatures
  unchanged; the speech=True path is untouched.
- **Tests.** `tests/test_pipeline.py`: `test_auto_rate_distinguishes_narrowband_and_wideband`
  pins 32 kHz on a 1 kHz tone and native 48 kHz on full-band noise;
  `test_band_bin_boundaries_match_rfftfreq` pins the slice boundaries.
- **No deploy, no GPU spend.**

## Second-enhancer mamba import and CudaEnhancer init trim (REUS-103)

- **Second enhancer fallback fixed (`server_cuda.py`).** `_import_mamba()` left
  its stub `mamba_ssm` package (no top-level `Mamba`) in `sys.modules`, so a
  second `CudaEnhancer` in the same process did `from mamba_ssm import Mamba`
  against the stub, failed, and silently kept the pure-torch loop (~100x
  slower). The stub is now marked (`__reuse_stub__`) and every later call
  imports `mamba_ssm.modules.mamba_simple.Mamba` through its `__path__`
  without running the package `__init__`. Probe on L40S: a second enhancer
  built 0.24 s after the first with `use_fused`/`patched_scan` True, real
  `Mamba` blocks, and the same output hash. Regression tests in
  `tests/test_mamba_import.py` (no torch needed; stubbed torch + a fake
  `mamba_ssm` tree whose top-level `__init__` raises): repeat `_import_mamba()`
  and two `CudaEnhancer(...)` instances keep the fused path.
- **Init trim.** Constructing the 120 fused `Mamba` modules on the meta device
  cost ~1 s of Python/meta dispatch; building one prototype per shape and
  `copy.deepcopy` (119 copies 0.039 s) cut the isolated loader step and
  `CudaEnhancer` init on ephemeral L40S from **1.956 s to 1.494 / 1.496 s**
  (two runs, `probe.py` init+warm flow, L40S SM89 with the patched scan,
  fused LN and fused conv kernels all active). Weight load (0.034 s safetensors
  CPU + 0.034 s copy) is faster than `load_file(device="cuda")` (0.158 s); the
  `load()` 1 s warmup is kept (its ~0.8 s is process-global cuDNN/kernel setup
  that would otherwise land on the job's first window, and the deployed
  snapshot needs it). Output hash of a deterministic 4 s probe is unchanged
  (`e4378840...`) across warm, cold and second-enhancer calls. No deploys.

## Pre-demo refresh: current-main e2e, estimate recalibration, repo hygiene (REUS-115)

- **Repo hygiene.** `.gitignore` now ignores `.DS_Store` and `.agents/`, so
  `git status` is clean and `reuse --version` prints `0.1.0+17ad3df5` without
  `.dirty`.
- **Current main e2e (L40S SM89, main `17ad3df5`, real CLI, `--sr 48000 --amp
  bf16 --out-ext flac`, default context-padded 30/22/4 windowing, 2 runs
  each).** 600 s mono 48 kHz WAV: wall 39.23 / 36.01 s (mean 37.62 s, RTF
  0.063), GPU pass 19.8 / 19.7 s, cost $0.0225 / $0.0208 (mean $0.0217;
  $0.130/audio-hour), FLAC 53.66 MB. 600 s stereo 48 kHz WAV: wall 63.24 /
  63.60 s (mean 63.42 s, RTF 0.106), GPU pass 39.6 / 39.4 s, cost $0.0366 /
  $0.0368 (mean $0.0367; $0.220/audio-hour), FLAC 104.97 MB.
- **30 s window.** Shipped bf16 path on a fresh L40S container (30 s clip,
  `scan_proj` + `use_scan_proj` active): 0.7079 / 0.7041 / 0.7059 s, median
  **0.7059 s** (matches #100's 0.7104 s fresh-process median).
- **Estimate recalibration.** `batch_cost.RTF_48K` moved to `{48000: 0.096,
  32000: 0.070, 24000: 0.051, 16000: 0.033}` (600 s stereo GPU pass 39.5 s at
  0.682 of the 50 % table -> 0.096; mono 19.8 s = 0.033, `MONO_FACTOR = 0.5`);
  the CLI dry run now quotes 38.3 s / $0.0224 mono and 58.1 s / $0.0321
  stereo for 600 s, matching the measured 37.62 s / $0.0217 and 63.42 s /
  $0.0367. `skills/reuse-batch/scripts/audit.py` carries the same table.
  `web/index.html`: `GPU_RTF` L40S 0.0375 -> **0.033**, `RATE_SCALE`
  0.34 / 0.53 / 0.73, and per-channel cost is now linear (chScale 1 / 2; the
  old 1.1 mono factor is gone - measured 19.8 s mono vs 39.5 s stereo GPU
  pass), quoting 38.3 s / $0.0212 mono and 58.1 s / $0.0321 stereo.
- **Quality gate.** `docs/quality.md` records a "Current main (`17ad3df5`)"
  note above the historical 2026-12-25 `0c459137` table: #96 measured worst
  42.50 dB / LSD 0.24 / mean 44.27; #100 measured worst 41.96 dB
  (`reverb-librispeech-large`) / LSD 0.26 / mean 44.18, gate PASS (floor 40).
  README and `docs/performance.md` quality mentions point to it.
- **Headline docs.** README "Performance", `docs/performance.md` "Measured on
  this project", the cost tables and both skills (`reuse`, `reuse-batch`) now
  lead with the `17ad3df5` numbers (0.706 s window, 0.033 / 0.096 RTF, 37.62 s
  / $0.0217 mono, 63.42 s / $0.0367 stereo), keeping the Dec 25 rows as
  history.
- **Tests.** `test_estimate.py`, `test_cli_helpers.py`, `test_docs_guard.py`,
  `test_docs_examples.py`, `test_audit.py`, `test_dev_server.py` and
  `test_console_e2e.py` pinned to the new constants. Modal spend ~$0.25; no
  deploys.

## Blood 0.0.27 upgrade (REUS-116)

- **Toolchain.** Installed `v0.0.27` into `~/.blood/toolchains/v0.0.27` with the
  official installer (`sh install.sh --version 0.0.27 --no-default`, the same
  command `youtube.py` runs without touching `~/.blood/default`, which stays
  `v0.0.26`); `blood --version` reports `blood 0.0.27 (#fcb6d629, store vintage
  #b6a0044a)`. `youtube.py` `BLOOD_TOOLCHAIN_VERSION` is now `v0.0.27`.
- **blood/yt.** `package.lock` re-pinned to `refs/tags/v0.0.27` (commit
  `635fdfc3b31d`): `http`, `http.tls`, `schedule`, `tls`, `tls.io` and the
  transitive `html`. `package.blood` adds `Dep { name: "tls", source: .Blood,
  caps: [.Fs] }` (0.0.27's explicit `tls.Tls` capability), drops the old
  transitive `Grant { via: ["http", "tls"], caps: [.Fs] }`, and adds
  `source: .Blood` to the remaining root `Grant` entries. `main.blood` provides
  `tls.Unaudited` alongside `http.Client.Host` and `http.tls.Live` (0.0.27
  removed `http.ClientTls`/`tls.UnauditedStore` and requires `tls.Tls` on
  `http.Client.Live`/`http.tls.Live`). The 0.0.24/0.0.26 migration sheets had
  nothing to rewrite (`blood rewrite --to 0.0.27 --from 0.0.23`: 0 files, 6
  notes; only the `http.ClientError.status` note matched unrelated
  `HttpStream.status()` calls).
- **blood/audio-eval.** `package.lock` re-pinned to `refs/tags/v0.0.27`
  (`audio` `c9d28973...`, `flac` `4c9b314e...`); the `audio` `Dep` drops
  `caps: [.Fs]` because 0.0.26 dropped the filesystem WAV writers and moved
  `pkg/audio` to `caps: []`. Version strings in `main.blood`/`listen.blood`
  now say `Blood 0.0.27`.
- **API gaps after 0.0.26/0.0.27.** `pkg/audio`'s `Buffer`/`WavClip`/`LufsStats`/
  `QaReport` fields are still private with no public sample or LUFS accessors
  (no `pkg/audio` API changes in 0.0.27); `fft_radix2_inplace` is now a tiled
  f32 SIMD FFT (64-entry twiddle tiles, f32x4/f32x8 butterflies) but still
  rebuilds twiddles per call and computes in f32, so the prototype keeps its
  f64 plan. `pkg/gpu` still has no CUDA/PTX backend. 0.0.27's
  `crop`/`resample_region` are `pkg/image`, and bandlimited `Track.grains`
  resampling is `pkg/audio/sfx` (not a dependency here). Only the `audio` `.Fs`
  cap was adopted; no other code changes were worthwhile.
- **Verification (v0.0.27 toolchain).** Both packages: `blood check` ok,
  `blood test` 34/34 (yt) and 13/13 (audio-eval), `blood lint` 0 findings,
  `blood build` ok. `reuse youtube-setup --force` from the checkout rebuilt
  `~/.cache/reuse/blood-yt` (2,078,656 bytes) using
  `~/.blood/toolchains/v0.0.27/blood`; live YouTube checks succeeded:
  `--list --json` returned "Me at the zoo" (`jNQXAC9IVRw`, 19 s, jawed) and
  `--mode audio` downloaded a 309,288-byte, 19.06 s m4a.
- **Audio-eval 0.0.27 re-check (fresh 600 s mono 16-bit synthetic clip, local
  arm64, median of 3).** FLAC encode 138.05 ms vs ffmpeg 406.98 ms (2.95x
  faster) and soundfile 254.36 ms (1.84x faster), output 47,743,835 vs
  47,729,536 bytes (+0.03%), WAV -> FLAC -> WAV bit-exact (max_abs_diff 0 over
  28.8 M frames); FLAC decode 200.26 ms vs ffmpeg 111.74 ms (0.56x) and
  soundfile 197.51 ms (0.99x); QA analyze 1040.26 ms. Full table in
  `experiments/blood/RESULTS.md`.
- **Tests.** `tests/test_youtube.py` adds pin-consistency coverage
  (`BLOOD_TOOLCHAIN_VERSION` matches both `package.lock` `refs/tags/...`),
  `_install_blood_toolchain` invokes `sh install.sh --version 0.0.27` (and
  reports missing curl / installer failures), and `find_blood_toolchain`
  prefers the pinned toolchain over `PATH`. Full suite 1310 passed / 43
  skipped; `scripts/check_docs.py` 17/17; attribution clean. No Modal spend,
  no deploys.

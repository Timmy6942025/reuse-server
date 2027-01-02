---
name: reuse-batch
description: How to audit, split, cost-estimate and safely run multi-file or folder batches with reuse-server (the `reuse` CLI on Modal GPUs) without wasting GPU money or wall-clock time. Use this whenever a user points at a directory, an archive of recordings, a playlist of sermons/podcasts/interviews, or any long file list to enhance or clean up; whenever they ask how much a batch will cost or how long it will take; whenever they want it faster or cheaper; and before any `reuse enhance` with `--out-dir`, `--parallel`, `--preserve-tree`, `--skip-existing`, `--trust-existing`, `--out-ext` or more than a couple of files. Also use it for questions about dual-mono detection, `--mono`, `--sr 0`, `--preset fast`, band-limited input, `REUSE_BATCH_MB` group budgets, the batch manifest/lock, the web batch/YouTube API, and the audit script.
---

# Running RE-USE on folders and file lists

This builds on the `reuse` skill: same setup (Modal account, install, the basic
`reuse enhance` forms), so read that first if anything here is unfamiliar.
What follows is the batch part: what to check for free before spending
anything, how to split a mixed archive, what it will cost, and how to launch it
so an interruption is not a disaster.

**Local-only: never deploy.** reuse-server is meant to run on the user's machine.
`reuse web` is the local console (binds `127.0.0.1` only); GPU jobs run
ephemerally via `modal run` (`reuse enhance`) and stop when the command exits.
Never run `reuse deploy` or `modal deploy` and never create a public web
endpoint. `reuse deploy` is disabled by default and refuses unless
`REUSE_ALLOW_DEPLOY=1` is set explicitly; do not set it. `reuse deploy --stop`
only stops an existing deployment. `--deployed` / `REUSE_DEPLOYED=1` is a read
path that falls back to ephemeral `modal run` when nothing is deployed.

## Audit first (free and local)

Never start a batch blind. Run the bundled audit over the target:

```bash
python skills/reuse-batch/scripts/audit.py recordings/ [more/ ...] [--json] \
  [--gpu L40S|H100] [--mono] [--sr N] [--out-ext flac|wav|mp3|m4a|mp4] [--include-enhanced]
```

It needs only ffprobe and ffmpeg (stdlib, no numpy, no reuse install) and prices
from the same `batch_cost.py` constants as the CLI's `--dry-run` (it imports
`batch_cost` from a checkout and falls back to an embedded copy pinned to it).
Per bucket of files sharing `(rate, channels, codec, dual-mono)` it reports the
file count, audio hours, GPU-minutes, cost and flags; plus archive totals:
`estimated_gpu_seconds`, `estimated_cpu_seconds`, `estimated_startup_seconds`,
`estimated_cost_usd`, `estimated_wall_seconds` and `output_gb`. Durations are
the audio stream's own, so a video with a short narration track is priced for
the narration. Identical channels at any channel count cost one pass (the same
-50 dB margin the server uses, first 30 s). A stream with no rate/channels is
reported unreadable rather than priced as 0 s. Previous outputs (`*.enhanced.*`,
or anything inside a folder holding `.reuse-batch.json`) are skipped unless
`--include-enhanced` is passed. `--json` gives the same data for scripting.
`--sr` defaults to 0 (native rate; band-limited speech runs at 32 kHz = 0.73x,
so the estimate is an upper bound until `--sr` is pinned).

Optionally run `reuse analyze` on one or two representative files per bucket
(it takes whole folders too and prints a per-bucket summary; `--json` for
scripting) to preview what auto will decide - bandwidth, noise floor, suggested
rate - before spending anything. The audit gives the shape; analyze gives the
content. `reuse analyze` also prints a `content:` line (speech % and seconds vs
non-speech) and a `warning:` line for files with no detectable speech (clips
of at least 1 s; shorter clips are not flagged as "no speech"), mostly
non-speech content (under 25 % speech-like - music, rain, noise) or an audible
non-speech intro/outro of 1 s or more that is not speech-like, with a suggested
`--start`/`--end` crop when one is available; a suggested crop covers every
detected speech segment (bounds are rounded outward to 0.1 s) and never cuts
detected speech. `--json` adds
`speech_ratio`, `speech_seconds`, `non_speech_seconds`, `speech_start_s`,
`speech_end_s`, `speech_segments`, `analyzed_seconds`, `content_warning` and
`suggested_crop`. The heuristic is advisory: RE-USE is a speech enhancer and
may silence music or noise, so check flagged files before spending GPU time.

### What the audit decides

The per-file settings are automatic now: `--sr 0` is the default and picks
32 kHz for band-limited content and the file's own rate otherwise, identical
channels are processed once, windows default to the largest safe size with
context-padded chunks (4 s context each side, 8 s crossfade, balanced edge
keeps), and bf16 is the
precision. So the audit is not for picking flags - it
is for sizing and de-risking the job:

- **How big it is**: audio hours per bucket -> GPU hours and dollars (RTF
  table below). A 50-hour archive deserves the estimate-and-confirm step; a
  10-minute folder does not.
- **Unreadable files**: they would otherwise burn a GPU startup each before
  failing - fix or drop them first.
- **Format outliers**: mixed rates/channels/codecs are fine (each file is
  handled on its own), but more than two channels cost `channels / 2` stereo
  passes (a 5.1 file is 3x stereo) unless the channels are identical (one pass
  at any channel count), and they change what the output looks like.
- **When to still override**: `--mono` when you want a mono deliverable (dual
  mono already processes once but keeps the layout), and an explicit `--sr`
  only when you want to skip the per-file analysis pass.

## Split mixed folders - only when the outputs differ

Every file now gets its own rate, channel handling and window, so mixing true
stereo music with dual-mono sermon MP3s in one batch is fine. Split only when
you want different *outputs* - a mono deliverable for the sermons, lossless for
the music, or a folder per class:

```bash
reuse enhance recordings/sermons/ --out-dir enhanced/sermons/ --mono
reuse enhance recordings/music/   --out-dir enhanced/music/
```

Same flags means same batch; different wanted outputs mean different batches.

## Estimate, show, confirm

The CLI can do the arithmetic for you without launching anything:

```bash
reuse enhance recordings/ --out-dir enhanced/ --mono --sr 0 --dry-run
```

It prints the file count, audio hours, the settings it would use, a per-bucket
`(1 pass or N ch, rate)` breakdown with share of GPU, estimated GPU minutes,
dollars and wall time (including startup per container and CPU work), output
size (with a warning above 20 GB), content warnings (same speech/non-speech
check as `reuse analyze`, up to 30 s per file and sampled above 50 files), and
exits. Show that output to the user and get a yes before dropping `--dry-run`.
`--json` adds `buckets`, `groups`, `parallel_effective`, `containers`,
`output_gb`, `startup_seconds`, `cpu_seconds`, `dual_mono_files`, `deployed`,
`content_checked`, `content_sampled`, `content_warnings` and
`settings.out_ext` to the older keys. Without `--json`, content warnings print
as `warning: <name>: <message>` on stderr plus a
`content: N file(s) checked, M flagged` line; each `content_warnings` object
carries `file`, the speech metrics, `suggested_crop` and `message`.

The model is `batch_cost.py`, shared by the dry run, the batch summary and the
audit script:

- GPU seconds per stereo audio-second at L40S (SM89), bf16, 50 % overlap
  (calibrated to the Dec 26-27 sm_89-only kernels #96 + #100 - see
  `docs/performance.md`): 48 kHz **0.096**, 32 kHz **0.070**, 24 kHz **0.051**,
  16 kHz **0.033** (measured production on current main `17ad3df5`: 600 s
  stereo GPU pass 39.5 s at the default context-padded 30/22 windowing =
  0.066 GPU-only RTF, 0.682 of the 50 % table; 600 s mono GPU pass 19.8 s =
  0.033 GPU-only; the old pre-kernel measurement was 0.317 steady state /
  0.327 including decode + FLAC encode).
- Channels run sequentially: mono output, mono files and identical channels
  cost **0.5x** (`MONO_FACTOR`); extra channels cost `channels / 2` stereo
  passes (the table is stereo). `--amp none` costs **1.12x**. With no explicit
  hop the default is context-padded chunks (window W, context C = min(4 s,
  W/4) each side, hop W - 2C): a 30 s window has a 22 s hop, 1.364 passes =
  0.682 of the 50 % table. An explicit hop selects Hann overlap-add and scales
  linearly with `(window / hop) / 2` (floor 0.1). A file whose duration fits in
  one window (including the automatic window for files up to 30 s) runs one
  exact pass, so its overlap factor is 0.5.
- Per-file CPU/encode work: **1.2 s fixed + 2.5 ms per audio-second** for FLAC
  (wav 1.5 ms, mp3 10 ms, m4a 13 ms, mp4 10 ms, opus 10 ms, ogg 2.5 ms per
  audio-second).
- Cost: container-seconds / 3600 × $/h × **1.05** (GPU + CPU/RAM while the
  container is up). `STARTUP_S = 16` s per container call (a conservative
  upper bound for `modal run`: measured 8.8 s call -> first event ephemeral
  with a 384 KB upload, ~10-11 s for 3 MB batches, 21.3 s in REUS-14 including
  a 55 MB upload; 1.8-3.9 s call -> first event on a snapshot-restored
  deployed app, first hit 10.5 s while creating the snapshot). A container is
  reused for the files it holds in a group, so startup is billed per
  container, not per file. `--deployed` / `REUSE_DEPLOYED=1` is a read path
  that runs on a deployed app if one already exists and prices startup at the
  4 s snapshot constant instead of 16 s; `--dry-run` and the summary agree, and
  both note the 10 s scaledown idle a deployed app bills after its last call.
  reuse-server is local-only and never meant to be deployed: `reuse deploy`
  refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; do not deploy.
  `scaledown_window=10` idle billing is not in the model: a deployed app stays
  billed for up to 10 s after its last call.
- Output size: 2-channel 48 kHz GB/hour - wav 1.38, flac 0.38, mp3 0.06,
  m4a 0.06, mp4 0.09, opus 0.06, ogg 0.06 - scaled by `channels / 2` and (for
  wav/flac/ogg) `rate / 48000`; a warning fires above 20 GB.

Convert audio hours to GPU hours with the RTF (GPU seconds per audio second),
then to dollars at $1.99/h for L40S (×1.05 for CPU/RAM):

    GPU hours = audio hours x RTF          cost = GPU hours x $1.99 x 1.05

| settings | RTF | 10 h audio | 50 h audio |
|---|---|---|---|
| wideband, stereo, 48 kHz, context-padded default | 0.065 | ~0.65 GPU-h, ~$1.4 | ~3.3 GPU-h, ~$6.8 |
| `--mono` (48 kHz), context-padded default | 0.033 | ~0.33 GPU-h, ~$0.7 | ~1.6 GPU-h, ~$3.4 |
| band-limited (`--sr 0` picks 32 kHz) or `--preset fast`, stereo, context-padded default | 0.048 | ~0.48 GPU-h, ~$1.0 | ~2.4 GPU-h, ~$5.0 |
| `--mono --sr 0` (typical speech archive, 32 kHz mono), context-padded default | 0.024 | ~0.24 GPU-h, ~$0.5 | ~1.2 GPU-h, ~$2.5 |
| `--amp none` (fp32), stereo, 48 kHz, context-padded default | 0.073 | ~0.73 GPU-h, ~$1.5 | ~3.7 GPU-h, ~$7.7 |
| explicit `--hop` (Hann 50 % overlap), stereo, 48 kHz | 0.096 | ~0.96 GPU-h, ~$2.0 | ~4.8 GPU-h, ~$10.0 |

These come from the measured RTF table in `docs/performance.md` and
`batch_cost.py`: 32 kHz is 0.73x of 48 kHz, fp32 is 1.12x, and mono is 0.5x
(channels run sequentially); the context-padded default prices at 0.682 of the
50 % table (30 s window, 4 s context each side, 22 s hop). `--sr 0` is the
default - the rate comes from the content, so wideband files run at their own
rate (the estimate assumes 48 kHz) and band-limited ones at 32 kHz. These are
calibrated to the Dec 26-27 sm_89-only kernels on L40S (SM89): measured
production on current main `17ad3df5`: 600 s stereo GPU pass 39.5 s at the
default context-padded 30/22 windowing = 0.066 GPU-only RTF (0.682 of the
50 % table -> 0.096 stereo at 50 % overlap); 600 s mono GPU pass 19.8 s =
0.033 GPU-only, matching `MONO_FACTOR = 0.5`. The current end-to-end 600 s
numbers (real CLI, 2 runs each) are 37.62 s / $0.0217 mono and 63.42 s /
$0.0367 stereo; the Dec 25 REUS-78 baseline was 43.3 s / $0.0242 mono (GPU
pass 25.1 s) and 64.05 s / $0.0344 stereo (GPU pass 45.5 s); explicit
`--hop 15` on that branch measures 56.1 s / $0.0312 mono and 99.3 s / $0.0577
stereo (REUS-73); with the REUS-77 wall-overhead changes the REUS-74 config
measures 44.3 s / $0.0242 mono and 66.2 s / $0.0364 stereo in batch mode
(4-run means; server-side elapsed 22.2 s / 44.1 s, outputs byte-identical).
H100 (SM90) falls back to
the stock path (the sm_89-only kernels do not load there) and costs about
twice as much, so stay on the L40S default.

Every finished manifest entry also records the measured `gpu_s` and `audio_s`
with its bucket (`rate`, effective `channels`, `amp`, `overlap`, `cpu_s`), plus
the loudness report fields when `--loudness` was used, and the batch `--json`
summary adds `estimated_gpu_seconds` (model GPU + CPU/encode seconds, matching
measured `gpu_seconds`), `estimated_model_gpu_seconds`, `estimated_cpu_seconds`,
`estimate_ratio` (measured `gpu_seconds` / `estimated_gpu_seconds`, 0 when
unknown), `gpu_only_seconds`, `cpu_seconds`, `rtf_gpu` (GPU-only seconds per
audio second), `loudness_target`, `true_peak_target`, `input_lufs`,
`output_lufs`, `input_tp_dbtp`, `output_tp_dbtp`, `loudness_files`,
`loudness_ok`, `loudness_warnings` and
`distinct_containers` (containers started; `containers` counts calls). The
GPU-only/CPU split keeps short clips honest: startup and per-file CPU work
dominate a few-second clip, so `rtf` (which includes them) is much higher than
the steady-state RTF table while `rtf_gpu` and `estimate_ratio` show the
model's accuracy. After a
real run, `reuse calibrate [DIR] [--json]` reads `.reuse-batch.json` manifests
under DIR (default `./enhanced` if it exists, else cwd), aggregates actual RTF
by bucket, compares it with `batch_cost.rtf_at` (normalizing by channels, amp,
the recorded `overlap`, and subtracting the recorded `cpu_s` when present so
actual RTF is GPU-only), and prints a table plus suggested `RTF_48K`
constants. It is offline (no GPU, no network), skips old manifests without
actuals, exits 0 with "no data" when there is nothing usable (exit 2 only for
a missing DIR), and never edits `batch_cost.py` automatically - apply suggested
constants by hand after review.

Wall-clock time is not the GPU time. Add the startup (16 s per container on
`modal run`; measured 8.8 s call -> first event ephemeral with a small upload,
1.8-3.9 s snapshot-restored deployed) plus per-file CPU work (1.2 s + 2.5
ms/audio-s for FLAC), and divide only the GPU work by `--parallel N` - and do
not promise N-fold: measured wall-time gains are about 1.0x-1.5x on skewed
durations, better on uniform batches. Every parallel container pays its own
startup; a call that reuses an idle container within `SCALEDOWN_S = 10` s is
billed its measured wall instead of a second startup. For repeated batches,
`--deployed` (or `REUSE_DEPLOYED=1`) is a read path that uses a deployed app's
GPU memory snapshot if one already exists (startup priced at 4 s instead of
16 s) and falls back to ephemeral with one note if the app is not deployed.
reuse-server is local-only and never meant to be deployed: `reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; do not deploy.

The GPU line is most of the bill, but not all of it: Modal also bills CPU and
RAM while the container runs (the model folds this in as ×1.05), and egress
when results are downloaded (roughly $0.04/GiB at list prices; check
modal.com/pricing). That is noise for a normal run and worth mentioning for
multi-dozen-hour lossless archives.

The Starter plan includes $30/month of compute, about 15 L40S GPU hours. If
the estimate approaches or exceeds that, say so before launching.

Always show the estimate (GPU hours, wall time, dollars) and get a yes before
starting the full batch.

## Canary, then launch

Run one file first, preferably the hardest one (longest, noisiest, oddest
format), and ask the user to A/B it before the full run. One file costs cents;
a bad setting across 50 hours costs the whole archive.

Then launch the batch with the hygiene flags:

```bash
reuse enhance recordings/ --out-dir enhanced/ --skip-existing --parallel 4 --preserve-tree
```

- `--skip-existing` is not optional for big batches. The `.reuse-batch.json`
  manifest records each file's resolved path, settings hash (including the
  pipeline version), input size/mtime, output name and output size; done
  entries also record the measured per-file `gpu_s` and `audio_s` with the
  bucket (`rate`, effective `channels`, `amp`, `overlap`, `cpu_s`), additive
  fields that old manifests simply lack. An interrupted run resumes, and a changed setting or
  upgraded pipeline re-runs instead of silently keeping stale output. A
  corrupt manifest is copied to `.reuse-batch.json.bad` and never trusted; with
  no manifest at all, `--trust-existing` lets `--skip-existing` vouch for
  existing outputs and anchors them into a fresh manifest.
- The output folder is single-writer: `out_dir/.reuse-batch.lock` refuses a
  second concurrent run (exit 2); a lock whose same-host owner is gone is
  broken automatically, a live same-host holder is never broken on age, a lock
  from another host is broken after 12 h, and an empty or corrupt lock after a
  60 s grace. Results are written to per-process `.part.<pid>` files
  and renamed only when every chunk arrived; `.part` files are swept on
  success, failure and Ctrl-C. Ctrl-C exits 130, prints the summary, and
  `--json` reports `"cancelled": true`.
- `--parallel N` runs each file as its own streamed `run_stream` call on a
  bounded thread pool of N workers (`max_containers=N`, capped at 10 - Modal's
  Starter plan allows 10 concurrent GPUs). A slow file never blocks the others,
  memory stays bounded by N files, and `--progress` works in parallel. It is
  faster, not cheaper: every extra container pays its own startup, though a
  call that reuses an idle container within `SCALEDOWN_S = 10` s is billed its
  measured wall instead of a second startup. Measured wall-time gains are
  about 1.0x-1.5x on skewed durations, better on uniform batches - never
  promise N-fold. Use 4-8 for multi-hour archives; skip it for small ones,
  where startup dominates.
- `REUSE_BATCH_MB` (default 256, a float; 0 = one file per call) is the
  per-container input budget: files are packed in order into groups whose
  total input bytes stay within it, and each group goes to one container call.
  A single file larger than the budget is sent whole with a warning; if the
  budget forces one file per group in serial mode, the run notes it is starting
  one container per file - raise it to share one warm container.
- `--out-ext`: FLAC is the lossless default; `wav`, `mp3`, `m4a` and `mp4` are
  also available. For many-dozen-hour speech archives, m4a or mp3 keeps disk
  and egress sane unless the user asked for lossless. `mp4` keeps a video's
  picture (needs a video stream; errors on audio-only input); video inputs with
  an audio-only `--out-ext` get a note that only the enhanced audio is kept.
- `--preserve-tree` mirrors nested input folders so same-named files from
  different subfolders do not collide. Output names are de-duplicated with
  `-1`, `-2` on the filesystem's own case/Unicode-folded name. Previous outputs
  (`*.enhanced.*`, or inside a folder holding `.reuse-batch.json`) are skipped
  with one note.
- For a big archive or repeated runs, `--deployed` (or `REUSE_DEPLOYED=1`) is a
  read path that uses a deployed app's GPU memory snapshot if one already exists
  (measured 1.8-3.9 s call -> first event vs 8.8 s ephemeral; Modal snapshots
  are per worker type, so the first few calls of a fresh deployment may each
  create one, 10-17 s), and the cost model prices startup at 4 s instead of
  16 s. reuse-server is local-only and never meant to be deployed: `reuse
  deploy` refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; do not
  deploy. `reuse deploy --stop` stops an existing deployment (a deployed app
  bills up to 10 s scaledown idle after its last call).
- Batch-only flags (`--out-ext`, `--skip-existing`, `--preserve-tree`,
  `--trust-existing`) are a usage error in single-file mode; `--parallel` there
  is a note. `--force` is the single-file overwrite guard (an existing OUTPUT is
  refused without it).

## Drop folder and Finder Quick Action

For an ongoing stream of recordings, `reuse watch <folder>` polls the folder
(stdlib only) and runs each wave of new audio/video files through the batch
path - one batch call per wave (one container per wave by default; `--parallel`
passes through), outputs in `<folder>/enhanced` or `--out-dir`. It waits until
a file's size and mtime stay unchanged for `--settle` seconds (default 1.0)
before picking it up, skips partial files (`*.part`, `*.tmp`, `*.crdownload`,
...), hidden files, previous outputs and files whose `<stem>.enhanced.<ext>`
already exists, and forwards `--preset`, `--sr`, `--window`, `--hop`, `--amp`,
`--gpu`, `--mono`, `--no-silence-skip`, `--out-ext`, `--parallel`, `--progress`,
`--deployed`, `--loudness` and `--true-peak`. `--once` does one pass and exits with the batch status;
without it, Ctrl-C stops cleanly (exit 130). A failed file is not retried until
it is replaced or changed. On macOS, `reuse quick-action install` adds the
Finder Service "Enhance Audio with reuse" (calls the installed `reuse enhance`
on selected files, writing `<stem>.enhanced.flac` or `.mp4` next to each input
and skipping existing outputs); `reuse quick-action uninstall` removes it.
Non-macOS systems get a clear "macOS-only" error (exit 2).

## Verify the run

- The batch summary reports throughput and cost from measured container-seconds
  (e.g. `2.0 audio-min in 65 s (1.8x realtime) · L40S ~$0.04`). Compare it with
  the estimate. `--json` gives the summary as one JSON object on stdout:
  `out_dir`, `done`, `failed` (excludes cancelled files), `seconds`, `gpu`,
  `cost_usd`, `audio_seconds`, `gpu_seconds`, `container_seconds`,
  `throughput`, `rtf` (GPU seconds per audio second; the human `x realtime` is
  its reciprocal), `gpu_only_seconds` (measured GPU-only seconds: `gpu_seconds`
  minus recorded per-file CPU/encode time), `cpu_seconds` (measured CPU/encode
  seconds), `rtf_gpu` (`gpu_only_seconds` / `audio_seconds`),
  `estimated_gpu_seconds` (the model's total GPU-seconds for the files in this
  run, including per-file CPU/encode work so it matches measured `gpu_seconds`),
  `estimate_ratio` (measured `gpu_seconds` / `estimated_gpu_seconds`, 0 when
  the estimate is unknown), `estimated_model_gpu_seconds` (the model's GPU-only
  part), `estimated_cpu_seconds` (the model's CPU/encode part),
  `loudness_target`, `true_peak_target`, `input_lufs`, `output_lufs`,
  `input_tp_dbtp`, `output_tp_dbtp`, `loudness_files`, `loudness_ok` (true
  when every non-skipped file met the target under the ceiling, false when any
  did not, null when `--loudness` was off or all files were skipped),
  `loudness_warnings` (count of files with `loudness_ok: false`; null/0 when
  `--loudness` was not used), `failed_files`, `skipped`, `retried`, `containers` (container
  calls), `distinct_containers` (containers started, matching the dry-run's
  `containers`), `deployed`, `cancelled`, `cancelled_files`, `youtube`, plus
  `error` on an early failure. Early exits still emit the JSON object. When
  `--loudness` is on, the summary also prints one `loudness:` line (files,
  energy-weighted input -> output LUFS, max true peak vs target) and a warning
  line when any file did not reach the target under the ceiling.

The `youtube` field lists each link passed to `reuse enhance` with `url`,
`title`, `kind`, `id`, `videos`, `downloaded`, `skipped`, `truncated` and
`failed` (objects with `url`, `title`, `error`); it is `[]` for local batches.
Download failures also appear in `failed_files` keyed by the video URL and
count in `failed`.
- `ffprobe` a couple of outputs: duration, rate and channels should match the
  inputs (cropped length when `--start/--end` was used).
- A/B at least the canary file again. Enhancement is not gain-invariant, so
  also make sure the level matches the input.

## YouTube links in a batch

`reuse enhance <url>` takes a single video, playlist or channel link (or a bare
11-character video id) and runs it through the same batch pipeline: one
container per group, `[i/N]` progress, manifest, `--out-dir`, `--skip-existing`,
`--parallel`, `--deployed` and `--json`. Outputs are named from the sanitized
video title (`<title>.enhanced.<ext>`, falling back to the video id),
de-duplicated with `-1`/`-2` when titles collide. Audio is downloaded by
default; `--out-ext mp4` downloads the video and keeps the picture. Playlists
and channels resolve first (up to 300 entries, with a note when truncated);
local files and links can mix in one batch. Downloads go to a temp folder that
is cleaned up on exit, failure or Ctrl-C.

`--skip-existing` checks the manifest by the video's canonical URL before
downloading, so a finished video is neither downloaded nor enhanced again;
changing settings or deleting the output re-runs it. `--dry-run` resolves
metadata only (no download) and estimates from the reported durations
(assuming stereo 48 kHz until downloaded). A failed download in a playlist is
reported and counted in `failed`/`failed_files` (keyed by the video URL) while
the rest continues; if every download fails the command exits 2 without
launching a container. yt-dlp is an optional extra:
`pip install "reuse-server[youtube]"` (or `pip install yt-dlp`); when it is
missing or YouTube asks for a bot check, the native `blood-yt` downloader
takes over automatically (build it once from a repo checkout with `reuse
youtube-setup`; no sudo, keychain or password prompts; `blood/yt` is not in
the wheel, so uvx/uv tool installs need a clone for this step). The shared
`youtube.py` adapter gives the CLI the same bounded retry, readable errors,
`REUSE_YT_BACKEND=blood` option and advanced `REUSE_YT_COOKIES` /
`REUSE_YT_COOKIES_FROM_BROWSER` session as the console.

## Web console batch and YouTube

The local console is `reuse web` (binds `127.0.0.1` only, no token); it is the
supported console and reuse-server is local-only and never meant to be
deployed. The console's queue runs more than one file as one batch job through
the local batch API (`POST /batch`, `POST /batch/{id}/upload?index=N`,
`POST /batch/{id}/start`, `GET /batch/{id}`, `GET /batch/{id}/file/{i}/result`,
`POST /batch/{id}/cancel`, `DELETE /batch/{id}`), one CLI batch invocation on
one warm container. The deployed console is disabled by default (`reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly) and must not be used to
expose a public endpoint; if you ever opt in, `reuse deploy --web --token TOKEN`
(or `REUSE_WEB_TOKEN=... reuse deploy --web`) deploys the page and the full
batch/YouTube API behind token auth (`X-Reuse-Token`, `Authorization: Bearer`,
`?token=` or the `reuse_token` cookie; the server refuses to serve without a
token and returns `401` on a missing/wrong one). Deployed batches run as one
`Enhance.run_web_batch` call
on one GPU container, with inputs/outputs persisted on the `reuse-results`
Volume at `/results/batches/{batch_id}/` so results survive container
restarts; YouTube downloads stage under `/results/yt/{ingest_id}/` and join a
batch slot with `POST /batch/{id}/ingest`. `GET /results` lists past jobs and
batches with download links and `DELETE /results/{id}` removes one; finished
results expire after `REUSE_RESULT_TTL_HOURS` (default 24, `0` disables;
cleanup runs on new jobs/batches, `POST /store/clear`, `GET /results` and in
the GPU container's `run()`, and also removes finished YouTube downloads/ingest
records and their `/results/yt/{id}` staging dirs). Batches accept
`callback_url` (http/https): the host must resolve to a public address
(loopback/private/link-local/multicast/reserved and IPv4-mapped IPv6 targets
are rejected; local tests can opt in with `REUSE_ALLOW_LOOPBACK_CALLBACKS=1`),
redirects are not followed, and before each delivery attempt the host is
re-resolved and validated and the connection is pinned to the validated IP
(original `Host` header and TLS SNI), so DNS rebinding cannot bypass the
check. The server POSTs JSON with the batch id, status, result URLs, size
and error on completion/failure/cancellation, with a bounded timeout and at
most one retry; a failed delivery is retried by a later terminal `GET`.
Uploads, batch ingests and YouTube downloads are capped atomically within a
container (`REUSE_MAX_FILE_MB` default 512, `REUSE_MAX_TOTAL_MB` default 1024,
`REUSE_MAX_STORE_MB` default 1024; Modal Dicts have no compare-and-set and the
lock is per-container, so the deployed console is intended to run as a single
web container), requests are rate-limited per token/IP
(`REUSE_RATE_LIMIT_RPM` default 120, `REUSE_RATE_LIMIT_BURST` default 40;
`X-Forwarded-For` is ignored unless `REUSE_TRUSTED_PROXY_HOPS` is set), and
cross-origin requests are refused unless listed in `REUSE_CORS_ORIGINS`
(same-origin by default). The endpoint is public - keep the token secret and
stop the app when done with `reuse deploy --stop`; see
[`docs/web-console.md`](../../docs/web-console.md). Per-row progress is parsed
from the CLI bar (`[i/N] ... %`),
results are served from disk with range support, "Download all (this batch)"
zips with CLI-style `-1`/`-2` naming, three consecutive failed files stop the
batch, and a reload reattaches to a live batch. The local server holds at most
1 GiB of single-job results in memory, 16 GiB of batch/download staging on
disk (`REUSE_MAX_TOTAL_MB`/`REUSE_MAX_STORE_MB`/`REUSE_MAX_INGEST_MB`), 500
files per batch, 500 waiting YouTube downloads (`REUSE_MAX_INGEST_ITEMS`) and
20 batches (oldest finished evicted, 60 s grace); YouTube downloads run at
most 3 at a time, and the batch deadline scales from total audio (floor 30
min, cap 4 h). MP4 batches need a CLI with `--out-ext mp4` (this checkout has
it; older CLIs refuse `fmt=mp4` with 400 and run video one at a time).

YouTube input: "or upload from YouTube" expands a single paste box for a
video, playlist/series or channel link; Enter splits it into Video · MP4 and
Audio only buttons. Audio only hands off native m4a (no WAV transcode) from both yt-dlp and Blood;
yt-dlp video downloads are remuxed to MP4, while the Blood backend's video
download can be mp4, webm or mkv depending on the selected codecs;
playlists/channels resolve through the shared youtube.py adapter (yt-dlp, or blood-yt first page when configured/bot-checked) with select-all/per-item checkboxes;
downloads are server-side (`POST /youtube/resolve`, `POST /youtube/download`,
`GET/DELETE /youtube/download/{id}`, `POST /batch/{id}/ingest`,
`GET /youtube/status`) and join the same batch. The CLI takes the same links
with `reuse enhance <url>` through the shared `youtube.py` adapter. yt-dlp is
an optional extra: `pip install "reuse-server[youtube]"` (or `pip install
yt-dlp`). When yt-dlp is missing or YouTube asks for a bot check, resolve and
download fall back automatically to the native `blood-yt` downloader with no
cookies and no password prompts; the YouTube panel offers a one-click **Set up
native YouTube downloader** button (or run `reuse youtube-setup` from a repo
checkout), which installs the Blood toolchain into `~/.blood` if absent and
builds `~/.cache/reuse/blood-yt` with no sudo, keychain or prompts; `blood/yt`
is not in the wheel, so uvx/uv tool installs need a clone for this step. The
deployed image has no Blood downloader or `/youtube/setup` route; its
`/youtube/status` returns only `available`, `backend`, `version`, `hint`,
`mp4` and `download_available`.
`REUSE_YT_BACKEND=blood` tries blood-yt first (`REUSE_BLOOD_YT` or `blood-yt`
on PATH, then the cached build); any blood-yt failure falls back to yt-dlp.
The downloader is fragile (one undocumented InnerTube client, no kids/live/
members-only/age-restricted videos, first playlist/channel page only, no
Windows target). `REUSE_YT_COOKIES=/path/to/cookies.txt` or
`REUSE_YT_COOKIES_FROM_BROWSER=chrome|safari|firefox|edge` gives yt-dlp a
signed-in session for age-restricted videos or as an advanced alternative (the
file wins if both are set; a missing or unreadable file errors clearly; cookie
contents are never logged). Transient bot-check/429/5xx/network failures retry
once after 1.5 s (resolve within its 120 s budget; downloads only before
progress starts);
private/unavailable/age-restricted/members-only/region-locked/not-found errors
do not retry. Playlists skip unavailable entries and report a clear error when
none are playable.

## Cost that is free, and cost that is not

Only three savings cost nothing: batching (startup paid once per container
group), one pass on dual mono (identical channels - now automatic at any
channel count), and `--sr 0` on band-limited speech (the restored band fits
below 16 kHz, measured as not audibly different). Everything else trades
something: `--parallel` buys wall time with extra startups, m4a/mp3 buys disk
and egress with lossy encoding, `--amp none` buys exact fp32 with ~12 % more
time. If a saving is not in that list, do not invent it.

Two format cases deserve a look before launching:

- More than two channels are processed per channel by default, so a 5.1 file
  costs 3x a stereo file (`channels / 2` stereo passes) unless its channels are
  identical (one pass). If the user only needs a mono deliverable, `--mono`;
  otherwise check whether the extra channels carry anything before paying for
  them.
- Video inputs in a batch keep only their enhanced audio unless `--out-ext
  mp4` (which needs a video stream and errors on audio-only input). Use
  `--out-ext mp4` when the picture has to survive.

## Config file and completions

Defaults for repeated batches can live in `~/.config/reuse/config.toml` (or
`REUSE_CONFIG=/path/to/config.toml`): keys are the long option names in
snake_case (`preset`, `sr`, `window`, `hop`, `amp`, `gpu`, `mono`,
`no_silence_skip`, `out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
`trust_existing`, `parallel`, `deployed`, `loudness`, `true_peak`, `progress`).
Explicit CLI flags win over the config file, which wins over built-in defaults;
batch-only keys (`out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
`trust_existing`, `parallel`) are ignored in single-file mode; `force`, `start`,
`end`, `dry_run` and `json` are not configurable. A missing default file is
silent, a missing explicit `REUSE_CONFIG` warns, unknown keys warn and are
ignored, and invalid TOML or out-of-range values exit 2. `reuse enhance` and
`reuse watch` both read it. `reuse completion bash|zsh|fish` prints a shell
completion script for the subcommands and flags.

## Repo checks

When changing this repo, run `python scripts/check_docs.py` (docs/skills match
`cli.py`, `batch_cost.py` and `web/dev_server.py`) and
`python scripts/check_attribution.py` (commit messages carry no attribution
trailers or agent names); the CI `guardrails` job runs both, and
`pytest tests/ -q` runs the full suite.

## Pitfalls

- Exactly two paths mean IN OUT. Two files without `--out-dir` are not a
  batch.
- `--mono` mean-mixes channels. On true stereo it destroys the image. Use it
  when the audit says dual mono, or when the user explicitly wants mono.
- `--parallel` is batch-only: on a single file it prints a note and runs one
  container. It is capped at 10 containers.
- `--sr 0` can pick 32 kHz on band-limited music. That is the point for
  speech, but not a default you should force on music.
- One bad file does not stop a batch, but one bad setting applies to all of
  it.
- `--loudness` / `--true-peak` are local post-processing on the enhanced
  output (not in the GPU cost estimate, a few seconds of local ffmpeg work per
  file); `--true-peak` without `--loudness` exits 2, and the settings hash
  includes both so changing them re-runs `--skip-existing` files.
- Never lower quality to save money silently. If you suggest 32 kHz or m4a,
  say what is lost (nothing audible for band-limited speech, a small loss for
  AAC) and let the user decide.

### Enhance flags worth knowing in batches

- `--eq PRESET` / `--eq-bands FREQ:DB,...` - local post-process EQ after the GPU pass
- `--limit N` - enhance at most the first N inputs (playlist/batch curation)
- `--min-duration S` - skip inputs shorter than S seconds
- `--name STEM` - single-file output filename stem
- `--open` - open the finished output (or batch folder) in the default app
- `reuse status <job>` / `reuse wait <job> --timeout S --json` - poll or wait for a console job
- `reuse transcript <url> --query TEXT --json` - find a phrase's timestamps in YouTube auto-subs

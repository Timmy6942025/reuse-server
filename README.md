# RE-USE Server

**NVIDIA NemotronLabs RE-USE speech enhancement on Modal GPUs.**

RE-USE is a 9.6 M-parameter SEMamba model for universal speech enhancement -
noise, reverb, clipping, bandwidth limitation and more, from 8 to 48 kHz. This
project runs it on Modal with NVIDIA's fused `mamba_ssm` selective-scan kernel,
handles files of any length with bounded memory, keeps stereo stereo, and gives
you three ways in: a `reuse` command, a local web console, and an HTTP API.

> **Local-only: never deploy.** reuse-server is meant to run on your own machine.
> `reuse web` is the local web console (binds `127.0.0.1` only); GPU jobs run
> ephemerally through `modal run` (`reuse enhance`) and stop when the command
> exits. Do not deploy it: `reuse deploy` is disabled by default and refuses
> unless `REUSE_ALLOW_DEPLOY=1` is set explicitly, and `modal deploy` is blocked
> the same way. Never create a public web endpoint. See [`AGENTS.md`](AGENTS.md)
> for the rule agents working on this repo must follow.

## Let your agent do it

Most people don't set this up by hand anymore. Paste this into your coding agent:

```
Set up RE-USE Server for me. 1. Install this repo's two skills (`reuse` and `reuse-batch`) for yourself: `npx skills add Timmy6942025/reuse-server` (if `npx` is unavailable, read `skills/reuse/SKILL.md` and `skills/reuse-batch/SKILL.md` from the repo instead). 2. Clone https://github.com/Timmy6942025/reuse-server and install it without managing a venv: `uv tool install -e .` (or `pip install -e .` in a Python 3.11+ virtualenv if uv is unavailable). 3. Run `reuse doctor` and fix whatever it flags - in particular sign in to Modal with `modal setup`; if I don't have a Modal account, stop and ask me. 4. From now on use the `reuse` skill: ask me for an audio file, run `reuse analyze` on it, suggest settings, and enhance it once I confirm. Tell me the estimated cost before starting anything that spends GPU time.
```

The skills live in this repo under [`skills/`](skills/) - they teach any agent
the CLI, the web console, the API, batch planning, cost rules and pitfalls.
To **update** the skills later (when `skills/` changes in the repo), run:
`npx skills update reuse reuse-batch -y` (or `npx skills update` to refresh
everything). `reuse update` also refreshes installed skill copies automatically
when the repo's `skills/` directory changed.

## Quick start

Sign in to Modal once (you need a Modal account with a payment method; the
Starter plan includes $30/month of free compute):

```bash
pip install modal && modal setup
```

Then run it - without installing anything, with one global install, or from a
clone:

```bash
# no checkout or environment to manage (uvx runs it isolated)
uvx --from git+https://github.com/Timmy6942025/reuse-server reuse enhance in.wav out.wav

# or keep `reuse` on PATH, isolated, without managing a venv
uv tool install git+https://github.com/Timmy6942025/reuse-server

# or from a clone
pip install -e .
reuse enhance in.wav out.wav
```

That's it - the job runs on an L40S, streams progress, and the app stops when
the command exits. You only pay for the seconds it runs.

Requirements: `ffmpeg` on PATH and a Modal account; Python 3.11+ (or `uv`, which
manages it for you). The model weights (~38 MB) download from Hugging Face on
first use.

### Staying up to date

This project ships continuously from `main`:

- `uvx --from git+...` resolves the repository's `main` branch, so it picks up
  new commits on the next run - nothing to update by hand.
- A `uv tool install` updates with `uv tool upgrade reuse-server` (an editable
  install reflects the checkout's changes directly).
- A clone or editable install updates with `reuse update` (fast-forward
  only - it refuses when there are local changes; `reuse update --check`
  reports staleness without touching anything: exit 0 current, 1 behind,
  2 error; it also refreshes installed skill copies when `skills/` changed).
  Then `pip install -e .` if dependencies changed.
- `reuse --version` prints the package version plus the checkout's commit
  (`0.1.0+dcd118b`, or `.dirty` with local changes) - compare it with the
  latest commit on GitHub to know whether you are current.

## The `reuse` CLI

```bash
reuse enhance in.wav out.wav                       # adaptive rate, stereo, bf16, context-padded chunks
reuse enhance in.wav out.wav --preset quality      # adaptive rate + 24 s context-padded windows
reuse enhance in.wav out.wav --preset fast         # 32 kHz, auto windows, ~1.4x cheaper
reuse enhance in.wav out.wav --start 12 --end 42   # enhance only 12-42 s
reuse enhance talk.mp4 out.mp4                     # video in: enhanced audio back into the video
reuse enhance in.wav out.wav --amp none            # exact fp32 (~12 % slower)
reuse enhance in.wav out.wav --loudness -16        # normalize to -16 LUFS, true peak -1 dBTP
reuse analyze in.wav                              # inspect a file, suggest settings (local, free)
reuse analyze recordings/ --json                   # folder audit: buckets, dual mono, JSON
reuse calibrate enhanced/                          # compare recorded GPU-seconds with the cost model (local)
reuse deploy                                      # disabled by default (local-only); requires REUSE_ALLOW_DEPLOY=1
reuse deploy --web --token TOKEN                  # disabled by default; public console, requires REUSE_ALLOW_DEPLOY=1
reuse deploy --stop                               # stop a deployed app if one exists
reuse doctor                                      # check ffmpeg, Modal sign-in, bundled engine
reuse web                                         # local web console (from a checkout)
reuse watch ~/Dropbox/recordings                   # watch a folder; new files -> recordings/enhanced/
reuse quick-action install                         # macOS Finder Quick Action: Enhance Audio with reuse
reuse youtube-setup                                # build the native YouTube downloader (from a checkout; no password prompts)
reuse completion bash                              # shell completions: bash | zsh | fish
reuse enhance recordings/ --dry-run                # plan + cost estimate, launch nothing
reuse enhance in.wav out.wav --deployed            # run on the deployed app (snapshot startup)
reuse enhance "https://youtu.be/dQw4w9WgXcQ"       # YouTube video/playlist/channel -> enhanced audio
reuse enhance "https://youtu.be/dQw4w9WgXcQ" --out-ext mp4  # keep the picture
```

| option | default | |
|---|---|---|
| `--preset quality\|fast` | - | shortcut for rate (quality also pins 24 s context-padded windows) |
| `--sr` | 0 | processing rate; `0` (default) picks it from the content: the file's rate, or 32 kHz for band-limited input |
| `--window` / `--hop` | auto / auto | window per pass; by default context-padded chunks (30 s window, 4 s context each side, 8 s crossfade, 22 s hop = 1.364 passes, balanced edge keeps). An explicit `--hop` selects Hann overlap-add with that hop (default window/2 = 50 % overlap) |
| `--amp` | bf16 | `bf16` (fast) or `none` (exact fp32) |
| `--gpu` | L40S | `L40S` (best value) or `H100` |
| `--mono` | off | mix to mono instead of per-channel |
| `--start` / `--end` | full file | crop, in seconds |
| `--force` | off | single file: overwrite an existing OUTPUT (without it an existing output is refused) |
| `--json` | off | machine-readable result on stdout (progress stays on stderr) |
| `--progress` | off | keep the live progress bar even when stderr is not a terminal (for UIs that parse it) |
| `--deployed` | off | run on a deployed app if one exists (reuse-server is local-only and never deployed by default); `REUSE_DEPLOYED=1` does the same; falls back to ephemeral `modal run` when the app is not deployed |
| `--loudness LUFS` | off | opt-in loudness normalization of the enhanced output to an integrated target (-70 to -5 LUFS, e.g. `-16` for podcasts, `-14` for streaming) |
| `--true-peak dBTP` | -1.0 | true-peak ceiling for `--loudness` (-9 to 0 dBTP; requires `--loudness`) |

The output format follows the output extension: `flac` (lossless default),
`wav` (f32), `mp3`, `m4a` (AAC) - and `mp4`, which copies the picture of a video
input and replaces its sound with the enhanced audio (it errors if the input
has no video). Encoder ceilings are checked before the GPU pass: `mp3` takes at
most 2 channels / 48 kHz, `m4a` and `mp4` at most 8 channels / 96 kHz, and
`flac` at most 8 channels; a source rate the lossy encoder does not accept is
snapped to the nearest supported rate. Two
paths mean INPUT OUTPUT; a folder, more than two paths, `--out-dir` or a
YouTube link mean a batch (in a batch, `--out-ext` picks the format, including
`mp4`).

### Loudness and true-peak

`--loudness LUFS` is opt-in and runs locally after the GPU pass (single file,
batch, watch and YouTube batches): it measures the enhanced output with
ffmpeg's `ebur128` (integrated loudness + true peak), applies a linear gain
(`volume={gain}dB`) and, when the true peak would exceed the ceiling, a
4x-oversampled `alimiter` at `--true-peak` (default `-1.0` dBTP; range -9 to 0
dBTP). It re-measures and retries up to 8 times, adjusting gain and limiter
headroom, until the output is within 0.3 LU of the target and at or under the
true-peak ceiling. The ceiling is enforced on the written output: if the
limiter cannot bring the measured true peak under `--true-peak`, the file
fails with an error instead of writing an out-of-spec result. When the target
is not reachable under the ceiling for the content (for example `-5` LUFS with
a `-9` dBTP ceiling on high-crest audio), the loudest ceiling-compliant result
is kept and reported with `loudness_ok: false`, `loudness_warning` and the
achieved values (a warning is printed), rather than silently missing the
target. Lossless outputs stay lossless (`flac` / `wav` f32); lossy outputs
(`mp3`, `m4a`, `mp4` audio, `ogg`, `opus`) are re-encoded in the same format at
the probed audio-stream bitrate (for `mp4`, the audio stream's bitrate, not
the container's video+audio bitrate), and `mp4` copies the video stream
untouched. Silent or sub-400 ms outputs are skipped
(`loudness_skipped: "silent"`, `loudness_ok: null`). `--true-peak` without
`--loudness` is a usage error (exit 2). The single-file `--json` adds the
loudness report fields (`input_lufs`, `input_tp_dbtp`, `output_lufs`,
`output_tp_dbtp`, `loudness_target`, `true_peak_target`, `loudness_gain_db`,
`loudness_limited`, `loudness_attempts`, `loudness_skipped`, `loudness_ok`,
`loudness_warning`), and the batch manifest records the same per-file fields.
The batch summary prints one `loudness:` line and `--json` adds
`loudness_target`, `true_peak_target`, `input_lufs`, `output_lufs`,
`input_tp_dbtp`, `output_tp_dbtp`, `loudness_files`, `loudness_ok` and
`loudness_warnings` (energy-weighted mean loudness, max true peak, whether
every non-skipped file met the target under the ceiling, and the count that
did not). The settings hash includes `loudness` and `true_peak`, so changing
the target re-runs `--skip-existing` files.

### Content checks

`reuse analyze` and `reuse enhance --dry-run` run a local, free speech vs
non-speech heuristic on the analyzed audio (25 ms frames, speech-band energy,
spectral flatness, harmonicity and either 2-8 Hz envelope modulation or
speech-like spectral dynamics - frame-to-frame spectral flux, which catches
short words and continuous speech; `analyze` covers up to 120 s, dry-run up to
30 s per file and samples above 50 files). `analyze` prints a `content:` line
(speech %, speech seconds, non-speech seconds, analyzed seconds) and a
`warning:` line when the file is mostly non-speech (under 25 % speech-like),
has no detectable speech (clips of at least 1 s; shorter clips are not flagged
as "no speech"), or has an audible non-speech intro/outro at least 1 s long
(median edge level above -55 dBFS and the edge is not speech-like; silent
edges are not flagged). Warnings suggest a `--start`/`--end` crop when one is
available; a suggested crop always covers every detected speech segment
(bounds are rounded outward to 0.1 s) and never cuts detected speech
(spread-out speech is warned about without a crop).
`analyze --json` adds `speech_ratio`, `speech_seconds`, `non_speech_seconds`,
`speech_start_s`, `speech_end_s`, `speech_segments`, `analyzed_seconds`,
`content_warning` and `suggested_crop` to each row. Without `--json`,
`--dry-run` prints `warning: <name>: <message>` lines to stderr and a
`content: N file(s) checked, M flagged` summary to stdout; `--json` adds
`content_checked`, `content_sampled` and `content_warnings` (objects with
`file`, the speech metrics, `suggested_crop` and `message`). The heuristic is
advisory: RE-USE is a speech enhancer and may silence music, rain or noise.

### Batches

```bash
reuse enhance recordings/ --out-dir enhanced/                    # a whole folder, recursively
reuse enhance a.wav b.wav c.wav                                  # several files: batch to ./enhanced
reuse enhance recordings/ --out-dir enhanced/ --out-ext wav      # flac (default) / wav / mp3 / m4a / mp4
reuse enhance recordings/ --out-dir enhanced/ --skip-existing    # resume an interrupted batch
reuse enhance recordings/ --out-dir enhanced/ --skip-existing --trust-existing  # trust outputs from an older run
reuse enhance recordings/ --out-dir enhanced/ --preserve-tree    # mirror sub-folders
reuse enhance recordings/ --out-dir enhanced/ --parallel 4       # up to 4 files at once on 4 containers (cap 10)
reuse enhance recordings/ --out-dir enhanced/ --progress         # live bar even when stderr is not a TTY
```

Several inputs or a folder switch to batch mode automatically; `--out-dir`
defaults to `./enhanced`. Batch-only flags are rejected in single-file mode:
`--out-ext`, `--skip-existing`, `--preserve-tree` and `--trust-existing` are a
usage error (exit 2), while `--parallel` prints a note that it is batch-only
and runs one container. `--force` is the single-file overwrite guard (an
existing OUTPUT is refused without it, and `dst == src` or a folder destination
is always refused); `--trust-existing` has no effect without `--skip-existing`.

Every file in a batch shares **one container per group**: model load, CUDA
init and kernel JIT are paid once for the files the container holds, not once
per file - that is where the savings come from, and they matter most for short
files (startup is 16 s in the cost model; measured 8.8 s call -> first event
ephemeral with a small upload, 1.8-3.9 s snapshot-restored deployed (optional, disabled by default); a
10-minute stereo 48 kHz file is ~39 s of GPU time at the default context-padded
windowing (0.096 × 0.682 × 600 s)). `REUSE_BATCH_MB` (default 256, a float;
`0` = one file
per call) is the **per-container input budget**: files are packed in order
into groups whose total input bytes stay within it, and each group goes to one
container call. A single file larger than the budget is sent whole (with a
warning that memory will spike); if the budget forces one file per group in
serial mode, the run prints a note that it is starting one container per file
- raise the budget to share one warm container. Results stream back from the
container in 8 MB chunks (`("chunk", name, index, total, data)`), so the
client writes results to disk as they arrive and the server reads each result
back from disk rather than holding it in RAM. `run_batch` keeps its signature
and event/chunk protocol; `index_offset` and `files_total` are additive
parameters for sharded calls, and the per-file `done` event carries `size`,
`format` and `gpu_s`.

Outputs are `<stem>.enhanced.<ext>` (lossless FLAC by default; `--out-ext`
also takes `wav`, `mp3`, `m4a` and `mp4`), de-duplicated with `-1`, `-2`
suffixes on the name the filesystem will see (Unicode NFC + case folding, so
macOS/Windows case collisions cannot share one output). `--preserve-tree`
mirrors nested input folders. Previous outputs (`*.enhanced.*`, or anything
inside a folder holding a `.reuse-batch.json` manifest) are skipped with one
note. Video inputs in a batch keep only their enhanced audio unless
`--out-ext mp4`, which copies the picture and replaces the sound (it needs a
video stream and errors on audio-only input); choosing an audio-only format
for video inputs prints a one-line note suggesting `--out-ext mp4`.

One bad file does not stop the batch. Before any container starts, a local
pre-flight probes every file: unreadable files, empty files, invalid crops and
over-long output paths are recorded failed locally (an all-invalid batch exits
2 with "every one of the N input file(s) cannot be enhanced"). Transport and
container failures get one retry pass; local write errors, server-side
per-file errors and auth/config errors are never retried, and an auth error
aborts the batch instead of burning more startups. Each result is written to a
per-process `.part.<pid>` file and renamed into place only after every chunk
arrived - done means complete, and a short stream is recorded failed and
retried. `.part.<pid>` files are swept on success, failure and Ctrl-C.

The output folder is single-writer: `out_dir/.reuse-batch.lock` (pid, host,
started) refuses a second concurrent run with exit 2 and a clear message; a
lock whose same-host owner is gone is broken automatically, a live same-host
holder is never broken on age, a lock from another host is broken after 12 h,
and an empty or corrupt lock after a 60 s grace.
`.reuse-batch.json` records each finished file under its resolved absolute
path (legacy relative keys still read), with the settings hash (including the
pipeline version, so upgrading invalidates old outputs), the input size/mtime,
the output name and the output size. Done entries also record the measured
per-file `gpu_s` and `audio_s` plus the bucket metadata (`rate`, effective
`channels`, `amp`); these are additive, so old manifests still read and
`reuse calibrate` can use them offline. Flushes merge with a fresh read under
the lock (every 25 records, at group boundaries and at exit) and prune entries
whose input is gone or whose output name no longer matches this run. A corrupt
manifest is copied to `.reuse-batch.json.bad` with a warning and never
trusted. `--skip-existing` skips a file only when the manifest says `done`,
the settings hash, input size/mtime and output name match, and the output size
matches; with no manifest at all, `--trust-existing` lets `--skip-existing`
vouch for existing outputs and anchors them into a fresh manifest.

`--parallel N` runs each file as its own streamed `run_stream` call on a
bounded thread pool of N workers (`max_containers=N`, capped at 10 - Modal's
Starter plan allows 10 concurrent GPUs - with a note when clamped). A slow
file never blocks the others, memory stays bounded by `parallel` files, and
`--progress` works in parallel (the parseable `[i/N] ... %` prefix is
unchanged; lines add files done, overall audio %, ETA and the file name).
Overall audio % includes the in-flight file's progress and reaches 100% when
the last file finishes (no ETA is printed at completion); single-file batches
track audio % the same way.
Wall-time gain depends on how even the durations are: measured about 1.0x-1.5x
on skewed durations, better on uniform batches - never assume N-fold, and
every extra container pays its own startup, so parallel is faster but not
cheaper per file. GPU choice does not change with batching: L40S stays
cheapest per audio-hour.

**Deployed snapshot path (disabled by default).** reuse-server is local-only and
never meant to be deployed. `reuse deploy` refuses with an error unless
`REUSE_ALLOW_DEPLOY=1` is set explicitly, and `modal deploy modal_app.py` is
blocked the same way. `reuse deploy --stop` always works to stop an existing
deployment. If a deployment already exists, `reuse deploy` runs
`modal deploy modal_app.py` (prints the app id and URL) and
`reuse deploy --web --token TOKEN` (or `REUSE_WEB_TOKEN=... reuse deploy --web`)
also enables the deployed web console; plain `reuse deploy` without a token
leaves the web endpoint disabled (`503`) so it cannot be used by strangers.
Do not deploy: use `reuse web` for the local console and ephemeral `modal run`
for GPU jobs. See [`docs/web-console.md`](docs/web-console.md) for the console,
token auth, persistence on `/results` and the security notes.
With `--deployed` (or `REUSE_DEPLOYED=1`, which the web console inherits) the
CLI calls the deployed `Enhance` class via `modal.Cls.from_name("reuse-server",
"Enhance")` instead of the ephemeral `with app.run()` context, so Modal's GPU
memory snapshot applies. Single-file runs, serial batches and `--parallel` all
use the deployed class (the base class for L40S single/serial runs, so they
share one snapshot; `--parallel` and `--gpu H100` use a `with_options`
variant); if the app is not deployed or unreachable (NotFound or connection
error) the run prints one note and falls back to the ephemeral path. Modal
snapshots are per worker type, so the first few invocations of a fresh
deployment may each create a snapshot (10.4-17.2 s to first event in a 4-call
check); once a worker type's snapshot exists, restored hits measured 1.8-3.9 s
call -> first event (first hit 10.5 s while creating the snapshot) versus
8.8 s call -> first event / 12.4 s process -> first event ephemeral. The cost
model prices deployed runs with the 4 s snapshot startup instead of 16 s
(`--dry-run` and the summary agree), and a deployed app also bills up to 10 s
scaledown idle after its last call.

Ctrl-C stops the run cleanly: open streams close (the server stops at its next
window), `.part` files are unlinked, the summary prints, `--json` emits
`"cancelled": true`, and the exit code is 130.

The summary prints throughput and cost from measured container-seconds
(`2.0 audio-min in 65 s (1.8x realtime) · L40S ~$0.04`). `--json` emits one
object on stdout (progress stays on stderr) with `out_dir`, `done`, `failed`,
`seconds`, `gpu`, `cost_usd`, `audio_seconds`, `gpu_seconds`,
`container_seconds`, `throughput`, `rtf` (GPU seconds per audio second,
matching `batch_cost.rtf_at`; the human `x realtime` is its reciprocal),
`gpu_only_seconds` (measured GPU-only seconds: `gpu_seconds` minus the
recorded per-file CPU/encode time), `cpu_seconds` (measured CPU/encode
seconds), `rtf_gpu` (`gpu_only_seconds` / `audio_seconds`),
`failed_files`, `skipped`, `retried`, `containers` (container calls),
`distinct_containers` (containers started, i.e. cold starts, matching the
dry-run's `containers`), `deployed` (true when the run used the deployed
snapshot app), `cancelled`, `cancelled_files`, `youtube` (one object per
YouTube link, empty for local batches), `estimated_gpu_seconds` (the model's
total GPU-seconds for the files in this run, including per-file CPU/encode
work so it matches measured `gpu_seconds`), `estimate_ratio` (measured
`gpu_seconds` / `estimated_gpu_seconds`, 0 when the estimate is unknown),
`estimated_model_gpu_seconds` (the model's GPU-only part),
`estimated_cpu_seconds` (the model's CPU/encode part), `loudness_target`,
`true_peak_target`, `input_lufs`, `output_lufs`, `input_tp_dbtp`,
`output_tp_dbtp`, `loudness_files`, `loudness_ok` (true when every non-skipped
file met the target under the ceiling, false when any did not, null when
`--loudness` was off or every file was skipped), `loudness_warnings` (count of
files with `loudness_ok: false`; all null/0 when `--loudness` was not used),
plus `error` on an early failure. Early exits in batch mode still emit
the JSON object (including a missing bundled engine or Modal client).

The `youtube` field lists each link passed to `reuse enhance` with `url`,
`title`, `kind`, `id`, `videos`, `downloaded`, `skipped`, `truncated` and
`failed` (objects with `url`, `title`, `error`); it is `[]` for local batches.
Download failures also appear in `failed_files` keyed by the video URL and
count in `failed`.

`--dry-run` prints the plan and cost estimate without launching anything:
per-bucket `(1 pass or N ch, rate)` breakdown with share of GPU, audio hours,
wall and cost including startup per container and CPU work, output size (with
a warning above 20 GB), content warnings (see Content checks), and notes when
`REUSE_BATCH_MB` limits parallel fan-out or `--parallel` was given for a
single file. `--json` adds `buckets`, `groups`, `parallel_effective`,
`containers`, `output_gb`, `startup_seconds`, `cpu_seconds`,
`dual_mono_files`, `deployed`, `content_checked`, `content_sampled`,
`content_warnings` and `settings.out_ext` (plus `settings.loudness` /
`settings.true_peak`, `null` unless `--loudness` / `--true-peak` is set;
loudness runs locally after the GPU pass and is not in the estimate) to the
older keys. With `--deployed`
/ `REUSE_DEPLOYED=1` the estimate uses the 4 s deployed snapshot startup
instead of 16 s and notes the 10 s scaledown idle. Dry-run buckets come from
probing each file, sampling content analysis above 50 files, pricing identical
channels (any channel count) and mono files as one pass, and pricing video
inputs by their audio stream.

### Config file

Defaults can live in `~/.config/reuse/config.toml` (override the path with
`REUSE_CONFIG=/path/to/config.toml`). Keys are the long option names in
snake_case: `preset`, `sr`, `window`, `hop`, `amp`, `gpu`, `mono`,
`no_silence_skip`, `out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
`trust_existing`, `parallel`, `deployed`, `loudness`, `true_peak`, `progress`.
Explicit CLI flags always win over the config file, which wins over built-in
defaults (`REUSE_DEPLOYED=1` still enables deployed mode). Batch-only keys
(`out_ext`, `out_dir`, `preserve_tree`, `skip_existing`, `trust_existing`,
`parallel`) are ignored in single-file mode; `force`, `start`, `end`,
`dry_run` and `json` are not configurable. A missing default file is silent,
a missing explicit `REUSE_CONFIG` prints a warning, unknown keys warn and are
ignored, and an invalid TOML file or out-of-range value exits 2 with a clear
message. `reuse enhance` and `reuse watch` both read it.

```toml
# ~/.config/reuse/config.toml
gpu = "L40S"
out_ext = "mp3"
parallel = 4
skip_existing = true
loudness = -16.0
```

### Shell completions

`reuse completion bash|zsh|fish` prints a completion script for the CLI's
subcommands and flags. Load it from your shell profile, for example:

```bash
reuse completion bash > ~/.local/share/bash-completion/completions/reuse
reuse completion zsh  > ~/.zfunc/_reuse        # with fpath=(~/.zfunc $fpath) before compinit
reuse completion fish > ~/.config/fish/completions/reuse.fish
```

### Drop folder and Finder Quick Action

```bash
reuse watch ~/Dropbox/recordings                       # watch a folder; new files -> recordings/enhanced/
reuse watch ~/Dropbox/recordings --once                # one pass over what is already there, then exit
reuse watch ~/Dropbox/recordings --out-dir ~/enhanced --out-ext mp3 --deployed
reuse quick-action install                             # macOS Finder Quick Action: Enhance Audio with reuse
reuse quick-action uninstall                           # remove it from ~/Library/Services
```

`reuse watch <folder>` polls the top level of a folder (stdlib only, no extra
dependencies) and enhances new audio/video files through the same batch path
as `reuse enhance`: each wave is one batch call (one container per wave by
default; `--parallel N` passes through), outputs land in `<folder>/enhanced`
or `--out-dir`, and the enhance flags `--preset`, `--sr`, `--window`, `--hop`,
`--amp`, `--gpu`, `--mono`, `--no-silence-skip`, `--out-ext`, `--parallel`,
`--progress`, `--deployed`, `--loudness` and `--true-peak` are forwarded. A file is picked up only after
its size and mtime stay unchanged for `--settle` seconds (default 1.0, polled
every `--interval` seconds, default 1.0), so a copy still in progress is not
sent early. Partial files (`*.part`, `*.tmp`, `*.download`, `*.crdownload`,
`*.partial`), hidden files, previous outputs (`*.enhanced.*`) and files whose
`<stem>.enhanced.<ext>` already exists in the output folder are skipped; a
failed file is not retried until it is replaced or changed. `--once` does a
single pass (waiting `--settle` seconds to confirm stability) and exits with
the batch's status; without `--once` it keeps watching until Ctrl-C, which
stops cleanly with exit 130.

`reuse quick-action install` creates the macOS Finder Service "Enhance Audio
with reuse" at `~/Library/Services/Enhance Audio with reuse.workflow` (a
Run Shell Script action that calls the installed `reuse enhance` on the
selected files, writing `<stem>.enhanced.flac` next to each audio file and
`<stem>.enhanced.mp4` next to each video, skipping outputs that already
exist). `reuse quick-action uninstall` removes it. On non-macOS systems both
print a clear "macOS-only" error and exit 2. If Finder does not list it
immediately, enable it in System Settings > Keyboard > Keyboard Shortcuts >
Services (or relaunch Finder).

### YouTube links in the CLI

`reuse enhance` also takes YouTube links - a single video, a playlist or a
channel - and runs them through the same batch pipeline (one container per
group, `[i/N]` progress, manifest, `--out-dir`, `--skip-existing`,
`--parallel`, `--deployed`, `--json`):

```bash
reuse enhance "https://www.youtube.com/watch?v=dQw4w9WgXcQ"          # audio only -> ./enhanced
reuse enhance "https://www.youtube.com/playlist?list=PL..." --out-dir enhanced/
reuse enhance "https://www.youtube.com/@SomeChurch" --out-dir enhanced/ --parallel 4
reuse enhance "https://youtu.be/dQw4w9WgXcQ" --out-ext mp4           # keep the picture
reuse enhance "https://youtu.be/dQw4w9WgXcQ" --dry-run               # metadata estimate, no download
```

A link (or a bare 11-character video id) switches to batch mode; outputs are
named from the sanitized video title (`<title>.enhanced.<ext>`, falling back to
the video id when the title has no usable characters), de-duplicated with
`-1`, `-2` when titles collide. Audio is downloaded by default and kept in
its native m4a stream (no WAV transcode, so a 10-minute video is ~10 MB
instead of ~115 MB); `--out-ext mp4` downloads the video instead and keeps
the picture. Playlists and channels resolve first (the same
`--flat-playlist` listing the web console uses, up to 300 entries with a note
when truncated); local files and links can be mixed in one batch. Downloads go
to a temporary folder that is removed when the command exits, including on
failure or Ctrl-C.

The adapter is the shared `youtube.py` module (the web console imports it
through `web/youtube.py`), so the same bounded retry (bot-check, HTTP 429,
5xx, network; one retry after 1.5 s), readable errors and automatic fallback
apply in the CLI. yt-dlp is tried first; when it is missing or YouTube answers
with its "confirm you're not a bot" check, the native `blood-yt` downloader
takes over with no cookies and no password prompts. Build it once from a repo
checkout with `reuse youtube-setup` (installs the Blood toolchain into
`~/.blood` if absent and writes `~/.cache/reuse/blood-yt`; no sudo, keychain
or prompts; `blood/yt` is not shipped in the wheel, so uvx/uv tool installs
need a clone for this step).
`REUSE_YT_BACKEND=blood` tries blood-yt first and falls back to yt-dlp;
`REUSE_BLOOD_YT` points at a specific binary. yt-dlp is an optional extra:

```bash
pip install "reuse-server[youtube]"   # or: pip install yt-dlp
```

Without either backend the command exits 2 with the install hint (and `--json`
carries it in `error`). For age-restricted or private videos the console has a
"Use my YouTube login" dropdown that auto-detects the browser the user is in -
they just sign in to YouTube there (no cookie export or devtools), and the
choice is remembered. The same is available to the CLI through
`REUSE_YT_COOKIES` / `REUSE_YT_COOKIES_FROM_BROWSER`. A failed download inside
a playlist is reported and counted in
`failed` / `failed_files` (keyed by the video URL) while the rest of the batch
continues; if every download fails the command exits 2 without launching a
container. `--skip-existing` checks the manifest by the video's canonical URL
before downloading, so a finished video is neither downloaded nor enhanced
again; changing settings or deleting the output re-runs it. `--dry-run`
resolves metadata only (no download) and estimates from the reported durations
(assuming stereo 48 kHz until downloaded). `--json` adds a `youtube` list (one
object per link: `url`, `title`, `kind`, `id`, `videos`, `downloaded`,
`skipped`, `truncated`, `failed`) alongside the existing batch fields.

### Cost model

The dry-run estimate, the batch summary and the audit script all price work
from one module, `batch_cost.py`:

- `GPU_PRICE = {"L40S": 1.99, "H100": 4.29}` $/h and `CPU_RAM_FACTOR = 1.05`
  (GPU + CPU/RAM while a container is up).
- `STARTUP_S = 16` s per container call (the `modal run` cold start; a
  conservative upper bound). Measured call -> first container event: 8.8 s
  ephemeral with a 384 KB upload (12.4 s from process launch including
  `app.run()` 3.5 s; 3 MB CLI batches imply ~10-11 s), and 21.3 s in REUS-14
  including a 55 MB upload. A deployed app with GPU memory snapshots restores
  in 1.8-3.9 s call -> first event (first hit 10.5 s while creating the
  snapshot; deploy 3.0 s cached); the deployed snapshot constant is 4 s.
  `--deployed` / `REUSE_DEPLOYED=1` switches the dry run and the batch
  summary to that 4 s constant (the ephemeral path keeps 16 s); the summary
  reports `deployed: true` and both note the scaledown idle.
  `scaledown_window=10` idle billing is not in the model: a deployed app stays
  billed for up to 10 s after its last call (measured 3 calls active ~19.4 s,
  billed L40S-equivalent 52.6 s).
- GPU seconds per stereo audio-second (`RTF_48K`, L40S SM89, bf16, 50 %
  overlap, calibrated to the Dec 26-27 sm_89 kernels (#96 + #100); see
  [Performance](#performance)):
  `48000: 0.096`, `32000: 0.070`, `24000: 0.051`, `16000: 0.033` (0.096 stereo
  at 50 % overlap = 39.3 s GPU pass for a 600 s stereo file at the default
  context-padded 30/22 windowing; mono is 0.5x, 19.8 s GPU pass for 600 s;
  the old pre-kernel measurement was 0.317 steady state / 0.327 including
  decode + FLAC encode).
  Channels run sequentially, so a mono output, a mono file or identical
  channels cost `MONO_FACTOR = 0.5` and extra channels cost `channels / 2`
  stereo passes (the table is stereo). `--amp none` costs
  `AMP_FACTOR_NONE = 1.12`. With no explicit hop the default is context-padded
  chunks (window W, context C = min(4 s, W/4) each side, hop W - 2C): a 30 s
  window has a 22 s hop, 1.364 passes = 0.682 of the 50 % table. An explicit
  hop selects Hann overlap-add and scales linearly with `(window / hop) / 2`
  (floor 0.1). A file whose duration fits in one window (including the
  automatic window for files up to 30 s) runs one exact pass, so its overlap
  factor is 0.5.
- Per-file CPU/encode work: `FIXED_FILE_S = 1.2` s + `2.5 ms` per audio-second
  for FLAC (`CPU_S_PER_AUDIO_S`: wav 0.0015, flac 0.0025, mp3 0.010, m4a 0.013,
  mp4 0.010, opus 0.010, ogg 0.0025).
- Cost: `price_seconds(container_seconds, gpu)` = container-seconds / 3600 ×
  price × 1.05. A container is reused for the files it holds in a group, so
  the estimate bills `STARTUP_S × Σ min(parallel, group size)` startups; wall
  per group is `STARTUP_S + max(longest file, group work / min(parallel, group
  size))`.
- Output size: `GB_PER_HOUR` for 2-channel 48 kHz (`wav` 1.38, `flac` 0.38,
  `mp3` 0.06, `m4a` 0.06, `mp4` 0.09, `opus` 0.06, `ogg` 0.06), scaled by
  `channels / 2` and, for wav/flac/ogg, `rate / 48000`; a warning fires
  above `OUTPUT_WARN_GB = 20` GB.
- The batch runner prices measured container-seconds: serial is each call's
  wall (at least its last server `elapsed` + `STARTUP_S`), parallel is each
  call's spawn-to-result wall (at least server `elapsed`/`gpu_s` +
  `STARTUP_S`); a parallel call that reuses an idle container within
  `SCALEDOWN_S = 10` s is billed its measured wall instead of a second
  startup. Retries add their own call. `containers` counts container calls;
  `distinct_containers` counts containers started (cold starts, matching the
  dry-run's `containers`). `audio_seconds` comes from the server's duration
  event or the local probe in every path.
- Every finished manifest entry records the measured `gpu_s` and `audio_s`
  with the bucket it ran in (`rate`, effective `channels`, `amp`, `overlap`,
  `cpu_s`), plus the loudness report fields when `--loudness` was used. The
  batch summary compares the run with the model: `--json` adds
  `estimated_gpu_seconds` (model GPU + CPU/encode seconds, matching measured
  `gpu_seconds`), `estimated_model_gpu_seconds`, `estimated_cpu_seconds`,
  `estimate_ratio` (measured `gpu_seconds` / `estimated_gpu_seconds`, 0 when
  unknown), `gpu_only_seconds`, `cpu_seconds` and `rtf_gpu` without changing
  existing fields. Separating GPU-only time from per-file CPU/encode time
  keeps short clips honest: startup and CPU work dominate a few-second clip,
  so `rtf` (which includes them) is much higher than the steady-state RTF
  table, while `rtf_gpu` and `estimate_ratio` show the model's accuracy.

`skills/reuse-batch/scripts/audit.py` is the free local pre-flight for a
folder: it probes audio-stream durations, detects identical channels at any
channel count (one pass), prices each bucket from `batch_cost.py` (per-bucket
GPU minutes and cost, archive totals including startup, CPU, wall and output
size, using the CLI's `REUSE_BATCH_MB` group count), reports unreadable files
and skips previous outputs (`--include-enhanced` keeps them). `--json` gives
the same data for scripting; flags: `--gpu`, `--mono`, `--sr`, `--out-ext`.

`reuse calibrate [DIR] [--json]` is the offline feedback loop for the model:
it scans `.reuse-batch.json` manifests under DIR (default `./enhanced` when it
exists, else the current folder), aggregates the recorded `gpu_s` / `audio_s`
by bucket (`rate`, `channels`, `amp`), compares each bucket's actual RTF with
`batch_cost.rtf_at` (scaled by channels, amp and the recorded `overlap`; the
recorded `cpu_s` is subtracted from the server's per-file `gpu_s` when present
so actual RTF is GPU-only), and prints a table (bucket, files, audio hours,
actual RTF, model RTF, ratio, suggested RTF) plus suggested `RTF_48K`
constants (audio-weighted, normalized to stereo bf16). `--json` emits the same
data (`buckets`, `suggested_rtf_48k`, `current_rtf_48k`, counts). It needs no
GPU or network. Old manifests without recorded actuals are skipped and counted;
with no usable data it prints a clear "no data" message and exits 0 (a DIR that
does not exist exits 2). It only suggests constants - it never edits
`batch_cost.py` automatically.

`reuse enhance --help` lists everything. The equivalent one-off without the
installed command is `modal run modal_app.py --input in.wav --output out.wav`.
reuse-server is local-only: ephemeral `modal run` is the only GPU path. A
deployed snapshot app is optional and disabled by default (`reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1`); `--deployed` / `REUSE_DEPLOYED=1` is a
read path that falls back to ephemeral when nothing is deployed. Stop an
existing deployment with `reuse deploy --stop`.

## Web console

`web/index.html` is a single-page console: drop audio, pick rate / GPU /
precision / channels, crop, watch live activity, A/B the input against the
enhanced result, and flip the scope between waveform and spectrogram. Drop more
than one file (or add YouTube links) and the queue runs as **one batch job**
through the local batch API - one CLI batch invocation on one warm container,
per-row progress parsed from the CLI bar, per-row download links, a "Download
all (this batch)" zip with CLI-style `-1`/`-2` naming, one cost confirmation
per batch and a batch receipt (done/failed, elapsed, ETA, audio, throughput,
cost). Three consecutive failed files stop the batch with a banner and
`Retry failed`; cancelled files show as cancelled, not as failures. A reload
mid-run reattaches to the live batch. A single file keeps the streaming
single-job path. Finished runs are kept in the browser (last 8) in a drawer
behind the logo button, protected while a batch is in flight. On the deployed
console the same drawer switches to the server-side results library
(`GET /results`), so past jobs and batches are listed from `/results` with
their download links and deleted through `DELETE /results/{id}`; the local
dev server keeps the browser-local history. The topbar **Errors** button opens
a persisted error-history panel (last 200 failures with timestamps, **Copy
all** and **Clear**); long WAV previews decode a bounded prefix (up to 120 s),
large compressed files decode at a reduced sample rate to keep the waveform
PCM under a 96 MB cap (down to 8 kHz; a 14-minute stereo file decodes at
12 kHz), the spectrogram is computed from a separate full-rate decode so its
axis still spans the full 0-24 kHz (capped at 384 MB, ~17 min of 48 kHz
stereo, before falling back to the reduced rate), two-channel waveforms are
labelled L/R, and unpreviewable files show a non-error `preview skipped`
state. The cost
estimate recomputes when the audio metadata loads, so it uses the real
duration instead of the compressed-size guess.

Queued rows can be reordered before starting with the `↑`/`↓` buttons on each
row (keyboard accessible; the order is saved across reloads). **pause** in the
queue header stops after the file that is currently running: finished results
stay downloadable, the remaining items return to the queue, and **resume**
continues them as a new batch (or a single job when one file is left, whose
result still joins the batch download, including after a reload). Pause works
for both the batch path and the single-file path, and the paused state
survives a reload. While another tab is running a batch or job, this tab
shows a notice and will not start a second run; the notice clears when the
run finishes and stays hidden (even if the tab that started it was closed
while the server batch kept going), and an Enhance pressed in the meantime
starts the queue then.

Keyboard shortcuts: `⌘/Ctrl + Enter` enhances or stops the run, `Space`
plays/pauses the monitor and `A` switches Input/Enhanced (both when no
control is focused), and `Esc` closes the runs drawer, the YouTube panel or
the shortcuts dialog. The `⌘ ↵` button in the Run dock opens the full list.
The console has a skip link, visible focus rings, screen-reader status and
progress announcements, and light/dark themes that meet WCAG AA contrast.

**The local console is `reuse web`.** It binds `127.0.0.1` only, needs no token
and is the supported console. reuse-server is local-only and never meant to be
deployed; the deployed console below is disabled by default (`reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1`) and must not be used to expose a public
endpoint.

```bash
reuse web                         # local console, real GPU jobs through your account
reuse web --stub                  # UI preview, fake backend (free, instant)
reuse web --port 9000 --passthrough out.flac  # other knobs
reuse deploy --web --token TOKEN  # disabled by default (local-only); public console, requires REUSE_ALLOW_DEPLOY=1
REUSE_WEB_TOKEN=... reuse deploy --web  # token from the environment (still requires REUSE_ALLOW_DEPLOY=1)
reuse deploy --stop               # stop a deployed app if one exists (GPU + console)
```

If you explicitly opt in with `REUSE_ALLOW_DEPLOY=1`, the deployed console
serves the same page and the full console API (single jobs, batch queue,
server-side YouTube, `/store`, `/results`) from Modal, with token auth and
results persisted on the `reuse-results` Volume at `/results`.
Open the printed console URL once with `?token=TOKEN` (it sets a cookie for the
browser UI), or send `X-Reuse-Token` / `Authorization: Bearer`. Without a token
the server refuses every request (`503`); wrong or missing tokens get `401`.
See [`docs/web-console.md`](docs/web-console.md).

**Results library and TTL:** `GET /results` lists past jobs and batches (id,
created, files, status, size, download links) and `DELETE /results/{id}`
removes one; the deployed console's history drawer uses it automatically.
Finished results expire after `REUSE_RESULT_TTL_HOURS` (default `24`; `0`
disables expiry); cleanup runs on new jobs/batches, `POST /store/clear`,
`GET /results` and in the GPU container's `run()`, and also removes finished
YouTube downloads/ingest records and their `/results/yt/{id}` staging dirs.

**Ops hardening:** the deployed API rate-limits per token/IP with a token
bucket (`REUSE_RATE_LIMIT_RPM` default `120`, `REUSE_RATE_LIMIT_BURST` default
`40`; `429` + `Retry-After`; `X-Forwarded-For` is ignored unless
`REUSE_TRUSTED_PROXY_HOPS` is set), caps uploads per file and per batch
(`REUSE_MAX_FILE_MB` default `8192`, `REUSE_MAX_TOTAL_MB` default `262144`,
`REUSE_MAX_STORE_MB` default `1024`, `REUSE_MAX_BATCH_FILES` default `500`,
enforced atomically within a container for uploads, batch ingests and YouTube
downloads; Modal Dicts have no compare-and-set and the lock is per-container,
so the deployed console is intended to run as a single web container),
refuses cross-origin requests unless listed in `REUSE_CORS_ORIGINS`
(comma-separated or `*`; same-origin by default), and bounds uploads and
handlers with `REUSE_UPLOAD_TIMEOUT_S` / `REUSE_REQUEST_TIMEOUT_S` (default
`300` s each). The local dev server supports the same env vars (rate limiting
is off by default there).

**Webhooks:** `POST /enhance` and `POST /batch` accept `callback_url` (http or
https, no credentials). The host must resolve to a public address (loopback,
private, link-local, multicast, reserved and IPv4-mapped IPv6 targets are
rejected; local tests can opt in with `REUSE_ALLOW_LOOPBACK_CALLBACKS=1`),
redirects are not followed, and before each delivery attempt the host is
re-resolved and validated and the connection is pinned to the validated IP
(original `Host` header and TLS SNI), so DNS rebinding cannot bypass the
check. On completion, failure or cancellation the server POSTs JSON with the
job/batch id, status, result URL(s), size and error, with a bounded timeout
(`REUSE_CALLBACK_TIMEOUT_S`, default `5` s) and at most one retry
(`REUSE_CALLBACK_RETRY_S`, default `0.5` s); a failed delivery is retried by a
later terminal `GET`. Record writes share one in-process lock and deletes
leave tombstones so late writers cannot resurrect deleted jobs, batches or
downloads. See [`docs/web-console.md`](docs/web-console.md) for the payload
shape.

The console offers **Sign in with Modal** - one browser authorization, no token
copying - and runs jobs through the local `reuse` CLI on this repo. Signing in
there writes the normal Modal config, so your terminal is signed in too.
`--stub` swaps the GPU for a fake backend while you work on the UI: it also
fakes YouTube resolve/download (no network or yt-dlp needed), fails any
filename containing `fail` on its first attempt (so retry and the failure
breaker can be exercised), and `--stub-tick` scales the fake progress timing.
Stub playlists accept `count=N` (1-200, default 3) for big-playlist testing;
YouTube URLs containing `fail` always fail and URLs containing `flaky` fail
once then succeed on retry.

The browser-level end-to-end tests drive the real `web/index.html` against
`web/dev_server.py --stub` in headless Chrome through the DevTools protocol
(no extra dependencies; skipped cleanly when Chrome/Chromium is absent, or set
`REUSE_CHROME` to a binary):

```bash
python -m pytest tests/test_console_e2e.py -q
```

The local server keeps at most 1 GiB of single-job results in memory, 16 GiB
of batch/download staging on disk (`REUSE_MAX_TOTAL_MB`, `REUSE_MAX_STORE_MB`
and `REUSE_MAX_INGEST_MB`), 500 files per batch, 500 waiting YouTube downloads
(`REUSE_MAX_INGEST_ITEMS`) and 20 batches (the oldest finished batch and its
temp dirs are evicted, with a 60 s grace period before a just-finished result
can go). YouTube downloads run at most 3 at a time, and a 120-item playlist
queues, restores across reloads and batches without hitting the connection
backlog. A batch's kill deadline scales from its total audio (floor 30 min, cap
4 h). MP4 batches need a CLI with `--out-ext mp4` (this checkout has it); an
older CLI refuses `fmt=mp4` with a 400 and the console runs video items one at
a time.

### YouTube input

Under the drop zone, **or upload from YouTube** expands a single paste box for
a video, playlist/series or channel link. Paste a link and press Enter: the
box splits into **Video · MP4** (keeps the picture) and **Audio only**
(enhanced audio output) buttons. A playlist or channel resolves
to its entries first - title, duration, thumbnail - with select-all and
per-item checkboxes; the chosen ones join the queue as items with their own
download progress, and a single video is added directly. Downloads run
server-side through the shared `youtube.py` adapter (`web/youtube.py` is a
compatibility shim for the console) and land in the same one-container batch
as uploaded files: audio downloads keep YouTube's native m4a stream (no WAV
transcode, ~10x smaller); yt-dlp video downloads are remuxed to MP4, while the Blood backend's
video download can be mp4, webm or mkv depending on the selected codecs; video
items batch together as MP4 when the CLI supports `--out-ext mp4` (this
checkout does; older CLIs run them one at a time). A failed download can be
retried from its row; one in progress can be cancelled. The CLI takes the same
links with `reuse enhance <url>` (see YouTube links in the CLI above).

Resolution and downloading use [yt-dlp](https://github.com/yt-dlp/yt-dlp), an
optional extra:

```bash
pip install "reuse-server[youtube]"   # or: pip install yt-dlp
```

When yt-dlp is missing or YouTube answers with its "confirm you're not a bot"
check, the console falls back automatically to the native `blood-yt`
downloader for both listing and downloading - no cookies, no password prompts.
One click on **Set up native YouTube downloader** in the local console's
YouTube panel (or `reuse youtube-setup` from a repo checkout in a terminal)
installs the Blood toolchain into `~/.blood` if absent and builds
`~/.cache/reuse/blood-yt`; it needs no sudo, keychain access or passwords.
`GET /youtube/status` on the local console reports `ready`, `blood_available`,
`blood_path`, `setup_available`, `setup_stage`, `setup_error` and
`setup_command`, and `POST /youtube/setup` starts the build in the background.
The deployed image has no Blood downloader and no `/youtube/setup` route: its
`GET /youtube/status` returns only `available`, `backend`, `version`, `hint`,
`mp4` and `download_available`, and its resolve/download routes use yt-dlp
only.

For age-restricted videos, or as an advanced alternative to the native
downloader, give yt-dlp a signed-in session with either a Netscape
`cookies.txt` file or a browser profile:

```bash
REUSE_YT_COOKIES=/path/to/cookies.txt reuse web
REUSE_YT_COOKIES_FROM_BROWSER=chrome reuse web   # chrome, safari, firefox, edge, ...
```

Both flags are passed to yt-dlp for resolving links and downloading media; if
both variables are set, `REUSE_YT_COOKIES` wins. A missing or unreadable
cookies file fails with a clear error naming the path, and cookie contents are
never logged. Transient failures - bot-check, HTTP 429, 5xx or network errors -
are retried once after a 1.5 s backoff (resolve stays within its 120 s overall
budget; a download only retries if it failed before progress started). Private,
unavailable, age-restricted, members-only, region-locked and not-found errors
are not retried. Playlists skip deleted, private or missing entries; a playlist
with no playable entries reports a clear error instead of an empty list.

The native Blood downloader can also be selected first:

```bash
REUSE_YT_BACKEND=blood REUSE_BLOOD_YT=/path/to/blood-yt reuse web
```

`REUSE_BLOOD_YT` defaults to `blood-yt` on `PATH`, then the cached build at
`~/.cache/reuse/blood-yt`. Any blood-yt failure - a missing binary, a non-zero
exit, a failed entry - falls back to yt-dlp. The downloader lives in
[`blood/yt/`](blood/yt/): a Blood 0.0.27 binary that uses the VISIONOS
InnerTube client and 10 MiB range requests, lists single videos, Shorts,
playlists and channels (`--list --json`, first page), downloads audio or video
and muxes video with `ffmpeg -c copy`. It does not work on "made for kids",
live, members-only or age-restricted videos, has no Windows target, and depends
on one undocumented YouTube client; see [`blood/yt/README.md`](blood/yt/README.md).

> **A Modal web endpoint is public.** Anyone with the URL reaches the server;
> the console token is the only gate. reuse-server is local-only and never meant
> to be deployed: `reuse deploy` and `reuse deploy --web` are disabled by
> default and require `REUSE_ALLOW_DEPLOY=1`. If you ever opt in,
> `reuse deploy --web` requires a token (`--token` or `REUSE_WEB_TOKEN`), the
> server compares it in constant time and refuses to serve without one (`503`),
> and `/health` is the only public route. Keep the token secret, use the HTTPS
> console URL, and stop the app when done: `reuse deploy --stop` (or
> `modal app stop reuse-server`). The GPU class is capped at one container
> (`max_containers=1`). The local console (`reuse web`) stays on `127.0.0.1`
> and needs no token.

## HTTP API

The deployed web function (`modal_app.py::web`) exposes the console API
with token auth (`X-Reuse-Token`, `Authorization: Bearer`, `?token=` or the
`reuse_token` cookie; `GET /health` is public):

| | |
|---|---|
| `GET /health` | `{ok, service, auth_required}` (public; `503` when no token is configured) |
| `GET /` | the console page (`?token=` sets the cookie and redirects to `/`) |
| `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=&callback_url=` | body = audio bytes, returns `{job, gpu}`; optional webhook on completion/failure |
| `GET /jobs/{id}` | live stage, progress and final metadata |
| `GET /jobs/{id}/result` | the enhanced file (409 until done) |
| `POST /jobs/{id}/cancel` | ask a running job to stop |
| `DELETE /jobs/{id}` | drop a job and its result |
| `GET /results` | past jobs and batches with status, size and download links |
| `DELETE /results/{id}` | drop a job or batch and its files |
| `GET /modal/status` | `mode: "deployed"` (hides the local Modal sign-in flow) |

The deployed console also serves the batch, store and results API below
(results on `/results`, batch state in Modal Dicts) plus the yt-dlp YouTube
routes (`GET /youtube/status` with only `available`, `backend`, `version`,
`hint`, `mp4` and `download_available`; `POST /youtube/resolve`;
`POST /youtube/download`; `GET/DELETE /youtube/download/{id}`). The local
console (`reuse web` / `web/dev_server.py`) serves the same batch and YouTube
API on `127.0.0.1` without a token, plus the native-downloader setup route
(`POST /youtube/setup`) and the full `GET /youtube/status` (adds `ready`,
`blood_available`, `blood_path`, `setup_available`, `setup_stage`,
`setup_error`, `setup_command`):

| | |
|---|---|
| `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=&callback_url=` | create a batch (up to 500 files; `fmt=mp4` needs a CLI with `--out-ext mp4`; optional webhook) |
| `POST /batch/{id}/upload?index=N` | raw bytes for slot N |
| `POST /batch/{id}/ingest?index=N` | body `{"ingest": "<id>"}` - move a finished YouTube download into slot N |
| `POST /batch/{id}/start` | run one CLI batch invocation (`reuse enhance ... --out-dir ... --out-ext ... --progress`) |
| `GET /batch/{id}` | stage, per-file status/progress, elapsed, audio, log tail |
| `GET /batch/{id}/file/{i}/result` (and `/source`) | result (range supported) / the input file |
| `POST /batch/{id}/cancel` | SIGINT a live run (unfinished files settle as `cancelled`) |
| `DELETE /batch/{id}` | drop a batch (cancels a live run) |
| `GET /youtube/status` | yt-dlp availability/version, effective backend, native downloader availability and setup state, whether MP4 batches are supported (local console; the deployed route returns only `available`, `backend`, `version`, `hint`, `mp4`, `download_available`) |
| `POST /youtube/setup` | local console only: build the native `blood-yt` downloader into `~/.cache/reuse/blood-yt` in the background (no sudo, no prompts) |
| `POST /youtube/resolve` | body `{"url"}` -> video or playlist/channel listing (yt-dlp; the local console falls back to blood-yt on a bot check) |
| `POST /youtube/download` | body `{"url", "quality": "audio"\|"video", "title"}` -> `{"ingest": id}` |
| `GET /youtube/download/{id}` (and `/source`), `DELETE /youtube/download/{id}` | poll, fetch, cancel a download |
| `POST /enhance`, `GET /jobs/{id}`, `GET /jobs/{id}/result`, `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}` | single-file jobs |
| `GET /store`, `POST /store/clear` | store usage and clearing finished results |
| `GET /results`, `DELETE /results/{id}` | server-side results library (jobs + batches) and per-result deletion |

## How it works

```
compressed audio ──ffmpeg──▶ float32 raw ──▶ window planner (context-padded chunks / Hann)
                                                    │
                        per channel  ┌──────────────┴──────────────┐
                                     ▼                             ▼
                            SEMamba + fused scan       overlap-save / overlap-add + normalize
                                     │                             │
                                     └──────────▶ ffmpeg ◀─────────┘
                                              (source rate, N channels)
```

- **Model** - NVIDIA's SEMamba: dense-conv encoder, 30 bidirectional
  time-frequency Mamba blocks, magnitude and phase decoders. On CUDA each
  Mamba block is swapped for `mamba_ssm`'s fused kernel with NVIDIA's own
  weights (strict state-dict load).
- **Any sample rate** - the STFT is scaled from the 8 kHz training base
  (200 frames/s at every rate), so 8-48 kHz all work with the same network.
- **Any length, bounded memory** - windows are planned over the RMS envelope,
  processed one at a time, and blended by a normalized overlap-save /
  overlap-add engine; silent windows skip the model entirely. By default the
  file is split into context-padded chunks: a 30 s window is fed to the model
  but only its central 22 s is kept (4 s of context at each end is discarded),
  adjacent kept regions are blended over an 8 s raised-cosine crossfade, and
  the first/last chunks are full-length 30 s windows whose kept regions are
  shortened evenly so the window grid is centered on the file. Every output
  sample is dominated by a window in which it sits at least 4 s from the edge,
  for 1.364 passes instead of 2 (the old 50 % Hann overlap, still selected by
  an explicit `--hop`). Results stream back in 8 MB chunks, so the client writes
  the file as it arrives instead of holding it in memory.
- **Channels** - per channel by default (stereo stays stereo), except that
  identical channels are detected and processed once - lossless, and it halves
  the GPU work - with the source layout kept on output; `--mono` mixes down
  with a plain mean instead (mono output), not ffmpeg's power-normalized
  downmix.

## Performance

**Hardware: NVIDIA L40S (SM89).** The headline numbers use the sm_89-only
custom kernels (patched selective-scan, fused LayerNorm+residual/`mamba_pre`,
fused conv-stack) when the `.so` files are present; other GPUs fall back to
the stock `mamba_ssm` wheel kernel + `pad_mode=1` and stock torch conv/norm
path - see [Hardware portability](docs/performance.md#hardware-portability).

**GPU-only / per-window (isolated model work):** one 30 s / 48 kHz bf16 window
takes **0.706 s** on current main (`17ad3df5`, L40S SM89; fresh-container
median 0.7059 s through the shipped bf16 path, `scan_proj` active — #100
measured 0.7932 -> 0.7104 s fresh-process A/B = 1.117x and #96 0.8414 ->
0.8024 s; the 2026-12-25 `e186a4c1` baseline was 0.907 s). GPU-only RTF for
the 600 s mono file at the default context-padded windowing is **0.033**
(19.8 s GPU pass; **0.096** stereo at 50 % overlap, `RTF_48K`).

**Current main end-to-end (`17ad3df5`, real CLI, `--sr 48000 --amp bf16
--out-ext flac`, default context-padded 30/22/4 windowing, 2 runs each):**
600 s mono 48 kHz WAV (57.6 MB): wall **39.23 / 36.01 s** (mean 37.62 s, RTF
0.063), GPU pass 19.8 / 19.7 s, cost **$0.0225 / $0.0208** (mean $0.0217,
$0.130/audio-hour end-to-end), FLAC output 53.66 MB. 600 s stereo 48 kHz WAV
(115.2 MB): wall **63.24 / 63.60 s** (mean 63.42 s, RTF 0.106), GPU pass
39.6 / 39.4 s, cost **$0.0366 / $0.0368** (mean $0.0367, $0.220/audio-hour),
FLAC output 104.97 MB. That is 5.7 s faster mono and 0.6 s faster stereo than
the Dec 25 REUS-78 default (43.3 s / $0.0242 mono, 64.05 s / $0.0344 stereo),
with the GPU pass 5.3 s (21 %) shorter mono and 6.0 s (13 %) shorter stereo;
the non-GPU wall (startup, decode, upload/transfer) now dominates mono.

**Context-padded default (REUS-74, integrated `process_audio`, L40S SM89):**
the 600 s mono 48 kHz file runs 24 windows (720 s of model input, 1.154
passes) in **21.5 / 20.5 s** of enhancer time (two runs; in-container wall
23.4 / 22.5 s, peak 6.8 GB) vs 41 windows (1200 s input) in **35.9 / 35.9 s**
for Hann 30/15 (wall 37.5 / 37.4 s, peak 8.6 GB). The 600 s stereo 48 kHz
file runs 48 windows (1440 s input) in **43.1 / 43.1 s** (wall 47.4 / 47.4 s,
peak 6.8 GB). GPU-only RTF (enhancer time / audio time): **0.036 mono /
0.072 stereo** for context chunks vs 0.060 mono for Hann 30/15.

**End-to-end (real CLI wall time and cost):** 10-minute file (600 s mono
48 kHz WAV, 20× tiled 30 s speech clip, 57.6 MB), L40S (SM89), bf16, FLAC
output, ephemeral `modal run`. With an explicit `--hop 15` (Hann 30/15, 25 %
overlap), production on current main `bc0351d1` measures **77.0 s wall
(RTF 0.128), $0.0447** per 10-min file ($0.268/audio-hour end-to-end, 1.05
CPU/RAM factor included); the REUS-73 pipeline-efficiency integration
(lossless local upload compression + streaming the result during the GPU
pass) measures **57.4 s mean (58.1 / 56.7 s), RTF 0.096, $0.0333** per 10-min
file ($0.200/audio-hour end-to-end) - **19.6 s (25.5%) faster and 25.5%
cheaper** than production on current main; against the REUS-69 production
baseline (69.0 s / $0.0400 / $0.240 per audio-hour; A/B runs 70.5 / 84.0 s)
the integrated mean is 11.6 s (16.8%) faster. The GPU pass is 38.6 s of the
integrated wall (`gpu_pass_s` 38.5 / 38.7 s; GPU-only RTF 0.064, the
documented 0.062 / 37.4 s unchanged within noise). The rest is ephemeral
`modal run` startup + the 20.45 MB FLAC upload (57.6 MB WAV transcoded
locally in 0.47 s; decoded PCM md5 identical), decode (~0.4 s), and the
overlapped FLAC encode + 53.6 MB result transfer (chunks start arriving
~3.2 s into the pass; post-GPU tail ~0.04 s in the same-container A/B).

**Context-padded default (REUS-74, real CLI on current main `510931a1`):**
the same 600 s mono 48 kHz WAV with the default flags (`--sr 48000`, no
`--hop`: 30 s window, 2 s context each side, 4 s crossfade, 26 s hop) measures
**44.6 s mean (48.1 / 41.2 s), RTF 0.074, $0.0232** per 10-min file
($0.140/audio-hour end-to-end) - **11.5 s (20.5%) faster and 25.6% cheaper**
than the same branch's explicit `--hop 15` run (**56.1 s mean (57.3 / 55.0 s),
RTF 0.094, $0.0312** per 10-min file, $0.188/audio-hour; REUS-73 measured
57.4 s / $0.0333). The GPU pass is 23.4 s mean (`gpu_pass_s` 23.2 / 23.6 s;
GPU-only RTF 0.039) vs 37.0 s mean for Hann 30/15 (`gpu_pass_s` 37.9 / 36.2 s;
GPU-only RTF 0.062). The rest is startup + the 20.45 MB FLAC upload + decode +
the overlapped FLAC encode/transfer.

**Balanced context edges (REUS-78, real CLI on the branch):** the same 600 s
mono 48 kHz WAV with the default flags (`--sr 48000`, no `--hop`: 30 s
window, 4 s context each side, 8 s crossfade, 22 s hop, 27 windows) measures
**43.3 s mean (43.7 / 42.8 s), RTF 0.072, $0.0242** per 10-min file
($0.145/audio-hour end-to-end), GPU pass 25.1 s mean (`gpu_only_seconds`
25.2 / 25.0 s; GPU-only RTF 0.042) - within noise of the REUS-74 2 s-context
default (44.6 s / $0.0232, GPU pass 23.4 s; +1.7 s / +7 % GPU pass for 27 vs
24 windows) and still 34 % below Hann 30/15's 41 windows.

**Non-GPU wall overhead (REUS-77, this branch):** the same 600 s mono and
stereo 48 kHz WAVs in batch mode (`--out-dir`, `--sr 48000 --amp bf16`, FLAC,
L40S SM89, ephemeral `modal run`), 4 interleaved runs each on main `60b5384a`
vs the REUS-77 commit `526d8356` (measured before REUS-78 changed the default
context to 4 s; the changes apply to both defaults): mono **44.63 s mean → 44.31 s** (median 45.72 → 44.35 s, RTF
0.074 → 0.074, $0.0239 → $0.0242), stereo **70.13 s mean → 66.19 s** (median
69.81 → 66.00 s, RTF 0.117 → 0.110, $0.0380 → $0.0364); combined mean
57.38 → 55.25 s (-2.1 s, -3.7%). Modal's upload + scheduling + container boot
varies by ±5-8 s run to run (mono pre-server overhead 16.5-27.7 s), which
swamps the ~1-3 s the change saves on a single run, so the mono wall mean is
flat within noise; the server-side elapsed time (`gpu_seconds`, which excludes
that variance) is consistently lower: mono **23.25 → 22.23 s** (-1.0 s,
-4.4%), stereo **46.52 → 44.08 s** (-2.4 s, -5.2%), with non-overlapping run
ranges (mono base 22.9-23.4 vs 22.1-22.4 s; stereo 45.7-46.9 vs 43.6-44.6 s).
The same-container A/B (no Modal variance) measures the in-container pass
22.97 → 22.32 s mono (-0.65 s) and 46.54 → 45.44 s stereo (-1.10 s), and the
CLI outputs are byte-identical (mono sha256 `c7f0627f…`, 53,680,479 bytes;
stereo `28b08e43…`, 92,144,619 bytes; same-container max abs diff 0.0).

**Default stereo 10-minute file** (600 s stereo 48 kHz WAV, 115.2 MB, bf16,
FLAC, L40S SM89, ephemeral): with an explicit `--hop 15` (Hann 30/15),
production on current main `bc0351d1` **119.6 s (RTF 0.199), $0.0694** per
10-min file ($0.416/audio-hour); the REUS-73 integration **99.3 s mean
(99.0 / 99.7 s), RTF 0.166, $0.0577** per 10-min file ($0.346/audio-hour) -
**20.2 s (16.9%) faster and 16.9% cheaper**. Upload 115.2 MB → 40.91 MB FLAC
(2.82x, lossless); GPU pass 76.3 s mean (`gpu_pass_s` 75.3 / 77.2 s; GPU-only
RTF 0.127). With the context-padded default (`--sr 48000`, no `--hop`), the
same file measures **71.8 s mean (66.8 / 76.8 s), RTF 0.120, $0.0388** per
10-min file ($0.233/audio-hour) - **27.5 s (27.7%) faster and 32.8% cheaper**
than the Hann 30/15 mean; GPU pass 45.5 s mean (`gpu_pass_s` 44.2 / 46.7 s;
GPU-only RTF 0.076). With the automatic rate (`--amp bf16`, no `--sr`), the
band-limited benchmark picks 32 kHz: the server pass is 38.6 s mean (`gpu_s`
38.5 / 38.8 s). Before the resampled-streaming follow-up the 32 kHz → 48 kHz
output could not stream during the pass, so the 83.6 MB FLAC transferred
after it and the wall was **94.1 s mean (96.8 / 91.4 s), RTF 0.157, $0.0516**
per 10-min file ($0.310/audio-hour); `process_audio_stream` now resamples in
the streaming encoder (same ffmpeg resample/trim/pad chain as `process_audio`,
byte-identical in tests), so auto-rate output streams during the pass like the
48 kHz run (end-to-end re-measurement pending Modal credits).

**Quality:** same-container A/B on current main is **byte-identical** for the
REUS-73 pipeline: mono 53,620,718 bytes (SI-SDR 178.33 dB, max abs 0.0),
stereo 107,209,971 bytes (SI-SDR 178.32 dB, max abs 0.0). Separate-container
CLI outputs differ from production by SI-SDR 48.15-48.58 dB / max abs
0.0050-0.0056, the same as production run-to-run (48.29-48.38 dB / 0.0050) -
GPU nondeterminism, not the pipeline. The 8-clip held-out suite (REUS-71
`eval_compare.py`) is objective parity `pass`; listening sign-off is pending.

**Quality of the context-padded default (REUS-74):** on the 20-clip
real-recording suite (`scripts/eval_quality.py --suite real --run
--compare-production --production-config "48 kHz bf16 hann"`, 157.9 s, all
clips ≤ 8 s so both configs take the single-window flat pass) the gate passes:
worst-clip SI-SDR **42.45 dB** vs the fp32 reference (`reverb-librispeech-large`),
worst LSD 0.26 (`noisy-real-car`); candidate vs production worst-clip SI-SDR
**59.22 dB**, worst LSD 0.04 - the same output up to GPU nondeterminism. On
the 9-condition clean-ground-truth suite (60 s clips: clean, noisy, reverb,
clipped, codec, wideband, quiet_intro, stereo, 16 kHz; REUS-66 clips), the
context default vs production vs clean ground truth: SI-SDR mean delta
-0.086 dB, worst delta **-0.575 dB** on `clipped` (9.820 → 9.245 dB; within
the ±0.6 dB envelope REUS-66 documented for this candidate, 0.075 dB beyond
the harness's 0.5 dB default tolerance), PESQ worst delta -0.007 (reverb),
STOI worst delta -0.0016 (noisy), LSD worst delta -0.118 (better), hf_db
worst delta -0.268 (noisy), SNR worst delta -0.184 (clipped); all other
conditions within ±0.21 dB SI-SDR. Re-run in the same container/process
(L40S SM89, on pre-REUS-75 main `510931a1` with the then-default
`cudnn.benchmark=True`, two repeats each):
production and candidate repeats are bit-identical, and the clipped delta
persists at -0.575 dB (PESQ 0.000, STOI -0.0009, LSD -2.443 better, SNR
-0.186), so it is a deterministic windowing difference (production's 15 s
half-windows at the edges vs the candidate's full-length 30 s edge windows),
not cross-container noise; the `cudnn.benchmark=False` variant (now the
production default since REUS-75) is pending Modal credits. On a 162.9 s concatenated real-recording file (20 clips,
48 kHz, exercises multi-window blending) candidate vs production is SI-SDR
14.13 dB, LSD 6.30 dB, STOI 0.9947, hf_db -1.23 dB, max abs 0.485: the model
is not shift-equivariant, so different chunk boundaries give different
waveforms even when both are close to clean. The candidate's pre-limit RMS is
+0.54 dB vs production and the context weight sum is exactly 1.0 (min
0.99999997, max 1.00000003), so blending adds no gain; both configs peak at
84.4258 s inside the `clipped-librispeech-heavy` clip (context window 3's
kept region [78, 104] s, not a crossfade), where the candidate reaches 1.574
vs production's 1.356, so `_limit_peak` scales the candidate more (gain 0.635
vs 0.737) and the final file is ~0.76 dB quieter (RMS 0.0813 vs 0.0886).

**Quality of the balanced context edges (REUS-78):** on the 9-condition 60 s
clean-ground-truth suite vs production (`48 kHz bf16 hann`, same container,
`cudnn.benchmark=False`): SI-SDR mean delta **+0.075 dB**, worst delta
**-0.034 dB** (`clean`), `clipped` **+0.056 dB** (9.823 → 9.879 dB), `reverb`
+0.722 dB; PESQ worst -0.0077 (`reverb`), STOI worst -0.0018 (`clipped`), LSD
worst +0.068 (`codec`), hf_db worst -0.385 (`clipped`), SNR worst +0.022
(`reverb`). Every eval_compare metric tolerance passes on all 9 conditions
(SI-SDR 0.5, LSD 0.1, STOI 0.005, PESQ 0.05, HF 0.5, SNR 0.5); the old 2 s
context default's -0.575 dB clipped delta is gone. On the 20-clip
real-recording suite (`scripts/eval_quality.py --suite real --run
--compare-production --production-config "48 kHz bf16 hann"`): gate PASS,
worst-clip SI-SDR **42.69 dB** vs the fp32 reference
(`reverb-librispeech-large`), worst LSD 0.26 (`noisy-real-car`); candidate vs
production worst-clip SI-SDR **137.96 dB**, worst LSD 0.00 (identical outputs
up to GPU nondeterminism; all clips ≤ 8 s take the single-window flat pass).
That 42.69 dB figure is the 2026-12-25 measurement; on current main `17ad3df5`
the shipped block kernels measure worst-clip SI-SDR **41.96 dB**
(`reverb-librispeech-large`), worst LSD 0.26, mean 44.18, gate PASS (floor
40) — see [docs/quality.md](docs/quality.md).

**What changed:** (1) **lossless local upload compression** - PCM WAV/AIFF
(16/24-bit) and video audio tracks are transcoded locally to FLAC before
upload (`_upload_payload`); already-compressed audio, float/32-bit PCM,
MP4-muxing inputs and files under 1 MB are sent raw. (2) **streaming the result
during the GPU pass** - OLA regions are finalized as soon as no future window
can touch them, fed to a streaming ffmpeg encoder, and the growing output file
is tailed so chunks reach the client while the pass is still running
(`process_audio_stream`); the client patches the final FLAC/WAV header (total
samples, MD5, RIFF sizes) from the `done` event. An overshoot (> 1.0) aborts
the encoder, finishes the pass, applies `_limit_peak` and re-encodes with a
`restart` event; mp3/m4a output streams the same way (the lossy encoder
consumes finalized blocks while the GPU pass continues), while mp4, dual mono
and tagged sources fall back to the existing encoder and stream the finished
file. `stream=False`
defaults and the `_accepts_stream` probe keep older deployed apps and clients
working. With no overlap (hop = window): 49.8 s wall (RTF 0.083), 19.4 s GPU
pass (GPU-only RTF 0.032), ~$0.029 end-to-end (~$0.011 GPU-only)
(pre-integration measurement).

**What changed (context-padded default, REUS-74; superseded by REUS-78
below):** the default windowing became context-padded overlap-save
(`reuse_core.chunking.plan_context_windows` / `run_context_ola`): a 30 s
window is fed to the model but only its central 26 s is kept (2 s of context
each side was discarded at the time; REUS-78 raised the default context to
4 s each side and the crossfade to 8 s), adjacent kept regions are blended
over a raised-cosine crossfade, and the first/last chunks are full-length
30 s windows (`full_edges`). A file that fits in one window is a single flat
pass, identical to before. An explicit `--hop` selects the legacy Hann
overlap-add (e.g. `--window 30 --hop 15` = 25 % overlap); `--preset quality`
pins 24 s context-padded windows. `batch_cost.overlap_factor` priced that
30/26/2 default at 0.577 of the 50 % table (the current 30/22 default is
0.682; see REUS-78), and the streaming path (`process_audio_stream`) uses the
same planner and weights. Resampled output (processing rate != source rate)
now streams too: `_StreamEncoder` applies the same `aresample`/`atrim`/`apad`
chain as `process_audio`, so auto-rate runs (32 kHz processing → 48 kHz
output) stream during the pass instead of transferring after it.

**What changed (balanced context edges, REUS-78):** the default context is now
4 s each side (`DEFAULT_CONTEXT_S = 4.0`, `context_seconds(window) = min(4 s,
window / 4)`), with an 8 s raised-cosine crossfade (`DEFAULT_CROSSFADE_S = 2 *
context`) and a 22 s hop (1.364 passes, 0.682 of the 50 % table).
`plan_context_windows` now balances the edge keeps: the file is covered by the
minimum number of full-length 30 s windows and the extra coverage beyond the
middle 22 s keeps is split evenly between the first and last windows, so the
window grid is centered on the file (the first and last kept regions are
equal) instead of the first window keeping a full 26 s and the last only the
remainder. The old 2 s context / 4 s crossfade default had a -0.575 dB
SI-SDR delta on the clipped condition (the middle window [24, 54] was
intrinsically worse on clipped speech than the production blend of [15, 45]
and [30, 60]); 4 s context with balanced edges removes the regression
(clipped +0.056 dB, worst condition -0.034 dB) while still running 27 windows
per 600 s vs 41 for Hann 30/15 (-34 % GPU pass). `--preset quality` still pins
24 s context-padded windows (4 s context, 16 s hop).

**What changed (non-GPU wall overhead, REUS-77):** (1) **container load** -
`server_cuda._import_mamba()` imports `mamba_ssm.modules.mamba_simple.Mamba`
through a stub package with the real `__path__`, skipping `mamba_ssm`'s
top-level imports (which pull in transformers, 307 modules, ~0.6 s) and
falling back to the normal import on any unexpected layout; the fused Mamba
blocks are built on the meta device and `load_state_dict(..., assign=True)`
assigns the checkpoint weights directly instead of random-initializing them
(~1 s). Cold load in the probe: 4.45/3.48 s → 3.14/3.14 s. (2) **streaming
pass** - `reuse_core.chunking.context_weights_unity()` detects context plans
whose weights sum to exactly 1.0 in float32 (contiguous kept regions covering
the file, F <= each non-final hop; adjacent raised-cosine ramps r and 1-r sum
to 1.0 exactly), so `process_audio_stream` skips the wsum temp file, the
per-window accumulation, the division and the zero-fill, and finalize passes
the output memmap straight to the encoder (no write-back); `_StreamEncoder`
feeds ffmpeg from a writer thread with a bounded queue (maxsize 8) so the GPU
pass never blocks on the pipe (write blocking 0.66 s mono / 1.29 s stereo →
0.001 s), and `abort()` terminates ffmpeg before closing stdin so a blocked
writer cannot deadlock; `decode_to_raw` writes the raw PCM file directly from
ffmpeg when no channel mixdown is needed and computes the envelope from the
memmap with the same frame-wise accumulation (bit-identical; the pipe path
stays for mono mixdown of multichannel input). The Hann path is unchanged.
(3) **client** - the local WAV→FLAC upload transcode (`_upload_payload`,
0.46 s mono / 0.82 s stereo) runs in a daemon thread while `app.run()` sets
up the app (~3.2 s), for single-file runs and the first group of a serial
batch; unreadable inputs are still reported before any job is submitted.
Not changed: `app.run()` (~3.2 s; a minimal app is ~2.5 s, splitting the app
judged too risky), FLAC compression level, CUDA-init overlap, decode/GPU
overlap.

| GPU | kernels | config | RTF (GPU-only) | 10-min file (GPU) | cost (GPU-only) |
|---|---|---|---|---|---|
| L40S (SM89) | sm_89 custom | 30 s windows, 25 % overlap, bf16 | 0.062 | 37 s | ~$0.021 |
| L40S (SM89) | sm_89 custom | 30 s windows, no overlap, bf16 | 0.032 | 19 s | ~$0.011 |
| H100 | pre-kernel, not re-measured | 30 s windows, no overlap, bf16 | 0.130 | 80 s | ~$0.09 |
| L4 (SM89) | pre-kernel, not re-measured | 24 s windows, 50 % overlap | 1.68 | ~17 min | ~$0.21 |
| A100 40 GB | pre-kernel, not re-measured | single pass | 0.564 | ~6 min | ~$0.21 |

The two L40S (SM89) rows are the Dec 25 2026 GPU-only measurement (600 s mono
48 kHz WAV, 30 s windows, bf16, main bcb68882): the GPU pass is 37.4 s / 19.4 s
and the pre-integration end-to-end wall on ephemeral `modal run` was 69.0 s
(RTF 0.115) with 25 % overlap and 49.8 s (RTF 0.083) with no overlap. On
current main `bc0351d1` the integrated pipeline measures 57.4 s mean (RTF
0.096) with 25 % overlap and 99.3 s mean (RTF 0.166) for the default stereo
file (see above). The H100, L4 and A100 rows predate the kernel work and were
not re-measured: H100 (SM90) and A100 (SM80) fall back to the stock path (the
sm_89-only kernels do not load there); L4 is also SM89 and loads the same
custom kernels when the `.so` files are present, but has not been re-measured
with them. A100 40 GB fallback measured on current main: 2.475 s per 30 s
window, 101.6 s in-container / 135.7 s ephemeral wall for the 600 s mono file
(see Hardware portability).

The `RTF_48K` settings (stereo, bf16, 50 % overlap) are calibrated to the
Dec 26-27 sm_89 kernels (#96 + #100) on L40S (SM89): **RTF 0.096 at 48 kHz**
(measured production: 600 s stereo at the default context-padded 30/22
windowing takes a 39.5 s GPU pass = 0.066 GPU-only RTF, 0.682 of the 50 %
table; the old pre-kernel measurement was 0.317 steady state / 0.327 including
decode + FLAC encode). A 10-min stereo file is ~58 s of GPU time at 50 %
overlap, ~76 s wall including startup and encode, for ~$0.045; at the default
context-padded windowing it is 63.4 s wall / $0.0367. Band-limited input at
32 kHz is 0.070 (~42 s GPU, ~61 s wall, ~$0.035), 24 kHz 0.051, 16 kHz 0.033. Channels run
sequentially: mono input (or identical/dual-mono channels) is 0.5x, and
`--amp none` (fp32) adds ~12 %. Startup is 16 s per container in the cost model
(measured 8.8 s call -> first container event ephemeral with a 384 KB upload,
~10-11 s for 3 MB batches; 21.3 s in REUS-14 including a 55 MB upload; 1.8-3.9 s
call -> first event on a snapshot-restored deployed app, first hit 10.5 s while
creating the snapshot). `reuse deploy` + `--deployed` (or `REUSE_DEPLOYED=1`)
runs on the deployed snapshot app and prices startup at 4 s instead of 16 s
(deploying is disabled by default: reuse-server is local-only).

## Pricing (Modal, Dec 2026)

T4 $0.54/hr · L4 $0.74 · A10 $0.99 · L40S $1.99 · A100-40GB $2.19 ·
A100-80GB $2.69 · H100 $4.29 · H200 $4.99 · B200 $7.49 · B300 $8.99 ·
CPU $0.047/core/hr · RAM $0.008/GiB/hr · Volumes $0.09/GiB/mo ·
egress $0.04/GiB. The Starter plan includes **$30/month of free compute**.

## Deployment notes

**reuse-server is local-only and never meant to be deployed.** Ephemeral
`modal run` (`reuse enhance`) is the only GPU path; `reuse web` is the local
console. `reuse deploy` and `modal deploy` are disabled unless
`REUSE_ALLOW_DEPLOY=1` is set explicitly, and no public web endpoint should be
created. The notes below describe the optional snapshot path for completeness;
do not deploy.

- Memory snapshots - CPU and (alpha) GPU - cut cold start from ~20 s to
  1.8-3.9 s call -> first event on restored containers (first hit 10.5 s while
  creating the snapshot; deploy 3.0 s cached), but only apply to deployed apps:
  `modal deploy modal_app.py`, not `modal run` (deploying is disabled by default
  and never intended for reuse-server). The GPU class enables GPU snapshots
  (`experimental_options={"enable_gpu_snapshot": True}`); deploying is what
  re-exposes the public web endpoint, so stop deployments you don't need.
  `scaledown_window=10` means a deployed app stays billed for up to 10 s after
  its last call (measured 3 calls active ~19.4 s, billed L40S-equivalent
  52.6 s).
- The image ships the bundled `reuse_core` package from this repo
  (`.add_local_python_source("reuse_core")`), so fixes to the audio core are
  picked up by the next deploy.
- Model weights are NVIDIA's (OpenMDW-1.1) and are fetched from Hugging Face
  on first import; they are gitignored.

## Checks and CI

Two stdlib guardrails keep the docs and history honest; the CI `guardrails`
job runs both on every push and pull request, alongside the test matrix
(`pytest tests/ -q` on Ubuntu and Windows):

```bash
python scripts/check_docs.py        # docs/skills match cli.py, batch_cost.py and web/dev_server.py
python scripts/check_attribution.py # commit messages carry no attribution trailers or agent names
```

`check_docs.py` checks CLI flags and subcommands, `--out-ext` choices, the
cost-model constants, batch `--json` fields, web endpoints and stale feature
claims; `check_attribution.py` scans commit messages in the PR/push range.
`tests/test_docs_guard.py` and `tests/test_attribution_guard.py` cover drift in
both.

macOS is not in the CI matrix: GitHub's hosted macOS runners queue and cancel
with 0 steps often enough to make every PR look failed, while the dev machine
is a Mac and runs the suite locally. Ubuntu and Windows cover the
cross-platform paths (path handling, ffmpeg install, shell differences); run
`pytest tests/ -q` locally on macOS before merging.

The quality gate is a script too (it spends a little GPU time):

```bash
python scripts/eval_quality.py --list       # reference set, configs, gate (free)
python scripts/eval_quality.py --selftest   # metric math, manifest and gate logic (free)
python scripts/eval_quality.py --run        # enhance on Modal, score vs fp32, print REX

python scripts/fetch_eval_suite.py          # fetch/build the real-recording suite (free)
python scripts/eval_quality.py --suite real --list   # 20 real clips, sources, licenses (free)
python scripts/eval_quality.py --suite real --run    # real-recording gate on Modal (~$0.05)
```

`eval_quality.py` enhances a fixed reference set twice on Modal - once with the
fp32 reference config and once with the candidate config (default `48 kHz
bf16`, the current production config) - scores each output against the **fp32
reference output** (48 kHz, 50 % overlap) with SI-SDR and log-spectral distance
(LSD), prints the REX table from `experiments/hillclimb/rex.py`, and exits
non-zero when the worst clip is below the 40 dB SI-SDR gate (a floor, not proof
of quality parity). The built-in set is two generated clips; `--suite real`
runs the held-out 20-clip real-recording suite (clean, noisy, reverberant,
clipped, multilingual and wideband speech, 157.9 s, checksummed sources and
deterministic transforms) and reports worst-case results per condition.
`--compare-production` scores a candidate directly against production, and
`--save-samples DIR` saves input, fp32 reference, candidate and production WAVs
plus `listening.md` for listening. `--clips` still scores arbitrary files. See
[docs/quality.md](docs/quality.md) for the suite, provenance/licenses and the
measured table, and
[docs/performance.md](docs/performance.md#quality-eval-harness-scriptseval_qualitypy).

For a candidate-vs-production comparison across conditions (SI-SDR, LSD, STOI,
PESQ, high-band delta, worst-case clips, listening samples and end-to-end
cost), use the comprehensive harness:

```bash
python scripts/eval_metrics.py --list       # metrics, references, PESQ engine (free)
python scripts/eval_compare.py --list       # comparison modes and defaults (free)
python scripts/eval_compare.py --selftest   # free end-to-end check on synthetic clips
python scripts/eval_compare.py --run --manifest scripts/eval_suite.json \
    --prod-flags "--sr 48000" --cand-flags "--sr 48000 --window 30 --hop 30" \
    --report report.md --out result.json    # real Modal GPU run (fetch clips first)
```

Every metric names the reference it compares against (clean ground truth, fp32
reference output or production output); the 40 dB SI-SDR guardrail against
fp32 is a floor, not proof of parity, and the overall verdict requires a
signed-off listening comparison. See
[docs/quality-evaluation.md](docs/quality-evaluation.md).

## Repo layout

```
cli.py            the `reuse` command
batch_cost.py     shared batch cost model (estimate, batch summary, audit script)
modal_app.py      Modal app: CLI entrypoint, web console API, GPU class
server_cuda.py    CUDA backend: pure-torch SEMamba + fused mamba_ssm swap
pipeline.py       decode -> context-padded / Hann OLA -> encode (shared by CLI and web)
reuse_core/       bundled engine: model, chunking (context-padded / Hann), audio I/O, kernels
youtube.py        shared YouTube adapter (yt-dlp + automatic blood-yt fallback; CLI and web console)
web/              console frontend + local dev server (web/youtube.py shim)
blood/yt/         native YouTube downloader (Blood; bot-check fallback, --list mode)
blood/audio-eval/ native audio eval/front-end prototype (Blood; metrics, listening, bench)
skills/           agent skills: reuse (how to use it), reuse-batch (folders, many files)
scripts/          docs/attribution guardrails, quality eval gate and real-suite fetch
experiments/      kernel/serving research and measurements (experiments/blood/: Blood prototype driver)
docs/             performance log, engineering log, quality suite and quality evaluation
```

## License

Code: MIT. Model weights: NVIDIA OpenMDW-1.1 (downloaded separately from
Hugging Face, not included here).

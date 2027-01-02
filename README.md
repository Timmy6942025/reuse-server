# RE-USE Server

**Speech enhancement on Modal GPUs, powered by NVIDIA RE-USE (SEMamba).**

RE-USE restores speech from noisy, reverberant, clipped or band-limited audio,
at 8-48 kHz, for files of any length. This project runs the model on Modal GPUs
with NVIDIA's fused `mamba_ssm` selective-scan kernel, keeps stereo stereo, and
gives you a CLI, a local web console and an HTTP API.

> **Local-only: never deploy.** reuse-server is never meant to be deployed and
> runs on your own machine. `reuse web` binds `127.0.0.1` only; GPU work runs ephemerally through `modal run`
> (`reuse enhance`) and stops when the command exits. `reuse deploy` is disabled
> and refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; `modal deploy` is
> blocked the same way, and `reuse deploy --stop` only stops an existing
> deployment. Never create a public web endpoint. See [`AGENTS.md`](AGENTS.md)
> for the rules agents working on this repo must follow.

## Contents

- [Let your agent do it](#let-your-agent-do-it)
- [Quick start](#quick-start)
- [CLI](#cli)
- [Web console](#web-console)
- [HTTP API](#http-api)
- [How it works](#how-it-works)
- [Development](#development)

## Let your agent do it

Paste this into your coding agent:

```
Set up RE-USE Server for me:
1. Install this repo's skills (`reuse` and `reuse-batch`) with
   `npx skills add Timmy6942025/reuse-server` (or read them from the repo).
2. Clone https://github.com/Timmy6942025/reuse-server and install it:
   `uv tool install -e .` (or `pip install -e .` in a Python 3.11+ venv).
3. Run `reuse doctor` and fix what it flags; sign in with `modal setup` if
   needed. If I have no Modal account, stop and ask me.
4. From now on use the `reuse` skill: ask me for an audio file, run
   `reuse analyze` on it, suggest settings, and enhance it once I confirm.
   Tell me the estimated cost before anything that spends GPU time.
```

The skills under [`skills/`](skills/) teach an agent the CLI, web console, API,
batch planning and cost rules. Update installed copies with
`npx skills update reuse reuse-batch -y` (or `npx skills update` for
everything); `reuse update` also refreshes them when the repo's skills change.

## Quick start

Sign in to Modal once (a Modal account with a payment method; the Starter plan
includes $30/month of free compute):

```bash
pip install modal && modal setup
```

Then pick one install method:

```bash
uvx --from git+https://github.com/Timmy6942025/reuse-server reuse enhance in.wav out.wav
uv tool install git+https://github.com/Timmy6942025/reuse-server   # `reuse` on PATH
pip install -e .                                                   # from a clone
```

Requirements: `ffmpeg` on PATH, Python 3.11+ (or `uv`), and a Modal account.
Model weights (~38 MB) download from Hugging Face on first use. `reuse init`
does the common setup (installs `yt-dlp`, installs both skills into
`~/.agents/skills`, checks Modal sign-in, runs `reuse doctor`).

**Staying up to date:** `uvx` resolves `main` on every run; `uv tool install`
updates with `uv tool upgrade reuse-server`; a clone updates with `reuse update`
(fast-forward only; refuses with local changes). `reuse update --check` reports
staleness without changing anything (exit 0 current, 1 behind, 2 error).

## CLI

```bash
reuse enhance in.wav out.wav                     # adaptive rate, stereo, bf16, context-padded chunks
reuse enhance in.wav out.wav --preset quality    # adaptive rate + 24 s context-padded windows
reuse enhance in.wav out.wav --preset fast       # 32 kHz, auto windows, ~1.4x cheaper
reuse enhance in.wav out.wav --start 12 --end 42 # enhance only 12-42 s
reuse enhance talk.mp4 out.mp4                   # video in: enhanced audio back into the video
reuse enhance in.wav out.wav --loudness -16      # normalize to -16 LUFS, true peak -1 dBTP
reuse enhance in.wav out.wav --eq voice --open   # local EQ preset, open the result
reuse enhance "https://youtu.be/ID" --out-dir ~/Desktop   # YouTube -> enhanced audio
reuse enhance "https://youtu.be/ID" --out-ext mp4         # keep the video picture
reuse enhance recordings/ --dry-run              # plan + cost estimate, launch nothing
reuse analyze in.wav                             # inspect a file, suggest settings (free)
reuse calibrate enhanced/                         # compare GPU-seconds with the cost model
reuse doctor                                     # check ffmpeg, Modal sign-in, engine
reuse init                                       # one-command setup
reuse status <job>                               # one-shot status and ETA for a console job
reuse wait <job>                                 # wait for a console job and print its result
reuse transcript <url> --query "phrase"          # timestamps for a phrase in YouTube subtitles
reuse web                                        # local web console
reuse watch ~/Dropbox/recordings                 # watch a folder; new files -> enhanced/
reuse quick-action install                       # macOS Finder Quick Action
reuse youtube-setup                              # build native downloader (needs a checkout)
reuse completion bash                            # shell completions: bash | zsh | fish
reuse deploy --stop                              # stop a deployed app if one exists
```

`reuse enhance --help` lists every option. Without an install:
`modal run modal_app.py --input in.wav --output out.wav`.

### Options

| option | default | |
|---|---|---|
| `--preset quality\|fast` | - | rate shortcut; quality also pins 24 s context-padded windows |
| `--sr` | 0 | processing rate; `0` picks it from content (native rate; 32 kHz for band-limited input) |
| `--window` / `--hop` | auto | window per pass; default context-padded chunks (30 s window, 4 s context each side, 8 s crossfade, 22 s hop). An explicit `--hop` selects Hann overlap-add |
| `--amp` | bf16 | `bf16` (fast) or `none` (exact fp32) |
| `--gpu` | L40S | `L40S` (best value) or `H100` |
| `--mono` | off | mix to mono instead of per-channel |
| `--start` / `--end` | full file | crop in seconds (`mm:ss` / `hh:mm:ss` accepted) |
| `--force` | off | overwrite an existing output; allows enhancing in place |
| `--json` | off | machine-readable result on stdout (progress on stderr) |
| `--progress` | off | keep the progress bar when stderr is not a terminal |
| `--deployed` | off | use a deployed app if one exists (`REUSE_DEPLOYED=1`); otherwise ephemeral `modal run` |
| `--loudness LUFS` | off | local loudness normalization after the GPU pass (-70 to -5 LUFS) |
| `--true-peak dBTP` | -1.0 | ceiling for `--loudness` (-9 to 0 dBTP; requires `--loudness`) |
| `--eq PRESET` | off | local post-process EQ: `flat`, `voice`, `music`, `bass`, `treble`, `deess` |
| `--eq-bands FREQ:DB,...` | off | custom 5-band EQ, e.g. `80:4,320:2,5120:-3` (Hz:dB, +/-12) |
| `--limit N` | all | batch / playlist: enhance at most the first N inputs |
| `--min-duration S` | off | batch / playlist: skip inputs shorter than S seconds |
| `--name STEM` | input stem | single-file output filename stem |
| `--open` | off | open the finished output (or batch folder) in the default app |
| `--out-dir DIR` | `./enhanced` | batch output folder |
| `--out-ext flac\|wav\|mp3\|m4a\|mp4` | flac | batch output format (`mp4` keeps the video picture) |
| `--preserve-tree` | off | mirror input sub-folders in the output folder |
| `--skip-existing` | off | resume: skip files the manifest says are current |
| `--trust-existing` | off | with `--skip-existing`, trust existing outputs with no manifest entry (has no effect without `--skip-existing`) |
| `--parallel N` | 1 | run up to N files at once on N containers, max 10 (faster, not cheaper) |
| `--dry-run` | off | print the plan and cost estimate without launching anything |

`reuse status` / `reuse wait` take `--timeout S` (default 14400); `reuse
transcript` takes `--query TEXT`; all three accept `--json`.

Output format follows the extension: `flac` (lossless default), `wav` (f32),
`mp3`, `m4a` (AAC), and `mp4` (copies the picture of a video input and replaces
its sound; errors if the input has no video). Limits are checked before the GPU
pass: `mp3` at most 2 channels / 48 kHz; `m4a` and `mp4` at most 8 channels /
96 kHz; `flac` at most 8 channels. Two paths mean INPUT OUTPUT; a folder, more
than two paths, `--out-dir` or a YouTube link select batch mode.

### Loudness, EQ and content checks

- **Loudness** (`--loudness` / `--true-peak`): runs locally after the GPU pass
  for single files, batches, watch and YouTube batches. Measures with ffmpeg
  `ebur128`, applies gain and a 4x-oversampled limiter, retries up to 8 times
  to land within 0.3 LU and under the ceiling. Lossless stays lossless, lossy
  re-encodes in the same format, `mp4` copies the video. Silent or sub-400 ms
  outputs are skipped; `--true-peak` alone exits 2. `--json` adds `input_lufs`,
  `output_lufs`, `input_tp_dbtp`, `output_tp_dbtp`, `loudness_target`,
  `true_peak_target`, `loudness_files`, `loudness_ok`, `loudness_warnings`.
- **EQ** (`--eq`, `--eq-bands`): local 5-band post-process; presets above or
  custom `FREQ:DB` pairs (+/-12 dB). `mp4` keeps the picture.
- **Content checks**: `reuse analyze` and `reuse enhance --dry-run` run a free
  local speech-vs-non-speech heuristic. Reports speech %, warns on mostly
  non-speech or an audible intro/outro, and suggests a `--start`/`--end` crop.
  `--json` adds `speech_ratio`, `speech_seconds`, `non_speech_seconds`,
  `speech_start_s`, `speech_end_s`, `speech_segments`, `analyzed_seconds`,
  `content_warning`, `suggested_crop`; dry-run adds `content_checked`,
  `content_sampled`, `content_warnings`. Advisory only: RE-USE is a speech
  enhancer and may silence music or noise.

### Batches

```bash
reuse enhance recordings/ --out-dir enhanced/                  # folder, recursively
reuse enhance a.wav b.wav c.wav                                # several files -> ./enhanced
reuse enhance recordings/ --out-dir enhanced/ --out-ext wav    # flac / wav / mp3 / m4a / mp4
reuse enhance recordings/ --out-dir enhanced/ --skip-existing  # resume
reuse enhance recordings/ --out-dir enhanced/ --skip-existing --trust-existing
reuse enhance recordings/ --out-dir enhanced/ --preserve-tree  # mirror sub-folders
reuse enhance recordings/ --out-dir enhanced/ --parallel 4     # up to 4 containers
reuse enhance "https://youtu.be/ID" --out-dir enhanced/ --limit 10 --min-duration 60
```

Files are packed into groups that share one container (`REUSE_BATCH_MB`
budget, default 256 MB). Outputs are `<stem>.enhanced.<ext>` (FLAC by default),
de-duplicated with `-1`/`-2`, and previous outputs are skipped. The
`.reuse-batch.json` manifest records the settings hash, input size/mtime and
output size, so changed settings or an upgrade re-run instead of trusting stale
output. `--skip-existing` resumes; outputs land atomically via `.part.<pid>`
files; the folder is single-writer (`.reuse-batch.lock`, stale locks broken).
Ctrl-C cleans up `.part` files, prints the summary, emits `"cancelled": true`
in `--json` and exits 130. `--parallel N` uses one streamed call per file on a
thread pool capped at 10 containers (faster wall time, same total cost). For
big folders see the [`reuse-batch` skill](skills/reuse-batch/SKILL.md) and its
free audit script `skills/reuse-batch/scripts/audit.py`.

The summary prints throughput and cost from measured container-seconds. The
batch `--json` object includes `out_dir`, `done`, `failed`, `seconds`, `gpu`,
`cost_usd`, `audio_seconds`, `gpu_seconds`, `container_seconds`, `throughput`,
`rtf`, `gpu_only_seconds`, `cpu_seconds`, `rtf_gpu`, `estimated_gpu_seconds`,
`estimate_ratio`, `estimated_model_gpu_seconds`, `estimated_cpu_seconds`,
`loudness_target`, `true_peak_target`, `input_lufs`, `output_lufs`,
`input_tp_dbtp`, `output_tp_dbtp`, `loudness_files`, `loudness_ok`,
`loudness_warnings`, `failed_files`, `skipped`, `retried`, `containers`,
`distinct_containers`, `deployed`, `cancelled`, `cancelled_files`, `youtube`
and `error`. Early exits still emit JSON.

The `youtube` field lists each link with `url`, `title`, `kind`, `id`,
`videos`, `downloaded`, `skipped`, `truncated` and `failed`.

`--dry-run` prints buckets, audio hours, wall, cost, output size (warning above
`OUTPUT_WARN_GB = 20`), content warnings and notes. Its `--json` adds `buckets`,
`groups`, `parallel_effective`, `containers`, `output_gb`, `startup_seconds`,
`cpu_seconds`, `dual_mono_files`, `deployed`, `content_checked`,
`content_sampled`, `content_warnings` and `settings.out_ext`; `settings.loudness`
and `settings.true_peak` are `null` unless `--loudness` / `--true-peak` is set
and are not part of the estimate.

### YouTube

`reuse enhance <url>` accepts a video, playlist or channel (or a bare
11-character id) and runs the batch pipeline. Outputs use the sanitized video
title; audio by default (native `m4a` hand-off), `--out-ext mp4` downloads and
keeps the video. Playlists/channels resolve up to 300 entries; `--limit` /
`--min-duration` curate them; `--dry-run` resolves metadata only.

Downloads use `yt-dlp` (optional extra: `pip install "reuse-server[youtube]"`
or `pip install yt-dlp`). When it is missing or YouTube asks for a bot check,
the native `blood-yt` downloader takes over automatically (build once from a
checkout with `reuse youtube-setup`; `REUSE_YT_BACKEND=blood`, `REUSE_BLOOD_YT`,
`REUSE_BLOOD_TIMEOUT_S` tune it). Public videos need no login. For
age-restricted/private videos the console shows a one-line "Sign in to
YouTube" hint with a `cookies.txt` upload (no keychain prompt); for the CLI set
`REUSE_YT_COOKIES=/path/to/cookies.txt` or
`REUSE_YT_COOKIES_FROM_BROWSER=chrome|safari|firefox|edge`. Downloads use an
isolated yt-dlp cache, resumable retries and a fresh extract on a signed-URL
403; a failed video is listed in `failed` / `failed_files` while the rest
continues.

### Cost model

The dry-run estimate, batch summary and audit script share `batch_cost.py`:

- Pricing: `GPU_PRICE = {"L40S": 1.99, "H100": 4.29}` $/h and
  `CPU_RAM_FACTOR = 1.05`; `STARTUP_S = 16` s per ephemeral container call
  (a deployed snapshot app uses 4 s).
- GPU rate: `RTF_48K` GPU-seconds per stereo audio-second at 50 % overlap is
  `48000: 0.096`, `32000: 0.070`, `24000: 0.051`, `16000: 0.033`. Mono or
  identical channels use `MONO_FACTOR = 0.5x`; `--amp none` uses
  `AMP_FACTOR_NONE = 1.12` (~12 %). Default context-padded windowing is 0.682
  of the 50 % table; an explicit hop uses `(window / hop) / 2` (floor 0.1).
- Per-file CPU/encode work (`CPU_S_PER_AUDIO_S`, seconds per audio-second):
  `FIXED_FILE_S = 1.2` s + wav 0.0015, flac 0.0025, mp3 0.010, m4a 0.013,
  mp4 0.010, opus 0.010, ogg 0.0025.
- Cost: `price_seconds(container_seconds, gpu)` = container-seconds / 3600 x
  price x 1.05; containers are reused per group.
- Output size (`GB_PER_HOUR`, 2-channel 48 kHz): wav 1.38, flac 0.38, mp3 0.06,
  m4a 0.06, mp4 0.09, opus 0.06, ogg 0.06; scaled by channels / 2 and
  (lossless) rate / 48000; warning above `OUTPUT_WARN_GB = 20`.
- `reuse calibrate [DIR]` compares recorded manifests with the model and
  suggests RTF constants. Deep detail: [`docs/performance.md`](docs/performance.md).

### Config, completions, watch and Quick Action

Defaults can live in `~/.config/reuse/config.toml` (or `REUSE_CONFIG=...`):
snake_case option names (`preset`, `sr`, `window`, `hop`, `amp`, `gpu`, `mono`,
`no_silence_skip`, `out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
`trust_existing`, `parallel`, `deployed`, `loudness`, `true_peak`, `eq`,
`progress`). Explicit flags win; invalid TOML or out-of-range values exit 2;
unknown keys warn.

- `reuse completion bash|zsh|fish` prints shell completions.
- `reuse watch <folder>` enhances files dropped into a folder (`--out-dir`,
  `--once`, `--interval`, `--settle`, plus the enhance options except crop).
- `reuse quick-action install` adds a macOS Finder Quick Action that enhances
  selected files next to the source (prepends Homebrew paths to PATH).

## Web console

`reuse web` serves the local console on `http://127.0.0.1:8765` (loopback only,
no token): drag-and-drop upload (with a page-wide drop overlay), waveform and
spectrogram scope, A/B input/output playback that keeps its position and
play state across switches, live job and batch progress with per-file activity
logs, a queue where each finished batch file opens its own matched input/output
in Monitor (plus a `‹ n / m ›` file switcher), a Results drawer, an EQ dialog
with live playback preview and 5 bands/presets, auto-save to a chosen folder
(works for single files, batches and YouTube downloads), and a YouTube panel
with a playlist picker (Up/Down to move, Enter to toggle, Shift+Up/Down to
extend the selection) and cookies.txt login. CLI
and agent jobs mirror into the console live (`POST /cli/sync`) and print a deep
link `http://127.0.0.1:8765/?job=<id>`; finished jobs land in the Results
drawer (24 h TTL). The browser preview decodes at a reduced rate to stay under
a 96 MB PCM cap (down to 8 kHz), and the estimate recomputes when the audio metadata loads, so it uses the real duration. A batch is one entry in the Runs
drawer; opening it restores its queue rows, batch strip and file switcher.
YouTube panel actions stay visible above the Run dock, and Enhance stays
disabled while added YouTube items are still downloading.

- **Results**: `GET /results` lists past jobs and batches; `DELETE
  /results/{id}` removes one. Finished results expire after
  `REUSE_RESULT_TTL_HOURS` (default `24`; `0` disables); cleanup also removes
  finished YouTube downloads and their `/results/yt/{id}` staging dirs.
- **Limits and callbacks**: optional rate limits via `REUSE_RATE_LIMIT_RPM`
  (default off) and `REUSE_RATE_LIMIT_BURST`; upload caps
  `REUSE_MAX_FILE_MB` (default 8192 local; deployed 512) and
  `REUSE_MAX_TOTAL_MB` (default 262144 local; deployed 1024);
  `REUSE_MAX_STORE_MB` bounds stored data (uploads and large results stream to
  disk). `REUSE_CORS_ORIGINS` allows extra origins; other origins and
  same-host different-port pages are refused. `POST /enhance` and `POST /batch`
  accept `callback_url` (http/https; loopback needs
  `REUSE_ALLOW_LOOPBACK_CALLBACKS=1`; IP-pinned, retried with backoff,
  `REUSE_CALLBACK_TIMEOUT_S` / `REUSE_CALLBACK_RETRY_S`).
- **YouTube login**: public videos need no login; age-restricted/private
  videos show "Sign in to YouTube" with a `cookies.txt` upload stored at
  `~/.cache/reuse/cookies.txt` (mode 0600; `DELETE /youtube/cookies` clears
  it). CLI: `REUSE_YT_COOKIES` or `REUSE_YT_COOKIES_FROM_BROWSER`.

See [`docs/web-console.md`](docs/web-console.md) for details. (**Optional
deployed console - local-only project, do not deploy:** `reuse deploy` refuses
unless `REUSE_ALLOW_DEPLOY=1`; `modal deploy` is blocked the same way.
`reuse deploy --web --token TOKEN` / `REUSE_WEB_TOKEN` would expose a token-protected
console with batch/YouTube functions persisted on the `reuse-results` Volume;
`reuse deploy --stop` stops an existing deployment. Normal local use needs none
of this.)

## HTTP API

The local console (`reuse web` / `web/dev_server.py`, no token) serves:

| route | |
|---|---|
| `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=&callback_url=` | audio bytes -> `{job, gpu}`; optional webhook |
| `GET /jobs/{id}` | live stage, progress, final metadata |
| `GET /jobs/{id}/result` | the enhanced file (409 until done; Range) |
| `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}` | stop / drop a job |
| `GET /modal/status` | Modal sign-in state |
| `POST /cli/sync` | mirror a CLI/agent job into the console |
| `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=&callback_url=` | create a batch (up to 500 files; `fmt=mp4` needs `--out-ext mp4`), then `POST /batch/{id}/upload?index=N` (streamed bytes) or `POST /batch/{id}/ingest?index=N` (`{"ingest": "<id>"}`) and `POST /batch/{id}/start` |
| `GET /batch/{id}` | stage, per-file status/progress, elapsed, audio, log tail |
| `GET /batch/{id}/file/{i}/result` (and `/source`) | result (Range) / input file |
| `POST /batch/{id}/cancel`, `DELETE /batch/{id}` | SIGINT a live run / drop a batch |
| `GET /youtube/status` | yt-dlp/backend/native downloader state, MP4 support (deployed route returns only `available`, `backend`, `version`, `hint`, `mp4`, `download_available`) |
| `POST /youtube/setup` | local console only: build the native `blood-yt` downloader in the background |
| `POST /youtube/resolve` | `{"url"}` -> video or playlist/channel listing |
| `POST /youtube/download` | `{"url", "quality": "audio"\|"video", "title"}` -> `{"ingest": id}` |
| `GET /youtube/download/{id}` (and `/source`), `DELETE /youtube/download/{id}` | poll, fetch or cancel a download |
| `POST /youtube/cookies`, `DELETE /youtube/cookies` | load or clear the console cookies.txt |
| `GET /store`, `POST /store/clear` | store usage / clear finished results |
| `GET /results`, `DELETE /results/{id}` | results library (jobs + batches) / delete one |
| `GET /history` (and `/runs`) | redirect to `/?runs=1`, opening the local console's Runs drawer |

A deployed web function (`modal_app.py::web`) exposes the same API with token
auth (`X-Reuse-Token`, `Authorization: Bearer`, `?token=` or the `reuse_token`
cookie; `GET /health` is public) and results on the `reuse-results` Volume.

## How it works

The CLI uploads a compressed source to a Modal GPU function. ffmpeg decodes it
to a disk-backed raw file (bounded RAM regardless of length), the bundled
`reuse_core` SEMamba engine processes it window by window (patched `mamba_ssm`
selective-scan kernels on the L40S/SM89 path, stock fallback elsewhere), and
the result streams back in the chosen format. Windows are context-padded (4 s
context each side, 8 s crossfade) unless an explicit hop selects Hann
overlap-add; near-silent windows pass through untouched. Large results are
served from disk by Range. `REUSE_UPLOAD_TIMEOUT_S` and
`REUSE_REQUEST_TIMEOUT_S` tune request timeouts.

### Performance

`RTF_48K` is calibrated to the Dec 26-27 sm_89 kernels: 48 kHz stereo at 50 %
overlap takes 0.096 GPU-s per audio-second (a 600 s stereo file takes ~39.5 s
GPU at the default windowing; mono is half). Throughput and calibration
details: [`docs/performance.md`](docs/performance.md); engineering history:
[`docs/engineering-log.md`](docs/engineering-log.md).

**What changed (context-padded default, REUS-74; superseded by REUS-78
below):** the default windowing became context-padded overlap-save with a
30 s window keeping its central 26 s (REUS-78 raised the default context to
4 s each side and the crossfade to 8 s). An explicit `--hop` selects the
legacy Hann overlap-add; `--preset quality` pins 24 s context-padded windows.
`batch_cost.overlap_factor` priced that 30/26/2 default at 0.577 of the 50 %
table (the current 30/22 default is 0.682; see REUS-78).

**What changed (balanced context edges, REUS-78):** the default context is 4 s
each side (`DEFAULT_CONTEXT_S = 4.0`, `context_seconds(window) = min(4 s,
window / 4)`), with an 8 s raised-cosine crossfade (`DEFAULT_CROSSFADE_S = 2 *
context`), and balanced edge windows keep the first/last speech.

## Development

```bash
python scripts/check_docs.py        # docs/skills match cli.py, batch_cost.py and web/dev_server.py
python scripts/check_attribution.py # commit messages carry no attribution trailers or agent names
```

`check_docs.py` checks CLI flags and subcommands, `--out-ext` choices, the
cost-model constants, batch `--json` fields, web endpoints and stale feature
claims. `tests/test_docs_guard.py` and `tests/test_attribution_guard.py` cover
drift in both. CI runs unit tests (`pytest tests/ -q
--ignore=tests/test_console_e2e.py`) and the browser console e2e suite
(`pytest tests/test_console_e2e.py -q`), each sharded in two
(`REUSE_TEST_SHARD=1/2` and `2/2`) on Ubuntu and Windows, with Chrome installed
for the e2e job. macOS is not in the CI matrix (hosted macOS runners are
unreliable); run `pytest tests/ -q` locally on macOS before merging. The
quality gate is a script too (it spends a little GPU time):
`scripts/eval_quality.py` (see [`docs/quality.md`](docs/quality.md)).

### Repo layout

```
cli.py           the `reuse` command (enhance, analyze, watch, web, ...)
pipeline.py      audio I/O, windowing, streaming encode, mp4 mux, EQ
reuse_core/      bundled audio engine (SEMamba, chunking, audio I/O, fused kernels)
modal_app.py     Modal app: GPU functions, batch runner, deployed web API
web/             local console (dev_server.py, index.html)
youtube.py       shared yt-dlp/blood-yt adapter (resolve, download, cookies)
batch_cost.py    shared cost model constants and functions
skills/          agent skills (`reuse`, `reuse-batch`) + audit script
scripts/         docs/attribution guards and helper scripts
tests/           pytest suite (unit + browser e2e)
docs/            performance, engineering log, web console and quality notes
blood/           native YouTube downloader sources (optional)
```

## License

MIT for the code; model weights are NVIDIA's under OpenMDW-1.1. See
[`LICENSE`](LICENSE).

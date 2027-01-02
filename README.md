# RE-USE Server

**NVIDIA NemotronLabs RE-USE speech enhancement on Modal GPUs.**

RE-USE is a 9.6 M-parameter SEMamba model for universal speech enhancement -
noise, reverb, clipping, bandwidth limitation and more, from 8 to 48 kHz. This
project runs it on Modal GPUs, handles files of any length with bounded memory,
keeps stereo stereo, and gives you three ways in: a `reuse` command, a local
web console, and an HTTP API.

> **Local-only: never deploy.** reuse-server is meant to run on your own
> machine. `reuse web` is the local console (binds `127.0.0.1` only); GPU jobs
> run ephemerally through `modal run` (`reuse enhance`) and stop when the
> command exits. `reuse deploy` is disabled by default and refuses unless
> `REUSE_ALLOW_DEPLOY=1` is set explicitly; `modal deploy` is blocked the same
> way. `reuse deploy --stop` is allowed (it only stops an existing
> deployment). Never create a public web endpoint. See [`AGENTS.md`](AGENTS.md)
> for the rule agents working on this repo must follow.

## Let your agent do it

Most people don't set this up by hand anymore. Paste this into your coding
agent:

```
Set up RE-USE Server for me. 1. Install this repo's two skills (`reuse` and `reuse-batch`) for yourself: `npx skills add Timmy6942025/reuse-server` (if `npx` is unavailable, read `skills/reuse/SKILL.md` and `skills/reuse-batch/SKILL.md` from the repo instead). 2. Clone https://github.com/Timmy6942025/reuse-server and install it without managing a venv: `uv tool install -e .` (or `pip install -e .` in a Python 3.11+ virtualenv if uv is unavailable). 3. Run `reuse doctor` and fix whatever it flags - in particular sign in to Modal with `modal setup`; if I don't have a Modal account, stop and ask me. 4. From now on use the `reuse` skill: ask me for an audio file, run `reuse analyze` on it, suggest settings, and enhance it once I confirm. Tell me the estimated cost before starting anything that spends GPU time.
```

The skills live under [`skills/`](skills/) and teach an agent the CLI, the web
console, the API, batch planning, cost rules and pitfalls. To update installed
copies later: `npx skills update reuse reuse-batch -y` (or `npx skills update`
for everything). `reuse update` also refreshes installed skill copies when the
repo's `skills/` directory changed.

## Quick start

Sign in to Modal once (a Modal account with a payment method; the Starter plan
includes $30/month of free compute):

```bash
pip install modal && modal setup
```

Then run it - no install, one global install, or from a clone:

```bash
# no checkout or environment to manage (uvx runs it isolated)
uvx --from git+https://github.com/Timmy6942025/reuse-server reuse enhance in.wav out.wav

# or keep `reuse` on PATH, isolated, without managing a venv
uv tool install git+https://github.com/Timmy6942025/reuse-server

# or from a clone
pip install -e .
reuse enhance in.wav out.wav
```

Requirements: `ffmpeg` on PATH and a Modal account; Python 3.11+ (or `uv`). The
model weights (~38 MB) download from Hugging Face on first use. `reuse init`
does the common setup (installs `yt-dlp`, installs both skills globally into
`~/.agents/skills`, checks Modal sign-in and runs `reuse doctor`).

### Staying up to date

- `uvx --from git+...` resolves `main` on every run - nothing to update.
- `uv tool install` updates with `uv tool upgrade reuse-server`; an editable
  install reflects the checkout directly.
- A clone updates with `reuse update` (fast-forward only; refuses when there
  are local changes). `reuse update --check` reports staleness without touching
  anything (exit 0 current, 1 behind, 2 error) and `reuse --version` prints the
  package version plus the checkout commit (`0.1.0+dcd118b`, `.dirty` with
  local changes).

## The `reuse` CLI

```bash
reuse enhance in.wav out.wav                       # adaptive rate, stereo, bf16, context-padded chunks
reuse enhance in.wav out.wav --preset quality      # adaptive rate + 24 s context-padded windows
reuse enhance in.wav out.wav --preset fast         # 32 kHz, auto windows, ~1.4x cheaper
reuse enhance in.wav out.wav --start 12 --end 42   # enhance only 12-42 s
reuse enhance talk.mp4 out.mp4                     # video in: enhanced audio back into the video
reuse enhance in.wav out.wav --amp none            # exact fp32
reuse enhance in.wav out.wav --loudness -16        # normalize to -16 LUFS, true peak -1 dBTP
reuse enhance in.wav out.wav --eq voice            # local post-process EQ preset
reuse enhance "https://youtu.be/dQw4w9WgXcQ" --out-dir ~/Desktop   # YouTube -> enhanced audio (batch)
reuse enhance "https://youtu.be/dQw4w9WgXcQ" --out-ext mp4          # keep the video picture
reuse analyze in.wav                              # inspect a file, suggest settings (local, free)
reuse analyze recordings/ --json                   # folder audit: buckets, dual mono, JSON
reuse calibrate enhanced/                          # compare recorded GPU-seconds with the cost model (local)
reuse doctor                                      # check ffmpeg, Modal sign-in, bundled engine
reuse init                                        # one-command setup (yt-dlp, skills, Modal check, doctor)
reuse status <job>                                # one-shot status and ETA for a console job
reuse wait <job>                                  # wait for a console job and print its result
reuse transcript <url> --query "phrase"           # find a phrase's timestamps in YouTube auto-subs
reuse web                                         # local web console (from a checkout)
reuse watch ~/Dropbox/recordings                  # watch a folder; new files -> recordings/enhanced/
reuse quick-action install                        # macOS Finder Quick Action: Enhance Audio with reuse
reuse youtube-setup                               # build the native YouTube downloader (from a checkout)
reuse completion bash                             # shell completions: bash | zsh | fish
reuse enhance recordings/ --dry-run               # plan + cost estimate, launch nothing
reuse deploy --stop                               # stop a deployed app if one exists
```

`reuse enhance --help` lists every option; the equivalent one-off without the
installed command is `modal run modal_app.py --input in.wav --output out.wav`.

| option | default | |
|---|---|---|
| `--preset quality\|fast` | - | shortcut for rate (quality also pins 24 s context-padded windows) |
| `--sr` | 0 | processing rate; `0` (default) picks it from the content: the file's rate, or 32 kHz for band-limited input |
| `--window` / `--hop` | auto / auto | window per pass; default context-padded chunks (30 s window, 4 s context each side, 8 s crossfade, 22 s hop = 1.364 passes). An explicit `--hop` selects Hann overlap-add (default window/2 = 50 % overlap) |
| `--amp` | bf16 | `bf16` (fast) or `none` (exact fp32) |
| `--gpu` | L40S | `L40S` (best value) or `H100` |
| `--mono` | off | mix to mono instead of per-channel |
| `--start` / `--end` | full file | crop, in seconds (accepts `mm:ss` / `hh:mm:ss`) |
| `--force` | off | overwrite an existing output; also allows enhancing in place (`--out-dir` = input folder) |
| `--json` | off | machine-readable result on stdout (progress stays on stderr) |
| `--progress` | off | keep the live progress bar even when stderr is not a terminal |
| `--deployed` | off | run on a deployed app if one exists (`REUSE_DEPLOYED=1` does the same); falls back to ephemeral `modal run` when nothing is deployed |
| `--loudness LUFS` | off | local loudness normalization of the enhanced output (-70 to -5 LUFS; e.g. `-16` podcasts, `-14` streaming) |
| `--true-peak dBTP` | -1.0 | true-peak ceiling for `--loudness` (-9 to 0 dBTP; requires `--loudness`) |
| `--eq PRESET` | off | local post-process EQ preset: `flat`, `voice`, `music`, `bass`, `treble`, `deess` |
| `--eq-bands FREQ:DB,...` | off | custom 5-band EQ, e.g. `80:4,320:2,5120:-3` (Hz:dB, +/-12) |
| `--limit N` | all | batch / playlist: enhance at most the first N inputs |
| `--min-duration S` | off | batch / playlist: skip inputs shorter than S seconds |
| `--name STEM` | input stem | single-file output filename stem |
| `--open` | off | open the finished output (or batch folder) in the default app |
| `--limit` / `--min-duration` | - | batch / playlist curation flags (see above) |
| `--out-dir DIR` | `./enhanced` | batch output folder |
| `--out-ext flac\|wav\|mp3\|m4a\|mp4` | flac | batch output format (`mp4` keeps the video picture) |
| `--preserve-tree` | off | mirror the input folder structure in the output folder |
| `--skip-existing` | off | resume: skip files the manifest says are already current |
| `--trust-existing` | off | with `--skip-existing`, trust existing outputs that have no manifest entry (has no effect without `--skip-existing`) |
| `--parallel N` | 1 | run up to N files at once on N containers, max 10 (faster wall time, not cheaper) |
| `--dry-run` | off | print the plan and cost estimate without launching anything |
| `--timeout S` | 14400 | `reuse wait`: wait limit in seconds |
| `--query TEXT` | all | `reuse transcript`: phrase to search in YouTube auto-subtitles |

The output format follows the output extension: `flac` (lossless default),
`wav` (f32), `mp3`, `m4a` (AAC) - and `mp4`, which copies the picture of a
video input and replaces its sound with the enhanced audio (it errors if the
input has no video). Encoder limits are checked before the GPU pass: `mp3`
takes at most 2 channels / 48 kHz, `m4a` and `mp4` at most 8 channels / 96 kHz,
and `flac` at most 8 channels. Two paths mean INPUT OUTPUT; a folder, more than
two paths, `--out-dir` or a YouTube link mean a batch.

### Loudness and true-peak

`--loudness LUFS` runs locally after the GPU pass (single file, batch, watch
and YouTube batches): it measures with ffmpeg `ebur128`, applies gain and a
4x-oversampled limiter at `--true-peak` (default `-1.0` dBTP), retrying up to 8
times to land within 0.3 LU and under the ceiling. Lossless outputs stay
lossless; lossy outputs are re-encoded in the same format; `mp4` copies the
video stream. Silent or sub-400 ms outputs are skipped. `--true-peak` without
`--loudness` is a usage error (exit 2). The single-file and batch `--json`
include the loudness report fields (`input_lufs`, `output_lufs`,
`input_tp_dbtp`, `output_tp_dbtp`, `loudness_target`, `true_peak_target`,
`loudness_files`, `loudness_ok`, `loudness_warnings`), and the manifest records
them per file.

### Content checks

`reuse analyze` and `reuse enhance --dry-run` run a free local speech vs
non-speech heuristic (up to 120 s for `analyze`, 30 s per file for dry-run,
sampled above 50 files). A `content:` line reports speech %, and a `warning:`
flags no speech, mostly non-speech (under 25 % speech-like), or an audible
non-speech intro/outro; it suggests a `--start`/`--end` crop when one is
available. `--json` adds `speech_ratio`, `speech_seconds`, `non_speech_seconds`,
`speech_start_s`, `speech_end_s`, `speech_segments`, `analyzed_seconds`,
`content_warning` and `suggested_crop` to each row; dry-run adds
`content_checked`, `content_sampled`, `content_warnings`. The heuristic is
advisory - RE-USE is a speech enhancer and may silence music or noise.

### Batches

```bash
reuse enhance recordings/ --out-dir enhanced/                    # a folder, recursively
reuse enhance a.wav b.wav c.wav                                  # several files: batch to ./enhanced
reuse enhance recordings/ --out-dir enhanced/ --out-ext wav      # flac (default) / wav / mp3 / m4a / mp4
reuse enhance recordings/ --out-dir enhanced/ --skip-existing    # resume an interrupted batch
reuse enhance recordings/ --out-dir enhanced/ --skip-existing --trust-existing
reuse enhance recordings/ --out-dir enhanced/ --preserve-tree    # mirror sub-folders
reuse enhance recordings/ --out-dir enhanced/ --parallel 4       # up to 4 containers (cap 10)
reuse enhance recordings/ --out-dir enhanced/ --progress         # bar even when stderr is not a TTY
reuse enhance "https://youtu.be/ID" --out-dir enhanced/ --limit 10 --min-duration 60
```

A folder, three-plus paths, `--out-dir` or any YouTube link select batch mode.
Files are packed into groups that each run on one container (`REUSE_BATCH_MB`
budget, default 256 MB) so startup is paid once per group. Outputs are
`<stem>.enhanced.<ext>` (lossless FLAC by default), de-duplicated with `-1`/`-2`
on collisions; previous outputs are skipped. The `.reuse-batch.json` manifest
records settings hash, input size/mtime and output size, so changed settings or
an upgrade re-run instead of reusing stale output; `--skip-existing` resumes an
interrupted batch and outputs are written atomically via `.part.<pid>` files.
The output folder is single-writer (`.reuse-batch.lock`, stale locks broken);
Ctrl-C cleans up `.part` files, prints the summary, emits `"cancelled": true`
in `--json` and exits 130. `--parallel N` runs each file as its own streamed
call on a bounded thread pool capped at 10 containers; it is faster wall time,
not cheaper. For big or mixed folders see the
[`reuse-batch` skill](skills/reuse-batch/SKILL.md) and the free local audit
script `skills/reuse-batch/scripts/audit.py`.

The summary prints throughput and cost from measured container-seconds
(`2.0 audio-min in 65 s (1.8x realtime) · L40S ~$0.04`). `--json` emits one
object on stdout with `out_dir`, `done`, `failed`, `seconds`, `gpu`,
`cost_usd`, `audio_seconds`, `gpu_seconds`, `container_seconds`, `throughput`,
`rtf`, `gpu_only_seconds`, `cpu_seconds`, `rtf_gpu`, `failed_files`, `skipped`,
`retried`, `containers`, `distinct_containers`, `deployed`, `cancelled`,
`cancelled_files`, `youtube`, `estimated_gpu_seconds`, `estimate_ratio`,
`estimated_model_gpu_seconds`, `estimated_cpu_seconds`, `loudness_target`,
`true_peak_target`, `input_lufs`, `output_lufs`, `input_tp_dbtp`,
`output_tp_dbtp`, `loudness_files`, `loudness_ok`, `loudness_warnings`, plus
`error` on an early failure. Early exits in batch mode still emit the JSON
object.

The `youtube` field lists each link with `url`, `title`, `kind`, `id`,
`videos`, `downloaded`, `skipped`, `truncated` and `failed`.

`--dry-run` prints the plan and cost estimate without launching anything:
per-bucket breakdown with share of GPU, audio hours, wall and cost, output
size (`OUTPUT_WARN_GB = 20` output-size warning above 20 GB), content warnings
and notes. `--json` adds `buckets`, `groups`, `parallel_effective`,
`containers`, `output_gb`, `startup_seconds`, `cpu_seconds`, `dual_mono_files`,
`deployed`, `content_checked`, `content_sampled`, `content_warnings` and
`settings.out_ext`, plus `settings.loudness` / `settings.true_peak`, `null` unless `--loudness` / `--true-peak` is set;
loudness runs locally after the GPU pass and is not in the estimate.

### YouTube links

`reuse enhance <url>` accepts a video, playlist or channel link (or a bare
11-character video id) and runs it through the batch pipeline (one container,
`[i/N]` progress, manifest, `--out-dir`, `--skip-existing`, `--parallel`,
`--deployed`, `--json`). Outputs are named from the sanitized video title;
audio only by default (`m4a` hand-off), `--out-ext mp4` downloads the video and
keeps the picture. Playlists/channels resolve up to 300 entries; local files
and links can mix in one batch; `--limit` / `--min-duration` curate playlists.
Downloads use `yt-dlp` (optional extra: `pip install "reuse-server[youtube]"`
or `pip install yt-dlp`); when yt-dlp is missing or YouTube asks for a bot
check, the native `blood-yt` downloader takes over automatically (build once
from a checkout with `reuse youtube-setup`; `REUSE_YT_BACKEND=blood`,
`REUSE_BLOOD_YT`, `REUSE_BLOOD_TIMEOUT_S` tune it). Public videos need no
login. If a video is age-restricted/private, the console shows a one-line
"Sign in to YouTube" hint with a `cookies.txt` upload (no OS keychain prompt);
for CLI runs set `REUSE_YT_COOKIES=/path/to/cookies.txt` or
`REUSE_YT_COOKIES_FROM_BROWSER=chrome|safari|firefox|edge`. Downloads run with
an isolated yt-dlp cache, resumable `--continue`/retries and a media-403
retry; a failed video is reported in `failed` / `failed_files` while the rest
continues. `--dry-run` resolves metadata only and estimates from reported
durations. `reuse transcript <url> --query "phrase"` greps auto-subtitles for
timestamps; `reuse status <job>` / `reuse wait <job>` poll console jobs.

### Cost model

The dry-run estimate, batch summary and audit script share `batch_cost.py`:

- `GPU_PRICE = {"L40S": 1.99, "H100": 4.29}` $/h and `CPU_RAM_FACTOR = 1.05`.
- `STARTUP_S = 16` s per container call (ephemeral `modal run` cold start; a
  deployed snapshot app uses 4 s).
- GPU seconds per stereo audio-second (`RTF_48K`, L40S SM89, bf16, 50 %
  overlap): `48000: 0.096`, `32000: 0.070`, `24000: 0.051`, `16000: 0.033` -
  mono or identical channels cost `MONO_FACTOR = 0.5x`, `--amp none` costs
  `AMP_FACTOR_NONE = 1.12` (~12 %). Default context-padded windowing is 0.682
  of the 50 % table; an explicit hop uses `(window / hop) / 2` (floor 0.1);
  files fitting one window are a single pass (0.5).
- Per-file CPU/encode work: `FIXED_FILE_S = 1.2` s + `CPU_S_PER_AUDIO_S`:
  wav 0.0015, flac 0.0025, mp3 0.010, m4a 0.013, mp4 0.010, opus 0.010,
  ogg 0.0025 seconds per audio-second (FLAC is 2.5 ms per audio-second).
- Cost: `price_seconds(container_seconds, gpu)` = container-seconds / 3600 x
  price x 1.05; containers are reused per group, parallel calls pay startup per
  container.
- Output size: `GB_PER_HOUR` as 2-channel 48 kHz (wav 1.38, flac 0.38,
  mp3 0.06, m4a 0.06, mp4 0.09, opus 0.06, ogg 0.06), scaled by channels / 2
  and (lossless) rate / 48000. Output size warning above `OUTPUT_WARN_GB = 20`.
- `reuse calibrate [DIR]` compares recorded manifests against the model and
  prints suggested RTF constants (`--json` for data). Deep details live in
  [`docs/performance.md`](docs/performance.md).

### Config file

Defaults can live in `~/.config/reuse/config.toml` (or `REUSE_CONFIG=...`):
snake_case long option names (`preset`, `sr`, `window`, `hop`, `amp`, `gpu`,
`mono`, `no_silence_skip`, `out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
`trust_existing`, `parallel`, `deployed`, `loudness`, `true_peak`, `eq`,
`progress`). Explicit CLI flags win; batch-only keys are ignored in single-file
mode; invalid TOML or out-of-range values exit 2; unknown keys warn.

### Shell completions, watch and Quick Action

- `reuse completion bash|zsh|fish` prints completions (e.g.
  `reuse completion zsh > ~/.zfunc/_reuse`).
- `reuse watch <folder>` enhances files dropped into a folder (options:
  `--out-dir`, `--once`, `--interval`, `--settle`, `--preset`, `--sr`,
  `--window`, `--hop`, `--amp`, `--gpu`, `--mono`, `--no-silence-skip`,
  `--out-ext`, `--parallel`, `--progress`, `--deployed`, `--loudness`,
  `--true-peak`). Only stable files are picked up; config defaults apply.
- `reuse quick-action install` adds a macOS Finder Quick Action that enhances
  selected files next to the source (the script prepends Homebrew paths to
  PATH so Finder finds ffmpeg/ffprobe).

## Web console

`reuse web` serves the local console on `http://127.0.0.1:8765` (binds
loopback only; no token). It has a local-only drag-and-drop upload, waveform
and spectrogram scope, A/B input/output playback, live job and batch progress,
a Results drawer, an EQ dialog (5 bands, presets, Reset/Apply), "Save next to
input" auto-save via the File System Access API, and a YouTube panel with
playlist picker and a one-click cookies.txt login. `POST /enhance` and
`POST /batch` jobs run through `reuse enhance` / batch; CLI and agent jobs
sync live into the console (`POST /cli/sync`) and print a deep link
`http://127.0.0.1:8765/?job=<id>`. Finished jobs land in the Results drawer
(24 h TTL) and can be downloaded, zipped ("All") or reopened. The browser
preview decodes at a reduced rate to stay under a 96 MB PCM cap (down to
8 kHz; a 14-minute stereo file decodes at the reduced rate) and the estimate
recomputes when the audio metadata loads, so it uses the real duration.

**Results library and TTL:** `GET /results` lists past jobs and batches (id,
created, files, status, size, download links) and `DELETE /results/{id}`
removes one. Finished results expire after `REUSE_RESULT_TTL_HOURS` (default
`24`; `0` disables expiry); cleanup runs on new jobs/batches,
`POST /store/clear`, `GET /results` and in the GPU container's `run()`, and
also removes finished YouTube downloads/ingest records and their
`/results/yt/{id}` staging dirs.

**Rate limits, caps, CORS, callbacks:** optional rate limiting via
`REUSE_RATE_LIMIT_RPM` (default off) and `REUSE_RATE_LIMIT_BURST`; upload caps
`REUSE_MAX_FILE_MB` (default 8192 for the local console; the deployed console
uses 512) and `REUSE_MAX_TOTAL_MB` (default 262144 local; deployed 1024);
`REUSE_MAX_STORE_MB` bounds stored inputs/results (default 262144 MB local,
with disk-streamed uploads and results over 256 MB kept on disk); `REUSE_CORS_ORIGINS`
allows extra origins, while other origins and same-host different-port pages
are refused; `POST /enhance` and `POST /batch` accept `callback_url` (http or
https, loopback allowed only with `REUSE_ALLOW_LOOPBACK_CALLBACKS=1`; IP
pinned against DNS rebinding, bounded retries with backoff, timeout
`REUSE_CALLBACK_TIMEOUT_S`, retry delay `REUSE_CALLBACK_RETRY_S`). See
[`docs/web-console.md`](docs/web-console.md).

**YouTube login:** public videos need no login. For age-restricted/private
videos the panel shows "Sign in to YouTube" with a "load cookies.txt" link
(exported once from a browser extension; stored at `~/.cache/reuse/cookies.txt`,
mode 0600; `DELETE /youtube/cookies` clears it) - no OS keychain prompt. CLI:
`REUSE_YT_COOKIES` or `REUSE_YT_COOKIES_FROM_BROWSER`.

**Optional deployed console (local-only project - do not deploy):** reuse-server
is meant to run locally; `reuse deploy` refuses unless `REUSE_ALLOW_DEPLOY=1`
is set explicitly and `modal deploy` is blocked the same way. `reuse deploy --web --token TOKEN`
/ `REUSE_WEB_TOKEN` would expose the public console with token auth,
batch/YouTube functions persisted on the `reuse-results` Volume;
`reuse deploy --stop` stops any existing deployment. In normal local use there
is nothing to deploy.

## HTTP API

The local console (`reuse web` / `web/dev_server.py`, no token) serves:

| | |
|---|---|
| `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=&callback_url=` | body = audio bytes, returns `{job, gpu}`; optional webhook on completion/failure |
| `GET /jobs/{id}` | live stage, progress and final metadata |
| `GET /jobs/{id}/result` | the enhanced file (409 until done; Range supported) |
| `POST /jobs/{id}/cancel` | ask a running job to stop |
| `DELETE /jobs/{id}` | drop a job and its result |
| `GET /modal/status` | Modal sign-in state (local console) |
| `POST /cli/sync` | mirror a CLI/agent job into the console (stage, progress, log, result) |
| `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=&callback_url=` | create a batch (up to 500 files; `fmt=mp4` needs a CLI with `--out-ext mp4`; optional webhook) |
| `POST /batch/{id}/upload?index=N` | raw bytes for slot N (streamed to disk) |
| `POST /batch/{id}/ingest?index=N` | body `{"ingest": "<id>"}` - move a finished YouTube download into slot N |
| `POST /batch/{id}/start` | run one CLI batch invocation (`reuse enhance ... --out-dir ... --out-ext ... --progress`) |
| `GET /batch/{id}` | stage, per-file status/progress, elapsed, audio, log tail |
| `GET /batch/{id}/file/{i}/result` (and `/source`) | result (Range supported) / the input file |
| `POST /batch/{id}/cancel` | SIGINT a live run (unfinished files settle as `cancelled`) |
| `DELETE /batch/{id}` | drop a batch (cancels a live run) |
| `GET /youtube/status` | yt-dlp availability/version, effective backend, native downloader availability and setup state, whether MP4 batches are supported (full status is the local console; the deployed route returns only `available`, `backend`, `version`, `hint`, `mp4`, `download_available`) |
| `POST /youtube/setup` | local console only: build the native `blood-yt` downloader into `~/.cache/reuse/blood-yt` in the background (no sudo, no prompts) |
| `POST /youtube/resolve` | body `{"url"}` -> video or playlist/channel listing (yt-dlp; local console falls back to blood-yt on a bot check) |
| `POST /youtube/download` | body `{"url", "quality": "audio"\|"video", "title"}` -> `{"ingest": id}` |
| `GET /youtube/download/{id}` (and `/source`), `DELETE /youtube/download/{id}` | poll, fetch, cancel a download |
| `POST /youtube/cookies`, `DELETE /youtube/cookies` | load or clear the console's cookies.txt |
| `GET /store`, `POST /store/clear` | store usage and clearing finished results |
| `GET /results`, `DELETE /results/{id}` | server-side results library (jobs + batches) and per-result deletion |

A deployed web function (`modal_app.py::web`) exposes the console API with
token auth (`X-Reuse-Token`, `Authorization: Bearer`, `?token=` or the
`reuse_token` cookie; `GET /health` is public) with results persisted on the
`reuse-results` Volume at `/results`.

## How it works

The CLI uploads a compressed source to a Modal GPU function; the audio is
decoded to a disk-backed `f32le` raw file via ffmpeg (bounded RAM regardless of
file length), processed window by window by the bundled `reuse_core` SEMamba
engine (patched `mamba_ssm` selective-scan kernels on the L40S/SM89 path, stock
fallback elsewhere), and streamed back as the final format. Windows are
context-padded (4 s context each side, 8 s crossfade) unless an explicit hop
selects Hann overlap-add; near-silent windows pass through untouched. The
server returns chunks as it encodes; results over ~256 MB are served from disk
by Range. `REUSE_UPLOAD_TIMEOUT_S` and `REUSE_REQUEST_TIMEOUT_S` tune request
timeouts.

### Performance

`RTF_48K` is calibrated to the Dec 26-27 sm_89 kernels: 48 kHz stereo at 50 %
overlap takes 0.096 GPU-s per audio-second (a 600 s stereo file takes ~39.5 s
GPU at the default context-padded windowing; mono is half). Throughput and
calibration details are in [`docs/performance.md`](docs/performance.md) and the
engineering history in [`docs/engineering-log.md`](docs/engineering-log.md).

**What changed (context-padded default, REUS-74; superseded by REUS-78
below):** the default windowing became context-padded overlap-save with a
30 s window keeping its central 26 s (2 s context each side; REUS-78 raised
the default context to 4 s each side and the crossfade to 8 s). An explicit
`--hop` selects the legacy Hann overlap-add; `--preset quality` pins 24 s
context-padded windows. `batch_cost.overlap_factor` priced that 30/26/2 default
at 0.577 of the 50 % table (the current 30/22 default is 0.682; see REUS-78),
and the streaming path shares the same planner and weights.

**What changed (balanced context edges, REUS-78):** the default context is 4 s
each side (`DEFAULT_CONTEXT_S = 4.0`, `context_seconds(window) = min(4 s,
window / 4)`), with an 8 s raised-cosine crossfade (`DEFAULT_CROSSFADE_S = 2 *
context`), and balanced edge windows keep the first/last speech. See the
engineering log for measured A/B results.

## Deployment notes

reuse-server is local-only and never meant to be deployed. `reuse deploy` is
disabled by default (requires `REUSE_ALLOW_DEPLOY=1`); `modal deploy` is
blocked the same way. `--deployed` / `REUSE_DEPLOYED=1` is a read path that
uses a deployed app only if one already exists and otherwise falls back to
ephemeral `modal run` (startup 16 s vs the ~4 s snapshot startup of a deployed
app). `reuse deploy --stop` stops an existing deployment. See
[`docs/web-console.md`](docs/web-console.md) for the deployed API surface.

## Checks and CI

Two stdlib guardrails keep the docs and history honest; the CI `guardrails`
job runs both on every push and pull request, alongside the test matrix:

```bash
python scripts/check_docs.py        # docs/skills match cli.py, batch_cost.py and web/dev_server.py
python scripts/check_attribution.py # commit messages carry no attribution trailers or agent names
```

`check_docs.py` checks CLI flags and subcommands, `--out-ext` choices, the
cost-model constants, batch `--json` fields, web endpoints and stale feature
claims; `check_attribution.py` scans commit messages in the PR/push range.
`tests/test_docs_guard.py` and `tests/test_attribution_guard.py` cover drift in
both. CI runs unit tests
(`pytest tests/ -q --ignore=tests/test_console_e2e.py`) and the browser console
e2e suite (`pytest tests/test_console_e2e.py -q`), each sharded in two
(`REUSE_TEST_SHARD=1/2` and `2/2`) on Ubuntu and Windows, with Chrome installed
for the e2e job. macOS is not in CI (hosted macOS runners are unreliable); run
`pytest tests/ -q` locally on macOS before merging - macOS is not in the CI matrix,
while Ubuntu and Windows cover the cross-platform paths. The quality
gate is a script too (it spends a little GPU time): `scripts/eval_quality.py`
(see [`docs/quality.md`](docs/quality.md)).

## Repo layout

```
cli.py           the `reuse` command (enhance, analyze, watch, web, ...)
pipeline.py      audio I/O, windowing, streaming encode, mp4 mux, EQ hook-up
reuse_core/      bundled audio engine (SEMamba, chunking, audio I/O, fused kernels)
modal_app.py     Modal app: GPU functions, batch runner, deployed web API
web/             local console (dev_server.py, index.html, youtube.py shim)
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

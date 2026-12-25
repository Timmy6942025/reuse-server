---
name: reuse
description: How to run RE-USE speech enhancement (denoise, dereverb, restore, bandwidth-extend) on Modal GPUs with the `reuse` CLI or local web console from the reuse-server project. Use this whenever the user wants to clean up speech audio, remove background noise or reverb, restore a muffled or band-limited recording, wants a noisy podcast/interview/sermon/voice memo enhanced, or asks about RE-USE, reuse-server or `reuse enhance`. Also use it when a task involves enhancing audio at 8-48 kHz, processing very long recordings with bounded memory, or estimating Modal GPU time and cost for an audio job.
---

# Using RE-USE Server

RE-USE is NVIDIA's universal speech-enhancement model (9.6 M-param SEMamba):
it denoises, dereverbates, fixes clipping/codec damage and extends bandwidth,
8-48 kHz in and out. This project runs it on Modal GPUs. This skill is about
*using* it, not training or modifying it.

**Local-only: never deploy.** reuse-server is meant to run on the user's machine.
`reuse web` is the local console (binds `127.0.0.1` only); GPU jobs run
ephemerally via `modal run` (`reuse enhance`) and stop when the command exits.
Never run `reuse deploy` or `modal deploy` and never create a public web
endpoint. `reuse deploy` is disabled by default and refuses unless
`REUSE_ALLOW_DEPLOY=1` is set explicitly; do not set it. `reuse deploy --stop`
only stops an existing deployment. `--deployed` / `REUSE_DEPLOYED=1` is a read
path that falls back to ephemeral `modal run` when nothing is deployed.

## Prerequisites

- A Modal account with a payment method (Starter includes $30/month of free
  compute). Sign in once with `modal setup` - or, when the web console is
  running locally, click **Sign in with Modal**.
- The project installed: `pip install -e .` (this puts the `reuse` command on
  PATH; `pip install modal` first if needed) - or nothing installed at all:
  `uvx --from git+https://github.com/Timmy6942025/reuse-server reuse ...` -
  or one global install with no venv to manage:
  `uv tool install git+https://github.com/Timmy6942025/reuse-server`.
- An audio file - anything ffmpeg reads (wav/mp3/m4a/flac/ogg/... even a
  video's audio track).
- Stuck on setup rather than audio? `reuse doctor` checks ffmpeg, the Modal
  sign-in and the bundled engine, and prints the exact fix for whatever is missing
  (all local and free).
- Keep a checkout current before trusting its behaviour: `reuse update --check`
  (exit 0 current, 1 behind, 2 error; add `--json` for a machine-readable
  result) and `reuse update` to fast-forward - it refuses when there are local
  changes, and refreshes installed skill copies when `skills/` changed.
  `reuse --version` prints the commit. `uvx` installs need nothing
  (they resolve `main` on each run); a `uv tool install` updates with
  `uv tool upgrade reuse-server`.

## Workflow

1. **Inspect** the file first:
   ```bash
   reuse analyze in.wav          # files or whole folders; --json for scripting
   ```
   It prints duration, rate, channels, bandwidth, noise floor, a suggested
   processing rate and a `content:` line (speech % and seconds vs non-speech)
   per file. Cheap and local - no GPU. A `warning:` line flags files with no
   detectable speech (clips of at least 1 s; shorter clips are not flagged as
   "no speech"), mostly non-speech content (under 25 % speech-like - music,
   rain, noise) or an audible non-speech intro/outro of 1 s or more that is not
   speech-like, and suggests a `--start`/`--end` crop when one is available; a
   suggested crop covers every detected speech segment (bounds are rounded
   outward to 0.1 s) and never cuts detected speech. `--json` adds
   `speech_ratio`, `speech_seconds`,
   `non_speech_seconds`, `speech_start_s`, `speech_end_s`, `speech_segments`,
   `analyzed_seconds`, `content_warning` and `suggested_crop`. The heuristic is
   advisory: RE-USE is a speech enhancer and may silence music or noise, so
   check flagged files before spending GPU time.
   `reuse enhance ... --dry-run` runs the same check (up to 30 s per file,
   sampled above 50 files); without `--json` it prints `warning: <name>:
   <message>` lines plus a `content: N file(s) checked, M flagged` summary,
   and `--json` adds `content_checked`, `content_sampled` and
   `content_warnings`.

2. **Pick settings.** Defaults are good for most speech:
   - `reuse enhance in.wav out.wav` - adaptive rate (the file's own rate; 32 kHz
     for band-limited input), auto window (up to 30 s), context-padded chunks
     (4 s context each side, 8 s crossfade, balanced edge keeps), stereo per
     channel, bf16.
   - `--preset quality` - adaptive rate + 24 s context-padded windows (best
     fidelity).
   - `--preset fast` - 32 kHz with auto windows, ~1.4x cheaper than 48 kHz
     (32 kHz measured at 0.73x the GPU time of 48 kHz).
   - **Band-limited input** (content edge below ~7 kHz, phones/old recordings):
     process at 32 kHz (`--sr 0` - the default - or either preset picks it). The
     model synthesises the missing high band; above ~12 kHz nothing is audible,
     so 48 kHz buys nothing there. Keep the native rate for genuinely wideband
     sources.
   - **Long files**: no flags needed - it streams window by window (a 5-hour
     file runs with well under 1 GB of RAM).
   - **Folders / many files**: `reuse enhance <folder-or-files...> [--out-dir OUT]`
     processes them in ONE container per group, so startup is paid once for the
     files a container holds (a folder or three-plus paths switches to batch
     automatically; exactly two files need `--out-dir`, otherwise they read as
     IN OUT; OUT defaults to ./enhanced). `REUSE_BATCH_MB` (default 256, float;
     0 = one file per call) is the per-container input budget: files are packed
     in order into groups within it, each group goes to one container call, and
     a single file larger than the budget is sent whole with a warning. Outputs
     are `<stem>.enhanced.<ext>` (lossless FLAC by default; `--out-ext` takes
     `wav`, `mp3`, `m4a` or `mp4`), de-duplicated with `-1`/`-2` on the
     case/Unicode-folded name; previous outputs (`*.enhanced.*` or folders with
     `.reuse-batch.json`) are skipped. `--skip-existing` resumes an interrupted
     batch: the `.reuse-batch.json` manifest records the resolved path, settings
     hash (including pipeline version), input size/mtime, output name and output
     size, so changed settings or an upgrade re-run instead of silently reusing
     stale output; with no manifest at all, `--trust-existing` lets
     `--skip-existing` vouch for existing outputs. The output folder is
     single-writer (`.reuse-batch.lock`, exit 2 if busy; stale locks broken);
     results land via per-process `.part.<pid>` files only when every chunk
     arrived, and `.part` files are swept on success, failure and Ctrl-C (exit
     130, `--json` `"cancelled": true`). `--preserve-tree` mirrors the input
     sub-folders. `--parallel N` runs each file as its own streamed call on a
     bounded thread pool of N workers (capped at 10 containers; faster wall
     time, not cheaper - each pays its own startup; measured gains ~1.0x-1.5x
     on skewed durations, better on uniform batches, never assume N-fold).
     `--progress` keeps the live bar when stderr is not a TTY. Batch-only flags
     (`--out-ext`, `--skip-existing`, `--preserve-tree`, `--trust-existing`)
     are a usage error in single-file mode; `--parallel` there is a note. For a
     big or mixed folder, read the `reuse-batch` skill first: it has the free
     audit script, bucketing, a cost table and launch hygiene.
   - **YouTube links**: `reuse enhance <url>` takes a single video, playlist or
     channel link (or a bare 11-character video id) and runs it through the
     same batch pipeline (one container, `[i/N]` progress, manifest,
     `--out-dir`, `--skip-existing`, `--parallel`, `--deployed`, `--json`).
     Outputs are named from the sanitized video title
     (`<title>.enhanced.<ext>`, falling back to the video id), de-duplicated
     with `-1`/`-2` when titles collide. Audio only by default; `--out-ext mp4`
     downloads the video and keeps the picture. Playlists and channels resolve
     first (up to 200 entries, with a note when truncated); local files and
     links can mix in one batch. Downloads go to a temp folder that is cleaned
     up on exit, failure or Ctrl-C. `--skip-existing` checks the manifest by
     the video's canonical URL before downloading, so finished videos are not
     downloaded again. `--dry-run` resolves metadata only (no download) and
     estimates from the reported durations. yt-dlp is an optional extra
     (`pip install "reuse-server[youtube]"` or `pip install yt-dlp`); when it
     is missing or YouTube asks for a bot check, the native `blood-yt`
     downloader takes over automatically with no cookies or password prompts.
     Build it once from a repo checkout with `reuse youtube-setup` (installs
     the Blood toolchain into `~/.blood` if absent and writes
     `~/.cache/reuse/blood-yt`; no sudo, keychain or prompts; `blood/yt` is
     not in the wheel, so uvx/uv tool installs need a clone for this step).
     `REUSE_YT_BACKEND=blood` tries blood-yt first;
     `REUSE_YT_COOKIES` / `REUSE_YT_COOKIES_FROM_BROWSER` remain an advanced
     yt-dlp session option. A failed download in a playlist is reported and
     counted in `failed`/`failed_files` (keyed by the video URL) while the rest
     continues; if every download fails the command exits 2 without launching a
     container.
   - **Crop**: `--start 12 --end 42` enhances only that range and returns only
     that range.
   - `--dry-run` prints the plan, settings and cost estimate for any enhance
     (a single file or a batch) and launches nothing.
   - `--amp none` = exact fp32 (~12 % slower); `--mono` mixes down instead of
     processing each channel. Dual-mono files (the same signal in every
     channel) are detected and processed once automatically with the layout
     kept - so `--mono` only matters when you want mono output.
   - **GPU**: `--gpu H100` exists, but the custom sm_89 kernels only load on
     L40S (SM89; L4 is SM89 too); H100 (SM90) falls back to the stock path
     and costs ~2x as much. Stay on the L40S default.
   - Near-silent stretches (windows under -55 dBFS) pass through untouched
     instead of hitting the model; `--no-silence-skip` disables that.
   - **Output format follows the output extension**: flac (default), wav, mp3,
     m4a - and mp4, which puts the enhanced audio back into a video input
     (picture copied, sound replaced; needs a video input). In a batch,
     `--out-ext` picks the format (including `mp4`; video inputs with an
     audio-only format get a note that only the enhanced audio is kept).
   - **Loudness / true peak (opt-in)**: `--loudness -16` normalizes the
     enhanced output to an integrated target (-70 to -5 LUFS; -16 is common for
     podcasts, -14 for streaming) and `--true-peak -1.0` sets the ceiling (-9 to
     0 dBTP, default -1.0 when `--loudness` is on; `--true-peak` without
     `--loudness` is a usage error). It runs locally after the GPU pass with
     ffmpeg `ebur128` + gain + a 4x-oversampled limiter, retries up to 8 times
     (adjusting gain and limiter headroom) to land within 0.3 LU and under the
     ceiling. The ceiling is enforced on the written output: if the limiter
     cannot meet it the file fails with an error; if the target is not
     reachable under the ceiling for the content (e.g. `-5` LUFS with `-9`
     dBTP on high-crest audio), the loudest ceiling-compliant result is kept
     and reported with `loudness_ok: false`, `loudness_warning` and the
     achieved values (a warning is printed). It keeps lossless outputs
     lossless (flac/wav f32), re-encodes lossy outputs in the same format at the
     probed audio-stream bitrate (for mp4, the audio stream's bitrate, not the
     container's video+audio bitrate; mp4 copies the video stream), and skips
     silent or sub-400 ms outputs (`loudness_skipped: "silent"`,
     `loudness_ok: null`). Works in single-file, batch, watch and YouTube runs;
     the settings hash includes both values, so changing them re-runs
     `--skip-existing` files. The model is not gain-invariant, so normalize
     *after* enhancement (this flag), never before.
   - **Config file**: defaults can live in `~/.config/reuse/config.toml` (or
     `REUSE_CONFIG=/path/to/config.toml`). Keys are the long option names in
     snake_case: `preset`, `sr`, `window`, `hop`, `amp`, `gpu`, `mono`,
     `no_silence_skip`, `out_ext`, `out_dir`, `preserve_tree`, `skip_existing`,
     `trust_existing`, `parallel`, `deployed`, `loudness`, `true_peak`,
     `progress`. Explicit CLI flags win over the config file, which wins over
     built-in defaults. Batch-only keys (`out_ext`, `out_dir`, `preserve_tree`,
     `skip_existing`, `trust_existing`, `parallel`) are ignored in single-file
     mode; `force`, `start`, `end`, `dry_run` and `json` are not configurable.
     A missing default file is silent, a missing explicit `REUSE_CONFIG` warns,
     unknown keys warn and are ignored, and invalid TOML or out-of-range values
     exit 2. `reuse enhance` and `reuse watch` both read it.
   - **Shell completions**: `reuse completion bash|zsh|fish` prints a completion
     script for the subcommands and flags (e.g. `reuse completion zsh > ~/.zfunc/_reuse`).

3. **Enhance**:
   ```bash
   reuse enhance in.wav out.wav            # progress streams from the GPU job
   ```
   The command exits when the job is done and the Modal app stops itself.
   Only the seconds it ran are billed. Add `--json` to get one machine-readable
   object on stdout (output path, seconds, audio seconds, GPU, cost) while
   progress stays on stderr - use it when an agent consumes the result. In
   batch mode `--json` emits one summary object with `out_dir`, `done`,
   `failed` (excludes cancelled files), `seconds`, `gpu`, `cost_usd`,
   `audio_seconds`, `gpu_seconds`, `container_seconds`, `throughput`, `rtf`
   (GPU seconds per audio second), `gpu_only_seconds`, `cpu_seconds`, `rtf_gpu`,
   `estimated_gpu_seconds`, `estimate_ratio`, `estimated_model_gpu_seconds`,
   `estimated_cpu_seconds`, `loudness_target`, `true_peak_target`, `input_lufs`,
   `output_lufs`, `input_tp_dbtp`, `output_tp_dbtp`, `loudness_files`,
   `loudness_ok`, `loudness_warnings`,
   `failed_files`, `skipped`, `retried`, `containers`, `distinct_containers`,
   `deployed`, `cancelled`, `cancelled_files`, `youtube`, plus `error` on an
   early failure. `gpu_seconds` is the measured server GPU time (including
   per-file CPU/encode work); `gpu_only_seconds` is that minus `cpu_seconds`,
   and `rtf_gpu` is `gpu_only_seconds` / `audio_seconds`. `estimated_gpu_seconds`
   is the model's GPU + CPU/encode seconds (matching measured `gpu_seconds`),
   with `estimated_model_gpu_seconds` and `estimated_cpu_seconds` as its parts;
   `estimate_ratio` is measured `gpu_seconds` / `estimated_gpu_seconds`. The
   loudness fields are null/0 when `--loudness` was not used. `loudness_ok` is
   true when every non-skipped file met the target under the ceiling, false
   when any did not, and null when `--loudness` was off or all files were
   skipped; `loudness_warnings` counts files with `loudness_ok: false`.

   Single-file `--json` adds the loudness report fields (`input_lufs`,
   `input_tp_dbtp`, `output_lufs`, `output_tp_dbtp`, `loudness_target`,
   `true_peak_target`, `loudness_gain_db`, `loudness_limited`,
   `loudness_attempts`, `loudness_skipped`, `loudness_ok`, `loudness_warning`)
   when `--loudness` is on.

   The `youtube` field lists each link passed to `reuse enhance` with `url`,
   `title`, `kind`, `id`, `videos`, `downloaded`, `skipped`, `truncated` and
   `failed` (objects with `url`, `title`, `error`); it is `[]` for local
   batches. Download failures also appear in `failed_files` keyed by the video
   URL and count in `failed`.

   **Faster startup (optional, disabled by default):** reuse-server is
   local-only and never meant to be deployed. `reuse deploy` refuses unless
   `REUSE_ALLOW_DEPLOY=1` is set explicitly; do not deploy. `reuse deploy --stop`
   stops an existing deployment. If a deployment already exists, `reuse deploy`
   deploys `modal_app.py` once (prints the app id/URL) and `reuse deploy --web
   --token TOKEN` (or `REUSE_WEB_TOKEN=... reuse deploy --web`) also enables the
   deployed web console; plain `reuse deploy` without a token leaves the web
   endpoint disabled (`503`). Then `reuse enhance ... --deployed` (or
   `REUSE_DEPLOYED=1`) runs on the deployed app so Modal's GPU memory snapshot
   applies: measured restored startup is 1.8-3.9 s call -> first event (first
   hit 10.5 s while creating the snapshot) versus 8.8 s call -> first event /
   12.4 s process -> first event ephemeral. If the app is not deployed or
   unreachable, the run prints one note and falls back to the ephemeral
   `modal run` path. Modal snapshots are per worker type, so the first few
   calls of a fresh deployment may each create one (10-17 s); later calls on a
   warm worker type restore in 1.8-3.9 s. A deployed app also bills up to 10 s
   scaledown idle after its last call.

4. **Verify** the result: `ffprobe out.wav` should show the same sample rate
   and channel count as the input and a matching duration (cropped length when
   cropping). For a quick sanity check compare band energy above 8 kHz before
   and after - a band-limited input should gain a restored high band.

## Cost

L40S (SM89) is $1.99/h; H100 $4.29/h. Rule of thumb: a 30 s clip is ~1-2 cents
including container startup, a 10-minute stereo file is ~$0.04 at 48 kHz with
the context-padded default (~$0.06 with explicit `--hop 15` Hann 30/15;
~$0.03 at 32 kHz - where band-limited speech runs by default), and a mono
source is 0.5x that (channels run sequentially). `--amp none` adds ~12 %.
These come from the shared `batch_cost.py` model, calibrated to the Dec 24-25
sm_89-only kernels on L40S (SM89): RTF 0.11 at 48 kHz, 0.08 at 32 kHz, 0.058
at 24 kHz, 0.038 at 16 kHz (stereo, bf16, 50 % overlap; measured production
600 s stereo GPU pass 45.5 s at the default context-padded 30/22 windowing =
0.076 GPU-only RTF, 0.682 of the 50 % table; the old pre-kernel measurement
was 0.317 steady state / 0.327 incl. decode + FLAC encode); the default
context-padded chunks (30 s window, 4 s context each side, 22 s hop) price at
0.682 of that table (0.075 for stereo 48 kHz, 0.0375 mono); per-file CPU
1.2 s + 2.5 ms/audio-s for FLAC; startup 16 s per container (a conservative
upper bound: measured 8.8 s call -> first event ephemeral with a small upload,
21.3 s in REUS-14 including a 55 MB upload; 1.8-3.9 s call -> first event on a
snapshot-restored deployed app) dominates very short clips. With the sm_89-only
kernels the measured mono 48 kHz bf16 25 % overlap rate is 0.062 GPU-only
(L40S, Dec 25: 37.4 s GPU pass, 57.4 s end-to-end wall, ~$0.033 for a 600 s
file with the pipeline-efficiency integration; production 77.0 s / $0.045 on
current main; see `docs/performance.md`). The balanced context default
(REUS-78: 4 s context, 8 s crossfade, 22 s hop, 27 windows) measures 43.3 s /
$0.0242 for the 600 s mono file (GPU pass 25.1 s, GPU-only RTF 0.042); the
REUS-74 2 s-context default on current main `510931a1` measures 44.6 s /
$0.0232 for the 600 s mono file (GPU pass 23.4 s, GPU-only RTF 0.039) and
71.8 s / $0.0388 for the 600 s stereo file (GPU pass 45.5 s, GPU-only RTF
0.076); explicit `--hop 15` on the same branch measures 56.1 s / $0.0312 mono
and 99.3 s / $0.0577 stereo (REUS-73). With the REUS-77 wall-overhead changes the REUS-74 config
measures 44.3 s / $0.0242 mono and 66.2 s / $0.0364 stereo in batch mode
(4-run means; server-side elapsed 22.2 s / 44.1 s, outputs byte-identical).
With `--deployed` /
`REUSE_DEPLOYED=1` the estimate and summary use the deployed snapshot startup
constant of 4 s instead of 16 s (and note the 10 s scaledown idle). If a run
would be large or repeated, say what it will roughly cost before starting it.
After a real run, `reuse calibrate [DIR] [--json]` compares the recorded
GPU-seconds in `.reuse-batch.json` with the model offline and suggests updated
RTF constants (it never edits `batch_cost.py`). The batch summary separates
GPU-only time from per-file CPU/encode time (`gpu_only_seconds`, `cpu_seconds`,
`rtf_gpu`) and reports `estimated_gpu_seconds` as model GPU + CPU/encode
seconds (with `estimated_model_gpu_seconds` and `estimated_cpu_seconds` as its
parts), so `estimate_ratio` stays meaningful for short clips where startup and
CPU work dominate.

## Drop folder and Finder Quick Action

- **Watch a folder**: `reuse watch <folder>` polls the folder (stdlib only) and
  enhances new audio/video files through the batch path, writing to
  `<folder>/enhanced` (or `--out-dir`). It waits until a file's size and mtime
  stay unchanged for `--settle` seconds (default 1.0) before picking it up,
  skips partial files (`*.part`, `*.tmp`, `*.crdownload`, ...), hidden files,
  previous outputs and files whose `<stem>.enhanced.<ext>` already exists, and
  forwards `--preset`, `--sr`, `--window`, `--hop`, `--amp`, `--gpu`, `--mono`,
  `--no-silence-skip`, `--out-ext`, `--parallel`, `--progress`, `--deployed`,
  `--loudness` and `--true-peak` to the batch. `--once` does a single pass and exits with the batch status;
  without it, Ctrl-C stops cleanly with exit 130. A failed file is not retried
  until it is replaced or changed.
- **Finder Quick Action (macOS)**: `reuse quick-action install` creates the
  Finder Service "Enhance Audio with reuse" in `~/Library/Services` (a Run
  Shell Script action calling the installed `reuse enhance` on the selected
  files, writing `<stem>.enhanced.flac` next to audio and
  `<stem>.enhanced.mp4` next to video, skipping existing outputs);
  `reuse quick-action uninstall` removes it. Non-macOS systems get a clear
  "macOS-only" error (exit 2). If Finder does not show it, enable it under
  System Settings > Keyboard > Keyboard Shortcuts > Services.

## Web console

From a checkout (any directory):

```bash
reuse web                        # the console running real GPU jobs
reuse web --stub                 # UI preview with a fake backend (free, instant)
reuse web --port 9000 --passthrough out.flac   # other knobs
```

`--passthrough FILE` makes every finished job return that file as its result -
handy with `--stub` for UI work without a GPU.

**The local console is `reuse web`.** It binds `127.0.0.1` only, needs no token
and is the supported console. reuse-server is local-only and never meant to be
deployed; the deployed console below is disabled by default (`reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1`) and must not be used to expose a public
endpoint.

The command blocks, so start it in the background and then open
http://127.0.0.1:8765 in a browser. The console does A/B playback, waveform and
spectrogram views, crop, precision/channel choice and a run-history drawer.
Dropping more than one file (or adding YouTube links) runs the queue as one
batch job through the local batch API - one CLI batch invocation on one warm
container, per-row progress parsed from the CLI bar, per-row download links,
"Download all (this batch)" zip with CLI-style `-1`/`-2` naming, one cost
confirmation per batch, a batch receipt (done/failed, elapsed, ETA, audio,
throughput, cost), a stop after three consecutive failed files, and reload
reattach to a live batch. The local server holds at most 1 GiB of single-job
results in memory, 16 GiB of batch/download staging on disk
(`REUSE_MAX_TOTAL_MB`/`REUSE_MAX_STORE_MB`/`REUSE_MAX_INGEST_MB`), 500 files
per batch, 500 waiting YouTube downloads (`REUSE_MAX_INGEST_ITEMS`) and 20
batches (oldest finished evicted, 60 s grace); YouTube downloads run at most 3
at a time, and the batch deadline scales from total audio (floor 30 min, cap
4 h). MP4 batches need a CLI with `--out-ext mp4` (this checkout has it).

**YouTube input**: under the drop zone, **or upload from YouTube** expands a
single paste box for a video, playlist/series or channel link; press Enter and
the box splits into **Video · MP4** (MP4 hand-off, keeps the picture) and
**Audio only** (native m4a hand-off from yt-dlp and Blood; no WAV transcode) buttons. Playlists
and channels resolve first with select-all/per-item checkboxes; downloads run
server-side and join the same batch. The CLI takes the same links with
`reuse enhance <url>`. Resolution and downloading use the shared `youtube.py`
adapter and yt-dlp, an optional extra: `pip install "reuse-server[youtube]"`
(or `pip install yt-dlp`). When yt-dlp is missing or YouTube answers with its
"confirm you're not a bot" check, both resolve and download fall back
automatically to the native `blood-yt` downloader with no cookies and no
password prompts; the YouTube panel offers a one-click **Set up native YouTube
downloader** button (or run `reuse youtube-setup` from a repo checkout), which
installs the Blood toolchain into `~/.blood` if absent and builds
`~/.cache/reuse/blood-yt` with no sudo, keychain or prompts; `blood/yt` is not
in the wheel, so uvx/uv tool installs need a clone for this step.
`REUSE_YT_BACKEND=blood` tries blood-yt first (`REUSE_BLOOD_YT` or `blood-yt`
on PATH, then the cached build); any blood-yt failure falls back to yt-dlp. The downloader is fragile: one undocumented
InnerTube client, no kids/live/members-only/age-restricted, first page only,
no Windows target. `REUSE_YT_COOKIES=/path/to/cookies.txt` or
`REUSE_YT_COOKIES_FROM_BROWSER=chrome|safari|firefox|edge` hands yt-dlp a
signed-in session for age-restricted videos or as an advanced alternative
(the file wins if both are set; a missing or unreadable file is a clear error;
cookie contents are never logged). Transient bot-check/429/5xx/network failures
retry once after 1.5 s (resolve within its 120 s budget; downloads only before
progress starts); private/unavailable/age-restricted/members-only/
region-locked/not-found errors do not retry. Playlists skip unavailable
entries and report a clear error when none are playable.

**Deployed console (disabled by default; do not deploy):** reuse-server is
local-only and never meant to be deployed. `reuse deploy` and `reuse deploy
--web` require `REUSE_ALLOW_DEPLOY=1`; without it the command exits 2 with a
local-only error and runs nothing. If you ever opt in, `reuse deploy --web
--token TOKEN` (or `REUSE_WEB_TOKEN=... reuse deploy --web`) deploys the same
page and the full console API (single jobs, batch queue, server-side YouTube,
`/store`) as a Modal web endpoint. The token is required: the server refuses to
serve without one (`503`), compares it in constant time and returns `401` when
it is missing or wrong. Open the printed console URL once with `?token=TOKEN`
(it sets a cookie for the browser UI), or send `X-Reuse-Token` /
`Authorization: Bearer`.
Results persist on the `reuse-results` Volume at `/results` (single jobs
`/results/{job_id}.{ext}`, batches under `/results/batches/{batch_id}/`,
YouTube staging under `/results/yt/{ingest_id}/`), so they survive container
restarts. The deployed console's history drawer uses the server-side results
library (`GET /results`, `DELETE /results/{id}`) instead of browser-local
history; finished results expire after `REUSE_RESULT_TTL_HOURS` (default 24,
`0` disables; cleanup runs on new jobs/batches, `POST /store/clear`,
`GET /results` and in the GPU container's `run()`, and also removes finished
YouTube downloads/ingest records and their `/results/yt/{id}` staging dirs).
Ops hardening is configurable: per-token/IP rate limiting
(`REUSE_RATE_LIMIT_RPM` default 120, `REUSE_RATE_LIMIT_BURST` default 40;
`X-Forwarded-For` is ignored unless `REUSE_TRUSTED_PROXY_HOPS` is set), upload
caps (`REUSE_MAX_FILE_MB` default 512, `REUSE_MAX_TOTAL_MB` default 1024,
`REUSE_MAX_STORE_MB` default 1024, `REUSE_MAX_BATCH_FILES` default 500,
enforced atomically within a container for uploads, batch ingests and YouTube
downloads; Modal Dicts have no compare-and-set and the lock is per-container,
so the deployed console is intended to run as a single web container), CORS
(same-origin by default; `REUSE_CORS_ORIGINS` comma-separated or `*`) and
timeouts (`REUSE_UPLOAD_TIMEOUT_S`, `REUSE_REQUEST_TIMEOUT_S` default 300 s).
Single jobs and batches accept `callback_url` (http/https): the host must
resolve to a public address (loopback/private/link-local/multicast/reserved
and IPv4-mapped IPv6 targets are rejected; local tests can opt in with
`REUSE_ALLOW_LOOPBACK_CALLBACKS=1`), redirects are not followed, and before
each delivery attempt the host is re-resolved and validated and the connection
is pinned to the validated IP (original `Host` header and TLS SNI), so DNS
rebinding cannot bypass the check. Record writes share one in-process lock and
deletes leave tombstones so late writers cannot resurrect deleted jobs,
batches or downloads. The server POSTs JSON on
completion/failure/cancellation with id, status, result URL(s), size and
error, with a bounded timeout (`REUSE_CALLBACK_TIMEOUT_S` default 5 s) and at
most one retry (`REUSE_CALLBACK_RETRY_S` default 0.5 s); a failed delivery is
retried by a later terminal `GET`. The endpoint is public - keep the token
secret, use the HTTPS URL, and stop the app when done with
`reuse deploy --stop`. See [`docs/web-console.md`](../../docs/web-console.md).
The local `reuse web` console stays on `127.0.0.1`, needs no token and keeps
browser-local history.

## HTTP API (when a web endpoint is served)

The deployed console requires the token on every route except `GET /health`
(public; returns `{ok, service, auth_required}`, or `503` when no token is
configured):

- `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=&callback_url=`
  with the audio bytes as the body -> `{job, gpu}`; optional `callback_url`
  webhook on completion/failure
- `GET /jobs/{id}` -> live stage/progress, then final metadata
- `GET /jobs/{id}/result` -> the enhanced file (409 until done, 404 if unknown)
- `POST /jobs/{id}/cancel` -> ask a running job to stop (`{"cancelled": bool}`)
- `DELETE /jobs/{id}`, `GET /store`, `POST /store/clear`, `GET /modal/status`
- `GET /results` -> past jobs and batches (id, created, files, status, size,
  download links); `DELETE /results/{id}` -> drop a job or batch and its files

The deployed console also serves the batch API and the yt-dlp YouTube routes
below (results on `/results`, batch state in Modal Dicts; its
`/youtube/status` returns only `available`, `backend`, `version`, `hint`,
`mp4` and `download_available`, and there is no `/youtube/setup` route). The
local console (`web/dev_server.py`, on `127.0.0.1`) serves the same batch and
YouTube API without a token, plus `POST /youtube/setup` and the full
`/youtube/status`:

- `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=&callback_url=` ->
  `{batch, total, gpu}` (up to 500 files; `fmt=mp4` needs a CLI with
  `--out-ext mp4`; optional `callback_url` webhook)
- `POST /batch/{id}/upload?index=N` -> raw bytes for slot N;
  `POST /batch/{id}/ingest?index=N` with `{"ingest": "<id>"}` moves a finished
  YouTube download into slot N
- `POST /batch/{id}/start` -> run one CLI batch invocation;
  `GET /batch/{id}` -> stage, per-file status/progress, elapsed, audio, log
- `GET /batch/{id}/file/{i}/result` (and `/source`) -> result (range
  supported) / input; `POST /batch/{id}/cancel` -> SIGINT a live run;
  `DELETE /batch/{id}` -> drop a batch
- `GET /youtube/status`; `POST /youtube/resolve` (`{"url"}`);
  `POST /youtube/download` (`{"url", "quality": "audio"|"video", "title"}`);
  `GET`/`DELETE /youtube/download/{id}` (and `/source`)
- `GET /store`, `POST /store/clear`, `DELETE /jobs/{id}`, `GET /results`,
  `DELETE /results/{id}`

## Repo checks

If you change this repo, run the two stdlib guardrails before opening a PR
(the CI `guardrails` job runs both, alongside `pytest tests/ -q` on Ubuntu and
Windows; macOS is not in the CI matrix, so run the suite locally on macOS):

```bash
python scripts/check_docs.py        # docs/skills match cli.py, batch_cost.py and web/dev_server.py
python scripts/check_attribution.py # commit messages carry no attribution trailers or agent names
```

## Pitfalls

- **Local-only: never deploy.** reuse-server is meant to run locally; `reuse web`
  is the local console (`127.0.0.1` only) and ephemeral `modal run` is the only
  GPU path. `reuse deploy` and `modal deploy` are disabled unless
  `REUSE_ALLOW_DEPLOY=1` is set explicitly; do not set it. A Modal web endpoint
  is public: if you ever opt in, `reuse deploy --web` requires a token
  (`--token` or `REUSE_WEB_TOKEN`), the server refuses to serve without one,
  and the token is the only gate on the public URL - keep it secret and stop
  the app when done (`reuse deploy --stop` or `modal app stop reuse-server`).
  Plain `reuse deploy` without a token leaves the web endpoint disabled
  (`503`). CLI runs are ephemeral and private unless `--deployed` /
  `REUSE_DEPLOYED=1` is used.
- Window is capped at 30 s - bigger windows can OOM the GPU. By default the
  file is split into context-padded chunks (window W, 4 s context each side,
  hop W - 8 s, 8 s crossfade, full-length edge windows with balanced keeps);
  an explicit `--hop`
  selects Hann overlap-add. With an explicit `--window`, a larger `--hop` is
  clamped to window/2; with an automatic window, `--hop` over 30 s or over a
  file's automatic window is rejected (exit 2).
- The model is not gain-invariant: enhance at the original level. Don't
  normalize, limit or compress first, and don't power-normalize a downmix
  (the tool mean-mixes on purpose). If the user wants a loudness target, use
  `--loudness` / `--true-peak` (post-processing on the enhanced output), not
  pre-processing.
- `--loudness` is local post-processing and is not in the GPU cost estimate;
  it adds a few seconds of local ffmpeg work per file. `--true-peak` without
  `--loudness` exits 2.
- Config file values are defaults only: an explicit CLI flag always wins, and
  batch-only config keys are ignored in single-file mode. `REUSE_CONFIG` points
  at an alternate file; invalid TOML or out-of-range values exit 2.
- Output keeps the source sample rate and channel count; there is no realtime
  microphone API - this is offline/batched only.
- First run downloads ~38 MB of weights from Hugging Face (needs network).
- Single-file mode refuses to overwrite an existing OUTPUT unless `--force` is
  passed (and always refuses `dst == src` or a folder destination). Batch-only
  flags (`--out-ext`, `--skip-existing`, `--preserve-tree`, `--trust-existing`)
  are a usage error on a single file; `--parallel` there is a note.
- `--parallel` is capped at 10 containers (Modal's Starter plan allows 10
  concurrent GPUs) and is faster, not cheaper: every extra container pays its
  own startup. Measured wall-time gains are ~1.0x-1.5x on skewed durations,
  better on uniform batches - never promise N-fold.
- `REUSE_BATCH_MB` is a per-container input budget, not a chunk size: files
  are packed into groups within it and each group goes to one container call
  (0 = one file per call; a file larger than the budget is sent whole with a
  warning).
- Ctrl-C in a batch cleans up `.part` files, prints the summary, emits
  `"cancelled": true` in `--json`, and exits 130.

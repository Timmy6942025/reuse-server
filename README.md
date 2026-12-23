# RE-USE Server

**NVIDIA NemotronLabs RE-USE speech enhancement on Modal GPUs.**

RE-USE is a 9.6 M-parameter SEMamba model for universal speech enhancement -
noise, reverb, clipping, bandwidth limitation and more, from 8 to 48 kHz. This
project runs it on Modal with NVIDIA's fused `mamba_ssm` selective-scan kernel,
handles files of any length with bounded memory, keeps stereo stereo, and gives
you three ways in: a `reuse` command, a local web console, and an HTTP API.

## Let your agent do it

Most people don't set this up by hand anymore. Paste this into your coding agent:

```
Set up RE-USE Server for me. 1. Install this repo's two skills (`reuse` and `reuse-batch`) for yourself: `npx skills add Timmy6942025/reuse-server` (if `npx` is unavailable, read `skills/reuse/SKILL.md` and `skills/reuse-batch/SKILL.md` from the repo instead). 2. Clone https://github.com/Timmy6942025/reuse-server and install it without managing a venv: `uv tool install -e .` (or `pip install -e .` in a Python 3.11+ virtualenv if uv is unavailable). 3. Run `reuse doctor` and fix whatever it flags - in particular sign in to Modal with `modal setup`; if I don't have a Modal account, stop and ask me. 4. From now on use the `reuse` skill: ask me for an audio file, run `reuse analyze` on it, suggest settings, and enhance it once I confirm. Tell me the estimated cost before starting anything that spends GPU time.
```

The skills live in this repo under [`skills/`](skills/) - they teach any agent
the CLI, the web console, the API, batch planning, cost rules and pitfalls.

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
reuse enhance in.wav out.wav                       # adaptive rate, stereo, bf16, 50 % overlap
reuse enhance in.wav out.wav --preset quality      # adaptive rate + 24/12 s windows
reuse enhance in.wav out.wav --preset fast         # 32 kHz, auto windows, ~1.4x cheaper
reuse enhance in.wav out.wav --start 12 --end 42   # enhance only 12-42 s
reuse enhance talk.mp4 out.mp4                     # video in: enhanced audio back into the video
reuse enhance in.wav out.wav --amp none            # exact fp32 (~10 % slower)
reuse analyze in.wav                              # inspect a file, suggest settings (local, free)
reuse analyze recordings/ --json                   # folder audit: buckets, dual mono, JSON
reuse doctor                                      # check ffmpeg, Modal sign-in, reusemac
reuse web                                         # local web console (from a checkout)
reuse enhance recordings/ --dry-run                # plan + cost estimate, launch nothing
```

| option | default | |
|---|---|---|
| `--preset quality\|fast` | - | shortcut for rate (quality also pins 24/12 s windows) |
| `--sr` | 0 | processing rate; `0` (default) picks it from the content: the file's rate, or 32 kHz for band-limited input |
| `--window` / `--hop` | auto / window/2 | context per pass, 50 % overlap by default |
| `--amp` | bf16 | `bf16` (fast) or `none` (exact fp32) |
| `--gpu` | L40S | `L40S` (best value) or `H100` |
| `--mono` | off | mix to mono instead of per-channel |
| `--start` / `--end` | full file | crop, in seconds |
| `--json` | off | machine-readable result on stdout (progress stays on stderr) |

The output format follows the output extension: `flac` (lossless default),
`wav` (f32), `mp3`, `m4a` (AAC) - and `mp4`, which copies the picture of a video
input and replaces its sound with the enhanced audio (it errors if the input
has no video). Two paths mean INPUT OUTPUT; a folder, more than two paths, or
`--out-dir` mean a batch.

### Batches

```bash
reuse enhance recordings/ --out-dir enhanced/            # a whole folder, recursively
reuse enhance a.wav b.wav c.wav                          # several files: batch to ./enhanced
reuse enhance recordings/ --out-dir enhanced/ --out-ext wav   # or mp3 / m4a
reuse enhance recordings/ --out-dir enhanced/ --skip-existing  # resume a batch
reuse enhance recordings/ --out-dir enhanced/ --preserve-tree  # mirror sub-folders
reuse enhance recordings/ --out-dir enhanced/ --parallel 4     # 4 files at once
```

Several inputs or a folder switch to batch mode automatically; `--out-dir`
defaults to `./enhanced`.

Every file in a batch shares **one container**: model load, CUDA init and
kernel JIT are paid once instead of once per file - that is where the savings
come from, and they matter most for short files (startup is 15-20 s of a CLI
run; a 10-minute file is ~4 min of processing). Outputs are
`<stem>.enhanced.<ext>` (lossless FLAC by default), de-duplicated with `-1`
suffixes, and one bad file does not stop the batch.

Batches stream in bounded chunks (`REUSE_BATCH_MB`, default 256): a multi-GB
folder is read, sent, enhanced and written back a chunk at a time, so memory
stays flat however big the folder is. The container stays warm across chunks.

The web console's file picker also accepts multiple files: they run one after
another on the same warm container, each landing in the run history.

`--parallel N` fans the batch out across up to N containers: faster wall time,
but not cheaper per file, since every extra container pays its own startup.
`--skip-existing` resumes an interrupted batch. GPU choice does not change
with batching: L40S stays cheapest per audio-hour.

`reuse enhance --help` lists everything. The equivalent one-off without the
installed command is `modal run modal_app.py --input in.wav --output out.wav`.

## Web console

`web/index.html` is a single-page console: drop audio, pick rate / GPU /
precision / channels, crop, watch live activity, A/B the input against the
enhanced result, and flip the scope between waveform and spectrogram. Finished
runs are kept in the browser (last 8) in a drawer behind the logo button, so a
reload - even mid-run - reattaches instead of losing the job.

```bash
reuse web                         # local console, real GPU jobs through your account
reuse web --stub                  # UI preview, fake backend (free, instant)
reuse web --port 9000 --passthrough out.flac  # other knobs
modal serve modal_app.py          # the console served by Modal (while it runs)
modal deploy modal_app.py         # same, persistent (enables memory snapshots)
```

The console offers **Sign in with Modal** - one browser authorization, no token
copying - and runs jobs through the local `reuse` CLI on this repo. Signing in
there writes the normal Modal config, so your terminal is signed in too.
`--stub` swaps the GPU for a fake backend while you work on the UI.

### YouTube input

Under the drop zone, **or upload from YouTube** expands a paste box for a
video, playlist/series or channel link. Pick **Audio only** (enhanced audio
output) or **Video · mp4** (keeps the picture). A playlist or channel resolves
to its entries first - title, duration, thumbnail - with select-all and
per-item checkboxes; the chosen ones join the queue as items with their own
download progress, and a single video is added directly. Downloads run
server-side through `web/youtube.py` and land in the same one-container batch
as uploaded files: video items batch together as MP4 when the CLI supports
`--out-ext mp4`, and run one at a time otherwise. A failed download can be
retried from its row; one in progress can be cancelled.

Resolution and downloading use [yt-dlp](https://github.com/yt-dlp/yt-dlp), an
optional extra:

```bash
pip install "reuse-server[youtube]"   # or: pip install yt-dlp
```

Without it the console shows that install hint instead of a traceback. The
native Blood prototype can take over downloads (links still resolve through
yt-dlp):

```bash
REUSE_YT_BACKEND=blood REUSE_BLOOD_YT=/path/to/blood-yt reuse web
```

`REUSE_BLOOD_YT` defaults to `blood-yt` on `PATH`. Any blood-yt failure - a
missing binary, a non-zero exit, a failed entry - falls back to yt-dlp, which
stays the default.

> **A Modal web endpoint is public by default.** Anyone with the URL can submit
> jobs on your account. The GPU class is capped at one container
> (`max_containers=1`), but use the local console / `modal run` for private use, and
> stop any deployment you don't need: `modal app stop reuse-server`.

## HTTP API

The web function (`modal_app.py::web`) exposes:

| | |
|---|---|
| `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=` | body = audio bytes, returns `{job, gpu}` |
| `GET /jobs/{id}` | live stage, progress and final metadata |
| `GET /jobs/{id}/result` | the enhanced file (409 until done) |
| `POST /jobs/{id}/cancel` | ask a running job to stop |

## How it works

```
compressed audio ──ffmpeg──▶ float32 raw ──▶ window planner (Hann, 50 % overlap)
                                                    │
                        per channel  ┌──────────────┴──────────────┐
                                     ▼                             ▼
                            SEMamba + fused scan          overlap-add + normalize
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
  processed one at a time, and blended by a normalized Hann overlap-add;
  silent windows skip the model entirely. Results stream back in 8 MB chunks,
  so the client writes the file as it arrives instead of holding it in memory.
- **Channels** - per channel by default (stereo stays stereo), except that
  identical channels are detected and processed once - lossless, and it halves
  the GPU work - with the source layout kept on output; `--mono` mixes down
  with a plain mean instead (mono output), not ffmpeg's power-normalized
  downmix.

## Performance

Measured on this project at 48 kHz (see [docs/performance.md](docs/performance.md)):

| GPU | config | RTF | 10-min file | cost |
|---|---|---|---|---|
| L40S | 30 s windows, 25 % overlap, bf16 | 0.151 | 93 s | ~$0.05 |
| L40S | 30 s windows, no overlap, bf16 | 0.135 | 83 s | ~$0.045 |
| H100 | 30 s windows, no overlap, bf16 | 0.130 | 80 s | ~$0.09 |
| L4 | 24 s windows, 50 % overlap | 1.68 | ~17 min | ~$0.21 |
| A100 40 GB | single pass | 0.564 | ~6 min | ~$0.21 |

The default settings (stereo, bf16, 50 % overlap) cost more than the
single-channel baseline: measured RTF ≈ 0.38 at 48 kHz - a 10-min stereo file
in ~3.8 min for ~$0.13, or ~$0.09 at 32 kHz, where band-limited input runs by
default. Mono input is ~0.6x that (measured 13.6 s vs 23.0 s for the same
file); `--amp none` adds ~10 %.

## Pricing (Modal, Dec 2026)

T4 $0.54/hr · L4 $0.74 · A10 $0.99 · L40S $1.99 · A100-40GB $2.19 ·
A100-80GB $2.69 · H100 $4.29 · H200 $4.99 · B200 $7.49 · B300 $8.99 ·
CPU $0.047/core/hr · RAM $0.008/GiB/hr · Volumes $0.09/GiB/mo ·
egress $0.04/GiB. The Starter plan includes **$30/month of free compute**.

## Deployment notes

- Memory snapshots - CPU and (alpha) GPU - cut cold start from ~20 s to ~7 s,
  but only apply to deployed apps: `modal deploy modal_app.py`, not
  `modal run`. The GPU class enables GPU snapshots
  (`experimental_options={"enable_gpu_snapshot": True}`); deploying is what
  re-exposes the public web endpoint, so stop deployments you don't need.
- The image ships the `reusemac` package from your local Python environment
  (`.add_local_python_source("reusemac")`), so fixes made in a `reusemac`
  checkout must be in the installed copy - push them upstream or
  `pip install -e` the local checkout before running.
- Model weights are NVIDIA's (OpenMDW-1.1) and are fetched from Hugging Face
  on first import; they are gitignored.

## Repo layout

```
cli.py            the `reuse` command
modal_app.py      Modal app: CLI entrypoint, web console API, GPU class
server_cuda.py    CUDA backend: pure-torch SEMamba + fused mamba_ssm swap
pipeline.py       decode -> windowed Hann OLA -> encode (shared by CLI and web)
web/              console frontend + local dev server
skills/           agent skills: reuse (how to use it), reuse-batch (folders, many files)
experiments/      kernel/serving research and measurements
docs/             performance log and engineering log
```

## License

Code: MIT. Model weights: NVIDIA OpenMDW-1.1 (downloaded separately from
Hugging Face, not included here).

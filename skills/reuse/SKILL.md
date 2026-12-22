---
name: reuse
description: How to run RE-USE speech enhancement (denoise, dereverb, restore, bandwidth-extend) on Modal GPUs with the `reuse` CLI or local web console from the reuse-server project. Use this whenever the user wants to clean up speech audio, remove background noise or reverb, restore a muffled or band-limited recording, wants a noisy podcast/interview/sermon/voice memo enhanced, or asks about RE-USE, reuse-server or `reuse enhance`. Also use it when a task involves enhancing audio at 8-48 kHz, processing very long recordings with bounded memory, or estimating Modal GPU time and cost for an audio job.
---

# Using RE-USE Server

RE-USE is NVIDIA's universal speech-enhancement model (9.6 M-param SEMamba):
it denoises, dereverbates, fixes clipping/codec damage and extends bandwidth,
8-48 kHz in and out. This project runs it on Modal GPUs. This skill is about
*using* it, not training or modifying it.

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
  sign-in and reusemac, and prints the exact fix for whatever is missing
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
   It prints duration, rate, channels, bandwidth, noise floor and a suggested
   processing rate per file. Cheap and local - no GPU.

2. **Pick settings.** Defaults are good for most speech:
   - `reuse enhance in.wav out.wav` - adaptive rate (the file's own rate; 32 kHz
     for band-limited input), auto window (up to 30 s), 50 % overlap, stereo
     per channel, bf16.
   - `--preset quality` - adaptive rate + 24/12 s windows (best fidelity).
   - `--preset fast` - 32 kHz with auto windows, ~1.4x cheaper than 48 kHz
     (32 kHz measured at 0.71x the GPU time of 48 kHz).
   - **Band-limited input** (content edge below ~7 kHz, phones/old recordings):
     process at 32 kHz (`--sr 0` - the default - or either preset picks it). The
     model synthesises the missing high band; above ~12 kHz nothing is audible,
     so 48 kHz buys nothing there. Keep the native rate for genuinely wideband
     sources.
   - **Long files**: no flags needed - it streams window by window (a 5-hour
     file runs with well under 1 GB of RAM).
   - **Folders / many files**: `reuse enhance <folder-or-files...> [--out-dir OUT]`
     processes them in ONE container, so startup is paid once (a folder or
     three-plus paths switches to batch automatically; exactly two files need
     `--out-dir`, otherwise they read as IN OUT; OUT defaults to ./enhanced).
     Multi-GB folders are fine - it streams in bounded chunks - and outputs are
     `<stem>.enhanced.<ext>` (lossless FLAC by default, `--out-ext wav|mp3|m4a`).
     `--skip-existing` resumes an interrupted batch: the `.reuse-batch.json`
     manifest records settings and file sizes, so changed settings re-run
     instead of silently reusing stale output. `--preserve-tree` mirrors the
     input sub-folders. `--parallel N` runs up to N files at once on N
     containers (faster wall time, not cheaper - each pays its own startup).
     For a big or mixed folder, read the `reuse-batch` skill first: it has the
     free audit script, bucketing, a cost table and launch hygiene.
   - **Crop**: `--start 12 --end 42` enhances only that range and returns only
     that range.
   - `--dry-run` prints the plan, settings and cost estimate for any enhance
     (a single file or a batch) and launches nothing.
   - `--amp none` = exact fp32 (~10 % slower); `--mono` mixes down instead of
     processing each channel. Dual-mono files (the same signal in every
     channel) are detected and processed once automatically with the layout
     kept - so `--mono` only matters when you want mono output.
   - **GPU**: `--gpu H100` exists, but the workload is not GPU-bound at this
     model size - H100 measured no faster at ~2x the price. Stay on the L40S
     default.
   - Near-silent stretches (windows under -55 dBFS) pass through untouched
     instead of hitting the model; `--no-silence-skip` disables that.
   - **Output format follows the output extension**: flac (default), wav, mp3,
     m4a - and mp4, which puts the enhanced audio back into a video input
     (picture copied, sound replaced; needs a video input).

3. **Enhance**:
   ```bash
   reuse enhance in.wav out.wav            # progress streams from the GPU job
   ```
   The command exits when the job is done and the Modal app stops itself.
   Only the seconds it ran are billed. Add `--json` to get one machine-readable
   object on stdout (output path, seconds, audio seconds, GPU, cost) while
   progress stays on stderr - use it when an agent consumes the result.

4. **Verify** the result: `ffprobe out.wav` should show the same sample rate
   and channel count as the input and a matching duration (cropped length when
   cropping). For a quick sanity check compare band energy above 8 kHz before
   and after - a band-limited input should gain a restored high band.

## Cost

L40S is $1.99/h; H100 $4.29/h. Rule of thumb: a 30 s clip is ~1-2 cents
including container startup, a 10-minute stereo file is ~$0.13 at 48 kHz
(~$0.09 at 32 kHz - where band-limited speech runs by default), and a mono
source is ~0.6x that (measured).
Startup (~15-20 s on a CLI run; ~7 s on a snapshot-enabled deployment)
dominates very short clips. If a run would be large or repeated, say what it
will roughly cost before starting it.

## Web console

From a checkout (any directory):

```bash
reuse web                        # the console running real GPU jobs
reuse web --stub                 # UI preview with a fake backend (free, instant)
reuse web --port 9000 --passthrough out.flac   # other knobs
```

`--passthrough FILE` makes every finished job return that file as its result -
handy with `--stub` for UI work without a GPU.

The command blocks, so start it in the background and then open
http://127.0.0.1:8765 in a browser. The console does A/B playback, waveform and
spectrogram views, crop, precision/channel choice and a run-history drawer.
`modal serve modal_app.py` serves the same console through Modal instead (it
has a public URL while it runs - stop it when done).

## HTTP API (when a web endpoint is served)

- `POST /enhance?sr=&window=&hop=&amp=&mono=&start=&end=&filename=&fmt=&gpu=`
  with the audio bytes as the body -> `{job, gpu}`
- `GET /jobs/{id}` -> live stage/progress, then final metadata
- `GET /jobs/{id}/result` -> the enhanced file (409 until done, 404 if unknown)
- `POST /jobs/{id}/cancel` -> ask a running job to stop (`{"cancelled": bool}`)

## Pitfalls

- **A Modal web endpoint is public by default.** Never leave `modal serve` or
  `modal deploy` running without telling the user; stop it when done
  (`modal app stop reuse-server`). CLI runs are ephemeral and private.
- Window is capped at 30 s - bigger windows can OOM the GPU; a hop larger
  than the window is clamped to window/2.
- The model is not gain-invariant: enhance at the original level. Don't
  normalize, limit or compress first, and don't power-normalize a downmix
  (the tool mean-mixes on purpose).
- Output keeps the source sample rate and channel count; there is no realtime
  microphone API - this is offline/batched only.
- First run downloads ~38 MB of weights from Hugging Face (needs network).

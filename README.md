# RE-USE Server

**NVIDIA NemotronLabs RE-USE speech enhancement served on Modal GPUs.**
Runs the full 9.6 M-parameter SEMamba model with NVIDIA's fused
`mamba_ssm` selective-scan kernel, streams inputs of any length, and keeps
peak memory bounded.

## Quick start

```bash
pip install modal && modal setup            # your own Modal key
pip install -e .                           # installs the `reuse` command (pulls reusemac)

reuse enhance in.wav out.wav                # 48 kHz, stereo, bf16, 50 % overlap
reuse enhance in.wav out.wav --preset quality   # adaptive rate + 24/12 s windows (the Mac preset's shape)
reuse enhance in.wav out.wav --preset fast      # 32 kHz + 12/6 s windows, ~3x cheaper
reuse enhance in.wav out.wav --start 12 --end 42   # enhance only 12-42 s
reuse analyze in.wav                       # inspect a file and suggest settings (local, free)
```

`reuse enhance --help` lists every knob (`--sr/--window/--hop/--amp/--gpu/--mono/--start/--end`).
Progress streams from the GPU job as it runs; the app stops when the command exits.
The equivalent without installing anything is `modal run modal_app.py --input in.wav --output out.wav`.

Defaults: stereo input is processed per channel (and stays stereo), bf16
compute, 50 %-overlapping Hann windows, 48 kHz, and the output keeps the source
sample rate. `--amp none` runs exact fp32 (~10 % slower), `--mono` forces a
mono downmix, `--sr 0` picks the rate from the content (32 kHz for band-limited
input), and `--start/--end` (or the Crop fields in the web UI) enhance only
that range.

The compressed source audio is shipped to the container (ffmpeg decodes it
there); the result comes back as FLAC and is transcoded locally to the
requested output format. Weights download from Hugging Face on first run.

Requirements: Python 3.11+, `ffmpeg` on PATH (in-container decode/encode, local
transcode), and a Modal account. Model weights are NVIDIA's, under OpenMDW-1.1.

### Run from any device (macOS · Linux · Windows)

The client side is deliberately light: it decodes/encodes with ffmpeg and talks
to Modal over HTTPS. Nothing Apple-specific is imported on this path.

```bash
# ffmpeg
brew install ffmpeg                 # macOS
sudo apt-get install ffmpeg         # Debian/Ubuntu
winget install ffmpeg              # Windows

pip install modal
modal setup                        # or: modal token set --token-id … --token-secret …
```

Then `modal run modal_app.py --input in.wav --output out.wav` from the repo.
A Raspberry-Pi-class machine is enough for the client; the GPU work is remote.

### Pick the GPU

`--gpu L40S` (default, best value) or `--gpu H100` (faster, pricier); the web
console exposes the same choice per job. Measured on a 15 s clip: 8.4 s on L40S
vs 5.0 s on H100.

### Web console

`modal_app.py` also serves the console in `web/index.html`: drop audio, pick
rate / GPU / precision / channels, optionally crop, and watch live job
telemetry.

```bash
python web/dev_server.py          # UI preview, stub backend -> http://127.0.0.1:8765
python web/dev_server.py --modal  # the same UI on real GPUs via your Modal account
modal serve modal_app.py          # the same UI against real GPUs (while it runs)
modal deploy modal_app.py         # same, persistent (enables memory snapshots)
```

With `--modal` the console offers **Sign in with Modal** (browser authorization -
no token copying; a pasted token works too) and runs jobs through `modal run` on
this repo: your account, no public endpoint. Signing in there writes the normal
Modal config, so the terminal CLI is signed in as well.

**A Modal web endpoint is public by default** - anyone with the URL can submit
jobs on your account. The GPU class is capped at one container
(`max_containers=1`), but stop the app when you are done:
`modal app stop reuse-server`.

The console keeps the last 8 runs in the browser (input and enhanced audio in
IndexedDB, metadata in localStorage): the drawer behind the logo button lists
them, and a reload - even mid-run - reattaches to the job instead of losing it.

## Measured performance (this project, 48 kHz)

| GPU | config | RTF | 10-min file | cost |
|---|---|---|---|---|
| L4 | 24 s windows, 50 % overlap | 1.68 | ~17 min | ~$0.21 |
| L40S | 30 s windows, 25 % overlap | 0.151 | 93 s | ~$0.05 |
| L40S | 30 s windows, no overlap | 0.135 | 83 s | ~$0.045 |
| A100 40 GB | single pass | 0.564 | ~6 min | ~$0.21 |
| H100 | 30 s windows, no overlap | 0.130 | 80 s | ~$0.09 |

These were measured with the old mono/bf16 defaults. The current defaults
(stereo, bf16, 50 % overlap) cost more GPU time - extrapolated from the
measured components above, RTF ≈ 0.45 at 48 kHz (10-min file ≈ 4.5 min,
≈ $0.15), or ≈ 0.30 with `--sr 0` on band-limited input (≈ 3 min, ≈ $0.10);
mono input halves that, and `--amp none` (fp32) adds ~10 %. Still 2-6× faster and cheaper than the same run on the
Mac (RTF 0.77 at 48 kHz). Use `--window 30 --hop 22.5 --mono --amp bf16` to get
back to the old numbers.

One deploy note: the image ships the `reusemac` package from the local Python
environment (`.add_local_python_source("reusemac")`), so parity fixes made in a
checkout of `reusemac` (e.g. the resample+trim fix in `audio.py`) must be in
the copy you have installed - push them upstream or `pip install -e` the local
checkout before `modal run`.

Cold-start tip: CPU memory snapshots halve container startup, but they only
apply to deployed apps - use `modal deploy modal_app.py` (see
[Startup / cold start](docs/performance.md#startup--cold-start)).

RTF is flat from L40S to H100: this model is not GPU-bound, so L40S is the
value pick. Costs include GPU time; CPU/RAM add a few percent.

## Modal pricing (Dec 2026)

T4 $0.54/hr · L4 $0.74 · A10 $0.99 · L40S $1.99 · A100-40GB $2.19 ·
A100-80GB $2.69 · H100 $4.29 · H200 $4.99 · B200 $7.49 · B300 $8.99 ·
CPU $0.047/core/hr · RAM $0.008/GiB/hr · Volumes $0.09/GiB/mo ·
egress $0.04/GiB. Starter plan includes **$30/month free credits**.

## Details

See [docs/performance.md](docs/performance.md) for the complete measured
optimization log (what helped: the fused kernel, bf16, channels-last;
what didn't: CUDA graphs, batching, H100, Triton/SSD scans, fp16) and the
memory limits per GPU.

## Repo layout

```
modal_app.py      Modal app: CLI entrypoint, web console API, GPU class
server_cuda.py    CUDA backend: pure-torch SEMamba + fused mamba_ssm swap
pipeline.py       decode -> windowed Hann OLA -> encode (shared by CLI and web)
web/              console frontend + local stub server
experiments/      kernel/serving research and measurements
docs/             performance log
```

## License

Code: MIT. Model weights: NVIDIA OpenMDW-1.1 (downloaded separately from
Hugging Face, not included here).

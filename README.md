# RE-USE Server

**NVIDIA NemotronLabs RE-USE speech enhancement served on Modal GPUs.**
Runs the full 9.6 M-parameter SEMamba model with NVIDIA's fused
`mamba_ssm` selective-scan kernel, streams inputs of any length, and keeps
peak memory bounded.

## Quick start

```bash
pip install modal && modal setup            # your own Modal key
pip install -e .                           # pulls reusemac from GitHub

modal run modal_app.py --input in.wav --output out.wav
modal run modal_app.py --input in.wav --output out.wav --gpu A100-40GB --window 36 --hop 36
```

The compressed source audio is shipped to the container (ffmpeg decodes it
there); the result comes back as FLAC and is transcoded locally to the
requested output format. Weights download from Hugging Face on first run.

Requirements: Python 3.11+, `ffmpeg` on PATH (local decode/encode), and a
Modal account. Model weights are NVIDIA's, under OpenMDW-1.1.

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

## Measured performance (this project, 48 kHz)

| GPU | config | RTF | 10-min file | cost |
|---|---|---|---|---|
| L4 | 24 s windows, 50 % overlap | 1.68 | ~17 min | ~$0.21 |
| L40S | 30 s windows, 25 % overlap | 0.151 | 93 s | ~$0.05 |
| L40S | 30 s windows, no overlap | 0.135 | 83 s | ~$0.045 |
| A100 40 GB | single pass | 0.564 | ~6 min | ~$0.21 |
| H100 | 30 s windows, no overlap | 0.130 | 80 s | ~$0.09 |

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

## License

Code: MIT. Model weights: NVIDIA OpenMDW-1.1 (downloaded separately from
Hugging Face, not included here).

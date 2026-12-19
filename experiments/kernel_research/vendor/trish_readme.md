---
library_name: kernels
license: apache-2.0
tags:
- kernels
- triton
- mamba
- selective-scan
- state-space-model
---

# selective_scan_triton

Fused **Mamba (v1) selective scan** and **depthwise causal conv1d** written in pure [Triton](https://github.com/triton-lang/triton), plus a drop-in `Mamba` module.

- **Same results as `mamba_ssm`.** The functions mirror `mamba_ssm`'s `selective_scan_fn` and `causal_conv1d_fn`, and `Mamba` loads `mamba_ssm.Mamba` state dicts unchanged. Outputs agree with mamba_ssm's CUDA kernels within their own error against the reference.
- **Runs on Windows.** It needs nothing compiled: no CUDA toolkit, no C++ compiler, no wheels built for one particular PyTorch/CUDA pair. On Linux it uses `triton`; on Windows, `triton-windows`.
- **Faster in a real model.** In NVIDIA's RE-USE speech-enhancement model (30 bidirectional time-frequency Mamba blocks, 120 scans per 5 s chunk), it is **1.7x faster than mamba_ssm's own CUDA kernels**: 182 ms per chunk against 310 ms on an RTX 4070, at the same accuracy. See [Benchmarks](#benchmarks).

It is forward-only (inference). There is no backward pass.

> **This repository is the source** of the Kernel Hub kernel `trishtan/selective-scan-triton` (version 1, Apache-2.0). Publication on the Kernel Hub is pending publisher approval; until then, use it from source as described below.
> The folder is a complete kernel-builder project: `kernel-builder check-config` passes, and `kernel-builder build` produces a `torch-noarch` kernel with a `torch-cuda` variant. That build loads with `kernels.get_local_kernel` on Linux and on Windows, with outputs identical to the source package.

## Contents

- [What is fused](#what-is-fused)
- [Install and use](#install-and-use)
- [API](#api)
- [Benchmarks](#benchmarks)
- [Accuracy and tests](#accuracy-and-tests)
- [How the scan kernel works](#how-the-scan-kernel-works)
- [Tuning](#tuning)
- [Limitations](#limitations)
- [Layout of this folder](#layout-of-this-folder)
- [Building from source](#building-from-source)
- [Licence and acknowledgements](#licence-and-acknowledgements)

## What is fused

**The scan.** For each channel `d` and state `n`:

```
delta'  = softplus(delta + delta_bias)                    optional bias and softplus
h_t     = exp(delta'_t * A) * h_{t-1} + delta'_t * B_t * u_t
y_t     = sum_n C_t[n] * h_t[n]  +  D * u_t                optional D skip term
out_t   = y_t * silu(z_t)                                  optional gate
```

`selective_scan` computes all of that in **one kernel pass**. Each program keeps the `(N, BLOCK_D)` state in registers and reads every input element once. It never writes the state to GPU memory, which for RE-USE would be 660 MB per scan. These steps are also folded in:

- **Mamba's `dt_proj`.** The low-rank `dt` projection, its bias and the softplus (`delta_proj_weight=`).
- **Reverse scans.** `reverse=True` scans the sequence back to front, so a bidirectional Mamba needs no flipped copies.
- **Strided inputs.** Any strides in either layout: `(batch, dim, L)` as in mamba_ssm, or `(batch, L, dim)` as straight out of an `nn.Linear`. The `x` and `z` halves of `in_proj`'s output can be passed as views, with no `.contiguous()` copies.
- **Mixed precision.** fp32, fp16 or bf16 inputs. The state and all arithmetic stay fp32, and the output dtype is selectable.

**The conv.** `causal_conv1d` is the depthwise causal convolution of the Mamba block, with bias and SiLU fused. It also has a `reverse=True` mode (the causal conv of the time-reversed sequence, returned in original order) and the same strided layouts.

**The module.** `Mamba` is the whole block on top of these: `in_proj` → fused conv+SiLU → `x_proj` → fused scan (with `dt_proj`, bias, softplus, D and gate) → `out_proj`. It never transposes or copies activations in between.

## Install and use

Requirements: PyTorch ≥ 2.4 with CUDA, Triton, and an NVIDIA GPU. The kernels were developed and measured on an RTX 4070 (Ada, sm_89).

**From the Kernel Hub** (Linux):

```bash
pip install -U kernels torch triton
```

```python
from kernels import get_kernel

sst = get_kernel("trishtan/selective-scan-triton", version=1)
y = sst.selective_scan_fn(u, delta, A, B, C, D, z=z, delta_bias=dt_bias, delta_softplus=True)
```

`get_kernel` may ask for `trust_remote_code=True` for publishers that are not on the Hub's trusted list.

**From source**, including on Windows, where no compiler is needed:

```bash
pip install torch triton                    # Linux
pip install torch --index-url https://download.pytorch.org/whl/cu128 "triton-windows<3.8"   # Windows
export PYTHONPATH=$PWD/torch-ext            # in this folder (PowerShell: $env:PYTHONPATH = "$PWD	orch-ext")
```

Then `import selective_scan_triton`. The examples below use that name; with `get_kernel`, use the returned module instead.

**As a drop-in for `mamba_ssm`'s functions:**

```python
import torch
from selective_scan_triton import selective_scan_fn, causal_conv1d_fn

# same arguments and (batch, dim, L) layout as mamba_ssm / causal_conv1d
x = causal_conv1d_fn(x, conv_weight, conv_bias, activation="silu")
y = selective_scan_fn(x, delta, A, B, C, D, z=z, delta_bias=dt_bias, delta_softplus=True)
```

**As a drop-in `Mamba` module.** For code that does `from mamba_ssm import Mamba`, register it before that import:

```python
import sys, types, selective_scan_triton
shim = types.ModuleType("mamba_ssm"); shim.Mamba = selective_scan_triton.Mamba
sys.modules["mamba_ssm"] = shim

model = MyModelThatUsesMamba()
model.load_state_dict(torch.load("checkpoint_trained_with_mamba_ssm.pt"))   # same parameter names
```

**Bidirectional Mamba without flips:**

```python
fwd = selective_scan_triton.Mamba(d_model=64, d_state=16, d_conv=4, expand=4).cuda()
bwd = selective_scan_triton.Mamba(d_model=64, d_state=16, d_conv=4, expand=4).cuda()
y = torch.cat([fwd(x), bwd(x, reverse=True)], dim=-1)    # == bwd(x.flip(1)).flip(1), without the copies
```

## API

### `selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False, reverse=False, layout="bdl", delta_proj_weight=None, impl="loop", out_dtype=None)`

| Argument | Shape (`layout="bdl"`) | Shape (`layout="bld"`) | Notes |
|---|---|---|---|
| `u` | (batch, dim, L) | (batch, L, dim) | fp32, fp16 or bf16; any strides |
| `delta` | (batch, dim, L) | (batch, L, dim) | or the low-rank (batch, R, L) / (batch, L, R) input when `delta_proj_weight` is given |
| `A` | (dim, N) | (dim, N) | real; negative for a stable recurrence (Mamba uses `-exp(A_log)`); N must be a power of two |
| `B`, `C` | (batch, N, L) | (batch, L, N) | input-dependent (selective), no groups |
| `D` | (dim,) | (dim,) | optional skip term |
| `z` | like `u` | like `u` | optional; output is multiplied by `silu(z)` |
| `delta_bias` | (dim,) | (dim,) | optional; added to delta before softplus |
| `delta_softplus` | bool | | apply softplus to delta (+ bias) |
| `delta_proj_weight` | (dim, R) | (dim, R) | optional; project low-rank delta inside the kernel (Mamba's `dt_proj.weight`) |
| `reverse` | bool | | scan from the end; the result stays in original order |
| `return_last_state` | bool | | also return the final state (batch, dim, N), fp32 |
| `out_dtype` | torch dtype | | default: `u.dtype` |
| `impl` | `"loop"` or `"chunked"` | | see [How the scan kernel works](#how-the-scan-kernel-works); `"loop"` is faster on every shape measured |

Returns `out` with the same shape as `u` (contiguous), or `(out, last_state)`.

### `selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False)`

Same signature and `(batch, dim, L)` layout as `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`.

### `selective_scan_ref(...)`

Pure-PyTorch reference with the same arguments as `selective_scan_fn`. It follows the semantics of mamba_ssm's `selective_scan_ref` and is used by the tests.

### `causal_conv1d(x, weight, bias=None, activation=None, reverse=False, layout="bdl")` and `causal_conv1d_fn(...)`

- `x`: (batch, dim, L), or (batch, L, dim) with `layout="bld"`. Any strides.
- `weight`: (dim, K) or (dim, 1, K).
- `bias`: (dim,).
- `activation`: `None`, `"silu"` or `"swish"`.

The result is contiguous, in the same layout and dtype as `x`. `causal_conv1d_fn` has `causal_conv1d.causal_conv1d_fn`'s signature. It raises `NotImplementedError` for `seq_idx`, `initial_states` and final states.

### `Mamba(d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", conv_bias=True, bias=False)`

Parameter names and shapes are those of `mamba_ssm.modules.mamba_simple.Mamba`:
- `in_proj`, `conv1d`, `x_proj`, `dt_proj`, `out_proj`: the projections and the depthwise conv;
- `A_log`, `D`: the scan parameters.

- **`forward(hidden_states, inference_params=None, reverse=False, project=True)`**
  - `hidden_states` is (batch, L, d_model).
  - `reverse=True` runs over the time-reversed sequence and returns the result in original order.
  - `project=False` returns the gated scan output before `out_proj`, for callers that fold `out_proj` into a following linear layer. RE-USE's integration does this.
  - `inference_params` (incremental decoding) is ignored.
- **`set_activation_dtype(torch.float16)`** stores `in_proj`, `conv1d`, `x_proj`, `dt_proj` and the activations between them in fp16. The scan state, `A`, `D`, the dt bias, the scan output and `out_proj` stay fp32: in RE-USE the gated scan output overflows fp16.
- **Class attributes:**
  - `scan_impl`: `"loop"` (default) or `"chunked"`.
  - `fuse_dt_proj`: `True` by default. It projects dt inside the scan, which helps in fp32; turn it off in fp16.

## Benchmarks

All numbers below are on an NVIDIA RTX 4070 (12 GB, sm_89) under Windows 11, with torch 2.11+cu128 and triton-windows 3.7.1. The mamba_ssm reference is mamba_ssm 2.3.2 with causal-conv1d 1.7.0, on torch 2.10 in WSL2 on the same GPU. Timings are means over 20 runs after warm-up.

### One full model: NVIDIA RE-USE, one 5 s chunk at 16 kHz

That is 1001 STFT frames, and 120 selective scans with batch 161, L 251, d_inner 256 and N 16. The diffs are against mamba_ssm's fused CUDA kernels on 4 chunks of meeting audio (AMI corpus, far-field and headset).

| Version | ms per 5 s chunk | Real-time factor¹ | Peak allocated | Magnitude max / mean diff | Phase mean diff (rad) |
|---|--:|--:|--:|--:|--:|
| mamba_ssm + causal-conv1d CUDA kernels (WSL) | 310 | 0.124 | 0.99 GB | reference | reference |
| v0: Triton scan only; conv, softplus, gate and flips in PyTorch | 440 | 0.176 | 0.90 GB | 2.28e-3 / 9.0e-6 | 5.8e-4 |
| v1: + fused conv1d + SiLU; bias, softplus, D and gate fused into the scan; strided views | 205 | 0.082 | 0.90 GB | 2.29e-3 / 9.1e-6 | 5.8e-4 |
| v2: + `reverse=True` instead of flipping tensors | 201 | 0.081 | 0.90 GB | 2.29e-3 / 9.1e-6 | 5.8e-4 |
| v2 + `dt_proj` fused into the scan | 188 | 0.075 | 0.90 GB | 2.29e-3 / 9.1e-6 | 5.8e-4 |
| **v4: + `out_proj`, residuals and concat folded into the block's output projection; wider autotune** | **182** | **0.073** | 0.91 GB | 2.29e-3 / 9.0e-6 | 5.8e-4 |
| **v4 with fp16 activations** (`set_activation_dtype`) | **146** | **0.058** | 0.90 GB | 4.3e-3 / 1.1e-5 | 9.5e-4 |

¹ The real-time factor assumes RE-USE's own chunking, 5 s chunks with 50 % overlap, so each second of audio costs 0.4 chunks.

What didn't help:

| Variant | ms per chunk | Why |
|---|--:|---|
| `impl="chunked"` (parallel associative scan within chunks of 8–32 steps) | 224 | its (T, BLOCK_D, N) tiles cost registers and occupancy |
| TF32 matmuls | 201 | the GEMMs here are small and memory-bound |
| CUDA graph of the whole forward | 196 | the GPU is already saturated; launch overhead was not the limit |
| 8 s or 10 s chunks instead of 5 s | same per second of audio | the work is linear in chunk length |
| whole model under fp16 autocast | NaN | the encoder overflows fp16 |
| whole model under bf16 autocast | 484 | phase error 1.3e-2 rad, 20x worse; also slower because of casts |

### End to end on meeting recordings (a speech-enhancement server using RE-USE)

Each recording was enhanced in full, with 5 s chunks at 50 % overlap. The comparison point ("Phase 0") is the output of NVIDIA's inference code with the mamba_ssm kernels. PESQ is wideband, the mean over 30 s segments. In the last two columns, "Δ" means the change in score, fused kernels minus Phase 0, when far-field clips are scored against the headset mix.

| Precision | Clips | Real-time factor | Waveform diff SNR vs Phase 0 | PESQ of output vs Phase 0 output | Δ PESQ | Δ STOI |
|---|---|--:|--:|--:|--:|--:|
| Phase 2 kernel (v0) | 11 clips, 2–50 min | 0.173–0.178 | 45.4–68.8 dB | 4.625–4.644 | -0.0007 to +0.0001 | ≤ 2e-5 |
| v4, fp32 (default) | 4 clips, 2–10 min | **0.072–0.073** | 45.4–68.8 dB | 4.627–4.644 | -0.0007 to +0.0006 | ≤ 2e-5 |
| v4, fp16 activations | 4 clips, 2–10 min | **0.058–0.059** | 44.3–68.3 dB | 4.630–4.644 | -0.0006 to -0.0001 | ≤ 4e-5 |

A PESQ of 4.64 against the reference output means the two outputs can't be told apart.

### One scan on its own

Shape: batch 161, L 251, dim 256, N 16, `(batch, L, dim)` views of an `in_proj`-sized buffer, with bias, softplus, D and gate.

| Storage dtype | `impl="loop"` | `impl="loop"`, `dt_proj` fused | `impl="chunked"` |
|---|--:|--:|--:|
| fp32 | 0.386 ms | 0.373 ms | 0.58 ms |
| fp16 | 0.257 ms | 0.341 ms | 0.52 ms |

The fp32 loop moves about 165 MB per scan: `u`, `delta` and `z` in, `y` out. At 0.386 ms that is roughly 85 % of the RTX 4070's 504 GB/s.

## Accuracy and tests

```bash
PYTHONPATH=torch-ext python -m pytest tests     # in this folder
```

`tests/test_scan.py` needs only torch and Triton. It runs on Windows and Linux, and compares against `selective_scan_ref` across:
- fp32, fp16 and bf16;
- sequence lengths from 1 to 300, channel counts that aren't multiples of the block size, and N of 4, 8 and 16;
- with and without D, z, bias and softplus;
- the final state.

It also checks the `(batch, L, dim)` layout, reverse scans, non-contiguous inputs and the fused `dt_proj`, including an R that isn't a power of two.

Tolerances, relative to the output's scale: 2e-4 (fp32), 2e-2 (fp16) and 6e-2 (bf16).

`tests/test_vs_mamba_ssm.py` runs where `mamba_ssm` and `causal_conv1d` are installed (Linux). It checks three things:
- the scan's error against `selective_scan_ref` is at most twice mamba_ssm's own CUDA kernel's error, in each dtype;
- `causal_conv1d_fn` matches `causal_conv1d.causal_conv1d_fn` to 1e-5;
- `Mamba` loaded with a `mamba_ssm.Mamba` state dict gives the same output, forward and `reverse=True`.

Results: 33 passed and 1 skipped (the mamba_ssm file) on Windows; 38 passed in WSL2 with mamba_ssm 2.3.2.

## How the scan kernel works

**The loop kernel** (`impl="loop"`, the default) launches one program for each (batch row, block of `BLOCK_D` channels). Each program:
1. loads its slice of `A` once, pre-multiplied by log₂e so the decay is a single `exp2`;
2. walks the sequence one step at a time. At each step it loads `u`, `delta` and `z` for its channels and `B` and `C` for the step, updates the `(N, BLOCK_D)` state in registers, and writes one output per channel.

**Layout matters.** The state is held as `(N, BLOCK_D)`: channels across threads, matching the channel-contiguous inputs, and each channel's N states inside one thread. So the `C` contraction is a reduction within a thread, with no shuffles between threads. The opposite layout was 1.5x slower in fp16.

The step inputs don't depend on the state, so the loop runs under `tl.range(..., num_stages=LOOP_STAGES)` and the compiler can prefetch them a few steps ahead.

**The chunked kernel** (`impl="chunked"`) processes `T_CHUNK` steps at a time:
- it loads `(T_CHUNK, BLOCK_D)` tiles;
- it forms all decays and inputs in parallel;
- it combines them with `tl.associative_scan` using the operator `(a₁, b₁) ∘ (a₂, b₂) = (a₁a₂, a₂b₁ + b₂)`;
- only the carry between chunks is sequential.

It is correct and tested, but its `(T_CHUNK, BLOCK_D, N)` tiles cost registers and occupancy, so it is slower on every shape measured so far. It is kept for longer sequences and other GPUs.

**Why not a parallel scan in plain PyTorch or ONNX?** Without a fused kernel, the state for every position has to be materialised: 660 MB per scan for RE-USE. Formulations built from standard operators were measured at:
- recursive doubling: 50 ms per scan;
- blocked closed form: 60 ms per scan;
- sequential loop: 37 ms per scan;
- this kernel: 0.4 ms.

The ONNX export of RE-USE built that way (on Hugging Face as `trishtan/re-use-onnx`) takes 65–83 s per chunk on ONNX Runtime.

## Tuning

The autotune search space is in `torch-ext/selective_scan_triton/configs.json`, which is package data read through `importlib.resources`. You can change it without touching code:

| Key | Fields |
|---|---|
| `selective_scan` | `BLOCK_D`, `num_warps`, `loop_stages` |
| `selective_scan_chunked` | `BLOCK_D`, `T_CHUNK`, `num_warps` |
| `causal_conv1d` | `BLOCK_D`, `BLOCK_L`, `num_warps` |

- **Autotune key.** Triton autotunes once per combination of (dim, L, N and the fused options). With highly variable sequence lengths, expect one tuning pass per new length. Pad lengths to a few buckets if that matters.
- **Winning configs on the RTX 4070.** RE-USE's shapes chose `BLOCK_D` 128 or 256 with 2–4 warps and `loop_stages` 3.

## Limitations

- **Inference only.** There is no backward pass, so it can't train.
- **Real `A` only.** No complex `A` (S4D-style).
- **No grouped `B`/`C`.** `B` and `C` must be input-dependent (batch, N, L). Time-invariant or grouped B/C are not supported.
- **N must be a power of two.** Mamba uses 16.
- **No decoding state.** No `inference_params`, so there is no step-by-step decoding cache. `return_last_state` gives the final state of a full pass.
- **CUDA only.** Tested on NVIDIA GPUs only: sm_89 under Windows and WSL2.

## Layout of this folder

```
selective-scan-triton/
├── build.toml, flake.nix            kernel-builder configuration
├── LICENSE, NOTICE                  Apache-2.0; credits to mamba_ssm and causal-conv1d (copies in the package)
├── torch-ext/selective_scan_triton/
│   ├── __init__.py                  public API
│   ├── scan.py                      loop and chunked scan kernels, selective_scan / selective_scan_fn
│   ├── conv.py                      causal conv1d kernel
│   ├── modules.py                   Mamba module
│   ├── reference.py                 selective_scan_ref (pure PyTorch)
│   ├── _configs.py, configs.json    autotune search spaces
├── tests/                           pytest suites (see above)
├── NOTES.md                         optimisation log (source repository)
└── README.md
```

The benchmark harness behind the RE-USE numbers is not part of this package, because it needs NVIDIA's model code and the evaluation audio. It ran NVIDIA's SEMamba with `mamba_ssm` replaced by this package's `Mamba`. Each version was compared against outputs dumped from the real mamba_ssm kernels.

## Building from source

The folder is a kernel-builder project. It is Python-only, so no CUDA code is compiled, and it is a `[torch-noarch]` kernel, built as `torch-cuda` variants. `pyext` in `build.toml` includes `json` so that `configs.json` ships with the package.

```bash
kernel-builder check-config .
kernel-builder build .            # needs Nix; writes build/torch*-cu*-x86_64-linux/
kernel-builder upload .           # to the repo-id in build.toml
```

## Licence and acknowledgements

The Triton kernels and the `Mamba` module were written for this project. The interface and semantics follow:
- [`mamba_ssm`](https://github.com/state-spaces/mamba) by Tri Dao and Albert Gu (Apache-2.0);
- [`causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) (BSD-3-Clause).

Licensed under the **Apache License 2.0**: see `LICENSE` and `NOTICE` (also shipped inside the package as `LICENSE.txt` and `NOTICE.txt`), which credits mamba_ssm (Apache-2.0) and causal-conv1d (BSD-3-Clause) for the interfaces and semantics this package mirrors. `reference.py` is a simplified adaptation of mamba_ssm's `selective_scan_ref`; no other code from either project is included.

The model used for the end-to-end benchmarks is NVIDIA's [RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) (OpenMDW-1.1). No part of it is included here.

References:
- A. Gu and T. Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023 ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752)).
- S.-W. Fu et al., *Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement*, 2026 ([arXiv:2603.02641](https://arxiv.org/abs/2603.02641)).

# Mamba-1 selective scan at RE-USE's 48 kHz shapes: kernel research

Analysis-only (no GPU runs). All claims below are either read from source or
derived arithmetically; estimates are labelled as such.

**Setup:** RE-USE, 30 TFMamba blocks, bidirectional time + frequency Mamba per
block = 120 scans per window. `d_model=64`, `d_inner=256`, `d_state=16`,
`d_conv=4`, `expand=4`, real `A`. Runtime: mamba_ssm 2.3.0 fused CUDA
`selective_scan`, L40S. Shape premises from the request: time scan
`(batch 481, L 3000)`, frequency scan `(batch 3000, L 481)`, ~15 ms per scan.

> Frame-count note: at 48 kHz the shipped STFT runs at 200 fps (hop 240) and the
> encoder downsamples time 4x, so a 30 s window is ~1501 Mamba frames and
> 3000 frames is a 60 s window (consistent with `docs/server.md`: "60 s
> windows ... T′=3000 OOM"). The requested 3000/481 shapes are the 60 s ones;
> every conclusion below is unchanged at 1500 because the kernel bucket
> (`>1024` for time, `<=512` for freq) and block sizes stay the same, only the
> grid shrinks.

Sources are local copies under `vendor/` (mamba_ssm 2.3.0 and 2.3.2.post1
sdists from PyPI, the Triton scan package from Hugging Face, fla, mamba-triton,
mamba-mini, jax-linear-attention) plus GitHub issues. File:line references
point at those copies.

---

## TL;DR - ranked options

| # | Option | Expected payoff | Risk / effort | Evidence strength |
|---|---|---|---|---|
| 1 | **Triton loop scan with channel blocking** (state in registers, sequential over L, `BLOCK_D` channels/program, `reverse=True`, fused `dt_proj`) | 1.3-2x on scan time (1.7x measured end-to-end on RE-USE at 16 kHz); scans are ~40 % of window time, so ~10-25 % end-to-end | Medium: different GPU/shapes than the published bench; needs autotune + accuracy check; forward-only is fine | **Strong** - measured on the same model |
| 2 | **Amortize B/C across dims in the CUDA kernel** (`kNRows>=2`, or dim-loop with B/C staged in smem) | Reduces 24-32 GB of B/C re-reads per scan by 2-256x; overall maybe 1.2-2x on scan | Medium-high: recompile, register pressure, `kNRows>1` was only fixed in 2.3.2 and is untested upstream | Medium - derived from source + traffic math |
| 3 | **Retune launch constants for our two lengths + pad exactly** (time: chunk 1536/3072 instead of 2048x2; freq: pad 481->512 and `<128,4>`) | 15-25 % on the time scan; small on freq | Low-medium: rebuild of the extension; numerics equal up to fp association order | Medium - source constants, no measurement |
| 4 | **Swap grid order to dim-fastest** (`grid(dim, batch)`) | Better L2 reuse of B/C; unknown, maybe 5-15 % | Low: two-line change | Medium-weak - heuristic, scheduling order not guaranteed |
| 5 | **Merge fwd/bwd directions into one scan call** (batch 2x) or run them on two streams | Small (fewer launches, better warp fill for the 1-warp freq config) | Low | Weak |
| - | Other Triton/PyTorch scans (mamba-triton, mamba-mini, mamba.py pscan) | Negative | - | Published slower than the CUDA kernel |
| - | Mamba-2/SSD conversion | Excluded: not mathematically exact for Mamba-1's `A`, and would need weight conversion/distillation | - | `A` shapes differ; no official converter |

---

## Q1 - What determines block sizes and per-thread work in the fused CUDA kernel

### Launch table (compile-time constants, selected by `seqlen` at runtime)

`csrc/selective_scan/selective_scan_fwd_kernel.cuh:350-376`:

| seqlen bucket | `kNThreads` | `kNItems` | chunk = threads x items |
|---|---|---|---|
| <= 128 | 32 | 4 | 128 |
| <= 256 | 32 | 8 | 256 |
| <= 512 | 32 | 16 | 512 |
| <= 1024 | 64 | 16 | 1024 |
| > 1024 | 128 | 16 | 2048 |

`kNThreads`, `kNItems`, `kNRows`, `kIsEvenLen`, `kIsVariableB/C`, `kHasZ` and
the dtypes are **template parameters** (`selective_scan_fwd_kernel.cuh:24-70`).
They are fixed at compile time; Python can only influence them through
`seqlen` (bucket choice) and dtypes. There is no runtime knob.

### Per-block structure

- Grid is `(batch, dim / kNRows)` (`:322`); one block owns one (batch, dim-row)
  pair and loops over the whole sequence.
- `kChunkSize = kNThreads * kNItems` (`:136`); `for chunk in params.n_chunks`
  is sequential, and inside it `for state_idx in params.dstate` (16) is also
  sequential (`:137-308`). Each state iteration does a block-wide inclusive
  scan of `kNThreads * kNItems` elements plus B/C loads.
- `kNRows` is hardcoded to 1 in the launcher (`:314`, "Only kNRows == 1 is
  tested for now"); the kernel code is generic over it.
- `n_chunks` is computed as `(seqlen + 2048 - 1) / 2048` in the C++
  (`selective_scan.cpp:307`, with a commented-out 1024 variant). The 2048 is
  hardcoded and only matches the `>1024` bucket's chunk; any retune that changes
  that bucket must change this too.
- `kIsEvenLen = seqlen % (kNThreads * kNItems) == 0` (`:315`). It switches
  between masked `cub::BlockLoad` and vectorized loads; `kDirectIO` additionally
  needs `kNLoads == 1`.
- `kNElts` = 4 for fp32, `min(8, kNItems)` for 16-bit; `kNLoads = kNItems/kNElts`.
- Per-state running prefix lives in shared memory (`MAX_DSTATE=256`,
  `selective_scan_common.h:41`); chunk-boundary states go to a global buffer
  `x` of `batch x dim x n_chunks x 2*dstate` (`selective_scan.cpp:313`).
- `kMinBlocks` launch bound is 5 for <128 threads, 3 otherwise (`:33`).

### What our two scans get

| | time scan | freq scan |
|---|---|---|
| shape | B=481, L=3000, D=256, N=16 | B=3000, L=481, D=256, N=16 |
| threads x items | 128 x 16 | **32 x 16 (one warp)** |
| chunk, n_chunks | 2048, 2 | 512, 1 |
| slots processed vs real | 4096 vs 3000 (**27 % waste**) | 512 vs 481 (6.4 % waste) |
| `kIsEvenLen` | false -> masked, non-vectorized loads | false -> same |
| grid | 481x256 = 123k blocks | 3000x256 = **768k blocks** |

`n_chunks=2` for the time scan is a hard dependency: chunk 2 needs chunk 1's
final state, so the sequence cannot be split into independent pieces, only
concatenated (see Q4).

---

## Q2 - Lower-level entry points exposed

From `mamba_ssm/ops/selective_scan_interface.py` and `modules/mamba_simple.py`:

| entry point | what it does |
|---|---|
| `mamba_ssm.Mamba` | full block; fast path calls `mamba_inner_fn` when `causal_conv1d` is present and no inference cache (`mamba_simple.py:145-160`) |
| `mamba_inner_fn` | fused conv1d + x_proj + dt_proj + selective scan + out_proj (`:373-381`) |
| `selective_scan_fn` | scan only, autograd wrapper around `selective_scan_cuda.fwd/.bwd` (`:106-112`) |
| `selective_scan_cuda.fwd` | raw pybind op: `u, delta, A, B, C, D, z, delta_bias, delta_softplus` -> `out, x, [out_z]` (`selective_scan.cpp:226-336, 494-496`) |
| `selective_scan_ref`, `mamba_inner_ref` | pure-PyTorch references |
| `mamba_ssm.ops.triton.selective_state_update` | Triton kernel for **decode** (one token, L=1), not for full-sequence scans |

**No `chunk_size` or tuning argument exists for Mamba-1.** `Mamba.__init__`
(`mamba_simple.py:32-50`) has no such parameter. `chunk_size` exists only in
Mamba-2 (`modules/mamba2.py:59`, default 256) and the Triton SSD entry points
(`mamba_chunk_scan_combined`, `mamba_split_conv1d_scan_combined`,
`ops/triton/ssd_combined.py:624,978`). The only caller-visible knobs on the
Mamba-1 scan are shapes, dtypes and strides.

---

## Q3 - Community optimizations, evaluated on evidence

| project | finding | verdict for us |
|---|---|---|
| **trishtan/selective-scan-triton** (HF, `torch-ext/`, Dec 2026) | Pure-Triton Mamba-1 forward scan + Triton causal conv1d, drop-in `Mamba` with the same state dict. Benchmarked **on RE-USE**: 310 ms -> **182 ms per 5 s chunk (1.7x)** vs mamba_ssm CUDA on RTX 4070; 146 ms with fp16 activations. One scan at B=161,L=251: 0.386 ms fp32 at ~85 % of the 4070's bandwidth. `impl="chunked"` is slower on every shape measured. Accuracy vs the CUDA kernel: max mag diff 2.3e-3, mean 9e-6, phase 5.8e-4 rad. | **Best candidate.** Same model, same math, same state dict. Needs re-measurement at 48 kHz shapes. |
| **jax-linear-attention** Mosaic-GPU mamba1 (`benchmarks/mamba1.md`) | H100, bf16, `d_state=16`: their kernel is **1.19-1.63x faster than the official CUDA kernel** (forward) at Mamba-1 layer shapes; one CTA per 128 channels and batch row, ~241-252 regs/thread, ~220 KB smem. | Corroborates that the official schedule, not the GPU, is the limit - but it is JAX, not drop-in. |
| **sustcsonglin/mamba-triton** | Triton parallel and sequential scans. README: sequential Triton scan is faster than the parallel one and "only around **2.5 times slower** than Tri's cuda implementation". | Not useful. |
| **MzeroMiko/mamba-mini** | Chunk-parallel selective scan in PyTorch. README: faster than its own naive version "but still slower than mamba_ssm with cuda". | Not useful. |
| **mamba.py (alxndrTL) pscan** | Pure-PyTorch Blelloch scan; materializes intermediates. | Not useful on CUDA. |
| **flash-linear-attention (fla)** | `fla/layers/mamba.py` simply imports mamba_ssm's `selective_scan_fn`, `mamba_inner_fn`, `selective_state_update`; `fla/ops/.../fused_recurrent.py` exists for GLA, delta rule, comba, etc., **not** for Mamba-1's scan. No Mamba-1 op in `fla/ops`. | No drop-in alternative. |
| **Mamba-2 / SSD kernels** (`mamba_chunk_scan_combined`) | `A` must be `(nheads,)` and `x` `(batch, L, nheads, headdim)` (`ssd_combined.py:624-643`); Mamba-2's `A_log` is `(nheads,)` (`mamba2.py:133-135`). Mamba-1's `A` is `(d_inner, dstate)` and its decay varies per state, which SSD cannot represent exactly. Tri Dao also notes Mamba2's Triton path has CPU overhead at small sizes (issue #355). No official weight converter (issue #453, open). | Not exact without changing weights/quality -> excluded. |
| **Hprairie/Bi-Mamba2** | Triton bidirectional SSD kernel for Mamba-2. | Not Mamba-1. |
| **vLLM / Megatron `selective_state_update`** | Decode (one token) kernel. | Irrelevant for full-sequence inference. |

Also already measured on this project (`docs/server.md`): batching windows gave
no gain, `torch.compile` was worse (graph break at the scan op), and manual
CUDA graph capture was 2x slower. Do not re-try those.

---

## Q4 - What each direction prefers, and exact reshapes

### Time scan (batch 481, L 3000): gets `<128,16>`, would prefer

- A chunk that divides the length: 1536 (128x12 or 256x6) -> 2 chunks, 3072
  slots (2.4 % waste, **-25 % scan work** vs today), or 3072x1 with 24 items.
- Even length to enable vectorized loads (pad 3000 -> 3072 with identity steps).
- 4-8 warps and B/C amortization. Because L is long (3000 sequential steps for a
  loop kernel), this is the direction where the official parallel-scan kernel
  has the strongest structural case; the Triton loop needs measurement here.

### Freq scan (batch 3000, L 481): gets `<32,16>` (one warp/block), would prefer

- More warps per block: `<128,4>` still gives chunk 512, but 4 warps and 4 items
  per thread (lower registers). With L padded to 512 this is also `kDirectIO`
  for bf16/fp32 (`kNLoads == 1`).
- A channel-blocked loop kernel: with L=481 and batch 3000 there is no need for
  a parallel scan over L at all; the parallelism is in batch x channels.
- This direction is the clearest win for the channel-blocked design (see the
  Triton evidence: it wins on RE-USE whose shapes are dominated by
  short-L/high-batch scans).

### Reshapes that provably do not change the math

The scan is `h_t = a_t h_{t-1} + b_t` with `a_t = exp(dt_t A)`,
`b_t = dt_t B_t u_t`, and `h_{-1} = 0`. With `delta_softplus=True` (our path):

- **Identity padding:** raw `delta = -1e4` -> `softplus = 0` -> `a = 1`,
  `b = 0`; state unchanged. (Requires softplus; without it `delta` must be 0.)
- **Exact reset between concatenated sequences:** raw `delta = +1e4`, `u = 0`
  -> `a = exp(1e4 * A) = 0` (underflow), `b = 0` -> `h = 0` exactly, whatever
  the previous state was. So independent sequences can be concatenated along L
  with a reset token at each boundary and the per-segment results are
  bit-for-bit the same recurrence (the reset output is discarded).
- **Consequence for the freq scan:** `[reset, 481 real, 30 identity] x 4` gives
  L = 2048, batch 750. That is the *same* number of processed slots as today
  (3000 x 512), but with 4x fewer blocks, 128-thread blocks, even length and
  vectorized loads. Even simpler first step: pad 481 -> 512 only.
- **Consequence for the time scan:** pad 3000 -> 3072 and use chunk 1536
  (requires the extension rebuild from option 3).
- **Fwd + bwd directions** can be concatenated along batch (2x) - exact, one
  launch instead of two. `reverse=True` (Triton kernel only) also removes the
  two flip copies per backward scan.

What cannot be reshaped: swapping the batch and L axes (the recurrence runs
along L, so that changes the math), and concatenation without resets (the state
would leak across sequence boundaries).

---

## Where the ~15 ms per scan goes (traffic model, estimates)

Per scan at `B*L = 1.44M`, `D = 256`, bf16:

- Per-channel tensors `u, delta, z, out`: `4 x 1.44M x 256 x 2 B = 2.96 GB`
  -> **3.4 ms** at the L40S's ~864 GB/s HBM. This is the hard floor for the
  current interface.
- Unique `B/C`: `1.44M x 16 x 2 x 2 B = 92 MB`. But the CUDA kernel reloads it
  for **every dim block** (`kNRows=1`): `256 x 92 MB = 23.6 GB` per scan
  (32 GB for the time scan because it processes 4096 slots; 25 GB for freq at
  512). At typical L2 bandwidths (a few TB/s) that alone is ~8-10 ms; even at
  HBM speed it is ~27 ms. Measured 15 ms total implies most of it is L2-served
  already.
- The Triton channel-blocked kernel reads B/C once per `BLOCK_D` block:
  92-185 MB total, i.e. **~150x less** B/C traffic.

The flat RTF across L40S/A100/H100 says the kernel is also latency/occupancy
limited, not purely bandwidth limited - both diagnoses point to the same fix
(more reuse per block, more warps, one pass over the data). Even a perfectly
bandwidth-bound scan would be ~3.5-4 ms, so up to ~4x is theoretically on the
table; 1.5-2x is the realistic target.

---

## Ranked options in detail

### 1. Triton loop scan with channel blocking (try first)

What: use `selective_scan_triton` (or its design) for the Mamba blocks -
one program per (batch row, `BLOCK_D` channels), `(N, BLOCK_D)` state in
registers, sequential over L, B/C loaded once per program per step,
`dt_proj`/bias/softplus/D/gate fused, `reverse=True` for the backward
direction.

Evidence: 1.7x end-to-end on RE-USE vs the CUDA kernel (310 -> 182 ms per
5 s chunk), and the per-scan kernel reaches ~85 % of memory bandwidth on an
RTX 4070 (same sm_89 family as the L40S). The JAX Mamba-1 kernel on H100
(1.19-1.63x) independently shows the official schedule is not optimal.

Expected payoff: 1.3-2x scan time; with scans ~40 % of a window, ~10-25 %
end-to-end. The frequency direction (short L, huge batch) is the safest win;
the time direction (L=3000 loop) needs measurement.

Risk/effort: medium. Limitations of the published kernel: inference only
(fine), real A only (ours is real), N power of two (16, fine), no grouped B/C
(ours has `n_groups=1`, fine). It was measured at 16 kHz (B=161, L=251), so
our 48 kHz shapes must be re-benchmarked; Triton autotunes per (D, L, N,
options), so pin the configs for the two shapes and cache them. fp16
activation storage is an extra 1.2x in the published bench but changes
numerics - keep fp32 unless quality is checked.

Validation: `tests/test_vs_mamba_ssm.py` against `selective_scan_ref` and
mamba_ssm on the server; then time both directions at 48 kHz.

### 2. Amortize B/C across dims in the existing CUDA kernel

What: use the already-existing `kNRows > 1` template parameter (each block
scans several dim rows, loading B/C once for all of them), or restructure the
state loop so B/C for a chunk/state is staged in shared memory and reused
across all dim rows.

Evidence: the kernel source shows B/C are loaded per block inside the state
loop (`selective_scan_fwd_kernel.cuh:168-206`); the traffic model above puts
B/C at 24-32 GB per scan vs 92 MB unique. Upstream 2.3.2 fixed `kNRows > 1`
smem indexing (`smem_running_prefix[state_idx + r * MAX_DSTATE]`), i.e. 2.3.0's
multi-row path is buggy; the launcher still hardcodes 1.

Expected payoff: 2-4x less B/C traffic at `kNRows` 2-4; overall maybe 1.2-2x
on scan time if B/C is the dominant term.

Risk: register pressure grows with `kNRows x kNItems` (occupancy may fall),
needs a recompile and correctness tests, and the upstream multi-row path is
untested.

### 3. Retune the launch constants for our two lengths + exact padding

What: add per-length launch branches, e.g. time scan `<128,12>` (chunk 1536,
n_chunks 2) with L padded 3000 -> 3072; freq scan `<128,4>` with L padded
481 -> 512. Requires editing `selective_scan_fwd_cuda` and the hardcoded 2048
in `selective_scan.cpp:307`.

Evidence: the launch table is chosen only by seqlen; today the time scan
processes 4096 slots for 3000 (27 % waste) and both scans take the masked,
non-vectorized path (`kIsEvenLen` false); the freq scan runs one warp per
block.

Expected payoff: 15-25 % on the time scan, small on freq. Numerics: same
associative-scan math, different fp association order (differences at
round-off, not a quality change).

Note: the freq-side padding (481 -> 512) and the segment concatenation are
caller-side only - call `selective_scan_fn` on the padded tensors and slice
the output; no rebuild needed. Only the time-scan retune (chunk 1536) requires
recompiling the extension.

Risk: low-medium (extension rebuild, the `n_chunks` coupling must be kept
consistent).

### 4. Grid-order swap (dim-fastest)

What: launch `grid(dim, batch)` and swap `batch_id`/`dim_id` reads.

Evidence: today `grid(batch, dim)` with x=batch (`:322`, `:102-104`). Blocks
are dispatched roughly in x-major order, so concurrently resident blocks span
many batches for one dim, each re-reading a different batch's B/C. Swapping
makes resident blocks share one batch's B/C (30-192 KB) - comfortably inside
the 96 MB L2.

Expected payoff: better L2 hit rate; unknown without measurement, likely
5-15 %.

Risk: low (two-line change), but block scheduling order is not guaranteed, so
the effect must be measured.

### 5. Merge the two directions per block into one scan call

What: concatenate forward and (pre-flipped) backward inputs along batch and
call the scan once; or run them on two CUDA streams.

Evidence: `MambaBlock.forward` calls two independent `Mamba` modules
sequentially (`pytorch_model.py:252-255`), and the freq scan's blocks are one
warp, so the GPU is not necessarily saturated by one kernel. No measurement
exists.

Expected payoff: small (launch overhead, better warp fill). With the Triton
kernel, `reverse=True` additionally removes the two flip copies per backward
scan.

Risk: low.

### Not recommended

- Other Triton/PyTorch scans (mamba-triton, mamba-mini, mamba.py pscan):
  published slower than the official CUDA kernel.
- Mamba-2/SSD conversion: not exact for Mamba-1's `A`; would change weights
  and possibly quality -> out of scope by the task's own constraint. (It is
  also not obviously faster at inference at this size - issue #355.)
- Re-trying CUDA graphs / `torch.compile` / window batching: already measured
  worse on this project.

---

## Source list

- `vendor/mamba_ssm-2.3.0/` (PyPI sdist) - `mamba_ssm/ops/selective_scan_interface.py`,
  `mamba_ssm/modules/mamba_simple.py`, `mamba_ssm/modules/mamba2.py`,
  `mamba_ssm/ops/triton/ssd_combined.py`, `csrc/selective_scan/*`.
- `vendor/mamba_ssm-2.3.2.post1/` - diff vs 2.3.0: `index_t` uint32 -> uint64,
  ROCm warp-size fix, `kNRows>1` smem fix; launch table unchanged.
- `vendor/selective_scan_triton/` and `vendor/trish_readme.md` - Hugging Face
  `trishtan/selective-scan-triton-source` (Apache-2.0), RE-USE benchmark.
- `vendor/fla_layers_mamba.py`, `vendor/fla_tree.json` - flash-linear-attention.
- `vendor/mambapy_pscan.py` - mamba.py.
- `vendor/jla_mamba1.md` - jax-linear-attention Mamba-1 benchmark.
- GitHub issues state-spaces/mamba: #35 (Triton scan limits), #273 (`n_chunks`),
  #355 (Mamba2 slower at inference / Triton overhead), #367, #453 (no
  Mamba-1 -> Mamba-2 weight loader), #536, #883/#884 (x buffer overflow).
- `docs/server.md` - measured RTF table and hill-climb log for this project.

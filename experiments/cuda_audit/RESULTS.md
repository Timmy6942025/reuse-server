# CUDA fast-path audit: mamba_ssm 2.3.0 + causal_conv1d 1.6.0

Scope: read-only audit of `reusemac/backends_cuda.py` against the *exact* installed
mamba_ssm source (vendored at
`experiments/kernel_research/vendor/mamba_ssm-2.3.0/`, byte-identical to the
GitHub `v2.3.0` tag) and causal_conv1d 1.6.0
(`causal_conv1d_interface.py` + `csrc/causal_conv1d.cpp` from the `v1.6.0` tag).
No GPU runs, no installs.

Profile under audit (30 s @ 48 kHz, L40S, one window): encoder 342 ms,
30 blocks 3759 ms (`time_mamba` 59 + `freq_mamba` 58 per block), decoders 166 ms.

---

## TL;DR

| # | Finding | Verdict |
|---|---|---|
| 1 | `mamba_ssm.Mamba` v1 fast path is gated on **3 conditions** (`use_fast_path`, `causal_conv1d_fn` import, `inference_params is None`). Our setup satisfies **all** of them. | ✅ no change needed to the gate; add an assert so it can never silently regress |
| 2 | causal_conv1d 1.6.0 is installed and the Modal image build itself imports it, so the conv is `causal_conv1d_fwd_kernel`, not `F.conv1d`. Mixed dtype bf16-x/fp32-weight is explicitly instantiated. | ✅ one-line runtime print given below |
| 3 | Mamba v1 has **no** `dt_limit` / `is_mimo` / kernel-selection flags; those live in Mamba2/Triton, which this backend does not use. `sdp_kernel`-style flags are attention-only and irrelevant. | ✅ nothing missed |
| 4 | **The profile is 3× more consistent with fp32 than with bf16**: `probe_stages` as committed never enters `torch.autocast` for the module-level timings (`amp="bf16"` only affects `enhancer.__call__`). Per-call memory traffic ≈ 11 GB fp32 vs ≈ 5.5 GB bf16; 11 GB / ~700 GB/s ≈ 16 ms + compute ≈ 30 ms measured. | ⚠️ re-profile under autocast first; this is the biggest single lever |
| 5 | Encoder/decoders: `cudnn.benchmark=True` is worth it; channels_last is worth it for the 3×3 dilated convs but needs a one-line `view→reshape` fix in `SPConvTranspose2d`. | 💡 ~100–350 ms of the 508 ms conv pool |

---

## 1. Every condition for `use_fast_path` / fused `mamba_inner_fn` (mamba_ssm 2.3.0)

Source: `mamba_ssm/modules/mamba_simple.py` (vendored, line numbers from that file).

The gate is exactly one `if`, line 145:

```python
if self.use_fast_path and causal_conv1d_fn is not None and inference_params is None:
    out = mamba_inner_fn(...)
```

| # | Condition | Where | Our setup | Satisfied? |
|---|---|---|---|---|
| 1 | `use_fast_path=True` | ctor default, `mamba_simple.py:46`, stored `:59` | `backends_cuda.py:60-61` constructs `Mamba(d_model, d_state, d_conv, expand=4)` and never overrides it | ✅ yes (default) |
| 2 | `causal_conv1d_fn is not None` | import-time try/except, `mamba_simple.py:17-20` | causal_conv1d 1.6.0 wheel installed (`modal_app.py` image); the image build runs `python -c "import causal_conv1d, mamba_ssm"` successfully | ✅ yes |
| 3 | `inference_params is None` | call site | `MambaBlock.forward` calls `self.forward_blocks(x)` with a single argument (`pytorch_model.py:253-255`); no cache object is passed | ✅ yes |
| 4 | `causal_conv1d_fwd_function is not None` | `assert` in `MambaInnerFn.forward`, `ops/selective_scan_interface.py` | same causal_conv1d install; `cpp_functions` is exported by 1.6.0 | ✅ yes |
| 5 | `checkpoint_lvl in [0,1]` | `MambaInnerFn.forward` | default 1 (only affects backward recompute) | ✅ yes |
| 6 | dtype of `u`, `delta`, `z` equal; `A`, `D`, `delta_bias` fp32 | `csrc/selective_scan/selective_scan.cpp` (`TORCH_CHECK`s) | `A=-exp(A_log.float())`, `D.float()`, `dt_proj.bias.float()` in `Mamba.forward`; `u/delta/z` all bf16 under autocast or all fp32 | ✅ yes (both modes) |
| 7 | `dstate <= 256` | `selective_scan.cpp` | 16 | ✅ yes |
| 8 | causal_conv1d width 2..4, `dim % 8 == 0` only for channel-last | `csrc/causal_conv1d.cpp` | `d_conv=4`, `d_inner=256`, layout is channel-first | ✅ yes |
| 9 | activation silu/swish | hard-coded `self.activation="silu"` in `Mamba.__init__` | silu | ✅ yes |
| 10 | no B/C/dt RMSNorm weights (extra args default `None`) | `mamba_inner_fn` signature | not passed | ✅ yes |

Mixed input/weight dtype under bf16 autocast is legal: `causal_conv1d_fwd.cu` explicitly
instantiates `<at::BFloat16, float>` and `selective_scan_fwd_bf16.cu` instantiates
`<at::BFloat16, float>`. Under autocast, `MambaInnerFn.forward` casts only
`x_proj`/`delta_proj`/`out_proj` weights to the autocast dtype
(`selective_scan_interface.py:200-204`); the conv weight stays fp32, which is the
instantiated combination above.

**Conclusion for Q1: nothing is disabled; the fused path is active.** What to change is
only hardening — construct with `use_fast_path=True` explicitly and assert
`causal_conv1d_fn is not None` at init, so a future wheel/ABI mismatch fails loudly
instead of silently dropping to the non-fused path (a measured 2-3× regression on the
mamba stack).

Minor robustness note unrelated to the fast path: `expand=4` is hard-coded
(`backends_cuda.py:61`) instead of `cfg["model_cfg"]["expand"]`; strict
`load_state_dict` would catch a mismatch, but reading it from the config is free.

---

## 2. Is causal_conv1d really doing the conv?

Source: `mamba_simple.py:151-170`. In the non-fused branch the conv is still
`causal_conv1d_fn(...)` if the package imported; `F.conv1d` (`self.conv1d(x)`) is reached
**only** when `causal_conv1d_fn is None`. In the fused branch it is
`causal_conv1d_fwd_function` inside `MambaInnerFn`. So `F.conv1d` in the mamba stack
happens iff the `causal_conv1d` import failed.

One print (put it in `CudaEnhancer.__init__` right after the `Mamba` swap):

```python
import mamba_ssm.modules.mamba_simple as _ms
_mb = self.model.TSMamba[0].time_mamba.forward_blocks
print(f"[cuda-backend] mamba fast path: "
      f"{_mb.use_fast_path and _ms.causal_conv1d_fn is not None} "
      f"(use_fast_path={_mb.use_fast_path}, "
      f"causal_conv1d={'ok' if _ms.causal_conv1d_fn is not None else 'MISSING'}, "
      f"inference_params=None)", flush=True)
```

Ground truth without trusting module attributes (still one print): wrap the fused entry
point and run one window:

```python
import mamba_ssm.modules.mamba_simple as _ms
_orig, _hits = _ms.mamba_inner_fn, []
_ms.mamba_inner_fn = lambda *a, **k: (_hits.append(1), _orig(*a, **k))[1]
# ... run one mamba forward ...
print(f"[cuda-backend] fused mamba_inner_fn calls: {len(_hits)}")
_ms.mamba_inner_fn = _orig
```

A `torch.profiler` check would show `causal_conv1d_fwd_kernel` and
`selective_scan_fwd_kernel`; a `conv2d`/grouped-conv kernel for the mamba conv would mean
the fallback.

---

## 3. Where the 3759 ms goes (accounting, not measurement)

Shapes at 48 kHz / 30 s: STFT 1920/240/1920 → F=961, T=6001. Encoder input
[1,2,6001,963] → `dense_conv_2` stride (4,2) → [1,64,1501,482]. So per Mamba call
d_model=64, d_inner=256, d_state=16, tokens = 482×1501 = 723k, seqlen 1501 (time) or
482 (freq). 4 Mamba calls per TSMamba block × 30 blocks = 120 calls/window; 3759 ms →
~31 ms per call (each `time_mamba` timing covers 2 calls, one per direction, since
`forward_blocks` and `backward_blocks` have separate weights and cannot be merged).

Estimated traffic per Mamba call (fp32, B=482, L=1501; dominant tensors only):

| tensor group | elements | fp32 | bf16 |
|---|---|---|---|
| `xz` [B,L,512] (write + read) | 370 M | 1.48 GB | 0.74 GB |
| x, z, conv_out, delta, out, out_z ([B,L,256] each, r+w) | 185 M each | ~6.5 GB | ~3.3 GB |
| `x_proj` out, B/C rearranges, x-scan checkpoints, out_proj | — | ~1.5 GB | ~1.0 GB |
| **total** | | **≈ 11 GB** | **≈ 5.5 GB** |

At L40S-class ~700 GB/s effective that is ~16 ms fp32 / ~8 ms bf16 of pure traffic,
before GEMM/scan compute (~2-4 ms). The measured ~31 ms matches **fp32** within ~1.5×;
it is ~3× off the bf16 estimate.

And that is exactly what the committed probe measures:
`modal_app.py::probe_stages` constructs `CudaEnhancer(amp="bf16")` but `amp` is only
consumed inside `CudaEnhancer.__call__`; the timed calls (`m.dense_encoder(x)`,
`m.TSMamba[0](xe)`, `blk.time_mamba(xt)`, …) run **outside any autocast context**.
So unless a modified probe was used, the 342/3759/166 ms numbers are fp32.
(The MLX-side profile in `experiments/profile/RESULTS.md` is a different machine/model
and does not apply here.)

**First thing to do: re-run the same probe wrapped in
`with torch.autocast("cuda", dtype=torch.bfloat16):` and print
`torch.is_autocast_enabled()` inside the timed lambda.** If the mamba stack drops from
3.76 s to ~1.2-2 s, the rest of this audit's conv work becomes the next lever; if it does
not, the 3× gap is inside the selective-scan kernel and a kernel-level profile (nsys) is
the right next step, not micro-patches.

---

## 4. Encoder/decoder convs: cudnn.benchmark and channels_last

Facts: encoder+decoders ≈ 508 ms of 4267 ms (~12 %). The conv FLOPs are dominated by the
encoder DenseBlock (~4.3 TFLOP of dilated 3×3 convs on [1,64,6001,963]) and the decoder
up-convs (~0.7 TFLOP total); effective throughput is ~12 TFLOPS, far below tensor-core
rates, i.e. these stages are layout/elementwise-bound, not math-bound.

- **`torch.backends.cudnn.benchmark = True`: worth it.** All windows of the same length
  produce identical conv shapes, so autotuning is paid once; it must happen before any
  CUDA-graph capture (the existing 3 warmup iterations in `_forward_graphed` cover
  this). Risk: a few seconds of autotune on the first window, extra workspace memory
  during autotune (watch the 8 GB budget), and one re-tune for the last partial window.
  It has **no effect** on the mamba stack (causal_conv1d and selective_scan are custom
  kernels; the GEMMs are cuBLAS).
- **channels_last: worth it for the 3×3/dilated convs, not for the 1×1 ones.** With
  bf16 autocast, cudnn uses tensor cores efficiently only in NHWC. The elementwise ops
  (InstanceNorm2d, PReLU) are layout-agnostic and stay memory-bound either way, so the
  gain comes from the convs: plausibly 1.5-3× on the encoder. One blocker: with
  channels_last, `SPConvTranspose2d.forward`'s `out.view(bs, r, nch//r, H, W)` raises
  (channels-last strides are not view-compatible with a channel split) → change to
  `reshape` (one extra copy, same semantics).

### Exact minimal patch

```diff
--- a/reusemac/backends_cuda.py
+++ b/reusemac/backends_cuda.py
@@ -34,7 +34,8 @@ class CudaEnhancer:
     def __init__(self, weights_dir: str | None = None, use_fused: bool = True, amp: str = "none",
-                 compile: bool = False, graphs: bool = False):
+                 compile: bool = False, graphs: bool = False, channels_last: bool = False):
         # amp: "none" | "bf16" | "fp16". ...
+        self.channels_last = channels_last
@@ -64,6 +65,10 @@
         model.load_state_dict(load_file(str(wd / "model.safetensors")), strict=True)
         self.device = torch.device("cuda")
+        torch.backends.cudnn.benchmark = True          # fixed window shapes: tune once
         self.model = model.to(self.device).eval()
+        if channels_last:
+            self.model = self.model.to(memory_format=torch.channels_last)
```

```diff
--- a/reusemac/pytorch_model.py
+++ b/reusemac/pytorch_model.py
@@ -289,7 +289,7 @@ class SPConvTranspose2d(nn.Module):
             x = self.pad1(x)
             out = self.conv(x)
             bs, nch, H, W = out.shape
-            out = out.view(bs, self.r, nch // self.r, H, W)
+            out = out.reshape(bs, self.r, nch // self.r, H, W)  # view fails on channels-last
             out = out.permute(0, 2, 3, 4, 1).contiguous().view(bs, nch // self.r, H, -1)
             return out
@@ -399,7 +399,8 @@ class SEMamba(nn.Module):
         zeros = torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)
         x = torch.cat([x, zeros], dim=-2)
+        x = x.contiguous(memory_format=torch.channels_last)   # Conv2d-heavy encoder
         x = self.dense_encoder(x)
         for block in self.TSMamba:
             x = block(x)
+        x = x.contiguous(memory_format=torch.channels_last)   # Conv2d-heavy decoders
         mag = self.mask_decoder(x).squeeze(1)
```

Notes: `_forward_graphed` captures whatever memory format the warmup produced, so run
with `channels_last=True` from the start when capturing. The TSMamba blocks reset the
layout anyway (their `permute(...).contiguous()` forces NCHW), so this only touches the
encoder/decoders. Numerics are unchanged by layout; verify with a max-diff against the
current output. If more is wanted here, `torch.compile` on just the encoder/decoder
submodules (fusing InstanceNorm+PReLU and the DenseBlock concats) is a bigger win than
channels_last at medium risk; the full-model compile in `backends_cuda.py:110-115` is a
different story because of the custom scan op.

---

## 5. Other fast-path conditions in the installed source

| Item | Exists in 2.3.0? | Relevant to us? |
|---|---|---|
| `dt_limit` | Only Mamba2/SSD-Triton (`modules/mamba2.py` ctor `dt_limit=(0.0, inf)`; passed to `mamba_split_conv1d_scan_combined` only when non-default). v1 `Mamba` has no such flag. | ❌ we use v1 `Mamba`; default is a no-op anyway |
| `is_mimo` | **Not present in 2.3.0** (grep over the vendored tree: no hits). It appears in later mamba_ssm Mamba2 versions. | ❌ |
| Mamba2 mem-eff path | `if self.use_mem_eff_path and inference_params is None:` → Triton `mamba_split_conv1d_scan_combined`; also needs `RMSNormGated` (Triton) importable (`assert RMSNormGated is not None`). | ❌ backend uses v1 `Mamba` (parameter names differ: Mamba2 has `dt_bias`/`norm`, no `x_proj`/`dt_proj`), not drop-in |
| `mamba_chunk_scan_combined` / `ssd_combined` | Triton, Mamba2 only | ❌ |
| `selective_state_update` (Triton) | Only in `Mamba.step()` / `Mamba2.step()` (decode with `inference_params`) | ❌ we never pass `inference_params` |
| `causal_conv1d_update` | `step()` only | ❌ |
| Triton `RMSNorm`/`layer_norm_fn` in `mamba_simple.py` | try/except → `None`; used by `models/mixer_seq_simple.py` residual norm, not by `Mamba.forward` | ❌ |
| Triton `_layer_norm_fwd` import in `selective_scan_interface.py` | **Unconditional** — if Triton were missing, importing mamba_ssm would fail entirely (caught in `backends_cuda.py:44-48` → pure-torch fallback). Triton ships with torch on Linux. | ℹ️ environment prerequisite |
| `torch.backends.cuda.sdp_kernel` / `enable_*_sdp` / flash-attn flags | Attention only; this model has no attention | ❌ no effect |
| `torch.backends.cuda.matmul.allow_tf32` (default **False** on torch 2.5) | fp32 GEMMs in `Mamba.forward`/`MambaInnerFn` | ⚠️ only if the pipeline stays fp32; no effect under bf16 autocast |
| `torch.backends.cudnn.allow_tf32` (default True) | Encoder/decoder Conv2d in fp32 | ℹ️ already on |
| `MAMBA_DETERMINISTIC`, `CAUSAL_CONV1D_DETERMINISTIC`, `torch.use_deterministic_algorithms` | Only change backward determinism/reduction strategy | ❌ inference has no backward |
| `MAMBA_FORCE_BUILD`, `MAMBA_SKIP_CUDA_BUILD`, `TORCH_CUDA_ARCH_LIST` | Build-time only | ❌ |

No global `torch.backends.mamba`-style switch exists in 2.3.0: for Mamba v1, the single
fast-path gate is `mamba_simple.py:145`.

---

## 6. Ranked concrete changes

| # | Change | Expected payoff | Risk / effort |
|---|---|---|---|
| 1 | **Re-profile with autocast actually on** (wrap `probe_stages` timings in `torch.autocast("cuda", bfloat16)`; print `torch.is_autocast_enabled()` inside the lambda), then decide bf16 vs fp32 for production. | Potentially the largest: mamba stack 3.76 s → ~1.2-2 s if the current numbers are fp32 (traffic halves). 0 if they were already bf16 — then the 3× gap vs the traffic bound needs a nsys kernel profile. | Low risk (bf16 guard `isfinite` fallback already exists at `backends_cuda.py:125-127`; the scan recurrence is fp32 internally regardless of input dtype). Trivial effort. |
| 2 | **Assert the fast path at init** (`use_fast_path=True` explicit + `causal_conv1d_fn is not None`), plus the one-line print from §2. | Protects a 2-3× regression of the mamba stack that is currently silent. | No risk. 5 lines. |
| 3 | **Encoder/decoders: `cudnn.benchmark=True` + channels_last** (§4 patch, `view→reshape` fix). | ~100-350 ms of the 508 ms conv pool (1.5-3× on those stages) once bf16 is really on. | Low-medium: layout change is numerically identical; verify max-diff; autotune memory on 8 GB; re-tune on the last partial window. |
| 4 | **Keep/verify CUDA graphs** (`use_graphs=True`): ~120 Mamba calls + hundreds of tiny elementwise launches per window collapse; it also removes the per-call fp32 `.float()`/`exp` weight-prep kernels. Ensure cudnn autotune happens in the existing warmup loop, before capture. | 5-15 % (launch/dispatch overhead), larger if the per-call kernels are latency-bound. | Low (already implemented); graphs are shape-keyed already. |
| 5 | **TF32 for fp32 matmuls** (`torch.backends.cuda.matmul.allow_tf32 = True`) *only if* the pipeline stays fp32: the in_proj/out_proj/x_proj GEMMs are ~86 GFLOP/call. | ~100-200 ms per window if fp32 remains. | Low; tiny numerical change. No effect under bf16. |
| 6 | **Batch multiple audio windows per forward** (probe_batch already exists). | Small for the scan (its grid is already saturated: 123k blocks), moderate for GEMMs; memory grows linearly. | Medium risk (8 GB budget). Skip until 1-5 are measured. |
| 7 | **Replace the v1 selective_scan with a chunked-scan kernel** (FLA/mambapy already vendored in `experiments/kernel_research/vendor/`). | Highest ceiling if 1-5 leave the blocks > 2 s: the v1 kernel is one block per (batch, dim) with a per-state block scan, tuned for much larger d_inner. | High effort; changes numerics slightly; needs the Modal benchmark harness. |

Non-changes (do not bother): `sdp_kernel` flags, `dt_limit`/`is_mimo` (v1 has none),
`cudnn.benchmark` for the mamba stack, channels_last for the mamba stack (both its
kernel paths are layout-specific custom kernels), `torch.backends.cuda.matmul.allow_tf32`
under bf16.

Minor freebie while touching `backends_cuda.py`: `amp[:, :, (zp > 0.5)[0]] = 0`
(`backends_cuda.py:132`) and the `torch.isfinite(...).all()` guard (`:125`) both force a
device→host sync per window. `amp = amp * (~(zp > 0.5)[0])[None, :, None]` keeps the mask
on the GPU; keep the finite check only for bf16/fp16 modes. Worth ~1 sync per window,
i.e. seconds per 30 s window at most.

---

## Sources

- `mamba_ssm` 2.3.0: vendored source `experiments/kernel_research/vendor/mamba_ssm-2.3.0/`
  (`modules/mamba_simple.py`, `ops/selective_scan_interface.py`, `csrc/selective_scan/*`),
  byte-identical to GitHub tag `v2.3.0`.
- `causal_conv1d` 1.6.0: GitHub tag `v1.6.0`
  (`causal_conv1d/causal_conv1d_interface.py`, `csrc/causal_conv1d.cpp`,
  `csrc/causal_conv1d_fwd.cu`).
- Our code: `reusemac/backends_cuda.py`, `reusemac/pytorch_model.py`,
  `reusemac/stft.py`, `modal_app.py`.

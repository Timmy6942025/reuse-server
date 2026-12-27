"""CUDA backend: RE-USE with NVIDIA's fused mamba_ssm kernel.

The HF checkpoint's Mamba parameter names match `mamba_ssm.Mamba` exactly
(in_proj, conv1d, x_proj, dt_proj, A_log, D, out_proj), so after building the
pure-torch SEMamba we swap each `PureMamba` for the real fused CUDA module and
load the same state dict. Everything else (encoder, decoders, STFT scaling,
overlap-add, silence skip) is the bundled `reuse_core` code.

Requires: torch (CUDA), mamba-ssm, causal-conv1d.
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

from reuse_core.pytorch_model import SEMamba
from reuse_core.stft import mag_phase_istft, mag_phase_stft

PATCHED_SCAN_SO = "/kernel/ship/selective_scan_cuda_patched.so"
FUSED_LN_SO = "/kernel/ship/reuse_fused_ln.so"
FUSED_CONV_SO = "/kernel/ship/reuse_fused_conv.so"

_STOCK_SCAN_CUDA = None


def _import_mamba():
    """Import mamba_ssm's Mamba without executing its package __init__.

    mamba_ssm/__init__.py imports mamba2 and mixer_seq_simple, which pulls in
    transformers (~0.6 s of cold start) even though RE-USE only uses the fused
    Mamba block. A stub package with the real __path__ lets the submodule
    import run without the unused top-level imports; any unexpected layout
    falls back to the normal import.

    The stub stays in sys.modules, so a repeat call (a second CudaEnhancer in
    the same process) must reuse it: `from mamba_ssm import Mamba` would fail
    on the stub and silently drop the enhancer to the pure-torch loop.
    """
    import importlib.util
    import sys
    import types

    pkg = sys.modules.get("mamba_ssm")
    if pkg is None:
        spec = importlib.util.find_spec("mamba_ssm")
        if spec is not None and spec.submodule_search_locations:
            pkg = types.ModuleType("mamba_ssm")
            pkg.__path__ = list(spec.submodule_search_locations)
            pkg.__reuse_stub__ = True
            sys.modules["mamba_ssm"] = pkg
    if getattr(pkg, "__reuse_stub__", False):
        try:
            from mamba_ssm.modules.mamba_simple import Mamba
            return Mamba
        except Exception:
            for name in [n for n in sys.modules
                         if n == "mamba_ssm" or n.startswith("mamba_ssm.")]:
                sys.modules.pop(name, None)
    from mamba_ssm import Mamba
    return Mamba


def _restore_stock_scan() -> None:
    """Put mamba_ssm's stock selective_scan extension back after a patch."""
    if _STOCK_SCAN_CUDA is None:
        return
    try:
        from reuse_core.fused_scan import uninstall_fused_mamba_inner
        uninstall_fused_mamba_inner()
    except Exception:
        pass
    try:
        import mamba_ssm.ops.selective_scan_interface as ssi
        ssi.selective_scan_cuda = _STOCK_SCAN_CUDA
    except Exception:
        pass


def _install_fused_scan(mod) -> bool:
    """Route mamba_ssm's mamba_inner_fn through the fused dt_proj + scan path."""
    if not hasattr(mod, "fwd_dt") or os.environ.get("REUSE_FUSED_SCAN", "1") == "0":
        return False
    try:
        from reuse_core.fused_scan import install_fused_mamba_inner
        return install_fused_mamba_inner(mod)
    except Exception as e:
        print(f"[cuda-backend] fused dt_proj+scan path unavailable ({type(e).__name__}: {e})", flush=True)
        return False


def _load_patched_scan(device: torch.device | None = None) -> bool:
    """Swap mamba_ssm's selective_scan extension for the patched build, if usable.

    The patched extension (mamba_ssm 2.3.0 with the warp-per-row forward kernel
    for RE-USE's two sequence buckets) is built by experiments/kernel_speedup
    and mounted at PATCHED_SCAN_SO (override: REUSE_SCAN_SO). It is compiled
    for sm_89 (L40S) only, so other GPUs keep the stock wheel kernel. Returns
    True when the swap happened; a missing or incompatible file falls back and
    restores the stock extension if an earlier call had swapped it in.
    """
    global _STOCK_SCAN_CUDA
    path = Path(os.environ.get("REUSE_SCAN_SO") or PATCHED_SCAN_SO)
    if not path.is_file():
        _restore_stock_scan()
        return False
    if device is not None:
        if device.type != "cuda" or not torch.cuda.is_available():
            _restore_stock_scan()
            return False
        if torch.cuda.get_device_capability(device) != (8, 9):
            print(f"[cuda-backend] patched scan kernel is sm_89-only; device is "
                  f"{torch.cuda.get_device_name(device)}; using stock kernel", flush=True)
            _restore_stock_scan()
            return False
    try:
        import mamba_ssm.ops.selective_scan_interface as ssi
        if _STOCK_SCAN_CUDA is None:
            _STOCK_SCAN_CUDA = ssi.selective_scan_cuda
        spec = importlib.util.spec_from_file_location("selective_scan_cuda_patched", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ssi.selective_scan_cuda = mod
        if _install_fused_scan(mod):
            print("[cuda-backend] using fused dt_proj+scan path", flush=True)
        return True
    except Exception as e:  # ImportError / OSError / undefined symbol
        print(f"[cuda-backend] patched scan kernel unavailable ({type(e).__name__}: {e}); using stock kernel", flush=True)
        _restore_stock_scan()
        return False


def _load_fused_ln(device: torch.device | None = None):
    """Load the fused LayerNorm+residual extension, if usable.

    The extension (experiments/kernel_speedup/fused_ln.cu) fuses the bf16
    Mamba blocks' LayerNorm + residual add + layout transpose passes while
    keeping the fp32 residual stream of the stock path, and provides the
    mega-fused ``mamba_pre`` kernel (in_proj + causal_conv1d + silu + z copy +
    x_proj) used by ``MambaBlock._mamba_fused``. It is built for sm_89 (L40S)
    and mounted at FUSED_LN_SO (override: REUSE_FUSED_LN_SO). Returns a
    CudaFusedLN wrapper, or None so the stock torch path is used.
    """
    path = Path(os.environ.get("REUSE_FUSED_LN_SO") or FUSED_LN_SO)
    if not path.is_file():
        return None
    if device is not None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        if torch.cuda.get_device_capability(device) != (8, 9):
            print(f"[cuda-backend] fused LayerNorm kernel is sm_89-only; device is "
                  f"{torch.cuda.get_device_name(device)}; using stock path", flush=True)
            return None
    try:
        from reuse_core.fused_ln import CudaFusedLN
        spec = importlib.util.spec_from_file_location("reuse_fused_ln", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return CudaFusedLN(mod)
    except Exception as e:  # ImportError / OSError / undefined symbol
        print(f"[cuda-backend] fused LayerNorm kernel unavailable ({type(e).__name__}: {e}); using stock path", flush=True)
        return None


def _load_fused_conv(device: torch.device | None = None):
    """Load the fused InstanceNorm2d+PReLU(+cat/final conv) extension, if usable.

    The extension (experiments/kernel_speedup/fused_conv.cu) fuses the bf16
    conv stacks' norm + PReLU + DenseBlock concat passes and folds the
    decoders' final 1x1 convs (and the phase decoder's atan2) into the same
    pass. It is built for sm_89 (L40S) and mounted at FUSED_CONV_SO (override:
    REUSE_FUSED_CONV_SO). Returns a CudaFusedConv wrapper, or None so the
    stock torch path is used.
    """
    path = Path(os.environ.get("REUSE_FUSED_CONV_SO") or FUSED_CONV_SO)
    if not path.is_file():
        return None
    if device is not None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        if torch.cuda.get_device_capability(device) != (8, 9):
            print(f"[cuda-backend] fused conv-stack kernel is sm_89-only; device is "
                  f"{torch.cuda.get_device_name(device)}; using stock path", flush=True)
            return None
    try:
        from reuse_core.fused_conv import CudaFusedConv
        spec = importlib.util.spec_from_file_location("reuse_fused_conv", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return CudaFusedConv(mod)
    except Exception as e:  # ImportError / OSError / undefined symbol
        print(f"[cuda-backend] fused conv-stack kernel unavailable ({type(e).__name__}: {e}); using stock path", flush=True)
        return None


def _weights_dir() -> Path:
    env = os.environ.get("REUSE_WEIGHTS")
    for c in ([Path(env)] if env else []) + [Path.cwd() / "weights"]:
        if (c / "model.safetensors").exists():
            return c
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", "model.safetensors")).parent


class CudaEnhancer:
    def __init__(self, weights_dir: str | None = None, use_fused: bool = True, amp: str = "none",
                 compile: bool = False, graphs: bool = False, pad_mode: int = 0,
                 device: str = "cuda"):
        # amp: "none" | "bf16" | "fp16". bf16 keeps fp32's exponent range, which
        # the state recurrence needs; fp16 can overflow (all-NaN output observed).
        # amp only affects __call__, not the loaded model, so one enhancer can
        # serve every precision (set .amp per request).
        # device: "cpu" builds without touching CUDA (memory-snapshot phase),
        # then .to("cuda") moves it.
        # an unknown precision must never silently become fp16 (which overflows)
        self.amp = amp if amp in ("none", "bf16", "fp16") else "none"
        self.use_compile = compile
        self._compiled_fwd = None
        self.use_graphs = graphs
        self._graph_cache: dict = {}
        self._requested_pad_mode = pad_mode
        try:
            Mamba = _import_mamba()
        except Exception as e:  # ImportError or ABI mismatch (undefined symbol)
            print(f"[cuda-backend] mamba_ssm unavailable ({type(e).__name__}: {e}); using pure-torch loop", flush=True)
            Mamba = None
            use_fused = False
        self.use_fused = use_fused
        self.patched_scan = False
        if use_fused:
            self.patched_scan = _load_patched_scan(torch.device(device))
            if self.patched_scan:
                print("[cuda-backend] using fused mamba_ssm kernel (patched warp-per-row scan)", flush=True)
            else:
                print("[cuda-backend] using fused mamba_ssm kernel", flush=True)
        if pad_mode >= 3 and not self.patched_scan:
            pad_mode = 1  # the 512-slot time padding only pays off with the patched kernel
        self.pad_mode = pad_mode
        wd = Path(weights_dir) if weights_dir else _weights_dir()
        cfg = json.load(open(wd / "config.json"))
        model = SEMamba(cfg)
        if use_fused:
            # The fused Mamba blocks are overwritten by the checkpoint right
            # after this: build them on the meta device so their random init
            # costs no CPU time or memory, then assign the loaded weights
            # directly. Constructing 120 Mamba modules costs ~1 s even on the
            # meta device; deepcopying one prototype per shape costs ~0.04 s.
            protos: dict = {}
            for blk in model.TSMamba:
                for mb in (blk.time_mamba, blk.freq_mamba):
                    for attr in ("forward_blocks", "backward_blocks"):
                        old = getattr(mb, attr)
                        key = (old.d_model, old.d_state, old.d_conv,
                               old.d_inner // old.d_model)
                        proto = protos.get(key)
                        if proto is None:
                            proto = Mamba(d_model=key[0], d_state=key[1],
                                          d_conv=key[2], expand=key[3], device="meta")
                            protos[key] = proto
                        setattr(mb, attr, copy.deepcopy(proto))
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(wd / "model.safetensors")), strict=True,
                              assign=use_fused)
        if pad_mode:
            for blk in model.TSMamba:
                blk.pad_mode = pad_mode
        self.model = model.to(torch.device(device)).eval()
        self.device = torch.device(device)
        self.fused_ln = None
        self.fused_conv = None
        if use_fused and self.device.type == "cuda":
            self.fused_ln = _load_fused_ln(self.device)
            if self.fused_ln is not None:
                print("[cuda-backend] using fused LayerNorm+residual kernels", flush=True)
            self.fused_conv = _load_fused_conv(self.device)
            if self.fused_conv is not None:
                print("[cuda-backend] using fused InstanceNorm+PReLU conv-stack kernels", flush=True)
                self._apply_conv_fused()
        if self.device.type == "cuda":
            if torch.cuda.is_available():
                # Deterministic across containers: cuDNN autotuning
                # (benchmark=True) picks different conv algorithms per
                # container, so production outputs varied by up to 1.86 dB
                # SI-SDR vs fp32 on clipped30 (REUS-68/75). The heuristic
                # choice (benchmark=False) is bit-identical across fresh
                # containers and costs <=0.4% per 30 s window (within
                # run-to-run noise). Do not enable
                # torch.use_deterministic_algorithms: it costs ~24% and
                # changes the output.
                torch.backends.cudnn.benchmark = False
            # conv-heavy stages only (the Mamba path is channel-first by design)
            for mod in (self.model.dense_encoder, self.model.mask_decoder, self.model.phase_decoder):
                mod.to(memory_format=torch.channels_last)
        self.n_chunks = 0
        self.seconds_done = 0.0

    def _apply_conv_fused(self) -> None:
        for mod in (self.model.dense_encoder, self.model.mask_decoder, self.model.phase_decoder):
            mod.set_fused(self.fused_conv)

    def _autocast(self):
        if self.amp == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if self.amp == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def to(self, device: str):
        """Move the model to a device (used after a memory-snapshot restore)."""
        self._graph_cache.clear()
        self._compiled_fwd = None
        prev_device = getattr(self, "device", None)
        self.device = torch.device(device)
        if prev_device != self.device and getattr(self, "fused_ln", None) is not None:
            getattr(self.fused_ln, "_cache", {}).clear()
        sm89 = (self.device.type == "cuda" and torch.cuda.is_available()
                and torch.cuda.get_device_capability(self.device) == (8, 9))
        if self.patched_scan and not sm89:
            # The patched scan is sm_89-only: put the stock kernel back before
            # the model can run on CPU or another GPU.
            _restore_stock_scan()
            self.patched_scan = False
            if self.pad_mode >= 3:
                self.pad_mode = 1
                for blk in self.model.TSMamba:
                    blk.pad_mode = 1
        if self.use_fused and not self.patched_scan and self.device.type == "cuda":
            self.patched_scan = _load_patched_scan(self.device)
            if self.patched_scan:
                if self._requested_pad_mode >= 3:
                    self.pad_mode = self._requested_pad_mode
                    for blk in self.model.TSMamba:
                        blk.pad_mode = self._requested_pad_mode
            elif self.pad_mode >= 3:
                self.pad_mode = 1
                for blk in self.model.TSMamba:
                    blk.pad_mode = 1
        self.model = self.model.to(self.device)
        if not (self.use_fused and sm89):
            # Drop extensions loaded for a previous device: they are sm_89-only
            # and must not run on another GPU or on CPU.
            self.fused_ln = None
            self.fused_conv = None
        else:
            if self.fused_ln is None:
                self.fused_ln = _load_fused_ln(self.device)
                if self.fused_ln is not None:
                    print("[cuda-backend] using fused LayerNorm+residual kernels", flush=True)
            if self.fused_conv is None:
                self.fused_conv = _load_fused_conv(self.device)
                if self.fused_conv is not None:
                    print("[cuda-backend] using fused InstanceNorm+PReLU conv-stack kernels", flush=True)
        self._apply_conv_fused()
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            for mod in (self.model.dense_encoder, self.model.mask_decoder, self.model.phase_decoder):
                mod.to(memory_format=torch.channels_last)
        return self

    def _fused_arg(self):
        """Fused LayerNorm+residual kernels are bf16-only (fp32/fp16 keep stock)."""
        return self.fused_ln if self.amp == "bf16" else None

    def _forward_graphed(self, mag: torch.Tensor, pha: torch.Tensor):
        """Manual CUDA-graph capture of the whole forward, per input shape.

        torch.compile can't capture this graph (custom scan op breaks it), but a
        manual capture works: warm up, capture, then replay with copied inputs.
        Removes ~120 Mamba launches + all elementwise dispatches per window.
        """
        key = (tuple(mag.shape), mag.dtype, self.amp)
        entry = self._graph_cache.get(key)
        if entry is None:
            self._graph_cache.clear()  # one shape at a time: free the old pool first
            fused = self._fused_arg()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.model(mag, pha, fused=fused)
            torch.cuda.current_stream().wait_stream(side)
            smag, spha = mag.clone(), pha.clone()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                samp, spha_out, _ = self.model(smag, spha, fused=fused)
            entry = (g, smag, spha, samp, spha_out)
            self._graph_cache[key] = entry
        g, smag, spha, samp, spha_out = entry
        smag.copy_(mag)
        spha.copy_(pha)
        g.replay()
        return samp, spha_out

    def _guarded(self, amp: torch.Tensor, ph: torch.Tensor, mag: torch.Tensor,
                 pha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Overflow guard shared by every fast path: autocast can produce
        non-finite values (the fp16 state recurrence overflows), so redo the
        window eagerly in fp32 instead of feeding junk to the iSTFT."""
        amp, ph = amp.float(), ph.float()
        if torch.isfinite(amp).all() and torch.isfinite(ph).all():
            return amp, ph
        amp, ph, _ = self.model(mag.float(), pha.float())
        return amp, ph

    def _post(self, amp: torch.Tensor, ph: torch.Tensor, sr: int, length: int) -> torch.Tensor:
        """Sweep-artifact suppression (upstream fix) + iSTFT, shared by all paths."""
        # finite, sane values whatever the path produced: expm1 overflows to inf
        # for large-but-finite bf16 outputs, which would turn the audio into NaN.
        # Real log-magnitudes are single digit, so 10 is a generous ceiling (30
        # would still let expm1 produce a ~1e13 spike).
        amp = torch.nan_to_num(amp.float(), nan=0.0, posinf=10.0, neginf=-30.0).clamp(-50.0, 10.0)
        ph = torch.nan_to_num(ph.float(), nan=0.0, posinf=0.0, neginf=0.0)
        m = torch.expm1(torch.relu(amp))
        zp = (m == 0).float().mean(dim=1)              # [B, T]
        amp = amp * (~(zp > 0.5))[:, None, :]          # per batch element, on the GPU
        return mag_phase_istft(amp, ph, sr, length=length)

    @torch.inference_mode()
    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device=self.device)
        mag, pha = mag_phase_stft(t, sr)
        if self.use_graphs:
            with self._autocast():
                amp, ph = self._forward_graphed(mag, pha)
            amp, ph = self._guarded(amp, ph, mag, pha)
            out = self._post(amp, ph, sr, t.shape[1])
            self.n_chunks += 1
            self.seconds_done += len(wav) / sr
            return out[0].cpu().numpy().astype(np.float32)
        if self.use_compile:
            if self._compiled_fwd is None or getattr(self, "_compiled_amp", None) != self.amp:
                # reduce-overhead = CUDA graphs: removes per-op launch overhead
                fused = self._fused_arg()
                self._compiled_fwd = torch.compile(
                    lambda m, p: self.model(m, p, fused=fused), mode="reduce-overhead")
                self._compiled_amp = self.amp
            with self._autocast():
                amp, ph, _ = self._compiled_fwd(mag, pha)
            amp, ph = self._guarded(amp, ph, mag, pha)
            out = self._post(amp, ph, sr, t.shape[1])
            self.n_chunks += 1
            self.seconds_done += len(wav) / sr
            return out[0].cpu().numpy().astype(np.float32)
        if self.amp != "none":
            with self._autocast():
                amp, ph, _ = self.model(mag, pha, fused=self._fused_arg())
            amp, ph = self._guarded(amp, ph, mag, pha)
        else:
            amp, ph, _ = self.model(mag, pha)
        out = self._post(amp, ph, sr, t.shape[1])
        self.n_chunks += 1
        self.seconds_done += len(wav) / sr
        return out[0].cpu().numpy().astype(np.float32)

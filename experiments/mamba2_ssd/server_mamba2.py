"""Candidate CUDA enhancer: production SEMamba with Mamba-1 branches converted
to Mamba-2 SSD (chunked matmul scan via mamba_ssm's Triton kernels).

Mirrors ``server_cuda.CudaEnhancer`` (same fused LayerNorm/conv-stack kernels,
same bf16 autocast, same post-processing) so the only change is the scan.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from mamba2_ssd import convert_semamba
from reuse_core.pytorch_model import SEMamba
from server_cuda import CudaEnhancer, _load_fused_conv, _load_fused_ln, _weights_dir


class CudaEnhancer2(CudaEnhancer):
    """Production enhancer with every Mamba-1 branch converted to Mamba-2 SSD."""

    def __init__(self, weights_dir: str | None = None, amp: str = "bf16",
                 pad_mode: int = 0, headdim: int = 64, chunk_size: int = 64,
                 agg: str = "mean", group: str = "sort_dt", device: str = "cuda"):
        self.amp = amp if amp in ("none", "bf16", "fp16") else "none"
        self.use_compile = False
        self._compiled_fwd = None
        self.use_graphs = False
        self._graph_cache = {}
        self._requested_pad_mode = pad_mode
        self.use_fused = True
        self.patched_scan = False
        self.pad_mode = pad_mode
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.agg = agg
        self.group = group
        wd = Path(weights_dir) if weights_dir else _weights_dir()
        cfg = json.load(open(wd / "config.json"))
        model = SEMamba(cfg)
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(wd / "model.safetensors")), strict=True)
        convert_semamba(model, headdim=headdim, chunk_size=chunk_size, agg=agg, group=group)
        if pad_mode:
            for blk in model.TSMamba:
                blk.pad_mode = pad_mode
        self.model = model.to(torch.device(device)).eval()
        self.device = torch.device(device)
        self.fused_ln = None
        self.fused_conv = None
        if self.device.type == "cuda":
            self.fused_ln = _load_fused_ln(self.device)
            self.fused_conv = _load_fused_conv(self.device)
            if self.fused_conv is not None:
                self._apply_conv_fused()
            torch.backends.cudnn.benchmark = True
            for mod in (self.model.dense_encoder, self.model.mask_decoder, self.model.phase_decoder):
                mod.to(memory_format=torch.channels_last)
        self.n_chunks = 0
        self.seconds_done = 0.0


def scalar_a_enhancer(weights_dir: str | None = None, amp: str = "bf16",
                      pad_mode: int = 3, device: str = "cuda") -> CudaEnhancer:
    """Production enhancer with Mamba-1's A averaged over the 16 state dims.

    Isolates the quality cost of Mamba-2's scalar-A restriction without any
    head averaging of dt/D or change of scan kernel.
    """
    enh = CudaEnhancer(weights_dir=weights_dir, amp=amp, pad_mode=pad_mode, device=device)
    with torch.no_grad():
        for blk in enh.model.TSMamba:
            for name in ("time_mamba", "freq_mamba"):
                mb = getattr(blk, name)
                for attr in ("forward_blocks", "backward_blocks"):
                    fw = getattr(mb, attr)
                    A = -torch.exp(fw.A_log.float())
                    a_mean = A.mean(dim=1, keepdim=True)
                    fw.A_log.copy_(torch.log(a_mean.clamp_min(1e-12)).expand_as(fw.A_log))
    return enh

#!/usr/bin/env python3
"""CPU checks for the Mamba-1 -> Mamba-2 SSD conversion prototype.

    python experiments/mamba2_ssd/check_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mamba2_ssd import Mamba2SSD, convert_mamba1_to_mamba2, convert_semamba, ssd_torch
from reuse_core.pytorch_model import PureMamba, SEMamba


def loop_ref(x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False):
    Bsz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    if dt_bias is not None:
        dt = dt + dt_bias.view(1, 1, H)
    if dt_softplus:
        dt = F.softplus(dt.float())
    dt = dt.float()
    A = A.float()
    h = torch.zeros(Bsz, H, P, N, dtype=torch.float32)
    ys = []
    for t in range(L):
        dtt = dt[:, t]                                   # [B, H]
        Bt = B[:, t].repeat_interleave(H // G, dim=1)    # [B, H, N]
        Ct = C[:, t].repeat_interleave(H // G, dim=1)
        xt = x[:, t].float()                             # [B, H, P]
        h = h * torch.exp(dtt * A.view(1, H))[:, :, None, None] \
            + dtt[:, :, None, None] * Bt[:, :, None, :] * xt[:, :, :, None]
        yt = torch.einsum("bhpn,bhn->bhp", h, Ct)
        if D is not None:
            Df = D.float()
            Df = Df.view(1, H, 1) if Df.dim() == 1 else Df.view(1, H, P)
            yt = yt + xt * Df
        ys.append(yt)
    y = torch.stack(ys, dim=1)
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(x.dtype)


def test_ssd_torch():
    torch.manual_seed(0)
    for (Bsz, L, H, P, G, N, Q) in [(2, 10, 4, 3, 1, 5, 4), (1, 17, 2, 4, 2, 3, 8), (2, 8, 1, 1, 1, 4, 4)]:
        x = torch.randn(Bsz, L, H, P)
        dt = torch.randn(Bsz, L, H) - 2
        A = -torch.rand(H) - 0.1
        B = torch.randn(Bsz, L, G, N)
        C = torch.randn(Bsz, L, G, N)
        D = torch.randn(H, P)
        z = torch.randn(Bsz, L, H, P)
        bias = torch.randn(H) * 0.1
        ref = loop_ref(x, dt, A, B, C, D=D, z=z, dt_bias=bias, dt_softplus=True)
        out = ssd_torch(x, dt, A, B, C, Q, D=D, z=z, dt_bias=bias, dt_softplus=True)
        err = (out - ref).abs().max().item()
        assert err < 2e-4, (Bsz, L, H, P, G, N, Q, err)
        print(f"ssd_torch ok B={Bsz} L={L} H={H} P={P} G={G} N={N} Q={Q} max_err={err:.2e}")


def _load_branch(block=0, which="time_mamba", direction="forward_blocks"):
    from safetensors.torch import load_file
    sd = load_file(str(Path.home() / ".cache/reuse/weights/model.safetensors"))
    m1 = PureMamba(64, d_state=16, d_conv=4, expand=4, scan_mode="loop")
    prefix = f"TSMamba.{block}.{which}.{direction}."
    m1.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}, strict=True)
    return m1.eval()


def test_branch():
    torch.manual_seed(1)
    m1 = _load_branch()
    L = 32
    u = torch.randn(2, L, 64)
    with torch.no_grad():
        y1 = m1(u)
    for headdim in (1, 16, 32, 64, 128, 256):
        for agg in ("mean", "geom", "dt_weighted"):
            for group in ("contiguous", "sort_A", "sort_dt", "kmeans"):
                if headdim == 1 and group != "contiguous":
                    continue
                m2 = convert_mamba1_to_mamba2(m1, headdim=headdim, chunk_size=16, agg=agg, group=group)
                with torch.no_grad():
                    y2 = m2(u)
                rel = (y2 - y1).norm() / y1.norm()
                print(f"headdim={headdim:3d} agg={agg:11s} group={group:10s} "
                      f"rel_err={rel.item():.4f} max_abs={(y2 - y1).abs().max().item():.4f}")
    # headdim=1 with A averaged over states is the highest-fidelity conversion
    m2 = convert_mamba1_to_mamba2(m1, headdim=1, chunk_size=16, agg="mean")
    with torch.no_grad():
        y2 = m2(u)
    rel = (y2 - y1).norm() / y1.norm()
    print(f"headdim=1 mean contiguous rel_err={rel.item():.4f}")
    assert rel < 0.5, rel


def test_full_model():
    torch.manual_seed(2)
    cfg = {"model_cfg": {"beta": 2.0, "compress_factor": "relu_log1p", "d_conv": 4,
                         "d_state": 16, "expand": 4, "hid_feature": 64,
                         "inner_mamba_nlayer": 1, "input_channel": 2, "mapping": True,
                         "nonlinear": "None", "norm_epsilon": 1e-5, "num_tfmamba": 2,
                         "output_channel": 1}}
    model = SEMamba(cfg).eval()
    mag = torch.randn(1, 8, 16)
    pha = torch.randn(1, 8, 16)
    with torch.no_grad():
        a1, p1, _ = model(mag, pha)
    convert_semamba(model, headdim=16, chunk_size=8, agg="mean", group="kmeans")
    with torch.no_grad():
        a2, p2, _ = model(mag, pha)
    print("full model shapes", tuple(a1.shape), tuple(a2.shape),
          "mag rel", ((a2 - a1).norm() / a1.norm()).item(),
          "pha rel", ((p2 - p1).norm() / p1.norm()).item())
    assert a2.shape == a1.shape and torch.isfinite(a2).all()


if __name__ == "__main__":
    test_ssd_torch()
    test_branch()
    test_full_model()
    print("all cpu checks passed")

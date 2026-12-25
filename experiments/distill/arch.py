#!/usr/bin/env python3
"""Zero-shot architecture variants of the production SEMamba checkpoint.

Every variant is derived from the production state dict by slicing / dropping
weights, so it can be evaluated without any training:

- block pruning: keep a subset of the 30 TFMamba blocks (residual blocks, so
  dropping them is a valid zero-shot approximation);
- block repetition: keep a subset and repeat the same weights (at inference
  this is identical to weight tying across depth);
- width pruning: slice hid_feature (d_model), d_inner (expand) and d_state,
  keeping the leading channels / state dimensions.

The production checkpoint is never modified; `prune_state_dict` returns a new
config + state dict that loads into `reuse_core.pytorch_model.SEMamba` with
strict=True.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

# name -> spec. keep_blocks: list of source block indices (None = all);
# repeat: repeat the kept block sequence this many times; d_inner/d_state/hid:
# target widths (None = keep production).
VARIANTS: dict[str, dict] = {
    "prod": {},
    "blocks24": {"keep_blocks": list(range(24))},
    "blocks20": {"keep_blocks": list(range(20))},
    "blocks15": {"keep_blocks": list(range(15))},
    "blocks10": {"keep_blocks": list(range(10))},
    "blocks6": {"keep_blocks": list(range(6))},
    "blocks15_even": {"keep_blocks": list(range(0, 30, 2))},
    "blocks20_even": {"keep_blocks": [int(round(i * 29 / 19)) for i in range(20)]},
    "blocks15_last": {"keep_blocks": list(range(15, 30))},
    # ranked by per-block relative contribution on calibration clips (low -> high):
    # [15,16,17,20,11,24,6,14,10,23,25,13,19,12,9,7,22,8,18,5,26,21,27,28,2,1,4,3,29,0]
    "blocks24_low": {"keep_blocks": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 18, 19, 21, 22, 23, 25, 26, 27, 28, 29]},
    "blocks20_low": {"keep_blocks": [0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 18, 19, 21, 22, 25, 26, 27, 28, 29]},
    "blocks15_low": {"keep_blocks": [0, 1, 2, 3, 4, 5, 7, 8, 18, 21, 22, 26, 27, 28, 29]},
    "blocks10_low": {"keep_blocks": [0, 1, 2, 3, 4, 21, 26, 27, 28, 29]},
    "dinner128": {"d_inner": 128},
    "dinner64": {"d_inner": 64},
    "dstate8": {"d_state": 8},
    "dstate4": {"d_state": 4},
    "dinner128_dstate8": {"d_inner": 128, "d_state": 8},
    "hid48": {"hid": 48},
    "hid32": {"hid": 32},
    "hid48_dinner96": {"hid": 48, "d_inner": 96},
    "blocks15_dinner128": {"keep_blocks": list(range(15)), "d_inner": 128},
    "blocks15_dstate8": {"keep_blocks": list(range(15)), "d_state": 8},
    "blocks15_dinner128_dstate8": {"keep_blocks": list(range(15)), "d_inner": 128, "d_state": 8},
    "blocks24_low_dstate8": {"keep_blocks": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 18, 19, 21, 22, 23, 25, 26, 27, 28, 29], "d_state": 8},
    "blocks20_low_dstate8": {"keep_blocks": [0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 18, 19, 21, 22, 25, 26, 27, 28, 29], "d_state": 8},
    "blocks15_dstate8": {"keep_blocks": list(range(15)), "d_state": 8},
    "blocks15_low_dstate8": {"keep_blocks": [0, 1, 2, 3, 4, 5, 7, 8, 18, 21, 22, 26, 27, 28, 29], "d_state": 8},
    "tied15x2": {"keep_blocks": list(range(15)), "repeat": 2},
    "tied10x3": {"keep_blocks": list(range(10)), "repeat": 3},
}


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _slice_pure_mamba(sd: dict, prefix: str, d_inner: int | None, d_state: int | None,
                      dt_rank: int | None = None) -> None:
    """Slice one PureMamba's weights in place (prefix ends with a dot)."""
    if d_inner is not None:
        w = sd[prefix + "in_proj.weight"]  # [2*d_inner, d_model]
        old = w.shape[0] // 2
        if d_inner != old:
            sd[prefix + "in_proj.weight"] = torch.cat([w[:d_inner], w[old:old + d_inner]], dim=0)
            sd[prefix + "conv1d.weight"] = sd[prefix + "conv1d.weight"][:d_inner]
            sd[prefix + "conv1d.bias"] = sd[prefix + "conv1d.bias"][:d_inner]
            sd[prefix + "x_proj.weight"] = sd[prefix + "x_proj.weight"][:, :d_inner]
            sd[prefix + "dt_proj.weight"] = sd[prefix + "dt_proj.weight"][:d_inner]
            sd[prefix + "dt_proj.bias"] = sd[prefix + "dt_proj.bias"][:d_inner]
            sd[prefix + "A_log"] = sd[prefix + "A_log"][:d_inner]
            sd[prefix + "D"] = sd[prefix + "D"][:d_inner]
            sd[prefix + "out_proj.weight"] = sd[prefix + "out_proj.weight"][:, :d_inner]
    if d_state is not None or dt_rank is not None:
        xp = sd[prefix + "x_proj.weight"]  # [dt_rank + 2*d_state, d_inner]
        old_n = sd[prefix + "A_log"].shape[1]
        old_r = xp.shape[0] - 2 * old_n
        new_r = old_r if dt_rank is None else dt_rank
        new_n = old_n if d_state is None else d_state
        rows = [xp[:new_r]]
        if new_n:
            rows.append(xp[old_r:old_r + new_n])
            rows.append(xp[old_r + old_n:old_r + old_n + new_n])
        sd[prefix + "x_proj.weight"] = torch.cat(rows, dim=0)
        if dt_rank is not None and new_r != old_r:
            sd[prefix + "dt_proj.weight"] = sd[prefix + "dt_proj.weight"][:, :new_r]
        if d_state is not None and new_n != old_n:
            sd[prefix + "A_log"] = sd[prefix + "A_log"][:, :new_n]


def _slice_dense_block(sd: dict, prefix: str, hid: int, hid_new: int, depth: int = 4) -> None:
    for i in range(depth):
        p = f"{prefix}.dense_block.dense_block.{i}."
        w = sd[p + "0.weight"]  # [hid, hid*(i+1), kh, kw]
        cols = torch.cat([torch.arange(j * hid, j * hid + hid_new) for j in range(i + 1)])
        sd[p + "0.weight"] = w[:hid_new][:, cols]
        sd[p + "0.bias"] = sd[p + "0.bias"][:hid_new]
        sd[p + "1.weight"] = sd[p + "1.weight"][:hid_new]
        sd[p + "1.bias"] = sd[p + "1.bias"][:hid_new]
        sd[p + "2.weight"] = sd[p + "2.weight"][:hid_new]


def _slice_sp_conv(sd: dict, prefix: str, hid: int, hid_new: int, r: int) -> None:
    p = prefix + ".0.conv."
    w = sd[p + "weight"]  # [out_ch*r, in_ch, kh, kw]
    out_ch = w.shape[0] // r
    rows = torch.cat([torch.arange(k * out_ch, k * out_ch + hid_new) for k in range(r)])
    sd[p + "weight"] = w[rows][:, :hid_new]
    b = sd[p + "bias"]
    sd[p + "bias"] = b[rows]
    sd[prefix + ".1.weight"] = sd[prefix + ".1.weight"][:hid_new]
    sd[prefix + ".1.bias"] = sd[prefix + ".1.bias"][:hid_new]
    sd[prefix + ".2.weight"] = sd[prefix + ".2.weight"][:hid_new]


def prune_state_dict(sd: dict, cfg: dict, spec: dict) -> tuple[dict, dict]:
    """Return (new_cfg, new_sd) for a variant spec (see VARIANTS)."""
    cfg = copy.deepcopy(cfg)
    mc = cfg["model_cfg"]
    out: dict[str, torch.Tensor] = {}
    n_blocks = mc["num_tfmamba"]
    keep = spec.get("keep_blocks")
    if keep is None:
        keep = list(range(n_blocks))
    repeat = int(spec.get("repeat", 1))
    seq = [i for i in keep for _ in range(repeat)]

    # 1. block selection / repetition (rename TSMamba.{i}.* -> TSMamba.{j}.*)
    for k, v in sd.items():
        if k.startswith("TSMamba."):
            parts = k.split(".", 2)
            src = int(parts[1])
            if src not in keep:
                continue
            for j, s in enumerate(seq):
                if s == src:
                    out[f"TSMamba.{j}.{parts[2]}"] = v.clone()
        else:
            out[k] = v.clone()
    mc["num_tfmamba"] = len(seq)

    # 2. hid (d_model) width
    hid_new = spec.get("hid")
    if hid_new is not None:
        hid = mc["hid_feature"]
        if hid_new > hid or hid_new % 2:
            raise ValueError(f"hid must be even and <= {hid}, got {hid_new}")
        # encoder
        p = "dense_encoder.dense_conv_1."
        out[p + "0.weight"] = out[p + "0.weight"][:hid_new]
        out[p + "0.bias"] = out[p + "0.bias"][:hid_new]
        out[p + "1.weight"] = out[p + "1.weight"][:hid_new]
        out[p + "1.bias"] = out[p + "1.bias"][:hid_new]
        out[p + "2.weight"] = out[p + "2.weight"][:hid_new]
        _slice_dense_block(out, "dense_encoder", hid, hid_new)
        p = "dense_encoder.dense_conv_2."
        out[p + "0.weight"] = out[p + "0.weight"][:hid_new][:, :hid_new]
        out[p + "0.bias"] = out[p + "0.bias"][:hid_new]
        out[p + "1.weight"] = out[p + "1.weight"][:hid_new]
        out[p + "1.bias"] = out[p + "1.bias"][:hid_new]
        out[p + "2.weight"] = out[p + "2.weight"][:hid_new]
        # TFMamba blocks
        new_dt_rank = (hid_new + 15) // 16
        eff_d_inner = spec.get("d_inner") or mc["expand"] * hid_new
        for j in range(len(seq)):
            for branch in ("time_mamba", "freq_mamba"):
                p = f"TSMamba.{j}.{branch}."
                for attr in ("forward_blocks", "backward_blocks"):
                    q = p + attr + "."
                    out[q + "in_proj.weight"] = out[q + "in_proj.weight"][:, :hid_new]
                    out[q + "out_proj.weight"] = out[q + "out_proj.weight"][:hid_new]
                    _slice_pure_mamba(out, q, eff_d_inner, None, dt_rank=new_dt_rank)
                w = out[p + "output_proj.weight"]  # [hid, 2*hid]
                out[p + "output_proj.weight"] = torch.cat(
                    [w[:hid_new, :hid_new], w[:hid_new, hid:hid + hid_new]], dim=1)
                out[p + "output_proj.bias"] = out[p + "output_proj.bias"][:hid_new]
                out[p + "norm.weight"] = out[p + "norm.weight"][:hid_new]
                out[p + "norm.bias"] = out[p + "norm.bias"][:hid_new]
        mc["expand"] = eff_d_inner // hid_new
        # decoders
        for dec in ("mask_decoder", "phase_decoder"):
            _slice_dense_block(out, dec, hid, hid_new)
            _slice_sp_conv(out, dec + ".up_conv1", hid, hid_new, 2)
            _slice_sp_conv(out, dec + ".up_conv2", hid, hid_new, 4)
        out["mask_decoder.final_conv.weight"] = out["mask_decoder.final_conv.weight"][:, :hid_new]
        out["phase_decoder.phase_conv_r.weight"] = out["phase_decoder.phase_conv_r.weight"][:, :hid_new]
        out["phase_decoder.phase_conv_i.weight"] = out["phase_decoder.phase_conv_i.weight"][:, :hid_new]
        mc["hid_feature"] = hid_new

    # 3. d_inner (expand) and d_state
    d_inner = spec.get("d_inner")
    d_state = spec.get("d_state")
    if d_inner is not None:
        hid = mc["hid_feature"]
        if d_inner % hid:
            raise ValueError(f"d_inner {d_inner} must be a multiple of hid {hid}")
        mc["expand"] = d_inner // hid
    if d_state is not None:
        mc["d_state"] = d_state
    if d_inner is not None or d_state is not None:
        for j in range(len(seq)):
            for branch in ("time_mamba", "freq_mamba"):
                for attr in ("forward_blocks", "backward_blocks"):
                    _slice_pure_mamba(out, f"TSMamba.{j}.{branch}.{attr}.", d_inner, d_state)

    return cfg, {k: v.contiguous() for k, v in out.items()}


def build_model(cfg: dict, sd: dict, device: str = "cpu", scan_mode: str = "loop"):
    from reuse_core.pytorch_model import SEMamba
    model = SEMamba(cfg, scan_mode=scan_mode)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def param_count(sd: dict) -> int:
    return sum(v.numel() for v in sd.values())


def scan_work(cfg: dict) -> dict:
    """Relative scan/matmul work of a config vs production (30 blocks, 256x16)."""
    mc = cfg["model_cfg"]
    n = mc["num_tfmamba"]
    hid = mc["hid_feature"]
    d_inner = int(mc["expand"] * hid)
    d_state = mc["d_state"]
    base = 30 * 256 * 16
    return {
        "blocks": n,
        "hid": hid,
        "d_inner": d_inner,
        "d_state": d_state,
        "scan_state_ratio": round(n * d_inner * d_state / base, 4),
        "proj_ratio": round(n * (hid * d_inner * 4 + d_inner * (4 + 2 * d_state) + d_inner * hid) /
                            (30 * (64 * 256 * 4 + 256 * 36 + 256 * 64)), 4),
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / ".cache/reuse/weights"))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    from safetensors.torch import load_file
    wd = Path(a.weights)
    cfg = load_config(wd / "config.json")
    sd = load_file(str(wd / "model.safetensors"))
    for name in a.variants:
        ncfg, nsd = prune_state_dict(sd, cfg, VARIANTS[name])
        print(f"{name:<28} params {param_count(nsd):>9,}  {scan_work(ncfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

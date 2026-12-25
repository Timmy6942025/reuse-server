"""Test meta-device Mamba construction + memmap flush cost in the container."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

import modal_app  # noqa: E402
from modal_app import app, image, kernels  # noqa: E402

probe_image = (
    image
    .add_local_file(ROOT / "modal_app.py", remote_path="/root/modal_app.py")
    .add_local_file(Path(__file__).resolve(), remote_path="/root/probe_meta.py")
)


@app.function(image=probe_image, gpu="L40S", timeout=600, volumes={"/kernel": kernels}, cpu=2.0)
def probe_meta() -> str:
    import inspect
    import numpy as np
    import torch
    from mamba_ssm import Mamba
    from mamba_ssm.modules import mamba_simple

    src = inspect.getsource(mamba_simple.Mamba.__init__)
    from server_cuda import CudaEnhancer

    # normal path
    t0 = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t_normal = time.time() - t0
    enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(48000 * 2) * 0.1).astype(np.float32)
    out_normal = enh(wav, 48000)

    # meta path: build Mamba blocks on meta, load state dict with assign=True
    import json as _json
    from reuse_core.pytorch_model import SEMamba
    from safetensors.torch import load_file
    from server_cuda import _load_patched_scan, _load_fused_ln, _load_fused_conv
    t0 = time.time()
    cfg = _json.load(open("/root/weights/config.json"))
    model = SEMamba(cfg)
    t_build = time.time() - t0
    t0 = time.time()
    with torch.device("meta"):
        for blk in model.TSMamba:
            for mb in (blk.time_mamba, blk.freq_mamba):
                for attr in ("forward_blocks", "backward_blocks"):
                    old = getattr(mb, attr)
                    new = Mamba(d_model=old.d_model, d_state=old.d_state,
                                d_conv=old.d_conv, expand=old.d_inner // old.d_model)
                    setattr(mb, attr, new)
    t_blocks = time.time() - t0
    t0 = time.time()
    sd = load_file("/root/weights/model.safetensors")
    res = model.load_state_dict(sd, strict=True, assign=True)
    t_load = time.time() - t0
    t0 = time.time()
    model = model.to(torch.device("cuda")).eval()
    t_cuda = time.time() - t0
    t0 = time.time()
    patched = _load_patched_scan(torch.device("cuda"))
    fln = _load_fused_ln(torch.device("cuda"))
    fconv = _load_fused_conv(torch.device("cuda"))
    t_kernels = time.time() - t0
    for mod in (model.dense_encoder, model.mask_decoder, model.phase_decoder):
        mod.set_fused(fconv)
        mod.to(memory_format=torch.channels_last)
    for blk in model.TSMamba:
        blk.pad_mode = 3
    enh2 = CudaEnhancer.__new__(CudaEnhancer)
    enh2.amp = "bf16"
    enh2.use_compile = False
    enh2._compiled_fwd = None
    enh2.use_graphs = False
    enh2._graph_cache = {}
    enh2._requested_pad_mode = 3
    enh2.use_fused = True
    enh2.patched_scan = patched
    enh2.pad_mode = 3
    enh2.model = model
    enh2.device = torch.device("cuda")
    enh2.fused_ln = fln
    enh2.fused_conv = fconv
    enh2.n_chunks = 0
    enh2.seconds_done = 0.0
    enh2(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    out_meta = enh2(wav, 48000)
    max_abs = float(np.abs(out_normal - out_meta).max())
    si = float(10 * np.log10(np.sum(out_normal.astype(np.float64) ** 2) /
                             max(np.sum((out_normal.astype(np.float64) - out_meta.astype(np.float64)) ** 2), 1e-30)))

    # memmap flush cost
    import os
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.raw")
    t0 = time.time()
    mm = np.memmap(p, dtype=np.float32, mode="w+", shape=600 * 48000)
    t_create = time.time() - t0
    t0 = time.time()
    mm[:] = 0
    t_zero = time.time() - t0
    t0 = time.time()
    mm[:] = 1.0
    t_fill = time.time() - t0
    t0 = time.time()
    mm.flush()
    t_flush = time.time() - t0
    del mm
    return json.dumps({
        "mamba_init_src": src[:1800],
        "normal_init_s": round(t_normal, 3),
        "meta": {"build": round(t_build, 3), "blocks": round(t_blocks, 3),
                 "load": round(t_load, 3), "cuda": round(t_cuda, 3),
                 "kernels": round(t_kernels, 3)},
        "max_abs_diff": max_abs, "si_sdr": si,
        "memmap": {"create": round(t_create, 4), "zero": round(t_zero, 4),
                   "fill": round(t_fill, 4), "flush": round(t_flush, 4)},
    }, indent=1)


def main():
    with app.run():
        print(probe_meta.remote())


if __name__ == "__main__":
    main()

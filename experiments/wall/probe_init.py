"""Container-side breakdown of CudaEnhancer init + lazy-import candidates."""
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
    .add_local_file(Path(__file__).resolve(), remote_path="/root/probe_init.py")
)


@app.function(image=probe_image, gpu="L40S", timeout=600, volumes={"/kernel": kernels}, cpu=2.0)
def probe_init() -> str:
    import subprocess
    import sys as _sys

    def fresh(code):
        r = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[-1] if r.returncode == 0 else "ERR " + r.stderr[-300:]

    fresh_imports = {
        "mamba_ssm": fresh("import time; t=time.time(); import mamba_ssm; print(round(time.time()-t,3)); import sys; print(len([m for m in sys.modules if m.startswith('transformers')]))"),
        "mamba_simple": fresh("import time; t=time.time(); from mamba_ssm.modules.mamba_simple import Mamba; print(round(time.time()-t,3)); import sys; print(len([m for m in sys.modules if m.startswith('transformers')]))"),
        "ssi": fresh("import time; t=time.time(); import mamba_ssm.ops.selective_scan_interface as ssi; print(round(time.time()-t,3))"),
        "safetensors": fresh("import time; t=time.time(); from safetensors.torch import load_file; print(round(time.time()-t,3))"),
        "torch": fresh("import time; t=time.time(); import torch; print(round(time.time()-t,3))"),
        "server_cuda": fresh("import time; t=time.time(); import server_cuda; print(round(time.time()-t,3))"),
        "modal_app": fresh("import time; t=time.time(); import modal_app; print(round(time.time()-t,3))"),
    }

    # detailed in-process init
    import torch
    t = {}
    t0 = time.time()
    from mamba_ssm import Mamba
    t["mamba_ssm_import"] = round(time.time() - t0, 3)
    t0 = time.time()
    from server_cuda import (CudaEnhancer, _load_patched_scan, _load_fused_ln,
                             _load_fused_conv)
    t["server_cuda_import"] = round(time.time() - t0, 3)
    t0 = time.time()
    from reuse_core.pytorch_model import SEMamba
    t["pytorch_model_import"] = round(time.time() - t0, 3)
    t0 = time.time()
    import json as _json
    cfg = _json.load(open("/root/weights/config.json"))
    model = SEMamba(cfg)
    t["semamba_build"] = round(time.time() - t0, 3)
    t0 = time.time()
    for blk in model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            for attr in ("forward_blocks", "backward_blocks"):
                old = getattr(mb, attr)
                new = Mamba(d_model=old.d_model, d_state=old.d_state,
                            d_conv=old.d_conv, expand=old.d_inner // old.d_model)
                setattr(mb, attr, new)
    t["mamba_blocks"] = round(time.time() - t0, 3)
    t0 = time.time()
    from safetensors.torch import load_file
    t["safetensors_import"] = round(time.time() - t0, 3)
    t0 = time.time()
    sd = load_file("/root/weights/model.safetensors")
    t["load_file"] = round(time.time() - t0, 3)
    t0 = time.time()
    model.load_state_dict(sd, strict=True)
    t["load_state_dict"] = round(time.time() - t0, 3)
    t0 = time.time()
    model = model.to(torch.device("cuda")).eval()
    t["to_cuda"] = round(time.time() - t0, 3)
    t0 = time.time()
    patched = _load_patched_scan(torch.device("cuda"))
    t["patched_scan"] = round(time.time() - t0, 3)
    t0 = time.time()
    fln = _load_fused_ln(torch.device("cuda"))
    t["fused_ln"] = round(time.time() - t0, 3)
    t0 = time.time()
    fconv = _load_fused_conv(torch.device("cuda"))
    t["fused_conv"] = round(time.time() - t0, 3)
    t0 = time.time()
    for mod in (model.dense_encoder, model.mask_decoder, model.phase_decoder):
        mod.to(memory_format=torch.channels_last)
    t["channels_last"] = round(time.time() - t0, 3)
    t0 = time.time()
    import numpy as np
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t["full_init"] = round(time.time() - t0, 3)
    t0 = time.time()
    enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    t["warmup"] = round(time.time() - t0, 3)
    return json.dumps({"fresh": fresh_imports, "steps": t,
                       "patched": patched, "fln": fln is not None, "fconv": fconv is not None}, indent=1)


def main():
    with app.run():
        print(probe_init.remote())


if __name__ == "__main__":
    main()

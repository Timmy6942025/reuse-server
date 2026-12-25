"""Probe: container startup breakdown (imports, model load, warmup length)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_IN_CONTAINER = Path("/root/pipeline.py").exists()
if _IN_CONTAINER:
    ROOT = Path("/root")
else:
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

import modal_app  # noqa: E402
from modal_app import app, image, kernels  # noqa: E402

probe_image = image if _IN_CONTAINER else image.add_local_file(
    ROOT / "modal_app.py", remote_path="/root/modal_app.py")


@app.function(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels})
def startup_phases():
    import numpy as np

    t = {}
    t["entry"] = time.time()
    import torch  # noqa: F401
    t["torch"] = time.time()
    from server_cuda import CudaEnhancer
    t["server_cuda"] = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t["load"] = time.time()
    for label, n in (("warm_0.25s", 12000), ("warm_0.5s", 24000),
                     ("warm_1s", 48000), ("warm_30s", 48000 * 30)):
        t0 = time.time()
        enh(np.zeros(n, np.float32), 48000)
        t[label] = time.time() - t0
    return t


@app.function(image=probe_image, gpu="L40S", timeout=900, volumes={"/kernel": kernels})
def load_breakdown():
    import json as _json

    t = {}
    t["entry"] = time.time()
    import torch
    t["torch"] = time.time()
    from mamba_ssm import Mamba  # noqa: F401
    t["mamba_ssm"] = time.time()
    from reuse_core.pytorch_model import SEMamba
    t["pytorch_model"] = time.time()
    cfg = _json.load(open("/root/weights/config.json"))
    model = SEMamba(cfg)
    t["build"] = time.time()
    from safetensors.torch import load_file
    sd = load_file("/root/weights/model.safetensors")
    t["load_file"] = time.time()
    model.load_state_dict(sd, strict=True)
    t["load_state_dict"] = time.time()
    model = model.to(torch.device("cuda")).eval()
    t["to_cuda"] = time.time()
    from server_cuda import _load_patched_scan, _load_fused_ln, _load_fused_conv
    _load_patched_scan(torch.device("cuda"))
    t["patched_scan"] = time.time()
    _load_fused_ln(torch.device("cuda"))
    t["fused_ln"] = time.time()
    _load_fused_conv(torch.device("cuda"))
    t["fused_conv"] = time.time()
    return t


def main():
    with app.run():
        res = startup_phases.remote()
        res2 = load_breakdown.remote()
    print(json.dumps({"startup": res, "load": res2}, indent=1), flush=True)


if __name__ == "__main__":
    main()

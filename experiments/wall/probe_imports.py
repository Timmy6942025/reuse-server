"""Container-side import + model-load breakdown on the production image."""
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
    .add_local_file(Path(__file__).resolve(), remote_path="/root/probe_imports.py")
)


@app.function(image=probe_image, gpu="L40S", timeout=600, volumes={"/kernel": kernels}, cpu=2.0)
def probe_imports() -> str:
    import subprocess
    import sys as _sys

    def timed_import(stmt):
        code = f"import time; t=time.time(); {stmt}; print(round(time.time()-t,3))"
        r = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True)
        return float(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else f"ERR {r.stderr[-200:]}"

    imports = {}
    for label, stmt in [
        ("torch", "import torch"),
        ("numpy", "import numpy"),
        ("modal", "import modal"),
        ("pipeline", "import pipeline"),
        ("server_cuda", "import server_cuda"),
        ("mamba_ssm", "import mamba_ssm"),
        ("mamba_simple", "from mamba_ssm.modules.mamba_simple import Mamba"),
        ("causal_conv1d", "import causal_conv1d"),
        ("safetensors", "from safetensors.torch import load_file"),
        ("pytorch_model", "from reuse_core.pytorch_model import SEMamba"),
        ("fused_scan", "import reuse_core.fused_scan"),
        ("modal_app", "import modal_app"),
    ]:
        imports[label] = timed_import(stmt)

    # mamba_ssm __init__ source
    src = ""
    try:
        import importlib.util
        spec = importlib.util.find_spec("mamba_ssm")
        if spec and spec.origin:
            src = Path(spec.origin).read_text()[:2000]
    except Exception as e:
        src = f"ERR {e}"

    # detailed CudaEnhancer init steps
    t = {}
    t0 = time.time()
    import torch
    t["torch"] = time.time() - t0
    t0 = time.time()
    from mamba_ssm import Mamba
    t["mamba_ssm_import"] = time.time() - t0
    t0 = time.time()
    from server_cuda import CudaEnhancer
    t["server_cuda_import"] = time.time() - t0
    t0 = time.time()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t["enhancer_init"] = time.time() - t0
    t0 = time.time()
    import numpy as np
    enh(np.zeros(48000, np.float32), 48000)
    torch.cuda.synchronize()
    t["warmup"] = time.time() - t0
    return json.dumps({"imports": imports, "mamba_init_src": src, "steps": t}, indent=1)


def main():
    with app.run():
        print(probe_imports.remote())


if __name__ == "__main__":
    main()

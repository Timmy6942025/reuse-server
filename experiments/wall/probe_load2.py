"""Cold-start load probes: mamba_ssm/transformers import, CUDA-init overlap."""
from __future__ import annotations

import json
import sys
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
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(ROOT / "reuse_core/chunking.py", remote_path="/root/reuse_core/chunking.py")
    .add_local_file(Path(__file__).resolve(), remote_path="/root/probe_load2.py")
)


@app.function(image=probe_image, gpu="L40S", timeout=600, volumes={"/kernel": kernels}, cpu=2.0)
def probe() -> str:
    import subprocess
    import sys as _sys

    def fresh(code):
        r = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[-1] if r.returncode == 0 else "ERR " + r.stderr[-500:]

    out = {}
    out["torch_then_mamba"] = fresh(
        "import time, json; t=time.time(); import torch; t1=time.time(); import mamba_ssm; t2=time.time(); "
        "import sys; print(json.dumps({'torch': round(t1-t,3), 'mamba': round(t2-t1,3), "
        "'transformers_modules': len([m for m in sys.modules if m.startswith('transformers')])}))")
    out["torch_then_stub"] = fresh(
        "import time, json, sys, types, importlib.util; t=time.time(); import torch; t1=time.time(); "
        "spec = importlib.util.find_spec('mamba_ssm'); "
        "pkg = types.ModuleType('mamba_ssm'); pkg.__path__ = [spec.submodule_search_locations[0]]; "
        "sys.modules['mamba_ssm'] = pkg; "
        "from mamba_ssm.modules.mamba_simple import Mamba; t2=time.time(); "
        "print(json.dumps({'torch': round(t1-t,3), 'mamba': round(t2-t1,3), "
        "'transformers_modules': len([m for m in sys.modules if m.startswith('transformers')])}))")
    out["stub_works"] = fresh(
        "import sys, types, importlib.util; "
        "spec = importlib.util.find_spec('mamba_ssm'); "
        "pkg = types.ModuleType('mamba_ssm'); pkg.__path__ = [spec.submodule_search_locations[0]]; "
        "sys.modules['mamba_ssm'] = pkg; "
        "import torch; from mamba_ssm.modules.mamba_simple import Mamba; "
        "m = Mamba(d_model=8, d_state=4, d_conv=4, expand=2, device='meta'); "
        "import server_cuda; "
        "print('ok', type(m).__name__, hasattr(m, 'in_proj'))")
    seq = (
        "import time, json; t=time.time(); "
        "from server_cuda import CudaEnhancer; t1=time.time(); "
        "e=CudaEnhancer(weights_dir='/root/weights', amp='bf16', pad_mode=3); t2=time.time(); "
        "import numpy as np, torch; e(np.zeros(48000, np.float32), 48000); torch.cuda.synchronize(); t3=time.time(); "
        "print(json.dumps({'import_s': round(t1-t,3), 'init_s': round(t2-t1,3), 'warm_s': round(t3-t2,3), 'total': round(t3-t,3)}))"
    )
    ovl = (
        "import time, json, threading\n"
        "t=time.time()\n"
        "import torch\n"
        "def init_cuda():\n"
        "    try:\n"
        "        torch.zeros(1, device='cuda'); torch.cuda.synchronize()\n"
        "    except Exception as e:\n"
        "        print('cuda init err', e)\n"
        "th = threading.Thread(target=init_cuda); th.start()\n"
        "from server_cuda import CudaEnhancer; t1=time.time()\n"
        "e=CudaEnhancer(weights_dir='/root/weights', amp='bf16', pad_mode=3); t2=time.time()\n"
        "th.join()\n"
        "import numpy as np; e(np.zeros(48000, np.float32), 48000); torch.cuda.synchronize(); t3=time.time()\n"
        "print(json.dumps({'import_s': round(t1-t,3), 'init_s': round(t2-t1,3), 'warm_s': round(t3-t2,3), 'total': round(t3-t,3)}))"
    )
    out["seq"] = [fresh(seq), fresh(seq)]
    out["ovl"] = [fresh(ovl), fresh(ovl)]
    return json.dumps(out, indent=1)


def main():
    with app.run():
        print(probe.remote())


if __name__ == "__main__":
    main()

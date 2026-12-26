"""Repeat-init regression tests for server_cuda._import_mamba (no torch needed).

The first CudaEnhancer leaves a stub `mamba_ssm` package in sys.modules so the
real package __init__ (transformers, ~0.6 s) never runs. A second enhancer in
the same process used to do `from mamba_ssm import Mamba` against that stub,
fail, and silently keep the pure-torch loop.
"""
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_FORBIDDEN = (
    "Lazy: the stub package must never execute the real top-level __init__."
)


def _write_mamba_tree(tmp_path: Path) -> Path:
    pkg = tmp_path / "mamba_ssm"
    (pkg / "modules").mkdir(parents=True)
    (pkg / "ops").mkdir(parents=True)
    (pkg / "__init__.py").write_text(f"raise AssertionError({_FORBIDDEN!r})\n")
    (pkg / "modules" / "__init__.py").write_text("")
    (pkg / "modules" / "mamba_simple.py").write_text(
        "class Mamba:\n"
        "    def __init__(self, **kw):\n"
        "        self.kw = kw\n"
    )
    (pkg / "ops" / "__init__.py").write_text("")
    (pkg / "ops" / "selective_scan_interface.py").write_text(
        "selective_scan_cuda = 'stock'\n"
    )
    return tmp_path


def _load_server_cuda(monkeypatch, tmp_path):
    """Import server_cuda against stub torch while mamba_ssm comes from tmp_path."""
    torch = types.ModuleType("torch")

    class Dev:
        def __init__(self, s):
            self.type = str(s).split(":")[0]
            self.s = str(s)

        def __repr__(self):
            return f"device({self.s})"

    torch.device = Dev
    torch.inference_mode = lambda: (lambda fn: fn)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda d=None: (8, 9),
        get_device_name=lambda d=None: "NVIDIA L40S",
        synchronize=lambda: None,
    )
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False))
    torch.autocast = lambda *a, **k: None
    torch.float32 = "float32"
    torch.bfloat16 = "bfloat16"
    torch.float16 = "float16"
    torch.channels_last = "channels_last"

    class Block:
        def __init__(self, pad_mode=0):
            self.pad_mode = pad_mode
            self.d_model = 8
            self.d_state = 4
            self.d_conv = 4
            self.d_inner = 16
            self.fused = None

        def set_fused(self, fused):
            self.fused = fused

        def to(self, *a, **k):
            return self

    class MambaBlock:
        def __init__(self):
            self.forward_blocks = Block()
            self.backward_blocks = Block()

    class TSMambaBlock:
        def __init__(self):
            self.time_mamba = MambaBlock()
            self.freq_mamba = MambaBlock()

    class SEMamba:
        def __init__(self, cfg):
            self.TSMamba = [TSMambaBlock(), TSMambaBlock()]
            self.dense_encoder = Block()
            self.mask_decoder = Block()
            self.phase_decoder = Block()

        def load_state_dict(self, sd, strict=True, assign=False):
            self.sd = sd
            self.assign = assign

        def to(self, *a, **k):
            return self

        def eval(self):
            return self

    pm = types.ModuleType("reuse_core.pytorch_model")
    pm.SEMamba = SEMamba
    stft = types.ModuleType("reuse_core.stft")
    stft.mag_phase_istft = stft.mag_phase_stft = None
    st = types.ModuleType("safetensors")
    stt = types.ModuleType("safetensors.torch")
    stt.load_file = lambda p: {}
    st.torch = stt

    for name, mod in {
        "torch": torch,
        "reuse_core.pytorch_model": pm,
        "reuse_core.stft": stft,
        "safetensors": st,
        "safetensors.torch": stt,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    # Make the on-disk fake mamba_ssm package importable with no pyc caching.
    monkeypatch.syspath_prepend(str(_write_mamba_tree(tmp_path)))
    monkeypatch.delitem(sys.modules, "mamba_ssm", raising=False)
    for name in list(sys.modules):
        if name.startswith("mamba_ssm."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    spec = importlib.util.spec_from_file_location(
        "server_cuda_under_test", ROOT / "server_cuda.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_import_mamba_works_twice_in_one_process(tmp_path, monkeypatch):
    mod = _load_server_cuda(monkeypatch, tmp_path)
    first = mod._import_mamba()
    second = mod._import_mamba()
    assert first is second
    assert first.__module__ == "mamba_ssm.modules.mamba_simple"
    assert sys.modules["mamba_ssm"].__reuse_stub__ is True


def test_second_enhancer_still_uses_fused_mamba(tmp_path, monkeypatch, capsys):
    mod = _load_server_cuda(monkeypatch, tmp_path)
    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "config.json").write_text("{}")
    (wd / "model.safetensors").write_bytes(b"")
    monkeypatch.setenv("REUSE_SCAN_SO", str(tmp_path / "missing.so"))

    first = mod.CudaEnhancer(weights_dir=str(wd), amp="bf16", device="cpu")
    second = mod.CudaEnhancer(weights_dir=str(wd), amp="bf16", device="cpu")
    assert first.use_fused is True
    assert second.use_fused is True
    mamba_cls = sys.modules["mamba_ssm.modules.mamba_simple"].Mamba
    assert isinstance(second.model.TSMamba[0].time_mamba.forward_blocks, mamba_cls)
    out = capsys.readouterr().out
    assert "pure-torch" not in out

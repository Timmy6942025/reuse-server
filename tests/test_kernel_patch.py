"""Tests for the patched selective-scan loader in server_cuda (no torch needed)."""
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_server_cuda(monkeypatch, capability=(8, 9), cuda_available=True):
    """Import server_cuda against stub torch/mamba_ssm modules."""
    torch = types.ModuleType("torch")
    torch.inference_mode = lambda: (lambda fn: fn)
    torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_capability=lambda d=None: capability,
        get_device_name=lambda d=None: "NVIDIA L40S",
    )
    pm = types.ModuleType("reuse_core.pytorch_model")
    pm.SEMamba = object
    stft = types.ModuleType("reuse_core.stft")
    stft.mag_phase_istft = stft.mag_phase_stft = None
    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = types.SimpleNamespace(name="stock")
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    for name, mod in {
        "torch": torch,
        "reuse_core.pytorch_model": pm,
        "reuse_core.stft": stft,
        "mamba_ssm": mamba,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": ssi,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("server_cuda_under_test", ROOT / "server_cuda.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, ssi, torch


def test_missing_extension_keeps_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setenv("REUSE_SCAN_SO", str(tmp_path / "nope.so"))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock


def test_unloadable_extension_keeps_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    bad = tmp_path / "bad.so"
    bad.write_bytes(b"not an extension")
    monkeypatch.setenv("REUSE_SCAN_SO", str(bad))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock


def test_valid_extension_swaps_the_interface(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    ext = tmp_path / "selective_scan_cuda_patched.py"
    ext.write_text("def fwd(*args):\n    return 'patched'\n")
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    assert ssi.selective_scan_cuda.fwd() == "patched"


def test_non_sm89_gpu_keeps_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch, capability=(9, 0))
    ext = tmp_path / "selective_scan_cuda_patched.py"
    ext.write_text("def fwd(*args):\n    return 'patched'\n")
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock


def test_cpu_device_does_not_load(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    ext = tmp_path / "selective_scan_cuda_patched.py"
    ext.write_text("def fwd(*args):\n    return 'patched'\n")
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cpu")) is False
    assert ssi.selective_scan_cuda is stock

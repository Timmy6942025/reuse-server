"""Tests for the patched selective-scan loader and patch script (no torch needed)."""
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "kernel_speedup"))
import patch_mamba  # noqa: E402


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


def _load_enhancer_env(monkeypatch, capability=(8, 9), cuda_available=True, mamba_ok=True):
    """Import server_cuda with enough stubs to construct CudaEnhancer."""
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
        is_available=lambda: cuda_available,
        get_device_capability=lambda d=None: capability,
        get_device_name=lambda d=None: "NVIDIA L40S" if capability == (8, 9) else "NVIDIA H100",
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

        def load_state_dict(self, sd, strict=True):
            self.sd = sd

        def to(self, *a, **k):
            return self

        def eval(self):
            return self

    pm = types.ModuleType("reuse_core.pytorch_model")
    pm.SEMamba = SEMamba
    stft = types.ModuleType("reuse_core.stft")
    stft.mag_phase_istft = stft.mag_phase_stft = None

    class Mamba:
        def __init__(self, **kw):
            self.kw = kw

    mamba = types.ModuleType("mamba_ssm")
    if mamba_ok:
        mamba.Mamba = Mamba
    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = types.SimpleNamespace(name="stock")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    st = types.ModuleType("safetensors")
    stt = types.ModuleType("safetensors.torch")
    stt.load_file = lambda p: {}
    st.torch = stt
    for name, mod in {
        "torch": torch,
        "reuse_core.pytorch_model": pm,
        "reuse_core.stft": stft,
        "mamba_ssm": mamba,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": ssi,
        "safetensors": st,
        "safetensors.torch": stt,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("server_cuda_under_test", ROOT / "server_cuda.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, ssi, torch


def _write_ext(tmp_path: Path, name: str = "selective_scan_cuda_patched.py") -> Path:
    ext = tmp_path / name
    ext.write_text("name = 'patched'\ndef fwd(*args):\n    return 'patched'\n")
    return ext


def _make_mamba_tree(tmp_path: Path, n_chunks_lines: int = 2) -> Path:
    """Minimal mamba_ssm source tree containing every patch anchor."""
    cs = tmp_path / "csrc" / "selective_scan"
    cs.mkdir(parents=True)
    fwd = (
        '#include "static_switch.h"\n'
        "                    smem_running_prefix[state_idx] = prefix_op.running_prefix;\n"
        "    const int group_id = dim_id / (params.dim_ngroups_ratio);\n"
        "    const int batch_id = blockIdx.x;\n"
        "    const int dim_id = blockIdx.y;\n"
        "                    dim3 grid(params.batch, params.dim / kNRows);\n"
        "    static constexpr int kMinBlocks = kNThreads < 128 ? 5 : 3;\n"
        "template<int kNThreads, int kNItems, typename input_t, typename weight_t>\n"
        "void selective_scan_fwd_launch(SSMParamsBase &params, cudaStream_t stream) {\n"
        "    // Only kNRows == 1 is tested for now, which ofc doesn't differ from previously when we had each block\n"
        "    // processing 1 row.\n"
        "    constexpr int kNRows = 1;\n"
        + patch_mamba.FWD_DISPATCH_STOCK
        + "\n"
    )
    (cs / "selective_scan_fwd_kernel.cuh").write_text(fwd)
    bwd = (
        "template<typename input_t, typename weight_t>\n"
        "void selective_scan_bwd_cuda(SSMParamsBwd &params, cudaStream_t stream) {\n"
        + patch_mamba.BWD_DISPATCH_STOCK
        + "\n    #endif\n}\n"
    )
    (cs / "selective_scan_bwd_kernel.cuh").write_text(bwd)
    cpp = (
        "std::vector<at::Tensor> selective_scan_fwd() {\n"
        + patch_mamba.N_CHUNKS_STOCK + "\n"
        "}\n"
        "std::vector<at::Tensor> selective_scan_bwd() {\n"
        + patch_mamba.N_CHUNKS_STOCK + "\n"
        "}\n"
    )
    if n_chunks_lines == 1:
        cpp = cpp.replace(patch_mamba.N_CHUNKS_STOCK, "", 1)
    (cs / "selective_scan.cpp").write_text(cpp)
    return tmp_path


# ---------------------------------------------------------------- loader tests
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
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    assert ssi.selective_scan_cuda.fwd() == "patched"


def test_non_sm89_gpu_keeps_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch, capability=(9, 0))
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock


def test_cpu_device_does_not_load(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    stock = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cpu")) is False
    assert ssi.selective_scan_cuda is stock


def test_fallback_after_patched_load_restores_stock(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    stock = ssi.selective_scan_cuda
    ext = _write_ext(tmp_path)
    bad = tmp_path / "bad.so"
    bad.write_bytes(b"not an extension")

    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    assert ssi.selective_scan_cuda is not stock

    monkeypatch.setenv("REUSE_SCAN_SO", str(tmp_path / "nope.so"))
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock

    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    monkeypatch.setenv("REUSE_SCAN_SO", str(bad))
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock

    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    torch.cuda.get_device_capability = lambda d=None: (9, 0)
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock
    torch.cuda.get_device_capability = lambda d=None: (8, 9)

    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    assert mod._load_patched_scan(torch.device("cpu")) is False
    assert ssi.selective_scan_cuda is stock


def test_second_valid_load_keeps_original_stock(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    stock = ssi.selective_scan_cuda
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    assert mod._load_patched_scan(torch.device("cuda")) is True
    first = ssi.selective_scan_cuda
    assert mod._load_patched_scan(torch.device("cuda")) is True
    assert ssi.selective_scan_cuda is not first
    monkeypatch.setenv("REUSE_SCAN_SO", str(tmp_path / "nope.so"))
    assert mod._load_patched_scan(torch.device("cuda")) is False
    assert ssi.selective_scan_cuda is stock


# ------------------------------------------------------------- enhancer tests
def test_enhancer_to_cuda_sets_pad_mode(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cpu")
    assert enh.patched_scan is False
    assert enh.pad_mode == 1
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [1, 1]
    enh.to("cuda")
    assert enh.patched_scan is True
    assert enh.pad_mode == 3
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [3, 3]


def test_enhancer_without_mamba_downgrades_pad_mode(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch, mamba_ok=False)
    (tmp_path / "config.json").write_text("{}")
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert enh.use_fused is False
    assert enh.patched_scan is False
    assert enh.pad_mode == 1
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [1, 1]


def test_enhancer_fallback_restores_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    stock = ssi.selective_scan_cuda
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    first = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert first.patched_scan is True
    assert ssi.selective_scan_cuda is not stock
    monkeypatch.setenv("REUSE_SCAN_SO", str(tmp_path / "nope.so"))
    second = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert second.patched_scan is False
    assert second.pad_mode == 1
    assert ssi.selective_scan_cuda is stock


# ---------------------------------------------------------- patch script tests
def test_warp_patch_updates_fwd_and_bwd_chunks(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["ship"])
    cs = tree / "csrc" / "selective_scan"
    cpp = (cs / "selective_scan.cpp").read_text()
    formula = patch_mamba._warp_chunk_formula(4, 16, 4, 16)
    assert patch_mamba.N_CHUNKS_STOCK not in cpp
    assert cpp.count(formula) == 2
    assert "dim % 4 == 0" in formula and "(seqlen + 512 - 1) / 512" in formula
    assert "(seqlen + 2048 - 1) / 2048" in formula

    fwd = (cs / "selective_scan_fwd_kernel.cuh").read_text()
    assert "selective_scan_fwd_warp_launch<4, 16, input_t, weight_t>" in fwd
    assert "selective_scan_fwd_warp.cuh" in fwd

    bwd = (cs / "selective_scan_bwd_kernel.cuh").read_text()
    assert bwd.count("if (params.dim % 4 == 0)") == 2
    # >1024: warp chunk 512 when dim % 4 == 0, stock 2048 chunk otherwise
    assert "selective_scan_bwd_launch<32, 16, input_t, weight_t>" in bwd
    assert "selective_scan_bwd_launch<128, 16, input_t, weight_t>" in bwd


def test_warp_patch_w4i8_chunks_match_dispatch(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["w4i8"])
    cs = tree / "csrc" / "selective_scan"
    cpp = (cs / "selective_scan.cpp").read_text()
    formula = patch_mamba._warp_chunk_formula(4, 8, 4, 8)
    assert cpp.count(formula) == 2
    assert "(seqlen + 256 - 1) / 256" in formula
    bwd = (cs / "selective_scan_bwd_kernel.cuh").read_text()
    # <=512 and >1024 both use the 256-slot chunk when dim % 4 == 0
    assert bwd.count("selective_scan_bwd_launch<32, 8, input_t, weight_t>") == 3
    assert "selective_scan_bwd_launch<128, 16, input_t, weight_t>" in bwd


def test_warp_patch_requires_both_n_chunks_anchors(tmp_path):
    tree = _make_mamba_tree(tmp_path, n_chunks_lines=1)
    try:
        patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["ship"])
    except SystemExit as e:
        assert "patch anchor not found" in str(e)
    else:
        raise AssertionError("expected SystemExit when the backward n_chunks anchor is missing")


def test_non_warp_time_chunk_patches_bwd(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["kn4b"])
    cs = tree / "csrc" / "selective_scan"
    cpp = (cs / "selective_scan.cpp").read_text()
    line = "    const int n_chunks = seqlen <= 1024 ? 1 : (seqlen + 1024 - 1) / 1024;"
    assert cpp.count(line) == 2
    bwd = (cs / "selective_scan_bwd_kernel.cuh").read_text()
    assert bwd.count("selective_scan_bwd_launch<64, 16, input_t, weight_t>") == 2


def _fake_fused_ln_module():
    mod = types.ModuleType("reuse_core.fused_ln")

    class CudaFusedLN:
        def __init__(self, ext):
            self.ext = ext

    mod.CudaFusedLN = CudaFusedLN
    return mod


def test_missing_fused_ln_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setenv("REUSE_FUSED_LN_SO", str(tmp_path / "nope.so"))
    assert mod._load_fused_ln(torch.device("cuda")) is None


def test_unloadable_fused_ln_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    bad = tmp_path / "bad.so"
    bad.write_bytes(b"not an extension")
    monkeypatch.setenv("REUSE_FUSED_LN_SO", str(bad))
    assert mod._load_fused_ln(torch.device("cuda")) is None


def test_valid_fused_ln_loads_wrapper(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setitem(sys.modules, "reuse_core.fused_ln", _fake_fused_ln_module())
    ext = tmp_path / "reuse_fused_ln.py"
    ext.write_text("def norm_residual(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_LN_SO", str(ext))
    wrapper = mod._load_fused_ln(torch.device("cuda"))
    assert wrapper is not None
    assert wrapper.ext.norm_residual(1) == (1,)


def test_non_sm89_fused_ln_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch, capability=(9, 0))
    monkeypatch.setitem(sys.modules, "reuse_core.fused_ln", _fake_fused_ln_module())
    ext = tmp_path / "reuse_fused_ln.py"
    ext.write_text("def norm_residual(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_LN_SO", str(ext))
    assert mod._load_fused_ln(torch.device("cuda")) is None


def test_cpu_device_fused_ln_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setitem(sys.modules, "reuse_core.fused_ln", _fake_fused_ln_module())
    ext = tmp_path / "reuse_fused_ln.py"
    ext.write_text("def norm_residual(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_LN_SO", str(ext))
    assert mod._load_fused_ln(torch.device("cpu")) is None

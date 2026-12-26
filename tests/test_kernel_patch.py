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
    cpp = (
        "template<typename input_t, typename weight_t>\n"
        "void selective_scan_fwd_cuda(SSMParamsBase &params, cudaStream_t stream);\n\n"
        "template <typename input_t, typename weight_t>\n"
        "void selective_scan_bwd_cuda(SSMParamsBwd &params, cudaStream_t stream);\n"
        + cpp
        + "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
        "    m.def(\"fwd\", &selective_scan_fwd, \"Selective scan forward\");\n"
        "    m.def(\"bwd\", &selective_scan_bwd, \"Selective scan backward\");\n"
        "}\n"
    )
    (cs / "selective_scan.cpp").write_text(cpp)
    (cs / "selective_scan.h").write_text(
        "struct SSMParamsBase {\n"
        "    void *__restrict__ out_z_ptr;\n"
        "};\n"
    )
    for name in ("bf16", "fp16", "fp32"):
        (cs / f"selective_scan_fwd_{name}.cu").write_text(
            '#include "selective_scan_fwd_kernel.cuh"\n'
        )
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


def test_enhancer_disables_cudnn_benchmark_for_determinism(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    torch.backends.cudnn.benchmark = True
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert torch.backends.cudnn.benchmark is False
    torch.backends.cudnn.benchmark = True
    enh.to("cuda")
    assert torch.backends.cudnn.benchmark is False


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


def test_enhancer_to_revalidates_fused_extensions(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    enh.fused_ln = object()
    enh.fused_conv = object()
    enh.to("cpu")
    assert enh.fused_ln is None and enh.fused_conv is None
    enh.fused_ln = object()
    enh.fused_conv = object()
    torch.cuda.get_device_capability = lambda d=None: (9, 0)
    enh.to("cuda")
    assert enh.fused_ln is None and enh.fused_conv is None
    assert all(blk.fused is None for blk in (enh.model.dense_encoder, enh.model.mask_decoder, enh.model.phase_decoder))


def test_enhancer_to_non_sm89_restores_stock_kernel(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    stock = ssi.selective_scan_cuda
    ext = _write_ext(tmp_path)
    monkeypatch.setenv("REUSE_SCAN_SO", str(ext))
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert enh.patched_scan is True
    assert enh.pad_mode == 3
    assert ssi.selective_scan_cuda is not stock

    enh.to("cpu")
    assert enh.patched_scan is False
    assert enh.pad_mode == 1
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [1, 1]
    assert ssi.selective_scan_cuda is stock

    torch.cuda.get_device_capability = lambda d=None: (9, 0)
    enh.to("cuda")
    assert enh.patched_scan is False
    assert enh.pad_mode == 1
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [1, 1]
    assert ssi.selective_scan_cuda is stock

    torch.cuda.get_device_capability = lambda d=None: (8, 9)
    enh.to("cuda")
    assert enh.patched_scan is True
    assert enh.pad_mode == 3
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [3, 3]
    assert ssi.selective_scan_cuda is not stock

    torch.cuda.get_device_capability = lambda d=None: (9, 0)
    enh.to("cuda")
    assert enh.patched_scan is False
    assert enh.pad_mode == 1
    assert [blk.pad_mode for blk in enh.model.TSMamba] == [1, 1]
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
    assert "selective_scan_fwd_warp_launch<4, 16, false, input_t, weight_t>" in fwd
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


def test_warp_patch_fused_dt_adds_entry_point(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["ship"])
    cs = tree / "csrc" / "selective_scan"
    h = (cs / "selective_scan.h").read_text()
    assert "dt_x_ptr" in h and "dt_w_ptr" in h and "dt_x_rank_stride" in h
    cpp = (cs / "selective_scan.cpp").read_text()
    assert "selective_scan_fwd_dt_cuda" in cpp
    assert "selective_scan_fwd_dt(" in cpp
    assert 'm.def("fwd_dt"' in cpp
    assert cpp.count("PYBIND11_MODULE") == 1
    fwd = (cs / "selective_scan_fwd_kernel.cuh").read_text()
    assert "selective_scan_fwd_dt_cuda" in fwd
    assert "selective_scan_fwd_warp_dt_launch<4, 16, input_t, weight_t>" in fwd
    for name, itype in (("bf16", "at::BFloat16"), ("fp16", "at::Half"), ("fp32", "float")):
        cu = (cs / f"selective_scan_fwd_{name}.cu").read_text()
        assert f"selective_scan_fwd_dt_cuda<{itype}, float>" in cu


def test_warp_patch_dt_dispatch_follows_bucket_config(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    spec = {"kernel": "warp", "rows_freq": 4, "items_freq": 8,
            "rows_time": 4, "items_time": 16, "fused_dt": True}
    patch_mamba.apply_patch(tree, spec)
    cs = tree / "csrc" / "selective_scan"
    fwd = (cs / "selective_scan_fwd_kernel.cuh").read_text()
    dt_body = fwd[fwd.index("selective_scan_fwd_dt_cuda"):]
    assert "selective_scan_fwd_warp_dt_launch<4, 8, input_t, weight_t>" in dt_body
    assert "selective_scan_fwd_warp_dt_launch<4, 16, input_t, weight_t>" in dt_body
    cpp = (cs / "selective_scan.cpp").read_text()
    assert "const int n_chunks = seqlen <= 512 ? (seqlen + 256 - 1) / 256 : (seqlen + 512 - 1) / 512;" in cpp


def test_warp_patch_defines_prepended_to_header(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    spec = {"kernel": "warp", "rows_freq": 4, "items_freq": 16,
            "rows_time": 4, "items_time": 16, "fused_dt": True,
            "defines": {"WARP_SCAN_SPLIT": 2, "WARP_SCAN_STREAM_IO": 1}}
    patch_mamba.apply_patch(tree, spec)
    hdr = (tree / "csrc" / "selective_scan" / "selective_scan_fwd_warp.cuh").read_text()
    assert hdr.startswith("#define WARP_SCAN_SPLIT 2\n#define WARP_SCAN_STREAM_IO 1\n")
    assert "#pragma once" in hdr


def test_warp_patch_ship_keeps_default_kernel_config(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["ship"])
    hdr = (tree / "csrc" / "selective_scan" / "selective_scan_fwd_warp.cuh").read_text()
    assert not hdr.startswith("#define")
    for name in ("s16", "s8", "mem0"):
        assert name in patch_mamba.VARIANTS


def test_warp_patch_without_fused_dt_skips_entry_point(tmp_path):
    tree = _make_mamba_tree(tmp_path)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS["w4i16"])
    cs = tree / "csrc" / "selective_scan"
    assert "dt_x_ptr" not in (cs / "selective_scan.h").read_text()
    assert "fwd_dt" not in (cs / "selective_scan.cpp").read_text()
    assert "selective_scan_fwd_dt_cuda" not in (cs / "selective_scan_fwd_kernel.cuh").read_text()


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


# ------------------------------------------------------- fused dt_proj wrapper
def _load_fused_scan(monkeypatch, grad_enabled=False):
    """Import reuse_core.fused_scan against stub torch/mamba_ssm modules."""
    torch = types.ModuleType("torch")
    torch.is_grad_enabled = lambda: grad_enabled
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    nn = types.ModuleType("torch.nn")
    fn = types.ModuleType("torch.nn.functional")
    nn.functional = fn
    torch.nn = nn
    ms = types.ModuleType("mamba_ssm.modules.mamba_simple")
    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    stock = lambda *a, **k: ("stock", a, k)
    ms.mamba_inner_fn = stock
    ssi.mamba_inner_fn = stock
    mamba = types.ModuleType("mamba_ssm")
    modules = types.ModuleType("mamba_ssm.modules")
    ops = types.ModuleType("mamba_ssm.ops")
    mamba.modules = modules
    mamba.ops = ops
    modules.mamba_simple = ms
    ops.selective_scan_interface = ssi
    for name, mod in {
        "torch": torch,
        "torch.nn": nn,
        "torch.nn.functional": fn,
        "mamba_ssm": mamba,
        "mamba_ssm.modules": modules,
        "mamba_ssm.modules.mamba_simple": ms,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": ssi,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("fused_scan_under_test", ROOT / "reuse_core" / "fused_scan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, ms, ssi, torch, stock


def test_fused_scan_install_and_uninstall(monkeypatch):
    mod, ms, ssi, torch, stock = _load_fused_scan(monkeypatch)
    ext = types.SimpleNamespace(fwd_dt=lambda *a: None)
    assert mod.install_fused_mamba_inner(ext) is True
    assert ms.mamba_inner_fn is not stock
    assert ssi.mamba_inner_fn is ms.mamba_inner_fn
    mod.uninstall_fused_mamba_inner()
    assert ms.mamba_inner_fn is stock
    assert ssi.mamba_inner_fn is stock


def test_fused_scan_requires_fwd_dt(monkeypatch):
    mod, ms, ssi, torch, stock = _load_fused_scan(monkeypatch)
    assert mod.install_fused_mamba_inner(types.SimpleNamespace(fwd=lambda *a: None)) is False
    assert ms.mamba_inner_fn is stock


def test_fused_scan_falls_back_when_grad_enabled(monkeypatch):
    mod, ms, ssi, torch, stock = _load_fused_scan(monkeypatch, grad_enabled=True)
    ext = types.SimpleNamespace(fwd_dt=lambda *a: None)
    assert mod.install_fused_mamba_inner(ext) is True
    out = ms.mamba_inner_fn("xz", "cw", "cb", "xp", "dp", "op", "ob", "A", delta_bias="db")
    assert out[0] == "stock"
    assert out[1][0] == "xz" and out[1][11] == "db"
    out = ms.mamba_inner_fn("xz", "cw", "cb", "xp", "dp", "op", "ob", "A", delta_bias="db",
                            b_rms_weight="w")
    assert out[0] == "stock" and out[2]["b_rms_weight"] == "w"


def test_fused_scan_can_fuse_conditions(monkeypatch):
    mod, ms, ssi, torch, stock = _load_fused_scan(monkeypatch)

    class T:
        def __init__(self, shape, dtype="bfloat16", cuda=True, complex_=False, stride=None):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = cuda
            self._complex = complex_
            self._stride = stride

        def dim(self):
            return len(self.shape)

        def is_complex(self):
            return self._complex

        def stride(self, dim=None):
            if self._stride is not None:
                return self._stride if dim is None else self._stride[dim]
            return (1,) * len(self.shape) if dim is None else 1

        def is_contiguous(self):
            return True

    ext = types.SimpleNamespace(fwd_dt=lambda *a: None)
    xz = T((2, 512, 1536))
    xp = T((36, 256))
    dp = T((256, 4))
    op = T((64, 256))
    A = T((256, 16), dtype="float32")
    D = T((256,), dtype="float32")
    db = T((256,), dtype="float32")
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, D, db) is True
    # unsupported: grad enabled, B/C given, fp32 xz, dt_rank != 4, seqlen bucket, dim % 4
    assert mod._can_fuse(ext, xz, xp, dp, op, A, "B", None, D, db) is False
    assert mod._can_fuse(ext, T((2, 512, 1536), dtype="float32"), xp, dp, op, A, None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, T((256, 8)), op, A, None, None, D, db) is False
    assert mod._can_fuse(ext, T((2, 512, 768)), xp, dp, op, A, None, None, D, db) is False
    assert mod._can_fuse(ext, T((2, 510, 1536)), xp, dp, op, A, None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, D, None) is False
    assert mod._can_fuse(types.SimpleNamespace(), xz, xp, dp, op, A, None, None, D, db) is False
    # contiguity / device / dtype / shape guards
    assert mod._can_fuse(ext, T((2, 512, 1536), stride=(512 * 1536, 1536, 2)), xp, dp, op, A, None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, T((256, 16), dtype="float32", cuda=False), None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, T((128, 16), dtype="float32"), None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, T((256, 512), dtype="float32"), None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, T((256, 16), dtype="float32", complex_=True), None, None, D, db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, T((256,), dtype="bfloat16"), db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, T((256,), dtype="float32", cuda=False), db) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, D, T((256,), dtype="bfloat16")) is False
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, D, T((256,), dtype="float32", cuda=False)) is False
    torch.is_grad_enabled = lambda: True
    assert mod._can_fuse(ext, xz, xp, dp, op, A, None, None, D, db) is False


def _fake_fused_conv_module():
    mod = types.ModuleType("reuse_core.fused_conv")

    class CudaFusedConv:
        def __init__(self, ext):
            self.ext = ext

    mod.CudaFusedConv = CudaFusedConv
    return mod


def test_missing_fused_conv_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setenv("REUSE_FUSED_CONV_SO", str(tmp_path / "nope.so"))
    assert mod._load_fused_conv(torch.device("cuda")) is None


def test_unloadable_fused_conv_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    bad = tmp_path / "bad.so"
    bad.write_bytes(b"not an extension")
    monkeypatch.setenv("REUSE_FUSED_CONV_SO", str(bad))
    assert mod._load_fused_conv(torch.device("cuda")) is None


def test_valid_fused_conv_loads_wrapper(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setitem(sys.modules, "reuse_core.fused_conv", _fake_fused_conv_module())
    ext = tmp_path / "reuse_fused_conv.py"
    ext.write_text("def norm_prelu(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_CONV_SO", str(ext))
    wrapper = mod._load_fused_conv(torch.device("cuda"))
    assert wrapper is not None
    assert wrapper.ext.norm_prelu(1) == (1,)


def test_non_sm89_fused_conv_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch, capability=(9, 0))
    monkeypatch.setitem(sys.modules, "reuse_core.fused_conv", _fake_fused_conv_module())
    ext = tmp_path / "reuse_fused_conv.py"
    ext.write_text("def norm_prelu(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_CONV_SO", str(ext))
    assert mod._load_fused_conv(torch.device("cuda")) is None


def test_cpu_device_fused_conv_returns_none(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    monkeypatch.setitem(sys.modules, "reuse_core.fused_conv", _fake_fused_conv_module())
    ext = tmp_path / "reuse_fused_conv.py"
    ext.write_text("def norm_prelu(*args):\n    return args\n")
    monkeypatch.setenv("REUSE_FUSED_CONV_SO", str(ext))
    assert mod._load_fused_conv(torch.device("cpu")) is None


def test_import_mamba_skips_the_package_init(tmp_path, monkeypatch):
    mod, ssi, torch = _load_server_cuda(monkeypatch)
    pkg = tmp_path / "mamba_ssm"
    (pkg / "modules").mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise AssertionError('package __init__ ran')\n")
    (pkg / "modules" / "__init__.py").write_text("")
    (pkg / "modules" / "mamba_simple.py").write_text(
        "class Mamba:\n    def __init__(self, **kw):\n        self.kw = kw\n")
    saved = {k: v for k, v in sys.modules.items()
             if k == "mamba_ssm" or k.startswith("mamba_ssm.")}
    try:
        for name in saved:
            sys.modules.pop(name, None)
        monkeypatch.syspath_prepend(str(tmp_path))
        Mamba = mod._import_mamba()
        assert Mamba.__module__ == "mamba_ssm.modules.mamba_simple"
        assert Mamba.__name__ == "Mamba"
    finally:
        for name in [n for n in sys.modules if n == "mamba_ssm" or n.startswith("mamba_ssm.")]:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_import_mamba_falls_back_to_the_normal_import(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    assert mod._import_mamba() is sys.modules["mamba_ssm"].Mamba


def test_enhancer_builds_mamba_blocks_on_meta_and_assigns_weights(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert enh.use_fused is True
    assert enh.model.assign is True
    for blk in enh.model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            for attr in ("forward_blocks", "backward_blocks"):
                assert getattr(mb, attr).kw.get("device") == "meta"


def test_enhancer_pure_torch_path_keeps_cpu_init(tmp_path, monkeypatch):
    mod, ssi, torch = _load_enhancer_env(monkeypatch, mamba_ok=False)
    (tmp_path / "config.json").write_text("{}")
    enh = mod.CudaEnhancer(weights_dir=str(tmp_path), amp="bf16", pad_mode=3, device="cuda")
    assert enh.use_fused is False
    assert enh.model.assign is False

"""The vendored audio core: imports, neutral temp prefixes, no external package refs."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()
LEGACY = "reuse" + "mac"  # the retired external package name
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "experiments", ".venv", "node_modules", "weights"}
DOC_FILES = {
    "README.md",
    "docs/performance.md",
    "docs/web-console.md",
    "pyproject.toml",
    "scripts/check_docs.py",
}


def _repo_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path == SELF:
                continue
            yield path, path.relative_to(ROOT)


def test_no_external_audio_package_references():
    import_re = re.compile(rf"^\s*(?:from|import)\s+{LEGACY}\b", re.M)
    bad = []
    for path, rel in _repo_files():
        posix = rel.as_posix()
        if path.suffix == ".py":
            text = path.read_text(encoding="utf-8", errors="ignore")
            if import_re.search(text):
                bad.append(posix)
        elif posix in DOC_FILES or posix.startswith("skills/"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if LEGACY in text.lower():
                bad.append(posix)
    assert bad == []


def test_pyproject_ships_reuse_core():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert not any(LEGACY in d.lower() for d in deps)
    assert "reuse_core" in data["tool"]["setuptools"]["packages"]


def test_reuse_core_package_metadata():
    import reuse_core

    assert reuse_core.__version__
    assert "reuse-server" in (reuse_core.__doc__ or "")


def test_audio_and_chunking_importable():
    import reuse_core.audio as audio
    import reuse_core.chunking as chunking

    assert callable(audio.probe) and callable(audio.temp_raw_path)
    assert callable(chunking.plan_windows) and callable(chunking.run_ola_engine)


def test_stft_and_model_importable():
    pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm
    import reuse_core.stft as stft

    assert pm.SEMamba is not None
    assert stft.scaled_stft_cfg(48000)[0] > 0


def test_temp_prefixes_are_neutral(tmp_path, monkeypatch):
    from reuse_core import audio, chunking

    raw = audio.temp_raw_path()
    try:
        assert Path(raw).name.startswith("reuse_")
        assert Path(raw).suffix == ".raw"
    finally:
        Path(raw).unlink(missing_ok=True)

    seen = []
    real_mkstemp = chunking.tempfile.mkstemp

    def spy(*args, **kwargs):
        seen.append(kwargs.get("prefix"))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(chunking.tempfile, "mkstemp", spy)
    inp = np.zeros(16, dtype=np.float32)
    out = np.memmap(tmp_path / "out.raw", dtype=np.float32, mode="w+", shape=16)
    chunking.run_ola_engine(inp, out, 8000, [chunking.Window(0, 16)], lambda x, sr: x)
    assert seen == ["reuse_wsum_"]


def test_pad_mode_3_uses_512_slot_chunks():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    blk = pm.TFMambaBlock({"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2}})
    # stock buckets: 481 -> 512, 1501 -> 2048
    assert blk._chunk_for(481) == 512
    assert blk._chunk_for(1501) == 2048
    # patched kernel scans long sequences in 512-slot chunks: 1501 -> 1536
    assert blk._chunk_for(1501, 3) == 512
    assert blk._chunk_for(481, 3) == 512
    assert blk._chunk_for(100, 3) == 128
    assert blk._chunk_for(1024, 3) == 1024
    assert blk._pad_to(1501) == 2048
    blk.pad_mode = 3
    assert blk._pad_to(1501) == 1536
    assert blk._pad_to(481) == 512
    x = torch.zeros(1, 1501, 8)
    xp, n = blk._pad(x)
    assert n == 1501 and xp.shape[1] == 1536
    x = torch.zeros(1, 481, 8)
    xp, n = blk._pad(x)
    assert n == 481 and xp.shape[1] == 512


def test_mamba_block_padding_is_exact_for_both_directions():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(0)
    cfg = {"model_cfg": {"d_state": 4, "d_conv": 4, "expand": 2}}
    blk = pm.MambaBlock(8, cfg)
    with torch.no_grad():
        blk.forward_blocks.conv1d.bias.uniform_(-0.5, 0.5)
        blk.backward_blocks.conv1d.bias.uniform_(-0.5, 0.5)
    x = torch.randn(2, 17, 8)
    with torch.no_grad():
        y = blk(x)
        yp = blk(x, pad_to=64)
    assert torch.allclose(y, yp, atol=1e-5, rtol=1e-4), (y - yp).abs().max()


def test_mamba_block_fused_path_padding_is_exact():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    class FusedLike(torch.nn.Module):
        """PureMamba without scan_mode: exercises MambaBlock's fused branch."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, u):
            p = self.inner.prep(u)
            return self.inner.finish(p, self.inner.scan(p))

    torch.manual_seed(1)
    cfg = {"model_cfg": {"d_state": 4, "d_conv": 4, "expand": 2}}
    blk = pm.MambaBlock(8, cfg)
    blk.forward_blocks = FusedLike(blk.forward_blocks)
    blk.backward_blocks = FusedLike(blk.backward_blocks)
    with torch.no_grad():
        blk.forward_blocks.inner.conv1d.bias.uniform_(-0.5, 0.5)
        blk.backward_blocks.inner.conv1d.bias.uniform_(-0.5, 0.5)
    x = torch.randn(2, 17, 8)
    with torch.no_grad():
        y = blk(x)
        yp = blk(x, pad_to=64)
    assert torch.allclose(y, yp, atol=1e-5, rtol=1e-4), (y - yp).abs().max()


def test_tfmamba_pad_mode_is_exact():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(2)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2}}
    blk = pm.TFMambaBlock(cfg)
    x = torch.randn(1, 8, 17, 9)
    with torch.no_grad():
        y0 = blk(x)
        blk.pad_mode = 3
        y3 = blk(x)
    assert torch.allclose(y0, y3, atol=1e-5, rtol=1e-4), (y0 - y3).abs().max()


def _fake_mamba(torch, d):
    class FakeMamba(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = torch.nn.Linear(d, d)
            self.d_inner = 2 * d
            self.d_state = 4

        def forward(self, x):
            return self.lin(x)

    return FakeMamba(d)


class _Fp32Norm:
    """Emulates CUDA autocast's nn.LayerNorm (fp32 output) on CPU."""

    @staticmethod
    def wrap(torch, norm):
        class Fp32Norm(torch.nn.LayerNorm):
            def forward(self, x):
                return torch.nn.functional.layer_norm(
                    x.float(), self.normalized_shape, self.weight, self.bias, self.eps)

        n = Fp32Norm(norm.normalized_shape, eps=norm.eps)
        with torch.no_grad():
            n.weight.copy_(norm.weight)
            n.bias.copy_(norm.bias)
        return n


def test_fused_ln_matches_stock_path():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(0)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "num_tfmamba": 2, "input_channel": 2, "output_channel": 1}}
    m = pm.SEMamba(cfg).eval()
    for blk in m.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            mb.forward_blocks = _fake_mamba(torch, 8)
            mb.backward_blocks = _fake_mamba(torch, 8)
            mb.norm = _Fp32Norm.wrap(torch, mb.norm)
    mag = torch.randn(1, 16, 20)
    pha = torch.randn(1, 16, 20)
    for pad_mode in (0, 1, 2, 3):
        for blk in m.TSMamba:
            blk.pad_mode = pad_mode
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
            b, c, t, f = x.shape
            x = torch.cat([x, torch.zeros(b, c, t, 2)], dim=-1)
            x = torch.cat([x, torch.zeros(b, c, 2, f + 2)], dim=-2)
            xe = m.dense_encoder(x)
            xs = xe
            for blk in m.TSMamba:
                xs = blk(xs)
            xf = m._forward_fused(xe, TorchFusedLN())
        # the fused path writes bf16 for the decoders (stock returns fp32 and
        # the first decoder conv casts to bf16 under autocast)
        assert xf.dtype == torch.bfloat16
        assert torch.equal(xs.to(torch.bfloat16), xf), (xs.to(torch.bfloat16).float() - xf.float()).abs().max()


def test_fused_ln_torch_reference_layouts():
    torch = pytest.importorskip("torch")
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(3)
    fused = TorchFusedLN()
    b, c, t, f = 2, 8, 5, 7
    x = torch.randn(b, c, t, f).to(torch.bfloat16).to(memory_format=torch.channels_last)
    s_fp32, s_bf16, s_flip = fused.prep_input(x, t, f, 8)
    xt = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
    assert torch.equal(s_fp32, xt.float())
    assert torch.equal(s_bf16[:, :t], xt)
    assert torch.equal(s_bf16[:, t:], torch.zeros(b * f, 8 - t, c, dtype=torch.bfloat16))
    assert torch.equal(s_flip[:, :t], torch.flip(xt, dims=[1]))
    assert torch.equal(s_flip[:, t:], torch.zeros(b * f, 8 - t, c, dtype=torch.bfloat16))

    out_fw = torch.randn(b * f, 8, c).to(torch.bfloat16)
    out_bw = torch.randn(b * f, 8, c).to(torch.bfloat16)
    residual = torch.randn(b * f, t, c)
    cat = fused.branch_add_cat(out_fw, out_bw, residual, b, t, 8)
    ref_fw = out_fw[:, :t].float() + residual
    ref_bw = torch.flip(out_bw[:, :t], dims=[1]).float() + residual
    assert torch.equal(cat, torch.cat([ref_fw, ref_bw], dim=-1).to(torch.bfloat16).reshape(b * f * t, 2 * c))

    out = torch.randn(b * f, t, c).to(torch.bfloat16)
    w = torch.randn(c)
    bias = torch.randn(c)
    y_fp32, y_bf16, y_flip = fused.norm_residual(out, residual, w, bias, 1e-5, b, t, f, 9, True, True, True, True)
    y = torch.nn.functional.layer_norm(out.float(), (c,), w, bias, 1e-5) + residual
    yt = y.view(b, f, t, c).transpose(1, 2).contiguous()
    assert torch.equal(y_fp32, yt.reshape(b * t * f, c))
    yb = torch.nn.functional.pad(yt.to(torch.bfloat16), (0, 0, 0, 9 - f))
    assert torch.equal(y_bf16, yb.reshape(b * t, 9, c))
    yf = torch.nn.functional.pad(torch.flip(yt, dims=[2]).to(torch.bfloat16), (0, 0, 0, 9 - f))
    assert torch.equal(y_flip, yf.reshape(b * t, 9, c))
    _, y_plain, _ = fused.norm_residual(out, residual, w, bias, 1e-5, b, t, f, 0, False, False, True, False)
    assert torch.equal(y_plain, y.to(torch.bfloat16).reshape(b * f * t, c))


def test_fused_ln_ignored_on_cpu():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(4)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "num_tfmamba": 1, "input_channel": 2, "output_channel": 1}}
    m = pm.SEMamba(cfg).eval()
    mag = torch.randn(1, 16, 20)
    pha = torch.randn(1, 16, 20)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ref = m(mag, pha)
        out = m(mag, pha, fused=TorchFusedLN())
    for a, b in zip(ref, out):
        assert torch.equal(a, b)

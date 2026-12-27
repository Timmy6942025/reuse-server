"""The vendored audio core: imports, neutral temp prefixes, no external package refs."""
from __future__ import annotations

import os
import re
import tempfile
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


def test_instance_norm_keeps_layout_and_matches_torch():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(0)
    ref = torch.nn.InstanceNorm2d(8, affine=True).eval()
    with torch.no_grad():
        ref.weight.uniform_(0.5, 1.5)
        ref.bias.uniform_(-0.5, 0.5)
    norm = pm.InstanceNorm2d(8, affine=True).eval()
    norm.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 8, 12, 10)
    with torch.no_grad():
        y_ref = ref(x)
        y = norm(x)
        assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-4), (y - y_ref).abs().max()
        assert y.is_contiguous() and not y.is_contiguous(memory_format=torch.channels_last)
        x_cl = x.to(memory_format=torch.channels_last)
        y_cl = norm(x_cl)
        assert y_cl.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(y_cl, y_ref, atol=1e-5, rtol=1e-4)
        # non-contiguous input falls back to F.instance_norm
        x_nc = x.permute(0, 1, 3, 2)
        y_nc = norm(x_nc)
        assert torch.allclose(y_nc, ref(x_nc), atol=1e-5, rtol=1e-4)
        # bf16 input keeps dtype and stays close to the fp32 reference
        yb = norm(x.to(torch.bfloat16))
        assert yb.dtype == torch.bfloat16
        assert torch.allclose(yb.float(), y_ref, atol=0.05, rtol=0.05)


def test_sp_conv_transpose_keeps_channels_last_and_matches_reference():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    import reuse_core.pytorch_model as pm

    torch.manual_seed(1)
    sp = pm.SPConvTranspose2d(8, 8, (1, 3), 4).eval().to(memory_format=torch.channels_last)
    x = torch.randn(1, 8, 10, 12)
    with torch.no_grad():
        out = sp(x)
        # upstream reference: pad the width by 1 on each side, then a (1, 3) conv
        y = F.conv2d(F.pad(x, (1, 1, 0, 0)), sp.conv.weight, sp.conv.bias, stride=1, padding=0)
        bs, nch, H, W = y.shape
        ref = y.reshape(bs, sp.r, nch // sp.r, H, W).permute(0, 2, 3, 4, 1).contiguous().reshape(bs, nch // sp.r, H, -1)
        assert torch.allclose(out, ref, atol=1e-6)
        x_cl = x.to(memory_format=torch.channels_last)
        out_cl = sp(x_cl)
        assert out_cl.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(out_cl, ref, atol=1e-6)
        # channels_last conv output -> the sub-pixel reshape is a view (no copy)
        y_cl = sp.conv(x_cl)
        view = y_cl.reshape(1, sp.r, sp.out_channels, y_cl.shape[2], y_cl.shape[3]).permute(0, 2, 3, 4, 1).reshape(1, sp.out_channels, y_cl.shape[2], -1)
        assert view.data_ptr() == y_cl.data_ptr()
        assert torch.allclose(view, ref, atol=1e-6)


def test_decoder_layout_and_autocast_cast():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(2)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    m = pm.SEMamba(cfg).eval()
    x = torch.randn(1, 8, 12, 10)
    with torch.no_grad():
        mo = m.mask_decoder(x)
        po = m.phase_decoder(x)
    # decoders return [B, 1, F', T'] (F' = 2F, T' = 4T)
    assert mo.shape == (1, 1, 20, 48), mo.shape
    assert po.shape == (1, 1, 20, 48), po.shape
    assert mo.squeeze(1)[:, :10, :12].shape == (1, 10, 12)

    dec = pm.MagDecoder(cfg).eval()
    seen = {}
    orig = dec.dense_block.forward

    def spy(z):
        seen["dtype"] = z.dtype
        return orig(z)

    dec.dense_block.forward = spy
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        dec(x)
    assert seen["dtype"] == torch.bfloat16
    with torch.no_grad():
        dec(x)
    assert seen["dtype"] == torch.float32


def test_conv_stack_channels_last_parity():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(5)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    enc = pm.DenseEncoder(cfg).eval().to(memory_format=torch.channels_last)
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        y_nchw = enc(x)
        y_cl = enc(x.to(memory_format=torch.channels_last))
    assert y_cl.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(y_nchw, y_cl, atol=1e-5, rtol=1e-4), (y_nchw - y_cl).abs().max()
    dec = pm.MagDecoder(cfg).eval().to(memory_format=torch.channels_last)
    z = torch.randn(1, 8, 12, 10)
    with torch.no_grad():
        d_nchw = dec(z)
        d_cl = dec(z.to(memory_format=torch.channels_last))
    assert d_cl.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(d_nchw, d_cl, atol=1e-5, rtol=1e-4), (d_nchw - d_cl).abs().max()


def test_semamba_conv_stack_matches_old_path():
    torch = pytest.importorskip("torch")
    import types

    import reuse_core.pytorch_model as pm

    torch.manual_seed(3)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    m_new = pm.SEMamba(cfg).eval()
    m_old = pm.SEMamba(cfg).eval()
    m_old.load_state_dict(m_new.state_dict(), strict=True)

    # swap the conv stack back to the pre-change path (nn.InstanceNorm2d,
    # contiguous SP reshape, permuted decoder output)
    for mod in m_old.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, pm.InstanceNorm2d):
                old = torch.nn.InstanceNorm2d(child.num_features, eps=child.eps, affine=True)
                old.weight = child.weight
                old.bias = child.bias
                setattr(mod, name, old)

    def sp_forward(self, x):
        x = torch.nn.functional.pad(x, (1, 1, 0, 0))
        out = torch.nn.functional.conv2d(x, self.conv.weight, self.conv.bias)
        bs, nch, H, W = out.shape
        out = out.reshape(bs, self.r, nch // self.r, H, W)
        return out.permute(0, 2, 3, 4, 1).contiguous().reshape(bs, nch // self.r, H, -1)

    def old_up(self, x):
        x = self.dense_block(x)
        x = self.up_conv1(x)
        return x.permute(0, 1, 3, 2)

    for dec in (m_old.mask_decoder, m_old.phase_decoder):
        for seq in (dec.up_conv1, dec.up_conv2):
            seq[0].forward = types.MethodType(sp_forward, seq[0])
        dec._up = types.MethodType(old_up, dec)

    def old_forward(self, noisy_mag, noisy_pha, fused=None):
        x = torch.stack([noisy_mag, noisy_pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)], dim=-2)
        x = self.dense_encoder(x)
        for block in self.TSMamba:
            x = block(x)
        mag = self.mask_decoder(x).squeeze(1)[:, :F, :T]
        pha = self.phase_decoder(x).squeeze(1)[:, :F, :T]
        com = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], dim=-1)
        return mag, pha, com

    m_old.forward = types.MethodType(old_forward, m_old)
    mag = torch.randn(1, 16, 20)
    pha = torch.randn(1, 16, 20)
    with torch.no_grad():
        a = m_new(mag, pha)
        b = m_old(mag, pha)
    for x, y in zip(a, b):
        assert x.shape == y.shape
        assert torch.allclose(x, y, atol=1e-4, rtol=1e-4), (x - y).abs().max()


def test_fused_mamba_pre_matches_stock_ops():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(5)
    B, L = 2, 70
    x = torch.randn(B, L, 64).to(torch.bfloat16)
    # fp32 checkpoint-style weights: in_proj/x_proj are cast to bf16 by
    # autocast; conv weights/bias stay fp32 in stock causal_conv1d
    in_w = torch.randn(512, 64) * 0.1
    conv_w = torch.randn(256, 4) * 0.2
    conv_b = torch.randn(256) * 0.1
    xp_w = torch.randn(36, 256) * 0.1
    conv_out, z, x_dbl = TorchFusedLN().mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L)

    # stock ops: in_proj -> split -> causal conv1d+silu -> x_proj
    xz = (x.float() @ in_w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    x_part = xz[..., :256].transpose(1, 2).contiguous()
    z_ref = xz[..., 256:].transpose(1, 2).contiguous()
    conv_ref = F.silu(F.conv1d(F.pad(x_part.float(), (3, 0)), conv_w.float()[:, None, :],
                               conv_b.float(), groups=256)).to(torch.bfloat16)
    x_dbl_ref = (conv_ref.transpose(1, 2).float() @ xp_w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    assert torch.equal(conv_out, conv_ref)
    assert torch.equal(z, z_ref)
    assert torch.equal(x_dbl, x_dbl_ref.transpose(1, 2).contiguous())
    assert conv_out.shape == (B, 256, L) and x_dbl.shape == (B, 36, L) and x_dbl.is_contiguous()
    # x_dbl layout: [B, dt_rank 4 + B 16 + C 16, L]
    assert torch.equal(x_dbl[:, :4], x_dbl_ref[..., :4].transpose(1, 2))
    assert torch.equal(x_dbl[:, 4:20], x_dbl_ref[..., 4:20].transpose(1, 2))
    assert torch.equal(x_dbl[:, 20:36], x_dbl_ref[..., 20:36].transpose(1, 2))

    # flip_x reads the real rows in reverse: identical to running on the
    # flipped (and re-padded) input, including zero padding past L
    Lp = L + 5
    x_pad = torch.nn.functional.pad(x, (0, 0, 0, Lp - L))
    x_flip = torch.nn.functional.pad(torch.flip(x, dims=[1]), (0, 0, 0, Lp - L))
    c_flip, z_flip, xd_flip = TorchFusedLN().mamba_pre(
        x_pad, in_w, conv_w, conv_b, xp_w, B, Lp, flip_x=True, src_len=L)
    c_base, z_base, xd_base = TorchFusedLN().mamba_pre(
        x_flip, in_w, conv_w, conv_b, xp_w, B, Lp)
    assert torch.equal(c_flip, c_base) and torch.equal(z_flip, z_base)
    assert torch.equal(xd_flip, xd_base)
    assert not torch.equal(c_flip, conv_out)


def test_cuda_fused_ln_mamba_pre_passes_fp32_conv_weights():
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import CudaFusedLN

    seen = {}

    class Mod:
        def mamba_pre(self, x, in_w, conv_w, conv_b, xp_w, B, L):
            seen.update(in_w=in_w, conv_w=conv_w, conv_b=conv_b, xp_w=xp_w)
            return x, x, x

    w = CudaFusedLN(Mod())
    x = torch.zeros(2, 8, 64, dtype=torch.bfloat16)
    in_w = torch.randn(512, 64)
    conv_w = torch.randn(256, 4)
    conv_b = torch.randn(256)
    xp_w = torch.randn(36, 256)
    w.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 2, 8)
    assert seen["in_w"].dtype == torch.bfloat16 and seen["xp_w"].dtype == torch.bfloat16
    assert seen["conv_w"].dtype == torch.float32 and seen["conv_w"].is_contiguous()
    assert seen["conv_b"].dtype == torch.float32 and seen["conv_b"].is_contiguous()
    assert torch.equal(seen["conv_w"], conv_w) and torch.equal(seen["conv_b"], conv_b)
    assert w.has_mamba_pre_flip is False

    # extension with mamba_pre_ex: xp_w zero-padded to 64 rows and flip_x passed
    class ModEx:
        def mamba_pre_ex(self, x, in_w, conv_w, conv_b, xp_w, B, L, flip_x, src_len):
            seen.update(xp_w=xp_w, flip_x=flip_x, B=B, L=L, src_len=src_len)
            return x, x, x

    w2 = CudaFusedLN(ModEx())
    assert w2.has_mamba_pre_flip is True
    w2.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 2, 8, flip_x=True)
    xp = seen["xp_w"]
    assert seen["flip_x"] is True and (seen["B"], seen["L"]) == (2, 8)
    assert seen["src_len"] == 8
    w2.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 2, 8, flip_x=True, src_len=6)
    assert seen["src_len"] == 6
    assert xp.dtype == torch.bfloat16 and xp.shape == (64, 256) and xp.is_contiguous()
    assert torch.equal(xp[:36], xp_w.to(torch.bfloat16))
    assert torch.equal(xp[36:], torch.zeros(28, 256, dtype=torch.bfloat16))
    # cached: same tensor back, and the 64-row input is passed through as-is
    assert w2._bf16_xproj(xp_w) is xp
    xp64 = torch.zeros(64, 256, dtype=torch.bfloat16)
    w2.mamba_pre(x, in_w, conv_w, conv_b, xp64, 2, 8)
    assert seen["xp_w"] is w2._bf16_xproj(xp64) and seen["flip_x"] is False


def test_mamba_fused_respects_control_flags_and_shape_checks(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.pytorch_model as pm

    calls = {"fwd_dt": 0}

    class Scan:
        def fwd_dt(self, *args):
            calls["fwd_dt"] += 1
            return (args[0],)

    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = Scan()
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    ein = types.ModuleType("einops")
    ein.rearrange = lambda x, pattern: x.transpose(1, 2)
    for name, mod in {"mamba_ssm": mamba, "mamba_ssm.ops": ops,
                      "mamba_ssm.ops.selective_scan_interface": ssi, "einops": ein}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    class Fw:
        d_inner, d_state, dt_rank, d_conv = 256, 16, 4, 4

        def __init__(self):
            self.in_proj = types.SimpleNamespace(weight=torch.zeros(512, 64), bias=None)
            self.conv1d = types.SimpleNamespace(weight=torch.zeros(256, 1, 4), bias=torch.zeros(256))
            self.x_proj = types.SimpleNamespace(weight=torch.zeros(36, 256))
            self.out_proj = types.SimpleNamespace(weight=torch.zeros(64, 256), bias=None)
            self.A_log = torch.nn.Parameter(torch.zeros(256, 16))
            self.D = torch.nn.Parameter(torch.ones(256))
            self.dt_proj = types.SimpleNamespace(bias=torch.nn.Parameter(torch.zeros(256)),
                                                 weight=torch.nn.Parameter(torch.zeros(256, 4)))
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            return x + 1

    class Fused:
        has_mamba_pre = True
        use_mamba_pre = True

        def mamba_pre(self, x, *a):
            B, L = x.shape[0], x.shape[1]
            return (torch.zeros(B, 256, L), torch.zeros(B, 256, L), torch.zeros(B, 36, L))

        def scan_params(self, fw):
            return (torch.zeros(256, 16), torch.ones(256), torch.zeros(256),
                    torch.zeros(256, 4, dtype=torch.bfloat16))

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.MambaBlock(64, cfg)
    x = torch.zeros(1, 8, 64, dtype=torch.bfloat16)
    fw, fused = Fw(), Fused()
    monkeypatch.setenv("REUSE_FUSED_SCAN", "0")
    y = blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 0 and fw.calls == 1 and torch.equal(y, x + 1)
    monkeypatch.delenv("REUSE_FUSED_SCAN")
    y = blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 1 and fw.calls == 1 and y.shape == (1, 8, 64)
    fused.use_mamba_pre = False
    blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 1 and fw.calls == 2
    fused.use_mamba_pre = True
    fw.d_conv = 3
    blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 1 and fw.calls == 3
    fw.d_conv = 4
    fw.in_proj.bias = torch.zeros(512)
    blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 1 and fw.calls == 4
    fw.in_proj.bias = None
    fw.conv1d.bias = None
    blk._mamba_fused(fw, x, fused)
    assert calls["fwd_dt"] == 1 and fw.calls == 5


def test_fused_mamba_pre_fallback_without_kernel():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm
    from reuse_core.fused_ln import TorchFusedLN

    class FakeMamba:
        d_inner, d_state, dt_rank = 256, 16, 4

        def __init__(self):
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            return x + 1

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.MambaBlock(64, cfg)
    fw = FakeMamba()
    x = torch.zeros(2, 8, 64, dtype=torch.bfloat16)
    # TorchFusedLN has no mamba_pre kernel -> stock module is used
    y = blk._mamba_fused(fw, x, TorchFusedLN())
    assert fw.calls == 1 and torch.equal(y, x + 1)
    # unsupported inner size -> stock module is used
    fw2 = FakeMamba()
    fw2.d_inner = 128
    blk._mamba_fused(fw2, x, TorchFusedLN())
    assert fw2.calls == 1
    # fp32 input -> stock module is used
    fw3 = FakeMamba()
    blk._mamba_fused(fw3, x.float(), TorchFusedLN())
    assert fw3.calls == 1


def test_cuda_fused_ln_mamba_pre_flags_and_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import CudaFusedLN

    mod = types.SimpleNamespace()
    w = CudaFusedLN(mod)
    assert w.has_mamba_pre is False
    monkeypatch.setenv("REUSE_MAMBA_PRE", "0")
    assert CudaFusedLN(mod).use_mamba_pre is False
    monkeypatch.delenv("REUSE_MAMBA_PRE")
    assert CudaFusedLN(mod).use_mamba_pre is True

    mod.mamba_pre = lambda *args: args
    w = CudaFusedLN(mod)
    assert w.has_mamba_pre is True
    t = torch.randn(4, 8)
    b1 = w._bf16(t)
    b2 = w._bf16(t)
    assert b1.dtype == torch.bfloat16 and b1 is b2
    t.add_(1.0)  # in-place update invalidates the cache key
    b3 = w._bf16(t)
    assert b3 is not b1 and torch.equal(b3, t.to(torch.bfloat16))

    class FakeFw:
        A_log = torch.nn.Parameter(torch.zeros(4, 2))
        D = torch.nn.Parameter(torch.ones(4))
        dt_proj = types.SimpleNamespace(bias=torch.nn.Parameter(torch.zeros(4)),
                                        weight=torch.nn.Parameter(torch.zeros(4, 4)))

    fw = FakeFw()
    a1, d1, db1, w1 = w.scan_params(fw)
    a2, d2, db2, w2 = w.scan_params(fw)
    assert a1 is a2 and d1 is d2 and db1 is db2 and w1 is w2
    assert torch.equal(a1, -torch.exp(fw.A_log.float()))
    assert w1.dtype == torch.bfloat16 and w1.is_contiguous()
    # cache entries keep the source tensors alive so their addresses cannot be
    # reused by a different tensor while the key is live
    assert any(v[0] is t for v in w._cache.values() if isinstance(v[0], torch.Tensor))


def test_fused_mamba_post_matches_stock_ops():
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(13)
    B, L, J, Lp, Lp_next, D = 2, 70, 5, 128, 8, 64

    def mk_lin(out_f, in_f, bias):
        m = torch.nn.Linear(in_f, out_f, bias=bias)
        with torch.no_grad():
            m.weight.copy_(torch.randn(out_f, in_f) * 0.1)
            if bias:
                m.bias.copy_(torch.randn(out_f) * 0.05)
        return m

    fused = TorchFusedLN()
    for bias in (False, True):
        mb = types.SimpleNamespace(
            forward_blocks=types.SimpleNamespace(out_proj=mk_lin(D, 256, bias)),
            backward_blocks=types.SimpleNamespace(out_proj=mk_lin(D, 256, bias)),
            output_proj=mk_lin(D, 128, True),
            norm=torch.nn.LayerNorm(D),
        )
        with torch.no_grad():
            mb.norm.weight.copy_(1.0 + 0.1 * torch.randn(D))
            mb.norm.bias.copy_(0.1 * torch.randn(D))
        # scan outputs: [B*J, 256, Lp] with strides (Lp, B*J*Lp, 1)
        z_fw = (torch.randn(256, B * J, Lp) * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        z_bw = (torch.randn(256, B * J, Lp) * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        residual = torch.randn(B * J, L, D)

        # stock post-scan ops with CUDA autocast rounding: out_proj's strided
        # transposed input rounds the GEMM to bf16 and adds the bf16 bias in a
        # separate add (double rounding); output_proj's contiguous input fuses
        # the bf16 bias into the fp32 epilogue (single rounding)
        def lin_strided(z, w, b):
            y = (z.float().transpose(1, 2) @ w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
            if b is not None:
                y = (y.float() + b.to(torch.bfloat16).float()).to(torch.bfloat16)
            return y

        fw = lin_strided(z_fw, mb.forward_blocks.out_proj.weight, mb.forward_blocks.out_proj.bias)
        bw = lin_strided(z_bw, mb.backward_blocks.out_proj.weight, mb.backward_blocks.out_proj.bias)
        cat = fused.branch_add_cat(fw, bw, residual, B, L, Lp)
        out = (cat.float() @ mb.output_proj.weight.to(torch.bfloat16).float().t()
               + mb.output_proj.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
        out = out.view(B * J, L, D)

        ref_f, ref_b, ref_fl = fused.norm_residual(
            out, residual, mb.norm.weight, mb.norm.bias, mb.norm.eps,
            B, L, J, Lp_next, True, True, True, True)
        y_f, y_b, y_fl = fused.mamba_post(z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
                                          True, True, True, True)
        assert y_f.shape == ref_f.shape == (B * L * J, D)
        assert y_b.shape == ref_b.shape == (B * L, Lp_next, D)
        assert y_fl.shape == ref_fl.shape == (B * L, Lp_next, D)
        assert torch.equal(y_f, ref_f)
        assert torch.equal(y_b, ref_b)
        assert torch.equal(y_fl, ref_fl)
        # padding rows jp in [J, Lp_next) are zero
        assert torch.equal(y_b[:, J:], torch.zeros(B * L, Lp_next - J, D, dtype=torch.bfloat16))
        assert torch.equal(y_fl[:, J:], torch.zeros(B * L, Lp_next - J, D, dtype=torch.bfloat16))
        # plain output (last block): bf16 only, [B*J*L, D]
        ref_p = fused.norm_residual(
            out, residual, mb.norm.weight, mb.norm.bias, mb.norm.eps,
            B, L, J, 0, False, False, True, False)[1]
        y_p = fused.mamba_post(z_fw, z_bw, residual, mb, B, L, J, Lp, 0,
                               False, False, True, False)
        assert y_p[0].numel() == 0 and y_p[2].numel() == 0
        assert torch.equal(y_p[1], ref_p)


def test_fused_scan_proj_matches_scan_then_out_proj():
    torch = pytest.importorskip("torch")
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(11)
    B, L = 2, 24
    fused = TorchFusedLN()
    x = torch.randn(B, L, 64).to(torch.bfloat16)
    in_w = torch.randn(512, 64) * 0.1
    conv_w = torch.randn(256, 4) * 0.2
    conv_b = torch.randn(256) * 0.1
    xp_w = torch.randn(36, 256) * 0.1
    u, z, x_dbl = fused.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L)
    A = -torch.exp(torch.randn(256, 16) * 0.5)
    D = torch.randn(256)
    dt_bias = torch.randn(256) * 0.1
    dt_w = (torch.randn(256, 4) * 0.1).to(torch.bfloat16)
    w_proj = torch.randn(64, 256) * 0.1
    b_proj = torch.randn(64) * 0.05
    y = fused.scan_proj(u, z, x_dbl, dt_w, A, D, dt_bias, w_proj, b_proj, B, L)
    assert y.shape == (B, 64, L) and y.dtype == torch.bfloat16 and y.stride(-1) == 1

    # independent two-step: fp32 recurrence (state outer) -> z gate -> bf16 ->
    # the strided double-rounded out_proj that mamba_post applies
    dv = dt_bias[None, :, None] + torch.einsum("dr,brl->bdl", dt_w.float(), x_dbl[:, :4].float())
    dv = torch.where(dv <= 20.0, torch.log1p(torch.exp(dv)), dv)
    raw = torch.zeros_like(u.float())
    for s in range(16):
        a = torch.exp2(dv * (A[:, s] * 1.4426950408889634)[None, :, None])
        bterm = dv * u.float() * x_dbl[:, 4 + s][:, None, :].float()
        h = torch.zeros(B, 256)
        acc = torch.zeros(B, 256, L)
        for t in range(L):
            h = a[:, :, t] * h + bterm[:, :, t]
            acc[:, :, t] = h
        raw = raw + acc * x_dbl[:, 20 + s][:, None, :].float()
    gate = z.float() / (1.0 + torch.exp(-z.float()))
    out_z = ((D[None, :, None] * u.float() + raw) * gate).to(torch.bfloat16)
    ref = (out_z.float().transpose(1, 2) @ w_proj.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    ref = (ref.float() + b_proj.to(torch.bfloat16).float()).to(torch.bfloat16).transpose(1, 2)
    d = (y.float() - ref.float()).abs()
    assert float(d.max()) <= 0.05
    assert int((y != ref).sum()) < 0.05 * y.numel()

    # D and the out_proj bias are optional
    y0 = fused.scan_proj(u, z, x_dbl, dt_w, A, None, dt_bias, w_proj, None, B, L)
    out_nod = (raw * gate).to(torch.bfloat16)
    ref0 = (out_nod.float().transpose(1, 2) @ w_proj.to(torch.bfloat16).float().t()).to(
        torch.bfloat16).transpose(1, 2)
    d0 = (y0.float() - ref0.float()).abs()
    assert y0.shape == (B, 64, L) and float(d0.max()) <= 0.05
    assert int((y0 != ref0).sum()) < 0.05 * y0.numel()
    assert not torch.equal(y0, y)


def test_fused_mamba_post_proj_matches_mamba_post():
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import TorchFusedLN

    torch.manual_seed(17)
    B, L, J, Lp, Lp_next, D = 2, 70, 5, 128, 8, 64

    def mk_lin(out_f, in_f, bias):
        m = torch.nn.Linear(in_f, out_f, bias=bias)
        with torch.no_grad():
            m.weight.copy_(torch.randn(out_f, in_f) * 0.1)
            if bias:
                m.bias.copy_(torch.randn(out_f) * 0.05)
        return m

    fused = TorchFusedLN()
    for bias in (False, True):
        mb = types.SimpleNamespace(
            forward_blocks=types.SimpleNamespace(out_proj=mk_lin(D, 256, bias)),
            backward_blocks=types.SimpleNamespace(out_proj=mk_lin(D, 256, bias)),
            output_proj=mk_lin(D, 128, True),
            norm=torch.nn.LayerNorm(D),
        )
        with torch.no_grad():
            mb.norm.weight.copy_(1.0 + 0.1 * torch.randn(D))
            mb.norm.bias.copy_(0.1 * torch.randn(D))
        z_fw = (torch.randn(256, B * J, Lp) * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        z_bw = (torch.randn(256, B * J, Lp) * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        residual = torch.randn(B * J, L, D)

        def lin_strided(z, w, b):
            y = (z.float().transpose(1, 2) @ w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
            if b is not None:
                y = (y.float() + b.to(torch.bfloat16).float()).to(torch.bfloat16)
            return y.transpose(1, 2).contiguous()

        y_fw = lin_strided(z_fw, mb.forward_blocks.out_proj.weight, mb.forward_blocks.out_proj.bias)
        y_bw = lin_strided(z_bw, mb.backward_blocks.out_proj.weight, mb.backward_blocks.out_proj.bias)
        ref = fused.mamba_post(z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
                               True, True, True, True)
        got = fused.mamba_post_proj(y_fw, y_bw, residual, mb, B, L, J, Lp, Lp_next,
                                    True, True, True, True)
        for a, b in zip(ref, got):
            assert a.shape == b.shape and torch.equal(a, b)
        ref_p = fused.mamba_post(z_fw, z_bw, residual, mb, B, L, J, Lp, 0, False, False, True, False)
        got_p = fused.mamba_post_proj(y_fw, y_bw, residual, mb, B, L, J, Lp, 0,
                                     False, False, True, False)
        assert got_p[0].numel() == 0 and got_p[2].numel() == 0
        assert torch.equal(ref_p[1], got_p[1])


def test_cuda_fused_ln_scan_proj_wrapper_and_flags(monkeypatch):
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import CudaFusedLN

    class OnlyPost:
        def mamba_post(self, *a):
            raise AssertionError("not called")

    assert CudaFusedLN(OnlyPost()).has_scan_proj is False
    monkeypatch.setenv("REUSE_SCAN_PROJ", "0")
    assert CudaFusedLN(OnlyPost()).use_scan_proj is False
    monkeypatch.delenv("REUSE_SCAN_PROJ")
    assert CudaFusedLN(OnlyPost()).use_scan_proj is True

    seen = {}

    class Ext:
        def mamba_pre_pm(self, *a):
            raise AssertionError("not called")

        def scan_proj(self, u, z, x_dbl, dt_w, A, D, delta_bias, w_proj, b_proj, B, L,
                      pos_major):
            seen["scan"] = (u, z, x_dbl, dt_w, A, D, delta_bias, w_proj, b_proj, B, L,
                            pos_major)
            return torch.zeros(64, B, L, dtype=torch.bfloat16)

        def mamba_post_proj(self, y_fw, y_bw, residual, w_out, b_out, norm_w, norm_b,
                            eps, B, L, J, Lp, Lp_next, transpose_out, write_fp32,
                            write_bf16, write_flip):
            seen["post"] = (y_fw, y_bw, residual, w_out, b_out, norm_w, norm_b, eps, B, L, J,
                            Lp, Lp_next, transpose_out, write_fp32, write_bf16, write_flip)
            return (torch.empty(0), torch.zeros(2, 3, 64, dtype=torch.bfloat16), torch.empty(0))

    w = CudaFusedLN(Ext())
    assert w.has_scan_proj is True

    def mk_lin(out_f, in_f, bias):
        return torch.nn.Linear(in_f, out_f, bias=bias)

    mb = types.SimpleNamespace(
        output_proj=mk_lin(64, 128, True),
        norm=torch.nn.LayerNorm(64),
    )
    u = torch.zeros(2, 256, 8, dtype=torch.bfloat16)
    z = torch.zeros(2, 256, 8, dtype=torch.bfloat16)
    x_dbl = torch.zeros(2, 36, 8, dtype=torch.bfloat16)
    dt_w = torch.zeros(256, 4, dtype=torch.bfloat16)
    A = torch.zeros(256, 16)
    D = torch.ones(256)
    db = torch.zeros(256)
    w_proj = torch.randn(64, 256)
    b_proj = torch.randn(64)
    y = w.scan_proj(u, z, x_dbl, dt_w, A, D, db, w_proj, b_proj, 2, 8)
    assert y.shape == (2, 64, 8) and y.stride(1) == 2 * 8
    s = seen["scan"]
    assert s[0] is u and s[1] is z and s[2] is x_dbl and s[3] is dt_w and s[4] is A
    assert s[5].dtype == torch.float32 and s[5].shape == (256,)
    assert s[6].dtype == torch.float32
    assert s[7].dtype == torch.bfloat16 and s[7].shape == (64, 256)
    assert s[8].dtype == torch.bfloat16 and s[8].shape == (64,)
    assert (s[9], s[10]) == (2, 8) and s[11] is True
    w.scan_proj(u, z, x_dbl, dt_w, A, None, db, w_proj, None, 2, 8)
    assert seen["scan"][5].numel() == 0 and seen["scan"][8].numel() == 0

    y_c = torch.zeros(2, 64, 8, dtype=torch.bfloat16)
    res = torch.zeros(2, 4, 64)
    y_f, y_b, y_fl = w.mamba_post_proj(y_c, y_c, res, mb, 1, 4, 2, 8, 3, True, True, True, False)
    assert y_f is None and y_fl is None and y_b.shape == (2, 3, 64)
    a = seen["post"]
    assert a[0] is y_c and a[1] is y_c and a[2] is res
    assert a[3].dtype == torch.bfloat16 and a[4].dtype == torch.bfloat16
    assert a[5].dtype == torch.float32 and a[6].dtype == torch.float32
    assert a[7] == float(mb.norm.eps) and a[8:13] == (1, 4, 2, 8, 3)
    assert a[13:] == (True, True, True, False)
    with pytest.raises(ValueError):
        bad = torch.zeros(2, 8, 64, dtype=torch.bfloat16)
        w.mamba_post_proj(y_c, bad, res, mb, 1, 4, 2, 8, 3, True, True, True, False)


def test_cuda_fused_ln_mamba_post_wrapper_and_flags(monkeypatch):
    torch = pytest.importorskip("torch")
    import types
    from reuse_core.fused_ln import CudaFusedLN

    mod = types.SimpleNamespace()
    w = CudaFusedLN(mod)
    assert w.has_mamba_post is False
    monkeypatch.setenv("REUSE_MAMBA_POST", "0")
    assert CudaFusedLN(mod).use_mamba_post is False
    monkeypatch.delenv("REUSE_MAMBA_POST")
    assert CudaFusedLN(mod).use_mamba_post is True

    seen = {}

    class Ext:
        def mamba_post(self, *args):
            seen["args"] = args
            return (torch.empty(0, dtype=torch.float32),
                    torch.zeros(2, 3, 64, dtype=torch.bfloat16),
                    torch.empty(0, dtype=torch.bfloat16))

    w = CudaFusedLN(Ext())
    assert w.has_mamba_post is True

    def mk_lin(out_f, in_f, bias):
        return torch.nn.Linear(in_f, out_f, bias=bias)

    mb = types.SimpleNamespace(
        forward_blocks=types.SimpleNamespace(out_proj=mk_lin(64, 256, False)),
        backward_blocks=types.SimpleNamespace(out_proj=mk_lin(64, 256, True)),
        output_proj=mk_lin(64, 128, True),
        norm=torch.nn.LayerNorm(64),
    )
    z = torch.zeros(2, 256, 8, dtype=torch.bfloat16)
    res = torch.zeros(2, 4, 64)
    y_f, y_b, y_fl = w.mamba_post(z, z, res, mb, 1, 4, 2, 8, 3, True, True, True, False)
    assert y_f is None and y_fl is None and y_b.shape == (2, 3, 64)
    a = seen["args"]
    assert a[0] is z and a[1] is z and a[2] is res
    assert a[3].dtype == torch.bfloat16 and a[4].numel() == 0  # None bias -> empty
    assert a[5].dtype == torch.bfloat16 and a[6].dtype == torch.bfloat16 and a[6].shape == (64,)
    assert a[7].dtype == torch.bfloat16 and a[8].dtype == torch.bfloat16
    assert a[9].dtype == torch.float32 and a[10].dtype == torch.float32
    assert a[11] == float(mb.norm.eps)
    assert a[12:17] == (1, 4, 2, 8, 3)
    assert a[17:] == (True, True, True, False)


def test_tfmamba_block_forward_fused_mamba_post_path(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.pytorch_model as pm

    calls = {"fwd_dt": 0}

    class Scan:
        def fwd_dt(self, *args):
            calls["fwd_dt"] += 1
            return (args[0],)

    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = Scan()
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    ein = types.ModuleType("einops")
    ein.rearrange = lambda x, pattern: x.transpose(1, 2)
    for name, mod in {"mamba_ssm": mamba, "mamba_ssm.ops": ops,
                      "mamba_ssm.ops.selective_scan_interface": ssi, "einops": ein}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.TFMambaBlock(cfg)
    blk.pad_mode = 3
    b, t, f, c = 1, 8, 6, 64
    pad_t, pad_f = blk._pad_to(t), blk._pad_to(f)
    s_fp32 = torch.randn(b * f, t, c)
    s_bf16 = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    s_flip = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    post_calls = []

    class Fused:
        has_mamba_pre = True
        use_mamba_pre = True
        has_mamba_post = True
        use_mamba_post = True

        def mamba_pre(self, x, *a):
            B, L = x.shape[0], x.shape[1]
            return (torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 36, L, dtype=torch.bfloat16))

        def scan_params(self, fw):
            return (torch.zeros(256, 16), torch.ones(256), torch.zeros(256),
                    torch.zeros(256, 4, dtype=torch.bfloat16))

        def mamba_post(self, z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
                       transpose_out, write_fp32, write_bf16, write_flip):
            post_calls.append((mb is blk.time_mamba, z_fw.shape, z_bw.shape, residual.shape,
                               B, L, J, Lp, Lp_next, transpose_out, write_fp32,
                               write_bf16, write_flip))
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16))
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    fused = Fused()
    y = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=False)
    assert calls["fwd_dt"] == 4  # 2 branches x (time, freq)
    assert len(post_calls) == 2
    tm, fm = post_calls
    assert tm[0] is True and fm[0] is False
    assert tm[1] == (b * f, 256, pad_t) and tm[2] == (b * f, 256, pad_t)
    assert tm[3] == (b * f, t, 64)
    assert tm[4:9] == (b, t, f, pad_t, pad_f)
    assert tm[9:] == (True, True, True, True)
    assert fm[1] == (b * t, 256, pad_f) and fm[2] == (b * t, 256, pad_f)
    assert fm[3] == (b * t, f, 64)
    assert fm[4:9] == (b, f, t, pad_f, pad_t)
    assert fm[9:] == (True, True, True, True)
    assert isinstance(y, tuple) and len(y) == 3 and y[1].shape == (b * f, pad_t, 64)

    post_calls.clear()
    y_last = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=True)
    assert len(post_calls) == 2
    last = post_calls[1]
    assert last[0] is False and last[4:9] == (b, f, t, pad_f, 0)
    assert last[9:] == (False, False, True, False)
    assert y_last.shape == (b, c, t, f)


def test_tfmamba_block_forward_fused_scan_proj_path(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.pytorch_model as pm

    calls = {"fwd_dt": 0}

    class Scan:
        def fwd_dt(self, *args):
            calls["fwd_dt"] += 1
            return (args[0],)

    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = Scan()
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    for name, mod in {"mamba_ssm": mamba, "mamba_ssm.ops": ops,
                      "mamba_ssm.ops.selective_scan_interface": ssi}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.TFMambaBlock(cfg)
    blk.pad_mode = 3
    b, t, f, c = 1, 8, 6, 64
    pad_t, pad_f = blk._pad_to(t), blk._pad_to(f)
    s_fp32 = torch.randn(b * f, t, c)
    s_bf16 = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    s_flip = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    proj_calls, post_calls, pre_calls = [], [], []

    class Fused:
        has_mamba_pre = True
        use_mamba_pre = True
        has_mamba_pre_flip = True
        has_mamba_pre_pm = True
        has_mamba_post = True
        use_mamba_post = True
        has_scan_proj = True
        use_scan_proj = True

        def mamba_pre(self, x, in_w, conv_w, conv_b, xp_w, B, L, flip_x=False, src_len=0,
                      pos_major=False):
            assert pos_major is True
            pre_calls.append((B, L, flip_x, src_len))
            return (torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 36, L, dtype=torch.bfloat16))

        def scan_params(self, fw):
            return (torch.zeros(256, 16), torch.ones(256), torch.zeros(256),
                    torch.zeros(256, 4, dtype=torch.bfloat16))

        def scan_proj(self, u, z, x_dbl, dt_w, A, D, delta_bias, w, bias, B, L):
            assert u.shape == (B, 256, L) and w.shape == (64, 256)
            proj_calls.append((B, L, bias is not None))
            return torch.zeros(B, 64, L, dtype=torch.bfloat16)

        def mamba_post(self, *a, **k):
            raise AssertionError("mamba_post must not be used on the compact path")

        def mamba_post_proj(self, y_fw, y_bw, residual, mb, B, L, J, Lp, Lp_next,
                            transpose_out, write_fp32, write_bf16, write_flip):
            post_calls.append((mb is blk.time_mamba, y_fw.shape, y_bw.shape, residual.shape,
                               B, L, J, Lp, Lp_next, transpose_out, write_fp32,
                               write_bf16, write_flip))
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        torch.zeros(0, dtype=torch.bfloat16))
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    fused = Fused()
    y = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=False)
    assert calls["fwd_dt"] == 0
    # 2 branches x (time, freq); backward pre reads the same tensor flipped
    assert [p[:2] for p in pre_calls] == [(b * f, pad_t)] * 2 + [(b * t, pad_f)] * 2
    assert [p[2] for p in pre_calls] == [False, True, False, True]
    assert [p[3] for p in pre_calls] == [0, t, 0, f]
    assert [p[:2] for p in proj_calls] == [(b * f, pad_t)] * 2 + [(b * t, pad_f)] * 2
    assert len(post_calls) == 2
    tm, fm = post_calls
    assert tm[0] is True and fm[0] is False
    # compact scan outputs are [B*J, 64, Lp]
    assert tm[1] == (b * f, 64, pad_t) and tm[2] == (b * f, 64, pad_t)
    assert tm[3] == (b * f, t, 64)
    assert tm[4:9] == (b, t, f, pad_t, pad_f)
    assert tm[9:] == (True, True, True, False)
    assert fm[1] == (b * t, 64, pad_f) and fm[2] == (b * t, 64, pad_f)
    assert fm[3] == (b * t, f, 64)
    assert fm[4:9] == (b, f, t, pad_f, pad_t)
    assert fm[9:] == (True, True, True, False)
    assert isinstance(y, tuple) and len(y) == 3 and y[1].shape == (b * f, pad_t, 64)

    post_calls.clear()
    y_last = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=True)
    assert len(post_calls) == 2
    last = post_calls[1]
    assert last[0] is False and last[4:9] == (b, f, t, pad_f, 0)
    assert last[9:] == (False, False, True, False)
    assert y_last.shape == (b, c, t, f)

    # the gate turns the compact path off again
    class NoProj(Fused):
        use_scan_proj = False
        has_scan_proj = False

        def mamba_post(self, z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
                       transpose_out, write_fp32, write_bf16, write_flip):
            post_calls.append((mb is blk.time_mamba, z_fw.shape, B, L, J, Lp, Lp_next))
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        torch.zeros(0, dtype=torch.bfloat16))
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    proj_calls.clear()
    post_calls.clear()
    y2 = blk.forward_fused(s_fp32, s_bf16, s_flip, NoProj(), b, t, f, is_last=False)
    assert proj_calls == [] and len(post_calls) == 2
    assert post_calls[0][1] == (b * f, 256, pad_t)
    assert isinstance(y2, tuple) and len(y2) == 3


def test_tfmamba_block_forward_fused_flip_path(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.pytorch_model as pm

    scans = []

    class Scan:
        def fwd_dt(self, *args):
            scans.append(args[0].shape)
            return (args[0],)

    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = Scan()
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    ein = types.ModuleType("einops")
    ein.rearrange = lambda x, pattern: x.transpose(1, 2)
    for name, mod in {"mamba_ssm": mamba, "mamba_ssm.ops": ops,
                      "mamba_ssm.ops.selective_scan_interface": ssi, "einops": ein}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.TFMambaBlock(cfg)
    blk.pad_mode = 3
    b, t, f, c = 1, 8, 6, 64
    pad_t, pad_f = blk._pad_to(t), blk._pad_to(f)
    s_fp32 = torch.randn(b * f, t, c)
    s_bf16 = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    s_flip = torch.ones(b * f, pad_t, c, dtype=torch.bfloat16)
    pre_calls, post_calls = [], []

    class Fused:
        has_mamba_pre = True
        use_mamba_pre = True
        has_mamba_pre_flip = True
        has_mamba_post = True
        use_mamba_post = True

        def mamba_pre(self, x, in_w, conv_w, conv_b, xp_w, B, L, flip_x=False, src_len=0):
            pre_calls.append((x.data_ptr(), B, L, flip_x, src_len))
            return (torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 256, L, dtype=torch.bfloat16),
                    torch.zeros(B, 36, L, dtype=torch.bfloat16))

        def scan_params(self, fw):
            return (torch.zeros(256, 16), torch.ones(256), torch.zeros(256),
                    torch.zeros(256, 4, dtype=torch.bfloat16))

        def mamba_post(self, z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
                       transpose_out, write_fp32, write_bf16, write_flip):
            post_calls.append((mb is blk.time_mamba, B, L, J, Lp, Lp_next, write_flip))
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        torch.zeros(0, dtype=torch.bfloat16))
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    fused = Fused()
    y = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=False)
    assert len(pre_calls) == 4 and len(scans) == 4
    # backward scans read the same tensor as the forward scan with flip_x
    assert pre_calls[0][0] == pre_calls[1][0] and pre_calls[0][3] is False
    assert pre_calls[1][3] is True and pre_calls[1][4] == t
    assert pre_calls[0][0] == s_bf16.data_ptr() and pre_calls[2][0] == pre_calls[3][0]
    assert pre_calls[2][3] is False and pre_calls[3][3] is True and pre_calls[3][4] == f
    # s_flip is never read and mamba_post never writes y_flip
    assert s_flip.data_ptr() not in {p[0] for p in pre_calls}
    assert [p[-1] for p in post_calls] == [False, False]
    assert post_calls[0][0] is True and post_calls[1][0] is False
    assert isinstance(y, tuple) and len(y) == 3 and y[2].numel() == 0

    # scan-pair failure after mamba_post: y_flip is reconstructed for the tail
    class Fused2(Fused):
        def norm_residual(self, out, residual, w, b_, eps, B, L, J, Lp_next,
                          transpose_out, write_fp32, write_bf16, write_flip):
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        None)
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    seen_flip = {}

    def fake_fwd(self, x_bf16, xb_bf16, x_fp32, fused):
        seen_flip["xb"] = xb_bf16.shape
        return torch.zeros(x_bf16.shape[0] * (t if x_bf16.shape[0] == b * f else f), 64,
                           dtype=torch.bfloat16)

    pairs = {"n": 0}

    def fake_pair(self, x_bf16, xb_bf16, fused, flip_bw=False, real_len=0):
        pairs["n"] += 1
        if pairs["n"] == 1:
            zeros = (torch.zeros(x_bf16.shape[0], 256, x_bf16.shape[1], dtype=torch.bfloat16),)
            return zeros, zeros
        return None, None

    monkeypatch.setattr(pm.MambaBlock, "forward_fused", fake_fwd)
    monkeypatch.setattr(pm.MambaBlock, "_mamba_scan_pair", fake_pair)
    y2 = blk.forward_fused(s_fp32, s_bf16, s_flip, Fused2(), b, t, f, is_last=False)
    assert pairs["n"] == 2 and seen_flip["xb"] == (b * t, pad_f, 64)
    assert isinstance(y2, tuple) and len(y2) == 3


def test_tfmamba_block_forward_fused_mamba_post_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.pytorch_model as pm

    ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi.selective_scan_cuda = types.SimpleNamespace()  # no fwd_dt -> fallback
    mamba = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    ops.selective_scan_interface = ssi
    mamba.ops = ops
    for name, mod in {"mamba_ssm": mamba, "mamba_ssm.ops": ops,
                      "mamba_ssm.ops.selective_scan_interface": ssi}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = {"model_cfg": {"hid_feature": 64, "d_state": 16, "d_conv": 4, "expand": 4}}
    blk = pm.TFMambaBlock(cfg)
    b, t, f, c = 1, 8, 6, 64
    pad_t, pad_f = 8, 8
    s_fp32 = torch.randn(b * f, t, c)
    s_bf16 = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    s_flip = torch.zeros(b * f, pad_t, c, dtype=torch.bfloat16)
    calls = {"post": 0, "norm": 0, "fwd": 0}

    class Fused:
        has_mamba_pre = True
        use_mamba_pre = True
        has_mamba_post = True
        use_mamba_post = True

        def mamba_post(self, *a):
            calls["post"] += 1
            raise AssertionError("mamba_post must not be called when the scan pair is unavailable")

        def norm_residual(self, out, residual, w, b_, eps, B, L, J, Lp_next,
                          transpose_out, write_fp32, write_bf16, write_flip):
            calls["norm"] += 1
            if transpose_out:
                return (torch.zeros(B * L * J, 64),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16),
                        torch.zeros(B * L, Lp_next, 64, dtype=torch.bfloat16))
            return None, torch.zeros(B * J * L, 64, dtype=torch.bfloat16), None

    def fake_fwd(self, x_bf16, xb_bf16, x_fp32, fused):
        calls["fwd"] += 1
        L = t if x_bf16.shape[0] == b * f else f
        return torch.zeros(x_bf16.shape[0] * L, 64, dtype=torch.bfloat16)

    monkeypatch.setattr(pm.MambaBlock, "forward_fused", fake_fwd)
    fused = Fused()
    y = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=False)
    assert calls == {"post": 0, "norm": 2, "fwd": 2}
    assert isinstance(y, tuple) and len(y) == 3

    calls.update(post=0, norm=0, fwd=0)
    fused.use_mamba_post = False
    y_last = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=True)
    assert calls == {"post": 0, "norm": 2, "fwd": 2}
    assert y_last.shape == (b, c, t, f)


def test_norm_conv_drops_bias_and_norm_cancels_it():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(6)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    enc = pm.DenseEncoder(cfg).eval()
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        y = enc(x)
        # same weights, bias kept on every conv: InstanceNorm2d cancels it
        enc_b = pm.DenseEncoder(cfg).eval()
        enc_b.load_state_dict(enc.state_dict(), strict=True)
        for mod in enc_b.modules():
            if isinstance(mod, pm._NormConv2d):
                mod.forward = torch.nn.Conv2d.forward.__get__(mod, pm._NormConv2d)
        y_b = enc_b(x)
    assert torch.allclose(y, y_b, atol=1e-5, rtol=1e-4), (y - y_b).abs().max()
    # the bias parameter is still there for checkpoint compatibility
    conv = enc.dense_block.dense_block[0][0]
    assert isinstance(conv, pm._NormConv2d) and conv.bias is not None
    assert conv.bias.abs().max() > 0


def test_dense_block_skips_dead_last_cat():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    torch.manual_seed(7)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    blk = pm.DenseBlock(cfg, depth=4).eval()
    x = torch.randn(1, 8, 12, 10)
    calls = []
    orig_cat = torch.cat

    def spy_cat(tensors, dim=0, *a, **kw):
        calls.append(dim)
        return orig_cat(tensors, dim, *a, **kw)

    torch.cat = spy_cat
    try:
        with torch.no_grad():
            y = blk(x)
    finally:
        torch.cat = orig_cat
    assert calls == [1, 1, 1]  # depth 4 -> 3 live concats, the last one is dead
    assert y.shape == x.shape


def test_fused_conv_torch_reference_matches_stock():
    torch = pytest.importorskip("torch")

    import reuse_core.pytorch_model as pm
    from reuse_core.fused_conv import TorchFusedConv

    torch.manual_seed(8)
    fused = TorchFusedConv()
    x = torch.randn(2, 8, 12, 10, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    skip = torch.randn(2, 16, 12, 10, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w = torch.randn(8)
    b = torch.randn(8)
    pw = torch.randn(8)
    norm = pm.InstanceNorm2d(8, affine=True).eval()
    norm.weight.data.copy_(w)
    norm.bias.data.copy_(b)
    prelu = torch.nn.PReLU(8).to(torch.bfloat16).eval()
    prelu.weight.data.copy_(pw.to(torch.bfloat16))
    with torch.no_grad():
        ref = prelu(norm(x))
        y = fused.norm_prelu(x, w, b, pw, norm.eps)
        assert y.dtype == torch.bfloat16 and y.shape == x.shape
        assert y.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(y.float(), ref.float(), atol=0.02, rtol=0.02), (y.float() - ref.float()).abs().max()
        ref_cat = torch.cat([ref, skip], dim=1)
        y_cat = fused.norm_prelu_cat(x, skip, w, b, pw, norm.eps)
        assert y_cat.shape == (2, 24, 12, 10)
        assert torch.allclose(y_cat.float(), ref_cat.float(), atol=0.02, rtol=0.02)
        assert torch.equal(y_cat[:, 8:], skip)
        # SP conv bias map: bias alternates along W by w % r
        r = 4
        bias_map = torch.randn(r, 8)
        xb = x.float()
        add = bias_map.to(torch.bfloat16).float()[torch.arange(10) % r].t().reshape(1, 8, 1, 10)
        x_eff = (xb + add).to(torch.bfloat16)
        ref_b = prelu(norm(x_eff))
        y_b = fused.norm_prelu(x, w, b, pw, norm.eps, bias_map, r)
        assert torch.allclose(y_b.float(), ref_b.float(), atol=0.02, rtol=0.02), (y_b.float() - ref_b.float()).abs().max()
        # final 1x1 conv and phase convs
        conv_w = torch.randn(1, 8, 1, 1)
        conv_b = torch.randn(1)
        ref_conv = torch.nn.functional.conv2d(ref, conv_w.to(torch.bfloat16), conv_b.to(torch.bfloat16))
        y_conv = fused.norm_prelu_conv(x, w, b, pw, norm.eps, None, 1, conv_w, conv_b)
        assert y_conv.shape == (2, 1, 12, 10)
        assert torch.allclose(y_conv.float(), ref_conv.float(), atol=0.05, rtol=0.05), (y_conv.float() - ref_conv.float()).abs().max()
        wr, br = torch.randn(1, 8, 1, 1), torch.randn(1)
        wi, bi = torch.randn(1, 8, 1, 1), torch.randn(1)
        ref_phase = torch.atan2(
            torch.nn.functional.conv2d(ref, wi.to(torch.bfloat16), bi.to(torch.bfloat16)),
            torch.nn.functional.conv2d(ref, wr.to(torch.bfloat16), br.to(torch.bfloat16)))
        y_phase = fused.norm_prelu_phase(x, w, b, pw, norm.eps, None, 1, wr, br, wi, bi)
        assert y_phase.shape == (2, 1, 12, 10)
        assert torch.allclose(torch.cos(y_phase.float()), torch.cos(ref_phase.float()), atol=0.05, rtol=0.05)
        assert torch.allclose(torch.sin(y_phase.float()), torch.sin(ref_phase.float()), atol=0.05, rtol=0.05)


def test_sp_conv_transpose_rejects_non_3_width():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm

    for width in (1, 5):
        try:
            pm.SPConvTranspose2d(8, 8, (1, width), 2)
        except ValueError as e:
            assert "kernel width 3" in str(e)
        else:
            raise AssertionError(f"expected ValueError for kernel width {width}")


def test_fused_conv_rounding_matches_cuda_stock_with_fp32_weights():
    torch = pytest.importorskip("torch")
    from reuse_core.fused_conv import TorchFusedConv

    torch.manual_seed(11)
    fused = TorchFusedConv()
    x = (torch.randn(2, 8, 12, 10) * 2.0).to(torch.bfloat16).to(memory_format=torch.channels_last)
    w = torch.randn(8) * 0.5 + 1.0
    b = torch.randn(8) * 0.2
    pw = torch.randn(8) * 0.3 + 0.25
    eps = 1e-5
    r = 4
    bias_map = torch.randn(r, 8) * 0.2
    # Stock CUDA bf16 rounding: cuDNN rounds the conv output to bf16, then the
    # bf16 bias is added in a separate add_ (fp32 opmath, one more rounding).
    k = torch.arange(10) % r
    add = bias_map.to(torch.bfloat16).float()[k].t().reshape(1, 8, 1, 10)
    x_eff = (x.float() + add).to(torch.bfloat16)
    x2 = x_eff.permute(0, 2, 3, 1).reshape(2, 120, 8)
    var, mean = torch.var_mean(x2.float(), dim=1, unbiased=False)
    scale_f = torch.rsqrt(var + eps) * w
    shift_f = b - mean * scale_f
    scale = scale_f.to(torch.bfloat16).float()
    shift = shift_f.to(torch.bfloat16).float()
    y = (x2.float() * scale.unsqueeze(1) + shift.unsqueeze(1)).to(torch.bfloat16)
    pw_bf = pw.to(torch.bfloat16).float()
    yf = y.float()
    ref = torch.where(yf > 0, yf, yf * pw_bf).to(torch.bfloat16).view(2, 12, 10, 8).permute(0, 3, 1, 2)
    out = fused.norm_prelu(x, w, b, pw, eps, bias_map, r)
    assert torch.equal(out, ref)

    def conv1(y_in, cw, cb):
        y2 = y_in.permute(0, 2, 3, 1).reshape(-1, 8).float()
        wb = cw.reshape(-1).to(torch.bfloat16).float()
        dot = (y2 * wb).sum(dim=1).to(torch.bfloat16).float()
        bb = cb.reshape(-1)[0].to(torch.bfloat16).float()
        return (dot + bb).to(torch.bfloat16).view(2, 12, 10)

    conv_w = torch.randn(1, 8, 1, 1)
    conv_b = torch.randn(1)
    ref_conv = conv1(ref, conv_w, conv_b).unsqueeze(1)
    out_conv = fused.norm_prelu_conv(x, w, b, pw, eps, bias_map, r, conv_w, conv_b)
    assert torch.equal(out_conv, ref_conv)
    wr, br = torch.randn(1, 8, 1, 1), torch.randn(1)
    wi, bi = torch.randn(1, 8, 1, 1), torch.randn(1)
    ref_phase = torch.atan2(conv1(ref, wi, bi).float(), conv1(ref, wr, br).float()).to(torch.bfloat16).unsqueeze(1)
    out_phase = fused.norm_prelu_phase(x, w, b, pw, eps, bias_map, r, wr, br, wi, bi)
    assert torch.equal(out_phase, ref_phase)


def test_cuda_fused_conv_bias_map_uses_input_device():
    torch = pytest.importorskip("torch")
    from reuse_core.fused_conv import CudaFusedConv

    dev = torch.device("cpu")
    empty = CudaFusedConv._bias_map(None, 1, dev)
    assert empty.numel() == 0 and empty.device == dev and empty.dtype == torch.float32
    bm = torch.randn(4, 8)
    out = CudaFusedConv._bias_map(bm, 4, dev)
    assert out.device == dev and torch.equal(out, bm.float())


def test_fused_inner_passes_contiguous_inputs_and_layout(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import reuse_core.fused_scan as fs

    B, D, L, N, R = 1, 8, 12, 4, 4
    seen = {}

    def conv_fn(x, w, b, activation=None):
        seen["conv"] = (x, w, b, activation)
        return x.contiguous()

    cc = types.ModuleType("causal_conv1d")
    cc.causal_conv1d_fn = conv_fn
    monkeypatch.setitem(sys.modules, "causal_conv1d", cc)
    monkeypatch.setattr(fs, "_can_fuse", lambda *a: True)

    class Ext:
        def fwd_dt(self, x, dt_x, dt_w, A, Bv, Cv, D, z, db, softplus):
            seen["fwd_dt"] = (x, dt_x, dt_w, A, Bv, Cv, D, z, db, softplus)
            return (x,)

    torch.manual_seed(12)
    xz = torch.randn(B, 2 * D, L, dtype=torch.bfloat16)
    conv_w = torch.randn(D, 1, 4, dtype=torch.bfloat16)
    conv_b = torch.randn(D, dtype=torch.bfloat16)
    xp_w = torch.randn(R + 2 * N, D, dtype=torch.bfloat16) * 0.1
    dt_w = torch.randn(D, R, dtype=torch.bfloat16) * 0.1
    out_w = torch.randn(D, D, dtype=torch.bfloat16) * 0.1
    out_b = torch.randn(D, dtype=torch.bfloat16)
    A = -torch.exp(torch.randn(D, N) * 0.1)
    Dv = torch.randn(D)
    db = torch.randn(D) * 0.1

    out = fs._fused_inner(Ext(), lambda *a, **k: None, xz, conv_w, conv_b, xp_w, dt_w,
                          out_w, out_b, A, D=Dv, delta_bias=db)
    assert out.shape == (B, L, D)
    x_in, cw, cb, act = seen["conv"]
    assert act == "silu" and cw.shape == (D, 4) and cw.is_contiguous() and cb.is_contiguous()
    x, dt_x, dt_w_arg, A_arg, Bv, Cv, D_arg, z, db_arg, softplus = seen["fwd_dt"]
    assert softplus is True
    assert dt_w_arg.dtype == torch.bfloat16 and dt_w_arg.is_contiguous()
    assert D_arg.is_contiguous() and db_arg.is_contiguous()
    assert dt_x.shape == (B, R, L) and Bv.shape == (B, 1, N, L) and Cv.shape == (B, 1, N, L)
    x_dbl = torch.matmul(xp_w, x)
    assert torch.equal(dt_x, x_dbl[:, :R])
    assert torch.equal(Bv, x_dbl[:, R:R + N].unsqueeze(1))
    assert torch.equal(Cv, x_dbl[:, -N:].unsqueeze(1))


def test_fused_conv_model_path_matches_stock():
    torch = pytest.importorskip("torch")
    import reuse_core.pytorch_model as pm
    from reuse_core.fused_conv import TorchFusedConv

    torch.manual_seed(9)
    cfg = {"model_cfg": {"hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
                         "input_channel": 2, "output_channel": 1, "num_tfmamba": 1}}
    m = pm.SEMamba(cfg).eval()
    m_f = pm.SEMamba(cfg).eval()
    m_f.load_state_dict(m.state_dict(), strict=True)
    for mod in (m_f.dense_encoder, m_f.mask_decoder, m_f.phase_decoder):
        mod.to(memory_format=torch.channels_last)
        mod.set_fused(TorchFusedConv())
    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        e = m.dense_encoder(x)
        e_f = m_f.dense_encoder(x.to(memory_format=torch.channels_last))
        assert e_f.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(e.float(), e_f.float(), atol=0.05, rtol=0.05), (e.float() - e_f.float()).abs().max()
        z = torch.randn(1, 8, 12, 10).to(torch.bfloat16).to(memory_format=torch.channels_last)
        mo, mo_f = m.mask_decoder(z), m_f.mask_decoder(z)
        assert mo_f.shape == mo.shape == (1, 1, 20, 48)
        assert mo_f.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(mo.float(), mo_f.float(), atol=0.05, rtol=0.05), (mo.float() - mo_f.float()).abs().max()
        po, po_f = m.phase_decoder(z), m_f.phase_decoder(z)
        assert po_f.shape == po.shape == (1, 1, 20, 48)
        # phase wraps at +-pi: compare cos/sin
        assert torch.allclose(torch.cos(po.float()), torch.cos(po_f.float()), atol=0.1, rtol=0.1)
        assert torch.allclose(torch.sin(po.float()), torch.sin(po_f.float()), atol=0.1, rtol=0.1)


def test_cuda_fused_conv_falls_back_on_cpu():
    torch = pytest.importorskip("torch")
    from reuse_core.fused_conv import CudaFusedConv

    class Boom:
        def norm_prelu(self, *a):
            raise AssertionError("extension must not be called for CPU tensors")

        def norm_prelu_cat(self, *a):
            raise AssertionError("extension must not be called for CPU tensors")

        def norm_prelu_conv(self, *a):
            raise AssertionError("extension must not be called for CPU tensors")

        def norm_prelu_phase(self, *a):
            raise AssertionError("extension must not be called for CPU tensors")

    fused = CudaFusedConv(Boom())
    x = torch.randn(1, 8, 6, 5, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    skip = torch.randn(1, 8, 6, 5, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    w = torch.ones(8)
    b = torch.zeros(8)
    pw = torch.full((8,), 0.25)
    y = fused.norm_prelu(x, w, b, pw, 1e-5)
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    y_cat = fused.norm_prelu_cat(x, skip, w, b, pw, 1e-5)
    assert y_cat.shape == (1, 16, 6, 5)
    cw, cb = torch.randn(1, 8, 1, 1), torch.randn(1)
    y_conv = fused.norm_prelu_conv(x, w, b, pw, 1e-5, None, 1, cw, cb)
    assert y_conv.shape == (1, 1, 6, 5)
    y_ph = fused.norm_prelu_phase(x, w, b, pw, 1e-5, None, 1, cw, cb, cw, cb)
    assert y_ph.shape == (1, 1, 6, 5)


# ---------------------------------------------------------------- context chunks
def _ctx_plan(n, sr=1000, window_s=30.0, context_s=2.0, full_edges=True, env=None):
    from reuse_core import chunking

    return chunking.plan_context_windows(
        np.zeros(0) if env is None else env, sr, n, window_s=window_s,
        context_s=context_s, full_edges=full_edges)


def test_context_chunking_importable():
    from reuse_core import chunking

    assert callable(chunking.plan_context_windows)
    assert callable(chunking.run_context_ola)
    assert callable(chunking.context_seconds)
    assert chunking.context_seconds(30.0) == 4.0
    assert chunking.context_seconds(6.0) == 1.5


def test_context_plan_keeps_contiguous_regions_and_full_edge_windows():
    sr, n = 1000, 60 * 1000
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
    assert [(w.keep_start, w.keep_end) for w in wins] == [
        (0, 17000), (17000, 43000), (43000, 60000)]
    # full-length edge windows: [0, W] and [n - W, n]
    assert (wins[0].start, wins[0].end) == (0, 30000)
    assert (wins[1].start, wins[1].end) == (15000, 45000)
    assert (wins[-1].start, wins[-1].end) == (30000, 60000)
    # every kept region is inside its chunk input; the middle chunk has
    # exactly C seconds of context on each side
    for w in wins:
        assert w.start <= w.keep_start and w.end >= w.keep_end
        assert w.end - w.start <= 30000
    mid = wins[1]
    assert mid.keep_start - mid.start == 2000 and mid.end - mid.keep_end == 2000


def test_context_plan_single_window_and_short_file():
    wins = _ctx_plan(20 * 1000, 1000, window_s=30.0, context_s=2.0)
    assert len(wins) == 1
    w = wins[0]
    assert (w.start, w.end, w.keep_start, w.keep_end) == (0, 20000, 0, 20000)
    wins = _ctx_plan(30 * 1000, 1000, window_s=30.0, context_s=2.0)
    assert len(wins) == 1 and wins[0].end == 30000


def test_context_plan_just_over_one_window_and_two_windows():
    sr = 1000
    for n, count in ((30_001, 2), (31_000, 2), (52_000, 2), (60_000, 3), (60_001, 3)):
        wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
        assert len(wins) == count, (n, len(wins))
        assert wins[0].keep_start == 0 and wins[-1].keep_end == n
        for a, b in zip(wins, wins[1:]):
            assert a.keep_end == b.keep_start
        for w in wins:
            assert 0 <= w.start < w.end <= n
            assert w.end - w.start <= 30 * sr


def test_context_plan_validation():
    from reuse_core import chunking

    with pytest.raises(ValueError, match="window must be positive"):
        chunking.plan_context_windows(np.zeros(0), 1000, 1000, window_s=0.0)
    with pytest.raises(ValueError, match="context must be >= 0"):
        chunking.plan_context_windows(np.zeros(0), 1000, 1000, context_s=-1.0)
    with pytest.raises(ValueError, match="less than half the window"):
        chunking.plan_context_windows(np.zeros(0), 1000, 1000, window_s=10.0, context_s=5.0)


def test_context_plan_silence_skip_marks_only_silent_chunks():
    sr = 1000
    env = np.full(600, 10 ** (-60 / 20), dtype=np.float32)
    env[300:] = 10 ** (-10 / 20)  # speech starts at 30 s
    wins = _ctx_plan(60 * sr, sr, window_s=30.0, context_s=2.0, env=env)
    assert wins[0].skip is True  # input [0, 30] is quiet
    assert wins[1].skip is False  # input [15, 45] includes speech
    assert wins[2].skip is False  # input [30, 60] is speech


def test_context_ola_identity_and_doubler_reconstruct_exactly():
    from reuse_core import chunking

    sr, n = 1000, 60 * 1000
    rng = np.random.default_rng(0)
    inp = (rng.standard_normal(n) * 0.1).astype(np.float32)
    for W, C, F in [(30, 2, 4), (30, 1, 2), (30, 5, 10), (30, 2, 0), (30, 2, 0.1),
                    (20, 1, 2), (10, 1, 2), (30, 0, 0), (6, 1.5, 3)]:
        wins = _ctx_plan(n, sr, window_s=W, context_s=C)
        out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
        chunking.run_context_ola(inp, out, sr, wins, lambda x, s: x, crossfade_s=F)
        assert float(np.max(np.abs(np.asarray(out) - inp))) < 1e-5, (W, C, F)
        chunking.run_context_ola(inp, out, sr, wins, lambda x, s: x * 2.0, crossfade_s=F)
        assert float(np.max(np.abs(np.asarray(out) - 2.0 * inp))) < 1e-5, (W, C, F)
        del out


def test_context_ola_weights_sum_to_one_everywhere():
    from reuse_core import chunking

    sr, n = 1000, 60 * 1000
    for C, F in [(2.0, 4.0), (2.0, 0.0), (1.0, 2.0), (5.0, 10.0), (2.0, 0.1), (0.0, 0.0)]:
        wins = _ctx_plan(n, sr, window_s=30.0, context_s=C)
        Fs = int(round(F * sr))
        total = np.zeros(n, dtype=np.float32)
        for w in wins:
            lo, hi, wt = chunking._window_weight(w, n, Fs)
            total[lo:hi] += wt
        assert np.allclose(total, 1.0, atol=1e-5), (C, F, float(total.min()), float(total.max()))


def test_context_ola_single_window_is_flat():
    from reuse_core import chunking

    sr, n = 1000, 20 * 1000
    inp = np.linspace(-0.2, 0.2, n, dtype=np.float32)
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
    chunking.run_context_ola(inp, out, sr, wins, lambda x, s: x, crossfade_s=4.0)
    assert float(np.max(np.abs(np.asarray(out) - inp))) < 1e-6
    del out


def test_context_ola_silence_skip_never_calls_the_enhancer():
    from reuse_core import chunking

    sr, n = 1000, 60 * 1000
    inp = np.full(n, 0.001, dtype=np.float32)
    env = np.zeros(60, dtype=np.float32)
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0, env=env)
    assert all(w.skip for w in wins)
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
    chunking.run_context_ola(inp, out, sr, wins,
                             lambda x, s: (_ for _ in ()).throw(AssertionError("called")),
                             crossfade_s=4.0)
    assert float(np.max(np.abs(np.asarray(out) - inp))) < 1e-6
    del out


def test_context_ola_progress_is_monotonic_and_bounded():
    from reuse_core import chunking

    sr, n = 1000, 60 * 1000
    inp = np.zeros(n, dtype=np.float32)
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
    seen = []
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
    chunking.run_context_ola(inp, out, sr, wins, lambda x, s: x, crossfade_s=4.0,
                             progress=seen.append)
    assert seen == sorted(seen) and seen[0] > 0 and seen[-1] == 1.0
    assert all(0.0 <= p <= 1.0 for p in seen)
    del out


def test_context_ola_handles_short_and_long_enhancer_outputs():
    from reuse_core import chunking

    sr, n = 1000, 60 * 1000
    inp = np.full(n, 0.1, dtype=np.float32)
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
    chunking.run_context_ola(inp, out, sr, wins, lambda x, s: x[:-10], crossfade_s=4.0)
    assert np.allclose(np.asarray(out)[:-10], 0.1, atol=1e-5)  # tail zero-padded
    chunking.run_context_ola(inp, out, sr, wins, lambda x, s: np.concatenate([x, x[:10]]),
                             crossfade_s=4.0)
    assert np.allclose(np.asarray(out), 0.1, atol=1e-5)
    del out


def test_context_ola_writes_into_a_strided_stereo_view():
    from reuse_core import chunking

    sr, n = 1000, 40 * 1000
    rng = np.random.default_rng(1)
    inp = (rng.standard_normal((n, 2)) * 0.1).astype(np.float32)
    wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=(n, 2))
    for c in range(2):
        chunking.run_context_ola(inp[:, c], out[:, c], sr, wins, lambda x, s: x * 2.0,
                                 crossfade_s=4.0)
    assert np.allclose(np.asarray(out), 2.0 * inp, atol=1e-5)
    del out


def test_context_ola_uses_the_shared_temp_prefix(tmp_path, monkeypatch):
    from reuse_core import chunking

    seen = []
    real_mkstemp = chunking.tempfile.mkstemp

    def spy(*args, **kwargs):
        seen.append(kwargs.get("prefix"))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(chunking.tempfile, "mkstemp", spy)
    inp = np.zeros(16, dtype=np.float32)
    out = np.memmap(tmp_path / "out.raw", dtype=np.float32, mode="w+", shape=16)
    chunking.run_context_ola(inp, out, 8000, [chunking.CWindow(0, 16, 0, 16)],
                             lambda x, sr: x, crossfade_s=0.0)
    assert seen == ["reuse_wsum_"]


def test_context_weights_unity_accepts_plans_and_rejects_gaps():
    from reuse_core import chunking

    sr = 1000
    for n in (20_000, 30_000, 30_001, 52_000, 60_000, 60_001, 599_000):
        wins = _ctx_plan(n, sr, window_s=30.0, context_s=2.0)
        H = wins[0].keep_end - wins[0].keep_start
        F = min(int(round(4.0 * sr)), H) if len(wins) > 1 else 0
        assert chunking.context_weights_unity(wins, n, F), n
    wins = _ctx_plan(60_000, sr, window_s=30.0, context_s=2.0)
    assert not chunking.context_weights_unity([], 60_000, 0)
    assert not chunking.context_weights_unity(wins, 60_001, 4000)  # uncovered tail
    assert not chunking.context_weights_unity(wins, 60_000, 30_000)  # F > hop
    gapped = [wins[0], chunking.CWindow(wins[1].start, wins[1].end,
                                        wins[1].keep_start + 1, wins[1].keep_end)]
    assert not chunking.context_weights_unity(gapped, 60_000, 4000)
    assert not chunking.context_weights_unity(wins, 0, 4000)


def test_mag_phase_stft_np_pads_short_inputs_with_zeros(monkeypatch):
    """Short inputs must use torch's constant (zero) padding, not edge padding."""
    import sys
    import types

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.delitem(sys.modules, "reuse_core.stft", raising=False)
    try:
        from reuse_core.stft import mag_phase_stft_np, scaled_stft_cfg

        sr = 16000
        n_fft, hop, win = scaled_stft_cfg(sr)
        window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)).astype(np.float32)
        rng = np.random.default_rng(0)
        for n in (10, 319, 320, 321, 640, 1000):
            y = rng.standard_normal(n).astype(np.float32)
            mode = "reflect" if n > win // 2 else "constant"
            ypad = np.pad(y, win // 2, mode=mode)
            n_frames = 1 + (len(ypad) - win) // hop
            frames = np.stack([ypad[i * hop:i * hop + win] for i in range(n_frames)])
            spec = np.fft.rfft(frames * window, n=n_fft, axis=-1).T
            mag, pha = mag_phase_stft_np(y, sr)
            assert np.allclose(mag, np.log1p(np.abs(spec)).astype(np.float32), atol=1e-5), n
            assert np.allclose(pha, np.angle(spec).astype(np.float32), atol=1e-5), n
    finally:
        sys.modules.pop("reuse_core.stft", None)


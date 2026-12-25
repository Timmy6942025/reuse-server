"""Tests for the alternative SSM scan-path prototypes (experiments/ssm_alt)."""
from __future__ import annotations

import pytest

def _model_classes():
    pytest.importorskip("torch")
    from reuse_core.pytorch_model import MambaBlock, SEMamba
    return MambaBlock, SEMamba


def _cfg():
    return {
        "model_cfg": {
            "hid_feature": 8, "d_state": 4, "d_conv": 4, "expand": 2,
            "num_tfmamba": 1, "input_channel": 2, "output_channel": 1,
            "mapping": True, "nonlinear": "None", "norm_epsilon": 1e-5,
            "beta": 2.0, "compress_factor": "relu_log1p", "inner_mamba_nlayer": 1,
        },
        "stft_cfg": {"hop_size": 40, "n_fft": 320, "sampling_rate": 8000, "sfi": True, "win_size": 320},
    }


def test_fold_weights_algebra_bf16():
    torch = pytest.importorskip("torch")
    from experiments.ssm_alt.prototype import _folded_gemm, fold_weights
    MambaBlock, _ = _model_classes()

    torch.manual_seed(0)
    blk = MambaBlock(8, _cfg(), scan_mode="loop").to(torch.bfloat16)
    B, L, D = 2, 12, 8
    out_z_fw = torch.randn(B, 16, L, dtype=torch.bfloat16)
    out_z_bw = torch.randn(B, 16, L, dtype=torch.bfloat16)
    res = torch.randn(B, L, D)
    with torch.no_grad():
        w_fw = blk.forward_blocks.out_proj.weight
        w_bw = blk.backward_blocks.out_proj.weight
        w_out = blk.output_proj.weight
        b_out = blk.output_proj.bias
        out_fw = out_z_fw.transpose(1, 2) @ w_fw.t()
        out_bw = torch.flip(out_z_bw.transpose(1, 2) @ w_bw.t(), dims=[1])
        cat = torch.cat([out_fw + res.to(torch.bfloat16), out_bw + res.to(torch.bfloat16)], dim=-1)
        y_prod = cat @ w_out.t() + b_out
        fw = fold_weights(blk, dtype=torch.bfloat16)
        y_fold = _folded_gemm(out_z_fw, out_z_bw, res, fw, L)
    diff = (y_prod.float() - y_fold.float()).abs().max()
    assert diff < 0.05, diff


def test_fold_weights_shapes_and_values():
    torch = pytest.importorskip("torch")
    from experiments.ssm_alt.prototype import fold_weights
    MambaBlock, _ = _model_classes()

    torch.manual_seed(1)
    blk = MambaBlock(8, _cfg(), scan_mode="loop")
    fw = fold_weights(blk, dtype=torch.float32)
    w_out = blk.output_proj.weight
    assert fw["w_fw"].shape == (8, 16)
    assert fw["w_bw"].shape == (8, 16)
    assert fw["w_res"].shape == (8, 8)
    assert torch.allclose(fw["w_fw"], w_out[:, :8] @ blk.forward_blocks.out_proj.weight)
    assert torch.allclose(fw["w_bw"], w_out[:, 8:] @ blk.backward_blocks.out_proj.weight)
    assert torch.allclose(fw["w_res"], w_out[:, :8] + w_out[:, 8:])
    assert torch.allclose(fw["bias"], blk.output_proj.bias)


def test_patch_and_unpatch_model():
    torch = pytest.importorskip("torch")
    from experiments.ssm_alt.prototype import patch_model, unpatch_model
    _, SEMamba = _model_classes()

    model = SEMamba(_cfg())
    mb = model.TSMamba[0].time_mamba
    orig = mb.forward_fused
    patched = patch_model(model, "fold")
    assert len(patched) == 2  # time + freq
    assert mb.forward_fused != orig
    unpatch_model(model)
    assert mb.forward_fused.__func__ is orig.__func__


def test_alt_ext_missing_returns_none(monkeypatch):
    pytest.importorskip("torch")
    import experiments.ssm_alt.prototype as proto

    monkeypatch.setattr(proto, "_alt_ext", None)
    monkeypatch.setenv("REUSE_SSM_ALT_SO", "/nonexistent/reuse_ssm_alt.so")
    assert proto._load_alt_ext() is None

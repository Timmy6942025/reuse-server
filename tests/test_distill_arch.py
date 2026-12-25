"""Tests for the architecture/distillation lane's slicing and metrics helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_metrics_si_sdr_and_lsd():
    from experiments.distill.metrics import lsd, si_sdr
    sr = 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr))[:, None]
    assert si_sdr(x, x) > 100
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    s = si_sdr(noisy, x)
    assert 30 < s < 50, s
    assert lsd(x, x) < 1e-6
    d = lsd(noisy, x)
    assert 0 < d < 60, d
    louder = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape)
    assert lsd(noisy, x) < lsd(louder, x)


def _tiny_cfg():
    return {
        "model_cfg": {
            "beta": 2.0, "compress_factor": "relu_log1p", "d_conv": 4, "d_state": 4,
            "expand": 2, "hid_feature": 8, "inner_mamba_nlayer": 1, "input_channel": 2,
            "mapping": True, "nonlinear": "None", "norm_epsilon": 1e-5,
            "num_tfmamba": 2, "output_channel": 1,
        },
        "stft_cfg": {"hop_size": 40, "n_fft": 320, "sampling_rate": 8000, "sfi": True,
                     "win_size": 320},
    }


def _tiny_model(cfg, sd=None):
    torch = pytest.importorskip("torch")
    from reuse_core.pytorch_model import SEMamba
    m = SEMamba(cfg, scan_mode="assoc")
    if sd is not None:
        m.load_state_dict(sd, strict=True)
    return m.eval()


def test_prune_variants_load_and_run():
    torch = pytest.importorskip("torch")
    from experiments.distill.arch import VARIANTS, prune_state_dict, scan_work
    cfg = _tiny_cfg()
    base = _tiny_model(cfg)
    sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    specs = {
        "keep": {"keep_blocks": [0]},
        "repeat": {"keep_blocks": [0], "repeat": 2},
        "dinner": {"d_inner": 8},
        "dstate": {"d_state": 2},
        "hid": {"hid": 4},
        "combo": {"keep_blocks": [1], "d_inner": 8, "d_state": 2},
    }
    mag = torch.randn(1, 6, 10)
    pha = torch.randn(1, 6, 10)
    for name, spec in specs.items():
        ncfg, nsd = prune_state_dict(sd, cfg, spec)
        assert all(v.is_contiguous() for v in nsd.values()), name
        m = _tiny_model(ncfg, nsd)
        with torch.no_grad():
            om, op, _ = m(mag, pha)
        assert om.shape == (1, 6, 10), (name, om.shape)
        assert torch.isfinite(om).all() and torch.isfinite(op).all(), name
    assert scan_work(cfg)["scan_state_ratio"] == 1.0
    assert scan_work(prune_state_dict(sd, cfg, {"keep_blocks": [0]})[0])["scan_state_ratio"] == 0.5
    assert "blocks15" in VARIANTS and "tied15x2" in VARIANTS


def test_prune_rejects_bad_widths():
    torch = pytest.importorskip("torch")
    from experiments.distill.arch import prune_state_dict
    cfg = _tiny_cfg()
    sd = {k: v.detach().clone() for k, v in _tiny_model(cfg).state_dict().items()}
    with pytest.raises(ValueError):
        prune_state_dict(sd, cfg, {"hid": 3})
    with pytest.raises(ValueError):
        prune_state_dict(sd, cfg, {"d_inner": 12})

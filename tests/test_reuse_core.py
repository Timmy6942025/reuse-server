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

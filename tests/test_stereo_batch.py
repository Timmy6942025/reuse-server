"""Stereo channel-batching candidate vs production pipeline (ffmpeg only, no GPU).

`experiments/stereo_batch/candidate.py` batches a stereo file's channels into
one model forward per window. These tests use a deterministic fake enhancer
(no torch) to check that the batched OLA engine, start padding, dual-mono
fallback and crop path produce exactly the same samples as production's
per-channel path, and that the enhancer is called once per window with all
channels.
"""
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "stereo_batch"))

from pipeline import process_audio  # noqa: E402

import candidate  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)

SR = 16000


class FakeEnhancer:
    """Deterministic per-sample enhancer; batch-independent like the model."""

    def __init__(self):
        self.calls = []
        self.batch_calls = []

    def __call__(self, wav, sr):
        self.calls.append((len(wav), sr))
        x = np.asarray(wav, dtype=np.float32)
        return (np.tanh(x * 1.5) * 0.8 + 0.01).astype(np.float32)


def fake_enhance_batch(enh, chunks, sr):
    enh.batch_calls.append([len(c) for c in chunks])
    return [enh(c, sr) for c in chunks]


def make_wav(path: Path, seconds=2.5, channels=2, sr=SR, quiet_intro=False, dual_mono=False):
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    left = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    right = (0.25 * np.sin(2 * np.pi * 660.0 * t + 0.3)).astype(np.float32)
    if quiet_intro:
        k = int(0.4 * sr)
        left[:k] *= 0.01
        right[:k] *= 0.01
    if channels == 1:
        data = left[:, None]
    elif dual_mono:
        data = np.stack([left, left], axis=1)
    else:
        data = np.stack([left, right], axis=1)
    pcm = np.clip(np.round(data * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(pcm).tobytes())
    return path


def read_wav(path: Path):
    blob = Path(path).read_bytes()
    assert blob[:4] == b"RIFF"
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(blob):
        cid = blob[pos:pos + 4]
        size = int.from_bytes(blob[pos + 4:pos + 8], "little")
        body = blob[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag = int.from_bytes(body[0:2], "little")
            ch = int.from_bytes(body[2:4], "little")
            sr = int.from_bytes(body[4:8], "little")
            bits = int.from_bytes(body[14:16], "little")
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    assert fmt is not None and data is not None
    tag, ch, sr, bits = fmt
    assert tag == 3 and bits == 32, fmt
    arr = np.frombuffer(data, dtype="<f4").reshape(-1, ch)
    return sr, arr


def run_both(tmp_path, wav, **kw):
    enh = FakeEnhancer()
    prod = tmp_path / "prod.wav"
    cand = tmp_path / "cand.wav"
    process_audio(enh, wav.read_bytes(), ".wav", SR, out_path=str(prod), out_fmt="wav", **kw)
    prod_calls = len(enh.calls)
    enh.calls.clear()
    enh.batch_calls.clear()
    old = candidate.enhance_batch
    candidate.enhance_batch = fake_enhance_batch
    try:
        candidate.process_audio_batched(enh, wav.read_bytes(), ".wav", SR,
                                        out_path=str(cand), out_fmt="wav", **kw)
    finally:
        candidate.enhance_batch = old
    return prod, cand, prod_calls, enh


def test_batched_stereo_matches_production_context(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=2)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.0, silence_skip=True)
    sr_p, a = read_wav(prod)
    sr_c, b = read_wav(cand)
    assert sr_p == sr_c == SR
    assert a.shape == b.shape and a.shape[1] == 2
    assert np.array_equal(a, b)
    # production calls the model once per window per channel; the candidate
    # calls it once per window with both channels in one batch
    assert prod_calls == 2 * len(enh.batch_calls)
    assert all(len(c) == 2 for c in enh.batch_calls)


def test_batched_stereo_matches_production_hann(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=2)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.5, silence_skip=True)
    _, a = read_wav(prod)
    _, b = read_wav(cand)
    assert np.array_equal(a, b)
    assert prod_calls == 2 * len(enh.batch_calls)


def test_batched_start_pad_matches_production(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=2, quiet_intro=True)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.0, silence_skip=True)
    _, a = read_wav(prod)
    _, b = read_wav(cand)
    assert np.array_equal(a, b)
    # the first batched call is the padded one: both channels get the pad
    first = enh.batch_calls[0]
    assert len(first) == 2 and first[0] == first[1]


def test_batched_mono_uses_production_path(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=1)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.0, silence_skip=True)
    _, a = read_wav(prod)
    _, b = read_wav(cand)
    assert np.array_equal(a, b)
    assert enh.batch_calls == []
    assert prod_calls == len(enh.calls)


def test_batched_dual_mono_matches_production(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=2, dual_mono=True)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.0, silence_skip=True)
    _, a = read_wav(prod)
    _, b = read_wav(cand)
    assert np.array_equal(a, b)
    assert enh.batch_calls == []  # dual mono is one signal: no batch needed


def test_batched_crop_matches_production(tmp_path):
    wav = make_wav(tmp_path / "in.wav", channels=2, seconds=3.0)
    prod, cand, prod_calls, enh = run_both(
        tmp_path, wav, window=1.0, hop=0.0, silence_skip=True, start=0.5, end=2.0)
    _, a = read_wav(prod)
    _, b = read_wav(cand)
    assert np.array_equal(a, b)
    assert prod_calls == 2 * len(enh.batch_calls)


def test_enhance_batch_single_chunk_calls_enhancer():
    enh = FakeEnhancer()
    x = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
    out = candidate.enhance_batch(enh, [x], SR)
    assert len(out) == 1
    assert enh.calls == [(128, SR)]
    assert np.array_equal(out[0], FakeEnhancer()(x, SR))

"""Audio I/O and STFT regression coverage (reuse_core.audio, reuse_core.stft)."""
from __future__ import annotations

import sys
import types
import warnings

import numpy as np
import pytest

from reuse_core import audio


def _stft(monkeypatch):
    """Import reuse_core.stft without requiring torch for the numpy helpers."""
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
        sys.modules.pop("reuse_core.stft", None)
    import reuse_core.stft as mod

    return mod


def _sf():
    return pytest.importorskip("soundfile")


def _tone(sr: int, seconds: float, freq: float = 440.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(sr * seconds))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


# --------------------------------------------------------------------- STFT
def test_scaled_stft_cfg_standard_rates(monkeypatch):
    stft = _stft(monkeypatch)
    expected = {
        8000: (320, 40, 320),
        16000: (640, 80, 640),
        22050: (882, 110, 882),
        24000: (960, 120, 960),
        32000: (1280, 160, 1280),
        44100: (1764, 220, 1764),
        48000: (1920, 240, 1920),
    }
    for sr, cfg in expected.items():
        n_fft, hop, win = stft.scaled_stft_cfg(sr)
        assert (n_fft, hop, win) == cfg, sr
    for sr in (11025, 16000, 22050, 44100, 48000):
        n_fft, hop, win = stft.scaled_stft_cfg(sr)
        assert n_fft % 2 == 0 and hop % 2 == 0 and win % 2 == 0
        assert win == n_fft
        assert abs(sr / hop - 200.0) < 4.0


def test_stft_istft_roundtrip_numpy(monkeypatch):
    stft = _stft(monkeypatch)
    rng = np.random.default_rng(7)
    for sr in (16000, 48000):
        _, hop, win = stft.scaled_stft_cfg(sr)
        for n in (0, 1, 7, win // 2, win, win + hop + 3, 3 * win + 17):
            y = (0.5 * rng.standard_normal(n)).astype(np.float32)
            mag, pha = stft.mag_phase_stft_np(y, sr)
            expect_frames = 0 if n == 0 else 1 + n // hop
            assert mag.shape == pha.shape == (win // 2 + 1, expect_frames), (sr, n)
            rec = stft.mag_phase_istft_np(mag, pha, sr, length=n)
            assert rec.shape == (n,) and rec.dtype == np.float32
            if n:
                assert np.max(np.abs(rec - y)) < 1e-4, (sr, n)


def test_istft_default_length_padding_and_zero_frames(monkeypatch):
    stft = _stft(monkeypatch)
    sr = 16000
    _, hop, win = stft.scaled_stft_cfg(sr)
    y = np.zeros(3 * win + 17, dtype=np.float32)
    mag, pha = stft.mag_phase_stft_np(y, sr)
    n_frames = mag.shape[1]
    assert stft.mag_phase_istft_np(mag, pha, sr).shape == ((n_frames - 1) * hop,)
    assert stft.mag_phase_istft_np(mag, pha, sr, length=10).shape == (10,)
    longer = stft.mag_phase_istft_np(mag, pha, sr, length=n_frames * hop + 50)
    assert longer.shape == (n_frames * hop + 50,)
    assert np.all(longer[(n_frames - 1) * hop:] == 0)

    em = np.zeros((win // 2 + 1, 0), np.float32)
    assert stft.mag_phase_istft_np(em, em, sr).shape == (0,)
    assert stft.mag_phase_istft_np(em, em, sr, length=0).shape == (0,)
    assert stft.mag_phase_istft_np(em, em, sr, length=32).shape == (32,)
    assert np.all(stft.mag_phase_istft_np(em, em, sr, length=32) == 0)


def test_stft_short_input_matches_zero_padding(monkeypatch):
    stft = _stft(monkeypatch)
    sr = 16000
    n_fft, hop, win = stft.scaled_stft_cfg(sr)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)).astype(np.float32)
    rng = np.random.default_rng(3)
    for n in (1, 2, win // 2 - 1, win // 2, win // 2 + 1):
        y = rng.standard_normal(n).astype(np.float32)
        mode = "reflect" if n > win // 2 else "constant"
        ypad = np.pad(y, win // 2, mode=mode)
        n_frames = 1 + len(y) // hop
        frames = np.stack([ypad[i * hop:i * hop + win] for i in range(n_frames)])
        spec = np.fft.rfft(frames * window, n=n_fft, axis=-1).T
        mag, pha = stft.mag_phase_stft_np(y, sr)
        assert np.allclose(mag, np.log1p(np.abs(spec)), atol=1e-5), n
        assert np.allclose(pha, np.angle(spec), atol=1e-5), n


def test_istft_clamps_negative_model_magnitude(monkeypatch):
    stft = _stft(monkeypatch)
    sr = 16000
    _, hop, win = stft.scaled_stft_cfg(sr)
    shape = (win // 2 + 1, 5)
    mag = np.full(shape, -3.0, dtype=np.float32)
    pha = np.zeros(shape, dtype=np.float32)
    out = stft.mag_phase_istft_np(mag, pha, sr, length=5 * hop)
    assert np.all(out == 0)
    pos = stft.mag_phase_istft_np(np.full(shape, 0.5, np.float32), pha, sr, length=5 * hop)
    assert np.any(pos != 0)


# ------------------------------------------------------------------ decoding
def test_decode_pcm_bit_depths_and_float_wav(tmp_path):
    sf = _sf()
    sr = 16000
    x = _tone(sr, 0.5)
    for subtype, tol in (("PCM_16", 1e-4), ("PCM_24", 1e-6), ("FLOAT", 1e-6)):
        src = tmp_path / f"{subtype}.wav"
        sf.write(src, x, sr, subtype=subtype)
        info = audio.probe(src)
        assert info.sample_rate == sr and info.channels == 1
        assert abs(info.duration_s - 0.5) < 1e-3
        raw = tmp_path / f"{subtype}.raw"
        dec_info, env, n = audio.decode_to_raw(src, raw, sr)
        y = np.fromfile(raw, dtype=np.float32)
        assert dec_info.sample_rate == sr and dec_info.channels == 1
        assert n == len(y) == sr // 2
        assert np.max(np.abs(y - x)) < tol, subtype
        assert env.shape == (5,) and np.all(np.isfinite(env))


def test_decode_odd_channel_counts(tmp_path):
    sf = _sf()
    sr = 8000
    t = np.arange(sr) / sr
    channels = np.stack([
        0.3 * np.sin(2 * np.pi * 220 * t),
        0.3 * np.sin(2 * np.pi * 330 * t),
        0.3 * np.sin(2 * np.pi * 440 * t),
    ], axis=1)
    src = tmp_path / "three.wav"
    sf.write(src, channels, sr, subtype="FLOAT")
    info = audio.probe(src)
    assert info.channels == 3

    raw_mono = tmp_path / "mono.raw"
    _, env, n = audio.decode_to_raw(src, raw_mono, sr, channels=1)
    mono = np.fromfile(raw_mono, dtype=np.float32)
    assert n == sr and mono.shape == (sr,)
    assert np.max(np.abs(mono - channels.mean(axis=1))) < 1e-5

    raw_three = tmp_path / "three.raw"
    _, env3, n3 = audio.decode_to_raw(src, raw_three, sr, channels=3)
    kept = np.fromfile(raw_three, dtype=np.float32).reshape(-1, 3)
    assert n3 == sr and kept.shape == (sr, 3)
    assert np.max(np.abs(kept - channels)) < 1e-5
    # the mono envelope tracks the mono mixdown, the N-channel envelope the
    # cross-channel RMS of what was written
    mono_rms = np.sqrt(np.mean(channels.mean(axis=1).reshape(-1, 800) ** 2, axis=1))
    chan_rms = np.sqrt(np.mean((channels.reshape(-1, 800, 3) ** 2).mean(axis=2), axis=1))
    assert np.allclose(env, mono_rms, atol=1e-4)
    assert np.allclose(env3, chan_rms, atol=1e-4)


def test_decode_dual_mono_and_antiphase_stereo(tmp_path):
    sf = _sf()
    sr = 8000
    t = np.arange(sr) / sr
    s = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float64)

    dual = tmp_path / "dual.wav"
    sf.write(dual, np.stack([s, s], axis=1), sr, subtype="FLOAT")
    _, _, n2 = audio.decode_to_raw(dual, tmp_path / "d2.raw", sr, channels=2)
    _, env1, n1 = audio.decode_to_raw(dual, tmp_path / "d1.raw", sr, channels=1)
    two = np.fromfile(tmp_path / "d2.raw", dtype=np.float32).reshape(-1, 2)
    one = np.fromfile(tmp_path / "d1.raw", dtype=np.float32)
    assert n1 == n2 == sr
    assert np.max(np.abs(two - s[:, None])) < 1e-5
    assert np.max(np.abs(one - s)) < 1e-5
    assert np.allclose(env1, np.sqrt(np.mean(s.reshape(-1, 800) ** 2, axis=1)), atol=1e-4)

    anti = tmp_path / "anti.wav"
    sf.write(anti, np.stack([s, -s], axis=1), sr, subtype="FLOAT")
    _, env_anti2, _ = audio.decode_to_raw(anti, tmp_path / "a2.raw", sr, channels=2)
    anti2 = np.fromfile(tmp_path / "a2.raw", dtype=np.float32).reshape(-1, 2)
    _, env_anti1, _ = audio.decode_to_raw(anti, tmp_path / "a1.raw", sr, channels=1)
    anti1 = np.fromfile(tmp_path / "a1.raw", dtype=np.float32)
    # envelope must track the cross-channel RMS, not the cancelling mixdown
    assert np.allclose(env_anti2, np.sqrt(np.mean(s.reshape(-1, 800) ** 2, axis=1)), atol=1e-4)
    assert np.max(np.abs(anti1)) < 1e-5
    assert np.max(np.abs(anti2)) > 0.1
    assert np.allclose(anti2[:, 0], -anti2[:, 1], atol=1e-5)
    assert np.all(env_anti1 < 1e-5)


def test_decode_nonfinite_input_keeps_envelope_finite(tmp_path):
    """Non-finite float samples stay in the raw PCM (the pipeline's peak
    limiter zeroes them) but must not turn the RMS envelope into NaN."""
    sf = _sf()
    sr = 8000
    mono = np.array([0.1, np.nan, np.inf, -np.inf] * 100 + [0.2], dtype=np.float32)
    src = tmp_path / "nan_mono.wav"
    sf.write(src, mono, sr, subtype="FLOAT")
    raw = tmp_path / "nan_mono.raw"
    _, env, n = audio.decode_to_raw(src, raw, sr)
    y = np.fromfile(raw, dtype=np.float32)
    assert n == len(mono) and y.shape == mono.shape
    assert np.all(np.isfinite(env)) and env.shape == (1,)
    assert y[0] == pytest.approx(0.1, abs=1e-5)
    assert y[1:4].tolist()[0] != y[1:4].tolist()[0]  # NaN survives untouched
    assert y[-1] == pytest.approx(0.2, abs=1e-5)
    expected = np.sqrt((np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0) ** 2).mean())
    assert env[0] == pytest.approx(float(expected), abs=1e-4)

    stereo = np.stack([
        np.array([np.nan, 0.5, -np.inf, 0.25] * 20, dtype=np.float32),
        np.array([0.5, np.nan, 0.25, np.inf] * 20, dtype=np.float32),
    ], axis=1)
    src2 = tmp_path / "nan_stereo.wav"
    sf.write(src2, stereo, sr, subtype="FLOAT")
    raw1 = tmp_path / "nan_stereo.raw"
    _, env1, n1 = audio.decode_to_raw(src2, raw1, sr, channels=1, envelope_frame_s=1 / sr)
    mono_out = np.fromfile(raw1, dtype=np.float32)
    raw2 = tmp_path / "nan_stereo2.raw"
    _, env2, n2 = audio.decode_to_raw(src2, raw2, sr, channels=2, envelope_frame_s=1 / sr)
    st_out = np.fromfile(raw2, dtype=np.float32).reshape(-1, 2)
    assert n1 == n2 == 80
    assert np.all(np.isfinite(env1)) and np.all(np.isfinite(env2))
    # raw mono frame 0 mixes [nan, 0.5] -> nan stays in the raw file, while
    # the envelope treats non-finite samples as zero: mean 0.25, cross RMS 0.354
    assert np.isnan(mono_out[0])
    assert env1[0] == pytest.approx(0.25, abs=1e-5)
    assert env2[0] == pytest.approx(np.sqrt((0.5 ** 2 + 0.0) / 2), abs=1e-3)
    assert np.isnan(st_out[0, 0]) and st_out[0, 1] == pytest.approx(0.5, abs=1e-5)


def test_decode_empty_and_single_sample(tmp_path):
    sf = _sf()
    sr = 8000
    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros((0, 1)), sr, subtype="FLOAT")
    raw = tmp_path / "empty.raw"
    info, env, n = audio.decode_to_raw(empty, raw, sr)
    assert n == 0 and env.shape == (0,) and info.duration_s == 0.0
    assert raw.stat().st_size == 0

    one = tmp_path / "one.wav"
    sf.write(one, np.array([[0.5]]), sr, subtype="FLOAT")
    info1, env1, n1 = audio.decode_to_raw(one, tmp_path / "one.raw", sr)
    assert n1 == 1 and env1.shape == (1,)
    assert env1[0] == pytest.approx(0.5, abs=1e-5)
    assert info1.duration_s == pytest.approx(1 / sr)


def test_decode_resampling_level_and_alias_suppression(tmp_path):
    sf = _sf()
    src_sr = 48000
    t = np.arange(src_sr) / src_sr

    passband = tmp_path / "pass.wav"
    sf.write(passband, 0.5 * np.sin(2 * np.pi * 1000 * t), src_sr, subtype="FLOAT")
    for target in (16000, 44100, 48000):
        raw = tmp_path / f"pass_{target}.raw"
        _, _, n = audio.decode_to_raw(passband, raw, target)
        y = np.fromfile(raw, dtype=np.float32)
        assert n == target and len(y) == target
        assert np.sqrt(np.mean(y ** 2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.02)

    stopband = tmp_path / "stop.wav"
    sf.write(stopband, 0.5 * np.sin(2 * np.pi * 10000 * t), src_sr, subtype="FLOAT")
    raw = tmp_path / "stop.raw"
    _, _, n = audio.decode_to_raw(stopband, raw, 16000)
    y = np.fromfile(raw, dtype=np.float32)
    assert n == 16000
    rms = float(np.sqrt(np.mean(y ** 2)))
    assert rms < 0.01, rms

    sr2 = 44100
    t2 = np.arange(sr2) / sr2
    src2 = tmp_path / "d441.wav"
    sf.write(src2, 0.2 * np.sin(2 * np.pi * 500 * t2), sr2, subtype="FLOAT")
    _, _, n2 = audio.decode_to_raw(src2, tmp_path / "d441.raw", 16000)
    assert n2 == 16000


def test_decode_envelope_frame_count_and_tail(tmp_path):
    sf = _sf()
    sr = 16000
    x = _tone(sr, 0.25, freq=500, amp=0.4)
    src = tmp_path / "env.wav"
    sf.write(src, x, sr, subtype="FLOAT")
    _, env, n = audio.decode_to_raw(src, tmp_path / "env.raw", sr, envelope_frame_s=0.025)
    assert n == sr // 4
    assert env.shape == (10,)
    assert np.allclose(env, 0.4 / np.sqrt(2), rtol=0.05)

    # partial final frame is reported as its own average
    src2 = tmp_path / "tail.wav"
    sf.write(src2, np.full(1050, 0.5, dtype=np.float32), sr, subtype="FLOAT")
    _, env2, n2 = audio.decode_to_raw(src2, tmp_path / "tail.raw", sr, envelope_frame_s=0.025)
    assert n2 == 1050 and env2.shape == (3,)
    assert np.allclose(env2, 0.5, atol=1e-5)


# ------------------------------------------------------------------- analyze
def test_analyze_low_sample_rates(tmp_path):
    sf = _sf()
    for sr in (200, 100, 50, 20, 8):
        x = _tone(sr, 1.0, freq=max(1.0, sr / 8), amp=0.1)
        src = tmp_path / f"low_{sr}.wav"
        sf.write(src, x, sr, subtype="FLOAT")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a = audio.analyze(src, speech=False)
            a_speech = audio.analyze(src, speech=True)
        assert 0.0 <= a["bandwidth_hz"] <= sr / 2.0 + 1e-9, (sr, a)
        assert np.isfinite(a["noise_floor_dbfs"]) and np.isfinite(a["clipped_frac"])
        assert a_speech["speech_ratio"] == 0.0
        assert np.isfinite(a_speech["analyzed_seconds"])


def test_speech_metrics_low_rate_no_warnings_and_nonfinite():
    rng = np.random.default_rng(0)
    for sr in (50, 100, 200):
        x = (0.1 * rng.standard_normal(400)).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = audio.speech_metrics(x, sr)
        assert m["speech_ratio"] == 0.0
        for v in m.values():
            if isinstance(v, float):
                assert np.isfinite(v), (sr, m)

    x = np.array([0.0, np.nan, np.inf, -np.inf, 0.5] * 200, dtype=np.float32)
    m = audio.speech_metrics(x, 8000)
    assert m["analyzed_seconds"] == pytest.approx(1000 / 8000, abs=1e-3)
    for v in m.values():
        if isinstance(v, float):
            assert np.isfinite(v), m

    assert audio.speech_metrics(np.zeros(0, np.float32), 8000)["analyzed_seconds"] == 0.0
    assert audio.speech_metrics(np.zeros(100, np.float32), 0)["analyzed_seconds"] == 0.0
    silent = audio.speech_metrics(np.zeros(8000, np.float32), 8000)
    assert silent["speech_ratio"] == 0.0 and silent["speech_segments"] == []


def test_analyze_silent_and_empty(tmp_path):
    sf = _sf()
    sr = 16000
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros((sr, 2)), sr, subtype="FLOAT")
    a = audio.analyze(silent)
    assert a["sample_rate"] == sr and a["duration_s"] == pytest.approx(1.0, abs=1e-3)
    assert a["bandwidth_hz"] == 0.0
    assert a["clipped_frac"] == 0.0
    assert a["speech_ratio"] == 0.0
    assert a["noise_floor_dbfs"] <= -120.0
    assert a["analyzed_seconds"] == pytest.approx(1.0, abs=1e-3)

    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros((0, 1)), sr, subtype="FLOAT")
    e = audio.analyze(empty)
    assert e["duration_s"] == 0.0 and e["clipped_frac"] == 0.0
    assert e["speech_ratio"] == 0.0 and e["analyzed_seconds"] == 0.0


# -------------------------------------------------------------------- encode
def test_encode_from_raw_formats_roundtrip(tmp_path):
    sf = _sf()
    sr = 16000
    t = np.arange(sr // 2) / sr
    x = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.1 * np.sin(2 * np.pi * 660 * t)], axis=1)
    raw = tmp_path / "src.raw"
    x.astype(np.float32).tofile(raw)

    for ext, tol in (("wav", 1e-5), ("flac", 1e-4), ("mp3", 0.1), ("m4a", 0.1)):
        dst = tmp_path / f"out.{ext}"
        audio.encode_from_raw(raw, dst, sr, channels=2, n_frames=len(t))
        info = audio.probe(dst)
        assert info.channels == 2, ext
        assert abs(info.duration_s - 0.5) < (0.01 if ext in ("wav", "flac") else 0.15), (ext, info)
        if ext in ("wav", "flac"):
            back, back_sr = sf.read(dst)
            assert back_sr == sr and back.shape == x.shape
            assert np.max(np.abs(back - x)) < tol, ext

    dst = tmp_path / "trunc.wav"
    audio.encode_from_raw(raw, dst, sr, channels=2, n_frames=1234)
    back, _ = sf.read(dst)
    assert back.shape == (1234, 2)


def test_encode_from_raw_resampled_length_exact(tmp_path):
    sf = _sf()
    raw = tmp_path / "zeros.raw"
    np.zeros(12345, dtype=np.float32).tofile(raw)
    for sr_in, sr_out in ((48000, 44100), (48000, 16000), (44100, 48000)):
        expected = int(round(12345 * sr_out / sr_in))
        dst = tmp_path / f"rs_{sr_in}_{sr_out}.wav"
        audio.encode_from_raw(raw, dst, sr_in, channels=1, n_frames=12345,
                              out_sample_rate=sr_out, expected_out_frames=expected)
        back, back_sr = sf.read(dst)
        assert back_sr == sr_out and len(back) == expected, (sr_in, sr_out, len(back), expected)


def test_temp_raw_path_is_neutral_and_unique(tmp_path):
    a = audio.temp_raw_path()
    b = audio.temp_raw_path()
    try:
        assert a != b
        assert a.endswith(".raw") and "reuse_" in a.rsplit("/", 1)[-1]
    finally:
        for p in (a, b):
            try:
                __import__("os").unlink(p)
            except OSError:
                pass

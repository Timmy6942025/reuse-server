"""CLI quality tests: loudness, content warnings, cost/progress, config, completions.

Everything runs locally with synthetic audio and a fake `modal_app`, so no
Modal GPU time is ever billed.
"""
import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from reuse_core.audio import analyze, speech_metrics  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                reason="ffmpeg not installed")

SR = 16000


def _write_wav(path: Path, x, sr: int = SR) -> Path:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    tmp = path.with_suffix(".raw")
    x.tofile(tmp)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", "1",
                    "-ar", str(sr), "-i", str(tmp), str(path)], check=True)
    tmp.unlink()
    return path


def _speech_like(seconds: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    f0 = 140.0
    x = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t + k * 0.3) for k in range(1, 12))
    env = np.clip(0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2), 0, 1) ** 1.5
    x = x * env
    return (x / (np.max(np.abs(x)) + 1e-9) * 0.3).astype(np.float32)


def _noise(seconds: float, sr: int = SR, seed: int = 1, amp: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(sr * seconds)) * amp).astype(np.float32)


def _silence(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * seconds), dtype=np.float32)


def _quiet_crest(seconds: float = 1.0, sr: int = SR) -> np.ndarray:
    """Low integrated loudness with a loud short burst: needs true-peak limiting."""
    t = np.arange(int(sr * seconds)) / sr
    x = 0.02 * np.sin(2 * np.pi * 220 * t)
    burst = int(0.005 * sr)
    x[:burst] += 0.9 * np.sin(2 * np.pi * 1000 * t[:burst])
    return x.astype(np.float32)


def _formant_filter(x: np.ndarray, sr: int, peaks) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    gain = np.full_like(freqs, 0.05)
    for f, bw, g in peaks:
        gain += g * np.exp(-0.5 * ((freqs - f) / bw) ** 2)
    return np.fft.irfft(spec * gain, n=len(x))


def _syllable(seconds: float, sr: int = SR, f0_start: float = 120.0,
              f0_end: float = 145.0, formants_a=None, formants_b=None,
              seed: int = 0, spectral_hz: float = 5.0) -> np.ndarray:
    """Speech-like syllable: gliding harmonics, moving formants, consonant burst.

    The envelope is a single hump (so the 2-8 Hz modulation test fails); the
    spectral flux from the moving formants and consonant is what marks it as
    speech, like a short spoken word.
    """
    formants_a = formants_a or ((500, 120, 1.0), (1800, 200, 0.7), (2600, 300, 0.4))
    formants_b = formants_b or ((400, 100, 1.0), (900, 160, 0.7), (2500, 300, 0.4))
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase + 0.3 * k) / k ** 1.1 for k in range(1, 16))
    a = _formant_filter(x, sr, formants_a)
    b = _formant_filter(x, sr, formants_b)
    mix = 0.5 + 0.5 * np.sin(2 * np.pi * spectral_hz * t)
    y = a * (1 - mix) + b * mix
    rng = np.random.default_rng(seed)
    burst = int(0.04 * sr)
    y[:burst] += 0.4 * rng.standard_normal(burst) * np.hanning(burst)
    env = np.clip(np.minimum(t / 0.03, (seconds - t) / 0.08), 0, 1) ** 0.7
    y = y * env
    return y / (np.max(np.abs(y)) + 1e-9) * 0.3


def _synth_word(sr: int = SR) -> np.ndarray:
    return np.concatenate([_silence(0.05, sr), _syllable(0.55, sr),
                           _silence(0.1, sr)]).astype(np.float32)


def _synth_sentence(sr: int = SR) -> np.ndarray:
    parts = [_silence(0.05, sr), _syllable(0.5, sr, seed=1), _silence(0.2, sr)]
    for i in range(8):
        parts.append(_syllable(
            0.22, sr, f0_start=115 + 4 * i, f0_end=135 + 3 * i,
            formants_a=((450 + 30 * (i % 3), 110, 1.0),
                        (1500 + 100 * (i % 4), 180, 0.7), (2600, 300, 0.4)),
            formants_b=((380, 100, 1.0), (900 + 80 * (i % 3), 160, 0.7),
                        (2500, 300, 0.4)),
            seed=10 + i))
        parts.append(_silence(0.02, sr))
    parts.append(_silence(0.2, sr))
    return np.concatenate(parts).astype(np.float32)


def _payload(tmp_path: Path, ext: str = "wav", x=None, sr: int = SR) -> bytes:
    if x is None:
        x = _speech_like(1.0, sr)
    base = _write_wav(tmp_path / "payload_base.wav", x, sr)
    if ext == "wav":
        return base.read_bytes()
    enc = tmp_path / f"payload.{ext}"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(base), str(enc)], check=True)
    return enc.read_bytes()


def _fake_backend(monkeypatch, payload: bytes):
    class Handle:
        def __init__(self, data):
            self.data = data

        def get(self):
            return self.data

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        @property
        def run_stream(self):
            return self

        def remote_gen(self, *a, **kw):
            if "items" in kw:
                backend.batch_calls.append(kw)
                return iter(backend.batch(kw))
            backend.stream_calls.append(kw)
            return iter(backend.stream(kw))

        def spawn(self, data, suffix, **kw):
            return Handle(payload)

    backend = types.SimpleNamespace(
        batch=lambda kw: [], stream=lambda kw: [("chunk", 0, 1, payload)],
        batch_calls=[], stream_calls=[])
    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    return backend


def _ffprobe_codec(path: Path) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1",
                        str(path)], capture_output=True, text=True, check=True)
    return r.stdout.strip()


# ---------------------------------------------------------------- loudness
def test_parse_ebur128_reads_last_summary_and_inf():
    text = (
        "Integrated loudness:\n    I:         -20.5 LUFS\n"
        "True peak:\n    Peak:       -2.3 dBFS\n"
        "Integrated loudness:\n    I:         -16.0 LUFS\n"
        "True peak:\n    Peak:       -1.1 dBFS\n"
    )
    assert cli._parse_ebur128(text) == (-16.0, -1.1)
    assert cli._parse_ebur128("I: -inf LUFS\nPeak: -inf dBFS\n") == (None, None)


def test_resolve_loudness_validates_and_defaults():
    ns = lambda **kw: argparse.Namespace(**kw)
    assert cli._resolve_loudness(ns(loudness=None, true_peak=None)) == (None, None)
    assert cli._resolve_loudness(ns(loudness=-16, true_peak=None)) == (-16.0, -1.0)
    assert cli._resolve_loudness(ns(loudness=-14, true_peak=-2)) == (-14.0, -2.0)
    for kw in (dict(loudness=-80, true_peak=None), dict(loudness=0, true_peak=None),
               dict(loudness=-16, true_peak=-10), dict(loudness=-16, true_peak=1),
               dict(loudness=None, true_peak=-1)):
        with pytest.raises(ValueError):
            cli._resolve_loudness(ns(**kw))


def test_loudness_summary_energy_mean_and_max_peak():
    reports = [
        {"input_lufs": -20.0, "output_lufs": -16.0, "input_tp_dbtp": -3.0,
         "output_tp_dbtp": -1.2, "loudness_ok": True, "loudness_warning": None},
        {"input_lufs": -10.0, "output_lufs": -16.0, "input_tp_dbtp": -1.0,
         "output_tp_dbtp": -1.0, "loudness_ok": True, "loudness_warning": None},
    ]
    s = cli._loudness_summary(reports, -16.0, -1.0)
    assert s["loudness_target"] == -16.0 and s["true_peak_target"] == -1.0
    assert s["loudness_files"] == 2
    assert s["input_lufs"] == pytest.approx(-12.6, abs=0.1)
    assert s["output_lufs"] == pytest.approx(-16.0, abs=0.01)
    assert s["input_tp_dbtp"] == -1.0 and s["output_tp_dbtp"] == -1.0
    assert s["loudness_ok"] is True and s["loudness_warnings"] == 0
    bad = cli._loudness_summary(
        [{**reports[0], "loudness_ok": False, "loudness_warning": "could not reach"}],
        -16.0, -1.0)
    assert bad["loudness_ok"] is False and bad["loudness_warnings"] == 1
    skipped = cli._loudness_summary(
        [{"loudness_skipped": "silent", "loudness_ok": None}], -16.0, -1.0)
    assert skipped["loudness_ok"] is None and skipped["loudness_warnings"] == 0
    empty = cli._loudness_summary([], None, None)
    assert empty["loudness_files"] == 0 and empty["output_lufs"] is None
    assert empty["loudness_ok"] is None and empty["loudness_warnings"] == 0


def test_single_file_loudness_normalizes_limits_and_stays_lossless(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _quiet_crest())
    dst = tmp_path / "out.wav"
    payload = _payload(tmp_path, "wav", _quiet_crest())
    _fake_backend(monkeypatch, payload)

    rc = cli.main(["enhance", str(src), str(dst), "--loudness", "-16", "--true-peak", "-1",
                   "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["loudness_target"] == -16.0 and data["true_peak_target"] == -1.0
    assert data["output_lufs"] == pytest.approx(-16.0, abs=0.5)
    assert data["output_tp_dbtp"] <= -0.95
    assert data["loudness_limited"] is True
    assert data["loudness_attempts"] >= 1
    assert data["input_lufs"] is not None and data["input_tp_dbtp"] is not None
    assert data["loudness_skipped"] is None
    assert data["loudness_ok"] is True and data["loudness_warning"] is None
    assert _ffprobe_codec(dst) == "pcm_f32le"

    # human output prints a loudness line
    dst2 = tmp_path / "out2.wav"
    rc = cli.main(["enhance", str(src), str(dst2), "--loudness", "-16"])
    out = capsys.readouterr()
    assert rc == 0
    assert "loudness:" in out.out and "LUFS" in out.out and "dBTP" in out.out


def test_single_file_loudness_keeps_flac_lossless(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _speech_like(1.0))
    dst = tmp_path / "out.flac"
    payload = _payload(tmp_path, "flac", _speech_like(1.0))
    _fake_backend(monkeypatch, payload)

    rc = cli.main(["enhance", str(src), str(dst), "--loudness", "-16", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["output_lufs"] == pytest.approx(-16.0, abs=0.5)
    assert data["output_tp_dbtp"] <= -0.95
    assert data["loudness_ok"] is True and data["loudness_warning"] is None
    assert _ffprobe_codec(dst) == "flac"


def test_single_file_loudness_skips_silence(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _silence(1.0))
    dst = tmp_path / "out.wav"
    payload = _payload(tmp_path, "wav", _silence(1.0))
    _fake_backend(monkeypatch, payload)

    rc = cli.main(["enhance", str(src), str(dst), "--loudness", "-16", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["loudness_skipped"] == "silent"
    assert data["loudness_attempts"] == 0
    assert data["loudness_ok"] is None and data["loudness_warning"] is None
    assert dst.exists()

    dst2 = tmp_path / "out2.wav"
    rc = cli.main(["enhance", str(src), str(dst2), "--loudness", "-16"])
    assert rc == 0
    assert "loudness: skipped (silent)" in capsys.readouterr().out


def test_loudness_validation_errors_before_launch(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _speech_like(1.0))
    dst = tmp_path / "out.wav"
    backend = _fake_backend(monkeypatch, b"")
    rc = cli.main(["enhance", str(src), str(dst), "--true-peak", "-1"])
    assert rc == 2
    assert "--true-peak requires --loudness" in capsys.readouterr().err
    rc = cli.main(["enhance", str(src), str(dst), "--loudness", "-80"])
    assert rc == 2
    assert "--loudness must be between" in capsys.readouterr().err
    assert backend.stream_calls == []


def test_batch_loudness_records_manifest_summary_and_lossy_reencode(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _quiet_crest())
    _write_wav(folder / "b.wav", _speech_like(1.0))
    out = tmp_path / "out"
    payload = _payload(tmp_path, "mp3", _quiet_crest())
    backend = _fake_backend(monkeypatch, payload)
    a, b = (str(folder / n) for n in ("a.wav", "b.wav"))

    def batch(kw):
        for i, f in enumerate((a, b)):
            yield json.dumps({"stage": "enhancing", "file": f, "index": i, "files": 2,
                              "progress": 1.0, "processed": 1.0, "duration": 1.0,
                              "elapsed": float(i + 1), "sample_rate": SR, "channels": 1})
            yield ("chunk", f, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp3",
                   "--loudness", "-16", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["loudness_target"] == -16.0 and data["true_peak_target"] == -1.0
    assert data["loudness_files"] == 2
    assert data["loudness_ok"] is True and data["loudness_warnings"] == 0
    assert data["output_lufs"] == pytest.approx(-16.0, abs=0.6)
    assert data["output_tp_dbtp"] <= -0.95
    assert data["input_lufs"] is not None and data["input_tp_dbtp"] is not None
    assert "loudness:" in captured.err and "LUFS" in captured.err
    for name in ("a.enhanced.mp3", "b.enhanced.mp3"):
        assert _ffprobe_codec(out / name) == "mp3"
    man = cli._load_manifest(out)["files"]
    for f in (folder / "a.wav", folder / "b.wav"):
        ent = man[str(f.resolve())]
        assert ent["loudness_target"] == -16.0
        assert ent["true_peak_target"] == -1.0
        assert ent["output_lufs"] == pytest.approx(-16.0, abs=0.6)
        assert ent["loudness_attempts"] >= 1
        assert ent["loudness_ok"] is True and ent["loudness_warning"] is None
        assert "input_lufs" in ent and "loudness_gain_db" in ent


def test_loudness_mp4_keeps_video_and_reencodes_audio(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=5",
                    "-f", "lavfi", "-i", "sine=duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
                   check=True)
    rep = cli._normalize_loudness(clip, "mp4", -16.0, -1.0, input_path=clip,
                                  start=0.0, duration=1.0)
    assert rep["output_lufs"] == pytest.approx(-16.0, abs=0.5)
    assert rep["output_tp_dbtp"] <= -0.95
    assert rep["loudness_ok"] is True and rep["loudness_warning"] is None
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name", "-of", "default=nw=1", str(clip)],
                       capture_output=True, text=True, check=True)
    assert "codec_name=h264" in r.stdout and "codec_type=video" in r.stdout
    assert "codec_name=aac" in r.stdout and "codec_type=audio" in r.stdout


def _normalize_wav(tmp_path: Path, x, target: float, true_peak: float,
                   name: str = "in.wav") -> tuple[Path, dict]:
    p = _write_wav(tmp_path / name, x)
    return p, cli._normalize_loudness(p, "wav", target, true_peak, input_path=p)


def test_loudness_converges_within_tolerance_under_ceiling(tmp_path):
    for target, tp in ((-16.0, -1.0), (-23.0, -1.0), (-16.0, -3.0), (-14.0, -1.0)):
        p, rep = _normalize_wav(tmp_path, _quiet_crest(), target, tp,
                                f"qc_{target:g}_{tp:g}.wav")
        assert rep["loudness_ok"] is True, (target, tp, rep)
        assert rep["loudness_warning"] is None
        assert abs(rep["output_lufs"] - target) <= 0.3 + 1e-6
        assert rep["output_tp_dbtp"] <= tp
        assert rep["loudness_attempts"] <= cli.LOUDNESS_MAX_ATTEMPTS
        assert p.exists() and p.stat().st_size > 0


def test_loudness_high_crest_borderline_ceiling_is_enforced(tmp_path):
    p, rep = _normalize_wav(tmp_path, _quiet_crest(), -5.0, -1.0)
    assert rep["output_tp_dbtp"] <= -1.0
    if rep["loudness_ok"]:
        assert abs(rep["output_lufs"] - (-5.0)) <= 0.3 + 1e-6
        assert rep["loudness_warning"] is None
    else:
        assert rep["loudness_warning"] and "could not reach" in rep["loudness_warning"]
        assert rep["output_lufs"] >= -6.0
    assert p.exists() and p.stat().st_size > 0


def test_loudness_infeasible_target_reports_not_ok_and_keeps_ceiling(tmp_path):
    for x, target, tp, lo, name in (
            (_quiet_crest(), -5.0, -9.0, -14.0, "quiet.wav"),
            (_speech_like(2.0), -5.0, -9.0, -18.0, "speech.wav")):
        p, rep = _normalize_wav(tmp_path, x, target, tp, name)
        assert rep["loudness_ok"] is False
        assert rep["loudness_warning"] and "could not reach" in rep["loudness_warning"]
        assert f"{target:g} LUFS" in rep["loudness_warning"]
        assert f"{tp:g} dBTP" in rep["loudness_warning"]
        assert rep["output_tp_dbtp"] <= tp
        assert rep["output_lufs"] >= lo
        assert rep["loudness_attempts"] <= cli.LOUDNESS_MAX_ATTEMPTS
        assert p.exists() and p.stat().st_size > 0


def test_loudness_never_replaces_with_out_of_spec_output(tmp_path, monkeypatch):
    p = _write_wav(tmp_path / "in.wav", _quiet_crest())
    original = p.read_bytes()
    monkeypatch.setattr(cli, "_measure_loudness",
                        lambda *a, **k: {"lufs": -16.0, "true_peak": 0.0})

    def fake_encode(src, dst, ext, filter_str, *, bitrate=None):
        Path(dst).write_bytes(b"out-of-spec")

    monkeypatch.setattr(cli, "_encode_loudness", fake_encode)
    with pytest.raises(RuntimeError, match="true peak"):
        cli._normalize_loudness(p, "wav", -16.0, -1.0, input_path=p)
    assert p.read_bytes() == original


def test_single_file_loudness_infeasible_warns_and_reports(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _quiet_crest())
    dst = tmp_path / "out.wav"
    payload = _payload(tmp_path, "wav", _quiet_crest())
    _fake_backend(monkeypatch, payload)

    rc = cli.main(["enhance", str(src), str(dst), "--loudness", "-5", "--true-peak", "-9",
                   "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    assert data["loudness_ok"] is False
    assert data["loudness_warning"] and "could not reach" in data["loudness_warning"]
    assert data["output_tp_dbtp"] <= -9.0
    assert "warning: loudness:" in captured.err

    dst2 = tmp_path / "out2.wav"
    rc = cli.main(["enhance", str(src), str(dst2), "--loudness", "-5", "--true-peak", "-9"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "warning: loudness:" in captured.err
    assert "loudness:" in captured.out


def test_batch_loudness_infeasible_reports_summary_and_manifest(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _quiet_crest())
    out = tmp_path / "out"
    payload = _payload(tmp_path, "wav", _quiet_crest())
    backend = _fake_backend(monkeypatch, payload)
    a = str(folder / "a.wav")

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 1,
                          "progress": 1.0, "processed": 1.0, "duration": 1.0,
                          "elapsed": 1.0, "sample_rate": SR, "channels": 1})
        yield ("chunk", a, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "wav",
                   "--loudness", "-5", "--true-peak", "-9", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    assert data["loudness_ok"] is False
    assert data["loudness_warnings"] == 1
    assert data["output_tp_dbtp"] <= -9.0
    assert "warning:" in captured.err and "did not reach" in captured.err
    ent = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert ent["loudness_ok"] is False
    assert ent["loudness_warning"] and "could not reach" in ent["loudness_warning"]


def test_audio_bitrate_reads_audio_stream_not_container(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=15",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-c:v", "libx264", "-b:v", "300k", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "64k", str(clip)], check=True)

    def stream_bitrates(path: Path) -> tuple[int, int]:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,bit_rate:format=bit_rate",
                            "-of", "json", str(path)],
                           capture_output=True, text=True, check=True)
        d = json.loads(r.stdout)
        audio = next(s for s in d["streams"] if s["codec_type"] == "audio")
        return int(audio["bit_rate"]), int(d["format"]["bit_rate"])

    before_audio, before_format = stream_bitrates(clip)
    probed = cli._audio_bitrate(clip)
    assert probed is not None
    assert abs(probed - before_audio) <= 2000
    assert probed < before_format * 0.8  # not the video+audio container bitrate
    rep = cli._normalize_loudness(clip, "mp4", -16.0, -1.0, input_path=clip)
    assert rep["loudness_ok"] is True
    assert rep["output_tp_dbtp"] <= -1.0
    after_audio, after_format = stream_bitrates(clip)
    assert abs(after_audio - before_audio) <= 4000  # re-encoded at the audio-stream bitrate
    assert after_audio < after_format * 0.8


def test_settings_hash_includes_loudness():
    cfg = {"sr": 0, "window": 0.0, "hop": 0.0}
    base = argparse.Namespace(amp="bf16", mono=False, start=0.0, end=0.0,
                              no_silence_skip=False, loudness=None, true_peak=None)
    loud = argparse.Namespace(**{**vars(base), "loudness": -16.0, "true_peak": -1.0})
    other = argparse.Namespace(**{**vars(base), "loudness": -14.0, "true_peak": -1.0})
    h0 = cli._settings_hash(cfg, base, "flac")
    h1 = cli._settings_hash(cfg, loud, "flac")
    h2 = cli._settings_hash(cfg, other, "flac")
    assert len({h0, h1, h2}) == 3


# ---------------------------------------------------------------- content warnings
def test_speech_metrics_separates_speech_noise_and_mixed():
    speech = speech_metrics(_speech_like(4.0), SR)
    assert speech["speech_ratio"] > 0.5 and speech["speech_seconds"] > 2.0
    noise = speech_metrics(_noise(4.0), SR)
    assert noise["speech_ratio"] == 0.0 and noise["speech_seconds"] == 0.0
    mixed = speech_metrics(np.concatenate([_noise(4.0), _speech_like(2.0), _noise(4.0)]), SR)
    assert mixed["speech_ratio"] < 0.25
    assert mixed["speech_start_s"] == pytest.approx(4.0, abs=0.3)
    assert mixed["speech_end_s"] == pytest.approx(6.0, abs=0.3)
    assert mixed["best_speech_segment"] is not None
    # silent edges are not "noisy" edges
    padded = speech_metrics(np.concatenate([_silence(2.0), _speech_like(3.0), _silence(2.0)]), SR)
    assert padded["speech_ratio"] > 0.25
    assert padded["intro_dbfs"] < -55 and padded["outro_dbfs"] < -55


def test_analyze_reports_content_and_warnings(tmp_path, capsys):
    speech = _write_wav(tmp_path / "speech.wav", _speech_like(4.0))
    noise = _write_wav(tmp_path / "noise.wav", _noise(4.0))
    mixed = _write_wav(tmp_path / "mixed.wav",
                       np.concatenate([_noise(4.0), _speech_like(2.0), _noise(4.0)]))

    rc = cli.main(["analyze", str(speech)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "content:" in out and "warning:" not in out

    rc = cli.main(["analyze", str(noise)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "warning:" in out and "no speech detected" in out

    rc = cli.main(["analyze", str(mixed)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mostly non-speech" in out and "--start" in out

    folder = tmp_path / "folder"
    folder.mkdir()
    for p in (speech, noise, mixed):
        shutil.copy(p, folder / p.name)
    rc = cli.main(["analyze", str(folder)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "content: 2 of 3 file(s) flagged" in out

    rc = cli.main(["analyze", str(folder), "--json"])
    rows = {Path(r["file"]).name: r for r in json.loads(capsys.readouterr().out)}
    assert rc == 0
    for row in rows.values():
        assert {"speech_ratio", "speech_seconds", "non_speech_seconds", "speech_start_s",
                "speech_end_s", "speech_segments", "analyzed_seconds", "content_warning",
                "suggested_crop"} <= set(row)
    assert rows["speech.wav"]["content_warning"] is None
    assert rows["speech.wav"]["suggested_crop"] is None
    assert "no speech detected" in rows["noise.wav"]["content_warning"]
    assert rows["noise.wav"]["suggested_crop"] is None
    assert "mostly non-speech" in rows["mixed.wav"]["content_warning"]
    crop = rows["mixed.wav"]["suggested_crop"]
    assert crop["start"] == pytest.approx(4.0, abs=0.3)
    assert crop["end"] == pytest.approx(6.0, abs=0.3)


def test_analyze_noisy_intro_outro_warns_with_crop(tmp_path, capsys):
    path = _write_wav(tmp_path / "edges.wav",
                      np.concatenate([_noise(2.0), _speech_like(3.0), _noise(2.0)]))
    rc = cli.main(["analyze", str(path), "--json"])
    row = json.loads(capsys.readouterr().out)[0]
    assert rc == 0
    assert "non-speech intro/outro" in row["content_warning"]
    assert row["suggested_crop"]["start"] == pytest.approx(2.0, abs=0.3)
    assert row["suggested_crop"]["end"] == pytest.approx(5.0, abs=0.3)


def test_speech_metrics_short_word_and_sentence_use_spectral_dynamics():
    word = speech_metrics(_synth_word(), SR)
    assert word["speech_ratio"] > 0.25
    assert word["speech_start_s"] is not None and word["speech_start_s"] <= 0.1
    sentence = speech_metrics(_synth_sentence(), SR)
    assert sentence["speech_ratio"] > 0.25
    assert sentence["speech_start_s"] is not None and sentence["speech_start_s"] <= 0.2
    assert sentence["speech_end_s"] is not None and sentence["speech_end_s"] >= 2.4


def test_analyze_short_word_and_sentence_no_false_warnings(tmp_path, capsys):
    word = _write_wav(tmp_path / "word.wav", _synth_word())
    sentence = _write_wav(tmp_path / "sentence.wav", _synth_sentence())
    for path in (word, sentence):
        rc = cli.main(["analyze", str(path), "--json"])
        row = json.loads(capsys.readouterr().out)[0]
        assert rc == 0
        assert row["speech_ratio"] > 0.25
        assert row["content_warning"] is None
        assert row["suggested_crop"] is None
    rc = cli.main(["analyze", str(sentence)])
    out = capsys.readouterr().out
    assert rc == 0 and "warning:" not in out and "no speech detected" not in out


def test_analyze_real_say_samples_on_macos(tmp_path, capsys):
    if sys.platform != "darwin" or shutil.which("say") is None:
        pytest.skip("macOS say not available")

    def say_wav(text: str, name: str) -> Path:
        aiff = tmp_path / f"{name}.aiff"
        wav = tmp_path / f"{name}.wav"
        r = subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), text],
                           capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip(f"say failed: {r.stderr.strip()[:120]}")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(aiff), "-ar", str(SR),
                        "-ac", "1", str(wav)], check=True)
        return wav

    hello = say_wav("Hello.", "hello")
    sentence = say_wav("Hello, this is a test of the speech detector.", "sentence")
    for path in (hello, sentence):
        rc = cli.main(["analyze", str(path), "--json"])
        row = json.loads(capsys.readouterr().out)[0]
        assert rc == 0
        assert row["speech_ratio"] > 0.25
        assert row["content_warning"] is None
        assert row["suggested_crop"] is None
    rc = cli.main(["analyze", str(sentence), "--json"])
    row = json.loads(capsys.readouterr().out)[0]
    assert rc == 0
    assert row["speech_start_s"] is not None and row["speech_start_s"] <= 0.2


def test_analyze_short_noise_not_flagged_as_no_speech(tmp_path, capsys):
    short = _write_wav(tmp_path / "short_noise.wav", _noise(0.7))
    rc = cli.main(["analyze", str(short), "--json"])
    row = json.loads(capsys.readouterr().out)[0]
    assert rc == 0
    assert row["speech_ratio"] == 0.0
    assert row["content_warning"] is None
    assert row["suggested_crop"] is None
    longer = _write_wav(tmp_path / "noise.wav", _noise(1.2))
    rc = cli.main(["analyze", str(longer), "--json"])
    row = json.loads(capsys.readouterr().out)[0]
    assert rc == 0 and "no speech detected" in row["content_warning"]


def test_content_report_never_suggests_crop_that_cuts_detected_speech():
    spread = {"speech_ratio": 0.14, "speech_seconds": 2.0, "non_speech_seconds": 12.0,
              "speech_start_s": 4.0, "speech_end_s": 11.0,
              "speech_segments": [[4.0, 5.0], [10.0, 11.0]],
              "analyzed_seconds": 14.0, "intro_dbfs": -20.0, "outro_dbfs": -20.0,
              "intro_speech_ratio": 0.0, "outro_speech_ratio": 0.0}
    rep = cli._content_report(spread, 14.0)
    assert rep["suggested_crop"] is None
    assert "--start" not in rep["content_warning"]
    concentrated = {**spread, "speech_ratio": 0.2, "speech_seconds": 2.0,
                    "speech_start_s": 4.0, "speech_end_s": 6.0,
                    "speech_segments": [[4.0, 6.0]], "analyzed_seconds": 10.0}
    rep = cli._content_report(concentrated, 10.0)
    assert rep["suggested_crop"] == {"start": 4.0, "end": 6.0}


def test_content_report_noisy_edge_requires_non_speech_evidence():
    base = {"speech_ratio": 0.6, "speech_seconds": 3.0, "non_speech_seconds": 2.0,
            "speech_start_s": 1.1, "speech_end_s": 4.1,
            "speech_segments": [[1.1, 4.1]], "analyzed_seconds": 5.1,
            "intro_dbfs": -20.0, "outro_dbfs": -80.0,
            "intro_speech_ratio": 0.6, "outro_speech_ratio": 0.0}
    rep = cli._content_report(base, 5.1)
    assert rep["content_warning"] is None and rep["suggested_crop"] is None
    noisy = {**base, "intro_speech_ratio": 0.0}
    rep = cli._content_report(noisy, 5.1)
    assert "non-speech intro/outro" in rep["content_warning"]
    assert rep["suggested_crop"] == {"start": 1.1, "end": 4.1}
    short = {**noisy, "speech_ratio": 0.5, "speech_seconds": 0.5,
             "speech_start_s": 1.5, "speech_end_s": 2.0,
             "speech_segments": [[1.5, 2.0]], "analyzed_seconds": 2.0}
    rep = cli._content_report(short, 2.0)
    assert "non-speech intro/outro" in rep["content_warning"]
    assert rep["suggested_crop"] is None


def test_analyze_speech_false_skips_content_fields(tmp_path):
    path = _write_wav(tmp_path / "a.wav", _speech_like(2.0))
    a = analyze(path, speech=False)
    assert "speech_ratio" not in a and "speech_seconds" not in a
    assert "bandwidth_hz" in a


def test_dry_run_content_warnings_human_and_json(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "speech.wav", _speech_like(4.0))
    _write_wav(folder / "noise.wav", _noise(4.0))
    out = tmp_path / "out"

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["content_checked"] == 2 and data["content_sampled"] is False
    assert len(data["content_warnings"]) == 1
    w = data["content_warnings"][0]
    assert w["file"].endswith("noise.wav")
    assert "no speech detected" in w["message"]
    assert w["suggested_crop"] is None
    assert {"speech_ratio", "speech_seconds", "non_speech_seconds", "speech_start_s",
            "speech_end_s", "speech_segments", "analyzed_seconds"} <= set(w)

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "warning: noise.wav:" in captured.err
    assert "content: 2 file(s) checked, 1 flagged" in captured.out

    monkeypatch.setattr(cli, "_ANALYZE_LIMIT", 1)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["content_sampled"] is True and data["content_checked"] == 1


# ---------------------------------------------------------------- cost + progress
def test_batch_json_separates_gpu_cpu_and_estimates(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _speech_like(10.0))
    out = tmp_path / "out"
    payload = _payload(tmp_path, "flac", _speech_like(10.0))
    backend = _fake_backend(monkeypatch, payload)
    a = str(folder / "a.wav")

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 1,
                          "progress": 1.0, "processed": 10.0, "duration": 10.0,
                          "gpu_s": 2.0, "sample_rate": SR, "channels": 1})
        yield ("chunk", a, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["gpu_seconds"] == 2.0
    assert data["cpu_seconds"] == pytest.approx(1.2, abs=0.03)
    assert data["gpu_only_seconds"] == pytest.approx(2.0 - data["cpu_seconds"], abs=0.11)
    assert data["rtf_gpu"] == pytest.approx(data["gpu_only_seconds"] / data["audio_seconds"],
                                            abs=0.01)
    assert data["estimated_model_gpu_seconds"] > 0
    assert data["estimated_cpu_seconds"] == pytest.approx(data["cpu_seconds"], abs=0.11)
    assert data["estimated_gpu_seconds"] == pytest.approx(
        data["estimated_model_gpu_seconds"] + data["estimated_cpu_seconds"], abs=0.11)
    assert data["estimate_ratio"] == pytest.approx(
        data["gpu_seconds"] / data["estimated_gpu_seconds"], rel=0.03)
    ent = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert ent["cpu_s"] == pytest.approx(1.2, abs=0.03)
    assert ent["gpu_only_s"] == pytest.approx(2.0 - ent["cpu_s"], abs=0.02)


def test_progress_reaches_100_percent_without_eta(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _speech_like(1.0))
    out = tmp_path / "out"
    payload = _payload(tmp_path, "flac", _speech_like(1.0))
    backend = _fake_backend(monkeypatch, payload)
    a = str(folder / "a.wav")

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 1,
                          "progress": 0.5, "processed": 0.5, "duration": 1.0})
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 1,
                          "progress": 1.0, "processed": 1.0, "duration": 1.0})
        yield ("chunk", a, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--progress", "--json"])
    assert rc == 0
    err = capsys.readouterr().err
    lines = err.replace("\r", "\n").splitlines()
    assert any("audio 50%" in ln for ln in lines)
    done = [ln for ln in lines if "audio 100%" in ln]
    assert done and "eta " not in done[-1]


# ---------------------------------------------------------------- config file
def _write_config(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_config_reads_validates_and_warns(tmp_path, monkeypatch, capsys):
    cfg_path = _write_config(tmp_path, (
        'preset = "fast"\nsr = 32000\nwindow = 12.0\nhop = 6.0\namp = "none"\n'
        'gpu = "H100"\nmono = true\nno_silence_skip = true\nout_ext = "mp3"\n'
        'out_dir = "enhanced"\npreserve_tree = true\nskip_existing = true\n'
        'trust_existing = true\nparallel = 4\ndeployed = true\nloudness = -16.0\n'
        'true_peak = -2.0\nprogress = true\n'
    ))
    monkeypatch.setenv("REUSE_CONFIG", str(cfg_path))
    cfg = cli._load_config()
    assert cfg["preset"] == "fast" and cfg["sr"] == 32000 and cfg["window"] == 12.0
    assert cfg["amp"] == "none" and cfg["gpu"] == "H100" and cfg["mono"] is True
    assert cfg["out_ext"] == "mp3" and cfg["parallel"] == 4 and cfg["deployed"] is True
    assert cfg["loudness"] == -16.0 and cfg["true_peak"] == -2.0
    assert cfg["progress"] is True and cfg["skip_existing"] is True

    # unknown keys warn and are ignored
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, 'gpu = "H100"\nbogus = 1\n')))
    assert cli._load_config() == {"gpu": "H100"}
    assert "unknown config key 'bogus'" in capsys.readouterr().err

    # invalid TOML / types / ranges raise ValueError
    for bad in ('gpu = "', 'gpu = 1\n', 'mono = "yes"\n', 'preset = "slow"\n',
                'out_ext = "ogg"\n', 'sr = 100\n', 'parallel = 0\n',
                'window = 99\n', 'loudness = -100\n', 'true_peak = 5\n'):
        monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, bad)))
        with pytest.raises(ValueError):
            cli._load_config()

    # missing explicit file warns; missing default file is silent
    monkeypatch.setenv("REUSE_CONFIG", str(tmp_path / "nope.toml"))
    assert cli._load_config() == {}
    assert "does not exist" in capsys.readouterr().err
    monkeypatch.delenv("REUSE_CONFIG")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert cli._load_config() == {}
    assert capsys.readouterr().err == ""


def test_config_defaults_and_cli_override_in_dry_run(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _speech_like(2.0))
    out = tmp_path / "out"
    cfg_path = _write_config(tmp_path, (
        'gpu = "H100"\nout_ext = "mp3"\nparallel = 2\nmono = true\n'
        'loudness = -16.0\ntrue_peak = -2.0\nprogress = true\n'
    ))
    monkeypatch.setenv("REUSE_CONFIG", str(cfg_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["settings"]["gpu"] == "H100"
    assert data["settings"]["out_ext"] == "mp3"
    assert data["settings"]["mono"] is True
    assert data["settings"]["loudness"] == -16.0
    assert data["settings"]["true_peak"] == -2.0
    assert data["parallel"] == 2

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run", "--json",
                   "--gpu", "L40S", "--out-ext", "flac", "--parallel", "1",
                   "--loudness", "-14", "--true-peak", "-1.5"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["settings"]["gpu"] == "L40S"
    assert data["settings"]["out_ext"] == "flac"
    assert data["settings"]["loudness"] == -14.0
    assert data["settings"]["true_peak"] == -1.5
    assert data["parallel"] == 1

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "loudness -16 LUFS / -2 dBTP" in captured.out
    assert "note: --loudness runs locally after the GPU pass" in captured.out


def test_config_batch_only_keys_ignored_in_single_file_mode(tmp_path, monkeypatch, capsys):
    src = _write_wav(tmp_path / "in.wav", _speech_like(1.0))
    dst = tmp_path / "out.wav"
    payload = _payload(tmp_path, "wav", _speech_like(1.0))
    backend = _fake_backend(monkeypatch, payload)
    cfg_path = _write_config(tmp_path, (
        f'out_dir = {json.dumps(str(tmp_path / "cfg_out"))}\nout_ext = "mp3"\nparallel = 4\n'
        'skip_existing = true\npreserve_tree = true\ntrust_existing = true\n'
    ))
    monkeypatch.setenv("REUSE_CONFIG", str(cfg_path))

    rc = cli.main(["enhance", str(src), str(dst)])
    assert rc == 0
    assert dst.exists() and dst.read_bytes() == payload
    assert not (tmp_path / "cfg_out").exists()
    assert len(backend.stream_calls) == 1
    assert "only applies to a batch" not in capsys.readouterr().err


def test_config_invalid_exits_2(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _write_wav(folder / "a.wav", _speech_like(1.0))
    out = tmp_path / "out"
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, "gpu = \n")))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run"])
    assert rc == 2
    assert "invalid config" in capsys.readouterr().err
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, "loudness = -100\n")))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run"])
    assert rc == 2
    assert "loudness" in capsys.readouterr().err


def test_config_applies_to_watch_and_cli_wins(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    folder.mkdir()
    _write_wav(folder / "a.wav", _speech_like(1.0))
    cfg_out = tmp_path / "cfg_out"
    cfg_path = _write_config(tmp_path, (
        f'out_dir = {json.dumps(str(cfg_out))}\nout_ext = "mp3"\nparallel = 3\ndeployed = true\n'
        'preset = "fast"\nloudness = -16.0\ntrue_peak = -2.0\nprogress = true\n'
    ))
    monkeypatch.setenv("REUSE_CONFIG", str(cfg_path))
    seen = []

    def fake_wave(args, wave, out_dir):
        seen.append((args, out_dir))
        return 0

    monkeypatch.setattr(cli, "_watch_run_wave", fake_wave)
    rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])
    assert rc == 0
    args, out_dir = seen[-1]
    assert out_dir == cfg_out
    assert args.out_ext == "mp3" and args.parallel == 3 and args.deployed is True
    assert args.preset == "fast" and args.loudness == -16.0 and args.true_peak == -2.0
    assert args.progress is True

    cli_out = tmp_path / "cli_out"
    rc = cli.main(["watch", str(folder), "--once", "--settle", "0", "--out-dir", str(cli_out),
                   "--out-ext", "flac", "--loudness", "-14", "--true-peak", "-1"])
    assert rc == 0
    args, out_dir = seen[-1]
    assert out_dir == cli_out
    assert args.out_ext == "flac" and args.loudness == -14.0 and args.true_peak == -1.0


# ---------------------------------------------------------------- completions
@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completion_scripts_cover_subcommands_and_flags(shell, capsys):
    rc = cli.main(["completion", shell])
    out = capsys.readouterr().out
    assert rc == 0 and out.strip()
    for sub in ("enhance", "analyze", "calibrate", "update", "doctor", "deploy",
                "web", "watch", "quick-action", "youtube-setup", "completion"):
        assert sub in out
    for flag in ("loudness", "true-peak", "out-ext", "deployed", "progress", "parallel"):
        assert flag in out
    if shell == "bash":
        assert "complete -F" in out
    elif shell == "zsh":
        assert "#compdef reuse" in out
    else:
        assert "complete -c reuse" in out


def test_completion_rejects_unknown_shell(capsys):
    assert cli.cmd_completion(argparse.Namespace(shell="nope")) == 2
    assert "unsupported shell" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main(["completion", "powershell"])
    assert exc.value.code == 2


def test_content_report_rounds_crop_outward_never_cuts_speech():
    base = {"speech_ratio": 0.2, "speech_seconds": 0.99, "non_speech_seconds": 4.0,
            "speech_start_s": 1.05, "speech_end_s": 2.04,
            "speech_segments": [[1.05, 2.04]], "analyzed_seconds": 5.0,
            "intro_dbfs": -20.0, "outro_dbfs": -20.0,
            "intro_speech_ratio": 0.0, "outro_speech_ratio": 0.0}
    rep = cli._content_report(base, 5.0)
    crop = rep["suggested_crop"]
    assert crop is not None
    assert crop["start"] <= 1.05 and crop["end"] >= 2.04
    assert crop == {"start": 1.0, "end": 2.1}

    noisy = {"speech_ratio": 0.6, "speech_seconds": 3.0, "non_speech_seconds": 2.0,
             "speech_start_s": 1.1, "speech_end_s": 4.1,
             "speech_segments": [[1.1, 4.1]], "analyzed_seconds": 5.1,
             "intro_dbfs": -20.0, "outro_dbfs": -80.0,
             "intro_speech_ratio": 0.0, "outro_speech_ratio": 0.0}
    rep = cli._content_report(noisy, 5.1)
    assert rep["suggested_crop"] == {"start": 1.1, "end": 4.1}


def test_analyze_non_finite_input_is_finite_and_strict_json(tmp_path, capsys):
    """NaN samples used to leak into analyze() and print literal NaN in --json."""
    import soundfile as sf

    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[100] = np.nan
    x[200] = np.inf
    path = tmp_path / "bad.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    a = analyze(path)
    assert all(np.isfinite(v) for v in (a["bandwidth_hz"], a["noise_floor_dbfs"],
                                        a["clipped_frac"], a["speech_ratio"]))
    assert a["clipped_frac"] == pytest.approx(1.0 / len(x))
    json.dumps(a, allow_nan=False)
    rc = cli.main(["analyze", str(path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    rows = json.loads(out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert rows and rows[0]["file"] == str(path)


def test_speech_metrics_sanitizes_non_finite_samples():
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[100] = np.nan
    x[200] = np.inf
    m = speech_metrics(x, SR)
    assert all(np.isfinite(v) for v in (m["speech_ratio"], m["speech_seconds"],
                                        m["non_speech_seconds"], m["analyzed_seconds"]))

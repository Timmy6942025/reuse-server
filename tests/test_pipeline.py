"""pipeline.process_audio with a passthrough enhancer (ffmpeg only, no GPU).

The enhancer is a stub whose __call__(wav, sr) returns the wav unchanged, so
anything the pipeline changes is its own doing: decode, crop, windowing,
overlap-add, resample back to the source rate and trim.
"""
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import process_audio  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)

SR = 16000


class StubEnhancer:
    """Passthrough enhancer that records how often it was called."""

    def __init__(self):
        self.calls = []

    def __call__(self, wav, sr):
        self.calls.append((int(len(wav)), int(sr)))
        return wav


def _signal(seconds, sr=SR, segments=None, silent=False, freq=440.0):
    n = int(round(sr * seconds))
    if segments is not None:
        parts = []
        for secs, f in segments:
            m = int(round(sr * secs))
            t = np.arange(m) / sr
            parts.append(np.zeros(m, np.float32) if f is None
                         else (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32))
        x = np.concatenate(parts)
        x = np.pad(x, (0, max(0, n - len(x))))[:n]
    elif silent:
        x = np.zeros(n, np.float32)
    else:
        t = np.arange(n) / sr
        x = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return x


def make_wav(path: Path, sr=SR, seconds=2.0, channels=2, **kw) -> Path:
    """Write a 16-bit WAV with the stdlib (fast; no ffmpeg process per test)."""
    x = _signal(seconds, sr, **kw)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    data = np.repeat(pcm[:, None], channels, axis=1) if channels > 1 else pcm[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(data).tobytes())
    return path


def read_wav(path: Path):
    """(sample_rate, channels, float32 frames) from a RIFF/WAVE file.

    The pipeline encodes WAV as pcm_f32le (format tag 3), which the stdlib
    wave module cannot read, so parse the two chunks we care about.
    """
    import struct

    blob = Path(path).read_bytes()
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE", "not a WAV file"
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(blob):
        cid = blob[pos:pos + 4]
        size = int.from_bytes(blob[pos + 4:pos + 8], "little")
        chunk = blob[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = chunk
        elif cid == b"data":
            data = chunk
        pos += 8 + size + (size & 1)
    assert fmt is not None and data is not None, "missing fmt/data chunk"
    tag, ch, sr, _, _, bits = struct.unpack_from("<HHLLHH", fmt)
    if tag == 3 and bits == 32:
        a = np.frombuffer(data, "<f4").astype(np.float32)
    elif tag == 1 and bits == 16:
        a = np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
    else:
        raise AssertionError(f"unsupported WAV format tag={tag} bits={bits}")
    return sr, ch, a.reshape(-1, ch)


def probe_audio(path: Path):
    """(duration, sample rate, channels) of the WAV outputs."""
    sr, ch, frames = read_wav(path)
    return len(frames) / sr, sr, ch


def dominant_hz(path: Path) -> float:
    sr, _, frames = read_wav(path)
    x = frames.mean(axis=1)
    spec = np.abs(np.fft.rfft(x))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spec)])


def _process(src: Path, out: Path, **kw) -> bytes:
    kw.setdefault("sr", SR)
    kw.setdefault("window", 0.5)
    kw.setdefault("hop", 0.25)
    kw.setdefault("silence_skip", True)
    kw.setdefault("out_fmt", "wav")
    enh = kw.pop("enh", StubEnhancer())
    data = process_audio(enh, src.read_bytes(), src.suffix, report=kw.pop("report", None), **kw)
    out.write_bytes(data)
    return data


# ---------------------------------------------------------------- layout
def test_stereo_in_stereo_out_restores_source_rate_and_duration(tmp_path):
    src = make_wav(tmp_path / "in.wav", sr=44100, seconds=1.0, channels=2, freq=440)
    out = tmp_path / "out.wav"
    _process(src, out, sr=16000)  # process at 16 kHz, must come back at 44.1 kHz

    dur, sr, ch = probe_audio(out)
    assert (sr, ch) == (44100, 2)
    assert dur == pytest.approx(1.0, abs=0.05)


def test_mono_flag_forces_one_channel(tmp_path):
    src = make_wav(tmp_path / "in.wav", sr=44100, seconds=1.0, channels=2)
    out = tmp_path / "out.wav"
    _process(src, out, sr=16000, mono=True)

    _, sr, ch = probe_audio(out)
    assert ch == 1
    assert sr == 44100  # rate restored even on the mono path


# ---------------------------------------------------------------- crop
@pytest.fixture
def segmented(tmp_path):
    """4 s stereo: silence, 440 Hz, 880 Hz, silence (one second each)."""
    return make_wav(tmp_path / "seg.wav", seconds=4.0, channels=2,
                    segments=[(1.0, None), (1.0, 440), (1.0, 880), (1.0, None)])


def test_crop_stereo_keeps_only_the_range(tmp_path, segmented):
    out = tmp_path / "out.wav"
    _process(segmented, out, start=1.2, end=1.8)

    dur, _, ch = probe_audio(out)
    assert ch == 2
    assert dur == pytest.approx(0.6, abs=0.05)
    assert dominant_hz(out) == pytest.approx(440, abs=25)


def test_crop_mono_path_honours_the_crop(tmp_path, segmented):
    """Regression: the mono branch once processed the whole file, ignoring start/end."""
    out = tmp_path / "out.wav"
    _process(segmented, out, mono=True, start=2.2, end=2.8)

    dur, _, ch = probe_audio(out)
    assert ch == 1
    assert dur == pytest.approx(0.6, abs=0.05)
    assert dominant_hz(out) == pytest.approx(880, abs=25)


def test_crop_end_zero_means_to_the_end(tmp_path, segmented):
    out = tmp_path / "out.wav"
    _process(segmented, out, start=1.0, end=0)

    dur, _, _ = probe_audio(out)
    assert dur == pytest.approx(3.0, abs=0.05)


def test_crop_entirely_outside_the_file_raises(segmented):
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="empty crop"):
        process_audio(enh, segmented.read_bytes(), ".wav", SR, 0.5, 0.25, True, start=10.0)


def test_crop_end_before_start_raises(segmented):
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="empty crop"):
        process_audio(enh, segmented.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                      start=2.0, end=1.0)


# ---------------------------------------------------------------- validation
def _short_wav(tmp_path):
    return make_wav(tmp_path / "short.wav", seconds=0.5, channels=1)


@pytest.mark.parametrize("kw, match", [
    ({"window": 31.0, "hop": 15.0}, "window must be"),
    ({"window": 0.5, "hop": 0.6}, "must not exceed window"),
    ({"sr": 4000}, "sample rate must be"),
    ({"sr": 50000}, "sample rate must be"),
])
def test_invalid_config_raises_value_error(tmp_path, kw, match):
    src = _short_wav(tmp_path)
    params = {"sr": SR, "window": 0.5, "hop": 0.25}
    params.update(kw)
    with pytest.raises(ValueError, match=match):
        process_audio(StubEnhancer(), src.read_bytes(), ".wav", params["sr"],
                      params["window"], params["hop"], False)


# ---------------------------------------------------------------- silence
def test_silence_skip_never_calls_the_enhancer(tmp_path):
    src = make_wav(tmp_path / "silence.wav", seconds=2.0, channels=2, silent=True)
    out = tmp_path / "out.wav"
    enh = StubEnhancer()
    _process(src, out, enh=enh, silence_skip=True, window=0.5, hop=0.25)

    assert enh.calls == []
    assert out.stat().st_size > 0


# ---------------------------------------------------------------- progress
def test_progress_events_are_monotonic_0_to_1(tmp_path):
    src = make_wav(tmp_path / "tone.wav", seconds=1.0, channels=2)
    events = []
    _process(src, tmp_path / "out.wav", enh=StubEnhancer(),
             report=lambda stage, **info: events.append({"stage": stage, **info}))

    stages = [e["stage"] for e in events]
    assert stages.index("decoding") < stages.index("enhancing") < stages.index("encoding")
    progress = [e["progress"] for e in events if "progress" in e]
    assert progress, "no progress events reported"
    assert progress[0] == 0.0
    assert progress[-1] == 1.0
    assert progress == sorted(progress), "progress must never go backwards"
    assert all(0.0 <= p <= 1.0 for p in progress)


# ---------------------------------------------------------------- mp4 muxing
def test_cover_art_is_not_a_video(tmp_path):
    """An MP3's embedded cover must not count as a video stream (the mux would
    then keep the picture and silently drop all audio)."""
    import subprocess
    from pipeline import _has_video

    mp3 = tmp_path / "cover.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=duration=1",
                    "-f", "lavfi", "-i", "color=red:s=32x32:d=0.5",
                    "-map", "0:a", "-map", "1:v", "-c:v", "mjpeg",
                    "-disposition:v", "attached_pic", str(mp3)], check=True, timeout=60)
    assert not _has_video(str(mp3))


# ---------------------------------------------------------------- dual mono
def _calls_for(tmp_path, name, channels):
    enh = StubEnhancer()
    src = make_wav(tmp_path / f"{name}.wav", seconds=1.0, channels=channels)
    _process(src, tmp_path / f"{name}_out.wav", enh=enh)
    return enh


def test_dual_mono_is_processed_once_but_stays_stereo(tmp_path):
    """Identical channels are one signal: the work of a mono file, one channel each."""
    mono = _calls_for(tmp_path, "mono", 1)
    dup = _calls_for(tmp_path, "dup", 2)
    assert len(dup.calls) == len(mono.calls)   # not two identical passes
    _, _, ch = probe_audio(tmp_path / "dup_out.wav")
    assert ch == 2                            # the source layout is kept


def test_true_stereo_is_processed_per_channel(tmp_path):
    t = np.arange(SR) / SR
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t),
                       0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    pcm = np.clip(np.round(stereo * 32767), -32768, 32767).astype("<i2")
    src = tmp_path / "real.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    enh = StubEnhancer()
    _process(src, tmp_path / "out.wav", enh=enh)
    mono = _calls_for(tmp_path, "mono", 1)
    assert len(enh.calls) == 2 * len(mono.calls)  # different channels: both are real

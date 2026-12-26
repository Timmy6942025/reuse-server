"""pipeline.process_audio with a passthrough enhancer (ffmpeg only, no GPU).

The enhancer is a stub whose __call__(wav, sr) returns the wav unchanged, so
anything the pipeline changes is its own doing: decode, crop, windowing,
overlap-add, resample back to the source rate and trim.
"""
import json
import shutil
import subprocess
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


def _write_mono(path: Path, x: np.ndarray, sr=SR) -> Path:
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def test_quiet_intro_is_enhanced_not_passed_through(tmp_path):
    """A quiet head window must not pass the original intro through: the OLA
    crossfade would otherwise make the first ~1 s sound unenhanced."""
    t = np.arange(int(2.0 * SR)) / SR
    x = np.where(t < 0.5, 0.001 * np.sin(2 * np.pi * 440 * t),
                 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    src = _write_mono(tmp_path / "quiet_intro.wav", x)

    class Doubler:
        def __init__(self):
            self.calls = []

        def __call__(self, wav, sr):
            self.calls.append(len(wav))
            return wav * 2.0

    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, silence_skip=True, window=1.0, hop=0.5)
    _, _, frames = read_wav(out)
    y = frames[:, 0]
    head_in = float(np.sqrt(np.mean(x[int(0.05 * SR):int(0.1 * SR)] ** 2)))
    head_out = float(np.sqrt(np.mean(y[int(0.05 * SR):int(0.1 * SR)] ** 2)))
    assert head_out == pytest.approx(2.0 * head_in, rel=0.1)  # enhanced, not original
    assert enh.calls[0] == int(1.0 * SR)  # the quiet head half-window is skipped
    assert len(enh.calls) == 4  # dropped, not processed (5 windows without the fix)

    # The body is identical to processing every window (silence_skip off).
    out2 = tmp_path / "out_noskip.wav"
    _process(src, out2, enh=Doubler(), silence_skip=False, window=1.0, hop=0.5)
    _, _, frames2 = read_wav(out2)
    body = slice(int(0.05 * SR), None)
    assert np.allclose(y[body], frames2[body, 0], atol=1e-5)


def test_all_quiet_file_still_skips_every_window(tmp_path):
    t = np.arange(int(2.0 * SR)) / SR
    x = (0.001 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src = _write_mono(tmp_path / "all_quiet.wav", x)
    enh = StubEnhancer()
    _process(src, tmp_path / "out.wav", enh=enh, silence_skip=True, window=1.0, hop=0.5)
    assert enh.calls == []


# ---------------------------------------------------------------- start context
def _quiet_intro(seconds=1.5, total=4.0, freq=440.0, seed=7):
    """`seconds` of -40 dBFS room tone followed by a speech-like tone."""
    rng = np.random.default_rng(seed)
    tone = (rng.standard_normal(int(seconds * SR)) * 0.01).astype(np.float32)
    t = np.arange(int(round((total - seconds) * SR))) / SR
    speech = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.concatenate([tone, speech])


class StartMute:
    """Mimics the model's start-of-chunk transient: mutes the first 0.5 s of
    every chunk it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, wav, sr):
        self.calls.append(len(wav))
        out = np.array(wav, dtype=np.float32, copy=True)
        out[:int(0.5 * sr)] = 0.0
        return out


def test_quiet_intro_first_chunk_gets_left_context(tmp_path):
    """A quiet head chunk is padded with 0.5 s of its own start, so the
    model's start-of-chunk transient lands in the pad and is trimmed off."""
    x = _quiet_intro()
    src = _write_mono(tmp_path / "quiet_intro.wav", x)
    enh = StartMute()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, silence_skip=True, window=2.0, hop=1.0)

    assert enh.calls[0] == int(1.5 * SR)  # 1 s head chunk + 0.5 s pad
    assert enh.calls[1] == int(2.0 * SR)  # later windows are not padded
    _, _, frames = read_wav(out)
    y = frames[:, 0]
    # Without the pad the head chunk's first 0.5 s is muted; with it the
    # transient is trimmed away and the intro keeps its level.
    assert np.sqrt(np.mean(y[:int(0.1 * SR)] ** 2)) > 0.5 * np.sqrt(np.mean(x[:int(0.1 * SR)] ** 2))


def test_quiet_intro_pad_is_trimmed_and_aligned(tmp_path):
    """The pad is trimmed off the output: a linear enhancer gives 2x the input
    at the original alignment, not a 0.5 s shift."""
    x = _quiet_intro()
    src = _write_mono(tmp_path / "quiet_intro.wav", x)

    class Doubler:
        def __init__(self):
            self.calls = []

        def __call__(self, wav, sr):
            self.calls.append(len(wav))
            return wav * 2.0

    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, silence_skip=True, window=2.0, hop=1.0)
    assert enh.calls[0] == int(1.5 * SR)  # padded
    _, _, frames = read_wav(out)
    y = frames[:, 0]
    assert len(y) == len(x)
    assert np.allclose(y, 2.0 * x, atol=1e-3)


def test_quiet_intro_padding_leaves_the_body_identical(tmp_path, monkeypatch):
    """Only the first window's support [0, W/2] changes; the rest is bit-identical."""
    import pipeline

    x = _quiet_intro()
    src = _write_mono(tmp_path / "quiet_intro.wav", x)
    padded = tmp_path / "padded.wav"
    _process(src, padded, enh=StartMute(), silence_skip=True, window=2.0, hop=1.0)
    monkeypatch.setattr(pipeline, "_start_pad", lambda *a, **k: 0)
    plain = tmp_path / "plain.wav"
    _process(src, plain, enh=StartMute(), silence_skip=True, window=2.0, hop=1.0)

    _, _, a = read_wav(padded)
    _, _, b = read_wav(plain)
    body = slice(int(1.0 * SR), None)  # W/2 = 1.0 s: window 0's weight is 0 here
    assert np.array_equal(a[body, 0], b[body, 0])
    assert not np.array_equal(a[:int(0.5 * SR), 0], b[:int(0.5 * SR), 0])


def test_normal_speech_start_is_not_padded(tmp_path, monkeypatch):
    """A normal speech start (loud first chunk) is left exactly as it was."""
    import pipeline

    t = np.arange(int(4.0 * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src = _write_mono(tmp_path / "speech.wav", x)
    enh = StubEnhancer()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, silence_skip=True, window=2.0, hop=1.0)
    assert enh.calls[0] == (int(1.0 * SR), SR)  # head half-window, no pad
    assert all(n in (int(1.0 * SR), int(2.0 * SR)) for n, _ in enh.calls)

    monkeypatch.setattr(pipeline, "_start_pad", lambda *a, **k: 0)
    plain = tmp_path / "plain.wav"
    _process(src, plain, enh=StubEnhancer(), silence_skip=True, window=2.0, hop=1.0)
    assert out.read_bytes() == plain.read_bytes()


def test_quiet_intro_with_speech_in_first_chunk_is_not_padded(tmp_path):
    """A short quiet intro inside a chunk that also has speech does not trigger
    the pad: the model already suppresses it without a start transient."""
    x = _quiet_intro(seconds=0.5, total=4.0)
    src = _write_mono(tmp_path / "quiet_then_speech.wav", x)
    enh = StubEnhancer()
    _process(src, tmp_path / "out.wav", enh=enh, silence_skip=True, window=2.0, hop=1.0)
    assert enh.calls[0] == (int(1.0 * SR), SR)


def test_quiet_intro_pads_each_stereo_channel(tmp_path):
    rng = np.random.default_rng(7)
    n = int(4.0 * SR)
    t = np.arange(n) / SR
    head = int(1.5 * SR)
    left = np.concatenate([rng.standard_normal(head) * 0.01,
                           0.3 * np.sin(2 * np.pi * 440 * t[:n - head])]).astype(np.float32)
    right = np.concatenate([rng.standard_normal(head) * 0.01,
                            0.3 * np.sin(2 * np.pi * 660 * t[:n - head])]).astype(np.float32)
    pcm = np.clip(np.round(np.stack([left, right], axis=1) * 32767), -32768, 32767).astype("<i2")
    src = tmp_path / "stereo_quiet.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    enh = StubEnhancer()
    _process(src, tmp_path / "out.wav", enh=enh, silence_skip=True, window=2.0, hop=1.0)
    assert len(enh.calls) == 10  # 5 windows x 2 channels
    assert enh.calls[0] == (int(1.5 * SR), SR)  # channel 0's head chunk padded
    assert enh.calls[5] == (int(1.5 * SR), SR)  # channel 1's head chunk padded


def test_start_pad_gate():
    from reuse_core.chunking import Window
    from pipeline import _start_pad

    W = 2 * SR
    quiet = np.full(20, 10 ** (-40 / 20), dtype=np.float32)
    loud = np.full(20, 10 ** (-10 / 20), dtype=np.float32)
    head = [Window(-W // 2, W // 2), Window(0, W)]
    assert _start_pad(quiet, SR, head, 4 * SR) == int(0.5 * SR)
    assert _start_pad(loud, SR, head, 4 * SR) == 0
    assert _start_pad(quiet, SR, [Window(-W // 2, W // 2, skip=True), Window(0, W)], 4 * SR) == 0
    assert _start_pad(quiet, SR, [Window(0, W), Window(W // 2, W + W // 2)], 4 * SR) == 0
    assert _start_pad(quiet, SR, [Window(0, 5 * SR)], 5 * SR) == int(0.5 * SR)
    assert _start_pad(quiet, SR, [Window(0, 30 * SR)], 30 * SR) == 0  # 30 s ceiling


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


# ---------------------------------------------------------------- strided OLA write
def test_true_stereo_channels_stay_distinct(tmp_path):
    """The per-channel OLA writes straight into a strided view of out.raw; a
    mistake there would put one channel's audio in both."""
    t = np.arange(SR) / SR
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t),
                       0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    pcm = np.clip(np.round(stereo * 32767), -32768, 32767).astype("<i2")
    src = tmp_path / "pair.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    out = tmp_path / "pair_out.wav"
    _process(src, out)

    sr, ch, frames = read_wav(out)
    assert ch == 2
    freqs = np.fft.rfftfreq(len(frames), 1 / sr)
    for c, want in ((0, 440), (1, 660)):
        got = freqs[np.argmax(np.abs(np.fft.rfft(frames[:, c])))]
        assert got == pytest.approx(want, abs=25)


# ---------------------------------------------------------------- out_path
def test_out_path_writes_the_file_and_returns_its_path(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=1.0, channels=2)
    dst = tmp_path / "big.flac"
    got = process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                        out_fmt="flac", out_path=str(dst))

    assert got == str(dst)
    assert dst.stat().st_size > 0
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_name,sample_rate,channels,duration:format=duration",
                        "-of", "json", str(dst)], capture_output=True, text=True, check=True)
    st = json.loads(r.stdout)["streams"][0]
    assert st["codec_name"] == "flac"
    assert int(st["channels"]) == 2
    assert float(json.loads(r.stdout)["format"]["duration"]) == pytest.approx(1.0, abs=0.05)


def test_without_out_path_the_result_is_still_bytes(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=0.5, channels=1)
    data = process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                         out_fmt="wav")
    assert isinstance(data, bytes) and data[:4] == b"RIFF"


# ---------------------------------------------------------------- cancel
def test_cancel_before_start_raises(tmp_path):
    import threading

    src = make_wav(tmp_path / "in.wav", seconds=0.5, channels=1)
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                      cancel=ev)


def test_cancel_mid_file_stops_at_the_next_window(tmp_path):
    import threading

    src = make_wav(tmp_path / "in.wav", seconds=2.0, channels=2)
    ev = threading.Event()
    enh = StubEnhancer()

    def report(stage, **info):
        if stage == "enhancing" and len(enh.calls) >= 1:
            ev.set()  # the client vanished while the first window ran

    with pytest.raises(RuntimeError, match="cancelled"):
        process_audio(enh, src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                      report=report, cancel=ev)
    assert len(enh.calls) < 8  # a 2 s file at 0.5/0.25 is far more windows than this


# ---------------------------------------------------------------- peak guard
@pytest.mark.parametrize("channels", [1, 2])
def test_overshoot_is_scaled_to_fit_instead_of_clipping(tmp_path, channels):
    """A model transient above full scale (e.g. a start burst on loud noise)
    must be scaled by one constant, not hard-clipped by the PCM encoder."""
    src = make_wav(tmp_path / "in.wav", seconds=1.0, channels=channels, freq=440)

    class Hot:
        def __call__(self, wav, sr):
            return wav * 5.0  # 0.3 * 5 = 1.5: past full scale

    out = tmp_path / "out.wav"
    _process(src, out, enh=Hot(), window=0.5, hop=0.25)
    _, _, frames = read_wav(out)
    assert float(np.abs(frames).max()) == pytest.approx(0.999, abs=1e-3)
    _, _, src_frames = read_wav(src)
    x, y = src_frames[:, 0], frames[:, 0]
    body = slice(int(0.05 * SR), int(0.95 * SR))
    loud = np.abs(x[body]) > 0.05
    ratio = y[body][loud] / x[body][loud]
    assert np.allclose(ratio, 5.0 * 0.999 / 1.5, rtol=0.03)  # scaled, not clipped


def test_overshoot_does_not_clip_in_flac(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=1.0, channels=1, freq=440)

    class Hot:
        def __call__(self, wav, sr):
            return wav * 5.0

    out = tmp_path / "out.flac"
    _process(src, out, enh=Hot(), window=0.5, hop=0.25, out_fmt="flac")
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "f32le",
                        "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True)
    y = np.frombuffer(r.stdout, "<f4")
    assert float(np.abs(y).max()) == pytest.approx(0.999, abs=1e-3)
    assert not np.any(np.abs(y) >= 0.9999)  # no full-scale clipped samples


def test_output_within_full_scale_is_not_scaled(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=1.0, channels=1, freq=440)

    class Loud:
        def __call__(self, wav, sr):
            return wav * 2.0  # 0.6: fits, must be left alone

    out = tmp_path / "out.wav"
    _process(src, out, enh=Loud(), window=0.5, hop=0.25)
    _, _, frames = read_wav(out)
    assert float(np.abs(frames).max()) == pytest.approx(0.6, abs=0.01)


def _write_float_wav(path: Path, x: np.ndarray, sr: int = SR) -> Path:
    import soundfile as sf

    sf.write(path, np.asarray(x, dtype=np.float32), sr, subtype="FLOAT")
    return path


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_samples_are_sanitized_not_zeroing_the_output(tmp_path, bad):
    """One inf sample used to make _limit_peak compute gain 0 and zero the file;
    NaN samples survived into the WAV output."""
    x = _signal(0.5, SR, freq=440)
    x[100] = bad
    src = _write_float_wav(tmp_path / "bad.wav", x)
    out = tmp_path / "out.wav"
    _process(src, out, window=0.5, hop=0.25)
    _, _, frames = read_wav(out)
    assert np.isfinite(frames).all()
    assert float(np.abs(frames).max()) == pytest.approx(0.3, abs=0.02)
    assert frames[100, 0] == 0.0


def test_limit_peak_scales_finite_overshoot_and_drops_non_finite(tmp_path):
    from pipeline import _limit_peak

    x = np.full(1000, 1.5, dtype=np.float32)
    x[10] = np.inf
    x[20] = np.nan
    raw = tmp_path / "x.raw"
    x.tofile(raw)
    gain = _limit_peak(str(raw), len(x), 1)
    y = np.fromfile(raw, dtype=np.float32)
    assert np.isfinite(y).all()
    assert y[10] == 0.0 and y[20] == 0.0
    assert gain == pytest.approx(0.999 / 1.5)
    assert float(np.abs(y).max()) == pytest.approx(0.999, abs=1e-4)


def test_dual_mono_detection_ignores_non_finite_samples(tmp_path):
    """An inf in one channel made diff == peak == inf, so true stereo was
    treated as dual mono and the second channel was overwritten."""
    from pipeline import _dual_mono_raw

    t = np.arange(SR) / SR
    left = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    right = (0.3 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
    left[100] = np.inf
    raw = tmp_path / "st.raw"
    np.stack([left, right], axis=1).astype(np.float32).tofile(raw)
    assert _dual_mono_raw(str(raw), len(t), 2) is False
    np.stack([left, left], axis=1).astype(np.float32).tofile(raw)
    assert _dual_mono_raw(str(raw), len(t), 2) is True


# ---------------------------------------------------------------- formats
def test_unknown_output_format_is_rejected(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=0.5, channels=1)
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="unknown output format"):
        process_audio(enh, src.read_bytes(), ".wav", SR, 0.5, 0.25, True, out_fmt="ogg")
    assert enh.calls == []  # caught before any GPU work


def test_mp3_refuses_more_than_two_channels(tmp_path):
    """libmp3lame would silently downmix 5.1 to stereo and drop the LFE."""
    src = make_wav(tmp_path / "six.wav", seconds=0.5, channels=6)
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="at most 2 channels"):
        process_audio(enh, src.read_bytes(), ".wav", SR, 0.5, 0.25, True, out_fmt="mp3")
    assert enh.calls == []


def test_mp3_downmix_is_allowed_with_mono(tmp_path):
    src = make_wav(tmp_path / "six.wav", seconds=0.5, channels=6)
    out = tmp_path / "six.mp3"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                  out_fmt="mp3", mono=True, out_path=str(out))
    assert out.stat().st_size > 0


def test_mp3_clamps_a_hi_res_source_to_48k(tmp_path):
    """Every >48 kHz source used to fail the mp3 encoder outright."""
    src = make_wav(tmp_path / "hires.wav", sr=96000, seconds=0.5, channels=1)
    out = tmp_path / "hires.mp3"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", 48000, 0.5, 0.25, True,
                  out_fmt="mp3", out_path=str(out))

    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert int(r.stdout.strip()) == 48000


def test_wav_output_still_keeps_the_source_rate(tmp_path):
    src = make_wav(tmp_path / "in.wav", sr=44100, seconds=0.5, channels=2)
    out = tmp_path / "out.wav"
    _process(src, out, sr=16000, out_fmt="wav")
    _, sr, ch = probe_audio(out)
    assert (sr, ch) == (44100, 2)


@pytest.mark.parametrize("src_rate,expected", [(4000, 8000), (7350, 8000), (40000, 44100)])
def test_mp3_snaps_an_unsupported_source_rate(tmp_path, src_rate, expected):
    """libmp3lame only accepts a fixed rate table; 4/7.35/40 kHz used to fail
    the encoder after the GPU pass."""
    src = make_wav(tmp_path / "in.wav", sr=src_rate, seconds=0.5, channels=1)
    out = tmp_path / "out.mp3"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                  out_fmt="mp3", out_path=str(out))
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert int(r.stdout.strip()) == expected


@pytest.mark.parametrize("src_rate,expected", [(4000, 7350), (40000, 44100), (50000, 48000)])
def test_m4a_snaps_an_unsupported_source_rate(tmp_path, src_rate, expected):
    src = make_wav(tmp_path / "in.wav", sr=src_rate, seconds=0.5, channels=1)
    out = tmp_path / "out.m4a"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                  out_fmt="m4a", out_path=str(out))
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert int(r.stdout.strip()) == expected


def test_mp4_snaps_an_unsupported_audio_rate(tmp_path):
    src = tmp_path / "clip.mov"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=duration=1",
                    "-f", "lavfi", "-i", "color=c=blue:s=32x32:d=1",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "40000",
                    "-shortest", str(src)], check=True, timeout=120)
    out = tmp_path / "out.mp4"
    process_audio(StubEnhancer(), src.read_bytes(), ".mov", SR, 0.5, 0.25, True,
                  out_fmt="mp4", out_path=str(out))
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(out)],
                       capture_output=True, text=True, check=True)
    assert int(r.stdout.strip()) == 44100


@pytest.mark.parametrize("fmt,src_rate,expected", [
    ("mp3", 4000, 8000), ("mp3", 7350, 8000), ("mp3", 40000, 44100),
    ("mp3", 50000, 48000), ("mp3", 96000, 48000), ("mp3", 44100, 44100),
    ("m4a", 4000, 7350), ("m4a", 40000, 44100), ("m4a", 50000, 48000),
    ("m4a", 60000, 64000), ("m4a", 80000, 88200), ("m4a", 192000, 96000),
    ("mp4", 40000, 44100), ("wav", 40000, 40000), ("flac", 96000, 96000),
])
def test_out_rate_snaps_to_encoder_supported_rates(fmt, src_rate, expected):
    from pipeline import _out_rate

    assert _out_rate(fmt, src_rate) == expected


def test_flac_refuses_more_than_eight_channels_before_enhancing(tmp_path):
    """FLAC tops out at 8 channels; failing after the GPU pass wasted the run."""
    import soundfile as sf

    x = np.stack([_signal(0.25, SR, freq=200 + 50 * c) for c in range(9)], axis=1)
    src = tmp_path / "nine.wav"
    sf.write(src, x.astype(np.float32), SR, subtype="PCM_16")
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="at most 8 channels"):
        process_audio(enh, src.read_bytes(), ".wav", SR, 0.5, 0.25, True, out_fmt="flac")
    assert enh.calls == []


def test_wav_carries_more_than_eight_channels(tmp_path):
    import soundfile as sf

    x = np.stack([_signal(0.25, SR, freq=200 + 50 * c) for c in range(9)], axis=1)
    src = tmp_path / "nine.wav"
    sf.write(src, x.astype(np.float32), SR, subtype="PCM_16")
    out = tmp_path / "out.wav"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                  out_fmt="wav", out_path=str(out))
    _, _, ch = probe_audio(out)
    assert ch == 9


# ---------------------------------------------------------------- mp4 checks
def test_mp4_without_a_video_stream_fails_before_enhancing(tmp_path):
    src = make_wav(tmp_path / "audio.wav", seconds=0.5, channels=1)
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="no video stream"):
        process_audio(enh, src.read_bytes(), ".wav", SR, 0.5, 0.25, True, out_fmt="mp4")
    assert enh.calls == []  # no GPU pass was paid for


def _make_video(path: Path, seconds: float = 1.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}",
                    "-f", "lavfi", "-i", f"color=c=blue:s=32x32:d={seconds}",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True, timeout=120)
    return path


def test_mp4_crop_past_the_video_end_fails_before_enhancing(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=1.0)
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="past the end of the video"):
        process_audio(enh, src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                      out_fmt="mp4", start=5.0)
    assert enh.calls == []


def test_mp4_mux_replaces_the_sound_and_keeps_the_picture(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=1.0)
    out = tmp_path / "out.mp4"
    got = process_audio(StubEnhancer(), src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                        out_fmt="mp4", out_path=str(out))
    assert got == str(out)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    kinds = r.stdout.split()
    assert "video" in kinds and "audio" in kinds


def _make_delayed_video(path: Path, video_s: float = 2.0, audio_s: float = 2.0,
                        delay: float = 0.476) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"sine=duration={video_s}",
                    "-f", "lavfi", "-i", f"color=c=blue:s=32x32:d={video_s}",
                    "-itsoffset", str(delay), "-f", "lavfi", "-i", f"sine=duration={audio_s}",
                    "-map", "2:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
                   check=True, timeout=120)
    return path


def _make_short_video(path: Path, video_s: float = 1.0, audio_s: float = 2.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"sine=duration={audio_s}",
                    "-f", "lavfi", "-i", f"color=c=blue:s=32x32:d={video_s}",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
                   check=True, timeout=120)
    return path


def _stream_kinds(path: Path) -> list[str]:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return r.stdout.split()


def test_mp4_crop_past_the_video_end_with_delayed_audio_fails_before_enhancing(tmp_path):
    """Audio delayed 0.476 s in a 2 s video ends at 1.52 s on the audio timeline;
    a crop at 1.6 s used to mux a video-only MP4 (the audio stream vanished)."""
    src = _make_delayed_video(tmp_path / "delayed.mp4")
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="past the end of the video"):
        process_audio(enh, src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                      out_fmt="mp4", start=1.6)
    assert enh.calls == []


def test_mp4_crop_ending_past_the_video_fails_before_enhancing(tmp_path):
    """A 1 s picture with 2 s of sound must be rejected, not silently cut to 1 s."""
    src = _make_short_video(tmp_path / "short.mp4", video_s=1.0, audio_s=2.0)
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="crop ends at .* past the end of the video"):
        process_audio(enh, src.read_bytes(), ".mp4", SR, 0.5, 0.25, True, out_fmt="mp4")
    assert enh.calls == []


def test_mp4_crop_ending_past_delayed_audio_video_fails(tmp_path):
    """Crop 1.0 s to the end of a delayed 2 s audio track: the picture ends at
    1.52 s, so the 2.0 s crop used to be cut to ~0.55 s."""
    src = _make_delayed_video(tmp_path / "delayed.mp4")
    enh = StubEnhancer()
    with pytest.raises(ValueError, match="crop ends at .* past the end of the video"):
        process_audio(enh, src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                      out_fmt="mp4", start=1.0)
    assert enh.calls == []


def test_mp4_crop_with_delayed_audio_keeps_the_full_crop(tmp_path):
    """A crop that fits inside the delayed audio's video span keeps its length."""
    src = _make_delayed_video(tmp_path / "delayed.mp4")
    out = tmp_path / "out.mp4"
    process_audio(StubEnhancer(), src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                  out_fmt="mp4", start=0.5, end=1.5, out_path=str(out))
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,duration:format=duration", "-of", "json", str(out)],
                       capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert {s["codec_type"] for s in data["streams"]} == {"video", "audio"}
    assert float(data["format"]["duration"]) == pytest.approx(1.0, abs=0.1)


def test_mp4_no_crop_keeps_a_delayed_audio_track_in_sync(tmp_path):
    """A delayed audio track (start_time > 0) must stay at its offset in the
    output, not jump to container 0."""
    src = _make_delayed_video(tmp_path / "delayed.mp4", video_s=2.0, audio_s=1.5,
                              delay=0.4)
    out = tmp_path / "out.mp4"
    process_audio(StubEnhancer(), src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                  out_fmt="mp4", out_path=str(out))
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=start_time", "-of", "csv=p=0", str(out)],
                       capture_output=True, text=True, check=True)
    assert float(r.stdout.strip()) == pytest.approx(0.4, abs=0.1)


def test_mp4_short_video_with_aac_padding_is_not_rejected(tmp_path):
    """Normal AAC padding (up to ~0.03 s at 48 kHz) must not trip the end check."""
    src = _make_video(tmp_path / "clip.mp4", seconds=0.5)
    out = tmp_path / "out.mp4"
    process_audio(StubEnhancer(), src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                  out_fmt="mp4", out_path=str(out))
    assert set(_stream_kinds(out)) == {"video", "audio"}


def test_mp4_low_rate_aac_padding_is_not_rejected(tmp_path):
    """At 7350 Hz an AAC frame is 0.14 s; a 0.3 s video's padding is not a crop error."""
    src = tmp_path / "lowrate.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=duration=0.3",
                    "-f", "lavfi", "-i", "color=c=blue:s=32x32:d=0.3",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "7350", "-shortest",
                    str(src)], check=True, timeout=120)
    out = tmp_path / "out.mp4"
    process_audio(StubEnhancer(), src.read_bytes(), ".mp4", SR, 0.5, 0.25, True,
                  out_fmt="mp4", out_path=str(out))
    assert set(_stream_kinds(out)) == {"video", "audio"}


# ---------------------------------------------------------------- tags
def test_source_tags_reach_the_output(tmp_path):
    tagged = tmp_path / "tagged.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    "-metadata", "title=Evening Talk", "-metadata", "artist=Timmy",
                    str(tagged)], check=True, timeout=120)
    out = tmp_path / "tagged.flac"
    process_audio(StubEnhancer(), tagged.read_bytes(), ".mp3", SR, 0.5, 0.25, True,
                  out_fmt="flac", out_path=str(out))

    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", str(out)], capture_output=True, text=True, check=True)
    tags = {k.lower(): v for k, v in (json.loads(r.stdout)["format"].get("tags") or {}).items()}
    assert tags.get("title") == "Evening Talk"
    assert tags.get("artist") == "Timmy"


def test_untagged_input_skips_the_tag_remux(tmp_path):
    src = make_wav(tmp_path / "plain.wav", seconds=0.5, channels=1)
    out = tmp_path / "plain.flac"
    process_audio(StubEnhancer(), src.read_bytes(), ".wav", SR, 0.5, 0.25, True,
                  out_fmt="flac", out_path=str(out))
    assert out.stat().st_size > 0
    assert not list(tmp_path.glob("*.tagged*"))


# ---------------------------------------------------------------- context chunks
class Doubler:
    """Linear enhancer: output is 2x the input, so blending is exact."""

    def __init__(self):
        self.calls = []

    def __call__(self, wav, sr):
        self.calls.append((int(len(wav)), int(sr)))
        return np.asarray(wav, dtype=np.float32) * 2.0


def test_default_hop_uses_context_chunks(tmp_path):
    """hop=0 (auto) selects context-padded chunks: 2 s window, 0.5 s context
    each side, 1 s hop, 1 s crossfade, full-length edge windows."""
    src = make_wav(tmp_path / "in.wav", seconds=4.0, channels=1, freq=440)
    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0)
    assert enh.calls == [(2 * SR, SR)] * 3  # 3 full 2 s chunks
    _, _, frames = read_wav(out)
    x = _signal(4.0, SR, freq=440)
    assert np.allclose(frames[:, 0], 2.0 * x, atol=2e-3)


def test_context_short_file_is_one_flat_pass(tmp_path):
    src = make_wav(tmp_path / "short.wav", seconds=1.0, channels=1, freq=440)
    enh = Doubler()
    out = tmp_path / "ctx.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0)
    assert enh.calls == [(SR, SR)]
    _, _, frames = read_wav(out)
    assert np.allclose(frames[:, 0], 2.0 * _signal(1.0, SR, freq=440), atol=2e-3)
    # the same short file through the Hann path is the same flat pass
    hann = tmp_path / "hann.wav"
    _process(src, hann, enh=Doubler(), window=2.0, hop=1.0)
    assert out.read_bytes() == hann.read_bytes()


def _write_true_stereo(path: Path, left: np.ndarray, right: np.ndarray, sr=SR) -> Path:
    pcm = np.clip(np.round(np.stack([left, right], axis=1) * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def test_context_stereo_processes_both_channels(tmp_path):
    left = _signal(4.0, SR, freq=440)
    right = _signal(4.0, SR, freq=660)
    src = _write_true_stereo(tmp_path / "st.wav", left, right)
    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0)
    assert len(enh.calls) == 6  # 3 chunks x 2 channels
    assert all(c == (2 * SR, SR) for c in enh.calls)
    _, sr, ch = probe_audio(out)
    assert (sr, ch) == (SR, 2)
    _, _, frames = read_wav(out)
    assert np.allclose(frames[:, 0], 2.0 * left, atol=2e-3)
    assert np.allclose(frames[:, 1], 2.0 * right, atol=2e-3)


def test_context_auto_window_scales_with_the_sample_rate(tmp_path):
    """Band-limited 8 kHz file: auto window 30 s, context 2 s, hop 26 s."""
    sr = 8000
    src = make_wav(tmp_path / "long8k.wav", sr=sr, seconds=40.0, channels=1, freq=440)
    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, sr=sr, window=0.0, hop=0.0)
    assert enh.calls == [(30 * sr, sr), (30 * sr, sr)]  # full-length edge windows
    _, out_sr, ch = probe_audio(out)
    assert (out_sr, ch) == (sr, 1)
    _, _, frames = read_wav(out)
    x = _signal(40.0, sr, freq=440)
    assert np.allclose(frames[:, 0], 2.0 * x, atol=2e-3)


def test_context_silence_skip_passes_silent_chunks_through(tmp_path):
    t = np.arange(int(6.0 * SR)) / SR
    x = np.where(t < 2.5, 0.001 * np.sin(2 * np.pi * 440 * t),
                 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    src = _write_mono(tmp_path / "quiet_then_speech.wav", x)
    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0)
    # chunks 0 and 1 are silent (inputs [0,2] and [0.5,2.5]); 2..5 are enhanced
    assert len(enh.calls) == 4
    _, _, frames = read_wav(out)
    y = frames[:, 0]
    assert np.allclose(y[:int(1.5 * SR)], x[:int(1.5 * SR)], atol=2e-3)
    assert np.allclose(y[int(3.0 * SR):], 2.0 * x[int(3.0 * SR):], atol=2e-3)


def test_context_peak_guard_scales_an_overshoot(tmp_path):
    class Hot:
        def __call__(self, wav, sr):
            return np.asarray(wav, dtype=np.float32) * 5.0

    src = make_wav(tmp_path / "in.wav", seconds=4.0, channels=1, freq=440)
    out = tmp_path / "out.wav"
    _process(src, out, enh=Hot(), window=2.0, hop=0.0)
    _, _, frames = read_wav(out)
    peak = float(np.max(np.abs(frames)))
    assert 0.9 < peak <= 1.0


def test_context_progress_events_and_windowing_info(tmp_path):
    src = _write_true_stereo(tmp_path / "tone.wav", _signal(4.0, SR, freq=440),
                             _signal(4.0, SR, freq=660))
    events = []
    _process(src, tmp_path / "out.wav", enh=StubEnhancer(), window=2.0, hop=0.0,
             report=lambda stage, **info: events.append({"stage": stage, **info}))
    stages = [e["stage"] for e in events]
    assert stages.index("decoding") < stages.index("enhancing") < stages.index("encoding")
    progress = [e["progress"] for e in events if "progress" in e]
    assert progress[0] == 0.0 and progress[-1] == 1.0 and progress == sorted(progress)
    enh = [e for e in events if e["stage"] == "enhancing"]
    assert enh[0]["windowing"] == "context"
    assert enh[0]["window"] == 2.0 and enh[0]["hop"] == 1.0
    assert enh[0]["context"] == 0.5 and enh[0]["crossfade"] == 1.0
    assert enh[0]["windows_total"] == 6  # 3 chunks x 2 channels

    hann_events = []
    _process(src, tmp_path / "hann.wav", enh=StubEnhancer(), window=2.0, hop=1.0,
             report=lambda stage, **info: hann_events.append({"stage": stage, **info}))
    hann = [e for e in hann_events if e["stage"] == "enhancing"]
    assert hann[0]["windowing"] == "hann" and hann[0]["hop"] == 1.0


def test_context_start_pad_only_when_the_window_has_room(tmp_path):
    t = np.arange(int(1.0 * SR)) / SR
    quiet = (0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # -40 dBFS
    src = _write_mono(tmp_path / "quiet_short.wav", quiet)
    enh = StartMute()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0)
    assert enh.calls == [int(1.5 * SR)]  # 1 s file + 0.5 s pad (ceiling 1 s)
    _, _, frames = read_wav(out)
    y = frames[:, 0]
    assert np.sqrt(np.mean(y[:int(0.1 * SR)] ** 2)) > 0.5 * np.sqrt(
        np.mean(quiet[:int(0.1 * SR)] ** 2))

    # a long file's first chunk is a full 2 s edge window: no room for a pad
    t = np.arange(int(4.0 * SR)) / SR
    long_quiet = (0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src2 = _write_mono(tmp_path / "quiet_long.wav", long_quiet)
    enh2 = StartMute()
    _process(src2, tmp_path / "out2.wav", enh=enh2, window=2.0, hop=0.0)
    assert enh2.calls[0] == int(2.0 * SR)


def test_context_crop_and_dual_mono(tmp_path):
    x = _signal(4.0, SR, freq=440)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    src = tmp_path / "dual.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.ascontiguousarray(np.stack([pcm, pcm], axis=1)).tobytes())
    enh = Doubler()
    out = tmp_path / "out.wav"
    _process(src, out, enh=enh, window=2.0, hop=0.0, start=1.0, end=4.0)
    assert len(enh.calls) == 2  # dual mono: one channel, 2 chunks
    assert all(c == (2 * SR, SR) for c in enh.calls)
    dur, sr, ch = probe_audio(out)
    assert (sr, ch) == (SR, 2) and dur == pytest.approx(3.0, abs=0.05)
    _, _, frames = read_wav(out)
    crop = x[SR:4 * SR]
    assert np.allclose(frames[:, 0], 2.0 * crop, atol=2e-3)
    assert np.allclose(frames[:, 1], 2.0 * crop, atol=2e-3)


def _pipe_decode_reference(src: Path, dst_raw: Path, target_sr: int, channels: int = 1):
    """The original pipe decode: raw bytes + RMS envelope, for parity checks."""
    from reuse_core.audio import probe

    info = probe(src)
    block_frames = 1 << 16
    env_sq, acc_sq, acc_frames = [], 0.0, 0
    env_frames = max(1, int(round(0.1 * target_sr)))
    n_frames = 0
    dec_ch = info.channels if channels == 1 else channels
    ac = ["-ac", str(dec_ch)] if dec_ch != info.channels else []
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0",
           "-f", "f32le", *ac, "-ar", str(target_sr), "-"]
    with open(dst_raw, "wb") as fout, subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            raw = proc.stdout.read(block_frames * dec_ch * 4)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype=np.float32)
            if dec_ch > 1 and len(arr) % dec_ch:
                arr = arr[:len(arr) - (len(arr) % dec_ch)]
            if dec_ch > 1:
                arr = arr.reshape(-1, dec_ch)
                if channels == 1:
                    mono = arr.mean(axis=1)
                    fout.write(mono.tobytes())
                    arr = mono
                else:
                    fout.write(arr.tobytes())
                    arr = np.sqrt((arr.astype(np.float64) ** 2).mean(axis=1))
            else:
                fout.write(arr.tobytes())
            idx = 0
            while idx < len(arr):
                take = min(env_frames - acc_frames, len(arr) - idx)
                seg = arr[idx:idx + take]
                acc_sq += float((seg.astype(np.float64) ** 2).sum())
                acc_frames += take
                idx += take
                if acc_frames == env_frames:
                    env_sq.append(acc_sq / env_frames)
                    acc_sq, acc_frames = 0.0, 0
            n_frames += len(arr)
    if acc_frames > 0:
        env_sq.append(acc_sq / acc_frames)
    return np.sqrt(np.array(env_sq, dtype=np.float64)), n_frames


@pytest.mark.parametrize("channels,out_channels", [(1, 1), (2, 2), (2, 1)])
def test_decode_to_raw_matches_the_pipe_reference(tmp_path, channels, out_channels):
    from reuse_core.audio import decode_to_raw

    src = make_wav(tmp_path / "in.wav", sr=SR, seconds=1.5, channels=channels)
    got_raw = tmp_path / "got.raw"
    ref_raw = tmp_path / "ref.raw"
    info, env, n = decode_to_raw(str(src), got_raw, SR, channels=out_channels)
    ref_env, ref_n = _pipe_decode_reference(src, ref_raw, SR, channels=out_channels)
    assert n == ref_n == info.duration_s * SR
    assert got_raw.read_bytes() == ref_raw.read_bytes()
    assert np.array_equal(env, ref_env)


# ---------------------------------------------------------------- auto rate
def test_auto_rate_skips_the_unused_speech_metrics(tmp_path, monkeypatch):
    """The automatic rate only needs the content edge: the speech metrics in
    analyze() cost seconds on a long file and recommend_sr never reads them."""
    import pipeline as mod

    src = make_wav(tmp_path / "in.wav", sr=SR, seconds=1.0, channels=1, freq=440)
    seen = []
    real = mod.analyze

    def spy(path, *args, **kwargs):
        seen.append(kwargs)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(mod, "analyze", spy)
    _process(src, tmp_path / "out.wav", sr=0)
    assert seen and seen[0].get("speech") is False


def test_auto_rate_distinguishes_narrowband_and_wideband(tmp_path):
    """Pin the content-edge classification: 1 kHz tone -> 32 kHz, full-band
    noise at 48 kHz -> keep native 48 kHz."""
    from reuse_core.audio import analyze, recommend_sr

    sr = 48000
    t = np.arange(sr * 2) / sr

    def write(name, x):
        pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
        p = tmp_path / name
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        return p

    narrow = analyze(write("narrow.wav", 0.3 * np.sin(2 * np.pi * 1000 * t)), speech=False)
    rng = np.random.default_rng(0)
    wide = analyze(write("wide.wav", 0.2 * rng.standard_normal(len(t))), speech=False)
    assert narrow["bandwidth_hz"] < 7000
    assert wide["bandwidth_hz"] > 7000
    assert recommend_sr(narrow)[0] == 32000
    assert recommend_sr(wide)[0] == 48000


def test_band_bin_boundaries_match_rfftfreq():
    """The slice-based band density uses the same bin boundaries as the
    digitized rfftfreq grid, including low rates where Nyquist < 50 Hz."""
    from reuse_core.audio import _first_bins_at

    for sr in (100, 8000, 16000, 44100, 48000):
        for n in (997, 44100, 48007):
            nyq = sr / 2.0
            edges = np.geomspace(min(50.0, nyq / 2.0), nyq, 60)
            f = np.fft.rfftfreq(n, 1 / sr)
            expect = np.minimum(np.searchsorted(f, edges[1:-1], side="left"), len(f))
            assert np.array_equal(_first_bins_at(edges[1:-1], n, sr), expect)

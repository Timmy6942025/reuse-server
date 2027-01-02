"""pipeline.process_audio_stream: streaming encode must match process_audio.

A fake enhancer (no GPU) drives the real decode -> window -> OLA -> ffmpeg path.
The streaming result is reassembled from its chunks and patched header exactly
as the client does, then compared byte for byte with the non-streaming encoder.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402
from pipeline import process_audio, process_audio_stream  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)

SR = 16000


def make_wav(path: Path, seconds: float = 4.0, sr: int = SR, channels: int = 1,
             dual_mono: bool = False, freq: float = 220.0, silent: bool = False) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    chans = []
    for c in range(channels):
        if dual_mono and c > 0:
            chans.append(chans[0])
        elif silent:
            chans.append(np.zeros(len(t), dtype="<i2"))
        else:
            x = (0.25 * np.sin(2 * np.pi * (freq + 110 * c) * t)
                 + 0.1 * np.sin(2 * np.pi * (3 * freq + 110 * c) * t))
            chans.append((x * 32767).astype("<i2"))
    data = np.stack(chans, axis=1) if channels > 1 else chans[0]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return path


class FakeEnh:
    def __init__(self, gain: float = 0.8, linear: bool = False, delay: float = 0.0):
        self.gain = gain
        self.linear = linear
        self.delay = delay
        self.calls: list[tuple[int, int]] = []
        self.times: list[float] = []

    def __call__(self, wav, sr):
        self.times.append(time.monotonic())
        self.calls.append((int(len(wav)), int(sr)))
        if self.delay:
            time.sleep(self.delay)
        x = np.asarray(wav, dtype=np.float32) * self.gain
        if not self.linear:
            x = np.tanh(x)
        return x.astype(np.float32)


def stream_result(enh, data: bytes, suffix: str, out_path: Path, *, sr: int = SR,
                  window: float = 1.0, hop: float = 0.5, silence_skip: bool = True,
                  out_fmt: str = "flac", mono: bool = False, start: float = 0.0,
                  end: float = 0.0, cancel=None, events: list | None = None):
    """Run process_audio_stream and reassemble the client's part file.

    Chunk index 0 truncates the part file and a `restart` event resets it, so
    the overshoot fallback's aborted chunks never leak into the result.
    """
    chunks: list[tuple] = []
    buf = bytearray()

    def sink(item):
        chunks.append(item)
        _, ci, _total, chunk = item
        if ci == 0:
            buf.clear()
        buf.extend(chunk)

    def report(stage, **info):
        if events is not None:
            events.append((stage, info))
        if stage == "restart":
            buf.clear()

    res = process_audio_stream(
        enh, data, suffix, sr, window, hop, silence_skip, report, out_fmt,
        mono=mono, start=start, end=end, out_path=str(out_path), cancel=cancel,
        chunk_sink=sink)
    out = bytearray(buf)
    if res["header"]:
        out[:len(res["header"])] = res["header"]
    return bytes(out), res, chunks


def compare(tmp_path: Path, name: str, *, gain: float = 0.8, linear: bool = False,
            channels: int = 1, dual_mono: bool = False, window: float = 1.0,
            hop: float = 0.5, out_fmt: str = "flac", sr: int = SR, mono: bool = False,
            start: float = 0.0, end: float = 0.0, suffix: str = ".wav",
            data: bytes | None = None, silent: bool = False):
    src = tmp_path / f"{name}.wav"
    if data is None:
        make_wav(src, channels=channels, dual_mono=dual_mono, silent=silent)
        data = src.read_bytes()
    prod = tmp_path / f"{name}.prod.{out_fmt}"
    process_audio(FakeEnh(gain, linear), data, suffix, sr, window, hop, True, None,
                  out_fmt, mono=mono, start=start, end=end, out_path=str(prod))
    stream_path = tmp_path / f"{name}.stream.{out_fmt}"
    got, res, chunks = stream_result(
        FakeEnh(gain, linear), data, suffix, stream_path, sr=sr, window=window, hop=hop,
        out_fmt=out_fmt, mono=mono, start=start, end=end)
    assert got == prod.read_bytes(), name
    return res, chunks


# ---------------------------------------------------------------- byte identity
def test_streaming_matches_process_audio_mono(tmp_path):
    res, chunks = compare(tmp_path, "mono")
    assert res["restarted"] is False
    assert res["gpu_pass_s"] is not None and res["gpu_pass_s"] > 0
    assert chunks and all(c[0] == "chunk" for c in chunks)
    assert all(c[2] == 0 for c in chunks)  # streaming chunks have no total yet
    assert res["chunks"] == len(chunks)


def test_streaming_matches_process_audio_stereo(tmp_path):
    res, chunks = compare(tmp_path, "stereo", channels=2)
    assert res["restarted"] is False
    assert res["chunks"] == len(chunks)


def test_streaming_single_window_matches(tmp_path):
    res, _ = compare(tmp_path, "single", window=20.0, hop=10.0)
    assert res["restarted"] is False


def test_streaming_overshoot_restarts_and_matches(tmp_path):
    # gain 5.0 on a ~0.25 peak signal overshoots full scale (> 1.0)
    res, chunks = compare(tmp_path, "overshoot", gain=5.0, linear=True)
    assert res["restarted"] is True
    assert any(c[2] > 0 for c in chunks)  # the restarted file has a known total
    assert res["chunks"] == sum(1 for c in chunks if c[2] > 0)


def test_streaming_stereo_overshoot_restarts_and_matches(tmp_path):
    res, chunks = compare(tmp_path, "stereo_overshoot", gain=5.0, linear=True, channels=2)
    assert res["restarted"] is True
    assert any(c[2] > 0 for c in chunks)


def test_streaming_wav_output_matches(tmp_path):
    res, _ = compare(tmp_path, "mono_wav", out_fmt="wav")
    assert res["restarted"] is False
    res, _ = compare(tmp_path, "stereo_wav", out_fmt="wav", channels=2)
    assert res["restarted"] is False


def test_streaming_mono_flag_on_stereo_matches(tmp_path):
    res, _ = compare(tmp_path, "mono_flag", channels=2, mono=True)
    assert res["restarted"] is False


def test_streaming_crop_matches(tmp_path):
    res, _ = compare(tmp_path, "crop", start=1.0, end=3.0)
    assert res["restarted"] is False


def test_streaming_silent_file_matches_without_calling_the_enhancer(tmp_path):
    src = tmp_path / "silent.wav"
    make_wav(src, silent=True)
    data = src.read_bytes()
    enh = FakeEnh()
    prod = tmp_path / "silent.prod.flac"
    process_audio(FakeEnh(), data, ".wav", SR, 1.0, 0.5, True, None, "flac",
                  out_path=str(prod))
    got, res, _ = stream_result(enh, data, ".wav", tmp_path / "silent.stream.flac")
    assert got == prod.read_bytes()
    assert enh.calls == []


# ---------------------------------------------------------------- context windowing
def test_streaming_context_default_matches_process_audio(tmp_path):
    src = make_wav(tmp_path / "ctx.wav", seconds=8.0)
    data = src.read_bytes()
    prod = tmp_path / "ctx.prod.flac"
    process_audio(FakeEnh(), data, ".wav", SR, 4.0, 0.0, True, None, "flac",
                  out_path=str(prod))
    events: list = []
    got, res, _ = stream_result(FakeEnh(), data, ".wav", tmp_path / "ctx.stream.flac",
                                window=4.0, hop=0.0, events=events)
    assert got == prod.read_bytes()
    assert res["restarted"] is False and res["gpu_pass_s"] is not None
    enh = [info for stage, info in events if stage == "enhancing"]
    assert enh and enh[0]["windowing"] == "context"
    assert enh[0]["context"] == 1.0 and enh[0]["crossfade"] == 2.0
    assert enh[0]["hop"] == 2.0 and enh[0]["windows_total"] == 3


def test_streaming_context_stereo_matches_process_audio(tmp_path):
    src = make_wav(tmp_path / "ctx_stereo.wav", seconds=8.0, channels=2)
    data = src.read_bytes()
    prod = tmp_path / "ctx_stereo.prod.flac"
    process_audio(FakeEnh(), data, ".wav", SR, 4.0, 0.0, True, None, "flac",
                  out_path=str(prod))
    got, res, _ = stream_result(FakeEnh(), data, ".wav", tmp_path / "ctx_stereo.stream.flac",
                                window=4.0, hop=0.0)
    assert got == prod.read_bytes()
    assert res["restarted"] is False


def test_streaming_context_overshoot_restarts_and_matches(tmp_path):
    src = make_wav(tmp_path / "ctx_over.wav", seconds=8.0)
    data = src.read_bytes()
    prod = tmp_path / "ctx_over.prod.flac"
    process_audio(FakeEnh(5.0, linear=True), data, ".wav", SR, 4.0, 0.0, True, None,
                  "flac", out_path=str(prod))
    got, res, chunks = stream_result(FakeEnh(5.0, linear=True), data, ".wav",
                                     tmp_path / "ctx_over.stream.flac", window=4.0, hop=0.0)
    assert got == prod.read_bytes()
    assert res["restarted"] is True
    assert any(c[2] > 0 for c in chunks)


def test_streaming_context_keeps_context_windowing_for_mp3(tmp_path):
    src = make_wav(tmp_path / "ctx_mp3.wav", seconds=8.0)
    data = src.read_bytes()
    prod = tmp_path / "ctx_mp3.prod.mp3"
    process_audio(FakeEnh(), data, ".wav", SR, 4.0, 0.0, True, None, "mp3",
                  out_path=str(prod))
    got, res, chunks = stream_result(FakeEnh(), data, ".wav", tmp_path / "ctx_mp3.stream.mp3",
                                     window=4.0, hop=0.0, out_fmt="mp3")
    assert got == prod.read_bytes()
    assert res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)


def test_streaming_context_single_window_matches(tmp_path):
    res, _ = compare(tmp_path, "ctx_single", window=20.0, hop=0.0)
    assert res["restarted"] is False


def test_streaming_context_silent_file_matches_without_calling_the_enhancer(tmp_path):
    src = tmp_path / "ctx_silent.wav"
    make_wav(src, seconds=8.0, silent=True)
    data = src.read_bytes()
    enh = FakeEnh()
    prod = tmp_path / "ctx_silent.prod.flac"
    process_audio(FakeEnh(), data, ".wav", SR, 4.0, 0.0, True, None, "flac",
                  out_path=str(prod))
    got, res, _ = stream_result(enh, data, ".wav", tmp_path / "ctx_silent.stream.flac",
                                window=4.0, hop=0.0)
    assert got == prod.read_bytes()
    assert enh.calls == []


# ---------------------------------------------------------------- fallbacks
def test_streaming_falls_back_for_dual_mono(tmp_path):
    res, chunks = compare(tmp_path, "dual_mono", channels=2, dual_mono=True)
    assert res["restarted"] is False
    assert res["gpu_pass_s"] is None  # the non-streaming encoder ran
    assert chunks and all(c[2] > 0 for c in chunks)


def test_streaming_streams_mp3_and_matches_process_audio(tmp_path):
    res, chunks = compare(tmp_path, "mp3", out_fmt="mp3")
    assert res["restarted"] is False
    assert res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)


def test_streaming_streams_m4a_and_matches_process_audio(tmp_path):
    res, chunks = compare(tmp_path, "m4a", out_fmt="m4a")
    assert res["restarted"] is False
    assert res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)


def test_streaming_resamples_to_the_source_rate(tmp_path):
    res, chunks = compare(tmp_path, "sr_down", sr=24000)
    assert res["restarted"] is False
    assert res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)
    res, chunks = compare(tmp_path, "sr_down_wav", sr=24000, out_fmt="wav")
    assert res["restarted"] is False and res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)


def test_streaming_resamples_up_to_a_48k_source(tmp_path):
    src = make_wav(tmp_path / "in48.wav", sr=48000, seconds=4.0)
    data = src.read_bytes()
    prod = tmp_path / "up.prod.flac"
    process_audio(FakeEnh(), data, ".wav", 32000, 1.0, 0.5, True, None, "flac",
                  out_path=str(prod))
    got, res, chunks = stream_result(FakeEnh(), data, ".wav", tmp_path / "up.stream.flac",
                                     sr=32000, window=1.0, hop=0.5)
    assert got == prod.read_bytes()
    assert res["restarted"] is False and res["gpu_pass_s"] is not None
    assert chunks and all(c[2] == 0 for c in chunks)


def test_streaming_context_resamples_up_to_a_48k_source(tmp_path):
    src = make_wav(tmp_path / "in48ctx.wav", sr=48000, seconds=8.0)
    data = src.read_bytes()
    prod = tmp_path / "upctx.prod.flac"
    process_audio(FakeEnh(), data, ".wav", 32000, 4.0, 0.0, True, None, "flac",
                  out_path=str(prod))
    got, res, _ = stream_result(FakeEnh(), data, ".wav", tmp_path / "upctx.stream.flac",
                                sr=32000, window=4.0, hop=0.0)
    assert got == prod.read_bytes()
    assert res["restarted"] is False and res["gpu_pass_s"] is not None


def test_streaming_resampled_overshoot_restarts_and_matches(tmp_path):
    src = make_wav(tmp_path / "in48over.wav", sr=48000, seconds=4.0)
    data = src.read_bytes()
    prod = tmp_path / "upover.prod.flac"
    process_audio(FakeEnh(5.0, linear=True), data, ".wav", 32000, 1.0, 0.5, True, None,
                  "flac", out_path=str(prod))
    got, res, chunks = stream_result(FakeEnh(5.0, linear=True), data, ".wav",
                                     tmp_path / "upover.stream.flac", sr=32000,
                                     window=1.0, hop=0.5)
    assert got == prod.read_bytes()
    assert res["restarted"] is True
    assert any(c[2] > 0 for c in chunks)


def test_streaming_falls_back_for_tagged_source(tmp_path):
    plain = make_wav(tmp_path / "plain.wav")
    tagged = tmp_path / "tagged.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(plain),
                    "-metadata", "title=Evening Talk", "-metadata", "artist=Timmy",
                    "-c", "copy", str(tagged)], check=True, timeout=120)
    res, chunks = compare(tmp_path, "tagged", data=tagged.read_bytes())
    assert res["gpu_pass_s"] is None
    assert chunks and all(c[2] > 0 for c in chunks)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", str(tmp_path / "tagged.stream.flac")],
                       capture_output=True, text=True, check=True)
    import json
    tags = {k.lower(): v for k, v in (json.loads(r.stdout)["format"].get("tags") or {}).items()}
    assert tags.get("title") == "Evening Talk" and tags.get("artist") == "Timmy"


def _make_video(path: Path, seconds: float = 1.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}",
                    "-f", "lavfi", "-i", f"color=c=blue:s=32x32:d={seconds}",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True, timeout=120)
    return path


def test_streaming_mp4_streams_aac_during_pass_and_matches(tmp_path):
    src = _make_video(tmp_path / "clip.mp4")
    res, chunks = compare(tmp_path, "mp4", data=src.read_bytes(), suffix=".mp4",
                          out_fmt="mp4", window=0.5, hop=0.25)
    assert res["restarted"] is False
    # AAC encodes concurrently with the GPU pass, then the picture is stream-copied
    assert res["gpu_pass_s"] is not None
    assert chunks and all(c[2] > 0 for c in chunks)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(tmp_path / "mp4.stream.mp4")],
                       capture_output=True, text=True, check=True)
    kinds = r.stdout.split()
    assert "video" in kinds and "audio" in kinds


def test_streaming_mp4_crop_matches_process_audio(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=2.0)
    res, chunks = compare(tmp_path, "mp4crop", data=src.read_bytes(), suffix=".mp4",
                          out_fmt="mp4", window=0.5, hop=0.25, start=0.4, end=1.4)
    assert res["restarted"] is False and res["gpu_pass_s"] is not None
    assert chunks and all(c[2] > 0 for c in chunks)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(tmp_path / "mp4crop.stream.mp4")],
                       capture_output=True, text=True, check=True)
    assert float(r.stdout.strip()) == pytest.approx(1.0, abs=0.12)


def test_streaming_mp4_overshoot_restarts_and_matches(tmp_path):
    src = _make_video(tmp_path / "clip.mp4", seconds=1.0)
    res, chunks = compare(tmp_path, "mp4over", data=src.read_bytes(), suffix=".mp4",
                          out_fmt="mp4", window=0.5, hop=0.25, gain=20.0, linear=True)
    assert res["restarted"] is True and res["gpu_pass_s"] is not None
    assert chunks and all(c[2] > 0 for c in chunks)


def test_streaming_mp4_keeps_source_tags(tmp_path):
    plain = _make_video(tmp_path / "plain.mp4", seconds=1.0)
    tagged = tmp_path / "tagged.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(plain),
                    "-metadata", "title=Evening Talk", "-metadata", "artist=Timmy",
                    "-c", "copy", str(tagged)], check=True, timeout=120)
    res, chunks = compare(tmp_path, "mp4tag", data=tagged.read_bytes(), suffix=".mp4",
                          out_fmt="mp4", window=0.5, hop=0.25)
    assert res["gpu_pass_s"] is not None
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", str(tmp_path / "mp4tag.stream.mp4")],
                       capture_output=True, text=True, check=True)
    import json
    tags = {k.lower(): v for k, v in (json.loads(r.stdout)["format"].get("tags") or {}).items()}
    assert tags.get("title") == "Evening Talk" and tags.get("artist") == "Timmy"


# ---------------------------------------------------------------- progress / streaming
def test_streaming_progress_events_are_monotonic_0_to_1(tmp_path):
    src = make_wav(tmp_path / "in.wav", channels=2)
    events: list = []
    stream_result(FakeEnh(), src.read_bytes(), ".wav", tmp_path / "out.flac",
                  events=events)
    stages = [s for s, _ in events]
    assert stages[0] == "decoding" and "enhancing" in stages and stages[-1] == "encoding"
    progress = [info["progress"] for s, info in events if s == "enhancing"]
    assert progress == sorted(progress) and progress[0] == 0.0 and progress[-1] == 1.0
    channels = {info["channel"] for s, info in events
                if s == "enhancing" and "channel" in info}
    assert channels == {1, 2}


def test_streaming_emits_chunks_while_the_gpu_pass_is_still_running(tmp_path, monkeypatch):
    """The growing output file is tailed during the pass, not only after it."""
    monkeypatch.setattr(pipeline, "STREAM_CHUNK", 4096)
    src = make_wav(tmp_path / "long.wav", seconds=24.0)
    enh = FakeEnh(delay=0.01)
    chunk_times: list[float] = []

    def sink(item):
        chunk_times.append(time.monotonic())

    res = process_audio_stream(
        enh, src.read_bytes(), ".wav", SR, 1.0, 0.5, True, None, "flac",
        out_path=str(tmp_path / "out.flac"), chunk_sink=sink)
    assert res["restarted"] is False
    assert len(chunk_times) > 1
    assert chunk_times[0] < enh.times[-1]  # first chunk arrived before the pass ended


# ---------------------------------------------------------------- errors / cancel
def test_streaming_requires_a_chunk_sink(tmp_path):
    src = make_wav(tmp_path / "in.wav")
    with pytest.raises(ValueError, match="chunk_sink"):
        process_audio_stream(FakeEnh(), src.read_bytes(), ".wav", SR, 1.0, 0.5, True,
                             None, "flac", out_path=str(tmp_path / "out.flac"))


def test_streaming_rejects_unknown_format(tmp_path):
    src = make_wav(tmp_path / "in.wav")
    with pytest.raises(ValueError, match="unknown output format"):
        process_audio_stream(FakeEnh(), src.read_bytes(), ".wav", SR, 1.0, 0.5, True,
                             None, "ogg", out_path=str(tmp_path / "out.ogg"),
                             chunk_sink=lambda item: None)


def test_streaming_mp4_without_video_fails_before_enhancing(tmp_path):
    src = make_wav(tmp_path / "in.wav")
    enh = FakeEnh()
    with pytest.raises(ValueError, match="no video stream"):
        process_audio_stream(enh, src.read_bytes(), ".wav", SR, 1.0, 0.5, True, None,
                             "mp4", out_path=str(tmp_path / "out.mp4"),
                             chunk_sink=lambda item: None)
    assert enh.calls == []


def test_streaming_cancel_before_start_raises(tmp_path):
    src = make_wav(tmp_path / "in.wav")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        stream_result(FakeEnh(), src.read_bytes(), ".wav", tmp_path / "out.flac",
                      cancel=cancel)


def test_streaming_cancel_mid_file_stops_at_the_next_window(tmp_path):
    src = make_wav(tmp_path / "in.wav")
    cancel = threading.Event()

    class CancelAfterFirst(FakeEnh):
        def __call__(self, wav, sr):
            out = super().__call__(wav, sr)
            cancel.set()
            return out

    enh = CancelAfterFirst()
    with pytest.raises(RuntimeError, match="cancelled"):
        stream_result(enh, src.read_bytes(), ".wav", tmp_path / "out.flac", cancel=cancel)
    assert len(enh.calls) == 1  # stopped at the next window, not after the whole file


def test_stream_encoder_reports_ffmpeg_failure(tmp_path):
    enc = pipeline._StreamEncoder(str(tmp_path), SR, 1, "flac", lambda item: None)
    enc.write(np.zeros(1024, dtype=np.float32))
    with pytest.raises(RuntimeError, match="ffmpeg encode failed"):
        enc.finish()


def test_stream_encoder_abort_is_idempotent(tmp_path):
    enc = pipeline._StreamEncoder(str(tmp_path / "out.flac"), SR, 1, "flac",
                                  lambda item: None)
    enc.write(np.zeros(1024, dtype=np.float32))
    enc.abort()
    enc.abort()  # a second abort must not raise or hang


def test_stream_encoder_surfaces_a_chunk_sink_error(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "STREAM_CHUNK", 16)

    def bad_sink(item):
        raise OSError("client gone")

    enc = pipeline._StreamEncoder(str(tmp_path / "out.flac"), SR, 1, "flac", bad_sink)
    enc.write(np.zeros(SR, dtype=np.float32))
    with pytest.raises(RuntimeError, match="chunk sink failed"):
        enc.finish()


def test_emit_file_chunks_uses_the_chunk_size(tmp_path):
    path = tmp_path / "out.bin"
    path.write_bytes(b"abcdefghij")
    got: list[tuple] = []
    total = pipeline._emit_file_chunks(str(path), got.append, chunk_size=4)
    assert total == 3
    assert [(c[1], c[2], c[3]) for c in got] == [(0, 3, b"abcd"), (1, 3, b"efgh"),
                                                  (2, 3, b"ij")]


def test_streaming_context_skips_the_window_sum_temp_file(tmp_path, monkeypatch):
    src = make_wav(tmp_path / "in.wav", seconds=4.0)
    data = src.read_bytes()
    seen = []
    real_mkstemp = pipeline.tempfile.mkstemp

    def spy(*args, **kwargs):
        seen.append(kwargs.get("prefix"))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(pipeline.tempfile, "mkstemp", spy)
    stream_result(FakeEnh(), data, ".wav", tmp_path / "ctx.flac", window=1.0, hop=0.0)
    assert "reuse_wsum_" not in seen
    seen.clear()
    stream_result(FakeEnh(), data, ".wav", tmp_path / "hann.flac", window=1.0, hop=0.5)
    assert "reuse_wsum_" in seen


def test_streaming_auto_window_keeps_an_explicit_hop(tmp_path):
    """window=0 + an explicit hop used to overwrite the hop with auto_hop in
    streaming, so the streamed file differed from process_audio."""
    src = make_wav(tmp_path / "long.wav", seconds=32.0, sr=8000)
    data = src.read_bytes()
    prod = tmp_path / "autohop.prod.flac"
    process_audio(FakeEnh(), data, ".wav", 8000, 0.0, 10.0, True, None, "flac",
                  out_path=str(prod))
    got, res, _ = stream_result(FakeEnh(), data, ".wav", tmp_path / "autohop.stream.flac",
                                sr=8000, window=0.0, hop=10.0)
    assert got == prod.read_bytes()
    assert res["gpu_pass_s"] is not None


def _stages(events: list) -> list[str]:
    return [stage for stage, _ in events]


def _assert_single_progress(events: list) -> None:
    progress = [info["progress"] for stage, info in events if stage == "enhancing"]
    assert progress[0] == 0.0 and progress[-1] == 1.0
    assert progress == sorted(progress)
    assert progress.count(0.0) == 1


def test_streaming_fallback_emits_each_stage_once(tmp_path):
    """The fallback used to emit decoding/enhancing 0.0 before delegating to
    process_audio, which emitted the whole sequence again."""
    src = make_wav(tmp_path / "in.wav", seconds=2.0, channels=1)
    tagged = tmp_path / "tagged.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-metadata", "title=Evening Talk", "-c", "copy", str(tagged)],
                   check=True, timeout=120)
    events: list = []
    stream_result(FakeEnh(), tagged.read_bytes(), ".wav", tmp_path / "out.mp3",
                  out_fmt="mp3", events=events)
    stages = _stages(events)
    assert stages[0] == "decoding"
    assert stages.count("decoding") == 1
    assert stages.count("encoding") == 1
    _assert_single_progress(events)


def test_streaming_dual_mono_fallback_emits_each_stage_once(tmp_path):
    src = make_wav(tmp_path / "dup.wav", seconds=2.0, channels=2, dual_mono=True)
    events: list = []
    stream_result(FakeEnh(), src.read_bytes(), ".wav", tmp_path / "out.flac", events=events)
    stages = _stages(events)
    assert stages[0] == "decoding"
    assert stages.count("decoding") == 1
    assert stages.count("analyzing") == 1  # the dual-mono notice, once
    assert stages.count("encoding") == 1
    _assert_single_progress(events)


def test_streaming_tagged_fallback_emits_each_stage_once(tmp_path):
    plain = make_wav(tmp_path / "plain.wav", seconds=2.0)
    tagged = tmp_path / "tagged.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(plain),
                    "-metadata", "title=Evening Talk", "-c", "copy", str(tagged)],
                   check=True, timeout=120)
    events: list = []
    stream_result(FakeEnh(), tagged.read_bytes(), ".wav", tmp_path / "out.flac", events=events)
    stages = _stages(events)
    assert stages[0] == "decoding"
    assert stages.count("decoding") == 1
    assert stages.count("encoding") == 1
    _assert_single_progress(events)


def test_streaming_auto_rate_fallback_emits_analyzing_once(tmp_path):
    src = make_wav(tmp_path / "in.wav", seconds=2.0, channels=1)
    events: list = []
    stream_result(FakeEnh(), src.read_bytes(), ".wav", tmp_path / "out.mp3",
                  sr=0, out_fmt="mp3", events=events)
    stages = _stages(events)
    assert stages[0] == "analyzing"
    assert stages.count("analyzing") == 1
    assert stages.count("decoding") == 1
    assert stages.count("encoding") == 1
    _assert_single_progress(events)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("out_fmt", ["wav", "flac"])
def test_streaming_non_finite_input_matches_process_audio(tmp_path, bad, out_fmt):
    import soundfile as sf

    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[100] = bad
    src = tmp_path / "bad.wav"
    sf.write(src, x, SR, subtype="FLOAT")
    data = src.read_bytes()
    prod = tmp_path / f"bad.prod.{out_fmt}"
    process_audio(FakeEnh(gain=1.0, linear=True), data, ".wav", SR, 0.5, 0.25, True, None,
                  out_fmt, out_path=str(prod))
    got, res, _ = stream_result(FakeEnh(gain=1.0, linear=True), data, ".wav",
                                tmp_path / f"bad.stream.{out_fmt}",
                                window=0.5, hop=0.25, out_fmt=out_fmt)
    assert got == prod.read_bytes()
    assert res["restarted"] is True


def test_streaming_mp4_crop_past_the_video_end_fails_before_enhancing(tmp_path):
    src = tmp_path / "short.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=duration=2",
                    "-f", "lavfi", "-i", "color=c=blue:s=32x32:d=1",
                    "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-g", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
                   check=True, timeout=120)
    enh = FakeEnh()
    with pytest.raises(ValueError, match="past the end of the video"):
        process_audio_stream(enh, src.read_bytes(), ".mp4", SR, 1.0, 0.5, True, None,
                             "mp4", out_path=str(tmp_path / "out.mp4"),
                             chunk_sink=lambda item: None)
    assert enh.calls == []


def test_streaming_auto_rate_skips_the_unused_speech_metrics(tmp_path, monkeypatch):
    src = make_wav(tmp_path / "in.wav", seconds=2.0, channels=1)
    seen = []
    real = pipeline.analyze

    def spy(path, *args, **kwargs):
        seen.append(kwargs)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pipeline, "analyze", spy)
    stream_result(FakeEnh(), src.read_bytes(), ".wav", tmp_path / "out.flac", sr=0)
    assert seen and all(kw.get("speech") is False for kw in seen)

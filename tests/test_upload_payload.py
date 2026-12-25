"""Local upload compression and the streaming client protocol.

`_upload_payload` transcodes PCM/video inputs to FLAC before upload (lossless
for 16/24-bit PCM and the decoded audio track of video containers) and leaves
already-compressed audio, float/32-bit PCM, MP4-muxing inputs and small files
untouched. The client-side streaming helpers patch the final container header
from the `done` event and handle the overshoot `restart` protocol.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cli  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, timeout=120)


def _tone(path: Path, *, seconds: float = 2.0, channels: int = 1, rate: int = 48000,
          codec: str = "pcm_s16le", freq: int = 440) -> Path:
    _ffmpeg("-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}",
            "-ac", str(channels), "-ar", str(rate), "-c:a", codec, str(path))
    return path


def _pcm_md5(path: Path) -> tuple[str, int]:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                        "-f", "f32le", "-"], capture_output=True, check=True)
    return hashlib.md5(r.stdout).hexdigest(), len(r.stdout)


def _write_tmp(tmp_path: Path, data: bytes, suffix: str) -> Path:
    p = tmp_path / f"payload{suffix}"
    p.write_bytes(data)
    return p


# ---------------------------------------------------------------- lossless transcode
@pytest.mark.parametrize("name,codec,channels", [
    ("wav16", "pcm_s16le", 2),
    ("wav24", "pcm_s24le", 2),
    ("aiff16", "pcm_s16be", 1),
])
def test_upload_payload_transcodes_pcm_losslessly(tmp_path, monkeypatch, name, codec, channels):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    suffix = ".aiff" if name.startswith("aiff") else ".wav"
    src = _tone(tmp_path / f"{name}{suffix}", channels=channels, codec=codec)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".flac"
    assert len(data) < src.stat().st_size
    up = _write_tmp(tmp_path, data, ".flac")
    assert _pcm_md5(up) == _pcm_md5(src)


def test_upload_payload_keeps_small_files_raw(tmp_path):
    src = _tone(tmp_path / "small.wav", seconds=1.0, channels=1)
    assert src.stat().st_size < cli._UPLOAD_MIN_BYTES
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav"
    assert data == src.read_bytes()


def test_upload_payload_transcodes_a_large_wav_with_the_default_threshold(tmp_path):
    src = _tone(tmp_path / "big.wav", seconds=6.0, channels=2)
    assert src.stat().st_size > cli._UPLOAD_MIN_BYTES
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".flac" and len(data) < src.stat().st_size
    up = _write_tmp(tmp_path, data, ".flac")
    assert _pcm_md5(up) == _pcm_md5(src)


@pytest.mark.parametrize("name,codec", [
    ("float.wav", "pcm_f32le"),
    ("pcm32.wav", "pcm_s32le"),
])
def test_upload_payload_keeps_float_and_32bit_pcm_raw(tmp_path, monkeypatch, name, codec):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / name, codec=codec)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav"
    assert data == src.read_bytes()


def test_upload_payload_keeps_more_than_8_channels_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / "ten.wav", seconds=1.0, channels=10)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav"
    assert data == src.read_bytes()


@pytest.mark.parametrize("name,codec", [
    ("a.mp3", "libmp3lame"),
    ("a.m4a", "aac"),
    ("a.flac", "flac"),
    ("a.opus", "libopus"),
])
def test_upload_payload_keeps_already_compressed_audio_raw(tmp_path, monkeypatch, name, codec):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / name, codec=codec)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == Path(name).suffix
    assert data == src.read_bytes()


def test_upload_payload_keeps_audio_only_webm_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / "audio.webm", codec="libopus")
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".webm"
    assert data == src.read_bytes()


def test_upload_payload_extracts_video_audio_to_flac(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = tmp_path / "clip.mkv"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=15",
            "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "pcm_s16le", "-shortest", str(src))
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".flac" and len(data) < src.stat().st_size
    up = _write_tmp(tmp_path, data, ".flac")
    assert _pcm_md5(up) == _pcm_md5(src)


def test_upload_payload_keeps_mp4_muxing_inputs_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = tmp_path / "clip.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=5",
            "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(src))
    data, up_suffix = cli._upload_payload(src, "mp4")
    assert up_suffix == ".mp4"
    assert data == src.read_bytes()


def test_upload_payload_keeps_a_video_raw_when_flac_would_be_larger(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = tmp_path / "tiny.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-f", "lavfi", "-i", "color=c=blue:s=32x32:d=1",
            "-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(src))
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".mp4"
    assert data == src.read_bytes()


def test_upload_payload_preserves_tags(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    plain = _tone(tmp_path / "plain.wav", channels=2)
    tagged = tmp_path / "tagged.wav"
    _ffmpeg("-i", str(plain), "-metadata", "title=Evening Talk",
            "-metadata", "artist=Timmy", "-c", "copy", str(tagged))
    data, up_suffix = cli._upload_payload(tagged, "flac")
    assert up_suffix == ".flac"
    up = _write_tmp(tmp_path, data, ".flac")
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", str(up)], capture_output=True, text=True, check=True)
    tags = {k.lower(): v for k, v in (json.loads(r.stdout)["format"].get("tags") or {}).items()}
    assert tags.get("title") == "Evening Talk" and tags.get("artist") == "Timmy"


# ---------------------------------------------------------------- fallbacks
def test_upload_payload_falls_back_when_ffprobe_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / "a.wav")

    def boom(*a, **kw):
        raise OSError("ffprobe missing")

    monkeypatch.setattr(cli.subprocess, "run", boom)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav" and data == src.read_bytes()


def test_upload_payload_falls_back_when_ffmpeg_fails_or_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_UPLOAD_MIN_BYTES", 1)
    src = _tone(tmp_path / "a.wav")
    real_run = subprocess.run

    def fail_encode(cmd, *a, **kw):
        if cmd and cmd[0] == "ffmpeg":
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(cli.subprocess, "run", fail_encode)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav" and data == src.read_bytes()

    def timeout_encode(cmd, *a, **kw):
        if cmd and cmd[0] == "ffmpeg":
            raise subprocess.TimeoutExpired(cmd, 1)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(cli.subprocess, "run", timeout_encode)
    data, up_suffix = cli._upload_payload(src, "flac")
    assert up_suffix == ".wav" and data == src.read_bytes()


def test_upload_payload_raises_for_a_missing_file(tmp_path):
    with pytest.raises(OSError):
        cli._upload_payload(tmp_path / "missing.wav", "flac")


# ---------------------------------------------------------------- client helpers
def test_accepts_stream_detects_an_explicit_stream_parameter():
    def plain(audio, suffix):
        pass

    def with_stream(audio, suffix, stream=False):
        pass

    class Fake:
        def remote_gen(self, *a, **kw):
            pass

    class FakeStream:
        def remote_gen(self, *a, stream=False, **kw):
            pass

    class FakeModalFunction:
        class Info:
            raw_f = staticmethod(with_stream)

        def _get_source_info(self):
            return self.Info()

    assert not cli._accepts_stream(plain)
    assert cli._accepts_stream(with_stream)
    assert not cli._accepts_stream(Fake().remote_gen)
    assert cli._accepts_stream(FakeStream().remote_gen)
    assert cli._accepts_stream(FakeModalFunction())


def test_patch_header_overwrites_the_start_of_the_part_file(tmp_path):
    part = tmp_path / "out.flac"
    part.write_bytes(b"OLDHEADER" + b"x" * 100)
    hdr = base64.b64encode(b"NEWHEADER").decode()
    cli._patch_header(part, hdr)
    assert part.read_bytes() == b"NEWHEADER" + b"x" * 100
    # missing file, empty header and bad base64 are ignored
    cli._patch_header(tmp_path / "missing.flac", hdr)
    cli._patch_header(part, None)
    cli._patch_header(part, "not-base64!!")
    assert part.read_bytes() == b"NEWHEADER" + b"x" * 100


def test_consume_stream_streaming_restart_done_and_header(tmp_path):
    part = tmp_path / "out.flac"
    hdr = b"HDR!"
    stream = [
        ("chunk", 0, 0, b"old0"),
        ("chunk", 1, 0, b"old1"),
        json.dumps({"stage": "restart"}),
        ("chunk", 0, 0, b"new0"),
        ("chunk", 1, 0, b"new1"),
        json.dumps({"stage": "done", "chunks": 2, "gpu_s": 3.5, "gpu_pass_s": 2.5,
                    "header": base64.b64encode(hdr).decode()}),
    ]
    info = cli._consume_stream(iter(stream), part)
    assert info["complete"] is True and info["expected"] == 2 and info["seen"] == 2, info
    assert info["gpu"] == 3.5 and info["gpu_pass"] == 2.5
    assert part.read_bytes() == b"HDR!new1", part.read_bytes()


def test_consume_stream_non_streaming_shape_still_works(tmp_path):
    part = tmp_path / "out2.flac"
    info = cli._consume_stream(iter([("chunk", 0, 2, b"ab"), ("chunk", 1, 2, b"cd")]), part)
    assert info["complete"] is True and info["expected"] == 2
    assert info["gpu_pass"] == 0.0
    assert part.read_bytes() == b"abcd"


def test_consume_stream_done_without_chunks_is_incomplete(tmp_path):
    part = tmp_path / "out3.flac"
    info = cli._consume_stream(iter([json.dumps({"stage": "done", "gpu_s": 1.0})]), part)
    assert info["complete"] is False and info["expected"] == 0

"""CLI core seam regression tests: single-file output, dry-run, config, watch, analyze.

Everything runs locally with synthetic audio and a fake `modal_app`, so no
Modal GPU time is ever billed.
"""
import argparse
import contextlib
import json
import os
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

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed")


def _wav(path: Path, seconds: float = 1.0, sr: int = 16000, channels: int = 1,
         same: bool = True) -> Path:
    import soundfile as sf
    t = np.arange(int(sr * seconds)) / sr
    base = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    if channels == 1:
        data = base
    elif same:
        data = np.stack([base] * channels, axis=1)
    else:
        data = np.stack([(0.2 * np.sin(2 * np.pi * (220 + 40 * i) * t)).astype(np.float32)
                         for i in range(channels)], axis=1)
    sf.write(path, data, sr)
    return path


def _flac_payload(tmp_path: Path) -> bytes:
    src = _wav(tmp_path / "payload_src.wav", 1.0)
    out = tmp_path / "payload.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), str(out)], check=True)
    return out.read_bytes()


def _video(path: Path, video_s: float = 1.0, audio_s: float = 1.0, codec: str = "libx264") -> Path:
    vcodec = ["-c:v", "libx264", "-pix_fmt", "yuv420p"] if codec == "libx264" else ["-c:v", codec]
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"testsrc=duration={video_s}:size=64x64:rate=5",
                    "-f", "lavfi", "-i", f"sine=duration={audio_s}",
                    *vcodec, "-c:a", "aac", str(path)], check=True)
    return path


def _fake_backend(monkeypatch, payload: bytes):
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
                for name, _suffix, _payload in kw["items"]:
                    yield ("chunk", name, 0, 1, payload)
                return
            backend.stream_calls.append(kw)
            yield ("chunk", 0, 1, payload)

    backend = types.SimpleNamespace(batch_calls=[], stream_calls=[])
    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    return backend


def _run(argv, capsys):
    rc = cli.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _ffprobe_format(path: Path) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=format_name",
                        "-of", "default=nw=1:nk=1", str(path)],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def _ffprobe_codec(path: Path) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1",
                        str(path)], capture_output=True, text=True, check=True)
    return r.stdout.strip()


# ---------------------------------------------------------------- single-file output format
def test_single_file_ogg_output_uses_ogg_container(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.ogg"
    _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(src), str(dst)], capsys)

    assert rc == 0, err
    assert dst.exists()
    assert "ogg" in _ffprobe_format(dst)
    assert _ffprobe_format(dst) != "flac"


def test_single_file_unknown_extension_fails_without_writing_flac(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.xyz"
    backend = _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(src), str(dst)], capsys)
    assert rc == 2
    assert not dst.exists()
    assert "unsupported output format .xyz" in err
    assert backend.stream_calls == []

    rc, out, err = _run(["enhance", str(src), str(dst), "--dry-run"], capsys)
    assert rc == 2
    assert "unsupported output format .xyz" in err
    assert backend.stream_calls == []


def test_single_file_loudness_unsupported_format_rejected_before_launch(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.aiff"
    backend = _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(src), str(dst), "--loudness", "-16"], capsys)

    assert rc == 2
    assert not dst.exists()
    assert "--loudness does not support .aiff output" in err
    assert backend.stream_calls == []


def test_single_file_loudness_missing_encoder_rejected_before_launch(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.ogg"
    backend = _fake_backend(monkeypatch, _flac_payload(tmp_path))
    monkeypatch.setattr(cli, "_ffmpeg_encoders", lambda: frozenset({"aac"}))

    rc, out, err = _run(["enhance", str(src), str(dst), "--loudness", "-16"], capsys)

    assert rc == 2
    assert not dst.exists()
    assert "needs the libvorbis encoder" in err
    assert backend.stream_calls == []


def test_single_file_loudness_converts_aac_output(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.aac"
    _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(src), str(dst), "--loudness", "-16", "--json"], capsys)

    assert rc == 0, err
    data = json.loads(out)
    assert data["loudness_ok"] is True
    assert "aac" in _ffprobe_format(dst)
    assert _ffprobe_codec(dst) == "aac"


def test_single_file_mp4_audio_only_rejected_before_launch(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.mp4"
    backend = _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(src), str(dst)], capsys)
    assert rc == 2
    assert backend.stream_calls == []
    assert "MP4 output needs a video input" in err

    rc, out, err = _run(["enhance", str(src), str(dst), "--dry-run"], capsys)
    assert rc == 2
    assert "MP4 output needs a video input" in err


def test_single_file_dry_run_uses_output_extension(tmp_path, capsys):
    src = _wav(tmp_path / "in.wav", seconds=10.0, sr=48000, channels=2)

    rc, out, err = _run(["enhance", str(src), str(tmp_path / "out.mp3"),
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    mp3 = json.loads(out)
    assert mp3["settings"]["out_ext"] == "mp3"

    rc, out, err = _run(["enhance", str(src), str(tmp_path / "out.flac"),
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    flac = json.loads(out)
    assert flac["settings"]["out_ext"] == "flac"
    assert mp3["output_gb"] < flac["output_gb"]
    assert mp3["cpu_seconds"] > flac["cpu_seconds"]

    rc, out, err = _run(["enhance", str(src), str(tmp_path / "out.ogg"),
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    assert json.loads(out)["settings"]["out_ext"] == "ogg"


def test_avi_video_input_accepted_for_mp4_and_uses_audio_duration(tmp_path, capsys):
    clip = _video(tmp_path / "clip.avi", video_s=10.0, audio_s=2.0, codec="mpeg4")

    rc, out, err = _run(["enhance", str(clip), "--out-dir", str(tmp_path / "out"),
                         "--out-ext", "mp4", "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out)
    assert data["settings"]["out_ext"] == "mp4"
    assert data["audio_seconds"] == pytest.approx(2.0, abs=0.3)

    rc, out, err = _run(["enhance", str(clip), str(tmp_path / "out.mp4"),
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out)
    assert data["settings"]["out_ext"] == "mp4"
    assert data["audio_seconds"] == pytest.approx(2.0, abs=0.3)

    rc, out, err = _run(["enhance", str(clip), str(tmp_path / "out.mp4"),
                         "--start", "5", "--dry-run"], capsys)
    assert rc == 2
    assert "invalid crop" in err


def test_has_video_ignores_cover_art_but_accepts_avi(tmp_path):
    clip = _video(tmp_path / "clip.avi", video_s=1.0, audio_s=1.0, codec="mpeg4")
    assert cli._has_video(clip) is True

    cover = tmp_path / "cover.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "color=c=red:s=64x64:d=1", "-frames:v", "1", str(cover)], check=True)
    mp3 = tmp_path / "song.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    "-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame",
                    "-c:v", "png", "-disposition:v", "attached_pic", str(mp3)], check=True)
    assert cli._has_video(mp3) is False


# ---------------------------------------------------------------- dry-run side effects
def test_batch_dry_run_does_not_write_manifest_or_bad(tmp_path, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")

    rc, out_text, err = _run(["enhance", str(folder), "--out-dir", str(out),
                              "--skip-existing", "--trust-existing", "--dry-run"], capsys)
    assert rc == 0, err
    assert not (out / cli.MANIFEST).exists()

    (out / cli.MANIFEST).write_text("not json")
    rc, out_text, err = _run(["enhance", str(folder), "--out-dir", str(out),
                              "--skip-existing", "--dry-run"], capsys)
    assert rc == 0, err
    assert not (out / (cli.MANIFEST + ".bad")).exists()
    assert (out / cli.MANIFEST).read_text() == "not json"


def test_single_file_dry_run_creates_nothing_and_checks_overwrite(tmp_path, capsys):
    src = _wav(tmp_path / "in.wav")
    newdir = tmp_path / "new" / "sub"
    rc, out, err = _run(["enhance", str(src), str(newdir / "out.wav"), "--dry-run"], capsys)
    assert rc == 0, err
    assert not newdir.exists()

    existing = tmp_path / "existing.wav"
    existing.write_bytes(b"old")
    rc, out, err = _run(["enhance", str(src), str(existing), "--dry-run"], capsys)
    assert rc == 2
    assert "already exists" in err
    rc, out, err = _run(["enhance", str(src), str(existing), "--force", "--dry-run"], capsys)
    assert rc == 0, err

    rc, out, err = _run(["enhance", str(src), str(src), "--dry-run"], capsys)
    assert rc == 2
    assert "refusing to overwrite the input file" in err


def test_batch_dry_run_all_skipped_prints_plan(tmp_path, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    src = _wav(folder / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    args = argparse.Namespace(amp="bf16", mono=False, start=0.0, end=0.0,
                              no_silence_skip=False, loudness=None, true_peak=None)
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, args, "flac")
    st = src.stat()
    cli._save_manifest(out, {"version": 1, "files": {str(src.resolve()): {
        "input": str(src), "output": "a.enhanced.flac", "settings": sh, "status": "done",
        "size": st.st_size, "mtime": int(st.st_mtime), "out_size": 4}}})

    rc, out_text, err = _run(["enhance", str(folder), "--out-dir", str(out),
                              "--skip-existing", "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out_text)
    assert data["dry_run"] is True
    assert data["files"] == 0
    assert data["skipped"] == 1

    rc, out_text, err = _run(["enhance", str(folder), "--out-dir", str(out),
                              "--skip-existing", "--dry-run"], capsys)
    assert rc == 0, err
    assert "dry run: 0 file(s)" in out_text
    assert "nothing was launched" in out_text
    assert "skipping 1 finished files" in err


# ---------------------------------------------------------------- config
def _write_config(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_cli_preset_wins_over_config_sr_and_window(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", seconds=2.0)
    dst = tmp_path / "out.wav"
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(
        tmp_path, "sr = 48000\nwindow = 10.0\nhop = 12.0\n")))

    rc, out, err = _run(["enhance", str(src), str(dst), "--preset", "quality",
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out)
    assert data["settings"]["window"] == 24.0
    assert data["settings"]["sr_requested"] == 0
    assert data["settings"]["hop"] == 0.0

    rc, out, err = _run(["enhance", str(src), str(dst), "--preset", "fast",
                         "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out)
    assert data["settings"]["sr_requested"] == 32000
    assert data["settings"]["window"] == 0.0
    assert data["settings"]["hop"] == 0.0

    rc, out, err = _run(["enhance", str(src), str(dst), "--preset", "quality",
                         "--sr", "32000", "--dry-run", "--json"], capsys)
    assert rc == 0, err
    assert json.loads(out)["settings"]["sr_requested"] == 32000

    rc, out, err = _run(["enhance", str(src), str(dst), "--preset", "quality",
                         "--window", "12", "--dry-run", "--json"], capsys)
    assert rc == 0, err
    assert json.loads(out)["settings"]["window"] == 12.0

    rc, out, err = _run(["enhance", str(src), str(dst), "--preset", "quality",
                         "--hop", "6", "--dry-run", "--json"], capsys)
    assert rc == 0, err
    assert json.loads(out)["settings"]["hop"] == 6.0

    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(
        tmp_path, 'preset = "fast"\nsr = 48000\nhop = 5.0\n')))
    rc, out, err = _run(["enhance", str(src), str(dst), "--dry-run", "--json"], capsys)
    assert rc == 0, err
    data = json.loads(out)
    assert data["settings"]["sr_requested"] == 48000
    assert data["settings"]["hop"] == 5.0


def test_config_out_dir_expands_tilde(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    folder = work / "in"
    folder.mkdir()
    _wav(folder / "a.wav")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, 'out_dir = "~/out"\n')))
    monkeypatch.chdir(work)
    _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(folder)], capsys)

    assert rc == 0, err
    assert (home / "out" / "a.enhanced.flac").exists()
    assert not (work / "~").exists()


def test_config_error_json_for_folder_batch_and_gpu_default(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    src = _wav(folder / "a.wav")
    monkeypatch.setenv("REUSE_CONFIG", str(_write_config(tmp_path, "gpu = \n")))

    rc, out, err = _run(["enhance", str(folder), "--json"], capsys)
    assert rc == 2
    data = json.loads(out)
    assert "invalid config" in data["error"]
    assert data["gpu"] == "L40S"

    rc, out, err = _run(["enhance", str(folder), "--out-dir", str(tmp_path / "out"),
                         "--json"], capsys)
    assert rc == 2
    data = json.loads(out)
    assert data["gpu"] == "L40S"

    rc, out, err = _run(["enhance", str(src), str(tmp_path / "out.wav"), "--json"], capsys)
    assert rc == 2
    assert out == ""


# ---------------------------------------------------------------- watch
def test_watch_validates_global_flags_before_scanning(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    for flags, needle in ((["--sr", "100"], "--sr must be 0"),
                          (["--window", "31"], "--window max is 30 s"),
                          (["--hop", "31"], "--hop max is 30 s with an automatic window")):
        rc, out, err = _run(["watch", str(empty), "--once", "--settle", "0", *flags], capsys)
        assert rc == 2
        assert needle in err

    folder = tmp_path / "drop"
    folder.mkdir()
    _wav(folder / "a.wav")
    calls = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: calls.append(ns) or 0)
    rc, out, err = _run(["watch", str(folder), "--once", "--settle", "0", "--sr", "100"], capsys)
    assert rc == 2
    assert calls == []


# ---------------------------------------------------------------- analyze
def test_analyze_detects_multichannel_dual_mono(tmp_path, capsys):
    same = _wav(tmp_path / "same4.wav", channels=4, same=True)
    diff = _wav(tmp_path / "diff4.wav", channels=4, same=False)

    rc, out, err = _run(["analyze", str(same), "--json"], capsys)
    assert rc == 0, err
    row = json.loads(out)[0]
    assert row["channels"] == 4 and row["dual_mono"] is True

    rc, out, err = _run(["analyze", str(diff), "--json"], capsys)
    assert rc == 0, err
    row = json.loads(out)[0]
    assert row["channels"] == 4 and row["dual_mono"] is False

    rc, out, err = _run(["analyze", str(same)], capsys)
    assert rc == 0, err
    assert "dual mono" in out


# ---------------------------------------------------------------- long paths
def test_batch_long_output_name_fails_preflight_without_launch(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / ("a" * 240 + ".wav"))
    backend = _fake_backend(monkeypatch, _flac_payload(tmp_path))

    rc, out, err = _run(["enhance", str(folder), "--out-dir", str(tmp_path / "out"),
                         "--json"], capsys)

    assert rc == 2
    assert backend.batch_calls == []
    data = json.loads(out)
    assert "output path is too long" in next(iter(data["failed_files"].values()))


def test_too_long_reserves_room_for_part_suffix(tmp_path):
    assert cli._too_long(tmp_path / ("a" * 240 + ".enhanced.flac"), reserve=16)
    assert not cli._too_long(tmp_path / ("a" * 220 + ".enhanced.flac"), reserve=16)


def test_loudness_temp_names_fit_long_output_names(tmp_path):
    src = _wav(tmp_path / "src.wav")
    long_name = tmp_path / ("a" * 221 + ".enhanced.flac")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), str(long_name)], check=True)

    rep = cli._normalize_loudness(long_name, "flac", -16.0, -1.0, input_path=long_name)

    assert rep["loudness_ok"] is True
    assert long_name.exists()
    assert not list(tmp_path.glob(".reuse-loud-*"))


# ---------------------------------------------------------------- content warnings with --start
def test_content_report_offsets_speech_times_and_crop():
    noisy = {"speech_ratio": 0.6, "speech_seconds": 3.0, "non_speech_seconds": 2.0,
             "speech_start_s": 1.1, "speech_end_s": 4.1,
             "speech_segments": [[1.1, 4.1]], "analyzed_seconds": 5.1,
             "intro_dbfs": -20.0, "outro_dbfs": -80.0,
             "intro_speech_ratio": 0.0, "outro_speech_ratio": 0.0}
    rep = cli._content_report(noisy, 5.1, offset=10.0)
    assert rep["suggested_crop"] == {"start": 11.1, "end": 14.1}
    assert rep["speech_start_s"] == 11.1 and rep["speech_end_s"] == 14.1
    assert rep["speech_segments"] == [[11.1, 14.1]]
    assert "--start 11.1 --end 14.1" in rep["content_warning"]

    concentrated = {"speech_ratio": 0.2, "speech_seconds": 2.0, "non_speech_seconds": 8.0,
                    "speech_start_s": 4.0, "speech_end_s": 6.0,
                    "speech_segments": [[4.0, 6.0]], "analyzed_seconds": 10.0}
    rep = cli._content_report(concentrated, 10.0, offset=10.0)
    assert rep["suggested_crop"] == {"start": 14.0, "end": 16.0}
    assert "--start 14 --end 16" in rep["content_warning"]


def test_dry_run_crop_suggestion_is_absolute_with_start(tmp_path, capsys):
    import soundfile as sf
    sr = 16000
    t = np.arange(int(sr * 15)) / sr
    x = np.zeros_like(t)
    speech = 0.3 * np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    x[:int(sr * 10)] = speech[:int(sr * 10)]
    x[int(sr * 10):int(sr * 12)] = 0.05 * np.random.default_rng(1).standard_normal(int(sr * 2))
    x[int(sr * 12):] = speech[int(sr * 12):]
    src = tmp_path / "mix.wav"
    sf.write(src, x.astype(np.float32), sr)

    rc, out, err = _run(["enhance", str(src), str(tmp_path / "o.flac"),
                         "--start", "10", "--end", "15", "--dry-run", "--json"], capsys)

    assert rc == 0, err
    w = json.loads(out)["content_warnings"][0]
    assert w["suggested_crop"]["start"] == pytest.approx(11.9, abs=0.3)
    assert w["suggested_crop"]["end"] == pytest.approx(15.0, abs=0.3)
    assert w["speech_start_s"] == pytest.approx(11.99, abs=0.3)
    assert w["speech_end_s"] == pytest.approx(15.0, abs=0.3)
    assert "--start 11.9 --end 15" in w["message"]


def test_completions_offer_top_level_version(capsys):
    for shell in ("bash", "zsh", "fish"):
        rc, out, err = _run(["completion", shell], capsys)
        assert rc == 0, err
        assert ("-l version" if shell == "fish" else "--version") in out

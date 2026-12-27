"""The dry-run estimate: `cli._estimate`'s arithmetic, pinned numerically.

Every case here checks a number the user is quoted before spending money, so
the tests read the formula rather than the printed prose: GPU seconds, CPU
seconds, wall time, cost, group/fan-out caps and the output-size estimate.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import batch_cost
import cli

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed")

RTF48 = batch_cost.RTF_48K[48000]
RTF32 = batch_cost.RTF_48K[32000]
MONO = batch_cost.MONO_FACTOR
STARTUP = batch_cost.STARTUP_S


def _media(path: Path, secs: float = 4.0, sr: int = 48000, ch: int = 1,
           dual: bool = False) -> Path:
    """Broadband audio: white noise keeps `recommend_sr` at the native rate."""
    import soundfile as sf
    rng = np.random.default_rng(7)
    x = (0.05 * rng.standard_normal(int(sr * secs))).astype(np.float32)
    if ch == 1:
        sf.write(path, x, sr)
    else:
        y = x if dual else (0.05 * rng.standard_normal(int(sr * secs))).astype(np.float32)
        sf.write(path, np.stack([x, y], axis=1), sr)
    return path


def _args(**kw):
    base = dict(json=True, mono=False, amp="bf16", gpu="L40S", parallel=1,
                start=0.0, end=0.0, out_ext="flac")
    base.update(kw)
    return argparse.Namespace(**base)


def _gpu(d: dict, want: float) -> None:
    """gpu_seconds is printed to 0.1 s: compare at that resolution."""
    assert d["gpu_seconds"] == pytest.approx(want, abs=0.051)


def _estimate(capsys, files, cfg=None, durations=None, single=None, probed=None, **kw) -> dict:
    cfg = cfg or {"sr": 0, "window": 0.0, "hop": 0.0}
    rc = cli._estimate(list(files), cfg, _args(**kw), durations=durations, single=single,
                       probed=probed)
    out = capsys.readouterr()
    assert rc == 0, out.err
    return json.loads(out.out)


# ------------------------------------------------------------------ GPU seconds
def test_constants_are_the_measured_values():
    """Pinned to the warm-container measurement; a re-measure updates them here."""
    assert batch_cost.RTF_48K == {48000: 0.096, 32000: 0.070, 24000: 0.051, 16000: 0.033}
    assert batch_cost.MONO_FACTOR == 0.5      # channels run sequentially
    assert batch_cost.FIXED_FILE_S == 1.2
    assert batch_cost.CPU_S_PER_AUDIO_S["flac"] == 0.0025
    assert batch_cost.STARTUP_S == 16.0
    assert batch_cost.DEPLOYED_STARTUP_S == 4.0
    assert batch_cost.SCALEDOWN_S == 10.0
    assert batch_cost.rtf_at(44100) == 0.096   # 44.1 kHz prices at the 48 kHz row


def test_overlap_factor_is_one_pass_when_the_file_fits_in_one_window():
    assert batch_cost.overlap_factor(0.0, 0.0, 15.0) == 0.5
    assert batch_cost.overlap_factor(0.0, 0.0, 30.0) == 0.5
    # just over one 30 s window: context-padded chunks (30 s window, 4 s
    # context each side, 22 s hop) = 30/22 passes = 0.682 of the 50 % table
    assert batch_cost.overlap_factor(0.0, 0.0, 30.1) == pytest.approx(30 / 22 / 2)
    assert batch_cost.overlap_factor(24.0, 12.0, 10.0) == 0.5
    assert batch_cost.overlap_factor(30.0, 12.0, 60.0) == 1.25


def test_context_windowing_is_the_default_pass_count():
    assert batch_cost.context_seconds(30.0) == 4.0
    assert batch_cost.context_seconds(24.0) == 4.0
    assert batch_cost.context_seconds(6.0) == 1.5
    assert batch_cost.window_hop(0.0, 0.0, 600.0) == (30.0, 22.0)
    assert batch_cost.window_hop(24.0, 0.0, 600.0) == (24.0, 16.0)
    assert batch_cost.window_hop(0.0, 15.0, 600.0) == (30.0, 15.0)
    assert batch_cost.overlap_factor(0.0, 0.0, 600.0) == pytest.approx(30 / 22 / 2)
    assert batch_cost.overlap_factor(24.0, 0.0, 600.0) == pytest.approx(24 / 16 / 2)
    assert batch_cost.overlap_factor(0.0, 15.0, 600.0) == pytest.approx(1.0)
    assert batch_cost.overlap_factor(0.0, 22.5, 600.0) == pytest.approx(30 / 22.5 / 2)


def test_mono_file_is_priced_one_pass_at_native_rate(tmp_path, capsys):
    f = _media(tmp_path / "m.wav", secs=4.0, sr=48000, ch=1)
    d = _estimate(capsys, [f])
    # 4 s fits in the automatic 6 s window: one exact pass (0.5x the 50 % table)
    _gpu(d, 4 * RTF48 * MONO * 0.5)
    assert d["dual_mono_files"] == 0
    assert d["buckets"][0]["one_pass"] is True


def test_dual_mono_is_priced_one_pass(tmp_path, capsys):
    f = _media(tmp_path / "dual.wav", secs=4.0, ch=2, dual=True)
    d = _estimate(capsys, [f])
    assert d["dual_mono_files"] == 1
    _gpu(d, 4 * RTF48 * MONO * 0.5)


def test_true_stereo_pays_two_passes(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    d = _estimate(capsys, [f])
    assert d["dual_mono_files"] == 0
    _gpu(d, 4 * RTF48 * 0.5)


def test_mono_flag_does_not_discount_an_already_mono_file(tmp_path, capsys):
    f = _media(tmp_path / "m.wav", secs=4.0, ch=1)
    d = _estimate(capsys, [f], mono=True)
    _gpu(d, 4 * RTF48 * MONO * 0.5)


def test_short_file_auto_window_is_one_exact_pass(tmp_path, capsys):
    f = _media(tmp_path / "short.wav", secs=15.0, ch=2)
    d = _estimate(capsys, [f])
    # 15 s fits in the automatic 15 s window: one exact pass, not 50 % overlap
    _gpu(d, 15 * RTF48 * 0.5)
    assert d["gpu_seconds"] == pytest.approx(15 * RTF48 * 0.5, abs=0.06)


def _multi(path: Path, ch: int, same: bool, secs: float = 4.0, sr: int = 48000) -> Path:
    import soundfile as sf
    rng = np.random.default_rng(3)
    x = (0.05 * rng.standard_normal(int(sr * secs))).astype(np.float32)
    y = (0.05 * rng.standard_normal(int(sr * secs))).astype(np.float32)
    cols = [x if (same or i % 2 == 0) else y for i in range(ch)]
    sf.write(path, np.stack(cols, axis=1), sr)
    return path


def test_extra_channels_cost_extra_passes(tmp_path, capsys):
    same = _multi(tmp_path / "same6.flac", 6, same=True)
    differ = _multi(tmp_path / "diff6.flac", 6, same=False)
    one = _estimate(capsys, [same])
    six = _estimate(capsys, [differ])
    _gpu(one, 4 * RTF48 * MONO * 0.5)
    _gpu(six, 4 * RTF48 * 3 * 0.5)  # the table is stereo: 6 channels = 3 passes


def test_a_60_db_difference_still_counts_as_identical(tmp_path, capsys):
    import soundfile as sf
    sr, secs = 48000, 2.0
    t = np.arange(int(sr * secs)) / sr
    x = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    y = x + (0.2 * 10 ** (-60 / 20) * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
    sf.write(tmp_path / "near.wav", np.stack([x, y], axis=1), sr)
    d = _estimate(capsys, [tmp_path / "near.wav"])
    assert d["dual_mono_files"] == 1


def test_explicit_sr_prices_the_tabulated_rate(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    d = _estimate(capsys, [f], cfg={"sr": 32000, "window": 0.0, "hop": 0.0})
    assert d["settings"]["sr"] == 32000
    _gpu(d, 4 * RTF32 * 0.5)
    assert d["buckets"][0]["rate"] == 32000


def test_amp_none_costs_twelve_percent_more(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    bf16 = _estimate(capsys, [f])["gpu_seconds"]
    none = _estimate(capsys, [f], amp="none")["gpu_seconds"]
    assert none == pytest.approx(bf16 * batch_cost.AMP_FACTOR_NONE, abs=0.06)


def test_window_hop_scales_the_pass_count(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    dur = {f: 60.0}  # long enough that the window/hop actually tiles the file
    default = _estimate(capsys, [f], durations=dur, single=False)["gpu_seconds"]
    half = _estimate(capsys, [f], durations=dur, single=False,
                     cfg={"sr": 0, "window": 30.0, "hop": 15.0})["gpu_seconds"]
    tight = _estimate(capsys, [f], durations=dur, single=False,
                      cfg={"sr": 0, "window": 30.0, "hop": 12.0})["gpu_seconds"]
    assert half == pytest.approx(60 * RTF48, abs=0.06)       # 30/15 = 50 % overlap is the table
    assert tight == pytest.approx(half * 1.25, abs=0.12)     # 30/12 = 2.5 passes -> /2
    assert default == pytest.approx(half * (30 / 22 / 2), abs=0.06)  # context-padded default


def test_explicit_hop_with_an_automatic_window_is_priced(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    dur = {f: 60.0}  # the server scales an auto window to 30 s at this length
    base = _estimate(capsys, [f], durations=dur, single=False)
    hop = _estimate(capsys, [f], durations=dur, single=False,
                    cfg={"sr": 0, "window": 0.0, "hop": 6.0})
    assert base["gpu_seconds"] == pytest.approx(60 * RTF48 * (30 / 22 / 2), abs=0.06)
    assert hop["gpu_seconds"] == pytest.approx(60 * RTF48 * 2.5, abs=0.2)


# ---------------------------------------------------------------- CPU and cost
def test_cpu_seconds_follow_the_output_format(tmp_path, capsys):
    f = _media(tmp_path / "m.wav", secs=4.0, sr=16000, ch=1)
    d = _estimate(capsys, [f])
    assert d["cpu_seconds"] == pytest.approx(
        round(batch_cost.FIXED_FILE_S + 4 * batch_cost.CPU_S_PER_AUDIO_S["flac"], 1), abs=0.06)
    assert d["cpu_seconds"] < 2.0  # one fixed overhead per file, not a GPU figure


def test_cost_prices_gpu_cpu_and_startup(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    d = _estimate(capsys, [f])
    expected = batch_cost.price_seconds(d["gpu_seconds"] + d["cpu_seconds"]
                                        + d["startup_seconds"], "L40S")
    assert d["cost_usd"] == pytest.approx(expected, abs=5e-4)  # printed to 0.001
    assert d["startup_seconds"] == pytest.approx(STARTUP)


def test_h100_costs_more_than_l40s(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    l40 = _estimate(capsys, [f])["cost_usd"]
    h100 = _estimate(capsys, [f], gpu="H100")["cost_usd"]
    assert h100 > l40 * 2.0  # H100 is 2.16x the L40S price


# ------------------------------------------------------------------ wall, groups
def test_parallel_trades_startup_for_wall_time(tmp_path, capsys):
    files = [_media(tmp_path / f"{i}.wav", secs=4.0, ch=2) for i in range(4)]
    dur = {f: 60.0 for f in files}  # 15 s of GPU each, so the wall is GPU bound
    serial = _estimate(capsys, files, durations=dur, single=False, parallel=1)
    wide = _estimate(capsys, files, durations=dur, single=False, parallel=4)
    assert wide["gpu_seconds"] == pytest.approx(serial["gpu_seconds"], rel=1e-6)
    assert wide["wall_seconds"] < serial["wall_seconds"]        # fan-out helps wall
    assert wide["cost_usd"] > serial["cost_usd"]                # never the bill
    assert wide["containers"] == 4 and serial["containers"] == 1
    assert wide["parallel_effective"] == 4


def _per_file_work(secs: float = 60.0, overlap: float | None = None) -> float:
    if overlap is None:
        overlap = batch_cost.overlap_factor(0.0, 0.0, secs)
    return (secs * RTF48 * overlap + batch_cost.FIXED_FILE_S
            + secs * batch_cost.CPU_S_PER_AUDIO_S["flac"])


def test_every_group_pays_its_own_startup_and_longest_file(tmp_path, capsys, monkeypatch):
    files = [_media(tmp_path / f"{i}.wav", secs=1.0, ch=2) for i in range(3)]
    dur = {f: 60.0 for f in files}
    monkeypatch.setenv("REUSE_BATCH_MB", "0.001")  # one file per group: no fan-out inside
    d = _estimate(capsys, files, durations=dur, single=False, parallel=3)
    assert d["groups"] == 3 and d["containers"] == 3
    # three groups in a row, each paying a startup and its own file
    assert d["wall_seconds"] == pytest.approx(3 * (STARTUP + _per_file_work()), rel=0.02)
    assert d["startup_seconds"] == pytest.approx(3 * STARTUP)


def test_one_group_spreads_its_files_across_containers(tmp_path, capsys):
    files = [_media(tmp_path / f"{i}.wav", secs=1.0, ch=2) for i in range(3)]
    dur = {f: 60.0 for f in files}
    three = _estimate(capsys, files, durations=dur, single=False, parallel=3)
    one = _estimate(capsys, files, durations=dur, single=False, parallel=1)
    assert three["groups"] == 1 and three["containers"] == 3
    assert three["wall_seconds"] == pytest.approx(STARTUP + _per_file_work(), rel=0.02)
    assert one["wall_seconds"] == pytest.approx(STARTUP + 3 * _per_file_work(), rel=0.02)
    assert three["cost_usd"] > one["cost_usd"]


def test_group_cap_limits_the_fan_out(tmp_path, capsys, monkeypatch):
    files = [_media(tmp_path / f"{i}.wav", secs=1.0, ch=2) for i in range(3)]
    monkeypatch.setenv("REUSE_BATCH_MB", "0.001")  # 1 KiB: one file per group
    d = _estimate(capsys, files, parallel=8, single=False)
    assert d["groups"] == 3
    assert d["parallel_effective"] == 1
    assert d["parallel"] == 8
    # four containers were asked for, one can run: the startup is serial again
    assert d["wall_seconds"] >= 3 * STARTUP


def test_group_cap_note_is_printed(tmp_path, capsys, monkeypatch):
    d = tmp_path / "in"
    d.mkdir()
    _media(d / "a.wav", secs=1.0)
    _media(d / "b.wav", secs=1.0)
    monkeypatch.setenv("REUSE_BATCH_MB", "0.001")
    rc = cli.main(["enhance", str(d), "--out-dir", str(tmp_path / "o"), "--dry-run",
                   "--parallel", "4"])
    cap = capsys.readouterr().out
    assert rc == 0
    assert "REUSE_BATCH_MB=0 MB limits a group to 1 file(s)" in cap
    assert "only 1 of 4 containers can run at once" in cap


def test_single_file_forces_one_container(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    d = _estimate(capsys, [f], durations={f: 4.0}, parallel=4)
    assert d["parallel"] == 1 and d["parallel_effective"] == 1


def test_single_file_warns_that_parallel_is_batch_only(tmp_path, capsys):
    w = _media(tmp_path / "a.wav", secs=1.0)
    rc = cli.main(["enhance", str(w), str(tmp_path / "o.wav"), "--dry-run", "--parallel", "4"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "--parallel is batch-only" in out
    assert "(parallel 1)" in out


# ---------------------------------------------------------------- output sizing
def test_output_size_follows_format_channels_and_rate(tmp_path, capsys):
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    flac = _estimate(capsys, [f], durations={f: 3600.0}, out_ext="flac")
    wav = _estimate(capsys, [f], durations={f: 3600.0}, out_ext="wav")
    mp3 = _estimate(capsys, [f], durations={f: 3600.0}, out_ext="mp3")
    assert flac["output_gb"] == pytest.approx(0.38, rel=1e-6)   # 1 h stereo 48 kHz
    assert wav["output_gb"] == pytest.approx(1.38, rel=1e-6)
    assert mp3["output_gb"] == pytest.approx(0.06, rel=1e-6)
    mono = _estimate(capsys, [f], durations={f: 3600.0}, mono=True)
    assert mono["output_gb"] == pytest.approx(0.19, rel=1e-6)   # half the channels


def test_output_size_warning_above_twenty_gb(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    f = _media(d / "a.wav", secs=1.0, ch=2)
    rc = cli._estimate([f], {"sr": 0, "window": 0.0, "hop": 0.0},
                       _args(json=False, out_ext="wav"), durations={f: 60 * 3600.0})
    err = capsys.readouterr().err
    assert rc == 0
    assert "check the free space" in err


# ------------------------------------------------------------- unreadable, empty
def test_unreadable_files_are_reported_not_priced(tmp_path, capsys):
    good = _media(tmp_path / "a.wav", secs=4.0, ch=2)
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"not audio at all")
    d = _estimate(capsys, [good, bad])
    assert [Path(p).name for p in d["unreadable"]] == ["broken.wav"]
    _gpu(d, 4 * RTF48 * 0.5)


def test_zero_seconds_of_audio_is_an_error(tmp_path, capsys):
    f = _media(tmp_path / "a.wav", secs=1.0)
    rc = cli._estimate([f], {"sr": 0, "window": 0.0, "hop": 0.0},
                       _args(json=True, start=60.0, end=0.0))
    out = capsys.readouterr()
    assert rc == 2
    assert "0 s of estimated audio" in out.err
    assert json.loads(out.out)["audio_seconds"] == 0.0


def test_crop_is_applied_to_each_file(tmp_path, capsys):
    files = [_media(tmp_path / f"{i}.wav", secs=4.0, ch=2) for i in range(2)]
    d = _estimate(capsys, files, start=1.0, end=3.0)
    assert d["audio_seconds"] == pytest.approx(4.0)  # 2 s of each file
    _gpu(d, 4 * RTF48 * 0.5)


# ------------------------------------------------------------------- json shape
def test_json_keeps_its_old_keys_and_adds_plan_detail(tmp_path, capsys):
    files = [_media(tmp_path / f"{i}.wav", secs=2.0, ch=2) for i in range(2)]
    d = _estimate(capsys, files)
    for key in ("dry_run", "files", "unreadable", "audio_seconds", "settings",
                "gpu_seconds", "cost_usd", "wall_seconds", "parallel"):
        assert key in d
    for key in ("buckets", "groups", "parallel_effective", "output_gb",
                "startup_seconds", "cpu_seconds", "dual_mono_files", "containers"):
        assert key in d
    assert d["settings"]["sr"] == 48000  # the effective rate, as it always printed
    assert d["settings"]["sr_requested"] == 0
    assert d["dry_run"] is True and d["files"] == 2
    assert sum(b["files"] for b in d["buckets"]) == 2


def test_big_batches_sample_the_content_rate(tmp_path, capsys):
    files = [_media(tmp_path / f"{i}.wav", secs=1.0, sr=16000, ch=1) for i in range(55)]
    d = _estimate(capsys, files)
    assert d["files"] == 55
    assert d["audio_seconds"] == pytest.approx(55.0, abs=0.2)
    assert d["gpu_seconds"] == pytest.approx(
        55 * batch_cost.RTF_48K[16000] * MONO * 0.5, abs=0.06)


# ---------------------------------------------------------------- audit edge fixes
def test_hop_larger_than_the_auto_window_is_refused(tmp_path, capsys):
    short = _media(tmp_path / "short.wav", secs=10.0, sr=16000, ch=1)
    rc = cli._estimate([short], {"sr": 0, "window": 0.0, "hop": 20.0}, _args(json=True))
    out = capsys.readouterr()
    assert rc == 2
    assert "hop (20 s) must not exceed the automatic window (10 s)" in out.err
    assert "automatic window" in json.loads(out.out)["error"]

    long = _media(tmp_path / "long.wav", secs=60.0, sr=16000, ch=1)
    rc = cli._estimate([long], {"sr": 0, "window": 0.0, "hop": 20.0}, _args(json=True))
    out = capsys.readouterr()
    assert rc == 0
    assert json.loads(out.out)["settings"]["hop"] == 20.0


def test_mp4_output_rejects_audio_only_inputs(tmp_path, capsys):
    f = _media(tmp_path / "a.wav", secs=2.0, ch=1)
    rc = cli._estimate([f], {"sr": 0, "window": 0.0, "hop": 0.0},
                       _args(json=True, out_ext="mp4"))
    out = capsys.readouterr()
    assert rc == 2
    assert "audio-only" in out.err
    data = json.loads(out.out)
    assert "audio-only" in data["error"]
    assert [Path(p).name for p in data["audio_only"]] == ["a.wav"]


def test_unreadable_files_do_not_inflate_groups_or_containers(tmp_path, capsys, monkeypatch):
    good = _media(tmp_path / "good.wav", secs=4.0, ch=2)
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"not audio at all")
    d = _estimate(capsys, [good, bad], parallel=2, single=False)
    assert d["files"] == 2
    assert [Path(p).name for p in d["unreadable"]] == ["broken.wav"]
    assert d["groups"] == 1 and d["containers"] == 1
    assert d["startup_seconds"] == pytest.approx(STARTUP)
    assert d["wall_seconds"] == pytest.approx(STARTUP + _per_file_work(4.0, overlap=0.5),
                                              rel=0.02)

    monkeypatch.setenv("REUSE_BATCH_MB", "0.001")
    d = _estimate(capsys, [good, bad], parallel=2, single=False)
    assert d["groups"] == 1 and d["containers"] == 1  # the bad file is not a group


def test_dry_run_rejects_invalid_reuse_batch_mb(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    _media(folder / "a.wav", secs=1.0, ch=1)
    out = tmp_path / "out"
    for bad in ("-5", "abc"):
        monkeypatch.setenv("REUSE_BATCH_MB", bad)
        rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run", "--json"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "REUSE_BATCH_MB" in json.loads(captured.out)["error"]
        assert "REUSE_BATCH_MB" in captured.err

    monkeypatch.setenv("REUSE_BATCH_MB", "abc")
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--dry-run"])
    captured = capsys.readouterr()
    assert rc == 2 and "REUSE_BATCH_MB" in captured.err

    one = _media(tmp_path / "one.wav", secs=1.0, ch=1)
    assert cli.main(["enhance", str(one), str(tmp_path / "o.wav"), "--dry-run"]) == 0


# ---------------------------------------------------------------- shared model helpers
def test_model_rtf_and_file_gpu_seconds_match_the_estimate_formula():
    assert batch_cost.model_rtf(48000, 2, "bf16") == pytest.approx(RTF48)
    assert batch_cost.model_rtf(48000, 1, "bf16") == pytest.approx(RTF48 * MONO)
    assert batch_cost.model_rtf(48000, 6, "bf16") == pytest.approx(RTF48 * 3)
    assert batch_cost.model_rtf(48000, 2, "none") == pytest.approx(
        RTF48 * batch_cost.AMP_FACTOR_NONE)
    # 10 s fits in the automatic 10 s window: one exact pass (0.5x)
    assert batch_cost.file_gpu_seconds(10.0, 48000, 2, "bf16", 0.0, 0.0) == pytest.approx(
        10.0 * RTF48 * 0.5)
    assert batch_cost.file_gpu_seconds(10.0, 48000, 1, "bf16", 24.0, 12.0) == pytest.approx(
        10.0 * RTF48 * MONO * 0.5)
    # 60 s tiles context-padded chunks by default: 30/22 passes = 0.682 of the table
    assert batch_cost.file_gpu_seconds(60.0, 48000, 2, "bf16", 0.0, 0.0) == pytest.approx(
        60.0 * RTF48 * (30 / 22 / 2))
    # explicit hop 15 s = 50 % Hann overlap: full table rate
    assert batch_cost.file_gpu_seconds(60.0, 48000, 2, "bf16", 30.0, 15.0) == pytest.approx(
        60.0 * RTF48)


def test_dry_run_matches_the_measured_production_numbers(tmp_path, capsys):
    """600 s mono/stereo at the default windowing and explicit --hop 15."""
    mono_f = _media(tmp_path / "mono.wav", secs=1.0, ch=1)
    stereo_f = _media(tmp_path / "stereo.wav", secs=1.0, ch=2)
    mono = _estimate(capsys, [mono_f], durations={mono_f: 600.0}, single=False)
    assert mono["wall_seconds"] == pytest.approx(37.62, rel=0.10)
    assert mono["cost_usd"] == pytest.approx(0.0217, rel=0.10)
    stereo = _estimate(capsys, [stereo_f], durations={stereo_f: 600.0}, single=False)
    assert stereo["wall_seconds"] == pytest.approx(63.42, rel=0.10)
    assert stereo["cost_usd"] == pytest.approx(0.0367, rel=0.10)
    hop = _estimate(capsys, [mono_f], durations={mono_f: 600.0}, single=False,
                    cfg={"sr": 0, "window": 0.0, "hop": 15.0})
    assert hop["wall_seconds"] == pytest.approx(47.5, rel=0.10)
    assert hop["cost_usd"] == pytest.approx(0.0276, rel=0.10)
    short = _estimate(capsys, [mono_f], durations={mono_f: 20.0}, single=False)
    assert short["wall_seconds"] == pytest.approx(17.7, rel=0.10)
    assert short["cost_usd"] == pytest.approx(0.0103, rel=0.10)


def test_estimate_plan_is_the_shared_model(tmp_path, capsys):
    f = _media(tmp_path / "m.wav", secs=4.0, sr=48000, ch=1)
    d = _estimate(capsys, [f])
    plan = cli._estimate_plan([f], {"sr": 0, "window": 0.0, "hop": 0.0}, _args())
    assert plan["gpu_s"] == pytest.approx(d["gpu_seconds"], abs=0.051)
    assert plan["per_file"][f]["channels"] == 1
    assert plan["per_file"][f]["rate"] == 48000
    assert plan["per_file"][f]["overlap"] == 0.5
    assert plan["per_file"][f]["audio_s"] == pytest.approx(4.0, abs=0.05)


def test_gpu_name_is_case_insensitive_in_pricing(tmp_path, capsys):
    assert batch_cost.price_seconds(3600, "h100") == pytest.approx(
        batch_cost.GPU_PRICE["H100"] * batch_cost.CPU_RAM_FACTOR)
    assert batch_cost.price_seconds(3600, "l40s") == pytest.approx(
        batch_cost.GPU_PRICE["L40S"] * batch_cost.CPU_RAM_FACTOR)
    f = _media(tmp_path / "st.wav", secs=4.0, ch=2)
    lower = _estimate(capsys, [f], gpu="h100")["cost_usd"]
    upper = _estimate(capsys, [f], gpu="H100")["cost_usd"]
    assert lower == upper


def test_youtube_dry_run_placeholders_are_priced_as_stereo(capsys):
    """A lazy YouTube playlist has no local file: the placeholder prices stereo
    (2 channels at 48 kHz), never the mono rate."""
    files = [Path(f"_youtube_v{i}.m4a") for i in range(1, 14)]
    probed = {f: {"duration_s": 60.0 * i, "channels": 2, "rate": 48000,
                  "has_video": False, "identical": False}
              for i, f in enumerate(files, 1)}
    d = _estimate(capsys, files, probed=probed)
    stereo = sum(batch_cost.file_gpu_seconds(60.0 * i, 48000, 2, "bf16")
                 for i in range(1, 14))
    mono = sum(batch_cost.file_gpu_seconds(60.0 * i, 48000, 1, "bf16")
               for i in range(1, 14))
    _gpu(d, stereo)
    assert d["gpu_seconds"] == pytest.approx(2 * mono, abs=0.1)
    assert [b["one_pass"] for b in d["buckets"]] == [False]  # stereo, not a one-pass mono

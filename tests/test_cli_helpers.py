"""cli.py helpers and the local argument validation in cmd_enhance.

Nothing here may reach Modal: the validation paths return exit code 2 before
`from modal_app import ...` runs, and the one batch-logic test monkeypatches
_run_batch.
"""
import argparse
import json
import subprocess
import shutil
import sys
import threading
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cli  # noqa: E402


def _wav(path: Path, seconds: float = 1.0, sr: int = 8000) -> Path:
    """Tiny silent WAV written with the stdlib (no ffmpeg needed)."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return path


# ---------------------------------------------------------------- _collect
def test_collect_recurses_filters_and_dedupes(tmp_path, capsys):
    (tmp_path / "a" / "deep").mkdir(parents=True)
    wav = tmp_path / "a" / "x.wav"
    mp3 = tmp_path / "a" / "deep" / "y.MP3"     # extension match is case-insensitive
    txt = tmp_path / "a" / "notes.txt"
    flac = tmp_path / "z.flac"
    for p in (wav, mp3, txt, flac):
        p.write_bytes(b"")

    out = cli._collect([str(tmp_path), str(wav)])  # wav given twice -> deduped

    assert out == sorted([wav, mp3, flac])
    assert txt not in out
    assert "not found" not in capsys.readouterr().err


def test_collect_warns_and_skips_missing_paths(tmp_path, capsys):
    missing = tmp_path / "nope.wav"
    assert cli._collect([str(missing)]) == []
    assert "not found" in capsys.readouterr().err


# ---------------------------------------------------------------- _batch_names
def test_batch_names_dedupes_collisions():
    files = [Path("/x/a.wav"), Path("/y/a.wav"), Path("/z/a.mp3"), Path("/q/b.wav")]
    names = cli._batch_names(files, "flac")

    assert [names[f] for f in files] == [
        "a.enhanced.flac", "a.enhanced-1.flac", "a.enhanced-2.flac", "b.enhanced.flac",
    ]


def test_batch_names_respects_output_extension():
    files = [Path("/x/a.wav")]
    assert cli._batch_names(files, "wav") == {files[0]: "a.enhanced.wav"}


# ---------------------------------------------------------------- _groups
def test_groups_chunk_by_byte_budget(tmp_path):
    files = []
    for i in range(5):
        p = tmp_path / f"f{i}"
        p.write_bytes(b"x" * 4)
        files.append(p)

    groups = [[p.name for p in g] for g in cli._groups(files, 10)]

    assert groups == [["f0", "f1"], ["f2", "f3"], ["f4"]]


def test_groups_keep_oversized_file_alone_and_handle_empty(tmp_path):
    big = tmp_path / "big"
    big.write_bytes(b"x" * 25)
    small = tmp_path / "small"
    small.write_bytes(b"x" * 3)

    assert [[p.name for p in g] for g in cli._groups([big, small], 10)] == [["big"], ["small"]]
    assert list(cli._groups([], 10)) == []


# ---------------------------------------------------------------- cmd_enhance validation
def test_enhance_rejects_window_over_30(tmp_path):
    # window is validated before any file access, so the paths need not exist
    rc = cli.main(["enhance", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"),
                   "--window", "31"])
    assert rc == 2


def test_enhance_rejects_out_of_range_sr(tmp_path):
    rc = cli.main(["enhance", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"),
                   "--sr", "100"])
    assert rc == 2


def test_enhance_missing_input_file(tmp_path):
    rc = cli.main(["enhance", str(tmp_path / "nope.wav"), str(tmp_path / "out.wav")])
    assert rc == 2


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_enhance_rejects_invalid_crop(tmp_path):
    src = _wav(tmp_path / "in.wav", seconds=1.0)
    out = tmp_path / "out.wav"

    assert cli.main(["enhance", str(src), str(out), "--start", "2"]) == 2
    assert cli.main(["enhance", str(src), str(out), "--start", "0.5", "--end", "0.4"]) == 2
    assert not out.exists()


def test_enhance_batch_mode_without_audio_files(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["enhance", str(empty), "--out-dir", str(tmp_path / "out")]) == 2


def test_preset_hop_is_clamped_to_explicit_window(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav")
    captured = {}

    def fake_run_batch(files, out_dir, cfg, args, names=None, **kw):
        captured.update(cfg)
        captured["files"] = files
        return 0

    monkeypatch.setattr(cli, "_run_batch", fake_run_batch)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(tmp_path / "out"),
                   "--preset", "quality", "--window", "10", "--hop", "12"])

    assert rc == 0
    assert captured["window"] == 10.0
    assert captured["hop"] == 5.0  # preset hop 12 would outlive --window 10
    assert len(captured["files"]) == 1


def test_skip_existing_without_a_manifest_re_runs_unless_trusted(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    runs = []

    def fake_run_batch(files, out_dir, cfg, args, names=None, **kw):
        runs.append(kw)
        return 0

    monkeypatch.setattr(cli, "_run_batch", fake_run_batch)
    # no manifest: nothing vouches for the file, so the settings may have changed
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"]) == 0
    assert len(runs) == 1

    # --trust-existing is the explicit "this folder is fine" escape hatch
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing",
                     "--trust-existing", "--json"]) == 0
    assert len(runs) == 1
    assert "skipping 1 finished files" in capsys.readouterr().err

    # and the trusted folder is now manifest-backed: no flag needed next time
    assert (out / cli.MANIFEST).exists()
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"]) == 0
    assert len(runs) == 1


def test_secs_rejects_negative():
    with pytest.raises(argparse.ArgumentTypeError):
        cli._secs("-1")
    assert cli._secs("2.5") == 2.5


# ---------------------------------------------------------------- _update_checkout
def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    *args], check=True, capture_output=True)


def test_update_checkout_checks_and_fast_forwards(tmp_path, capsys):
    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(origin)], check=True)
    (origin / "f.txt").write_text("one\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "one")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)

    assert cli._update_checkout(clone, check=True) == 0          # current
    (origin / "f.txt").write_text("two\n")
    _git(origin, "commit", "-qam", "two")

    assert cli._update_checkout(clone, check=True) == 1          # behind: reported only
    assert "behind" in capsys.readouterr().out
    assert (clone / "f.txt").read_text() == "one\n"              # check changed nothing

    (clone / "f.txt").write_text("local work\n")                 # never clobber it
    assert cli._update_checkout(clone, check=False) == 1
    assert "local changes" in capsys.readouterr().err
    assert (clone / "f.txt").read_text() == "local work\n"

    _git(clone, "checkout", "--", "f.txt")
    assert cli._update_checkout(clone, check=False) == 0
    assert "updated" in capsys.readouterr().out
    assert (clone / "f.txt").read_text() == "two\n"
    assert cli._update_checkout(clone, check=True) == 0


def test_update_checkout_json(tmp_path, capsys):
    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(origin)], check=True)
    (origin / "f.txt").write_text("one\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "one")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)

    rc = cli._update_checkout(clone, check=True, as_json=True)
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["status"] == "current" and data["behind"] == 0

    (origin / "f.txt").write_text("two\n")
    _git(origin, "commit", "-qam", "two")
    rc = cli._update_checkout(clone, check=True, as_json=True)
    data = json.loads(capsys.readouterr().out)
    assert rc == 1 and data["status"] == "behind" and data["behind"] == 1

    rc = cli._update_checkout(clone, as_json=True)
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["updated"] is True and data["status"] == "updated"


# ---------------------------------------------------------------- doctor
def test_doctor_reports_failures_with_a_fix(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: None if name == "ffmpeg" else f"/usr/bin/{name}")

    class R:
        returncode, stdout, stderr = 0, "Workspace: ws1 (ac-1)\n", ""

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: R())
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 1                       # a missing tool is a failed check
    assert "ffmpeg" in out and "FAIL" in out
    assert "install ffmpeg" in out        # the message names the fix
    assert "signed in (ws1)" in out       # the workspace name, not the account id


# ---------------------------------------------------------------- web
def test_web_forwards_flags(monkeypatch):
    seen = {}

    class R:
        returncode = 0

    def fake_run(cmd, **k):
        seen["cmd"] = cmd
        return R()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["web", "--stub", "--port", "9999", "--passthrough", "x.flac"])
    assert rc == 0
    cmd = seen["cmd"]
    assert cmd[0] == sys.executable
    assert Path(cmd[1]).parts[-2:] == ("web", "dev_server.py")  # separator-proof
    assert cmd[cmd.index("--port") + 1] == "9999"
    assert "--stub" in cmd and "--passthrough" in cmd and "x.flac" in cmd


def test_dry_run_batch_prints_plan_without_launching(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    _wav(d / "a.wav", 2.0)
    _wav(d / "b.wav", 3.0)
    out = tmp_path / "out"
    rc = cli.main(["enhance", str(d), "--out-dir", str(out), "--dry-run"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "dry run: 2 file(s)" in captured
    assert "estimate:" in captured
    assert "nothing was launched" in captured
    assert not out.exists()  # nothing was created


def test_dry_run_single_file(tmp_path, capsys):
    w = _wav(tmp_path / "a.wav", 2.0)
    rc = cli.main(["enhance", str(w), str(tmp_path / "o.wav"), "--dry-run"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "dry run: 1 file(s)" in captured
    assert "estimate:" in captured


def test_fast_preset_is_32k_with_auto_windows(tmp_path, capsys):
    w = _wav(tmp_path / "a.wav", 2.0)
    rc = cli.main(["enhance", str(w), str(tmp_path / "o.wav"), "--dry-run", "--preset", "fast"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "32000 Hz" in captured
    assert "window/hop auto/auto s" in captured  # small windows only cost quality
    # an explicit --sr still wins over the preset
    cli.main(["enhance", str(w), str(tmp_path / "o.wav"), "--dry-run", "--preset", "fast", "--sr", "48000"])
    assert "48000 Hz" in capsys.readouterr().out


def test_analyze_summary_and_json(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    _wav(d / "a.wav", 1.0)
    _wav(d / "b.wav", 1.0)
    rc = cli.main(["analyze", str(d)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "summary: 2 file(s)" in out

    rc = cli.main(["analyze", str(d), "--json"])
    out = capsys.readouterr().out
    import json as _json
    rows = _json.loads(out)
    assert rc == 0
    assert len(rows) == 2
    assert {"file", "sample_rate", "channels", "suggested_sr"} <= set(rows[0])


# ---------------------------------------------------------------- skill refresh
def _fake_git(changed: str):
    def git(root, *args):
        return subprocess.CompletedProcess(args, 0, changed, "")
    return git


def test_update_refreshes_skills_through_npx(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "_git", _fake_git("skills/reuse/SKILL.md\n"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/npx" if name == "npx" else None)
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    cli._refresh_skills(tmp_path, "aaa", "bbb")
    assert calls and calls[0][:4] == ["/usr/bin/npx", "--yes", "skills", "update"]
    assert "reuse" in calls[0] and "reuse-batch" in calls[0]
    assert "refreshed" in capsys.readouterr().err


def test_update_says_how_to_refresh_skills_without_npx(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_git", _fake_git("skills/reuse/SKILL.md\n"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    cli._refresh_skills(tmp_path, "aaa", "bbb")
    assert "npx skills update" in capsys.readouterr().err


def test_update_skips_the_skill_refresh_when_skills_did_not_change(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_git", _fake_git(""))
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda *a, **k: pytest.fail("must not touch the network"))
    cli._refresh_skills(tmp_path, "aaa", "bbb")


# ---------------------------------------------------------------- names
def test_batch_names_fold_case_and_unicode_collisions():
    files = [Path("/x/A.wav"), Path("/y/a.wav"), Path("/z/a.mp3")]
    names = cli._batch_names(files, "flac")
    assert [names[f] for f in files] == [
        "A.enhanced.flac", "a.enhanced-1.flac", "a.enhanced-2.flac"]  # kept as written


def test_batch_names_fold_nfd_and_trailing_dots():
    composed, decomposed = Path("/x/caf\u00e9.wav"), Path("/y/cafe\u0301.wav")
    names = cli._batch_names([composed, decomposed], "flac")
    assert names[composed] == "caf\u00e9.enhanced.flac"
    assert names[decomposed] == "cafe\u0301.enhanced-1.flac"


def test_previous_outputs_excludes_enhanced_names_and_output_folders(tmp_path):
    root = tmp_path / "in"
    (root / "done").mkdir(parents=True)
    (root / "done" / cli.MANIFEST).write_text("{}")
    fresh = root / "song.wav"
    fresh.write_bytes(b"")
    enhanced = root / "song.enhanced.flac"
    enhanced.write_bytes(b"")
    numbered = root / "song.enhanced-2.wav"
    numbered.write_bytes(b"")
    in_output_folder = root / "done" / "x.wav"
    in_output_folder.write_bytes(b"")

    keep, dropped = cli._previous_outputs([fresh, enhanced, numbered, in_output_folder],
                                          [str(root)])
    assert keep == [fresh]
    assert dropped == [enhanced, numbered, in_output_folder]


# ---------------------------------------------------------------- env + limits
def test_max_group_bytes_parses_and_rejects(monkeypatch):
    monkeypatch.delenv("REUSE_BATCH_MB", raising=False)
    assert cli._max_group_bytes() == 256 * 1048576
    monkeypatch.setenv("REUSE_BATCH_MB", "0.5")
    assert cli._max_group_bytes() == 524288
    monkeypatch.setenv("REUSE_BATCH_MB", "0")
    assert cli._max_group_bytes() == 0
    for bad in ("-5", "lots", "nan", "inf"):
        monkeypatch.setenv("REUSE_BATCH_MB", bad)
        with pytest.raises(ValueError):
            cli._max_group_bytes()


def test_too_long_checks_the_whole_path(tmp_path):
    assert not cli._too_long(tmp_path / "a.enhanced.flac")
    assert cli._too_long(tmp_path / ("n" * 260 + ".enhanced.flac"))


# ---------------------------------------------------------------- retry policy
def test_retry_policy_classifies_transport_failures_only():
    assert cli._is_retryable(RuntimeError("container died"))
    assert cli._is_retryable(ConnectionResetError("reset by peer"))
    assert cli._is_retryable(TimeoutError("timed out"))
    assert not cli._is_retryable(OSError(28, "No space left on device"))
    assert not cli._is_retryable(OSError(63, "File name too long"))
    assert not cli._is_retryable(IsADirectoryError(21, "Is a directory"))
    assert not cli._is_retryable(RuntimeError("invalid modal token"))  # setup, not transport


def test_manifest_entry_reads_legacy_and_canonical_keys(tmp_path, monkeypatch):
    f = tmp_path / "a.wav"
    f.write_bytes(b"")
    man = {"files": {str(f): {"status": "done"}}}  # what an older run wrote
    assert cli._manifest_entry(man, f)["status"] == "done"
    man = {"files": {str(f.resolve()): {"status": "failed"}}}
    assert cli._manifest_entry(man, f)["status"] == "failed"
    assert cli._manifest_entry({"files": {}}, f) is None


# ---------------------------------------------------------------- flag surface
def test_batch_only_flags_are_rejected_for_one_file(tmp_path):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.flac"
    for flag in (["--out-ext", "mp3"], ["--skip-existing"], ["--preserve-tree"],
                 ["--trust-existing"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["enhance", str(src), str(dst), *flag])
        assert exit_info.value.code == 2


def test_parallel_with_one_file_notes_that_it_is_batch_only(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    monkeypatch.setattr(cli, "_estimate", lambda *a, **k: 0)
    cli.main(["enhance", str(src), str(tmp_path / "out.flac"), "--parallel", "4", "--dry-run"])
    assert "--parallel only applies to a batch" in capsys.readouterr().err


def test_collect_warns_about_symlinked_folders(tmp_path, capsys):
    real = tmp_path / "real"
    real.mkdir()
    _wav(real / "z.wav")
    root = tmp_path / "in"
    root.mkdir()
    _wav(root / "a.wav")
    try:
        (root / "link").symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks need privileges here")

    collected = cli._collect([str(root)])
    assert collected == [root / "a.wav"]  # not followed
    assert "symlinked folder" in capsys.readouterr().err


def test_pid_alive_answers_without_signalling(tmp_path):
    import os
    assert cli._pid_alive(os.getpid()) is True
    assert cli._pid_alive(999999) is False  # dead on every platform, no signal sent
    assert cli._pid_alive(0) is True        # unknown: never break someone's lock on a guess


# ---------------------------------------------------------------- stream helpers
def test_consume_stream_writes_chunks_and_accounts(tmp_path):
    part = tmp_path / "out.part"
    events = []
    stream = [
        json.dumps({"stage": "enhancing", "progress": 0.5, "duration": 2.0, "elapsed": 1.5}),
        ("chunk", 0, 2, b"abc"),
        ("chunk", 1, 2, b"def"),
        json.dumps({"stage": "done", "duration": 2.0, "gpu_s": 3.5}),
    ]
    info = cli._consume_stream(stream, part, on_event=events.append)
    assert part.read_bytes() == b"abcdef"
    assert info["seen"] == 2 and info["expected"] == 2 and info["complete"] is True
    assert info["audio"] == 2.0 and info["gpu"] == 3.5 and info["elapsed"] == 1.5
    assert len(events) == 2


def test_consume_stream_rejects_missing_chunks_errors_and_cancel(tmp_path):
    part = tmp_path / "out.part"
    info = cli._consume_stream([("chunk", 1, 2, b"x")], part)
    assert info["complete"] is False  # chunk 0 never arrived
    with pytest.raises(cli._StreamError):
        cli._consume_stream([json.dumps({"stage": "error", "message": "boom"})], part)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(cli._StreamCancelled):
        cli._consume_stream([("chunk", 0, 1, b"x")], part, cancel=cancel)


def test_accepts_cancel_detects_an_explicit_cancel_parameter():
    def plain(audio, suffix):
        pass

    def with_cancel(audio, suffix, cancel=None):
        pass

    class Fake:
        def remote_gen(self, *a, **kw):
            pass

    class FakeCancel:
        def remote_gen(self, *a, cancel=None, **kw):
            pass

    class FakeModalFunction:
        class Info:
            raw_f = staticmethod(with_cancel)

        def _get_source_info(self):
            return self.Info()

    assert not cli._accepts_cancel(plain)
    assert cli._accepts_cancel(with_cancel)
    assert not cli._accepts_cancel(Fake().remote_gen)
    assert cli._accepts_cancel(FakeCancel().remote_gen)
    assert cli._accepts_cancel(FakeModalFunction())


def test_cli_runs_as_a_script():
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, str(root / "cli.py"), "--version"],
                       capture_output=True, text=True, cwd=str(root))
    assert r.returncode == 0 and r.stdout.startswith("reuse ")  # `python -m cli` / `python cli.py`


def test_single_file_hop_larger_than_the_auto_window_is_refused(tmp_path, capsys):
    src = _wav(tmp_path / "in.wav", seconds=10.0)
    rc = cli.main(["enhance", str(src), str(tmp_path / "out.wav"), "--hop", "20", "--dry-run"])
    assert rc == 2
    assert "automatic window" in capsys.readouterr().err


# ---------------------------------------------------------------- calibrate
def _manifest(folder: Path, entries: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / cli.MANIFEST).write_text(json.dumps({"version": 1, "files": entries}))
    return folder


def _actual(name: str, gpu_s: float, audio_s: float, rate: int = 48000,
            channels: int = 2, amp: str = "bf16") -> dict:
    return {"input": name, "output": name + ".enhanced.flac", "status": "done",
            "gpu_s": gpu_s, "audio_s": audio_s, "rate": rate,
            "channels": channels, "amp": amp}


def test_calibrate_aggregates_buckets_and_suggests_rtf(tmp_path, capsys):
    root = tmp_path / "out"
    _manifest(root, {
        "a": _actual("a.wav", 0.33 * 3600, 3600),
        "b": _actual("b.wav", 0.33 * 3600, 3600),
        "old": {"input": "old.wav", "status": "done"},
    })
    _manifest(root / "nested", {"c": _actual("c.wav", 0.16 * 3600, 3600, channels=1)})

    rc = cli.main(["calibrate", str(root), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["manifests"] == 2
    assert data["entries"] == 4 and data["entries_used"] == 3
    assert data["entries_skipped"] == 1 and data["skipped_no_actuals"] == 1
    assert data["no_data"] is False
    by = {(b["rate"], b["channels"], b["amp"]): b for b in data["buckets"]}
    stereo = by[(48000, 2, "bf16")]
    assert stereo["files"] == 2
    assert stereo["audio_seconds"] == 7200.0 and stereo["audio_hours"] == 2.0
    assert stereo["actual_rtf"] == pytest.approx(0.33, abs=1e-4)
    assert stereo["model_rtf"] == pytest.approx(0.31, abs=1e-4)
    assert stereo["ratio"] == pytest.approx(0.33 / 0.31, abs=1e-3)
    assert stereo["suggested_rtf"] == pytest.approx(0.33, abs=1e-4)
    mono = by[(48000, 1, "bf16")]
    assert mono["files"] == 1
    assert mono["actual_rtf"] == pytest.approx(0.16, abs=1e-4)
    assert mono["model_rtf"] == pytest.approx(0.155, abs=1e-4)
    assert mono["suggested_rtf"] == pytest.approx(0.32, abs=1e-4)
    assert data["suggested_rtf_48k"] == {"48000": 0.328}
    assert data["current_rtf_48k"] == {"48000": 0.31}

    rc = cli.main(["calibrate", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "bucket" in out and "actual RTF" in out and "suggested RTF" in out
    assert "suggested RTF_48K: {48000: 0.328}" in out
    assert "never edits" in out


def test_calibrate_json_shape_and_amp_bucket(tmp_path, capsys):
    root = tmp_path / "out"
    _manifest(root, {
        "a": _actual("a.wav", 0.36 * 3600, 3600, amp="none"),
        "b": _actual("b.wav", 0.22 * 3600, 3600, rate=32000),
    })
    rc = cli.main(["calibrate", str(root), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {
        "dir", "manifests", "manifests_skipped", "entries", "entries_used",
        "entries_skipped", "skipped_no_actuals", "skipped_no_bucket", "buckets",
        "suggested_rtf_48k", "current_rtf_48k", "no_data"}
    assert data["dir"] == str(root)
    by = {(b["rate"], b["channels"], b["amp"]): b for b in data["buckets"]}
    none = by[(48000, 2, "none")]
    assert set(none) == {"rate", "channels", "amp", "files", "audio_seconds",
                         "audio_hours", "gpu_seconds", "actual_rtf", "model_rtf",
                         "ratio", "suggested_rtf", "rtf_key"}
    assert none["actual_rtf"] == pytest.approx(0.36, abs=1e-4)
    assert none["model_rtf"] == pytest.approx(0.31 * 1.12, abs=1e-4)
    assert none["ratio"] == pytest.approx(0.36 / (0.31 * 1.12), abs=1e-3)
    assert none["suggested_rtf"] == pytest.approx(0.36 / 1.12, abs=1e-4)
    assert none["rtf_key"] == 48000
    fast = by[(32000, 2, "bf16")]
    assert fast["actual_rtf"] == pytest.approx(0.22, abs=1e-4)
    assert fast["model_rtf"] == pytest.approx(0.22, abs=1e-4)
    assert fast["ratio"] == pytest.approx(1.0, abs=1e-3)
    assert fast["suggested_rtf"] == pytest.approx(0.22, abs=1e-4)
    assert fast["rtf_key"] == 32000
    assert data["suggested_rtf_48k"] == {"48000": 0.321, "32000": 0.22}
    assert data["current_rtf_48k"] == {"48000": 0.31, "32000": 0.22}


def test_calibrate_skips_old_manifests_without_actuals(tmp_path, capsys):
    root = tmp_path / "out"
    _manifest(root, {
        "a": {"input": "a.wav", "output": "a.enhanced.flac", "status": "done"},
        "b": {"input": "b.wav", "status": "done", "gpu_s": 0.0, "audio_s": 0.0},
    })
    rc = cli.main(["calibrate", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no data" in out and "old manifests" in out

    rc = cli.main(["calibrate", str(root), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["no_data"] is True and data["buckets"] == []
    assert data["suggested_rtf_48k"] == {}
    assert data["entries"] == 2 and data["entries_used"] == 0
    assert data["skipped_no_actuals"] == 2


def test_calibrate_skips_corrupt_manifests_and_missing_bucket_metadata(tmp_path, capsys):
    root = tmp_path / "out"
    _manifest(root, {"a": {"input": "a.wav", "status": "done",
                           "gpu_s": 10.0, "audio_s": 30.0}})
    bad = root / "bad"
    bad.mkdir()
    (bad / cli.MANIFEST).write_text("not json")
    rc = cli.main(["calibrate", str(root), "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["manifests"] == 2 and data["manifests_skipped"] == 1
    assert data["entries_used"] == 0 and data["skipped_no_bucket"] == 1
    assert data["no_data"] is True
    assert "skipping" in captured.err


def test_calibrate_no_manifests_and_missing_dir(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    rc = cli.main(["calibrate", str(empty)])
    out = capsys.readouterr().out
    assert rc == 0 and "no data" in out and cli.MANIFEST in out

    rc = cli.main(["calibrate", str(empty), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["no_data"] is True and data["manifests"] == 0

    missing = tmp_path / "nope"
    rc = cli.main(["calibrate", str(missing)])
    captured = capsys.readouterr()
    assert rc == 2 and "not a folder" in captured.err

    rc = cli.main(["calibrate", str(missing), "--json"])
    captured = capsys.readouterr()
    assert rc == 2 and "not a folder" in json.loads(captured.out)["error"]


def test_calibrate_defaults_to_enhanced_then_cwd(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _manifest(tmp_path / "enhanced", {"a": _actual("a.wav", 0.31 * 3600, 3600)})
    rc = cli.main(["calibrate", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["entries_used"] == 1
    assert data["dir"] == "enhanced"

    (tmp_path / "enhanced" / cli.MANIFEST).unlink()
    (tmp_path / "enhanced").rmdir()
    _manifest(tmp_path, {"b": _actual("b.wav", 0.31 * 3600, 3600)})
    rc = cli.main(["calibrate", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["entries_used"] == 1
    assert data["dir"] == "."


def test_calibrate_normalizes_short_file_overlap_and_cpu(tmp_path, capsys):
    root = tmp_path / "out"
    # 15 s stereo 48k: one exact pass (overlap 0.5), model GPU 15*0.31*0.5=2.325,
    # model CPU 1.2 + 15*0.0025=1.2375, server gpu_s=3.5625 -> GPU-only 2.325
    entry = {**_actual("a.wav", 3.5625, 15.0), "overlap": 0.5, "cpu_s": 1.2375}
    _manifest(root, {"a": entry})
    rc = cli.main(["calibrate", str(root), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    b = data["buckets"][0]
    assert b["actual_rtf"] == pytest.approx(0.155, abs=1e-4)
    assert b["model_rtf"] == pytest.approx(0.155, abs=1e-4)
    assert b["ratio"] == pytest.approx(1.0, abs=1e-3)
    assert b["suggested_rtf"] == pytest.approx(0.31, abs=1e-4)
    assert data["suggested_rtf_48k"] == {"48000": 0.31}

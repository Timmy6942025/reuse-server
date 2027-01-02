"""cli.py helpers and the local argument validation in cmd_enhance.

Nothing here may reach Modal: the validation paths return exit code 2 before
`from modal_app import ...` runs, and the one batch-logic test monkeypatches
_run_batch.
"""
import argparse
import contextlib
import json
import subprocess
import shutil
import sys
import threading
import types
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cli  # noqa: E402
import youtube as yt  # noqa: E402  (web/ is on sys.path via conftest)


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
def test_doctor_checks_bundled_engine(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")

    class R:
        returncode, stdout, stderr = 0, "Workspace: ws1 (ac-1)\n", ""

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: R())
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "engine" in out
    assert "reuse_core" in out


def test_require_engine_failure_reads_as_a_fix(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "reuse_core", None)
    assert cli._require_engine() is False
    err = capsys.readouterr().err
    assert "reuse_core" in err
    assert "pip install -e ." in err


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
    assert stereo["model_rtf"] == pytest.approx(0.096, abs=1e-4)
    assert stereo["ratio"] == pytest.approx(0.33 / 0.096, abs=1e-3)
    assert stereo["suggested_rtf"] == pytest.approx(0.33, abs=1e-4)
    mono = by[(48000, 1, "bf16")]
    assert mono["files"] == 1
    assert mono["actual_rtf"] == pytest.approx(0.16, abs=1e-4)
    assert mono["model_rtf"] == pytest.approx(0.048, abs=1e-4)
    assert mono["suggested_rtf"] == pytest.approx(0.32, abs=1e-4)
    assert data["suggested_rtf_48k"] == {"48000": 0.328}
    assert data["current_rtf_48k"] == {"48000": 0.096}

    rc = cli.main(["calibrate", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "bucket" in out and "actual RTF" in out and "suggested RTF" in out
    assert "suggested RTF_48K: {48000: 0.328}" in out
    assert "never edits" in out


def test_calibrate_prefers_the_recorded_gpu_only_seconds(tmp_path, capsys):
    root = tmp_path / "out"
    ent = _actual("a.wav", 2.0, 3600)
    ent["cpu_s"] = 0.5
    ent["gpu_only_s"] = 1.8  # streaming records the GPU pass directly
    _manifest(root, {"a": ent})
    rc = cli.main(["calibrate", str(root), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    b = data["buckets"][0]
    assert b["gpu_seconds"] == pytest.approx(1.8, abs=0.01)
    assert b["actual_rtf"] == pytest.approx(1.8 / 3600, abs=1e-5)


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
    assert none["model_rtf"] == pytest.approx(0.096 * 1.12, abs=1e-4)
    assert none["ratio"] == pytest.approx(0.36 / (0.096 * 1.12), abs=1e-3)
    assert none["suggested_rtf"] == pytest.approx(0.36 / 1.12, abs=1e-4)
    assert none["rtf_key"] == 48000
    fast = by[(32000, 2, "bf16")]
    assert fast["actual_rtf"] == pytest.approx(0.22, abs=1e-4)
    assert fast["model_rtf"] == pytest.approx(0.070, abs=1e-4)
    assert fast["ratio"] == pytest.approx(0.22 / 0.070, abs=1e-3)
    assert fast["suggested_rtf"] == pytest.approx(0.22, abs=1e-4)
    assert fast["rtf_key"] == 32000
    assert data["suggested_rtf_48k"] == {"48000": 0.321, "32000": 0.22}
    assert data["current_rtf_48k"] == {"48000": 0.096, "32000": 0.070}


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
    # 15 s stereo 48k: one exact pass (overlap 0.5), model GPU 15*0.096*0.5=0.72,
    # model CPU 1.2 + 15*0.0025=1.2375, server gpu_s=1.9575 -> GPU-only 0.72
    entry = {**_actual("a.wav", 1.9575, 15.0), "overlap": 0.5, "cpu_s": 1.2375}
    _manifest(root, {"a": entry})
    rc = cli.main(["calibrate", str(root), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    b = data["buckets"][0]
    assert b["actual_rtf"] == pytest.approx(0.048, abs=1e-4)
    assert b["model_rtf"] == pytest.approx(0.048, abs=1e-4)
    assert b["ratio"] == pytest.approx(1.0, abs=1e-3)
    assert b["suggested_rtf"] == pytest.approx(0.096, abs=1e-4)
    assert data["suggested_rtf_48k"] == {"48000": 0.096}


# ---------------------------------------------------------------- YouTube in the CLI
_FAKE_YTDLP = r'''
import json, os, shutil, sys, wave
from pathlib import Path

args = sys.argv[1:]
cfg_path = Path(os.environ["FAKE_YTDLP_CFG"])
log_path = Path(os.environ["FAKE_YTDLP_LOG"])
cfg = json.loads(cfg_path.read_text())
with log_path.open("a") as fh:
    fh.write(json.dumps(args) + "\n")


def opt(name):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else ""
    return None


def next_step(key):
    steps = cfg.get(key) or []
    if not steps:
        return {}
    state_path = cfg_path.with_suffix(".state")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    idx = state.get(key, 0)
    state[key] = idx + 1
    state_path.write_text(json.dumps(state))
    return steps[min(idx, len(steps) - 1)]


def video_id(url):
    if "v=" in url:
        return url.split("v=", 1)[1].split("&", 1)[0]
    if "youtu.be/" in url:
        return url.rsplit("youtu.be/", 1)[1].split("?", 1)[0]
    return "dQw4w9WgXcQ"


if "--version" in args:
    print(cfg.get("version", "2026.10.26"))
    sys.exit(0)
if "--dump-single-json" in args:
    step = next_step("resolve")
    if step.get("error"):
        print("ERROR: " + step["error"], file=sys.stderr)
        sys.exit(1)
    print(json.dumps(step.get("info", cfg.get("info", {}))))
    sys.exit(0)
if opt("-o"):
    step = next_step("download")
    if step.get("error"):
        print("ERROR: " + step["error"], file=sys.stderr)
        sys.exit(1)
    for pct in step.get("progress", cfg.get("progress", [50.0, 100.0])):
        print("[download] %5.1f%% of 4096 bytes at 1.00MiB/s ETA 00:01" % pct, flush=True)
    ext = "mp4" if "--merge-output-format" in args else "m4a"
    out = opt("-o").replace("%(id)s", video_id(args[-1])).replace("%(ext)s", ext)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    if ext == "mp4":
        src = cfg.get("video_src")
        if src:
            shutil.copyfile(src, p)
        else:
            p.write_bytes(b"fake-mp4")
    else:
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 8000)
    print("[ExtractAudio] Destination: " + str(p), flush=True)
    sys.exit(0)
sys.exit(0)
'''

_VIDEO_INFO = {
    "_type": "video", "id": "dQw4w9WgXcQ", "title": "A single sermon",
    "duration": 212.0, "channel": "Some Church",
    "webpage_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
}

_PLAYLIST_INFO = {
    "_type": "playlist", "id": "PL123", "title": "Sunday series",
    "entries": [
        {"id": "aaaaaaaaaaa", "title": "Part 1", "duration": 600.0},
        {"id": "bbbbbbbbbbb", "title": "Part 2", "duration": 660.0},
        None,
        {"id": "ccccccccccc", "title": "Part 3", "duration": 60.0},
    ],
}


@pytest.fixture
def fake_ytdlp(tmp_path, monkeypatch):
    """A stand-in yt-dlp: canned resolve/download steps, argv log, no network."""
    script = tmp_path / "yt-dlp-fake.py"
    script.write_text(_FAKE_YTDLP)
    cfg = tmp_path / "cfg.json"
    log = tmp_path / "argv.log"
    log.write_text("")
    cfg.write_text(json.dumps({"info": _VIDEO_INFO}))
    monkeypatch.setenv("FAKE_YTDLP_CFG", str(cfg))
    monkeypatch.setenv("FAKE_YTDLP_LOG", str(log))
    monkeypatch.delenv(yt.COOKIES_ENV, raising=False)
    monkeypatch.delenv(yt.COOKIES_FROM_BROWSER_ENV, raising=False)
    monkeypatch.delenv(yt.BACKEND_ENV, raising=False)
    monkeypatch.delenv(yt.BLOOD_ENV, raising=False)
    monkeypatch.setattr(yt, "command", lambda: [sys.executable, str(script)])
    monkeypatch.setattr(yt, "_VERSION", None)
    monkeypatch.setattr(yt, "RETRY_BACKOFF_S", 0.05)

    class Fake:
        def configure(self, **kw):
            cfg.write_text(json.dumps({**{"info": _VIDEO_INFO}, **kw}))
            state = cfg.with_suffix(".state")
            if state.exists():
                state.unlink()

        def calls(self):
            return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    return Fake()


@pytest.fixture
def fake_audio(monkeypatch):
    """No ffmpeg/ffprobe needed: probe, analysis and video checks are faked."""
    import reuse_core.audio as ra

    monkeypatch.setattr(ra, "probe", lambda p: types.SimpleNamespace(
        duration_s=1.0, channels=1, sample_rate=8000, codec="pcm_s16le"))
    monkeypatch.setattr(ra, "analyze", lambda p, max_seconds=30.0: {})
    monkeypatch.setattr(ra, "recommend_sr", lambda info: (48000, "test"))
    monkeypatch.setattr(cli, "_dual_mono", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_has_video", lambda p: p.suffix.lower() in cli.VIDEO_EXT)
    monkeypatch.setattr(cli, "_audio_duration", lambda p: None)


def _fake_modal(monkeypatch, payload: bytes = b"RIFF-fake-wav"):
    """A scriptable modal_app stand-in for the YouTube batch tests."""
    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            backend.options.append(k)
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
            backend.stream_calls.append((a, kw))
            return iter([("chunk", 0, 1, payload)])

    backend = types.SimpleNamespace(batch_calls=[], stream_calls=[], options=[])

    def default_batch(kw):
        for name, _suffix, _data in kw["items"]:
            yield json.dumps({"stage": "enhancing", "file": name, "index": 0,
                              "files": len(kw["items"]), "progress": 0.5,
                              "processed": 0.5, "duration": 1.0})
            yield ("chunk", name, 0, 1, payload)

    backend.batch = default_batch
    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    return backend


def test_youtube_name_sanitizes_and_falls_back():
    assert cli._youtube_name('AC/DC: Live? "Best" <of> | 2024*', "vid") == \
        "AC DC Live Best of 2024"
    assert cli._youtube_name("", "dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert cli._youtube_name("...", "vid") == "vid"
    assert cli._youtube_name("  ..  ", "vid") == "vid"
    assert cli._youtube_name("CON", "vid") == "CON_"
    assert cli._youtube_name("caf\u0065\u0301", "vid") == "caf\u00e9"
    assert len(cli._youtube_name("x" * 400, "vid").encode("utf-8")) <= 180
    assert len(cli._youtube_name("\u65e5\u672c\u8a9e" * 100, "vid").encode("utf-8")) <= 180


def test_youtube_input_detection(tmp_path):
    assert cli._youtube_input("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert cli._youtube_input("https://youtu.be/dQw4w9WgXcQ")
    assert cli._youtube_input("https://vimeo.com/123")  # normalize explains why not
    assert cli._youtube_input("youtube.com/watch?v=dQw4w9WgXcQ")
    assert cli._youtube_input("dQw4w9WgXcQ")  # bare id when no such file exists
    local = tmp_path / "dQw4w9WgXcQ"
    local.write_bytes(b"x")
    assert not cli._youtube_input(str(local))
    assert not cli._youtube_input(str(tmp_path / "song.wav"))


def test_enhance_youtube_single_video_uses_batch_pipeline(tmp_path, fake_ytdlp, monkeypatch,
                                                          capsys):
    out = tmp_path / "out"
    calls = []

    def fake_run_batch(files, out_dir, cfg, args, names=None, **kw):
        calls.append({"files": list(files), "out_dir": out_dir, "names": dict(names or {}),
                      "kwargs": kw, "exists": [f.exists() for f in files]})
        return 0

    monkeypatch.setattr(cli, "_run_batch", fake_run_batch)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out)])
    assert rc == 0
    assert len(calls) == 1
    c = calls[0]
    assert len(c["files"]) == 1
    f = c["files"][0]
    assert f.name == "A single sermon.m4a"
    assert c["names"][f] == "A single sermon.enhanced.flac"
    assert c["exists"] == [True]
    assert not f.exists()  # the temp download is cleaned up after the batch
    key = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert c["kwargs"]["sources"][f] == {
        "key": key, "source": "youtube", "source_url": key, "title": "A single sermon"}
    assert c["kwargs"]["youtube"][0]["url"] == "https://youtu.be/dQw4w9WgXcQ"
    assert c["kwargs"]["youtube"][0]["kind"] == "video"
    assert c["kwargs"]["youtube"][0]["downloaded"] == 1
    argv = fake_ytdlp.calls()
    resolve = [a for a in argv if "--dump-single-json" in a]
    download = [a for a in argv if "-o" in a]
    assert len(resolve) == 1 and len(download) == 1
    assert "--no-playlist" in download[0]
    assert download[0][download[0].index("-f") + 1] == "bestaudio[ext=m4a]/bestaudio/best"
    assert "-x" not in download[0] and "--audio-format" not in download[0]
    assert "bestaudio[ext=m4a]/bestaudio/best" in download[0]
    assert download[0][-1] == key
    err = capsys.readouterr().err
    assert "[1/1] downloading A single sermon" in err
    assert "[1/1] downloaded A single sermon" in err


def test_enhance_youtube_playlist_downloads_each_entry(tmp_path, fake_ytdlp, monkeypatch,
                                                       capsys):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), dict(names or {}), kw)) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://www.youtube.com/playlist?list=PL123",
                   "--out-dir", str(out)])
    assert rc == 0
    files, names, kw = calls[0]
    assert [f.name for f in files] == ["Part 1.m4a", "Part 2.m4a", "Part 3.m4a"]
    assert [names[f] for f in files] == [
        "Part 1.enhanced.flac", "Part 2.enhanced.flac", "Part 3.enhanced.flac"]
    assert [kw["positions"][f] for f in files] == [1, 2, 3]
    assert kw["total_files"] == 3
    assert [kw["sources"][f]["key"] for f in files] == [
        "https://www.youtube.com/watch?v=aaaaaaaaaaa",
        "https://www.youtube.com/watch?v=bbbbbbbbbbb",
        "https://www.youtube.com/watch?v=ccccccccccc",
    ]
    assert kw["youtube"][0]["kind"] == "playlist"
    assert kw["youtube"][0]["videos"] == 3 and kw["youtube"][0]["downloaded"] == 3
    argv = fake_ytdlp.calls()
    assert len([a for a in argv if "--dump-single-json" in a]) == 1
    downloads = [a for a in argv if "-o" in a]
    assert len(downloads) == 3
    assert all("--no-playlist" in a for a in downloads)
    assert [a[-1].rsplit("=", 1)[-1] for a in downloads] == [
        "aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"]
    assert all(not f.exists() for f in files)
    assert "[3/3] downloaded Part 3" in capsys.readouterr().err


def test_enhance_youtube_channel_url_resolves_entries(tmp_path, fake_ytdlp, monkeypatch):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), kw)) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://www.youtube.com/@SomeChurch", "--out-dir", str(out)])
    assert rc == 0
    files, kw = calls[0]
    assert len(files) == 3
    assert kw["youtube"][0]["url"] == "https://www.youtube.com/@SomeChurch"


def test_enhance_youtube_duplicate_titles_are_numbered(tmp_path, fake_ytdlp, monkeypatch):
    info = {"_type": "playlist", "id": "PL1", "title": "Dup",
            "entries": [{"id": "aaaaaaaaaaa", "title": "Same", "duration": 10.0},
                        {"id": "bbbbbbbbbbb", "title": "Same", "duration": 10.0}]}
    fake_ytdlp.configure(info=info)
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), dict(names or {}))) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    assert cli.main(["enhance", "https://www.youtube.com/playlist?list=PL1",
                     "--out-dir", str(out)]) == 0
    files, names = calls[0]
    assert [f.name for f in files] == ["Same.m4a", "Same.m4a"]
    assert [names[f] for f in files] == ["Same.enhanced.flac", "Same.enhanced-1.flac"]


def test_enhance_youtube_out_ext_mp4_downloads_video(tmp_path, fake_ytdlp, monkeypatch):
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), dict(names or {}))) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out),
                   "--out-ext", "mp4"])
    assert rc == 0
    files, names = calls[0]
    assert files[0].name == "A single sermon.mp4"
    assert names[files[0]] == "A single sermon.enhanced.mp4"
    download = [a for a in fake_ytdlp.calls() if "-o" in a][0]
    assert "--merge-output-format" in download and "mp4" in download
    assert "--remux-video" in download
    assert "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b" in download
    assert "-x" not in download


def test_enhance_youtube_missing_ytdlp_gives_install_hint(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"

    def missing():
        raise yt.YouTubeError(f"yt-dlp is not installed - {yt.INSTALL_HINT}", "missing")

    monkeypatch.setattr(yt, "command", missing)
    monkeypatch.setattr(yt, "blood_command", lambda: None)  # no backend at all
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "yt-dlp is not installed" in captured.err
    assert 'pip install "reuse-server[youtube]"' in captured.err
    data = json.loads(captured.out)
    assert "yt-dlp is not installed" in data["error"]
    assert data["youtube"] == []
    assert not out.exists()


def test_enhance_youtube_rejects_non_youtube_url(tmp_path, fake_ytdlp, capsys):
    out = tmp_path / "out"
    rc = cli.main(["enhance", "https://vimeo.com/123", "--out-dir", str(out)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "not YouTube" in captured.err
    assert fake_ytdlp.calls() == []
    assert not out.exists()


def test_enhance_youtube_two_paths_hint(tmp_path, fake_ytdlp, capsys):
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", str(tmp_path / "out.flac")])
    captured = capsys.readouterr()
    assert rc == 2
    assert "--out-dir" in captured.err and "batch" in captured.err
    assert fake_ytdlp.calls() == []


def test_enhance_youtube_resolve_error_is_clear(tmp_path, fake_ytdlp, capsys):
    fake_ytdlp.configure(resolve=[
        {"error": "Private video. Sign in if you've been granted access"}])
    out = tmp_path / "out"
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "This video is private" in captured.err
    data = json.loads(captured.out)
    assert "private" in data["error"].lower()
    assert not out.exists()


def test_enhance_youtube_cookies_env_passed(tmp_path, fake_ytdlp, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n"
                       ".youtube.com\tTRUE\t/\tTRUE\t0\tSID\tSECRET\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    out = tmp_path / "out"
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    assert cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out)]) == 0
    calls = fake_ytdlp.calls()
    assert len(calls) == 2
    for args in calls:
        assert args[args.index("--cookies") + 1] == str(cookies)
    assert "SECRET" not in json.dumps(calls)


def test_enhance_youtube_retries_transient_download(tmp_path, fake_ytdlp, monkeypatch):
    fake_ytdlp.configure(download=[{"error": "HTTP Error 429: Too Many Requests"},
                                   {"progress": [50.0, 100.0]}])
    out = tmp_path / "out"
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    assert cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out)]) == 0
    assert len([a for a in fake_ytdlp.calls() if "-o" in a]) == 2


def test_enhance_youtube_partial_download_failure_continues(tmp_path, fake_ytdlp, fake_audio,
                                                            monkeypatch, capsys):
    fake_ytdlp.configure(info=_PLAYLIST_INFO, download=[
        {"error": "Private video. Sign in if you've been granted access"},
        {"progress": [100.0]}, {"progress": [100.0]}])
    out = tmp_path / "out"
    backend = _fake_modal(monkeypatch)
    rc = cli.main(["enhance", "https://www.youtube.com/playlist?list=PL123",
                   "--out-dir", str(out), "--json", "--progress"])
    captured = capsys.readouterr()
    assert rc == 1
    data = json.loads(captured.out)
    assert data["done"] == 2 and data["failed"] == 1
    failed_url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    assert data["failed_files"] == {
        failed_url: "This video is private - only its owner can play it."}
    assert data["youtube"][0]["videos"] == 3 and data["youtube"][0]["downloaded"] == 2
    assert len(data["youtube"][0]["failed"]) == 1
    assert data["youtube"][0]["failed"][0]["url"] == failed_url
    assert "[2/3]" in captured.err and "[3/3]" in captured.err
    assert len(backend.batch_calls) == 1
    sent = [Path(name).name for name, _s, _d in backend.batch_calls[0]["items"]]
    assert sent == ["Part 2.m4a", "Part 3.m4a"]
    assert not Path(backend.batch_calls[0]["items"][0][0]).exists()


def test_enhance_youtube_all_downloads_failed_exits_2(tmp_path, fake_ytdlp, fake_audio,
                                                      monkeypatch, capsys):
    fake_ytdlp.configure(download=[
        {"error": "Private video. Sign in if you've been granted access"}])
    out = tmp_path / "out"
    backend = _fake_modal(monkeypatch)
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    data = json.loads(captured.out)
    assert data["failed"] == 1 and data["done"] == 0
    assert "every YouTube download failed" in data["error"]
    assert data["failed_files"] == {
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ":
            "This video is private - only its owner can play it."}
    assert backend.batch_calls == []
    assert "every YouTube download failed" in captured.err


def test_enhance_youtube_skip_existing_skips_download_and_enhance(tmp_path, fake_ytdlp,
                                                                  fake_audio, monkeypatch,
                                                                  capsys):
    out = tmp_path / "out"
    backend = _fake_modal(monkeypatch, payload=b"enhanced-bytes")
    url = "https://youtu.be/dQw4w9WgXcQ"
    assert cli.main(["enhance", url, "--out-dir", str(out), "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["done"] == 1 and first["failed"] == 0
    assert first["youtube"][0]["downloaded"] == 1 and first["youtube"][0]["skipped"] == 0
    assert len(backend.batch_calls) == 1
    output = out / "A single sermon.enhanced.flac"
    assert output.read_bytes() == b"enhanced-bytes"
    man = cli._load_manifest(out)
    key = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    ent = man["files"][key]
    assert ent["input"] == key and ent["source"] == "youtube" and ent["source_url"] == key
    assert ent["title"] == "A single sermon"
    assert ent["output"] == "A single sermon.enhanced.flac"
    assert ent["status"] == "done" and ent["out_size"] == len(b"enhanced-bytes")
    assert not any("reuse_yt_" in k for k in man["files"])
    before = len([a for a in fake_ytdlp.calls() if "-o" in a])

    assert cli.main(["enhance", url, "--out-dir", str(out), "--skip-existing", "--json"]) == 0
    captured = capsys.readouterr()
    second = json.loads(captured.out)
    assert second["done"] == 0 and second["skipped"] == 1
    assert second["youtube"][0]["skipped"] == 1 and second["youtube"][0]["downloaded"] == 0
    assert len(backend.batch_calls) == 1
    assert len([a for a in fake_ytdlp.calls() if "-o" in a]) == before
    assert "skipping 1 finished YouTube video(s)" in captured.err

    assert cli.main(["enhance", url, "--out-dir", str(out), "--skip-existing", "--mono",
                     "--json"]) == 0
    third = json.loads(capsys.readouterr().out)
    assert third["done"] == 1 and third["youtube"][0]["downloaded"] == 1
    assert len(backend.batch_calls) == 2

    output.unlink()
    assert cli.main(["enhance", url, "--out-dir", str(out), "--skip-existing", "--mono",
                     "--json"]) == 0
    fourth = json.loads(capsys.readouterr().out)
    assert fourth["done"] == 1 and fourth["youtube"][0]["downloaded"] == 1
    assert len(backend.batch_calls) == 3


def test_enhance_youtube_dry_run_resolves_without_downloading(tmp_path, fake_ytdlp, capsys):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    out = tmp_path / "out"
    rc = cli.main(["enhance", "https://www.youtube.com/playlist?list=PL123",
                   "--out-dir", str(out), "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    assert data["dry_run"] is True and data["files"] == 3
    assert data["audio_seconds"] == 1320.0  # 600 + 660 + 60
    assert "nothing downloaded" in captured.err
    assert not out.exists()
    calls = fake_ytdlp.calls()
    assert len([a for a in calls if "--dump-single-json" in a]) == 1
    assert not [a for a in calls if "-o" in a]


def test_enhance_youtube_dry_run_mp4_accepts_video_metadata(tmp_path, fake_ytdlp, capsys):
    out = tmp_path / "out"
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out),
                   "--out-ext", "mp4", "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    assert data["settings"]["out_ext"] == "mp4" and data["files"] == 1


def test_enhance_youtube_temp_downloads_cleaned_on_interrupt(tmp_path, fake_ytdlp, monkeypatch,
                                                             capsys):
    out = tmp_path / "out"
    seen = []

    def interrupted(files, out_dir, cfg, args, names=None, **kw):
        seen.extend(files)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_batch", interrupted)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    assert rc == 130
    assert seen and not seen[0].exists()
    data = json.loads(captured.out)
    assert data["cancelled"] is True and data["error"] == "cancelled"
    assert "cancelled" in captured.err


def test_enhance_youtube_mixed_local_and_url(tmp_path, fake_ytdlp, monkeypatch):
    local = _wav(tmp_path / "local.wav")
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), dict(names or {}), kw)) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", str(local), "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out)])
    assert rc == 0
    files, names, kw = calls[0]
    assert files[0] == local and files[1].name == "A single sermon.m4a"
    assert names[local] == "local.enhanced.flac"
    assert names[files[1]] == "A single sermon.enhanced.flac"
    assert kw["positions"][local] == 1 and kw["positions"][files[1]] == 2
    assert kw["total_files"] == 2
    assert kw["youtube"][0]["downloaded"] == 1


def test_enhance_youtube_title_falls_back_to_video_id(tmp_path, fake_ytdlp, monkeypatch):
    fake_ytdlp.configure(info={"_type": "video", "id": "dQw4w9WgXcQ", "title": "///",
                               "duration": 10.0})
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), dict(names or {}))) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    assert cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out)]) == 0
    files, names = calls[0]
    assert files[0].name == "dQw4w9WgXcQ.m4a"
    assert names[files[0]] == "dQw4w9WgXcQ.enhanced.flac"


def test_enhance_youtube_playlist_truncation_note(tmp_path, fake_ytdlp, monkeypatch, capsys):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    monkeypatch.setattr(yt, "MAX_ENTRIES", 2)
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        cli, "_run_batch",
        lambda files, out_dir, cfg, args, names=None, **kw:
            calls.append((list(files), kw)) or 0)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    assert cli.main(["enhance", "https://www.youtube.com/playlist?list=PL123",
                     "--out-dir", str(out)]) == 0
    files, kw = calls[0]
    assert len(files) == 2
    assert kw["youtube"][0]["truncated"] is True and kw["youtube"][0]["videos"] == 2
    assert "lists 3 videos; processing the first 2" in capsys.readouterr().err


def test_enhance_youtube_parallel_and_deployed_flags_reach_batch(tmp_path, fake_ytdlp,
                                                                 monkeypatch):
    out = tmp_path / "out"
    seen = {}

    def fake_run_batch(files, out_dir, cfg, args, names=None, **kw):
        seen.update(parallel=args.parallel, deployed=args.deployed, out_ext=args.out_ext)
        return 0

    monkeypatch.setattr(cli, "_run_batch", fake_run_batch)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out),
                   "--parallel", "3", "--deployed", "--out-ext", "wav"])
    assert rc == 0
    assert seen == {"parallel": 3, "deployed": True, "out_ext": "wav"}


def test_youtube_manifest_entry_is_not_pruned_by_flush(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    f = tmp_path / "temp" / "Title.wav"
    f.parent.mkdir()
    f.write_bytes(b"x")
    key = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    writer = cli._ManifestWriter(
        out, {f: "Title.enhanced.flac"}, "sh",
        sources={f: {"key": key, "source": "youtube", "source_url": key, "title": "Title"}})
    writer.done(f, out_size=5)
    writer.flush()
    man = cli._load_manifest(out)
    assert key in man["files"]
    ent = man["files"][key]
    assert ent["input"] == key and ent["source"] == "youtube"
    assert ent["source_url"] == key and ent["title"] == "Title"
    assert ent["output"] == "Title.enhanced.flac"
    assert str(f.resolve()) not in man["files"]


def test_youtube_finished_checks_manifest_output_and_claims(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    item = {"stable": "https://www.youtube.com/watch?v=abc", "output": "T.enhanced.flac"}
    (out / item["output"]).write_bytes(b"12345")
    man = {"files": {item["stable"]: {
        "status": "done", "settings": "sh", "source": "youtube",
        "source_url": item["stable"], "output": item["output"], "out_size": 5}}}
    assert cli._youtube_finished(man, out, item, "sh")
    assert not cli._youtube_finished(man, out, item, "other")
    (out / item["output"]).write_bytes(b"123")
    assert not cli._youtube_finished(man, out, item, "sh")  # short output
    (out / item["output"]).write_bytes(b"12345")
    man["files"]["other"] = {"output": item["output"]}
    assert not cli._youtube_finished(man, out, item, "sh")  # another input claims it


def test_enhance_youtube_parallel_batch_records_manifest(tmp_path, fake_ytdlp, fake_audio,
                                                         monkeypatch, capsys):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    out = tmp_path / "out"
    backend = _fake_modal(monkeypatch, payload=b"parallel-bytes")
    rc = cli.main(["enhance", "https://www.youtube.com/playlist?list=PL123",
                   "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["done"] == 3 and data["failed"] == 0
    assert data["youtube"][0]["downloaded"] == 3
    assert len(backend.stream_calls) == 3 and backend.batch_calls == []
    man = cli._load_manifest(out)
    for vid in ("aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"):
        key = f"https://www.youtube.com/watch?v={vid}"
        assert man["files"][key]["source"] == "youtube"
        assert man["files"][key]["status"] == "done"
    assert (out / "Part 1.enhanced.flac").read_bytes() == b"parallel-bytes"


def test_enhance_youtube_skip_existing_without_manifest_downloads(tmp_path, fake_ytdlp,
                                                                  fake_audio, monkeypatch,
                                                                  capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "A single sermon.enhanced.flac").write_bytes(b"old")
    backend = _fake_modal(monkeypatch, payload=b"new")
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out),
                   "--skip-existing", "--trust-existing", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["done"] == 1 and data["skipped"] == 0
    assert data["youtube"][0]["downloaded"] == 1
    assert (out / "A single sermon.enhanced.flac").read_bytes() == b"new"
    assert len(backend.batch_calls) == 1


def test_too_long_accounts_for_the_part_suffix_and_relative_paths(tmp_path):
    assert cli._too_long(tmp_path / ("n" * 240 + ".enhanced.flac"))
    assert cli._too_long(Path("n" * 250 + ".enhanced.flac"))


def test_youtube_finished_rejects_a_directory_output(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    item = {"stable": "https://www.youtube.com/watch?v=abc", "output": "T.enhanced.flac"}
    (out / item["output"]).mkdir()
    man = {"files": {item["stable"]: {
        "status": "done", "settings": "sh", "source": "youtube",
        "source_url": item["stable"], "output": item["output"]}}}
    assert not cli._youtube_finished(man, out, item, "sh")


def test_youtube_outputs_keep_own_names_and_avoid_other_claims():
    used = {cli._name_key("Same.enhanced.flac")}
    own = ["Same.enhanced-1.flac", None]
    assert cli._youtube_outputs(["Same", "Same"], used=used, ext="flac", own=own) == [
        "Same.enhanced-1.flac", "Same.enhanced-2.flac"]
    assert cli._youtube_outputs(["Same", "Same"], used=used, ext="flac",
                                own=["Same.enhanced.flac", None]) == [
        "Same.enhanced-1.flac", "Same.enhanced-2.flac"]


def test_enhance_youtube_post_download_failure_is_keyed_by_url(tmp_path, fake_ytdlp,
                                                              fake_audio, monkeypatch,
                                                              capsys):
    out = tmp_path / "out"
    _fake_modal(monkeypatch, payload=b"enhanced-bytes")
    rc = cli.main(["enhance", "https://youtu.be/dQw4w9WgXcQ", "--out-dir", str(out),
                   "--start", "5", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert list(data["failed_files"]) == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert "empty crop" in data["failed_files"]["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]


def test_enhance_youtube_cross_run_duplicate_title_does_not_overwrite(tmp_path, fake_ytdlp,
                                                                      fake_audio, monkeypatch,
                                                                      capsys):
    out = tmp_path / "out"
    _fake_modal(monkeypatch, payload=b"enhanced-bytes")
    info_a = {"_type": "video", "id": "aaaaaaaaaaa", "title": "Same", "duration": 10.0,
              "webpage_url": "https://www.youtube.com/watch?v=aaaaaaaaaaa"}
    fake_ytdlp.configure(info=info_a)
    assert cli.main(["enhance", "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                     "--out-dir", str(out), "--json"]) == 0
    capsys.readouterr()
    assert (out / "Same.enhanced.flac").read_bytes() == b"enhanced-bytes"
    info_b = {"_type": "video", "id": "bbbbbbbbbbb", "title": "Same", "duration": 10.0,
              "webpage_url": "https://www.youtube.com/watch?v=bbbbbbbbbbb"}
    fake_ytdlp.configure(info=info_b)
    rc = cli.main(["enhance", "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                   "--out-dir", str(out), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["done"] == 1
    assert (out / "Same.enhanced-1.flac").read_bytes() == b"enhanced-bytes"
    man = cli._load_manifest(out)["files"]
    assert man["https://www.youtube.com/watch?v=aaaaaaaaaaa"]["output"] == "Same.enhanced.flac"
    assert man["https://www.youtube.com/watch?v=bbbbbbbbbbb"]["output"] == "Same.enhanced-1.flac"


def test_job_eta_from_progress_and_elapsed():
    assert cli._job_eta({"progress": 0.5, "elapsed": 60}) == "60 s"
    assert cli._job_eta({"progress": 0.0, "elapsed": 60}) == "?"
    assert cli._job_eta({"progress": 1.0, "elapsed": 60}) == "?"


def test_status_prints_eta_without_waiting(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_console_job", lambda base, job: (
        {"stage": "running", "progress": 0.5, "elapsed": 60.0,
         "filename": "a.wav", "gpu": "L40S", "log": ["decoding"]}, 0))
    assert cli.main(["status", "abc123"]) == 0
    out = capsys.readouterr().out
    assert "50%" in out and "60 s left" in out
    assert cli.main(["status", "abc123", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["eta"] == "60 s" and data["progress"] == 0.5


def test_quiet_deprecated_generator_warning(monkeypatch):
    tb_seen, gu_seen = [], []

    tb = types.SimpleNamespace(print_server_warning=tb_seen.append)
    gu = types.SimpleNamespace(print_server_warning=gu_seen.append)
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "modal._traceback", tb)
    monkeypatch.setitem(sys.modules, "modal._utils", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "modal._utils.grpc_utils", gu)

    cli._quiet_deprecated_generator_warning()
    cli._quiet_deprecated_generator_warning()  # idempotent
    for fn in (tb.print_server_warning, gu.print_server_warning):
        fn("<modal-server>:0: ServerWarning: Enhance.run_batch: Generator Functions "
           "are deprecated and will be removed in a future release.")
        fn("<modal-server>:0: ServerWarning: something important")

    assert tb_seen == ["<modal-server>:0: ServerWarning: something important"]
    assert gu_seen == ["<modal-server>:0: ServerWarning: something important"]


# ---------------------------------------------------------------- EQ / agent-mode CLI
def test_resolve_eq_presets_and_custom_bands():
    a = types.SimpleNamespace(eq="voice", eq_bands=None)
    assert cli._resolve_eq(a) == [-1, 2, 4, 2, -1]
    assert cli._resolve_eq(types.SimpleNamespace(eq=None, eq_bands=None)) is None
    assert cli._resolve_eq(types.SimpleNamespace(eq="flat", eq_bands=None)) is None
    gains = cli._resolve_eq(types.SimpleNamespace(eq="flat", eq_bands="80:4,5120:-3"))
    assert gains[0] == 4 and gains[3] == -3
    for bad in ("80:99", "abc", "1:2"):
        import pytest as _pytest
        with _pytest.raises(ValueError):
            cli._resolve_eq(types.SimpleNamespace(eq=None, eq_bands=bad))


def test_eq_config_and_settings_hash(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text('eq = "voice"\n')
    monkeypatch.setenv("REUSE_CONFIG", str(cfg))
    loaded = cli._load_config()
    assert loaded["eq"] == "voice"
    cfg = {"sr": 0, "window": 0.0, "hop": 0.0}
    a = types.SimpleNamespace(eq_gains=[-1, 2, 4, 2, -1], amp="bf16", mono=False,
                              start=0.0, end=0.0, no_silence_skip=False,
                              loudness=None, true_peak=None)
    b = types.SimpleNamespace(**{**vars(a), "eq_gains": None})
    assert cli._settings_hash(cfg, b, "flac") != cli._settings_hash(cfg, a, "flac")


def test_apply_eq_changes_audio_without_losing_duration(tmp_path):
    import wave
    src = tmp_path / "in.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x40" * 8000)
    before = src.read_bytes()
    cli._apply_eq(src, [6, 4, 0, 0, 0])
    after = src.read_bytes()
    import wave
    assert after != before
    with wave.open(str(src), "rb") as w:
        assert w.getnframes() == 8000


def test_manifest_non_utf8_recovers_as_bad(tmp_path, capsys):
    (tmp_path / cli.MANIFEST).write_bytes(b"\xff\xfe bad bytes")
    man = cli._load_manifest(tmp_path)
    assert man == {"version": 1, "files": {}}
    assert (tmp_path / (cli.MANIFEST + ".bad")).is_file()


def test_web_port_range_is_validated(capsys):
    import pytest as _pytest
    with _pytest.raises(SystemExit):
        cli.main(["web", "--port", "70000"])
    with _pytest.raises(SystemExit):
        cli.main(["web", "--port", "0"])


def test_status_exit_codes_and_wait_fields(monkeypatch, capsys):
    for stage, want in (("done", 0), ("running", 0), ("error", 1), ("cancelled", 1),
                        ("unknown", 1)):
        monkeypatch.setattr(cli, "_console_job", lambda base, job, s=stage: ({"stage": s}, 0))
        assert cli.main(["status", "abc"]) == want
        capsys.readouterr()
    monkeypatch.setattr(cli, "_console_job", lambda base, job: (None, 3))
    assert cli.main(["status", "abc"]) == 3

    def fake_urlopen(req, timeout=5):
        st = {"stage": "done", "elapsed": 60.0, "gpu": "L40S", "size": 123,
              "output_path": "/tmp/out.flac", "duration": 10.0}
        return contextlib.nullcontext(types.SimpleNamespace(read=lambda: json.dumps(st).encode()))

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert cli.main(["wait", "abc", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["result_path"] == "/tmp/out.flac"
    assert data["wall_s"] == 60.0 and data["cost_usd"] > 0


def test_console_sync_announces_and_sends(monkeypatch, capsys):
    posts = []

    def fake_urlopen(req, timeout=2):
        posts.append(json.loads(req.data))
        return contextlib.nullcontext(types.SimpleNamespace(__enter__=lambda s: None))
    import urllib.request
    monkeypatch.setenv("REUSE_CONSOLE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    s = cli._ConsoleSync("a.wav")
    s.announce()
    assert s.online and posts[0]["stage"] == "submitted"
    assert f"/?job={s.id}" in capsys.readouterr().err
    assert s.send("running", progress=0.5) is False  # throttled inside 0.8s
    s._last_post = 0.0
    assert s.send("running", progress=0.5) is True
    assert posts[-1]["progress"] == 0.5


def test_console_sync_is_skipped_in_tests_and_can_be_disabled(monkeypatch):
    monkeypatch.delenv("REUSE_CONSOLE_URL", raising=False)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/x.py::test_x")
    s = cli._ConsoleSync("a.wav")
    assert s.online is False and s.send("done") is False
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("REUSE_CONSOLE_SYNC", "0")
    s = cli._ConsoleSync("a.wav")
    assert s.online is False and s.send("done") is False


def test_single_file_json_error_emits_json(tmp_path, capsys):
    missing = tmp_path / "nope.wav"
    rc = cli.main(["enhance", str(missing), str(tmp_path / "out.flac"), "--json"])
    assert rc == 2
    data = json.loads(capsys.readouterr().out)
    assert "not found" in data["error"]


def test_status_unknown_stage_exits_1(monkeypatch):
    monkeypatch.setattr(cli, "_console_job", lambda b, j: ({"stage": "unknown"}, 0))
    assert cli.main(["status", "nope"]) == 1

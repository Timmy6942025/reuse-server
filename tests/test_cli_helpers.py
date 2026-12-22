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

    def fake_run_batch(files, out_dir, cfg, args, names=None):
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


def test_skip_existing_returns_without_running_modal(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")

    monkeypatch.setattr(cli, "_run_batch",
                        lambda *a: pytest.fail("_run_batch must not run when all outputs exist"))
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"]) == 0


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

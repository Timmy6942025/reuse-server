"""Tests for `reuse watch` and `reuse quick-action` (temp dirs and fakes, no GPU)."""
from __future__ import annotations

import argparse
import plistlib
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _watch_args(**kw):
    base = dict(folder="", out_dir=None, once=True, interval=0.01, settle=0.0,
                preset=None, sr=None, window=None, hop=None, amp="bf16", gpu="L40S",
                mono=False, no_silence_skip=False, out_ext=None, parallel=None,
                progress=False, deployed=False)
    base.update(kw)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------- watch scan/state
def test_watch_scan_filters_partials_non_media_and_existing_outputs(tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    out = folder / "enhanced"
    out.mkdir()
    wav = _touch(folder / "a.wav")
    video = _touch(folder / "b.mp4")
    _touch(folder / "c.part")
    _touch(folder / "d.wav.tmp")
    _touch(folder / "e.wav.crdownload")
    _touch(folder / "f.wav.partial")
    _touch(folder / "notes.txt")
    _touch(folder / ".hidden.wav")
    _touch(folder / "empty.wav", b"")
    _touch(folder / "old.enhanced.flac")
    (folder / "sub").mkdir()
    _touch(folder / "sub" / "nested.wav")
    _touch(folder / "done.wav")
    _touch(out / "done.enhanced.flac", b"out")

    scan = cli._watch_scan(folder, out, "flac")

    assert set(scan) == {wav, video}
    assert scan[wav] == (wav.stat().st_size, wav.stat().st_mtime_ns)


def test_watch_scan_skips_outputs_matching_the_selected_extension(tmp_path):
    folder = tmp_path / "drop"
    out = tmp_path / "out"
    _touch(folder / "a.wav")
    _touch(out / "a.enhanced.mp3", b"done")

    assert cli._watch_scan(folder, out, "mp3") == {}
    assert list(cli._watch_scan(folder, out, "flac")) == [folder / "a.wav"]


def test_watch_stable_requires_an_unchanged_size_for_the_settle_window():
    p = Path("/drop/a.wav")
    pending: dict = {}
    assert cli._watch_stable({p: (10, 1)}, pending, now=0.0, settle=1.0) == []
    assert cli._watch_stable({p: (10, 1)}, pending, now=0.5, settle=1.0) == []
    assert cli._watch_stable({p: (10, 1)}, pending, now=1.0, settle=1.0) == [p]
    assert pending == {}


def test_watch_stable_resets_when_the_file_grows_or_vanishes():
    p = Path("/drop/a.wav")
    pending: dict = {}
    assert cli._watch_stable({p: (10, 1)}, pending, now=0.0, settle=1.0) == []
    assert cli._watch_stable({p: (20, 1)}, pending, now=0.5, settle=1.0) == []
    assert cli._watch_stable({p: (20, 1)}, pending, now=1.0, settle=1.0) == []
    assert cli._watch_stable({p: (20, 1)}, pending, now=1.5, settle=1.0) == [p]
    assert cli._watch_stable({p: (20, 1)}, pending, now=0.0, settle=1.0) == []
    assert cli._watch_stable({}, pending, now=0.5, settle=1.0) == []
    assert pending == {}


# ---------------------------------------------------------------- watch --once
def test_watch_once_forwards_flags_and_defaults_to_folder_enhanced(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")
    _touch(folder / "b.mp3")
    _touch(folder / "skip.part")
    seen = []

    def fake_enhance(ns):
        seen.append(ns)
        return 0

    monkeypatch.setattr(cli, "cmd_enhance", fake_enhance)
    rc = cli.main(["watch", str(folder), "--once", "--settle", "0", "--deployed",
                   "--parallel", "2", "--out-ext", "mp3", "--gpu", "H100",
                   "--amp", "none", "--preset", "fast", "--mono", "--progress"])

    assert rc == 0
    assert len(seen) == 1
    ns = seen[0]
    assert ns.input == [str(folder / "a.wav"), str(folder / "b.mp3")]
    assert ns.out_dir == str(folder / "enhanced")
    assert ns.skip_existing is True
    assert ns.deployed is True
    assert ns.parallel == 2
    assert ns.out_ext == "mp3"
    assert ns.gpu == "H100"
    assert ns.amp == "none"
    assert ns.preset == "fast"
    assert ns.mono is True
    assert ns.progress is True
    err = capsys.readouterr().err
    assert "enhancing 2 file(s)" in err
    assert "wave done" in err


def test_watch_once_uses_custom_out_dir_and_skips_existing(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    out = tmp_path / "done"
    _touch(folder / "a.wav")
    _touch(folder / "b.wav")
    _touch(out / "a.enhanced.flac", b"already")
    seen = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: seen.append(ns.input) or 0)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "0", "--out-dir", str(out)])

    assert rc == 0
    assert seen == [[str(folder / "b.wav")]]


def test_watch_once_with_no_new_files_exits_cleanly(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    folder.mkdir()
    called = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: called.append(ns) or 0)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])

    assert rc == 0
    assert called == []
    assert "no new audio/video files" in capsys.readouterr().err


def test_watch_once_waits_for_a_changing_file_to_settle(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    target = _touch(folder / "growing.wav")
    called = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: called.append(ns) or 0)

    def grow(_seconds):
        target.write_bytes(b"x" * 10)  # the file is still being written during the settle wait

    monkeypatch.setattr(cli.time, "sleep", grow)
    rc = cli.main(["watch", str(folder), "--once", "--settle", "0.05"])

    assert rc == 0
    assert called == []
    assert "no new audio/video files" in capsys.readouterr().err

    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])
    assert rc == 0
    assert len(called) == 1


def test_watch_once_uses_the_existing_batch_path(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    a = _touch(folder / "a.wav")
    b = _touch(folder / "b.flac")
    calls = []

    def fake_run_batch(files, out_dir, cfg, args, names=None, *, skipped=0):
        calls.append({"files": list(files), "out_dir": out_dir, "cfg": cfg,
                      "args": args, "names": names, "skipped": skipped})
        return 0

    monkeypatch.setattr(cli, "_require_engine", lambda: True)
    monkeypatch.setattr(cli, "_require_modal", lambda: True)
    monkeypatch.setattr(cli, "_run_batch", fake_run_batch)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])

    assert rc == 0
    assert len(calls) == 1  # one wave = one batch call = one container per wave
    call = calls[0]
    assert call["files"] == [a, b]
    assert call["out_dir"] == folder / "enhanced"
    assert call["names"] == {a: "a.enhanced.flac", b: "b.enhanced.flac"}
    assert call["args"].skip_existing is True
    assert call["args"].out_ext == "flac"
    assert (folder / "enhanced").is_dir()


def test_watch_once_propagates_a_failed_wave(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "bad.wav")
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: 1)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "wave failed (exit 1)" in err
    assert "Traceback" not in err


def test_watch_rejects_a_missing_folder_and_out_dir_equal_to_the_folder(tmp_path, capsys):
    rc = cli.main(["watch", str(tmp_path / "nope"), "--once"])
    assert rc == 2
    assert "not a folder" in capsys.readouterr().err

    folder = tmp_path / "drop"
    folder.mkdir()
    rc = cli.main(["watch", str(folder), "--once", "--out-dir", str(folder)])
    assert rc == 2
    assert "different folder" in capsys.readouterr().err


def test_watch_interval_must_be_positive():
    assert cli._pos_secs("0.5") == 0.5
    with pytest.raises(Exception):
        cli._pos_secs("0")
    with pytest.raises(Exception):
        cli._pos_secs("-1")


def test_watch_once_with_no_files_does_not_wait_for_settle(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    folder.mkdir()

    def fail_sleep(_seconds):
        raise AssertionError("--once slept with nothing to settle")

    monkeypatch.setattr(cli.time, "sleep", fail_sleep)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "30"])

    assert rc == 0
    assert "no new audio/video files" in capsys.readouterr().err


def test_watch_once_stops_cleanly_on_ctrl_c_during_the_wave(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")

    def cancel(_ns):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_enhance", cancel)

    try:
        rc = cli.main(["watch", str(folder), "--once", "--settle", "0"])
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped --once")

    assert rc == 130
    err = capsys.readouterr().err
    assert "stopped watching" in err
    assert "Traceback" not in err


def test_watch_once_stops_cleanly_on_ctrl_c_during_the_settle_wait(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", interrupt)

    try:
        rc = cli.main(["watch", str(folder), "--once", "--settle", "5"])
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped the settle wait")

    assert rc == 130
    err = capsys.readouterr().err
    assert "stopped watching" in err
    assert "Traceback" not in err


def test_watch_accepts_a_hop_over_30_when_a_preset_pins_the_window(tmp_path, monkeypatch):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")
    seen = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: seen.append(ns) or 0)

    rc = cli.main(["watch", str(folder), "--once", "--settle", "0",
                   "--preset", "quality", "--hop", "35"])

    assert rc == 0
    assert len(seen) == 1
    assert seen[0].preset == "quality"
    assert seen[0].hop == 35


def test_watch_rejects_an_out_dir_that_is_not_a_folder(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    folder.mkdir()
    out_file = _touch(tmp_path / "not-a-folder")
    called = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: called.append(ns) or 0)

    rc = cli.main(["watch", str(folder), "--once", "--out-dir", str(out_file)])

    assert rc == 2
    assert "not a folder" in capsys.readouterr().err
    assert called == []

    def stop(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", stop)
    rc = cli.main(["watch", str(folder), "--out-dir", str(out_file)])
    assert rc == 2
    assert "not a folder" in capsys.readouterr().err


def test_watch_rejects_an_unreadable_folder(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    folder.mkdir()
    orig_iterdir = Path.iterdir

    def deny(self):
        if self == folder:
            raise PermissionError(13, "Permission denied", str(folder))
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", deny)

    rc = cli.main(["watch", str(folder), "--once"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "cannot read folder" in err
    assert "Traceback" not in err


def test_watch_loop_warns_once_when_the_watched_folder_vanishes(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")
    moved = tmp_path / "moved"
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: 0)
    sleeps = []

    def fake_sleep(_seconds):
        sleeps.append(_seconds)
        if len(sleeps) == 1:
            folder.rename(moved)
        elif len(sleeps) >= 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)

    try:
        rc = cli.main(["watch", str(folder), "--interval", "0.01", "--settle", "0"])
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped the watch loop")

    assert rc == 130
    err = capsys.readouterr().err
    assert err.count("missing or unreadable") == 1


# ---------------------------------------------------------------- watch loop
def test_watch_loop_picks_up_new_files_across_polls_and_stops_on_ctrl_c(
        tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")
    waves = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: waves.append(ns.input) or 0)
    sleeps = []

    def fake_sleep(_seconds):
        sleeps.append(_seconds)
        if len(sleeps) == 1:
            _touch(folder / "b.wav")  # dropped after the first poll
        elif len(sleeps) >= 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)

    rc = cli.main(["watch", str(folder), "--interval", "0.01", "--settle", "0"])

    assert rc == 130
    assert waves == [[str(folder / "a.wav")], [str(folder / "b.wav")]]
    err = capsys.readouterr().err
    assert "stopped watching" in err
    assert "Traceback" not in err


def test_watch_loop_does_not_retry_an_unchanged_failed_file(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    target = _touch(folder / "bad.wav")
    calls = []
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: calls.append(list(ns.input)) or 1)
    sleeps = []

    def fake_sleep(_seconds):
        sleeps.append(_seconds)
        if len(sleeps) == 2:
            target.write_bytes(b"fixed")  # a new copy may be retried
        elif len(sleeps) >= 5:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)

    rc = cli.main(["watch", str(folder), "--interval", "0.01", "--settle", "0"])

    assert rc == 130
    assert calls == [[str(target)], [str(target)]]


def test_watch_stops_when_the_wave_is_cancelled(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "drop"
    _touch(folder / "a.wav")
    monkeypatch.setattr(cli, "cmd_enhance", lambda ns: 130)
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)

    rc = cli.main(["watch", str(folder), "--interval", "0.01", "--settle", "0"])

    assert rc == 130
    assert "cancelled" in capsys.readouterr().err


# ---------------------------------------------------------------- quick action
def test_quick_action_plists_define_a_finder_service():
    info = cli._quick_action_info_plist()
    service = info["NSServices"][0]
    assert service["NSMenuItem"]["default"] == "Enhance Audio with reuse"
    assert service["NSMessage"] == "runWorkflowAsService"
    assert service["NSRequiredContext"]["NSApplicationIdentifier"] == "com.apple.finder"
    assert service["NSSendFileTypes"] == ["public.audio", "public.movie"]

    script = cli._quick_action_script("/usr/local/bin/reuse")
    workflow = cli._quick_action_workflow(script)
    action = workflow["actions"][0]["action"]
    assert action["BundleIdentifier"] == "com.apple.RunShellScript"
    assert action["ActionName"] == "Run Shell Script"
    assert action["ActionParameters"]["inputMethod"] == 1
    assert action["ActionParameters"]["shell"] == "/bin/bash"
    assert action["ActionParameters"]["COMMAND_STRING"] == script
    meta = workflow["workflowMetaData"]
    assert meta["serviceApplicationBundleID"] == "com.apple.finder"
    assert meta["serviceApplicationPath"] == "/System/Library/CoreServices/Finder.app"
    assert meta["workflowTypeIdentifier"] == "com.apple.Automator.servicesMenu"
    assert meta["serviceInputTypeIdentifier"] == "com.apple.Automator.fileSystemObject"


def test_quick_action_script_calls_reuse_enhance_and_skips_existing():
    script = cli._quick_action_script("/opt/bin/reuse")
    assert script.startswith("#!/bin/bash\n")
    assert "/opt/bin/reuse enhance" in script
    assert 'enhance "$@"' in script
    assert '.enhanced.$out_ext' in script
    assert "already exists" in script
    assert "mp4|MP4|mov|MOV|mkv|MKV|webm|WEBM" in script


def test_quick_action_install_and_uninstall_round_trip(tmp_path):
    home = tmp_path / "home"
    bundle = cli._quick_action_install(home, "/usr/local/bin/reuse")
    assert bundle == home / "Library" / "Services" / "Enhance Audio with reuse.workflow"
    info = plistlib.loads((bundle / "Contents" / "Info.plist").read_bytes())
    workflow = plistlib.loads((bundle / "Contents" / "document.wflow").read_bytes())
    assert info["NSServices"][0]["NSMenuItem"]["default"] == "Enhance Audio with reuse"
    script = workflow["actions"][0]["action"]["ActionParameters"]["COMMAND_STRING"]
    assert "/usr/local/bin/reuse enhance" in script

    assert cli._quick_action_uninstall(home) is True
    assert not bundle.exists()
    assert cli._quick_action_uninstall(home) is False


def test_quick_action_install_overwrites_an_existing_bundle(tmp_path):
    home = tmp_path / "home"
    bundle = cli._quick_action_install(home, "/old/reuse")
    cli._quick_action_install(home, "/new/reuse")
    workflow = plistlib.loads((bundle / "Contents" / "document.wflow").read_bytes())
    script = workflow["actions"][0]["action"]["ActionParameters"]["COMMAND_STRING"]
    assert "/new/reuse enhance" in script
    assert "/old/reuse" not in script


def test_quick_action_command_prefers_the_installed_reuse(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: "/opt/homebrew/bin/reuse" if name == "reuse" else None)
    assert cli._quick_action_command() == "/opt/homebrew/bin/reuse"

    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    cmd = cli._quick_action_command()
    assert str(Path(cli.__file__).resolve()) in cmd
    assert sys.executable in cmd


def test_quick_action_is_refused_on_non_macos(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "linux")
    called = []
    monkeypatch.setattr(cli, "_quick_action_install", lambda *a, **k: called.append(a))

    rc = cli.main(["quick-action", "install"])

    assert rc == 2
    assert called == []
    assert "macOS-only" in capsys.readouterr().err


def test_quick_action_cli_installs_into_home_and_uninstalls(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_quick_action_home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: "/usr/local/bin/reuse" if name == "reuse" else None)

    rc = cli.main(["quick-action", "install"])

    assert rc == 0
    bundle = tmp_path / "Library" / "Services" / "Enhance Audio with reuse.workflow"
    assert (bundle / "Contents" / "Info.plist").is_file()
    assert (bundle / "Contents" / "document.wflow").is_file()
    out = capsys.readouterr().out
    assert "installed Finder Quick Action 'Enhance Audio with reuse'" in out
    assert "/usr/local/bin/reuse enhance" in out
    assert "Quick Actions" in out

    rc = cli.main(["quick-action", "uninstall"])
    assert rc == 0
    assert not bundle.exists()
    assert "removed Finder Quick Action" in capsys.readouterr().out

    rc = cli.main(["quick-action", "uninstall"])
    assert rc == 0
    assert "not installed" in capsys.readouterr().out


def test_quick_action_reports_an_install_error_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_quick_action_home", lambda: tmp_path)

    def boom(*_a, **_k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cli, "_quick_action_install", boom)

    rc = cli.main(["quick-action", "install"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_quick_action_refuses_to_install_over_a_file_at_the_bundle_path(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_quick_action_home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: "/usr/local/bin/reuse" if name == "reuse" else None)
    _touch(cli._quick_action_dir(tmp_path), b"stray")

    rc = cli.main(["quick-action", "install"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_quick_action_uninstall_removes_a_stray_file_at_the_bundle_path(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "_quick_action_home", lambda: tmp_path)
    bundle = cli._quick_action_dir(tmp_path)
    _touch(bundle, b"stray")

    rc = cli.main(["quick-action", "uninstall"])

    assert rc == 0
    assert not bundle.exists()
    assert "removed Finder Quick Action" in capsys.readouterr().out


def test_quick_action_script_enhances_selected_files_and_skips_existing(tmp_path):
    bash = shutil.which("bash")
    if sys.platform == "win32" or not bash:
        pytest.skip("bash not available")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_reuse = bin_dir / "reuse"
    log = tmp_path / "calls.log"
    fake_reuse.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> "{log}"\n'
        'if [ "$1" = "enhance" ]; then : > "$3"; fi\n')
    fake_reuse.chmod(fake_reuse.stat().st_mode | stat.S_IXUSR)
    script = tmp_path / "action.sh"
    script.write_text(cli._quick_action_script(str(fake_reuse)))

    syntax = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    audio = _touch(tmp_path / "voice memo.wav")
    video = _touch(tmp_path / "clip.mov")
    missing = tmp_path / "missing.wav"
    r = subprocess.run([bash, str(script), str(audio), str(video), str(missing)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "voice memo.enhanced.flac").is_file()
    assert (tmp_path / "clip.enhanced.mp4").is_file()
    assert log.read_text().splitlines() == [
        f"enhance {audio} {tmp_path / 'voice memo.enhanced.flac'}",
        f"enhance {video} {tmp_path / 'clip.enhanced.mp4'}",
    ]

    r = subprocess.run([bash, str(script), str(audio)], capture_output=True, text=True)
    assert r.returncode == 0
    assert "already exists" in r.stdout
    assert len(log.read_text().splitlines()) == 2


def test_quick_action_script_handles_hostile_filenames_and_mixed_case_video(tmp_path):
    if sys.platform == "win32":
        pytest.skip("Windows forbids quotes/newlines in filenames; Finder Quick Action is macOS-only")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not installed")
    log = tmp_path / "args.log"
    fake_reuse = tmp_path / "reuse"
    fake_reuse.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$@" >> "{log}"\n'
        'if [ "$1" = "enhance" ]; then : > "$3"; fi\n')
    fake_reuse.chmod(fake_reuse.stat().st_mode | stat.S_IXUSR)
    script = tmp_path / "action.sh"
    script.write_text(cli._quick_action_script(str(fake_reuse)))
    names = ["a b.wav", "it's \"quoted\".wav", "a$b `tick` (1).wav", "日本語 ☕.wav",
             "clip.Mp4", "done.enhanced.flac", "line\nbreak.wav"]
    paths = []
    for name in names:
        p = tmp_path / name
        p.write_bytes(b"x")
        paths.append(p)
    nested = tmp_path / "dir\nwith newline"
    nested.mkdir()
    nested_file = nested / "in there.wav"
    nested_file.write_bytes(b"x")
    paths.append(nested_file)

    r = subprocess.run([bash, str(script), *map(str, paths)], capture_output=True, text=True)

    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a b.enhanced.flac").is_file()
    assert (tmp_path / "it's \"quoted\".enhanced.flac").is_file()
    assert (tmp_path / "a$b `tick` (1).enhanced.flac").is_file()
    assert (tmp_path / "日本語 ☕.enhanced.flac").is_file()
    assert (tmp_path / "clip.enhanced.mp4").is_file()
    assert (tmp_path / "line\nbreak.enhanced.flac").is_file()
    assert (nested / "in there.enhanced.flac").is_file()
    assert not (tmp_path / "done.enhanced.enhanced.flac").exists()
    assert "skipping done.enhanced.flac (already enhanced)" in r.stdout


def test_quick_action_script_keeps_the_picture_for_other_video_containers(tmp_path):
    bash = shutil.which("bash")
    if sys.platform == "win32" or not bash:
        pytest.skip("bash not available")
    log = tmp_path / "args.log"
    fake_reuse = tmp_path / "reuse"
    fake_reuse.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$@" >> "{log}"\n'
        'if [ "$1" = "enhance" ]; then : > "$3"; fi\n')
    fake_reuse.chmod(fake_reuse.stat().st_mode | stat.S_IXUSR)
    script = tmp_path / "action.sh"
    script.write_text(cli._quick_action_script(str(fake_reuse)))
    paths = []
    for name in ["phone.m4v", "capture.AVI", "band.mkv"]:
        p = tmp_path / name
        p.write_bytes(b"x")
        paths.append(p)

    r = subprocess.run([bash, str(script), *map(str, paths)], capture_output=True, text=True)

    assert r.returncode == 0, r.stderr
    assert (tmp_path / "phone.enhanced.mp4").is_file()
    assert (tmp_path / "capture.enhanced.mp4").is_file()
    assert (tmp_path / "band.enhanced.mp4").is_file()


def test_quick_action_script_skips_already_enhanced_names_in_any_case(tmp_path):
    bash = shutil.which("bash")
    if sys.platform == "win32" or not bash:
        pytest.skip("bash not available")
    log = tmp_path / "args.log"
    fake_reuse = tmp_path / "reuse"
    fake_reuse.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$@" >> "{log}"\n'
        'if [ "$1" = "enhance" ]; then : > "$3"; fi\n')
    fake_reuse.chmod(fake_reuse.stat().st_mode | stat.S_IXUSR)
    script = tmp_path / "action.sh"
    script.write_text(cli._quick_action_script(str(fake_reuse)))
    paths = []
    for name in ["DONE.ENHANCED.FLAC", "OLD.Enhanced-1.WAV"]:
        p = tmp_path / name
        p.write_bytes(b"x")
        paths.append(p)

    r = subprocess.run([bash, str(script), *map(str, paths)], capture_output=True, text=True)

    assert r.returncode == 0, r.stderr
    assert not log.exists()
    assert r.stdout.lower().count("already enhanced") == 2


def test_watch_scan_includes_m4v_and_avi_but_not_typescript(tmp_path):
    folder = tmp_path / "drop"
    out = tmp_path / "out"
    _touch(folder / "a.m4v")
    _touch(folder / "b.avi")
    _touch(folder / "code.ts")
    _touch(folder / "notes.txt")

    assert set(cli._watch_scan(folder, out, "flac")) == {folder / "a.m4v", folder / "b.avi"}

"""youtube.py (and the web/youtube.py shim): cookies, retries, errors, playlist edges.

A fake yt-dlp script stands in for the real binary, so nothing here touches the
network. Each fake invocation appends its argv to a log and pops the next
canned resolve/download step from a small state file.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import youtube as yt  # noqa: E402  (web/ is on sys.path via conftest)

_FAKE_YTDLP = r'''
import json, os, sys, time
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


if "--version" in args:
    print(cfg.get("version", "2026.10.26"))
    sys.exit(0)
if "--dump-single-json" in args:
    step = next_step("resolve")
    if step.get("sleep"):
        time.sleep(step["sleep"])
    if step.get("error"):
        print("ERROR: " + step["error"], file=sys.stderr)
        sys.exit(1)
    print(json.dumps(step.get("info", cfg.get("info", {}))))
    sys.exit(0)
if opt("-o"):
    step = next_step("download")
    if step.get("sleep"):
        time.sleep(step["sleep"])
    if step.get("error"):
        print("ERROR: " + step["error"], file=sys.stderr)
        sys.exit(1)
    for pct in step.get("progress", cfg.get("progress", [12.5, 100.0])):
        print("[download] %5.1f%% of %d bytes at  1.23MiB/s ETA 00:01"
              % (pct, cfg.get("size", 4096)), flush=True)
    if step.get("error_after_progress"):
        print("ERROR: " + step["error_after_progress"], file=sys.stderr)
        sys.exit(1)
    ext = "mp4" if "--merge-output-format" in args else "m4a"
    out = opt("-o").replace("%(id)s", "dQw4w9WgXcQ").replace("%(ext)s", ext)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    if cfg.get("wav"):
        import wave
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 3200)
    else:
        p.write_bytes(cfg.get("download_bytes", "RIFFfake").encode() * 8)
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
        {"id": "ccccccccccc", "title": "Part 3"},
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
    monkeypatch.setattr(yt, "blood_command", lambda: None)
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


def test_cookies_args_empty_when_unset(monkeypatch):
    monkeypatch.delenv(yt.COOKIES_ENV, raising=False)
    monkeypatch.delenv(yt.COOKIES_FROM_BROWSER_ENV, raising=False)
    assert yt.cookies_args() == []


def test_cookies_file_wins_over_browser(tmp_path, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    monkeypatch.setenv(yt.COOKIES_FROM_BROWSER_ENV, "chrome")
    assert yt.cookies_args() == ["--cookies", str(cookies)]


def test_cookies_file_is_passed_to_resolve_and_download(fake_ytdlp, tmp_path, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tSECRET\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    monkeypatch.setenv(yt.COOKIES_FROM_BROWSER_ENV, "chrome")  # the file wins
    yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    calls = fake_ytdlp.calls()
    assert len(calls) == 2
    for args in calls:
        assert args[args.index("--cookies") + 1] == str(cookies)
        assert "--cookies-from-browser" not in args
    assert "SECRET" not in json.dumps(calls)


def test_cookies_from_browser_is_passed_to_resolve_and_download(fake_ytdlp, tmp_path,
                                                                monkeypatch):
    monkeypatch.setenv(yt.COOKIES_FROM_BROWSER_ENV, "firefox")
    yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    calls = fake_ytdlp.calls()
    assert len(calls) == 2
    for args in calls:
        assert args[args.index("--cookies-from-browser") + 1] == "firefox"
        assert "--cookies" not in args


def test_missing_cookies_file_raises_a_clear_error(fake_ytdlp, tmp_path, monkeypatch):
    missing = tmp_path / "nope.txt"
    monkeypatch.setenv(yt.COOKIES_ENV, str(missing))
    for call in (lambda: yt.resolve("https://youtu.be/dQw4w9WgXcQ"),
                 lambda: yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")):
        with pytest.raises(yt.YouTubeError) as e:
            call()
        assert e.value.kind == "error"
        assert "REUSE_YT_COOKIES" in str(e.value)
        assert str(missing) in str(e.value)
        assert "missing" in str(e.value).lower()
    assert fake_ytdlp.calls() == []


def test_cookies_path_that_is_not_a_file_raises(fake_ytdlp, tmp_path, monkeypatch):
    monkeypatch.setenv(yt.COOKIES_ENV, str(tmp_path))
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert e.value.kind == "error" and "not a file" in str(e.value)


def test_unreadable_cookies_file_raises(fake_ytdlp, tmp_path, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    real_open = Path.open

    def deny(self, *a, **k):
        if self == cookies:
            raise PermissionError("denied")
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", deny)
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert e.value.kind == "error" and "readable" in str(e.value)


def test_cookie_contents_never_appear_in_errors(fake_ytdlp, tmp_path, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n"
                       ".youtube.com\tTRUE\t/\tTRUE\t0\tSID\tSECRET_COOKIE_VALUE\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert "SECRET_COOKIE_VALUE" not in str(e.value)
    assert "SECRET_COOKIE_VALUE" not in json.dumps(fake_ytdlp.calls())


def test_resolve_keeps_flat_playlist_flags_and_url_last_with_cookies(fake_ytdlp, tmp_path,
                                                                     monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv(yt.COOKIES_ENV, str(cookies))
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    yt.resolve("https://www.youtube.com/playlist?list=PL123")
    args = fake_ytdlp.calls()[0]
    assert "--flat-playlist" in args and "--dump-single-json" in args
    assert "--skip-download" in args
    assert args[-1] == "https://www.youtube.com/playlist?list=PL123"
    assert args[args.index("--cookies") + 1] == str(cookies)


@pytest.mark.parametrize("error", [
    "Sign in to confirm you're not a bot",
    "HTTP Error 429: Too Many Requests",
    "HTTP Error 503: Service Unavailable",
    "Connection reset by peer",
    "Unable to download webpage: <urlopen error [Errno 8] nodename nor servname provided>",
])
def test_resolve_retries_once_on_transient_failure(fake_ytdlp, error):
    fake_ytdlp.configure(resolve=[{"error": error}, {"info": _VIDEO_INFO}])
    started = time.monotonic()
    view = yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    elapsed = time.monotonic() - started
    assert view["id"] == "dQw4w9WgXcQ"
    assert len(fake_ytdlp.calls()) == 2
    assert elapsed >= 0.04  # the backoff ran between attempts


def test_resolve_gives_up_after_one_retry(fake_ytdlp):
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert len(fake_ytdlp.calls()) == 2
    assert "prove it is human" in str(e.value)
    assert "REUSE_YT_COOKIES" in str(e.value)
    assert "REUSE_YT_COOKIES_FROM_BROWSER" in str(e.value)


@pytest.mark.parametrize("error,want", [
    ("Private video. Sign in if you've been granted access", "private"),
    ("This video is age-restricted", "age-restricted"),
    ("Members-only content", "members-only"),
    ("The uploader has not made this video available in your country", "region-locked"),
    ("The playlist does not exist.", "does not exist"),
    ("Video unavailable", "unavailable"),
    ("Unable to download webpage: HTTP Error 403: Forbidden", "403"),
])
def test_resolve_does_not_retry_non_transient_errors(fake_ytdlp, error, want):
    fake_ytdlp.configure(resolve=[{"error": error}, {"info": _VIDEO_INFO}])
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert len(fake_ytdlp.calls()) == 1
    assert want in str(e.value)


def test_resolve_timeout_is_bounded_and_retried_once(fake_ytdlp):
    fake_ytdlp.configure(resolve=[{"sleep": 5, "info": _VIDEO_INFO}])
    started = time.monotonic()
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ", timeout=1.2)
    elapsed = time.monotonic() - started
    assert e.value.kind == "timeout"
    assert len(fake_ytdlp.calls()) == 2
    assert elapsed < 2.0


@pytest.mark.parametrize("error", [
    "Sign in to confirm you're not a bot",
    "HTTP Error 429: Too Many Requests",
    "HTTP Error 502: Bad Gateway",
    "Connection reset by peer",
])
def test_download_retries_once_on_transient_start_failure(fake_ytdlp, tmp_path, error):
    fake_ytdlp.configure(download=[{"error": error}, {"progress": [50.0, 100.0]}])
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert path.is_file()
    assert len(fake_ytdlp.calls()) == 2


def test_download_gives_up_after_one_retry(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(download=[{"error": "HTTP Error 429: Too Many Requests"}])
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert len(fake_ytdlp.calls()) == 2
    assert "rate-limiting" in str(e.value)


def test_download_does_not_retry_private(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(download=[
        {"error": "Private video. Sign in if you've been granted access"},
        {"progress": [50.0, 100.0]},
    ])
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert len(fake_ytdlp.calls()) == 1
    assert "private" in str(e.value).lower()


def test_download_does_not_retry_after_progress_started(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(download=[
        {"progress": [10.0], "error_after_progress": "HTTP Error 503: Service Unavailable"},
        {"progress": [50.0, 100.0]},
    ])
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert len(fake_ytdlp.calls()) == 1
    assert "503" in str(e.value)


def test_download_retries_once_on_media_403(fake_ytdlp, tmp_path):
    """YouTube throttles the signed media URL with a 403 that a fresh attempt clears."""
    fake_ytdlp.configure(download=[
        {"error": "unable to download video data: HTTP Error 403: Forbidden"},
        {"progress": [50.0, 100.0]},
    ])
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert path.is_file()
    assert len(fake_ytdlp.calls()) == 2


def test_download_recovers_media_403_after_progress(fake_ytdlp, tmp_path):
    """A big file can outlive YouTube's signed URL: 403 after progress is recovered."""
    fake_ytdlp.configure(download=[
        {"progress": [10.0, 60.0], "error_after_progress":
         "unable to download video data: HTTP Error 403: Forbidden"},
        {"progress": [60.0, 100.0]},
    ])
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert path.is_file()


def test_ytdlp_download_uses_an_isolated_cache_and_resumable_flags(fake_ytdlp, tmp_path):
    """Stale cached player signatures and non-resumable retries cause 403 on big files."""
    yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    cmd = fake_ytdlp.calls()[0]
    assert "--continue" in cmd
    assert "--cache-dir" in cmd
    assert cmd[cmd.index("--retries") + 1] == "5"
    assert cmd[cmd.index("--fragment-retries") + 1] == "10"


def test_download_does_not_retry_webpage_403(fake_ytdlp, tmp_path):
    """A 403 fetching the watch page itself is a refusal, not a throttled stream."""
    fake_ytdlp.configure(download=[
        {"error": "Unable to download webpage: HTTP Error 403: Forbidden"},
        {"progress": [50.0, 100.0]},
    ])
    with pytest.raises(yt.YouTubeError):
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio")
    assert len(fake_ytdlp.calls()) == 1


def test_failure_messages_mention_cookie_env_vars():
    age = yt.failure_message("ERROR: [youtube] x: This video is age-restricted")
    assert "age-restricted" in age
    assert "REUSE_YT_COOKIES" in age and "REUSE_YT_COOKIES_FROM_BROWSER" in age
    bot = yt.failure_message("ERROR: [youtube] x: Sign in to confirm you're not a bot")
    assert "prove it is human" in bot
    assert "REUSE_YT_COOKIES" in bot and "REUSE_YT_COOKIES_FROM_BROWSER" in bot


@pytest.mark.parametrize("raw,want", [
    ("ERROR: [youtube] x: Private video. Sign in if you've been granted access",
     "This video is private"),
    ("ERROR: [youtube] x: Video unavailable", "This video is unavailable"),
    ("ERROR: [youtube] x: The uploader has not made this video available in your country",
     "region-locked"),
    ("ERROR: [youtube] x: Members-only content", "This video is members-only."),
    ("ERROR: [youtube] x: The playlist does not exist.", "does not exist"),
    ("ERROR: [youtube] x: HTTP Error 429: Too Many Requests", "rate-limiting"),
])
def test_existing_failure_sentences_are_kept(raw, want):
    assert want in yt.failure_message(raw)


def test_playlist_skips_missing_and_unavailable_entries():
    info = {
        "_type": "playlist", "id": "PL1", "title": "Mixed",
        "entries": [
            None,
            {"title": "no id"},
            {"id": "aaaaaaaaaaa", "title": "Part 1", "duration": 60.0},
            {"id": "bbbbbbbbbbb", "title": "[Private video]"},
            {"id": "ccccccccccc", "title": "[Deleted video]"},
            {"id": "ddddddddddd", "title": "Part 2"},
        ],
    }
    view = yt.summarize(info)
    assert view["kind"] == "playlist"
    assert [e["title"] for e in view["entries"]] == ["Part 1", "Part 2"]
    assert view["count"] == 2


def test_playlist_with_all_unavailable_entries_raises_clear_error(fake_ytdlp):
    info = {
        "_type": "playlist", "id": "PL1", "title": "Gone",
        "entries": [None, {"title": "no id"}, {"id": "bbbbbbbbbbb", "title": "[Private video]"}],
    }
    with pytest.raises(yt.YouTubeError) as e:
        yt.summarize(info)
    assert e.value.kind == "error" and "no playable" in str(e.value).lower()
    fake_ytdlp.configure(info=info)
    with pytest.raises(yt.YouTubeError) as e2:
        yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert e2.value.kind == "error" and "no playable" in str(e2.value).lower()


def test_playlist_with_no_entries_raises_clear_error():
    with pytest.raises(yt.YouTubeError) as e:
        yt.summarize({"_type": "playlist", "id": "PL1", "title": "Empty", "entries": []})
    assert e.value.kind == "error" and "no playable" in str(e.value).lower()


def test_adapter_lives_at_repo_root_and_web_shim_shares_it():
    root = Path(__file__).resolve().parent.parent
    assert Path(yt.__file__).resolve() == root / "youtube.py"
    code = ("import sys; sys.path.insert(0, 'web'); import youtube; "
            "print(youtube.__file__)")
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()).resolve() == root / "youtube.py"


@pytest.mark.parametrize("url", ["http://[::1", "http://[bad", "https://["])
def test_normalize_rejects_malformed_ipv6_urls_as_youtube_errors(url):
    with pytest.raises(yt.YouTubeError) as e:
        yt.normalize(url)
    assert e.value.kind == "invalid"


def test_summarize_tolerates_bad_durations_and_thumbnail_widths():
    view = yt.summarize({"id": "x", "title": "t", "duration": "1:23",
                         "thumbnails": [{"url": "u", "width": "640"}]}, "u")
    assert view["duration"] == 0.0 and view["entries"][0]["duration"] == 0.0
    assert view["entries"][0]["thumbnail"] == "u"

    view = yt.summarize({"_type": "playlist", "entries": [
        {"id": "a", "duration": "bad"}, {"id": "b", "duration": float("nan")}]}, "u")
    assert [e["duration"] for e in view["entries"]] == [0.0, 0.0]
    assert "NaN" not in json.dumps(view)


def test_download_rejects_an_empty_output_file(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(download_bytes="")
    with pytest.raises(yt.YouTubeError, match="no media file"):
        yt.download("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "d")


def test_summarize_keeps_a_120_entry_playlist():
    entries = [{"id": f"vid{i:08d}", "title": f"Part {i}", "duration": 60.0 + i}
               for i in range(1, 121)]
    view = yt.summarize({"_type": "playlist", "id": "PL120", "title": "Long series",
                         "entries": entries}, "https://www.youtube.com/playlist?list=PL120")
    assert view["kind"] == "playlist"
    assert view["count"] == 120 and len(view["entries"]) == 120 and view["truncated"] is False
    assert view["entries"][0]["title"] == "Part 1" and view["entries"][-1]["title"] == "Part 120"
    assert view["entries"][-1]["url"] == "https://www.youtube.com/watch?v=vid00000120"
    assert sum(e["duration"] for e in view["entries"]) == pytest.approx(
        sum(60.0 + i for i in range(1, 121)))


def test_resolve_returns_all_120_playlist_entries(fake_ytdlp):
    info = {"_type": "playlist", "id": "PL120", "title": "Long series",
            "entries": [{"id": f"vid{i:08d}", "title": f"Part {i}", "duration": 60.0 + i}
                        for i in range(1, 121)]}
    fake_ytdlp.configure(info=info)
    view = yt.resolve("https://www.youtube.com/playlist?list=PL120")
    assert view["kind"] == "playlist" and view["count"] == 120
    assert len(view["entries"]) == 120 and view["truncated"] is False
    args = fake_ytdlp.calls()[0]
    assert "--flat-playlist" in args and args[-1] == "https://www.youtube.com/playlist?list=PL120"


def test_summarize_truncates_above_300_entries():
    entries = [{"id": f"v{i}", "title": f"Part {i}"} for i in range(301)]
    view = yt.summarize({"_type": "playlist", "id": "PL301", "title": "Huge", "entries": entries})
    assert view["count"] == 301 and len(view["entries"]) == 300 and view["truncated"] is True


_FAKE_BLOOD = r"""
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
cfg = json.loads(Path(os.environ["FAKE_BLOOD_CFG"]).read_text())
with open(os.environ["FAKE_BLOOD_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\n")
if "--list" in args:
    if cfg.get("list_exit"):
        print("blood-yt: playability UNPLAYABLE: This video is not available", file=sys.stderr)
        sys.exit(cfg["list_exit"])
    listing = cfg.get("listing")
    if listing is None:
        listing = {"ok": True, "kind": "playlist", "id": "PL1", "url": args[0],
                   "title": "Blood playlist", "duration": 0, "channel": "Some Church",
                   "thumbnail": "", "count": 2, "truncated": False,
                   "entries": [
                       {"id": "aaaaaaaaaaa", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                        "title": "Part 1", "duration": 60, "channel": "Some Church",
                        "thumbnail": "https://i.ytimg.com/vi/aaaaaaaaaaa/hq.jpg"},
                       {"id": "bbbbbbbbbbb", "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                        "title": "Part 2", "duration": 120, "channel": "Some Church",
                        "thumbnail": ""},
                   ]}
    print(json.dumps(listing))
    sys.exit(0)
out = Path(args[args.index("--out") + 1])
mode = args[args.index("--mode") + 1]
if cfg.get("summary") is not None:
    print(json.dumps(cfg["summary"]))
    sys.exit(cfg.get("exit", 0))
if cfg.get("exit"):
    print("blood-yt: playability UNPLAYABLE: This video is not available", file=sys.stderr)
    sys.exit(cfg["exit"])
ext = "mp4" if mode == "video" else "m4a"
p = out / ("clip [dQw4w9WgXcQ]." + ext)
p.write_bytes(b"BLOOD" + ext.encode())
print(json.dumps({"ok": True, "mode": mode, "out_dir": str(out),
                  "downloaded": [{"id": "dQw4w9WgXcQ", "title": "Clip", "path": str(p),
                                  "kind": ext, "bytes": p.stat().st_size, "duration_s": 2.0}],
                  "failed": []}))
"""


@pytest.fixture
def fake_blood(tmp_path, monkeypatch, fake_ytdlp):
    """A stand-in blood-yt: --list prints a listing, download writes a file and a summary."""
    script = tmp_path / "blood-yt-fake.py"
    script.write_text(_FAKE_BLOOD)
    cfg = tmp_path / "blood.json"
    log = tmp_path / "blood.log"
    cfg.write_text("{}")
    log.write_text("")
    monkeypatch.setenv("FAKE_BLOOD_CFG", str(cfg))
    monkeypatch.setenv("FAKE_BLOOD_LOG", str(log))
    monkeypatch.setattr(yt, "blood_command", lambda: [sys.executable, str(script)])

    class Fake:
        def configure(self, **kw):
            cfg.write_text(json.dumps(kw))

        def calls(self):
            return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    return Fake()


def test_resolve_falls_back_to_blood_on_bot_check(fake_ytdlp, fake_blood):
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    view = yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert view["kind"] == "playlist" and view["count"] == 2
    assert [e["title"] for e in view["entries"]] == ["Part 1", "Part 2"]
    assert view["entries"][0]["thumbnail"] == "https://i.ytimg.com/vi/aaaaaaaaaaa/hq.jpg"
    assert view["url"] == "https://www.youtube.com/playlist?list=PL1"
    assert len(fake_ytdlp.calls()) == 2  # yt-dlp tried, retried once, then blood-yt
    blood = fake_blood.calls()
    assert len(blood) == 1
    assert blood[0][0] == "https://www.youtube.com/playlist?list=PL1"
    assert "--list" in blood[0] and "--json" in blood[0]
    assert "--cookies" not in blood[0] and "--cookies-from-browser" not in blood[0]


def test_resolve_falls_back_to_blood_when_ytdlp_is_missing(fake_ytdlp, fake_blood, monkeypatch):
    def missing():
        raise yt.YouTubeError("yt-dlp is not installed - pip install yt-dlp", "missing")

    monkeypatch.setattr(yt, "command", missing)
    view = yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert view["kind"] == "playlist" and view["count"] == 2
    assert fake_ytdlp.calls() == []


def test_download_falls_back_to_blood_on_bot_check(fake_ytdlp, fake_blood, tmp_path):
    fake_ytdlp.configure(download=[{"error": "Sign in to confirm you're not a bot"}])
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.name == "clip [dQw4w9WgXcQ].m4a" and path.read_bytes() == b"BLOODm4a"
    assert info == {"backend": "blood"}
    assert len(fake_ytdlp.calls()) == 2
    blood = fake_blood.calls()
    assert len(blood) == 1 and blood[0][0] == "https://youtu.be/dQw4w9WgXcQ"
    assert blood[0][blood[0].index("--mode") + 1] == "audio"
    assert "--json" in blood[0]


def test_download_falls_back_to_blood_when_ytdlp_is_missing(fake_ytdlp, fake_blood, tmp_path,
                                                              monkeypatch):
    def missing():
        raise yt.YouTubeError("yt-dlp is not installed - pip install yt-dlp", "missing")

    monkeypatch.setattr(yt, "command", missing)
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "video", info=info)
    assert path.suffix == ".mp4" and info == {"backend": "blood"}


def test_blood_listing_json_is_parsed(fake_ytdlp, fake_blood):
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    fake_blood.configure(listing={
        "ok": True, "kind": "video", "id": "dQw4w9WgXcQ",
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "title": "A single sermon",
        "duration": 212, "channel": "Some Church", "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hq.jpg",
        "count": 1, "truncated": False,
        "entries": [{"id": "dQw4w9WgXcQ", "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                     "title": "A single sermon", "duration": 212, "channel": "Some Church",
                     "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hq.jpg"}],
    })
    view = yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert view["kind"] == "video" and view["count"] == 1
    assert view["title"] == "A single sermon" and view["duration"] == 212.0
    assert view["channel"] == "Some Church"
    assert view["thumbnail"] == "https://i.ytimg.com/vi/dQw4w9WgXcQ/hq.jpg"
    assert view["entries"][0]["id"] == "dQw4w9WgXcQ"


def test_blood_listing_view_synthesizes_a_video_entry_and_truncates():
    view = yt._blood_listing_view({"ok": True, "kind": "video", "id": "abc", "title": "T",
                                   "duration": 5, "channel": "C", "entries": []}, "u")
    assert view["count"] == 1 and view["entries"][0]["id"] == "abc"
    entries = [{"id": f"v{i:010d}", "title": f"Part {i}", "duration": i} for i in range(301)]
    view = yt._blood_listing_view({"ok": True, "kind": "playlist", "id": "PL", "title": "Big",
                                   "entries": entries}, "u")
    assert view["count"] == 301 and len(view["entries"]) == 300 and view["truncated"] is True
    with pytest.raises(yt.YouTubeError, match="no playable"):
        yt._blood_listing_view({"ok": True, "kind": "playlist", "id": "PL", "entries": []}, "u")


def test_blood_listing_view_keeps_the_truncated_flag():
    view = yt._blood_listing_view({
        "ok": True, "kind": "playlist", "id": "PL", "title": "Big", "truncated": True,
        "entries": [{"id": "aaaaaaaaaaa", "title": "Part 1"}],
    }, "u")
    assert view["truncated"] is True and view["count"] == 1


def test_blood_failure_keeps_the_ytdlp_error(fake_ytdlp, fake_blood, tmp_path):
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    fake_blood.configure(list_exit=1)
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert "prove it is human" in str(e.value) and "reuse youtube-setup" in str(e.value)
    fake_ytdlp.configure(download=[{"error": "Sign in to confirm you're not a bot"}])
    fake_blood.configure(exit=1)
    with pytest.raises(yt.YouTubeError) as e2:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert "prove it is human" in str(e2.value)


def test_missing_blood_yt_gives_a_clear_setup_message(fake_ytdlp, monkeypatch, tmp_path):
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    fake_ytdlp.configure(resolve=[{"error": "Sign in to confirm you're not a bot"}])
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    msg = str(e.value)
    assert "prove it is human" in msg and "reuse youtube-setup" in msg
    assert "REUSE_YT_COOKIES" in msg and "REUSE_YT_COOKIES_FROM_BROWSER" in msg
    fake_ytdlp.configure(download=[{"error": "Sign in to confirm you're not a bot"}])
    with pytest.raises(yt.YouTubeError) as e2:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert "reuse youtube-setup" in str(e2.value)


def test_blood_backend_tries_blood_first_for_resolve(fake_ytdlp, fake_blood, monkeypatch):
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
    view = yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert view["count"] == 2 and fake_ytdlp.calls() == []
    fake_blood.configure(list_exit=1)
    fake_ytdlp.configure(info=_VIDEO_INFO)
    view = yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert view["id"] == "dQw4w9WgXcQ" and len(fake_ytdlp.calls()) == 1


def test_failure_message_bot_check_primary_hint_is_native_setup():
    msg = yt.failure_message("ERROR: [youtube] x: Sign in to confirm you're not a bot")
    assert "prove it is human" in msg
    assert "reuse youtube-setup" in msg
    assert msg.index("reuse youtube-setup") < msg.index("REUSE_YT_COOKIES")
    assert "REUSE_YT_COOKIES_FROM_BROWSER" in msg


def test_ready_reports_either_backend(monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    assert yt.ready() is False
    monkeypatch.setattr(yt, "blood_command", lambda: ["/opt/bin/blood-yt"])
    assert yt.ready() is True


def test_blood_command_finds_the_cached_build(tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "blood-yt"
    cache.parent.mkdir(parents=True)
    cache.write_text("#!/bin/sh\n")
    cache.chmod(0o755)
    monkeypatch.setattr(yt, "blood_cache_path", lambda: cache)
    monkeypatch.delenv(yt.BLOOD_ENV, raising=False)
    monkeypatch.setattr(yt.shutil, "which", lambda name: None)
    assert yt.blood_command() == [str(cache)]


def _fake_toolchain(tmp_path: Path, body: str) -> Path:
    """A cross-platform fake Blood compiler: a Python script behind a shim."""
    script = tmp_path / "fake_blood.py"
    script.write_text(body)
    if os.name == "nt":
        shim = tmp_path / "blood-bin.cmd"
        shim.write_text(f'@"{sys.executable}" "{script}" %*\r\n')
    else:
        shim = tmp_path / "blood-bin"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        shim.chmod(0o755)
    return shim


_FAKE_TOOLCHAIN_OK = r"""
import os, sys
from pathlib import Path

args = sys.argv[1:]
log = os.environ.get("FAKE_TOOLCHAIN_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(" ".join(args) + "\n")
if args and args[0] == "pkg":
    sys.exit(0)
if args and args[0] == "build":
    out = Path(args[args.index("-o") + 1])
    if os.name == "nt":
        out.write_text("@echo off\r\nexit /b 0\r\n")
    else:
        out.write_text("#!/bin/sh\nexit 0\n")
        out.chmod(0o755)
    sys.exit(0)
sys.exit(1)
"""

_FAKE_TOOLCHAIN_FAIL = r"""
import sys
print("boom", file=sys.stderr)
sys.exit(1)
"""


def test_setup_blood_builds_with_a_fake_toolchain(tmp_path, monkeypatch):
    repo = tmp_path / "blood" / "yt"
    repo.mkdir(parents=True)
    (repo / "package.blood").write_text("Package { name: \"blood_yt\" }\n")
    cache = tmp_path / "cache" / ("blood-yt.cmd" if os.name == "nt" else "blood-yt")
    log = tmp_path / "toolchain.log"
    toolchain = _fake_toolchain(tmp_path, _FAKE_TOOLCHAIN_OK)
    monkeypatch.setenv("FAKE_TOOLCHAIN_LOG", str(log))
    monkeypatch.setattr(yt, "blood_repo", lambda: repo)
    monkeypatch.setattr(yt, "blood_cache_path", lambda: cache)
    monkeypatch.setattr(yt, "find_blood_toolchain", lambda: str(toolchain))
    logs = []
    res = yt.setup_blood(log=logs.append)
    assert res["ok"] is True and res["already"] is False and res["path"] == str(cache)
    assert cache.is_file() and os.access(cache, os.X_OK)
    calls = log.read_text().splitlines()
    assert calls[0] == "pkg fetch"
    assert calls[1].startswith("build -o ")
    assert any("building blood-yt" in m for m in logs)
    # a second run reuses the cached build without calling the toolchain
    before = log.read_text()
    res2 = yt.setup_blood()
    assert res2["ok"] is True and res2["already"] is True
    assert log.read_text() == before
    # --force rebuilds
    res3 = yt.setup_blood(force=True)
    assert res3["ok"] is True and res3["already"] is False
    assert log.read_text() != before


def test_setup_blood_reports_missing_sources_and_build_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(yt, "blood_repo", lambda: tmp_path / "missing")
    monkeypatch.setattr(yt, "blood_cache_path", lambda: tmp_path / "cache" / "blood-yt")
    res = yt.setup_blood()
    assert res["ok"] is False and "checkout" in res["error"]
    repo = tmp_path / "blood" / "yt"
    repo.mkdir(parents=True)
    (repo / "package.blood").write_text("Package {}\n")
    toolchain = _fake_toolchain(tmp_path, _FAKE_TOOLCHAIN_FAIL)
    monkeypatch.setattr(yt, "blood_repo", lambda: repo)
    monkeypatch.setattr(yt, "find_blood_toolchain", lambda: str(toolchain))
    res = yt.setup_blood()
    # the fake toolchain fails at `pkg fetch`; that must be reported, not the build
    assert res["ok"] is False and "pkg fetch failed" in res["error"]
    assert "boom" in res["log"]


def test_setup_blood_installs_the_toolchain_when_missing(tmp_path, monkeypatch):
    repo = tmp_path / "blood" / "yt"
    repo.mkdir(parents=True)
    (repo / "package.blood").write_text("Package {}\n")
    cache = tmp_path / "cache" / ("blood-yt.cmd" if os.name == "nt" else "blood-yt")
    toolchain = _fake_toolchain(tmp_path, _FAKE_TOOLCHAIN_OK)
    state = {"installed": False, "calls": 0}

    def find():
        return str(toolchain) if state["installed"] else None

    def install(note):
        state["calls"] += 1
        state["installed"] = True
        note("installed fake toolchain")
        return True, ""

    monkeypatch.setattr(yt, "blood_repo", lambda: repo)
    monkeypatch.setattr(yt, "blood_cache_path", lambda: cache)
    monkeypatch.setattr(yt, "find_blood_toolchain", find)
    monkeypatch.setattr(yt, "_install_blood_toolchain", install)
    res = yt.setup_blood()
    assert res["ok"] is True and state["calls"] == 1
    assert "installed fake toolchain" in res["log"]
    # an installer failure is reported clearly
    cache.unlink()
    state["installed"] = False
    monkeypatch.setattr(yt, "_install_blood_toolchain", lambda note: (False, "no curl"))
    res2 = yt.setup_blood()
    assert res2["ok"] is False and res2["error"] == "no curl"


def test_blood_toolchain_pin_matches_package_locks():
    pin = yt.BLOOD_TOOLCHAIN_VERSION
    parts = pin.lstrip("v").split(".")
    assert pin.startswith("v") and len(parts) == 3 and all(p.isdigit() for p in parts)
    root = Path(yt.__file__).resolve().parent
    for rel in ("blood/yt/package.lock", "blood/audio-eval/package.lock"):
        lock = (root / rel).read_text(encoding="utf-8")
        assert f'ref: "refs/tags/{pin}"' in lock, rel


def test_install_blood_toolchain_runs_the_official_installer_at_the_pin(tmp_path, monkeypatch):
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\n")
    curl.chmod(0o755)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == str(curl):
            Path(cmd[cmd.index("-o") + 1]).write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "installed blood", "")

    monkeypatch.setattr(yt.shutil, "which", lambda name: str(curl) if name == "curl" else None)
    monkeypatch.setattr(yt.subprocess, "run", fake_run)
    notes = []
    ok, err = yt._install_blood_toolchain(notes.append)
    assert ok is True and err == ""
    assert len(calls) == 2
    assert calls[0][0] == str(curl) and yt.BLOOD_INSTALL_URL in calls[0]
    assert calls[1][0] == "sh"
    assert calls[1][2:] == ["--version", yt.BLOOD_TOOLCHAIN_VERSION.lstrip("v")]
    assert "installed blood" in notes[0]


def test_install_blood_toolchain_reports_missing_curl_and_installer_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(yt.shutil, "which", lambda name: None)
    ok, err = yt._install_blood_toolchain(lambda msg: None)
    assert ok is False and "curl" in err
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\n")
    curl.chmod(0o755)

    def fake_run(cmd, **kwargs):
        if cmd[0] == str(curl):
            Path(cmd[cmd.index("-o") + 1]).write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    monkeypatch.setattr(yt.shutil, "which", lambda name: str(curl) if name == "curl" else None)
    monkeypatch.setattr(yt.subprocess, "run", fake_run)
    ok, err = yt._install_blood_toolchain(lambda msg: None)
    assert ok is False and "exit 1" in err


def test_find_blood_toolchain_prefers_the_pinned_version(tmp_path, monkeypatch):
    pinned = tmp_path / ".blood" / "toolchains" / yt.BLOOD_TOOLCHAIN_VERSION / "blood"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\n")
    pinned.chmod(0o755)
    other = tmp_path / "other-blood"
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)
    monkeypatch.setattr(yt.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv(yt.BLOOD_TOOLCHAIN_ENV, raising=False)
    monkeypatch.setattr(yt.shutil, "which", lambda name: str(other) if name == "blood" else None)
    assert yt.find_blood_toolchain() == str(pinned)
    pinned.unlink()
    assert yt.find_blood_toolchain() == str(other)


def test_cli_youtube_setup_prints_json_and_exit_code(monkeypatch, capsys):
    import cli
    seen = {}

    def fake_setup(force=False, log=None):
        seen["force"] = force
        if log:
            log("building")
        return {"ok": True, "path": "/tmp/blood-yt", "already": False, "error": "", "log": "built"}

    monkeypatch.setattr(yt, "setup_blood", fake_setup)
    rc = cli.main(["youtube-setup", "--json", "--force"])
    out = capsys.readouterr()
    assert rc == 0 and seen["force"] is True
    data = json.loads(out.out)
    assert data["ok"] is True and data["path"] == "/tmp/blood-yt"
    assert "building" in out.err


def test_cli_youtube_setup_reports_failure(monkeypatch, capsys):
    import cli
    monkeypatch.setattr(yt, "setup_blood", lambda force=False, log=None: {
        "ok": False, "path": "", "already": False, "error": "blood build failed", "log": "boom"})
    rc = cli.main(["youtube-setup"])
    out = capsys.readouterr()
    assert rc == 1 and "blood build failed" in out.err


@pytest.mark.parametrize("raw,want", [
    ("youtube.com/watch?v=dQw4w9WgXcQ", "https://youtube.com/watch?v=dQw4w9WgXcQ"),
    ("www.youtube.com/playlist?list=PL1", "https://www.youtube.com/playlist?list=PL1"),
    ("m.youtube.com/watch?v=dQw4w9WgXcQ", "https://m.youtube.com/watch?v=dQw4w9WgXcQ"),
    ("music.youtube.com/watch?v=dQw4w9WgXcQ", "https://music.youtube.com/watch?v=dQw4w9WgXcQ"),
    ("youtu.be/dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ"),
    ("youtube-nocookie.com/embed/dQw4w9WgXcQ",
     "https://youtube-nocookie.com/embed/dQw4w9WgXcQ"),
])
def test_normalize_accepts_schemeless_youtube_links(raw, want):
    assert yt.normalize(raw) == want


@pytest.mark.parametrize("bad", [
    "youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
    "notyoutube.com/watch?v=dQw4w9WgXcQ",
    "vimeo.com/123",
])
def test_normalize_rejects_schemeless_non_youtube_links(bad):
    with pytest.raises(yt.YouTubeError) as e:
        yt.normalize(bad)
    assert e.value.kind == "invalid"


def test_resolve_normalizes_a_schemeless_link(fake_ytdlp):
    yt.resolve("youtube.com/watch?v=dQw4w9WgXcQ")
    assert fake_ytdlp.calls()[0][-1] == "https://youtube.com/watch?v=dQw4w9WgXcQ"


def test_effective_backend_uses_blood_when_ytdlp_is_missing(monkeypatch):
    monkeypatch.delenv(yt.BACKEND_ENV, raising=False)
    monkeypatch.setattr(yt, "available", lambda: False)
    monkeypatch.setattr(yt, "blood_command", lambda: ["/opt/bin/blood-yt"])
    assert yt.effective_backend() == "blood"
    monkeypatch.setattr(yt, "available", lambda: True)
    assert yt.effective_backend() == "yt-dlp"


def _bad_executable(tmp_path: Path, name: str) -> Path:
    bad = tmp_path / (f"{name}.exe" if os.name == "nt" else name)
    bad.write_text("not an executable")
    if os.name != "nt":
        bad.chmod(0o755)
    return bad


def test_download_falls_back_when_blood_cannot_execute(fake_ytdlp, tmp_path, monkeypatch):
    bad = _bad_executable(tmp_path, "blood-yt")
    monkeypatch.setenv(yt.BACKEND_ENV, "blood")
    monkeypatch.setattr(yt, "blood_command", lambda: [str(bad)])
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".m4a" and info == {"backend": "yt-dlp"}


def test_download_keeps_the_bot_check_error_when_blood_cannot_execute(fake_ytdlp, tmp_path,
                                                                      monkeypatch):
    bad = _bad_executable(tmp_path, "blood-yt")
    fake_ytdlp.configure(download=[{"error": "Sign in to confirm you're not a bot"}])
    monkeypatch.setattr(yt, "blood_command", lambda: [str(bad)])
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert "prove it is human" in str(e.value)


def test_blood_download_keeps_the_error_reason(fake_ytdlp, fake_blood, tmp_path, monkeypatch):
    def missing():
        raise yt.YouTubeError("yt-dlp is not installed", "missing")

    monkeypatch.setattr(yt, "command", missing)
    fake_blood.configure(exit=1, summary={
        "ok": False, "mode": "audio", "out_dir": str(tmp_path / "d"), "downloaded": [],
        "failed": [{"id": "dQw4w9WgXcQ",
                    "error": "playability UNPLAYABLE: This video is private"}]})
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert str(e.value) == "This video is private - only its owner can play it."


def test_blood_download_keeps_the_stderr_reason(fake_ytdlp, fake_blood, tmp_path, monkeypatch):
    def missing():
        raise yt.YouTubeError("yt-dlp is not installed", "missing")

    monkeypatch.setattr(yt, "command", missing)
    fake_blood.configure(exit=1)
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert str(e.value) == "This video is unavailable - removed, or not allowed to be embedded."


def test_failure_message_maps_blood_playability_reasons():
    assert yt.failure_message("playability UNPLAYABLE: This video is private") == \
        "This video is private - only its owner can play it."
    assert yt.failure_message("This video is unavailable") == \
        "This video is unavailable - removed, or not allowed to be embedded."


def test_download_rejects_a_non_youtube_url(fake_ytdlp, tmp_path):
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://example.com/video.mp4", tmp_path / "d")
    assert e.value.kind == "invalid"
    assert fake_ytdlp.calls() == []


def test_download_normalizes_a_bare_id(fake_ytdlp, tmp_path):
    yt.download("dQw4w9WgXcQ", tmp_path / "d")
    assert fake_ytdlp.calls()[0][-1] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_ytdlp_exec_failure_is_a_youtube_error(fake_ytdlp, tmp_path, monkeypatch):
    bad = _bad_executable(tmp_path, "yt-dlp")
    monkeypatch.setattr(yt, "command", lambda: [str(bad)])
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert e.value.kind == "missing" and "could not run" in str(e.value)
    with pytest.raises(yt.YouTubeError) as e2:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert e2.value.kind == "missing" and "could not run" in str(e2.value)


def test_ytdlp_exec_failure_falls_back_to_blood(fake_ytdlp, fake_blood, tmp_path, monkeypatch):
    bad = _bad_executable(tmp_path, "yt-dlp")
    monkeypatch.setattr(yt, "command", lambda: [str(bad)])
    view = yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert view["count"] == 2
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio")
    assert path.name == "clip [dQw4w9WgXcQ].m4a"


def test_blood_timeout_falls_back_to_ytdlp(fake_ytdlp, fake_blood, monkeypatch):
    import subprocess as _sp

    real_run = _sp.run

    def slow(cmd, *a, **kw):
        if "blood-yt-fake.py" in " ".join(map(str, cmd)):
            raise _sp.TimeoutExpired(cmd[0], 1)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(_sp, "run", slow)
    fake_ytdlp.configure(resolve=[{"_type": "video", "id": "dQw4w9WgXcQ", "title": "Fallback"}])
    view = yt.resolve("https://youtu.be/dQw4w9WgXcQ")
    assert view["kind"] == "video" and view["count"] == 1


def test_cancelled_download_does_not_fall_back_to_ytdlp(fake_ytdlp, fake_blood, tmp_path):
    """Cancelling a blood-yt attempt must not start a fresh yt-dlp download."""
    state = {"cancelled": False}

    def register(proc):
        state["cancelled"] = True

    def fake_blood_download(url, dest, quality, on_progress, register):
        register(None)
        if state["cancelled"]:
            raise yt._BloodFallback("blood-yt terminated")
        return tmp_path / "x.m4a"

    monkeypatch = None
    # patch the module function via direct assignment restored in finally
    orig = yt._blood_download
    orig_backend = yt.backend
    yt._blood_download = fake_blood_download
    yt.backend = lambda: "blood"
    try:
        with pytest.raises(yt.YouTubeError) as e:
            yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "out", "audio",
                        register=lambda p: state.__setitem__("cancelled", True),
                        cancelled=lambda: state["cancelled"])
        assert "cancelled" in str(e.value).lower()
        assert fake_ytdlp.calls() == []
    finally:
        yt._blood_download = orig
        yt.backend = orig_backend

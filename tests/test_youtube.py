"""youtube.py (and the web/youtube.py shim): cookies, retries, errors, playlist edges.

A fake yt-dlp script stands in for the real binary, so nothing here touches the
network. Each fake invocation appends its argv to a log and pops the next
canned resolve/download step from a small state file.
"""
import json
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
    ext = "mp4" if "--merge-output-format" in args else "wav"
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


def test_summarize_truncates_above_200_entries():
    entries = [{"id": f"v{i}", "title": f"Part {i}"} for i in range(201)]
    view = yt.summarize({"_type": "playlist", "id": "PL201", "title": "Huge", "entries": entries})
    assert view["count"] == 201 and len(view["entries"]) == 200 and view["truncated"] is True

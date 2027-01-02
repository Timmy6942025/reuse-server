"""YouTube links -> local media, behind one small adapter to yt-dlp and blood-yt.

The browser cannot fetch YouTube itself (signature deciphering, nsig and PO
tokens, format churn), so resolution and download happen server-side. yt-dlp
does that work by default: maintained, Unlicense, and the same tool you would
reach for by hand. Only this module knows the downloaders exist, so a lighter
backend can replace it without touching the server, the page or the CLI.

Both the web console (`web/dev_server.py`, which imports it through the
`web/youtube.py` shim) and `reuse enhance <url>` use this module.

yt-dlp is an optional dependency (pip install "reuse-server[youtube]"): when
it is missing the console and the CLI show the install hint instead of a
traceback.

The native Blood downloader (`blood-yt`, built from `blood/yt/` by
`reuse youtube-setup` into ~/.cache/reuse/blood-yt) is the automatic fallback:
when yt-dlp is missing or YouTube answers with its "confirm you're not a bot"
check, the same link is resolved or downloaded through blood-yt with no
cookies and no password prompts. Set REUSE_YT_BACKEND=blood to try blood-yt
first (REUSE_BLOOD_YT points at a specific binary; otherwise blood-yt on PATH
or the cached build is used). Any blood-yt failure falls back to yt-dlp.

A signed-in session can still be handed to yt-dlp with REUSE_YT_COOKIES (a
Netscape cookies.txt path) or REUSE_YT_COOKIES_FROM_BROWSER (chrome, safari,
firefox, edge, ...); the file wins when both are set. Transient failures
(bot-check, HTTP 429, 5xx, network) are retried once after a short backoff,
while private, unavailable, age-restricted, members-only, region-locked and
not-found errors fail immediately.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

INSTALL_HINT = 'pip install "reuse-server[youtube]"   (or: pip install yt-dlp)'
SETUP_HINT = "run `reuse youtube-setup` (or click Set up native YouTube downloader in the console)"
MAX_ENTRIES = 300
AUDIO_FORMAT = "m4a"  # native YouTube audio container; no transcode, ~10x smaller than WAV
BACKEND_ENV = "REUSE_YT_BACKEND"  # blood | yt-dlp (default)
BLOOD_ENV = "REUSE_BLOOD_YT"      # path to the blood-yt binary
BLOOD_TOOLCHAIN_ENV = "REUSE_BLOOD"  # path to the blood compiler
BLOOD_TOOLCHAIN_VERSION = "v0.0.27"
BLOOD_INSTALL_URL = "https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh"
def _env_float(name: str, default: float) -> float:
    try:
        return max(30.0, float(os.environ.get(name) or default))
    except ValueError:
        return default


BLOOD_TIMEOUT_S = _env_float("REUSE_BLOOD_TIMEOUT_S", 1800.0)
COOKIES_ENV = "REUSE_YT_COOKIES"  # path to a Netscape cookies.txt
COOKIES_CACHE = Path.home() / ".cache" / "reuse" / "cookies.txt"  # uploaded from the console
COOKIES_FROM_BROWSER_ENV = "REUSE_YT_COOKIES_FROM_BROWSER"  # chrome | safari | firefox | edge
RETRY_BACKOFF_S = 1.5  # pause before the single retry of a transient failure

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROGRESS_RE = re.compile(r"\[download\]\s+(\d{1,3}(?:\.\d+)?)%")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
         "youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com"}
VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")


class YouTubeError(RuntimeError):
    """A failed look-up or download, with a message fit for the console."""

    def __init__(self, message: str, kind: str = "error", reason: str = ""):
        super().__init__(message)
        self.kind = kind  # "missing" | "invalid" | "timeout" | "error"
        self.reason = reason  # "bot_check" when YouTube asked for a human


def command() -> list[str]:
    """The yt-dlp to run: the binary on PATH, else this interpreter's module."""
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        if importlib.util.find_spec("yt_dlp") is not None:
            return [sys.executable, "-m", "yt_dlp"]
    except (ImportError, ValueError):
        pass
    raise YouTubeError(f"yt-dlp is not installed - {INSTALL_HINT} (or {SETUP_HINT})", "missing")


def available() -> bool:
    try:
        command()
        return True
    except YouTubeError:
        return False


def backend() -> str:
    """The download backend asked for: REUSE_YT_BACKEND=blood|yt-dlp (default yt-dlp)."""
    return "blood" if (os.environ.get(BACKEND_ENV) or "").strip().lower() == "blood" else "yt-dlp"


def blood_cache_path() -> Path:
    """Where `reuse youtube-setup` installs the native downloader."""
    name = "blood-yt.exe" if os.name == "nt" else "blood-yt"
    return Path.home() / ".cache" / "reuse" / name


def blood_repo() -> Path:
    """The blood/yt source tree in this checkout."""
    return Path(__file__).resolve().parent / "blood" / "yt"


def blood_command() -> list[str] | None:
    """The blood-yt binary: REUSE_BLOOD_YT, else blood-yt on PATH, else the cached build."""
    exe = (os.environ.get(BLOOD_ENV) or "").strip()
    if exe and Path(exe).is_file():
        return [exe]
    found = shutil.which("blood-yt")
    if found:
        return [found]
    cached = blood_cache_path()
    if cached.is_file() and os.access(cached, os.X_OK):
        return [str(cached)]
    return None


def blood_available() -> bool:
    return blood_command() is not None


def ready() -> bool:
    """Whether YouTube links can be resolved or downloaded at all (yt-dlp or blood-yt)."""
    return available() or blood_available()


def setup_available() -> bool:
    """Whether this machine can build blood-yt (sources present + supported OS)."""
    if os.name == "nt" or sys.platform.startswith("win"):
        return False  # blood/yt has no Windows target
    return (blood_repo() / "package.blood").is_file()


def find_blood_toolchain() -> str | None:
    """The Blood compiler to build with: REUSE_BLOOD, the pinned toolchain, PATH, ~/.blood."""
    env = (os.environ.get(BLOOD_TOOLCHAIN_ENV) or "").strip()
    if env and Path(env).is_file():
        return env
    home = Path.home()
    candidates = [
        home / ".blood" / "toolchains" / BLOOD_TOOLCHAIN_VERSION / "blood",
    ]
    found = shutil.which("blood")
    if found:
        candidates.append(Path(found))
    candidates.append(home / ".blood" / "bin" / "blood")
    toolchains = home / ".blood" / "toolchains"
    if toolchains.is_dir():
        def _ver(path: Path) -> tuple[int, ...]:
            return tuple(int(x) for x in re.findall(r"\d+", path.name))
        for d in sorted(toolchains.glob("v*"), key=_ver, reverse=True):
            candidates.append(d / "blood")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def _toolchain_cmd(toolchain: str, args: list[str]) -> list[str]:
    """Run a .cmd/.bat shim through cmd.exe on Windows; everything else directly."""
    if os.name == "nt" and toolchain.lower().endswith((".cmd", ".bat")):
        return ["cmd", "/c", toolchain, *args]
    return [toolchain, *args]


def _blood_works(path: Path) -> bool:
    """Whether a blood-yt binary runs (its --help exits 0)."""
    try:
        r = subprocess.run(_toolchain_cmd(str(path), ["--help"]), capture_output=True,
                           text=True, errors="replace", timeout=30, stdin=subprocess.DEVNULL)
        return r.returncode == 0
    except Exception:
        return False


def _install_blood_toolchain(note) -> tuple[bool, str]:
    """Install the pinned Blood toolchain into ~/.blood with the official script."""
    curl = shutil.which("curl")
    if not curl:
        return False, ("curl is not on PATH - install the Blood toolchain from "
                       "https://github.com/anomalyco/blood")
    with tempfile.TemporaryDirectory(prefix="reuse-blood-install-") as td:
        script = Path(td) / "install.sh"
        try:
            r = subprocess.run([curl, "-fsSL", "-o", str(script), BLOOD_INSTALL_URL],
                               capture_output=True, text=True, errors="replace", timeout=120,
                               stdin=subprocess.DEVNULL)
        except Exception as e:
            return False, f"could not download the Blood installer: {e}"
        if r.returncode != 0 or not script.is_file():
            return False, f"could not download the Blood installer: {(r.stderr or '').strip()[:200]}"
        try:
            r = subprocess.run(["sh", str(script), "--version", BLOOD_TOOLCHAIN_VERSION.lstrip("v")],
                               capture_output=True, text=True, errors="replace", timeout=600,
                               stdin=subprocess.DEVNULL)
        except Exception as e:
            return False, f"the Blood installer failed: {e}"
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if out:
            note(out[-1000:])
        if r.returncode != 0:
            return False, f"the Blood installer failed (exit {r.returncode})"
    return True, ""


def setup_blood(force: bool = False, log=None) -> dict:
    """Build blood-yt into ~/.cache/reuse/blood-yt; no sudo, keychain or password prompts.

    Installs the pinned Blood toolchain into ~/.blood with the official script
    when no compiler is found, fetches the locked packages and builds
    `blood/yt/`. Returns {"ok", "path", "already", "error", "log"}.
    """
    def say(msg: str) -> None:
        if log is not None:
            log(msg)

    cache = blood_cache_path()
    if not force and cache.is_file() and os.access(cache, os.X_OK) and _blood_works(cache):
        return {"ok": True, "path": str(cache), "already": True, "error": "", "log": ""}
    repo = blood_repo()
    if not (repo / "package.blood").is_file():
        return {"ok": False, "path": "", "already": False,
                "error": "blood/yt is not in this checkout - run from a repo checkout", "log": ""}
    logs: list[str] = []

    def note(msg: str) -> None:
        logs.append(msg)
        say(msg)

    toolchain = find_blood_toolchain()
    if toolchain is None:
        note("installing the Blood toolchain into ~/.blood ...")
        ok, err = _install_blood_toolchain(note)
        if not ok:
            return {"ok": False, "path": "", "already": False, "error": err,
                    "log": "\n".join(logs)}
        toolchain = find_blood_toolchain()
        if toolchain is None:
            return {"ok": False, "path": "", "already": False,
                    "error": "the Blood installer finished but no blood binary was found",
                    "log": "\n".join(logs)}
    note(f"using Blood toolchain: {toolchain}")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return {"ok": False, "path": "", "already": False,
                "error": f"cannot create {cache.parent}: {e}", "log": "\n".join(logs)}
    tmp = cache.parent / f".blood-yt.{os.getpid()}.tmp{cache.suffix}"
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass
    try:
        note("fetching locked Blood packages ...")
        r = subprocess.run(_toolchain_cmd(toolchain, ["pkg", "fetch"]), cwd=str(repo),
                           capture_output=True, text=True, errors="replace", timeout=300,
                           stdin=subprocess.DEVNULL)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if out:
            note(out[-1000:])
        if r.returncode != 0:
            return {"ok": False, "path": "", "already": False,
                    "error": f"blood pkg fetch failed (exit {r.returncode})",
                    "log": "\n".join(logs)[-4000:]}
        note("building blood-yt ...")
        r = subprocess.run(_toolchain_cmd(toolchain, ["build", "-o", str(tmp)]), cwd=str(repo),
                           capture_output=True, text=True, errors="replace", timeout=600,
                           stdin=subprocess.DEVNULL)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if out:
            note(out[-2000:])
        if r.returncode != 0 or not tmp.is_file():
            return {"ok": False, "path": "", "already": False,
                    "error": "blood build failed - see the log", "log": "\n".join(logs)}
        try:
            tmp.chmod(0o755)
        except OSError:
            pass
        if not _blood_works(tmp):
            return {"ok": False, "path": "", "already": False,
                    "error": "the built blood-yt did not run", "log": "\n".join(logs)}
        os.replace(tmp, cache)
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "path": "", "already": False, "error": f"timed out: {e}",
                "log": "\n".join(logs)}
    except OSError as e:
        return {"ok": False, "path": "", "already": False,
                "error": f"{type(e).__name__}: {e}", "log": "\n".join(logs)}
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    note(f"installed {cache}")
    return {"ok": True, "path": str(cache), "already": False, "error": "",
            "log": "\n".join(logs)}


def effective_backend() -> str:
    """The backend a download would actually use right now."""
    blood = blood_command()
    if blood is not None and (backend() == "blood" or not available()):
        return "blood"
    return "yt-dlp"


def cookies_args(browser: str | None = None) -> list[str]:
    """yt-dlp's cookie flags. `browser` (chrome, safari, firefox, edge, ...) is the
    easiest path for a console user - it tells yt-dlp to read that browser's cookie
    store itself, with no export step. Otherwise REUSE_YT_COOKIES (a file) or
    REUSE_YT_COOKIES_FROM_BROWSER (an env var) is used. Only the path/name is ever
    reported - cookie contents are never read into logs.
    """
    if browser:
        return ["--cookies-from-browser", browser]
    path = (os.environ.get(COOKIES_ENV) or "").strip()
    env_browser = (os.environ.get(COOKIES_FROM_BROWSER_ENV) or "").strip()
    if path:
        p = Path(path).expanduser()
        if not p.exists():
            raise YouTubeError(f"{COOKIES_ENV} points to a missing file: {p}", "error")
        if not p.is_file():
            raise YouTubeError(f"{COOKIES_ENV} is not a file: {p}", "error")
        try:
            with p.open("rb"):
                pass
        except OSError:
            raise YouTubeError(f"{COOKIES_ENV} is not a readable file: {p}", "error") from None
        return ["--cookies", str(p)]
    if env_browser:
        return ["--cookies-from-browser", env_browser]
    if COOKIES_CACHE.is_file() and COOKIES_CACHE.stat().st_size > 0:
        return ["--cookies", str(COOKIES_CACHE)]
    return []


_VERSION: str | None = None


def version() -> str:
    """The installed yt-dlp version, or "" when it cannot be asked."""
    global _VERSION
    if _VERSION is None:
        _VERSION = ""
        try:
            r = subprocess.run([*command(), "--version"], capture_output=True, text=True,
                               errors="replace", timeout=30)
            if r.returncode == 0:
                _VERSION = (r.stdout or "").strip().splitlines()[0][:40]
        except Exception:
            pass
    return _VERSION


def normalize(url: str) -> str:
    """The URL to hand yt-dlp, or a clear error for anything that is not YouTube."""
    url = (url or "").strip()
    if not url:
        raise YouTubeError("paste a YouTube link first", "invalid")
    if not re.match(r"^https?://", url, re.I):
        if VIDEO_ID_RE.fullmatch(url):  # a bare video id is still unambiguous
            return f"https://www.youtube.com/watch?v={url}"
        if re.match(r"^(?:www\.|m\.|music\.)?(?:youtube\.com|youtube-nocookie\.com|youtu\.be)"
                    r"(?:[/?#:]|$)", url, re.I):
            url = "https://" + url
        else:
            raise YouTubeError("that is not a link - paste a YouTube video, playlist or channel URL",
                               "invalid")
    from urllib.parse import urlsplit

    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        raise YouTubeError("that is not a link - paste a YouTube video, playlist or channel URL",
                           "invalid") from None
    if host not in HOSTS:
        raise YouTubeError(f"{host or 'that host'} is not YouTube - paste a youtube.com "
                           "or youtu.be link", "invalid")
    return url


def parse_progress(line: str) -> float | None:
    """`0.42` from yt-dlp's `[download]  42.3% of 12.00MiB …` line."""
    m = PROGRESS_RE.search(ANSI_RE.sub("", line or ""))
    if not m:
        return None
    return min(1.0, max(0.0, float(m.group(1)) / 100.0))


_COOKIE_HINT = ("set REUSE_YT_COOKIES to a cookies.txt file or "
                "REUSE_YT_COOKIES_FROM_BROWSER=chrome (or safari, firefox, edge)")

_NON_RETRYABLE = (
    "private video", "is a private", "video is private", "age-restricted", "confirm your age",
    "inappropriate for some users", "members-only", "join this channel",
    "available in your country", "blocked it in your country",
    "playlist does not exist", "does not exist",
    "video unavailable", "video is not available", "video is unavailable", "no longer available",
    "has been removed", "removed by the uploader", "incomplete youtube id",
    "unsupported url", "is not a valid url", "unable to extract",
    "requested format is not available",
)
_TRANSIENT = (
    "confirm you're not a bot", "confirm you’re not a bot", "sign in to confirm",
    "not a bot", "http error 429", "too many requests", "rate limit", "rate-limit",
    "connection reset", "connection refused", "connection aborted",
    "remote end closed", "timed out", "timeout", "temporary failure",
    "network is unreachable", "name or service not known", "getaddrinfo failed",
    "unable to download webpage", "eof occurred", "bad gateway",
    "service unavailable", "gateway time-out", "ssl:", "try again later",
)
_HTTP_5XX_RE = re.compile(r"http error 5\d\d")
_HTTP_4XX_RE = re.compile(r"http error 4\d\d")
_BOT_CHECK = ("confirm you're not a bot", "confirm you’re not a bot", "sign in to confirm",
              "not a bot")
# A 403 on the media transfer (not the watch page) is YouTube throttling the
# signed stream URL: it clears on a fresh attempt, unlike a webpage 403.
_MEDIA_403 = ("unable to download video data: http error 403",)


def _is_transient(text: str) -> bool:
    """Whether a yt-dlp failure is worth one retry: bot-check, 429, 5xx or network."""
    low = ANSI_RE.sub("", text or "").lower()
    if any(m in low for m in _NON_RETRYABLE):
        return False
    if any(m in low for m in _BOT_CHECK):
        return True
    if any(m in low for m in _MEDIA_403):
        return True
    if _HTTP_4XX_RE.search(low) and "http error 429" not in low:
        return False
    return any(m in low for m in _TRANSIENT) or bool(_HTTP_5XX_RE.search(low))


def _is_bot_check(text: str) -> bool:
    """Whether YouTube answered with its "confirm you're not a bot" check."""
    low = ANSI_RE.sub("", text or "").lower()
    return any(m in low for m in _BOT_CHECK)


def failure_message(text: str) -> str:
    """One readable sentence: the refusals YouTube actually gives, then the raw line."""
    plain = ANSI_RE.sub("", text or "")
    low = plain.lower()
    if "private video" in low or "is a private" in low or "video is private" in low:
        return "This video is private - only its owner can play it."
    if "age-restricted" in low or "confirm your age" in low or "inappropriate for some users" in low:
        return ("This video is age-restricted; YouTube will not serve it to yt-dlp without "
                f"a signed-in session - {_COOKIE_HINT}.")
    if "confirm you're not a bot" in low or "confirm you’re not a bot" in low or "sign in to confirm" in low:
        return ("YouTube asked this machine to prove it is human - the native downloader handles "
                f"this without cookies: {SETUP_HINT}. Advanced: give yt-dlp a signed-in session: "
                f"{_COOKIE_HINT}.")
    if "members-only" in low or "join this channel" in low:
        return "This video is members-only."
    if ("available in your country" in low or "blocked it in your country" in low
            or ("geo" in low and "restrict" in low)):
        return "This video is region-locked where this machine runs."
    if "playlist does not exist" in low or "does not exist" in low:
        return "That playlist or channel does not exist, or is not public."
    if ("video unavailable" in low or "video is not available" in low
            or "video is unavailable" in low
            or "no longer available" in low or "has been removed" in low
            or "removed by the uploader" in low):
        return "This video is unavailable - removed, or not allowed to be embedded."
    if ("incomplete youtube id" in low or "unsupported url" in low or "is not a valid url" in low
            or "unable to extract" in low):
        return "That link is not a YouTube video, playlist or channel."
    if "requested format is not available" in low:
        return "YouTube no longer offers a usable format for this video - update yt-dlp."
    if "http error 429" in low or "too many requests" in low:
        return "YouTube is rate-limiting this machine - wait a minute and retry."
    if any(m in low for m in _MEDIA_403):
        return ("YouTube's signed download URL was refused mid-transfer - a fresh "
                "extraction resumes the partial file from where it stopped.")
    for line in plain.splitlines():
        line = line.strip()
        if line.upper().startswith("ERROR:"):
            return line[6:].strip()[:300] or "yt-dlp failed"
    tail = [x.strip() for x in plain.splitlines() if x.strip()]
    return tail[-1][:300] if tail else "yt-dlp failed"


def resolve(url: str, timeout: int = 120, cookies_from_browser: str | None = None) -> dict:
    """What a link points at: one video, or the (flat) list of a playlist or channel.

    yt-dlp is tried first (`--flat-playlist` keeps a 500-video channel to one
    cheap request: no per entry extraction, so titles and durations only).
    Transient failures (bot-check, 429, 5xx, network) are retried once within
    the overall `timeout` budget. When yt-dlp is missing or still blocked by
    YouTube's bot check, blood-yt's `--list` mode takes over with no cookies.
    """
    url = normalize(url)
    deadline = time.monotonic() + max(1.0, float(timeout))
    blood_err = ""
    tried_blood = False
    if backend() == "blood" and blood_command() is not None:
        tried_blood = True
        try:
            return _blood_list(url, timeout=timeout)
        except _BloodFallback as e:
            blood_err = str(e)
    try:
        return _ytdlp_resolve(url, deadline, cookies_from_browser=cookies_from_browser)
    except YouTubeError as e:
        if (e.kind == "missing" or e.reason == "bot_check") and not tried_blood \
                and blood_command() is not None:
            remaining = max(10.0, deadline - time.monotonic())
            try:
                return _blood_list(url, timeout=remaining)
            except _BloodFallback as be:
                blood_err = str(be)
        if e.kind == "missing" and blood_err:
            raise YouTubeError(failure_message(blood_err), "error") from None
        raise


def _cookie_error(text: str) -> bool:
    low = (text or "").lower()
    return ("cookies database" in low or "cookie database" in low
            or "failed to decrypt" in low or "cannot decrypt" in low
            or "may not be formatted correctly" in low
            or "does not look like a netscape" in low
            or "# netscape http cookie file" in low and "cookie" in low
            or "cookies" in low and ("keyring" in low or "keychain" in low))


def _ytdlp_resolve(url: str, deadline: float, cookies_from_browser: str | None = None) -> dict:
    """yt-dlp's flat listing, retried once on a transient failure."""
    cookie_args = cookies_args(cookies_from_browser)
    args = [*command(), "--flat-playlist", "--dump-single-json", "--skip-download",
            "--no-warnings", "--no-progress", *cookie_args, url]
    last_timeout: YouTubeError | None = None
    transient_tries = 0
    cookie_note = ""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if transient_tries == 0:
            per_attempt = min(remaining, max(0.1, (remaining - RETRY_BACKOFF_S) / 2))
        else:
            per_attempt = remaining
        try:
            r = subprocess.run(args, capture_output=True, text=True, errors="replace",
                               timeout=per_attempt)
        except subprocess.TimeoutExpired:
            last_timeout = YouTubeError("YouTube took too long to answer - try again", "timeout")
            if transient_tries == 0 and deadline - time.monotonic() > RETRY_BACKOFF_S:
                transient_tries += 1
                time.sleep(RETRY_BACKOFF_S)
                continue
            raise last_timeout from None
        except OSError as e:
            raise YouTubeError(f"yt-dlp could not run: {e}", "missing") from None
        payload = (r.stdout or "").strip()
        if r.returncode == 0 and payload:
            try:
                data = json.loads(payload)
            except ValueError:
                raise YouTubeError("yt-dlp returned something unreadable", "error") from None
            if not isinstance(data, dict):
                raise YouTubeError("yt-dlp returned an unexpected shape", "error")
            return summarize(data, url)
        text = r.stderr or r.stdout or ""
        if cookie_args and _cookie_error(text):
            # unreadable cookies must never block public videos: drop them and
            # retry once (this does not consume the transient retry budget).
            cookie_args = []
            cookie_note = " (stored cookies could not be read and were ignored)"
            args = [*command(), "--flat-playlist", "--dump-single-json", "--skip-download",
                    "--no-warnings", "--no-progress", url]
            continue
        if transient_tries == 0 and _is_transient(text) and deadline - time.monotonic() > RETRY_BACKOFF_S:
            transient_tries += 1
            time.sleep(RETRY_BACKOFF_S)
            continue
        reason = "bot_check" if _is_bot_check(text) else ""
        msg = failure_message(text) + cookie_note
        raise YouTubeError(msg, "error", reason=reason)
    raise last_timeout or YouTubeError("YouTube took too long to answer - try again", "timeout")


def _finite_float(value, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _thumbnail(e: dict) -> str:
    """A small thumbnail URL for a list row (the browser loads it straight from the CDN)."""
    th = e.get("thumbnails")
    if isinstance(th, list):
        best, best_w = None, 0.0
        for t in th:
            if not isinstance(t, dict) or not t.get("url"):
                continue
            w = _finite_float(t.get("width"))
            if w and w <= 480 and (best is None or w > best_w):
                best, best_w = t, w
        if best is None:
            best = next((t for t in th if isinstance(t, dict) and t.get("url")), None)
        if best is not None:
            return str(best["url"])
    u = e.get("thumbnail")
    return u if isinstance(u, str) else ""


_UNAVAILABLE_TITLES = {"[private video]", "[deleted video]", "[unavailable video]",
                       "private video", "deleted video", "unavailable video"}


def _playable_entry(e) -> bool:
    """Whether a flat playlist entry is a video the console can offer."""
    if not isinstance(e, dict) or not e.get("id"):
        return False
    title = str(e.get("title") or "").strip().lower()
    return title not in _UNAVAILABLE_TITLES


def summarize(data: dict, url: str = "") -> dict:
    """The console's view of one yt-dlp info dict (single tests use it directly)."""
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raw_entries = []
    is_list = data.get("_type") in ("playlist", "multi_video") or bool(raw_entries)
    entries = []
    for e in raw_entries:
        if not _playable_entry(e):
            continue  # a deleted, private or missing entry inside an otherwise good playlist
        vid = str(e["id"])
        entries.append({
            "id": vid,
            "url": str(e.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"),
            "title": str(e.get("title") or vid).strip(),
            "duration": _finite_float(e.get("duration")),
            "channel": str(e.get("channel") or e.get("uploader") or ""),
            "thumbnail": _thumbnail(e),
        })
    if is_list and not entries:
        raise YouTubeError("This playlist or channel has no playable videos - its entries "
                           "are private, deleted or unavailable.", "error")
    view = {
        "kind": "playlist" if is_list else "video",
        "id": str(data.get("id") or ""),
        "url": str(data.get("webpage_url") or url),
        "title": str(data.get("title") or "YouTube").strip(),
        "duration": _finite_float(data.get("duration")),
        "channel": str(data.get("channel") or data.get("uploader") or ""),
        "thumbnail": _thumbnail(data),
        "entries": entries[:MAX_ENTRIES],
        "count": len(entries),
        "truncated": len(entries) > MAX_ENTRIES,
    }
    if view["kind"] == "video" and not view["entries"]:
        # one shape for the console: a single video is a one-entry list
        view["entries"] = [{"id": view["id"], "url": view["url"], "title": view["title"],
                            "duration": view["duration"], "channel": view["channel"],
                            "thumbnail": _thumbnail(data)}]
        view["count"] = 1
    return view


class _BloodFallback(Exception):
    """blood-yt could not do it: the caller should use yt-dlp."""


def _json_summary(text: str) -> dict | None:
    """The last JSON object printed on a line of output (blood-yt's --json summary)."""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _blood_error(data, stderr: str, stdout: str, returncode: int, fallback: str = "") -> str:
    """The most useful reason blood-yt gave for a failed run."""
    if isinstance(data, dict):
        failed = data.get("failed")
        if isinstance(failed, list) and failed and isinstance(failed[0], dict):
            err = str(failed[0].get("error") or "").strip()
            if err:
                return err
        err = str(data.get("error") or "").strip()
        if err:
            return err
    for text in (stderr, stdout):
        lines = [ln.strip() for ln in (text or "").splitlines()
                 if ln.strip() and not ln.strip().startswith("{")]
        if lines:
            return lines[-1]
    if fallback:
        return fallback
    return f"blood-yt exited {returncode}" if returncode else "blood-yt returned no summary"


def _blood_listing_view(data: dict, url: str) -> dict:
    """The console's view of a blood-yt `--list --json` payload."""
    kind = str(data.get("kind") or "video")
    if kind not in ("video", "playlist"):
        kind = "video"
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raw_entries = []
    entries = []
    for e in raw_entries:
        if not isinstance(e, dict) or not e.get("id"):
            continue
        vid = str(e["id"])
        title = str(e.get("title") or vid).strip()
        if title.lower() in _UNAVAILABLE_TITLES:
            continue
        entries.append({
            "id": vid,
            "url": str(e.get("url") or f"https://www.youtube.com/watch?v={vid}"),
            "title": title,
            "duration": _finite_float(e.get("duration")),
            "channel": str(e.get("channel") or ""),
            "thumbnail": str(e.get("thumbnail") or ""),
        })
    if kind == "playlist" and not entries:
        raise YouTubeError("This playlist or channel has no playable videos - its entries "
                           "are private, deleted or unavailable.", "error")
    view = {
        "kind": kind,
        "id": str(data.get("id") or ""),
        "url": str(data.get("url") or url),
        "title": str(data.get("title") or "YouTube").strip(),
        "duration": _finite_float(data.get("duration")),
        "channel": str(data.get("channel") or ""),
        "thumbnail": str(data.get("thumbnail") or ""),
        "entries": entries[:MAX_ENTRIES],
        "count": len(entries),
        "truncated": bool(data.get("truncated")) or len(entries) > MAX_ENTRIES,
    }
    if view["kind"] == "video" and not view["entries"]:
        view["entries"] = [{"id": view["id"], "url": view["url"], "title": view["title"],
                            "duration": view["duration"], "channel": view["channel"],
                            "thumbnail": view["thumbnail"]}]
        view["count"] = 1
    return view


def _blood_list(url: str, timeout: int = 120) -> dict:
    """One `blood-yt <url> --list --json` run (no download, no cookies).

    Raises _BloodFallback for anything that should be retried with yt-dlp: no
    binary, a non-zero exit or an unreadable summary.
    """
    cmd = blood_command()
    if cmd is None:
        raise _BloodFallback("blood-yt is not installed")
    args = [*cmd, url, "--list", "--json"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, errors="replace",
                           timeout=max(1.0, float(timeout)), stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise _BloodFallback("blood-yt timed out listing - try yt-dlp") from None
    except OSError as e:
        raise _BloodFallback(f"blood-yt could not run: {e}") from None
    data = _json_summary(r.stdout or "")
    if r.returncode != 0 or not isinstance(data, dict) or not data.get("ok"):
        raise _BloodFallback(_blood_error(data, r.stderr or "", r.stdout or "", r.returncode,
                                          "blood-yt returned no listing"))
    return _blood_listing_view(data, url)


def _blood_download(url: str, dest: Path, quality: str, on_progress, register) -> Path:
    """One `blood-yt <url> --mode audio|video --out DIR --json` run.

    Raises _BloodFallback for anything that should be retried with yt-dlp: no
    binary, a non-zero exit, a failed row, or no file left in `dest`.
    """
    cmd = blood_command()
    if cmd is None:
        raise _BloodFallback("blood-yt is not installed")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    args = [*cmd, url, "--mode", "video" if quality == "video" else "audio",
            "--out", str(dest), "--json"]
    try:
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                errors="replace", stdin=subprocess.DEVNULL)
    except OSError as e:
        raise _BloodFallback(f"blood-yt could not run: {e}") from None
    if register is not None:
        register(proc)
    try:
        out, err = proc.communicate(timeout=BLOOD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise _BloodFallback("blood-yt timed out downloading - try yt-dlp") from None
    finally:
        if proc.poll() is None:
            proc.kill()
    data = _json_summary(out)
    if proc.returncode != 0:
        raise _BloodFallback(_blood_error(data, err or "", out or "", proc.returncode))
    if not isinstance(data, dict):
        raise _BloodFallback(_blood_error(None, err or "", out or "", proc.returncode,
                                          "blood-yt returned no summary"))
    if data.get("failed") or data.get("error") or data.get("ok") is False:
        raise _BloodFallback(_blood_error(data, err or "", out or "", proc.returncode,
                                          "blood-yt reported a failed entry"))
    rows = data.get("downloaded")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise _BloodFallback("blood-yt reported no downloaded file")
    row = rows[0]
    path = Path(str(row.get("path") or ""))
    if not path.is_absolute():
        path = dest / path
    try:
        path = path.resolve()
        inside = path.is_relative_to(dest.resolve())
        size = path.stat().st_size if inside and path.is_file() else 0
    except (OSError, RuntimeError):
        inside, size = False, 0
    if not inside or size <= 0:
        raise _BloodFallback("blood-yt did not leave a file in the output folder")
    if on_progress is not None:
        on_progress(1.0)
    return path


def download(url: str, dest: Path, quality: str = "audio", on_progress=None,
             register=None, info: dict | None = None,
             cookies_from_browser: str | None = None, cancelled=None) -> Path:
    """Fetch one video into `dest` (its own folder) and return the media file.

    Audio: the best audio stream kept native (m4a from yt-dlp and blood-yt; no
    transcode, so a 10-minute video is ~10 MB instead of ~115 MB WAV).
    Video: best video + best audio merged to MP4, so the picture survives.
    `register(proc)` hands the process out so a caller can kill a cancelled
    download; `on_progress(fraction)` is called as the transfer advances;
    `info`, when given, receives {"backend": "blood" | "yt-dlp"}.
    """
    url = normalize(url)
    blood_err = ""
    tried_blood = False

    def stopped() -> bool:
        return bool(cancelled is not None and cancelled())

    if stopped():
        raise YouTubeError("cancelled", "error")
    if backend() == "blood":
        tried_blood = True
        try:
            path = _blood_download(url, dest, quality, on_progress, register)
            if info is not None:
                info["backend"] = "blood"
            return path
        except _BloodFallback as e:
            if stopped():
                raise YouTubeError("cancelled", "error") from None
            blood_err = str(e)  # missing binary, a non-zero exit or a failed row: yt-dlp is the backstop
    if stopped():
        raise YouTubeError("cancelled", "error")
    try:
        path = _ytdlp_download(url, dest, quality, on_progress, register,
                               cookies_from_browser=cookies_from_browser,
                               cancelled=cancelled)
        if info is not None:
            info["backend"] = "yt-dlp"
        return path
    except YouTubeError as e:
        if (e.kind == "missing" or e.reason == "bot_check") and not tried_blood \
                and blood_command() is not None:
            if stopped():
                raise YouTubeError("cancelled", "error") from None
            try:
                path = _blood_download(url, dest, quality, on_progress, register)
                if info is not None:
                    info["backend"] = "blood"
                return path
            except _BloodFallback as be:
                if stopped():
                    raise YouTubeError("cancelled", "error") from None
                blood_err = str(be)
        if e.kind == "missing" and blood_err:
            raise YouTubeError(failure_message(blood_err), "error") from None
        raise


def _ytdlp_download(url: str, dest: Path, quality: str, on_progress, register,
                    cookies_from_browser: str | None = None, cancelled=None) -> Path:
    """yt-dlp: the default downloader (maintained, Unlicense, handles format churn)."""
    dest = Path(dest)
    cookie_args = cookies_args(cookies_from_browser)
    dest.mkdir(parents=True, exist_ok=True)
    # Isolated cache: a stale cached player/signature is a known cause of 403
    # on the media transfer, and never touches other yt-dlp users on the machine.
    # --continue + native retries let yt-dlp resume .part files on HTTP hiccups.
    with tempfile.TemporaryDirectory(prefix="reuse_ytdlp_") as cache_dir:
        def build_cmd():
            out = [*command(), "--no-playlist", "--no-warnings", "--newline", "--progress",
                   "--restrict-filenames", "-o", str(dest / "%(id)s.%(ext)s"), *cookie_args,
                   "--continue", "--retries", "5", "--fragment-retries", "10",
                   "--cache-dir", cache_dir]
            if quality == "video":
                out += ["-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
                        "--merge-output-format", "mp4", "--remux-video", "mp4"]
            else:
                out += ["-f", f"bestaudio[ext={AUDIO_FORMAT}]/bestaudio/best"]
            return out
        cmd = build_cmd()
        transient_tries = 0
        while True:
            if cancelled is not None and cancelled():
                raise YouTubeError("cancelled", "error")
            try:
                proc = subprocess.Popen([*cmd, url], stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True,
                                        errors="replace", bufsize=1)
            except OSError as e:
                raise YouTubeError(f"yt-dlp could not run: {e}", "missing") from None
            if register is not None:
                register(proc)
            log: list[str] = []
            saw_progress = False
            try:
                for line in proc.stdout:
                    line = ANSI_RE.sub("", line).rstrip()
                    if not line:
                        continue
                    log = (log + [line])[-40:]
                    frac = parse_progress(line)
                    if frac is not None:
                        saw_progress = True
                        if on_progress is not None:
                            on_progress(frac)
                rc = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
            if cancelled is not None and cancelled():
                raise YouTubeError("cancelled", "error")
            if rc == 0:
                break
            text = "\n".join(log)
            low = ANSI_RE.sub("", text).lower()
            media_403 = any(m in low for m in _MEDIA_403)
            if cookie_args and _cookie_error(text):
                # unreadable cookies must not block the download: drop and retry
                cookie_args = []
                cmd = build_cmd()
                continue
            if transient_tries == 0 and (media_403 or (not saw_progress and _is_transient(text))):
                # A fresh yt-dlp process re-extracts a fresh signed URL and
                # --continue resumes the .part file instead of restarting.
                transient_tries += 1
                time.sleep(RETRY_BACKOFF_S)
                continue
            reason = "bot_check" if _is_bot_check(text) else ""
            raise YouTubeError(failure_message(text), "error", reason=reason)
    try:
        entries = list(dest.iterdir())
    except OSError:
        entries = []
    files = []
    for p in entries:
        if not p.is_file() or p.name.endswith((".part", ".ytdl")):
            continue
        try:
            if p.stat().st_size > 0:
                files.append(p)
        except OSError:
            continue
    if not files:
        raise YouTubeError("the download produced no media file", "error")
    out = max(files, key=lambda p: p.stat().st_size)
    if on_progress is not None:
        on_progress(1.0)
    return out

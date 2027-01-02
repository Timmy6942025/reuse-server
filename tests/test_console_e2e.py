"""Browser-level end-to-end tests for the web console (web/index.html).

Drives the real page against `web/dev_server.py --stub` in headless Chrome
through the DevTools protocol. The CDP client is a tiny stdlib WebSocket
implementation, so no extra dependency is needed; the tests skip cleanly when
Chrome/Chromium is not installed (set REUSE_CHROME to point at a binary).

No network and no GPU: the stub server fakes the batch walker and YouTube,
and Chrome's resolver is pointed at nothing except 127.0.0.1.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
# 24 ticks per file: 0.06 s gives a 1.44 s file, comfortably longer than the
# page's 500 ms batch poll so pause/stop/reload clicks land mid-file even on a
# loaded CI runner (0.02 s left only a ~0.48 s window and flaked).
STUB_TICK = "0.06"
# Mid-file actions (pause after the first file, reload a single running job)
# need a window wide enough to land even on a heavily loaded CI runner.
SLOW_STUB_TICK = "0.2"


def find_chrome() -> str | None:
    env = os.environ.get("REUSE_CHROME") or os.environ.get("CHROME_PATH") or os.environ.get("CHROME_BIN")
    if env and Path(env).is_file():
        return env
    candidates: list[str] = []
    if sys.platform == "darwin":
        candidates += [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            str(Path.home() / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ]
    elif sys.platform.startswith("win"):
        bases = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                 os.environ.get("LOCALAPPDATA")]
        rels = ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe",
                "Chromium/Application/chrome.exe"]
        for base in bases:
            if base:
                candidates += [str(Path(base) / rel) for rel in rels]
    else:
        for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                     "microsoft-edge", "brave-browser"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


CHROME = find_chrome()
pytestmark = pytest.mark.skipif(CHROME is None, reason="Chrome/Chromium not installed")


# ---------------------------------------------------------------- tiny CDP client
class _WS:
    """Minimal RFC 6455 client: text frames, ping/pong, close. No extensions."""

    def __init__(self, url: str, timeout: float = 15):
        if not url.startswith("ws://"):
            raise ValueError(f"unsupported websocket url: {url}")
        hostport, _, path = url[5:].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port or 80)), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               f"Sec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("websocket handshake closed")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError(f"websocket handshake failed: {head[:200]!r}")
        self.buf = rest

    def _read(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise RuntimeError("websocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x80 | opcode])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv(self) -> str:
        frames = []
        while True:
            b1, b2 = self._read(2)
            fin = b1 & 0x80
            opcode = b1 & 0x0F
            masked = b2 & 0x80
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if masked else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                raise RuntimeError("websocket closed by peer")
            frames.append(payload)
            if fin:
                return b"".join(frames).decode("utf-8")

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


class CDP:
    def __init__(self, ws_url: str):
        self.ws = _WS(ws_url)
        self.next_id = 0
        self.pending: dict[int, dict] = {}
        self.events: list[dict] = []
        self.dialogs = 0
        self.target_id = ""

    def _send_raw(self, method: str, params: dict | None = None) -> int:
        self.next_id += 1
        mid = self.next_id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        return mid

    def _handle(self, msg: dict) -> None:
        if "id" in msg:
            self.pending[msg["id"]] = msg
            return
        if msg.get("method") == "Page.javascriptDialogOpening":
            self.dialogs += 1
            self._send_raw("Page.handleJavaScriptDialog", {"accept": True})
        self.events.append(msg)

    def call(self, method: str, params: dict | None = None, timeout: float = 20) -> dict:
        mid = self._send_raw(method, params)
        deadline = time.time() + timeout
        while mid not in self.pending:
            if time.time() > deadline:
                raise TimeoutError(f"CDP {method} timed out")
            self._handle(json.loads(self.ws.recv()))
        msg = self.pending.pop(mid)
        if "error" in msg:
            raise RuntimeError(f"CDP {method} failed: {msg['error']}")
        return msg.get("result", {})

    def eval(self, expr: str, timeout: float = 20):
        r = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True,
                                           "returnByValue": True, "userGesture": True},
                      timeout=timeout)
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error: {r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    def wait_event(self, method: str, timeout: float = 15) -> dict:
        deadline = time.time() + timeout
        while True:
            for i, ev in enumerate(self.events):
                if ev.get("method") == method:
                    return self.events.pop(i)
            if time.time() > deadline:
                raise TimeoutError(f"event {method} timed out")
            self._handle(json.loads(self.ws.recv()))

    def clear_events(self) -> None:
        self.events.clear()

    def close(self) -> None:
        self.ws.close()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _http_json(url: str, timeout: float = 5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_for(cdp: CDP, expr: str, timeout: float = 30, desc: str | None = None, interval: float = 0.05):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            v = cdp.eval(expr)
            if v:
                return v
            last = v
        except Exception as e:  # navigation in flight, context destroyed, ...
            last = repr(e)
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {desc or expr} (last={last!r})")


class Browser:
    def __init__(self, chrome: str, profile_dir: Path):
        self.port = _free_port()
        self.profile = profile_dir
        self.profile.mkdir(parents=True, exist_ok=True)
        log_path = self.profile / "chrome.log"
        args = [
            chrome, "--headless=new", f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile}", "--no-first-run", "--no-default-browser-check",
            "--disable-gpu", "--disable-extensions", "--disable-background-networking",
            "--disable-sync", "--disable-translate", "--mute-audio", "--hide-scrollbars",
            "--disable-background-timer-throttling", "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding", "--window-size=1280,900",
            "--disable-features=CalculateNativeWinOcclusion,Translate,MediaRouter,OptimizationHints",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
            "about:blank",
        ]
        if sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
            args.insert(1, "--no-sandbox")
        self.log = open(log_path, "wb")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=self.log)
        deadline = time.time() + 20
        version = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log.flush()
                tail = log_path.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"Chrome exited early: {tail}")
            try:
                version = _http_json(f"http://127.0.0.1:{self.port}/json/version", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        if not version:
            raise RuntimeError("Chrome DevTools endpoint never came up")
        self.browser_ws = CDP(version["webSocketDebuggerUrl"])
        self.tabs: list[CDP] = []

    def new_tab(self, url: str = "about:blank") -> CDP:
        tid = self.browser_ws.call("Target.createTarget", {"url": url})["targetId"]
        deadline = time.time() + 10
        ws_url = None
        while time.time() < deadline:
            for t in _http_json(f"http://127.0.0.1:{self.port}/json/list"):
                if t.get("id") == tid and t.get("webSocketDebuggerUrl"):
                    ws_url = t["webSocketDebuggerUrl"]
                    break
            if ws_url:
                break
            time.sleep(0.05)
        if not ws_url:
            raise RuntimeError("new tab has no DevTools websocket")
        cdp = CDP(ws_url)
        cdp.target_id = tid
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("DOM.enable")
        self.tabs.append(cdp)
        return cdp

    def close_tab(self, cdp: CDP) -> None:
        try:
            self.browser_ws.call("Target.closeTarget", {"targetId": cdp.target_id})
        except Exception:
            pass
        cdp.close()
        if cdp in self.tabs:
            self.tabs.remove(cdp)

    def close(self) -> None:
        for t in list(self.tabs):
            try:
                t.close()
            except Exception:
                pass
        try:
            self.browser_ws.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            self.log.close()
        except Exception:
            pass


def open_page(browser: Browser, url: str) -> CDP:
    cdp = browser.new_tab("about:blank")
    cdp.clear_events()
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=30)
    wait_for(cdp, "document.readyState === 'complete' && !!document.querySelector('#run')", timeout=30)
    return cdp


def reload_page(cdp: CDP) -> None:
    cdp.clear_events()
    cdp.call("Page.reload", {"ignoreCache": True})
    cdp.wait_event("Page.loadEventFired", timeout=30)
    wait_for(cdp, "document.readyState === 'complete' && !!document.querySelector('#run')", timeout=30)


_KEYS = {
    "Enter": (13, "\r", "Enter"),
    " ": (32, " ", "Space"),
    "Escape": (27, "", "Escape"),
    "ArrowDown": (40, "", "ArrowDown"),
    "ArrowUp": (38, "", "ArrowUp"),
}


def press_key(cdp: CDP, key: str, modifiers: int = 0) -> None:
    vk, text, code = _KEYS[key]
    params = {"key": key, "code": code, "windowsVirtualKeyCode": vk,
              "nativeVirtualKeyCode": vk, "modifiers": modifiers}
    cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "text": text, **params})
    cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", **params})


class Console:
    def __init__(self, base: str, browser: Browser, cdp: CDP, tmp_path: Path):
        self.base = base
        self.browser = browser
        self.cdp = cdp
        self.tmp = tmp_path
        self._n = 0

    def eval(self, expr: str, timeout: float = 20):
        return self.cdp.eval(expr, timeout=timeout)

    def wait(self, expr: str, timeout: float = 30, desc: str | None = None):
        return wait_for(self.cdp, expr, timeout=timeout, desc=desc)

    def wav(self, name: str, seconds: float = 0.3) -> Path:
        self._n += 1
        path = self.tmp / name
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x00\x00" * int(8000 * seconds))
        path.write_bytes(buf.getvalue())
        return path

    def upload(self, *paths: Path, cdp: CDP | None = None) -> None:
        target = cdp or self.cdp
        obj = target.call("Runtime.evaluate", {"expression": "document.querySelector('#file')"})["result"]["objectId"]
        target.call("DOM.setFileInputFiles", {"files": [str(p) for p in paths], "objectId": obj})

    def click(self, selector: str, cdp: CDP | None = None) -> None:
        target = cdp or self.cdp
        target.eval(f"document.querySelector({json.dumps(selector)}).click()")

    def start(self, cdp: CDP | None = None) -> None:
        target = cdp or self.cdp
        wait_for(target, "document.querySelector('#run').disabled === false", timeout=30)
        target.eval("document.querySelector('#run').click()")

    def fill(self, selector: str, value: str) -> None:
        self.eval(f"""(() => {{
          const el = document.querySelector({json.dumps(selector)});
          el.focus();
          el.value = {json.dumps(value)};
          el.dispatchEvent(new Event('input', {{bubbles: true}}));
          return el.value;
        }})()""")

    def reload(self) -> None:
        reload_page(self.cdp)

    def yt_open(self) -> None:
        """Open the YouTube paste panel without racing its auto-tuck.

        Loading a downloaded file calls ytOpen(false); clicking the toggle while
        the panel is already open would close it instead, so only click when it
        is closed.
        """
        self.eval("(() => { const w = document.querySelector('#ytWrap'); "
                  "if (w.dataset.open !== 'true') document.querySelector('#ytToggle').click(); return true; })()")
        self.wait("document.querySelector('#ytWrap').dataset.open === 'true'", timeout=30)


@pytest.fixture(scope="module")
def stub_server(tmp_path_factory):
    port = _free_port()
    log_path = tmp_path_factory.mktemp("stub") / "server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, str(WEB / "dev_server.py"), "--stub", "--port", str(port),
         "--stub-tick", STUB_TICK],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=log)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(f"stub server exited: {log_path.read_text(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(base + "/store", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        log.flush()
        raise RuntimeError(f"stub server never came up: {log_path.read_text(errors='replace')[-2000:]}")
    yield base
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    log.close()


@pytest.fixture(scope="module")
def fast_stub_server(tmp_path_factory):
    port = _free_port()
    log_path = tmp_path_factory.mktemp("faststub") / "server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, str(WEB / "dev_server.py"), "--stub", "--port", str(port),
         "--stub-tick", "0.001"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=log)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(f"fast stub server exited: {log_path.read_text(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(base + "/store", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        log.flush()
        raise RuntimeError(f"fast stub server never came up: {log_path.read_text(errors='replace')[-2000:]}")
    yield base
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    log.close()


@pytest.fixture(scope="module")
def slow_stub_server(tmp_path_factory):
    port = _free_port()
    log_path = tmp_path_factory.mktemp("slowstub") / "server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, str(WEB / "dev_server.py"), "--stub", "--port", str(port),
         "--stub-tick", SLOW_STUB_TICK],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=log)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(f"slow stub server exited: {log_path.read_text(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(base + "/store", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        log.flush()
        raise RuntimeError(f"slow stub server never came up: {log_path.read_text(errors='replace')[-2000:]}")
    yield base
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    log.close()


@pytest.fixture
def browser(tmp_path):
    b = Browser(CHROME, tmp_path / "profile")
    try:
        yield b
    finally:
        b.close()


@pytest.fixture(scope="module")
def split_stub_server(tmp_path_factory):
    """A server with a tiny group budget: every file needs its own container."""
    port = _free_port()
    log_path = tmp_path_factory.mktemp("splitstub") / "server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, str(WEB / "dev_server.py"), "--stub", "--port", str(port),
         "--stub-tick", "0.001"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=log,
        env={**os.environ, "REUSE_BATCH_MB": "0.001"})
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(f"split stub server exited: {log_path.read_text(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(base + "/store", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        log.flush()
        raise RuntimeError(f"split stub server never came up: {log_path.read_text(errors='replace')[-2000:]}")
    yield base
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    log.close()


@pytest.fixture
def console(stub_server, browser, tmp_path):
    cdp = open_page(browser, stub_server + "/")
    wait_for(cdp, "document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    wait_for(cdp, "document.querySelector('#ytUrl').disabled === false", timeout=30)
    return Console(stub_server, browser, cdp, tmp_path)


@pytest.fixture
def split_console(split_stub_server, browser, tmp_path):
    cdp = open_page(browser, split_stub_server + "/")
    wait_for(cdp, "document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    wait_for(cdp, "document.querySelector('#ytUrl').disabled === false", timeout=30)
    return Console(split_stub_server, browser, cdp, tmp_path)


@pytest.fixture
def fast_console(fast_stub_server, browser, tmp_path):
    cdp = open_page(browser, fast_stub_server + "/")
    wait_for(cdp, "document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    wait_for(cdp, "document.querySelector('#ytUrl').disabled === false", timeout=30)
    return Console(fast_stub_server, browser, cdp, tmp_path)


@pytest.fixture
def slow_console(slow_stub_server, browser, tmp_path):
    cdp = open_page(browser, slow_stub_server + "/")
    wait_for(cdp, "document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    wait_for(cdp, "document.querySelector('#ytUrl').disabled === false", timeout=30)
    return Console(slow_stub_server, browser, cdp, tmp_path)


def _batch_status(base: str, batch_id: str) -> dict:
    return _http_json(f"{base}/batch/{batch_id}")


IDB_QUEUE_READY = """new Promise((resolve) => {
  const rq = indexedDB.open('reuse', 1);
  rq.onupgradeneeded = () => rq.result.createObjectStore('files');
  rq.onsuccess = () => {
    const keys = rq.result.transaction('files').objectStore('files').getAllKeys();
    keys.onsuccess = () => resolve(keys.result.filter(k => String(k).startsWith('q:')).length >= 3);
    keys.onerror = () => resolve(false);
  };
  rq.onerror = () => resolve(false);
})"""


# ---------------------------------------------------------------- flows
def test_multi_file_upload_runs_batch_with_per_row_results(console):
    assert console.eval("document.body.innerText.includes('or select a whole folder')") is False
    assert console.eval("document.documentElement.outerHTML.includes('or select a whole folder')") is False
    assert console.eval("document.querySelector('#ytToggle').textContent") == "or upload from YouTube"
    files = [console.wav("alpha.wav"), console.wav("beta.wav"), console.wav("gamma.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.wait("document.querySelector('#queuePanel').hidden === false")
    assert console.eval("document.body.innerText.includes('or select a whole folder')") is False

    console.start()
    console.wait("document.querySelector('#batchStrip').hidden === false")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 3", timeout=10)

    links = console.eval("[...document.querySelectorAll('#queueList .q-dl')].map(a => "
                         "({href: a.getAttribute('href'), download: a.getAttribute('download')}))")
    assert len(links) == 3
    for link in links:
        assert link["href"].startswith("blob:")
        assert ".enhanced." in link["download"]
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=10)
    console.wait("document.querySelector('#batchMeta').textContent.includes('3 enhanced')", timeout=10)
    console.wait("document.querySelector('#batchDownload').getAttribute('aria-disabled') === 'false'", timeout=10)
    assert console.eval("document.querySelector('#run').classList.contains('stop')") is False
    # the Activity panel settles on done/100% instead of freezing on the last poll
    console.wait("document.querySelector('#stage').textContent === 'done'", timeout=10)
    console.wait("document.querySelector('#meterPct').textContent === '100%'", timeout=10)
    detail = console.eval("document.querySelector('#stageDetail').textContent")
    assert "3 files" in detail and "3 enhanced" in detail, detail


def test_reorder_queued_items_with_keyboard_and_persist_across_reload(console):
    files = [console.wav("one.wav"), console.wav("two.wav"), console.wav("three.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    names = "[...document.querySelectorAll('#queueList .q-name')].map(e => e.textContent).join(',')"
    assert console.eval(names) == "one.wav,two.wav,three.wav"
    assert console.eval("document.querySelector('.q-move[data-move=\"0\"][data-dir=\"-1\"]').disabled") is True
    assert console.eval("document.querySelector('.q-move[data-move=\"2\"][data-dir=\"1\"]').disabled") is True

    # keyboard: focus the first row's down button and press Enter
    console.eval("document.querySelector('.q-move[data-move=\"0\"][data-dir=\"1\"]').focus()")
    press_key(console.cdp, "Enter")
    console.wait(names + " === 'two.wav,one.wav,three.wav'")
    assert console.eval("document.activeElement && document.activeElement.getAttribute('aria-label')") == \
        "Move one.wav down"

    # pointer: move the last row up
    console.click('.q-move[data-move="2"][data-dir="-1"]')
    console.wait(names + " === 'two.wav,three.wav,one.wav'")
    saved = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).items.map(i => i.name)")
    assert saved == ["two.wav", "three.wav", "one.wav"]
    console.wait(IDB_QUEUE_READY, timeout=10)

    console.reload()
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    assert console.eval(names) == "two.wav,three.wav,one.wav"

    console.start()
    console.wait("document.querySelector('#batchStrip').hidden === false")
    console.wait("(() => { try { return JSON.parse(localStorage.getItem('reuseQueue')).batch.id; } "
                 "catch { return null; } })()")
    batch_id = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    st = _batch_status(console.base, batch_id)
    assert [f["name"] for f in st["files"]] == ["two.wav", "three.wav", "one.wav"]


def test_youtube_paste_box_enter_quality_buttons_and_single_video_queues(console):
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=30)
    assert console.eval("document.querySelector('#ytChoice').inert") is False
    assert console.eval("document.querySelector('#ytVideo').textContent.trim()") == "Video · MP4"
    assert console.eval("document.querySelector('#ytAudio').textContent.trim()") == "Audio only"

    console.wait("document.querySelector('#ytAudio').disabled === false", timeout=30)
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1", timeout=30)
    status = console.eval("document.querySelector('#ytStatus').textContent")
    assert "added" in status and "audio only" in status
    console.wait("document.querySelector('#queueList .q-item .q-yt') !== null", timeout=30)
    console.wait("document.querySelector('#queueList .q-state') && "
                 "document.querySelector('#queueList .q-state').textContent === 'queued'", timeout=30)
    assert console.eval("document.querySelector('#queueList .q-name').textContent") == "Stub video dQw4w9WgXcQ"

    # the paste panel tucks away once the download lands as the loaded file; reopen for the video
    # (only when it is closed: the tuck is asynchronous and may not have happened yet)
    console.yt_open()
    console.fill("#ytUrl", "https://youtu.be/abcdefghijk")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=30)
    console.wait("document.querySelector('#ytVideo').disabled === false", timeout=30)
    console.click("#ytVideo")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2", timeout=30)
    assert "video · MP4" in console.eval("document.querySelector('#ytStatus').textContent")
    console.wait("document.querySelector('#outfmt').value === 'mp4'", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-state').length === 2 && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=30)


def test_youtube_playlist_select_entries_add_to_queue_and_batch_ingest(console):
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'")
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 3")
    assert console.eval("document.querySelector('#ytCount').textContent") == "3 of 3 selected · 6:00"
    assert console.eval("document.querySelector('#ytQueue').textContent") == "Add 3 to queue"

    console.click('#ytList input[data-i="1"]')
    console.wait("document.querySelector('#ytCount').textContent.startsWith('2 of 3 selected')")
    assert console.eval("document.querySelector('#ytQueue').textContent") == "Add 2 to queue"

    console.click("#ytQueue")
    status = console.eval("document.querySelector('#ytStatus').textContent")
    assert "added 2 from Stub playlist to the queue" in status
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.wait("document.querySelectorAll('#queueList .q-state').length === 2 && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=10)
    names = console.eval("[...document.querySelectorAll('#queueList .q-name')].map(e => e.textContent)")
    assert names == ["Stub track 1", "Stub track 3"]

    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 2", timeout=10)
    console.wait("document.querySelector('#receipt').textContent.includes('2 enhanced')", timeout=10)


def test_youtube_playlist_keyboard_navigation_toggles_and_shift_selects(console):
    SHIFT = 8  # CDP Input.dispatchKeyEvent modifier bit
    states = "[...document.querySelectorAll('#ytList input[type=checkbox]')].map(b => b.checked)"
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'")
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 3")

    # the first row receives focus, so arrows work without clicking
    assert console.eval("document.activeElement.dataset.i") == "0"
    # plain arrows move the cursor without changing the selection
    press_key(console.cdp, "ArrowDown")
    assert console.eval("document.activeElement.dataset.i") == "1"
    assert console.eval("document.querySelector('#ytCount').textContent") == "3 of 3 selected · 6:00"
    # Enter toggles the focused row
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytCount').textContent === '2 of 3 selected · 4:00'")
    assert console.eval(states) == [True, False, True]
    assert console.eval("document.querySelector('#ytQueue').textContent") == "Add 2 to queue"
    press_key(console.cdp, "Enter")
    console.wait("document.querySelectorAll('#ytList input:checked').length === 3")

    # ArrowUp at the top clamps; Enter toggles rows without moving
    press_key(console.cdp, "ArrowUp")
    assert console.eval("document.activeElement.dataset.i") == "0"
    press_key(console.cdp, "ArrowDown")
    press_key(console.cdp, "ArrowDown")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytCount').textContent === '2 of 3 selected · 3:00'")
    assert console.eval(states) == [True, True, False]
    press_key(console.cdp, "ArrowUp")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytCount').textContent === '1 of 3 selected · 1:00'")
    assert console.eval(states) == [True, False, False]

    # Shift+Down extends the range from the cursor; Shift+Up shrinks it back
    press_key(console.cdp, "ArrowDown", SHIFT)
    assert console.eval("document.activeElement.dataset.i") == "2"
    assert console.eval(states) == [True, True, True]
    assert console.eval("document.querySelector('#ytCount').textContent") == "3 of 3 selected · 6:00"
    press_key(console.cdp, "ArrowUp", SHIFT)
    assert console.eval("document.activeElement.dataset.i") == "1"
    assert console.eval(states) == [True, True, False]
    press_key(console.cdp, "ArrowUp", SHIFT)
    assert console.eval("document.activeElement.dataset.i") == "0"
    assert console.eval(states) == [True, True, False]

    # plain arrow resets the range anchor; Enter toggles only the focused row
    press_key(console.cdp, "ArrowDown")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytCount').textContent === '1 of 3 selected · 1:00'")
    assert console.eval(states) == [True, False, False]


def test_youtube_bot_check_offers_native_setup_and_builds_it(console):
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/watch?v=botcheck")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=30)
    console.wait("document.querySelector('#ytAudio').disabled === false", timeout=30)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytSetup').hidden === false", timeout=30)
    assert "one click" in console.eval("document.querySelector('#ytSetupNote').textContent")
    console.wait("document.querySelector('#ytStatus').textContent.includes('prove it is human')", timeout=30)
    assert "prove it is human" in console.eval("document.querySelector('#ytStatus').textContent")
    console.click("#ytSetupBtn")
    # the setup row hides before checkYouTube() finishes, so wait for the status
    # text itself instead of asserting immediately after the panel hides
    console.wait("document.querySelector('#ytSetup').hidden === true && "
                 "document.querySelector('#ytStatus').textContent.includes('native YouTube downloader ready')",
                 timeout=30)
    assert "native YouTube downloader ready" in console.eval(
        "document.querySelector('#ytStatus').textContent")


def test_reload_mid_batch_reattaches(console):
    files = [console.wav("r1.wav"), console.wav("r2.wav"), console.wav("r3.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#batchStrip').hidden === false")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length >= 1", timeout=15)
    console.wait("document.querySelector('#run').classList.contains('stop')")

    console.reload()
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=10)
    console.wait("document.querySelector('#batchStrip').hidden === false", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 3", timeout=10)
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=10)
    assert console.eval("document.querySelector('#tabNotice').hidden") is True


def test_retry_failed_requeues_and_keeps_results(console):
    files = [console.wav("fail-a.wav"), console.wav("fail-b.wav"), console.wav("ok-c.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 1 && "
                 "document.querySelectorAll('#queueList .q-item.error').length === 2", timeout=20)
    console.wait("document.querySelector('#batchRetry').hidden === false")
    assert console.eval("document.querySelector('#batchRetry').textContent") == "Retry failed (2)"
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 1", timeout=10)
    console.wait("document.querySelector('#toast').textContent.includes('2 of 3 files failed')", timeout=10)

    console.click("#batchRetry")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 3", timeout=10)
    console.wait("document.querySelector('#receipt').textContent.includes('2 enhanced')", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.error').length") == 0


def test_failure_breaker_pauses_after_three_failures(console):
    files = [console.wav("fail-1.wav"), console.wav("fail-2.wav"),
             console.wav("fail-3.wav"), console.wav("good-4.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 4")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.error').length === 3", timeout=20)
    console.wait("document.querySelector('#toast').textContent.includes('Stopped after 3 files failed in a row')",
                 timeout=10)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.done').length") == 0
    assert console.eval("document.querySelectorAll('#queueList .q-item.cancelled').length") == 1
    assert console.eval("document.querySelector('#batchRetry').hidden") is False
    assert console.eval("document.querySelector('#batchRetry').textContent") == "Retry failed (3)"
    assert "stopped" in console.eval("document.querySelector('#batchMeta').textContent")


def test_stop_cancels_running_batch(console):
    files = [console.wav("s1.wav"), console.wav("s2.wav"), console.wav("s3.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length >= 1", timeout=10)
    console.wait("document.querySelector('#run').classList.contains('stop')")
    console.start()  # Stop
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item.cancelled').length >= 1", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.running').length") == 0
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 0
    assert console.eval("document.querySelector('#batchMeta').textContent") == "stopped"
    batch_id = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    deadline = time.time() + 5
    st = {}
    while time.time() < deadline:
        st = _batch_status(console.base, batch_id)
        if st.get("stage") == "cancelled":
            break
        time.sleep(0.05)
    assert st.get("stage") == "cancelled", st


def test_pause_resume_batch_path(slow_console):
    console = slow_console
    files = [console.wav(f"p{i}.wav") for i in range(1, 5)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 4", timeout=30)
    # Files run one at a time (SLOW_STUB_TICK = 0.2 -> 4.8 s each), so the
    # window between "1 done" and "2 done" is wide even on a loaded runner.
    # Click pause in-page the moment the first row turns done.
    console.eval("""(() => {
      window.__pausedWhenDone = null;
      const list = document.querySelector('#queueList');
      const check = () => {
        const done = list.querySelectorAll('.q-item.done').length;
        const running = list.querySelectorAll('.q-item.running').length;
        if (done === 1 && running >= 1 && document.querySelector('#queuePause').hidden === false) {
          window.__pausedWhenDone = { done, running };
          document.querySelector('#queuePause').click();
          obs.disconnect();
        }
      };
      const obs = new MutationObserver(check);
      obs.observe(list, { subtree: true, childList: true, attributes: true });
      check();
    })()""")
    console.start()
    console.wait("document.querySelector('#queuePause').hidden === false", timeout=30)
    console.wait("window.__pausedWhenDone !== null", timeout=30)
    console.wait("document.querySelector('#queuePause').textContent === 'resume'", timeout=30)
    console.wait("document.querySelector('#queuePausedTag').textContent === 'paused'", timeout=30)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=30)
    assert console.eval("document.querySelectorAll('#queueList .q-item.done').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.running').length") == 0
    assert "paused" in console.eval("document.querySelector('#batchMeta').textContent")
    assert console.eval("document.querySelectorAll('#queueList .q-dl').length") == 2
    batch_id = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    st = _batch_status(console.base, batch_id)
    assert st["stage"] == "cancelled"
    assert [f["status"] for f in st["files"]] == ["done", "done", "cancelled", "cancelled"]

    console.click("#queuePause")
    console.wait("document.querySelector('#queuePause').textContent === 'pause'", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 4", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 4", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('2 enhanced')", timeout=30)


def test_pause_survives_reload_and_resume_continues(console):
    files = [console.wav(f"pr{i}.wav") for i in range(1, 5)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 4")
    console.start()
    console.wait("document.querySelector('#queuePause').hidden === false")
    console.wait("(() => { if (document.querySelectorAll('#queueList .q-item.done').length !== 1 || "
                 "document.querySelectorAll('#queueList .q-item.running').length !== 1) return false; "
                 "document.querySelector('#queuePause').click(); return true; })()", timeout=15)
    console.wait("document.querySelector('#queuePause').textContent === 'resume'")
    console.wait("document.querySelector('#queuePausedTag').textContent === 'paused'", timeout=15)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.done').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2

    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.running').length") == 0
    assert console.eval("document.querySelector('#queuePause').hidden") is False
    assert console.eval("document.querySelector('#queuePause').textContent") == "resume"
    assert console.eval("document.querySelector('#queuePausedTag').textContent") == "paused"
    assert console.eval("document.querySelector('#run').classList.contains('stop')") is False
    saved = console.eval("JSON.parse(localStorage.getItem('reuseQueue'))")
    assert saved.get("paused") is True and "batch" not in saved
    time.sleep(0.8)  # paused items must not auto-start
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2
    assert console.eval("document.querySelector('#run').classList.contains('stop')") is False

    console.click("#queuePause")
    console.wait("document.querySelector('#queuePause').textContent === 'pause'")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 2", timeout=10)


def test_pause_with_one_left_resumes_single_job_and_zip_includes_it(console):
    files = [console.wav(f"ps{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#queuePause').hidden === false")
    console.wait("(() => { if (document.querySelectorAll('#queueList .q-item.done').length !== 1 || "
                 "document.querySelectorAll('#queueList .q-item.running').length !== 1) return false; "
                 "document.querySelector('#queuePause').click(); return true; })()", timeout=15)
    console.wait("document.querySelector('#queuePause').textContent === 'resume'")
    console.wait("document.querySelector('#queuePausedTag').textContent === 'paused'", timeout=15)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.done').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 1
    assert console.eval("document.querySelectorAll('#queueList .q-dl').length") == 2

    console.click("#queuePause")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 3", timeout=10)
    console.wait("document.querySelector('#batchMeta').textContent.includes('3/3 done')", timeout=10)
    assert console.eval("document.querySelector('#batchDownload').getAttribute('aria-disabled')") == "false"

    console.eval("""(() => {
      window.__zipBlob = null; window.__zipName = '';
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () { window.__zipName = this.download; };
    })()""")
    console.click("#batchDownload")
    console.wait("window.__zipBlob !== null", timeout=10)
    names = console.eval("""(async () => {
      const buf = new Uint8Array(await window.__zipBlob.arrayBuffer());
      const dv = new DataView(buf.buffer);
      const out = [];
      let off = 0;
      while (off + 30 <= buf.length && dv.getUint32(off, true) === 0x04034b50) {
        const size = dv.getUint32(off + 18, true);
        const nlen = dv.getUint16(off + 26, true), elen = dv.getUint16(off + 28, true);
        out.push(new TextDecoder().decode(buf.subarray(off + 30, off + 30 + nlen)));
        off += 30 + nlen + elen + size;
      }
      return out;
    })()""")
    assert names == ["ps1.enhanced.wav", "ps2.enhanced.wav", "ps3.enhanced.wav"]
    assert console.eval("window.__zipName").startswith("reuse-batch-")
    assert console.eval("window.__zipName").endswith(".zip")


def test_pause_reload_single_resume_downloads_and_zips(console):
    files = [console.wav(f"prl{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#queuePause').hidden === false")
    console.wait("(() => { if (document.querySelectorAll('#queueList .q-item.done').length !== 1 || "
                 "document.querySelectorAll('#queueList .q-item.running').length !== 1) return false; "
                 "document.querySelector('#queuePause').click(); return true; })()", timeout=15)
    console.wait("document.querySelector('#queuePause').textContent === 'resume'")
    console.wait("document.querySelector('#queuePausedTag').textContent === 'paused'", timeout=15)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.done').length") == 2
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 1

    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 1
    assert console.eval("document.querySelector('#queuePause').textContent") == "resume"
    assert console.eval("document.querySelector('#queuePausedTag').textContent") == "paused"

    console.click("#queuePause")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 1", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 1", timeout=10)
    console.wait("document.querySelector('#batchMeta').textContent.includes('1/1 done')", timeout=10)
    assert console.eval("document.querySelector('#batchStrip').hidden") is False
    assert console.eval("document.querySelector('#batchDownload').getAttribute('aria-disabled')") == "false"
    assert console.eval("document.querySelector('#queueList .q-dl').getAttribute('download')") == "prl3.enhanced.wav"
    assert "stub" in console.eval("document.querySelector('#receipt').textContent")

    console.eval("""(() => {
      window.__zipBlob = null; window.__zipName = '';
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () { window.__zipName = this.download; };
    })()""")
    console.click("#batchDownload")
    console.wait("window.__zipBlob !== null", timeout=10)
    names = console.eval("""(async () => {
      const buf = new Uint8Array(await window.__zipBlob.arrayBuffer());
      const dv = new DataView(buf.buffer);
      const out = [];
      let off = 0;
      while (off + 30 <= buf.length && dv.getUint32(off, true) === 0x04034b50) {
        const size = dv.getUint32(off + 18, true);
        const nlen = dv.getUint16(off + 26, true), elen = dv.getUint16(off + 28, true);
        out.push(new TextDecoder().decode(buf.subarray(off + 30, off + 30 + nlen)));
        off += 30 + nlen + elen + size;
      }
      return out;
    })()""")
    assert names == ["prl3.enhanced.wav"]
    assert console.eval("window.__zipName").startswith("reuse-batch-")
    assert console.eval("window.__zipName").endswith(".zip")


def test_pause_resume_single_file_path(console):
    console.upload(console.wav("single-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://youtu.be/vidpause001")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytVideo")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.wait("document.querySelectorAll('#queueList .q-state').length === 1 && "
                 "document.querySelector('#queueList .q-state').textContent === 'queued'", timeout=10)
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    console.wait("document.querySelectorAll('#queueList .q-item.running').length === 1")
    console.click("#queuePause")
    console.wait("document.querySelector('#queuePause').textContent === 'resume'")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 1", timeout=15)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    console.wait("document.querySelector('#queuePausedTag').textContent === 'paused'")
    assert console.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 1
    assert console.eval("document.querySelectorAll('#queueList .q-item.running').length") == 0

    console.click("#queuePause")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    assert console.eval("document.querySelector('#download').getAttribute('aria-disabled')") == "false"


def test_second_tab_shows_notice_and_blocks_second_batch(console):
    other = open_page(console.browser, console.base + "/")
    wait_for(other, "document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    wait_for(other, "document.querySelector('#ytUrl').disabled === false", timeout=10)

    files_a = [console.wav("tab-a1.wav"), console.wav("tab-a2.wav"), console.wav("tab-a3.wav")]
    console.cdp.call("Page.bringToFront")  # background tabs decode previews slowly
    console.upload(*files_a)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")

    wait_for(other, "document.querySelector('#tabNotice').hidden === false", timeout=5)
    assert "Another tab is running a batch" in other.eval("document.querySelector('#tabNotice').textContent")

    other_files = [console.wav("tab-b1.wav"), console.wav("tab-b2.wav")]
    other.call("Page.bringToFront")
    console.upload(*other_files, cdp=other)
    wait_for(other, "document.querySelectorAll('#queueList .q-item').length === 2", timeout=5)
    wait_for(other, "document.querySelector('#run').disabled === false", timeout=10)
    other.eval("document.querySelector('#run').click()")
    wait_for(other, "document.querySelector('#toast').textContent.includes('Another tab is running a batch')",
             timeout=5)
    time.sleep(0.3)
    assert other.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2
    assert other.eval("document.querySelector('#run').classList.contains('stop')") is False

    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    wait_for(other, "document.querySelector('#tabNotice').hidden === true", timeout=10)
    wait_for(other, "document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    wait_for(other, "document.querySelectorAll('#queueList .q-dl').length === 2", timeout=10)


def test_closed_running_tab_keeps_guard_until_server_batch_finishes(console):
    other = open_page(console.browser, console.base + "/")
    wait_for(other, "document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    wait_for(other, "document.querySelector('#ytUrl').disabled === false", timeout=10)

    files_a = [console.wav(f"close-a{i}.wav") for i in range(1, 5)]
    console.cdp.call("Page.bringToFront")
    console.upload(*files_a)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 4")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    wait_for(other, "document.querySelector('#tabNotice').hidden === false", timeout=5)
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=10)
    batch_a = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    deadline = time.time() + 10
    st_a = {}
    while time.time() < deadline:
        st_a = _batch_status(console.base, batch_a)
        if st_a.get("stage") == "running":
            break
        time.sleep(0.05)
    assert st_a.get("stage") == "running", st_a

    console.browser.close_tab(console.cdp)
    time.sleep(0.5)
    assert other.eval("document.querySelector('#tabNotice').hidden") is False
    assert "Another tab is running a batch" in other.eval("document.querySelector('#tabNotice').textContent")

    other_files = [console.wav("close-b1.wav"), console.wav("close-b2.wav")]
    other.call("Page.bringToFront")
    console.upload(*other_files, cdp=other)
    wait_for(other, "document.querySelectorAll('#queueList .q-item').length === 2", timeout=5)
    wait_for(other, "document.querySelector('#run').disabled === false", timeout=10)
    other.eval("document.querySelector('#run').click()")
    wait_for(other, "document.querySelector('#toast').textContent.includes('Another tab is running a batch')", timeout=5)
    time.sleep(0.3)
    assert other.eval("document.querySelectorAll('#queueList .q-item.queued').length") == 2
    assert other.eval("document.querySelector('#run').classList.contains('stop')") is False
    st_a = _batch_status(console.base, batch_a)
    assert st_a["stage"] in ("queued", "running"), st_a
    assert other.eval("(() => { try { return JSON.parse(localStorage.getItem('reuseQueue')).batch || null; } catch { return null; } })()") is None

    deadline = time.time() + 15
    while time.time() < deadline:
        st_a = _batch_status(console.base, batch_a)
        if st_a["stage"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.1)
    assert st_a["stage"] == "done", st_a
    wait_for(other, "document.querySelector('#tabNotice').hidden === true", timeout=10)
    wait_for(other, "document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    wait_for(other, "document.querySelectorAll('#queueList .q-dl').length === 2", timeout=10)


def test_closed_tab_stale_record_retires_without_notice_flicker(console):
    other = open_page(console.browser, console.base + "/")
    wait_for(other, "document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    wait_for(other, "document.querySelector('#ytUrl').disabled === false", timeout=10)

    files_a = [console.wav(f"stale-a{i}.wav") for i in range(1, 4)]
    console.cdp.call("Page.bringToFront")
    console.upload(*files_a)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    wait_for(other, "document.querySelector('#tabNotice').hidden === false", timeout=5)
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=10)
    batch_a = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    deadline = time.time() + 10
    st_a = {}
    while time.time() < deadline:
        st_a = _batch_status(console.base, batch_a)
        if st_a.get("stage") == "running":
            break
        time.sleep(0.05)
    assert st_a.get("stage") == "running", st_a

    console.browser.close_tab(console.cdp)
    time.sleep(0.5)
    assert other.eval("document.querySelector('#tabNotice').hidden") is False

    deadline = time.time() + 15
    while time.time() < deadline:
        st_a = _batch_status(console.base, batch_a)
        if st_a["stage"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.1)
    assert st_a["stage"] == "done", st_a
    wait_for(other, "document.querySelector('#tabNotice').hidden === true", timeout=10)
    assert other.eval("localStorage.getItem('reuseActiveTab')") is None

    other.eval("""(() => {
      window.__staleGets = 0;
      const orig = window.fetch.bind(window);
      window.fetch = (u, o) => {
        if (String(u).includes('/batch/' + %s)) window.__staleGets++;
        return orig(u, o);
      };
    })()""" % json.dumps(batch_a))
    samples = []
    for _ in range(6):
        samples.append(other.eval("document.querySelector('#tabNotice').hidden"))
        time.sleep(0.5)
    assert samples == [True] * 6, samples
    assert other.eval("window.__staleGets") == 0
    assert other.eval("localStorage.getItem('reuseActiveTab')") is None


# ---------------------------------------------------------------- a11y / UX polish
def test_shortcuts_dialog_escape_and_focus_restore(console):
    assert console.eval("document.querySelector('#keysHelp').getAttribute('aria-label')") == "Keyboard shortcuts"
    assert "Meta+Enter" in console.eval("document.querySelector('#run').getAttribute('aria-keyshortcuts')")
    assert console.eval("document.querySelector('#play').getAttribute('aria-keyshortcuts')") == "Space"
    console.eval("document.querySelector('#keysHelp').focus()")
    console.click("#keysHelp")
    console.wait("document.querySelector('#keysDlg').open === true")
    text = console.eval("document.querySelector('#keysDlg').innerText").lower()
    assert "keyboard shortcuts" in text and "space" in text and "esc" in text
    press_key(console.cdp, "Escape")
    console.wait("document.querySelector('#keysDlg').open === false")
    assert console.eval("document.activeElement && document.activeElement.id") == "keysHelp"

    console.click("#historyToggle")
    console.wait("document.querySelector('#drawerHistory').classList.contains('open')")
    assert console.eval("document.querySelector('#runEmpty').hidden") is False
    assert console.eval("document.activeElement && document.activeElement.id") == "newRun"
    press_key(console.cdp, "Escape")
    console.wait("document.querySelector('#drawerHistory').classList.contains('open') === false")
    assert console.eval("document.activeElement && document.activeElement.id") == "historyToggle"

    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'")
    assert console.eval("document.activeElement && document.activeElement.id") == "ytUrl"
    console.eval("document.querySelector('#ytToggle').focus()")
    press_key(console.cdp, "Escape")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'false'")
    assert console.eval("document.activeElement && document.activeElement.id") == "ytToggle"


def test_queue_row_focus_falls_back_and_survives_batch_poll(console):
    files = [console.wav("focus-a.wav"), console.wav("focus-b.wav"), console.wav("focus-c.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.eval("document.querySelector('.q-x[data-q=\"2\"]').focus()")
    assert console.eval("document.activeElement.getAttribute('aria-label')") == "Remove focus-c.wav from queue"
    console.start()
    console.wait("document.querySelector('#batchStrip').hidden === false")
    console.wait("document.querySelectorAll('#queueList .q-item.queued').length === 3", timeout=10)
    assert console.eval("document.activeElement && document.activeElement.id") == "run"
    console.wait("document.querySelectorAll('#queueList .q-item.done').length >= 1", timeout=20)
    assert console.eval("document.activeElement && document.activeElement.id") == "run"
    console.click("#run")  # Stop
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)


def test_clear_and_queue_clear_restore_focus(console):
    console.upload(console.wav("clear-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.wait("document.querySelector('#run').disabled === false", timeout=10)
    console.eval("document.querySelector('#clear').focus()")
    console.click("#clear")
    console.wait("document.querySelector('#fileslot').classList.contains('show') === false")
    assert console.eval("document.activeElement && document.activeElement.id") == "file"

    files = [console.wav("qc-a.wav"), console.wav("qc-b.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.eval("document.querySelector('#queueClear').focus()")
    console.click("#queueClear")
    console.wait("document.querySelector('#queuePanel').hidden === true")
    assert console.eval("document.activeElement && document.activeElement.id") == "run"


def test_theme_toggle_persists_and_updates_meta(console):
    def state():
        return console.eval("""(() => {
          const root = document.documentElement;
          const dark = root.dataset.theme === 'dark';
          const meta = document.querySelector('meta[name="theme-color"]').getAttribute('content');
          const btn = document.querySelector('#theme');
          return { dark, meta, pressed: btn.getAttribute('aria-pressed'), label: btn.getAttribute('aria-label') };
        })()""")

    before = state()
    console.click("#theme")
    after = state()
    assert after["dark"] is (not before["dark"])
    assert after["pressed"] == str(after["dark"]).lower()
    assert after["label"] == ("Switch to light mode" if after["dark"] else "Switch to dark mode")
    assert after["meta"] == ("#0b0b0c" if after["dark"] else "#faf9f6")
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    persisted = state()
    assert persisted["dark"] is after["dark"]
    console.click("#theme")
    reverted = state()
    assert reverted["dark"] is before["dark"]


def test_narrow_viewport_long_names_and_many_queue_items(console):
    console.cdp.call("Emulation.setDeviceMetricsOverride", {
        "width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelector('#ytUrl').disabled === false", timeout=10)
    names = [f"a-very-long-recording-name-that-keeps-going-and-going-{i:02d}.wav" for i in range(10)]
    console.upload(*[console.wav(n) for n in names])
    console.wait("document.querySelectorAll('#queueList .q-item').length === 10")
    # Queue rows slide in with a transform, so a hit target measured mid-animation
    # can come back as 23.9999px; let the entrance animation settle and poll the
    # rect with a bounded timeout instead of sampling a single frame.
    console.wait("document.querySelectorAll('#queueList .q-item.q-enter').length === 0", timeout=10)
    console.wait("(() => { const b = document.querySelector('#queueList .q-x'); const r = b.getBoundingClientRect(); return r.width >= 24 && r.height >= 24; })()",
                 timeout=5, desc="queue .q-x hit area >= 24px at narrow viewport")
    assert console.eval("window.innerWidth") == 390
    assert console.eval("document.documentElement.scrollWidth <= window.innerWidth + 1") is True
    assert console.eval("document.querySelector('.panel').getBoundingClientRect().right <= window.innerWidth + 1") is True
    assert console.eval("(() => { const l = document.querySelector('#queueList'); return l.scrollHeight > l.clientHeight; })()") is True
    assert console.eval("(() => { const n = document.querySelector('#queueList .q-name'); return n.scrollWidth > n.clientWidth && n.title === " + json.dumps(names[0]) + "; })()") is True
    assert console.eval("document.querySelector('#fname').title") == names[0]
    assert console.eval("(() => { const b = document.querySelector('#queueList .q-x'); const r = b.getBoundingClientRect(); return r.width >= 24 && r.height >= 24; })()") is True
    assert console.eval("document.querySelector('#jobMeter').getAttribute('role')") == "progressbar"


def test_server_down_error_state(console):
    console.upload(console.wav("offline.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.wait("document.querySelector('#run').disabled === false", timeout=10)
    console.eval("window.fetch = () => Promise.reject(new TypeError('Failed to fetch'))")
    console.click("#run")
    console.wait("document.querySelector('#toast').textContent.includes('Could not reach the server')", timeout=10)
    assert console.eval("document.querySelector('#apiState').textContent") == "error"
    assert console.eval("document.querySelector('#apiState').classList.contains('err')") is True
    assert console.eval("document.querySelectorAll('#queueList .q-item.error').length") == 1
    assert console.eval("document.querySelector('#run').classList.contains('stop')") is False
    assert console.eval("document.querySelector('#run').disabled") is False
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=8)
    assert console.eval("document.querySelector('#apiState').classList.contains('err')") is False


# ---------------------------------------------------------------- motion system
def test_motion_reduced_motion_disables_animations(console):
    console.cdp.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    assert console.eval("window.matchMedia('(prefers-reduced-motion: reduce)').matches") is True
    assert console.eval("getComputedStyle(document.querySelector('.panel')).animationName") == "none"
    assert console.eval("getComputedStyle(document.querySelector('.empty-glyph .trace')).animationName") == "none"
    assert console.eval("getComputedStyle(document.querySelector('.empty-glyph .sweep')).animationName") == "none"
    files = [console.wav("rm-a.wav"), console.wav("rm-b.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    res = console.eval("""(() => {
      document.querySelector('#queueList .q-x[data-q="1"]').click();
      return {
        count: document.querySelectorAll('#queueList .q-item').length,
        leave: document.querySelector('#queueList .q-leave') !== null,
        anims: document.querySelectorAll('#queueList .q-item')[0].getAnimations().length,
      };
    })()""")
    assert res["count"] == 1 and res["leave"] is False and res["anims"] == 0
    console.eval("document.querySelector('#theme').click()")
    assert console.eval("document.documentElement.classList.contains('theme-anim')") is False
    console.cdp.call("Emulation.setEmulatedMedia", {"features": []})


def test_motion_queue_rows_enter_exit_and_reorder(console):
    console.cdp.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    files = [console.wav("mv-a.wav"), console.wav("mv-b.wav"), console.wav("mv-c.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    assert console.eval("document.querySelector('#queueList .q-item').dataset.qid") is not None
    leave = console.eval("""(() => {
      document.querySelector('#queueList .q-x[data-q="2"]').click();
      const el = document.querySelector('#queueList .q-leave');
      return { leave: !!el, cls: el ? el.className : '', anims: el ? el.getAnimations().length : 0 };
    })()""")
    assert leave["leave"] is True
    assert "q-leave" in leave["cls"] and "queued" not in leave["cls"]
    assert leave["anims"] >= 1
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2", timeout=5)
    moved = console.eval("""(() => {
      const first = document.querySelector('#queueList .q-item');
      const name = first.querySelector('.q-name').textContent;
      document.querySelector('.q-move[data-move="0"][data-dir="1"]').click();
      const rows = [...document.querySelectorAll('#queueList .q-item')];
      const el = rows.find((li) => li.querySelector('.q-name').textContent === name);
      return { idx: rows.indexOf(el), anims: el ? el.getAnimations().length : 0,
               names: rows.map((li) => li.querySelector('.q-name').textContent) };
    })()""")
    assert moved["idx"] == 1
    assert moved["anims"] >= 1
    assert moved["names"] == ["mv-b.wav", "mv-a.wav"]


def test_motion_theme_crossfade_copy_and_scope_swap(console):
    console.cdp.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    t = console.eval("""(() => {
      const root = document.documentElement;
      const before = root.dataset.theme === 'dark';
      document.querySelector('#theme').click();
      return { before, after: root.dataset.theme === 'dark',
               anim: root.classList.contains('theme-anim'),
               prop: getComputedStyle(document.body).transitionProperty };
    })()""")
    assert t["after"] is (not t["before"]) and t["anim"] is True
    assert "background-color" in t["prop"]
    console.wait("document.documentElement.classList.contains('theme-anim') === false", timeout=3)
    console.eval("document.querySelector('#theme').click()")
    console.wait("document.documentElement.classList.contains('theme-anim') === false", timeout=3)

    console.upload(console.wav("motion-one.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#copyReceipt').getAttribute('aria-disabled') === 'false'", timeout=20)
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=10)
    console.eval("Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => {} }, configurable: true })")
    console.eval("document.querySelector('#copyReceipt').click()")
    console.wait("document.querySelector('#copyLabel').textContent === 'Copied'", timeout=3)
    assert console.eval("document.querySelector('#copyReceipt').classList.contains('copied')") is True
    console.wait("document.querySelector('#copyLabel').textContent === 'Copy'", timeout=4)
    assert console.eval("document.querySelector('#copyReceipt').classList.contains('copied')") is False

    swap = console.eval("""(() => {
      const seg = document.querySelector('.ab .seg');
      const thumb = getComputedStyle(seg, '::before');
      document.querySelector('#tabIn').click();
      const scope = document.querySelector('#scope');
      return { display: getComputedStyle(seg).display, thumb: thumb.content,
               swap: scope.classList.contains('swap'),
               anims: document.querySelector('#wave').getAnimations().length,
               on: document.querySelector('#tabIn').classList.contains('on') };
    })()""")
    assert swap["display"] in ("grid", "inline-grid")
    assert swap["thumb"] not in ("none", "normal", "")
    assert swap["swap"] is True and swap["anims"] >= 1 and swap["on"] is True
    console.wait("document.querySelector('#scope').classList.contains('swap') === false", timeout=3)


def test_motion_busy_shimmer_and_youtube_checkbox(console):
    console.cdp.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    files = [console.wav("busy-a.wav"), console.wav("busy-b.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.running').length >= 1", timeout=10)
    busy = console.eval("""(() => {
      const fill = document.querySelector('#queueList .q-item.running .q-bar i');
      return {
        body: document.body.classList.contains('is-busy'),
        console: document.querySelector('#progress').classList.contains('busy'),
        shimmer: getComputedStyle(fill, '::after').content,
        stopAnim: getComputedStyle(document.querySelector('.stop-mark')).animationName,
      };
    })()""")
    assert busy["body"] is True and busy["console"] is True
    assert busy["shimmer"] not in ("none", "normal", "")
    assert busy["stopAnim"] == "stop-pulse"
    console.click("#run")  # Stop
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    assert console.eval("document.body.classList.contains('is-busy')") is False

    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'", timeout=5)
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=5)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'", timeout=5)
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 3", timeout=5)
    box = console.eval("""(() => {
      const cb = document.querySelector('#ytList input[type=checkbox]');
      const cs = getComputedStyle(cb);
      return { appearance: cs.appearance, bg: cs.backgroundImage,
               wrapAnim: getComputedStyle(document.querySelector('#ytListWrap')).animationName };
    })()""")
    assert box["appearance"] == "none"
    assert "data:image/svg+xml" in box["bg"]
    assert box["wrapAnim"] == "rise-in"


# ---------------------------------------------------------------- big playlists, error history, scope layout
def _tone_wav(path: Path, seconds: float = 1.0, freq: float = 440.0, sr: int = 8000) -> Path:
    frames = bytearray()
    for i in range(int(sr * seconds)):
        frames += struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / sr)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    path.write_bytes(buf.getvalue())
    return path


def test_youtube_playlist_of_120_downloads_is_bounded_restores_and_batches(fast_console):
    console = fast_console
    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'")
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL120&count=120")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'", timeout=10)
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 120", timeout=10)
    assert console.eval("document.querySelector('#ytCount').textContent").startswith("120 of 120 selected")

    console.eval("""(() => {
      window.__net = { post: 0, postMax: 0, poll: 0, pollMax: 0 };
      const orig = window.fetch.bind(window);
      window.fetch = async (url, opts = {}) => {
        const u = String(url);
        const method = (opts.method || 'GET').toUpperCase();
        const isPost = u === '/youtube/download' && method === 'POST';
        const isPoll = /^\\/youtube\\/download\\/[^/]+$/.test(u) && method === 'GET';
        if (isPost) { window.__net.post++; window.__net.postMax = Math.max(window.__net.postMax, window.__net.post); }
        if (isPoll) { window.__net.poll++; window.__net.pollMax = Math.max(window.__net.pollMax, window.__net.poll); }
        try { return await orig(url, opts); }
        finally {
          if (isPost) window.__net.post--;
          if (isPoll) window.__net.poll--;
        }
      };
    })()""")
    console.click("#ytQueue")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 120", timeout=10)
    console.wait("[...document.querySelectorAll('#queueList .q-state')].length === 120 && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=90)
    net = console.eval("window.__net")
    assert net["postMax"] == 3, net
    assert 1 <= net["pollMax"] <= 3, net
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0
    assert console.eval("document.querySelector('#errCount').hidden") is True
    names = console.eval("[...document.querySelectorAll('#queueList .q-name')].map(e => e.textContent)")
    assert names[0] == "Stub track 1" and names[-1] == "Stub track 120"

    console.reload()
    console.wait("document.querySelectorAll('#queueList .q-item').length === 120", timeout=15)
    console.wait("[...document.querySelectorAll('#queueList .q-state')].length === 120 && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=15)
    console.start()
    console.wait("document.querySelector('#confirmDlg').open === true", timeout=10)
    console.click("#confirmOk")
    console.wait("document.querySelector('#batchStrip').hidden === false", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 120", timeout=60)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 120", timeout=15)
    console.wait("document.querySelector('#receipt').textContent.includes('120 enhanced')", timeout=10)
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0


def test_error_history_records_persists_copies_and_clears(fast_console):
    console = fast_console
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://youtu.be/fail-one")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item.error').length === 1", timeout=15)
    console.wait("document.querySelector('#errCount').textContent === '1'", timeout=5)
    assert console.eval("document.querySelector('#errCount').hidden") is False

    bad = console.tmp / "corrupt.wav"
    bad.write_bytes(b"not a wav file at all")
    console.upload(bad)
    console.wait("document.querySelector('#errCount').textContent === '2'", timeout=10)
    console.click("#errToggle")
    console.wait("document.querySelector('#errPanel').hidden === false")
    assert console.eval("document.querySelector('#errToggle').getAttribute('aria-expanded')") == "true"
    items = console.eval("""[...document.querySelectorAll('#errList .err-item')].map(li => ({
      when: li.querySelector('time').textContent,
      kind: li.querySelector('.err-kind').textContent,
      what: li.querySelector('.err-what').textContent,
      msg: li.querySelector('.err-msg').textContent }))""")
    assert len(items) == 2
    assert items[0]["kind"] == "preview" and items[0]["what"] == "corrupt.wav"
    assert "preview skipped" in items[0]["msg"]
    assert items[1]["kind"] == "download" and "fail-one" in items[1]["what"]
    assert "simulated download failure" in items[1]["msg"]
    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", items[0]["when"])

    console.eval("window.__copied = null; Object.defineProperty(navigator, 'clipboard', "
                 "{ value: { writeText: async (t) => { window.__copied = t; } }, configurable: true });")
    console.click("#errCopy")
    console.wait("document.querySelector('#errCopy').textContent === 'Copied'", timeout=5)
    lines = console.eval("window.__copied").split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("[") and "preview · corrupt.wav:" in lines[0]
    assert "download · Stub video fail-one:" in lines[1]

    press_key(console.cdp, "Escape")
    console.wait("document.querySelector('#errPanel').hidden === true")
    assert console.eval("document.activeElement && document.activeElement.id") == "errToggle"

    console.eval("document.querySelector('#queueList .q-x[aria-label^=\"Remove\"]').click()")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 0")
    console.reload()
    console.wait("document.querySelector('#errCount').textContent === '2'", timeout=10)
    console.click("#errToggle")
    console.wait("document.querySelectorAll('#errList .err-item').length === 2")
    console.click("#errClear")
    console.wait("document.querySelector('#errCount').hidden === true")
    assert console.eval("document.querySelectorAll('#errList .err-item').length") == 0
    assert console.eval("document.querySelector('#errEmpty').hidden") is False
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    assert console.eval("document.querySelector('#errCount').hidden") is True


def test_error_history_is_bounded_to_200(fast_console):
    console = fast_console
    seeded = [{"at": 1700000000000 - i * 1000, "kind": "download", "action": "download",
               "item": f"item-{i}", "message": f"boom {i}"} for i in range(250)]
    console.eval(f"localStorage.setItem('reuseErrors', {json.dumps(json.dumps(seeded))})")
    console.reload()
    console.wait("document.querySelector('#errCount').textContent === '200'", timeout=10)
    assert console.eval("document.querySelectorAll('#errList .err-item').length") == 200
    assert console.eval("document.querySelector('#errList .err-item .err-what').textContent") == "item-0"
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors')).length") == 200

    bad = console.tmp / "corrupt.wav"
    bad.write_bytes(b"not a wav file at all")
    console.upload(bad)
    console.wait("document.querySelector('#errCount').textContent === '200'", timeout=10)
    console.wait("document.querySelector('#errList .err-item .err-what').textContent === 'corrupt.wav'", timeout=5)
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors')).length") == 200
    assert console.eval("[...document.querySelectorAll('#errList .err-what')].some(e => e.textContent === 'item-199')") is False


def test_transient_fetch_retry_recovers_and_exhaustion_is_recorded(fast_console):
    console = fast_console
    console.eval("""(() => {
      window.__resolveCalls = 0;
      const orig = window.fetch.bind(window);
      window.fetch = async (url, opts = {}) => {
        if (String(url) === '/youtube/resolve') {
          window.__resolveCalls++;
          if (window.__resolveCalls === 1) throw new TypeError('Failed to fetch');
          if (window.__resolveCalls === 2) return new Response(JSON.stringify({ detail: 'busy' }),
            { status: 503, headers: { 'Content-Type': 'application/json' } });
        }
        return orig(url, opts);
      };
    })()""")
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PLretry")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'", timeout=10)
    assert console.eval("window.__resolveCalls") == 3
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0
    assert console.eval("document.querySelector('#errCount').hidden") is True

    console.click("#ytCancel")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'input'", timeout=5)
    console.eval("""(() => {
      const orig = window.fetch.bind(window);
      window.fetch = async (url, opts = {}) => {
        if (String(url) === '/youtube/resolve') {
          window.__resolveCalls++;
          return new Response(JSON.stringify({ detail: 'still busy' }),
            { status: 503, headers: { 'Content-Type': 'application/json' } });
        }
        return orig(url, opts);
      };
    })()""")
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PLfail")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytUrl').getAttribute('aria-invalid') === 'true'", timeout=10)
    assert console.eval("window.__resolveCalls") == 6
    console.wait("document.querySelector('#errCount').textContent === '1'", timeout=5)
    console.click("#errToggle")
    console.wait("document.querySelectorAll('#errList .err-item').length === 1")
    item = console.eval("({kind: document.querySelector('#errList .err-kind').textContent, "
                        "what: document.querySelector('#errList .err-what').textContent, "
                        "msg: document.querySelector('#errList .err-msg').textContent})")
    assert item["kind"] == "youtube" and item["what"] == "resolve · https://www.youtube.com/playlist?list=PLfail"
    assert "still busy" in item["msg"]


def test_failed_youtube_download_retries_from_queue(fast_console):
    console = fast_console
    console.yt_open()
    # the stub fails a flaky URL only on its first attempt for the whole server
    # process: use a unique one so reruns against the same module server still fail
    console.fill("#ytUrl", f"https://youtu.be/flaky-{os.urandom(4).hex()}")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=30)
    console.wait("document.querySelector('#ytAudio').disabled === false", timeout=30)
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1", timeout=30)
    console.cdp.call("Page.bringToFront")
    console.wait("document.querySelectorAll('#queueList .q-item.error').length === 1", timeout=30)
    console.wait("document.querySelector('#errCount').textContent === '1'", timeout=30)
    assert "simulated transient download failure" in console.eval(
        "document.querySelector('#queueList .q-err').textContent")
    console.wait("document.querySelector('#queueList .q-retry') !== null", timeout=30)
    console.click("#queueList .q-retry")
    console.wait("document.querySelectorAll('#queueList .q-item.error').length === 0", timeout=30)
    console.wait("document.querySelector('#queueList .q-state').textContent === 'queued'", timeout=30)
    assert console.eval("document.querySelector('#errCount').textContent") == "1"
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 1", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 1", timeout=30)
    assert "job" in console.eval("document.querySelector('#receipt').textContent")


_SCOPE_PROBES_JS = """(() => {
  const rect = (sel) => {
    const el = document.querySelector(sel);
    if (!el) return null;
    const b = el.getBoundingClientRect();
    return { top: b.top, bottom: b.bottom, left: b.left, right: b.right, width: b.width, height: b.height };
  };
  window.__reuseScopeRects = () => {
    const frame = rect('.scope-frame'), scope = rect('#scope');
    const inner = rect('.empty-inner'), tag = rect('.empty-tag');
    const ready = !!(frame && frame.height > 0 && scope && scope.height > 0 && inner && inner.height > 0 && tag);
    return { ready, frame, scope, inner, tag };
  };
  // wait for three identical layout frames so the geometry is not a single
  // sample taken while fonts or the viewport resize are still settling
  window.__reuseStableScopeRects = () => new Promise((resolve) => {
    const deadline = performance.now() + 5000;
    let last = null, same = 0;
    const tick = () => {
      const cur = window.__reuseScopeRects();
      const key = JSON.stringify(cur);
      if (cur.ready && key === last) same++; else { same = 0; last = key; }
      if ((cur.ready && same >= 2) || performance.now() > deadline) resolve(cur);
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  window.__reuseWaveProbe = () => {
    const c = document.querySelector('#wave');
    if (!c || !c.width || !c.height) return { ready: false, top: 0, bottom: 0 };
    const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let top = 0, bottom = 0;
    for (let y = 0; y < c.height; y++) {
      for (let x = 0; x < c.width; x++) {
        if (img[(y * c.width + x) * 4 + 3] > 0) { if (y < c.height / 2) top++; else bottom++; }
      }
    }
    const b = c.getBoundingClientRect(), f = document.querySelector('.scope-frame').getBoundingClientRect();
    return { ready: true, top, bottom, width: c.width, height: c.height,
             wave: { top: b.top, bottom: b.bottom }, frame: { top: f.top, bottom: f.bottom } };
  };
  window.__reuseSpecProbe = () => {
    const c = document.querySelector('#spec');
    if (!c || !c.width || !c.height) return { ready: false, low: 0, high: 0, colored: 0 };
    const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const dpr = window.devicePixelRatio || 1;
    const padL = 26 * dpr, plotH = c.height - 13 * dpr;
    let low = 0, high = 0, colored = 0;
    for (let y = 0; y < plotH; y++) {
      for (let x = Math.ceil(padL); x < c.width; x++) {
        const o = (y * c.width + x) * 4;
        if (img[o + 3] > 0 && img[o] > img[o + 1] + 15 && img[o + 1] > img[o + 2] + 5) {
          colored++;
          if (y > plotH * 0.66) low++; else if (y < plotH * 0.33) high++;
        }
      }
    }
    const b = c.getBoundingClientRect(), f = document.querySelector('.scope-frame').getBoundingClientRect();
    return { ready: true, low, high, colored,
             inside: b.top >= f.top - 0.5 && b.bottom <= f.bottom + 0.5,
             label: c.getAttribute('aria-label') };
  };
  return true;
})()"""

_WAVE_DRAWN = "window.__reuseWaveProbe && window.__reuseWaveProbe().top > 100 && window.__reuseWaveProbe().bottom > 100"
_SPEC_DRAWN = "window.__reuseSpecProbe && window.__reuseSpecProbe().low > 0"


def test_scope_empty_state_waveform_lanes_and_spectrogram_are_not_clipped(fast_console):
    console = fast_console
    console.cdp.call("Emulation.setDeviceMetricsOverride", {
        "width": 1440, "height": 700, "deviceScaleFactor": 1, "mobile": False})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    console.eval(_SCOPE_PROBES_JS)
    rects = console.eval("window.__reuseStableScopeRects()")
    assert rects["ready"] is True, rects
    assert rects["scope"]["top"] >= rects["frame"]["top"] - 0.5
    assert rects["scope"]["bottom"] <= rects["frame"]["bottom"] + 0.5
    assert rects["inner"]["top"] >= rects["frame"]["top"] - 0.5
    assert rects["inner"]["bottom"] <= rects["frame"]["bottom"] + 0.5
    assert rects["tag"]["bottom"] <= rects["frame"]["bottom"] + 0.5
    assert abs((rects["inner"]["top"] - rects["scope"]["top"])
               - (rects["scope"]["bottom"] - rects["inner"]["bottom"])) <= 2.5

    tone = _tone_wav(console.tmp / "tone.wav")
    console.upload(tone)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=30)
    console.wait("document.querySelector('#wave').width > 0", timeout=30)
    # the waveform is drawn after the preview decode finishes: poll the canvas
    # instead of sampling a single frame that may only hold the baseline
    console.wait(_WAVE_DRAWN, timeout=30)
    wave_info = console.eval("window.__reuseWaveProbe()")
    assert wave_info["top"] > 100 and wave_info["bottom"] > 100, wave_info
    assert wave_info["wave"]["top"] >= wave_info["frame"]["top"] - 0.5, wave_info
    assert wave_info["wave"]["bottom"] <= wave_info["frame"]["bottom"] + 0.5, wave_info

    console.eval("""(() => {
      window.FFT = class {
        constructor(n) { this.n = n; }
        createComplexArray() { return new Float64Array(this.n * 2); }
        realTransform(out, input) {
          const n = this.n, bits = Math.log2(n);
          for (let i = 0; i < n; i++) {
            let j = 0, x = i;
            for (let k = 0; k < bits; k++) { j = (j << 1) | (x & 1); x >>= 1; }
            if (j > i) { const t = input[i]; input[i] = input[j]; input[j] = t; }
          }
          for (let i = 0; i < n; i++) { out[2 * i] = input[i]; out[2 * i + 1] = 0; }
          for (let size = 2; size <= n; size <<= 1) {
            const half = size >> 1, ang = -2 * Math.PI / size;
            for (let i = 0; i < n; i += size) {
              for (let j = 0; j < half; j++) {
                const wr = Math.cos(ang * j), wi = Math.sin(ang * j);
                const a = 2 * (i + j), b = 2 * (i + j + half);
                const tr = out[b] * wr - out[b + 1] * wi;
                const ti = out[b] * wi + out[b + 1] * wr;
                out[b] = out[a] - tr; out[b + 1] = out[a + 1] - ti;
                out[a] += tr; out[a + 1] += ti;
              }
            }
          }
        }
      };
    })()""")
    console.click("#modeSpec")
    console.wait("document.querySelector('#scope').classList.contains('spec-mode')", timeout=30)
    console.wait(_SPEC_DRAWN, timeout=30)
    spec_info = console.eval("window.__reuseSpecProbe()")
    assert spec_info["low"] > 0, spec_info
    assert spec_info["inside"] is True, spec_info
    assert "Spectrogram" in spec_info["label"], spec_info

    console.cdp.call("Emulation.setDeviceMetricsOverride", {
        "width": 1600, "height": 600, "deviceScaleFactor": 1, "mobile": False})
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    console.eval(_SCOPE_PROBES_JS)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=30)
    console.wait(_WAVE_DRAWN, timeout=30)
    console.wait("""(() => {
      const s = window.__reuseScopeRects();
      return !!s.scope && s.scope.top >= s.frame.top - 0.5 && s.scope.bottom <= s.frame.bottom + 0.5;
    })()""", timeout=30)
    short = console.eval("""(() => {
      const p = window.__reuseWaveProbe(), s = window.__reuseScopeRects();
      return { top: p.top, bottom: p.bottom,
               waveInside: p.wave.top >= p.frame.top - 0.5 && p.wave.bottom <= p.frame.bottom + 0.5,
               scopeInside: s.scope.top >= s.frame.top - 0.5 && s.scope.bottom <= s.frame.bottom + 0.5 };
    })()""")
    assert short["waveInside"] and short["scopeInside"], short
    assert short["top"] > 100 and short["bottom"] > 100, short


def test_large_compressed_file_previews_at_reduced_rate_and_estimates_real_duration(console):
    """A 600 s stereo MP3 is 230 MB of PCM (> DECODE_CAP 96 MB) but only ~2.4 MB
    on disk: the preview must decode at a reduced rate, render the waveform and
    spectrogram, and the estimate must use the real duration, not the size guess."""
    path = console.tmp / "long.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=48000:duration=600",
         "-ac", "2", "-c:a", "libmp3lame", "-b:a", "32k", str(path)],
        check=True)
    console.cdp.call("Page.bringToFront")
    console.upload(path)
    console.wait("document.querySelector('#fspecs').textContent.includes('600.0 s')", timeout=30)
    specs = console.eval("document.querySelector('#fspecs').textContent")
    assert "16 kHz" in specs and "2 ch" in specs, specs
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=10)
    console.wait("document.querySelector('#estimate').textContent.includes('57 s')", timeout=10)
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "$0.03" in est, est
    wave_px = console.eval("""(() => {
      const c = document.querySelector('#filewave');
      const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let n = 0;
      for (let i = 3; i < img.length; i += 4) if (img[i] > 0) n++;
      return n;
    })()""")
    assert wave_px > 100, wave_px
    console.eval("""(() => {
      window.FFT = class {
        constructor(n) { this.n = n; }
        createComplexArray() { return new Float64Array(this.n * 2); }
        realTransform(out, input) {
          const n = this.n, bits = Math.log2(n);
          for (let i = 0; i < n; i++) {
            let j = 0, x = i;
            for (let k = 0; k < bits; k++) { j = (j << 1) | (x & 1); x >>= 1; }
            if (j > i) { const t = input[i]; input[i] = input[j]; input[j] = t; }
          }
          for (let i = 0; i < n; i++) { out[2 * i] = input[i]; out[2 * i + 1] = 0; }
          for (let size = 2; size <= n; size <<= 1) {
            const half = size >> 1, ang = -2 * Math.PI / size;
            for (let i = 0; i < n; i += size) {
              for (let j = 0; j < half; j++) {
                const wr = Math.cos(ang * j), wi = Math.sin(ang * j);
                const a = 2 * (i + j), b = 2 * (i + j + half);
                const tr = out[b] * wr - out[b + 1] * wi;
                const ti = out[b] * wi + out[b + 1] * wr;
                out[b] = out[a] - tr; out[b + 1] = out[a + 1] - ti;
                out[a] += tr; out[a + 1] += ti;
              }
            }
          }
        }
      };
    })()""")
    console.click("#modeSpec")
    console.wait("document.querySelector('#scope').classList.contains('spec-mode')", timeout=5)
    console.wait("""(() => {
      const c = document.querySelector('#spec');
      if (!c.width || !c.height) return false;
      const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      for (let i = 0; i < img.length; i += 4) {
        if (img[i + 3] > 0 && img[i] > img[i + 1] + 15 && img[i + 1] > img[i + 2] + 5) return true;
      }
      return false;
    })()""", timeout=30)
    label = console.eval("document.querySelector('#spec').getAttribute('aria-label')")
    assert "Spectrogram of input audio, 10:00.0" in label, label


# ---------------------------------------------------------------- bug sweep regressions
def _idb_keys(console):
    return console.eval("""new Promise((resolve) => {
      const rq = indexedDB.open('reuse', 1);
      rq.onsuccess = () => {
        const keys = rq.result.transaction('files').objectStore('files').getAllKeys();
        keys.onsuccess = () => resolve(keys.result.map(String));
        keys.onerror = () => resolve([]);
      };
      rq.onerror = () => resolve([]);
    })""")


def _zip_names(console):
    return console.eval("""(async () => {
      const buf = new Uint8Array(await window.__zipBlob.arrayBuffer());
      const dv = new DataView(buf.buffer);
      const out = [];
      let off = 0;
      while (off + 30 <= buf.length && dv.getUint32(off, true) === 0x04034b50) {
        const size = dv.getUint32(off + 18, true);
        const nlen = dv.getUint16(off + 26, true), elen = dv.getUint16(off + 28, true);
        out.push(new TextDecoder().decode(buf.subarray(off + 30, off + 30 + nlen)));
        off += 30 + nlen + elen + size;
      }
      return out;
    })()""")


def test_batch_history_runs_reopen_results_and_zip_all(fast_console):
    console = fast_console
    files = [console.wav(f"hist-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=30)
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 3", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=30)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 0", timeout=30)
    console.click("#historyToggle")
    # one batch = one row in the Runs drawer, not one row per file
    console.wait("document.querySelectorAll('#runList .run-open').length === 1", timeout=30)
    assert console.eval("document.querySelector('#runList .run-name').textContent") == "3 files · hist-1.wav"
    console.click("#runList .run-open")
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelector('#fileNav').hidden === false", timeout=15)
    console.wait("document.querySelector('#filePos').textContent === '3 / 3'", timeout=15)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=30)
    assert console.eval("document.querySelector('#download').getAttribute('download')") == "hist-3.enhanced.wav"
    receipt = console.eval("document.querySelector('#receipt').textContent")
    assert "output" in receipt and "KB" in receipt and "3 enhanced" in receipt, receipt
    # pick hist-1 from the restored queue list (it looks like the finished run)
    console.eval("""(() => {
      const b = [...document.querySelectorAll('#queueList .q-open')]
        .find((el) => el.textContent.trim() === 'hist-1.wav');
      b.click();
    })()""")
    console.wait("document.querySelector('#download').getAttribute('download') === 'hist-1.enhanced.wav'", timeout=30)
    console.eval("""(() => {
      window.__zipBlob = null;
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () {};
    })()""")
    console.wait("document.querySelector('#downloadAll').getAttribute('aria-disabled') === 'false'", timeout=30)
    console.click("#downloadAll")
    console.wait("window.__zipBlob !== null", timeout=30)
    console.wait("(async () => (await window.__zipBlob.arrayBuffer()).byteLength > 0)()", timeout=30)
    # zip entries are written in history order; compare as a set so the
    # assertion does not depend on how equal timestamps happened to sort
    names = _zip_names(console)
    assert sorted(names) == ["hist-1.enhanced.wav", "hist-2.enhanced.wav", "hist-3.enhanced.wav"], names


def test_history_batch_result_hydrates_file_switcher_after_reload(fast_console):
    console = fast_console
    files = [console.wav(f"hyd-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=30)
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=20)
    console.reload()
    console.wait("document.querySelectorAll('#queueList .q-item').length === 0", timeout=10)
    console.click("#historyToggle")
    console.wait("document.querySelectorAll('#runList .run-open').length === 1", timeout=15)
    console.click("#runList .run-open")
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('hyd-3.enhanced')",
                 timeout=20)
    console.wait("document.querySelector('#fileNav').hidden === false", timeout=15)
    console.wait("document.querySelector('#filePos').textContent === '3 / 3'", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=15)
    console.click("#filePrev")
    console.wait("document.querySelector('#filePos').textContent === '2 / 3'", timeout=15)
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('hyd-2.enhanced')",
                 timeout=20)
    console.click("#filePrev")
    console.wait("document.querySelector('#filePos').textContent === '1 / 3'", timeout=15)
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('hyd-1.enhanced')",
                 timeout=20)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=15)
    src_out = console.eval("document.querySelector('#audio').src")
    console.click("#tabIn")
    console.wait("document.querySelector('#audio').src !== " + json.dumps(src_out), timeout=15)
    assert console.eval("document.querySelector('#scope').classList.contains('has')") is True


def test_clear_during_running_batch_cancels_server_batch(console):
    files = [console.wav(f"clr-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=10)
    batch_id = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    deadline = time.time() + 10
    st = {}
    while time.time() < deadline:
        st = _batch_status(console.base, batch_id)
        if st.get("stage") == "running":
            break
        time.sleep(0.05)
    assert st.get("stage") == "running", st
    console.click("#clear")
    console.wait("document.querySelector('#fileslot').classList.contains('show') === false")
    deadline = time.time() + 5
    while time.time() < deadline:
        st = _batch_status(console.base, batch_id)
        if st.get("stage") == "cancelled":
            break
        time.sleep(0.05)
    assert st.get("stage") == "cancelled", st


def test_stop_during_result_fetch_keeps_done_rows_and_no_error(fast_console):
    console = fast_console
    files = [console.wav(f"stopr-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.eval("""(() => {
      window.__resultPending = 0;
      window.__resultAborted = 0;
      const orig = window.fetch.bind(window);
      window.fetch = (url, opts = {}) => {
        if (/\\/batch\\/[^/]+\\/file\\/\\d+\\/result$/.test(String(url))) {
          window.__resultPending++;
          return new Promise((resolve, reject) => {
            const sig = opts.signal;
            if (sig) sig.addEventListener('abort', () => {
              window.__resultAborted++;
              reject(new DOMException('The user aborted a request.', 'AbortError'));
            });
          });
        }
        return orig(url, opts);
      };
    })()""")
    console.start()
    console.wait("window.__resultPending >= 1", timeout=15)
    console.click("#run")  # Stop while the result fetch is in flight
    console.wait("window.__resultAborted >= 1", timeout=10)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    time.sleep(0.4)
    assert console.eval("document.querySelectorAll('#queueList .q-item.error').length") == 0
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0
    assert console.eval("document.querySelector('#batchMeta').textContent") == "stopped"


def test_removing_queue_items_restores_single_file_estimate(console):
    files = [console.wav("est-a.wav"), console.wav("est-b.wav")]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.wait("document.querySelector('#estimate').textContent.includes('2 files')", timeout=10)
    console.click('#queueList .q-x[data-q="1"]')
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "2 files" not in est and "one container" not in est, est
    assert "billed per GPU second" in est, est


def test_new_selection_drops_previous_queue_blobs_and_result_urls(console):
    def qcount():
        return len([k for k in _idb_keys(console) if k.startswith("q:")])

    def wait_qcount(n):
        deadline = time.time() + 10
        while time.time() < deadline:
            if qcount() == n:
                return
            time.sleep(0.05)
        raise AssertionError(f"q: key count {qcount()} != {n}")

    console.upload(console.wav("leak-a.wav"), console.wav("leak-b.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    wait_qcount(2)
    console.upload(console.wav("leak-c.wav"), console.wav("leak-d.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    wait_qcount(2)
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 2", timeout=10)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    console.wait("document.querySelector('#receipt').textContent.includes('2 enhanced')", timeout=10)
    urls = console.eval("[...document.querySelectorAll('#queueList .q-dl')].map(a => a.getAttribute('href'))")
    assert len(urls) == 2 and all(u.startswith("blob:") for u in urls)
    console.eval("""(() => {
      window.__revoked = [];
      const orig = URL.revokeObjectURL.bind(URL);
      URL.revokeObjectURL = (u) => { window.__revoked.push(u); return orig(u); };
    })()""")
    console.upload(console.wav("leak-e.wav"), console.wav("leak-f.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    wait_qcount(2)
    revoked = console.eval("window.__revoked")
    assert set(urls) <= set(revoked), (urls, revoked)


def test_open_history_run_after_stop_restores_result(console):
    console.upload(console.wav("histjob.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    job_id = console.eval("localStorage.getItem('reuseActive')")
    assert job_id
    console.eval(f"""new Promise((resolve) => {{
      const rq = indexedDB.open('reuse', 1);
      rq.onsuccess = () => {{
        const tx = rq.result.transaction('files', 'readwrite');
        tx.objectStore('files').delete('out:' + {json.dumps(job_id)});
        tx.oncomplete = () => resolve(true);
      }};
    }})""")
    console.upload(console.wav("stopped.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.wait("document.querySelector('#run').disabled === false", timeout=10)
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')", timeout=10)
    console.click("#run")  # Stop: aborts the run's AbortController
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    console.click("#historyToggle")
    console.wait("document.querySelectorAll('#runList .run-open').length >= 1", timeout=10)
    console.eval("""(() => {
      const b = [...document.querySelectorAll('#runList .run-open')]
        .find((el) => el.querySelector('.run-name').textContent === 'histjob.wav');
      b.click();
    })()""")
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=10)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    assert "Could not restore" not in console.eval("document.querySelector('#toast').textContent")


def test_batch_finish_keeps_one_history_row_and_all_its_blobs(fast_console):
    console = fast_console
    files = [console.wav(f"evict-{i:02d}.wav") for i in range(1, 11)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 10", timeout=30)
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 10", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-dl').length === 10", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('10 enhanced')", timeout=30)
    console.wait("(() => { try { return JSON.parse(localStorage.getItem('reuseHistory')).length === 1; } "
                 "catch { return false; } })()", timeout=30)
    runs = console.eval("JSON.parse(localStorage.getItem('reuseHistory'))")
    assert len(runs) == 1 and runs[0]["kind"] == "batch"
    batch_id = runs[0]["batchId"]
    assert len(runs[0]["files"]) == 10
    assert [f["index"] for f in runs[0]["files"]] == list(range(10))
    deadline = time.time() + 30
    while True:
        keys = _idb_keys(console)
        outs = [k for k in keys if k.startswith(f"bout:{batch_id}:")]
        if len(outs) == 10 or time.time() >= deadline:
            break
        time.sleep(0.1)
    assert len(outs) == 10, outs


def test_finished_batch_after_closed_tab_restores_results(console):
    files = [console.wav(f"closed-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')")
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=10)
    batch_id = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).batch.id")
    deadline = time.time() + 10
    st = {}
    while time.time() < deadline:
        st = _batch_status(console.base, batch_id)
        if st.get("stage") == "running":
            break
        time.sleep(0.05)
    assert st.get("stage") == "running", st
    console.browser.close_tab(console.cdp)
    deadline = time.time() + 15
    while time.time() < deadline:
        st = _batch_status(console.base, batch_id)
        if st["stage"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.1)
    assert st["stage"] == "done", st
    cdp = open_page(console.browser, console.base + "/")
    wait_for(cdp, "document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    wait_for(cdp, "document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    wait_for(cdp, "document.querySelectorAll('#queueList .q-dl').length === 3", timeout=10)
    wait_for(cdp, "document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=10)


def test_done_title_does_not_stick_while_tab_is_focused(console):
    console.upload(console.wav("title-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    assert console.eval("document.hasFocus()") is True
    assert console.eval("document.title").startswith("✓ done") is False


def test_history_run_without_stored_result_says_so(fast_console):
    console = fast_console
    files = [console.wav(f"gone-{i}.wav") for i in range(1, 3)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    console.wait("document.querySelector('#receipt').textContent.includes('2 enhanced')", timeout=10)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 0", timeout=10)
    gone = console.eval("JSON.parse(localStorage.getItem('reuseHistory')).find(r => r.kind === 'batch')")
    batch_id = gone["batchId"]
    run_id = gone["id"]
    # the server still holds the batch results after reload, so remove them too:
    # this test exercises the fully missing-result path
    console.eval(f"fetch('/batch/{batch_id}', {{ method: 'DELETE' }}).then(r => r.text())")
    time.sleep(0.1)
    console.eval(f"""new Promise((resolve) => {{
      const rq = indexedDB.open('reuse', 1);
      rq.onsuccess = () => {{
        const tx = rq.result.transaction('files', 'readwrite');
        for (let i = 0; i < 2; i++) tx.objectStore('files').delete('bout:' + {json.dumps(batch_id)} + ':' + i);
        tx.objectStore('files').delete('bout:' + {json.dumps(run_id)});
        tx.oncomplete = () => resolve(true);
      }};
    }})""")
    console.click("#historyToggle")
    console.wait("document.querySelectorAll('#runList .run-open').length === 1", timeout=10)
    console.click("#runList .run-open")
    console.wait("document.querySelector('#toast').textContent.includes('no longer stored')", timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-item').length") == 2


def test_queue_focus_stays_on_same_row_with_duplicate_names(console):
    (console.tmp / "d1").mkdir()
    (console.tmp / "d2").mkdir()
    f1 = console.wav("d1/dup.wav")
    f2 = console.wav("d2/dup.wav")
    console.upload(f1, f2)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://youtu.be/dupfocus1")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.eval("""(() => {
      const rows = [...document.querySelectorAll('#queueList .q-item')];
      window.__focusQid = rows[1].dataset.qid;
      rows[1].querySelector('.q-x:not(.q-move)').focus();
    })()""")
    # a download progress tick re-renders the queue while the button keeps focus
    console.wait("document.querySelector('#queueList .q-state') && "
                 "document.querySelector('#queueList .q-state').textContent.startsWith('downloading')", timeout=10)
    console.wait("""(() => {
      const ae = document.activeElement;
      const li = ae && ae.closest && ae.closest('.q-item');
      return !!li && li.dataset.qid === window.__focusQid;
    })()""", timeout=5)


def test_server_history_download_all_zips_server_results(fast_stub_server, browser, tmp_path):
    base = fast_stub_server
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 800)
    payload = buf.getvalue()
    jobs = []
    for name in ("dep-a.wav", "dep-b.wav"):
        req = urllib.request.Request(f"{base}/enhance?filename={name}", data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            job_id = json.loads(r.read())["job"]
        jobs.append(job_id)
    deadline = time.time() + 10
    while time.time() < deadline:
        states = [_http_json(f"{base}/jobs/{j}") for j in jobs]
        if all(s.get("stage") == "done" for s in states):
            break
        time.sleep(0.05)
    assert all(s.get("stage") == "done" for s in states), states
    entries = [{"id": j, "kind": "job", "status": "done", "created": 1000 + i, "finished": 1001 + i,
                "filename": name, "fmt": "wav", "size": len(payload),
                "files": [{"name": name, "size": len(payload), "status": "done", "fmt": "wav",
                           "url": f"/jobs/{j}/result"}],
                "download_url": f"/jobs/{j}/result"}
               for i, (j, name) in enumerate(zip(jobs, ("dep-a.wav", "dep-b.wav")))]
    results = json.dumps({"jobs": entries, "batches": [], "ttl_hours": 24, "now": 0})
    cdp = browser.new_tab("about:blank")
    cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": f"""(() => {{
      const orig = window.fetch.bind(window);
      window.fetch = async (url, opts) => {{
        const u = String(url);
        if (u === '/modal/status') return new Response(JSON.stringify({{mode: 'deployed', connected: true}}),
          {{status: 200, headers: {{'Content-Type': 'application/json'}}}});
        if (u === '/results') return new Response({json.dumps(results)},
          {{status: 200, headers: {{'Content-Type': 'application/json'}}}});
        return orig(url, opts);
      }};
    }})()"""})
    cdp.clear_events()
    cdp.call("Page.navigate", {"url": base + "/"})
    cdp.wait_event("Page.loadEventFired", timeout=15)
    wait_for(cdp, "document.querySelector('#runCount').textContent === '2 runs'", timeout=10)
    cdp.eval("document.querySelector('#historyToggle').click()")
    wait_for(cdp, "document.querySelector('#drawerHistory').classList.contains('open')", timeout=5)
    wait_for(cdp, "document.querySelector('#downloadAll').getAttribute('aria-disabled') === 'false'", timeout=5)
    cdp.eval("""(() => {
      window.__zipBlob = null;
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () {};
    })()""")
    cdp.eval("document.querySelector('#downloadAll').click()")
    wait_for(cdp, "window.__zipBlob !== null", timeout=10)
    names = cdp.eval("""(async () => {
      const buf = new Uint8Array(await window.__zipBlob.arrayBuffer());
      const dv = new DataView(buf.buffer);
      const out = [];
      let off = 0;
      while (off + 30 <= buf.length && dv.getUint32(off, true) === 0x04034b50) {
        const size = dv.getUint32(off + 18, true);
        const nlen = dv.getUint16(off + 26, true), elen = dv.getUint16(off + 28, true);
        out.push(new TextDecoder().decode(buf.subarray(off + 30, off + 30 + nlen)));
        off += 30 + nlen + elen + size;
      }
      return out;
    })()""")
    assert sorted(names) == ["dep-a.enhanced.wav", "dep-b.enhanced.wav"]


def test_reload_mid_single_job_reattaches(slow_console):
    console = slow_console
    console.upload(console.wav("single-mid.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1", timeout=30)
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop') && "
                 "document.querySelectorAll('#queueList .q-item.running').length === 1 && "
                 "localStorage.getItem('reuseActive') !== null", timeout=30)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=30)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=30)
    assert console.eval("document.querySelector('#download').getAttribute('download')") == "single-mid.enhanced.wav"


def test_reload_after_single_job_restores_result(console):
    console.upload(console.wav("single-done.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=15)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    assert console.eval("document.querySelector('#download').getAttribute('download')") == "single-done.enhanced.wav"


def test_opening_history_run_does_not_mark_default_endpoint_custom(console):
    console.upload(console.wav("ep-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=10)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=15)
    assert console.eval("document.querySelector('#endpoint').value") == ""
    assert "custom api" not in console.eval("document.querySelector('#advBadges').textContent")


def test_stop_does_not_autostart_pending_download(console):
    console.upload(console.wav("stopdl-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')", timeout=10)
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://youtu.be/stopdl001")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.click("#run")  # Stop while the download is still pending
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=10)
    time.sleep(1.5)  # let the download finish
    assert console.eval("document.querySelector('#run').classList.contains('stop')") is False
    assert console.eval("document.querySelectorAll('#queueList .q-item.running').length") == 0
    assert console.eval("document.querySelectorAll('#queueList .q-item .q-yt').length") == 0
    assert console.eval("document.querySelectorAll('#queueList .q-item.cancelled').length") == 1


def test_second_selection_during_decode_does_not_mark_new_row_error(console):
    big = console.tmp / "slow.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=48000:duration=600",
         "-ac", "2", "-c:a", "libmp3lame", "-b:a", "32k", str(big)],
        check=True)
    console.cdp.call("Page.bringToFront")
    console.upload(big)
    time.sleep(0.05)
    console.upload(console.wav("fast.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.wait("document.querySelector('#queueList .q-name').textContent === 'fast.wav'", timeout=10)
    deadline = time.time() + 6
    while time.time() < deadline:
        if console.eval("document.querySelectorAll('#queueList .q-item.error').length") > 0:
            break
        time.sleep(0.1)
    assert console.eval("document.querySelectorAll('#queueList .q-item.error').length") == 0
    assert "error" not in console.eval("document.querySelector('#queueList .q-item').className")


def test_reload_mid_batch_with_pending_download_resumes_it(console):
    # six files keep the batch running long enough for the reload to land while
    # the YouTube download is still pending, even on a slow CI runner
    files = [console.wav(f"ovf-{i}.wav") for i in range(1, 7)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 6", timeout=30)
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')", timeout=30)
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=30)
    # wait until the batch is actually running (not still collecting uploads)
    console.wait("""(async () => {
      const q = JSON.parse(localStorage.getItem('reuseQueue') || '{}');
      if (!q.batch || !q.batch.id) return false;
      const r = await fetch('/batch/' + q.batch.id);
      if (!r.ok) return false;
      return (await r.json()).stage === 'running';
    })()""", timeout=30)
    console.yt_open()
    console.fill("#ytUrl", "https://youtu.be/ovfdl001")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=30)
    console.wait("document.querySelector('#ytAudio').disabled === false", timeout=30)
    console.cdp.call("Page.addScriptToEvaluateOnNewDocument", {
        "source": "window.__errs = []; window.addEventListener('error', (e) => window.__errs.push(String(e.message)));"
                  " window.addEventListener('unhandledrejection', (e) => window.__errs.push(String(e.reason && e.reason.message || e.reason)));"})
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 7 && "
                 "document.querySelectorAll('#queueList .q-yt').length === 1", timeout=30)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=30)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 7", timeout=30)
    # the batch finishes, then the restored download lands and its row runs to done
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 7", timeout=90,
                 desc="restored batch and pending download rows done")
    assert console.eval("window.__errs") == []


def test_batch_finish_keeps_queue_for_leftover_download(console):
    files = [console.wav(f"left-{i}.wav") for i in range(1, 3)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.start()
    console.wait("document.querySelector('#run').classList.contains('stop')", timeout=10)
    console.wait("(() => { try { return !!(JSON.parse(localStorage.getItem('reuseQueue') || '{}').batch || {}).id; } catch { return false; } })()", timeout=10)
    console.click("#ytToggle")
    console.fill("#ytUrl", "https://youtu.be/leftdl001")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    # the batch finishes while the YouTube item is still queued: the queue must survive
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=10)
    assert console.eval("localStorage.getItem('reuseQueue') !== null") is True
    # the leftover item runs as a single job; a reload restores the batch rows and the job result
    console.wait("document.querySelector('#queueList .q-item.running') !== null", timeout=10)
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=10)
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 2", timeout=20)
    console.wait("document.querySelector('#download').getAttribute('href') !== null", timeout=20)

_FFT_STUB_JS = """(() => {
  window.FFT = class {
    constructor(n) { this.n = n; }
    createComplexArray() { return new Float64Array(this.n * 2); }
    realTransform(out, input) {
      const n = this.n, bits = Math.log2(n);
      for (let i = 0; i < n; i++) {
        let j = 0, x = i;
        for (let k = 0; k < bits; k++) { j = (j << 1) | (x & 1); x >>= 1; }
        if (j > i) { const t = input[i]; input[i] = input[j]; input[j] = t; }
      }
      for (let i = 0; i < n; i++) { out[2 * i] = input[i]; out[2 * i + 1] = 0; }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, ang = -2 * Math.PI / size;
        for (let i = 0; i < n; i += size) {
          for (let j = 0; j < half; j++) {
            const wr = Math.cos(ang * j), wi = Math.sin(ang * j);
            const a = 2 * (i + j), b = 2 * (i + j + half);
            const tr = out[b] * wr - out[b + 1] * wi;
            const ti = out[b] * wi + out[b + 1] * wr;
            out[b] = out[a] - tr; out[b + 1] = out[a + 1] - ti;
            out[a] += tr; out[a + 1] += ti;
          }
        }
      }
    }
  };
  return true;
})()"""

_TRACK_CANVAS_TEXT_JS = """(() => {
  window.__canvasText = {};
  const proto = CanvasRenderingContext2D.prototype;
  if (!proto.__reuseTracked) {
    proto.__reuseTracked = true;
    const orig = proto.fillText;
    proto.fillText = function (t, x, y) {
      if (this.canvas && this.canvas.id) {
        (window.__canvasText[this.canvas.id] ||= []).push(String(t));
      }
      return orig.apply(this, arguments);
    };
  }
  return true;
})()"""


def _track_canvas_text(console) -> None:
    console.eval(_TRACK_CANVAS_TEXT_JS)


def _canvas_text(console, canvas_id: str) -> list[str]:
    return console.eval(f"window.__canvasText[{json.dumps(canvas_id)}] || []")


def _mp3(path: Path, seconds: float) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
         "-ac", "2", "-c:a", "libmp3lame", "-b:a", "32k", str(path)],
        check=True)
    return path


def test_large_stereo_files_keep_full_range_spectrogram_and_label_stereo_lanes(console):
    """14-min stereo input and 10-min stereo output both draw the spectrogram
    on the full 0-24 kHz scale (not the reduced waveform preview rate), and the
    two waveform lanes are labelled L/R so they read as stereo channels."""
    inp = _mp3(console.tmp / "input14.mp3", 847.5)
    enh = _mp3(console.tmp / "enhanced10.mp3", 616.0)
    console.cdp.call("Page.bringToFront")
    _track_canvas_text(console)

    def check_wave_lanes():
        info = console.eval("""(() => {
          const c = document.querySelector('#wave');
          const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          let top = 0, bottom = 0;
          for (let y = 0; y < c.height; y++) {
            for (let x = 0; x < c.width; x++) {
              if (img[(y * c.width + x) * 4 + 3] > 0) { if (y < c.height / 2) top++; else bottom++; }
            }
          }
          return { top, bottom, lanes: c.dataset.lanes, label: c.getAttribute('aria-label') };
        })()""")
        assert info["top"] > 100 and info["bottom"] > 100, info
        assert info["lanes"] == "L,R", info
        assert "stereo (left / right channels)" in info["label"], info
        tags = [t for t in _canvas_text(console, "wave") if t in ("L", "R")]
        assert "L" in tags and "R" in tags, tags

    def check_spec_full_range():
        console.eval(_FFT_STUB_JS)
        console.eval("window.__canvasText.spec = []")
        console.click("#modeSpec")
        console.wait("document.querySelector('#scope').classList.contains('spec-mode')", timeout=5)
        console.wait("""(() => {
          const c = document.querySelector('#spec');
          if (!c.width || !c.height) return false;
          const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          for (let i = 0; i < img.length; i += 4) {
            if (img[i + 3] > 0 && img[i] > img[i + 1] + 15 && img[i + 1] > img[i + 2] + 5) return true;
          }
          return false;
        })()""", timeout=45)
        console.wait("""(() => ['4k','8k','12k','16k','20k'].every(
          (k) => (window.__canvasText.spec || []).includes(k)))()""", timeout=10)
        labels = _canvas_text(console, "spec")
        for khz in ("4k", "8k", "12k", "16k", "20k"):
            assert khz in labels, (khz, labels)

    # input: 847.5 s stereo at 48 kHz, waveform preview is downsampled but the
    # estimate and the spectrogram must not be
    console.upload(inp)
    console.wait("document.querySelector('#fspecs').textContent.includes('847.5 s')", timeout=30)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=10)
    console.wait("document.querySelector('#wave').dataset.lanes === 'L,R'", timeout=10)
    specs = console.eval("document.querySelector('#fspecs').textContent")
    assert "12 kHz" in specs and "2 ch" in specs, specs
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "74 s" in est and "$0.04" in est, est
    check_wave_lanes()
    check_spec_full_range()

    # enhanced output: 616 s stereo at 48 kHz, same full-range axis and lanes
    console.eval("window.__canvasText = {}")
    console.upload(enh)
    console.wait("document.querySelector('#fspecs').textContent.includes('616.0 s')", timeout=30)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=10)
    console.click("#modeWave")
    console.wait("document.querySelector('#wave').dataset.lanes === 'L,R'", timeout=10)
    check_wave_lanes()
    check_spec_full_range()


# ---------------------------------------------------------------- large playlists
def test_batch_estimate_counts_one_container_per_reuse_batch_mb(split_console):
    console = split_console
    files = [console.wav(f"split-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=30)
    console.wait("document.querySelector('#estimate').textContent.includes('3 files')", timeout=30)
    # the per-container budget comes from /store at startup: wait for it to
    # land before asserting the estimate (it first renders with the default)
    console.wait("document.querySelector('#estimate').textContent.includes('3 containers')", timeout=30)
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "3 containers" in est, est
    assert "one container" not in est, est
    # each container pays its own startup: the total is well above one startup
    console.wait("document.querySelector('#estimate').textContent.includes('s total')", timeout=30)


def test_two_small_files_still_estimate_one_container(fast_console):
    console = fast_console
    files = [console.wav(f"pair-{i}.wav") for i in range(1, 3)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    console.wait("document.querySelector('#estimate').textContent.includes('2 files')", timeout=10)
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "one container" in est, est


def test_running_batch_keeps_estimate_and_streams_activity_logs(slow_console):
    console = slow_console
    files = [console.wav(f"live-{i}.wav") for i in range(1, 3)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2", timeout=30)
    console.wait("document.querySelector('#queueSummary') !== null", timeout=10)
    console.wait("document.querySelector('#estimate').textContent.includes('2 files')", timeout=10)
    console.start()
    console.wait("document.querySelector('#batchStrip').hidden === false", timeout=30)
    console.wait("document.querySelectorAll('#telemetry li').length >= 2", timeout=20)
    console.wait("[...document.querySelectorAll('#telemetry li')].some(e => e.textContent.includes('enhancing'))",
                 timeout=20)
    lines = console.eval("[...document.querySelectorAll('#telemetry li')].map(e => e.textContent)")
    assert any("batch of 2 files" in line for line in lines), lines
    assert any("enhancing" in line for line in lines), lines

    # the batch estimate stays on screen while the run is in flight
    est = console.eval("document.querySelector('#estimate').textContent")
    assert "2 files" in est and "s total" in est and "pick a file to estimate" not in est, est
    summary = console.eval("document.querySelector('#queueSummary').textContent")
    assert summary.startswith("2 files · ") and summary.endswith("· one container · L40S"), summary
    # GPU choice estimates also stay populated for the batch
    gpu_vals = console.eval("[...document.querySelectorAll('#gpuList .gpu-opt span:last-child')].map(e => e.textContent)")
    assert all(v != "–" for v in gpu_vals), gpu_vals

    # milestone progress lines stream into the activity log
    console.wait("document.querySelectorAll('#telemetry li').length >= 4", timeout=20)
    lines = console.eval("[...document.querySelectorAll('#telemetry li')].map(e => e.textContent)")
    assert any(re.search(r"\b(?:10|20|30|40|50|60|70|80|90)%", line) or "· done ·" in line for line in lines), lines
    # the meter has a visible percent readout and a human detail line
    assert re.match(r"^\d+%$", console.eval("document.querySelector('#meterPct').textContent"))
    detail = console.eval("document.querySelector('#stageDetail').textContent")
    assert "/2" in detail or "uploading" in detail or "starting" in detail, detail
    # elapsed time in the strip ticks locally even before the server updates it
    console.wait("!(/^0 s elapsed/).test(document.querySelector('#batchMeta').textContent)", timeout=20)
    console.click("#run")
    console.wait("document.querySelector('#run').classList.contains('stop') === false", timeout=30)


def test_large_youtube_playlist_keeps_sources_and_results_on_server(fast_console):
    n = 30
    console = fast_console
    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'")
    console.fill("#ytUrl", f"https://www.youtube.com/playlist?list=PL30&count={n}")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'", timeout=10)
    console.wait(f"document.querySelectorAll('#ytList input[type=checkbox]').length === {n}", timeout=10)
    console.eval(r"""(() => {
      window.__net = { source: 0, ingest: 0, result: 0 };
      const orig = window.fetch.bind(window);
      window.fetch = async (url, opts = {}) => {
        const u = String(url);
        const method = (opts.method || 'GET').toUpperCase();
        if (/^\/youtube\/download\/[^/]+\/source$/.test(u) && method === 'GET') window.__net.source++;
        if (/^\/batch\/[^/]+\/ingest\?/.test(u) && method === 'POST') window.__net.ingest++;
        if (/^\/batch\/[^/]+\/file\/\d+\/result$/.test(u) && method === 'GET') window.__net.result++;
        return orig(url, opts);
      };
    })()""")
    console.click("#ytQueue")
    console.wait(f"document.querySelectorAll('#queueList .q-item').length === {n}", timeout=10)
    console.wait(f"[...document.querySelectorAll('#queueList .q-state')].length === {n} && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=40)
    # downloads stay on the server: the browser never fetches the source bytes
    assert console.eval("window.__net.source") == 0
    console.start()
    console.wait(f"document.querySelectorAll('#queueList .q-item.done').length === {n}", timeout=60)
    console.wait(f"document.querySelectorAll('#queueList .q-dl').length === {n}", timeout=15)
    console.wait(f"document.querySelector('#receipt').textContent.includes('{n} enhanced')", timeout=10)
    net = console.eval("window.__net")
    assert net["source"] == 0, net
    assert net["ingest"] == n, net
    assert net["result"] == 1, net  # only the last result drives the A/B scope
    keys = _idb_keys(console)
    assert [k for k in keys if k.startswith(("bout:", "in:", "q:"))] == [], keys
    assert len([k for k in keys if k.startswith("out:")]) <= 1, keys
    hrefs = console.eval("[...document.querySelectorAll('#queueList .q-dl')].map(a => a.getAttribute('href'))")
    assert all(re.match(r"^/batch/[0-9a-f]+/file/\d+/result$", u) for u in hrefs), hrefs
    # zipping the batch fetches its results on demand, once
    console.eval("""(() => {
      window.__zipBlob = null;
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () {};
    })()""")
    console.click("#batchDownload")
    console.wait("window.__zipBlob !== null", timeout=30)
    assert console.eval("window.__net.result") == n + 1
    assert len(_zip_names(console)) == n
    assert [k for k in _idb_keys(console) if k.startswith(("bout:", "in:", "q:"))] == []


def test_out_of_order_results_keep_history_and_blobs_in_index_order(fast_console):
    """A slow result fetch on an early index must not push the last index out of history."""
    console = fast_console
    files = [console.wav(f"order-{i:02d}.wav") for i in range(1, 11)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 10")
    console.eval(r"""(() => {
      const orig = window.fetch.bind(window);
      window.fetch = (url, opts = {}) => {
        const m = /^\/batch\/([^/]+)\/file\/(\d+)\/result$/.exec(String(url));
        if (m && Number(m[2]) < 9) {
          return new Promise((resolve) => setTimeout(() => resolve(orig(url, opts)), 350));
        }
        return orig(url, opts);
      };
    })()""")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 10", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('10 enhanced')", timeout=10)
    console.wait("document.querySelector('#batchMeta').textContent.includes('10 enhanced')", timeout=10)
    runs = console.eval("JSON.parse(localStorage.getItem('reuseHistory'))")
    assert len(runs) == 1 and runs[0]["kind"] == "batch", runs
    files_meta = runs[0]["files"]
    assert [f["index"] for f in files_meta] == list(range(10)), files_meta
    assert [f["name"] for f in files_meta] == [f"order-{i:02d}.wav" for i in range(1, 11)]
    keys = _idb_keys(console)
    bid = runs[0]["batchId"]
    outs = sorted(k for k in keys if k.startswith(f"bout:{bid}:"))
    assert len(outs) == 10, outs
    assert not [k for k in keys if k.startswith(("in:", "out:")) and bid not in k]


# ---------------------------------------------------------------- large playlist UX
def _yt_queue_playlist(console, n: int, list_id: str = "PL30") -> None:
    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'")
    console.fill("#ytUrl", f"https://www.youtube.com/playlist?list={list_id}&count={n}")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'", timeout=10)
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'", timeout=10)
    console.wait(f"document.querySelectorAll('#ytList input[type=checkbox]').length === {n}", timeout=10)
    console.click("#ytQueue")
    console.wait(f"document.querySelectorAll('#queueList .q-item').length === {n}", timeout=10)


def test_youtube_queue_rows_show_size_and_format_once_downloaded(console):
    """Queue rows carry the download size and format as soon as the server
    ingest reports them, and the estimate area summarises the whole queue."""
    n = 4
    _yt_queue_playlist(console, n, "PLsize")
    console.wait("document.querySelector('#queueList .q-item.resolving, #queueList .q-item.downloading') !== null",
                 timeout=10)
    assert console.eval("document.querySelectorAll('#queueList .q-size').length") == 0
    console.wait(f"[...document.querySelectorAll('#queueList .q-state')].length === {n} && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=40)
    console.wait(f"document.querySelectorAll('#queueList .q-size').length === {n}", timeout=10)
    rows = console.eval("[...document.querySelectorAll('#queueList .q-item')].map("
                        "li => li.querySelector('.q-size').textContent)")
    assert all(re.match(r"^\d+(\.\d+)? (B|KB|MB|GB) · (wav|m4a|mp4|webm)$", t) for t in rows), rows
    saved = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).items")
    assert [it["yt"]["ext"] for it in saved] == ["wav"] * n, saved
    assert all(it["yt"]["size"] > 0 for it in saved), saved
    assert all(t.endswith(" · " + it["yt"]["ext"]) for t, it in zip(rows, saved)), (rows, saved)
    summary = console.eval("document.querySelector('#queueSummary').textContent")
    assert summary.startswith(f"{n} files · "), summary
    assert summary.endswith(" · one container · L40S"), summary
    assert re.search(r"\d+(\.\d+)? (KB|MB|GB)", summary), summary


def test_stereo_youtube_playlist_batch_estimate_prices_each_item_as_stereo(fast_console):
    """A lazy 13-video stereo playlist has no local file: the estimate must price
    each item's channel count (48 kHz stereo), never the mono single-file price."""
    n = 13
    console = fast_console
    _yt_queue_playlist(console, n, "PLstereo")
    console.wait(f"[...document.querySelectorAll('#queueList .q-state')].length === {n} && "
                 f"[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=60)
    console.wait("document.querySelector('#queueSummary') !== null", timeout=10)
    saved = console.eval("JSON.parse(localStorage.getItem('reuseQueue')).items")
    assert len(saved) == n
    assert [it["yt"]["ch"] for it in saved] == [2] * n, saved
    durs = [it["yt"]["duration"] for it in saved]
    assert durs == [60.0 * i for i in range(1, n + 1)], durs
    est = console.eval("document.querySelector('#estimate').textContent")
    stereo = max(16 + 1.2, sum(16 + 1.2 + d * 0.033 * 2 for d in durs) - (n - 1) * 16)
    mono = max(16 + 1.2, sum(16 + 1.2 + d * 0.033 * 1 for d in durs) - (n - 1) * 16)
    assert f"{stereo / 60:.1f} min total" in est, (est, stereo, mono, durs)
    assert f"{mono / 60:.1f} min total" not in est, (est, stereo, mono)
    assert stereo > 1.5 * mono


def test_queue_summary_line_shows_total_size_containers_and_gpu(fast_console):
    console = fast_console
    files = [console.wav(f"sum-{i}.wav") for i in range(1, 4)]
    total = sum(p.stat().st_size for p in files)
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.wait("document.querySelector('#queueSummary') !== null", timeout=10)
    summary = console.eval("document.querySelector('#queueSummary').textContent")
    assert summary == f"3 files · {total / 1024:.1f} KB · one container · L40S", summary
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    # a small batch prefetches its results, so the server-held hint stays out of the way
    assert console.eval("document.querySelector('#batchHint').hidden") is True


def test_big_batch_results_hint_and_lazy_zip(fast_console):
    n = 15
    console = fast_console
    files = [console.wav(f"held-{i:02d}.wav") for i in range(1, n + 1)]
    console.upload(*files)
    console.wait(f"document.querySelectorAll('#queueList .q-item').length === {n}")
    assert console.eval("document.querySelector('#batchHint').hidden") is True
    console.start()
    console.wait(f"document.querySelectorAll('#queueList .q-item.done').length === {n}", timeout=60)
    console.wait("document.querySelector('#batchHint').hidden === false", timeout=10)
    hint = console.eval("document.querySelector('#batchHint').textContent")
    assert "results stay on the server" in hint and "download" in hint, hint
    assert console.eval("(() => { const h = document.querySelector('#batchHint'); "
                        "return h.closest('.batch-actions') !== null && "
                        "h.closest('.batch-actions').contains(document.querySelector('#batchDownload')); })()") is True
    hrefs = console.eval("[...document.querySelectorAll('#queueList .q-dl')].map(a => a.getAttribute('href'))")
    assert len(hrefs) == n and all(re.match(r"^/batch/[0-9a-f]+/file/\d+/result$", u) for u in hrefs), hrefs
    assert [k for k in _idb_keys(console) if k.startswith(("bout:", "in:"))] == []
    console.wait("document.querySelector('#batchDownload').getAttribute('aria-disabled') === 'false'", timeout=10)
    console.eval("""(() => {
      window.__zipBlob = null;
      const orig = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (b) => { if (b && b.type === 'application/zip') window.__zipBlob = b; return orig(b); };
      HTMLAnchorElement.prototype.click = function () {};
    })()""")
    console.click("#batchDownload")
    console.wait("window.__zipBlob !== null", timeout=30)
    assert len(_zip_names(console)) == n
    # the zip fetched each result on demand: they still live on the server
    assert [k for k in _idb_keys(console) if k.startswith(("bout:", "in:"))] == []
    assert console.eval("document.querySelector('#batchHint').hidden") is False


def test_youtube_queue_hint_for_lazy_sources_appears_and_clears(fast_console):
    console = fast_console
    assert console.eval("document.querySelector('#queueHint').hidden") is True
    _yt_queue_playlist(console, 3, "PLhint")
    console.wait("document.querySelector('#queueHint').hidden === false", timeout=5)
    hint = console.eval("document.querySelector('#queueHint').textContent")
    assert "YouTube sources stay on the server" in hint, hint
    console.wait("document.querySelectorAll('#queueList .q-size').length === 3", timeout=20)
    title = console.eval("document.querySelector('#queueList .q-size').title")
    assert "fetches it only when needed" in title, title
    console.click("#queueClear")
    console.wait("document.querySelector('#queuePanel').hidden === true", timeout=10)
    assert console.eval("document.querySelector('#queueHint').hidden") is True


def test_eq_modal_presets_apply_and_download_is_eq_wav(console):
    console.upload(console.wav("eq-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=30)
    assert console.eval("document.querySelector('#eqBtn').getAttribute('aria-disabled')") == "false"
    console.click("#eqBtn")
    console.wait("document.querySelector('#eqDlg').open === true")
    console.wait("document.querySelectorAll('#eqBands input').length === 5")
    console.eval("document.querySelector('#eqPreset').value = 'bass'")
    console.eval("document.querySelector('#eqPreset').dispatchEvent(new Event('change'))")
    gains = console.eval("[...document.querySelectorAll('#eqBands input')].map(e => e.value)")
    assert gains == ["6", "4", "0", "0", "0"], gains
    console.click("#eqApply")
    console.wait("document.querySelector('#download').getAttribute('download').includes('.eq.wav')",
                 timeout=20)
    name = console.eval("document.querySelector('#download').getAttribute('download')")
    assert name.endswith(".eq.wav"), name
    assert console.eval("document.querySelector('#eqDlg').open === false")
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=10)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=10)
    # re-open and re-apply: no stacking, same download name, no errors
    console.click("#eqBtn")
    console.wait("document.querySelector('#eqDlg').open === true")
    console.eval("document.querySelector('#eqPreset').value = 'treble'")
    console.eval("document.querySelector('#eqPreset').dispatchEvent(new Event('change'))")
    console.click("#eqApply")
    console.wait("document.querySelector('#download').getAttribute('download').includes('.eq.wav')",
                 timeout=20)
    assert console.eval("JSON.parse(localStorage.getItem('reuseErrors') || '[]').length") == 0


def test_deep_link_opens_specific_server_job(console):
    # Simulates an agent/CLI job synced to the local console, then opening
    # http://127.0.0.1:8765/?job=<id> in the user's browser.
    import json as _json
    import urllib.request as _url

    src = console.wav("deep-link.wav")
    req = _url.Request(f"{console.base}/enhance?filename=deep-link.wav&sr=0",
                       data=src.read_bytes(), method="POST")
    with _url.urlopen(req, timeout=15) as r:
        job = _json.loads(r.read())["job"]
    deadline = time.time() + 20
    while time.time() < deadline:
        with _url.urlopen(f"{console.base}/jobs/{job}", timeout=5) as r:
            st = _json.loads(r.read())
        if st["stage"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["stage"] == "done", st
    cdp = open_page(console.browser, console.base + f"/?job={job}")
    wait_for(cdp, "document.querySelector('#download').getAttribute('aria-disabled') === 'false'",
             timeout=20)
    assert "deep-link" in cdp.eval("document.querySelector('#download').getAttribute('download')")


def test_batch_switching_files_pairs_input_output_and_ab_audio(console):
    files = [console.wav(f"ab-{i}.wav", seconds=0.4 + i * 0.2) for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelector('#fileNav').hidden === false", timeout=15)
    console.wait("document.querySelectorAll('#queueList .q-open').length === 3", timeout=10)
    console.wait("document.querySelector('#filePos').textContent === '3 / 3'", timeout=15)
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('ab-3.enhanced')",
                 timeout=15)
    console.wait("document.querySelector('#tabOut').classList.contains('on')", timeout=15)
    console.wait("document.querySelector('#scopeSourceName').textContent === 'ab-3.wav'", timeout=15)
    console.wait("document.querySelector('#audio').src !== ''", timeout=15)

    console.click('#queueList .q-open[data-batch="0"]')
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('ab-1.enhanced')",
                 timeout=15)
    console.wait("document.querySelector('#filePos').textContent === '1 / 3'", timeout=10)
    console.wait("document.querySelector('#scopeSourceName').textContent === 'ab-1.wav'", timeout=15)
    assert console.eval("document.querySelector('#scope').classList.contains('has')") is True
    assert console.eval("document.querySelector('#tabIn').disabled") is False
    assert console.eval("document.querySelector('#tabOut').disabled") is False

    # Enhanced -> Input changes the actual audio source and keeps the scope alive
    src_out = console.eval("document.querySelector('#audio').src")
    console.click("#tabIn")
    console.wait("document.querySelector('#audio').src !== " + json.dumps(src_out), timeout=10)
    console.wait("document.querySelector('#scope').classList.contains('has')", timeout=10)
    assert console.eval("document.querySelector('#scopeEmpty') && "
                        "getComputedStyle(document.querySelector('#scopeEmpty')).visibility") == "hidden"
    console.wait("document.querySelector('#scopeSourceName').textContent === 'ab-1.wav'", timeout=10)
    src_in = console.eval("document.querySelector('#audio').src")
    console.click("#tabOut")
    console.wait("document.querySelector('#audio').src === " + json.dumps(src_out), timeout=10)
    assert src_in != src_out

    # switching the selected file while viewing Input loads the new paired input,
    # then switching to Enhanced loads that same file's output
    console.click("#tabIn")
    console.wait("document.querySelector('#audio').src === " + json.dumps(src_in), timeout=10)
    console.click('#queueList .q-open[data-batch="1"]')
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('ab-2.enhanced')",
                 timeout=15)
    console.wait("document.querySelector('#filePos').textContent === '2 / 3'", timeout=10)
    console.wait("document.querySelector('#scopeSourceName').textContent === 'ab-2.wav'", timeout=15)
    console.wait("document.querySelector('#audio').src !== " + json.dumps(src_in), timeout=10)
    assert console.eval("document.querySelector('#tabIn').classList.contains('on')") is True
    src_in2 = console.eval("document.querySelector('#audio').src")
    console.click("#tabOut")
    console.wait("document.querySelector('#audio').src !== " + json.dumps(src_in2), timeout=10)
    assert console.eval("document.querySelector('#audio').src") != src_in2


def test_ab_switch_preserves_playback_position_and_state(console):
    console.upload(console.wav("abplay.wav", seconds=2.0))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.eval("""(() => {
      const a = document.querySelector('#audio');
      a.muted = true;  // muted media is allowed to autoplay in headless Chrome
      a.currentTime = 0.4;
      a.play().catch(() => {});
    })()""")
    console.wait("document.querySelector('#audio').paused === false", timeout=10)
    console.wait("document.querySelector('#audio').currentTime > 0.45", timeout=10)
    before = console.eval("({src: document.querySelector('#audio').src, t: document.querySelector('#audio').currentTime})")
    console.click("#tabIn")
    console.wait("document.querySelector('#audio').src !== " + json.dumps(before["src"]), timeout=10)
    console.wait("document.querySelector('#audio').paused === false", timeout=10)
    console.wait(f"document.querySelector('#audio').currentTime > {max(0.2, before['t'] - 0.15)}", timeout=10)
    after_in = console.eval("({src: document.querySelector('#audio').src, t: document.querySelector('#audio').currentTime})")
    assert after_in["src"] != before["src"]
    assert after_in["t"] >= before["t"] - 0.15, (before, after_in)
    console.click("#tabOut")
    console.wait("document.querySelector('#audio').src === " + json.dumps(before["src"]), timeout=10)
    console.wait("document.querySelector('#audio').paused === false", timeout=10)


def test_enhance_runs_loaded_file_after_queue_clear(console):
    console.upload(console.wav("react.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.click("#queueClear")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 0")
    console.wait("document.querySelector('#fileslot').classList.contains('show') === true")
    console.start()
    console.wait("document.querySelector('#download').getAttribute('aria-disabled') === 'false'", timeout=20)
    assert console.eval("document.querySelector('#receipt').textContent.includes('output')") is True


def test_queue_hides_dropzone_and_keeps_workspace_controls_available(console):
    files = [console.wav(f"ws-{i}.wav") for i in range(1, 3)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2")
    assert console.eval("getComputedStyle(document.querySelector('#drop')).display") == "none"
    assert console.eval("document.querySelector('#addFiles').hidden") is False
    assert console.eval("document.querySelector('#paramsSec').hidden") is False
    assert console.eval("document.querySelector('#ytToggle').textContent") == "add from YouTube"
    assert console.eval("document.querySelector('#scopeEmpty .empty-title').textContent") != "Nothing uploaded"
    assert "2 file" in console.eval("document.querySelector('#receipt').textContent")
    console.click("#ytToggle")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'true'")
    assert console.eval("document.querySelector('#ytClose').hidden") is False
    console.click("#ytClose")
    console.wait("document.querySelector('#ytWrap').dataset.open === 'false'")
    assert console.eval("document.activeElement && document.activeElement.id") == "ytToggle"


def test_youtube_playlist_add_closes_panel_and_shows_workspace(console):
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'")
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 3")
    console.click("#ytQueue")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=10)
    console.wait("document.querySelector('#ytWrap').dataset.open === 'false'", timeout=5)
    assert console.eval("getComputedStyle(document.querySelector('#drop')).display") == "none"
    assert console.eval("document.querySelector('#paramsSec').hidden") is False
    assert console.eval("document.querySelector('#addFiles').hidden") is False
    assert console.eval("document.querySelector('#ytToggle').getAttribute('aria-expanded')") == "false"


def test_eq_dialog_updates_live_filters_and_cancel_restores(console):
    console.upload(console.wav("eq-live.wav", seconds=1.5))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    ok = console.eval("""(() => {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC || !AC.prototype.createBiquadFilter) return false;
      window.__eqFilters = [];
      const orig = AC.prototype.createBiquadFilter;
      AC.prototype.createBiquadFilter = function () {
        const f = orig.call(this);
        window.__eqFilters.push(f);
        return f;
      };
      return true;
    })()""")
    assert ok
    console.click("#eqBtn")
    console.wait("document.querySelector('#eqDlg').open === true")
    console.wait("window.__eqFilters.length === 5", timeout=10)
    assert console.eval("window.__eqFilters.every(f => Math.abs(f.gain.value) < 0.01)") is True
    console.eval("""(() => {
      const p = document.querySelector('#eqPreset');
      p.value = 'bass';
      p.dispatchEvent(new Event('change'));
    })()""")
    console.wait("window.__eqFilters.some(f => Math.abs(f.gain.value) > 0.1)", timeout=10)
    assert console.eval("document.querySelector('#eqPlay').textContent") in ("Play", "Pause")
    console.click("#eqCancel")
    console.wait("document.querySelector('#eqDlg').open === false")
    console.wait("window.__eqFilters.every(f => Math.abs(f.gain.value) < 0.01)", timeout=10)
    # Apply preserves the base name (no .eq.eq.wav) and applies offline
    console.click("#eqBtn")
    console.wait("document.querySelector('#eqDlg').open === true")
    console.eval("""(() => {
      const p = document.querySelector('#eqPreset');
      p.value = 'bass';
      p.dispatchEvent(new Event('change'));
    })()""")
    console.click("#eqApply")
    console.wait("document.querySelector('#download').getAttribute('download').endsWith('.eq.wav')", timeout=20)
    first = console.eval("document.querySelector('#download').getAttribute('download')")
    assert ".eq.eq." not in first
    console.click("#eqBtn")
    console.wait("document.querySelector('#eqDlg').open === true")
    console.eval("""(() => {
      const p = document.querySelector('#eqPreset');
      p.value = 'treble';
      p.dispatchEvent(new Event('change'));
    })()""")
    console.click("#eqApply")
    console.wait("document.querySelector('#download').getAttribute('download').endsWith('.eq.wav')", timeout=20)
    console.wait("document.querySelector('#eqDlg').open === false", timeout=10)
    assert console.eval("document.querySelector('#download').getAttribute('download')") == first


def test_drop_appends_to_existing_queue(console):
    console.upload(console.wav("keep.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.eval("""(() => {
      const dt = new DataTransfer();
      dt.items.add(new File([new Uint8Array([1, 2, 3])], 'dropped.wav', { type: 'audio/wav' }));
      document.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
      return true;
    })()""")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 2", timeout=10)
    names = console.eval("[...document.querySelectorAll('#queueList .q-name')].map(e => e.textContent.trim())")
    assert names == ["keep.wav", "dropped.wav"], names


def test_history_open_detaches_finished_queue_and_hydrates_batch(console):
    files = [console.wav(f"keep-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3")
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=20)
    console.click("#historyToggle")
    console.wait("document.querySelectorAll('#runList .run-open').length === 1", timeout=15)
    console.click("#runList .run-open")
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('keep-3.enhanced')",
                 timeout=20)
    # opening a batch from history shows its files in the queue again
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=15)
    console.wait("document.querySelector('#batchStrip').hidden === false", timeout=15)
    console.wait("document.querySelector('#fileNav').hidden === false", timeout=15)
    console.wait("document.querySelector('#filePos').textContent === '3 / 3'", timeout=10)
    console.click("#filePrev")
    console.wait("document.querySelector('#filePos').textContent === '2 / 3'", timeout=10)
    console.wait("document.querySelector('#download').getAttribute('download').startsWith('keep-2.enhanced')",
                 timeout=20)


def test_youtube_playlist_scrolls_actions_into_view_and_gates_enhance(slow_console):
    """After a playlist resolves, Add/Cancel must be visible without hunting;
    Enhance stays disabled until the queued downloads finish."""
    console = slow_console
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123&count=8")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'")
    console.wait("document.querySelectorAll('#ytList input[type=checkbox]').length === 8")
    # Add and Cancel are inside the Session box's visible scroll window
    console.wait("""(() => {
      const q = document.querySelector('#ytQueue').getBoundingClientRect();
      const c = document.querySelector('#ytCancel').getBoundingClientRect();
      const rb = document.querySelector('.rack-body').getBoundingClientRect();
      return q.top >= rb.top - 1 && q.bottom <= rb.bottom + 1
        && c.top >= rb.top - 1 && c.bottom <= rb.bottom + 1;
    })()""", timeout=10)
    console.click("#ytQueue")
    console.wait("document.querySelectorAll('#queueList .q-item').length === 8", timeout=10)
    # downloads are still in flight: Enhance is disabled and explains why
    console.wait("document.querySelector('#run').disabled === true", timeout=5)
    assert console.eval("document.querySelector('#run').classList.contains('waiting')") is True
    assert console.eval("document.querySelector('#runWait').hidden") is False
    assert "download" in console.eval("document.querySelector('#runWait').textContent").lower()
    assert console.eval("document.querySelector('#receipt').textContent").startswith("Downloading")
    # the estimate counts every queued item immediately, not just ready ones
    summary = console.eval("document.querySelector('#queueSummary').textContent")
    assert summary.startswith("8 files · "), summary
    # once all downloads are ready Enhance unlocks by itself
    console.wait("[...document.querySelectorAll('#queueList .q-state')].length === 8 && "
                 "[...document.querySelectorAll('#queueList .q-state')].every(e => e.textContent === 'queued')",
                 timeout=30)
    console.wait("document.querySelector('#run').disabled === false", timeout=10)
    assert console.eval("document.querySelector('#runWait').hidden") is True
    assert console.eval("document.querySelector('#run').classList.contains('waiting')") is False


def test_save_folder_control_has_plain_human_wording(console):
    assert console.eval("document.body.innerText.includes('Save next to input')") is False
    text = console.eval("document.querySelector('#autoSaveWrap').textContent")
    assert "Auto-save finished files" in text and "Choose folder" in text, text
    assert "YouTube" in text and "batches" in text, text
    # the checkbox is a checkbox, not a full-height field inheriting input styles
    assert console.eval("document.querySelector('#autoSave').offsetHeight <= 20") is True


def test_activity_shows_progress_percent_and_detail(console):
    console.upload(console.wav("act-a.wav"))
    console.wait("document.querySelectorAll('#queueList .q-item').length === 1")
    console.start()
    console.wait("document.querySelector('#tabOut').disabled === false", timeout=20)
    console.wait("document.querySelector('#meterPct').textContent === '100%'", timeout=10)
    detail = console.eval("document.querySelector('#stageDetail').textContent")
    assert "done" in detail or "audio" in detail, detail


def test_youtube_selection_disables_enhance_until_cancelled(console):
    console.yt_open()
    console.fill("#ytUrl", "https://www.youtube.com/playlist?list=PL123")
    press_key(console.cdp, "Enter")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'choice'")
    console.wait("document.querySelector('#run').disabled === true", timeout=5)
    assert "Add to queue" in console.eval("document.querySelector('#runWait').textContent")
    console.click("#ytAudio")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'list'")
    assert console.eval("document.querySelector('#run').disabled") is True
    # Cancel returns to the paste box and unlocks Enhance again
    console.click("#ytCancel")
    console.wait("document.querySelector('#ytPanel').dataset.stage === 'input'")
    console.wait("document.querySelector('#run').disabled === false", timeout=5)
    assert console.eval("document.querySelector('#runWait').hidden") is True


def test_history_migrates_old_per_file_batch_entries_on_reload(fast_console):
    console = fast_console
    files = [console.wav(f"mig-{i}.wav") for i in range(1, 4)]
    console.upload(*files)
    console.wait("document.querySelectorAll('#queueList .q-item').length === 3", timeout=30)
    console.start()
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=30)
    console.wait("document.querySelector('#receipt').textContent.includes('3 enhanced')", timeout=20)
    console.eval("""(() => {
      const cur = JSON.parse(localStorage.getItem('reuseHistory') || '[]');
      const b = cur.find((r) => r.kind === 'batch');
      const old = b.files.map((f) => ({
        id: b.batchId + ':' + f.index, job: null, batchId: b.batchId, index: f.index,
        apiBase: '', endpoint: '/enhance', filename: f.name, savedAt: (b.startedAt || b.savedAt) + f.index,
        state: { stage: 'done', fmt: f.fmt, size: f.size, duration: f.duration,
                 elapsed: b.state.elapsed, gpu: b.state.gpu },
      }));
      localStorage.setItem('reuseHistory', JSON.stringify(old));
      localStorage.removeItem('reuseActive');
      localStorage.removeItem('reuseQueue');
    })()""")
    console.reload()
    console.wait("document.querySelector('#apiState').textContent === 'stub'", timeout=20)
    console.click("#historyToggle")
    console.wait("document.querySelectorAll('#runList .run-open').length === 1", timeout=15)
    console.click("#runList .run-open")
    console.wait("document.querySelectorAll('#queueList .q-item.done').length === 3", timeout=20)
    console.wait("document.querySelector('#filePos').textContent === '3 / 3'", timeout=15)
    assert console.eval("document.querySelector('#download').getAttribute('download')") == "mig-3.enhanced.wav"


def test_default_sample_rate_is_auto(console):
    assert console.eval("document.querySelector('#sr').value") == "0"

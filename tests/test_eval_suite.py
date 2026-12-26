"""The real-recording quality suite (scripts/eval_suite.py +
scripts/fetch_eval_suite.py): manifest validation, deterministic transforms,
fetch/build from local sources, and check mode. No network, no GPU."""
import hashlib
import importlib.util
import json
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = ROOT / "scripts" / "eval_suite.py"
FETCH_PATH = ROOT / "scripts" / "fetch_eval_suite.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def suite():
    return _load("eval_suite_test", SUITE_PATH)


@pytest.fixture(scope="module")
def fetch():
    return _load("fetch_eval_suite_test", FETCH_PATH)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_wav(path: Path, x: np.ndarray, sr: int = 16000) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        ch, sr = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, "<i2").astype(np.float64).reshape(-1, ch) / 32768.0
    return x, sr


def _source(url: str, data: bytes, **extra) -> dict:
    return {"kind": "url", "url": url, "sha256": _sha(data),
            "dataset_name": "local test source", "license": "CC0",
            "attribution": "test fixture", **extra}


def _manifest(clips: list[dict], **extra) -> dict:
    return {"version": 1, "name": "test suite", "clip_dir": "clips",
            "normalize_peak": 0.9, "gate_db": 40.0,
            "categories": ["clean", "noisy", "reverberant", "clipped",
                           "multilingual", "wideband"],
            "clips": clips, **extra}


def _clip(name: str, category: str, source: dict, transform: dict,
          duration_s: float = 1.0, sample_rate: int = 16000) -> dict:
    return {"name": name, "category": category, "description": "test",
            "duration_s": duration_s, "channels": 1, "sample_rate": sample_rate,
            "source": source, "transform": transform}


def test_default_manifest_is_valid(suite):
    m = suite.load_manifest()
    assert m["version"] == 1 and m["held_out"] is True
    assert set(suite.CATEGORIES) <= set(m["categories"])
    clips = m["clips"]
    assert 12 <= len(clips) <= 20, len(clips)
    total = sum(c["duration_s"] for c in clips)
    assert 60 <= total <= 180, total
    assert len({c["name"] for c in clips}) == len(clips)
    for c in clips:
        assert 5 <= c["duration_s"] <= 15, (c["name"], c["duration_s"])
        assert c["source"]["license"] and c["source"]["attribution"]
        assert len(c["source"]["sha256"]) == 64
        assert c["source"]["dataset_name"]
    cats = {c["category"] for c in clips}
    assert cats == set(suite.CATEGORIES)
    rates = {c["sample_rate"] for c in clips}
    assert {16000, 44100, 48000} <= rates
    kinds = {c["source"]["kind"] for c in clips}
    assert {"url", "hf_rows"} <= kinds
    # derived conditions carry their own checksummed noise/RIR sources
    noisy = [c for c in clips if c["transform"]["type"] == "mix_noise"]
    reverb = [c for c in clips if c["transform"]["type"] == "convolve_rir"]
    clipped = [c for c in clips if c["transform"]["type"] == "clip"]
    assert noisy and reverb and clipped
    for c in noisy:
        assert len(c["transform"]["noise"]["sha256"]) == 64
        assert c["transform"]["noise"]["license"]
    for c in reverb:
        assert len(c["transform"]["rir"]["sha256"]) == 64
        assert c["transform"]["rir"]["license"]
    assert all(c["transform"]["noise"]["kind"] == "openslr_zip_member" for c in noisy)
    assert all(c["transform"]["rir"]["kind"] == "openslr_zip_member" for c in reverb)


def test_manifest_rejects_bad_inputs(suite):
    base = json.loads(json.dumps(suite.load_manifest()))
    good = base["clips"][0]

    def bad(mutator, needle):
        m = json.loads(json.dumps(base))
        mutator(m)
        with pytest.raises(ValueError, match=needle):
            suite.validate_manifest(m, "test.json")

    bad(lambda m: m["categories"].remove("noisy"), "categories missing")
    bad(lambda m: m["clips"].append(json.loads(json.dumps(good))), "duplicate clip name")
    bad(lambda m: m["clips"][0]["source"].__setitem__("sha256", "abc"), "sha256")
    bad(lambda m: m["clips"][0].__setitem__("category", "nope"), "unknown category")
    bad(lambda m: m["clips"][0].__setitem__("name", "Bad/Name"), "invalid clip name")
    bad(lambda m: m["clips"][0].__setitem__("duration_s", 0), "duration_s")
    bad(lambda m: m["clips"][0].__setitem__("sample_rate", 100), "sample_rate")
    bad(lambda m: m["clips"][0]["transform"].__setitem__("type", "warp"), "unknown transform")
    bad(lambda m: m["clips"][0]["transform"].__setitem__("duration_s", 9.0), "duration_s")
    bad(lambda m: m["clips"][0]["source"].__setitem__("license", ""), "missing license")
    bad(lambda m: m.__setitem__("version", 2), "version")
    bad(lambda m: m["clips"][0]["source"].__setitem__("kind", "ftp"), "unknown source kind")

    bad(lambda m: m["clips"].append(_clip(
        "bad-noise", "noisy", good["source"],
        {"type": "mix_noise", "snr_db": 5.0})), "noise")
    bad(lambda m: m["clips"].append(_clip(
        "bad-clip", "clipped", good["source"],
        {"type": "clip", "threshold": 0.0})), "threshold")
    bad(lambda m: m["clips"].append(_clip(
        "bad-rir", "reverberant", good["source"],
        {"type": "convolve_rir", "rir": good["source"], "rir_channel": -1})), "rir_channel")


def test_manifest_rejects_non_finite_and_negative_transform_numbers(suite):
    base = json.loads(json.dumps(suite.load_manifest()))
    noisy_idx = next(i for i, c in enumerate(base["clips"])
                     if c["transform"]["type"] == "mix_noise")
    for value in (float("nan"), float("inf")):
        m = json.loads(json.dumps(base))
        m["clips"][noisy_idx]["transform"]["snr_db"] = value
        with pytest.raises(ValueError, match="snr_db"):
            suite.validate_manifest(m, "test.json")
        m = json.loads(json.dumps(base))
        m["clips"][noisy_idx]["transform"]["start_s"] = value
        with pytest.raises(ValueError, match="start_s"):
            suite.validate_manifest(m, "test.json")
    m = json.loads(json.dumps(base))
    m["clips"][noisy_idx]["transform"]["noise_offset_s"] = -1.0
    with pytest.raises(ValueError, match="noise_offset_s"):
        suite.validate_manifest(m, "test.json")


def test_validate_source_kinds(suite):
    sha = "0" * 64
    base = {"dataset_name": "d", "license": "CC0", "attribution": "a", "sha256": sha}
    suite.validate_source({**base, "kind": "url", "url": "https://example.com/a.wav"}, "s")
    suite.validate_source({**base, "kind": "hf_rows", "dataset": "d/s", "config": "c",
                           "split": "test", "row": 0}, "s")
    suite.validate_source({**base, "kind": "openslr_zip_member",
                           "url": "https://example.com/a.zip", "member": "x/y.wav"}, "s")
    with pytest.raises(ValueError, match="http"):
        suite.validate_source({**base, "kind": "url", "url": "ftp://x"}, "s")
    with pytest.raises(ValueError, match="row"):
        suite.validate_source({**base, "kind": "hf_rows", "dataset": "d", "config": "c",
                               "split": "test", "row": -1}, "s")
    with pytest.raises(ValueError, match="member"):
        suite.validate_source({**base, "kind": "openslr_zip_member",
                               "url": "https://example.com/a.zip"}, "s")


def test_trim_normalize_clip_and_resample(fetch):
    sr = 16000
    t = np.arange(2 * sr) / sr
    x = (0.5 * np.sin(2 * np.pi * 440 * t))[:, None]
    seg = fetch._trim(x, sr, 0.25, 1.0)
    assert seg.shape == (sr, 1)
    assert np.allclose(seg[:, 0], x[sr // 4:sr // 4 + sr, 0])
    with pytest.raises(ValueError, match="past the end"):
        fetch._trim(x, sr, 5.0, 1.0)
    y = fetch._normalize_peak(seg, 0.9)
    assert abs(float(np.max(np.abs(y))) - 0.9) < 1e-9
    c = fetch._clip_signal(seg, 0.15)
    assert abs(float(np.max(np.abs(c))) - 0.15) < 1e-9
    assert float(np.mean(np.abs(c) >= 0.15 - 1e-9)) > 0.1
    assert np.array_equal(c, fetch._clip_signal(seg, 0.15))
    r = fetch._resample(x, sr, 44100)
    assert r.shape == (int(round(2 * 44100)), 1)
    assert abs(float(np.max(np.abs(r))) - 0.5) < 0.02


def test_mix_noise_snr_and_determinism(fetch, tmp_path, monkeypatch):
    sr = 16000
    t = np.arange(sr) / sr
    speech = (0.3 * np.sin(2 * np.pi * 440 * t))[:, None]
    noise = np.random.default_rng(7).standard_normal((sr, 1)) * 0.1
    _write_wav(tmp_path / "speech.wav", speech, sr)
    _write_wav(tmp_path / "noise.wav", noise, sr)
    noise_bytes = (tmp_path / "noise.wav").read_bytes()
    spec = _source("https://example.com/noise.wav", noise_bytes)
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: noise_bytes)
    cache = tmp_path / "cache"
    a = fetch._mix_noise(speech, sr, spec, 0.0, 5.0, cache)
    b = fetch._mix_noise(speech, sr, spec, 0.0, 5.0, cache)
    assert np.array_equal(a, b)
    noise_part = a - speech
    snr = 10 * np.log10(np.mean(speech ** 2) / np.mean(noise_part ** 2))
    assert abs(snr - 5.0) < 0.05, snr
    # a different SNR gives a different mix
    c = fetch._mix_noise(speech, sr, spec, 0.0, 10.0, cache)
    assert not np.allclose(a, c)


def test_convolve_rir_impulse_and_delay(fetch, tmp_path, monkeypatch):
    sr = 16000
    speech = np.random.default_rng(3).standard_normal((sr, 1)) * 0.1
    impulse = np.zeros((sr // 10, 1))
    impulse[0, 0] = 1.0
    _write_wav(tmp_path / "rir.wav", impulse, sr)
    rir_bytes = (tmp_path / "rir.wav").read_bytes()
    spec = _source("https://example.com/rir.wav", rir_bytes)
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: rir_bytes)
    y = fetch._convolve_rir(speech, sr, spec, 0, tmp_path / "cache")
    assert y.shape == speech.shape
    assert np.allclose(y, speech, atol=1e-3)
    delayed = np.zeros((sr // 10, 1))
    delayed[160, 0] = 1.0
    _write_wav(tmp_path / "rir2.wav", delayed, sr)
    rir2_bytes = (tmp_path / "rir2.wav").read_bytes()
    spec2 = _source("https://example.com/rir2.wav", rir2_bytes)
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: rir2_bytes)
    y2 = fetch._convolve_rir(speech, sr, spec2, 0, tmp_path / "cache")
    assert np.allclose(y2[160:], speech[:-160], atol=1e-3)
    assert np.allclose(y2[:160], 0.0, atol=1e-3)


def test_fetch_suite_builds_from_local_sources(fetch, tmp_path, monkeypatch):
    sr = 16000
    t = np.arange(2 * sr) / sr
    speech = (0.3 * np.sin(2 * np.pi * 440 * t))[:, None]
    noise = np.random.default_rng(11).standard_normal((2 * sr, 1)) * 0.05
    rir = np.zeros((sr // 10, 1))
    rir[0, 0] = 1.0
    rir[40, 0] = 0.5
    files = {}
    for name, data in (("speech", speech), ("noise", noise), ("rir", rir)):
        p = tmp_path / f"{name}.wav"
        _write_wav(p, data, sr)
        files[f"https://example.com/{name}.wav"] = p.read_bytes()
    monkeypatch.setattr(fetch, "_http_get",
                        lambda url, timeout=180.0: files[url])
    src = _source("https://example.com/speech.wav", files["https://example.com/speech.wav"])
    noise_src = _source("https://example.com/noise.wav", files["https://example.com/noise.wav"])
    rir_src = _source("https://example.com/rir.wav", files["https://example.com/rir.wav"])
    clips = [
        _clip("clean", "clean", src, {"type": "trim", "start_s": 0.0, "duration_s": 1.0}),
        _clip("noisy", "noisy", src, {"type": "mix_noise", "start_s": 0.0, "duration_s": 1.0,
                                      "snr_db": 5.0, "noise_offset_s": 0.0, "noise": noise_src}),
        _clip("reverb", "reverberant", src, {"type": "convolve_rir", "start_s": 0.0,
                                             "duration_s": 1.0, "rir_channel": 0, "rir": rir_src}),
        _clip("clipped", "clipped", src, {"type": "clip", "start_s": 0.0,
                                          "duration_s": 1.0, "threshold": 0.2}),
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(_manifest(clips)), encoding="utf-8")
    out = tmp_path / "clips"
    paths = fetch.fetch_suite(manifest_path, out)
    assert [p.name for p in paths] == ["clean.wav", "noisy.wav", "reverb.wav", "clipped.wav"]
    for p, clip in zip(paths, clips):
        x, got_sr = _read_wav(p)
        assert got_sr == sr and x.shape == (sr, 1)
        assert abs(float(np.max(np.abs(x))) - 0.9) < 1e-3
        assert fetch._clip_matches(p, clip)
    assert fetch.check_suite(manifest_path, out) == []
    # second run uses the cache (no HTTP calls)
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: (_ for _ in ()).throw(
        AssertionError(f"unexpected download {url}")))
    again = fetch.fetch_suite(manifest_path, out, quiet=True)
    assert [p.name for p in again] == [p.name for p in paths]
    # deterministic rebuild: same bytes
    out2 = tmp_path / "clips2"
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: files[url])
    fetch.fetch_suite(manifest_path, out2, force=True, quiet=True)
    for p in paths:
        assert p.read_bytes() == (out2 / p.name).read_bytes(), p.name
    # corrupt a clip -> check reports it, fetch rebuilds it
    (out / "clean.wav").write_bytes(b"not a wav")
    problems = fetch.check_suite(manifest_path, out)
    assert len(problems) == 1 and "clean.wav" in problems[0]
    fetch.fetch_suite(manifest_path, out, quiet=True)
    assert fetch.check_suite(manifest_path, out) == []


def test_fetch_source_checksum_mismatch(fetch, tmp_path, monkeypatch):
    data = b"hello"
    monkeypatch.setattr(fetch, "_http_get", lambda url, timeout=180.0: data)
    spec = {"kind": "url", "url": "https://example.com/x.wav", "sha256": "0" * 64,
            "dataset_name": "d", "license": "CC0", "attribution": "a"}
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch._fetch_source(spec, tmp_path / "cache")


def test_zip_member_and_hf_rows_sources(fetch, tmp_path, monkeypatch):
    payload = b"RIFF-test-payload"
    zpath = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("RIRS_NOISES/real_rirs/test.wav", payload)

    class LocalFile:
        def __init__(self, url):
            self.f = open(zpath, "rb")

        def __getattr__(self, name):
            return getattr(self.f, name)

    fetch._ZIP_CACHE.clear()
    monkeypatch.setattr(fetch, "_HttpRangeFile", LocalFile)
    spec = {"kind": "openslr_zip_member", "url": "https://example.com/bundle.zip",
            "member": "RIRS_NOISES/real_rirs/test.wav", "sha256": _sha(payload),
            "dataset_name": "d", "license": "Apache 2.0", "attribution": "a"}
    cached = fetch._fetch_source(spec, tmp_path / "cache")
    assert cached.read_bytes() == payload
    fetch._ZIP_CACHE.clear()

    audio = b"FLAC-bytes"
    rows = {"rows": [{"row": {"audio": [{"src": "https://cdn.example.com/a.flac"}]}}]}
    calls = []

    def fake_get(url, timeout=180.0):
        calls.append(url)
        if url.startswith(fetch.HF_ROWS_API):
            return json.dumps(rows).encode()
        return audio

    monkeypatch.setattr(fetch, "_http_get", fake_get)
    hf = {"kind": "hf_rows", "dataset": "org/ds", "config": "clean", "split": "validation",
          "row": 3, "sha256": _sha(audio), "dataset_name": "d", "license": "CC BY 4.0",
          "attribution": "a"}
    cached = fetch._fetch_source(hf, tmp_path / "cache")
    assert cached.read_bytes() == audio
    assert any("offset=3" in c for c in calls)
    assert any(c == "https://cdn.example.com/a.flac" for c in calls)


def test_cli_list_check_fetch_and_errors(fetch, tmp_path, monkeypatch, capsys):
    assert fetch.main(["--list"]) == 0
    out = capsys.readouterr().out
    for cat in ("clean", "noisy", "reverberant", "clipped", "multilingual", "wideband"):
        assert cat in out
    assert "CC BY 4.0" in out and "LibriVox" in out
    assert fetch.main(["--check", "--out-dir", str(tmp_path / "empty")]) == 1
    assert "missing" in capsys.readouterr().out
    called = {}

    def fake_fetch(manifest=None, out_dir=None, force=False, quiet=False):
        called["args"] = (manifest, out_dir, force)
        return [tmp_path / "a.wav"]

    monkeypatch.setattr(fetch, "fetch_suite", fake_fetch)
    assert fetch.main(["--out-dir", str(tmp_path / "out"), "--json"]) == 0
    out = capsys.readouterr().out
    assert "built 1 clips" in out
    assert called["args"][1] == str(tmp_path / "out")
    assert json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])["clips"] == 1
    assert fetch.main(["--manifest", str(tmp_path / "nope.json")]) == 2
    assert "manifest not found" in capsys.readouterr().err

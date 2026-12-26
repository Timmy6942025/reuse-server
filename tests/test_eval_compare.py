"""The candidate-vs-production comparison harness (scripts/eval_compare.py)."""
import importlib.util
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_compare.py"

pytestmark = pytest.mark.skipif(
    subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
    reason="ffmpeg not installed")


def _load():
    spec = importlib.util.spec_from_file_location("eval_compare", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _speech(n: int, sr: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    f0 = 130.0 + 12.0 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = np.zeros(n)
    for k in range(1, 20):
        x += np.sin(k * phase + 0.3 * k) / k ** 1.1
    env = 0.15 + 0.85 * np.clip(np.sin(2 * np.pi * 3.5 * t) ** 2, 0, 1) ** 0.7
    x = x * env + 0.01 * rng.standard_normal(n)
    x = x / max(np.max(np.abs(x)), 1e-9) * 0.3
    return x + 0.02 * np.sin(2 * np.pi * 7000.0 * t) * env


def _make_suite(tmp_path: Path, sr: int = 16000):
    """Two 1 s clips (noisy, clipped) with clean ground truth."""
    clips_dir = tmp_path / "clips"
    clean_dir = tmp_path / "clean"
    clips = []
    for i, cond in enumerate(("noisy", "clipped")):
        clean = _speech(sr, sr, seed=i)
        if cond == "noisy":
            x = clean + 0.02 * np.random.default_rng(10 + i).standard_normal(len(clean))
        else:
            x = np.clip(clean * 3.0, -0.2, 0.2)
        cid = f"clip-{cond}"
        _write_wav(clips_dir / f"{cid}.wav", x, sr)
        _write_wav(clean_dir / f"{cid}.wav", clean, sr)
        clips.append({"id": cid, "path": clips_dir / f"{cid}.wav",
                      "clean": clean_dir / f"{cid}.wav", "condition": cond,
                      "language": "en", "device": "synthetic", "notes": None})
    return clips, clips_dir, clean_dir


def _fake_enhance(noise: float, cand_noise: float | None = None, sr: int = 16000):
    calls = []

    def fake(repo, flags, out_dir, clip_paths):
        calls.append((list(flags), Path(out_dir)))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_fp32 = "--amp" in flags and "none" in flags
        is_cand = "candidate" in str(out_dir)
        for p in clip_paths:
            x, s = _decode_wav(p)
            mono = x.mean(axis=1)
            seed = sum(ord(ch) for ch in Path(p).stem)
            n = np.random.default_rng(seed).standard_normal(len(mono))
            if is_fp32:
                scale = 0.0002
            elif is_cand and cand_noise is not None:
                scale = cand_noise
            else:
                scale = noise
            _write_wav(out_dir / f"{Path(p).stem}.enhanced.wav", mono + scale * n, s)
        return {"out_dir": str(out_dir), "done": len(clip_paths), "failed": 0,
                "seconds": 12.0 if is_cand else 18.0, "gpu": "L40S",
                "cost_usd": 0.008 if is_cand else 0.012,
                "audio_seconds": 2.0, "gpu_seconds": 3.0 if is_cand else 4.5,
                "gpu_only_seconds": 2.0 if is_cand else 3.0,
                "cpu_seconds": 0.5, "container_seconds": 14.0 if is_cand else 21.0,
                "_measured_wall_seconds": 12.5 if is_cand else 18.5}
    return fake, calls


def _decode_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        ch, sr = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, "<i2").astype(np.float64).reshape(-1, ch) / 32768.0
    return x, sr


def test_load_suite_manifest_list_and_dict(tmp_path):
    m = _load()
    clips, clips_dir, clean_dir = _make_suite(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([
        {"path": "clips/clip-noisy.wav", "clean": "clean/clip-noisy.wav", "condition": "noisy"},
        {"file": "clips/clip-clipped.wav", "reference": "clean/clip-clipped.wav",
         "category": "clipped", "language": "en"},
    ]))
    suite = m.load_suite(manifest=str(manifest))
    assert [c["id"] for c in suite["clips"]] == ["clip-noisy", "clip-clipped"]
    assert suite["clips"][0]["clean"] == clean_dir / "clip-noisy.wav"
    assert suite["conditions"] == ["clipped", "noisy"]
    # dict with "clips" and tags list
    manifest.write_text(json.dumps({"clips": [
        {"audio": "clips/clip-noisy.wav", "tags": ["noisy", "english"], "id": "a"},
        {"audio": "clips/clip-clipped.wav", "kind": "clipped", "name": "b"},
    ]}))
    suite = m.load_suite(manifest=str(manifest))
    assert suite["clips"][0]["id"] == "a" and suite["clips"][0]["condition"] == "noisy+english"
    assert suite["clips"][1]["id"] == "b" and suite["clips"][1]["condition"] == "clipped"


def test_load_suite_clips_dir_and_clean_dir(tmp_path):
    m = _load()
    _, clips_dir, clean_dir = _make_suite(tmp_path)
    suite = m.load_suite(clips_dir=str(clips_dir), clean_dir=str(clean_dir))
    assert len(suite["clips"]) == 2
    assert all(c["clean"] is not None for c in suite["clips"])
    assert suite["conditions"] == ["unspecified"]
    suite = m.load_suite(clips_dir=str(clips_dir), condition="noisy")
    assert suite["conditions"] == ["noisy"]
    with pytest.raises(FileNotFoundError):
        m.load_suite(clips_dir=str(tmp_path / "nope"))


def test_load_suite_rejects_duplicate_stems(tmp_path):
    m = _load()
    for sub in ("a", "b"):
        _write_wav(tmp_path / sub / "same.wav", _speech(1600, 16000))
    with pytest.raises(ValueError, match="duplicate clip filename stems"):
        m.load_suite(clips_dir=str(tmp_path))


def test_load_suite_builtin(tmp_path):
    m = _load()
    suite = m.load_suite(builtin=True)
    assert len(suite["clips"]) == 2
    assert suite["conditions"] == ["synthetic"]
    assert all(Path(c["path"]).is_file() for c in suite["clips"])


def test_find_output_naming(tmp_path):
    m = _load()
    clip = {"id": "clip-a", "path": tmp_path / "clip-a.wav"}
    out = tmp_path / "out"
    out.mkdir()
    assert m._find_output(out, clip) is None
    (out / "clip-a.enhanced.wav").write_bytes(b"x")
    assert m._find_output(out, clip).name == "clip-a.enhanced.wav"
    (out / "clip-a.enhanced.wav").unlink()
    (out / "clip-a.flac").write_bytes(b"x")
    assert m._find_output(out, clip).name == "clip-a.flac"


def test_is_regression_rules():
    m = _load()
    assert m._is_regression("si_sdr", 43.0, 44.0, 0.5) is True
    assert m._is_regression("si_sdr", 43.8, 44.0, 0.5) is False
    assert m._is_regression("lsd", 0.35, 0.2, 0.1) is True
    assert m._is_regression("lsd", 0.25, 0.2, 0.1) is False
    assert m._is_regression("pesq", 4.5, 4.6, 0.05) is True
    assert m._is_regression("stoi", 0.99, 0.995, 0.005) is True
    # hf_db: only a drop below the reference is a regression
    assert m._is_regression("hf_db", -2.0, 0.0, 0.5) is True
    assert m._is_regression("hf_db", 3.0, 5.0, 0.5) is False  # less HF noise, not lost highs
    assert m._is_regression("hf_db", 0.2, 0.5, 0.5) is False


def test_run_compare_passes_and_exports(tmp_path):
    m = _load()
    clips, _, _ = _make_suite(tmp_path)
    suite = m._finish_suite(clips, "test")
    fake, calls = _fake_enhance(noise=0.0004)
    results = m.run_compare(
        suite, ["si_sdr", "lsd", "stoi", "pesq", "hf_db", "max_abs", "snr_db"],
        run=True, prod_flags=["--sr", "16000"],
        cand_flags=["--sr", "16000", "--window", "30", "--hop", "30"],
        workdir=tmp_path / "work", listening_dir=tmp_path / "listening",
        enhance_fn=fake,
    )
    assert len(calls) == 3  # production, candidate, fp32
    assert results["parity"]["si_sdr_floor"]["passed"] is True
    assert results["parity"]["objective_parity"] == "pass"
    assert results["parity"]["listening"]["status"] == "pending"
    assert results["parity"]["overall"] == "pending_listening"
    assert results["aggregates"]["vs_clean"]["candidate"]["si_sdr"]["n"] == 2
    assert results["aggregates"]["vs_fp32"]["candidate"]["pesq"]["n"] == 2
    assert results["aggregates"]["vs_production"]["candidate"]["si_sdr"]["n"] == 2
    assert results["aggregates"]["vs_clean"]["by_condition"]["noisy"]["candidate"]["si_sdr"]["n"] == 1
    # listening export
    ldir = tmp_path / "listening"
    for name in ("notes.json", "notes.md", "index.html", "manifest.json"):
        assert (ldir / name).is_file(), name
    for cond in ("noisy", "clipped"):
        for f in ("noisy.wav", "clean.wav", "fp32.wav", "production.wav", "candidate.wav"):
            assert (ldir / cond / f"clip-{cond}" / f).is_file(), (cond, f)
    notes = json.loads((ldir / "notes.json").read_text())
    assert set(notes["clips"]) == {"clip-noisy", "clip-clipped"}
    # performance and cost
    perf = results["performance"]
    assert perf["production"]["isolated_gpu"]["gpu_seconds"] == 4.5
    assert perf["production"]["isolated_gpu"]["gpu_only_seconds"] == 3.0
    assert perf["candidate"]["isolated_gpu"]["gpu_seconds"] == 3.0
    assert perf["candidate"]["isolated_gpu"]["gpu_only_seconds"] == 2.0
    assert perf["comparison"]["isolated_gpu_speedup"] == pytest.approx(1.5)
    assert perf["comparison"]["e2e_wall_speedup"] == pytest.approx(1.5)
    assert perf["production"]["end_to_end"]["cost_per_audio_minute_usd"] == pytest.approx(0.012 / (2.0 / 60))
    assert perf["candidate"]["end_to_end"]["cost_per_audio_hour_usd"] == pytest.approx(0.008 / (2.0 / 3600))
    report = m.render_report(results)
    for needle in ("## Verdict", "pending_listening", "Metrics vs clean ground truth",
                   "Metrics vs fp32 reference output", "Metrics vs production output",
                   "Worst-case clips", "Per-condition", "Listening comparison",
                   "Isolated GPU", "End-to-end", "floor only", "Container noise floor"):
        assert needle in report, needle
    assert results["noise_floor"]["measured"] is False
    assert "Not measured in this run" in report
    # sign off listening notes -> overall pass
    for cid in notes["clips"]:
        notes["clips"][cid]["preference"] = "same"
    notes["reviewer"] = "tester"
    signed = tmp_path / "signed.json"
    signed.write_text(json.dumps(notes))
    listening = m.read_listening_notes(str(signed), [c["id"] for c in clips])
    assert listening["status"] == "pass"
    parity = m._parity(results["clips"], results["aggregates"], m.TOLERANCES, 40.0, listening)
    assert parity["overall"] == "pass"


def test_control_measures_noise_floor_and_widens_tolerance(tmp_path):
    m = _load()
    clips, _, _ = _make_suite(tmp_path)
    suite = m._finish_suite(clips, "test")
    calls = []

    def fake(repo, flags, out_dir, clip_paths):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_fp32 = "--amp" in flags and "none" in flags
        is_cand = "candidate" in str(out_dir)
        is_control = "production_control" in str(out_dir)
        calls.append(str(out_dir))
        for p in clip_paths:
            x, s = _decode_wav(p)
            mono = x.mean(axis=1)
            seed = sum(ord(ch) for ch in Path(p).stem)
            n = np.random.default_rng(seed).standard_normal(len(mono))
            if is_fp32:
                scale = 0.0002
            elif is_cand:
                scale = 0.0004
            elif is_control:
                scale = 0.0015  # second production container differs
            else:
                scale = 0.0004
            _write_wav(out_dir / f"{Path(p).stem}.enhanced.wav", mono + scale * n, s)
        return {"out_dir": str(out_dir), "done": len(clip_paths), "failed": 0,
                "seconds": 18.0, "gpu": "L40S", "cost_usd": 0.012,
                "audio_seconds": 2.0, "gpu_seconds": 4.5, "gpu_only_seconds": 3.0,
                "cpu_seconds": 0.5, "container_seconds": 21.0,
                "_measured_wall_seconds": 18.5}

    results = m.run_compare(
        suite, ["si_sdr", "lsd", "max_abs"], run=True,
        prod_flags=["--sr", "16000"], cand_flags=["--sr", "16000"],
        workdir=tmp_path / "work", listening_dir=tmp_path / "listening",
        enhance_fn=fake, control=True,
    )
    assert len(calls) == 4
    nf = results["noise_floor"]
    assert nf["measured"] is True
    assert nf["metrics"]["si_sdr"]["abs_delta"] > 0.0
    assert nf["effective_tolerances"]["si_sdr"] == pytest.approx(
        max(m.TOLERANCES["si_sdr"], nf["metrics"]["si_sdr"]["abs_delta"]))
    assert nf["effective_tolerances"]["si_sdr"] > m.TOLERANCES["si_sdr"]
    chk = next(c for c in results["parity"]["regressions"] if c["metric"] == "si_sdr")
    assert chk["tolerance"] == pytest.approx(nf["effective_tolerances"]["si_sdr"])
    assert chk["configured_tolerance"] == pytest.approx(m.TOLERANCES["si_sdr"])
    assert chk["noise_floor"] == pytest.approx(nf["metrics"]["si_sdr"]["abs_delta"])
    assert results["tolerances"]["effective"]["si_sdr"] == pytest.approx(
        nf["effective_tolerances"]["si_sdr"])
    report = m.render_report(results)
    assert "measured floor" in report
    assert "Production vs control similarity" in report


def test_control_deterministic_production_zero_floor(tmp_path):
    m = _load()
    clips, _, _ = _make_suite(tmp_path)
    suite = m._finish_suite(clips, "test")
    fake, calls = _fake_enhance(noise=0.0004)
    results = m.run_compare(
        suite, ["si_sdr", "lsd", "max_abs"], run=True,
        prod_flags=["--sr", "16000"], cand_flags=["--sr", "16000"],
        workdir=tmp_path / "work", listening_dir=tmp_path / "listening",
        enhance_fn=fake, control=True,
    )
    assert len(calls) == 4
    nf = results["noise_floor"]
    assert nf["measured"] is True
    assert nf["metrics"]["si_sdr"]["abs_delta"] == 0.0
    assert nf["effective_tolerances"]["si_sdr"] == pytest.approx(m.TOLERANCES["si_sdr"])
    assert nf["production_vs_control"]["si_sdr"]["worst"] > 100.0


def test_regression_and_floor_failures(tmp_path):
    m = _load()
    clips, _, _ = _make_suite(tmp_path)
    suite = m._finish_suite(clips, "test")
    # candidate adds much more noise than production -> objective regression
    fake, _ = _fake_enhance(noise=0.0004, cand_noise=0.02)
    results = m.run_compare(
        suite, ["si_sdr", "pesq", "stoi"], run=True,
        prod_flags=["--sr", "16000"], cand_flags=["--sr", "16000"],
        workdir=tmp_path / "work", listening_dir=tmp_path / "listening",
        enhance_fn=fake,
    )
    assert results["parity"]["objective_parity"] == "fail"
    assert results["parity"]["overall"] == "fail"
    failed = [c for c in results["parity"]["regressions"] if not c["passed"]]
    assert failed and any(c["metric"] == "si_sdr" for c in failed)
    # SI-SDR floor: raise the floor above the measured value
    parity = m._parity(results["clips"], results["aggregates"], m.TOLERANCES, 200.0,
                       {"status": "pending"})
    assert parity["si_sdr_floor"]["passed"] is False
    assert parity["objective_parity"] == "fail"
    # listening notes preferring production -> listening fail
    notes = {"clips": {"clip-noisy": {"preference": "production"},
                       "clip-clipped": {"preference": "same"}}}
    p = tmp_path / "notes.json"
    p.write_text(json.dumps(notes))
    listening = m.read_listening_notes(str(p), ["clip-noisy", "clip-clipped"])
    assert listening["status"] == "fail"
    # missing preference -> pending
    notes["clips"]["clip-noisy"]["preference"] = ""
    p.write_text(json.dumps(notes))
    assert m.read_listening_notes(str(p), ["clip-noisy", "clip-clipped"])["status"] == "pending"
    assert m.read_listening_notes(None, ["clip-noisy"])["status"] == "pending"
    assert m.read_listening_notes(str(tmp_path / "missing.json"), ["clip-noisy"])["status"] == "pending"


def test_offline_mode_with_summaries(tmp_path, capsys):
    m = _load()
    clips, _, _ = _make_suite(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([
        {"path": str(c["path"]), "clean": str(c["clean"]), "condition": c["condition"]}
        for c in clips
    ]))
    prod_dir, cand_dir, fp32_dir = tmp_path / "prod", tmp_path / "cand", tmp_path / "fp32"
    for c in clips:
        x, sr = _decode_wav(c["path"])
        clean, _ = _decode_wav(c["clean"])
        mono = clean[:, 0]
        noise = np.random.default_rng(sum(ord(ch) for ch in Path(c["path"]).stem)).standard_normal(len(mono))
        _write_wav(prod_dir / f"{c['id']}.enhanced.wav", mono + 0.001 * noise, sr)
        _write_wav(cand_dir / f"{c['id']}.enhanced.wav", mono + 0.0004 * noise, sr)
        _write_wav(fp32_dir / f"{c['id']}.enhanced.wav", mono + 0.0002 * noise, sr)
    prod_summary = tmp_path / "prod.json"
    cand_summary = tmp_path / "cand.json"
    prod_summary.write_text(json.dumps({
        "seconds": 18.0, "gpu": "L40S", "cost_usd": 0.012, "audio_seconds": 2.0,
        "gpu_seconds": 4.5, "gpu_only_seconds": 3.0, "cpu_seconds": 0.5, "container_seconds": 21.0}))
    cand_summary.write_text(json.dumps({
        "seconds": 12.0, "gpu": "L40S", "cost_usd": 0.008, "audio_seconds": 2.0,
        "gpu_seconds": 3.0, "gpu_only_seconds": 2.0, "cpu_seconds": 0.5, "container_seconds": 14.0}))
    report = tmp_path / "report.md"
    out = tmp_path / "result.json"
    rc = m.main([
        "--manifest", str(manifest), "--prod-dir", str(prod_dir), "--cand-dir", str(cand_dir),
        "--fp32-dir", str(fp32_dir), "--prod-summary", str(prod_summary),
        "--cand-summary", str(cand_summary), "--listening-dir", str(tmp_path / "listen"),
        "--report", str(report), "--out", str(out), "--json",
        "--metrics", "si_sdr,lsd,stoi,pesq,hf_db,max_abs,snr_db",
    ])
    captured = capsys.readouterr().out
    assert rc == 0
    assert report.is_file() and out.is_file()
    assert "pending_listening" in report.read_text()
    res = json.loads(out.read_text())
    assert res["parity"]["objective_parity"] == "pass"
    assert res["performance"]["comparison"]["e2e_wall_speedup"] == pytest.approx(1.5)
    assert "Metrics vs clean ground truth" in captured
    # --require-pass fails while listening is pending
    rc = m.main([
        "--manifest", str(manifest), "--prod-dir", str(prod_dir), "--cand-dir", str(cand_dir),
        "--fp32-dir", str(fp32_dir), "--listening-dir", str(tmp_path / "listen2"),
        "--metrics", "si_sdr,pesq", "--require-pass",
    ])
    assert rc == 1
    # with signed-off notes --require-pass succeeds
    notes = json.loads((tmp_path / "listen" / "notes.json").read_text())
    for cid in notes["clips"]:
        notes["clips"][cid]["preference"] = "candidate"
    signed = tmp_path / "signed.json"
    signed.write_text(json.dumps(notes))
    rc = m.main([
        "--manifest", str(manifest), "--prod-dir", str(prod_dir), "--cand-dir", str(cand_dir),
        "--fp32-dir", str(fp32_dir), "--listening-dir", str(tmp_path / "listen3"),
        "--listening-notes", str(signed), "--metrics", "si_sdr,pesq", "--require-pass",
    ])
    assert rc == 0


def test_cli_list_and_errors(tmp_path, capsys):
    m = _load()
    assert m.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "clean" in out and "fp32" in out and "production" in out
    assert "SI-SDR floor" in out and "listening" in out
    assert "--control" in out and "noise floor" in out
    assert m.main([]) == 0
    assert m.main(["--run", "--manifest", str(tmp_path / "missing.json")]) == 2
    assert m.main(["--prod-dir", str(tmp_path / "a"), "--cand-dir", str(tmp_path / "b"),
                   "--builtin", "--metrics", "nope"]) == 2
    assert m.main(["--prod-dir", str(tmp_path / "a"), "--cand-dir", str(tmp_path / "b"),
                   "--builtin", "--tolerance", "bad"]) == 2
    assert m.main(["--prod-dir", str(tmp_path / "a"), "--cand-dir", str(tmp_path / "b"),
                   "--builtin"]) == 2  # missing output directories


def test_listening_notes_non_object_json_is_pending(tmp_path):
    m = _load()
    p = tmp_path / "notes.json"
    for body in ("[]", '"hello"', "42"):
        p.write_text(body)
        res = m.read_listening_notes(str(p), ["clip-noisy"])
        assert res["status"] == "pending", (body, res)
        assert "JSON object" in res["reason"]


def test_perf_compare_handles_missing_values():
    m = _load()
    p = m._perf({"seconds": 10.0, "gpu": "L40S", "cost_usd": 0.01, "audio_seconds": 60.0}, 60.0)
    assert p["isolated_gpu"]["gpu_only_seconds"] is None
    assert p["isolated_gpu"]["gpu_only_rtf"] is None
    assert p["end_to_end"]["e2e_rtf"] == pytest.approx(10.0 / 60.0)
    assert p["end_to_end"]["cost_per_audio_minute_usd"] == pytest.approx(0.01)
    assert m._perf(None, 60.0) is None
    assert m._perf_compare(p, None) is None

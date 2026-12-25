#!/usr/bin/env python3
"""Build the held-out evaluation set for the architecture/distillation lane.

Clean speech comes from macOS `say` (multilingual TTS, deterministic text) plus
two real human recordings if present. Each clean clip is degraded under a fixed
set of conditions (noise, babble, reverb, clipping, codec, band-limit, mic EQ)
with deterministic seeds, so every candidate sees exactly the same inputs.

    python experiments/distill/make_eval_set.py --out ~/.capy/work/reus-72/eval_set

Outputs:
    <out>/clean/<clip>.wav          48 kHz mono float32 clean ground truth
    <out>/degraded/<clip>__<cond>.wav
    <out>/manifest.json             clip list, conditions, provenance
    <out>/train_clean/<voice>.wav   disjoint TTS voices for distillation training

Real recordings have no clean ground truth: manifest entries carry
"clean": null and are scored against production output only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000

EVAL_VOICES = [
    ("en_US", "Samantha",
     "The morning light came through the windows and filled the quiet room. "
     "She picked up her notes and began to read them aloud to the small group."),
    ("en_GB", "Daniel",
     "Good evening, and welcome to the broadcast. Tonight we are looking at how "
     "coastal towns are preparing for the winter storms ahead."),
    ("es_ES", "Mónica",
     "Buenos días a todos. Hoy vamos a hablar sobre la importancia de cuidar "
     "nuestros parques y jardines durante el verano."),
    ("fr_FR", "Thomas",
     "Bonjour à tous. Aujourd'hui, nous allons découvrir comment les petites "
     "villes améliorent leurs transports publics."),
    ("de_DE", "Anna",
     "Guten Morgen meine Damen und Herren. Heute sprechen wir über neue Wege "
     "für umweltfreundliche Energie in unseren Städten."),
    ("it_IT", "Alice",
     "Buongiorno a tutti. Oggi parliamo di come le biblioteche di quartiere "
     "stanno diventando luoghi di incontro per le famiglie."),
    ("ja_JP", "Kyoko",
     "皆さん、こんにちは。今日は、地域の図書館がどのように変わってきているかについてお話しします。"),
    ("zh_CN", "Tingting",
     "大家好，欢迎收听今天的节目。今天我们想和大家聊一聊城市公园里的变化，"
     "以及它们给居民生活带来的影响。"),
]

TRAIN_VOICES = [
    ("en_US", "Fred",
     "The old train station was quiet on Sunday afternoon. A few travellers "
     "waited on the platform while the rain tapped softly on the roof."),
    ("en_AU", "Karen",
     "We drove out to the coast early in the morning and watched the fishing "
     "boats return with the tide. Everyone was talking about the weather."),
    ("es_MX", "Paulina",
     "La cocina estaba llena de aroma a café recién hecho. Mi abuela siempre "
     "decía que las mejores conversaciones empiezan con una taza caliente."),
    ("fr_FR", "Jacques",
     "Le marché du samedi matin attire des habitants de tous les quartiers. "
     "On y trouve des légumes frais, du pain chaud et beaucoup de bruit."),
    ("pt_BR", "Luciana",
     "O concerto começou pontualmente às oito horas. A orquestra tocou várias "
     "peças conhecidas e o público aplaudiu de pé no final."),
    ("ru_RU", "Milena",
     "Утром шёл снег, и улицы стали совсем белыми. Дети выбежали из домов, "
     "чтобы поиграть в снежки и построить большую крепость."),
    ("ko_KR", "Yuna",
     "주말 아침에는 동네 시장에 사람들이 많이 모입니다. 신선한 과일과 빵 냄새가 "
     "골목까지 퍼져서 걸어 다니는 것만으로도 즐겁습니다."),
    ("hi_IN", "Lekha",
     "सुबह की धूप खिड़की से आकर कमरे में फैल गई। उसने अपनी किताबें उठाईं और "
     "धीरे-धीरे पढ़ने लगी।"),
    ("ar_001", "Majed",
     "في الصباح الباكر كان الهواء بارداً والشارع هادئاً. خرج الناس إلى أعمالهم "
     "وهم يتحدثون عن الطقس الجميل."),
    ("en_IN", "Rishi",
     "The library has a new reading room with large windows and comfortable "
     "chairs. Students come there every evening to study and share ideas."),
    ("en_ZA", "Tessa",
     "The garden was full of flowers after the first rains of the season. "
     "Neighbours stopped to admire them on their way to work."),
    ("en_IE", "Moira",
     "There is a small harbour at the end of the road where the boats are kept "
     "safe during the winter months. It is a peaceful place to walk."),
    ("it_IT", "Alice",
     "La piazza era piena di gente che passeggiava sotto i portici. I bambini "
     "correvano intorno alla fontana mentre gli adulti chiacchieravano."),
    ("de_DE", "Anna",
     "Der Bahnhof wurde im letzten Jahr vollständig renoviert. Jetzt gibt es "
     "dort ein Café, einen Zeitungsladen und viele bequeme Sitzplätze."),
    ("fr_CA", "Amélie",
     "Les enfants ont passé toute la journée au parc à jouer près de la rivière. "
     "Le soir, ils étaient fatigués mais très heureux."),
    ("pt_PT", "Joana",
     "A feira do livro abriu as portas na quinta-feira. Muitos autores "
     "apresentaram os seus novos trabalhos e conversaram com os leitores."),
]

# Real recordings (no clean ground truth). Paths are optional; skipped if absent.
REAL_SOURCES = [
    ("real_sermon_en", "/Users/Timothy/Downloads/3-1-john-1-4-to-1-5-zac-poonen-verse-by-verse-study_PjQIr73F.mp3", 4.0, 10.0),
    ("real_bible_en", "/Users/Timothy/Downloads/36-matthew-1.mp3", 60.0, 10.0),
]

CONDITIONS = [
    "clean",
    "noisy_white_5db",
    "noisy_pink_10db",
    "babble_5db",
    "reverb_0.5s",
    "clip_0.5",
    "codec_mp3_32k",
    "band_8k",
    "band_16k",
    "mic_eq",
]


def _say(voice: str, text: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["say", "-v", voice, "--data-format=LEF32@48000",
                        "-o", str(out), text], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"say failed for {voice}: {r.stderr.strip()}")


def _load(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = signal.resample_poly(x, SR, sr).astype(np.float32)
    return x.astype(np.float32)


def _save(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0).astype(np.float32), SR, subtype="FLOAT")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def _add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    n = min(len(x), len(noise))
    x, noise = x[:n], noise[:n]
    scale = _rms(x) / max(_rms(noise), 1e-12) * 10 ** (-snr_db / 20.0)
    return (x + noise * scale).astype(np.float32)


def _white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0.0
    y = np.fft.irfft(spec, n=n)
    return (y / max(np.std(y), 1e-12)).astype(np.float32)


def _babble(n: int, rng: np.random.Generator, pool: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    for _ in range(6):
        src = pool[int(rng.integers(0, len(pool)))]
        if len(src) < n:
            src = np.tile(src, int(np.ceil(n / len(src))))
        off = int(rng.integers(0, max(1, len(src) - n)))
        seg = src[off:off + n]
        out[:len(seg)] += seg * float(rng.uniform(0.5, 1.0))
    return (out / max(np.std(out), 1e-12)).astype(np.float32)


def _reverb(x: np.ndarray, rng: np.random.Generator, rt60: float = 0.5) -> np.ndarray:
    n = len(x)
    tau = rt60 / 6.9078
    t = np.arange(int(rt60 * SR)) / SR
    tail = rng.standard_normal(len(t)) * np.exp(-t / tau)
    tail[0] = 0.0
    # direct-to-reverberant ratio ~0 dB: normalize the tail's energy to the direct path
    tail /= max(np.sqrt(np.sum(tail ** 2)), 1e-12)
    h = np.concatenate([[1.0], tail * 1.0]).astype(np.float32)
    y = signal.fftconvolve(x, h, mode="full")[:n]
    return (y / max(np.max(np.abs(y)), 1e-9) * max(np.max(np.abs(x)), 1e-9)).astype(np.float32)


def _clip(x: np.ndarray, level: float = 0.5) -> np.ndarray:
    peak = max(float(np.max(np.abs(x))), 1e-9)
    y = x / peak
    return np.clip(y, -level, level).astype(np.float32)


def _codec_mp3(x: np.ndarray, bitrate: str = "32k") -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.wav"
        dst = Path(td) / "out.mp3"
        sf.write(str(src), x, SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                        "-c:a", "libmp3lame", "-b:a", bitrate, "-ar", str(SR), "-ac", "1",
                        str(dst)], check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(dst),
                              "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def _band_limit(x: np.ndarray, sr_low: int) -> np.ndarray:
    down = signal.resample_poly(x, sr_low, SR).astype(np.float32)
    up = signal.resample_poly(down, SR, sr_low).astype(np.float32)
    n = min(len(x), len(up))
    return up[:n]


def _mic_eq(x: np.ndarray) -> np.ndarray:
    sos_hp = signal.butter(2, 100, "hp", fs=SR, output="sos")
    sos_lp = signal.butter(4, 6000, "lp", fs=SR, output="sos")
    y = signal.sosfilt(sos_hp, x)
    y = signal.sosfilt(sos_lp, y)
    # presence bump around 2.5 kHz
    b, a = signal.iirpeak(2500, Q=1.2, fs=SR)
    y = y + 0.6 * signal.lfilter(b, a, y)
    y = np.tanh(y * 1.4) / 1.4
    return y.astype(np.float32)


def _degrade(x: np.ndarray, cond: str, rng: np.random.Generator,
             babble_pool: list[np.ndarray]) -> np.ndarray:
    if cond == "clean":
        return x
    if cond == "noisy_white_5db":
        return _add_noise(x, _white_noise(len(x), rng), 5.0)
    if cond == "noisy_pink_10db":
        return _add_noise(x, _pink_noise(len(x), rng), 10.0)
    if cond == "babble_5db":
        return _add_noise(x, _babble(len(x), rng, babble_pool), 5.0)
    if cond == "reverb_0.5s":
        return _reverb(x, rng, 0.5)
    if cond == "clip_0.5":
        return _clip(x, 0.5)
    if cond == "codec_mp3_32k":
        return _codec_mp3(x, "32k")
    if cond == "band_8k":
        return _band_limit(x, 8000)
    if cond == "band_16k":
        return _band_limit(x, 16000)
    if cond == "mic_eq":
        return _mic_eq(x)
    raise ValueError(cond)


def _extract_real(src: str, start: float, dur: float) -> np.ndarray | None:
    p = Path(src)
    if not p.is_file():
        return None
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur),
                          "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True)
    if raw.returncode != 0 or len(raw.stdout) < SR * 2:
        return None
    return np.frombuffer(raw.stdout, np.float32).copy()


def build(out: Path, with_real: bool = True) -> dict:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "clean").mkdir(parents=True)
    (out / "degraded").mkdir(parents=True)
    (out / "train_clean").mkdir(parents=True)

    tmp = out / "_tts"
    tmp.mkdir()
    clean: dict[str, np.ndarray] = {}
    manifest = {"sr": SR, "conditions": CONDITIONS, "clips": [], "train_clean": []}

    for lang, voice, text in EVAL_VOICES:
        stem = f"tts_{lang}_{voice.lower()}"
        p = tmp / f"{stem}.wav"
        _say(voice, text, p)
        x = _load(p)
        clean[stem] = x
        _save(out / "clean" / f"{stem}.wav", x)
        manifest["clips"].append({"id": stem, "kind": "tts", "language": lang,
                                  "voice": voice, "clean": f"clean/{stem}.wav",
                                  "duration_s": round(len(x) / SR, 3)})

    train_pool: list[np.ndarray] = []
    for lang, voice, text in TRAIN_VOICES:
        stem = f"train_{lang}_{voice.lower()}"
        p = tmp / f"{stem}.wav"
        _say(voice, text, p)
        x = _load(p)
        _save(out / "train_clean" / f"{stem}.wav", x)
        train_pool.append(x)
        manifest["train_clean"].append({"id": stem, "language": lang, "voice": voice,
                                        "duration_s": round(len(x) / SR, 3)})

    if with_real:
        for stem, src, start, dur in REAL_SOURCES:
            x = _extract_real(src, start, dur)
            if x is None:
                continue
            _save(out / "clean" / f"{stem}.wav", x)
            manifest["clips"].append({"id": stem, "kind": "real", "language": "en",
                                      "voice": Path(src).name, "clean": f"clean/{stem}.wav",
                                      "duration_s": round(len(x) / SR, 3)})

    for ci, clip in enumerate(manifest["clips"]):
        x = clean.get(clip["id"])
        if x is None:
            x = _load(out / clip["clean"])
        for cond in CONDITIONS:
            rng = np.random.default_rng(10000 + ci * 100 + CONDITIONS.index(cond))
            y = _degrade(x, cond, rng, train_pool)
            rel = f"degraded/{clip['id']}__{cond}.wav"
            _save(out / rel, y)
            manifest.setdefault("files", []).append({
                "id": f"{clip['id']}__{cond}", "clip": clip["id"], "condition": cond,
                "clean": clip["clean"] if cond == "clean" else clip["clean"],
                "degraded": rel, "duration_s": round(len(y) / SR, 3),
                "has_clean_gt": clip["kind"] == "tts",
            })

    shutil.rmtree(tmp)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path.home() / ".capy/work/reus-72/eval_set"))
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    m = build(Path(a.out), with_real=not a.no_real)
    print(f"wrote {a.out}: {len(m['clips'])} clips, {len(m['files'])} degraded files, "
          f"{len(m['train_clean'])} train clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

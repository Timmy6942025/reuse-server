"""Local correctness: candidate process_audio_stream vs process_audio."""
from __future__ import annotations

import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

import os
CAND = Path(os.environ.get("REUS_CAND_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(CAND))

import pipeline  # noqa: E402
from pipeline import process_audio, process_audio_stream  # noqa: E402


def make_wav(path: Path, seconds=12.0, sr=48000, channels=1, dual_mono=False, tag=False):
    t = np.arange(int(seconds * sr)) / sr
    chans = []
    for c in range(channels):
        if dual_mono and c > 0:
            chans.append(chans[0])
        else:
            x = 0.25 * np.sin(2 * np.pi * (220 + 110 * c) * t) + 0.1 * np.sin(2 * np.pi * (660 + 110 * c) * t)
            chans.append((x * 32767).astype("<i2"))
    data = np.stack(chans, axis=1) if channels > 1 else chans[0]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


class FakeEnh:
    def __init__(self, gain=0.8, linear=False):
        self.gain = gain
        self.linear = linear

    def __call__(self, wav, sr):
        x = np.asarray(wav, dtype=np.float32) * self.gain
        if not self.linear:
            x = np.tanh(x)
        return x.astype(np.float32)


def run_case(name, gain=0.8, linear=False, channels=1, dual_mono=False, tag=False,
             window=4.0, hop=2.0, out_fmt="flac", sr=48000, mono=False):
    d = Path(tempfile.mkdtemp(prefix="cand_test_"))
    src = d / "in.wav"
    make_wav(src, channels=channels, dual_mono=dual_mono, tag=tag)
    data = src.read_bytes()
    prod = d / f"prod.{out_fmt}"
    process_audio(FakeEnh(gain, linear), data, ".wav", sr, window, hop, True,
                  None, out_fmt, mono=mono, out_path=str(prod))
    chunks = []
    stream_path = d / f"stream.{out_fmt}"
    res = process_audio_stream(FakeEnh(gain, linear), data, ".wav", sr, window, hop, True,
                               None, out_fmt, mono=mono, out_path=str(stream_path),
                               chunk_sink=chunks.append)
    out = bytearray()
    for c in chunks:
        assert c[0] == "chunk"
        out.extend(c[3])
    if res["header"]:
        out[:len(res["header"])] = res["header"]
    patched = d / f"patched.{out_fmt}"
    patched.write_bytes(bytes(out))
    a = prod.read_bytes()
    b = patched.read_bytes()
    same = a == b
    print(f"{name}: prod={len(a)} stream={len(b)} chunks={len(chunks)} "
          f"restarted={res['restarted']} identical={same}")
    if not same:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print("  first diff at", i, a[i:i+16].hex(), b[i:i+16].hex())
                break
        print("  sizes", len(a), len(b))
    return same


if __name__ == "__main__":
    pipeline.STREAM_CHUNK = 65536
    results = [
        run_case("mono_normal", 0.8),
        run_case("mono_overshoot", 4.0, linear=True),
        run_case("mono_single_window", 0.8, window=20.0, hop=10.0),
        run_case("stereo_normal", 0.8, channels=2),
        run_case("stereo_overshoot", 4.0, linear=True, channels=2),
        run_case("stereo_dual_mono", 0.8, channels=2, dual_mono=True),
        run_case("mono_wav_out", 0.8, out_fmt="wav"),
        run_case("stereo_wav_out", 0.8, channels=2, out_fmt="wav"),
        run_case("mono_mp3_fallback", 0.8, out_fmt="mp3"),
        run_case("mono_sr_mismatch", 0.8, sr=24000),
        run_case("mono_mono_flag_stereo", 0.8, channels=2, mono=True),
    ]
    print("ALL OK" if all(results) else "MISMATCH")
    sys.exit(0 if all(results) else 1)

"""Local correctness check: streaming output must be byte-identical to production."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import process_audio  # noqa: E402
import streaming  # noqa: E402
from streaming import HEADER_PATCH, process_audio_stream  # noqa: E402


def make_wav(path: Path, seconds: float = 12.0, sr: int = 48000):
    import wave
    t = np.arange(int(seconds * sr)) / sr
    x = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
    x = (x * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


class FakeEnh:
    def __init__(self, gain=0.8, linear=False):
        self.gain = gain
        self.linear = linear

    def __call__(self, wav, sr):
        x = np.asarray(wav, dtype=np.float32) * self.gain
        if not self.linear:
            x = np.tanh(x)
        return x.astype(np.float32)


def run_case(name, gain, window=4.0, hop=2.0, linear=False):
    d = Path(tempfile.mkdtemp(prefix="stream_test_"))
    src = d / "in.wav"
    make_wav(src)
    data = src.read_bytes()
    prod = d / "prod.flac"
    process_audio(FakeEnh(gain, linear), data, ".wav", 48000, window, hop, True,
                  None, "flac", mono=True, out_path=str(prod))
    chunks = []
    stream_path = d / "stream.flac"
    res = process_audio_stream(FakeEnh(gain, linear), data, ".wav", 48000, window, hop, True,
                               None, "flac", mono=True, out_path=str(stream_path),
                               chunk_sink=chunks.append)
    # reassemble chunks + patch header, as the client would
    out = bytearray()
    for c in chunks:
        assert c[0] == "chunk"
        out.extend(c[3])
    out[:len(res["header"])] = res["header"]
    patched = d / "patched.flac"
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
    streaming.STREAM_CHUNK = 65536
    ok1 = run_case("normal", 0.8)
    ok2 = run_case("overshoot", 4.0, linear=True)
    ok3 = run_case("single_window", 0.8, window=20.0, hop=10.0)
    print("ALL OK" if (ok1 and ok2 and ok3) else "MISMATCH")
    sys.exit(0 if (ok1 and ok2 and ok3) else 1)

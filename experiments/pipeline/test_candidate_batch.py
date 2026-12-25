"""Local checks for candidate batch streaming + client stream consumer."""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

import os
CAND = Path(os.environ.get("REUS_CAND_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(CAND))

import cli  # noqa: E402
import modal_app as ma  # noqa: E402
import pipeline  # noqa: E402


def make_wav(path: Path, seconds=1.0, sr=16000, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    data = np.repeat(x[:, None], channels, axis=1) if channels > 1 else x
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return path.read_bytes()


class Passthrough:
    def __call__(self, wav, sr):
        return np.asarray(wav, dtype=np.float32) * 0.8


def test_batch_stream():
    d = Path(tempfile.mkdtemp(prefix="batch_stream_"))
    items = [(f"{n}.wav", ".wav", make_wav(d / f"{n}.wav")) for n in "ab"]
    # non-streaming reference
    ref = list(ma._batch_events(lambda amp: Passthrough(), list(items), 16000, 0.5, 0.25,
                                out_fmt="flac"))
    ref_chunks = {}
    for e in ref:
        if isinstance(e, tuple):
            _, name, ci, ct, data = e
            ref_chunks.setdefault(name, []).append((ci, data))
    ref_bytes = {n: b"".join(x[1] for x in sorted(v)) for n, v in ref_chunks.items()}
    # streaming
    stream = list(ma._batch_events(lambda amp: Passthrough(), list(items), 16000, 0.5, 0.25,
                                   out_fmt="flac", stream=True))
    events = [json.loads(e) for e in stream if not isinstance(e, tuple)]
    chunks = [e for e in stream if isinstance(e, tuple)]
    done = {e["file"]: e for e in events if e["stage"] == "done"}
    assert set(done) == {"a.wav", "b.wav"}, done
    for name in ("a.wav", "b.wav"):
        data = bytearray()
        for c in chunks:
            if c[1] == name:
                assert c[3] == 0  # streaming total unknown
                data.extend(c[4])
        hdr = base64.b64decode(done[name]["header"])
        data[:len(hdr)] = hdr
        assert bytes(data) == ref_bytes[name], (name, len(data), len(ref_bytes[name]))
        assert done[name]["chunks"] == sum(1 for c in chunks if c[1] == name)
        assert done[name]["size"] == len(ref_bytes[name])
    print("batch stream: OK", {n: (done[n]["chunks"], done[n]["size"]) for n in done})


def test_consume_stream_protocol():
    d = Path(tempfile.mkdtemp(prefix="consume_"))
    part = d / "out.flac"
    hdr = b"HDR!"
    stream = [
        ("chunk", 0, 0, b"old0"),
        ("chunk", 1, 0, b"old1"),
        json.dumps({"stage": "restart"}),
        ("chunk", 0, 0, b"new0"),
        ("chunk", 1, 0, b"new1"),
        json.dumps({"stage": "done", "chunks": 2, "header": base64.b64encode(hdr).decode()}),
    ]
    info = cli._consume_stream(iter(stream), part)
    assert info["complete"] is True and info["expected"] == 2 and info["seen"] == 2, info
    assert part.read_bytes() == b"HDR!new1", part.read_bytes()
    # non-streaming shape still works
    part2 = d / "out2.flac"
    info2 = cli._consume_stream(iter([("chunk", 0, 2, b"ab"), ("chunk", 1, 2, b"cd")]), part2)
    assert info2["complete"] is True and part2.read_bytes() == b"abcd"
    print("consume stream protocol: OK")


if __name__ == "__main__":
    test_batch_stream()
    test_consume_stream_protocol()

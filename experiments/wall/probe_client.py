"""Client-side timeline of the real ephemeral run_stream path (production image).

Logs every event with local arrival time and the container's own `elapsed`,
plus chunk arrival times. Usage:

  python experiments/wall/probe_client.py INPUT [--mono] [--out JSON]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modal_app  # noqa: E402


def main():
    src = Path(sys.argv[1])
    mono = "--mono" in sys.argv
    out_json = None
    if "--out" in sys.argv:
        out_json = Path(sys.argv[sys.argv.index("--out") + 1])
    data = src.read_bytes()
    t0 = time.time()
    rec = {"input": str(src), "bytes": len(data), "mono": mono, "events": [], "chunks": []}
    with modal_app.app.run():
        rec["app_run_s"] = round(time.time() - t0, 3)
        t_submit = time.time()
        rec["submit_s"] = round(t_submit - t0, 3)
        fn = modal_app.Enhance()
        stream = fn.run_stream.remote_gen(
            audio=data, suffix=src.suffix or ".flac", sr=48000, window=0.0, hop=0.0,
            silence_skip=True, mono=mono, amp="bf16", start=0.0, end=0.0,
            out_fmt="flac", stream=True)
        for item in stream:
            now = round(time.time() - t0, 3)
            if isinstance(item, tuple) and item and item[0] == "chunk":
                _, ci, ct, chunk = item
                rec["chunks"].append({"t": now, "i": ci, "total": ct, "bytes": len(chunk)})
                continue
            ev = json.loads(item)
            rec["events"].append({"t": now, **ev})
    rec["wall_s"] = round(time.time() - t0, 3)
    if out_json:
        out_json.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("events", "chunks")}, indent=1))
    for e in rec["events"]:
        if e.get("stage") != "enhancing" or e.get("windows_done") in (0, 1) or e.get("progress") in (0.0, 1.0):
            print("EV", e.get("t"), e.get("stage"), {k: v for k, v in e.items() if k not in ("t", "stage", "header")})
    if rec["chunks"]:
        print("CHUNKS", len(rec["chunks"]), "first", rec["chunks"][0]["t"], "last", rec["chunks"][-1]["t"])


if __name__ == "__main__":
    main()

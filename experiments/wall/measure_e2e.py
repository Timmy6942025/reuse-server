"""End-to-end CLI A/B: baseline (main 60b5384a) vs candidate, interleaved runs.

Runs the real `cli.py enhance` ephemeral path for 600 s mono and stereo files
in both batch mode (--out-dir, the REUS-74 benchmark command) and single-file
mode, recording wall time, the --json summary and stage timestamps.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

PY = "/Users/Timothy/.capy/work/reuse-test-venv/bin/python"
BASE = Path("/Users/Timothy/.capy/work/reus77/base")
CAND = Path("/Users/Timothy/.capy/worktrees/jam_01MAPEJ4VV5NWHW3MC4C1BPB71/reuse-server")
WORK = Path("/Users/Timothy/.capy/work/reus77/e2e")
MONO = "/Users/Timothy/.capy/work/reus-60/sermon600.wav"
STEREO = "/Users/Timothy/.capy/work/reus70-bench/clip600-stereo16.wav"


def run_one(repo: Path, label: str, args: list[str]) -> dict:
    t0 = time.time()
    proc = subprocess.Popen([PY, "cli.py", "enhance", *args], cwd=str(repo),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    events = []
    out_lines = []
    lock = threading.Lock()

    def read_err():
        while True:
            chunk = os.read(proc.stderr.fileno(), 4096)
            if not chunk:
                break
            now = round(time.time() - t0, 2)
            text = chunk.decode("utf-8", "replace")
            with lock:
                for piece in text.replace("\r", "\n").split("\n"):
                    piece = piece.strip()
                    if piece and ("enhancing" in piece or "decoding" in piece
                                  or "encoding" in piece or "error" in piece.lower()
                                  or "done in" in piece):
                        events.append({"t": now, "text": piece[:160]})

    def read_out():
        for line in iter(proc.stdout.readline, b""):
            now = round(time.time() - t0, 2)
            text = line.decode("utf-8", "replace").rstrip("\n")
            with lock:
                out_lines.append({"t": now, "text": text})

    th1 = threading.Thread(target=read_err)
    th2 = threading.Thread(target=read_out)
    th1.start(); th2.start()
    rc = proc.wait()
    th1.join(); th2.join()
    wall = time.time() - t0
    summary = {}
    for ln in reversed(out_lines):
        if ln["text"].startswith("{"):
            try:
                summary = json.loads(ln["text"])
            except Exception:
                pass
            break
    first_ev = next((e["t"] for e in events if "enhancing" in e["text"]), None)
    done_ev = next((e["t"] for e in events if "done in" in e["text"]), None)
    return {"label": label, "repo": str(repo), "args": args, "rc": rc,
            "wall_s": round(wall, 2), "summary": summary, "events": events,
            "first_event_s": first_ev, "done_s": done_ev,
            "stderr_tail": "\n".join(e["text"] for e in events[-5:])}


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else WORK / "results.json"
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    WORK.mkdir(parents=True, exist_ok=True)
    cases = [
        ("mono_batch", MONO, ["--out-dir", str(WORK / "mono_batch"), "--out-ext", "flac",
                              "--json", "--sr", "48000", "--amp", "bf16", "--mono"]),
        ("stereo_batch", STEREO, ["--out-dir", str(WORK / "stereo_batch"), "--out-ext", "flac",
                                  "--json", "--sr", "48000", "--amp", "bf16"]),
        ("mono_single", MONO, [str(WORK / "mono_single.flac"), "--json", "--sr", "48000",
                               "--amp", "bf16", "--mono", "--force"]),
        ("stereo_single", STEREO, [str(WORK / "stereo_single.flac"), "--json", "--sr", "48000",
                                   "--amp", "bf16", "--force"]),
    ]
    results = []
    if out_path.is_file():
        try:
            results = json.loads(out_path.read_text())
        except Exception:
            results = []
    for case, src, flags in cases:
        if only and case not in only:
            continue
        for r in range(runs):
            for variant, repo in (("base", BASE), ("cand", CAND)):
                prefix = f"{case}_{variant}_"
                n = sum(1 for x in results if x["label"].startswith(prefix))
                label = f"{prefix}{n + 1}"
                rec = run_one(repo, label, [src, *flags])
                results.append(rec)
                out_path.write_text(json.dumps(results, indent=1))
                s = rec["summary"]
                print(f"{label}: rc={rec['rc']} wall={rec['wall_s']} "
                      f"first={rec['first_event_s']} done={rec['done_s']} "
                      f"seconds={s.get('seconds')} gpu={s.get('gpu_seconds')} "
                      f"gpu_only={s.get('gpu_only_seconds')} "
                      f"cost={s.get('cost_usd')}", flush=True)


if __name__ == "__main__":
    main()

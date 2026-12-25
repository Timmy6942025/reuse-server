#!/usr/bin/env python3
"""Run a command, timestamp stdout/stderr chunks, print a JSON timing summary.

Used to measure the real `reuse enhance` CLI path end to end: process start ->
decoding event -> enhancing event -> encoding event -> done -> exit.
Each stderr chunk is recorded with its arrival time (including partial lines
such as the `\\r`-redrawn progress bar and status lines).
"""
import json
import os
import subprocess
import sys
import threading
import time

cmd = sys.argv[1:]
out_path = os.environ.get("TIMED_OUT")
t0 = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        bufsize=0)
chunks = []
stdout_lines = []
lock = threading.Lock()


def read_stderr():
    while True:
        chunk = os.read(proc.stderr.fileno(), 4096)
        if not chunk:
            break
        now = round(time.time() - t0, 2)
        text = chunk.decode("utf-8", "replace")
        with lock:
            chunks.append({"t": now, "text": text})


def read_stdout():
    for line in iter(proc.stdout.readline, b""):
        now = round(time.time() - t0, 2)
        text = line.decode("utf-8", "replace").rstrip("\n")
        with lock:
            stdout_lines.append({"t": now, "text": text})


th1 = threading.Thread(target=read_stderr)
th2 = threading.Thread(target=read_stdout)
th1.start()
th2.start()
rc = proc.wait()
th1.join()
th2.join()
wall = time.time() - t0

# split the raw stderr chunks into pieces, keeping each chunk's arrival time
events = []
for c in chunks:
    for piece in c["text"].replace("\r", "\n").split("\n"):
        piece = piece.strip()
        if piece:
            events.append({"t": c["t"], "text": piece})

summary = {"cmd": cmd, "rc": rc, "wall_s": round(wall, 2),
           "stdout": stdout_lines, "stderr_events": events}
if out_path:
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=1)
print(json.dumps(summary, indent=1))

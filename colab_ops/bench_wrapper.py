#!/usr/bin/env python3
"""Stream /content/crux_runs/crux_t4_55m/bench_t4_55m.py stdout live over Jupyter IOPub."""

import subprocess
import sys

proc = subprocess.Popen(
    [sys.executable, "-u", "/content/crux_runs/crux_t4_55m/bench_t4_55m.py"],
    cwd="/content/crux_model",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)

#!/usr/bin/env python3
"""Remote Colab Step 4 preflight: run single real step with FP16 GradScaler and print peak VRAM."""

import os
import subprocess
import sys

env = os.environ.copy()
env["PYTHONPATH"] = "/content/crux_model"
env["PYTHONUNBUFFERED"] = "1"

res = subprocess.run(
    [
        sys.executable,
        "-u",
        "/content/crux_model/scripts/colab_train_driver.py",
        "--config",
        "/content/crux_model/configs/crux_t4_55m.yaml",
        "--data-dir",
        "/content/crux_data/final",
        "--output-dir",
        "/content/crux_runs/crux_t4_55m",
        "--verify-only",
    ],
    cwd="/content/crux_model",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
print(res.stdout, flush=True)
if res.returncode != 0:
    raise SystemExit(res.returncode)

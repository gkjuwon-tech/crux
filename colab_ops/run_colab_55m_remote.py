#!/usr/bin/env python3
"""Remote Colab entrypoint launched via `colab exec --timeout 0` to run full 55M training in a clean subprocess."""

import os
import subprocess
import sys
from pathlib import Path

run_dir = Path("/content/crux_runs/crux_t4_55m")
run_dir.mkdir(parents=True, exist_ok=True)
log_path = run_dir / "train.log"

env = os.environ.copy()
env["PYTHONPATH"] = "/content/crux_model"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    "-u",
    "/content/crux_model/scripts/colab_train_driver.py",
    "--config",
    "/content/crux_model/configs/crux_t4_55m.yaml",
    "--data-dir",
    "/content/crux_data/final",
    "--output-dir",
    str(run_dir),
    "--stage",
    "all",
    "--resume",
    "auto",
    "--build-index",
]

print("[ColabLauncher] Starting subprocess:", " ".join(cmd), flush=True)
with open(log_path, "a", encoding="utf-8") as log_f:
    proc = subprocess.Popen(
        cmd,
        cwd="/content/crux_model",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    gpu_logged_initial = False
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_f.write(line)
        if (not gpu_logged_initial and "[S1    25/" in line) or line.startswith("[Eval Stage"):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                        "--format=csv,noheader",
                    ],
                    timeout=5,
                ).decode().strip()
                gpu_line = f"[GPU-LIVE] {smi}\n"
                sys.stdout.write(gpu_line)
                sys.stdout.flush()
                log_f.write(gpu_line)
                if "[S1    25/" in line:
                    gpu_logged_initial = True
            except Exception:
                pass
        log_f.flush()
    rc = proc.wait()

print(f"[ColabLauncher] Subprocess exited with code {rc}", flush=True)
if rc != 0:
    raise SystemExit(rc)

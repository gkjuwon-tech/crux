#!/usr/bin/env python3
"""
Self-Healing Autonomous Google Colab T4 Supervisor (`crux_colab_supervisor.py`).

Responsibilities:
1. Launch detached training on Colab (`start_new_session=True`) so 60m WebSocket idle never kills it.
2. Refresh proxy/OAuth tokens continuously every 45s & mirror train.log, metrics.jsonl, eval reports, and checkpoints atomically.
3. Run lightweight 1s `colab exec` heartbeats every 2 minutes verifying `train.pid` + logging `[GPU-LIVE] nvidia-smi`.
4. On any disconnect / quota preemption / crash before `test_report.json` + `ckpt_final.pt`, automatically re-provision T4,
   re-upload `crux_model.tar.gz` + 1.2GB dataset + local latest checkpoint (all SHA-256 verified), and resume `--resume auto`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from colab_cli.common import state

SESSION_NAME = "crux-t4"
COLAB_BIN = "/home/antigravity/.colab-venv/bin/colab"
SCRATCH_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/00a72332-9f3b-4165-9d76-41e59edc2105/scratch")
LOCAL_RUN_DIR = Path("/home/antigravity/crux_runs/crux_t4_55m")
LOCAL_DATA_DIR = Path("/home/antigravity/crux_data/final")
SHA_MANIFEST = LOCAL_RUN_DIR / "local_data.sha256"
CODE_TAR = SCRATCH_DIR / "crux_model.tar.gz"
STATE_JSON = LOCAL_RUN_DIR / "supervisor_state.json"
SUPERVISOR_LOG = LOCAL_RUN_DIR / "supervisor.log"
LIVE_LOG = LOCAL_RUN_DIR / "train_live.log"
FINISH_MARKER = LOCAL_RUN_DIR / "GOAL_FINISHED.marker"

REMOTE_REL_RUN = "content/crux_runs/crux_t4_55m"
CHUNK_BYTES = 12 * 1024 * 1024
POLL_INTERVAL_SEC = 45
HEARTBEAT_EVERY_N_CYCLES = 3  # ~135s

SYNC_TARGETS = [
    "resolved_config.yaml",
    "metrics.jsonl",
    "val_stage1_latest.md",
    "val_stage2_latest.md",
    "val_stage3_latest.md",
    "test_report.md",
    "test_report.json",
    "ckpt_best.pt",
    "ckpt_latest.pt",
    "ckpt_final.pt",
]

DATA_FILES = [
    "crux_items_val.parquet",
    "crux_items_test.parquet",
    "crux_twins_val.parquet",
    "crux_twins_test.parquet",
    "crux_twins_train.parquet",
    "crux_items_train.parquet",
    "crux_dataloader.py",
    "dataset_card.json",
    "audit_report.md",
]


def slog(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[SUP {ts}] {msg}"
    print(line, flush=True)
    LOCAL_RUN_DIR.mkdir(parents=True, exist_ok=True)
    with open(SUPERVISOR_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_live_log(text: str) -> None:
    if not text:
        return
    with open(LIVE_LOG, "a", encoding="utf-8") as f:
        f.write(text)


def load_sv_state() -> dict:
    if STATE_JSON.exists():
        try:
            return json.loads(STATE_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"log_offset": 0, "files": {}, "recoveries": 0}


def save_sv_state(data: dict) -> None:
    tmp = LOCAL_RUN_DIR / "supervisor_state.json.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_JSON)


def run_colab_cli(args: List[str], input_text: Optional[str] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [COLAB_BIN, *args],
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def exec_remote_python(code: str, timeout: int = 120) -> Tuple[int, str, str]:
    cp = run_colab_cli(["exec", "-s", SESSION_NAME, "--timeout", str(timeout)], input_text=code, timeout=timeout + 20)
    return cp.returncode, cp.stdout, cp.stderr


def launch_detached_remote() -> int:
    code = r'''
import os, subprocess, sys, time
from pathlib import Path

run_dir = Path("/content/crux_runs/crux_t4_55m")
run_dir.mkdir(parents=True, exist_ok=True)
pid_file = run_dir / "train.pid"

if pid_file.exists():
    try:
        old_pid = int(pid_file.read_text().strip())
        stat_p = Path(f"/proc/{old_pid}/stat")
        if stat_p.exists() and " Z " not in stat_p.read_text():
            os.kill(old_pid, 0)
            print(f"DETACHED_ALREADY_ALIVE pid={old_pid}")
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass

env = os.environ.copy()
env["PYTHONPATH"] = "/content/crux_model"
env["PYTHONUNBUFFERED"] = "1"

log_f = open(run_dir / "train.log", "a", encoding="utf-8")
log_f.write("\n[Supervisor] Launching detached colab_train_driver.py...\n")
log_f.flush()

proc = subprocess.Popen(
    [
        sys.executable, "-u", "/content/crux_model/scripts/colab_train_driver.py",
        "--config", "/content/crux_model/configs/crux_t4_55m.yaml",
        "--data-dir", "/content/crux_data/final",
        "--output-dir", str(run_dir),
        "--stage", "all",
        "--resume", "auto",
        "--build-index",
    ],
    cwd="/content/crux_model",
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
pid_file.write_text(str(proc.pid))
log_f.close()
time.sleep(2.0)
poll = proc.poll()
print(f"DETACHED_LAUNCHED pid={proc.pid} poll={poll}")
'''
    rc, out, err = exec_remote_python(code, timeout=60)
    if rc != 0:
        raise RuntimeError(f"launch_detached_remote failed rc={rc}: out={out} err={err}")
    for line in out.splitlines():
        if "DETACHED_LAUNCHED" in line or "DETACHED_ALREADY_ALIVE" in line:
            slog(line.strip())
            parts = [p for p in line.split() if p.startswith("pid=")]
            if parts:
                return int(parts[0].split("=", 1)[1])
    raise RuntimeError(f"Unexpected launch output: out={out} err={err}")


def heartbeat_and_gpu_check() -> Tuple[bool, Optional[str]]:
    code = r'''
import os, subprocess
from pathlib import Path

pid_file = Path("/content/crux_runs/crux_t4_55m/train.pid")
alive = False
pid_val = -1
if pid_file.exists():
    try:
        pid_val = int(pid_file.read_text().strip())
        stat_p = Path(f"/proc/{pid_val}/stat")
        if stat_p.exists():
            st = stat_p.read_text().split(") ", 1)[-1].split()[0]
            if st != "Z":
                os.kill(pid_val, 0)
                alive = True
    except Exception:
        alive = False

smi = ""
try:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
        timeout=5,
    ).decode().strip()
except Exception as e:
    smi = f"err:{e}"

print(f"HB_ALIVE={int(alive)} PID={pid_val} GPU={smi}")
'''
    rc, out, err = exec_remote_python(code, timeout=30)
    if rc != 0:
        slog(f"Heartbeat exec failed rc={rc}: {err.strip() or out.strip()}")
        return False, None
    for line in out.splitlines():
        if "HB_ALIVE=" in line:
            alive = "HB_ALIVE=1" in line
            gpu_str = line.split("GPU=", 1)[1].strip() if "GPU=" in line else ""
            slog(f"Heartbeat: alive={alive} | [GPU-LIVE] {gpu_str}")
            append_live_log(f"[GPU-LIVE] {gpu_str}\n")
            return alive, gpu_str
    slog(f"Heartbeat ambiguous output: out={out.strip()} err={err.strip()}")
    return False, None


def put_chunked_file(
    local_path: Path,
    remote_final_dir: str,
    remote_name: str,
    max_workers: int = 6,
) -> Optional[dict]:
    """Upload a local file via Contents API directly or as 12 MiB chunks + return assembly spec if chunked."""
    tok_lock = threading.Lock()
    sess_cache = {"s": None, "ts": 0.0}

    def get_sess():
        with tok_lock:
            now = time.time()
            if sess_cache["s"] is None or (now - sess_cache["ts"]) > 500.0:
                sess_cache["s"] = state.get_session(SESSION_NAME)
                sess_cache["ts"] = now
            return sess_cache["s"]

    def put_bytes(remote_rel: str, data: bytes) -> None:
        b64 = base64.b64encode(data).decode("ascii")
        payload = {
            "name": remote_rel.split("/")[-1],
            "path": remote_rel,
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        for attempt in range(5):
            s = get_sess()
            url = f"{s.url.rstrip('/')}/api/contents/{remote_rel}"
            try:
                r = requests.put(
                    url,
                    params={"authuser": "0", "colab-runtime-proxy-token": s.token},
                    json=payload,
                    timeout=120,
                )
                if r.status_code in (401, 403):
                    with tok_lock:
                        sess_cache["ts"] = 0.0
                r.raise_for_status()
                return
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"Upload failed {remote_rel}: {e}") from e
                time.sleep(2.0 * (attempt + 1))

    size = local_path.stat().st_size
    if size <= CHUNK_BYTES:
        put_bytes(f"{remote_final_dir}/{remote_name}", local_path.read_bytes())
        return None

    n_parts = (size + CHUNK_BYTES - 1) // CHUNK_BYTES
    parts = [f"content/_staging/{remote_name}.part{i:04d}" for i in range(n_parts)]

    def worker(idx: int):
        off = idx * CHUNK_BYTES
        ln = min(CHUNK_BYTES, size - off)
        with open(local_path, "rb") as f:
            f.seek(off)
            buf = f.read(ln)
        put_bytes(parts[idx], buf)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(worker, i) for i in range(n_parts)]
        for fut in as_completed(futs):
            fut.result()

    return {"dst_dir": remote_final_dir, "name": remote_name, "parts": parts, "size": size}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sync_from_remote(sv_state: dict) -> Tuple[dict, bool]:
    """Pull train.log delta and any changed checkpoints/metrics. Returns (updated_state, session_ok)."""
    s = state.get_session(SESSION_NAME, ignore_missing_session=True)
    if s is None:
        return sv_state, False

    base = s.url.rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}

    try:
        r = requests.get(f"{base}/api/contents/{REMOTE_REL_RUN}", params={**params, "content": "1"}, timeout=20)
        if r.status_code == 404:
            return sv_state, True
        r.raise_for_status()
    except Exception as e:
        slog(f"Sync listing failed: {e}")
        return sv_state, False

    items = {it["name"]: it for it in r.json().get("content", []) if it.get("type") == "file"}
    updated = json.loads(json.dumps(sv_state))

    # 1. Incremental train.log sync (use HTTP Range when offset > 0)
    if "train.log" in items:
        try:
            off = int(updated.get("log_offset", 0))
            remote_sz = int(items["train.log"].get("size") or 0)
            if remote_sz and remote_sz == off:
                pass
            else:
                if remote_sz and remote_sz < off:
                    off = 0
                headers = {"Range": f"bytes={off}-"} if off > 0 else {}
                rl = requests.get(f"{base}/files/{REMOTE_REL_RUN}/train.log", params=params, headers=headers, timeout=30)
                if rl.status_code == 206:
                    raw_delta = rl.content
                    if raw_delta:
                        with open(LIVE_LOG, "ab") as lf:
                            lf.write(raw_delta)
                        updated["log_offset"] = off + len(raw_delta)
                elif rl.status_code == 416:
                    if not remote_sz:
                        rl_full = requests.get(f"{base}/files/{REMOTE_REL_RUN}/train.log", params=params, timeout=30)
                        if rl_full.ok:
                            raw_bytes = rl_full.content
                            if len(raw_bytes) < off:
                                with open(LIVE_LOG, "ab") as lf:
                                    lf.write(raw_bytes)
                                updated["log_offset"] = len(raw_bytes)
                            elif len(raw_bytes) > off:
                                with open(LIVE_LOG, "ab") as lf:
                                    lf.write(raw_bytes[off:])
                                updated["log_offset"] = len(raw_bytes)
                elif rl.ok:
                    raw_bytes = rl.content
                    if len(raw_bytes) < off:
                        off = 0
                    if len(raw_bytes) > off:
                        with open(LIVE_LOG, "ab") as lf:
                            lf.write(raw_bytes[off:])
                        updated["log_offset"] = len(raw_bytes)
        except Exception as e:
            slog(f"train.log pull warning: {e}")

    # 2. Checkpoints, metrics, and eval reports
    files_meta = updated.setdefault("files", {})
    for name in SYNC_TARGETS:
        info = items.get(name)
        if not info:
            continue
        marker = f"{info.get('last_modified', '')}|{info.get('size', -1)}"
        if files_meta.get(name) == marker and (LOCAL_RUN_DIR / name).exists():
            continue

        s_now = state.get_session(SESSION_NAME, ignore_missing_session=True)
        if s_now is None:
            return updated, False
        dl_url = f"{s_now.url.rstrip('/')}/files/{REMOTE_REL_RUN}/{name}"
        dl_params = {"authuser": "0", "colab-runtime-proxy-token": s_now.token}
        tmp = LOCAL_RUN_DIR / f".{name}.tmp"
        dst = LOCAL_RUN_DIR / name
        written = 0
        t0 = time.time()
        try:
            with requests.get(dl_url, params=dl_params, stream=True, timeout=(15, 600)) as dl:
                dl.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in dl.iter_content(chunk_size=4 * 1024 * 1024):
                        if ch:
                            f.write(ch)
                            written += len(ch)
            exp_sz = info.get("size")
            if written == 0 or (exp_sz and written != int(exp_sz)):
                tmp.unlink(missing_ok=True)
                slog(f"Skipped incomplete download {name}: got {written} vs {exp_sz}")
                continue
            os.replace(tmp, dst)
            files_meta[name] = marker
            slog(f"Synced {name} ({written / (1024 ** 2):.2f} MiB in {time.time() - t0:.1f}s)")
        except Exception as e:
            tmp.unlink(missing_ok=True)
            slog(f"Failed downloading {name}: {e}")

    save_sv_state(updated)
    return updated, True


def sync_retrieval_index_if_present() -> None:
    s = state.get_session(SESSION_NAME, ignore_missing_session=True)
    if s is None:
        return
    code = r'''
import tarfile
from pathlib import Path
idx = Path("/content/crux_runs/crux_t4_55m/retrieval_index")
out = Path("/content/crux_runs/crux_t4_55m/retrieval_index.tar.gz")
if idx.exists() and not out.exists():
    with tarfile.open(out, "w:gz") as tf:
        tf.add(idx, arcname="retrieval_index")
    print("PACKED_INDEX", out.stat().st_size)
'''
    exec_remote_python(code, timeout=60)
    s = state.get_session(SESSION_NAME, ignore_missing_session=True)
    if s is None:
        return
    url = f"{s.url.rstrip('/')}/files/{REMOTE_REL_RUN}/retrieval_index.tar.gz"
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}
    try:
        r = requests.get(url, params=params, stream=True, timeout=300)
        if r.ok:
            tar_local = LOCAL_RUN_DIR / "retrieval_index.tar.gz"
            with open(tar_local, "wb") as f:
                for ch in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if ch:
                        f.write(ch)
            subprocess.run(["tar", "-xzf", str(tar_local), "-C", str(LOCAL_RUN_DIR)], check=True)
            slog("Synced and extracted retrieval_index cleanly!")
    except Exception as e:
        slog(f"retrieval_index sync skipped/error: {e}")


def provision_and_restore(sv_state: dict) -> dict:
    """Stop stale session, allocate fresh T4 with backoff, upload code + 1.2GB data + ckpts, and resume."""
    state._client = None
    run_colab_cli(["stop", "-s", SESSION_NAME], timeout=30)
    run_colab_cli(["sessions"], timeout=30)

    backoffs = [60, 120, 300, 600]
    attempt = 0
    while True:
        slog(f"Provisioning fresh Colab T4 session '{SESSION_NAME}' (attempt {attempt + 1})...")
        cp = run_colab_cli(["new", "-s", SESSION_NAME, "--gpu", "T4"], timeout=240)
        if cp.returncode == 0:
            slog(f"Fresh session ready: {cp.stdout.strip()}")
            break
        delay = backoffs[min(attempt, len(backoffs) - 1)]
        slog(f"T4 provision failed (rc={cp.returncode}): {cp.stderr.strip() or cp.stdout.strip()} | waiting {delay}s...")
        time.sleep(delay)
        attempt += 1
        state._client = None

    # Create remote directories
    exec_remote_python(
        'import os\nfor d in ["/content/_staging", "/content/crux_data/final", "/content/crux_runs/crux_t4_55m"]: os.makedirs(d, exist_ok=True)\nprint("DIRS_OK")',
        timeout=30,
    )

    # Re-pack latest code tarball cleanly & upload
    tar_cmd = [
        "tar", "-C", "/home/antigravity",
        "--exclude=__pycache__", "--exclude=*.pyc",
        "-czf", str(CODE_TAR), "crux_model",
    ]
    subprocess.run(tar_cmd, check=True)
    run_colab_cli(["upload", "-s", SESSION_NAME, str(CODE_TAR), "content/_staging/crux_model.tar.gz"], timeout=60)
    exec_remote_python(
        'import tarfile\nwith tarfile.open("/content/_staging/crux_model.tar.gz", "r:gz") as tf: tf.extractall("/content")\nprint("CODE_OK")',
        timeout=60,
    )

    # Upload 1.2GB dataset + sha manifest
    assemblies = []
    if SHA_MANIFEST.exists():
        put_chunked_file(SHA_MANIFEST, "content/crux_data/final", "local_data.sha256")
    for fname in DATA_FILES:
        spec = put_chunked_file(LOCAL_DATA_DIR / fname, "content/crux_data/final", fname, max_workers=6)
        if spec:
            assemblies.append(spec)

    # Upload local resume checkpoints if present
    ckpt_hashes: Dict[str, str] = {}
    for cname in ("ckpt_latest.pt", "ckpt_best.pt", "metrics.jsonl"):
        cpath = LOCAL_RUN_DIR / cname
        if cpath.exists() and cpath.stat().st_size > 0:
            slog(f"Uploading saved {cname} ({cpath.stat().st_size / (1024 ** 2):.2f} MiB) for resume...")
            spec = put_chunked_file(cpath, REMOTE_REL_RUN, cname, max_workers=6)
            if spec:
                assemblies.append(spec)
            if cname.endswith(".pt"):
                ckpt_hashes[cname] = sha256_file(cpath)

    # Assemble chunks & verify SHA-256 on Colab
    asm_json = json.dumps({"assemblies": assemblies, "ckpt_hashes": ckpt_hashes})
    put_chunked_file_bytes_path = LOCAL_RUN_DIR / ".asm_spec.tmp.json"
    put_chunked_file_bytes_path.write_text(asm_json, encoding="utf-8")
    run_colab_cli(["upload", "-s", SESSION_NAME, str(put_chunked_file_bytes_path), "content/_staging/asm.json"], timeout=30)
    put_chunked_file_bytes_path.unlink(missing_ok=True)

    verify_code = r'''
import hashlib, json, shutil, subprocess
from pathlib import Path

spec = json.loads(Path("/content/_staging/asm.json").read_text())
for info in spec["assemblies"]:
    dst_dir = Path("/content") / info["dst_dir"].removeprefix("content/")
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path("/content/_staging") / (info["name"] + ".tmp")
    with open(tmp, "wb") as out:
        for pr in info["parts"]:
            p = Path("/content") / pr.removeprefix("content/")
            with open(p, "rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
            p.unlink()
    assert tmp.stat().st_size == info["size"], f"Size mismatch {info['name']}"
    tmp.replace(dst_dir / info["name"])

shutil.rmtree("/content/_staging", ignore_errors=True)
subprocess.run(["sha256sum", "-c", "local_data.sha256"], cwd="/content/crux_data/final", check=True)

for cname, exp_sha in spec["ckpt_hashes"].items():
    p = Path("/content/crux_runs/crux_t4_55m") / cname
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    assert h.hexdigest() == exp_sha, f"Checkpoint SHA mismatch for {cname}"
    print(f"CKPT_RESTORED_OK {cname}")
print("RESTORE_COMPLETE")
'''
    rc, out, err = exec_remote_python(verify_code, timeout=240)
    if rc != 0 or "RESTORE_COMPLETE" not in out:
        raise RuntimeError(f"Restore/verify failed rc={rc}: out={out} err={err}")
    slog("Code + 1.2GB data + checkpoints restored & SHA-256 verified on fresh T4.")

    append_live_log("\n=== RESUMED ON FRESH COLAB T4 ===\n")
    sv_state["log_offset"] = 0
    sv_state["recoveries"] = int(sv_state.get("recoveries", 0)) + 1
    save_sv_state(sv_state)
    launch_detached_remote()
    return sv_state


def check_done_locally() -> bool:
    return (LOCAL_RUN_DIR / "test_report.json").exists() and (LOCAL_RUN_DIR / "ckpt_final.pt").exists()


def main() -> None:
    LOCAL_RUN_DIR.mkdir(parents=True, exist_ok=True)
    sv_state = load_sv_state()
    slog("Autonomous CRUX Colab Supervisor started.")

    if check_done_locally():
        slog("Training outputs (test_report.json + ckpt_final.pt) already complete locally!")
        FINISH_MARKER.write_text("COMPLETE\n", encoding="utf-8")
        return

    s = state.get_session(SESSION_NAME, ignore_missing_session=True)
    if s is None:
        sv_state = provision_and_restore(sv_state)
    else:
        launch_detached_remote()

    cycle = 0
    while True:
        time.sleep(POLL_INTERVAL_SEC)
        cycle += 1

        sv_state, sess_ok = sync_from_remote(sv_state)
        if check_done_locally():
            sync_retrieval_index_if_present()
            slog("FULL 3-STAGE TRAINING COMPLETED! test_report.json + ckpt_final.pt verified locally.")
            FINISH_MARKER.write_text("COMPLETE\n", encoding="utf-8")
            break

        if not sess_ok:
            slog("Session unreachable during sync -> initiating recovery & resume.")
            sv_state = provision_and_restore(sv_state)
            continue

        if cycle % HEARTBEAT_EVERY_N_CYCLES == 0:
            alive, _ = heartbeat_and_gpu_check()
            if not alive:
                # Re-sync once in case training just finished right before PID exited!
                sv_state, _ = sync_from_remote(sv_state)
                if check_done_locally():
                    sync_retrieval_index_if_present()
                    slog("Training completed just before heartbeat! All outputs synced.")
                    FINISH_MARKER.write_text("COMPLETE\n", encoding="utf-8")
                    break
                slog("Remote train.pid dead before completion -> checking relaunch or fresh provision.")
                try:
                    launch_detached_remote()
                except Exception as e:
                    slog(f"Direct relaunch failed ({e}) -> triggering full recovery.")
                    sv_state = provision_and_restore(sv_state)


if __name__ == "__main__":
    main()

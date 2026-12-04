#!/usr/bin/env python3
"""Devbox background daemon polling Colab `/api/contents` & `/files/` to mirror checkpoints & metrics atomically."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from colab_cli.common import state

SESSION_NAME = "crux-t4"
REMOTE_REL_DIR = "content/crux_runs/crux_t4_55m"
LOCAL_DIR = Path("/home/antigravity/crux_runs/crux_t4_55m")
SYNC_LOG = LOCAL_DIR / "sync.log"
STATE_FILE = LOCAL_DIR / "sync_state.json"

TARGET_NAMES = [
    "resolved_config.yaml",
    "train.log",
    "metrics.jsonl",
    "val_stage1_latest.md",
    "val_stage2_latest.md",
    "val_stage3_latest.md",
    "test_report.md",
    "test_report.json",
    "ckpt_best.pt",
    "ckpt_latest.pt",
    "ckpt_stage1_latest.pt",
    "ckpt_stage2_latest.pt",
    "ckpt_stage3_latest.pt",
    "ckpt_final.pt",
]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(SYNC_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_sync_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_sync_state(data: dict) -> None:
    tmp = LOCAL_DIR / "sync_state.json.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def sync_once(prev_state: dict) -> dict:
    s = state.get_session(SESSION_NAME, ignore_missing_session=True)
    if s is None:
        log("WARNING: Colab session 'crux-t4' not active right now; will retry next cycle.")
        return prev_state

    base = s.url.rstrip("/")
    params = {"authuser": "0", "colab-runtime-proxy-token": s.token}
    resp = requests.get(
        f"{base}/api/contents/{REMOTE_REL_DIR}",
        params={**params, "content": "1"},
        timeout=30,
    )
    if resp.status_code == 404:
        log("Remote run directory not created yet; skipping.")
        return prev_state
    resp.raise_for_status()

    items = {item["name"]: item for item in resp.json().get("content", []) if item.get("type") == "file"}
    updated = dict(prev_state)
    synced_count = 0

    for name in TARGET_NAMES:
        info = items.get(name)
        if not info:
            continue
        marker = f"{info.get('last_modified', '')}|{info.get('size', -1)}"
        if updated.get(name) == marker and (LOCAL_DIR / name).exists():
            continue

        # Refresh session token cleanly before potentially large checkpoint download
        s_now = state.get_session(SESSION_NAME, ignore_missing_session=True)
        if s_now is None:
            break
        dl_url = f"{s_now.url.rstrip('/')}/files/{REMOTE_REL_DIR}/{name}"
        dl_params = {"authuser": "0", "colab-runtime-proxy-token": s_now.token}
        tmp_path = LOCAL_DIR / f".{name}.tmp"
        dst_path = LOCAL_DIR / name
        bytes_written = 0
        t0 = time.time()
        with requests.get(dl_url, params=dl_params, stream=True, timeout=(15, 600)) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        bytes_written += len(chunk)
        os.replace(tmp_path, dst_path) if (not info.get("size") or bytes_written == int(info["size"])) else tmp_path.unlink(missing_ok=True)
        if not dst_path.exists() or (info.get("size") and bytes_written != int(info["size"])):
            log(f"Skipped incomplete download for {name}: got {bytes_written} bytes vs expected {info.get('size')}")
            continue
        updated[name] = marker
        synced_count += 1
        dt = max(0.01, time.time() - t0)
        log(f"Synced {name} ({bytes_written / (1024 ** 2):.2f} MiB in {dt:.1f}s)")

    if synced_count == 0:
        log(f"No new changes across {len(items)} remote files.")
    save_sync_state(updated)
    return updated


def main() -> None:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    log("Checkpoint sync daemon initialized (initial delay=300s, interval=900s).")
    time.sleep(300)
    cur_state = load_sync_state()
    while True:
        try:
            cur_state = sync_once(cur_state)
        except Exception as e:
            log(f"Sync cycle error: {e}")
        time.sleep(900)


if __name__ == "__main__":
    main()

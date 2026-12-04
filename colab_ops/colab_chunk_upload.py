#!/usr/bin/env python3
"""Parallel chunked uploader for 1.2GB CRUX dataset -> Colab `/content/crux_data/final` via Contents API."""

from __future__ import annotations

import base64
import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from colab_cli.common import state

CHUNK_BYTES = 12 * 1024 * 1024  # 12 MiB raw (~16 MiB base64 JSON)
SESSION_NAME = "crux-t4"
LOCAL_DIR = Path("/home/antigravity/crux_data/final")
SHA_FILE = Path("/home/antigravity/crux_runs/crux_t4_55m/local_data.sha256")
TARGET_FILES = [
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

_tok_lock = threading.Lock()
_sess_cache = {"s": None, "ts": 0.0}


def get_active_session():
    with _tok_lock:
        now = time.time()
        if _sess_cache["s"] is None or (now - _sess_cache["ts"]) > 600.0:
            _sess_cache["s"] = state.get_session(SESSION_NAME)
            _sess_cache["ts"] = now
        return _sess_cache["s"]


def put_bytes(remote_rel: str, data: bytes, timeout: int = 120) -> None:
    b64 = base64.b64encode(data).decode("ascii")
    filename = remote_rel.split("/")[-1]
    payload = {
        "name": filename,
        "path": remote_rel,
        "type": "file",
        "format": "base64",
        "content": b64,
        "chunk": 1,
    }
    for attempt in range(5):
        s = get_active_session()
        base = s.url.rstrip("/")
        url = f"{base}/api/contents/{remote_rel}"
        try:
            r = requests.put(
                url,
                params={"authuser": "0", "colab-runtime-proxy-token": s.token},
                json=payload,
                timeout=timeout,
            )
            if r.status_code in (401, 403):
                with _tok_lock:
                    _sess_cache["ts"] = 0.0
            r.raise_for_status()
            return
        except Exception as e:
            if attempt == 4:
                raise RuntimeError(f"Failed uploading {remote_rel}: {e}") from e
            time.sleep(2.0 * (attempt + 1))


def main() -> None:
    tasks = []
    manifest = {}  # fname -> {"parts": [...], "size": int}
    t0 = time.time()

    # Include local sha256 file directly into content/crux_data/final/
    if SHA_FILE.exists():
        put_bytes("content/crux_data/final/local_data.sha256", SHA_FILE.read_bytes())

    for fname in TARGET_FILES:
        fpath = LOCAL_DIR / fname
        size = fpath.stat().st_size
        if size <= CHUNK_BYTES:
            tasks.append((fname, 0, size, f"content/crux_data/final/{fname}", fpath))
            manifest[fname] = {"direct": True, "size": size}
        else:
            n_parts = (size + CHUNK_BYTES - 1) // CHUNK_BYTES
            parts = []
            for idx in range(n_parts):
                offset = idx * CHUNK_BYTES
                length = min(CHUNK_BYTES, size - offset)
                part_rel = f"content/_staging/{fname}.part{idx:04d}"
                parts.append(part_rel)
                tasks.append((fname, offset, length, part_rel, fpath))
            manifest[fname] = {"direct": False, "parts": parts, "size": size}

    total_bytes = sum(t[2] for t in tasks)
    print(
        f"Queued {len(tasks)} chunks totaling {total_bytes / (1024 ** 2):.1f} MiB across 6 workers...",
        flush=True,
    )

    done_bytes = 0
    done_lock = threading.Lock()
    last_print = [0.0]

    def run_task(item):
        fname, offset, length, remote_rel, fpath = item
        with open(fpath, "rb") as f:
            f.seek(offset)
            buf = f.read(length)
        put_bytes(remote_rel, buf)
        return length

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(run_task, t) for t in tasks]
        for fut in as_completed(futs):
            sz = fut.result()
            with done_lock:
                done_bytes += sz
                now = time.time()
                if (now - last_print[0]) > 5.0 or done_bytes == total_bytes:
                    dt = max(0.1, now - t0)
                    pct = 100.0 * done_bytes / total_bytes
                    rate = done_bytes / (1024 ** 2) / dt
                    print(
                        f"  Uploaded {done_bytes / (1024 ** 2):.1f}/{total_bytes / (1024 ** 2):.1f} MiB "
                        f"({pct:.1f}%) @ {rate:.2f} MB/s",
                        flush=True,
                    )
                    last_print[0] = now

    # Upload assembly manifest JSON
    import json
    put_bytes(
        "content/_staging/manifest.json",
        json.dumps(manifest, indent=2).encode("utf-8"),
    )
    dt_all = time.time() - t0
    print(f"All chunks uploaded in {dt_all:.1f}s ({total_bytes / (1024 ** 2) / dt_all:.2f} MB/s)", flush=True)


if __name__ == "__main__":
    main()

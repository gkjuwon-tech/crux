#!/usr/bin/env python3
"""
Reusable 8.5-minute (510s) reactive watch slice for continuous `/goal` Colab supervision.
Exits early on validation reports, training completion, supervisor death, or prolonged GPU quota lockouts;
otherwise exits 0 after 510s with concise progress telemetry (safely under the 600s task limit).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = Path("/home/antigravity/crux_runs/crux_t4_55m")
SUP_LOG = RUN_DIR / "supervisor.log"
LIVE_LOG = RUN_DIR / "train_live.log"
FINISH_MARKER = RUN_DIR / "GOAL_FINISHED.marker"
TEST_REPORT_MD = RUN_DIR / "test_report.md"
VAL_MTIME_FILE = RUN_DIR / ".last_seen_val_mtime"
CKPT_LATEST = RUN_DIR / "ckpt_latest.pt"
CKPT_BEST = RUN_DIR / "ckpt_best.pt"
SLICE_SECONDS = 510
POLL_SEC = 30


def load_seen_mtimes() -> dict:
    if VAL_MTIME_FILE.exists():
        try:
            return json.loads(VAL_MTIME_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_seen_mtimes(data: dict) -> None:
    tmp = RUN_DIR / ".last_seen_val_mtime.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(VAL_MTIME_FILE)


def tail_lines(path: Path, n: int) -> str:
    if not path.exists():
        return "(missing)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def consecutive_provision_failures(sup_path: Path) -> int:
    if not sup_path.exists():
        return 0
    lines = sup_path.read_text(encoding="utf-8", errors="replace").splitlines()
    streak = 0
    for ln in reversed(lines):
        if "Fresh session ready" in ln or "DETACHED_LAUNCHED" in ln or "DETACHED_ALREADY_ALIVE" in ln:
            break
        if "T4 provision failed" in ln:
            streak += 1
    return streak


def latest_step_line(live_path: Path) -> str:
    if not live_path.exists():
        return "(no train_live.log yet)"
    for ln in reversed(live_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if ln.startswith("[S") or ln.startswith("[Eval") or ln.startswith("[GPU-LIVE]"):
            return ln
    return tail_lines(live_path, 1)


def main() -> int:
    t0 = time.time()
    seen = load_seen_mtimes()

    while True:
        # 1. Supervisor liveness
        try:
            pane = subprocess.check_output(
                ["tmux", "list-panes", "-t", "crux_supervisor", "-F", "dead=#{pane_dead} status=#{pane_dead_status}"],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip()
        except Exception as e:
            print(f"SUPERVISOR_DIED (tmux error: {e})")
            print("=== SUPERVISOR LOG ===")
            print(tail_lines(SUP_LOG, 30))
            return 1

        if "dead=1" in pane:
            print(f"SUPERVISOR_DIED ({pane})")
            print("=== SUPERVISOR LOG ===")
            print(tail_lines(SUP_LOG, 30))
            return 1

        # 2. Completion check
        if FINISH_MARKER.exists():
            print("GOAL_FINISHED")
            if TEST_REPORT_MD.exists():
                print("=== TEST REPORT MD ===")
                print(TEST_REPORT_MD.read_text(encoding="utf-8", errors="replace"))
            print("=== SUPERVISOR LOG ===")
            print(tail_lines(SUP_LOG, 15))
            return 0

        # 3. Check for newly arrived/updated validation report
        for s_idx in (1, 2, 3):
            vname = f"val_stage{s_idx}_latest.md"
            vpath = RUN_DIR / vname
            if vpath.exists():
                mtime = round(vpath.stat().st_mtime, 3)
                if seen.get(vname) != mtime:
                    seen[vname] = mtime
                    save_seen_mtimes(seen)
                    print(f"NEW_VAL_REPORT {vname} (elapsed={time.time() - t0:.1f}s)")
                    print(vpath.read_text(encoding="utf-8", errors="replace"))
                    if CKPT_BEST.exists():
                        print(f"ckpt_best.pt: {CKPT_BEST.stat().st_size / (1024 ** 2):.2f} MiB")
                    if CKPT_LATEST.exists():
                        print(f"ckpt_latest.pt: {CKPT_LATEST.stat().st_size / (1024 ** 2):.2f} MiB")
                    print("=== SUPERVISOR LOG (TAIL 15) ===")
                    print(tail_lines(SUP_LOG, 15))
                    print("=== TRAIN LIVE LOG (TAIL 15) ===")
                    print(tail_lines(LIVE_LOG, 15))
                    return 0

        # 4. Prolonged quota lockout check (>6 consecutive failed provision attempts)
        fail_streak = consecutive_provision_failures(SUP_LOG)
        if fail_streak > 6:
            print(f"QUOTA_LOCKOUT_DETECTED consecutive_failures={fail_streak}")
            print("=== SUPERVISOR LOG (TAIL 30) ===")
            print(tail_lines(SUP_LOG, 30))
            return 3

        # 5. Bounded 510s slice exit
        elapsed = time.time() - t0
        if elapsed >= SLICE_SECONDS:
            ckpt_info = (
                f"{CKPT_LATEST.stat().st_size / (1024 ** 2):.2f} MiB mtime={time.strftime('%H:%M:%S', time.localtime(CKPT_LATEST.stat().st_mtime))}"
                if CKPT_LATEST.exists()
                else "(none yet)"
            )
            print(f"SLICE_OK elapsed={elapsed:.1f}s | ckpt_latest={ckpt_info}")
            print(f"LATEST_TRAIN: {latest_step_line(LIVE_LOG)}")
            print("=== TRAIN LIVE LOG (TAIL 8) ===")
            print(tail_lines(LIVE_LOG, 8))
            print("=== SUPERVISOR LOG (TAIL 6) ===")
            print(tail_lines(SUP_LOG, 6))
            return 0

        time.sleep(min(POLL_SEC, max(1.0, SLICE_SECONDS - (time.time() - t0))))


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
set -euo pipefail

VENV_PY="/home/antigravity/crux_data/.venv/bin/python"
SCRIPTS="/home/antigravity/crux_data/scripts"
STAGING="/home/antigravity/crux_data/staging"

echo "[StageA] Waiting for currently active parsers (02_parse_research, 07_parse_content_everyday, 08 games, USPTO prefetch)..."
while pgrep -f "02_parse_research\.py|07_parse_content_everyday\.py|08_build_baseline_and_diff\.py games|trentmkelly/uspto-patent-data" >/dev/null 2>&1; do
  sleep 10
done

echo "[StageA] Active tasks exited. Verifying outputs..."
for f in "$STAGING/parsed_games.parquet" "$STAGING/parsed_research.parquet" "$STAGING/parsed_content_everyday.parquet" "$STAGING/with_baseline/baseline_games.parquet"; do
  if [ ! -s "$f" ]; then
    echo "[StageA ERROR] Missing or empty required file: $f" >&2
    exit 1
  fi
  ls -lh "$f"
done

echo "[StageA] Running 06_parse_software.py..."
"$VENV_PY" "$SCRIPTS/06_parse_software.py"

echo "[StageA] Running 03_parse_patents.py..."
"$VENV_PY" "$SCRIPTS/03_parse_patents.py"

echo "[StageA] Running 04_parse_startups_apps.py..."
"$VENV_PY" "$SCRIPTS/04_parse_startups_apps.py"

echo "=== STAGE A ALL PARSERS COMPLETE ==="
ls -lh "$STAGING"/parsed_*.parquet
df -h /home/antigravity/crux_data

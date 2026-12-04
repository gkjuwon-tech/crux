"""Step 0: Create/verify the `.venv` environment and install all required non-LLM dependencies."""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path("/home/antigravity/crux_data")
VENV_DIR = BASE_DIR / ".venv"
VENV_PY = VENV_DIR / "bin" / "python"
REQ_FILE = BASE_DIR / "requirements.txt"


def run(cmd):
    print(f"+ {' '.join(map(str, cmd))}", flush=True)
    subprocess.check_call(list(map(str, cmd)))


def main():
    if not VENV_PY.exists():
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    uv_bin = Path("/opt/pipx/bin/uv")
    if uv_bin.exists():
        run([str(uv_bin), "pip", "install", "--python", str(VENV_PY), "-r", str(REQ_FILE)])
        run([
            str(uv_bin), "pip", "install", "--python", str(VENV_PY),
            "torch", "--index-url", "https://download.pytorch.org/whl/cpu"
        ])
    else:
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"])
        run([str(VENV_PY), "-m", "pip", "install", "-r", str(REQ_FILE)])
        run([
            str(VENV_PY), "-m", "pip", "install", "torch",
            "--index-url", "https://download.pytorch.org/whl/cpu"
        ])

    # Smoke test imports
    code = """
import duckdb, polars, pyarrow, pandas, numpy, scipy, sklearn, requests, httpx, aiohttp, huggingface_hub, tqdm, zstandard, torch
print("duckdb:", duckdb.__version__)
print("polars:", polars.__version__)
print("pyarrow:", pyarrow.__version__)
print("torch:", torch.__version__)
print("ALL_IMPORTS_OK")
"""
    run([str(VENV_PY), "-c", code])


if __name__ == "__main__":
    main()

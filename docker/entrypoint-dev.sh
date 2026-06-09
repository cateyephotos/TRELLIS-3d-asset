#!/usr/bin/env bash
set -euo pipefail

cd /workspace/TRELLIS

python - <<'PY'
import importlib.metadata
import subprocess
import sys

required = {
    "fastapi": "0.112.4",
    "starlette": "0.38.6",
}

packages = []
for name, version in required.items():
    try:
        installed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != version:
        packages.append(f"{name}=={version}")

if packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])
PY

exec "$@"

#!/usr/bin/env bash
# Build the Python 3.12 environment for this repository on a Linux GPU machine (Kaggle or Colab).
# The environment lives in $XVLA_VENV (default /tmp/xvla-venv), apart from the notebook's own Python.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${XVLA_VENV:-/tmp/xvla-venv}"

echo "== machine"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || echo "no NVIDIA GPU visible"
python3 --version
df -h /tmp /kaggle/working 2>/dev/null || df -h /tmp

echo "== system libraries for headless MuJoCo rendering (EGL)"
if command -v apt-get >/dev/null 2>&1; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      libegl1 libgl1 libglib2.0-0 ffmpeg >/dev/null) \
    || echo "apt-get failed; continuing with the libraries already installed"
fi

echo "== Python 3.12 environment (uv picks the PyTorch build that matches the GPU driver)"
python3 -m pip install -q --upgrade uv
uv venv --quiet --python 3.12 "$VENV"
UV_TORCH_BACKEND=auto uv pip install --quiet --python "$VENV/bin/python" -r "$REPO_DIR/requirements.txt"
uv pip install --quiet --python "$VENV/bin/python" --no-deps -e "$REPO_DIR"

echo "== check"
"$VENV/bin/python" - <<'EOF'
import importlib.metadata as md
import sys

import torch

print("python", sys.version.split()[0])
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("compiled for", torch.cuda.get_arch_list())
    for i in range(torch.cuda.device_count()):
        print(f"cuda:{i}", torch.cuda.get_device_name(i), "capability", torch.cuda.get_device_capability(i))
    x = torch.randn(512, 512, device="cuda")
    print("GPU matmul ok:", bool(torch.isfinite(x @ x).all()))
for name in ("lerobot", "transformers", "accelerate", "metaworld", "hf-libero", "mujoco", "torchcodec", "av"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
EOF

#!/usr/bin/env bash
# Build the Python 3.12 environment for this repository on a Linux GPU notebook (Colab or Kaggle).
# The environment lives in $XVLA_VENV (default /tmp/xvla-venv), apart from the notebook's own Python.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${XVLA_VENV:-/tmp/xvla-venv}"

echo "== machine"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || echo "no NVIDIA GPU visible"
python3 --version
df -h /tmp /content /kaggle/working 2>/dev/null || df -h /tmp

echo "== system libraries for headless MuJoCo rendering (EGL)"
if command -v apt-get >/dev/null 2>&1; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      libegl1 libgl1 libglib2.0-0 ffmpeg >/dev/null) \
    || echo "apt-get failed; continuing with the libraries already installed"
fi
# Some notebook images (Colab) ship the NVIDIA EGL library without registering it with libglvnd,
# so EGL would find no GPU. Register it when it is present and not registered yet.
has_nvidia_egl() {
  ldconfig -p 2>/dev/null | grep libEGL_nvidia.so.0 >/dev/null && return 0
  local dirs dir
  IFS=: read -ra dirs <<< "${LD_LIBRARY_PATH:-}"
  for dir in "${dirs[@]}"; do
    [ -n "$dir" ] && [ -e "$dir/libEGL_nvidia.so.0" ] && return 0
  done
  return 1
}
EGL_VENDOR=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [ ! -e "$EGL_VENDOR" ] && has_nvidia_egl; then
  mkdir -p "$(dirname "$EGL_VENDOR")"
  printf '{\n  "file_format_version" : "1.0.0",\n  "ICD" : { "library_path" : "libEGL_nvidia.so.0" }\n}\n' > "$EGL_VENDOR"
  echo "registered the NVIDIA EGL library in $EGL_VENDOR"
fi
ls /usr/share/glvnd/egl_vendor.d/ 2>/dev/null || echo "no EGL vendor directory"

echo "== Python 3.12 environment (uv picks the PyTorch build that matches the GPU driver)"
python3 -m pip install -q --upgrade uv
uv venv --quiet --clear --python 3.12 "$VENV"
UV_TORCH_BACKEND=auto uv pip install --quiet --python "$VENV/bin/python" -r "$REPO_DIR/requirements.txt"
uv pip install --quiet --python "$VENV/bin/python" --no-deps -e "$REPO_DIR"

echo "== LIBERO one-time path config (the first import may ask whether to use a custom dataset folder: no)"
echo n | "$VENV/bin/python" -c "import libero.libero as L; print('LIBERO bddl files:', L.get_libero_path('bddl_files'))" \
  || echo "LIBERO import failed; scripts/check_sims.py will show the error"

echo "== check"
"$VENV/bin/python" - <<'PY'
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
    y = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    print("GPU bfloat16 matmul ok:", bool(torch.isfinite(y @ y).all()))
for name in ("lerobot", "transformers", "accelerate", "metaworld", "hf-libero", "mujoco", "torchcodec", "av"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
PY

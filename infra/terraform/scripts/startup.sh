#!/usr/bin/env bash
# ─── TPU VM startup script ──────────────────────────────────────────────────
# Runs on first boot. Installs Python 3.11, PyTorch + torch_xla for TPU v5e,
# and the rest of the Tunix DPO training dependencies.
# ────────────────────────────────────────────────────────────────────────────

set -euxo pipefail

# Wait until APT is ready (TPU images sometimes lag at boot)
until sudo apt-get update -qq; do sleep 5; done

sudo apt-get install -y --no-install-recommends \
  python3.11 python3.11-venv python3.11-dev \
  python3-pip git curl ca-certificates

# Tunix DPO uses Python 3.11
sudo update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1
sudo update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Set up a virtual environment for the training user (fallback if logname fails at boot)
TARGET_USER="$(logname 2>/dev/null || ls /home | head -n 1 || echo ubuntu)"
sudo -u "$TARGET_USER" bash <<'EOF'
set -e
python3.11 -m venv ~/venv
source ~/venv/bin/activate
pip install --upgrade pip

# PyTorch + torch_xla with TPU support (used by tunix-train for Gemma 3 1B IT)
pip install 'torch>=2.4' 'torch_xla[tpu]>=2.4' \
  -f https://storage.googleapis.com/libtpu-releases/index.html

# Transformers (>= 4.50 required for Gemma 3)
pip install 'transformers>=4.50' datasets tokenizers huggingface-hub safetensors

# Project deps
pip install pyyaml click pydantic numpy scipy tqdm tensorboardX

echo "Startup complete. TPU world size:"
python -c 'import torch_xla.runtime as xr; print(xr.world_size(), "TPU devices")'
EOF

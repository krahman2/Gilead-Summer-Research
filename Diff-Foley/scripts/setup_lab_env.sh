#!/usr/bin/env bash
# Lab setup for Diff-Foley inference (Linux + NVIDIA GPU + conda).
# Usage: bash scripts/setup_lab_env.sh

set -euo pipefail

ENV_NAME="${ENV_NAME:-difffoley}"

echo "Creating conda env: ${ENV_NAME} (python 3.8)"
conda create -n "${ENV_NAME}" python=3.8 -y

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "Installing ffmpeg..."
conda install -c conda-forge ffmpeg -y

echo "Installing PyTorch 1.13.1 + cu117..."
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

echo "Installing mmcv-full 1.7.1 (must match torch/cu117)..."
pip install mmcv-full==1.7.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html

echo "Installing inference Python deps..."
pip install -r requirements-inference.txt
pip install git+https://github.com/openai/CLIP.git

python - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
import mmcv
print("mmcv:", mmcv.__version__)
PY

echo ""
echo "Done. Next:"
echo "  conda activate ${ENV_NAME}"
echo "  python scripts/download_checkpoints.py"
echo "  cd inference && python run_gen.py"

# AudioGRAM / Diff-Foley — GPU runtime (CUDA 11.7 / PyTorch 1.13.1)
#
# Build:
#   docker build -t audiogram:gpu .
#
# Run (NVIDIA Docker runtime required):
#   docker run --gpus all -it --rm \
#     -v $(pwd)/Diff-Foley/inference/diff_foley_ckpt:/workspace/Diff-Foley/inference/diff_foley_ckpt \
#     -v $(pwd)/Diff-Foley/inference/demo_videos:/workspace/Diff-Foley/inference/demo_videos \
#     -v $(pwd)/Diff-Foley/inference/ablation_results:/workspace/Diff-Foley/inference/ablation_results \
#     audiogram:gpu bash

FROM nvidia/cuda:11.7.1-cudnn8-devel-ubuntu22.04

# ── System packages ─────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    git wget curl ffmpeg libsndfile1 libgl1 \
    && ln -s /usr/bin/python3.10 /usr/bin/python \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ── PyTorch (CUDA 11.7) ──────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 \
    --extra-index-url https://download.pytorch.org/whl/cu117

# ── mmcv-full (must match torch 1.13 / CUDA 11.7) ────────────────────────────
RUN pip install --no-cache-dir mmcv-full==1.7.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html

# ── Core dependencies ─────────────────────────────────────────────────────────
COPY requirements-audiogram.txt /tmp/requirements-audiogram.txt
RUN pip install --no-cache-dir -r /tmp/requirements-audiogram.txt

# ── CLIP (OpenAI) ─────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir git+https://github.com/openai/CLIP.git

# ── yt-dlp (for downloading test videos) ─────────────────────────────────────
RUN pip install --no-cache-dir yt-dlp

# ── Copy project ─────────────────────────────────────────────────────────────
WORKDIR /workspace
COPY . /workspace

# Create output directories
RUN mkdir -p Diff-Foley/inference/ablation_results \
             Diff-Foley/inference/generate_samples \
             Diff-Foley/inference/demo_videos

ENV PYTHONPATH="/workspace:/workspace/Diff-Foley:/workspace/Diff-Foley/inference"

CMD ["bash"]

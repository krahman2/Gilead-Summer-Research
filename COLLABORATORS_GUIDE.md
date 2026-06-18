# Collaborators Guide — AudioGRAM / Diff-Foley

**Project:** Training-free multimodal guidance for video-to-audio generation  
**Author:** Kazi Ruslan Rahman  
**Collaborators:** Tamzid, Zoha, Moni

> **Branch rules:** You each have your own branch (`Tamzid`, `Zoha`, `Moni`).  
> Never push directly to `main`. Open a Pull Request when your work is ready for review.

---

## Table of Contents

1. [Getting the code](#1-getting-the-code)
2. [Environment setup — Conda (recommended)](#2-environment-setup--conda-recommended)
3. [Environment setup — Docker (alternative)](#3-environment-setup--docker-alternative)
4. [Downloading model checkpoints](#4-downloading-model-checkpoints)
5. [Running Diff-Foley (original baseline)](#5-running-diff-foley-original-baseline)
6. [Running AudioGRAM (our system)](#6-running-audiogram-our-system)
7. [Running the evaluation / scoring](#7-running-the-evaluation--scoring)
8. [Git workflow — your branch only](#8-git-workflow--your-branch-only)
9. [Project structure map](#9-project-structure-map)

---

## 1. Getting the code

```bash
git clone https://github.com/krahman2/Gilead-Summer-Research.git
cd Gilead-Summer-Research

# Switch to YOUR branch (replace Zoha with your name)
git checkout Zoha
```

---

## 2. Environment setup — Conda (recommended)

You **need a CUDA-capable GPU** for inference. CPU-only machines can install the environment but cannot run the models.

### Step 1 — Create the conda environment

```bash
conda create -n difffoley python=3.10 -y
conda activate difffoley
```

### Step 2 — Install PyTorch 1.13.1 (CUDA 11.7)

> If your machine has a different CUDA version, check https://pytorch.org/get-started/previous-versions/ and find the matching torch 1.13.1 wheel.

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

### Step 3 — Install mmcv-full (must match CUDA/torch exactly)

```bash
pip install mmcv-full==1.7.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
```

### Step 4 — Install CLIP

```bash
pip install git+https://github.com/openai/CLIP.git
```

### Step 5 — Install remaining dependencies

```bash
pip install -r requirements-audiogram.txt
```

### Step 6 — Add the project to Python path

Run this every session (or add to your `~/.bashrc`):

```bash
export PYTHONPATH="/path/to/Gilead-Summer-Research:/path/to/Gilead-Summer-Research/Diff-Foley:/path/to/Gilead-Summer-Research/Diff-Foley/inference:$PYTHONPATH"
```

---

## 3. Environment setup — Docker (alternative)

Docker gives you a fully reproducible environment without worrying about CUDA driver versions.

### Requirements
- Docker Desktop (or Docker Engine on Linux)
- **NVIDIA Container Toolkit** for GPU access: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html

### Build and run (GPU)

```bash
docker compose --profile gpu build
docker compose --profile gpu up -d
docker compose exec audiogram-gpu bash
```

### Build and run (CPU only — no inference, just exploration)

```bash
docker compose --profile cpu build
docker compose --profile cpu up -d
docker compose exec audiogram-cpu bash
```

Inside the container the working directory is `/workspace/Diff-Foley/inference`. Checkpoints must be mounted (see `docker-compose.yml` volume mounts).

---

## 4. Downloading model checkpoints

The checkpoints are **~6 GB** and are not in git. Download them once to `Diff-Foley/inference/diff_foley_ckpt/`.

```bash
cd Diff-Foley/inference
python scripts/download_checkpoints.py
```

Expected files after download:

```
Diff-Foley/inference/diff_foley_ckpt/
├── cavp_epoch66.ckpt              (~700 MB)  CAVP encoder
├── ldm_epoch240.ckpt              (~3.5 GB)  Latent diffusion model
└── double_guidance_classifier.ckpt (~200 MB) Alignment classifier
```

If the download script fails, the checkpoints are available on HuggingFace:  
https://huggingface.co/luosiallen/Diff-Foley

---

## 5. Running Diff-Foley (original baseline)

This runs the original published inference pipeline (DPM-Solver, 25 steps, double guidance).

```bash
# Always run from Diff-Foley/inference/ (all config paths are relative to here)
cd Diff-Foley/inference

# Generate audio for one video
python run_gen.py \
    --video_path ./demo_videos/gun.mp4 \
    --save_path  ./generate_samples/gun_original.wav

# The three built-in demo videos:
#   ./demo_videos/gun.mp4
#   ./demo_videos/car.mp4
#   ./demo_videos/drum.mp4
```

Output WAV files go to `Diff-Foley/inference/generate_samples/`.

---

## 6. Running AudioGRAM (our system)

AudioGRAM tests multiple guidance strategies in a single run and saves one WAV per strategy.

```bash
# Run from Diff-Foley/inference/ — checkpoint paths default to ./diff_foley_ckpt/
cd Diff-Foley/inference

python ../../AudioGRAM/run_ablation.py \
    --video   ./demo_videos/gun.mp4 \
    --modes   off cfg double cosine signed_gram \
    --samples 2 \
    --steps   50 \
    --out_dir ./ablation_results
```

### Guidance modes explained

| Mode | What it does |
|------|-------------|
| `off` | Unconditional — no guidance at all |
| `cfg` | Classifier-free guidance only |
| `cg` | Trained alignment classifier only |
| `double` | CFG + trained classifier (Diff-Foley's default) |
| `cosine` | CFG + frozen CAVP cosine alignment **[our method]** |
| `gram` | CFG + bi-modal GRAM volume (sign-ambiguous, for comparison) |
| `signed_gram` | CFG + signed GRAM **[our recommended method]** |
| `double_gram` | double + signed_gram (combined) |

### Output structure

```
ablation_results/
└── gun/
    ├── off_s0.wav
    ├── cfg_s0.wav
    ├── double_s0.wav
    ├── cosine_s0.wav
    └── signed_gram_s0.wav
```

### Key flags you can change

```bash
--samples 4          # number of audio samples per mode (different random seeds)
--steps   50         # DDIM denoising steps (50 is default; fewer = faster but lower quality)
--gram_eta 0.1       # guidance step size (larger = stronger guidance, but can distort audio)
--gram_lam 1.0       # λ weight in signed_gram (cosine vs GRAM balance)
--text_prompt "sound of a gunshot"  # optional CLAP text guidance
```

---

## 7. Running the evaluation / scoring

This script computes CAVP cosine similarity — how well each generated audio aligns with the source video, using the same CAVP encoder that Diff-Foley uses internally.

Higher score = better audio-video alignment.

```bash
cd Diff-Foley/inference

python ../../AudioGRAM/eval_cavp_cosine.py \
    --video       ./demo_videos/gun.mp4 \
    --results_dir ./ablation_results/gun \
    --cavp_config ./config/Stage1_CAVP.yaml \
    --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt
```

Example output:

```
Condition        N    Mean     Std    Min    Max
----------  ------  ------  ------  -----  -----
cosine           2   0.412   0.008  0.406  0.418
signed_gram      2   0.413   0.007  0.408  0.419
double           2   0.399   0.010  0.391  0.407
cfg              2   0.395   0.012  0.385  0.405
off              2   0.371   0.015  0.359  0.383
```

To compare against Diff-Foley's original output, copy the `run_gen.py` WAV into the results directory:

```bash
mkdir -p ./ablation_results/gun
cp ./generate_samples/gun_original.wav ./ablation_results/gun/diff_foley_original_s0.wav
# Then re-run eval_cavp_cosine.py — it will include it in the table
```

---

## 8. Git workflow — your branch only

```bash
# Always check what branch you are on before working
git branch

# Stage and commit your changes
git add AudioGRAM/          # or specific files
git commit -m "brief description of what you changed"

# Push to YOUR branch (e.g. Zoha)
git push origin Zoha

# When your work is ready for review, open a Pull Request on GitHub:
# https://github.com/krahman2/Gilead-Summer-Research/compare
# Base: main  ←  Compare: Zoha
# Kazi will review and merge.
```

**Never run:** `git push origin main` — this is blocked by branch protection.

---

## 9. Project structure map

```
Gilead-Summer-Research/
│
├── Diff-Foley/                    Original Diff-Foley repo (do not modify internals)
│   ├── diff_foley/                Model classes (DDPM, LDM, CAVP, VAE)
│   └── inference/
│       ├── run_gen.py             ← Run Diff-Foley baseline here
│       ├── demo_util.py           CAVP feature extraction utility
│       ├── config/                YAML configs for all three models
│       ├── diff_foley_ckpt/       Checkpoints (download separately, not in git)
│       ├── demo_videos/           Test videos (gun.mp4, car.mp4, drum.mp4)
│       ├── generate_samples/      run_gen.py outputs (not in git)
│       └── ablation_results/      AudioGRAM outputs (not in git)
│
├── AudioGRAM/                     Our system (main contribution)
│   ├── run_ablation.py            ← Main entry point for our experiments
│   ├── sampler.py                 DDIM sampler with 8 guidance modes
│   ├── gram_guidance.py           CAVP/GRAM guidance loss implementations
│   └── eval_cavp_cosine.py        ← Scoring / evaluation script
│
├── GRAM/                          Reference: FoleyGRAM codebase (read-only reference)
├── Dockerfile                     GPU Docker setup
├── Dockerfile.cpu                 CPU Docker setup (no inference)
├── docker-compose.yml             Docker Compose for both profiles
├── requirements-audiogram.txt     Python dependencies
├── COLLABORATORS_GUIDE.md         This file
└── ZOHA_TESTING_GUIDE.md          Step-by-step testing guide for Zoha
```

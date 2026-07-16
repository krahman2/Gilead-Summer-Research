"""Shared paths for research baseline integrations."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINES = Path(__file__).resolve().parents[1]
VENDOR = BASELINES / "vendor"
CKPT = BASELINES / "checkpoints"
OUTPUT = BASELINES / "outputs"

HUNYUAN_DIR = VENDOR / "HunyuanVideo-Foley"
THINKSOUND_DIR = VENDOR / "ThinkSound"
CONTROLFOLEY_DIR = VENDOR / "controlfoley"

FOLEYBENCH = ROOT / "foleybench_test"
FOLEYBENCH_VIDEOS = FOLEYBENCH / "videos"
FOLEYBENCH_CAPTIONS = FOLEYBENCH / "captions.csv"

CAVMAE_SYNC_DIR = VENDOR / "cav-mae-sync"
CAVMAE_SYNC_CKPT = BASELINES / "checkpoints" / "cavmae_sync" / "vgg_retrieval.pth"

PY = ROOT / "difffoley-env" / "Scripts" / "python.exe"

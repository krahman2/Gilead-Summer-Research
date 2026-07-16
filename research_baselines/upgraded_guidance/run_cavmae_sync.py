# -*- coding: utf-8 -*-
"""
AudioGRAM_Flow + CAV-MAE Sync — wrapper around CAV-MAE contrastive ablation.

Uses CAV-MAE Sync weights when placed in research_baselines/checkpoints/cavmae_sync/.
Otherwise falls back to original CAV-MAE (download_cavmae.py).

Usage
-----
python research_baselines/upgraded_guidance/run_cavmae_sync.py \\
    --video foleybench_test/videos/5.mp4 \\
    --neg_video Diff-Foley/inference/demo_videos/drum.mp4 \\
    --modes contrastive --steps 10
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_BASELINES = Path(__file__).resolve().parents[1]
PY = _ROOT / "difffoley-env" / "Scripts" / "python.exe"
SCRIPT = _ROOT / "AudioGRAM_Flow_CAVMAE_Contrastive" / "run_ablation.py"

SYNC_CKPT = _BASELINES / "checkpoints" / "cavmae_sync"
ORIG_CKPT = _ROOT / "AudioGRAM_Flow_CAVMAE" / "cavmae_vgg.pth"


def _default_ckpt() -> str:
    if SYNC_CKPT.is_dir():
        files = list(SYNC_CKPT.glob("*.pth")) + list(SYNC_CKPT.glob("*.pt"))
        if files:
            return str(files[0])
    return str(ORIG_CKPT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--neg_video", required=True)
    p.add_argument("--modes", nargs="+", default=["contrastive"])
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--gram_eta", type=float, default=0.3)
    p.add_argument("--cavmae_ckpt", default=None)
    p.add_argument("--out_dir", default="./research_baselines/outputs/cavmae_sync")
    args, rest = p.parse_known_args()

    ckpt = args.cavmae_ckpt or _default_ckpt()
    cmd = [
        str(PY), str(SCRIPT),
        "--video", args.video,
        "--neg_video", args.neg_video,
        "--modes", *args.modes,
        "--samples", str(args.samples),
        "--steps", str(args.steps),
        "--gram_eta", str(args.gram_eta),
        "--cavmae_ckpt", ckpt,
        "--out_dir", args.out_dir,
        *rest,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(_ROOT), check=True)


if __name__ == "__main__":
    main()

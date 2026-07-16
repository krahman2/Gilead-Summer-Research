# -*- coding: utf-8 -*-
"""
Run any AudioGRAM model on a single FoleyBench (or any) video.

Usage
-----
python run_foleybench_clip.py \\
    --video foleybench_test/videos/5.mp4 \\
    --caption "Cars drift on a racetrack" \\
    --model signed_gram_contrastive \\
    --out_dir ./foleybench_eval/generated/5
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
PY = str(_ROOT / "difffoley-env" / "Scripts" / "python.exe")

MODELS = {
    "off":            ("AudioGRAM_Flow/run_ablation.py",              ["off"]),
    "signed_gram":    ("AudioGRAM_Flow/run_ablation.py",              ["signed_gram"]),
    "contrastive":    ("AudioGRAM_Flow_Contrastive/run_ablation.py",  ["signed_gram_contrastive"]),
    "multimodal":     ("AudioGRAM_Flow_CLAP/run_ablation.py",         ["multimodal"]),
    "cavmae":         ("AudioGRAM_Flow_CAVMAE_Contrastive/run_ablation.py", ["contrastive"]),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",   required=True)
    p.add_argument("--caption", default="audio matching the video")
    p.add_argument("--model",   required=True, choices=list(MODELS.keys()))
    p.add_argument("--out_dir", default="./single_clip_out")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--steps",   type=int, default=25)
    p.add_argument("--neg_video", default="Diff-Foley/inference/demo_videos/drum.mp4")
    args = p.parse_args()

    script, modes = MODELS[args.model]
    cmd = [PY, str(_ROOT / script), "--video", args.video,
           "--modes", *modes, "--samples", str(args.samples),
           "--steps", str(args.steps), "--out_dir", args.out_dir]
    if args.model in ("contrastive", "cavmae"):
        cmd += ["--neg_video", args.neg_video]
    if args.model == "multimodal":
        cmd += ["--text_prompt", args.caption]
    if args.model == "cavmae":
        cmd[cmd.index(str(args.steps)) + 1] = str(min(args.steps, 10))

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(_ROOT), check=True)
    print(f"\nOutputs: {args.out_dir}")
    print("Score with: python score_demo_suite.py (adapt paths) or listen to WAVs directly.")


if __name__ == "__main__":
    main()

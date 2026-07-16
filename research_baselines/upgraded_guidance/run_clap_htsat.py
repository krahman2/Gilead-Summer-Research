# -*- coding: utf-8 -*-
"""
AudioGRAM_Flow + CLAP-HTSAT — wrapper around AudioGRAM_Flow_CLAP with laion/clap-htsat-fused.

Usage
-----
python research_baselines/upgraded_guidance/run_clap_htsat.py \\
    --video foleybench_test/videos/5.mp4 \\
    --text_prompt "Cars drift on a racetrack" \\
    --modes multimodal --samples 1
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
PY = _ROOT / "difffoley-env" / "Scripts" / "python.exe"
SCRIPT = _ROOT / "AudioGRAM_Flow_CLAP" / "run_ablation.py"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--text_prompt", required=True)
    p.add_argument("--modes", nargs="+", default=["multimodal"])
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--gram_eta", type=float, default=0.3)
    p.add_argument("--out_dir", default="./research_baselines/outputs/clap_htsat")
    p.add_argument("--clap_model", default="laion/clap-htsat-fused")
    args, rest = p.parse_known_args()

    cmd = [
        str(PY), str(SCRIPT),
        "--video", args.video,
        "--text_prompt", args.text_prompt,
        "--modes", *args.modes,
        "--samples", str(args.samples),
        "--steps", str(args.steps),
        "--gram_eta", str(args.gram_eta),
        "--out_dir", args.out_dir,
        "--clap_model", args.clap_model,
        *rest,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(_ROOT), check=True)


if __name__ == "__main__":
    main()

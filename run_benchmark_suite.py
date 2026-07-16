# -*- coding: utf-8 -*-
"""
run_benchmark_suite.py
======================
Unified benchmark plan: demo videos + FoleyBench, all models, all metrics.

Phases
------
  demo     Quick sanity check on gun/car/drum (3 videos, ~15 min)
  foley    FoleyBench generation (default 50 clips, several hours)
  score    Score existing outputs with CAVP + CLAP + CLAP-FAD
  all      demo -> foley -> score

Models compared
---------------
  off                      MMAudio CFG baseline
  signed_gram              AudioGRAM_Flow (best prior)
  signed_gram_contrastive  CAVP + contrastive repulsion
  cavmae_contrastive       CAV-MAE + contrastive repulsion
  multimodal               CAVP Gram + CLAP text

Metrics (what we care about)
----------------------------
  CLAP        Independent text-audio alignment (higher = better)
  CLAP-FAD    Distribution vs GT audio on FoleyBench (lower = better)
  CAVP        Audio-visual sync diagnostic (higher = better, biased)
  PANN-FAD    FoleyBench paper standard (run run_pann_eval.py separately)

SOTA targets (MMAudio on FoleyBench):
  PANN-FAD: 8.76   IS: 11.2   KLD: 2.43   CLAP: ~0.33

Usage
-----
python run_benchmark_suite.py --phase demo
python run_benchmark_suite.py --phase foley --max_videos 50
python run_benchmark_suite.py --phase score
python run_benchmark_suite.py --phase all --max_videos 50
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
PY = str(_ROOT / "difffoley-env" / "Scripts" / "python.exe")

DEMO_VIDEOS = [
    ("gun",  "Diff-Foley/inference/demo_videos/gun.mp4",  "sound of a gunshot"),
    ("car",  "Diff-Foley/inference/demo_videos/car.mp4",  "sound of a car engine"),
    ("drum", "Diff-Foley/inference/demo_videos/drum.mp4", "sound of drums beating"),
]
NEG_VIDEO = "Diff-Foley/inference/demo_videos/drum.mp4"

ALL_MODES = [
    "off", "signed_gram",
    "signed_gram_contrastive", "cavmae_contrastive", "multimodal",
]


def run(cmd: list[str], desc: str) -> int:
    print(f"\n{'='*60}\n{desc}\n{'='*60}")
    print(" ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(_ROOT), str(_ROOT / "Diff-Foley"), str(_ROOT / "Diff-Foley" / "inference"),
        str(_ROOT / "MMAudio"),
    ])
    env["TOKENIZERS_PARALLELISM"] = "false"
    r = subprocess.run(cmd, env=env, cwd=str(_ROOT))
    if r.returncode != 0:
        print(f"[WARN] {desc} exited with code {r.returncode}")
    return r.returncode


def phase_demo(args):
    out = Path(args.demo_out)
    out.mkdir(parents=True, exist_ok=True)

    # Baseline + signed_gram via AudioGRAM_Flow
    for name, vid, prompt in DEMO_VIDEOS:
        run([
            PY, str(_ROOT / "AudioGRAM_Flow" / "run_ablation.py"),
            "--video", vid,
            "--modes", "off", "signed_gram",
            "--samples", str(args.samples),
            "--steps", str(args.steps),
            "--gram_eta", str(args.gram_eta),
            "--out_dir", str(out),
        ], f"Demo [{name}] - AudioGRAM_Flow")

    # Contrastive (CAVP)
    for name, vid, prompt in DEMO_VIDEOS:
        run([
            PY, str(_ROOT / "AudioGRAM_Flow_Contrastive" / "run_ablation.py"),
            "--video", vid,
            "--neg_video", NEG_VIDEO,
            "--modes", "off", "signed_gram_contrastive",
            "--samples", str(args.samples),
            "--steps", str(args.steps),
            "--gram_eta", str(args.gram_eta),
            "--out_dir", str(out / "contrastive"),
        ], f"Demo [{name}] - Contrastive")

    # CAV-MAE Contrastive
    for name, vid, prompt in DEMO_VIDEOS:
        run([
            PY, str(_ROOT / "AudioGRAM_Flow_CAVMAE_Contrastive" / "run_ablation.py"),
            "--video", vid,
            "--neg_video", NEG_VIDEO,
            "--modes", "off", "contrastive",
            "--samples", str(args.samples),
            "--steps", str(args.cavmae_steps),
            "--gram_eta", str(args.gram_eta),
            "--out_dir", str(out / "cavmae_contrastive"),
        ], f"Demo [{name}] - CAV-MAE Contrastive")

    # CLAP multimodal
    for name, vid, prompt in DEMO_VIDEOS:
        run([
            PY, str(_ROOT / "AudioGRAM_Flow_CLAP" / "run_ablation.py"),
            "--video", vid,
            "--text_prompt", prompt,
            "--modes", "off", "visual", "text", "multimodal",
            "--samples", str(args.samples),
            "--steps", str(args.steps),
            "--gram_eta", str(args.gram_eta),
            "--out_dir", str(out / "clap"),
        ], f"Demo [{name}] - CLAP multimodal")

    # Score demo outputs
    demo_prompts = [f"{name}:{prompt}" for name, _, prompt in DEMO_VIDEOS]
    run([
        PY, str(_ROOT / "score_all_models.py"),
        "--results_dir", str(out),
        "--demo_prompts", *demo_prompts,
        "--modes", "off", "signed_gram", "signed_gram_contrastive",
        "contrastive", "visual", "text", "multimodal",
        "--out_csv", str(out / "demo_scores.csv"),
    ], "Score demo outputs")


def phase_foley(args):
    # Baseline models (off, signed_gram) - regenerate since WAVs missing
    run([
        PY, str(_ROOT / "run_foleybench_eval.py"),
        "--foleybench_dir", args.foleybench_dir,
        "--out_dir", args.foley_out,
        "--modes", "off", "signed_gram",
        "--samples", str(args.samples),
        "--steps", str(args.steps),
        "--gram_eta", str(args.gram_eta),
        "--max_videos", str(args.max_videos),
        "--skip_clap",
    ], f"FoleyBench baseline (off, signed_gram) - {args.max_videos} clips")

    # New models
    run([
        PY, str(_ROOT / "run_foleybench_new_models.py"),
        "--foleybench_dir", args.foleybench_dir,
        "--out_dir", args.foley_out,
        "--models", "signed_gram_contrastive", "cavmae_contrastive", "multimodal",
        "--samples", str(args.samples),
        "--steps", str(args.steps),
        "--gram_eta", str(args.gram_eta),
        "--max_videos", str(args.max_videos),
    ], f"FoleyBench new models - {args.max_videos} clips")


def phase_score(args):
    run([
        PY, str(_ROOT / "score_all_models.py"),
        "--results_dir", str(Path(args.foley_out) / "generated"),
        "--captions_csv", str(Path(args.foleybench_dir) / "captions.csv"),
        "--ref_audio", str(Path(args.foleybench_dir) / "audio"),
        "--modes", *ALL_MODES,
        "--out_csv", str(Path(args.foley_out) / "score_summary_all.csv"),
    ], "Score FoleyBench - CAVP + CLAP + CLAP-FAD")

    run([
        PY, str(_ROOT / "score_clap_foleybench.py"),
        "--foleybench_dir", args.foleybench_dir,
        "--out_dir", args.foley_out,
    ], "Per-clip CLAP breakdown")


def parse_args():
    p = argparse.ArgumentParser(description="Unified benchmark suite")
    p.add_argument("--phase", choices=["demo", "foley", "score", "all"],
                   default="demo")
    p.add_argument("--samples",     type=int,   default=3)
    p.add_argument("--steps",       type=int,   default=25)
    p.add_argument("--cavmae_steps",type=int,   default=10,
                   help="Fewer steps for CAV-MAE (slow backprop)")
    p.add_argument("--gram_eta",    type=float, default=0.2)
    p.add_argument("--max_videos",  type=int,   default=50)
    p.add_argument("--foleybench_dir", default="./foleybench_test")
    p.add_argument("--foley_out",      default="./foleybench_eval")
    p.add_argument("--demo_out",       default="./benchmark_demo")
    return p.parse_args()


def main():
    args = parse_args()
    print("\nBENCHMARK SUITE")
    print(f"  Phase:      {args.phase}")
    print(f"  Samples:    {args.samples}")
    print(f"  Max videos: {args.max_videos}")
    print(f"  Models:     {', '.join(ALL_MODES)}")
    print("\nMetrics: CLAP (primary independent), CLAP-FAD, CAVP (diagnostic)")
    print("SOTA:    MMAudio PANN-FAD=8.76, CLAP~0.33\n")

    if args.phase in ("demo", "all"):
        phase_demo(args)
    if args.phase in ("foley", "all"):
        phase_foley(args)
    if args.phase in ("score", "all"):
        phase_score(args)

    print("\nDone.")


if __name__ == "__main__":
    main()

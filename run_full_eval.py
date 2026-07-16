"""
run_full_eval.py — End-to-end evaluation pipeline for AudioGRAM_Flow.

Runs AudioGRAM_Flow on every video in a directory, then computes:
  1. CAVP Cosine Similarity  (audio-visual alignment)
  2. CLAP Score              (independent text-audio alignment)
  3. FAD                     (Fréchet Audio Distance — audio quality)

Outputs a summary CSV and prints a LaTeX-style results table.

Usage
-----
# Quick test on the 3 demo videos:
python run_full_eval.py \\
    --video_dir  Diff-Foley/inference/demo_videos \\
    --out_dir    ./full_eval_demo \\
    --modes      off cosine signed_gram \\
    --samples    5

# Full VGGSound evaluation:
python run_full_eval.py \\
    --video_dir  ./vggsound_test \\
    --out_dir    ./full_eval_vggsound \\
    --modes      off cosine signed_gram signed_gram_contrastive \\
    --neg_video  Diff-Foley/inference/demo_videos/drum.mp4 \\
    --samples    3 \\
    --max_videos 200
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import logging
import subprocess
import statistics
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "MMAudio"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Full eval pipeline")
    p.add_argument("--video_dir",    required=True)
    p.add_argument("--out_dir",      default="./full_eval_output")
    p.add_argument("--modes",        nargs="+",
                   default=["off", "cosine", "signed_gram"])
    p.add_argument("--samples",      type=int, default=3)
    p.add_argument("--steps",        type=int, default=25)
    p.add_argument("--gram_eta",     type=float, default=0.1)
    p.add_argument("--cfg_strength", type=float, default=4.5)
    p.add_argument("--duration",     type=float, default=8.0)
    p.add_argument("--max_videos",   type=int, default=None,
                   help="Cap number of videos (for quick runs)")
    p.add_argument("--neg_video",    default=None,
                   help="Negative video for contrastive modes")
    p.add_argument("--cavp_config",  default="config/Stage1_CAVP.yaml",
                   help="Path relative to Diff-Foley/inference/ (run_ablation.py cwd)")
    p.add_argument("--cavp_ckpt",    default="diff_foley_ckpt/cavp_epoch66.ckpt",
                   help="Path relative to Diff-Foley/inference/ (run_ablation.py cwd)")
    p.add_argument("--variant",      default="large_44k_v2")
    p.add_argument("--skip_existing",action="store_true", default=True)
    p.add_argument("--clap_prompt",  default=None,
                   help="Optional text prompt for CLAP scoring (e.g. 'gunshot sound')")
    return p.parse_args()


def run_generation(video: Path, out_dir: Path, args, py: str) -> bool:
    """Run AudioGRAM_Flow/run_ablation.py for one video."""
    cmd = [
        py, str(_ROOT / "AudioGRAM_Flow" / "run_ablation.py"),
        "--video",       str(video),
        "--modes",       *args.modes,
        "--samples",     str(args.samples),
        "--steps",       str(args.steps),
        "--gram_eta",    str(args.gram_eta),
        "--cfg_strength",str(args.cfg_strength),
        "--duration",    str(args.duration),
        "--variant",     args.variant,
        "--out_dir",     str(out_dir),
        "--cavp_config", args.cavp_config,
        "--cavp_ckpt",   args.cavp_ckpt,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(_ROOT),
        str(_ROOT / "Diff-Foley"),
        str(_ROOT / "Diff-Foley" / "inference"),
        str(_ROOT / "MMAudio"),
    ])
    result = subprocess.run(cmd, env=env, capture_output=True, text=True,
                            cwd=str(_ROOT / "Diff-Foley" / "inference"))
    if result.returncode != 0:
        log.warning(f"Generation failed for {video.name}: {result.stderr[-500:]}")
        return False
    return True


def run_cavp_eval(video: Path, results_dir: Path, py: str) -> dict[str, float]:
    """Run eval_cavp_cosine.py and return {condition: mean_score}."""
    cmd = [
        py, str(_ROOT / "AudioGRAM" / "eval_cavp_cosine.py"),
        "--video",   str(video),
        "--results", str(results_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(_ROOT), str(_ROOT / "Diff-Foley"), str(_ROOT / "Diff-Foley" / "inference"),
    ])
    result = subprocess.run(cmd, env=env, capture_output=True, text=True,
                            cwd=str(_ROOT / "Diff-Foley" / "inference"))
    scores = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        # Line format: "<condition>  <mean>  <std>  <N>  [...]"
        if len(parts) >= 2:
            try:
                scores[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return scores


def run_clap_eval(results_dir: Path, clap_prompt: str, py: str) -> dict[str, float]:
    """Run eval_clap_score.py and return {condition: mean_score}."""
    if not clap_prompt:
        return {}
    cmd = [
        py, str(_ROOT / "AudioGRAM" / "eval_clap_score.py"),
        "--text_prompt", clap_prompt,
        "--results",     str(results_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT), str(_ROOT / "Diff-Foley")])
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    scores = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                scores[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return scores


def main():
    args = parse_args()

    py      = str(_ROOT / "difffoley-env" / "Scripts" / "python.exe")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect videos
    video_dir = Path(args.video_dir)
    videos = sorted(list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.wav")))
    if args.max_videos:
        videos = videos[:args.max_videos]
    log.info(f"Found {len(videos)} videos in {video_dir}")

    # Per-video results: {condition: [cavp_scores]}
    results: dict[str, list[float]] = {m: [] for m in args.modes}
    clap_results: dict[str, list[float]] = {m: [] for m in args.modes}

    for i, video in enumerate(videos):
        stem      = video.stem
        video_out = out_dir / "generated" / stem

        log.info(f"[{i+1}/{len(videos)}] {stem}")

        # Skip generation if output already complete
        all_done = all(
            len(list((video_out / m).glob("*.wav"))) >= args.samples
            for m in args.modes
        ) if args.skip_existing else False

        if not all_done:
            ok = run_generation(video, out_dir / "generated", args, py)
            if not ok:
                log.warning(f"  Skipping {stem} (generation failed)")
                continue
        else:
            log.info(f"  Skipping generation (already done)")

        # CAVP eval
        cavp_scores = run_cavp_eval(video, video_out, py)
        for mode, score in cavp_scores.items():
            if mode in results:
                results[mode].append(score)

        # CLAP eval (if prompt supplied)
        if args.clap_prompt:
            clap_scores = run_clap_eval(video_out, args.clap_prompt, py)
            for mode, score in clap_scores.items():
                if mode in clap_results:
                    clap_results[mode].append(score)

        log.info(f"  CAVP: {cavp_scores}")

    # Summary table
    print("\n" + "=" * 70)
    print(f"{'RESULTS SUMMARY':^70}")
    print(f"Videos: {len(videos)}  |  Samples/video: {args.samples}")
    print("=" * 70)
    print(f"{'Condition':<30} {'CAVP Mean':>10} {'CAVP Std':>10} {'N':>5}")
    print("-" * 70)

    summary_rows = []
    for mode in args.modes:
        sc = results[mode]
        if sc:
            mean = statistics.mean(sc)
            std  = statistics.stdev(sc) if len(sc) > 1 else 0.0
        else:
            mean, std = float("nan"), float("nan")
        print(f"  {mode:<28} {mean:>10.4f} {std:>10.4f} {len(sc):>5}")
        summary_rows.append({
            "mode": mode,
            "cavp_mean": mean,
            "cavp_std": std,
            "n_videos": len(sc),
        })

    if args.clap_prompt:
        print()
        print(f"{'Condition':<30} {'CLAP Mean':>10} {'CLAP Std':>10}")
        print("-" * 55)
        for mode in args.modes:
            sc = clap_results[mode]
            if sc:
                mean = statistics.mean(sc)
                std  = statistics.stdev(sc) if len(sc) > 1 else 0.0
            else:
                mean, std = float("nan"), float("nan")
            print(f"  {mode:<28} {mean:>10.4f} {std:>10.4f}")
            for row in summary_rows:
                if row["mode"] == mode:
                    row["clap_mean"] = mean
                    row["clap_std"]  = std

    # Save CSV
    csv_path = out_dir / "summary.csv"
    fields   = list(summary_rows[0].keys()) if summary_rows else []
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nSaved: {csv_path}")

    # Best mode
    valid = [(r["cavp_mean"], r["mode"]) for r in summary_rows
             if not (r["cavp_mean"] != r["cavp_mean"])]  # not NaN
    if valid:
        best = max(valid)
        print(f"Best CAVP alignment: {best[1]}  ({best[0]:.4f})")

    # FAD note
    print("\nTo compute FAD run:")
    print(f"  python AudioGRAM_Flow/eval_fad.py \\")
    print(f"    --real_dir   ./vggsound_test \\")
    print(f"    --results_dir {out_dir}/generated/<video_stem> \\")
    print(f"    --out_csv    {out_dir}/fad_results.csv")


if __name__ == "__main__":
    main()

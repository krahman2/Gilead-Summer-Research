# -*- coding: utf-8 -*-
"""
score_demo_suite.py - Score ablation_results_demo nested layout.

Structure: ablation_results_demo/<family>/<video>/<mode>/sample_N.wav

Families map to canonical mode names for comparison table.
"""
from __future__ import annotations
import multiprocessing
multiprocessing.freeze_support()

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# family/mode -> display name
MODE_MAP = {
    ("flow", "off"): "off",
    ("flow", "signed_gram"): "signed_gram",
    ("contrastive", "signed_gram_contrastive"): "signed_gram_contrastive",
    ("cavmae_contrastive", "contrastive"): "cavmae_contrastive",
    ("clap", "visual"): "visual",
    ("clap", "text"): "text",
    ("clap", "multimodal"): "multimodal",
}

PROMPTS = {
    "gun":  "sound of a gunshot",
    "car":  "sound of a car engine",
    "drum": "sound of drums beating",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demo_dir", default="./ablation_results_demo")
    p.add_argument("--out_csv",  default="./ablation_results_demo/demo_scores.csv")
    p.add_argument("--device",   default="cuda")
    return p.parse_args()


def main():
    from score_all_models import load_cavp, load_clap, cavp_score_wav, clap_score, load_wav_48k

    args = parse_args()
    demo_dir = Path(args.demo_dir)
    device = args.device

    print("Loading CAVP + CLAP...")
    cavp_ext = load_cavp("config/Stage1_CAVP.yaml",
                         "diff_foley_ckpt/cavp_epoch66.ckpt", device)
    clap_model, clap_proc = load_clap("laion/larger_clap_general", device)

    # scores[mode][metric] = list
    scores: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    per_video_rows = []

    for family_dir in sorted(demo_dir.iterdir()):
        if not family_dir.is_dir() or family_dir.name.startswith("_"):
            continue
        family = family_dir.name
        for video_dir in sorted(family_dir.iterdir()):
            if not video_dir.is_dir() or video_dir.name.startswith("_"):
                continue
            video = video_dir.name
            vid_path = _ROOT / "Diff-Foley" / "inference" / "demo_videos" / f"{video}.mp4"
            prompt = PROMPTS.get(video, f"sound matching {video}")
            tmp_dir = video_dir / "_score_tmp"
            tmp_dir.mkdir(exist_ok=True)

            for mode_dir in sorted(video_dir.iterdir()):
                if not mode_dir.is_dir():
                    continue
                raw_mode = mode_dir.name
                key = (family, raw_mode)
                mode = MODE_MAP.get(key, f"{family}/{raw_mode}")

                for wav_p in sorted(mode_dir.glob("*.wav")):
                    cavp = cavp_score_wav(str(wav_p), str(vid_path), cavp_ext,
                                          8.0, tmp_dir, device)
                    wav_t = load_wav_48k(str(wav_p))
                    clap = None
                    if wav_t is not None:
                        clap = clap_score(wav_t, prompt, clap_model, clap_proc, device)

                    if cavp is not None:
                        scores[mode]["cavp"].append(cavp)
                    if clap is not None:
                        scores[mode]["clap"].append(clap)

                    per_video_rows.append({
                        "video": video, "mode": mode,
                        "wav": wav_p.name,
                        "cavp": f"{cavp:.4f}" if cavp else "",
                        "clap": f"{clap:.4f}" if clap else "",
                    })
                    c_s = f"{cavp:.4f}" if cavp is not None else "n/a"
                    l_s = f"{clap:.4f}" if clap is not None else "n/a"
                    print(f"  {video}/{mode}/{wav_p.name}  CAVP={c_s}  CLAP={l_s}")

    # Summary table
    def fmt(vals):
        if not vals:
            return "n/a"
        return f"{np.mean(vals):.4f} +/- {np.std(vals):.4f} (n={len(vals)})"

    print("\n" + "-" * 80)
    print(f"{'Mode':<30} {'CAVP':^28} {'CLAP':^28}")
    print("-" * 80)
    summary_rows = []
    for mode in sorted(scores.keys()):
        cv = scores[mode]["cavp"]
        lv = scores[mode]["clap"]
        print(f"{mode:<30} {fmt(cv):<28} {fmt(lv):<28}")
        summary_rows.append({
            "mode": mode,
            "cavp_mean": np.mean(cv) if cv else "",
            "cavp_std":  np.std(cv)  if cv else "",
            "cavp_n":    len(cv),
            "clap_mean": np.mean(lv) if lv else "",
            "clap_std":  np.std(lv)  if lv else "",
            "clap_n":    len(lv),
        })
    print("-" * 80)

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "cavp_mean", "cavp_std", "cavp_n",
                                           "clap_mean", "clap_std", "clap_n"])
        w.writeheader()
        w.writerows(summary_rows)

    detail = out.with_name("demo_scores_per_wav.csv")
    with open(detail, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "mode", "wav", "cavp", "clap"])
        w.writeheader()
        w.writerows(per_video_rows)

    print(f"\nSaved: {out}")
    print(f"Saved: {detail}")


if __name__ == "__main__":
    main()

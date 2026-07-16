# -*- coding: utf-8 -*-
"""
score_clap_foleybench.py - Standalone CLAP scorer for FoleyBench outputs.

Run this AFTER run_foleybench_eval.py finishes generation.
This script runs in a fresh process with no GPU state from generation.

Usage
-----
python score_clap_foleybench.py \
    --foleybench_dir ./foleybench_test \
    --gen_root       ./foleybench_eval/generated \
    --modes          off cosine signed_gram \
    --out_csv        ./foleybench_eval/clap_scores.csv
"""

from __future__ import annotations
import argparse
import csv
import multiprocessing
import os
import statistics
import sys
from pathlib import Path

# Must be first to prevent Windows multiprocessing spawn crash
multiprocessing.freeze_support()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

CLAP_MODEL = "laion/larger_clap_general"
SR_CLAP    = 48_000


def parse_args():
    p = argparse.ArgumentParser(description="CLAP scoring for FoleyBench eval outputs")
    p.add_argument("--foleybench_dir", default="./foleybench_test")
    p.add_argument("--gen_root",       default="./foleybench_eval/generated")
    p.add_argument("--modes",          nargs="+",
                   default=["off", "cosine", "signed_gram"])
    p.add_argument("--out_csv",        default="./foleybench_eval/clap_scores.csv")
    p.add_argument("--device",         default="cpu",
                   help="cpu or cuda (cpu recommended to avoid GPU state conflicts)")
    return p.parse_args()


def load_clap(device):
    from transformers import ClapModel, ClapProcessor
    print(f"Loading CLAP model on {device}...")
    proc  = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    print("CLAP loaded.")
    return model, proc


@torch.no_grad()
def embed_text(model, proc, text, device):
    inp = proc(text=[text], return_tensors="pt", padding=True).to(device)
    return F.normalize(model.get_text_features(**inp).squeeze(0), dim=0)


@torch.no_grad()
def embed_audio(model, proc, wav_path, device):
    waveform, sr = torchaudio.load(str(wav_path))
    if sr != SR_CLAP:
        waveform = torchaudio.functional.resample(waveform, sr, SR_CLAP)
    inp = proc(audios=[waveform.mean(dim=0).numpy()], return_tensors="pt",
               sampling_rate=SR_CLAP, padding=True).to(device)
    return F.normalize(model.get_audio_features(**inp).squeeze(0), dim=0)


def main():
    args     = parse_args()
    device   = torch.device(args.device)
    fb_dir   = Path(args.foleybench_dir)
    gen_root = Path(args.gen_root)

    # Load captions
    cap_csv = fb_dir / "captions.csv"
    captions: dict[str, str] = {}
    with open(cap_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            captions[row["id"]] = row.get("caption", "")
    print(f"Loaded {len(captions)} captions")

    # Find generated clip dirs
    clip_dirs = sorted([d for d in gen_root.iterdir() if d.is_dir()])
    print(f"Found {len(clip_dirs)} generated clip dirs")

    model, proc = load_clap(device)

    rows = []
    mode_scores: dict[str, list[float]] = {m: [] for m in args.modes}

    for i, clip_dir in enumerate(clip_dirs):
        clip_id = clip_dir.name
        caption = captions.get(clip_id, "")
        if not caption:
            continue

        et = embed_text(model, proc, caption, device)

        for mode in args.modes:
            cond_dir = clip_dir / mode
            wavs = sorted(cond_dir.glob("*.wav"))
            if not wavs:
                continue
            sims = []
            for wav in wavs:
                try:
                    ea  = embed_audio(model, proc, wav, device)
                    sim = float((et * ea).sum().item())
                    sims.append(sim)
                except Exception as e:
                    pass
            if sims:
                mean = float(np.mean(sims))
                mode_scores[mode].append(mean)
                rows.append({"clip_id": clip_id, "mode": mode,
                             "clap_mean": mean, "n": len(sims)})

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(clip_dirs)}] scored")

    # Save CSV
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "mode", "clap_mean", "n"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {out}")

    # Summary
    print("\n" + "=" * 50)
    print("CLAP SUMMARY")
    print("=" * 50)
    print(f"{'Mode':<25} {'Mean':>8} {'Std':>8} {'N':>5}")
    print("-" * 50)
    for mode in args.modes:
        vals = mode_scores[mode]
        if vals:
            mean = statistics.mean(vals)
            std  = statistics.stdev(vals) if len(vals) > 1 else 0.0
        else:
            mean, std = float("nan"), float("nan")
        print(f"  {mode:<23} {mean:>8.4f} {std:>8.4f} {len(vals):>5}")
    print("=" * 50)
    if rows:
        best = max(mode_scores.items(),
                   key=lambda kv: statistics.mean(kv[1]) if kv[1] else -1)
        print(f"Best CLAP: {best[0]}  ({statistics.mean(best[1]):.4f})")


if __name__ == "__main__":
    main()

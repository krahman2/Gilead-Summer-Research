"""
score_sweep.py — CAVP cosine scoring for the full eta sweep output.

Walks: ablation_results_flow_sweep/<eta_dir>/<video>/<condition>/
Outputs: sweep_cavp_results.csv + summary table printed to stdout.

Usage (from Diff-Foley/inference/):
    python ../../AudioGRAM_Flow/score_sweep.py \\
        --sweep_root ../../ablation_results_flow_sweep \\
        --out_csv    ../../sweep_cavp_results.csv
"""

from __future__ import annotations
import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F

# Must run from Diff-Foley/inference/ so these imports resolve:
from demo_util import Extract_CAVP_Features

SR      = 22050
N_FFT   = 1024
HOP     = 256
N_MELS  = 128
FMIN    = 125
FMAX    = 7600
T_FRAMES = 512


def wav_to_mel(wav: np.ndarray) -> torch.Tensor:
    """Waveform → CAVP-format mel (1, 128, 512)."""
    mel = librosa.feature.melspectrogram(
        y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-8)
    if mel.shape[1] < T_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, T_FRAMES - mel.shape[1])))
    else:
        mel = mel[:, :T_FRAMES]
    return torch.tensor(mel).unsqueeze(0)   # (1, 128, 512)


@torch.no_grad()
def embed_mel(cavp, mel: torch.Tensor, device: torch.device) -> torch.Tensor:
    ea = cavp.encode_spec(mel.to(device), normalize=True)
    if ea.dim() == 3:
        ea = ea.mean(dim=-1)
    return F.normalize(ea.squeeze(0), dim=0)


def parse_args():
    p = argparse.ArgumentParser(description="CAVP sweep scorer")
    p.add_argument("--sweep_root",   default="../../ablation_results_flow_sweep")
    p.add_argument("--video_dir",    default="./demo_videos")
    p.add_argument("--cavp_config",  default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",    default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--out_csv",      default="../../sweep_cavp_results.csv")
    return p.parse_args()


def main():
    args       = parse_args()
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sweep_root = Path(args.sweep_root)
    video_dir  = Path(args.video_dir)

    print(f"Loading CAVP …")
    extractor = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config,
        ckpt_path=args.cavp_ckpt,
    )
    cavp = extractor.stage1_model

    # Cache video embeddings (expensive)
    video_evs: dict[str, torch.Tensor] = {}
    rows   = []
    header = ["eta", "video", "condition", "n", "mean", "std", "min", "max"]

    print(f"\n{'eta':<10} {'video':<8} {'condition':<25} {'N':>3} "
          f"{'Mean':>7} {'Std':>6} {'Min':>7} {'Max':>7}")
    print("-" * 75)

    for eta_dir in sorted(sweep_root.iterdir()):
        if not eta_dir.is_dir():
            continue
        eta_name = eta_dir.name

        for video_dir_inner in sorted(eta_dir.iterdir()):
            if not video_dir_inner.is_dir():
                continue
            vstem     = video_dir_inner.name
            video_mp4 = video_dir / f"{vstem}.mp4"
            if not video_mp4.exists():
                continue

            # Cache video embedding
            if vstem not in video_evs:
                tmp = str(video_dir_inner / "_eval_tmp")
                os.makedirs(tmp, exist_ok=True)
                feats, _ = extractor(
                    str(video_mp4), start_second=0,
                    truncate_second=8.2, tmp_path=tmp,
                )
                ev = F.normalize(
                    torch.from_numpy(feats).mean(dim=0).to(device), dim=0
                )
                video_evs[vstem] = ev
                print(f"  Video ev ({vstem}): norm={ev.norm():.3f}")
            ev = video_evs[vstem]

            for cond_dir in sorted(video_dir_inner.iterdir()):
                if not cond_dir.is_dir() or cond_dir.name.startswith("_"):
                    continue
                wavs = sorted(cond_dir.glob("*.wav"))
                if not wavs:
                    continue

                sims = []
                for wav_path in wavs:
                    try:
                        wav, _ = librosa.load(str(wav_path), sr=SR, mono=True)
                        mel    = wav_to_mel(wav)
                        ea     = embed_mel(cavp, mel, device)
                        sim    = float((ev * ea).sum().item())
                        sims.append(sim)
                    except Exception as e:
                        print(f"  [skip] {wav_path.name}: {e}")

                if not sims:
                    continue
                arr  = np.array(sims)
                mean = float(arr.mean())
                std  = float(arr.std()) if len(sims) > 1 else 0.0

                print(f"{eta_name:<10} {vstem:<8} {cond_dir.name:<25} "
                      f"{len(sims):>3} {mean:>7.4f} {std:>6.4f} "
                      f"{arr.min():>7.4f} {arr.max():>7.4f}")
                rows.append({
                    "eta":       eta_name,
                    "video":     vstem,
                    "condition": cond_dir.name,
                    "n":         len(sims),
                    "mean":      mean,
                    "std":       std,
                    "min":       float(arr.min()),
                    "max":       float(arr.max()),
                })

    print("-" * 75)

    # Save
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {out}")

    # Best per video
    if rows:
        print("\nBest per video (highest mean CAVP across all eta × condition):")
        by_video: dict[str, list] = defaultdict(list)
        for r in rows:
            by_video[r["video"]].append(r)
        for vid, vrows in sorted(by_video.items()):
            best = max(vrows, key=lambda r: r["mean"])
            print(f"  {vid:<8}  {best['eta']:<10}  {best['condition']:<20}  "
                  f"CAVP={best['mean']:.4f} ± {best['std']:.4f}")


if __name__ == "__main__":
    main()

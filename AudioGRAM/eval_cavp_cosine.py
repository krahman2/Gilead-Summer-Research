"""
AudioGRAM — CAVP cosine similarity evaluator.

Computes mean cosine similarity between each generated .wav file and the
source video using Diff-Foley's CAVP audio encoder.  This is the most
directly relevant metric for our research question: did CAVP-guided
generation produce audio that is more aligned with the video in CAVP space?

Usage (from  Diff-Foley/inference/  with the difffoley env active):

    python ../../AudioGRAM/eval_cavp_cosine.py \
        --video   ./demo_videos/gun.mp4 \
        --results ./ablation_results/gun \
        --original ./generate_samples/gun_original

How it works
------------
1.  Extract CAVP video embedding ev from the input video (same as inference).
2.  For each .wav file in each condition folder:
      a.  Load the waveform (sr=22050).
      b.  Convert to mel spectrogram in the format CAVP expects:
            - librosa mel:  n_mels=128, n_fft=1024, hop=256, fmin=125, fmax=7600
            - Normalize to [0,1] using the same transform used in the LDM VAE
            - Pad/trim to 512 time frames
      c.  Run through CAVP audio encoder -> ea  (512-d, L2 normalised).
      d.  Compute cosine similarity: sim = ev . ea.
3.  Report mean ± std per condition, sorted by mean similarity.
"""

from __future__ import annotations

import argparse
import os
import sys

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

_HERE  = os.path.dirname(os.path.abspath(__file__))
_REPO  = os.path.abspath(os.path.join(_HERE, "..", "Diff-Foley"))
_INFER = os.path.join(_REPO, "inference")

for _p in [_REPO, _INFER, os.path.dirname(_HERE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demo_util import Extract_CAVP_Features
from diff_foley.util import instantiate_from_config


# ── Mel parameters matching the LDM VAE representation ───────────────────────
SR       = 22050
N_FFT    = 1024
HOP      = 256          # hoplen = 1024 // 4 (same as inverse_op)
N_MELS   = 128          # match VAE decoded height (CAVP was trained on this)
FMIN     = 125
FMAX     = 7600
T_FRAMES = 512          # time frames in one VAE latent window


def wav_to_cavp_mel(wav: np.ndarray, sr: int = SR) -> torch.Tensor:
    """
    Convert a waveform to the mel format CAVP's encode_spec expects.

    Returns a float32 tensor of shape (1, N_MELS, T_FRAMES) = (1, 128, 512).

    Normalisation mirrors the LDM training pipeline:
      raw_mel -> log10 -> *20 (dB) -> +100 -> /100  => roughly [0, 1]
    """
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)

    mel = librosa.feature.melspectrogram(
        y=wav, sr=SR,
        n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
        power=1.0,
    )   # (N_MELS, T)

    # Log-power normalisation matching inverse_op
    mel = np.log10(np.maximum(mel, 1e-8)) * 20   # dB
    mel = (mel + 100) / 100                        # shift to ~ [0, 1]

    # Pad or trim to exactly T_FRAMES
    T = mel.shape[1]
    if T < T_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, T_FRAMES - T)), mode="constant")
    else:
        mel = mel[:, :T_FRAMES]

    return torch.from_numpy(mel).float().unsqueeze(0)   # (1, 128, 512)


def embed_mel(cavp_model, mel_tensor: torch.Tensor, device) -> torch.Tensor:
    """
    Run CAVP audio encoder on mel_tensor and return L2-normalised (512,) embedding.
    mel_tensor: (1, 128, 512)
    """
    mel = mel_tensor.to(device)
    with torch.no_grad():
        ea = cavp_model.encode_spec(mel, normalize=True)   # (1, 512) or (1, 512, T')
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)   # (1, 512)
    return F.normalize(ea.squeeze(0), dim=0)   # (512,)


def load_wavs_from_dir(folder: str) -> list[tuple[str, np.ndarray]]:
    """Return list of (filename, waveform) for every .wav in folder."""
    results = []
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".wav"):
            path = os.path.join(folder, fname)
            wav, _ = librosa.load(path, sr=SR, mono=True)
            results.append((fname, wav))
    return results


def main():
    parser = argparse.ArgumentParser(description="CAVP cosine similarity evaluation")
    parser.add_argument("--video",    required=True, help="Source video path")
    parser.add_argument("--results",  required=True,
                        help="Directory containing sub-folders per ablation mode "
                             "(e.g. ablation_results/gun)")
    parser.add_argument("--original", default=None,
                        help="Directory with original Diff-Foley samples "
                             "(generate_samples/gun_original). Optional.")
    parser.add_argument("--cavp_config", default="./config/Stage1_CAVP.yaml")
    parser.add_argument("--cavp_ckpt",   default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Load CAVP model ────────────────────────────────────────────────────
    print("Loading CAVP model...")
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    cavp = extract_cavp.stage1_model

    # ── 2. Extract video embedding ev ─────────────────────────────────────────
    print(f"Extracting video embedding from: {args.video}")
    tmp = os.path.join(args.results, "_eval_temp")
    os.makedirs(tmp, exist_ok=True)
    cavp_feats, _ = extract_cavp(
        args.video, start_second=0, truncate_second=8.2, tmp_path=tmp,
    )   # (T, 512)
    ev = F.normalize(
        torch.from_numpy(cavp_feats).mean(dim=0).to(device), dim=0
    )   # (512,)
    print(f"Video embedding shape: {ev.shape}  |  norm: {ev.norm():.4f}")

    # ── 3. Collect conditions ─────────────────────────────────────────────────
    conditions: dict[str, str] = {}

    # AudioGRAM ablation sub-folders
    for name in sorted(os.listdir(args.results)):
        path = os.path.join(args.results, name)
        if os.path.isdir(path) and not name.startswith("_"):
            conditions[name] = path

    # Original Diff-Foley folder (if supplied)
    if args.original and os.path.isdir(args.original):
        conditions["diff_foley_original"] = args.original

    if not conditions:
        print("No condition directories found — check --results path.")
        return

    # ── 4. Compute cosine similarity per condition ────────────────────────────
    print(f"\nEvaluating {len(conditions)} conditions...\n")
    scores: dict[str, list[float]] = {}

    for cond_name, cond_dir in sorted(conditions.items()):
        wavs = load_wavs_from_dir(cond_dir)
        if not wavs:
            continue
        sims = []
        for fname, wav in wavs:
            mel = wav_to_cavp_mel(wav)
            ea  = embed_mel(cavp, mel, device)
            sim = float((ev * ea).sum().item())
            sims.append(sim)
        scores[cond_name] = sims

    # ── 5. Print results table ─────────────────────────────────────────────────
    print(f"{'Condition':<24} {'Mean cosine':>12} {'Std':>8} {'N':>4}  Samples")
    print("-" * 70)

    # Sort by mean cosine similarity (descending)
    sorted_conds = sorted(scores.items(), key=lambda kv: np.mean(kv[1]), reverse=True)

    for cond_name, sims in sorted_conds:
        mean = np.mean(sims)
        std  = np.std(sims)
        sample_str = "  ".join(f"{s:.4f}" for s in sims)
        print(f"{cond_name:<24} {mean:>12.4f} {std:>8.4f} {len(sims):>4}  [{sample_str}]")

    print()
    best = sorted_conds[0][0]
    print(f"Highest alignment: {best}")

    # Quick interpretation
    if "double" in scores and "cosine" in scores:
        d = np.mean(scores["double"])
        c = np.mean(scores["cosine"])
        sg = np.mean(scores.get("signed_gram", [float("nan")]))
        print(f"\nKey comparison (mean cosine sim):")
        print(f"  double (trained classifier):   {d:.4f}")
        print(f"  cosine (training-free CAVP):    {c:.4f}  delta={c-d:+.4f}")
        if not np.isnan(sg):
            print(f"  signed_gram (training-free):    {sg:.4f}  delta={sg-d:+.4f}")
        if c >= d - 0.01:
            print("\n  => Training-free cosine guidance matches/exceeds trained classifier.")
        else:
            print(f"\n  => Trained classifier is {d-c:.4f} higher — guidance may need tuning.")


if __name__ == "__main__":
    main()

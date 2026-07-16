"""
eval_fad.py — Fréchet Audio Distance using CLAP embeddings.

We compute FAD using LAION-CLAP audio features instead of VGGish,
avoiding the fadtk/torch version conflict. This is called CLAP-FAD.

The Fréchet distance is computed between:
  - Real audio (reference, e.g. original VGGSound clips)
  - Generated audio (from AudioGRAM_Flow conditions)

Lower score = generated audio closer to real distribution = better.

Usage
-----
python AudioGRAM_Flow/eval_fad.py \\
    --real_dir    ./vggsound_test \\
    --results_dir ./ablation_results_flow/gun \\
    --out_csv     ./fad_results.csv
"""

from __future__ import annotations
import argparse
import csv
import multiprocessing
import os
import sys
import logging
from pathlib import Path

# Required on Windows: prevents CLAP's from_pretrained from spawning recursive
# child processes that crash with access violations on paths containing spaces.
multiprocessing.freeze_support()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import scipy.linalg

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# -- CLAP feature extractor ----------------------------------------------------

def load_clap(device: torch.device):
    """Load LAION CLAP model (same as eval_clap_score.py)."""
    try:
        from transformers import ClapModel, ClapProcessor
        model = ClapModel.from_pretrained("laion/larger_clap_general").to(device).eval()
        proc  = ClapProcessor.from_pretrained("laion/larger_clap_general")
        return model, proc
    except ImportError:
        log.error("transformers not installed. Run: pip install transformers")
        sys.exit(1)


@torch.no_grad()
def embed_wavs(model, proc, wav_paths: list[Path], device: torch.device,
               target_sr: int = 48000) -> np.ndarray:
    """Extract CLAP audio embeddings for a list of WAV files. Returns (N, 512)."""
    embeddings = []
    for wav_path in wav_paths:
        try:
            waveform, sr = torchaudio.load(str(wav_path))
            if sr != target_sr:
                waveform = torchaudio.functional.resample(waveform, sr, target_sr)
            wav_np = waveform.mean(dim=0).numpy()   # mono

            inputs = proc(audios=[wav_np], return_tensors="pt",
                          sampling_rate=target_sr, padding=True).to(device)
            feat   = model.get_audio_features(**inputs)           # (1, 512)
            feat   = F.normalize(feat, dim=-1).cpu().numpy()
            embeddings.append(feat[0])
        except Exception as e:
            log.warning(f"Failed to embed {wav_path.name}: {e}")

    return np.array(embeddings)   # (N, 512)


# -- Fréchet distance ---------------------------------------------------------

def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray,
                     mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """Compute Fréchet distance between two Gaussian distributions."""
    diff    = mu1 - mu2
    # Product of covariances
    covmean, _ = scipy.linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fad = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fad)


def compute_stats(embeddings: np.ndarray):
    """Mean and covariance of embedding matrix."""
    mu    = np.mean(embeddings, axis=0)
    sigma = np.cov(embeddings, rowvar=False)
    return mu, sigma


def compute_clap_fad(real_embs: np.ndarray, gen_embs: np.ndarray) -> float:
    """FAD between real and generated embeddings."""
    if len(real_embs) < 2 or len(gen_embs) < 2:
        log.warning("Need ≥2 samples per set for FAD; returning NaN")
        return float("nan")
    mu_r, sig_r = compute_stats(real_embs)
    mu_g, sig_g = compute_stats(gen_embs)
    return frechet_distance(mu_r, sig_r, mu_g, sig_g)


# -- Main ---------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="CLAP-FAD evaluation")
    p.add_argument("--real_dir",    required=True,
                   help="Directory of reference (real) WAV/MP4 files")
    p.add_argument("--results_dir", default=None,
                   help="Results root — subdirs are conditions (off/, cosine/, etc.)")
    p.add_argument("--gen_dir",     default=None,
                   help="FoleyBench-style gen root: <gen_dir>/<clip_id>/<mode>/*.wav. "
                        "Aggregated into one pool per mode for FAD.")
    p.add_argument("--modes",       nargs="+",
                   default=["off", "cosine", "signed_gram"],
                   help="Modes to score (used with --gen_dir)")
    p.add_argument("--out_csv",     default="./fad_results.csv")
    return p.parse_args()


def collect_gen_wavs_foleybench(gen_root: Path, modes: list[str]) -> dict[str, list[Path]]:
    """Walk gen_root/<clip_id>/<mode>/*.wav and pool by mode."""
    pool: dict[str, list[Path]] = {m: [] for m in modes}
    for clip_dir in sorted(gen_root.iterdir()):
        if not clip_dir.is_dir():
            continue
        for mode in modes:
            pool[mode].extend(sorted((clip_dir / mode).glob("*.wav")))
    return pool


def main():
    args    = parse_args()
    # Force CPU for CLAP embeddings to avoid conflicts with other GPU processes
    # and Windows CUDA spawn issues.
    device  = torch.device("cpu")
    real    = Path(args.real_dir)

    # Collect real audio
    real_wavs = sorted(list(real.glob("**/*.wav")) + list(real.glob("**/*.mp4")))
    if not real_wavs:
        log.error(f"No WAV/MP4 files found in {real}")
        sys.exit(1)
    log.info(f"Reference audio: {len(real_wavs)} files from {real}")

    # Decide which structure we are scoring
    use_foleybench_structure = args.gen_dir is not None
    if use_foleybench_structure:
        gen_root    = Path(args.gen_dir)
        mode_pools  = collect_gen_wavs_foleybench(gen_root, args.modes)
        # Build a fake {cond_dir: wavs} dict for the shared scoring loop
        conditions_wavs = {m: mode_pools[m] for m in args.modes if mode_pools[m]}
    else:
        if args.results_dir is None:
            log.error("Provide either --results_dir or --gen_dir")
            sys.exit(1)
        results = Path(args.results_dir)
        cond_dirs = sorted([d for d in results.iterdir() if d.is_dir()])
        if not cond_dirs:
            log.error(f"No condition subdirs found in {results}")
            sys.exit(1)
        conditions_wavs = {d.name: sorted(d.glob("*.wav")) for d in cond_dirs}

    # Load CLAP
    log.info("Loading CLAP model...")
    model, proc = load_clap(device)

    # Embed real audio
    log.info("Embedding reference audio...")
    real_embs = embed_wavs(model, proc, real_wavs, device)
    log.info(f"  Real embeddings: {real_embs.shape}")

    rows = []
    print(f"\n{'Condition':<30} {'CLAP-FAD':>12} {'N_gen':>7}")
    print("-" * 52)

    for cond_name, gen_wavs in conditions_wavs.items():
        if not gen_wavs:
            log.warning(f"  {cond_name}: no WAVs, skipping")
            continue

        gen_embs  = embed_wavs(model, proc, gen_wavs, device)
        fad_score = compute_clap_fad(real_embs, gen_embs)

        print(f"  {cond_name:<28} {fad_score:>12.4f} {len(gen_wavs):>7}")
        rows.append({
            "condition":   cond_name,
            "clap_fad":    fad_score,
            "n_real":      len(real_wavs),
            "n_generated": len(gen_wavs),
        })

    # Save CSV
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "clap_fad", "n_real", "n_generated"])
        w.writeheader()
        w.writerows(rows)
    log.info(f"\nSaved: {out}")

    if rows:
        best = min(rows, key=lambda r: r["clap_fad"] if r["clap_fad"] == r["clap_fad"] else 1e9)
        print(f"\nLowest CLAP-FAD (best quality match): {best['condition']}  {best['clap_fad']:.4f}")


if __name__ == "__main__":
    main()


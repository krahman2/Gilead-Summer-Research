"""
AudioGRAM — independent evaluation via LAION CLAP score.

Motivation
----------
eval_cavp_cosine.py uses the same CAVP encoder that guides the diffusion.
Any method that optimises a CAVP objective will look artificially good on
a CAVP score.  CLAP is a completely separate text-audio model (LAION),
trained on different data with different architecture.  Scoring generated
audio with CLAP against a text description of the source video content gives
an unbiased alignment signal.

Usage
-----
    cd Diff-Foley/inference

    python ../../AudioGRAM/eval_clap_score.py \\
        --results_dir ./ablation_results/gun \\
        --text_prompt  "sound of a gunshot being fired" \\
        --device cuda

Output:  a ranked table of CLAP cosine similarity per condition.

Requirements
------------
    pip install transformers

The LAION model (~1.3 GB) is downloaded automatically from HuggingFace on
first run to ~/.cache/huggingface/.

Interpretation
--------------
CLAP score is an *independent* metric.  Use it alongside CAVP score:
  - If a method scores high on CAVP but low on CLAP  → it learned to
    fool the CAVP metric without producing semantically correct audio.
  - If a method scores high on both                  → genuine alignment.
  - CLAP scores are in [−1, 1]; ~0.25–0.40 is typical for correct audio.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLAP_MODEL = "laion/larger_clap_general"
SR_CLAP    = 48_000   # CLAP expects 48 kHz


# -- Audio loading -------------------------------------------------------------

def load_wav_as_tensor(path: str, target_sr: int) -> torch.Tensor:
    """Load a .wav file and resample to target_sr.  Returns (samples,) float32."""
    import soundfile as sf
    import librosa

    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)          # stereo → mono
    if sr != target_sr:
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=target_sr)
    return torch.tensor(wav, dtype=torch.float32)


def load_wavs_from_dir(directory: str) -> list[tuple[str, torch.Tensor]]:
    """Return [(condition_name, waveform_tensor)] for every .wav in directory."""
    out = []
    for p in sorted(Path(directory).glob("*.wav")):
        try:
            wav = load_wav_as_tensor(str(p), SR_CLAP)
            out.append((p.stem, wav))
        except Exception as e:
            print(f"  [skip] {p.name}: {e}")
    return out


# -- CLAP embedding ------------------------------------------------------------

def load_clap(device: torch.device):
    """Load LAION CLAP model and processor. Downloads on first call."""
    from transformers import ClapModel, ClapProcessor
    print(f"Loading CLAP model  ({CLAP_MODEL})  ...")
    proc  = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    return model, proc


@torch.no_grad()
def embed_text(model, proc, text: str, device: torch.device) -> torch.Tensor:
    """Encode a text description → (512,) normalised."""
    inp = proc(text=[text], return_tensors="pt", padding=True).to(device)
    et  = model.get_text_features(**inp)
    return F.normalize(et.squeeze(0), dim=0)


@torch.no_grad()
def embed_audio_waveform(
    model, proc, wav: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Encode a (samples,) waveform → (512,) normalised."""
    inp = proc(
        audios=[wav.numpy()],
        return_tensors="pt",
        sampling_rate=SR_CLAP,
        padding=True,
    ).to(device)
    ea = model.get_audio_features(**inp)
    return F.normalize(ea.squeeze(0), dim=0)


# -- CLI -----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate generated audio with CLAP score")
    p.add_argument("--results_dir", required=True,
                   help="Directory of .wav files (one folder per video, like ablation_results/gun)")
    p.add_argument("--text_prompt", required=True,
                   help="Text description of the video sound.  E.g. 'sound of a gunshot'")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    model, proc = load_clap(device)

    # Encode text prompt once
    et = embed_text(model, proc, args.text_prompt, device)
    print(f"\nText prompt : {args.text_prompt!r}")
    print(f"Results dir : {args.results_dir}\n")

    wavs = load_wavs_from_dir(args.results_dir)
    if not wavs:
        print("No .wav files found.  Check --results_dir path.")
        return

    # Group by condition name (strip trailing _s<N>)
    from collections import defaultdict
    groups: dict[str, list[float]] = defaultdict(list)
    for stem, wav in wavs:
        # stem like "cosine_s0"  →  condition = "cosine"
        parts = stem.rsplit("_s", 1)
        cond  = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
        ea   = embed_audio_waveform(model, proc, wav, device)
        sim  = float((et * ea).sum().item())
        groups[cond].append(sim)
        print(f"  {stem:35s}  CLAP = {sim:.4f}")

    # Print summary table
    print("\n-------------------------------------------------------------")
    print(f"{'Condition':<25}  {'N':>3}  {'Mean':>7}  {'Std':>6}  {'Min':>7}  {'Max':>7}")
    print("-------------------------------------------------------------")
    rows = []
    for cond, sims in groups.items():
        arr = np.array(sims)
        rows.append((cond, len(sims), arr.mean(), arr.std() if len(sims) > 1 else 0.0,
                     arr.min(), arr.max()))
    rows.sort(key=lambda r: -r[2])   # sort by mean descending
    for cond, n, mean, std, mn, mx in rows:
        std_s = f"{std:.4f}" if n > 1 else "  —  "
        print(f"{cond:<25}  {n:>3}  {mean:>7.4f}  {std_s:>6}  {mn:>7.4f}  {mx:>7.4f}")
    print("-------------------------------------------------------------")
    print("\nHigher CLAP score = better semantic audio-text alignment (INDEPENDENT of CAVP).")


if __name__ == "__main__":
    main()


"""
eval_clap_flow.py — CLAP independent scoring for AudioGRAM_Flow outputs.

Handles the subdirectory structure used by run_ablation.py:
    <out_dir>/
        <video_stem>/
            off/sample_0.wav ... sample_N.wav
            cosine/sample_0.wav ...
            signed_gram/sample_0.wav ...

Usage
-----
# Score gun outputs, all eta values:
python AudioGRAM_Flow/eval_clap_flow.py \\
    --results_root ./ablation_results_flow_sweep \\
    --text_prompts  gun="sound of a gunshot being fired" \\
                    car="sound of a car engine accelerating" \\
                    drum="sound of drums being played"

# Score a single video/eta:
python AudioGRAM_Flow/eval_clap_flow.py \\
    --results_root ./ablation_results_flow_sweep/eta_0.1 \\
    --text_prompts gun="sound of a gunshot"

Output: prints ranked table + saves clap_scores.csv
"""

from __future__ import annotations
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

CLAP_MODEL = "laion/larger_clap_general"
SR_CLAP    = 48_000


# -- helpers ------------------------------------------------------------------

def load_clap(device: torch.device):
    try:
        from transformers import ClapModel, ClapProcessor
        print(f"Loading CLAP ({CLAP_MODEL}) …")
        proc  = ClapProcessor.from_pretrained(CLAP_MODEL)
        model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
        return model, proc
    except ImportError:
        print("transformers not installed. pip install transformers", file=sys.stderr)
        sys.exit(1)


@torch.no_grad()
def embed_text(model, proc, text: str, device) -> torch.Tensor:
    inp = proc(text=[text], return_tensors="pt", padding=True).to(device)
    et  = model.get_text_features(**inp)
    return F.normalize(et.squeeze(0), dim=0)


@torch.no_grad()
def embed_audio(model, proc, wav_path: Path, device) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(wav_path))
    if sr != SR_CLAP:
        waveform = torchaudio.functional.resample(waveform, sr, SR_CLAP)
    wav_np = waveform.mean(dim=0).numpy()
    inp = proc(audios=[wav_np], return_tensors="pt",
               sampling_rate=SR_CLAP, padding=True).to(device)
    ea = model.get_audio_features(**inp)
    return F.normalize(ea.squeeze(0), dim=0)


def parse_text_prompts(raw: list[str]) -> dict[str, str]:
    """Parse 'gun=sound of a gunshot' style args → {stem: prompt}."""
    out = {}
    for item in raw:
        if "=" in item:
            stem, prompt = item.split("=", 1)
            out[stem.strip()] = prompt.strip()
    return out


def parse_args():
    p = argparse.ArgumentParser(description="CLAP scoring for AudioGRAM_Flow sweep")
    p.add_argument("--results_root", required=True,
                   help="Root of results tree (e.g. ablation_results_flow_sweep)")
    p.add_argument("--text_prompts", nargs="+", required=True,
                   help="video=prompt pairs, e.g. gun='sound of a gunshot'")
    p.add_argument("--out_csv", default=None,
                   help="CSV output path (default: <results_root>/clap_scores.csv)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args    = parse_args()
    device  = torch.device(args.device)
    root    = Path(args.results_root)
    prompts = parse_text_prompts(args.text_prompts)

    if not prompts:
        print("No valid text prompts found. Use: --text_prompts gun='sound of gunshot'")
        sys.exit(1)

    model, proc = load_clap(device)

    # Pre-encode text embeddings
    text_embs = {stem: embed_text(model, proc, prompt, device)
                 for stem, prompt in prompts.items()}

    rows   = []
    header = ["eta_or_variant", "video", "condition", "n", "mean", "std", "min", "max"]

    print(f"\n{'Variant':<15} {'Video':<10} {'Condition':<25} {'N':>3} "
          f"{'Mean':>7} {'Std':>6} {'Min':>7} {'Max':>7}")
    print("-" * 80)

    # Walk: root / <variant> / <video> / <condition> / sample_N.wav
    # OR:   root / <video> / <condition> / sample_N.wav  (no variant level)
    def score_video_dir(variant_name: str, video_dir: Path):
        video_stem = video_dir.name
        if video_stem not in text_embs:
            return
        et = text_embs[video_stem]

        cond_dirs = sorted([d for d in video_dir.iterdir() if d.is_dir()])
        for cond_dir in cond_dirs:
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
                    print(f"  [skip] {wav.name}: {e}")
            if not sims:
                continue
            arr  = np.array(sims)
            mean = float(arr.mean())
            std  = float(arr.std()) if len(sims) > 1 else 0.0
            print(f"{variant_name:<15} {video_stem:<10} {cond_dir.name:<25} "
                  f"{len(sims):>3} {mean:>7.4f} {std:>6.4f} "
                  f"{arr.min():>7.4f} {arr.max():>7.4f}")
            rows.append({
                "eta_or_variant": variant_name,
                "video":          video_stem,
                "condition":      cond_dir.name,
                "n":              len(sims),
                "mean":           mean,
                "std":            std,
                "min":            float(arr.min()),
                "max":            float(arr.max()),
            })

    # Detect if root/<video>/<cond> or root/<variant>/<video>/<cond>
    # Skip hidden/temp dirs (starting with _)
    first_level = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")])
    if first_level:
        # Check if first level is a video (has wav sub-subdirs) or a variant
        sample_first = first_level[0]
        sub_dirs = [d for d in sample_first.iterdir() if d.is_dir()]
        sub_has_wavs = any(list(d.glob("*.wav")) for d in sub_dirs)
        if sub_has_wavs:
            # root/<video>/<condition> structure
            for video_dir in first_level:
                score_video_dir("default", video_dir)
        else:
            # root/<variant>/<video>/<condition> structure
            for variant_dir in first_level:
                for video_dir in sorted([d for d in variant_dir.iterdir() if d.is_dir()]):
                    score_video_dir(variant_dir.name, video_dir)

    print("-" * 80)

    if not rows:
        print("No matching videos found. Check --text_prompts video stem names.")
        return

    # Save CSV
    csv_path = Path(args.out_csv) if args.out_csv else root / "clap_scores.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {csv_path}")

    # Best per video
    print("\nBest CLAP per video (condition × eta):")
    from collections import defaultdict as dd
    by_video: dict[str, list] = dd(list)
    for r in rows:
        by_video[r["video"]].append(r)
    for vid, vrows in sorted(by_video.items()):
        best = max(vrows, key=lambda r: r["mean"])
        print(f"  {vid:<10}  {best['eta_or_variant']:<12}  "
              f"{best['condition']:<20}  CLAP={best['mean']:.4f} ± {best['std']:.4f}")


if __name__ == "__main__":
    main()


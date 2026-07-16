# -*- coding: utf-8 -*-
"""
clap_score_video.py - Subprocess-safe per-video CLAP scorer.

Scores all WAVs in <results_dir>/<mode>/ against a text caption.
Prints one line per mode: "<mode> <mean>"

Usage
-----
python AudioGRAM_Flow/clap_score_video.py \
    --results_dir ./foleybench_eval/generated/1 \
    --caption "A hydraulic car lift raises a car" \
    --modes off cosine signed_gram
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

# Prevent transformers from spawning tokenizer worker processes on Windows,
# which causes recursive re-execution and access violations.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

CLAP_MODEL = "laion/larger_clap_general"
SR_CLAP    = 48_000


def load_clap(device):
    from transformers import ClapModel, ClapProcessor
    proc  = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    return model, proc


@torch.no_grad()
def embed_text(model, proc, text, device):
    inp = proc(text=[text], return_tensors="pt", padding=True).to(device)
    et  = model.get_text_features(**inp)
    return F.normalize(et.squeeze(0), dim=0)


@torch.no_grad()
def embed_audio(model, proc, wav_path, device):
    waveform, sr = torchaudio.load(str(wav_path))
    if sr != SR_CLAP:
        waveform = torchaudio.functional.resample(waveform, sr, SR_CLAP)
    wav_np = waveform.mean(dim=0).numpy()
    inp = proc(audios=[wav_np], return_tensors="pt",
               sampling_rate=SR_CLAP, padding=True).to(device)
    ea  = model.get_audio_features(**inp)
    return F.normalize(ea.squeeze(0), dim=0)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--caption",     required=True)
    p.add_argument("--modes",       nargs="+", default=["off", "cosine", "signed_gram"])
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args    = parse_args()
    device  = torch.device(args.device)
    rd      = Path(args.results_dir)

    model, proc = load_clap(device)
    et = embed_text(model, proc, args.caption, device)

    for mode in args.modes:
        cond_dir = rd / mode
        wavs = sorted(cond_dir.glob("*.wav"))
        if not wavs:
            print(f"{mode} nan")
            continue
        sims = []
        for wav in wavs:
            try:
                ea  = embed_audio(model, proc, wav, device)
                sim = float((et * ea).sum().item())
                sims.append(sim)
            except Exception:
                pass
        mean = float(np.mean(sims)) if sims else float("nan")
        print(f"{mode} {mean:.6f}")


if __name__ == "__main__":
    # Guard required on Windows: prevents recursive re-execution when
    # transformers/multiprocessing spawns child processes.
    import multiprocessing
    multiprocessing.freeze_support()
    main()

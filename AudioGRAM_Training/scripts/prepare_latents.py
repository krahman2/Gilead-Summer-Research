# -*- coding: utf-8 -*-
"""
Optional: pre-extract MMAudio audio latents for faster training epochs.

Full-scale training should eventually use VGGSound latents via MMAudio/training/.
This script caches FoleyBench latents as a starting point.

Usage
-----
python AudioGRAM_Training/scripts/prepare_latents.py \\
    --data_root ./foleybench_test \\
    --out_dir ./AudioGRAM_Training/cache/latents
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

import torch
import torchaudio
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "MMAudio"))

from mmaudio.eval_utils import all_model_cfg
from mmaudio.model.utils.features_utils import FeaturesUtils
from AudioGRAM_Training.data.foleybench_dataset import FoleyBenchTrainDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./foleybench_test")
    p.add_argument("--out_dir", default="./AudioGRAM_Training/cache/latents")
    p.add_argument("--variant", default="large_44k_v2")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    cfg = all_model_cfg[args.variant]
    cfg.download_if_needed()

    os.chdir(_ROOT / "MMAudio")
    fu = FeaturesUtils(
        tod_vae_ckpt=str(cfg.vae_path),
        synchformer_ckpt=str(cfg.synchformer_ckpt),
        enable_conditions=True, mode=cfg.mode,
        bigvgan_vocoder_ckpt=str(cfg.bigvgan_16k_path) if cfg.bigvgan_16k_path else None,
        need_vae_encoder=True,
    ).to(device, dtype).eval()

    ds = FoleyBenchTrainDataset(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(len(ds))):
        s = ds[i]
        out_path = out_dir / f"{s['clip_id']}.pt"
        if out_path.exists():
            continue
        if s["wav"] is None:
            continue
        wav = s["wav"].unsqueeze(0).to(device, dtype)
        with torch.no_grad():
            dist = fu.encode_audio(wav)
            mean = dist.mean.cpu()
            std = dist.std.cpu()
        torch.save({"mean": mean, "std": std, "caption": s["caption"]}, out_path)

    print(f"Cached latents -> {out_dir}")


if __name__ == "__main__":
    main()

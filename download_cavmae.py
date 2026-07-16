# -*- coding: utf-8 -*-
"""Download CAV-MAE VGGSound checkpoint."""
import multiprocessing
multiprocessing.freeze_support()

import urllib.request
from pathlib import Path

# Save to both expected locations
ROOT = Path(__file__).resolve().parent
targets = [
    ROOT / "AudioGRAM_CAVMAE" / "cav-mae" / "pretrained_models" / "cavmae_vgg.pth",
    ROOT / "AudioGRAM_Flow_CAVMAE" / "cavmae_vgg.pth",
]

URL = "https://www.dropbox.com/s/f4wrbxv2unewss9/vgg_65.5.pth?dl=1"

for dst in targets:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"Already exists: {dst.name} ({dst.stat().st_size // 1024 // 1024} MB)")
        continue
    print(f"Downloading CAV-MAE VGGSound checkpoint (~300 MB)...")
    print(f"  -> {dst}")
    urllib.request.urlretrieve(URL, dst)
    print(f"Done. {dst.stat().st_size // 1024 // 1024} MB")

print("CAV-MAE checkpoint ready.")

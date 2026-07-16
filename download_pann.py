# -*- coding: utf-8 -*-
"""Download PANN Cnn14_16k checkpoint to the audioldm_eval cache path."""
import multiprocessing
multiprocessing.freeze_support()

import urllib.request
from pathlib import Path

# audioldm_eval looks here
cache = Path.home() / ".cache" / "audioldm_eval" / "ckpt"
cache.mkdir(parents=True, exist_ok=True)

ckpt = cache / "Cnn14_16k_mAP=0.438.pth"
if ckpt.exists():
    print(f"Already exists: {ckpt} ({ckpt.stat().st_size // 1024 // 1024} MB)")
else:
    url = "https://zenodo.org/record/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1"
    print(f"Downloading PANN CNN14 checkpoint (~200 MB)...")
    print(f"  -> {ckpt}")
    urllib.request.urlretrieve(url, ckpt)
    print(f"Done. {ckpt.stat().st_size // 1024 // 1024} MB")

print("PANN checkpoint ready.")

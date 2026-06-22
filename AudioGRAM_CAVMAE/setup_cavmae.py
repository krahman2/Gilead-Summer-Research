"""
AudioGRAM_CAVMAE — one-time setup script.

Run this ONCE before using AudioGRAM_CAVMAE:
    python AudioGRAM_CAVMAE/setup_cavmae.py

What it does:
  1. Clones YuanGongND/cav-mae into Diff-Foley/cav-mae/
  2. Downloads the VGGSound-fine-tuned checkpoint  (~400 MB)
     → Diff-Foley/inference/diff_foley_ckpt/cavmae_vgg.pth
"""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CAV_MAE_DIR = _REPO_ROOT / "Diff-Foley" / "cav-mae"
_CKPT_DIR    = _REPO_ROOT / "Diff-Foley" / "inference" / "diff_foley_ckpt"
_CKPT_PATH   = _CKPT_DIR / "cavmae_vgg.pth"

# VGGSound-fine-tuned CAV-MAE checkpoint (from the official cav-mae repo)
_CKPT_URL = "https://www.dropbox.com/s/q66s3mu526mj2x6/vgg_66.0.pth?dl=1"


def clone_cavmae():
    if _CAV_MAE_DIR.exists():
        print(f"[1/2] CAV-MAE source already exists: {_CAV_MAE_DIR}")
    else:
        print(f"[1/2] Cloning YuanGongND/cav-mae → {_CAV_MAE_DIR}")
        subprocess.run(
            ["git", "clone", "https://github.com/YuanGongND/cav-mae.git",
             str(_CAV_MAE_DIR)],
            check=True,
        )
        print("     Done.")


def download_checkpoint():
    _CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if _CKPT_PATH.exists():
        print(f"[2/2] Checkpoint already exists: {_CKPT_PATH}")
    else:
        print(f"[2/2] Downloading CAV-MAE VGGSound checkpoint (~400 MB)...")
        print(f"      URL  : {_CKPT_URL}")
        print(f"      Dest : {_CKPT_PATH}")

        def reporthook(count, block_size, total_size):
            if total_size > 0:
                pct = count * block_size * 100 / total_size
                sys.stdout.write(f"\r  {min(pct, 100):.1f}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(_CKPT_URL, str(_CKPT_PATH), reporthook)
        print("\n     Done.")


def verify():
    """Quick sanity check — can we import the model?"""
    src = str(_CAV_MAE_DIR / "src")
    sys.path.insert(0, src)
    try:
        from models import CAVMAE   # noqa: F401
        print("\n[verify] CAV-MAE import OK.")
    except ImportError as e:
        print(f"\n[verify] Import FAILED: {e}")
        print("  Check that Diff-Foley/cav-mae/src/models/ exists.")
        sys.exit(1)


if __name__ == "__main__":
    print("=" * 60)
    print(" AudioGRAM_CAVMAE — one-time setup")
    print("=" * 60)
    clone_cavmae()
    download_checkpoint()
    verify()
    print("\nSetup complete.  You can now run:")
    print("  python AudioGRAM_CAVMAE/run_ablation.py --video <path> ...")

"""Download Diff-Foley pretrained checkpoints from Hugging Face."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "SimianLuo/Diff-Foley"
CHECKPOINTS = [
    "cavp_epoch66.ckpt",
    "ldm_epoch240.ckpt",
    "double_guidance_classifier.ckpt",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dst = root / "inference" / "diff_foley_ckpt"
    dst.mkdir(parents=True, exist_ok=True)

    for name in CHECKPOINTS:
        out = dst / name
        if out.exists():
            print(f"skip (exists): {out}")
            continue
        print(f"downloading: {name}")
        cached = hf_hub_download(repo_id=REPO_ID, filename=f"diff_foley_ckpt/{name}")
        shutil.copy(cached, out)
        print(f"ok: {out}")

    print("done:", sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    main()

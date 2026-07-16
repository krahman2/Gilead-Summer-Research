# -*- coding: utf-8 -*-
"""
setup_baselines.py — clone external repos and download model weights.

Usage
-----
python research_baselines/setup_baselines.py --all
python research_baselines/setup_baselines.py --hunyuan --thinksound --controlfoley
python research_baselines/setup_baselines.py --cavmae-sync --clap
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

BASELINES = Path(__file__).resolve().parent
VENDOR = BASELINES / "vendor"
CKPT = BASELINES / "checkpoints"

REPOS = {
    "hunyuan": {
        "dir": VENDOR / "HunyuanVideo-Foley",
        "url": "https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley.git",
        "weights": {
            "hf_repo": "tencent/HunyuanVideo-Foley",
            "local": CKPT / "hunyuanvideo-foley",
        },
    },
    "thinksound": {
        "dir": VENDOR / "ThinkSound",
        "url": "https://github.com/FunAudioLLM/ThinkSound.git",
        "weights": {
            "hf_repo": "FunAudioLLM/ThinkSound",
            "local": CKPT / "thinksound",
        },
    },
    "controlfoley": {
        "dir": VENDOR / "controlfoley",
        "url": "https://github.com/xiaomi-research/controlfoley.git",
        "weights": {
            "hf_repo": "YJX-Xiaomi/ControlFoley",
            "local": CKPT / "controlfoley",
        },
    },
    "cavmae-sync": {
        "dir": VENDOR / "cav-mae-sync",
        "url": "https://github.com/edsonroteia/cav-mae-sync.git",
        "weights": None,
    },
}


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def clone_repo(name: str) -> None:
    info = REPOS[name]
    dest = info["dir"]
    if dest.exists():
        print(f"[skip] {name}: already cloned at {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--depth", "1", info["url"], str(dest)])


def download_hf(repo_id: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    marker = local_dir / ".download_complete"
    if marker.exists():
        print(f"[skip] weights already at {local_dir}")
        return
    try:
        _run([
            sys.executable, "-m", "huggingface_hub.cli", "download",
            repo_id, "--local-dir", str(local_dir),
        ])
    except subprocess.CalledProcessError:
        _run([
            "huggingface-cli", "download",
            repo_id, "--local-dir", str(local_dir),
        ])
    marker.touch()
    print(f"Downloaded {repo_id} -> {local_dir}")


def main():
    p = argparse.ArgumentParser(description="Setup research baseline vendors + weights")
    p.add_argument("--all", action="store_true")
    for name in REPOS:
        p.add_argument(f"--{name.replace('-', '_')}", action="store_true")
    p.add_argument("--clap", action="store_true",
                   help="Pre-cache laion/clap-htsat-fused via transformers")
    args = p.parse_args()

    selected = [n for n in REPOS if getattr(args, n.replace("-", "_"), False)]
    if args.all:
        selected = list(REPOS.keys())

    if not selected and not args.clap:
        p.print_help()
        return

    for name in selected:
        print(f"\n=== {name} ===")
        clone_repo(name)
        w = REPOS[name].get("weights")
        if w:
            download_hf(w["hf_repo"], w["local"])

    if args.clap or args.all:
        print("\n=== CLAP htsat-fused ===")
        try:
            from transformers import ClapModel, ClapProcessor
            ClapModel.from_pretrained("laion/clap-htsat-fused")
            ClapProcessor.from_pretrained("laion/clap-htsat-fused")
            print("Cached laion/clap-htsat-fused")
        except Exception as e:
            print(f"CLAP cache failed (run after pip install transformers): {e}")

    print("\nSetup done. See research_baselines/README.md for next steps.")


if __name__ == "__main__":
    main()

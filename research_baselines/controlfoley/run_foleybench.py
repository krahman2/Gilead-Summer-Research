# -*- coding: utf-8 -*-
"""
ControlFoley — FoleyBench batch runner (TV2A / TC-V2A modes).

Setup: python research_baselines/setup_baselines.py --controlfoley

Usage
-----
python research_baselines/controlfoley/run_foleybench.py --mode tv2a --max_videos 10
python research_baselines/controlfoley/run_foleybench.py --mode tc_v2a --max_videos 5
"""
from __future__ import annotations
import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.foleybench_io import iter_clips
from common.paths import CKPT, CONTROLFOLEY_DIR, OUTPUT, PY

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _find_infer_script() -> Path | None:
    for name in ("infer.py", "inference.py", "demo.py", "run_inference.py"):
        p = CONTROLFOLEY_DIR / name
        if p.exists():
            return p
    scripts = CONTROLFOLEY_DIR / "scripts"
    if scripts.is_dir():
        for name in ("infer.py", "inference.py"):
            p = scripts / name
            if p.exists():
                return p
    return None


def run_clip(
    video: Path,
    caption: str,
    out_wav: Path,
    weights: Path,
    mode: str,
) -> bool:
    infer = _find_infer_script()
    if infer is None:
        log.error(
            "ControlFoley not cloned. Run:\n"
            "  python research_baselines/setup_baselines.py --controlfoley"
        )
        return False

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY), str(infer),
        "--video", str(video),
        "--text", caption,
        "--output", str(out_wav),
        "--weights", str(weights),
        "--mode", mode,
    ]
    r = subprocess.run(cmd, cwd=str(CONTROLFOLEY_DIR), capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("ControlFoley failed %s:\n%s", video.name, r.stderr[-600:])
        return False
    return out_wav.exists() or bool(list(out_wav.parent.glob("*.wav")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="tv2a",
                   choices=["tv2a", "tc_v2a", "ac_v2a"],
                   help="TV2A=video+text, TC-V2A=text-controlled, AC-V2A=reference audio")
    p.add_argument("--max_videos", type=int, default=10)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--weights", default=str(CKPT / "controlfoley"))
    args = p.parse_args()

    out_root = Path(args.out_dir or OUTPUT / f"controlfoley_{args.mode}")
    weights = Path(args.weights)
    clips = iter_clips(args.max_videos)

    log.info("ControlFoley [%s] on %d clips", args.mode, len(clips))
    ok = 0
    for clip_id, video, caption in clips:
        out_wav = out_root / clip_id / "sample_0.wav"
        if out_wav.exists():
            ok += 1
            continue
        log.info("  %s", clip_id)
        if run_clip(video, caption, out_wav, weights, args.mode):
            ok += 1

    log.info("Done: %d/%d -> %s", ok, len(clips), out_root)


if __name__ == "__main__":
    main()

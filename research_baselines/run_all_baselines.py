# -*- coding: utf-8 -*-
"""
Unified FoleyBench runner for all research baselines + encoder upgrades.

Usage
-----
python research_baselines/run_all_baselines.py --models hunyuan thinksound controlfoley clap_htsat cavmae_sync cot_multimodal --max_videos 5
"""
from __future__ import annotations
import argparse
import logging
import subprocess
import sys
from pathlib import Path

_BASELINES = Path(__file__).resolve().parent
_ROOT = _BASELINES.parent
PY = _ROOT / "difffoley-env" / "Scripts" / "python.exe"

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

RUNNERS = {
    "hunyuan":       ["hunyuan_foley/run_foleybench.py"],
    "thinksound":    ["thinksound/run_foleybench.py"],
    "controlfoley":  ["controlfoley/run_foleybench.py"],
    "clap_htsat":    None,  # per-clip via upgraded_guidance
    "cavmae_sync":   None,
    "cot_multimodal": None,
}


def _run_script(rel: str, extra: list[str]) -> bool:
    script = _BASELINES / rel
    cmd = [str(PY), str(script), *extra]
    log.info(">> %s", " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(_ROOT))
    return r.returncode == 0


def run_cot_multimodal(max_videos: int, steps: int) -> None:
    """Enriched CoT captions + our multimodal flow model."""
    sys.path.insert(0, str(_BASELINES))
    from common.foleybench_io import iter_clips
    from thinksound.cot_captions import enrich_caption

    clips = iter_clips(max_videos)
    out = _BASELINES / "outputs" / "cot_multimodal"
    for clip_id, video, caption in clips:
        enriched = enrich_caption(caption, str(video))
        clip_out = out / clip_id
        cmd = [
            str(PY), str(_ROOT / "run_foleybench_clip.py"),
            "--video", str(video),
            "--caption", enriched,
            "--model", "multimodal",
            "--out_dir", str(clip_out),
            "--steps", str(steps),
        ]
        log.info("CoT multimodal %s", clip_id)
        subprocess.run(cmd, cwd=str(_ROOT), check=True)


def run_per_clip_upgrade(model: str, max_videos: int, steps: int) -> None:
    sys.path.insert(0, str(_BASELINES))
    from common.foleybench_io import iter_clips

    clips = iter_clips(max_videos)
    neg = str(_ROOT / "Diff-Foley" / "inference" / "demo_videos" / "drum.mp4")

    for clip_id, video, caption in clips:
        if model == "clap_htsat":
            script = _BASELINES / "upgraded_guidance" / "run_clap_htsat.py"
            cmd = [str(PY), str(script), "--video", str(video),
                   "--text_prompt", caption, "--modes", "multimodal",
                   "--steps", str(steps),
                   "--out_dir", str(_BASELINES / "outputs" / "clap_htsat" / clip_id)]
        else:
            script = _BASELINES / "upgraded_guidance" / "run_cavmae_sync.py"
            cmd = [str(PY), str(script), "--video", str(video),
                   "--neg_video", neg, "--modes", "contrastive",
                   "--steps", str(min(steps, 10)),
                   "--out_dir", str(_BASELINES / "outputs" / "cavmae_sync" / clip_id)]
        subprocess.run(cmd, cwd=str(_ROOT), check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True,
                   choices=list(RUNNERS.keys()))
    p.add_argument("--max_videos", type=int, default=5)
    p.add_argument("--steps", type=int, default=25)
    args = p.parse_args()

    extra = ["--max_videos", str(args.max_videos)]
    for model in args.models:
        log.info("=== %s ===", model)
        if model == "cot_multimodal":
            run_cot_multimodal(args.max_videos, args.steps)
        elif model in ("clap_htsat", "cavmae_sync"):
            run_per_clip_upgrade(model, args.max_videos, args.steps)
        else:
            rel = RUNNERS[model][0]
            _run_script(rel, extra)

    log.info("All outputs under research_baselines/outputs/")


if __name__ == "__main__":
    main()

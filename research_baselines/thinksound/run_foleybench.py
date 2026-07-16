# -*- coding: utf-8 -*-
"""
ThinkSound — FoleyBench batch runner + CoT caption helper.

Full pipeline: vendor/ThinkSound after setup_baselines.py --thinksound
Lightweight:   cot_captions.py enriches captions for our AudioGRAM flow model

Usage
-----
# Full ThinkSound inference
python research_baselines/thinksound/run_foleybench.py --max_videos 5

# CoT captions only (no ThinkSound weights)
python research_baselines/thinksound/cot_captions.py \\
    --video foleybench_test/videos/5.mp4 \\
    --caption "Cars drift on a racetrack"
"""
from __future__ import annotations
import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.foleybench_io import iter_clips
from common.paths import CKPT, OUTPUT, PY, THINKSOUND_DIR

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def run_thinksound_clip(video: Path, caption: str, out_dir: Path, ckpt: Path) -> bool:
    """Invoke ThinkSound demo script if present."""
    demo_candidates = [
        THINKSOUND_DIR / "demo.py",
        THINKSOUND_DIR / "inference.py",
        THINKSOUND_DIR / "scripts" / "infer.py",
    ]
    demo = next((d for d in demo_candidates if d.exists()), None)
    if demo is None:
        log.error(
            "ThinkSound not set up. Run:\n"
            "  python research_baselines/setup_baselines.py --thinksound\n"
            "Then check vendor/ThinkSound README for exact infer command."
        )
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), str(demo), "--video", str(video), "--prompt", caption,
           "--output_dir", str(out_dir), "--ckpt", str(ckpt)]
    r = subprocess.run(cmd, cwd=str(THINKSOUND_DIR), capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("ThinkSound failed on %s:\n%s", video.name, r.stderr[-600:])
        return False
    return bool(list(out_dir.glob("*.wav")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_videos", type=int, default=5)
    p.add_argument("--out_dir", default=str(OUTPUT / "thinksound"))
    p.add_argument("--ckpt", default=str(CKPT / "thinksound"))
    args = p.parse_args()

    out_root = Path(args.out_dir)
    ckpt = Path(args.ckpt)
    clips = iter_clips(args.max_videos)

    log.info("ThinkSound on %d clips", len(clips))
    ok = 0
    for clip_id, video, caption in clips:
        clip_out = out_root / clip_id
        if (clip_out / "sample_0.wav").exists():
            ok += 1
            continue
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from cot_captions import enrich_caption
        cot_caption = enrich_caption(caption, video_path=str(video))
        log.info("  %s CoT: %s", clip_id, cot_caption[:80])
        if run_thinksound_clip(video, cot_caption, clip_out, ckpt):
            wavs = sorted(clip_out.glob("*.wav"))
            if wavs:
                wavs[0].replace(clip_out / "sample_0.wav")
            ok += 1

    log.info("Done: %d/%d -> %s", ok, len(clips), out_root)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
HunyuanVideo-Foley — FoleyBench batch runner.

Wraps tencent/HunyuanVideo-Foley inference after setup_baselines.py --hunyuan.

Usage
-----
python research_baselines/hunyuan_foley/run_foleybench.py --max_videos 10
"""
from __future__ import annotations
import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.foleybench_io import iter_clips
from common.paths import CKPT, HUNYUAN_DIR, OUTPUT, PY

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _find_model_path() -> Path:
    candidates = [
        CKPT / "hunyuanvideo-foley",
        HUNYUAN_DIR / "pretrained_models",
        HUNYUAN_DIR,
    ]
    for c in candidates:
        if (c / "hunyuanvideo_foley_xl.pth").exists():
            return c
        if (c / "hunyuanvideo_foley.pth").exists():
            return c
        if list(c.glob("*.pth")):
            return c
    return CKPT / "hunyuanvideo-foley"


def run_single(video: Path, prompt: str, out_wav: Path, model_path: Path) -> bool:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    infer = HUNYUAN_DIR / "infer.py"
    if not infer.exists():
        log.error("HunyuanVideo-Foley not cloned. Run: python research_baselines/setup_baselines.py --hunyuan")
        return False

    config = HUNYUAN_DIR / "configs" / "hunyuanvideo-foley-xxl.yaml"
    if not config.exists():
        config = next(HUNYUAN_DIR.glob("configs/*.yaml"), None)

    cmd = [
        str(PY), str(infer),
        "--model_path", str(model_path),
        "--single_video", str(video),
        "--single_prompt", prompt,
        "--output_dir", str(out_wav.parent),
    ]
    if config:
        cmd += ["--config_path", str(config)]

    r = subprocess.run(cmd, cwd=str(HUNYUAN_DIR), capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("Failed %s:\n%s", video.name, r.stderr[-800:])
        return False

    # Hunyuan writes to output_dir; rename to our convention if needed
    generated = sorted(out_wav.parent.glob("*.wav"))
    if generated and generated[-1] != out_wav:
        generated[-1].replace(out_wav)
    return out_wav.exists() or bool(generated)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_videos", type=int, default=10)
    p.add_argument("--out_dir", default=str(OUTPUT / "hunyuan_foley"))
    p.add_argument("--model_path", default=None)
    args = p.parse_args()

    model_path = Path(args.model_path) if args.model_path else _find_model_path()
    out_root = Path(args.out_dir)
    clips = iter_clips(args.max_videos)

    log.info("HunyuanVideo-Foley on %d clips | model=%s", len(clips), model_path)
    ok = 0
    for clip_id, video, caption in clips:
        out_wav = out_root / clip_id / "sample_0.wav"
        if out_wav.exists():
            log.info("  skip %s (exists)", clip_id)
            ok += 1
            continue
        log.info("  %s: %s", clip_id, caption[:60])
        if run_single(video, caption, out_wav, model_path):
            ok += 1

    log.info("Done: %d/%d -> %s", ok, len(clips), out_root)


if __name__ == "__main__":
    main()

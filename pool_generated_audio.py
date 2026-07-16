# -*- coding: utf-8 -*-
"""
pool_generated_audio.py
Pool foleybench_eval/generated/<clip_id>/<mode>/*.wav
into flat directories for av-benchmark evaluation.

Output structure:
  av_eval/
    gt/          <- ground-truth WAVs (symlinked/copied from foleybench_test/audio/)
    pred_off/    <- all 'off' condition WAVs (one per clip, random sample)
    pred_cosine/
    pred_signed_gram/

av-benchmark expects flat dirs with matching filenames for CLAP/IB/DeSync,
and any filenames for FAD/IS/KLD.
We use <clip_id>.wav naming so gt and pred match.
"""

import argparse
import random
import shutil
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gen_root",      default="./foleybench_eval/generated")
    p.add_argument("--gt_audio",      default="./foleybench_test/audio")
    p.add_argument("--out_dir",       default="./av_eval")
    p.add_argument("--modes",         nargs="+",
                   default=["off", "cosine", "signed_gram"])
    p.add_argument("--sample_idx",    type=int, default=0,
                   help="Which sample to use per clip (0=sample_0, 1=sample_1 ...)")
    return p.parse_args()


def main():
    args    = parse_args()
    gen_root = Path(args.gen_root)
    gt_dir   = Path(args.gt_audio)
    out_dir  = Path(args.out_dir)

    # Set up output dirs
    gt_out = out_dir / "gt"
    gt_out.mkdir(parents=True, exist_ok=True)

    pred_dirs = {}
    for mode in args.modes:
        d = out_dir / f"pred_{mode}"
        d.mkdir(parents=True, exist_ok=True)
        pred_dirs[mode] = d

    # Walk clip dirs
    clip_dirs = sorted([d for d in gen_root.iterdir()
                        if d.is_dir() and not d.name.startswith("_")])
    print(f"Found {len(clip_dirs)} clip dirs")

    copied = 0
    for clip_dir in clip_dirs:
        clip_id = clip_dir.name

        # Copy ground-truth WAV
        gt_src = gt_dir / f"{clip_id}.wav"
        if gt_src.exists():
            shutil.copy2(gt_src, gt_out / f"{clip_id}.wav")
        else:
            print(f"  [WARN] GT not found: {gt_src}")

        # Copy one predicted WAV per mode
        ok = True
        for mode in args.modes:
            cond_dir = clip_dir / mode
            wavs = sorted(cond_dir.glob("*.wav"))
            if not wavs:
                ok = False
                continue
            idx   = min(args.sample_idx, len(wavs) - 1)
            src   = wavs[idx]
            dst   = pred_dirs[mode] / f"{clip_id}.wav"
            shutil.copy2(src, dst)

        if ok:
            copied += 1

    print(f"Pooled {copied} clips.")
    print(f"Output dirs:")
    print(f"  GT:  {gt_out}  ({len(list(gt_out.glob('*.wav')))} files)")
    for mode in args.modes:
        n = len(list(pred_dirs[mode].glob("*.wav")))
        print(f"  pred_{mode}:  {pred_dirs[mode]}  ({n} files)")
    print()
    print("Next: run av-benchmark evaluation, e.g.:")
    for mode in args.modes:
        print(f"  python av-benchmark/evaluate.py "
              f"--gt_audio {gt_out} "
              f"--pred_audio {pred_dirs[mode]} "
              f"--audio_length 8 --skip_video_related --skip_clap")


if __name__ == "__main__":
    main()

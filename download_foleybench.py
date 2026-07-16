# -*- coding: utf-8 -*-
"""
download_foleybench.py - Download a subset of FoleyBench for V2A evaluation.

FoleyBench (arXiv 2511.13219) is the current standard V2A benchmark.
5,000 (video, ground-truth audio, text caption) triplets on HuggingFace.
No YouTube dependency - direct parquet download.

Usage
-----
python download_foleybench.py --n 200 --out_dir ./foleybench_test

Outputs
-------
foleybench_test/
  videos/  *.mp4
  audio/   *.wav  (ground-truth audio for each video)
  captions.csv
"""

from __future__ import annotations
import argparse
import base64
import csv
import sys
from pathlib import Path

import torch
import torchaudio


def parse_args():
    p = argparse.ArgumentParser(description="Download FoleyBench subset")
    p.add_argument("--n",       type=int, default=200,
                   help="Number of clips to extract")
    p.add_argument("--out_dir", default="./foleybench_test")
    p.add_argument("--shard",   type=int, default=0,
                   help="Which parquet shard to use (0-9, each ~500 clips)")
    p.add_argument("--token",   default=None,
                   help="HuggingFace access token (hf_...). "
                        "Alternative: run  huggingface-cli login  beforehand.")
    return p.parse_args()


def extract_bytes(field):
    """Normalize a dataset field to raw bytes."""
    if field is None:
        return b""
    if isinstance(field, bytes):
        return field
    if isinstance(field, str):
        return base64.b64decode(field)
    if isinstance(field, dict):
        return field.get("bytes", b"") or b""
    if hasattr(field, "read"):
        return field.read()
    return b""


def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    vid_dir = out_dir / "videos"
    aud_dir = out_dir / "audio"
    vid_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    print("Loading FoleyBench from HuggingFace (first run downloads ~1-3 GB, then cached)...")

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: datasets not installed. Run: pip install datasets")
        sys.exit(1)

    # Optionally log in with token
    if args.token:
        try:
            from huggingface_hub import login
            login(token=args.token, add_to_git_credential=False)
            print("  HuggingFace login OK.")
        except Exception as e:
            print(f"  WARNING: login failed: {e}")

    hf_kwargs = dict(token=args.token) if args.token else {}

    # Load one shard via streaming to avoid full 20 GB download
    start = args.shard * 500
    end   = start + 500
    split_str = f"train[{start}:{end}]"
    print(f"Downloading shard {args.shard} ({split_str}) ...")

    try:
        ds = load_dataset(
            "FoleyBench/foleybench",
            split=split_str,
            **hf_kwargs,
        )
    except Exception as e:
        print(f"Shard download failed: {e}")
        if "gated" in str(e).lower() or "authenticated" in str(e).lower():
            print()
            print("=" * 65)
            print("FoleyBench is a GATED dataset.  To get access:")
            print("  1. Go to  https://huggingface.co/datasets/FoleyBench/foleybench")
            print("  2. Click  'Access repository'  and accept the terms.")
            print("  3. Get your token from  https://huggingface.co/settings/tokens")
            print("  4. Re-run:  python download_foleybench.py --token hf_YOUR_TOKEN")
            print("     OR first run:  huggingface-cli login")
            print("=" * 65)
            sys.exit(1)
        print("Falling back to streaming first 500 rows ...")
        try:
            ds = load_dataset(
                "FoleyBench/foleybench",
                split="train",
                streaming=True,
                **hf_kwargs,
            )
        except Exception as e2:
            print(f"ERROR: {e2}")
            sys.exit(1)

    total    = args.n
    captions = []
    saved    = 0

    for i, sample in enumerate(ds):
        if saved >= total:
            break

        # FoleyBench uses integer 'key' as clip ID, 'video_data' as base64 MP4
        raw_key = sample.get("key", sample.get("id", sample.get("file_name", i)))
        clip_id = str(raw_key).replace("/", "_").replace("\\", "_")
        caption = str(sample.get("caption",
                      sample.get("text_caption",
                      sample.get("audio_caption", ""))))

        vid_path = vid_dir / f"{clip_id}.mp4"
        aud_path = aud_dir / f"{clip_id}.wav"

        # --- Video: FoleyBench stores MP4 as base64 string in 'video_data' ---
        vid_bytes = b""

        # Try 'video_data' (FoleyBench native)
        vd = sample.get("video_data", None)
        if isinstance(vd, str) and vd:
            try:
                vid_bytes = base64.b64decode(vd)
            except Exception:
                pass

        # Fallback: try 'video' field with our generic extractor
        if not vid_bytes:
            vid_bytes = extract_bytes(sample.get("video", None))

        if not vid_bytes:
            print(f"  [{i+1}] SKIP {clip_id} (no video bytes)")
            continue
        vid_path.write_bytes(vid_bytes)

        # --- Audio: extract from video using torchaudio ---
        if not aud_path.exists():
            try:
                waveform, sr = torchaudio.load(str(vid_path))
                torchaudio.save(str(aud_path), waveform, sr)
            except Exception as e:
                # torchaudio can't always decode MP4 on Windows; skip audio silently
                pass

        # Fallback: explicit 'audio' field
        if not aud_path.exists():
            aud_field = sample.get("audio", None)
            if aud_field is not None:
                aud_bytes = extract_bytes(aud_field)
                if aud_bytes:
                    aud_path.write_bytes(aud_bytes)
                elif isinstance(aud_field, dict) and "array" in aud_field:
                    import numpy as np
                    arr = np.array(aud_field["array"], dtype="float32")
                    sr_f = int(aud_field.get("sampling_rate", 22050))
                    torchaudio.save(str(aud_path),
                                    torch.tensor(arr).unsqueeze(0), sr_f)

        captions.append({
            "id":      clip_id,
            "caption": caption,
            "video":   str(vid_path),
            "audio":   str(aud_path) if aud_path.exists() else "",
        })
        saved += 1
        print(f"  [{saved:3d}/{total}] {clip_id[:40]:<40} {caption[:50]}")

    # Save captions CSV
    cap_path = out_dir / "captions.csv"
    with open(cap_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "caption", "video", "audio"])
        w.writeheader()
        w.writerows(captions)

    print(f"\nDone. Saved {saved} clips.")
    print(f"  Videos   : {vid_dir}  ({saved} .mp4)")
    aud_count = sum(1 for r in captions if r["audio"])
    print(f"  Audio    : {aud_dir}  ({aud_count} .wav)")
    print(f"  Captions : {cap_path}")
    print()
    print("Next steps:")
    print("  Run generation:  python AudioGRAM_Flow/run_ablation.py --video <mp4>")
    print("  Score:           python run_full_eval.py --video_dir foleybench_test/videos")
    print("  FAD vs real:     python AudioGRAM_Flow/eval_fad.py --real_dir foleybench_test/audio")


if __name__ == "__main__":
    main()

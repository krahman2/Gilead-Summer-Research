"""
download_vggsound_test.py — Download a random subset of VGGSound test clips.

VGGSound test set: ~15k clips from YouTube (10-second each, 309 classes).

This script:
  1. Downloads the VGGSound annotations CSV from GitHub
  2. Samples N clips from the test split (stratified by class if possible)
  3. Downloads each 10-second clip using yt-dlp
  4. Saves as MP4 → converted to WAV (16kHz mono) for FAD evaluation

Usage
-----
python download_vggsound_test.py --n 200 --out_dir ./vggsound_test
python download_vggsound_test.py --n 500 --out_dir ./vggsound_test --categories "gunshot,car,drum"

Requirements
------------
pip install yt-dlp
ffmpeg must be in PATH
"""

from __future__ import annotations
import argparse
import csv
import io
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

VGGSOUND_CSV_URL = (
    "https://raw.githubusercontent.com/hche11/VGGSound/master/data/vggsound.csv"
)
# Fallback: direct dataset release URL
VGGSOUND_CSV_FALLBACK = (
    "https://github.com/hche11/VGGSound/raw/master/data/vggsound.csv"
)

COLS = ["youtube_id", "start_seconds", "label", "split"]


def download_annotations(url: str) -> list[dict]:
    """Try yt-dlp first (bypasses network issues), then urllib, then fallback URL."""
    import subprocess, tempfile

    # Prefer yt-dlp to download the raw CSV (avoids urllib timeouts)
    print(f"Downloading VGGSound annotations ...")
    for try_url in [url, VGGSOUND_CSV_FALLBACK]:
        # Try yt-dlp as a generic downloader (fast, handles redirects)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            result = subprocess.run(
                ["yt-dlp", "--no-check-certificate", "-o", tmp_path, try_url],
                timeout=60, capture_output=True, text=True
            )
            if result.returncode == 0 and Path(tmp_path).stat().st_size > 10_000:
                content = Path(tmp_path).read_text(encoding="utf-8")
                rows = list(csv.DictReader(io.StringIO(content), fieldnames=COLS))
                print(f"  Total annotations: {len(rows)}")
                return rows
        except Exception:
            pass
        # Fallback: urllib with shorter timeout
        try:
            response = urlopen(try_url, timeout=20)
            content  = response.read().decode("utf-8")
            rows     = list(csv.DictReader(io.StringIO(content), fieldnames=COLS))
            print(f"  Total annotations: {len(rows)}")
            return rows
        except Exception as e:
            print(f"  URL failed ({try_url}): {e}", file=sys.stderr)

    print("ERROR: Could not download VGGSound annotations.", file=sys.stderr)
    print("Manual option: download from https://github.com/hche11/VGGSound/raw/master/data/vggsound.csv", file=sys.stderr)
    print("               and save to vggsound_test/vggsound_annotations.json", file=sys.stderr)
    sys.exit(1)


def download_clip(youtube_id: str,
                  start_sec: float,
                  duration: float,
                  out_path: Path,
                  retries: int = 2) -> bool:
    """Download a 10-second clip using yt-dlp + ffmpeg."""
    url = f"https://www.youtube.com/watch?v={youtube_id}"
    tmp_mp4 = out_path.with_suffix(".tmp.mp4")

    for attempt in range(retries + 1):
        try:
            # yt-dlp: download best video+audio, merge
            cmd_dl = [
                "yt-dlp",
                "-f", "bestvideo[height<=360]+bestaudio/best[height<=360]",
                "--merge-output-format", "mp4",
                "--download-sections", f"*{start_sec}-{start_sec + duration}",
                "--no-warnings", "--quiet",
                "-o", str(tmp_mp4),
                url,
            ]
            result = subprocess.run(cmd_dl, timeout=120,
                                    capture_output=True, text=True)
            if result.returncode != 0 or not tmp_mp4.exists():
                if attempt < retries:
                    time.sleep(2)
                    continue
                return False

            # Convert to WAV 16kHz mono via ffmpeg
            cmd_conv = [
                "ffmpeg", "-hide_banner", "-loglevel", "panic",
                "-y", "-i", str(tmp_mp4),
                "-ac", "1", "-ar", "16000",
                str(out_path),
            ]
            subprocess.run(cmd_conv, timeout=30, check=True)
            tmp_mp4.unlink(missing_ok=True)
            return True

        except Exception as e:
            if attempt < retries:
                time.sleep(2)
            else:
                return False

    return False


def parse_args():
    p = argparse.ArgumentParser(description="Download VGGSound test clips")
    p.add_argument("--n",          type=int,   default=200,
                   help="Number of clips to download")
    p.add_argument("--out_dir",    default="./vggsound_test")
    p.add_argument("--split",      default="test",
                   help="VGGSound split: test | train")
    p.add_argument("--categories", default=None,
                   help="Comma-separated category filter (e.g. 'gunshot,car')")
    p.add_argument("--duration",   type=float, default=8.0,
                   help="Clip duration in seconds (default 8, matching our model)")
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--skip_existing", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download or load cached annotations
    ann_cache = out_dir / "vggsound_annotations.json"
    if ann_cache.exists():
        print(f"Loading cached annotations from {ann_cache}")
        rows = json.loads(ann_cache.read_text())
    else:
        rows = download_annotations(VGGSOUND_CSV_URL)
        ann_cache.write_text(json.dumps(rows, indent=2))

    # Filter to requested split
    rows = [r for r in rows if r["split"] == args.split]
    print(f"  {args.split} split: {len(rows)} clips")

    # Optional category filter
    if args.categories:
        cats = [c.strip().lower() for c in args.categories.split(",")]
        rows = [r for r in rows if any(c in r["label"].lower() for c in cats)]
        print(f"  After category filter ({args.categories}): {len(rows)} clips")

    if len(rows) < args.n:
        print(f"WARNING: only {len(rows)} clips available, requested {args.n}")
        args.n = len(rows)

    # Sample
    sampled = random.sample(rows, args.n)

    # Save manifest
    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(sampled)
    print(f"Manifest saved: {manifest_path}")

    # Download
    print(f"\nDownloading {args.n} clips to {out_dir} ...")
    success = 0
    skipped = 0
    failed  = 0

    for i, row in enumerate(sampled):
        ytid    = row["youtube_id"]
        start   = float(row["start_seconds"])
        label   = row["label"].replace(" ", "_").replace("/", "_")
        out_wav = out_dir / f"{ytid}_{int(start):05d}_{label}.wav"

        prefix = f"[{i+1:3d}/{args.n}] {ytid} t={start:.0f}s  {label[:30]:<30}"

        if args.skip_existing and out_wav.exists():
            print(f"{prefix}  SKIP (exists)")
            skipped += 1
            continue

        ok = download_clip(ytid, start, args.duration, out_wav)
        if ok:
            print(f"{prefix}  OK")
            success += 1
        else:
            print(f"{prefix}  FAIL")
            failed += 1

        # Be polite to YouTube
        time.sleep(0.5)

    print(f"\n--- Done ---")
    print(f"  Downloaded : {success}")
    print(f"  Skipped    : {skipped}")
    print(f"  Failed     : {failed}")
    print(f"  Output dir : {out_dir}")
    print(f"\nNext: run AudioGRAM_Flow on these clips:")
    print(f"  python AudioGRAM_Flow/run_ablation.py --video <clip.mp4> ...")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -e

export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYTHONPATH="/mnt/c/Users/921546090/Desktop/Gilead Summer Research/Diff-Foley"

cd "/mnt/c/Users/921546090/Desktop/Gilead Summer Research/Diff-Foley/inference"

for VIDEO in gun drum car; do
    echo "========== Running: $VIDEO =========="
    VIDEO_PATH="./demo_videos/${VIDEO}.mp4" \
    SAVE_PATH="./generate_samples/${VIDEO}" \
    SAMPLE_NUM=4 \
    python run_gen.py
    echo "========== Done: $VIDEO =========="
done

echo "All done!"

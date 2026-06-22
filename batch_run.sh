#!/usr/bin/env bash
# batch_run.sh — run Diff-Foley + AudioGRAM on every .mp4 in demo_videos/
#                then score each video with both CAVP and CLAP metrics.
#
# Usage (from repo root):
#   conda activate difffoley
#   bash batch_run.sh [MODES] [SAMPLES] [STEPS]
#
# Examples:
#   bash batch_run.sh                            # defaults: modes=off cfg double cosine signed_gram, samples=2, steps=50
#   bash batch_run.sh "cosine signed_gram" 4 50  # custom modes, 4 samples, 50 steps
#
# Output:
#   Diff-Foley/inference/ablation_results/<video_name>/
#     diff_foley_original_s0.wav   (run_gen.py)
#     off_s0.wav, cfg_s0.wav ...   (run_ablation.py)
#   Diff-Foley/inference/ablation_results/<video_name>_cavp_score.txt
#   Diff-Foley/inference/ablation_results/<video_name>_clap_score.txt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_DIR="$SCRIPT_DIR/Diff-Foley/inference"
AUDIO_GRAM="$SCRIPT_DIR/AudioGRAM"

MODES="${1:-off cfg double cosine signed_gram}"
SAMPLES="${2:-2}"
STEPS="${3:-50}"

echo "======================================================"
echo " AudioGRAM batch run"
echo "  Modes   : $MODES"
echo "  Samples : $SAMPLES"
echo "  Steps   : $STEPS"
echo "======================================================"

cd "$INFER_DIR"

VIDEO_DIR="$INFER_DIR/demo_videos"
RESULTS_DIR="$INFER_DIR/ablation_results"
mkdir -p "$RESULTS_DIR"

for VIDEO in "$VIDEO_DIR"/*.mp4; do
    NAME=$(basename "$VIDEO" .mp4)
    echo ""
    echo "──────────────────────────────────────────"
    echo " Processing: $NAME"
    echo "──────────────────────────────────────────"

    mkdir -p "$RESULTS_DIR/$NAME"

    # ── 1. Diff-Foley original (DPM-Solver, paper baseline) ──────────────────
    ORIG_WAV="$RESULTS_DIR/$NAME/diff_foley_original_s0.wav"
    if [ ! -f "$ORIG_WAV" ]; then
        echo "[1/3] Running Diff-Foley original..."
        python run_gen.py \
            --video_path "$VIDEO" \
            --save_path  "$ORIG_WAV"
    else
        echo "[1/3] Diff-Foley original already exists, skipping."
    fi

    # ── 2. AudioGRAM ablation (DDIM + CAVP) ──────────────────────────────────
    echo "[2/3] Running AudioGRAM ablation (modes: $MODES)..."
    python "$AUDIO_GRAM/run_ablation.py" \
        --video   "$VIDEO" \
        --modes   $MODES \
        --samples "$SAMPLES" \
        --steps   "$STEPS" \
        --out_dir "$RESULTS_DIR"

    # ── 3. Score ──────────────────────────────────────────────────────────────
    echo "[3/3] Scoring with CAVP cosine similarity..."
    python "$AUDIO_GRAM/eval_cavp_cosine.py" \
        --video       "$VIDEO" \
        --results_dir "$RESULTS_DIR/$NAME" \
        --cavp_config ./config/Stage1_CAVP.yaml \
        --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt \
        | tee "$RESULTS_DIR/${NAME}_cavp_score.txt"

done

echo ""
echo "======================================================"
echo " All done. Results in: $RESULTS_DIR"
echo "======================================================"
echo ""
echo "To score with CLAP (unbiased, independent metric), run for each video:"
echo "  python AudioGRAM/eval_clap_score.py \\"
echo "      --results_dir Diff-Foley/inference/ablation_results/<NAME> \\"
echo "      --text_prompt 'describe the sound in the video'"

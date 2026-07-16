# run_vggsound_eval.ps1 — Run AudioGRAM_Flow on VGGSound test clips + score.
# Run AFTER download_vggsound_test.py has finished downloading clips.
#
# Usage:  .\run_vggsound_eval.ps1

$PY    = "C:\Users\921546090\Desktop\Gilead Summer Research\difffoley-env\Scripts\python.exe"
$ROOT  = "C:\Users\921546090\Desktop\Gilead Summer Research"
$INFER = "$ROOT\Diff-Foley\inference"
$env:PYTHONPATH = "$ROOT;$ROOT\Diff-Foley;$ROOT\Diff-Foley\inference;$ROOT\MMAudio"

$VIDEO_DIR = "$ROOT\vggsound_test"
$OUT_DIR   = "$ROOT\vggsound_eval_output"
$BEST_ETA  = "0.1"   # update this with best eta from sweep_cavp_results.csv

# ── 1. Generate audio for all VGGSound clips ──────────────────────────────
Write-Host "Generating audio for VGGSound test clips..." -ForegroundColor Cyan
Set-Location $INFER
& $PY "$ROOT\run_full_eval.py" `
    --video_dir    $VIDEO_DIR `
    --out_dir      $OUT_DIR `
    --modes        off cosine signed_gram `
    --samples      3 `
    --steps        25 `
    --gram_eta     $BEST_ETA `
    --max_videos   200 `
    --cavp_config  "$INFER\config\Stage1_CAVP.yaml" `
    --cavp_ckpt    "$INFER\diff_foley_ckpt\cavp_epoch66.ckpt"

# ── 2. CLAP-FAD on VGGSound ────────────────────────────────────────────────
Write-Host "`nComputing CLAP-FAD (reference = real VGGSound WAVs)..." -ForegroundColor Cyan
# The real VGGSound WAVs are in vggsound_test/*.wav
# The generated ones are in vggsound_eval_output/generated/<stem>/<cond>/

$GEN_BASE = "$OUT_DIR\generated"
if (Test-Path $GEN_BASE) {
    foreach ($VIDEO_STEM in (Get-ChildItem $GEN_BASE -Directory | Select-Object -First 5 -ExpandProperty Name)) {
        $GEN_DIR = "$GEN_BASE\$VIDEO_STEM"
        $REAL_WAV = "$VIDEO_DIR\*${VIDEO_STEM}*.wav"
        Write-Host "  Scoring: $VIDEO_STEM"
        & $PY "$ROOT\AudioGRAM_Flow\eval_fad.py" `
            --real_dir    $VIDEO_DIR `
            --results_dir $GEN_DIR `
            --out_csv     "$OUT_DIR\fad_${VIDEO_STEM}.csv"
    }
}

Write-Host "`nVGGSound evaluation complete!" -ForegroundColor Green
Write-Host "Summary CSV: $OUT_DIR\summary.csv"

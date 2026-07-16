# run_after_sweep.ps1 — Score all sweep results with CAVP + CLAP after generation.
# Run this from the repo root after the sweep finishes.
#
# Usage:  .\run_after_sweep.ps1

$PY   = "C:\Users\921546090\Desktop\Gilead Summer Research\difffoley-env\Scripts\python.exe"
$ROOT = "C:\Users\921546090\Desktop\Gilead Summer Research"
$INFER = "$ROOT\Diff-Foley\inference"
$env:PYTHONPATH = "$ROOT;$ROOT\Diff-Foley;$ROOT\Diff-Foley\inference;$ROOT\MMAudio"

# ── 1. CAVP cosine scoring on all sweep results ────────────────────────────
Write-Host "`n=== CAVP Scoring ===" -ForegroundColor Cyan
Set-Location $INFER
& $PY "$ROOT\AudioGRAM_Flow\score_sweep.py" `
    --sweep_root "$ROOT\ablation_results_flow_sweep" `
    --video_dir  "$INFER\demo_videos" `
    --cavp_config "$INFER\config\Stage1_CAVP.yaml" `
    --cavp_ckpt   "$INFER\diff_foley_ckpt\cavp_epoch66.ckpt" `
    --out_csv     "$ROOT\sweep_cavp_results.csv"

# ── 2. CLAP scoring on all sweep results ──────────────────────────────────
Write-Host "`n=== CLAP Scoring ===" -ForegroundColor Cyan
& $PY "$ROOT\AudioGRAM_Flow\eval_clap_flow.py" `
    --results_root "$ROOT\ablation_results_flow_sweep" `
    --text_prompts `
        "gun=sound of a gunshot being fired" `
        "car=sound of a car engine revving or accelerating" `
        "drum=sound of drums being played" `
    --out_csv "$ROOT\sweep_clap_results.csv"

# ── 3. CLAP-FAD on gun (real = difffoley baseline, gen = sweep) ────────────
Write-Host "`n=== CLAP-FAD (gun) ===" -ForegroundColor Cyan
# Reference: MMAudio unguided baseline for gun
$REF_DIR = "$ROOT\ablation_results_flow_sweep\eta_0.1\gun\off"
if (Test-Path $REF_DIR) {
    foreach ($ETA in @("0.1","0.2","0.5")) {
        $GEN_DIR = "$ROOT\ablation_results_flow_sweep\eta_$ETA\gun"
        Write-Host "  eta=$ETA vs off baseline"
        & $PY "$ROOT\AudioGRAM_Flow\eval_fad.py" `
            --real_dir    $REF_DIR `
            --results_dir $GEN_DIR `
            --out_csv     "$ROOT\fad_eta_${ETA}_gun.csv"
    }
}

Write-Host "`nAll scoring complete!" -ForegroundColor Green
Write-Host "Results:"
Write-Host "  CAVP : $ROOT\sweep_cavp_results.csv"
Write-Host "  CLAP : $ROOT\sweep_clap_results.csv"
Write-Host "  FAD  : $ROOT\fad_eta_*_gun.csv"
